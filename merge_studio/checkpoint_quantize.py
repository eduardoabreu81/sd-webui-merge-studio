"""Standalone precision/quantization conversion for a single checkpoint --
no LoRA, no merge. Loads the checkpoint, converts the diffusion model's
weights to the chosen output format, and saves a new file. CLIP and VAE are
kept untouched, matching how real Anima int8 builds work in practice (only
the diffusion model is quantized).
"""

from __future__ import annotations

import gc
import json
import os

import torch
from modules import shared

from . import host
from .architecture_guess import architecture_metadata_for_file
from .forge_capabilities import encoder_state_dict_for_saving
from .merge_precision import float32_source_storage
from .quant_utils import PLAIN_FORMATS, SAFETENSORS_FLOAT_DTYPES, conversion_device, convert_module_tree_precision, detect_incompatible_engine, save_checkpoint_file, to_cpu_contiguous_state_dict
from .source_precision import round_float32_rest_to_bf16, source_precision_keys, try_match_source_dtypes

if host.is_reforge():
    from .host_reforge import backend, forge_loader, memory_management, utils
else:
    import backend.args
    from backend import memory_management, utils
    from backend.loader import forge_loader


class QuantizeError(RuntimeError):
    pass


def _sanitize_metadata(metadata: dict) -> dict[str, str]:
    out = {}
    for k, v in metadata.items():
        if v is None:
            continue
        out[k] = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
    return out


def quantize_checkpoint(checkpoint_path: str, output_path: str, output_format: str, save_mode: str = "unet_only", progress_cb=None, device_choice: str = "auto") -> dict:
    """save_mode: "unet_only" (default) writes just the converted diffusion
    model -- matches the native "Save UNet Only" button, and is what you
    want if you already load this checkpoint's VAE/text encoder as separate
    files (shared.opts.forge_additional_modules); "full" also bundles the
    (untouched) CLIP and VAE into the same file, self-contained but much
    bigger, since they're not converted/shrunk here.

    device_choice: "auto" and "gpu" quantize each layer on the GPU, one at a
    time; "cpu" keeps everything on the CPU."""
    if output_format == "same":
        raise QuantizeError("Pick an output format other than 'same as source' -- there would be nothing to do.")
    if save_mode == "full" and host.is_reforge():
        raise QuantizeError(host.FULL_SAVE_REFUSED)

    if progress_cb:
        progress_cb("Loading checkpoint...")
    # An F32 file (an FP32 merge) would otherwise be loaded as BF16, and the
    # precision it was saved for would be gone before quantizing.
    with float32_source_storage(backend.args.dynamic_args, checkpoint_path):
        engine = forge_loader(checkpoint_path, additional_state_dicts=getattr(shared.opts, "forge_additional_modules", None))

    try:
        incompat = detect_incompatible_engine(engine)
        if incompat:
            raise QuantizeError(f"Checkpoint incompatible with quantization: {incompat}.")

        diffusion_model = engine.forge_objects.unet.model.diffusion_model
        float32_source = getattr(diffusion_model, "storage_dtype", None) == torch.float32
        if progress_cb and float32_source:
            progress_cb("Diffusion model loaded in float32; quantizing from float32.")

        if progress_cb:
            progress_cb(f"Converting diffusion model to {output_format}...")
        converted, overrides = convert_module_tree_precision(
            diffusion_model,
            output_format,
            progress_cb=(lambda i, total, name: progress_cb(f"Quantizing ({i}/{total}): {name}")) if progress_cb else None,
            quant_input_dtype=torch.float32 if float32_source else torch.bfloat16,
            layer_device=conversion_device(device_choice, memory_management.get_torch_device()),
        )

        if progress_cb:
            progress_cb("Assembling final state dict...")

        # Merge overrides on top of the plain state dict BEFORE prefixing --
        # see convert_module_tree_precision's docstring: a converted layer's
        # own state_dict() entry is not trustworthy on its own (it can
        # silently be a dequantized plain tensor).
        unet_sd = utils.get_state_dict_after_quant(diffusion_model)
        unet_sd.update(overrides)

        sd = {}
        sd.update(engine.model_config.process_unet_state_dict_for_saving(unet_sd))
        unet_output_keys = set(sd)
        if save_mode == "full":
            clip_sd = encoder_state_dict_for_saving(utils.get_state_dict_after_quant(engine.forge_objects.clip.cond_stage_model), engine.model_config)
            sd.update(engine.model_config.process_clip_state_dict_for_saving(clip_sd))
            sd.update(engine.model_config.process_vae_state_dict_for_saving(utils.get_state_dict_after_quant(engine.forge_objects.vae.first_stage_model)))
        else:
            # For Anima, llm_adapter was moved into clip.cond_stage_model by loader.py,
            # but on disk it is part of Anima's DiT (model.diffusion_model.llm_adapter.*).
            # We must include it even in unet_only mode!
            clip = engine.forge_objects.clip
            clip_sd = utils.get_state_dict_after_quant(clip.cond_stage_model) if clip is not None else {}
            for k, v in clip_sd.items():
                if "llm_adapter" in k:
                    suffix = k[k.index("llm_adapter") :]
                    sd[f"model.diffusion_model.{suffix}"] = v
                    unet_output_keys.add(f"model.diffusion_model.{suffix}")

        # CLIP and VAE are documented as untouched here, so they take the
        # source's precision like everything the quantization left alone.
        unet_rest_keys = source_precision_keys(output_format, unet_output_keys, sd, PLAIN_FORMATS)
        restore_keys = unet_rest_keys | (set(sd) - unet_output_keys)
        restored, precision_warning = try_match_source_dtypes(sd, checkpoint_path, restore_keys, SAFETENSORS_FLOAT_DTYPES)
        if progress_cb and restored:
            progress_cb(f"Restored source precision for {restored} tensor(s).")
        rounded = round_float32_rest_to_bf16(sd, checkpoint_path, output_format, unet_rest_keys, PLAIN_FORMATS, SAFETENSORS_FLOAT_DTYPES)
        if progress_cb and rounded:
            progress_cb(f"Saved {rounded} unquantized tensor(s) as BF16: the source is F32, and Forge loads them as BF16 anyway.")
        if progress_cb and precision_warning:
            progress_cb(precision_warning)
        sd = to_cpu_contiguous_state_dict(sd)

        # `sd` now holds independent CPU copies of everything we need --
        # drop the live (GPU-resident) model before the save step, which
        # itself needs headroom to hold the whole checkpoint again while
        # writing. Skipping this risks a silent OOM on modest-RAM machines.
        engine = None
        diffusion_model = None
        memory_management.soft_empty_cache()
        gc.collect()

        metadata = _sanitize_metadata(
            {
                "sd_checkpoint_doctor_recipe": {
                    "type": "CheckpointDoctor-Quantize",
                    "base_model": os.path.basename(checkpoint_path),
                    "save_mode": save_mode,
                    "output_format": output_format,
                },
                # What the source is, so the quantized file says so too.
                **architecture_metadata_for_file(checkpoint_path),
            }
        )

        if progress_cb:
            progress_cb("Saving file...")
        save_checkpoint_file(sd, output_path, metadata=metadata)

        return {"output": output_path, "converted_layers": converted, "output_format": output_format}
    finally:
        del engine
        memory_management.soft_empty_cache()
        gc.collect()
