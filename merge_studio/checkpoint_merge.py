"""Quantization-aware checkpoint merging.

The native Checkpoint Merger (modules/extras.py::run_modelmerger) merges
raw tensors with torch.lerp/torch.add. That works fine for plain fp16/bf16
checkpoints, but breaks for quantized models (e.g. Anima int8 builds):
comfy_quant metadata blobs are raw JSON bytes stored as uint8 tensors, and
the actual quantized weight tensors are integer-coded values that cannot be
linearly interpolated directly -- they first need to be dequantized.

This module loads each source checkpoint as a real model (via forge_loader,
same as normal generation), merges every matching layer in float space, and
writes the result back through the module's own weight-setting logic --
which re-quantizes automatically for layers that were quantized.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import os
import re

import torch
import torch.nn as nn

from modules import sd_models, shared

from . import host
from .lora_bake import (
    _import_lora_networks,
    _load_lora_state_dict,
    _lora_activation_text,
    _lora_touches_llm_adapter,
    _pick_device,
    _refuse_adapter_lora,
)
from .checkpoint_inspector import load_custom_vae_state_dict
from .architecture_guess import architecture_metadata_for_file
from .recipe_check import cached_sha256
from .component_bundle import (
    ComponentSelection,
    ComponentValidationError,
    OutputValidation,
    build_component_plan,
    component_output_keys,
    component_provenance,
    missing_kept_components_message,
    needs_component_plan,
    resolve_component_formats,
    validate_aio_output,
    plan_merge_composition,
    preflight_component_plan,
    validate_loaded_components,
)
from .forge_capabilities import encoder_state_dict_for_saving, vae_key_prefix_for_saving
from . import anima_remap
from . import block_layout
from . import elemental_weights
from . import multi_sum
from .llm_adapter import find_adapter, restore_source_precision, without_adapter
from .loose_parameters import merge_loose_parameters
from .merge_precision import bake_patches, float32_source_storage, forced_lora_compute_dtype, fp32_notes, live_state_dict, upcast_to_float32
from .quant_utils import LLM_ADAPTER_MODULE_NAMES, PLAIN_FORMATS, SAFETENSORS_FLOAT_DTYPES, conversion_device, convert_module_tree_precision, debug_print, detect_incompatible_engine, fix_anima_state_dict_keys, is_quantized, is_quantized_tensor, save_checkpoint_file, set_module_weight, to_cpu_contiguous_state_dict, weight_as_float
from .precision_stats import dominant_float_dtype, match_dtype
from .qk_align import QKAligner
from .source_precision import PLAIN_COMPONENT_FORMATS, apply_component_precision, round_float32_rest_to_bf16, source_precision_keys, try_match_source_dtypes
from .merge_modes import (
    INTERP_MULTI_SUM,
    INTERP_NO_INTERPOLATION,
    LOW_RANK_DEFAULT,
    MergeError,
    blend_tensors,
    delta_write,
    make_seeded_rand,
    merge_mode,
)

if host.is_reforge():
    from .host_reforge import backend, forge_loader, memory_management
else:
    import backend.args
    from backend import memory_management
    from backend.loader import forge_loader


def _sanitize_metadata(metadata: dict) -> dict[str, str]:
    out = {}
    for k, v in metadata.items():
        if v is None:
            continue
        out[k] = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
    return out


def _checkpoint_info(name: str) -> "sd_models.CheckpointInfo":
    info = sd_models.checkpoint_aliases.get(name)
    if info is None:
        raise MergeError(f"Checkpoint not found: {name}")
    return info


def _load_engine(
    checkpoint_path: str,
    additional_state_dicts=None,
    *,
    use_global_modules: bool = True,
    keep_float32: bool = False,
):
    """Load a checkpoint, with either an explicit component list or Forge's.

    The traditional path keeps consulting `shared.opts.forge_additional_modules`
    so its outputs do not change. The AIO path always passes its own list and
    sets `use_global_modules=False`: what goes into the file has to be what was
    chosen, not whatever happened to be configured at the time.

    keep_float32: an FP32 merge keeps an F32 file's diffusion model float32
    through the load, which Forge would otherwise store as BF16.
    """
    if additional_state_dicts is None:
        additional_state_dicts = (
            (getattr(shared.opts, "forge_additional_modules", None) or []) if use_global_modules else []
        )
    with float32_source_storage(backend.args.dynamic_args, checkpoint_path) if keep_float32 else contextlib.nullcontext():
        return forge_loader(checkpoint_path, additional_state_dicts=list(additional_state_dicts))


def _build_metadata(
    primary_info,
    secondary_info,
    tertiary_info,
    interp_method: str,
    multiplier: float,
    discard_regex: str,
    output_format: str,
    save_metadata: bool,
    config_source: tuple[str, ...],
    add_merge_recipe: bool,
    save_mode: str = "unet_only",
    loras: list[dict] | None = None,
    bake_vae: str | None = None,
    anima_remap: dict | None = None,
    components: list[dict] | None = None,
    beta: float = 0.0,
    block_weights: str = "",
    seed: int = 0,
    merge_precision: str = "native",
    quantize_text_stage: bool = False,
    rank: int = LOW_RANK_DEFAULT,
    shares: list[dict] | None = None,
    share_infos: dict | None = None,
    llm_adapter_merged: bool = False,
) -> dict:
    """shares / share_infos: a Multi Sum's `multi_sum.recipe_entries` and the
    checkpoint behind each name.

    Mirrors modules/extras.py::run_modelmerger's metadata handling, so
    merges produced here carry the same sd_merge_recipe/sd_merge_models
    provenance convention as the native Checkpoint Merger."""
    metadata: dict = {}
    if not save_metadata:
        return metadata

    if "A" in config_source and primary_info is not None:
        metadata.update(primary_info.metadata)
    if "B" in config_source and secondary_info is not None:
        metadata.update(secondary_info.metadata)
    if "C" in config_source and tertiary_info is not None:
        metadata.update(tertiary_info.metadata)

    if add_merge_recipe:
        merge_recipe = {
            "type": "MergeStudio-AnimaMerge",
            "interp_method": interp_method,
            "discard_weights": discard_regex,
            "config_source": list(config_source),
            "output_format": output_format,
            "save_mode": save_mode,
        }
        # No Interpolation takes a single model, so the multiplier slider's
        # value never entered the result. Recording it anyway leaves a number
        # in the recipe that reads like a blend ratio and means nothing.
        # Multi Sum has no multiplier either, only the shares.
        if merge_mode(interp_method).has_multiplier:
            merge_recipe["multiplier"] = multiplier
        # Only the modes that have one. A beta in the recipe of a mode that
        # ignores it reads like a second ratio was applied, and none was.
        if merge_mode(interp_method).needs_beta:
            merge_recipe["beta"] = beta
        # In the syntax it was written in, so the Inspector reads it back with
        # the same parser and another tool can too.
        if block_weights and str(block_weights).strip():
            merge_recipe["block_weights"] = str(block_weights).strip()
        # Without this a DARE recipe cannot reproduce its own merge.
        if merge_mode(interp_method).needs_seed:
            merge_recipe["seed"] = seed
        if merge_mode(interp_method).needs_rank:
            merge_recipe["rank"] = rank
        # Said outright, so an empty Model C does not read like a lost one.
        if merge_mode(interp_method).optional_c and tertiary_info is None:
            merge_recipe["c_is_a"] = True
        # Only when it differs from how every other merge runs.
        if merge_precision != "native":
            merge_recipe["merge_precision"] = merge_precision
        # Files merged before this was recorded kept Model A's adapter unless
        # the save was a full one, so the same recipe can give another file.
        if llm_adapter_merged:
            merge_recipe["llm_adapter"] = "merged"
        if quantize_text_stage:
            merge_recipe["quantize_text_stage"] = True
        if components:
            # What went into this AIO, so another run can reconstruct the
            # same composition instead of inheriting whatever is configured.
            merge_recipe["components"] = components
        if bake_vae and bake_vae not in ("original", "none", ""):
            merge_recipe["baked_vae"] = os.path.basename(bake_vae)
        elif bake_vae == "none":
            merge_recipe["baked_vae"] = "none (stripped)"
        if anima_remap:
            merge_recipe["anima_remap"] = {
                "from_blocks": anima_remap["from_blocks"],
                "to_blocks": anima_remap["to_blocks"],
                "merged_blocks": anima_remap["frozen_blocks"],
                "inserted_blocks": anima_remap["inserted_blocks"],
                "extend_ratio": anima_remap.get("extend_ratio", 0.0),
                **(
                    {"extend_rule": anima_remap["extend_rule"]}
                    if anima_remap.get("extend_rule")
                    else {}
                ),
            }
        if loras:
            # A trigger explicitly declared in the LoRA's safetensors header
            # travels inside the checkpoint recipe. External sidecars are not
            # consulted, so the recipe remains attributable to its input files.
            merge_recipe["baked_loras"] = [
                {
                    "name": a["name"],
                    "sha256": a.get("sha256", ""),
                    "strength": a["strength"],
                    "activation_text": a.get("activation_text", ""),
                    "activation_text_source": a.get("activation_text_source", ""),
                    "llm_adapter_warning": a["llm_adapter_warning"],
                }
                for a in loras
            ]
        sd_merge_models: dict = {}

        def register(checkpoint_info) -> str:
            checkpoint_info.calculate_shorthash()
            sd_merge_models[checkpoint_info.sha256] = {"name": checkpoint_info.name, "legacy_hash": checkpoint_info.hash}
            if (r := checkpoint_info.metadata.get("sd_merge_recipe")) is not None:
                sd_merge_models["sd_merge_recipe"] = r
            if (m := checkpoint_info.metadata.get("sd_merge_models")) is not None:
                sd_merge_models["sd_merge_models"] = m
            return checkpoint_info.sha256

        if primary_info:
            merge_recipe["primary_model_hash"] = register(primary_info)
        if secondary_info:
            merge_recipe["secondary_model_hash"] = register(secondary_info)
        if tertiary_info:
            merge_recipe["tertiary_model_hash"] = register(tertiary_info)
        if shares:
            merge_recipe["multi_sum"] = [
                {**entry, "sha256": register(share_infos[entry["name"]])} for entry in shares
            ]

        metadata["sd_merge_recipe"] = json.dumps(merge_recipe)
        metadata["sd_merge_models"] = json.dumps(sd_merge_models)

    return metadata


def _parse_component_selections(raw) -> list[ComponentSelection]:
    """Accept the interface's plain dicts, or already-built selections."""
    out: list[ComponentSelection] = []
    for entry in raw or ():
        if isinstance(entry, ComponentSelection):
            out.append(entry)
            continue
        try:
            out.append(
                ComponentSelection(
                    slot_id=entry["slot_id"],
                    source=entry.get("source", "file"),
                    path=entry.get("path"),
                    output_format=entry.get("output_format", "same"),
                )
            )
        except (KeyError, TypeError) as e:
            raise MergeError(f"Malformed component selection: {entry!r} ({e}).") from e
    return out


def _compose_modular_primary(primary_info, selections, save_mode, progress_cb):
    """Resolve, preflight and reconcile the AIO composition for Model A.

    Returns the final composition and the loaded engine. Everything that can
    fail here fails before the merge starts, because a component problem found
    after the tensors have been blended costs the whole run.
    """
    from .checkpoint_inspector import infer_architecture_id, inspect_checkpoint

    info = inspect_checkpoint(primary_info.filename)
    if "error" in info:
        raise MergeError(f"Could not inspect Primary Model (A): {info['error']}")

    try:
        provisional = build_component_plan(
            info.get("architecture_id") or "unknown",
            primary_info.filename,
            info,
            selections,
        )
        if progress_cb:
            progress_cb("Loading Primary Model (A) with selected components...")
        engine_a = preflight_component_plan(primary_info.filename, provisional)
    except ComponentValidationError as e:
        raise MergeError(str(e)) from e

    try:
        plan = validate_loaded_components(engine_a, provisional)
        composition = plan_merge_composition(save_mode, selections, plan)
    except ComponentValidationError as e:
        # The engine is already resident at this point -- several GB of it.
        # Dropping it before raising keeps a rejected composition from holding
        # onto memory the next attempt is about to need.
        del engine_a
        memory_management.soft_empty_cache()
        gc.collect()
        raise MergeError(str(e)) from e

    return composition, engine_a


def _apply_plan_precision(state_dict, plan, kind: str, progress_cb=None) -> int:
    """Set each selected component's precision, scoped to its own namespace.

    The encoder is done on the internal state dict, before the architecture
    stamps its save prefix on it, because that is where its slot namespace
    exists. Two encoders in one bucket have keys that reduce to the same
    suffix, so the namespace is what keeps them apart -- and what keeps the
    Anima LLM Adapter out of reach, since Forge parked it in the encoder's
    bucket but it belongs to the diffusion model. A VAE is the other way
    round: its namespace is the save prefix itself, so it is done after.

    A quantized format only converts some layers; the rest go back to what the
    component's own file recorded.
    """
    if plan is None:
        return 0

    changed = 0
    for component in plan.components:
        want_vae = component.slot_id == "vae"
        if (kind == "vae") != want_vae:
            continue
        if not component.internal_prefixes:
            continue
        if component.output_format in PLAIN_COMPONENT_FORMATS:
            changed += apply_component_precision(
                state_dict, component, component, SAFETENSORS_FLOAT_DTYPES
            )
            continue
        rest = {
            key: state_dict[key]
            for key in source_precision_keys(
                component.output_format, state_dict, state_dict, PLAIN_FORMATS
            )
        }
        as_stored = dataclasses.replace(component, output_format="same")
        changed += apply_component_precision(
            rest, as_stored, as_stored, SAFETENSORS_FLOAT_DTYPES
        )
        state_dict.update(rest)
    if changed and progress_cb:
        progress_cb(f"Applied component precision to {changed} tensor(s).")
    return changed


def _guard_anima_block_order(primary_insp, other_insp, fam_primary, fam_other, label):
    """Rejects an Anima pairing where B/C is a NEWER (larger) generation than A,
    before any engine is loaded -- the merge output is always A's architecture,
    and there is no defined way to collapse a larger model's blocks onto a
    smaller one. Reads block counts from the .safetensors header, so this
    costs microseconds and runs before the expensive load."""
    if fam_primary != "anima" or fam_other != "anima":
        return
    blocks_a = primary_insp.get("block_count")
    blocks_other = other_insp.get("block_count")
    if blocks_a is None or blocks_other is None or blocks_other <= blocks_a:
        return
    raise MergeError(
        f"Wrong model order: {label} has {blocks_other} blocks but Primary Model (A) has only {blocks_a}. "
        f"Anima's newer generations add blocks, and the merge output always takes Model A's architecture, "
        f"so the larger model must be A. Swap them (put the {blocks_other}-block model in A and the "
        f"{blocks_a}-block model in {label})."
    )


def _guard_unsupported_submodules(insp, label):
    """Rejects a checkpoint carrying a sub-module Forge Neo cannot load.

    Anima-3.8B v1.1 bundles a Semantic Connector v2 -- 190 tensors under
    `anima_v2_connector` -- that Forge has no support for and drops when it
    opens the file. Everything downstream then works on a model the file does
    not describe: the merge reads a checkpoint stripped of the part that made
    it different, and saves a result missing it. Nothing raises on the way, so
    the output looks fine and is not.

    There is no safe way to carry it through, so this refuses rather than
    warns. Read from the header, before any engine loads. The reason itself is
    written in `checkpoint_inspector`, which can be tested outside Forge.
    """
    from .checkpoint_inspector import unsupported_submodule_message

    message = unsupported_submodule_message(insp, label)
    if message:
        raise MergeError(message)


def _guard_kept_components(insp, selections, label):
    """Rejects a B or C that cannot be opened because the component it lacks is
    being kept from Model A, before any engine is loaded."""
    message = missing_kept_components_message(insp, selections, label)
    if message:
        raise MergeError(message)


def _build_anima_translator(engine_a, engine_b, engine_c, diffusion_a, diffusion_b, diffusion_c):
    """Anima's generations (28 / 40 / 52 blocks) were each built by inserting
    new blocks between the previous generation's, so a name-for-name merge
    lines up unrelated layers. When A and B (and C) are Anima checkpoints of
    different generations, returns a dict carrying a name translator that
    rewrites A's block indices into B/C's, plus a human-readable note.

    Returns None when no remapping is needed or the models aren't Anima.
    Raises MergeError if the merge is impossible in the requested direction.
    """
    if diffusion_b is None:
        return None
    if not all(anima_remap.is_anima_engine(e) for e in (engine_a, engine_b) if e is not None):
        return None
    if engine_c is not None and not anima_remap.is_anima_engine(engine_c):
        return None

    blocks_a = anima_remap.block_count(diffusion_a)
    blocks_b = anima_remap.block_count(diffusion_b)
    if blocks_a is None or blocks_b is None or blocks_a == blocks_b:
        # Same generation (or not a block-list model): plain name matching.
        if diffusion_c is not None and anima_remap.block_count(diffusion_c) not in (None, blocks_a):
            raise MergeError(
                "Add Difference across Anima generations requires Model B and Model C to have the "
                f"same block count (B has {blocks_b}, C has {anima_remap.block_count(diffusion_c)})."
            )
        return None

    if diffusion_c is not None:
        blocks_c = anima_remap.block_count(diffusion_c)
        if blocks_c is not None and blocks_c != blocks_b:
            raise MergeError(
                "Add Difference across Anima generations requires Model B and Model C to have the "
                f"same block count (B has {blocks_b}, C has {blocks_c})."
            )

    try:
        mapping = anima_remap.target_to_source(blocks_b, blocks_a)
    except anima_remap.AnimaRemapError as e:
        raise MergeError(str(e)) from e

    frozen, inserted = anima_remap.split_frozen_inserted(mapping)
    # The delta write rule reads Model A's own kept floor from inside the
    # insert, and `_merge_module_tree` merges in block order -- so the floor
    # has to come first or the read straddles a merged and an unmerged block.
    # True for every published Anima mapping; checked rather than assumed.
    kept_for_insert = anima_remap.kept_target_for_insert(frozen, inserted)
    if not anima_remap.kept_precedes_insert(kept_for_insert):
        raise MergeError(
            f"Anima {blocks_b}-block -> {blocks_a}-block mapping puts an inserted block before the "
            f"floor it was copied from. The delta write rule cannot read a floor that has not been "
            f"merged yet; use the blend rule for this pairing."
        )
    return {
        "translate": anima_remap.make_name_translator(frozen),
        "extend": anima_remap.make_extend_translator(inserted),
        "kept": anima_remap.make_kept_translator(frozen, inserted),
        "from_blocks": blocks_b,
        "to_blocks": blocks_a,
        "frozen_blocks": len(frozen),
        "inserted_blocks": len(inserted),
        "message": (
            f"Anima cross-generation merge: remapping {blocks_b}-block -> {blocks_a}-block "
            f"({len(frozen)} shared blocks merged, {len(inserted)} inserted blocks kept from Model A)"
        ),
    }


def _delta_write(w_a, w_b, w_kept, ratio: float, dev):
    """`merge_modes.delta_write` with this module's device handling around it.

    The arithmetic lives in merge_modes so a machine without torch can check
    it; moving the tensor is this side's job, as everywhere else here."""
    if w_kept is not None and getattr(w_kept, "device", dev) != dev:
        w_kept = w_kept.to(device=dev)
    return delta_write(w_a, w_b, w_kept, ratio)


def _blend_on(device, interp_method, alpha, beta, w_a, w_b, w_c, **kwargs):
    """`blend_tensors` with this one layer on `device`, and the result back
    where the layer came from. With no device it runs where the tensors are.

    For the mode that reduces a difference to its strongest directions: that
    takes four times as long on a CPU, and one layer fits on a card the whole
    model does not (measured 2026-12-15: 2.9 GB for Krea 2's largest). A layer
    that does not fit after all is done on the CPU.
    """
    if device is not None and w_a.dim() >= 2:
        try:
            merged = blend_tensors(
                interp_method, alpha, beta,
                *(None if w is None else w.to(device=device) for w in (w_a, w_b, w_c)),
                **kwargs,
            )
            return None if merged is None else merged.to(device=w_a.device)
        except torch.cuda.OutOfMemoryError:
            pass
        # Outside the handler, which would keep the failed tensors alive.
        memory_management.soft_empty_cache()
    return blend_tensors(interp_method, alpha, beta, w_a, w_b, w_c, **kwargs)


def _merge_module_tree(
    module_a: nn.Module | None,
    module_b: nn.Module | None,
    module_c: nn.Module | None,
    interp_method: str,
    multiplier: float,
    target_device: torch.device | None = None,
    progress_cb=None,
    translate_name=None,
    extend_name=None,
    extend_ratio: float = 0.0,
    kept_name=None,
    extend_rule: str = anima_remap.EXTEND_RULE_BLEND,
    beta: float = 0.0,
    weight_spec=None,
    block_index=None,
    rand=None,
    rank: int | None = None,
    c_is_a: bool = False,
    layer_device=None,
    leave_out: str = "",
) -> tuple[int, list[str]]:
    """layer_device: where each layer is blended, when that is not where the
    model stays (see `_blend_on`).

    leave_out: the path of a submodule this walk must not touch, for Anima's
    LLM adapter, which sits in the text encoder and merges with the diffusion
    model.

    translate_name: optional f(name_in_a) -> name_in_b_and_c, or None when
    the A-side module has no counterpart on the other side (used for
    cross-generation Anima merges, where B's block indices are shifted).
    Defaults to matching module names one-for-one.

    extend_name / extend_ratio: for A-side modules that translate_name maps to
    None (blocks the newer generation inserted, which have no counterpart),
    extend_name gives the B-side module the inserted block was originally
    copied from at initialization. With extend_ratio > 0 that module is
    blended in at that weight instead of the block being left untouched.

    kept_name / extend_rule: which write rule those inserted blocks get.
    `blend` lerps A's insert towards the B-side module extend_name found, the
    behaviour this has always had. `delta` instead writes

        insert += extend_ratio * (B[extend_name] - A[kept_name])

    -- the donor's own displacement from the floor it shares an origin with,
    never an average of two checkpoints inside one block. `kept_name` gives
    the A-side floor; see `anima_remap.make_kept_translator`. In the modes
    that subtract Model C (`MergeMode.delta_from_c`), the floor is C's block
    instead, `insert += extend_ratio * (B - C)`: C is the base B was trained
    from, and A's merged stem there would subtract A's own finetune. Sum Twice
    keeps the A-side floor, because its C is a third blend, not a base.

    beta: the second ratio, for the modes that have one. Ignored by the rest.

    rand: a seeded `rand_like` for the modes that draw random numbers. One
    generator per merge, advanced in `named_modules()` order, so the same
    seed reproduces the same file.

    rank / c_is_a: how many directions a low-rank mode keeps, and whether its
    Model C was left empty. With no C there is no base to measure an inserted
    block from either, so the delta rule falls back to A's stem.

    weight_spec / block_index: per-block weights. `weight_spec` is a parsed
    `elemental_weights.WeightSpec` whose base is already the multiplier, and
    `block_index` turns a module path into the block position the rules were
    written against. Both or neither -- with either missing the merge is
    uniform, which is what every merge was before this.
    """
    if module_a is None:
        return 0, []
    mode = merge_mode(interp_method)
    reads_c = mode.needs_c and not c_is_a
    per_block = (
        weight_spec if weight_spec is not None and block_index is not None else None
    )
    named_a = dict(module_a.named_modules())
    named_a = {n: named_a[n] for n in without_adapter(named_a, leave_out)}
    named_b = dict(module_b.named_modules()) if module_b is not None else {}
    named_c = dict(module_c.named_modules()) if module_c is not None else {}

    weighted_names = [n for n, m in named_a.items() if getattr(m, "weight", None) is not None]
    total = len(weighted_names)
    align_qk = QKAligner.for_model(named_a)
    merged_count = 0
    skipped: list[str] = []

    for i, name in enumerate(weighted_names):
        m_a = named_a[name]
        w_a = weight_as_float(m_a)
        if w_a is None:
            continue

        if interp_method == INTERP_NO_INTERPOLATION:
            merged_count += 1
            if progress_cb:
                progress_cb(i + 1, total, name)
            continue

        lookup = translate_name(name) if translate_name is not None else name
        # An inserted block has no counterpart; extend_ratio optionally blends
        # in the block it was copied from instead of leaving it at A's weights.
        effective_multiplier = multiplier
        delta_kept = None
        # Delta measured from Model C's block rather than A's stem: see
        # `MergeMode.delta_from_c`. C is fetched below like any other module.
        delta_from_c = False
        if lookup is None and extend_name is not None and extend_ratio > 0.0:
            lookup = extend_name(name)
            effective_multiplier = extend_ratio
            if extend_rule == anima_remap.EXTEND_RULE_DELTA and mode.delta_from_c and reads_c:
                delta_from_c = True
            elif extend_rule == anima_remap.EXTEND_RULE_DELTA:
                kept = kept_name(name) if kept_name is not None else None
                delta_kept = named_a.get(kept) if kept is not None else None
                if delta_kept is None:
                    # No floor to measure against means no defined delta. The
                    # block keeps A's weights, the same as extend_ratio 0.
                    skipped.append(name)
                    continue
        elif per_block is not None:
            # `elif`, not `if`: an inserted block's extend_ratio wins over a
            # per-block rule. The rule was written for a layer that exists in
            # both models, and an inserted one exists in neither Model B nor
            # the numbering the rule was written against.
            #
            # A module outside the numbered stack -- an embedder, the final
            # norm -- has no layer a rule could name, so it takes the spec's
            # base. Not the slider: when the rule text carries its own base
            # that is the one in force, and leaving these on the slider would
            # merge the stack and everything around it on different ratios.
            block = block_index(name)
            effective_multiplier = (
                per_block.effective_base
                if block is None
                else elemental_weights.resolve_weight(per_block, block, name)
            )
        m_b = named_b.get(lookup) if lookup is not None else None
        if m_b is None:
            skipped.append(name)
            continue
        w_b = weight_as_float(m_b)
        if w_b is None or w_b.shape != w_a.shape:
            skipped.append(name)
            continue

        dev = target_device if target_device is not None else w_a.device
        if w_a.device != dev:
            w_a = w_a.to(device=dev)
        if w_b.device != dev:
            w_b = w_b.to(device=dev)

        w_c = None
        if reads_c and delta_kept is None:
            m_c = named_c.get(lookup)
            w_c = weight_as_float(m_c) if m_c is not None else None
            if w_c is None or w_c.shape != w_a.shape:
                skipped.append(name)
                continue
            if w_c.device != dev:
                w_c = w_c.to(device=dev)

        if align_qk is not None:
            w_b, w_c = align_qk(name, w_a, w_b), align_qk(name, w_a, w_c)

        if delta_kept is not None or delta_from_c:
            floor = w_c if delta_from_c else weight_as_float(delta_kept)
            merged = _delta_write(w_a, w_b, floor, effective_multiplier, dev)
            if merged is None:
                skipped.append(name)
                del w_a, w_b
                continue
        else:
            merged = _blend_on(
                layer_device, interp_method, effective_multiplier, beta, w_a, w_b, w_c,
                xp=torch, rand=rand, rank=rank, c_is_a=c_is_a,
            )
        del w_c

        set_module_weight(m_a, merged, target_format=None)
        merged_count += 1
        del w_a, w_b, merged

        # bias is always plain float, no quantization to worry about
        if getattr(m_a, "bias", None) is not None and interp_method != INTERP_NO_INTERPOLATION:
            b_a = m_a.bias.data.float()
            b_b = getattr(m_b, "bias", None)
            if b_b is not None and b_b.shape == b_a.shape:
                b_b_f = b_b.data.float()
                if b_a.device != dev:
                    b_a = b_a.to(device=dev)
                if b_b_f.device != dev:
                    b_b_f = b_b_f.to(device=dev)

                b_c_f = None
                if reads_c and delta_kept is None:
                    m_c = named_c.get(lookup)
                    b_c = getattr(m_c, "bias", None) if m_c is not None else None
                    if b_c is not None and b_c.shape == b_a.shape:
                        b_c_f = b_c.data.float()
                        if b_c_f.device != dev:
                            b_c_f = b_c_f.to(device=dev)
                # A module whose weight merged but whose bias has no
                # counterpart in C leaves the bias alone rather than blending
                # it on different terms from the weight beside it.
                if delta_from_c:
                    new_bias = _delta_write(b_a, b_b_f, b_c_f, effective_multiplier, dev)
                elif delta_kept is not None:
                    kept_bias = getattr(delta_kept, "bias", None)
                    new_bias = _delta_write(
                        b_a, b_b_f,
                        kept_bias.data.float() if kept_bias is not None else None,
                        effective_multiplier, dev,
                    )
                else:
                    new_bias = blend_tensors(
                        interp_method, effective_multiplier, beta, b_a, b_b_f, b_c_f,
                        xp=torch, rand=rand, rank=rank, c_is_a=c_is_a,
                    )
                del b_c_f
                if new_bias is not None:
                    m_a.bias = nn.Parameter(new_bias.to(dtype=m_a.bias.dtype, device=dev), requires_grad=False)
                del b_a, b_b_f

        if progress_cb:
            progress_cb(i + 1, total, name)

    if interp_method != INTERP_NO_INTERPOLATION:
        def ratio_for(name: str) -> float:
            if per_block is None:
                return multiplier
            block = block_index(name)
            return per_block.effective_base if block is None else elemental_weights.resolve_weight(per_block, block, name)

        loose_merged, loose_skipped = merge_loose_parameters(
            named_a, named_b, named_c, interp_method, beta, ratio_for,
            translate_name=translate_name,
            skip_module=lambda m: is_quantized(m) or getattr(m, "quant_format", None) is not None,
            target_device=target_device,
            rand=rand,
            rank=rank,
            c_is_a=c_is_a,
        )
        merged_count += loose_merged
        skipped.extend(loose_skipped)

    if align_qk is not None and align_qk.summary():
        debug_print(align_qk.summary())
    return merged_count, skipped


def _per_block_spec(
    block_weights: str, multiplier: float, engine_a, diffusion_a, interp_method: str
):
    """The parsed per-block rules for this merge, or None for a uniform one.

    Refuses rather than ignores. The rules name blocks by what
    `block_layout` calls them, which covers Anima, Krea 2 and the SD UNets, and
    a recipe carrying rules that silently did nothing would produce a uniform
    merge under a name that says otherwise.
    """
    if not block_weights or not str(block_weights).strip():
        return None

    if merge_mode(interp_method).multi:
        raise MergeError(
            f"{merge_mode(interp_method).label} gives each model one share for the whole "
            "file, so there is no multiplier for a per-block rule to replace. Clear the "
            "rules, or merge two models at a time."
        )
    if not merge_mode(interp_method).needs_b:
        raise MergeError(
            f"{merge_mode(interp_method).label} copies Model A through without "
            "blending, so there is no multiplier for a per-block rule to "
            "replace. Clear the rules, or pick a mode that merges."
        )

    layout = block_layout.layout_from_names(
        name for name, _ in diffusion_a.named_modules()
    )
    if not block_layout.supports_block_weights(
        layout, anima_remap.is_anima_engine(engine_a)
    ):
        raise MergeError(
            "Per-block weights work with Anima, Krea 2, SDXL and SD 1.5 models, and "
            "Model A is none of them. Clear the per-block rules to merge it uniformly."
        )

    spec = elemental_weights.spec_with_base(
        elemental_weights.parse_weight_spec(block_weights), multiplier
    )
    problems = elemental_weights.editor_problems(spec, layout)
    fatal = [p for p in problems if "still applies" not in p]
    if fatal:
        raise MergeError("Per-block weights: " + " ".join(fatal))
    if not spec.rules:
        return None
    return spec


def _blend_in_model(
    engine_a,
    checkpoint_info,
    member: multi_sum.ModelShare,
    *,
    tag: str,
    with_clip: bool,
    with_vae: bool,
    component_files: tuple[str, ...] | None,
    use_global_modules: bool,
    keep_float32: bool,
    target_device,
    progress_cb=None,
) -> tuple[dict, dict, int | None]:
    """Load one more model of a Multi Sum, blend it into A and drop it again.

    Everything it loads is local, so its memory is free for the next model by
    the time this returns. A module the model does not have keeps what the
    blend already holds, as a module missing from B does.

    component_files: on the AIO path, what Model A was opened with. None reads
    the global module list instead.

    Returns the modules merged and the names skipped, per component, and the
    model's block count when it is an Anima of another generation.
    """
    if progress_cb:
        progress_cb(f"Loading {tag}: {member.name}...")
    engine = _load_engine(
        checkpoint_info.filename, component_files, use_global_modules=use_global_modules, keep_float32=keep_float32
    )
    merged = {"unet": 0, "llm_adapter": 0, "clip": 0, "vae": 0}
    skipped: dict[str, list[str]] = {"unet": [], "llm_adapter": [], "clip": [], "vae": []}
    try:
        incompat = detect_incompatible_engine(engine)
        if incompat:
            raise MergeError(f"{member.label} is incompatible with this merge: {incompat}.")

        own, theirs = engine_a.forge_objects, engine.forge_objects
        diffusion_a = own.unet.model.diffusion_model
        diffusion = theirs.unet.model.diffusion_model
        remap = _build_anima_translator(engine_a, engine, None, diffusion_a, diffusion, None) or {}
        if remap and progress_cb:
            progress_cb(remap["message"])

        clip_a = own.clip.cond_stage_model if getattr(own, "clip", None) else None
        clip = theirs.clip.cond_stage_model if getattr(theirs, "clip", None) else None
        adapter_name, adapter_a = find_adapter(clip_a)
        _, adapter = find_adapter(clip)
        restore_source_precision(adapter, checkpoint_info.filename)

        parts = [("unet", "UNet", diffusion_a, diffusion, remap.get("translate"))]
        if adapter_a is not None:
            parts.append(("llm_adapter", "LLM adapter", adapter_a, adapter, None))
        if with_clip and clip_a is not None and clip is not None:
            parts.append(("clip", "CLIP", clip_a, clip, None))
        if with_vae and getattr(own, "vae", None) and getattr(theirs, "vae", None):
            parts.append(("vae", "VAE", own.vae.first_stage_model, theirs.vae.first_stage_model, None))

        for key, title, module_a, module, translate in parts:
            merged[key], missed = _merge_module_tree(
                module_a, module, None, INTERP_MULTI_SUM, member.ratio,
                target_device=target_device,
                translate_name=translate,
                leave_out=adapter_name if key == "clip" else "",
                progress_cb=(lambda i, t, n, title=title: progress_cb(f"Merging {title} of {tag} ({i}/{t}): {n}")) if progress_cb else None,
            )
            skipped[key] = [f"{member.label}: {name}" for name in missed]
        return merged, skipped, remap.get("from_blocks")
    finally:
        # Every local holding a part of the model, or it stays until the frame
        # of a raised error is gone.
        engine = theirs = diffusion = clip = adapter = parts = module = None
        memory_management.soft_empty_cache()
        gc.collect()


def merge_checkpoints(
    primary_name: str,
    secondary_name: str | None,
    tertiary_name: str | None,
    interp_method: str,
    multiplier: float,
    output_path: str,
    output_format: str = "same",
    clip_output_format: str = "same",
    vae_output_format: str = "same",
    discard_regex: str = "",
    save_metadata: bool = True,
    config_source: tuple[str, ...] = ("A", "B", "C"),
    add_merge_recipe: bool = True,
    save_mode: str = "unet_only",
    loras: list[tuple[str, float]] | None = None,
    device_choice: str = "auto",
    bake_vae: str | None = "original",
    anima_extend_ratio: float = 0.0,
    anima_extend_rule: str = anima_remap.EXTEND_RULE_BLEND,
    component_selections: list[dict] | None = None,
    progress_cb=None,
    beta: float = 0.0,
    block_weights: str = "",
    seed: int = 0,
    merge_precision: str = "native",
    quantize_text_stage: bool = False,
    rank: int = LOW_RANK_DEFAULT,
    share_a: float = 1.0,
    share_b: float = 1.0,
    extra_models: list[tuple[str, float]] | None = None,
) -> dict:
    """share_a / share_b / extra_models: Multi Sum only, and it ignores the
    multiplier. The shares of A and B, and a (name, share) pair for each further
    model (multi_sum.py).

    merge_precision: "native" keeps Model A's precision and Forge's LoRA
    math (float16 on most GPUs); "fp32" upcasts Model A's diffusion model,
    merges and applies LoRAs in float32 and quantizes from that result
    (merge_precision.py). A quantized Model A keeps its quantized layers;
    Forge patches those in float32 and requantizes them once.

    quantize_text_stage: also convert the layers the architecture's profile
    lists as its text stage (Krea 2's text-fusion blocks), when quantizing
    from full precision (quant_profiles.py)."""
    fp32 = merge_precision == "fp32"
    if save_mode == "full" and host.is_reforge():
        raise MergeError(host.FULL_SAVE_REFUSED)
    # Which models a mode needs is a property of the mode, declared once in
    # MERGE_MODES rather than restated here every time one is added.
    mode = merge_mode(interp_method)
    if mode.needs_b and not secondary_name:
        raise MergeError(f"{mode.label} requires a Secondary Model (B).")
    c_is_a = mode.optional_c and not tertiary_name
    if mode.needs_c and not tertiary_name and not c_is_a:
        raise MergeError(f"{mode.label} requires a Tertiary Model (C).")
    if mode.needs_rank and rank < 1:
        raise MergeError(f"{mode.label} needs a rank of at least 1.")
    # A field the mode hides keeps its value, and loading that model costs its
    # whole size in RAM for nothing.
    if not mode.needs_b:
        secondary_name = None
    if not mode.needs_c:
        tertiary_name = None

    shares = []
    if mode.multi:
        shares = multi_sum.plan_shares(
            primary_name, share_a, secondary_name, share_b, extra_models or ()
        )
        # The first model after A takes the ordinary two-model path below, at
        # its share of the two. The rest follow one at a time.
        secondary_name = shares[1].name
        multiplier = shares[1].ratio
        # The slider is off screen in this mode and keeps its value.
        anima_extend_ratio = 0.0

    # Decided before anything expensive happens. With no selections this is the
    # traditional path, unchanged down to the global module list it reads.
    selections = _parse_component_selections(component_selections)
    try:
        modular = needs_component_plan(save_mode, selections)
        composition = None if modular else plan_merge_composition(save_mode)
    except ComponentValidationError as e:
        raise MergeError(str(e)) from e

    primary_info = _checkpoint_info(primary_name)
    secondary_info = _checkpoint_info(secondary_name) if secondary_name else None
    tertiary_info = _checkpoint_info(tertiary_name) if tertiary_name else None
    # Looked up here so a name that is gone fails before any model is loaded.
    share_infos = {m.name: _checkpoint_info(m.name) for m in shares}

    # Fast architecture compatibility check before heavy engine loading
    try:
        from .checkpoint_inspector import inspect_checkpoint, get_model_family
        p_insp = inspect_checkpoint(primary_info.filename)
        fam_a = get_model_family(p_insp.get("architecture", ""))
        _guard_unsupported_submodules(p_insp, "Primary Model (A)")

        others = [(secondary_info, "Secondary Model (B)", "Model B"), (tertiary_info, "Tertiary Model (C)", "Model C")]
        if mode.multi:
            others = [(share_infos[m.name], m.label, m.label) for m in shares[1:]]
        for info, label, short in others:
            if info is None:
                continue
            insp = inspect_checkpoint(info.filename)
            fam = get_model_family(insp.get("architecture", ""))
            _guard_unsupported_submodules(insp, label)
            _guard_kept_components(insp, selections, label)
            _guard_anima_block_order(p_insp, insp, fam_a, fam, label)
            if fam_a != "other" and fam != "other" and fam_a != fam:
                arch_a = p_insp.get("architecture", "Unknown")
                arch = insp.get("architecture", "Unknown")
                raise MergeError(f"Incompatible models: Model A is '{arch_a}' ({fam_a.upper()}) but {short} is '{arch}' ({fam.upper()}). Checkpoints from different architecture families cannot be merged.")
    except MergeError:
        raise
    except Exception:
        pass

    # Whatever was last generated with is still in memory, and the merge needs
    # that room. The next generation loads it again by itself.
    if progress_cb:
        progress_cb("Unloading the current checkpoint...")
    sd_models.unload_model_weights()

    # An AIO composition is resolved and preflighted before any merge work, so
    # a missing component costs a load rather than a whole merge. The engine it
    # loads is the one the merge then uses -- loading A twice would double the
    # most expensive step for nothing.
    if modular:
        if progress_cb:
            progress_cb("Resolving components...")
        with float32_source_storage(backend.args.dynamic_args, primary_info.filename) if fp32 else contextlib.nullcontext():
            composition, engine_a = _compose_modular_primary(
                primary_info, selections, save_mode, progress_cb
            )
        plan, clip_output_format, vae_output_format = resolve_component_formats(
            composition.plan, clip_output_format, vae_output_format
        )
        composition = dataclasses.replace(composition, plan=plan)
    else:
        if progress_cb:
            progress_cb("Loading Primary Model (A)...")
        engine_a = _load_engine(primary_info.filename, keep_float32=fp32)
    engine_b = None
    engine_c = None

    try:
        incompat = detect_incompatible_engine(engine_a)
        if incompat:
            raise MergeError(f"Primary Model (A) is incompatible with this merge: {incompat}.")

        if secondary_info:
            if progress_cb:
                progress_cb(f"Loading {shares[1].label}: {shares[1].name}..." if shares else "Loading Secondary Model (B)...")
            engine_b = _load_engine(
                secondary_info.filename,
                composition.primary_files if modular else None,
                use_global_modules=composition.secondary_uses_global_modules,
                keep_float32=fp32,
            )
            incompat = detect_incompatible_engine(engine_b)
            if incompat:
                raise MergeError(f"{shares[1].label if shares else 'Secondary Model (B)'} is incompatible with this merge: {incompat}.")
        if tertiary_info:
            if progress_cb:
                progress_cb("Loading Tertiary Model (C)...")
            engine_c = _load_engine(
                tertiary_info.filename,
                composition.primary_files if modular else None,
                use_global_modules=composition.secondary_uses_global_modules,
                keep_float32=fp32,
            )
            incompat = detect_incompatible_engine(engine_c)
            if incompat:
                raise MergeError(f"Tertiary Model (C) is incompatible with this merge: {incompat}.")

        diffusion_a = engine_a.forge_objects.unet.model.diffusion_model
        diffusion_b = engine_b.forge_objects.unet.model.diffusion_model if engine_b else None
        diffusion_c = engine_c.forge_objects.unet.model.diffusion_model if engine_c else None

        clip_a = engine_a.forge_objects.clip.cond_stage_model if getattr(engine_a.forge_objects, "clip", None) else None
        clip_b = engine_b.forge_objects.clip.cond_stage_model if engine_b and getattr(engine_b.forge_objects, "clip", None) else None
        clip_c = engine_c.forge_objects.clip.cond_stage_model if engine_c and getattr(engine_c.forge_objects, "clip", None) else None

        vae_a = engine_a.forge_objects.vae.first_stage_model if getattr(engine_a.forge_objects, "vae", None) else None
        vae_b = engine_b.forge_objects.vae.first_stage_model if engine_b and getattr(engine_b.forge_objects, "vae", None) else None
        vae_c = engine_c.forge_objects.vae.first_stage_model if engine_c and getattr(engine_c.forge_objects, "vae", None) else None

        # Anima's adapter belongs to the diffusion model and follows it in
        # every save mode, at the precision its own file has.
        adapter_name, adapter_a = find_adapter(clip_a)
        _, adapter_b = find_adapter(clip_b)
        _, adapter_c = find_adapter(clip_c)
        for adapter, info in ((adapter_a, primary_info), (adapter_b, secondary_info), (adapter_c, tertiary_info)):
            if adapter is not None:
                restore_source_precision(adapter, info.filename)
        adapter = None

        if fp32:
            # Before picking the device, so the VRAM estimate counts float32.
            if progress_cb:
                progress_cb("Upcasting Model A's diffusion model to float32...")
            upcast_to_float32(diffusion_a, skip=is_quantized_tensor)
            if adapter_a is not None:
                upcast_to_float32(adapter_a, skip=is_quantized_tensor)
            if progress_cb:
                base_float32 = getattr(diffusion_a, "storage_dtype", None) == torch.float32
                for note in fp32_notes(any(is_quantized(m) for m in diffusion_a.modules()), output_format, "Model A", PLAIN_FORMATS, base_float32):
                    progress_cb(note)

        # Determine target device
        target_device, device_reason = _pick_device(
            engine_a.forge_objects.unet,
            engine_a.forge_objects.clip if save_mode == "full" else None,
            device_choice,
        )
        if progress_cb:
            progress_cb(f"Device: {target_device.type.upper()} ({device_reason})")
        if target_device.type == "cpu":
            memory_management.soft_empty_cache()
        layer_device = None
        if mode.needs_rank and target_device.type == "cpu" and device_choice == "auto":
            gpu = memory_management.get_torch_device()
            if gpu.type == "cuda":
                layer_device = gpu
                if progress_cb:
                    progress_cb("The model stays in RAM; each layer is blended on the GPU.")

        # Cross-generation Anima: block indices shifted when each generation
        # inserted new blocks, so B/C must be looked up by translated name.
        anima_remap_note = _build_anima_translator(
            engine_a, engine_b, engine_c,
            diffusion_a, diffusion_b, diffusion_c,
        )
        unet_translate = anima_remap_note.pop("translate", None) if anima_remap_note else None
        unet_extend = anima_remap_note.pop("extend", None) if anima_remap_note else None
        unet_kept = anima_remap_note.pop("kept", None) if anima_remap_note else None
        if anima_extend_rule not in anima_remap.EXTEND_RULES:
            raise MergeError(
                f"Unknown inserted-block write rule {anima_extend_rule!r} "
                f"(expected one of {', '.join(anima_remap.EXTEND_RULES)})."
            )
        if anima_remap_note:
            anima_remap_note["extend_ratio"] = anima_extend_ratio
            # Recorded only when it governed something: at ratio 0 no inserted
            # block is written at all, so naming a rule there would put a
            # decision in the recipe that never ran.
            anima_remap_note["extend_rule"] = (
                anima_extend_rule if anima_extend_ratio > 0.0 else ""
            )
            if anima_extend_ratio > 0.0:
                anima_remap_note["message"] += (
                    f", inserted blocks written with the {anima_extend_rule} rule "
                    f"at extend_ratio={anima_extend_ratio}"
                )
            if progress_cb:
                progress_cb(anima_remap_note["message"])

        # Per-block weights apply to the diffusion model and nowhere else:
        # the block names are positions in it, and neither the text encoder nor
        # the VAE has any.
        # One generator for the whole merge, so the same seed reproduces the
        # same file. Only the stochastic modes ask for it.
        merge_rand = make_seeded_rand(seed, torch, target_device) if mode.needs_seed else None

        unet_weight_spec = _per_block_spec(
            block_weights, multiplier, engine_a, diffusion_a, interp_method
        )
        if unet_weight_spec is not None and progress_cb:
            progress_cb(
                f"Per-block weights: {len(unet_weight_spec.rules)} rule(s) over a "
                f"base of {unet_weight_spec.effective_base:g}"
            )

        if progress_cb:
            progress_cb("Merging diffusion model...")
        merged_unet, skipped_unet = _merge_module_tree(
            diffusion_a, diffusion_b, diffusion_c, interp_method, multiplier, beta=beta,
            target_device=target_device,
            progress_cb=(lambda i, t, n: progress_cb(f"Merging UNet ({i}/{t}): {n}")) if progress_cb else None,
            translate_name=unet_translate,
            extend_name=unet_extend,
            extend_ratio=anima_extend_ratio,
            kept_name=unet_kept,
            extend_rule=anima_extend_rule,
            rand=merge_rand,
            rank=rank,
            c_is_a=c_is_a,
            layer_device=layer_device,
            weight_spec=unet_weight_spec,
            block_index=block_layout.block_position if unet_weight_spec else None,
        )

        merged_adapter, skipped_adapter = 0, []
        if adapter_a is not None and mode.needs_b:
            if progress_cb:
                progress_cb("Merging LLM adapter...")
            # Its own `blocks.<N>` are not the main stack's, so neither the
            # cross-generation names nor the per-block rules apply. It merges at
            # the base, like the embedders and the final layer.
            merged_adapter, skipped_adapter = _merge_module_tree(
                adapter_a, adapter_b, adapter_c, interp_method,
                unet_weight_spec.effective_base if unet_weight_spec else multiplier,
                beta=beta,
                rand=merge_rand,
                rank=rank,
                c_is_a=c_is_a,
                target_device=target_device,
                layer_device=layer_device,
                progress_cb=(lambda i, t, n: progress_cb(f"Merging LLM adapter ({i}/{t}): {n}")) if progress_cb else None,
            )

        if clip_a is not None and composition.merge_text_encoder:
            if progress_cb:
                progress_cb("Merging text encoder...")
            merged_clip, skipped_clip = _merge_module_tree(
                clip_a, clip_b, clip_c, interp_method, multiplier, beta=beta,
                rand=merge_rand,
                rank=rank,
                c_is_a=c_is_a,
                target_device=target_device,
                leave_out=adapter_name,
                progress_cb=(lambda i, t, n: progress_cb(f"Merging CLIP ({i}/{t}): {n}")) if progress_cb else None,
            )
        else:
            merged_clip, skipped_clip = 0, []

        # On the AIO path the VAE slot replaces Bake VAE; keeping both would
        # be two controls setting the same thing.
        is_custom_vae = composition.allow_bake_vae and bool(
            bake_vae and bake_vae not in ("original", "none", "")
        )
        strip_vae = composition.allow_bake_vae and bake_vae == "none"
        if not composition.allow_bake_vae:
            bake_vae = None  # nor should the recipe name a VAE that was never baked

        if composition.merge_vae and not is_custom_vae and not strip_vae and vae_a is not None:
            if progress_cb:
                progress_cb("Merging VAE...")
            merged_vae, skipped_vae = _merge_module_tree(
                vae_a, vae_b, vae_c, interp_method, multiplier, beta=beta,
                rand=merge_rand,
                rank=rank,
                c_is_a=c_is_a,
                target_device=target_device,
                progress_cb=(lambda i, t, n: progress_cb(f"Merging VAE ({i}/{t}): {n}")) if progress_cb else None,
            )
        else:
            merged_vae, skipped_vae = 0, []

        # Drop secondary and tertiary engines immediately after merging to free RAM/VRAM before LoRA baking
        engine_b = engine_c = None
        diffusion_b = diffusion_c = None
        clip_b = clip_c = None
        adapter_b = adapter_c = None
        vae_b = vae_c = None
        memory_management.soft_empty_cache()
        gc.collect()

        share_entries = multi_sum.recipe_entries(shares)
        if share_entries and anima_remap_note:
            share_entries[1]["from_blocks"] = anima_remap_note["from_blocks"]
        for position, member in enumerate(shares[2:], start=3):
            counts, missed, from_blocks = _blend_in_model(
                engine_a, share_infos[member.name], member,
                tag=f"{member.label}, {position} of {len(shares)}",
                with_clip=composition.merge_text_encoder,
                with_vae=composition.merge_vae and not is_custom_vae and not strip_vae,
                component_files=composition.primary_files if modular else None,
                use_global_modules=composition.secondary_uses_global_modules,
                keep_float32=fp32,
                target_device=target_device,
                progress_cb=progress_cb,
            )
            merged_unet = max(merged_unet, counts["unet"])
            merged_adapter = max(merged_adapter, counts["llm_adapter"])
            merged_clip = max(merged_clip, counts["clip"])
            merged_vae = max(merged_vae, counts["vae"])
            skipped_unet += missed["unet"]
            skipped_adapter += missed["llm_adapter"]
            skipped_clip += missed["clip"]
            skipped_vae += missed["vae"]
            if from_blocks:
                share_entries[position - 1]["from_blocks"] = from_blocks

        applied_loras = []
        if loras:
            networks = _import_lora_networks()
            unet = engine_a.forge_objects.unet
            clip = engine_a.forge_objects.clip
            save_full = save_mode == "full"
            if progress_cb:
                progress_cb(f"Materializing LoRA on {target_device.type.upper()} ({device_reason})")

            for lora_path, strength in loras:
                if progress_cb:
                    progress_cb(f"Applying LoRA: {os.path.basename(lora_path)} (strength={strength})...")
                lora_sd = _load_lora_state_dict(lora_path)

                touches_llm_adapter = _lora_touches_llm_adapter(lora_sd)
                if touches_llm_adapter:
                    _refuse_adapter_lora(lora_path)
                if touches_llm_adapter and progress_cb:
                    progress_cb(f"WARNING: {os.path.basename(lora_path)} contains LLM adapter weights (Anima guidance says never to train these alongside a LoRA)")

                unet, clip = networks.load_lora_for_models(unet, clip, lora_sd, strength, strength, filename=lora_path)
                activation_text, activation_text_source = _lora_activation_text(lora_path)
                applied_loras.append(
                    {
                        "name": os.path.basename(lora_path),
                        "sha256": cached_sha256(lora_path),
                        "strength": strength,
                        "activation_text": activation_text,
                            "activation_text_source": activation_text_source,
                        "llm_adapter_warning": touches_llm_adapter,
                    }
                )

            if progress_cb:
                progress_cb("Materializing patched weights (this can take a while)...")

            with forced_lora_compute_dtype(memory_management, torch.float32) if fp32 else contextlib.nullcontext():
                bake_patches(unet, target_device)
                if (save_full or any(a["llm_adapter_warning"] for a in applied_loras)) and clip is not None and getattr(clip, "patcher", None) is not None:
                    bake_patches(clip.patcher, target_device)

        unet_overrides = {}
        clip_overrides = {}
        vae_overrides = {}
        convert_on = conversion_device(device_choice, memory_management.get_torch_device())

        if output_format != "same":
            if progress_cb:
                progress_cb(f"Converting diffusion model to {output_format}...")
            _, unet_overrides = convert_module_tree_precision(
                diffusion_a, output_format,
                progress_cb=(lambda i, t, n: progress_cb(f"Quantizing ({i}/{t}): {n}")) if progress_cb else None,
                layer_device=convert_on,
                quant_input_dtype=torch.float32 if fp32 else torch.bfloat16,
                quantize_text_stage=quantize_text_stage,
            )

        if save_mode == "full" and clip_output_format != "same" and clip_a is not None:
            if progress_cb:
                progress_cb(f"Converting text encoder to {clip_output_format}...")
            _, clip_overrides = convert_module_tree_precision(
                clip_a, clip_output_format,
                progress_cb=(lambda i, t, n: progress_cb(f"Quantizing text encoder ({i}/{t}): {n}")) if progress_cb else None,
                layer_device=convert_on,
                skip_names=LLM_ADAPTER_MODULE_NAMES,
            )

        if save_mode == "full" and not is_custom_vae and not strip_vae and vae_output_format != "same" and vae_a is not None:
            if progress_cb:
                progress_cb(f"Converting VAE to {vae_output_format}...")
            _, vae_overrides = convert_module_tree_precision(
                vae_a, vae_output_format,
                progress_cb=(lambda i, t, n: progress_cb(f"Quantizing VAE ({i}/{t}): {n}")) if progress_cb else None,
                layer_device=convert_on,
            )

        if progress_cb:
            progress_cb("Assembling final state dict...")

        # Merge overrides on top of the plain state dict BEFORE prefixing --
        # see convert_module_tree_precision's docstring: a converted layer's
        # own state_dict() entry is not trustworthy on its own (it can
        # silently be a dequantized plain tensor).
        unet_sd = live_state_dict(diffusion_a)
        unet_sd.update(unet_overrides)

        processed_unet = fix_anima_state_dict_keys(
            engine_a.model_config.process_unet_state_dict_for_saving(unet_sd)
        )
        sd = dict(processed_unet)
        unet_output_keys = set(processed_unet)
        clip_output_keys: set[str] = set()
        vae_output_keys: set[str] = set()
        if save_mode == "full":
            if clip_a is not None:
                clip_sd = live_state_dict(clip_a)
                clip_sd.update(clip_overrides)
                clip_sd = encoder_state_dict_for_saving(clip_sd, engine_a.model_config)
                # Per-component precision runs on the internal state dict,
                # before the architecture applies its save namespace: the slot
                # namespaces are the internal ones, and after serialisation
                # they are gone.
                _apply_plan_precision(clip_sd, composition.plan, "text_encoder", progress_cb)
                processed_clip = fix_anima_state_dict_keys(
                    engine_a.model_config.process_clip_state_dict_for_saving(clip_sd)
                )
                llm_adapter_keys = {k for k in processed_clip if "llm_adapter" in k}
                unet_output_keys.update(llm_adapter_keys)
                clip_output_keys.update(set(processed_clip) - llm_adapter_keys)
                sd.update(processed_clip)
                # The adapter rides along in the text encoder but belongs to the
                # DiT, so it takes the DiT's precision, not the encoder's.
                dit_dtype = dominant_float_dtype(processed_unet)
                for k in llm_adapter_keys:
                    sd[k] = match_dtype(sd[k], dit_dtype)
            if not is_custom_vae and not strip_vae and vae_a is not None:
                vae_sd = live_state_dict(vae_a)
                vae_sd.update(vae_overrides)
                processed_vae = engine_a.model_config.process_vae_state_dict_for_saving(vae_sd)
                _apply_plan_precision(processed_vae, composition.plan, "vae", progress_cb)
                vae_output_keys.update(processed_vae)
                sd.update(processed_vae)
        else:
            # For Anima, llm_adapter was moved into clip.cond_stage_model by loader.py,
            # but on disk it is part of Anima's DiT (model.diffusion_model.llm_adapter.*).
            # We must include it even in unet_only mode!
            if clip_a is not None:
                clip_sd = live_state_dict(clip_a)
                dit_dtype = dominant_float_dtype(sd)
                for k, v in clip_sd.items():
                    if "llm_adapter" in k:
                        suffix = k[k.index("llm_adapter") :]
                        output_key = f"model.diffusion_model.{suffix}"
                        sd[output_key] = match_dtype(v, dit_dtype)
                        unet_output_keys.add(output_key)

        if is_custom_vae:
            if progress_cb:
                progress_cb(f"Baking custom VAE: {os.path.basename(bake_vae)}...")
            custom_vae_sd = load_custom_vae_state_dict(bake_vae)
            if vae_output_format in PLAIN_FORMATS:
                target_dt = PLAIN_FORMATS[vae_output_format]
                custom_vae_sd = {k: (v.to(target_dt) if hasattr(v, "to") else v) for k, v in custom_vae_sd.items()}
            config = getattr(engine_a, "model_config", None)
            processed_vae = None
            if hasattr(config, "process_vae_state_dict_for_saving"):
                try:
                    processed_vae = config.process_vae_state_dict_for_saving(custom_vae_sd)
                except Exception:
                    processed_vae = None
            if processed_vae is None:
                # The architecture declares its own VAE namespace; read it from
                # there rather than testing the config's class name.
                prefix = vae_key_prefix_for_saving(config)
                processed_vae = {f"{prefix}{k}": v for k, v in custom_vae_sd.items()}
            sd.update(processed_vae)

        if discard_regex:
            pattern = re.compile(discard_regex)
            sd = {k: v for k, v in sd.items() if not pattern.search(k)}

        unet_rest_keys = source_precision_keys(output_format, unet_output_keys, sd, PLAIN_FORMATS)
        same_source_keys = set(unet_rest_keys)
        if save_mode == "full":
            same_source_keys.update(source_precision_keys(clip_output_format, clip_output_keys, sd, PLAIN_FORMATS))
        if save_mode == "full" and not is_custom_vae:
            same_source_keys.update(source_precision_keys(vae_output_format, vae_output_keys, sd, PLAIN_FORMATS))
        # Selected components already took the precision of their own file.
        same_source_keys -= component_output_keys(sd, composition.plan)
        if same_source_keys:
            restored, precision_warning = try_match_source_dtypes(
                sd, primary_info.filename, same_source_keys, SAFETENSORS_FLOAT_DTYPES
            )
            if progress_cb and restored:
                progress_cb(f"Restored source precision for {restored} tensor(s).")
            if progress_cb and precision_warning:
                progress_cb(precision_warning)
        rounded = round_float32_rest_to_bf16(sd, primary_info.filename, output_format, unet_rest_keys, PLAIN_FORMATS, SAFETENSORS_FLOAT_DTYPES)
        if progress_cb and rounded:
            progress_cb(f"Saved {rounded} unquantized tensor(s) as BF16: the source is F32, and Forge loads them as BF16 anyway.")

        # Drop the models and every other reference to their tensors first, so
        # the copy below frees each original as it goes. Copying with them
        # alive holds the whole model twice, which is what runs a modest-RAM
        # machine out of memory.
        engine_a = engine_b = engine_c = None
        diffusion_a = diffusion_b = diffusion_c = None
        clip_a = clip_b = clip_c = None
        adapter_a = adapter_b = adapter_c = None
        vae_a = vae_b = vae_c = None
        unet = clip = lora_sd = None
        custom_vae_tensors = len(custom_vae_sd) if is_custom_vae else 0
        unet_sd = clip_sd = vae_sd = custom_vae_sd = None
        processed_unet = processed_clip = processed_vae = None
        unet_overrides = clip_overrides = vae_overrides = None
        memory_management.soft_empty_cache()
        gc.collect()

        sd = to_cpu_contiguous_state_dict(sd)
        gc.collect()

        metadata = _sanitize_metadata(
            _build_metadata(
                primary_info,
                secondary_info,
                tertiary_info,
                interp_method,
                multiplier,
                discard_regex,
                output_format,
                save_metadata,
                tuple(config_source),
                add_merge_recipe,
                save_mode=save_mode,
                loras=applied_loras if applied_loras else None,
                bake_vae=bake_vae,
                anima_remap=anima_remap_note,
                components=component_provenance(composition.plan, with_hashes=True),
                beta=beta,
                block_weights=block_weights,
                seed=seed,
                merge_precision=merge_precision,
                quantize_text_stage=quantize_text_stage,
                rank=rank,
                shares=share_entries,
                share_infos=share_infos,
                llm_adapter_merged=merged_adapter > 0,
            )
        )

        if save_metadata:
            # Named after Model A, which the merge already required the others
            # to share a family with. Without it, a merged MOSS or Krea file
            # said nothing about what it was outside this extension's inspector.
            metadata.update(architecture_metadata_for_file(primary_info.filename))

        if progress_cb:
            progress_cb("Saving file...")
        save_checkpoint_file(sd, output_path, metadata=metadata)

        # An AIO is only an AIO if it reopens on its own. The file is never
        # deleted or rewritten when this fails -- it is kept, clearly marked
        # as unvalidated, with the reasons intact.
        if composition.modular:
            if progress_cb:
                progress_cb("Verifying the saved checkpoint reopens on its own...")
            validation = validate_aio_output(output_path, composition.plan)
            if progress_cb and not validation.validated:
                progress_cb("Saved, but NOT validated as a self-contained AIO.")
        else:
            validation = OutputValidation(validated=True)

        return {
            "output": output_path,
            "merged": {"unet": merged_unet, "llm_adapter": merged_adapter, "clip": merged_clip, "vae": (custom_vae_tensors if is_custom_vae else merged_vae)},
            "skipped": {"unet": skipped_unet, "llm_adapter": skipped_adapter, "clip": skipped_clip, "vae": skipped_vae},
            "anima_remap": anima_remap_note,
            "output_format": output_format,
            "merge_precision": merge_precision,
            "save_mode": save_mode,
            "loras": applied_loras,
            "shares": share_entries,
            "baked_vae": os.path.basename(bake_vae) if is_custom_vae else ("none" if strip_vae else None),
            "modular_full": composition.modular,
            "validated": validation.validated,
            "validation": validation,
            "component_plan": composition.plan,
            "components_attached": component_provenance(composition.plan),
        }
    finally:
        del engine_a, engine_b, engine_c
        memory_management.soft_empty_cache()
        gc.collect()
