"""Forge Neo's engine, as Merge Studio uses it, on reForge's ComfyUI code.

Only the diffusion model is loaded. `forge_loader` returns an object with the
attributes of Forge Neo's engine that the merge, bake and convert code reads, so
that code is the same on both. Imported on reForge only (host.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import comfy.model_management as memory_management
import comfy.model_patcher
import comfy.ops
import comfy.sd
import comfy.utils
import torch
from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor  # noqa: F401
from safetensors import safe_open
from torch import nn

from .source_precision import diffusion_storage_code, finer_tensors

_quantized_weight_state_dict = comfy.ops._quantized_weight_state_dict
state_dict_prefix_replace = comfy.utils.state_dict_prefix_replace

# What Forge Neo keeps in backend.args: the dtype an FP32 merge asks the loader for.
backend = SimpleNamespace(args=SimpleNamespace(dynamic_args=SimpleNamespace(forge_unet_storage_dtype=None, nunchaku=False)))

_ADAPTER = "llm_adapter"
#: The dtype each plain file is loaded in. F32 becomes BF16, as on Forge Neo, unless FP32 was asked for.
_STORED = {"F64": torch.bfloat16, "F32": torch.bfloat16, "BF16": torch.bfloat16, "F16": torch.float16}


def _load_torch_file(path, safe_load=True):
    return comfy.utils.load_torch_file(path, safe_load=safe_load)


class LoraNetworks:
    """reForge's Lora extension, for a model whose text encoder was not loaded."""

    def __init__(self, networks):
        self._networks = networks

    def __getattr__(self, name):
        return getattr(self._networks, name)

    def load_lora_for_models(self, model, clip, lora, strength_model, strength_clip, filename=None):
        patched, _ = self._networks.load_lora_for_models(model, None, lora, strength_model, 0, filename=filename)
        return patched, clip


def _state_dict(module: nn.Module) -> dict:
    return {key: value.clone() for key, value in module.state_dict().items()}


utils = SimpleNamespace(load_torch_file=_load_torch_file, get_state_dict_after_quant=_state_dict)


def _park_adapter(diffusion_model: nn.Module):
    """Anima's LLM adapter beside the diffusion model instead of inside it, where Forge Neo's loader puts it and
    llm_adapter.py looks for it. None for every other architecture."""
    adapter = getattr(diffusion_model, _ADAPTER, None)
    if not isinstance(adapter, nn.Module):
        return None
    delattr(diffusion_model, _ADAPTER)
    holder = nn.Module()
    holder.add_module(_ADAPTER, adapter)
    return SimpleNamespace(cond_stage_model=holder, patcher=None)


def _restore_finer(diffusion_model: nn.Module, path: str) -> None:
    """Puts back the F32 tensors that loading the model in one dtype rounded: Krea 2's norms, for one."""
    finer = finer_tensors(path)
    if not finer:
        return
    parameters = dict(diffusion_model.named_parameters())
    with safe_open(path, framework="pt", device="cpu") as f:
        for name, key in finer.items():
            parameter = parameters.get(name)
            if parameter is None or isinstance(parameter, QuantizedTensor) or parameter.dtype not in (torch.bfloat16, torch.float16):
                continue
            value = f.get_tensor(key)
            if value.shape == parameter.shape:
                parameter.data = value


def forge_loader(path: str, additional_state_dicts=None):
    """The diffusion model of a file, in system RAM. `additional_state_dicts` is Forge Neo's list of text encoders and
    VAEs, which nothing here needs."""
    dtype = backend.args.dynamic_args.forge_unet_storage_dtype or _STORED.get(diffusion_storage_code(path))
    weights, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    cpu = torch.device("cpu")
    options = {"offload_device": cpu, **({"dtype": dtype} if dtype else {})}
    # not the dynamic patcher: it streams the weights from the file, and these are about to be rewritten
    patcher = comfy.sd.load_diffusion_model_state_dict(weights, model_options=options, metadata=metadata, disable_dynamic=True)
    if patcher is None:
        raise RuntimeError(f"reForge does not recognise this model: {path}")
    model = patcher.model
    if dtype:
        model.diffusion_model.storage_dtype = dtype
    if str(path).lower().endswith(".safetensors"):
        _restore_finer(model.diffusion_model, path)
    clip = _park_adapter(model.diffusion_model)
    return SimpleNamespace(
        forge_objects=SimpleNamespace(unet=patcher, clip=clip, vae=None),
        model_config=model.model_config,
    )
