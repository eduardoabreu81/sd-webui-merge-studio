"""Anima's LLM adapter: part of the diffusion model, parked in the text encoder.

On disk the adapter is `model.diffusion_model.llm_adapter.*`. Forge's loader
(backend/loader.py::process_anima) moves it into the text encoder, so a merge
that walks the diffusion model never meets it. UNet Only and AIO saves do not
merge the text encoder, so they used to write Model A's adapter whatever the
merge mode said.

It also takes the text encoder's precision on the way in: FP16 for an F32 file,
or FP8 when the Qwen loaded beside it is FP8. Measured on the official files,
Anima-3.8B and anima_baseV10 differ in 76 of the adapter's 118 tensors, by 2.7%
overall without the embedding, so rounding is not small next to what a merge
moves. `restore_source_precision` undoes it.
"""

from __future__ import annotations

from typing import Iterable

import torch
from safetensors import safe_open
from torch import nn

_NAME = "llm_adapter"
_PLAIN_FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def find_adapter(text_encoder: nn.Module | None) -> tuple[str, nn.Module | None]:
    """The adapter's path inside a loaded text encoder, and the adapter.

    ("", None) for every architecture that has none."""
    if text_encoder is not None:
        for name, module in text_encoder.named_modules():
            if name.rpartition(".")[2] == _NAME:
                return name, module
    return "", None


def without_adapter(names: Iterable[str], adapter_name: str) -> list[str]:
    """`names` minus the adapter and everything inside it."""
    if not adapter_name:
        return list(names)
    return [n for n in names if n != adapter_name and not n.startswith(f"{adapter_name}.")]


def restore_source_precision(adapter: nn.Module | None, path: str) -> int:
    """Puts back the adapter tensors Forge loaded in another float dtype than
    the file has, and returns how many. Quantized and FP8 tensors stay as Forge
    loaded them."""
    if adapter is None or not str(path).lower().endswith(".safetensors"):
        return 0
    parameters = dict(adapter.named_parameters())
    restored = 0
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            _, found, name = key.partition(f"{_NAME}.")
            param = parameters.get(name) if found else None
            if param is None:
                continue
            tensor = f.get_tensor(key)
            if tensor.dtype not in _PLAIN_FLOATS or tensor.dtype == param.dtype or tensor.shape != param.shape:
                continue
            param.data = tensor.to(device=param.device)
            restored += 1
    return restored
