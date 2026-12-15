"""Reading FP8 and INT8 weights as the floats they stand for.

A quantized checkpoint stores codes, not weights: subtracting two of them
element by element gives noise. Decoded first, they can be compared like any
other checkpoint, minus the rounding the quantizer left behind -- which this
module also measures, so a caller can tell a real change from that rounding.

The first half works from a safetensors header and the small config blobs, so a
preview can say what a file holds without reading its weights. Nothing here
loads a model or imports Forge's backend: one tensor in, one tensor out.

What each format means is Forge's definition, not ours
(backend/operations_mixed_precision.py::_load_quantized_module and
backend/state_dict.py::convert_quantization). A layer described in a way Forge
would not load as FP8 or INT8 is refused rather than guessed at.

The idea of decoding before extracting a LoRA comes from Omega-prixel's adapted
version of Merge Studio (issue #1), whose decoder was in turn adapted from
Fizgig by Peter Neill (https://github.com/shootthesound/Fizgig).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from .checkpoint_inspector import _QUANT_FORMAT_LABELS, _declared_quant_layers

PLAIN_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})
FP8_DTYPES = frozenset({"F8_E4M3", "F8_E4M3FN", "F8_E5M2"})

_FP8_FORMATS = frozenset({"float8_e4m3fn", "float8_e5m2"})
_INT8_FORMAT = "int8_tensorwise"

#: Tensors that describe a quantized weight instead of being one.
AUX_SUFFIXES = (
    ".comfy_quant",
    ".weight_scale",
    ".weight_scale_2",
    ".weight_s_rel",
    ".weight_s_channel",
    ".weight_codebook",
    ".input_scale",
    ".pre_quant_scale",
    ".scale_weight",
    ".scale_input",
)

#: The marker of the older scaled FP8 layout, and the scale name it goes with.
_SCALED_FP8_MARKER = "scaled_fp8"
_OLD_SCALE = ".scale_weight"

_DIFFUSION_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.")

#: A config blob is a few dozen bytes; anything larger is not one.
_MAX_CONFIG_BYTES = 4096


class QuantDecodeError(RuntimeError):
    """This weight is stored in a way that cannot be decoded here."""


def is_aux_tensor(key: str) -> bool:
    return key.endswith(AUX_SUFFIXES) or key.endswith(_SCALED_FP8_MARKER)


def _strip(name: str) -> str:
    for prefix in _DIFFUSION_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


@dataclass(frozen=True)
class WeightStorage:
    """How one quantized weight is stored, and everything needed to decode it."""

    #: Name shown to the user, in the inspector's vocabulary.
    label: str
    #: "int8" or "fp8"; empty when `problem` is set.
    kind: str = ""
    scale_key: str = ""
    #: ConvRot's rotation group, or 0 when the weight is not rotated.
    rotation: int = 0
    #: Why this weight cannot be decoded, or "".
    problem: str = ""


class StorageMap:
    """Every quantized layer of one file, read from its header and configs."""

    def __init__(self, path: str, header: dict[str, Any], data_offset: int):
        self._header = header
        # Forge writes a config for every layer the metadata names, over any
        # blob the file had, so a declaration wins. Its names may or may not
        # carry the model prefix.
        self._declared = {
            _strip(name): conf for name, conf in _declared_quant_layers(header).items()
        }
        self._blobs = _read_config_blobs(path, header, data_offset)
        markers = [k for k in header if k.endswith(_SCALED_FP8_MARKER)]
        # Forge looks at this marker only when the metadata declares nothing.
        self._old_prefix = (
            markers[0][: -len(_SCALED_FP8_MARKER)] if markers and not self._declared else None
        )

    def _config(self, stem: str) -> dict[str, Any] | None:
        conf = self._declared.get(_strip(stem))
        if conf is None:
            conf = self._blobs.get(stem)
        if conf is None and self._old_prefix is not None and stem.startswith(self._old_prefix):
            if stem + _OLD_SCALE in self._header:
                return {"format": "float8_e4m3fn"}
        return conf

    def storage(self, key: str) -> WeightStorage | None:
        """How `key` is stored, or None when it is an ordinary float tensor."""
        entry = self._header.get(key) or {}
        dtype = entry.get("dtype", "?")
        stem = key[: -len(".weight")] if key.endswith(".weight") else key
        conf = self._config(stem) if key.endswith(".weight") else None

        if conf is None:
            if dtype in PLAIN_DTYPES:
                return None
            if dtype in FP8_DTYPES:
                if f"{stem}.weight_scale" in self._header or stem + _OLD_SCALE in self._header:
                    return WeightStorage("FP8", problem="it has a scale but no declared format")
                # Plain FP8: Forge casts it and uses it as it is.
                return WeightStorage("FP8", kind="fp8")
            return WeightStorage(dtype, problem="it has no declared format")

        fmt = conf.get("format")
        params = conf.get("params") if isinstance(conf.get("params"), dict) else {}
        convrot = bool(conf.get("convrot", params.get("convrot", False)))
        label = _QUANT_FORMAT_LABELS.get((fmt, convrot), str(fmt or "unnamed"))
        if not fmt:
            return WeightStorage("Quantized", problem="its format is missing; Quant Format Doctor can repair it")

        scale_key = next(
            (k for k in (f"{stem}.weight_scale", stem + _OLD_SCALE) if k in self._header), ""
        )
        if fmt == _INT8_FORMAT:
            if dtype != "I8":
                return WeightStorage(label, problem=f"its weights are stored as {dtype}")
            if not scale_key:
                return WeightStorage(label, problem="its scale is missing")
            shape = entry.get("shape") or [0]
            group = int(conf.get("convrot_groupsize", params.get("convrot_groupsize", 256))) if convrot else 0
            if group and (not _is_power_of_four(group) or shape[-1] % group):
                return WeightStorage(label, problem=f"its rotation group ({group}) does not fit the weight")
            return WeightStorage(label, kind="int8", scale_key=scale_key, rotation=group)
        if fmt in _FP8_FORMATS:
            if dtype not in FP8_DTYPES:
                return WeightStorage(label, problem=f"its weights are stored as {dtype}")
            return WeightStorage(label, kind="fp8", scale_key=scale_key)
        return WeightStorage(label, problem="only FP8 and INT8 can be decoded")


def _is_power_of_four(n: int) -> bool:
    return n >= 4 and n & (n - 1) == 0 and n.bit_length() % 2 == 1


def _read_config_blobs(path: str, header: dict[str, Any], data_offset: int) -> dict[str, dict]:
    """`{layer: config}` from every `comfy_quant` tensor of the file.

    All of them, not a sample: the layers of one file may differ, and a layer
    decoded with another one's config comes out as noise.
    """
    wanted = sorted(
        (info["data_offsets"][0], info["data_offsets"][1], key)
        for key, info in header.items()
        if key.endswith(".comfy_quant") and isinstance(info, dict)
    )
    found: dict[str, dict] = {}
    if not wanted:
        return found
    with open(path, "rb") as f:
        for start, end, key in wanted:
            conf: Any = {}
            if end - start <= _MAX_CONFIG_BYTES:
                f.seek(data_offset + start)
                try:
                    conf = json.loads(f.read(end - start).decode("utf-8"))
                except ValueError:
                    conf = {}
            found[key[: -len(".comfy_quant")]] = conf if isinstance(conf, dict) else {}
    return found


# --- Decoding --------------------------------------------------------------


def hadamard(size: int, xp):
    """ConvRot's rotation: symmetric and orthogonal, so it undoes itself.

    The Kronecker power of the 4x4 matrix comfy-kitchen rotates with, scaled to
    unit length.
    """
    seed = xp.asarray(
        [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]],
        dtype=xp.float32,
    )
    matrix = seed
    while matrix.shape[0] < size:
        matrix = xp.kron(matrix, seed)
    return matrix / math.sqrt(size)


def decode_int8(codes, scale, rotation: int, xp, rotation_matrix=None):
    """Float weights from INT8 codes, all inputs float32. Any array library."""
    # One scale for the tensor, or one per output row.
    weight = codes * scale.reshape((-1,) + (1,) * (len(codes.shape) - 1))
    if not rotation:
        return weight
    matrix = hadamard(rotation, xp) if rotation_matrix is None else rotation_matrix
    grouped = weight.reshape(-1, weight.shape[-1] // rotation, rotation)
    return (grouped @ matrix).reshape(weight.shape)


_ROTATIONS: dict[tuple[int, str], Any] = {}


def _rotation_matrix(size: int, device):
    import torch

    key = (size, str(device))
    if key not in _ROTATIONS:
        _ROTATIONS[key] = hadamard(size, torch).to(device)
    return _ROTATIONS[key]


def read_weight(handle, key: str, storage: WeightStorage | None, device="cpu"):
    """``(float32 weight, rounding energy)`` for one tensor of an open file.

    The rounding energy is the sum of squared errors the quantizer is expected
    to have made, 0.0 for a plain float tensor. A uniform rounding step `q`
    errs by `q / sqrt(12)` on average, and ConvRot's rotation keeps that sum.
    """
    import torch

    stored = handle.get_tensor(key).to(device)
    if storage is None:
        return stored.to(torch.float32), 0.0
    if storage.problem:
        raise QuantDecodeError(f"{key}: {storage.label}, {storage.problem}.")

    scale = torch.ones((), device=stored.device)
    if storage.scale_key:
        scale = handle.get_tensor(storage.scale_key).to(stored.device, torch.float32)
    codes = stored.to(torch.float32)

    if storage.kind == "int8":
        per_row = codes[0].numel() if scale.numel() > 1 else codes.numel()
        energy = float((scale.double() ** 2).sum()) * per_row / 12
        matrix = _rotation_matrix(storage.rotation, codes.device) if storage.rotation else None
        return decode_int8(codes, scale, storage.rotation, torch, matrix), energy

    # e4m3 keeps 3 fraction bits down to 2^-6, e5m2 keeps 2 down to 2^-14.
    fraction, lowest = (2, -14) if stored.dtype == torch.float8_e5m2 else (3, -6)
    exponent = torch.floor(torch.log2(codes.abs().clamp_min(2.0**lowest)))
    scale = scale.reshape((-1,) + (1,) * (codes.dim() - 1)) if scale.numel() > 1 else scale.reshape(())
    step = torch.exp2(exponent - fraction) * scale
    return codes * scale, float((step.double() ** 2).sum()) / 12
