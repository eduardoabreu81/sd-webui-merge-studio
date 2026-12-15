"""Decoding FP8 and INT8 weights, and what an extraction does with them.

The planning half runs from headers, like the rest of the extraction tests. The
rotation maths runs on numpy. Reading real FP8 and BF16 tensors needs torch, so
those tests run only where it is installed (Forge's own Python).
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from safetensors_helpers import _nbytes, write_safetensors_header

try:
    import torch
except ImportError:
    torch = None

LAYER = "model.diffusion_model.blocks.0.attn.q"
CONVROT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


def write_with_configs(path, tensors, configs=None, metadata=None):
    """A zero-filled file whose `comfy_quant` blobs hold real configs."""
    blobs = {f"{name}.comfy_quant": json.dumps(conf).encode() for name, conf in (configs or {}).items()}
    tensors = {**tensors, **{key: ("U8", (len(raw),)) for key, raw in blobs.items()}}
    write_safetensors_header(path, tensors, metadata)
    with open(path, "r+b") as f:
        offset = 8 + struct.unpack("<Q", f.read(8))[0]
        for key, (dtype, shape) in tensors.items():
            if key in blobs:
                f.seek(offset)
                f.write(blobs[key])
            offset += _nbytes(dtype, shape)
    return str(path)


def int8_layer(name=LAYER, out=64, width=256):
    return {f"{name}.weight": ("I8", (out, width)), f"{name}.weight_scale": ("F32", (out, 1))}


class StorageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def storage(self, tensors, configs=None, metadata=None, key=f"{LAYER}.weight"):
        from merge_studio.checkpoint_inspector import read_safetensors_header
        from merge_studio.quant_decode import StorageMap

        path = write_with_configs(self.tmp / "m.safetensors", tensors, configs, metadata)
        header, offset = read_safetensors_header(path)
        return StorageMap(path, header, offset).storage(key)

    def test_a_float_weight_is_not_quantized(self):
        self.assertIsNone(self.storage({f"{LAYER}.weight": ("BF16", (64, 256))}))

    def test_int8_convrot_is_read_from_its_config(self):
        stored = self.storage(int8_layer(), {LAYER: CONVROT})
        self.assertEqual((stored.kind, stored.rotation, stored.problem), ("int8", 256, ""))
        self.assertEqual(stored.label, "INT8 convrot")

    def test_the_rotation_may_be_nested_in_params(self):
        """Forge reads the flag from either place."""
        conf = {"format": "int8_tensorwise", "params": {"convrot": True, "convrot_groupsize": 64}}
        self.assertEqual(self.storage(int8_layer(), {LAYER: conf}).rotation, 64)

    def test_a_format_declared_in_the_metadata_wins_over_the_blob(self):
        metadata = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.attn.q": {"format": "convrot_w4a4"}}})}
        stored = self.storage(int8_layer(), {LAYER: CONVROT}, metadata)
        self.assertIn("W4A4", stored.label)
        self.assertTrue(stored.problem)

    def test_fp8_storage_with_another_format_is_not_read_as_fp8(self):
        """MXFP8 keeps its codes in an FP8 dtype but scales them by block."""
        tensors = {f"{LAYER}.weight": ("F8_E4M3", (64, 256)), f"{LAYER}.weight_scale": ("U8", (64, 8))}
        self.assertTrue(self.storage(tensors, {LAYER: {"format": "mxfp8"}}).problem)

    def test_plain_fp8_needs_no_scale(self):
        stored = self.storage({f"{LAYER}.weight": ("F8_E4M3", (64, 256))})
        self.assertEqual((stored.kind, stored.scale_key, stored.problem), ("fp8", "", ""))

    def test_an_fp8_scale_nothing_declares_is_refused(self):
        tensors = {f"{LAYER}.weight": ("F8_E4M3", (64, 256)), f"{LAYER}.weight_scale": ("F32", ())}
        self.assertTrue(self.storage(tensors).problem)

    def test_the_older_scaled_fp8_layout(self):
        tensors = {
            "model.diffusion_model.scaled_fp8": ("F8_E4M3", (2,)),
            f"{LAYER}.weight": ("F8_E4M3", (64, 256)),
            f"{LAYER}.scale_weight": ("F32", (1,)),
        }
        stored = self.storage(tensors)
        self.assertEqual((stored.kind, stored.scale_key), ("fp8", f"{LAYER}.scale_weight"))

    def test_incomplete_int8_is_refused(self):
        weight = {f"{LAYER}.weight": ("I8", (64, 256))}
        self.assertTrue(self.storage(weight).problem)
        self.assertTrue(self.storage(weight, {LAYER: CONVROT}).problem)
        self.assertIn("Doctor", self.storage(int8_layer(), {LAYER: {"convrot": True}}).problem)
        self.assertTrue(self.storage(int8_layer(width=200), {LAYER: CONVROT}).problem)


class PlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.plain = write_safetensors_header(
            self.tmp / "plain.safetensors", {f"{LAYER}.weight": ("BF16", (64, 256))}
        )

    def plan(self, tuned, **kwargs):
        from merge_studio.lora_extract import plan_extraction

        return plan_extraction(self.plain, tuned, rank=8, **kwargs)

    def int8(self):
        return write_with_configs(self.tmp / "int8.safetensors", int8_layer(), {LAYER: CONVROT})

    def test_int8_is_refused_by_default_and_the_refusal_names_the_option(self):
        plan = self.plan(self.int8())
        self.assertFalse(plan.ok)
        self.assertIn("Allow FP8 and INT8 checkpoints", plan.refusals[0])

    def test_int8_is_planned_when_allowed_with_a_warning(self):
        plan = self.plan(self.int8(), allow_quantized=True)
        self.assertTrue(plan.ok, plan.refusals)
        self.assertEqual((plan.quantized_original, plan.quantized_tuned), ("", "INT8 convrot"))
        self.assertTrue(any("rounding" in w for w in plan.warnings), plan.warnings)

    def test_scales_and_configs_are_not_counted_as_tensors(self):
        plan = self.plan(self.int8(), allow_quantized=True)
        self.assertEqual((plan.total_tuned, plan.only_tuned, plan.out_of_scope), (1, 0, 0))

    def test_other_formats_stay_refused_when_allowed(self):
        path = write_with_configs(
            self.tmp / "w4a4.safetensors", int8_layer(), {LAYER: {"format": "convrot_w4a4"}}
        )
        plan = self.plan(path, allow_quantized=True)
        self.assertFalse(plan.ok)
        self.assertNotIn("Allow FP8", plan.refusals[0])

    def test_a_quantized_text_encoder_does_not_matter(self):
        encoder = "text_encoders.qwen.layers.0.q_proj"
        path = write_with_configs(
            self.tmp / "aio.safetensors",
            {f"{LAYER}.weight": ("BF16", (64, 256)), **int8_layer(encoder)},
            {encoder: CONVROT},
        )
        plan = self.plan(path)
        self.assertTrue(plan.ok, plan.refusals)
        self.assertEqual(plan.warnings, [])


class RotationTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("numpy is not installed")
        self.np = numpy

    def test_the_rotation_undoes_itself(self):
        from merge_studio.quant_decode import hadamard

        matrix = hadamard(256, self.np)
        self.assertEqual(matrix.shape, (256, 256))
        self.np.testing.assert_allclose(matrix @ matrix, self.np.eye(256), atol=1e-5)

    def test_int8_decodes_back_to_the_weight(self):
        from merge_studio.quant_decode import decode_int8, hadamard

        np = self.np
        weight = np.random.default_rng(0).normal(size=(8, 512)).astype("float32")
        rotated = (weight.reshape(-1, 2, 256) @ hadamard(256, np)).reshape(weight.shape)
        scale = np.abs(rotated).max(axis=1, keepdims=True) / 127
        codes = np.round(rotated / scale).astype("float32")

        decoded = decode_int8(codes, scale, 256, np)

        self.assertLess(np.abs(decoded - weight).mean(), 0.01)
        self.assertGreater(np.abs(codes * scale - weight).mean(), 0.5)


@unittest.skipIf(torch is None, "needs torch")
class ReadWeightTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        torch.manual_seed(0)
        self.base = torch.randn(256, 512)
        self.change = (torch.randn(256, 2) @ torch.randn(2, 512)) * 0.05

    def save(self, name, tensors):
        from safetensors.torch import save_file

        path = str(self.tmp / name)
        save_file({k: v.contiguous() for k, v in tensors.items()}, path)
        return path

    def int8(self, weight):
        from merge_studio.quant_decode import hadamard

        rotated = (weight.reshape(-1, 2, 256) @ hadamard(256, torch)).reshape(weight.shape)
        scale = rotated.abs().amax(dim=1, keepdim=True) / 127
        blob = torch.tensor(list(json.dumps(CONVROT).encode()), dtype=torch.uint8)
        return {
            f"{LAYER}.weight": (rotated / scale).round().to(torch.int8),
            f"{LAYER}.weight_scale": scale,
            f"{LAYER}.comfy_quant": blob,
        }

    def fp8(self, weight):
        scale = weight.abs().max() / 448
        blob = torch.tensor(list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8)
        return {
            f"{LAYER}.weight": (weight / scale).to(torch.float8_e4m3fn),
            f"{LAYER}.weight_scale": scale,
            f"{LAYER}.comfy_quant": blob,
        }

    def read(self, path):
        from safetensors import safe_open

        from merge_studio.checkpoint_inspector import read_safetensors_header
        from merge_studio.quant_decode import StorageMap, read_weight

        header, offset = read_safetensors_header(path)
        key = f"{LAYER}.weight"
        with safe_open(path, framework="pt") as f:
            return read_weight(f, key, StorageMap(path, header, offset).storage(key))

    def test_the_rounding_is_estimated_for_both_formats(self):
        for name, stored in (("int8", self.int8(self.base)), ("fp8", self.fp8(self.base))):
            with self.subTest(name):
                weight, energy = self.read(self.save(f"{name}.safetensors", stored))
                measured = float((weight - self.base).pow(2).sum())
                self.assertLess(measured, 0.01 * float(self.base.pow(2).sum()))
                self.assertAlmostEqual(measured / energy, 1.0, delta=0.1)

    def extract(self, original, tuned):
        from safetensors.torch import load_file

        from merge_studio.lora_extract import extract_lora, plan_extraction

        plan = plan_extraction(original, tuned, rank=8, allow_quantized=True, output_dtype="F32")
        self.assertTrue(plan.ok, plan.refusals)
        out = str(self.tmp / "lora.safetensors")
        result = extract_lora(plan, out, device="cpu", clamp_quantile=None)
        return load_file(out), result

    def test_the_change_survives_quantization(self):
        original = self.save("base.safetensors", {f"{LAYER}.weight": self.base})
        # FP8 rounds about three times as coarsely, and it shows.
        for name, encode, tolerance in (("int8", self.int8, 0.05), ("fp8", self.fp8, 0.15)):
            with self.subTest(name):
                tuned = self.save(f"{name}.safetensors", encode(self.base + self.change))
                lora, _ = self.extract(original, tuned)
                name = LAYER.replace("model.diffusion_model", "diffusion_model")
                rebuilt = lora[f"{name}.lora_up.weight"] @ lora[f"{name}.lora_down.weight"]
                self.assertLess(float((rebuilt - self.change).norm() / self.change.norm()), tolerance)

    def test_a_layer_that_only_rounded_is_left_out(self):
        original = self.save("base.safetensors", {f"{LAYER}.weight": self.base})
        for name, encode in (("int8", self.int8), ("fp8", self.fp8)):
            with self.subTest(name):
                tuned = self.save(f"{name}.safetensors", encode(self.base))
                with self.assertRaisesRegex(ValueError, "rounding"):
                    self.extract(original, tuned)


if __name__ == "__main__":
    unittest.main()
