"""The extraction's 0.99 limit: off unless asked for, on the page and in the API. And the rotation sizes."""

import importlib
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import merge_studio
from merge_studio import lora_extract

ROOT = Path(__file__).resolve().parent.parent


class LimitTests(unittest.TestCase):
    def extract(self, folder, **options):
        torch.manual_seed(0)
        key = "model.diffusion_model.blocks.0.attn.q_proj.weight"
        original = torch.randn(64, 64)
        strong = torch.outer(torch.randn(64), torch.randn(64)) * 0.5
        paths = [str(Path(folder) / n) for n in ("a.safetensors", "b.safetensors", "lora.safetensors")]
        save_file({key: original}, paths[0])
        save_file({key: original + strong + torch.randn(64, 64) * 0.01}, paths[1])
        plan = lora_extract.plan_extraction(paths[0], paths[1], rank=8, output_dtype="F32")
        lora_extract.extract_lora(plan, paths[2], device="cpu", **options)
        with safe_open(paths[2], "pt") as f:
            up, down = (next(f.get_tensor(k) for k in f.keys() if part in k) for part in ("lora_up", "lora_down"))
            return float((up @ down - strong).norm() / strong.norm()), f.metadata()

    def test_the_whole_difference_is_kept_unless_the_limit_is_asked_for(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            whole, plain = self.extract(folder)
            Path(folder, "lora.safetensors").unlink()
            limited, marked = self.extract(folder, clamp_quantile=lora_extract.CLAMP_QUANTILE)
        self.assertLess(whole, 0.05)
        self.assertGreater(limited, 3 * whole)
        self.assertNotIn("clamp_quantile", plain)
        self.assertEqual(marked["clamp_quantile"], "0.99")

    def test_the_page_and_the_api_pass_it_on(self):
        page = (ROOT / "scripts" / "merge_studio_ui.py").read_text(encoding="utf-8")
        api = (ROOT / "merge_studio" / "forge_api.py").read_text(encoding="utf-8")
        self.assertIn("clamp_quantile=lora_extract.CLAMP_QUANTILE if limit else None", page)
        self.assertRegex(page, r"extract_filename, extract_allow_quantized, extract_limit,\n")
        box = re.search(r"extract_limit = gr\.Checkbox\((.*?)\n                \)", page, re.S).group(1)
        self.assertIn("value=False", box)
        self.assertIn('as_bool(body.get("limit"), False)', api)
        self.assertIn("clamp_quantile=clamp", api)


class RotationSizeTests(unittest.TestCase):
    def test_only_sizes_the_rotation_accepts(self):
        names = ("backend", "backend.args", "backend.operations_mixed_precision", "backend.quant_ops")
        kept = merge_studio.__dict__.get("quant_utils")
        with mock.patch.dict(sys.modules, {n: mock.MagicMock(name=n) for n in names}):
            sys.modules.pop("merge_studio.quant_utils", None)
            module = importlib.import_module("merge_studio.quant_utils")
        if kept is None:
            merge_studio.__dict__.pop("quant_utils", None)
        else:
            merge_studio.quant_utils = kept
        # 640 is SDXL's; a Hadamard matrix of this kind only exists for powers of 4
        expected = {2048: 256, 1280: 256, 640: 64, 384: 64, 320: 64, 100: None, 0: None}
        self.assertEqual({w: module._rotation_group(w) for w in expected}, expected)


if __name__ == "__main__":
    unittest.main()
