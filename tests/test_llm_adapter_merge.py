"""Anima's LLM adapter is merged with the diffusion model, in every save mode.

Forge moves the adapter into the text encoder when it loads a checkpoint. The
merge leaves the text encoder alone on UNet Only and AIO saves, so those files
kept Model A's adapter whatever the mode said: measured on Anima-3.8B with
anima_baseV10 at 0.5, all 118 adapter tensors came out equal to Model A's.

These run the real `merge_checkpoints` on small models, with Forge's modules
replaced by stand-ins that load the way backend/loader.py does.
"""

import importlib
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from safetensors.torch import load_file, save_file
from torch import nn

import merge_studio
from merge_studio.llm_adapter import find_adapter, restore_source_precision, without_adapter
from merge_studio.merge_modes import (
    INTERP_ADD_DIFFERENCE,
    INTERP_MULTI_SUM,
    INTERP_NO_INTERPOLATION,
    INTERP_WEIGHTED_SUM,
)

BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32
DIT, QWEN = "model.diffusion_model.", "text_encoders.qwen3_06b.transformer."
ADAPTER = "llm_adapter.blocks.1.proj.weight"


def filled(value, dtype=BF16):
    return torch.full((2, 2), float(value), dtype=dtype)


def checkpoint(value, blocks=2, dtype=BF16):
    """Every weight of a tiny Anima set to one value, so a blend reads off."""
    sd = {f"{DIT}blocks.{i}.proj.weight": filled(value, dtype) for i in range(blocks)}
    sd |= {f"{DIT}llm_adapter.blocks.{i}.proj.weight": filled(value, dtype) for i in range(2)}
    sd[f"{DIT}x_embedder.weight"] = filled(value, dtype)
    sd[f"{QWEN}model.norm.weight"] = filled(value, dtype)
    return sd


def tree(sd):
    """Modules shaped after the names of a state dict. ModuleDicts, because a
    block list has a length and the merge asks for it."""
    root = nn.ModuleDict()
    for key, value in sd.items():
        *path, leaf = key.split(".")
        module = root
        for part in path:
            if part not in module._modules:
                module.add_module(part, nn.ModuleDict())
            module = module._modules[part]
        module.register_parameter(leaf, nn.Parameter(value.clone(), requires_grad=False))
    return root


def under(sd, prefix):
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


class Config:
    def process_unet_state_dict_for_saving(self, sd):
        return {DIT + k: v for k, v in sd.items()}

    def process_clip_state_dict_for_saving(self, sd):
        return {f"text_encoders.{k}": v for k, v in sd.items()}


def load(path, additional_state_dicts=None):
    """forge_loader for these files: the adapter goes into the text encoder,
    which is held in FP16 unless the file is BF16, and FP32 stays for the
    diffusion model."""
    sd = load_file(path)
    dit, qwen = under(sd, DIT), under(sd, "text_encoders.")
    dtype = next(iter(dit.values())).dtype
    for key in [k for k in dit if k.startswith("llm_adapter.")]:
        qwen[f"qwen3_06b.transformer.{key}"] = dit.pop(key)
    qwen = {k: v.to(BF16 if dtype == BF16 else F16) for k, v in qwen.items()}
    return types.SimpleNamespace(
        model_config=Config(),
        forge_objects=types.SimpleNamespace(
            unet=types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=tree(dit))),
            clip=types.SimpleNamespace(cond_stage_model=tree(qwen)),
            vae=None,
        ),
    )


def import_checkpoint_merge():
    """The real module, on stand-ins for Forge's own, leaving no trace."""
    forge = {
        name: mock.MagicMock(name=name)
        for name in (
            "backend", "backend.args", "backend.loader", "backend.operations_mixed_precision",
            "backend.quant_ops", "backend.state_dict", "modules",
        )
    }
    forge["backend.quant_ops"].QuantizedTensor = type("QuantizedTensor", (), {})
    ours = ("checkpoint_merge", "lora_bake", "quant_utils")
    kept = {n: merge_studio.__dict__.get(n) for n in ours}
    with mock.patch.dict(sys.modules, forge):
        for name in ours:
            sys.modules.pop(f"merge_studio.{name}", None)
        module = importlib.import_module("merge_studio.checkpoint_merge")
    for name, value in kept.items():
        if value is None:
            merge_studio.__dict__.pop(name, None)
        else:
            setattr(merge_studio, name, value)
    return module


class AdapterMergeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.merge = import_checkpoint_merge()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        for name, value in (
            ("forge_loader", load),
            ("live_state_dict", lambda m: dict(m.state_dict())),
            ("_checkpoint_info", self.info),
            ("_pick_device", lambda *a: (torch.device("cpu"), "test")),
            ("detect_incompatible_engine", lambda engine: None),
        ):
            patcher = mock.patch.object(self.merge, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        anima = mock.patch.object(self.merge.anima_remap, "is_anima_engine", lambda engine: True)
        anima.start()
        self.addCleanup(anima.stop)

    def info(self, name):
        return types.SimpleNamespace(
            filename=os.path.join(self.dir, f"{name}.safetensors"), name=name, metadata={},
            sha256=name, hash=name, calculate_shorthash=lambda: None,
        )

    def run_merge(self, models, interp=INTERP_WEIGHTED_SUM, multiplier=0.5, **kwargs):
        for name, sd in models.items():
            save_file(sd, self.info(name).filename)
        names = [*models, None, None][:3]
        output = os.path.join(self.dir, "out.safetensors")
        saved = {}

        def save(sd, path, metadata=None):
            saved.update(sd)
            self.recipe = json.loads(metadata["sd_merge_recipe"])

        with mock.patch.object(self.merge, "save_checkpoint_file", save):
            self.result = self.merge.merge_checkpoints(*names, interp, multiplier, output, **kwargs)
        return saved

    def value(self, saved, key):
        tensor = saved[key]
        self.assertTrue(torch.all(tensor == tensor.flatten()[0]), key)
        return tensor.flatten()[0].item()

    def test_a_unet_only_save_blends_it_like_the_diffusion_model(self):
        saved = self.run_merge({"a": checkpoint(1), "b": checkpoint(3)})
        self.assertEqual(2.0, self.value(saved, f"{DIT}blocks.0.proj.weight"))
        self.assertEqual(2.0, self.value(saved, DIT + ADAPTER))
        self.assertEqual(2, self.result["merged"]["llm_adapter"])
        self.assertEqual([], self.result["skipped"]["llm_adapter"])
        self.assertEqual("merged", self.recipe["llm_adapter"])

    def test_the_text_encoder_is_not_merged_or_written_with_it(self):
        saved = self.run_merge({"a": checkpoint(1), "b": checkpoint(3)})
        self.assertEqual([], [k for k in saved if k.startswith("text_encoders.")])
        self.assertEqual(0, self.result["merged"]["clip"])

    def test_a_full_save_blends_it_once_and_gives_the_same_adapter(self):
        # 0.25 twice would be 1.875, not 1.5.
        models = {"a": checkpoint(1), "b": checkpoint(3)}
        full = self.run_merge(models, multiplier=0.25, save_mode="full")
        self.assertEqual(1.5, self.value(full, DIT + ADAPTER))
        self.assertEqual(1.5, self.value(full, f"{QWEN}model.norm.weight"))
        self.assertEqual(1, self.result["merged"]["clip"])
        unet_only = self.run_merge(models, multiplier=0.25)
        self.assertEqual(1.5, self.value(unet_only, DIT + ADAPTER))

    def test_model_c_is_read(self):
        saved = self.run_merge(
            {"a": checkpoint(1), "b": checkpoint(5), "c": checkpoint(3)}, INTERP_ADD_DIFFERENCE
        )
        self.assertEqual(2.0, self.value(saved, DIT + ADAPTER))

    def test_it_takes_the_base_of_the_per_block_rules_not_a_block_rule(self):
        saved = self.run_merge(
            {"a": checkpoint(1), "b": checkpoint(3)}, multiplier=0.5, block_weights="L00-L01:0"
        )
        self.assertEqual(1.0, self.value(saved, f"{DIT}blocks.1.proj.weight"))
        self.assertEqual(2.0, self.value(saved, f"{DIT}x_embedder.weight"))
        self.assertEqual(2.0, self.value(saved, DIT + ADAPTER))

    def test_its_blocks_are_not_renumbered_across_generations(self):
        b = checkpoint(3, blocks=28)
        b[f"{DIT}llm_adapter.blocks.0.proj.weight"] = filled(5)
        saved = self.run_merge({"a": checkpoint(1, blocks=52), "b": b})
        self.assertEqual(3.0, self.value(saved, f"{DIT}llm_adapter.blocks.0.proj.weight"))
        self.assertEqual(2.0, self.value(saved, DIT + ADAPTER))
        self.assertEqual(28, self.result["anima_remap"]["from_blocks"])

    def test_every_model_of_a_multi_sum_counts(self):
        saved = self.run_merge(
            {"a": checkpoint(1), "b": checkpoint(3), "c": checkpoint(8)}, INTERP_MULTI_SUM,
            extra_models=[("c", 1.0)],
        )
        self.assertAlmostEqual(4.0, self.value(saved, DIT + ADAPTER), delta=0.05)
        self.assertEqual(
            self.value(saved, f"{DIT}blocks.0.proj.weight"), self.value(saved, DIT + ADAPTER)
        )

    def test_fp32_keeps_what_the_text_encoder_dtype_rounds_away(self):
        # 1 + 2^-12 is 1 in both BF16 and FP16.
        small = 2.0 ** -12
        saved = self.run_merge(
            {"a": checkpoint(1, dtype=F32), "b": checkpoint(1 + 2 * small, dtype=F32)},
            merge_precision="fp32", output_format="fp32",
        )
        self.assertEqual(F32, saved[DIT + ADAPTER].dtype)
        self.assertEqual(1 + small, self.value(saved, f"{DIT}blocks.0.proj.weight"))
        self.assertEqual(1 + small, self.value(saved, DIT + ADAPTER))

    def test_fp32_blends_bf16_models_in_float32(self):
        step = 2.0 ** -7
        saved = self.run_merge(
            {"a": checkpoint(1), "b": checkpoint(1 + step)}, multiplier=0.25,
            merge_precision="fp32", output_format="fp32",
        )
        self.assertEqual(1 + step / 4, self.value(saved, DIT + ADAPTER))

    def test_no_interpolation_keeps_a_and_claims_nothing(self):
        saved = self.run_merge({"a": checkpoint(1)}, INTERP_NO_INTERPOLATION)
        self.assertEqual(1.0, self.value(saved, DIT + ADAPTER))
        self.assertEqual(0, self.result["merged"]["llm_adapter"])
        self.assertNotIn("llm_adapter", self.recipe)

    def test_a_model_without_one_says_nothing_about_it(self):
        models = {
            name: {k: v for k, v in checkpoint(value).items() if "llm_adapter" not in k}
            for name, value in (("a", 1), ("b", 3))
        }
        saved = self.run_merge(models)
        self.assertEqual(2.0, self.value(saved, f"{DIT}blocks.0.proj.weight"))
        self.assertNotIn("llm_adapter", self.recipe)


class AdapterHelperTests(unittest.TestCase):
    def test_it_is_found_wherever_forge_puts_it(self):
        encoder = tree({f"qwen3_06b.transformer.{ADAPTER}": filled(1), "qwen3_06b.norm.weight": filled(1)})
        name, adapter = find_adapter(encoder)
        self.assertEqual("qwen3_06b.transformer.llm_adapter", name)
        self.assertIs(encoder.get_submodule(name), adapter)
        self.assertEqual(("", None), find_adapter(tree({"model.norm.weight": filled(1)})))
        self.assertEqual(("", None), find_adapter(None))

    def test_leaving_it_out_keeps_names_that_only_start_alike(self):
        names = ["", "llm_adapter", "llm_adapter.blocks.0", "llm_adapter_norm", "model"]
        self.assertEqual(["", "llm_adapter_norm", "model"], without_adapter(names, "llm_adapter"))
        self.assertEqual(names, without_adapter(names, ""))

    def test_only_rounded_tensors_are_read_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.safetensors")
            exact = filled(1 + 2.0 ** -12, F32)
            save_file({f"net.llm_adapter.{k}.weight": v for k, v in {
                "rounded": exact, "same": filled(2), "quantized": torch.ones(2, 2, dtype=torch.int8),
                "reshaped": torch.ones(3, 3),
            }.items()}, path)
            adapter = tree({
                "rounded.weight": filled(1, F16), "same.weight": filled(7),
                "quantized.weight": filled(7), "reshaped.weight": filled(7),
            })
            self.assertEqual(1, restore_source_precision(adapter, path))
            self.assertTrue(torch.equal(exact, adapter.rounded.weight.data))
            for name in ("same", "quantized", "reshaped"):
                self.assertTrue(torch.equal(filled(7), getattr(adapter, name).weight.data), name)
        self.assertEqual(0, restore_source_precision(adapter, "model.gguf"))
        self.assertEqual(0, restore_source_precision(None, path))


if __name__ == "__main__":
    unittest.main()
