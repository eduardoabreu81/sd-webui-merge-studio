"""Every file Merge Studio writes says which architecture it is.

The Inspector already named MOSS, Krea, Qwen-Image 2.1 and the rest through
Forge's own detector, but nothing it saved carried that name: an extracted
MOSS LoRA recorded `architecture: unknown`, and merged, baked and quantized
checkpoints recorded nothing at all. These tests pin the fields written and
their round trip through the LoRA reader.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from safetensors_helpers import write_safetensors_header


def moss_blocks(count=2, dim=64, dtype="BF16"):
    """Enough of a MOSS-Image DiT for the detector's two marker keys."""
    tensors = {"shared_block_modulation.weight": (dtype, (dim * 6, dim))}
    for i in range(count):
        tensors[f"layers.{i}.proj.qkv.weight"] = (dtype, (dim * 3, dim))
        tensors[f"layers.{i}.proj.ffn_up_gate.weight"] = (dtype, (dim * 4, dim))
        tensors[f"layers.{i}.norm1.weight"] = (dtype, (dim,))
    return tensors


def krea_blocks(count=2, dim=64, dtype="BF16"):
    tensors = {"txtfusion.projector.weight": (dtype, (dim, dim))}
    for i in range(count):
        tensors[f"layers.{i}.proj.qkv.weight"] = (dtype, (dim * 3, dim))
    return tensors


def fake_detector(state_dict):
    """Stands in for `huggingface_guess.guess`, keyed on the same marker keys."""
    keys = list(state_dict)
    if any(k.endswith("shared_block_modulation.weight") for k in keys):
        return type("MOSSImage", (), {"huggingface_repo": "OpenMOSS-Team/MOSS-Image-SFT"})()
    if any(k.endswith("txtfusion.projector.weight") for k in keys):
        return type("Krea2", (), {"huggingface_repo": "krea/Krea-2-Raw"})()
    raise ModuleNotFoundError("Failed to recognize model...")


def with_detector():
    return mock.patch("merge_studio.architecture_guess._load_guesser", return_value=fake_detector)


class TablesAgreeTests(unittest.TestCase):
    def test_every_detector_class_has_a_modelspec_id(self):
        from merge_studio.architecture_guess import _DETECTOR_LABELS, MODELSPEC_ARCHITECTURES

        self.assertEqual(set(_DETECTOR_LABELS), set(MODELSPEC_ARCHITECTURES))

    def test_extension_architectures_are_named(self):
        # The classes each Forge Neo extension appends to the model list.
        from merge_studio.architecture_guess import _DETECTOR_LABELS

        for name in ("Flux3", "MossImage", "Iris", "IrisZ", "Fibo2", "Idol", "MiniMaxH3",
                     "PJiT", "PAN2", "LTXAV", "MingImage", "SenseNova"):
            self.assertIn(name, _DETECTOR_LABELS)

    def test_each_label_has_its_own_family(self):
        # Two architectures sharing a family would pass the merge's
        # compatibility check against each other.
        from merge_studio.architecture_guess import _DETECTOR_LABELS
        from merge_studio.checkpoint_inspector import get_model_family

        for name in ("Idol", "MiniMaxH3", "PJiT", "PAN2", "LTXAV", "MingImage", "SenseNova"):
            self.assertNotEqual(get_model_family(_DETECTOR_LABELS[name]), "other", name)

    def test_written_ids_read_back_as_the_same_lora_label(self):
        from merge_studio import lora_arch

        for label, (_, spec) in lora_arch.LABEL_ARCHITECTURES.items():
            self.assertEqual(lora_arch._from_metadata({"modelspec.architecture": spec}), label, spec)


class ArchitectureMetadataTests(unittest.TestCase):
    def test_a_detected_file_gets_both_fields(self):
        from merge_studio.architecture_guess import architecture_metadata, guess_architecture

        guess = guess_architecture(
            {k: {"dtype": d, "shape": list(s)} for k, (d, s) in moss_blocks().items()},
            fallback="",
            guesser=fake_detector,
        )
        self.assertEqual(
            architecture_metadata(guess),
            {"architecture": "MOSS-Image (DiT)", "modelspec.architecture": "moss-image"},
        )

    def test_nothing_is_written_when_the_detector_did_not_name_it(self):
        from merge_studio.architecture_guess import architecture_metadata, guess_architecture

        guess = guess_architecture({"x.weight": {"dtype": "BF16", "shape": [2, 2]}}, fallback="DiT", guesser=fake_detector)
        self.assertEqual(architecture_metadata(guess), {})

    def test_an_unreadable_file_gives_nothing(self):
        from merge_studio.architecture_guess import architecture_metadata_for_file

        self.assertEqual(architecture_metadata_for_file("does-not-exist.safetensors"), {})


class ExtractionNamesTheArchitectureTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def write(self, name, tensors):
        return write_safetensors_header(self.tmp / name, tensors)

    def test_a_moss_extraction_records_moss(self):
        from merge_studio.lora_extract import extraction_metadata, plan_extraction

        base = self.write("moss_image_base_bf16.safetensors", moss_blocks())
        tuned = self.write("juggernaut_moss_v1_bf16.safetensors", moss_blocks())
        with with_detector():
            plan = plan_extraction(base, tuned, rank=8)

        self.assertTrue(plan.ok, plan.refusals)
        metadata = extraction_metadata(plan)
        self.assertEqual(metadata["architecture"], "MOSS-Image (DiT)")
        self.assertEqual(metadata["modelspec.architecture"], "moss-image")

    def test_the_preview_shows_the_name_not_unknown(self):
        from merge_studio.lora_extract import format_extraction_preview_html, plan_extraction

        base = self.write("a.safetensors", moss_blocks())
        tuned = self.write("b.safetensors", moss_blocks())
        with with_detector():
            html = format_extraction_preview_html(plan_extraction(base, tuned, rank=8))

        self.assertIn("MOSS-Image (DiT)", html)
        self.assertNotIn(">unknown<", html)

    def test_two_detected_families_are_refused(self):
        from merge_studio.lora_extract import plan_extraction

        moss = self.write("moss.safetensors", moss_blocks())
        krea = self.write("krea.safetensors", krea_blocks())
        with with_detector():
            plan = plan_extraction(moss, krea, rank=8)

        self.assertFalse(plan.ok)
        self.assertTrue(any("MOSS-Image" in r and "Krea 2" in r for r in plan.refusals), plan.refusals)

    def test_without_the_detector_the_id_is_still_written(self):
        # Outside Forge there is no detector; the file keeps the old field.
        from merge_studio.lora_extract import extraction_metadata, plan_extraction

        base = self.write("a.safetensors", moss_blocks())
        tuned = self.write("b.safetensors", moss_blocks())
        plan = plan_extraction(base, tuned, rank=8)

        metadata = extraction_metadata(plan)
        self.assertEqual(metadata["architecture"], "unknown")
        self.assertNotIn("modelspec.architecture", metadata)


class MergedLoraNamesTheArchitectureTests(unittest.TestCase):
    def test_sources_agreeing_on_one_family_name_it(self):
        from merge_studio import lora_arch

        self.assertEqual(
            lora_arch.architecture_metadata({"moss"}),
            {"architecture": "MOSS-Image", "modelspec.architecture": "moss-image"},
        )

    def test_mixed_or_unknown_sources_name_nothing(self):
        from merge_studio import lora_arch

        self.assertEqual(lora_arch.architecture_metadata({"moss", "krea"}), {})
        self.assertEqual(lora_arch.architecture_metadata(set()), {})
        self.assertEqual(lora_arch.architecture_metadata(None), {})


class ExtractionCardTests(unittest.TestCase):
    def test_the_inspector_card_says_what_it_is_a_difference_of(self):
        from merge_studio.aux_inspector import _extraction_info

        info = _extraction_info({
            "format": "delta-lora",
            "mode": "svd",
            "architecture": "MOSS-Image (DiT)",
            "base_model": "moss_image_base_bf16.safetensors",
            "target_model": "juggernaut_moss_v1_bf16.safetensors",
        })
        self.assertEqual(info["architecture"], "MOSS-Image (DiT)")
        self.assertEqual(info["base_model"], "moss_image_base_bf16.safetensors")
        self.assertEqual(info["target_model"], "juggernaut_moss_v1_bf16.safetensors")


if __name__ == "__main__":
    unittest.main()
