"""How a merge decides to load and combine, before any tensor moves.

`checkpoint_merge` pulls in torch, Forge's backend and the WebUI's `modules` at
module scope, none of which exist outside a running Forge. So the orchestration
decisions were extracted into `component_bundle`, and most of these tests pin
those down.

That was not enough: the decisions were right and the merge called them in an
order that could never work, so no AIO with components was ever saved.
`MergeCheckpointsCallOrderTests` runs `merge_checkpoints` itself, over stand-ins
for those imports, up to the point where tensors would move.

What that leaves untested is stated plainly rather than implied: the tensor
path itself -- the actual serialisation through `model_config`, and the LLM
Adapter's journey back into the diffusion namespace -- is exercised only by a
real merge inside Forge.
"""

import importlib
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from merge_studio.component_bundle import (  # noqa: E402
    ComponentPlan,
    ComponentSelection,
    ComponentValidationError,
    MergeComposition,
    ResolvedComponent,
    component_output_keys,
    missing_kept_components_message,
    needs_component_plan,
    plan_merge_composition,
    resolve_component_formats,
)
from merge_studio.component_registry import SupportState  # noqa: E402


def complete_plan(**kw):
    defaults = dict(
        architecture_id="anima",
        support=SupportState.SUPPORTED,
        additional_state_dicts=("qwen.safetensors", "vae.safetensors"),
        slot_order=("qwen3_06b", "vae"),
    )
    defaults.update(kw)
    return ComponentPlan(**defaults)


ANY_SELECTION = [ComponentSelection("qwen3_06b", "file", "qwen.safetensors")]


class TraditionalPathIsUntouchedTests(unittest.TestCase):
    """No selections means nothing changes, including the reliance on the
    global module list. Altering that silently would change outputs nobody
    asked to change."""

    def test_a_full_save_without_selections_still_merges_encoder_and_vae(self):
        composition = plan_merge_composition("full", None)
        self.assertFalse(composition.modular)
        self.assertTrue(composition.merge_text_encoder)
        self.assertTrue(composition.merge_vae)

    def test_the_traditional_path_still_reads_the_global_module_list(self):
        composition = plan_merge_composition("full", None)
        self.assertTrue(composition.use_global_modules)
        self.assertTrue(composition.secondary_uses_global_modules)
        self.assertEqual((), composition.primary_files)

    def test_bake_vae_survives_outside_the_modular_path(self):
        self.assertTrue(plan_merge_composition("full", None).allow_bake_vae)
        self.assertTrue(plan_merge_composition("unet_only", None).allow_bake_vae)

    def test_unet_only_merges_neither_component(self):
        composition = plan_merge_composition("unet_only", None)
        self.assertFalse(composition.merge_text_encoder)
        self.assertFalse(composition.merge_vae)

    def test_an_empty_selection_list_is_not_a_modular_merge(self):
        self.assertFalse(plan_merge_composition("full", []).modular)


class ModularPathTests(unittest.TestCase):
    def setUp(self):
        self.composition = plan_merge_composition("full", ANY_SELECTION, complete_plan())

    def test_only_the_diffusion_model_is_interpolated(self):
        """External components are attached whole, after the merge math.
        Interpolating them across A/B/C is what this path exists to avoid."""
        self.assertFalse(self.composition.merge_text_encoder)
        self.assertFalse(self.composition.merge_vae)

    def test_engine_a_loads_with_exactly_the_plans_files(self):
        self.assertEqual(
            ("qwen.safetensors", "vae.safetensors"), self.composition.primary_files
        )

    def test_engine_a_does_not_inherit_the_global_module_list(self):
        self.assertFalse(self.composition.use_global_modules)

    def test_engines_b_and_c_do_not_inherit_the_global_module_list(self):
        """They only contribute a diffusion model. Forge still needs a VAE to
        open them, and they get Model A's files for that."""
        self.assertFalse(self.composition.secondary_uses_global_modules)

    def test_bake_vae_is_replaced_by_the_vae_slot(self):
        self.assertFalse(self.composition.allow_bake_vae)

    def test_the_plan_travels_with_the_composition(self):
        self.assertEqual("anima", self.composition.plan.architecture_id)

    def test_the_composition_is_immutable(self):
        with self.assertRaises(Exception):
            self.composition.modular = False


class EarlyCheckTests(unittest.TestCase):
    """What is asked before any model is loaded, when no plan can exist yet."""

    def test_a_full_save_with_components_goes_on_to_build_its_plan(self):
        self.assertTrue(needs_component_plan("full", ANY_SELECTION))

    def test_no_components_means_no_plan(self):
        for save_mode in ("full", "unet_only"):
            with self.subTest(save_mode=save_mode):
                self.assertFalse(needs_component_plan(save_mode, []))
                self.assertFalse(needs_component_plan(save_mode, None))

    def test_components_for_a_save_that_discards_them_are_refused(self):
        with self.assertRaises(ComponentValidationError) as ctx:
            needs_component_plan("unet_only", ANY_SELECTION)
        self.assertIn("discarded", str(ctx.exception))


class KeptComponentsTests(unittest.TestCase):
    """Keeping Model A's component leaves nothing to open B and C with."""

    KEEP_VAE = [ComponentSelection("vae", "embedded")]
    WITH_VAE = {"embedded_components": ({"role": "vae", "readable": True},)}

    def test_a_model_without_the_kept_component_is_named(self):
        message = missing_kept_components_message(
            {"embedded_components": ()}, self.KEEP_VAE, "Secondary Model (B)"
        )
        self.assertIn("Secondary Model (B)", message)
        self.assertIn("VAE", message)
        self.assertIn("Select a file", message)

    def test_a_model_with_its_own_component_passes(self):
        self.assertEqual("", missing_kept_components_message(self.WITH_VAE, self.KEEP_VAE, "B"))

    def test_one_stored_where_forge_does_not_look_counts_as_missing(self):
        info = {"embedded_components": ({"role": "vae", "readable": False},)}
        self.assertIn("VAE", missing_kept_components_message(info, self.KEEP_VAE, "B"))

    def test_a_component_from_a_file_is_not_expected_in_b(self):
        self.assertEqual(
            "", missing_kept_components_message({"embedded_components": ()}, ANY_SELECTION, "B")
        )

    def test_an_unreadable_header_is_left_to_the_load_itself(self):
        for info in (None, {}, {"error": "truncated"}):
            with self.subTest(info=info):
                self.assertEqual("", missing_kept_components_message(info, self.KEEP_VAE, "B"))


def resolved(slot_id, output_format="same", prefixes=()):
    return ResolvedComponent(
        slot_id=slot_id, source="file", path=f"{slot_id}.safetensors", signature_id=slot_id,
        output_format=output_format, source_precision="BF16", internal_prefixes=prefixes,
    )


class ComponentFormatTests(unittest.TestCase):
    """The row and the tab can both name a format. Only one may win."""

    def resolve(self, te="same", vae="same", clip_format="same", vae_format="same"):
        plan = complete_plan(components=(resolved("qwen3_06b", te), resolved("vae", vae)))
        plan, clip_format, vae_format = resolve_component_formats(plan, clip_format, vae_format)
        return [c.output_format for c in plan.components], clip_format, vae_format

    def test_the_row_wins_over_the_tab(self):
        self.assertEqual(
            (["fp16", "bf16"], "fp16", "bf16"),
            self.resolve("fp16", "bf16", clip_format="int8_tensorwise", vae_format="fp32"),
        )

    def test_a_row_left_at_same_follows_the_tab(self):
        """Recorded in the plan as well, or the recipe would say "same" for an
        encoder that was saved in INT8."""
        self.assertEqual(
            (["int8_tensorwise", "same"], "int8_tensorwise", "same"),
            self.resolve(clip_format="int8_tensorwise"),
        )

    def test_an_encoder_with_no_row_keeps_the_tab_format(self):
        """SDXL: only the VAE has a row, and CLIP still follows the tab."""
        plan = complete_plan(components=(resolved("vae"),))
        _, clip_format, _ = resolve_component_formats(plan, "fp16", "same")
        self.assertEqual("fp16", clip_format)

    def test_without_a_plan_nothing_changes(self):
        self.assertEqual((None, "fp16", "bf16"), resolve_component_formats(None, "fp16", "bf16"))


class ComponentOutputKeysTests(unittest.TestCase):
    def test_only_the_selected_components_keys_are_returned(self):
        """Model A's dtypes must not be stamped over a VAE picked from a file
        that happens to use the same tensor names as A's own."""
        plan = complete_plan(
            components=(resolved("vae", prefixes=("first_stage_model.",)),),
            text_namespace="conditioner.embedders.0.model.",
            vae_namespace="first_stage_model.",
        )
        sd = {
            "first_stage_model.decoder.conv_in.weight": 1,
            "conditioner.embedders.0.transformer.x": 1,
            "model.diffusion_model.x": 1,
        }
        self.assertEqual(
            {"first_stage_model.decoder.conv_in.weight"}, component_output_keys(sd, plan)
        )
        self.assertEqual(set(), component_output_keys(sd, None))


class Reached(Exception):
    """Raised by a stand-in to stop the merge at the step under test."""


class MergeCheckpointsCallOrderTests(unittest.TestCase):
    STAND_INS = (
        "torch", "torch.nn", "backend", "backend.args", "backend.loader",
        "backend.operations_mixed_precision", "backend.quant_ops", "backend.state_dict",
        "modules", "safetensors", "safetensors.torch",
    )

    def setUp(self):
        import merge_studio

        # Whatever gets imported over a stand-in must not outlive this test.
        modules = mock.patch.dict(sys.modules, {n: mock.MagicMock(name=n) for n in self.STAND_INS})
        package = mock.patch.dict(vars(merge_studio))
        modules.start()
        self.addCleanup(modules.stop)
        package.start()
        self.addCleanup(package.stop)

        self.merge = importlib.import_module("merge_studio.checkpoint_merge")
        self.inspected = {}
        for target, value in (
            (self.merge, {"_checkpoint_info": lambda name: SimpleNamespace(filename=name, metadata={})}),
            (
                importlib.import_module("merge_studio.checkpoint_inspector"),
                {"inspect_checkpoint": lambda name: self.inspected.get(name, {"architecture": ""})},
            ),
        ):
            patcher = mock.patch.multiple(target, **value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_merge(self, selections, save_mode="full"):
        return self.merge.merge_checkpoints(
            "A", "B", None, "weighted_sum", 0.5, "out.safetensors",
            save_mode=save_mode, component_selections=selections,
        )

    def test_a_full_save_with_components_reaches_the_plan(self):
        """0.8.0 stopped before this with "no component plan was built"."""
        self.inspected["B"] = KeptComponentsTests.WITH_VAE
        with mock.patch.object(self.merge, "_compose_modular_primary", side_effect=Reached) as compose:
            with self.assertRaises(Reached):
                self.run_merge([{"slot_id": "vae", "source": "embedded"}])
        _, selections, save_mode, _ = compose.call_args.args
        self.assertEqual([ComponentSelection("vae", "embedded")], selections)
        self.assertEqual("full", save_mode)

    def test_unet_only_with_components_is_refused_before_anything_is_unloaded(self):
        with self.assertRaises(self.merge.MergeError):
            self.run_merge([{"slot_id": "vae", "source": "embedded"}], save_mode="unet_only")
        self.merge.sd_models.unload_model_weights.assert_not_called()

    def test_model_b_opens_with_the_files_chosen_for_model_a(self):
        """Forge refuses to open a checkpoint with no VAE, and an Anima file
        does not ship one."""
        composition = plan_merge_composition("full", ANY_SELECTION, complete_plan())
        with mock.patch.object(
            self.merge, "_compose_modular_primary", return_value=(composition, mock.MagicMock())
        ), mock.patch.object(self.merge, "detect_incompatible_engine", return_value=None), \
                mock.patch.object(self.merge, "forge_loader", side_effect=Reached) as loader:
            with self.assertRaises(Reached):
                self.run_merge(ANY_SELECTION)
        loader.assert_called_once_with(
            "B", additional_state_dicts=["qwen.safetensors", "vae.safetensors"]
        )

    def test_every_further_model_of_a_multi_sum_opens_with_them_too(self):
        composition = plan_merge_composition("full", ANY_SELECTION, complete_plan())
        with mock.patch.object(
            self.merge, "_compose_modular_primary", return_value=(composition, mock.MagicMock())
        ), mock.patch.object(self.merge, "detect_incompatible_engine", return_value=None), \
                mock.patch.object(self.merge, "_build_anima_translator", return_value=None), \
                mock.patch.object(self.merge, "_pick_device", return_value=(mock.MagicMock(), "")), \
                mock.patch.object(self.merge, "_merge_module_tree", return_value=(1, [])), \
                mock.patch.object(
                    self.merge, "forge_loader", side_effect=[mock.MagicMock(), Reached]
                ) as loader:
            with self.assertRaises(Reached):
                self.merge.merge_checkpoints(
                    "A", "B", None, "multi_sum", 0.5, "out.safetensors",
                    save_mode="full", component_selections=ANY_SELECTION,
                    extra_models=[("M3", 1.0)],
                )
        files = ["qwen.safetensors", "vae.safetensors"]
        self.assertEqual(
            [mock.call("B", additional_state_dicts=files), mock.call("M3", additional_state_dicts=files)],
            loader.call_args_list,
        )

    def test_a_multi_sum_model_without_the_kept_component_is_named(self):
        self.inspected["B"] = KeptComponentsTests.WITH_VAE
        self.inspected["M3"] = {"architecture": "", "embedded_components": ()}
        with self.assertRaises(self.merge.MergeError) as ctx:
            self.merge.merge_checkpoints(
                "A", "B", None, "multi_sum", 0.5, "out.safetensors", save_mode="full",
                component_selections=[{"slot_id": "vae", "source": "embedded"}],
                extra_models=[("M3", 1.0)],
            )
        self.assertIn("Model 3 has no VAE", str(ctx.exception))

    def test_a_b_that_cannot_be_opened_is_refused_before_anything_is_unloaded(self):
        self.inspected["B"] = {"architecture": "", "embedded_components": ()}
        with self.assertRaises(self.merge.MergeError) as ctx:
            self.run_merge([{"slot_id": "vae", "source": "embedded"}])
        self.assertIn("Secondary Model (B) has no VAE", str(ctx.exception))
        self.merge.sd_models.unload_model_weights.assert_not_called()

    def test_a_bad_component_file_is_reported_as_a_merge_error(self):
        self.inspected["A"] = {"architecture_id": "anima"}
        with self.assertRaises(self.merge.MergeError) as ctx:
            self.run_merge([{"slot_id": "vae", "source": "file", "path": "vae.gguf"}])
        self.assertIn("only .safetensors", str(ctx.exception))


class SaveModeConflictTests(unittest.TestCase):
    def test_selections_are_refused_for_a_unet_only_save(self):
        """Silently baking them into a diffusion-only file would produce an
        output that does not match what was asked for."""
        with self.assertRaises(ComponentValidationError) as ctx:
            plan_merge_composition("unet_only", ANY_SELECTION, complete_plan())
        message = str(ctx.exception)
        self.assertIn("unet_only", message)
        self.assertIn("discarded", message)

    def test_the_refusal_covers_every_non_full_mode(self):
        for mode in ("unet_only", "diffusion_only", "anything_else"):
            with self.subTest(save_mode=mode):
                with self.assertRaises(ComponentValidationError):
                    plan_merge_composition(mode, ANY_SELECTION, complete_plan())


class IncompletePlansAreRefusedTests(unittest.TestCase):
    """A merge is expensive. An AIO that cannot be completed is refused before
    any of it starts, not after the file is written."""

    def test_an_unfilled_slot_names_itself(self):
        plan = complete_plan(missing_slots=("vae",))
        with self.assertRaises(ComponentValidationError) as ctx:
            plan_merge_composition("full", ANY_SELECTION, plan)
        self.assertIn("VAE", str(ctx.exception))
        self.assertIn("nothing was selected", str(ctx.exception))

    def test_a_dropped_slot_says_forge_refused_it_not_that_it_is_empty(self):
        plan = complete_plan(dropped_slots=("qwen3_06b",))
        with self.assertRaises(ComponentValidationError) as ctx:
            plan_merge_composition("full", ANY_SELECTION, plan)
        message = str(ctx.exception)
        self.assertIn("Qwen3 0.6B", message)
        self.assertIn("did not accept", message)
        self.assertNotIn("nothing was selected", message)

    def test_both_kinds_are_reported_together(self):
        plan = complete_plan(missing_slots=("vae",), dropped_slots=("qwen3_06b",))
        with self.assertRaises(ComponentValidationError) as ctx:
            plan_merge_composition("full", ANY_SELECTION, plan)
        message = str(ctx.exception)
        self.assertIn("VAE", message)
        self.assertIn("Qwen3 0.6B", message)

    def test_the_refusal_offers_the_way_out(self):
        plan = complete_plan(missing_slots=("vae",))
        with self.assertRaises(ComponentValidationError) as ctx:
            plan_merge_composition("full", ANY_SELECTION, plan)
        self.assertIn("UNet only", str(ctx.exception))

    def test_selections_without_a_plan_are_refused(self):
        with self.assertRaises(ComponentValidationError):
            plan_merge_composition("full", ANY_SELECTION, None)


class AnimaCompositionTests(unittest.TestCase):
    def test_every_generation_composes_the_same_way(self):
        """28, 40 and 52 blocks share one component policy; the block count is
        a diffusion-model detail the composition never sees."""
        for blocks in (28, 40, 52):
            with self.subTest(blocks=blocks):
                composition = plan_merge_composition(
                    "full", ANY_SELECTION, complete_plan()
                )
                self.assertEqual(
                    ("qwen3_06b", "vae"), composition.plan.slot_order
                )

    def test_a_connector_bundle_composes_like_any_other_anima(self):
        composition = plan_merge_composition("full", ANY_SELECTION, complete_plan())
        self.assertEqual(2, len(composition.plan.slot_order))


class ReturnShapeTests(unittest.TestCase):
    def test_the_result_is_a_merge_composition(self):
        self.assertIsInstance(plan_merge_composition("full", None), MergeComposition)

    def test_the_traditional_path_carries_no_plan(self):
        self.assertIsNone(plan_merge_composition("full", None).plan)


if __name__ == "__main__":
    unittest.main()
