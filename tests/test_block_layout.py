"""Per-block weights on models whose blocks are not Anima's.

The names below are the ones in real files: a Krea 2 checkpoint (28 blocks and
a text fusion stage) and an SDXL one (nine input blocks, a middle, nine output).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from merge_studio import block_layout
from merge_studio.block_layout import block_position, layout_from_keys, parse_tag
from merge_studio.elemental_weights import (
    editor_problems,
    format_weight_editor_html,
    format_weight_profile_html,
    overlaps,
    parse_weight_spec,
    resolve_weight,
    spec_with_base,
    validate_spec,
    weight_profile,
)

ROOT = "model.diffusion_model."


def krea2_keys(root=ROOT):
    parts = [
        "attn.gate.weight", "attn.qknorm.qnorm.scale", "attn.wk.weight", "attn.wo.weight",
        "attn.wq.weight", "attn.wv.weight", "mlp.down.weight", "mlp.gate.weight",
        "mlp.up.weight", "mod.lin", "postnorm.scale", "prenorm.scale",
    ]
    keys = [f"{root}blocks.{i}.{p}" for i in range(28) for p in parts]
    for stage in ("layerwise_blocks", "refiner_blocks"):
        keys += [f"{root}txtfusion.{stage}.{i}.{p}" for i in range(2) for p in parts if p != "mod.lin"]
    return keys + [
        f"{root}txtfusion.projector.weight", f"{root}first.weight", f"{root}last.linear.weight",
        f"{root}tmlp.0.weight", f"{root}txtmlp.1.weight", f"{root}tproj.1.weight",
    ]


def unet_keys(blocks, attention_from, root=ROOT):
    """`blocks` per side; attention from that input block on, as SDXL has it."""
    keys = [f"{root}time_embed.0.weight", f"{root}out.2.weight", f"{root}input_blocks.0.0.weight"]
    attention = [
        "1.transformer_blocks.0.attn1.to_q.weight", "1.transformer_blocks.0.attn2.to_k.weight",
        "1.transformer_blocks.0.ff.net.2.weight",
    ]
    for i in range(1, blocks):
        keys.append(f"{root}input_blocks.{i}.0.in_layers.2.weight")
        if i >= attention_from:
            keys += [f"{root}input_blocks.{i}.{a}" for a in attention]
    keys += [f"{root}middle_block.0.in_layers.2.weight"] + [f"{root}middle_block.{a}" for a in attention]
    for i in range(blocks):
        keys.append(f"{root}output_blocks.{i}.0.in_layers.2.weight")
        if i < blocks - attention_from + 1:
            keys += [f"{root}output_blocks.{i}.{a}" for a in attention]
    return keys + ["conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight"]


KREA2 = layout_from_keys(krea2_keys())
SDXL = layout_from_keys(unet_keys(9, 4))
SD15 = layout_from_keys(unet_keys(12, 1))
ANIMA = layout_from_keys(
    [f"net.blocks.{i}.{m}.weight" for i in range(28) for m in ("self_attn.q_proj", "mlp.layer1")]
    + [f"net.llm_adapter.blocks.{i}.mlp.0.weight" for i in range(6)]
)


def at(text, name, base=0.5):
    """The weight the merge would give one module."""
    spec = spec_with_base(parse_weight_spec(text), base)
    position = block_position(name)
    return spec.effective_base if position is None else resolve_weight(spec, position, name)


class LayoutTests(unittest.TestCase):
    def test_each_model_lists_its_own_blocks(self):
        self.assertEqual("L00-L27 and TXT", KREA2.describe())
        self.assertEqual("IN00-IN08, M00 and OUT00-OUT08", SDXL.describe())
        self.assertEqual("IN00-IN11, M00 and OUT00-OUT11", SD15.describe())
        self.assertEqual("L00-L27", ANIMA.describe())

    def test_the_prefix_on_disk_does_not_matter(self):
        self.assertEqual(KREA2, layout_from_keys(krea2_keys(root="")))

    def test_a_nested_stack_is_not_the_main_one(self):
        self.assertIsNone(block_position("llm_adapter.blocks.3.mlp.0"))
        self.assertEqual(parse_tag("TXT"), block_position("txtfusion.layerwise_blocks.1.attn.wq"))

    def test_modules_outside_the_blocks_have_no_position(self):
        for name in ("first", "last.linear", "time_embed.0", "out.2", "label_emb.0.0", "txtmlp.1", ""):
            self.assertIsNone(block_position(name), name)

    def test_a_model_without_numbered_blocks_has_no_layout(self):
        self.assertIsNone(layout_from_keys(["double_blocks.0.img_attn.qkv.weight", "img_in.weight"]))

    def test_only_tried_architectures_are_offered_the_rules(self):
        supports = block_layout.supports_block_weights
        for layout in (KREA2, SDXL, SD15):
            self.assertTrue(supports(layout, is_anima=False))
        self.assertTrue(supports(ANIMA, is_anima=True))
        # The same bare stack under another family, such as Wan.
        self.assertFalse(supports(ANIMA, is_anima=False))
        self.assertFalse(supports(None, is_anima=True))

    def test_labels_rebuild_the_layout(self):
        self.assertEqual(SDXL.positions, block_layout.as_layout(SDXL.labels).positions)
        self.assertEqual(KREA2.positions, block_layout.as_layout(KREA2.labels).positions)


class Krea2RuleTests(unittest.TestCase):
    def test_attention_and_mlp_take_different_weights(self):
        rules = "L10-L19:attn:0.2\nL10-L19:mlp:0.8"
        self.assertEqual(0.2, at(rules, "blocks.12.attn.wq"))
        self.assertEqual(0.8, at(rules, "blocks.12.mlp.down"))
        self.assertEqual(0.5, at(rules, "blocks.12.prenorm"))
        self.assertEqual(0.5, at(rules, "blocks.20.attn.wq"))

    def test_text_fusion_is_weighted_apart_from_the_blocks(self):
        self.assertEqual(0.1, at("TXT:0.1", "txtfusion.refiner_blocks.0.mlp.up"))
        self.assertEqual(0.5, at("TXT:0.1", "blocks.0.mlp.up"))
        # Its blocks are numbered too, and a layer rule must not reach them.
        self.assertEqual(0.5, at("L00-L27:0.1", "txtfusion.layerwise_blocks.0.attn.wq"))

    def test_a_layer_range_past_the_end_does_not_reach_text_fusion(self):
        self.assertEqual(0.5, at("L00-L999:0.1", "txtfusion.projector"))


class UnetRuleTests(unittest.TestCase):
    def test_each_section_has_its_own_numbers(self):
        rules = "IN04:0.1\nM00:0.2\nOUT04:0.3"
        self.assertEqual(0.1, at(rules, "input_blocks.4.1.transformer_blocks.0.attn1.to_q"))
        self.assertEqual(0.2, at(rules, "middle_block.1.transformer_blocks.0.attn1.to_q"))
        self.assertEqual(0.3, at(rules, "output_blocks.4.1.transformer_blocks.0.attn1.to_q"))
        self.assertEqual(0.5, at(rules, "time_embed.0"))

    def test_self_attention_cross_attention_and_mlp_are_separate(self):
        block = "output_blocks.1.1.transformer_blocks.3."
        rules = "OUT00-OUT05:attn1:0.1,OUT00-OUT05:attn2:0.2,OUT00-OUT05:ff:0.3"
        self.assertEqual(0.1, at(rules, block + "attn1.to_q"))
        self.assertEqual(0.2, at(rules, block + "attn2.to_k"))
        self.assertEqual(0.3, at(rules, block + "ff.net.2"))

    def test_a_range_can_run_through_the_middle(self):
        rules = "IN07-OUT01:0.9"
        for name, weight in (("input_blocks.6.0", 0.5), ("input_blocks.8.0", 0.9),
                             ("middle_block.1", 0.9), ("output_blocks.1.0", 0.9),
                             ("output_blocks.2.0", 0.5)):
            self.assertEqual(weight, at(rules, name), name)

    def test_mid_is_the_middle_block(self):
        self.assertEqual(0.9, at("mid:0.9", "middle_block.0.in_layers.2"))

    def test_a_layer_rule_does_not_touch_a_unet(self):
        self.assertEqual(0.5, at("L00-L27:0.1", "input_blocks.4.0.in_layers.2"))


class WholeBlockRuleTests(unittest.TestCase):
    def test_a_rule_without_names_covers_the_block(self):
        rule = parse_weight_spec("L05:0.3").rules[0]
        self.assertEqual((5, 5, (), 0.3), (rule.start, rule.end, rule.targets, rule.weight))
        self.assertEqual(0.3, at("L05:0.3", "blocks.5.postnorm"))

    def test_an_exception_after_it_is_not_called_an_overlap(self):
        rules = "L05-L09:0.3\nL05-L09:attn:0.6"
        self.assertEqual(0.6, at(rules, "blocks.5.attn.wq"))
        self.assertEqual([], overlaps(parse_weight_spec(rules)))

    def test_a_whole_block_rule_that_buries_an_earlier_one_is(self):
        found = overlaps(parse_weight_spec("L05-L09:attn:0.6\nL07-L12:0.3"))
        self.assertEqual([("attn", (7, 9))], [(o.target, o.layers) for o in found])

    def test_a_missing_weight_is_still_an_error(self):
        self.assertEqual(1, len(parse_weight_spec("0,L05-L09:attn").errors))


class ProblemTests(unittest.TestCase):
    def problems(self, text, layout):
        return editor_problems(parse_weight_spec(text), layout)

    def test_good_rules_have_none(self):
        self.assertEqual([], self.problems("L10-L19:attn mlp.down:0.2\nTXT:attn:0.1\nL03:mod:0", KREA2))
        self.assertEqual([], self.problems("IN04-IN08:attn2:0.2\nMID:0.1\nOUT00-OUT08:ff:0.4", SDXL))
        self.assertEqual([], self.problems("0,L05-L09:self_attn.q_proj:0.2", ANIMA))

    def test_blocks_of_another_architecture_are_refused(self):
        for text, layout, blocks in (
            ("IN04-IN08:0.2", KREA2, "L00-L27 and TXT"),
            ("L04-L08:0.2", SDXL, "IN00-IN08"),
            ("TXT:0.2", ANIMA, "L00-L27"),
        ):
            problems = self.problems(text, layout)
            self.assertEqual(1, len(problems), text)
            self.assertIn(blocks, problems[0])
            self.assertNotIn("still applies", problems[0])

    def test_a_single_block_is_named_once(self):
        self.assertTrue(self.problems("L25:0.2", SDXL)[0].startswith("L25 is not"))

    def test_an_sd15_range_is_refused_on_sdxl_rather_than_clipped(self):
        self.assertEqual([], self.problems("IN00-IN11:0.2", SD15))
        problems = self.problems("IN00-IN11:0.2", SDXL)
        self.assertEqual(1, len(problems))
        self.assertNotIn("still applies", problems[0])

    def test_module_names_of_another_architecture_are_refused(self):
        # What importing an Anima recipe into a Krea 2 merge produces: every
        # rule parses, every layer exists, and nothing would be weighted.
        problems = self.problems("0,L05-L09:self_attn.q_proj self_attn.k_proj:0.08", KREA2)
        self.assertEqual(1, len(problems))
        self.assertIn("self_attn.q_proj", problems[0])
        self.assertNotIn("still applies", problems[0])

    def test_one_wrong_name_among_good_ones_is_a_warning(self):
        problems = self.problems("L05-L09:attn mpl:0.2", KREA2)
        self.assertEqual(1, len(problems))
        self.assertIn("mpl", problems[0])
        self.assertIn("still applies", problems[0])

    def test_a_name_is_looked_for_in_the_blocks_of_the_rule(self):
        # SDXL's first input blocks have no attention at all.
        self.assertEqual(1, len(self.problems("IN00-IN03:attn1:0.2", SDXL)))
        self.assertEqual([], self.problems("IN00-IN04:attn1:0.2", SDXL))

    def test_a_range_across_unrelated_parts_is_an_error(self):
        self.assertEqual(1, len(parse_weight_spec("0,L20-TXT:0.2").errors))
        self.assertEqual(1, len(parse_weight_spec("0,L05-IN08:0.2").errors))

    def test_a_first_line_that_cannot_be_read_is_reported(self):
        # Read as a component list it would set the base to 0 and say nothing.
        text = "L05-L09 attn 0.2\nL10-L12:attn:0.5"
        self.assertEqual([], validate_spec(parse_weight_spec(text), KREA2))
        self.assertIn("Could not read", self.problems(text, KREA2)[0])


class DrawingTests(unittest.TestCase):
    def test_one_cell_per_block_in_running_order(self):
        rows = weight_profile(spec_with_base(parse_weight_spec("OUT00:0.9"), 0.5), SDXL)
        self.assertEqual([0.5] * 10 + [0.9] + [0.5] * 8, rows[0].weights)

    def test_whole_block_rules_have_a_row_beside_the_named_ones(self):
        spec = spec_with_base(parse_weight_spec("L05:0.9\nL06:attn:0.1"), 0.5)
        rows = {row.target: row.weights for row in weight_profile(spec, KREA2)}
        self.assertEqual([0.9, 0.1], rows["attn"][5:7])
        self.assertEqual([0.9, 0.5], rows["(everything else)"][5:7])

    def test_cells_are_named_and_say_where_a_module_is_missing(self):
        html = format_weight_profile_html(
            spec_with_base(parse_weight_spec("IN04-IN08:attn2:0.3"), 0.5), SDXL
        )
        self.assertIn("title='IN04: 0.3'", html)
        self.assertIn("title='IN00: no such module'", html)
        self.assertIn("IN00-IN08, M00 and OUT00-OUT08", html)

    def test_the_empty_editor_teaches_this_models_names(self):
        for layout, expected in ((KREA2, "TXT"), (SDXL, "attn2"), (ANIMA, "self_attn")):
            html = format_weight_editor_html(parse_weight_spec(""), layout, [])
            self.assertIn(expected, html)
            self.assertIn(layout.describe(), html)

    def test_every_example_shown_is_a_rule_that_works(self):
        for layout in (KREA2, SDXL, SD15):
            example, _ = block_layout.syntax_hint(layout)
            spec = parse_weight_spec(example)
            self.assertEqual(1, len(spec.rules))
            self.assertEqual([], editor_problems(spec, layout))


class MergeWiringTests(unittest.TestCase):
    """checkpoint_merge needs torch and Forge, so these read its source."""

    def setUp(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "merge_studio", "checkpoint_merge.py")
        with open(path, encoding="utf-8") as f:
            self.source = f.read()

    def test_the_merge_places_modules_with_the_same_function_as_the_layout(self):
        self.assertIn("block_index=block_layout.block_position if unet_weight_spec else None", self.source)

    def test_the_merge_refuses_what_the_editor_flags(self):
        body = self.source[self.source.index("def _per_block_spec("):]
        body = body[: body.index("\ndef ", 5)]
        self.assertIn("elemental_weights.editor_problems(spec, layout)", body)
        self.assertIn("supports_block_weights", body)


if __name__ == "__main__":
    unittest.main()
