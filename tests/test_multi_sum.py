"""Multi Sum: the shares, the running average, and where they are recorded."""

import ast
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from merge_studio import forge_api, merge_modes, multi_sum
from merge_studio.checkpoint_inspector import _describe_merge_math
from merge_studio.merge_lineage import build_lineage, extra_parents
from merge_studio.merge_modes import INTERP_MULTI_SUM, MergeError, blend_tensors
from merge_studio.multi_sum import plan_shares, recipe_entries, shares_html

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def source(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def run(plan, weights):
    """The blend the merge performs: A, then each model at its ratio."""
    out = weights[plan[0].name]
    for member in plan[1:]:
        out = blend_tensors(INTERP_MULTI_SUM, member.ratio, 0.0, out, weights[member.name], xp=np)
    return out


class AverageTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.w = {name: rng.standard_normal((4, 5)) for name in "abcdefgh"}

    def average(self, shares):
        return sum(s * self.w[n] for n, s in shares.items()) / sum(shares.values())

    def check(self, shares):
        a, b, *rest = shares.items()
        plan = plan_shares(*a, *b, rest)
        np.testing.assert_allclose(run(plan, self.w), self.average(shares), atol=1e-12)
        return plan

    def test_one_at_a_time_gives_the_weighted_average(self):
        self.check({"a": 1, "b": 1})
        self.check({"a": 0.35, "b": 2, "c": 1.1})
        self.check(dict(zip("abcdefgh", (1, 2, 0.5, 3, 1, 0.25, 4, 1.75))))

    def test_equal_shares_weigh_every_model_the_same(self):
        plan = self.check(dict.fromkeys("abcde", 1))
        self.assertEqual([0.2] * 5, [m.fraction for m in plan])

    def test_only_the_proportions_count(self):
        small = plan_shares("a", 1, "b", 1, [("c", 2)])
        large = plan_shares("a", 2.5, "b", 2.5, [("c", 5)])
        self.assertEqual([m.ratio for m in small], [m.ratio for m in large])
        self.assertEqual([0.25, 0.25, 0.5], [m.fraction for m in small])

    def test_a_model_at_share_zero_is_not_loaded(self):
        plan = self.check({"a": 1, "b": 2, "c": 0, "d": 1})
        self.assertEqual(["a", "b", "d"], [m.name for m in plan])
        # The role is the slot it was picked in, not its place in the queue.
        self.assertEqual(["A", "B", "4"], [m.role for m in plan])

    def test_b_can_sit_out(self):
        plan = self.check({"a": 1, "b": 0, "c": 3})
        self.assertEqual(["a", "c"], [m.name for m in plan])
        self.assertEqual(0.75, plan[1].ratio)

    def test_a_at_share_zero_is_replaced_by_the_others(self):
        plan = self.check({"a": 0, "b": 1, "c": 1})
        self.assertEqual("a", plan[0].name)
        self.assertEqual(1.0, plan[1].ratio)
        self.assertEqual(0.0, plan[0].fraction)

    def test_a_model_picked_twice_is_added_up(self):
        plan = plan_shares("a", 1, "b", 1, [("b", 1), ("a", 1), ("c", 4)])
        self.assertEqual([("a", 0.25), ("b", 0.25), ("c", 0.5)], [(m.name, m.fraction) for m in plan])

    def test_nothing_to_average_is_an_error(self):
        for args in (("a", 1, "b", 0), ("a", 1, None, 1), ("a", 1, "a", 1), ("a", 0, "b", 0)):
            with self.assertRaises(MergeError, msg=args):
                plan_shares(*args)

    def test_a_share_that_makes_no_sense_is_an_error(self):
        for bad in (-0.1, float("nan"), float("inf"), "half"):
            with self.assertRaises(MergeError, msg=bad) as ctx:
                plan_shares("a", 1, "b", 1, [("c", bad)])
            self.assertIn("Model 3", str(ctx.exception))


class ModeTests(unittest.TestCase):
    def test_it_has_no_multiplier_and_nothing_that_depends_on_one(self):
        self.assertFalse(merge_modes.merge_mode(INTERP_MULTI_SUM).has_multiplier)
        self.assertFalse(merge_modes.merge_mode("no_interpolation").has_multiplier)
        self.assertTrue(merge_modes.merge_mode("weighted_sum").has_multiplier)

    def test_the_panel_does_not_promise_an_alpha(self):
        panel = merge_modes.merge_mode_panel(INTERP_MULTI_SUM)
        self.assertIn("one share per model", panel)
        self.assertNotIn("Ratios: α", panel)
        self.assertIn(f"up to {multi_sum.MAX_EXTRA_MODELS} more", panel)


class RecordTests(unittest.TestCase):
    def recipe(self):
        entries = recipe_entries(plan_shares("a", 1, "b", 1, [("c", 2), ("<img/onerror=x>", 4)]))
        for i, entry in enumerate(entries):
            entry["sha256"] = f"hash{i}"
        return {
            "interp_method": INTERP_MULTI_SUM,
            "primary_model_hash": "hash0",
            "secondary_model_hash": "hash1",
            "multi_sum": entries,
        }

    def test_the_inspector_shows_every_model_and_its_part(self):
        method, html = _describe_merge_math(INTERP_MULTI_SUM, self.recipe())
        self.assertEqual("Multi Sum", method)
        for expected in ("4 models", "12.5%", "25.0%", "50.0%"):
            self.assertIn(expected, html)
        self.assertNotIn("<img/onerror", html)

    def test_a_damaged_record_does_not_break_the_inspector(self):
        for broken in (None, "x", [1, None, {"percent": "lots"}], {}):
            _describe_merge_math(INTERP_MULTI_SUM, {"multi_sum": broken})
            extra_parents({"multi_sum": broken})

    def test_the_history_follows_the_models_past_b(self):
        recipe = self.recipe()
        self.assertEqual([("3", "hash2"), ("4", "hash3")], extra_parents(recipe))
        models = {f"hash{i}": {"name": f"model{i}"} for i in range(4)}
        tree = build_lineage(recipe, models)
        self.assertEqual(
            [("A", "model0"), ("B", "model1"), ("3", "model2"), ("4", "model3")],
            [(c.role, c.name) for c in tree.children],
        )

    def test_warnings_are_shown_beside_their_model(self):
        html = shares_html(recipe_entries(plan_shares("a", 1, "b", 1)), {"b": "Is a <Flux>."})
        self.assertIn("Is a &lt;Flux&gt;.", html)


def page(*names) -> dict:
    """Named page functions, run with the real modules they lean on."""
    tree = ast.parse(source("scripts", "merge_studio_ui.py"))
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(found) == len(names), names
    labels = {m.label: m.key for m in merge_modes.MERGE_MODES}
    scope = dict(
        merge_modes=merge_modes, multi_sum=multi_sum, html=__import__("html"), NONE_LABEL="(none)",
        INTERP_LABEL_TO_KEY=labels, gr=types.SimpleNamespace(update=lambda **kw: kw),
        _get_cached_checkpoint_info=lambda name: {"architecture": "Flux.1" if name == "flux" else "SDXL"},
        get_model_family=lambda arch: {"Flux.1": "flux", "SDXL": "sdxl"}.get(arch, "other"),
    )
    exec(compile(ast.Module(body=found, type_ignores=[]), "ui", "exec"), scope)
    return scope


class PageTests(unittest.TestCase):
    def test_controls_come_back_as_shares_and_slots(self):
        split = page("_split_multi")["_split_multi"]
        self.assertEqual(
            (1.0, 2.0, [("", 1.0), ("c", 0.5), ("", 3.0)]),
            split([1, 2, "(none)", 1, "c", 0.5, None, 3]),
        )

    def test_one_empty_slot_is_always_on_offer(self):
        rows = page("multi_rows_update")["multi_rows_update"]
        shown = lambda *names: [r["visible"] for r in rows(*names)]
        self.assertEqual([True, False, False], shown("(none)", "(none)", "(none)"))
        self.assertEqual([True, True, False], shown("c", "(none)", "(none)"))
        self.assertEqual([True, True, True], shown("(none)", "d", "(none)"))
        self.assertEqual([True, True, True], shown("c", "d", "e"))

    def test_the_preview_warns_about_a_model_that_cannot_join(self):
        preview = page("_mode_for", "_split_multi", "multi_sum_preview")["multi_sum_preview"]
        html = preview("Multi Sum", "a", "b", 1, 1, "flux", 2)
        self.assertIn("50.0%", html)
        self.assertIn("cannot be averaged", html)
        self.assertNotIn("cannot be averaged", preview("Multi Sum", "a", "b", 1, 1, "c", 2))
        self.assertEqual("", preview("Weighted Sum", "a", "b", 1, 1, "c", 2))
        self.assertIn("at least one model", preview("Multi Sum", "a", None, 1, 1, "(none)", 2))

    def test_the_recipe_fields_follow_the_controls(self):
        text = source("scripts", "merge_studio_ui.py")
        self.assertIn("recipe_scalars += multi_controls", text)
        self.assertIn("RECIPE_FIELDS += MULTI_FIELDS", text)
        self.assertIn('MULTI_FIELDS = ("share_a", "share_b") + tuple(', text)
        self.assertIn("multi_controls = [], [], [multi_share_a, multi_share_b]", text)
        self.assertIn("multi_controls += [_multi_dd, _multi_share]", text)

    def test_the_merge_reads_the_tail_in_the_order_it_is_sent(self):
        text = source("scripts", "merge_studio_ui.py")
        tail = text[text.index("*[c for row in merge_component_rows for c in row],"):]
        tail = tail[: tail.index("],\n                    outputs=")]
        self.assertLess(tail.index("merge_lora_rows"), tail.index("*multi_controls"))
        self.assertIn("multi_args = tail_args[_multi_at:]", text)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.api = mock.Mock()
        self.api._choices.return_value = {"mode": [(m.label, m.key) for m in merge_modes.MERGE_MODES]}

        def checkpoint(name, field):
            if name == "gone":
                raise forge_api.ApiError(404, f"{field}: {name}")
        self.api._checkpoint.side_effect = checkpoint

    def service(self, name):
        owner = next(c for c in vars(forge_api).values() if isinstance(c, type) and name in vars(c))
        return lambda *args: getattr(owner, name)(self.api, *args)

    def kwargs(self, mode="multi_sum", **params):
        return self.service("_multi_sum_kwargs")(
            merge_modes.merge_mode(mode), {"primary": "a", "secondary": "b", **params}
        )

    def test_shares_default_to_one(self):
        got = self.kwargs(extra_models=[{"checkpoint": "c"}, {"checkpoint": "d", "share": "0.5"}])
        self.assertEqual({"share_a": 1.0, "share_b": 1.0, "extra_models": [("c", 1.0), ("d", 0.5)]}, got)

    def test_bad_requests_are_refused_before_the_queue(self):
        for params, status in (
            ({"extra_models": [{"checkpoint": "gone"}]}, 404),
            ({"extra_models": [{"name": "c"}]}, 400),
            ({"extra_models": "c"}, 400),
            ({"extra_models": [{"checkpoint": "c"}] * 7}, 400),
            ({"share_a": -1}, 400),
            ({"share_b": 0}, 400),
            ({"mode": "weighted_sum", "share_a": 1}, 400),
        ):
            with self.assertRaises(forge_api.ApiError, msg=params) as ctx:
                self.kwargs(**params)
            self.assertEqual(status, ctx.exception.status, params)
        self.assertEqual({}, self.kwargs(mode="weighted_sum"))

    def test_a_saved_recipe_runs_with_its_extra_models(self):
        settings = {"interp": "Multi Sum", "share_a": 0, "share_b": 2.0, "model_3": None,
                    "share_3": 1.0, "model_4": "d", "share_4": 0.5}
        shares = self.service("_recipe_shares")
        self.assertEqual(
            {"share_a": 0, "share_b": 2.0, "extra_models": [{"checkpoint": "d", "share": 0.5}]}, shares(settings)
        )
        self.assertEqual({}, shares({**settings, "interp": "Weighted Sum"}))


class MergeWiringTests(unittest.TestCase):
    """checkpoint_merge needs torch and Forge, so these read its source."""

    def setUp(self):
        self.merge = source("merge_studio", "checkpoint_merge.py")

    def test_every_model_is_checked_before_any_is_loaded(self):
        body = self.merge[self.merge.index("\ndef merge_checkpoints("):]
        checks = body.index("others = [(share_infos[m.name], m.label, m.label) for m in shares[1:]]")
        self.assertLess(body.index("share_infos = {"), checks)
        self.assertLess(checks, body.index("engine_a = _load_engine("))

    def test_the_rest_are_blended_before_loras_go_in(self):
        body = self.merge[self.merge.index("\ndef merge_checkpoints("):]
        self.assertLess(body.index("_blend_in_model("), body.index("applied_loras = []"))
        self.assertLess(body.index("engine_b = engine_c = None"), body.index("_blend_in_model("))


if __name__ == "__main__":
    unittest.main()
