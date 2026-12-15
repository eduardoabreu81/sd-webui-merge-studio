"""The merge tab is wired by position, and position is easy to get wrong.

Gradio passes a `click`'s inputs to the handler positionally, and the recipe
saver zips `RECIPE_FIELDS` against a list of controls. Insert a field in one
place and forget the other and nothing raises: a value simply lands in the
wrong parameter. That is how adding a beta slider could quietly make the
multiplier arrive as the block-weight text.

`scripts/merge_studio_ui.py` cannot be imported here -- it pulls in gradio and
the WebUI's `modules` at module scope -- so these read the source. A count is
a weaker check than calling the thing, and it is the one that catches the
mistake this file exists for.
"""

import ast
import os
import unittest

UI_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
    "merge_studio_ui.py",
)


def ui_source() -> str:
    with open(UI_PATH, encoding="utf-8") as f:
        return f.read()


def bracketed(source: str, opening: str) -> list[str]:
    """The comma-separated entries of a bracketed list, by its opening text."""
    start = source.index(opening) + len(opening)
    depth = 1
    for i in range(start, len(source)):
        if source[i] == "[":
            depth += 1
        elif source[i] == "]":
            depth -= 1
            if depth == 0:
                body = source[start:i]
                break
    else:  # pragma: no cover - a malformed file would fail earlier
        raise AssertionError(f"unbalanced brackets after {opening!r}")
    # Entries are bare names here; a nested call would need real parsing.
    return [part.strip() for part in body.split(",") if part.strip()]


class RecipeFieldsTests(unittest.TestCase):
    def setUp(self):
        self.source = ui_source()

    def recipe_fields(self) -> list[str]:
        for node in ast.walk(ast.parse(self.source)):
            if (
                isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "RECIPE_FIELDS"
            ):
                return [element.value for element in node.value.elts]
        raise AssertionError("RECIPE_FIELDS not found")

    def test_every_field_has_exactly_one_control(self):
        # `save_recipe_handler` zips these two together. A field without a
        # control shifts every field after it by one.
        fields = self.recipe_fields()
        controls = bracketed(self.source, "recipe_scalars = [")
        self.assertEqual(len(fields), len(controls), f"{fields}\n{controls}")

    def test_the_fields_are_all_distinct(self):
        fields = self.recipe_fields()
        self.assertEqual(len(fields), len(set(fields)))

    def test_the_settings_a_merge_needs_are_all_saved(self):
        # A recipe that cannot reproduce the merge it was saved from is worse
        # than no recipe, because it looks like it can.
        for field in ("interp", "multiplier", "beta", "block_weights"):
            self.assertIn(field, self.recipe_fields())


class MergeHandlerInputsTests(unittest.TestCase):
    def setUp(self):
        self.source = ui_source()

    def test_the_click_passes_exactly_what_the_handler_declares(self):
        handler = next(
            node
            for node in ast.walk(ast.parse(self.source))
            if isinstance(node, ast.FunctionDef) and node.name == "merge_handler"
        )
        declared = [a.arg for a in handler.args.args]
        self.assertTrue(handler.args.vararg, "the component/LoRA tail is variadic")

        # The click's inputs up to the first starred entry, which is where the
        # variadic tail begins.
        inputs = bracketed(self.source, "js=\"checkpointDoctorMergeProgress\",\n                    inputs=[")
        positional = [name for name in inputs if not name.startswith("*")]
        self.assertEqual(
            len(declared),
            len(positional),
            f"handler declares {declared}\nclick passes {positional}",
        )

    def test_the_handler_forwards_every_ratio_it_receives(self):
        # Adding a parameter and forgetting to pass it on is silent: the merge
        # runs with the default and the recipe records the default too.
        call = self.source[self.source.index("checkpoint_merge.merge_checkpoints("):]
        call = call[: call.index("\n        )")]
        for argument in (
            "beta=", "block_weights=", "anima_extend_ratio=", "anima_extend_rule=",
        ):
            self.assertIn(argument, call)


class ClearAllTests(unittest.TestCase):
    """A finished merge leaves its models selected, and Model B hides under No
    Interpolation with its value intact. Clear All is the way back to a blank
    tab, so it has to reach everything, the hidden fields included."""

    def setUp(self):
        self.source = ui_source()
        self.binding = self.source[self.source.index("merge_clear_btn.click("):]
        self.binding = self.binding[: self.binding.index("queue=False")]
        self.handler = self.source[self.source.index("def clear_merge_form("):]
        self.handler = self.handler[: self.handler.index("merge_clear_btn.click(")]

    def test_the_button_sits_beside_merge_and_cancel(self):
        row = self.source[self.source.index('merge_btn = gr.Button("Merge / Process"'):]
        row = row[: row.index("gr.Markdown(")]
        self.assertIn('merge_clear_btn = gr.Button("Clear All"', row)
        self.assertIn("merge_cancel_btn", row)

    def test_it_resets_every_saved_field_to_its_starting_value(self):
        # Read off the controls, so a field added later cannot be forgotten
        # here or restored to a default that has drifted from the real one.
        self.assertIn("[c.value for c in recipe_scalars]", self.source)
        self.assertIn("recipe_scalars", self.binding)

    def test_the_models_are_among_the_fields_it_resets(self):
        controls = bracketed(self.source, "recipe_scalars = [")
        for control in ("merge_primary", "merge_secondary", "merge_tertiary", "merge_text_stage"):
            self.assertIn(control, controls)

    def test_it_empties_the_lora_rows_and_the_pasted_tags(self):
        self.assertIn("clear_all_slots()", self.handler)
        self.assertIn("all_lora_outputs", self.binding)
        self.assertIn("merge_lora_tags", self.binding)
        self.assertIn("merge_lora_tags_status", self.binding)

    def test_the_returned_values_match_the_outputs_in_order(self):
        # Gradio assigns by position: scalars, then the LoRA rows, then the
        # three text panels.
        self.assertIn("outputs=recipe_scalars + all_lora_outputs + [merge_lora_tags, merge_lora_tags_status, merge_html]", self.binding)
        self.assertIn("+ clear_all_slots()", self.handler)
        self.assertIn('+ ["", "", ""]', self.handler)


class PerBlockEditorVisibilityTests(unittest.TestCase):
    def test_the_accordion_starts_hidden(self):
        # It is absent for a model whose blocks the rules cannot name -- not
        # disabled, not greyed out with an explanation.
        source = ui_source()
        accordion = source[source.index('gr.Accordion(\n                    "Per-block weights'):]
        self.assertIn("visible=False", accordion[:400])

    def visibility_handler(self) -> str:
        source = ui_source()
        handler = source[source.index("def block_weights_visibility("):]
        return handler[: handler.index("\n\n\ndef ")]

    def test_visibility_is_decided_by_the_architecture_and_not_a_name(self):
        self.assertIn("_weightable_layout", self.visibility_handler())

    def test_the_preview_reads_the_same_blocks_as_the_visibility(self):
        source = ui_source()
        handler = source[source.index("def block_weights_preview("):]
        handler = handler[: handler.index("\n\n\ndef ")]
        self.assertIn("_weightable_layout(primary_name)", handler)
        self.assertIn("editor_problems(spec, layout)", handler)

    def test_the_mode_also_has_to_be_one_that_blends(self):
        # The rules replace the Multiplier per layer, and No Interpolation has
        # no multiplier to replace -- it copies Model A through. Leaving the
        # editor on screen there means offering rules that do nothing.
        self.assertIn("has_multiplier", self.visibility_handler())

    def test_both_model_a_and_the_mode_drive_the_accordion(self):
        source = ui_source()
        binding = source[source.index("for _control in (merge_primary, merge_interp):"):]
        binding = binding[: binding.index("\n\n")]
        self.assertIn("block_weights_visibility", binding)
        self.assertIn("inputs=[merge_primary, merge_interp]", binding)


class AnimaExtendRatioIsCrossGenerationOnlyTests(unittest.TestCase):
    """The inserted-block blend applies to one pairing and no other.

    It weights blocks the newer Anima generation inserted. Two models of the
    same generation have none, and a non-Anima pair has no block list at all,
    so on screen with anything else selected it is a control that reads like
    it does something.
    """

    def test_the_slider_starts_hidden(self):
        source = ui_source()
        slider = source[source.index("anima_extend_ratio = gr.Slider("):]
        self.assertIn("visible=False", slider[:400])

    def visibility_handler(self) -> str:
        source = ui_source()
        handler = source[source.index("def anima_extend_ratio_visibility("):]
        return handler[: handler.index("\n\n\ndef ")]

    def test_both_models_are_consulted(self):
        # Cross-generation is a property of the pair. A alone cannot answer it.
        handler = self.visibility_handler()
        self.assertIn("_anima_block_count(primary_name)", handler)
        self.assertIn("_anima_block_count(secondary_name)", handler)

    def test_the_generations_have_to_differ(self):
        # Same block count means plain name matching: no inserted blocks, and
        # nothing for the slider to weight.
        self.assertIn("blocks_a != blocks_b", self.visibility_handler())

    def test_a_mode_that_never_reads_model_b_hides_it(self):
        self.assertIn("has_multiplier", self.visibility_handler())

    def test_all_three_controls_drive_it(self):
        source = ui_source()
        binding = source[
            source.index("for _control in (merge_primary, merge_secondary, merge_interp):"):
        ]
        binding = binding[: binding.index("\n\n")]
        self.assertIn("anima_extend_ratio_visibility", binding)
        # Both halves of the inserted-block decision, or the radio outlives a
        # pair that has no inserted blocks for it to govern.
        self.assertIn("outputs=[anima_extend_ratio, anima_extend_rule]", binding)

    def test_the_write_rule_starts_hidden_too(self):
        # It travels with the slider: at extend_ratio 0 no inserted block is
        # written, so a rule for writing them governs nothing.
        source = ui_source()
        radio = source[source.index("anima_extend_rule = gr.Radio("):]
        self.assertIn("visible=False", radio[:400])

    def test_the_write_rule_defaults_to_the_old_behaviour(self):
        # Every recipe saved before the rule existed merged with the lerp and
        # carries no rule of its own, so it loads with the radio at whatever
        # sits first in the choices. Reordering them re-interprets those
        # recipes without touching a single saved file.
        source = ui_source()
        choices = source[source.index("ANIMA_EXTEND_RULE_CHOICES = ["):]
        choices = choices[: choices.index("]")]
        self.assertLess(
            choices.index("EXTEND_RULE_BLEND"), choices.index("EXTEND_RULE_DELTA")
        )
        radio = source[source.index("anima_extend_rule = gr.Radio("):]
        self.assertIn("value=ANIMA_EXTEND_RULE_CHOICES[0][0]", radio[:400])

    def test_loading_a_recipe_re_decides_it(self):
        # The models arrive from the backend there, so nothing the user
        # touched fires and the slider would keep the previous pair's answer.
        source = ui_source()
        chain = source[source.index("recipe_load_btn.click("):]
        chain = chain[: chain.index("merge_btn = gr.Button")]
        self.assertIn("anima_extend_ratio_visibility", chain)


class LoraMergeTabTests(unittest.TestCase):
    """The LoRA Merge tab is wired positionally too, and worse: its handlers
    unpack one flat list by index rather than by name.

    `lora_merge_preview_handler(*args)` slices names, weights, rank and dtype
    out of `args` by position. Add a control to the list without moving the
    slice and a weight arrives where a rank was expected -- silently, because
    every one of them is a number.
    """

    def test_the_tab_is_offered(self):
        # Unlike Extract LoRA, which ships hidden behind a switch.
        self.assertIn('with gr.Tab("LoRA Merge"):', ui_source())

    def test_it_is_not_gated_on_a_switch(self):
        source = ui_source()
        tab = source[source.index('with gr.Tab("LoRA Merge"'):]
        self.assertNotIn("visible=", tab[: tab.index(":")])

    def shared_inputs(self) -> str:
        source = ui_source()
        block = source[source.index("_merge_source_inputs = ("):]
        return block[: block.index('\n                )')]

    def test_the_shared_list_is_dropdowns_then_weights_then_the_two_settings(self):
        # The order the handlers slice by. Weights before dropdowns would put
        # a weight where a LoRA name belongs.
        shared = self.shared_inputs()
        self.assertLess(
            shared.index("[dd for dd, _ in lora_merge_rows]"),
            shared.index("[w for _, w in lora_merge_rows]"),
        )
        self.assertLess(
            shared.index("[w for _, w in lora_merge_rows]"),
            shared.index("lora_merge_rank, lora_merge_dtype"),
        )

    def test_both_handlers_slice_by_the_same_constant(self):
        # One of them using a literal 6 is how these drift apart.
        source = ui_source()
        for handler in ("def lora_merge_preview_handler", "def lora_merge_run_handler"):
            body = source[source.index(handler):]
            body = body[: body.index("\n\n\ndef ")]
            self.assertIn("MAX_MERGE_SOURCES", body)

    def test_the_run_handler_gets_device_and_filename_after_the_shared_list(self):
        # The handler reads them at 2*MAX+2 and 2*MAX+3, in that order.
        source = ui_source()
        click = source[source.index("lora_merge_btn.click("):]
        # The first call only clears the panel; the run is in the .then().
        click = click[click.index(".then("):]
        click = click[: click.index("outputs=[lora_merge_result]")]
        self.assertIn("[dummy_component] + _merge_source_inputs", click)
        self.assertIn("[lora_merge_device, lora_merge_filename]", click)

    def test_the_slot_rows_and_the_handlers_agree_on_the_maximum(self):
        self.assertIn("for i in range(1, MAX_MERGE_SOURCES + 1):", ui_source())

    def test_the_module_stays_importable_outside_forge(self):
        # lora_bake imports torch at module scope, which is why it cannot be
        # imported here. lora_merge must not follow it, or its tests stop
        # running in this environment.
        from merge_studio import lora_merge

        self.assertTrue(hasattr(lora_merge, "plan_merge"))
        self.assertTrue(hasattr(lora_merge, "merge_loras"))


class ExtractTabSwitchTests(unittest.TestCase):
    """The tab sits behind one named switch, on since 2026-12-08.

    It was hidden for a while (nine minutes on an AMD GPU for the smallest
    Anima at rank 64) and is offered again; the switch stays so that turning
    it off again is one line rather than a revert.
    """

    def test_the_tab_is_gated_on_a_named_switch(self):
        source = ui_source()
        self.assertIn('gr.Tab("Extract LoRA", visible=SHOW_EXTRACT_TAB)', source)

    def test_the_switch_is_on(self):
        source = ui_source()
        self.assertIn("SHOW_EXTRACT_TAB = True", source)

    def test_the_module_is_still_there(self):
        # Hiding the tab must not quietly take the code with it.
        from merge_studio import lora_extract

        self.assertTrue(hasattr(lora_extract, "plan_extraction"))
        self.assertTrue(hasattr(lora_extract, "extract_lora"))


if __name__ == "__main__":
    unittest.main()


class RecipeReviewGateTests(unittest.TestCase):
    """Loading a recipe arms the merge gate; Merge reads it. Both ends are
    wired by position, so both are checked here."""

    def setUp(self):
        self.source = ui_source()

    def test_loading_a_recipe_sets_the_gate_after_the_status_panel(self):
        chain = self.source[self.source.index("recipe_load_btn.click("):]
        chain = chain[: chain.index(").then(")]
        self.assertIn("recipe_status,\n                            recipe_review_state, recipe_review_ack,", chain)
        handler = self.source[self.source.index("def load_recipe_handler("):]
        handler = handler[: handler.index("\ndef ")]
        self.assertIn("+ [issues, gr.update(value=False, visible=bool(issues))]", handler)
        self.assertIn("return blank + [_err_html(e), gr.update(), gr.update()]", handler)

    def test_merge_receives_the_gate_and_stops_without_the_box_ticked(self):
        inputs = bracketed(self.source, "js=\"checkpointDoctorMergeProgress\",\n                    inputs=[")
        self.assertEqual(inputs[inputs.index("merge_text_stage") + 1 : inputs.index("merge_text_stage") + 3],
                         ["recipe_review_state", "recipe_review_ack"])
        handler = self.source[self.source.index("def merge_handler("):]
        handler = handler[: handler.index("checkpoint_merge.merge_checkpoints(")]
        self.assertIn("if recipe_issues and not recipe_issues_ack:", handler)


class EmptyPickersTests(unittest.TestCase):
    def test_every_dropdown_says_what_it_starts_with(self):
        # Gradio 6 selects the first choice of a dropdown that does not, so
        # Model A, B and C all came up filled in and Clear All put them back.
        unsaid = [
            node.lineno
            for node in ast.walk(ast.parse(ui_source()))
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "Dropdown"
            and "value" not in {k.arg for k in node.keywords}
        ]
        self.assertEqual([], unsaid)


class CancelButtonTests(unittest.TestCase):
    """Cancel is only on screen while a merge runs. It used to stay there
    after every merge, offering to stop a job that had already ended."""

    def setUp(self):
        self.source = ui_source()
        chain = self.source[self.source.index("merge_btn.click("):]
        self.chain = chain[: chain.index('with gr.Tab("Quant Format Doctor")')]

    def test_it_starts_hidden(self):
        button = self.source[self.source.index('merge_cancel_btn = gr.Button("Cancel"'):]
        self.assertIn("visible=False", button[: button.index("\n")])

    def test_the_first_step_of_merge_shows_it(self):
        first = self.chain[: self.chain.index(").then(")]
        self.assertIn('fn=lambda: ("", gr.update(visible=True))', first)
        self.assertIn("outputs=[merge_html, merge_cancel_btn]", first)

    def test_a_step_after_the_merge_hides_it_again(self):
        handler = self.chain.index("merge_handler")
        last = self.chain[self.chain.index(").then(", handler):]
        self.assertIn("fn=lambda: gr.update(visible=False)", last)
        self.assertIn("outputs=[merge_cancel_btn]", last)
        # .then, not .success: a cancelled or failed merge must hide it too.
        self.assertNotIn(".success(", self.chain)


class JsEventInputsTests(unittest.TestCase):
    """In Gradio 4.40 a gr.State among the inputs of an event that runs a JS
    function first shifts every later value by one position. On the Merge
    button that made the hidden component rows receive the 'Merge anyway'
    checkbox and the precision labels as slot names, so every merge stopped
    with "Select FALSE, SAME AS COMPONENT SOURCE ...", even in UNet only."""

    def test_no_js_event_takes_a_state_as_input(self):
        source = ui_source()
        states = {
            node.targets[0].id
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "attr", "") == "State"
        }
        self.assertIn("lora_count_state", states, "the State scan found nothing")
        position = source.find('js="')
        checked = 0
        while position != -1:
            rest = source[position:]
            inputs = bracketed(rest, "inputs=[")
            names = {name.lstrip("*").strip() for name in inputs}
            self.assertFalse(names & states, f"State in a js event's inputs: {names & states}")
            checked += 1
            position = source.find('js="', position + 1)
        self.assertGreaterEqual(checked, 2)


class LongRunsShowProgressTests(unittest.TestCase):
    """Every long action on a GPU call draws a progress bar.

    The extraction reported its progress to Forge from the start, but its button
    had no script asking for it, so a run of many minutes showed nothing at all
    until it ended. LoRA merge had the same gap.
    """

    def test_extraction_and_lora_merge_ask_for_progress(self):
        source = ui_source()
        self.assertIn('js="mergeStudioExtractProgress"', source)
        self.assertIn('js="mergeStudioLoraMergeProgress"', source)
        self.assertIn('elem_id="merge_studio_extract_panel"', source)
        self.assertIn('elem_id="merge_studio_lora_merge_panel"', source)

    def test_the_scripts_exist_and_target_those_panels(self):
        script = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "javascript", "merge_studio.js"), encoding="utf-8").read()
        self.assertIn("function mergeStudioExtractProgress()", script)
        self.assertIn('"merge_studio_extract_panel"', script)
        self.assertIn("function mergeStudioLoraMergeProgress()", script)
        self.assertIn('"merge_studio_lora_merge_panel"', script)


class SingleOutputHandlersTests(unittest.TestCase):
    """Forge's GPU wrapper calls `list()` on what a handler returns.

    Extract LoRA and LoRA Merge returned a bare HTML string, which became a
    list of characters: the result appeared as its own HTML, one character
    at a time, separated by commas.
    """

    def test_single_output_handlers_are_adapted(self):
        source = ui_source()
        self.assertIn("wrap_gradio_gpu_call(_one_output(extract_run_handler), extra_outputs=[])", source)
        self.assertIn("_one_output(lora_merge_run_handler), extra_outputs=[]", source)

    def test_the_adapter_returns_one_item(self):
        tree = ast.parse(ui_source())
        adapter = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_one_output"
        )
        namespace = {}
        exec(compile(ast.Module(body=[adapter], type_ignores=[]), "<adapter>", "exec"), namespace)

        def handler(_id):
            return "<div>Saved</div>"

        result = list(namespace["_one_output"](handler)("task(1)"))
        self.assertEqual(result, ["<div>Saved</div>"])
