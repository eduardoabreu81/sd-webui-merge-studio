"""A name that is already taken is refused before anything is written.

The page used to write over the existing file without a word, which could be
a checkpoint that took hours to download, or Model A itself.

`scripts/merge_studio_ui.py` cannot be imported here (gradio, the WebUI's
`modules`), so each handler is compiled on its own and run with stand-ins for
everything around it. Only the folder and the files in it are real.
"""

import ast
import builtins
import os
import tempfile
import unittest
from unittest import mock

UI_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
    "merge_studio_ui.py",
)


class Unused(Exception):
    """Stands in for the exception classes the handlers catch by name."""


def load(*names) -> dict:
    """The named functions, with a mock for every global they mention."""
    with open(UI_PATH, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(found) == len(names), names
    scope = {
        node.id: mock.MagicMock(name=node.id)
        for function in found
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and not hasattr(builtins, node.id)
    }
    scope.update(os=os, Cancelled=Unused, MAX_COMPONENT_ROWS=0, NONE_LABEL="None")
    scope["_err_html"] = lambda e: f"Error: {e}"
    exec(compile(ast.Module(body=found, type_ignores=[]), UI_PATH, "exec"), scope)
    return scope


class ExistingOutputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = folder.name
        self.taken = os.path.join(self.dir, "mine.safetensors")
        with open(self.taken, "wb") as f:
            f.write(b"precious")

    def scope(self, handler):
        scope = load("_refuse_existing", handler)
        scope["sd_models"].model_path = self.dir
        scope["_checkpoint_path"] = lambda name: os.path.join(self.dir, name)
        for module, error in (
            ("checkpoint_merge", "MergeError"),
            ("checkpoint_quantize", "QuantizeError"),
            ("lora_bake", "BakeError"),
        ):
            if module in scope:
                setattr(scope[module], error, Unused)
        return scope

    def check(self, writer, run):
        """`run(name)` refuses the taken name and goes ahead with a free one."""
        for name in ("mine", "mine.safetensors"):
            message = run(name)[1]
            self.assertIn("mine.safetensors already exists; pick another name.", message)
        writer.assert_not_called()
        with open(self.taken, "rb") as f:
            self.assertEqual(b"precious", f.read())

        run("other")
        writer.assert_called_once()
        self.assertIn(os.path.join(self.dir, "other.safetensors"), writer.call_args.args)

    def test_merge(self):
        scope = self.scope("merge_handler")
        self.check(
            scope["checkpoint_merge"].merge_checkpoints,
            lambda name: scope["merge_handler"]("id", "A", "B", "", "mode", 0.5, output_filename=name),
        )

    def test_test_merge_checks_the_name_it_would_be_kept_under(self):
        scope = self.scope("merge_handler")
        message = scope["merge_handler"](
            "id", "A", "B", "", "mode", 0.5, output_filename="mine", test_first=True
        )[1]
        self.assertIn("already exists", message)
        scope["checkpoint_merge"].merge_checkpoints.assert_not_called()

    def test_bake(self):
        scope = self.scope("bake_handler")
        scope["lora_bake"].available_loras.return_value = {"style": "style.safetensors"}
        self.check(
            scope["lora_bake"].bake_lora_into_checkpoint,
            lambda name: scope["bake_handler"](
                "id", "A", "style", 1.0, "None", 1.0, "None", 1.0, "same", "same", "same", "unet", "auto", name
            ),
        )

    def test_convert(self):
        scope = self.scope("quantize_handler")
        self.check(
            scope["checkpoint_quantize"].quantize_checkpoint,
            lambda name: scope["quantize_handler"]("id", "A", "int8", "unet", name),
        )

    def test_repaired_copy(self):
        scope = self.scope("repair_handler")
        self.check(
            scope["quant_repair"].repair,
            lambda name: scope["repair_handler"]("id", "A", "new", name),
        )

    def test_repair_in_place_is_still_allowed(self):
        scope = self.scope("repair_handler")
        scope["repair_handler"]("id", "mine.safetensors", "inplace", "")
        scope["quant_repair"].repair_in_place.assert_called_once()


if __name__ == "__main__":
    unittest.main()
