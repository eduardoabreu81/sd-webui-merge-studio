"""Which WebUI Merge Studio is in, and what it asks of reForge's configs."""

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from merge_studio import anima_remap, host

PACKAGE = Path(__file__).resolve().parent.parent / "merge_studio"
REFORGE = {name: mock.MagicMock(name=name) for name in ("modules_forge", "modules_forge.role_loader", "comfy")}


def comfy_engine(image_model):
    """ComfyUI's config: `clip_target` gives an object, not Forge Neo's map."""
    config = SimpleNamespace(
        unet_config={"image_model": image_model}, clip_target=lambda state_dict=None: object(),
        text_encoder_key_prefix=["text_encoders."], vae_key_prefix=["vae."],
    )
    return SimpleNamespace(model_config=config)


class HostTests(unittest.TestCase):
    def test_forge_neo_wins_whenever_its_backend_is_there(self):
        with mock.patch.dict(sys.modules, {**REFORGE, "backend": mock.MagicMock()}):
            self.assertFalse(host.is_reforge())

    def test_reforge_is_its_loader_without_that_backend(self):
        with mock.patch.dict(sys.modules, REFORGE):
            self.assertTrue(host.is_reforge())

    def test_neither_is_not_reforge(self):
        self.assertFalse(host.is_reforge())

    def test_only_one_module_imports_comfyui(self):
        for path in PACKAGE.glob("*.py"):
            names = set()
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names.add(node.module.split(".")[0])
            self.assertEqual("comfy" in names, path.name == "host_reforge.py", path.name)

    def test_every_use_of_the_stand_ins_is_behind_the_check(self):
        for path in PACKAGE.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "from .host_reforge import" in text:
                self.assertIn("if host.is_reforge():\n    from .host_reforge import", text, path.name)


class AnimaTests(unittest.TestCase):
    def test_anima_is_recognised_on_reforge(self):
        with mock.patch.dict(sys.modules, REFORGE):
            self.assertTrue(anima_remap.is_anima_engine(comfy_engine("anima")))
            self.assertFalse(anima_remap.is_anima_engine(comfy_engine("krea2")))


if __name__ == "__main__":
    unittest.main()
