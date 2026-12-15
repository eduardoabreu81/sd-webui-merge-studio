"""A test merge is kept under its final name or deleted.

Deleting is the part that must not go wrong: only a file a merge here wrote,
and that nobody changed since, may ever be touched.
"""

import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path

from merge_studio import forge_api, trial_merges
from merge_studio.trial_merges import TrialError, TrialMerges, trial_path

ROOT = Path(__file__).resolve().parent.parent


class TrialCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.register = str(self.dir / "cache" / "trials.json")
        self.trials = TrialMerges(self.register)

    def merge(self, name="mix.safetensors", content=b"weights"):
        """What a test merge leaves behind; returns the trial's path."""
        final = str(self.dir / name)
        path = trial_path(final)
        Path(path).write_bytes(content)
        self.trials.add(path, final)
        return path


class NamingTests(TrialCase):
    def test_the_name_says_it_is_a_test(self):
        self.assertEqual(os.path.basename(self.merge()), "mix-TEST.safetensors")

    def test_a_second_test_does_not_replace_the_first(self):
        first, second = self.merge(content=b"one"), self.merge(content=b"two")
        self.assertEqual(os.path.basename(second), "mix-TEST-2.safetensors")
        self.assertEqual(Path(first).read_bytes(), b"one")
        self.assertEqual([t["name"] for t in self.trials.pending()], ["mix-TEST-2.safetensors", "mix-TEST.safetensors"])


class KeepTests(TrialCase):
    def test_keeping_renames_the_file(self):
        path = self.merge()
        kept = self.trials.keep(path)
        self.assertEqual(os.path.basename(kept), "mix.safetensors")
        self.assertEqual(Path(kept).read_bytes(), b"weights")
        self.assertFalse(os.path.exists(path))
        self.assertEqual(self.trials.pending(), [])

    def test_keeping_never_replaces_a_file_that_took_the_name(self):
        path = self.merge()
        other = self.dir / "mix.safetensors"
        other.write_bytes(b"somebody else's")
        kept = self.trials.keep(path)
        self.assertEqual(os.path.basename(kept), "mix-2.safetensors")
        self.assertEqual(other.read_bytes(), b"somebody else's")

    def test_it_is_still_waiting_after_a_restart(self):
        path = self.merge()
        again = TrialMerges(self.register)
        self.assertEqual(again.pending()[0]["path"], path)
        again.keep("mix-TEST.safetensors")
        self.assertTrue((self.dir / "mix.safetensors").exists())


class DiscardTests(TrialCase):
    def test_discarding_deletes_only_that_file(self):
        first, second = self.merge(), self.merge()
        self.trials.discard(first)
        self.assertFalse(os.path.exists(first))
        self.assertTrue(os.path.exists(second))

    def test_a_file_that_only_looks_like_a_test_is_never_touched(self):
        mine = self.dir / "precious-TEST.safetensors"
        mine.write_bytes(b"not from here")
        for action in (self.trials.discard, self.trials.keep):
            with self.assertRaises(TrialError):
                action(str(mine))
        self.assertTrue(mine.exists())

    def test_a_file_replaced_since_the_merge_is_never_touched(self):
        path = self.merge()
        Path(path).write_bytes(b"a different model")
        self.assertEqual(self.trials.pending(), [])
        with self.assertRaises(TrialError):
            self.trials.discard(path)
        self.assertTrue(os.path.exists(path))

    def test_a_damaged_register_forgets_rather_than_guesses(self):
        path = self.merge()
        Path(self.register).write_text("{broken", encoding="utf-8")
        self.assertEqual(self.trials.pending(), [])
        self.assertTrue(os.path.exists(path))


@unittest.skipUnless(sys.platform == "win32", "only Windows locks open files")
class FileInUseTests(TrialCase):
    def test_the_model_is_released_and_the_action_retried(self):
        path = self.merge()
        handle = open(path, "rb")
        self.trials.discard(path, release=handle.close)
        self.assertFalse(os.path.exists(path))

    def test_a_file_that_stays_open_is_reported_and_still_waiting(self):
        path = self.merge()
        with open(path, "rb"):
            with self.assertRaisesRegex(TrialError, "in use"):
                self.trials.keep(path, release=lambda: None)
        self.assertEqual(len(self.trials.pending()), 1)


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.source = (ROOT / "scripts" / "merge_studio_ui.py").read_text(encoding="utf-8")

    def test_no_function_hides_a_module_it_also_uses(self):
        """`html = "..."` inside the merge handler made every `html.escape` in
        it fail, so a finished AIO was reported as a failed merge."""
        tree = ast.parse(self.source)
        modules = {a.asname or a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            names = [n for n in ast.walk(function) if isinstance(n, ast.Name) and n.id in modules]
            hidden = {n.id for n in names if isinstance(n.ctx, ast.Store)}
            used = {
                n.value.id for n in ast.walk(function)
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            }
            self.assertEqual(hidden & used, set(), function.name)

    def test_discarding_asks_first(self):
        button = self.source[self.source.index("trial_discard_btn.click("):]
        self.assertIn('js="mergeStudioConfirmDiscard"', button[: button.index("outputs=")])
        script = (ROOT / "javascript" / "merge_studio.js").read_text(encoding="utf-8")
        self.assertIn("confirm(", script[script.index("function mergeStudioConfirmDiscard"):])

    def test_waiting_trials_are_looked_up_when_the_page_opens(self):
        self.assertIn("merge_studio_interface.load(fn=trial_panel", self.source)

    def test_the_api_accepts_a_test_merge(self):
        self.assertIn("test", forge_api._FIELDS["merge"])

    def test_the_register_is_not_part_of_the_repository(self):
        self.assertIn(".cache", Path(trial_merges._DEFAULT_REGISTER).parts)


if __name__ == "__main__":
    unittest.main()
