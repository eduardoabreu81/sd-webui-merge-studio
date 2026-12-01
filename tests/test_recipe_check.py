"""A recipe names files; loading it has to say honestly what it found.

Each case here is one way a library drifts after a recipe is saved: a file
moved to another folder, a file replaced by a newer version under the same
name, a file deleted. A merge rebuilt from the recipe differs from the
original in the last two, so those must be reported and must not pass as
matches.
"""

import hashlib
import os
import tempfile
import time
import unittest

from merge_studio import recipe_check as rc


class Library:
    """A temp folder of fake model files, with a name -> path pool."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.pool = {}

    def add(self, name, content: bytes):
        path = os.path.join(self.root, name.replace("\\", os.sep))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(content)
        self.pool[name] = path
        return path

    def close(self):
        self._tmp.cleanup()


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def ingredient(name, content=None, label="LoRA 1"):
    if content is None:
        return rc.Ingredient(label=label, name=name)
    return rc.Ingredient(label=label, name=name, sha256=sha(content), size=len(content))


def plain_hasher(path):
    with open(path, "rb") as f:
        return sha(f.read())


class ResolveTests(unittest.TestCase):
    def setUp(self):
        self.lib = Library()

    def tearDown(self):
        self.lib.close()

    def test_same_name_same_content_matches(self):
        self.lib.add("style", b"v1-weights")
        r = rc.resolve(ingredient("style", b"v1-weights"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_OK, "style"))
        self.assertFalse(r.blocking)

    def test_a_recipe_without_hashes_is_matched_by_name_but_not_called_verified(self):
        self.lib.add("style", b"anything")
        r = rc.resolve(ingredient("style"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_UNVERIFIED, "style"))
        self.assertFalse(r.blocking)

    def test_a_moved_file_is_found_by_content_and_selected(self):
        # The case that started this: the base checkpoint left `Anima\` for
        # the root folder. Same bytes, new name.
        self.lib.add("anima_turboV11.safetensors", b"turbo-base")
        r = rc.resolve(ingredient("Anima\\anima_turboV11.safetensors", b"turbo-base", "Model A"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_MOVED, "anima_turboV11.safetensors"))
        self.assertFalse(r.blocking)

    def test_a_renamed_file_is_found_by_content(self):
        self.lib.add("style_renamed", b"v1-weights")
        r = rc.resolve(ingredient("style", b"v1-weights"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_MOVED, "style_renamed"))

    def test_a_file_replaced_under_the_same_name_is_reported_as_changed(self):
        self.lib.add("style", b"v2-weights")
        r = rc.resolve(ingredient("style", b"v1-weights"), self.lib.pool, plain_hasher)
        self.assertEqual(r.status, rc.STATUS_CHANGED)
        self.assertTrue(r.blocking)

    def test_when_the_name_now_holds_other_content_the_original_elsewhere_wins(self):
        self.lib.add("style", b"v2-weights")
        self.lib.add("old\\style_v1", b"v1-weights")
        r = rc.resolve(ingredient("style", b"v1-weights"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_MOVED, "old\\style_v1"))

    def test_a_deleted_file_is_missing_and_nothing_is_selected(self):
        self.lib.add("other", b"unrelated")
        r = rc.resolve(ingredient("style", b"v1-weights"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_MISSING, None))
        self.assertTrue(r.blocking)

    def test_an_old_recipe_follows_a_unique_file_name_into_another_folder(self):
        self.lib.add("Anima\\base.safetensors", b"x")
        r = rc.resolve(ingredient("base.safetensors", label="Model A"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_MOVED, "Anima\\base.safetensors"))
        self.assertIn("no hash", r.detail)

    def test_same_file_name_with_other_content_is_not_passed_off_as_the_original(self):
        self.lib.add("new\\base.safetensors", b"newer release")
        r = rc.resolve(ingredient("old\\base.safetensors", b"original", "Model A"), self.lib.pool, plain_hasher)
        self.assertEqual((r.status, r.name), (rc.STATUS_MISSING, None))

    def test_only_files_of_the_recorded_size_are_hashed_in_a_search(self):
        self.lib.add("big", b"y" * 100)
        self.lib.add("same_size", b"z" * 10)
        hashed = []

        def counting(path):
            hashed.append(os.path.basename(path))
            return plain_hasher(path)

        rc.resolve(ingredient("gone", b"a" * 10), self.lib.pool, counting)
        self.assertEqual(hashed, ["same_size"])

    def test_blocking_issues_lists_only_what_would_change_the_merge(self):
        self.lib.add("a", b"1")
        self.lib.add("b", b"2-new")
        rs = [
            rc.resolve(ingredient("a", b"1"), self.lib.pool, plain_hasher),
            rc.resolve(ingredient("b", b"2-old", "LoRA 2"), self.lib.pool, plain_hasher),
            rc.resolve(ingredient("c", b"3", "LoRA 3"), self.lib.pool, plain_hasher),
        ]
        self.assertEqual(rc.blocking_issues(rs), ["LoRA 2: b (changed)", "LoRA 3: c (missing)"])


class HashCacheTests(unittest.TestCase):
    def setUp(self):
        self.lib = Library()
        self.cache_path = os.path.join(self.lib.root, "cache", "hashes.json")

    def tearDown(self):
        self.lib.close()

    def test_the_hash_is_the_sha256_of_the_whole_file(self):
        path = self.lib.add("m", b"model bytes")
        self.assertEqual(rc.HashCache(self.cache_path).sha256(path), sha(b"model bytes"))

    def test_a_second_instance_reads_the_hash_from_disk_without_rehashing(self):
        path = self.lib.add("m", b"model bytes")
        rc.HashCache(self.cache_path).sha256(path)
        original = rc._hash_file
        rc._hash_file = lambda p, chunk_size=0: self.fail("re-hashed a cached file")
        try:
            self.assertEqual(rc.HashCache(self.cache_path).sha256(path), sha(b"model bytes"))
        finally:
            rc._hash_file = original

    def test_a_file_rewritten_in_place_is_hashed_again(self):
        path = self.lib.add("m", b"version one")
        cache = rc.HashCache(self.cache_path)
        cache.sha256(path)
        time.sleep(0.01)
        with open(path, "wb") as f:
            f.write(b"version two!")
        os.utime(path, None)
        self.assertEqual(cache.sha256(path), sha(b"version two!"))

    def test_an_unreadable_file_yields_an_empty_hash(self):
        self.assertEqual(rc.HashCache(self.cache_path).sha256(os.path.join(self.lib.root, "nope")), "")

    def test_fingerprint_records_hash_and_size(self):
        path = self.lib.add("m", b"12345")
        self.assertEqual(rc.fingerprint(path, plain_hasher), {"sha256": sha(b"12345"), "size": 5})


if __name__ == "__main__":
    unittest.main()
