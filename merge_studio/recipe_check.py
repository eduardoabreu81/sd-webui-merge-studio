"""Checking a saved recipe against the files on this install.

A recipe names its models and LoRAs. A name is a weak promise: a file can be
moved to another folder (same content, new name) or replaced by a newer
version under the same name (same name, new content). Both happen quietly, and
a merge rebuilt from the recipe then differs from the original without anyone
being told.

So a recipe also records each file's SHA-256 and size, and loading it checks
every ingredient:

- ``ok``          the named file is here and its content matches;
- ``unverified``  the named file is here, but the recipe predates hashes;
- ``moved``       the content was found under another name, which is used;
- ``changed``     the named file is here, but its content is different;
- ``missing``     nothing here matches the name or the content.

``changed`` and ``missing`` mean the merge would not be the one the recipe
describes, so the merge tab asks before running with them.

Hashing reads every byte, and checkpoints run to several gigabytes, so hashes
are cached per file and reused while the size and modification time hold.

No Gradio and no Forge here: the caller hands in the name -> path pools.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from typing import Callable, Mapping

STATUS_OK = "ok"
STATUS_UNVERIFIED = "unverified"
STATUS_MOVED = "moved"
STATUS_CHANGED = "changed"
STATUS_MISSING = "missing"

#: Statuses that mean the merge would differ from the one the recipe records.
BLOCKING = (STATUS_CHANGED, STATUS_MISSING)

_DEFAULT_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "file_hashes.json"
)


def _key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _hash_file(path: str, chunk_size: int = 16 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HashCache:
    """SHA-256 per file, remembered on disk while size and mtime are unchanged."""

    def __init__(self, cache_path: str = _DEFAULT_CACHE_PATH):
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._entries: dict | None = None

    def _load(self) -> dict:
        if self._entries is None:
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._entries = data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                self._entries = {}
        return self._entries

    def _save(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            tmp = self.cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._entries, f)
            os.replace(tmp, self.cache_path)
        except OSError:
            # A cache that cannot be written only costs a re-hash next time.
            pass

    def sha256(self, path: str) -> str:
        """The file's SHA-256, or "" when it cannot be read."""
        try:
            st = os.stat(path)
        except OSError:
            return ""
        key = _key(path)
        with self._lock:
            entry = self._load().get(key)
            if entry and entry.get("size") == st.st_size and entry.get("mtime") == st.st_mtime_ns:
                return entry.get("sha256", "")
        try:
            digest = _hash_file(path)
        except OSError:
            return ""
        with self._lock:
            self._load()[key] = {"size": st.st_size, "mtime": st.st_mtime_ns, "sha256": digest}
            self._save()
        return digest


_shared_cache = HashCache()


def cached_sha256(path: str) -> str:
    """SHA-256 through the extension-wide cache."""
    return _shared_cache.sha256(path)


def fingerprint(path: str, hasher: Callable[[str], str] = cached_sha256) -> dict:
    """``{"sha256", "size"}`` for a recipe entry. Empty values if unreadable."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return {"sha256": "", "size": 0}
    return {"sha256": hasher(path), "size": size}


@dataclass(frozen=True)
class Ingredient:
    """One file a recipe depends on."""

    label: str  # "Model A", "LoRA 2", "Bake VAE"
    name: str
    sha256: str = ""
    size: int = 0


@dataclass(frozen=True)
class Resolution:
    ingredient: Ingredient
    status: str
    #: The name to select in the form; None leaves the field as it is.
    name: str | None
    detail: str = ""

    @property
    def blocking(self) -> bool:
        return self.status in BLOCKING


def _base(name: str) -> str:
    return os.path.basename(name.replace("\\", "/")).lower()


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return -1


def _find_by_hash(ingredient: Ingredient, pool: Mapping[str, str], hasher, skip: str | None) -> str | None:
    """A name in `pool` whose file has the recorded content. Only files of the
    recorded size are hashed, so this stays cheap on a large library."""
    if not ingredient.sha256 or not ingredient.size:
        return None
    for name, path in pool.items():
        if name == skip or _size(path) != ingredient.size:
            continue
        if hasher(path) == ingredient.sha256:
            return name
    return None


def resolve(ingredient: Ingredient, pool: Mapping[str, str], hasher: Callable[[str], str] = cached_sha256) -> Resolution:
    """Where `ingredient` is on this install, by name first and content second."""
    name = ingredient.name
    path = pool.get(name)

    if path is not None:
        if not ingredient.sha256:
            return Resolution(ingredient, STATUS_UNVERIFIED, name, "found by name; the recipe has no hash to compare")
        if hasher(path) == ingredient.sha256:
            return Resolution(ingredient, STATUS_OK, name)
        elsewhere = _find_by_hash(ingredient, pool, hasher, skip=name)
        if elsewhere:
            return Resolution(
                ingredient, STATUS_MOVED, elsewhere,
                f"the file named here now has different content; the original was found as {elsewhere}",
            )
        return Resolution(ingredient, STATUS_CHANGED, name, "same name, but the content differs from when the recipe was saved")

    found = _find_by_hash(ingredient, pool, hasher, skip=None)
    if found:
        return Resolution(ingredient, STATUS_MOVED, found, f"found by content as {found}")

    same_base = [n for n in pool if _base(n) == _base(name)]
    if len(same_base) == 1:
        other = same_base[0]
        if not ingredient.sha256:
            return Resolution(ingredient, STATUS_MOVED, other, f"found by file name as {other}; the recipe has no hash to confirm it")
        return Resolution(
            ingredient, STATUS_MISSING, None,
            f"{other} has the same file name, but different content",
        )
    return Resolution(ingredient, STATUS_MISSING, None, "not found by name or by content")


def summary(resolutions) -> dict:
    counts = {s: 0 for s in (STATUS_OK, STATUS_UNVERIFIED, STATUS_MOVED, STATUS_CHANGED, STATUS_MISSING)}
    for r in resolutions:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts


def blocking_issues(resolutions) -> list[str]:
    """One line per ingredient that would make the merge differ from the recipe."""
    return [
        f"{r.ingredient.label}: {r.ingredient.name} ({r.status})"
        for r in resolutions
        if r.blocking
    ]
