"""Merges saved to be tried first, then kept or discarded.

A trial is written as `<name>-TEST.safetensors`, where Forge lists it like any
other checkpoint. Keeping it renames the file; discarding deletes it.

Deleting is why there is a register instead of a search for `-TEST` in the
folder: somebody else's file may well be called that. Only what a merge here
wrote, and that still has the size and date it was written with, is ever
offered for either action. The register is on disk, so a trial is still waiting
after Forge restarts. Losing it costs nothing: the files stay where they are.

The idea of a test merge with Keep and Discard comes from Omega-prixel's
adapted version of this extension (issue #1).
"""

from __future__ import annotations

import json
import os
import threading

_DEFAULT_REGISTER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache", "trial_merges.json"
)

SUFFIX = "-TEST"


class TrialError(RuntimeError):
    """The trial cannot be kept or discarded, and why."""


def free_path(path: str) -> str:
    """`path`, or the first `name-2`, `name-3`... that no file has."""
    stem, ext = os.path.splitext(path)
    candidate, n = path, 2
    while os.path.exists(candidate):
        candidate, n = f"{stem}-{n}{ext}", n + 1
    return candidate


def trial_path(final_path: str) -> str:
    """Where the trial of `final_path` is written, never over another file."""
    stem, ext = os.path.splitext(final_path)
    return free_path(f"{stem}{SUFFIX}{ext}")


class TrialMerges:
    def __init__(self, register_path: str = _DEFAULT_REGISTER):
        self._register = register_path
        self._lock = threading.Lock()

    def _read(self) -> list[dict]:
        try:
            with open(self._register, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return []
        return [e for e in data if isinstance(e, dict) and e.get("path")] if isinstance(data, list) else []

    def _write(self, entries: list[dict]) -> None:
        os.makedirs(os.path.dirname(self._register), exist_ok=True)
        tmp = self._register + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)
        os.replace(tmp, self._register)

    @staticmethod
    def _untouched(entry: dict) -> bool:
        try:
            st = os.stat(entry["path"])
        except OSError:
            return False
        return st.st_size == entry.get("size") and st.st_mtime_ns == entry.get("mtime")

    def add(self, path: str, final_path: str) -> None:
        """Register a trial that was just written."""
        path, final_path = os.path.abspath(path), os.path.abspath(final_path)
        st = os.stat(path)
        entry = {"path": path, "final": final_path, "size": st.st_size, "mtime": st.st_mtime_ns}
        with self._lock:
            self._write([e for e in self._read() if e["path"] != path] + [entry])

    def pending(self) -> list[dict]:
        """``{"name", "final_name", "path", "size"}`` per waiting trial, newest first."""
        with self._lock:
            entries = [e for e in self._read() if self._untouched(e)]
        return [
            {
                "name": os.path.basename(e["path"]),
                "final_name": os.path.basename(e["final"]),
                "path": e["path"],
                "size": e["size"],
            }
            for e in reversed(entries)
        ]

    def _settle(self, name: str, action) -> str:
        """Run `action(entry)` on the trial `name`, a path or a file name."""
        with self._lock:
            entries = self._read()
            matches = [e for e in entries if name in (e["path"], os.path.basename(e["path"]))]
            entry = next((e for e in reversed(matches) if self._untouched(e)), None)
            if entry is None:
                raise TrialError(f"No test merge called '{os.path.basename(name or '')}' is waiting.")
            result = action(entry)
            self._write([e for e in entries if e is not entry])
            return result

    def keep(self, name: str, release=None) -> str:
        """Give the trial its final name, and return the path it got.

        Another file may have taken that name since the merge. It is never
        replaced: the kept file is numbered instead.
        """

        def rename(entry):
            target = free_path(entry["final"])
            _retry_released(lambda: os.rename(entry["path"], target), entry["path"], release)
            return target

        return self._settle(name, rename)

    def discard(self, name: str, release=None) -> str:
        """Delete the trial, and return the path it had."""

        def delete(entry):
            _retry_released(lambda: os.remove(entry["path"]), entry["path"], release)
            return entry["path"]

        return self._settle(name, delete)


def _retry_released(operation, path: str, release) -> None:
    """Windows refuses to touch a file that is still open, which a checkpoint
    that was just generated with is. `release` unloads it; then once more."""
    try:
        operation()
        return
    except PermissionError as e:
        error = e
    if release is not None:
        release()
        try:
            operation()
            return
        except PermissionError as e:
            error = e
    raise TrialError(
        f"{os.path.basename(path)} is in use. Switch to another checkpoint and try again."
    ) from error


trials = TrialMerges()
