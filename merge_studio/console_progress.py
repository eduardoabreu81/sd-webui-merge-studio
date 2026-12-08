"""Progress in Forge's console: one line that fills, not one line per step.

Every long action here reports progress to the page, and used to echo each
report to the console as its own line -- one per layer while merging or
quantizing, hundreds of lines for one merge. This keeps the console readable:

* a counted step ("Merging UNet (12/480): ...", or an extraction's module
  count) draws a tqdm bar, the same kind Forge draws for sampling steps, which
  redraws in place until the step finishes;
* any other report ("Loading Primary Model (A)...", "Saving file...") ends
  the bar and is printed once, as a line of its own.

No torch and no Forge here. tqdm is imported only when a bar is drawn, and the
bar factory and the printer are injectable, so this is tested on its own.
"""

from __future__ import annotations

import re
from typing import Any, Callable

PREFIX = "[Merge Studio]"

#: "Merging UNet (12/480): layer.name" -> ("Merging UNet", 12, 480)
_COUNTED = re.compile(r"^(?P<phase>.*?)\s*\((?P<done>\d+)/(?P<total>\d+)\)")


def _tqdm(**kwargs):
    from tqdm import tqdm

    return tqdm(**kwargs)


class ConsoleProgress:
    """One console bar at a time, for one action."""

    def __init__(
        self,
        unit: str = "steps",
        *,
        bar_factory: Callable[..., Any] = _tqdm,
        printer: Callable[[str], None] | None = None,
    ):
        self.unit = unit
        self._bar_factory = bar_factory
        self._print = printer or (lambda line: print(line, flush=True))
        self._bar = None
        self._phase = None

    def update(self, phase: str, done: int, total: int) -> None:
        """Move the bar for ``phase`` to ``done`` of ``total``."""
        if not total:
            return
        if self._bar is not None and (phase != self._phase or self._bar.total != total):
            self.close()
        if self._bar is None:
            self._bar = self._bar_factory(
                total=total, desc=f"{PREFIX} {phase}", unit=f" {self.unit}", dynamic_ncols=True
            )
            self._phase = phase
        self._bar.update(done - self._bar.n)
        if done >= total:
            self.close()

    def message(self, msg: str) -> None:
        """A progress report in the merge's own words: a bar if counted, else a line."""
        text = str(msg)
        counted = _COUNTED.match(text)
        if counted:
            self.update(counted["phase"] or "Working", int(counted["done"]), int(counted["total"]))
            return
        self.close()
        self._print(f"{PREFIX} {text}")

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
        self._bar = None
        self._phase = None
