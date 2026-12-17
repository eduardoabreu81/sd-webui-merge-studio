"""Krea 2: queries and keys of two models brought to the same scale before they are blended.

Krea 2 normalizes every query and key (an RMSNorm per head, no bias), so the
size of `wq` and `wk` does not reach the picture: a model with them a hundred
times larger paints the same. A merge adds the weights themselves, though, and
there the larger model drowns the other one without a word. Omega-prixel found
a file like that at the end of a chain of merges (issue #1).

Published files agree to within a few percent, so nothing happens below
`THRESHOLD` and an ordinary merge stays as it was, byte for byte.
"""

from __future__ import annotations

#: How far apart the two sizes must be, as a factor in either direction.
THRESHOLD = 1.25

_QUERY_KEY = (".attn.wq", ".attn.wk")


def is_krea2(names) -> bool:
    """Whether these module names are Krea 2's: its text fusion stage beside its main stack."""
    names = set(names)
    return "txtfusion" in names and "blocks.0.attn.wq" in names


class QKAligner:
    """Scales Model B's (and C's) queries and keys to Model A's size."""

    def __init__(self):
        self.factors: dict[str, float] = {}

    @classmethod
    def for_model(cls, names) -> "QKAligner | None":
        return cls() if is_krea2(names) else None

    def __call__(self, name: str, reference, other):
        """`other`, at the size of `reference` when the two are too far apart."""
        if other is None or not name.endswith(_QUERY_KEY):
            return other
        size, target = float(other.norm()), float(reference.norm())
        if not size or not target or not (size < float("inf") and target < float("inf")):
            return other
        factor = target / size
        if 1 / THRESHOLD <= factor <= THRESHOLD:
            return other
        self.factors[name] = factor
        return other * factor

    def summary(self) -> str:
        """One line for the console, empty when nothing was touched."""
        if not self.factors:
            return ""
        worst = max(self.factors.values(), key=lambda f: max(f, 1 / f))
        ratio = max(worst, 1 / worst)
        return (
            f"Krea 2: {len(self.factors)} query/key matrices were stored at another scale (up to {ratio:.0f}x) "
            "and were brought to Model A's before blending."
        )
