"""Multi Sum: a weighted average of up to eight checkpoints.

    (a·A + b·B + c·M3 + ...) / (a + b + c + ...)

The shares are free numbers and only their proportions count, so adding a
model never means working out everyone else's percentage again.

Two models are in memory at a time, however many take part. Each one is blended
into Model A at its share of the running total, which gives the same average as
adding them all at once:

    result = result + (b / (a + b)) · (B - result)
    result = result + (c / (a + b + c)) · (M3 - result)

Pure arithmetic and text: no torch, Forge or Gradio.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass

from .merge_modes import MergeError

#: Models beyond A and B.
MAX_EXTRA_MODELS = 6


@dataclass(frozen=True)
class ModelShare:
    """One model of the average. `role` is "A", "B", "3", "4"..."""

    role: str
    name: str
    share: float
    #: Its part of the finished file, from 0 to 1.
    fraction: float
    #: How far the running blend moves towards it when its turn comes. 0 for
    #: Model A, which is where the blend starts.
    ratio: float = 0.0

    @property
    def label(self) -> str:
        return f"Model {self.role}"


def extra_role(index: int) -> str:
    """The name of the extra slot at `index`, counting on from A and B."""
    return str(index + 3)


def _share(value, label: str) -> float:
    try:
        share = float(value or 0.0)
    except (TypeError, ValueError):
        raise MergeError(f"The share of {label} must be a number, not {value!r}.") from None
    if not math.isfinite(share) or share < 0:
        raise MergeError(f"The share of {label} must be 0 or more.")
    return share


def plan_shares(primary, share_a, secondary, share_b, extras=()) -> list[ModelShare]:
    """Every model that takes part, Model A first, in the order they are blended.

    `extras` is a list of (name, share). An empty slot or a share of 0 leaves
    that model out, so it is not even loaded. A model picked twice is added up
    instead of loaded twice. Model A is always listed: at share 0 none of its
    weights stay, but the file still takes its architecture from it.
    """
    entries = [("A", primary, share_a), ("B", secondary, share_b)]
    entries += [(extra_role(i), name, share) for i, (name, share) in enumerate(extras)]

    shares: dict[str, float] = {}
    roles: dict[str, str] = {}
    for role, name, value in entries:
        if not name:
            continue
        share = _share(value, f"Model {role}")
        if share == 0 and role != "A":
            continue
        roles.setdefault(name, role)
        shares[name] = shares.get(name, 0.0) + share

    if len(shares) < 2:
        raise MergeError("Multi Sum needs at least one model besides Model A, with a share above 0.")

    total = sum(shares.values())
    running = 0.0
    plan = []
    for name, share in shares.items():
        running += share
        is_a = roles[name] == "A"
        plan.append(
            ModelShare(
                role=roles[name],
                name=name,
                share=share,
                fraction=share / total,
                ratio=0.0 if is_a else share / running,
            )
        )
    return plan


def recipe_entries(plan) -> list[dict]:
    """The average as the saved file records it. The hash is added by the
    caller, who knows the files."""
    return [
        {"role": m.role, "name": m.name, "share": m.share, "percent": round(m.fraction * 100, 2)}
        for m in plan
    ]


def _bar(label: str, name: str, percent: float, warning: str = "") -> str:
    note = (
        f"<div style='color:#fca5a5;font-size:11.5px;margin-left:72px;'>{html.escape(warning)}</div>"
        if warning
        else ""
    )
    width = max(0.0, min(100.0, percent))
    return (
        "<div style='display:flex;align-items:center;gap:8px;margin-top:4px;font-size:12px;'>"
        f"<span style='min-width:64px;color:#f97316;font-weight:600;'>{html.escape(label)}</span>"
        "<span style='flex:0 0 140px;height:10px;border-radius:2px;background:rgba(255,255,255,0.06);'>"
        f"<span style='display:block;height:10px;border-radius:2px;width:{width:.1f}%;background:#f97316;'></span></span>"
        f"<span style='min-width:48px;text-align:right;'>{percent:.1f}%</span>"
        f"<span style='color:#9ca3af;overflow-wrap:anywhere;'>{html.escape(name)}</span></div>{note}"
    )


def shares_html(entries, warnings=None) -> str:
    """The finished file as bars, one per model.

    Takes recipe entries, so the page before a merge and the Inspector after it
    draw the same thing. Everything is escaped: in the Inspector it comes out of
    a downloaded header.
    """
    warnings = warnings or {}
    rows = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            percent = float(entry.get("percent") or 0.0)
        except (TypeError, ValueError):
            percent = 0.0
        name = str(entry.get("name") or "unnamed model")
        rows.append(_bar(f"Model {entry.get('role') or '?'}", name, percent, warnings.get(name, "")))
    return f"<div style='margin:4px 0 10px;'>{''.join(rows)}</div>" if rows else ""
