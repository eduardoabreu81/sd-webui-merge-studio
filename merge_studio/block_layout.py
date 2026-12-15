"""Where the numbered blocks of a diffusion model are, and what they are called.

A per-block rule names a place in the model -- `L05-L09`, `IN04-IN08`, `TXT` --
and the merge has to turn a module path back into that place. This is the one
module that knows both sides:

* ``blocks.<N>``        -> ``L<NN>``, the single stack of Anima and Krea 2
* ``txtfusion``         -> ``TXT``, the text fusion stage Krea 2 runs before it
* ``input_blocks.<N>``  -> ``IN<NN>``, SD 1.5 / SDXL
* ``middle_block``      -> ``M00``
* ``output_blocks.<N>`` -> ``OUT<NN>``

`IN` / `M00` / `OUT` are the names block-weighted SD merges have always used, so
a preset found elsewhere means the same thing here.

A place is carried as one integer, the section's offset plus the block number.
`L` sits at offset 0, so a layer number is its own position, and no `L` range
can reach another section by running past the end of the stack.

Nothing here imports torch, Forge or Gradio.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SECTION_SIZE = 1000
_SECTIONS = ("L", "IN", "M", "OUT", "TXT")
#: Sections one range may run across, in the order the model runs them.
_UNET_SECTIONS = frozenset({"IN", "M", "OUT"})

#: One block name, as a rule writes it. `MID` is the other common spelling of
#: `M00`, and the text fusion stage is a single place with no number.
TAG_PATTERN = r"(?:IN|OUT|L|M)\s*\d{1,3}|MID|TXT"
_TAG = re.compile(r"^(IN|OUT|L|M)\s*(\d{1,3})$", re.IGNORECASE)

_PREFIXES = ("model.diffusion_model.", "net.")

#: Anchored at the root: Anima's `llm_adapter.blocks` and Krea 2's
#: `txtfusion.layerwise_blocks` are numbered too, and are not the main stack.
_PATHS = (
    ("L", re.compile(r"^blocks\.(\d+)(?:\.|$)")),
    ("IN", re.compile(r"^input_blocks\.(\d+)(?:\.|$)")),
    ("OUT", re.compile(r"^output_blocks\.(\d+)(?:\.|$)")),
)
_SINGLE_PATHS = (
    ("M", re.compile(r"^middle_block(?:\.|$)")),
    ("TXT", re.compile(r"^txtfusion(?:\.|$)")),
)


def _position(section: str, number: int) -> int:
    return _SECTIONS.index(section) * _SECTION_SIZE + number


def section_of(position: int) -> str:
    return _SECTIONS[position // _SECTION_SIZE]


def parse_tag(tag: str) -> int | None:
    """The position a block name stands for, or None when it is not one."""
    text = tag.strip().upper()
    if text == "TXT":
        return _position("TXT", 0)
    if text == "MID":
        return _position("M", 0)
    match = _TAG.match(text)
    return _position(match.group(1), int(match.group(2))) if match else None


def label(position: int) -> str:
    section = section_of(position)
    return section if section == "TXT" else f"{section}{position % _SECTION_SIZE:02d}"


def range_label(start: int, end: int) -> str:
    """`L05-L09`, or `L05` for a range of one block."""
    return label(start) if start == end else f"{label(start)}-{label(end)}"


def can_span(start: int, end: int) -> bool:
    """Whether one range may hold both ends: the same section, or the three
    parts of a UNet, which run one after the other."""
    sections = {section_of(start), section_of(end)}
    return len(sections) == 1 or sections <= _UNET_SECTIONS


def block_position(name: str) -> int | None:
    """The block a module path belongs to, relative to the diffusion model.

    None for everything outside the numbered blocks -- embedders, the final
    layer -- which a rule cannot name and which merge at the base."""
    for section, pattern in _PATHS:
        match = pattern.match(name)
        if match:
            return _position(section, int(match.group(1)))
    for section, pattern in _SINGLE_PATHS:
        if pattern.match(name):
            return _position(section, 0)
    return None


@dataclass(frozen=True)
class BlockLayout:
    """The blocks one model has, in the order it runs them.

    `modules` pairs each block with the module paths inside it. Empty when only
    the block names are known, and then nothing can be said about targets.
    """

    positions: tuple[int, ...]
    modules: tuple[tuple[int, str], ...] = ()

    @property
    def sections(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(section_of(p) for p in self.positions))

    @property
    def labels(self) -> list[str]:
        return [label(p) for p in self.positions]

    @property
    def is_unet(self) -> bool:
        return {"IN", "OUT"} <= set(self.sections)

    @property
    def is_krea2(self) -> bool:
        return {"L", "TXT"} <= set(self.sections)

    def count(self, section: str) -> int:
        return sum(1 for p in self.positions if section_of(p) == section)

    def describe(self) -> str:
        """`IN00-IN08, M00 and OUT00-OUT08`"""
        parts = []
        for section in self.sections:
            own = [p for p in self.positions if section_of(p) == section]
            parts.append(range_label(own[0], own[-1]))
        return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"

    def has_module(self, target: str, start: int, end: int) -> bool:
        """Whether a target names anything in a range of blocks. The same
        containment test the merge applies, so the two cannot disagree."""
        return any(start <= p <= end and target in name for p, name in self.modules)


def layout_from_names(names) -> BlockLayout | None:
    """The layout of a set of module paths, or None when nothing is numbered."""
    modules = []
    for name in names:
        position = block_position(name)
        if position is not None:
            modules.append((position, name))
    if not modules:
        return None
    modules = tuple(dict.fromkeys(modules))
    return BlockLayout(tuple(sorted({p for p, _ in modules})), modules)


def layout_from_keys(keys) -> BlockLayout | None:
    """The same, from the tensor names of a .safetensors header."""
    names = {}
    for key in keys:
        for prefix in _PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        # The last part is the tensor (`weight`, `scale`); the rest is what the
        # merge knows the module by.
        names[key.rpartition(".")[0]] = None
    return layout_from_names(names)


def as_layout(blocks) -> BlockLayout | None:
    """A layout from whatever the caller has: one already, the labels the
    Inspector records, or a plain count of `L` blocks."""
    if not blocks:
        return None
    if isinstance(blocks, BlockLayout):
        return blocks
    if isinstance(blocks, int):
        return BlockLayout(tuple(range(blocks)))
    positions = [parse_tag(str(b)) for b in blocks]
    return BlockLayout(tuple(p for p in positions if p is not None)) if any(p is not None for p in positions) else None


def supports_block_weights(layout: BlockLayout | None, is_anima: bool) -> bool:
    """Whether per-block rules are offered for a model.

    Anima by its declared family, because a bare `blocks.<N>` stack is a shape
    other architectures share and none of them has been tried. Krea 2 and the
    SD UNets by the structure only they have.
    """
    return layout is not None and (
        (is_anima and layout.count("L") > 0) or layout.is_krea2 or layout.is_unet
    )


#: What to type, per kind of model: an example, and the names worth knowing.
def syntax_hint(layout: BlockLayout) -> tuple[str, str]:
    if layout.is_unet:
        return (
            "IN04-IN08:attn2:0.30",
            "attn1 is self-attention, attn2 reads the prompt, ff is the MLP, and "
            "in_layers / out_layers are the convolutions",
        )
    if layout.is_krea2:
        return (
            "L10-L19:attn:0.30",
            "attn is attention and mlp is the MLP; attn.wq, mlp.down and the like "
            "name a single layer. TXT is the text fusion stage, as in TXT:0.20",
        )
    return (
        "L05-L09:self_attn.q_proj self_attn.k_proj:0.08",
        "self_attn, cross_attn and mlp cover whole parts of a block",
    )
