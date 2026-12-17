"""Cross-generation Anima block remapping for checkpoint merges.

Each Anima generation was produced by *inserting* new transformer blocks in
between the previous generation's blocks (28 -> 40 -> 52), rather than by
appending them. A name-for-name merge therefore lines up `blocks.5` of a 28
block model with `blocks.5` of a 40 block model, which are different layers --
the result is noise.

Forge already solves this for LoRAs in
`extensions-builtin/sd_forge_lora/networks.py::process_anima`, but only there;
model merges get no such treatment. This module reuses Forge's own mapping
tables so a merge can bridge two generations.

The tables are not module-level constants in Forge -- they're locals inside
process_anima -- so instead of copying them (and risking drift when a new
generation lands) we *execute* process_anima against a synthetic LoRA whose
tensors carry their own block index, then read the mapping back out. The
vendored tables below are only a fallback for when that probe fails.

Mapping terminology, matching the manifests published by
https://github.com/shin131002/ComfyUI-Anima-Remap (MIT), whose 28/40, 40/52
and 28/52 tables were verified to agree with Forge's exactly:

  target  an index in the LARGER (newer) model -- the merge output's base
  source  an index in the SMALLER (older) model
  frozen  a target block carried over from the older generation; it has a
          real source counterpart, so it can be merged
  inserted a target block created by the expansion; it has no counterpart in
          the older model and is left at the base model's own weights
"""

from __future__ import annotations

import re

ANIMA_BLOCK_SIZES = (28, 40, 52)

# Fallback only -- see module docstring. Index = target block, value = source
# block. Copied from networks.py::process_anima.
_FALLBACK_TARGET_TO_SOURCE: dict[tuple[int, int], list[int]] = {
    (28, 40): [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 16, 17, 18, 18, 19, 20, 20, 21, 22, 22, 23, 24, 24, 25, 26, 27],
    (28, 52): [0, 1, 1, 1, 2, 3, 3, 3, 4, 5, 5, 5, 6, 7, 7, 7, 8, 9, 9, 9, 10, 11, 11, 11, 12, 13, 14, 14, 14, 15, 16, 16, 16, 17, 18, 18, 18, 19, 20, 20, 20, 21, 22, 22, 22, 23, 24, 24, 24, 25, 26, 27],
    (40, 52): [0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 11, 12, 13, 14, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 22, 23, 23, 24, 25, 26, 26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 35, 35, 36, 37, 38, 39],
}

# The main transformer blocks sit at the ROOT of the DiT: "blocks.<N>..." in a
# module path relative to diffusion_model, or "<root>.blocks.<N>..." on disk,
# where <root> is one of the prefixes Forge's loader accepts (backend/loader.py
# ::preprocess_state_dict normalises to "model.diffusion_model." / "net.").
#
# Anchoring matters. Anima checkpoints carry other sub-modules that have their
# own, unrelated indexed block stacks:
#
#   model.diffusion_model.llm_adapter.blocks.<N>....             (all generations)
#   net.anima_v2_connector.semantic_resampler.blocks.<N>....     (3.8B v1.1+)
#
# Both match a loose ".blocks.<N>." search, and remapping either would corrupt a
# component that the 28/40/52 expansion never touched. Anchoring to the root
# excludes them structurally, which is why this does NOT use a list of known
# sub-module names -- that list would silently go stale the next time upstream
# adds or renames a component, as happened with the v1.1 "Semantic Connector v2".
_BLOCK_RE = re.compile(r"^(blocks\.)(\d+)(\.|$)")
_DISK_BLOCK_RE = re.compile(r"^(?:net\.|model\.diffusion_model\.)?blocks\.(\d+)\.")


def main_block_index(name: str) -> int | None:
    """Main-stack block index for a module path relative to diffusion_model,
    or None if this path isn't a root-level block."""
    m = _BLOCK_RE.match(name)
    return int(m.group(2)) if m else None



def block_count_from_keys(keys) -> int | None:
    """Highest main transformer block index + 1, read straight from
    .safetensors key names -- no engine, no tensor loads. Returns None when
    the checkpoint has no block-list structure.

    Only root-level blocks count: nested stacks such as the llm_adapter's or
    the v1.1 semantic connector's are structurally excluded by the anchor."""
    best = -1
    for k in keys:
        m = _DISK_BLOCK_RE.match(k)
        if m:
            idx = int(m.group(1))
            if idx > best:
                best = idx
    return best + 1 if best >= 0 else None


class AnimaRemapError(RuntimeError):
    pass


def _probe_target_to_source(src_blocks: int, dst_blocks: int) -> list[int] | None:
    """Derives target -> source by running Forge's own process_anima over a
    synthetic LoRA. Each tensor's single element is its source block index,
    so reading element t back after the call yields the source that Forge
    would have mapped onto target block t. Returns None if the probe can't
    run, in which case the caller falls back to the vendored table."""
    try:
        import torch

        import networks  # type: ignore

        process_anima = getattr(networks, "process_anima", None)
        if process_anima is None:
            return None

        probe = {f"diffusion_model.blocks.{s}.weight": torch.tensor([float(s)]) for s in range(src_blocks)}
        if not process_anima(probe, dst_blocks):
            return None

        mapping: list[int] = []
        for t in range(dst_blocks):
            entry = probe.get(f"diffusion_model.blocks.{t}.weight")
            if entry is None:
                return None
            mapping.append(int(entry.item()))
        return mapping
    except Exception:
        return None


def target_to_source(src_blocks: int, dst_blocks: int) -> list[int]:
    """target block index -> source block index, for every target block."""
    if src_blocks == dst_blocks:
        return list(range(dst_blocks))
    if src_blocks > dst_blocks:
        raise AnimaRemapError(
            f"Cannot remap a larger Anima model onto a smaller one ({src_blocks} -> {dst_blocks} blocks). "
            "Use the model with more blocks as Primary Model (A)."
        )

    mapping = _probe_target_to_source(src_blocks, dst_blocks)
    if mapping is None:
        mapping = _FALLBACK_TARGET_TO_SOURCE.get((src_blocks, dst_blocks))
    if mapping is None or len(mapping) != dst_blocks:
        raise AnimaRemapError(f"No Anima block mapping is known for {src_blocks} -> {dst_blocks} blocks.")
    return mapping


def split_frozen_inserted(mapping: list[int]) -> tuple[dict[int, int], dict[int, int]]:
    """Splits target -> source into the frozen blocks (first occurrence of
    each source: a genuine one-to-one counterpart) and the inserted blocks
    (every later occurrence: a block the expansion created by copying an
    existing one, with no counterpart of its own)."""
    frozen: dict[int, int] = {}
    inserted: dict[int, int] = {}
    seen: set[int] = set()
    for target, source in enumerate(mapping):
        if source in seen:
            inserted[target] = source
        else:
            frozen[target] = source
            seen.add(source)
    return frozen, inserted


# How an inserted block is written when a cross-generation merge reaches it.
#
# BLEND is what this module has always done: treat the block the insert was
# deep-copied from as its counterpart and lerp towards it.
#
# DELTA is the write rule the ComfyUI "Anima Delta Mix" node pack uses
# (bestluner-create/Anima-Delta-Mix): never average two checkpoints inside one
# insert, and instead add the direction the donor has moved away from the
# floor it shares an origin with --
#
#     insert += r * (donor[src] - kept[src])
#
# where `kept` is Model A's OWN frozen block carrying that same source index,
# as it stands after the merge (see `kept_target_for_insert`). At r=1 with an
# unmerged stem this lands the insert exactly where the donor's block sits
# relative to its neighbour, rather than halfway between two models.
EXTEND_RULE_BLEND = "blend"
EXTEND_RULE_DELTA = "delta"
EXTEND_RULES = (EXTEND_RULE_BLEND, EXTEND_RULE_DELTA)


def kept_target_for_insert(
    frozen: dict[int, int], inserted: dict[int, int]
) -> dict[int, int]:
    """Maps an inserted block's target index to the target index of the FROZEN
    block that carries the same source -- the "kept floor" the Delta Mix write
    rule measures the donor against.

    Every inserted block is a later occurrence of a source that some frozen
    block already claimed (that is what `split_frozen_inserted` means by
    inserted), so each one has exactly one kept counterpart."""
    source_to_kept = {source: target for target, source in frozen.items()}
    return {
        target: source_to_kept[source]
        for target, source in inserted.items()
        if source in source_to_kept
    }


def kept_precedes_insert(kept_for_insert: dict[int, int]) -> bool:
    """True when every kept floor sits BEFORE the insert that reads it.

    `_merge_module_tree` walks `named_modules()`, which visits a ModuleList in
    index order, and it writes each block in place. So a delta read of block
    `kept` from inside block `target` sees the merged stem exactly when
    kept < target -- which is what the Delta Mix node gets by lerping the whole
    stem in a separate pass first. It holds for all three Anima mappings; this
    is the assertion that says so out loud rather than the merge silently
    mixing pre- and post-merge floors if a future generation breaks it."""
    return all(kept < target for target, kept in kept_for_insert.items())


def make_kept_translator(frozen: dict[int, int], inserted: dict[int, int]):
    """Returns f(name_in_A) -> the name of the A-SIDE block the Delta Mix rule
    subtracts (the kept floor sharing this insert's source), or None for
    anything that isn't an inserted block.

    Unlike `make_name_translator` and `make_extend_translator`, both sides of
    this lookup are Model A: the rule compares the donor against the chassis's
    own inherited floor, not against a second file."""
    kept_for_insert = kept_target_for_insert(frozen, inserted)

    def kept(name: str) -> str | None:
        target = main_block_index(name)
        if target is None:
            return None
        source = kept_for_insert.get(target)
        if source is None:
            return None
        m = _BLOCK_RE.match(name)
        return f"blocks.{source}" + name[m.end(2) :]

    return kept


def block_count(diffusion_model) -> int | None:
    """Number of main transformer blocks, or None if this isn't a block-list
    architecture."""
    blocks = getattr(diffusion_model, "blocks", None)
    try:
        return len(blocks) if blocks is not None else None
    except TypeError:
        return None


def is_anima_engine(engine) -> bool:
    """Anima by what the config declares, never by its Python class name.

    Forge renames and adds configs; it decides this itself with
    `"Anima" in guess.huggingface_repo`, so reading the same declarations means
    this breaks exactly when Forge breaks, never a release earlier.
    """
    try:
        from . import host
        from .forge_capabilities import capability_profile_from_engine, declared_family, is_anima_profile

        if host.is_reforge():
            # ComfyUI's config has no map of text encoders to profile, and declares the family itself.
            return declared_family(engine.model_config) == "anima"
        return is_anima_profile(capability_profile_from_engine(engine))
    except Exception:
        # An engine that cannot even be profiled is not one this path handles.
        return False


def target_to_source_from_manifest(manifest, src_blocks: int, dst_blocks: int):
    """Rebuild the full target -> source list from a release's own manifest.

    Both official expansions ship the map they were built with: Anima-2.9B in
    `expand_manifest.json`, Anima-3.8B in its safetensors metadata, each as an
    `inserted_to_source` mapping of only the *inserted* positions. Every other
    target block takes the next source block in order, which is what makes the
    partial map sufficient.

    Reading it means a future generation works without editing the vendored
    tables. Returns None whenever the manifest cannot be trusted -- a partial
    or malformed map is refused rather than patched up, because a silently
    wrong block mapping corrupts a merge in a way no test downstream would
    catch.
    """
    if not isinstance(manifest, dict) or not manifest:
        return None

    inserted: dict[int, int] = {}
    try:
        for key, value in manifest.items():
            inserted[int(key)] = int(value)
    except (TypeError, ValueError):
        return None

    if len(inserted) != dst_blocks - src_blocks:
        return None

    mapping: list[int] = []
    next_source = 0
    for target in range(dst_blocks):
        if target in inserted:
            mapping.append(inserted[target])
        else:
            mapping.append(next_source)
            next_source += 1

    if next_source != src_blocks or any(s >= src_blocks for s in mapping):
        return None
    return mapping


def make_extend_translator(inserted: dict[int, int]):
    """Returns f(name_in_A) -> the B-side name of the block this inserted
    block was originally copied from, or None for anything that isn't an
    inserted block.

    Each generation created its new blocks by deep-copying an existing one at
    initialization, so that source block is the closest thing the older model
    has to a counterpart -- see `inserted_to_source` in the Anima-Remap
    manifests. The two have since diverged in training, which is why blending
    them is opt-in rather than the default."""

    def extend(name: str) -> str | None:
        target = main_block_index(name)
        if target is None:
            return None
        source = inserted.get(target)
        if source is None:
            return None
        m = _BLOCK_RE.match(name)
        return f"blocks.{source}" + name[m.end(2) :]

    return extend


def make_name_translator(frozen: dict[int, int]):
    """Returns f(name_in_A) -> name_in_B, or None when the A-side module has
    no counterpart in B (an inserted block) and must be left alone.

    Anything that isn't a root-level block -- the llm_adapter, the v1.1
    semantic connector, embedders, final_layer -- is returned untouched."""

    def translate(name: str) -> str | None:
        target = main_block_index(name)
        if target is None:
            return name
        source = frozen.get(target)
        if source is None:
            return None
        m = _BLOCK_RE.match(name)
        return f"blocks.{source}" + name[m.end(2) :]

    return translate
