"""What a loaded Forge engine says it can do, normalised.

Forge's `model_config` already declares everything needed to compose a
checkpoint: which text encoders the architecture consumes (`clip_target`), the
namespaces its components live under (`text_encoder_key_prefix`,
`vae_key_prefix`), and what kind of latent space it works in
(`latent_format`). This module reads those values and nothing else.

It deliberately does NOT look at `type(model_config).__name__`. Forge renames
and adds classes; a capability-equivalent config under a new name has to keep
working without an edit here. Forge's own dispatch uses `huggingface_repo`
(`if "Anima" in guess.huggingface_repo`), so that string is fair game as
corroborating evidence -- it fails exactly when Forge fails, never earlier.

Two details of Forge's loader shape this module:

1. `clip_target` is a *method* until `split_state_dict` runs
   `guess.clip_target = guess.clip_target(sd)`, after which it is a dict.
   Both forms are normalised here.
2. `clip_target` is state-dict-conditional for Flux, Chroma, Lumina2 and
   QwenImage, and is evaluated after the additional state dicts are merged.
   Supply no CLIP-L to a Flux load and Forge simply returns one target fewer,
   silently. A shorter list is therefore a fact to report, never an error --
   detecting a *missing* slot is the caller's job, by comparing against policy.

Nothing here imports Forge, Gradio, or touches the filesystem, so the whole
module is testable against small fakes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

# Values Forge puts in `unet_config["image_model"]`. This is a hint for
# presentation and for the `generic_discovery` flag -- never a compatibility
# key. A family missing from here still produces a fully usable profile,
# because the slots come from `clip_target`.
KNOWN_FAMILIES = frozenset(
    {
        "flux",
        "flux2",
        "chroma",
        "lumina2",
        "anima",
        "wan2.1",
        "qwen_image",
        "krea2",
        "ernie",
        "pid",
        "qwen_image21",
        # Native since Forge be6fa5d4, and still registered by its extension.
        "moss_image",
        # Added by extensions, not by Forge Neo itself.
        "flux3",
        "iris",
        "fibo2",
    }
)

# The prefix that marks the modern convention of shipping components as
# separate files. Declared by Forge itself, so it survives renames.
MODULAR_TEXT_PREFIX = "text_encoders."

# A model whose "latent" is the RGB image itself. It has no autoencoder, so it
# gets no VAE slot. This is capability, not purpose: PiD (an i2i upscaler) and
# Iris 3B (a text-to-image model, from an extension) both carry it.
PIXEL_SPACE_LATENT_FORMAT = "RGB"

# What no capability tells apart. PiD and Iris declare the same latent format,
# the same prefixes and one text encoder each, so whether a model generates
# images at all is the one thing decided by family name here.
NON_GENERATIVE_FAMILIES = frozenset({"pid"})


class ForgeCapabilityError(Exception):
    """A Forge config did not expose a capability the composition needs."""


@dataclass(frozen=True)
class ForgeComponentTarget:
    """One component the architecture consumes.

    `forge_target` is the role ("qwen3_06b", "clip_l", "vae").
    `internal_prefixes` are the namespaces its tensors occupy inside the
    engine, already terminated with a dot.
    """

    forge_target: str
    internal_prefixes: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class ForgeCapabilityProfile:
    family_hint: str
    huggingface_repo: str
    text_targets: tuple[ForgeComponentTarget, ...]
    vae_target: ForgeComponentTarget | None
    text_encoder_key_prefix: tuple[str, ...]
    vae_key_prefix: tuple[str, ...]
    latent_format_name: str
    uses_modular_convention: bool
    is_generative: bool
    generic_discovery: bool
    semantic_fingerprint: str
    diagnostic_fingerprint: str


def _require(config, attribute: str):
    value = getattr(config, attribute, None)
    if value is None:
        raise ForgeCapabilityError(
            f"The loaded Forge model config does not expose {attribute!r}, which is "
            f"required to resolve components. Observed config: {_describe(config)}."
        )
    return value


def _describe(config) -> str:
    cls = type(config)
    return f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__name__', '?')}"


def _resolve_clip_target(config) -> dict:
    """`clip_target` as a dict, whether it is still a method or already resolved.

    Forge mutates the attribute in place during `split_state_dict`, so which
    form is present depends on whether the engine has been loaded yet.
    """
    if not hasattr(config, "clip_target"):
        raise ForgeCapabilityError(
            f"The loaded Forge model config does not expose 'clip_target', which is "
            f"required to resolve text encoders. Observed config: {_describe(config)}."
        )

    target = config.clip_target
    if callable(target):
        try:
            target = target({})
        except TypeError:
            # Some configs declare clip_target(self, state_dict) without a
            # default; a bound method still needs the argument.
            target = target(state_dict={})

    if not isinstance(target, dict):
        raise ForgeCapabilityError(
            f"'clip_target' resolved to {type(target).__name__}, not a mapping of "
            f"component namespaces. Observed config: {_describe(config)}."
        )
    return target


def _split_target(raw: str) -> tuple[str, tuple[str, ...]]:
    """`"qwen3_06b.transformer"` -> `("qwen3_06b", ("qwen3_06b.transformer.",))`.

    The role is the first segment; the whole key is the namespace Forge filters
    on, which it does as `key + "."`.
    """
    role = raw.split(".", 1)[0]
    return role, (raw if raw.endswith(".") else raw + ".",)


def _as_prefix_tuple(value) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def declared_family(config) -> str:
    """Forge's `image_model` for this architecture.

    `huggingface_guess.guess` drops it from the config it returns, once it has
    matched one, so on a loaded engine only the class still declares it.
    """
    for owner in (config, type(config)):
        declared = getattr(owner, "unet_config", None)
        if isinstance(declared, dict) and declared.get("image_model"):
            return str(declared["image_model"])
    return ""


def _latent_format_name(config) -> str:
    latent = getattr(config, "latent_format", None)
    if latent is None:
        return ""
    # Forge assigns the class itself (`latent_format = latent.Wan21`), but an
    # instance would be just as meaningful.
    return getattr(latent, "__name__", None) or type(latent).__name__


def _fingerprint(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


def capability_profile_from_engine(engine) -> ForgeCapabilityProfile:
    """Read an already-instantiated Forge engine into a normalised profile.

    Raises `ForgeCapabilityError` naming the exact capability that is missing,
    so a future Forge that drops one fails loudly instead of silently falling
    back to a stale assumption.
    """
    config = getattr(engine, "model_config", None)
    if config is None:
        raise ForgeCapabilityError(
            "The object passed in has no 'model_config'; it does not look like a "
            "loaded Forge engine."
        )

    clip_target = _resolve_clip_target(config)
    text_prefix = _as_prefix_tuple(_require(config, "text_encoder_key_prefix"))
    vae_prefix = _as_prefix_tuple(_require(config, "vae_key_prefix"))

    text_targets = []
    for raw, bucket in clip_target.items():
        role, prefixes = _split_target(str(raw))
        text_targets.append(
            ForgeComponentTarget(
                forge_target=role,
                internal_prefixes=prefixes,
                kind="text_encoder",
            )
        )

    family_hint = declared_family(config)
    repo = str(getattr(config, "huggingface_repo", "") or "")
    latent_name = _latent_format_name(config)

    # Forge declares a VAE prefix for every config, pixel-space ones included,
    # but a model that never leaves pixel space has nothing to decode with.
    vae_target = None
    if latent_name != PIXEL_SPACE_LATENT_FORMAT:
        vae_target = ForgeComponentTarget(
            forge_target="vae",
            internal_prefixes=vae_prefix,
            kind="vae",
        )

    semantic = _fingerprint(
        family_hint,
        repo,
        "|".join(f"{t.forge_target}:{'/'.join(t.internal_prefixes)}" for t in text_targets),
        "/".join(vae_prefix),
        "/".join(text_prefix),
        latent_name,
    )
    diagnostic = _fingerprint(semantic, _describe(config))

    return ForgeCapabilityProfile(
        family_hint=family_hint,
        huggingface_repo=repo,
        text_targets=tuple(text_targets),
        vae_target=vae_target,
        text_encoder_key_prefix=text_prefix,
        vae_key_prefix=vae_prefix,
        latent_format_name=latent_name,
        uses_modular_convention=MODULAR_TEXT_PREFIX in text_prefix,
        is_generative=family_hint not in NON_GENERATIVE_FAMILIES,
        generic_discovery=family_hint not in KNOWN_FAMILIES,
        semantic_fingerprint=semantic,
        diagnostic_fingerprint=diagnostic,
    )


def encoder_state_dict_for_saving(state_dict: dict, model_config) -> dict:
    """A loaded encoder's state dict under the names a checkpoint is read by.

    Runs before `process_clip_state_dict_for_saving`, which only adds the
    outer prefix. Two things in between are left to nobody:

    * Forge reads a modern encoder from `qwen3_06b.transformer.` but builds a
      module with no `transformer` level, so its own names come out as
      `qwen3_06b.model.*`. Saved like that the encoder is in the file and
      invisible: the checkpoint opens without an error and without it.
      Encoders that do have the level (CLIP, T5) already match.
    * CLIP's token embedding is wrapped to serve textual inversions, and the
      wrapper lists the same tensor again as `token_embedding.wrapped.weight`.
      No loader reads that name, and it added 405 MB to an SDXL checkpoint.

    Anima's LLM Adapter sits in the same module but belongs to the diffusion
    model, so it keeps its name and `fix_anima_state_dict_keys` moves it back.
    """
    moved = {}
    if hasattr(model_config, "clip_target"):
        for raw in _resolve_clip_target(model_config):
            role, (namespace,) = _split_target(str(raw))
            if namespace == f"{role}." or any(k.startswith(namespace) for k in state_dict):
                continue
            moved[f"{role}."] = namespace

    out = {}
    for key, value in state_dict.items():
        if key.endswith("token_embedding.wrapped.weight") and key.replace(".wrapped.", ".") in state_dict:
            continue
        role = key.split(".", 1)[0] + "."
        if role in moved and not key.startswith(f"{role}llm_adapter."):
            key = moved[role] + key[len(role):]
        out[key] = value
    return out


def vae_key_prefix_for_saving(model_config, default: str = "first_stage_model.") -> str:
    """The namespace this architecture writes its VAE under.

    Used as the fallback when `process_vae_state_dict_for_saving` refuses a
    hand-built state dict. The prefix is declared by the config itself, so a
    renamed or newly added architecture lands in the right namespace without a
    name check here.
    """
    prefixes = getattr(model_config, "vae_key_prefix", None)
    if not prefixes:
        return default
    if isinstance(prefixes, str):
        return prefixes
    try:
        return prefixes[0]
    except (IndexError, TypeError):
        return default


def is_anima_profile(profile: ForgeCapabilityProfile) -> bool:
    """Anima by structural evidence, never by Python class name.

    Forge itself decides this with `"Anima" in guess.huggingface_repo`, so both
    signals are accepted: the declared family and the declared repository.
    """
    if profile.family_hint == "anima":
        return True
    return "anima" in profile.huggingface_repo.lower()
