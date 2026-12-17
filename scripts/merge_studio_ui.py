import datetime
import html
import json
import os
import shutil
import sys
import traceback

import gradio as gr

from modules import call_queue, script_callbacks, sd_models, shared
from modules.ui_common import create_refresh_button
from modules.ui_components import FormRow, InputAccordion

_EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EXT_ROOT not in sys.path:
    sys.path.insert(0, _EXT_ROOT)

from merge_studio import (  # noqa: E402
    anima_remap,
    aux_inspector,
    checkpoint_merge,
    checkpoint_quantize,
    component_recipes,
    component_ui,
    block_layout,
    elemental_weights,
    host,
    lora_bake,
    lora_extract,
    lora_labels,
    lora_merge,
    lora_tags,
    merge_modes,
    multi_sum,
    quant_repair,
    recipe_check,
    trial_merges,
)
from merge_studio.architecture_guess import guess_architecture  # noqa: E402
from merge_studio.cancellation import Cancelled, cancellable  # noqa: E402
from merge_studio.console_progress import ConsoleProgress  # noqa: E402
from merge_studio.checkpoint_inspector import (  # noqa: E402
    available_vaes,
    format_badges_html,
    format_recipe_dashboard_html,
    get_model_family,
    inspect_checkpoint,
    read_safetensors_header,
)
from merge_studio.merge_precision import MERGE_PRECISION_CHOICES, MERGE_PRECISION_LABEL_TO_KEY  # noqa: E402
from merge_studio.quant_profiles import offers_text_stage  # noqa: E402
from merge_studio.quant_utils import OUTPUT_FORMAT_CHOICES, debug_print  # noqa: E402


#: Whether the LoRA extraction tab is offered.
#:
#: Hidden from 2026-09-19 to 2026-12-08 because nine minutes on an AMD GPU for
#: the smallest Anima looked out of proportion to the result. Back on at
#: Eduardo's request, to extract a finetune's difference from its base
#: (Juggernaut MOSS minus MOSS Base) on the NVIDIA machine.
SHOW_EXTRACT_TAB = True

NONE_LABEL = "(none)"
ORIGINAL_VAE_LABEL = "Original / Merge from Models"
NO_VAE_LABEL = "None (Strip VAE)"


def _vae_choices() -> list[str]:
    vaes = available_vaes()
    return [ORIGINAL_VAE_LABEL, NO_VAE_LABEL] + sorted(vaes.keys())


_checkpoint_info_cache: dict[tuple[str, float], dict] = {}


def _get_cached_checkpoint_info(name: str) -> dict | None:
    if not name:
        return None
    try:
        path = _checkpoint_path(name)
        mtime = os.path.getmtime(path) if os.path.exists(path) else 0
        cache_key = (path, mtime)
        if cache_key in _checkpoint_info_cache:
            return _checkpoint_info_cache[cache_key]
        info = inspect_checkpoint(path)
        _checkpoint_info_cache[cache_key] = info
        return info
    except Exception:
        return None


def primary_badge_handler(p_name: str, s_name: str, t_name: str):
    p_info = _get_cached_checkpoint_info(p_name)
    s_info = _get_cached_checkpoint_info(s_name)
    t_info = _get_cached_checkpoint_info(t_name)

    p_html = format_badges_html(p_info) if p_info else ""
    s_html = format_badges_html(s_info, compatible_with_info=p_info) if s_info else ""
    t_html = format_badges_html(t_info, compatible_with_info=p_info) if t_info else ""
    return p_html, s_html, t_html


def secondary_badge_handler(p_name: str, s_name: str):
    p_info = _get_cached_checkpoint_info(p_name)
    s_info = _get_cached_checkpoint_info(s_name)
    return format_badges_html(s_info, compatible_with_info=p_info) if s_info else ""


def tertiary_badge_handler(p_name: str, t_name: str):
    p_info = _get_cached_checkpoint_info(p_name)
    t_info = _get_cached_checkpoint_info(t_name)
    return format_badges_html(t_info, compatible_with_info=p_info) if t_info else ""


def _module_choices() -> list[str]:
    """Text encoders and VAEs, from the same list Forge offers as Additional
    Modules -- so what can be inspected here matches what can actually be
    loaded alongside a checkpoint."""
    try:
        from modules_forge import main_entry

        if not getattr(main_entry, "module_list", None):
            main_entry.refresh_models()
        return sorted(main_entry.module_list.keys())
    except Exception:
        try:
            return sorted(available_vaes().keys())
        except Exception:
            return []


# One list for every inspectable model. The prefix is only there so the
# entries stay grouped and typing "lora" narrows the list -- what a file
# actually is gets decided from its header, not from which pool it came out of.
_POOL_PREFIXES = (("Checkpoint", "ckpt"), ("LoRA", "lora"), ("Module", "module"))


def _inspect_choices() -> list:
    def _safe(fn):
        try:
            return sorted(fn())
        except Exception:
            return []

    out = [f"[ckpt] {n}" for n in _safe(sd_models.checkpoint_tiles)]
    # The value stays "[lora] <name>" for `_inspect_path`; only the text shown
    # carries the readable name.
    out += [
        (f"[lora] {label}", f"[lora] {name}")
        for label, name in _safe(lambda: lora_labels.lora_choices(lora_bake.available_loras()))
    ]
    out += [f"[module] {n}" for n in _safe(_module_choices)]
    return out


def _inspect_path(entry: str) -> str:
    """Resolves a prefixed dropdown entry back to a file path."""
    label, _, name = entry.partition("] ")
    pool = label.lstrip("[")

    if pool == "lora":
        path = lora_bake.available_loras().get(name)
    elif pool == "module":
        path = None
        try:
            from modules_forge import main_entry

            path = (main_entry.module_list or {}).get(name)
        except Exception:
            pass
        path = path or available_vaes().get(name)
    else:
        return _checkpoint_path(name or entry)

    if not path:
        raise ValueError(f"Not found: {name}")
    return path


def run_inspection_handler(entry: str) -> str:
    """Inspects whatever was selected, choosing the card from what the file
    says it is rather than from where it was listed -- so a LoRA sitting in
    the checkpoints folder still reads as a LoRA."""
    if not entry:
        return "<div style='padding: 20px; color: #9ca3af;'>Select a model above to inspect it.</div>"
    try:
        path = _inspect_path(entry)
        kind = aux_inspector.detect_file_kind(path)
        if kind == "lora":
            return aux_inspector.format_lora_dashboard_html(aux_inspector.inspect_lora(path))
        if kind == "module":
            return aux_inspector.format_module_dashboard_html(aux_inspector.inspect_module(path))
        return format_recipe_dashboard_html(inspect_checkpoint(path))
    except Exception as e:
        return _err_html(e)

FORMAT_LABEL_TO_KEY = dict(OUTPUT_FORMAT_CHOICES)

COMPATIBLE_MODELS_NOTE = (
    f"**Which models work here:** anything {'reForge' if host.is_reforge() else 'Forge Neo'} can load as a normal checkpoint through the standard model loader "
    "(SD1, SDXL, Flux, Anima, etc.) in plain precision (fp16/bf16) or quantized via the MixedPrecisionOps system "
    "(fp8/int8/nvfp4/mxfp8/convrot). **Does NOT work** for Nunchaku/SVDQuant checkpoints or GGUF/nf4/fp4 storage — "
    "those store weights in a completely different way and are rejected with a clear error instead of producing a "
    "broken file."
)

# The modes, their labels and what each one needs are declared once, in
# `merge_modes.MERGE_MODES`. The picker, the field visibility and the
# recipe all read from there; none of them keeps its own list.
INTERP_CHOICES = [(mode.label, mode.key) for mode in merge_modes.MERGE_MODES]
INTERP_LABEL_TO_KEY = dict(INTERP_CHOICES)
INTERP_KEY_TO_LABEL = {key: label for label, key in INTERP_CHOICES}


def _checkpoint_path(name: str) -> str:
    info = sd_models.checkpoint_aliases.get(name)
    if info is None:
        raise ValueError(f"Checkpoint not found: {name}")
    return info.filename


def _lora_architecture_warning(checkpoint_name: str, loras) -> str:
    """Names the LoRAs made for another architecture than the checkpoint.

    `loras` holds (name, path) pairs. Returns "" when they match, or when
    either side's architecture is unknown -- this only warns, it never blocks,
    because a header the classifier misreads must not stop a bake.
    """
    try:
        header, _ = read_safetensors_header(_checkpoint_path(checkpoint_name))
        detector = guess_architecture(header, "").detector
        mismatched = lora_labels.architecture_mismatches(detector, loras)
    except Exception:
        return ""
    if not mismatched:
        return ""
    wanted = lora_labels.CHECKPOINT_TO_LORA_LABEL[detector]
    listed = ", ".join(f"{name} ({'/'.join(sorted(archs))})" for name, archs in mismatched)
    return (
        f"These LoRAs look made for another architecture than the Primary Model ({wanted}): "
        f"{listed}. Baking them may change nothing or damage the result."
    )


def _err_html(e: Exception) -> str:
    debug_print(f"error:\n{traceback.format_exc()}")
    return f"<div class='error'>Error: {e}</div>"


# comfy-kitchen's compiled W4A8/W6A8 path needs SM 8.0; INT8 and W4A4 have Turing
# kernels. Below 8.0 these two formats fall back to its generic torch operations.
OUTPUT_FORMAT_SPEED_NOTE = (
    "W4A8 and W6A8 need an NVIDIA RTX 30 series card or newer for full speed. "
    "On older NVIDIA cards, they generate more slowly than INT8 or W4A4."
)


def _format_dropdown(label: str, default_same=True, info: str | None = None):
    choices = [lbl for lbl, _ in OUTPUT_FORMAT_CHOICES]
    value = choices[0] if default_same else choices[1]
    return gr.Dropdown(label=label, choices=choices, value=value, info=info)


# --- Quant Format Doctor -----------------------------------------------


def diagnose_handler(checkpoint_name: str):
    if not checkpoint_name:
        return "<div>Select a checkpoint.</div>"
    try:
        path = _checkpoint_path(checkpoint_name)
        broken = quant_repair.diagnose(path)
        if not broken:
            return "<div>No problems found in this checkpoint.</div>"

        formats = sorted({b.inferred_format for b in broken if b.inferred_format})
        examples = ", ".join(b.key for b in broken[:3])
        unresolved = sum(1 for b in broken if b.inferred_format is None)

        html = (
            f"<div><b>{len(broken)} layer(s)</b> have quantization metadata missing the 'format' field.</div>"
            f"<div>Inferred format: {', '.join(formats) if formats else 'could not infer'}</div>"
            f"<div>Examples: {examples}</div>"
        )
        if unresolved:
            html += f"<div style='color:orange'>{unresolved} layer(s) could not have their format inferred — repair will abort for safety.</div>"
        return html
    except Exception as e:
        return _err_html(e)


def repair_handler(id_task, checkpoint_name: str, mode: str, new_filename: str):
    if not checkpoint_name:
        gr.Warning("Select a checkpoint.")
        return gr.update(), "<div>Select a checkpoint.</div>"
    try:
        path = _checkpoint_path(checkpoint_name)

        console = ConsoleProgress("tensors")

        def progress_cb(done, total):
            if total:
                pct = 100 * done / total
                shared.state.textinfo = f"Repairing {os.path.basename(path)}: {pct:.0f}%"
                shared.state.sampling_steps = 100
                shared.state.sampling_step = int(pct)
                console.update(f"Repairing {os.path.basename(path)}", done, total)

        if mode == "inplace":
            result = quant_repair.repair_in_place(path, progress_cb=progress_cb)
        else:
            if not new_filename:
                raise ValueError("Enter a filename for the repaired copy.")
            if not new_filename.endswith(".safetensors"):
                new_filename += ".safetensors"
            dst = os.path.join(os.path.dirname(path), new_filename)
            _refuse_existing(dst)
            result = quant_repair.repair(path, dst, progress_cb=progress_cb)

        if result["output"] is None:
            gr.Info("Nothing to repair.", duration=5)
            return gr.update(), "<div>Nothing to repair.</div>"

        sd_models.list_models()
        size_str = _format_size(result["output"])
        html = (
            f"<div style='margin-top: 10px; line-height: 1.6; font-size: 14px;'>"
            f"<b>Repaired checkpoint:</b> <code>{result['output']}</code><br>"
            f"<b>File size:</b> <span style='color: #10b981; font-weight: bold;'>{size_str}</span><br>"
            f"<b>Repaired layers:</b> {result['fixed']} ({', '.join(result['formats'])})"
            f"</div>"
        )
        return gr.update(choices=sorted(sd_models.checkpoint_tiles())), html
    except Exception as e:
        gr.Warning("Failed to repair checkpoint.", duration=5)
        return gr.update(), _err_html(e)


# --- LoRA -> Checkpoint (bake) ------------------------------------------


def _lora_choices():
    """(label, name) pairs: the readable name is shown, the Forge name is the
    value, so recipes and handlers keep working with plain names."""
    try:
        loras = lora_bake.available_loras()
    except Exception:
        loras = {}
    try:
        return [NONE_LABEL] + lora_labels.lora_choices(loras)
    except Exception:
        return [NONE_LABEL] + sorted(loras.keys())


LORA_TAGS_PLACEHOLDER = "<lora:style_a:0.7>, <lora:detail_b:1.0>"


def _lora_slots_from_tags(text, slots, min_weight, max_weight, min_visible=1):
    """Updates that fill the LoRA rows from the tags pasted in `text`:
    [visible count] + row visibility + dropdown values + weights + status.
    Nothing changes until the text holds at least one complete tag."""
    keep = [gr.update() for _ in range(1 + 3 * slots)]
    tags = lora_tags.parse(text)
    if not tags:
        return keep + [""]
    try:
        names = lora_bake.available_loras().keys()
        aliases = lora_bake.available_lora_aliases()
    except Exception:
        names, aliases = (), {}
    found, missing = lora_tags.resolve(tags, names, aliases)

    notes = []
    if missing:
        notes.append("Not found in your LoRA folder: " + ", ".join(f"<code>{html.escape(n)}</code>" for n in missing))
    if len(found) > slots:
        notes.append(f"Only the first {slots} fit; skipped " + ", ".join(f"<code>{html.escape(n)}</code>" for n, _ in found[slots:]))
        found = found[:slots]
    clamped = [n for n, w in found if not min_weight <= w <= max_weight]
    if clamped:
        notes.append(f"Weight limited to {min_weight:g}..{max_weight:g} for " + ", ".join(f"<code>{html.escape(n)}</code>" for n in clamped))
    if not found:
        return keep + ["<div>" + "<br>".join(notes) + "</div>"]

    count = max(min_visible, len(found))
    names_out = [n for n, _ in found] + [NONE_LABEL] * (slots - len(found))
    weights_out = [min(max(w, min_weight), max_weight) for _, w in found] + [1.0] * (slots - len(found))
    status = f"Filled {len(found)} LoRA slot{'s' if len(found) != 1 else ''}."
    # A LoRA added since the tab was built is not among the dropdowns' choices yet.
    choices = _lora_choices()
    return (
        [count]
        + [gr.update(visible=(i < count)) for i in range(slots)]
        + [gr.update(value=n, choices=choices) for n in names_out]
        + [gr.update(value=w) for w in weights_out]
        + ["<div>" + "<br>".join([status] + notes) + "</div>"]
    )


DEVICE_CHOICES = [
    ("Auto (recommended)", "auto"),
    ("GPU (force -- may run out of VRAM on smaller cards)", "gpu"),
    ("CPU (force -- always fits, slower)", "cpu"),
]
DEVICE_LABEL_TO_KEY = dict(DEVICE_CHOICES)

SAVE_MODE_CHOICES = [
    ("UNet Only (smaller, needs external VAE/text encoder)", "unet_only"),
    ("AIO (UNet + text encoder + VAE, self-contained, bigger)", "full"),
]
SAVE_MODE_LABEL_TO_KEY = dict(SAVE_MODE_CHOICES)

# Blend first: it is what every existing recipe was merged with, and a recipe
# saved before the rule existed loads with the radio at its default.
ANIMA_EXTEND_RULE_CHOICES = [
    ("Blend — lerp towards the block it was copied from", anima_remap.EXTEND_RULE_BLEND),
    ("Delta — insert + ratio x (donor - kept floor)", anima_remap.EXTEND_RULE_DELTA),
]
ANIMA_EXTEND_RULE_BY_LABEL = dict(ANIMA_EXTEND_RULE_CHOICES)


def _refuse_existing(path: str) -> None:
    """Stop before any work when the output name is taken.

    The writers replace whatever is at the path, which may even be one of the
    models being read.
    """
    if os.path.exists(path):
        raise ValueError(f"{os.path.basename(path)} already exists; pick another name.")


def _format_size(path: str) -> str:
    if not os.path.exists(path):
        return "N/A"
    bytes_size = os.path.getsize(path)
    gb = bytes_size / (1024 ** 3)
    mb = bytes_size / (1024 ** 2)
    if gb >= 1.0:
        return f"{gb:.2f} GB ({mb:,.0f} MB)"
    return f"{mb:.1f} MB ({bytes_size:,} bytes)"


def _make_progress_cb(tag: str):
    shared.state.job_count = 1
    shared.state.sampling_steps = 100
    shared.state.sampling_step = 0

    # One console bar per counted phase instead of a line per layer.
    console = ConsoleProgress("layers")

    def progress_cb(msg):
        console.message(msg)
        shared.state.job_count = 1
        shared.state.textinfo = str(msg)
        if "(" in msg and "/" in msg and ")" in msg:
            try:
                part = msg.split("(", 1)[1].split(")", 1)[0]
                cur, tot = part.split("/")
                shared.state.sampling_steps = int(tot)
                shared.state.sampling_step = int(cur)
            except Exception:
                pass
        elif "loading" in msg.lower():
            shared.state.sampling_step = 5
        elif "applying lora" in msg.lower():
            shared.state.sampling_step = 25
        elif "materializing" in msg.lower():
            shared.state.sampling_step = 40
        elif "assembling" in msg.lower():
            shared.state.sampling_step = 88
        elif "saving" in msg.lower():
            shared.state.sampling_step = 95

    return cancellable(progress_cb, lambda: shared.state.interrupted)


def _cancelled_result(what: str):
    gr.Info(f"{what} cancelled. Nothing was saved.", duration=6)
    return gr.update(), f"<div>{what} cancelled. Nothing was saved.</div>"


def bake_handler(
    id_task,
    checkpoint_name: str,
    lora1: str,
    strength1: float,
    lora2: str,
    strength2: float,
    lora3: str,
    strength3: float,
    format_label: str,
    clip_format_label: str,
    vae_format_label: str,
    save_mode_label: str,
    device_label: str,
    output_filename: str,
):
    if not checkpoint_name:
        gr.Warning("Select a base checkpoint.")
        return gr.update(), "<div>Select a base checkpoint.</div>"
    try:
        checkpoint_path = _checkpoint_path(checkpoint_name)
        loras_by_name = lora_bake.available_loras()

        selected = []
        for name, strength in ((lora1, strength1), (lora2, strength2), (lora3, strength3)):
            if name and name != NONE_LABEL:
                if name not in loras_by_name:
                    raise ValueError(f"LoRA not found: {name}")
                selected.append((loras_by_name[name], strength))

        if not selected:
            raise ValueError("Select at least one LoRA.")

        if not output_filename:
            raise ValueError("Enter an output filename.")
        if not output_filename.endswith(".safetensors"):
            output_filename += ".safetensors"
        output_path = os.path.join(sd_models.model_path, output_filename)
        _refuse_existing(output_path)

        output_format = FORMAT_LABEL_TO_KEY.get(format_label, "same")
        clip_output_format = FORMAT_LABEL_TO_KEY.get(clip_format_label, "same")
        vae_output_format = FORMAT_LABEL_TO_KEY.get(vae_format_label, "same")
        save_mode = SAVE_MODE_LABEL_TO_KEY.get(save_mode_label, "unet_only")
        device_choice = DEVICE_LABEL_TO_KEY.get(device_label, "auto")

        progress_cb = _make_progress_cb("bake")

        result = lora_bake.bake_lora_into_checkpoint(
            checkpoint_path,
            selected,
            output_path,
            output_format=output_format,
            clip_output_format=clip_output_format,
            vae_output_format=vae_output_format,
            save_mode=save_mode,
            device_choice=device_choice,
            progress_cb=progress_cb,
        )

        sd_models.list_models()
        gr.Info("LoRA(s) applied successfully!", duration=5)
        size_str = _format_size(result["output"])
        loras_desc = ", ".join(f"{a['name']} ({a['strength']})" + (f" [trigger: {a['activation_text']}]" if a["activation_text"] else "") for a in result["loras"])
        html = (
            f"<div style='margin-top: 10px; line-height: 1.6; font-size: 14px;'>"
            f"<b>Checkpoint saved to:</b> <code>{result['output']}</code><br>"
            f"<b>File size:</b> <span style='color: #10b981; font-weight: bold;'>{size_str}</span><br>"
            f"<b>LoRAs:</b> {loras_desc}<br>"
            f"<b>Format:</b> <code>{result['output_format']}</code> (Mode: <code>{save_mode}</code>)"
            f"</div>"
        )
        llm_adapter_hits = [a["name"] for a in result["loras"] if a["llm_adapter_warning"]]
        if llm_adapter_hits:
            gr.Warning(f"LoRA(s) with LLM adapter weights baked in: {', '.join(llm_adapter_hits)}. Anima's own training guidance says never to train these alongside a LoRA.", duration=10)
            html += f"<div style='color:orange; margin-top: 6px;'>Warning: {', '.join(llm_adapter_hits)} contains LLM adapter weights — not recommended by Anima's own training guidance.</div>"
        return gr.update(choices=sorted(sd_models.checkpoint_tiles())), html
    except Cancelled:
        return _cancelled_result("Bake")
    except lora_bake.BakeError as e:
        gr.Warning(str(e), duration=8)
        return gr.update(), f"<div class='error'>{e}</div>"
    except Exception as e:
        gr.Warning("Failed to apply LoRA(s).", duration=5)
        return gr.update(), _err_html(e)


# --- Checkpoint Merge (Anima-aware) -------------------------------------


def preview_metadata_handler(primary_name: str, secondary_name: str, tertiary_name: str):
    # Note: we resolve checkpoints via checkpoint_aliases (accepts any of
    # name/title/hash/etc), not sd_models.checkpoints_list (keyed only by
    # title, i.e. "name [hash]") -- the dropdowns here (like the native
    # Checkpoint Merger's) are populated from checkpoint_tiles(), which
    # returns plain .name values, so a checkpoints_list lookup would miss.
    metadata = {}
    for name in (primary_name, secondary_name, tertiary_name):
        info = sd_models.checkpoint_aliases.get(name) if name else None
        if info is not None:
            metadata[name] = info.metadata
    return gr.update(value=json.dumps(metadata, indent=4, ensure_ascii=False), visible=True)


# --- Merge recipes (save / load the whole tab as JSON) -------------------

RECIPE_VERSION = component_recipes.RECIPE_VERSION
MAX_LORAS = 10

# Flux 1 is the widest architecture Forge declares: CLIP-L, T5XXL and a VAE.
# Rows are pre-allocated and toggled, the same way the LoRA rows are; how many
# are shown still comes from the architecture, never from this number.
MAX_COMPONENT_ROWS = 3

# Field order is the contract between save and load. Adding a field at the end
# stays backwards compatible: load() falls back to the component's current
# value for anything a older recipe doesn't carry.
RECIPE_FIELDS = (
    "primary", "secondary", "tertiary",
    "interp", "multiplier", "beta", "seed", "block_weights", "anima_extend_ratio",
    "save_mode", "device", "output_name", "discard",
    "format", "clip_format", "vae_format",
    "save_metadata", "config_source", "add_merge_recipe", "bake_vae",
    "anima_extend_rule", "merge_precision", "quantize_text_stage", "rank",
)

# Multi Sum's controls, in the order `multi_controls` lists them on the page:
# the shares of A and B, then a model and its share for each extra slot.
MULTI_ROLES = tuple(multi_sum.extra_role(i) for i in range(multi_sum.MAX_EXTRA_MODELS))
MULTI_FIELDS = ("share_a", "share_b") + tuple(
    f"{kind}_{role}" for role in MULTI_ROLES for kind in ("model", "share")
)
RECIPE_FIELDS += MULTI_FIELDS


_MODEL_SLOT_LABELS = {
    "primary": "Model A", "secondary": "Model B", "tertiary": "Model C",
    **{f"model_{role}": f"Model {role}" for role in MULTI_ROLES},
}
_EXTRA_MODEL_FIELDS = tuple(f"model_{role}" for role in MULTI_ROLES)


def _recipes_dir() -> str:
    """Recipes live inside the extension, so everything Merge Studio owns sits
    in one folder instead of leaving a merge_studio_recipes/ directory in the
    Forge root."""
    root = os.path.join(_EXT_ROOT, "recipes")
    os.makedirs(root, exist_ok=True)
    _adopt_legacy_recipes(root)
    return root


def _adopt_legacy_recipes(root: str) -> None:
    """Copies recipes written to the old Forge-root location into the extension.

    Copies rather than moves: an install that has not been updated yet still
    reads the old folder, and losing a saved recipe to a path change is not a
    reasonable trade for tidiness. Runs once -- a recipe already adopted is
    never overwritten, so edits made here survive.
    """
    base = getattr(getattr(shared, "cmd_opts", None), "data_dir", None)
    if not base:
        return
    legacy = os.path.join(base, "merge_studio_recipes")
    if not os.path.isdir(legacy) or os.path.abspath(legacy) == os.path.abspath(root):
        return
    try:
        for name in os.listdir(legacy):
            if not name.endswith(".json"):
                continue
            target = os.path.join(root, name)
            if os.path.exists(target):
                continue
            shutil.copy2(os.path.join(legacy, name), target)
    except Exception as e:
        debug_print(f"Could not adopt recipes from {legacy}: {e}")


def _recipe_path(name: str) -> str:
    stem = os.path.basename(str(name or "").strip())
    if stem.lower().endswith(".json"):
        stem = stem[:-5]
    if not stem:
        raise ValueError("Give the recipe a name.")
    return os.path.join(_recipes_dir(), stem + ".json")


def list_recipes() -> list[str]:
    try:
        return sorted(f[:-5] for f in os.listdir(_recipes_dir()) if f.endswith(".json"))
    except Exception:
        return []


def _recipe_pools() -> tuple[dict, dict, dict]:
    """name -> path for the checkpoints, LoRAs and VAEs on this install."""
    models = {}
    for tile in sd_models.checkpoint_tiles():
        info = sd_models.checkpoint_aliases.get(tile)
        if info is not None:
            models[tile] = info.filename
    try:
        loras = dict(lora_bake.available_loras())
    except Exception:
        loras = {}
    try:
        vaes = dict(available_vaes())
    except Exception:
        vaes = {}
    return models, loras, vaes


def _recipe_hasher():
    """SHA-256 by path. A checkpoint Forge has already hashed is answered from
    Forge's own record, so a model loaded before costs nothing to check."""
    known = {}
    for info in sd_models.checkpoints_list.values():
        digest = getattr(info, "sha256", None)
        if digest:
            known[os.path.normcase(os.path.abspath(info.filename))] = digest

    def hasher(path: str) -> str:
        return known.get(os.path.normcase(os.path.abspath(path))) or recipe_check.cached_sha256(path)

    return hasher


_REVIEW_STYLE = {
    recipe_check.STATUS_OK: ("#10b981", "&#10003; matches"),
    recipe_check.STATUS_UNVERIFIED: ("#9ca3af", "&bull; found by name, not verified"),
    recipe_check.STATUS_MOVED: ("#60a5fa", "&#8618; found elsewhere, selected"),
    recipe_check.STATUS_CHANGED: ("#f59e0b", "&#9888; same name, different content"),
    recipe_check.STATUS_MISSING: ("#ef4444", "&#10007; missing"),
}


def _recipe_review_html(recipe_name: str, saved_at: str, resolutions) -> str:
    """A table of every file the recipe uses and what was found for it. It
    stays on screen, unlike a toast, so the merge can be checked against it."""
    counts = recipe_check.summary(resolutions)
    blocking = counts[recipe_check.STATUS_CHANGED] + counts[recipe_check.STATUS_MISSING]
    if blocking:
        headline = (
            f"<b style='color:#f59e0b;'>{blocking} file(s) differ from the recipe.</b> "
            "A merge now would not be the one this recipe recorded; Merge will ask before running."
        )
    elif counts[recipe_check.STATUS_UNVERIFIED]:
        headline = (
            "<b style='color:#9ca3af;'>Loaded, matched by name only.</b> "
            "This recipe was saved before file hashes were recorded. Save it again to record them."
        )
    else:
        headline = "<b style='color:#10b981;'>Every file matches the recipe.</b>"

    rows = []
    for r in resolutions:
        color, text = _REVIEW_STYLE[r.status]
        name = html.escape(r.ingredient.name)
        if r.status == recipe_check.STATUS_MOVED and r.name:
            name += f" &rarr; <code>{html.escape(r.name)}</code>"
        detail = f"<div style='color:#9ca3af;font-size:11px;'>{html.escape(r.detail)}</div>" if r.detail and r.status != recipe_check.STATUS_OK else ""
        rows.append(
            "<tr>"
            f"<td style='padding:2px 8px 2px 0;white-space:nowrap;'>{html.escape(r.ingredient.label)}</td>"
            f"<td style='padding:2px 8px 2px 0;'><code>{name}</code>{detail}</td>"
            f"<td style='padding:2px 0;color:{color};white-space:nowrap;'>{text}</td>"
            "</tr>"
        )
    saved = f" &middot; saved {html.escape(saved_at)}" if saved_at else ""
    return (
        "<div style='margin-top:6px;font-size:12px;line-height:1.5;'>"
        f"<div>Loaded <code>{html.escape(recipe_name)}</code>{saved}</div>"
        f"<div style='margin:4px 0;'>{headline}</div>"
        + ("<table style='border-collapse:collapse;'>" + "".join(rows) + "</table>" if rows else "")
        + "</div>"
    )


def save_recipe_handler(recipe_name: str, *values):
    """values: RECIPE_FIELDS in order, then MAX_LORAS dropdowns, then
    MAX_LORAS strengths, then the visible-row count."""
    try:
        scalars = values[: len(RECIPE_FIELDS)]
        rest = values[len(RECIPE_FIELDS):]
        dds, strengths, lora_count = rest[:MAX_LORAS], rest[MAX_LORAS:2 * MAX_LORAS], rest[2 * MAX_LORAS]

        settings = dict(zip(RECIPE_FIELDS, scalars))
        # An extra slot left over from another mode is not part of this merge,
        # and recording it would make loading the recipe look for the file.
        takes_extras = _mode_for(settings.get("interp")).multi
        for field in _EXTRA_MODEL_FIELDS:
            if not takes_extras or settings.get(field) == NONE_LABEL:
                settings[field] = None
        models, lora_pool, vae_pool = _recipe_pools()
        hasher = _recipe_hasher()

        # Each file is recorded with its hash and size, so loading can tell a
        # moved file from a missing one and a replaced file from the original.
        files = {}
        for field in _MODEL_SLOT_LABELS:
            name = settings.get(field)
            if name and name in models:
                files[field] = {"name": name, **recipe_check.fingerprint(models[name], hasher)}
        vae_name = settings.get("bake_vae")
        if vae_name and vae_name in vae_pool:
            files["bake_vae"] = {"name": vae_name, **recipe_check.fingerprint(vae_pool[vae_name], hasher)}

        loras = []
        for dd, st in zip(dds, strengths):
            if not dd or dd == NONE_LABEL:
                continue
            entry = {"name": dd, "strength": float(st)}
            if dd in lora_pool:
                entry.update(recipe_check.fingerprint(lora_pool[dd], hasher))
            loras.append(entry)

        recipe = {
            "_meta": {
                "extension": "sd-webui-merge-studio",
                "recipe_version": RECIPE_VERSION,
                "saved_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            },
            "settings": settings,
            "files": files,
            "loras": loras,
            "lora_slots": int(lora_count or 1),
        }
        path = _recipe_path(recipe_name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(recipe, f, indent=2, ensure_ascii=False)

        gr.Info(f"Recipe saved: {os.path.basename(path)}", duration=4)
        return (
            gr.update(choices=list_recipes(), value=os.path.basename(path)[:-5]),
            f"<div style='margin-top:6px;font-size:12px;color:#10b981;'>Saved to <code>{path}</code></div>",
        )
    except Exception as e:
        gr.Warning(str(e), duration=8)
        return gr.update(), _err_html(e)


def load_recipe_handler(recipe_name: str):
    """Returns updates for every merge-tab control, in the same order the
    outputs list is wired. Each model and LoRA is looked up by name and then
    by content (see `recipe_check`): a moved file is selected under its new
    name, and one that is missing or has changed is reported in a review table
    and armed in the merge gate, so a recipe from another machine still
    restores everything else without hiding what differs."""
    blank = (
        [gr.update() for _ in RECIPE_FIELDS]
        + [gr.update() for _ in range(2 * MAX_LORAS)]
        + [gr.update()]
        + [gr.update() for _ in range(MAX_LORAS)]
        # secondary_col, tertiary_col, merge_beta, merge_seed,
        # merge_rank, multi_col, merge_mode_html, block_weights_accordion,
        # merge_block_profile. The status HTML is appended by the caller, so it
        # is not counted here.
        + [gr.update() for _ in range(9)]
    )
    try:
        with open(_recipe_path(recipe_name), "r", encoding="utf-8") as f:
            recipe = json.load(f)
        settings = recipe.get("settings", {}) or {}
        loras = recipe.get("loras", []) or []
        files = recipe.get("files", {}) or {}

        models, lora_pool, vae_pool = _recipe_pools()
        hasher = _recipe_hasher()
        resolutions = []

        def check(field, label, pool):
            """Resolves a file-bearing setting by name, then by content."""
            val = settings.get(field)
            if not val:
                if field in _EXTRA_MODEL_FIELDS:
                    # Emptied even when an older recipe has no such slot, or a
                    # model picked before loading would join the merge.
                    return gr.update(value=NONE_LABEL)
                return gr.update(value=val) if field in settings else gr.update()
            stored = files.get(field) or {}
            same = stored.get("name") == val
            ingredient = recipe_check.Ingredient(
                label=label,
                name=val,
                sha256=(stored.get("sha256") or "") if same else "",
                size=int(stored.get("size") or 0) if same else 0,
            )
            r = recipe_check.resolve(ingredient, pool, hasher)
            resolutions.append(r)
            return gr.update(value=r.name) if r.name else gr.update()

        scalar_updates = []
        for field in RECIPE_FIELDS:
            if field in _MODEL_SLOT_LABELS:
                scalar_updates.append(check(field, _MODEL_SLOT_LABELS[field], models))
            elif field == "bake_vae" and settings.get(field) not in (None, ORIGINAL_VAE_LABEL, NO_VAE_LABEL):
                scalar_updates.append(check(field, "Bake VAE", vae_pool))
            elif field in settings:
                scalar_updates.append(gr.update(value=settings[field]))
            else:
                scalar_updates.append(gr.update())

        dd_updates = [gr.update(value=NONE_LABEL) for _ in range(MAX_LORAS)]
        st_updates = [gr.update(value=1.0) for _ in range(MAX_LORAS)]
        for i, entry in enumerate(loras[:MAX_LORAS]):
            name = entry.get("name")
            if not name:
                continue
            strength = float(entry.get("strength", 1.0))
            r = recipe_check.resolve(
                recipe_check.Ingredient(
                    label=f"LoRA {i + 1} ({strength:g})",
                    name=name,
                    sha256=entry.get("sha256") or "",
                    size=int(entry.get("size") or 0),
                ),
                lora_pool,
                hasher,
            )
            resolutions.append(r)
            if not r.name:
                continue
            dd_updates[i] = gr.update(value=r.name)
            st_updates[i] = gr.update(value=strength)

        slots = max(1, min(MAX_LORAS, int(recipe.get("lora_slots", 1) or 1), max(len(loras), 1)))
        row_updates = [gr.update(visible=(i < slots)) for i in range(MAX_LORAS)]

        # A recipe naming a mode this build does not have still loads the rest
        # of itself; the picker keeps whatever is selected.
        mode = _mode_for(settings.get("interp"))

        issues = recipe_check.blocking_issues(resolutions)
        if issues:
            gr.Warning(f"{len(issues)} file(s) differ from the recipe. See the review under Save / Load Recipe.", duration=10)
        else:
            gr.Info(f"Recipe loaded: {recipe_name}", duration=4)
        saved_at = (recipe.get("_meta") or {}).get("saved_at", "")
        note = _recipe_review_html(recipe_name, saved_at, resolutions)

        return (
            scalar_updates + dd_updates + st_updates + [slots] + row_updates
            + [
                gr.update(visible=mode.needs_b),
                gr.update(visible=mode.needs_c),
                gr.update(visible=mode.needs_beta),
                gr.update(visible=mode.needs_seed),
                gr.update(visible=mode.needs_rank),
                gr.update(visible=mode.multi),
                gr.update(value=merge_modes.merge_mode_panel(mode.key)),
                block_weights_visibility(
                    settings.get("primary", ""), settings.get("interp", "")
                ),
                gr.update(
                    value=block_weights_preview(
                        settings.get("primary", ""),
                        settings.get("block_weights", ""),
                        settings.get("multiplier", 0.0),
                    )
                ),
            ]
            + [note]
            # The merge gate: what differs, and the "merge anyway" box, shown
            # only when there is something to confirm and unticked on every load.
            + [issues, gr.update(value=False, visible=bool(issues))]
        )
    except Exception as e:
        gr.Warning(str(e), duration=8)
        return blank + [_err_html(e), gr.update(), gr.update()]


def _mode_for(value: str) -> merge_modes.MergeMode:
    """The mode a label or key names, or Weighted Sum for one not in this build."""
    try:
        return merge_modes.merge_mode(INTERP_LABEL_TO_KEY.get(value, value))
    except Exception:
        return merge_modes.MERGE_MODES_BY_KEY[merge_modes.INTERP_WEIGHTED_SUM]


def _split_multi(values) -> tuple[float, float, list[tuple[str, float]]]:
    """`multi_controls` as the shares of A and B and the extra models. An empty
    slot stays in as an empty name, so a role keeps its place."""
    share_a, share_b = (float(v or 0.0) for v in values[:2])
    slots = values[2:]
    extras = [
        ("" if name in (None, NONE_LABEL) else name, float(share or 0.0))
        for name, share in zip(slots[::2], slots[1::2])
    ]
    return share_a, share_b, extras


def multi_rows_update(*names):
    """One empty slot after the last one in use, the way the LoRA rows grow."""
    used = [i for i, name in enumerate(names) if name and name != NONE_LABEL]
    shown = min(len(names), (used[-1] if used else -1) + 2)
    return [gr.update(visible=i < shown) for i in range(len(names))]


def multi_sum_preview(interp_label: str, primary_name: str, secondary_name: str, *values):
    """What each model will be of the finished file, and which cannot join it."""
    if not _mode_for(interp_label).multi:
        return ""
    if not primary_name:
        return "<div style='font-size:12px;color:#9ca3af;'>Select a Primary Model (A) to see each model's part.</div>"
    share_a, share_b, extras = _split_multi(values)
    try:
        plan = multi_sum.plan_shares(primary_name, share_a, secondary_name, share_b, extras)
    except merge_modes.MergeError as e:
        return f"<div style='font-size:12px;color:#9ca3af;'>{html.escape(str(e))}</div>"

    warnings = {}
    info_a = _get_cached_checkpoint_info(primary_name) or {}
    family_a = get_model_family(info_a.get("architecture", ""))
    for member in plan[1:]:
        info = _get_cached_checkpoint_info(member.name) or {}
        family = get_model_family(info.get("architecture", ""))
        if "other" not in (family, family_a) and family != family_a:
            warnings[member.name] = (
                f"{info.get('architecture')} cannot be averaged with Model A ({info_a.get('architecture')})."
            )
        elif family == family_a == "anima" and (info.get("block_count") or 0) > (info_a.get("block_count") or 0):
            warnings[member.name] = (
                f"Has {info.get('block_count')} blocks and Model A has {info_a.get('block_count')}: "
                "the larger Anima must be Model A."
            )
    return multi_sum.shares_html(multi_sum.recipe_entries(plan), warnings)


def merge_update_method(value: str):
    """The form follows the mode. Every answer comes from MERGE_MODES."""
    method = INTERP_LABEL_TO_KEY.get(value, value)
    mode = _mode_for(value)

    config_choices = ["A"] + (["B"] if mode.needs_b else []) + (["C"] if mode.needs_c else [])

    return [
        gr.update(visible=mode.has_multiplier),              # multiplier
        gr.update(visible=mode.needs_b),                     # Model B column
        gr.update(visible=mode.needs_c),                     # Model C column
        gr.update(visible=mode.needs_beta,
                  label=mode.beta_label or "Beta (β)"),      # beta
        gr.update(visible=mode.needs_seed),                  # seed
        gr.update(visible=mode.needs_rank),                  # rank
        gr.update(visible=mode.multi),                       # Multi Sum's shares
        gr.update(value=merge_modes.merge_mode_panel(method)),           # the panel
        gr.update(choices=config_choices, value=config_choices),
    ]


def _anima_block_count(checkpoint_name: str) -> int | None:
    """How many blocks Model A has, or None when it is not an Anima at all.

    The number comes from the checkpoint and never from a control. Anima ships
    as 28, 40 or 52; a free-running value would let someone write a rule for
    layer 40 of a 28-block model and watch a profile that cannot happen.
    """
    info = _get_cached_checkpoint_info(checkpoint_name)
    if not info or info.get("error"):
        return None
    if get_model_family(info.get("architecture", "")) != "anima":
        return None
    blocks = info.get("block_count")
    return blocks if isinstance(blocks, int) and blocks > 0 else None


_block_layout_cache: dict = {}


def _weightable_layout(checkpoint_name: str):
    """The blocks per-block rules can name in Model A, or None when this
    architecture takes no rules.

    Read from the file's own tensor names, so a rule is checked against the
    blocks and modules that are really there. Kept for the last few models
    because the preview asks again on every keystroke.
    """
    info = _get_cached_checkpoint_info(checkpoint_name)
    if not info or info.get("error"):
        return None
    try:
        path = _checkpoint_path(checkpoint_name)
        key = (path, os.path.getmtime(path))
        if key not in _block_layout_cache:
            header, _ = read_safetensors_header(path)
            while len(_block_layout_cache) >= 8:
                _block_layout_cache.pop(next(iter(_block_layout_cache)), None)
            _block_layout_cache[key] = block_layout.layout_from_keys(
                k for k in header if k != "__metadata__"
            )
        layout = _block_layout_cache[key]
    except Exception:
        return None
    is_anima = get_model_family(info.get("architecture", "")) == "anima"
    return layout if block_layout.supports_block_weights(layout, is_anima) else None


def text_stage_visibility(primary_name: str, format_label: str = ""):
    """The text-stage option is on screen only where it changes the file: a
    Krea 2 Model A going to a format whose default selection leaves those
    layers out. Absent otherwise, as in `block_weights_visibility`."""
    info = _get_cached_checkpoint_info(primary_name)
    if not info or info.get("error") or get_model_family(info.get("architecture", "")) != "krea":
        return gr.update(visible=False)
    return gr.update(visible=offers_text_stage("krea2", FORMAT_LABEL_TO_KEY.get(format_label, "same")))


def block_weights_visibility(primary_name: str, interp_label: str = ""):
    """Per-block weights are shown when they can do something, and absent
    otherwise.

    Two conditions, both structural. **Blocks the rules can name**, which is
    Anima, Krea 2 and the SD UNets -- see `block_layout`. And **a mode that
    blends**: the rules replace the Multiplier per block, and No Interpolation
    has no multiplier to replace -- it copies Model A through.

    Not disabled with an explanation, not greyed out -- absent. Offering a
    control that cannot work is worse than not offering it.
    """
    if _weightable_layout(primary_name) is None:
        return gr.update(visible=False)
    blends = _mode_for(interp_label).has_multiplier
    return gr.update(visible=blends)


def anima_extend_ratio_visibility(
    primary_name: str, secondary_name: str, interp_label: str = ""
):
    """The inserted-block blend is shown only when a remap will really happen.

    `extend_ratio` weights the blocks the newer Anima generation *inserted*,
    and those exist only when A and B are Anima checkpoints of different
    generations -- the same condition `checkpoint_merge._build_anima_translator`
    tests before it builds a translator at all. Two models of the same
    generation merge name-for-name, a non-Anima pair has no block list, and a
    mode that never reads Model B has no second model to remap. In each of
    those the slider governs nothing.

    Absent rather than greyed out, for the reason in `block_weights_visibility`:
    a control that cannot act is worse than no control.

    Returns one update per control: the ratio slider and the write-rule radio
    beside it, which answer two halves of the same question (how much of the
    donor reaches an inserted block, and in what form) and so appear together.
    """
    blends = _mode_for(interp_label).has_multiplier
    if not blends:
        return gr.update(visible=False), gr.update(visible=False)
    blocks_a = _anima_block_count(primary_name)
    blocks_b = _anima_block_count(secondary_name)
    cross_generation = (
        blocks_a is not None and blocks_b is not None and blocks_a != blocks_b
    )
    return gr.update(visible=cross_generation), gr.update(visible=cross_generation)


def block_weights_preview(primary_name: str, text: str, multiplier: float):
    """The per-layer strip under the editor, redrawn as the rules are typed.

    Ten overlapping rules over a base of 0.0 is not something anyone can hold
    in their head, and it is trivial to look at. Same drawing the Inspector
    gives a finished merge, so what is on screen while typing is what the
    resulting checkpoint will report.
    """
    layout = _weightable_layout(primary_name)
    spec = elemental_weights.spec_with_base(
        elemental_weights.parse_weight_spec(text or ""), float(multiplier or 0.0)
    )
    problems = elemental_weights.editor_problems(spec, layout)
    return elemental_weights.format_weight_editor_html(spec, layout, problems)


def import_block_weights(checkpoint_name: str):
    """Lift the per-block rules out of a checkpoint that already has them.

    Nobody writes ten rules from scratch; they start from something that
    worked. Reads the same fields the Inspector reads, so anything the
    Inspector can draw is something this can import.
    """
    info = _get_cached_checkpoint_info(checkpoint_name)
    recipe = (info or {}).get("recipe") or {}
    for field in ("block_weights", "alpha_raw", "multiplier_raw"):
        raw = recipe.get(field)
        if raw and elemental_weights.parse_weight_spec(str(raw)).rules:
            gr.Info(f"Imported per-block rules from {checkpoint_name}", duration=4)
            return gr.update(value=str(raw).strip())
    gr.Warning(f"{checkpoint_name or 'That checkpoint'} records no per-block rules.")
    return gr.update()


#: Shown in place of a filename when the checkpoint's own component is kept.
KEEP_EMBEDDED_LABEL = "Keep what is in the file"


def _inspect_installed_modules() -> dict:
    """Every installed text encoder and VAE, already classified.

    Keyed by the display name Forge shows, so a row's choices can be turned
    back into a path with the same lookup the rest of this file uses.
    """
    infos = {}
    for name in _module_choices():
        try:
            infos[name] = aux_inspector.inspect_module(_inspect_path(f"[module] {name}"))
        except Exception:
            continue
    return {name: info for name, info in infos.items() if "error" not in info}


def _component_row_states(primary_name: str, save_mode_label: str):
    """The rows this checkpoint needs, from its header alone.

    No engine is loaded here -- the form has to appear without waiting on a
    multi-gigabyte read. Whatever this guesses is replaced by the capability
    profile during the merge's preflight.
    """
    save_mode = SAVE_MODE_LABEL_TO_KEY.get(save_mode_label, "unet_only")
    if not primary_name or save_mode != "full":
        return ()
    try:
        info = inspect_checkpoint(_checkpoint_path(primary_name))
    except Exception:
        return ()
    if "error" in info:
        return ()
    return component_ui.build_component_rows(info, save_mode, _inspect_installed_modules())


def _refresh_component_rows(primary_name: str, save_mode_label: str):
    """Gradio updates for the pre-allocated component rows."""
    rows = _component_row_states(primary_name, save_mode_label)
    updates = []
    for i in range(MAX_COMPONENT_ROWS):
        row = rows[i] if i < len(rows) else None
        if row is None:
            updates += [gr.update(visible=False), gr.update(value=""),
                        gr.update(choices=[], value=None),
                        gr.update(choices=[c[0] for c in component_ui.COMPONENT_FORMAT_CHOICES],
                                  value=component_ui.COMPONENT_FORMAT_CHOICES[0][0]),
                        gr.update(value="")]
            continue
        choices = list(row.choices)
        if row.keep_embedded:
            choices.insert(0, KEEP_EMBEDDED_LABEL)
        note = row.status or row.warning
        updates += [
            gr.update(visible=True),
            gr.update(value=row.slot_id),
            gr.update(label=row.label, choices=choices, value=None),
            gr.update(choices=[c[0] for c in row.format_choices], value=row.format_choices[0][0]),
            gr.update(value=f"<div style='color:#f59e0b;font-size:0.85em;'>{note}</div>" if note else ""),
        ]
    return updates


def _parse_component_args(component_args) -> list[dict]:
    """The pre-allocated rows' values as component selections.

    An empty row contributes nothing, so the plan reports it as missing and the
    interface can name it rather than guessing something in.
    """
    rows = []
    for i in range(MAX_COMPONENT_ROWS):
        slot_id, value, fmt_label = component_args[i * 3: i * 3 + 3]
        if not slot_id or not value:
            continue
        if value == KEEP_EMBEDDED_LABEL:
            resolved = component_ui.KEEP_EMBEDDED
        else:
            try:
                resolved = _inspect_path(f"[module] {value}")
            except Exception:
                continue
        rows.append({
            "slot_id": slot_id,
            "value": resolved,
            "format": component_ui.component_format_key(fmt_label),
        })
    return component_ui.parse_component_rows(rows)


def merge_handler(
    id_task,
    primary_name: str,
    secondary_name: str,
    tertiary_name: str,
    interp_label: str,
    multiplier: float,
    beta: float = 0.0,
    seed: int = 0,
    rank: int = merge_modes.LOW_RANK_DEFAULT,
    block_weights: str = "",
    anima_extend_ratio: float = 0.0,
    anima_extend_rule_label: str = ANIMA_EXTEND_RULE_CHOICES[0][0],
    save_mode_label: str = SAVE_MODE_CHOICES[0][0],
    device_label: str = DEVICE_CHOICES[0][0],
    output_filename: str = "",
    test_first: bool = False,
    discard_regex: str = "",
    format_label: str = "same",
    clip_format_label: str = "same",
    vae_format_label: str = "same",
    save_metadata: bool = True,
    config_source: list[str] = None,
    add_merge_recipe: bool = True,
    bake_vae_label: str = ORIGINAL_VAE_LABEL,
    merge_precision_label: str = MERGE_PRECISION_CHOICES[0][0],
    quantize_text_stage: bool = False,
    recipe_issues: list | None = None,
    recipe_issues_ack: bool = False,
    *tail_args,
):
    # One variadic, split at known boundaries: the component rows come first
    # in the inputs list, then the LoRA rows, then Multi Sum's controls. Two
    # variadics is not a thing Gradio can express.
    _loras_at = MAX_COMPONENT_ROWS * 3
    _multi_at = _loras_at + MAX_LORAS * 2
    component_args = tail_args[:_loras_at]
    lora_args = tail_args[_loras_at:_multi_at]
    multi_args = tail_args[_multi_at:]
    if not primary_name:
        gr.Warning("Select a Primary Model (A).")
        return gr.update(), "<div>Select a Primary Model (A).</div>"
    if recipe_issues and not recipe_issues_ack:
        # The loaded recipe names files that are missing or have changed. The
        # merge would run, just not as the recipe recorded it -- so it waits
        # for an explicit yes instead of a toast that may have gone unseen.
        gr.Warning("The loaded recipe has missing or changed files. Review them, then tick 'Merge anyway'.", duration=8)
        items = "".join(f"<li><code>{html.escape(str(i))}</code></li>" for i in recipe_issues)
        return gr.update(), (
            "<div style='color:#f59e0b;'>Not merged: the loaded recipe has files that are missing or "
            f"differ from when it was saved.<ul style='margin:4px 0 4px 18px;'>{items}</ul>"
            "Tick <b>Merge anyway</b> above the Merge button to go ahead with the form as it is.</div>"
        )
    try:
        component_selections = _parse_component_args(component_args)
        declared = tuple(
            component_args[i * 3]
            for i in range(MAX_COMPONENT_ROWS)
            if component_args[i * 3]
        )
        filled = {s["slot_id"] for s in component_selections}
        missing = tuple(slot for slot in declared if slot not in filled)
        if missing:
            # Blocked here rather than after several gigabytes of merging.
            message = component_ui.missing_slot_message(missing, all_slots=declared)
            gr.Warning(message)
            return gr.update(), f"<div>{message}</div>"

        interp_method = INTERP_LABEL_TO_KEY.get(interp_label, merge_modes.INTERP_NO_INTERPOLATION)
        mode = _mode_for(interp_label)
        multi_kwargs = (
            dict(zip(("share_a", "share_b", "extra_models"), _split_multi(multi_args)))
            if mode.multi
            else {}
        )
        output_format = FORMAT_LABEL_TO_KEY.get(format_label, "same")
        clip_output_format = FORMAT_LABEL_TO_KEY.get(clip_format_label, "same")
        vae_output_format = FORMAT_LABEL_TO_KEY.get(vae_format_label, "same")
        save_mode = SAVE_MODE_LABEL_TO_KEY.get(save_mode_label, "unet_only")
        device_choice = DEVICE_LABEL_TO_KEY.get(device_label, "auto")
        merge_precision = MERGE_PRECISION_LABEL_TO_KEY.get(merge_precision_label, "native")

        if bake_vae_label == ORIGINAL_VAE_LABEL:
            bake_vae = "original"
        elif bake_vae_label == NO_VAE_LABEL:
            bake_vae = "none"
        else:
            bake_vae = bake_vae_label

        loras_by_name = lora_bake.available_loras()
        selected_loras = []
        picked_loras = []
        for i in range(0, len(lora_args), 2):
            if i + 1 < len(lora_args):
                name = lora_args[i]
                strength = lora_args[i + 1]
                if name and name != NONE_LABEL:
                    if name not in loras_by_name:
                        raise ValueError(f"LoRA not found: {name}")
                    try:
                        str_val = float(strength)
                    except Exception:
                        str_val = 1.0
                    selected_loras.append((loras_by_name[name], str_val))
                    picked_loras.append((name, loras_by_name[name]))

        if picked_loras:
            arch_warning = _lora_architecture_warning(primary_name, picked_loras)
            if arch_warning:
                gr.Warning(arch_warning)

        if not output_filename:
            raise ValueError("Enter an output filename.")
        if not output_filename.endswith(".safetensors"):
            output_filename += ".safetensors"
        output_path = os.path.join(sd_models.model_path, output_filename)
        final_path = output_path
        _refuse_existing(final_path)
        if test_first:
            output_path = trial_merges.trial_path(final_path)

        progress_cb = _make_progress_cb("merge")

        result = checkpoint_merge.merge_checkpoints(
            primary_name,
            secondary_name or None,
            tertiary_name or None,
            interp_method,
            multiplier,
            output_path,
            output_format=output_format,
            clip_output_format=clip_output_format,
            vae_output_format=vae_output_format,
            discard_regex=discard_regex or "",
            save_metadata=save_metadata,
            config_source=tuple(config_source or ()),
            add_merge_recipe=add_merge_recipe,
            save_mode=save_mode,
            loras=selected_loras if selected_loras else None,
            device_choice=device_choice,
            bake_vae=bake_vae,
            anima_extend_ratio=float(anima_extend_ratio or 0.0),
            anima_extend_rule=ANIMA_EXTEND_RULE_BY_LABEL.get(
                anima_extend_rule_label, anima_remap.EXTEND_RULE_BLEND
            ),
            component_selections=component_selections,
            progress_cb=progress_cb,
            beta=float(beta or 0.0),
            # The editor is off screen in a mode without a Multiplier and keeps
            # its text, which is then not part of this merge.
            block_weights=(block_weights or "") if mode.has_multiplier else "",
            seed=int(seed or 0),
            merge_precision=merge_precision,
            quantize_text_stage=bool(quantize_text_stage),
            rank=int(rank or merge_modes.LOW_RANK_DEFAULT),
            **multi_kwargs,
        )

        if test_first:
            trial_merges.trials.add(output_path, final_path)
        sd_models.list_models()

        # An AIO is announced as finished only once it has reopened on its own.
        # Saying "completed" for a file that still needs external modules would
        # be the exact claim this feature exists to stop making.
        modular = result.get("modular_full")
        validated = result.get("validated", True)
        if not modular:
            gr.Info("Merge completed successfully!", duration=5)
        elif validated:
            gr.Info("AIO saved and verified: it reopens on its own.", duration=6)
        else:
            gr.Warning(
                "Saved, but NOT validated as an AIO: it did not reopen without "
                "external modules. The file was kept -- see the details below.",
                duration=12,
            )

        attached = result.get("components_attached") or []
        components_desc = ""
        if attached:
            listed = ", ".join(
                f"{html.escape(str(c.get('label') or c.get('slot')))}: "
                f"<code>{html.escape(str(c.get('name') or 'kept from source'))}</code>"
                for c in attached
            )
            components_desc = f"<b>Components:</b> {listed}<br>"

        validation_desc = ""
        if modular:
            if validated:
                validation_desc = (
                    "<b>Validated:</b> <span style='color:#10b981;font-weight:bold;'>"
                    "reopened with no external modules</span><br>"
                )
            else:
                reasons = "".join(
                    f"<li>{html.escape(str(e))}</li>"
                    for e in (result.get("validation").errors if result.get("validation") else ())
                )
                validation_desc = (
                    "<b style='color:#f59e0b;'>Not validated</b> &mdash; this file still "
                    "needs external modules to load:"
                    f"<ul style='margin:4px 0 8px 18px;'>{reasons}</ul>"
                )

        support = ""
        plan = result.get("component_plan")
        if plan is not None and str(getattr(plan, "support", "")).endswith("experimental"):
            support = (
                "<b style='color:#f59e0b;'>Experimental architecture</b> &mdash; the same "
                "checks ran, but this family has not been exercised against a real model.<br>"
            )

        skipped_total = sum(len(v) for v in result["skipped"].values())
        size_str = _format_size(result["output"])
        loras_desc = ", ".join(f"{a['name']} ({a['strength']})" for a in result.get("loras", [])) if result.get("loras") else ""
        baked_vae_desc = f"<b>Baked VAE:</b> <code>{result['baked_vae']}</code><br>" if result.get("baked_vae") else ""
        remap = result.get("anima_remap")
        remap_desc = (
            f"<b>Anima remap:</b> {remap['from_blocks']}-block &rarr; {remap['to_blocks']}-block "
            f"({remap['frozen_blocks']} shared blocks merged, {remap['inserted_blocks']} inserted blocks "
            + (
                f"written with the {remap.get('extend_rule', 'blend')} rule at "
                f"extend_ratio {remap['extend_ratio']})<br>"
                if remap.get("extend_ratio")
                else "kept from A)<br>"
            )
            if remap
            else ""
        )
        report = (
            f"<div style='margin-top: 10px; line-height: 1.6; font-size: 14px;'>"
            f"<b>Checkpoint saved to:</b> <code>{result['output']}</code><br>"
            f"<b>File size:</b> <span style='color: #10b981; font-weight: bold;'>{size_str}</span><br>"
            f"<b>Format:</b> <code>{result['output_format']}</code> (Mode: <code>{save_mode}</code>)<br>"
            f"<b>Merged layers:</b> UNet: {result['merged']['unet']}, "
            + (f"LLM adapter: {result['merged']['llm_adapter']}, " if result["merged"].get("llm_adapter") else "")
            + f"CLIP: {result['merged']['clip']}, VAE: {result['merged']['vae']}<br>"
            + components_desc
            + validation_desc
            + support
            + remap_desc
            + baked_vae_desc
            + multi_sum.shares_html(result.get("shares") or ())
            + (f"<b>Baked LoRAs:</b> {loras_desc}<br>" if loras_desc else "")
            + f"</div>"
        )
        if test_first:
            report += (
                "<div style='color:#fcd34d; margin-top: 6px;'><b>This is a test merge.</b> Refresh the checkpoint "
                f"list at the top of the page, generate with <code>{html.escape(os.path.basename(output_path))}</code>, "
                "then come back here to keep or discard it.</div>"
            )
        llm_adapter_hits = [a["name"] for a in result.get("loras", []) if a.get("llm_adapter_warning")]
        if llm_adapter_hits:
            gr.Warning(f"LoRA(s) with LLM adapter weights baked in: {', '.join(llm_adapter_hits)}. Anima's own training guidance says never to train these alongside a LoRA.", duration=10)
            report += f"<div style='color:orange; margin-top: 6px;'>Warning: {', '.join(llm_adapter_hits)} contains LLM adapter weights — not recommended by Anima's own training guidance.</div>"
        if skipped_total:
            smaller = sorted({s["from_blocks"] for s in result.get("shares") or () if s.get("from_blocks")})
            if smaller:
                report += (
                    f"<div style='color:#6b7280; margin-top: 6px;'>{skipped_total} layer(s) are missing from the "
                    f"smaller Anima models ({', '.join(f'{n}-block' for n in smaller)}) and were averaged without "
                    "them. This is expected.</div>"
                )
            elif remap and not remap.get("extend_ratio"):
                report += (
                    f"<div style='color:#6b7280; margin-top: 6px;'>{skipped_total} layer(s) kept from Model A "
                    f"(the {remap['inserted_blocks']} blocks Anima's expansion inserted have no counterpart in a "
                    f"{remap['from_blocks']}-block model). This is expected.</div>"
                )
            else:
                report += f"<div style='color:orange; margin-top: 6px;'>Warning: {skipped_total} layer(s) skipped (missing or incompatible between models).</div>"
        return gr.update(choices=sorted(sd_models.checkpoint_tiles())), report
    except Cancelled:
        return _cancelled_result("Merge")
    except checkpoint_merge.MergeError as e:
        gr.Warning(str(e), duration=8)
        return gr.update(), f"<div class='error'>{e}</div>"
    except Exception as e:
        gr.Warning("Failed to merge checkpoints.", duration=5)
        return gr.update(), _err_html(e)


# --- Test merges ----------------------------------------------------------


def trial_panel():
    """Updates for the test-merge panel: shown only while one is waiting."""
    pending = trial_merges.trials.pending()
    choices = [(f"{t['name']} - {_format_size(t['path'])}", t["path"]) for t in pending]
    return gr.update(visible=bool(pending)), gr.update(choices=choices, value=choices[0][1] if choices else None)


def settle_trial(path: str, keep: bool) -> str:
    """Keep or discard one test merge, and say what happened.

    Takes the lock generations and merges run under: the file may be the one
    being generated with, and letting go of it means unloading the model.
    """
    if not call_queue.queue_lock.acquire(blocking=False):
        raise trial_merges.TrialError("Forge is busy. Try again when the current generation or merge ends.")
    try:
        if keep:
            return trial_merges.trials.keep(path, release=sd_models.unload_model_weights)
        return trial_merges.trials.discard(path, release=sd_models.unload_model_weights)
    finally:
        call_queue.queue_lock.release()
        sd_models.list_models()


def _settle_trial_handler(path: str, keep: bool):
    if not path:
        return (*trial_panel(), gr.update(), gr.update())
    try:
        result = settle_trial(path, keep)
    except Exception as e:
        return (*trial_panel(), _err_html(e), gr.update())
    name = html.escape(os.path.basename(result))
    done = (
        f"<b style='color:#10b981;'>Kept as {name}.</b> Refresh the checkpoint list at the top of the page and pick it there."
        if keep
        else f"<b>{name} was deleted.</b> If it was selected at the top of the page, refresh the list and pick another checkpoint."
    )
    return (
        *trial_panel(),
        f"<div style='margin-top: 6px; font-size: 13px;'>{done}</div>",
        gr.update(choices=sorted(sd_models.checkpoint_tiles())),
    )


def keep_trial_handler(path: str):
    return _settle_trial_handler(path, True)


def discard_trial_handler(path: str):
    return _settle_trial_handler(path, False)


# --- Quantize Checkpoint --------------------------------------------------


def quantize_handler(id_task, checkpoint_name: str, format_label: str, save_mode_label: str, output_filename: str):
    if not checkpoint_name:
        gr.Warning("Select a checkpoint.")
        return gr.update(), "<div>Select a checkpoint.</div>"
    try:
        checkpoint_path = _checkpoint_path(checkpoint_name)
        output_format = FORMAT_LABEL_TO_KEY.get(format_label, "same")
        save_mode = SAVE_MODE_LABEL_TO_KEY.get(save_mode_label, "unet_only")

        if not output_filename:
            raise ValueError("Enter an output filename.")
        if not output_filename.endswith(".safetensors"):
            output_filename += ".safetensors"
        output_path = os.path.join(sd_models.model_path, output_filename)
        _refuse_existing(output_path)

        progress_cb = _make_progress_cb("quantize")

        result = checkpoint_quantize.quantize_checkpoint(checkpoint_path, output_path, output_format, save_mode=save_mode, progress_cb=progress_cb)

        sd_models.list_models()
        gr.Info("Checkpoint converted successfully!", duration=5)
        size_str = _format_size(result["output"])
        html = (
            f"<div style='margin-top: 10px; line-height: 1.6; font-size: 14px;'>"
            f"<b>Checkpoint saved to:</b> <code>{result['output']}</code><br>"
            f"<b>File size:</b> <span style='color: #10b981; font-weight: bold;'>{size_str}</span><br>"
            f"<b>Converted layers:</b> {result['converted_layers']}<br>"
            f"<b>Format:</b> <code>{result['output_format']}</code> (Mode: <code>{save_mode}</code>)"
            f"</div>"
        )
        return gr.update(choices=sorted(sd_models.checkpoint_tiles())), html
    except Cancelled:
        return _cancelled_result("Conversion")
    except checkpoint_quantize.QuantizeError as e:
        gr.Warning(str(e), duration=8)
        return gr.update(), f"<div class='error'>{e}</div>"
    except Exception as e:
        gr.Warning("Failed to convert checkpoint.", duration=5)
        return gr.update(), _err_html(e)


# --- Tab layout -----------------------------------------------------------


# --- Extract LoRA ----------------------------------------------------------

#: Label -> safetensors dtype code, in the vocabulary lora_extract writes.
EXTRACT_DTYPE_CHOICES = [("BF16", "BF16"), ("FP16", "F16"), ("FP32", "F32")]


def _lora_output_dir() -> str:
    """Where Forge looks for LoRAs, so an extraction lands where it is usable.

    Asks the option first and falls back to the directory the loader is already
    reading from: a user who moved their LoRAs should not have to move the
    result too.
    """
    configured = getattr(shared.cmd_opts, "lora_dir", None)
    if configured and os.path.isdir(configured):
        return configured
    for path in lora_bake.available_loras().values():
        parent = os.path.dirname(path)
        if os.path.isdir(parent):
            return parent
    return os.path.join(getattr(shared, "models_path", "models"), "Lora")


def _one_output(handler):
    """Adapt a handler that returns one HTML string to Forge's GPU wrapper.

    `call_queue.wrap_gradio_call_no_job` treats a handler's return as the list
    of outputs -- `list(res)` -- and appends "Time taken" to the last one. A
    bare string became a list of characters, and the page showed the result
    as every character of its HTML separated by commas. One output, so one
    item in a tuple.
    """
    def run(*args, **kwargs):
        return (handler(*args, **kwargs),)

    run.__name__ = handler.__name__
    return run


def _suggested_extract_name(original: str, tuned: str, rank: int) -> str:
    """A filename that says what the file is without being opened."""
    def stem(name: str) -> str:
        base = os.path.splitext(os.path.basename(name or ""))[0]
        return "".join(c for c in base if c.isalnum() or c in "-_") or "model"

    return f"{stem(tuned)}-minus-{stem(original)}-r{int(rank)}.safetensors"


def _extract_plan(original: str, tuned: str, rank, conv_rank, dtype: str, allow_quantized: bool = False):
    if not original or not tuned:
        return None
    return lora_extract.plan_extraction(
        _checkpoint_path(original),
        _checkpoint_path(tuned),
        rank=int(rank),
        conv_rank=int(conv_rank),
        output_dtype=dtype,
        allow_quantized=bool(allow_quantized),
    )


def extract_preview_handler(original: str, tuned: str, rank, conv_rank, dtype: str, allow_quantized: bool = False):
    """Badges, the plan, and a suggested filename -- all from headers.

    Runs on every change because it costs a header read: the point of the panel
    is that the consequences of a rank change are visible before the run, not
    after it.
    """
    o_info = _get_cached_checkpoint_info(original)
    t_info = _get_cached_checkpoint_info(tuned)
    o_html = format_badges_html(o_info) if o_info else ""
    t_html = format_badges_html(t_info, compatible_with_info=o_info) if t_info else ""

    try:
        plan = _extract_plan(original, tuned, rank, conv_rank, dtype, allow_quantized)
    except Exception as e:
        return o_html, t_html, _err_html(e), gr.update()

    if plan is None:
        return o_html, t_html, "", gr.update()

    return (
        o_html,
        t_html,
        lora_extract.format_extraction_preview_html(plan),
        gr.update(placeholder=_suggested_extract_name(original, tuned, rank)),
    )


def extract_run_handler(
    id_task,
    original: str,
    tuned: str,
    rank,
    conv_rank,
    dtype: str,
    device: str,
    min_diff,
    filename: str,
    allow_quantized: bool = False,
    limit: bool = False,
):
    try:
        plan = _extract_plan(original, tuned, rank, conv_rank, dtype, allow_quantized)
        if plan is None:
            raise ValueError("Select both an original and a tuned checkpoint.")
        if not plan.ok:
            # Already shown in the preview; repeated here because the user may
            # have pressed the button without reading it.
            return lora_extract.format_extraction_preview_html(plan)

        name = (filename or "").strip() or _suggested_extract_name(original, tuned, rank)
        name = os.path.basename(name)
        if not name.endswith(".safetensors"):
            name += ".safetensors"
        output_path = os.path.join(_lora_output_dir(), name)
        _refuse_existing(output_path)

        # The console too: it is where a long run is watched from when the page
        # is on another machine, or was reloaded mid-run.
        console = ConsoleProgress("modules")

        def progress_cb(done, total, key):
            if not total:
                return
            pct = 100 * done / total
            shared.state.textinfo = f"Extracting {name}: module {done} of {total}"
            shared.state.sampling_steps = 100
            shared.state.sampling_step = int(pct)
            console.update(f"Extracting {name}", done, total)

        try:
            result = lora_extract.extract_lora(
                plan,
                output_path,
                min_diff=float(min_diff),
                clamp_quantile=lora_extract.CLAMP_QUANTILE if limit else None,
                device=device,
                progress_cb=progress_cb,
            )
        finally:
            console.close()
    except Exception as e:
        return _err_html(e)

    size = lora_extract._human_bytes(result["bytes"])
    skipped = (
        f" &nbsp;&bull;&nbsp; {result['skipped']} modules below the difference floor were left out"
        if result["skipped"]
        else ""
    )
    if result["only_rounding"]:
        matrices = plan.decomposable_count
        skipped += (
            f"<div style='color: #fcd34d; margin-top: 4px;'>{result['only_rounding']} of {matrices} weight "
            "matrices changed no more than the quantization's rounding and were left out.</div>"
        )
    return (
        "<div style='margin-top: 6px; padding: 8px 10px; border-radius: 4px; "
        "background: rgba(16, 185, 129, 0.15); border: 1px solid #10b981; font-size: 12px;'>"
        f"<b style='color: #6ee7b7;'>Saved {html.escape(name)}</b> &nbsp;&bull;&nbsp; "
        f"{result['tensors']} tensors &nbsp;&bull;&nbsp; {size}{skipped}"
        "<div style='color: #9ca3af; margin-top: 4px;'>Press the refresh button on any LoRA list to see it.</div>"
        "</div>"
    )


# --- LoRA + LoRA -> LoRA ---------------------------------------------------

#: Slots on the LoRA Merge tab. Six because concatenation makes the
#: accumulated rank the sum of the inputs, and six rank-64 adapters already
#: compress from rank 384 -- past that the compression is doing more work than
#: the merge is.
MAX_MERGE_SOURCES = 6


def _picked_loras(names, weights):
    """(paths, weights) for the slots that actually name a LoRA."""
    library = {}
    try:
        library = lora_bake.available_loras()
    except Exception:
        library = {}
    paths, picked = [], []
    for name, weight in zip(names, weights):
        if not name or name == NONE_LABEL:
            continue
        path = library.get(name)
        if path:
            paths.append(path)
            picked.append(float(weight if weight is not None else 1.0))
    return paths, picked


def _lora_merge_plan(names, weights, target_rank, dtype):
    paths, picked = _picked_loras(names, weights)
    if len(paths) < 2:
        return None
    return lora_merge.plan_merge(
        paths, picked, target_rank=int(target_rank or 0), output_dtype=dtype
    )


def _suggested_merge_name(names, target_rank) -> str:
    """A filename that says what went in without opening the file."""
    def stem(name: str) -> str:
        base = os.path.splitext(os.path.basename(name or ""))[0]
        return "".join(c for c in base if c.isalnum() or c in "-_") or "lora"

    parts = [stem(n) for n in names if n and n != NONE_LABEL]
    if not parts:
        return ""
    rank = f"-r{int(target_rank)}" if int(target_rank or 0) > 0 else "-exact"
    return "+".join(parts[:3]) + rank + ".safetensors"


def lora_merge_preview_handler(*args):
    """The panel and a suggested name, from headers alone.

    Same contract as the extraction preview: everything a run would do is on
    screen before anything is read, because the answer to "should I compress
    this" is a number the user can only see here.
    """
    names = list(args[:MAX_MERGE_SOURCES])
    weights = list(args[MAX_MERGE_SOURCES:MAX_MERGE_SOURCES * 2])
    target_rank, dtype = args[MAX_MERGE_SOURCES * 2], args[MAX_MERGE_SOURCES * 2 + 1]
    try:
        plan = _lora_merge_plan(names, weights, target_rank, dtype)
    except Exception as e:
        return _err_html(e), gr.update()
    if plan is None:
        return (
            "<div style='margin-top:8px;font-size:13px;color:#9ca3af;'>"
            "Pick at least two LoRAs.</div>",
            gr.update(),
        )
    return (
        _lora_merge_architecture_html(names) + lora_merge.format_merge_preview_html(plan),
        gr.update(placeholder=_suggested_merge_name(names, target_rank)),
    )


def _lora_merge_architecture_html(names) -> str:
    """A note when the picked LoRAs were made for different architectures.

    Merging still runs when the shapes allow it; the note is there because the
    shapes can line up by accident (an attention-only LoRA fits several
    families) and the result would then mean nothing.
    """
    try:
        library = lora_bake.available_loras()
        picked = [(n, library[n]) for n in names if n and n != NONE_LABEL and n in library]
        split = lora_labels.disjoint_architectures(picked)
    except Exception:
        return ""
    if not split:
        return ""
    listed = ", ".join(f"{html.escape(n)} ({'/'.join(sorted(a))})" for n, a in split)
    return (
        "<div style='margin-top:6px;font-size:12px;color:#f59e0b;'>"
        f"These LoRAs look made for different architectures: {listed}.</div>"
    )


def lora_merge_run_handler(id_task, *args):
    names = list(args[:MAX_MERGE_SOURCES])
    weights = list(args[MAX_MERGE_SOURCES:MAX_MERGE_SOURCES * 2])
    target_rank = args[MAX_MERGE_SOURCES * 2]
    dtype = args[MAX_MERGE_SOURCES * 2 + 1]
    device = args[MAX_MERGE_SOURCES * 2 + 2]
    filename = args[MAX_MERGE_SOURCES * 2 + 3]
    try:
        plan = _lora_merge_plan(names, weights, target_rank, dtype)
        if plan is None:
            raise ValueError("Pick at least two LoRAs to merge.")
        if not plan.ok:
            # Already in the preview; repeated because the button can be
            # pressed without reading it.
            return lora_merge.format_merge_preview_html(plan)

        name = (filename or "").strip() or _suggested_merge_name(names, target_rank)
        name = os.path.basename(name)
        if not name.endswith(".safetensors"):
            name += ".safetensors"
        output_path = os.path.join(_lora_output_dir(), name)
        _refuse_existing(output_path)

        console = ConsoleProgress("modules")

        def progress_cb(done, total, key):
            if not total:
                return
            pct = 100 * done / total
            shared.state.textinfo = f"Merging into {name}: {pct:.0f}%"
            shared.state.sampling_steps = 100
            shared.state.sampling_step = int(pct)
            console.update(f"Merging into {name}", done, total)

        try:
            result = lora_merge.merge_loras(
                plan, output_path, device=device, progress_cb=progress_cb
            )
        finally:
            console.close()
    except Exception as e:
        return _err_html(e)

    compressed = (
        f" &nbsp;&bull;&nbsp; {result['compressed_modules']} modules compressed"
        if result["compressed_modules"]
        else " &nbsp;&bull;&nbsp; exact, nothing compressed"
    )
    return (
        "<div style='margin-top: 6px; padding: 8px 10px; border-radius: 4px; "
        "background: rgba(16, 185, 129, 0.15); border: 1px solid #10b981; font-size: 12px;'>"
        f"<b style='color: #6ee7b7;'>Saved {html.escape(name)}</b> &nbsp;&bull;&nbsp; "
        f"{result['modules']} modules &nbsp;&bull;&nbsp; "
        f"{lora_merge._human_bytes(result['file_size'])}{compressed}"
        "<div style='color: #9ca3af; margin-top: 4px;'>Press the refresh button on any LoRA list to see it.</div>"
        "</div>"
    )


def create_merge_studio_tab():
    with gr.Blocks(analytics_enabled=False) as merge_studio_interface:
        gr.Markdown("## Merge Studio")

        # Shared invisible input: JS overwrites its value with a generated
        # task(...) id right before submit, which modules/call_queue.py's
        # wrap_gradio_gpu_call() picks up to register/track progress -- the
        # same mechanism the native Checkpoint Merger uses.
        dummy_component = gr.Textbox(visible=False)

        with gr.Tabs():
            with gr.Tab("Checkpoint Merge & Studio"):
                gr.Markdown(
                    "The all-in-one studio to merge checkpoints (Weighted Sum / Add Difference), convert or quantize "
                    "precision (No Interpolation), and bake LoRAs directly into model weights with full Anima and "
                    "quantization support."
                )
                gr.Markdown(COMPATIBLE_MODELS_NOTE)
                gr.Markdown("All models (A/B/C) must be checked individually — mixing a compatible A with an incompatible B/C will be rejected with a clear error.")
                with gr.Row():
                    with gr.Column():
                        # `value=None` on every picker that starts empty: left
                        # unsaid, Gradio 6 selects the first choice, and a Model
                        # C nobody chose would take part in the merge.
                        merge_primary = gr.Dropdown(label="Primary Model (A)", choices=sorted(sd_models.checkpoint_tiles()), value=None)
                        primary_badge = gr.HTML("")
                    with gr.Column() as secondary_col:
                        merge_secondary = gr.Dropdown(label="Secondary Model (B)", choices=sorted(sd_models.checkpoint_tiles()), value=None)
                        secondary_badge = gr.HTML("")
                    with gr.Column(visible=False) as tertiary_col:
                        merge_tertiary = gr.Dropdown(label="Tertiary Model (C)", choices=sorted(sd_models.checkpoint_tiles()), value=None)
                        tertiary_badge = gr.HTML("")
                        # Some modes work with or without Model C, and a
                        # dropdown cannot go back to empty by itself.
                        gr.Button("Clear Model C", size="sm").click(
                            fn=lambda: None, outputs=[merge_tertiary], queue=False, show_progress=False,
                        )
                    def refresh_models_and_cache():
                        _checkpoint_info_cache.clear()
                        sd_models.list_models()

                    create_refresh_button(
                        [merge_primary, merge_secondary, merge_tertiary],
                        refresh_models_and_cache,
                        lambda: {"choices": sorted(sd_models.checkpoint_tiles())},
                        "merge_studio_refresh_models",
                    )

                merge_primary.change(
                    fn=primary_badge_handler,
                    inputs=[merge_primary, merge_secondary, merge_tertiary],
                    outputs=[primary_badge, secondary_badge, tertiary_badge],
                    show_progress=False,
                    queue=False,
                )
                merge_secondary.change(
                    fn=secondary_badge_handler,
                    inputs=[merge_primary, merge_secondary],
                    outputs=[secondary_badge],
                    show_progress=False,
                    queue=False,
                )
                merge_tertiary.change(
                    fn=tertiary_badge_handler,
                    inputs=[merge_primary, merge_tertiary],
                    outputs=[tertiary_badge],
                    show_progress=False,
                    queue=False,
                )

                # A Dropdown rather than a Radio: the mode list grows, and
                # Gradio filters a dropdown as you type where a Radio renders
                # as ragged rows of buttons. The panel below carries the
                # formula, which `info=` cannot format.
                with gr.Row():
                    merge_interp = gr.Dropdown(
                        choices=[label for label, _ in INTERP_CHOICES],
                        value=INTERP_KEY_TO_LABEL[merge_modes.INTERP_WEIGHTED_SUM],
                        label="Interpolation Method",
                        filterable=True,
                    )
                    merge_multiplier = gr.Slider(minimum=0.0, maximum=1.0, value=0.5, step=0.05, label="Multiplier (M) — α")
                    # The mode decides whether this exists at all. Sum Twice
                    # has a beta because of what Sum Twice is, not because the
                    # user asked for an advanced view.
                    merge_beta = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.5,
                        step=0.05,
                        label=merge_modes.MERGE_MODES_BY_KEY[
                            merge_modes.INTERP_SUM_TWICE
                        ].beta_label,
                        visible=False,
                    )
                    # Only the stochastic modes have one. Recorded in the
                    # recipe, because a merge that cannot be repeated makes
                    # its own recipe a lie.
                    merge_seed = gr.Number(
                        value=0,
                        precision=0,
                        label="Seed — change it to draw a different subset",
                        visible=False,
                    )
                    merge_rank = gr.Slider(
                        minimum=4,
                        maximum=512,
                        value=merge_modes.LOW_RANK_DEFAULT,
                        step=4,
                        label="Rank — directions kept per layer",
                        visible=False,
                    )

                # Multi Sum only. A and B keep their own pickers above; what is
                # new is a share for everyone and the slots after B.
                with gr.Column(visible=False) as multi_col:
                    with gr.Row():
                        multi_share_a = gr.Slider(minimum=0.0, maximum=5.0, value=1.0, step=0.05, label="Share of Model A")
                        multi_share_b = gr.Slider(minimum=0.0, maximum=5.0, value=1.0, step=0.05, label="Share of Model B")
                    multi_dds, multi_rows, multi_controls = [], [], [multi_share_a, multi_share_b]
                    for _role in MULTI_ROLES:
                        with gr.Row(visible=not multi_rows) as _multi_row:
                            _multi_dd = gr.Dropdown(
                                label=f"Model {_role}",
                                choices=[NONE_LABEL] + sorted(sd_models.checkpoint_tiles()),
                                value=NONE_LABEL,
                                scale=3,
                            )
                            _multi_share = gr.Slider(
                                minimum=0.0, maximum=5.0, value=1.0, step=0.05, label=f"Share of Model {_role}", scale=2,
                            )
                        multi_rows.append(_multi_row)
                        multi_dds.append(_multi_dd)
                        multi_controls += [_multi_dd, _multi_share]
                    create_refresh_button(
                        multi_dds,
                        refresh_models_and_cache,
                        lambda: {"choices": [NONE_LABEL] + sorted(sd_models.checkpoint_tiles())},
                        "merge_studio_refresh_multi",
                    )
                    multi_preview = gr.HTML("")

                for _multi_dd in multi_dds:
                    _multi_dd.change(
                        fn=multi_rows_update, inputs=multi_dds, outputs=multi_rows, show_progress=False, queue=False,
                    )
                for _control in (merge_interp, merge_primary, merge_secondary, *multi_controls):
                    _control.change(
                        fn=multi_sum_preview,
                        inputs=[merge_interp, merge_primary, merge_secondary, *multi_controls],
                        outputs=[multi_preview],
                        show_progress=False,
                        queue=False,
                    )

                merge_mode_html = gr.HTML(
                    merge_modes.merge_mode_panel(merge_modes.INTERP_WEIGHTED_SUM)
                )

                # Absent until Model A and Model B are Anima checkpoints of
                # two different generations -- see
                # `anima_extend_ratio_visibility`. There are no inserted
                # blocks in any other pairing, so there is nothing for this
                # to weight.
                anima_extend_ratio = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.0,
                    step=0.05,
                    visible=False,
                    label="Anima cross-generation: inserted-block blend (extend_ratio)",
                    info=(
                        "Only applies when merging two different Anima generations (28 / 40 / 52 blocks). "
                        "The newer generation's extra blocks have no counterpart in the older model, so at 0.0 they keep "
                        "Model A's weights. Above 0.0 they also blend in the block they were originally copied from. "
                        "If you plan to use LoRAs built for the OLDER generation, match this to the Multiplier: Forge remaps "
                        "such LoRAs onto the inserted blocks too, so an unblended base leaves those blocks reacting to a "
                        "LoRA trained against weights they don't have. Experimental — the inserted blocks diverged in training."
                    ),
                )

                # Shown and hidden with the slider above, which is the control
                # that decides whether an inserted block is written at all --
                # at extend_ratio 0 there is nothing for a write rule to
                # govern, so the two travel together.
                anima_extend_rule = gr.Radio(
                    choices=[label for label, _ in ANIMA_EXTEND_RULE_CHOICES],
                    value=ANIMA_EXTEND_RULE_CHOICES[0][0],
                    visible=False,
                    label="Anima cross-generation: inserted-block write rule",
                    info=(
                        "How the blend above is applied. Blend lerps the inserted block towards the older model's "
                        "block it was copied from — both are real layers, but they sit at different depths, so the "
                        "result is an average of two checkpoints inside one block. Delta writes "
                        "insert + ratio × (donor − kept) instead: only the direction Model B moved away from the "
                        "block Model A inherited alongside this one, never B's absolute weights. In Add Difference "
                        "modes the floor is Model C instead: insert + ratio × (B − C), the same change the shared "
                        "blocks get, so a ratio equal to the Multiplier moves the inserts as far as the rest. Under "
                        "Weighted Sum the matching ratio is Multiplier / (1 − Multiplier). Delta is the rule "
                        "the ComfyUI Anima Delta Mix node pack uses; Blend is what this extension has always done."
                    ),
                )

                # Absent rather than disabled for a model the rules cannot
                # address -- see `block_weights_visibility`. Collapsed, because
                # the merge tab already has three accordions and a uniform
                # merge is what almost every run wants.
                with gr.Accordion(
                    "Per-block weights", open=False, visible=False
                ) as block_weights_accordion:
                    gr.Markdown(
                        "Weight parts of the model differently from the Multiplier. One rule per line: "
                        "a block or a range of blocks, the names inside it, and how much of Model B to take. "
                        "`L05-L09:attn:0.3` changes only the attention of those blocks, and `L05-L09:0.3` the "
                        "whole blocks. Whatever no rule names merges at the Multiplier, and so do the text "
                        "encoder and the VAE. **Where two rules overlap, the later one wins.**"
                    )
                    merge_block_weights = gr.Textbox(
                        label="Rules",
                        lines=4,
                        max_lines=12,
                        placeholder="One rule per line. The names this model uses are listed below.",
                    )
                    with gr.Row(equal_height=True):
                        # Every checkpoint, not only the ones that carry
                        # rules: finding those means reading 227 headers off
                        # a network share at build time. "Import rules" says
                        # so when the one you picked has none.
                        block_weights_source = gr.Dropdown(
                            label="Copy the rules from another checkpoint",
                            choices=sorted(sd_models.checkpoint_tiles()), value=None,
                            scale=4,
                        )
                        block_weights_import = gr.Button("Import rules", scale=1)
                        create_refresh_button(
                            block_weights_source,
                            refresh_models_and_cache,
                            lambda: {"choices": sorted(sd_models.checkpoint_tiles())},
                            "merge_studio_refresh_block_weight_source",
                        )
                    merge_block_profile = gr.HTML(
                        elemental_weights.format_weight_editor_html(
                            elemental_weights.parse_weight_spec(""), None, []
                        )
                    )

                with gr.Accordion("Bake LoRA(s) into Checkpoint (Optional)", open=False):
                    gr.Markdown("Optionally apply one or multiple LoRAs (e.g. Turbo LoRA, Style LoRAs) directly into the checkpoint weights.")
                    merge_lora_tags = gr.Textbox(
                        label="Paste LoRAs from a prompt",
                        placeholder=LORA_TAGS_PLACEHOLDER,
                        lines=2,
                        info="Paste a prompt or its <lora:name:weight> tags and the rows below are filled with each LoRA and its weight.",
                    )
                    merge_lora_tags_status = gr.HTML("")
                    merge_lora_rows = []
                    merge_lora_row_layouts = []
                    merge_lora_del_btns = []
                    for i in range(1, MAX_LORAS + 1):
                        with gr.Row(visible=(i == 1)) as lora_row_layout:
                            merge_lora_dd = gr.Dropdown(label=f"LoRA {i}", choices=_lora_choices(), value=NONE_LABEL, scale=3)
                            merge_strength = gr.Slider(
                                label="Strength",
                                minimum=0.0,
                                maximum=2.0,
                                value=1.0,
                                step=0.05,
                                scale=2,
                                info="For Anima checkpoints, consider starting around 0.6-0.8 (e.g. 0.6 for Turbo)." if i == 1 else None,
                            )
                            create_refresh_button([merge_lora_dd], lora_bake.reload_loras, lambda: {"choices": _lora_choices()}, f"merge_studio_lora_refresh_{i}")
                            del_btn = gr.Button("X", elem_classes=["tool", "merge-studio-remove-lora-btn"], variant="stop")
                            merge_lora_rows.append((merge_lora_dd, merge_strength))
                            merge_lora_row_layouts.append(lora_row_layout)
                            merge_lora_del_btns.append(del_btn)

                    with gr.Row():
                        add_lora_btn = gr.Button("Add LoRA", variant="secondary")
                        clear_loras_btn = gr.Button("Clear All LoRAs", variant="secondary")

                    lora_count_state = gr.State(value=1)

                    def add_lora_slot(count):
                        new_count = min(count + 1, MAX_LORAS)
                        return [new_count] + [gr.update(visible=(i < new_count)) for i in range(MAX_LORAS)]

                    def clear_all_slots():
                        row_updates = [gr.update(visible=(i == 0)) for i in range(MAX_LORAS)]
                        val_updates = [gr.update(value=NONE_LABEL) for _ in range(MAX_LORAS)]
                        str_updates = [gr.update(value=1.0) for _ in range(MAX_LORAS)]
                        return [1] + row_updates + val_updates + str_updates

                    add_lora_btn.click(
                        fn=add_lora_slot,
                        inputs=[lora_count_state],
                        outputs=[lora_count_state] + merge_lora_row_layouts,
                        queue=False,
                    )
                    clear_loras_btn.click(
                        fn=clear_all_slots,
                        inputs=[],
                        outputs=[lora_count_state] + merge_lora_row_layouts + [dd for dd, _ in merge_lora_rows] + [st for _, st in merge_lora_rows],
                        queue=False,
                    )

                    def make_remove_lora_fn(k: int):
                        def remove_lora_at(count, *vals):
                            dds = list(vals[:MAX_LORAS])
                            sts = list(vals[MAX_LORAS:])
                            if count <= 1:
                                dds[0] = NONE_LABEL
                                sts[0] = 1.0
                                new_count = 1
                            else:
                                dds.pop(k)
                                sts.pop(k)
                                dds.append(NONE_LABEL)
                                sts.append(1.0)
                                new_count = max(1, count - 1)

                            row_updates = [gr.update(visible=(i < new_count)) for i in range(MAX_LORAS)]
                            dd_updates = [gr.update(value=dds[i]) for i in range(MAX_LORAS)]
                            st_updates = [gr.update(value=sts[i]) for i in range(MAX_LORAS)]
                            return [new_count] + row_updates + dd_updates + st_updates

                        return remove_lora_at

                    all_lora_inputs = [lora_count_state] + [dd for dd, _ in merge_lora_rows] + [st for _, st in merge_lora_rows]
                    all_lora_outputs = [lora_count_state] + merge_lora_row_layouts + [dd for dd, _ in merge_lora_rows] + [st for _, st in merge_lora_rows]

                    for idx, del_btn in enumerate(merge_lora_del_btns):
                        del_btn.click(
                            fn=make_remove_lora_fn(idx),
                            inputs=all_lora_inputs,
                            outputs=all_lora_outputs,
                            queue=False,
                        )

                    merge_lora_tags.change(
                        fn=lambda text: _lora_slots_from_tags(text, MAX_LORAS, 0.0, 2.0),
                        inputs=[merge_lora_tags],
                        outputs=all_lora_outputs + [merge_lora_tags_status],
                        show_progress=False,
                        queue=False,
                    )

                merge_save_mode = gr.Radio(
                    # reForge: the diffusion model only (host.FULL_SAVE_REFUSED)
                    choices=[label for label, key in SAVE_MODE_CHOICES if key != "full" or not host.is_reforge()],
                    value=SAVE_MODE_CHOICES[0][0],
                    label="Save mode",
                    info="UNet Only produces a much smaller file (matches native 'Save UNet Only') -- use it if you already load this checkpoint's VAE/text encoder as separate files.",
                )

                with gr.Row(equal_height=True):
                    merge_device = gr.Dropdown(
                        label="Device",
                        choices=[label for label, _ in DEVICE_CHOICES],
                        value=DEVICE_CHOICES[0][0],
                    )
                    merge_output_name = gr.Textbox(label="Filename to save", placeholder="e.g. merged_anima.safetensors")
                    merge_discard = gr.Textbox(label="Layers to discard (regex)", placeholder="")

                merge_test_first = gr.Checkbox(
                    label="Test merge: try it before keeping it",
                    value=False,
                    info=(
                        "Saves the file with -TEST in its name. Generate with it, then keep it under the final "
                        "name or delete it, with the buttons that appear below Merge."
                    ),
                )

                with gr.Row(equal_height=True):
                    merge_format = _format_dropdown("Output format (diffusion model)", info=OUTPUT_FORMAT_SPEED_NOTE)
                    merge_clip_format = _format_dropdown("Text encoder format (only for Full mode)", info=OUTPUT_FORMAT_SPEED_NOTE)
                    merge_vae_format = _format_dropdown("VAE format (only for Full mode)")

                merge_precision = gr.Radio(
                    choices=[label for label, _ in MERGE_PRECISION_CHOICES],
                    value=MERGE_PRECISION_CHOICES[0][0],
                    label="Merge precision (diffusion model)",
                    info=(
                        "FP32 merges and bakes LoRAs in float32 and quantizes from that, so small changes such as "
                        "turbo/DMD LoRAs survive. Best on a bf16 Model A with an FP32 or quantized output ('Same as "
                        "source' rounds back to bf16). An int8 Model A also works: keep 'Same as source' there. "
                        "An FP32 Model A (an earlier FP32 merge) is loaded in FP32 instead of being rounded to bf16."
                    ),
                )

                merge_text_stage = gr.Checkbox(
                    label="Also quantize the text stage (txtfusion)",
                    value=False,
                    visible=False,
                    info=(
                        "Krea 2: makes the file about 0.5 GB smaller at 4 bits, and the prompt reaches the main blocks "
                        "with less precision. Off keeps these layers at full precision. No effect on a Model A that is "
                        "already quantized: its layers are kept as they are."
                    ),
                )

                with gr.Row(equal_height=True):
                    merge_bake_vae = gr.Dropdown(
                        label="Bake VAE",
                        choices=_vae_choices(),
                        value=ORIGINAL_VAE_LABEL,
                        info="Choose a VAE to bake into the checkpoint. 'Original': keep source VAE. 'None': strip VAE.",
                    )
                    create_refresh_button(
                        [merge_bake_vae],
                        lambda: None,
                        lambda: {"choices": _vae_choices()},
                        "merge_studio_refresh_vae",
                    )

                with gr.Accordion("AIO Components", open=True, visible=not host.is_reforge()) as merge_components_accordion:
                    gr.Markdown(
                        "An AIO carries its own text encoder and VAE. Pick the file for each "
                        "component this architecture needs, or keep what the checkpoint already "
                        "has. Nothing is filled in for you, and the Additional Modules "
                        "configured in Forge are never used here."
                    )
                    merge_component_rows = []
                    merge_component_layouts = []
                    merge_component_notes = []
                    for i in range(MAX_COMPONENT_ROWS):
                        with gr.Row(visible=False) as component_row_layout:
                            component_slot = gr.Textbox(value="", visible=False)
                            component_file = gr.Dropdown(label="Component", choices=[], value=None, scale=3)
                            component_format = gr.Dropdown(
                                label="Precision",
                                choices=[c[0] for c in component_ui.COMPONENT_FORMAT_CHOICES],
                                value=component_ui.COMPONENT_FORMAT_CHOICES[0][0],
                                scale=2,
                            )
                        component_note = gr.HTML("")
                        merge_component_rows.append((component_slot, component_file, component_format))
                        merge_component_layouts.append(component_row_layout)
                        merge_component_notes.append(component_note)

                    _component_refresh_outputs = []
                    for layout, (slot, file_dd, fmt), note in zip(
                        merge_component_layouts, merge_component_rows, merge_component_notes
                    ):
                        _component_refresh_outputs += [layout, slot, file_dd, fmt, note]

                    for _trigger in (merge_primary, merge_save_mode):
                        _trigger.change(
                            fn=_refresh_component_rows,
                            inputs=[merge_primary, merge_save_mode],
                            outputs=_component_refresh_outputs,
                            show_progress=False,
                        )

                merge_clip_format.visible = False
                merge_vae_format.visible = False

                merge_save_mode.change(
                    fn=lambda mode: [
                        gr.update(visible=(mode != SAVE_MODE_CHOICES[0][0])),
                        gr.update(visible=(mode != SAVE_MODE_CHOICES[0][0])),
                    ],
                    inputs=[merge_save_mode],
                    outputs=[merge_clip_format, merge_vae_format],
                    show_progress=False,
                    queue=False,
                )

                with InputAccordion(True, label="Save Metadata") as merge_save_metadata:
                    with FormRow():
                        merge_config_source = gr.CheckboxGroup(choices=["A", "B"], value=["A", "B"], label="Copy Metadata from")
                        merge_add_recipe = gr.Checkbox(True, label="Include Merge Recipe")

                    merge_metadata_preview = gr.TextArea(value=None, label="Metadata in JSON Format", visible=False)
                    merge_preview_btn = gr.Button("Preview Metadata from Models")

                    merge_preview_btn.click(fn=preview_metadata_handler, inputs=[merge_primary, merge_secondary, merge_tertiary], outputs=[merge_metadata_preview])

                # Model A decides both whether the editor exists at all and
                # how many blocks the rules have to work with.
                for _control in (merge_primary, merge_format):
                    _control.change(
                        fn=text_stage_visibility,
                        inputs=[merge_primary, merge_format],
                        outputs=[merge_text_stage],
                        show_progress=False,
                        queue=False,
                    )

                for _control in (merge_primary, merge_interp):
                    _control.change(
                        fn=block_weights_visibility,
                        inputs=[merge_primary, merge_interp],
                        outputs=[block_weights_accordion],
                        show_progress=False,
                        queue=False,
                    )

                # Cross-generation is a property of the pair, so B moves it
                # as much as A does, and the mode decides whether B is read
                # at all.
                for _control in (merge_primary, merge_secondary, merge_interp):
                    _control.change(
                        fn=anima_extend_ratio_visibility,
                        inputs=[merge_primary, merge_secondary, merge_interp],
                        outputs=[anima_extend_ratio, anima_extend_rule],
                        show_progress=False,
                        queue=False,
                    )

                # The profile redraws on anything that changes what the rules
                # resolve to: the text, the base, or which model they apply to.
                for _control in (merge_block_weights, merge_multiplier, merge_primary):
                    _control.change(
                        fn=block_weights_preview,
                        inputs=[merge_primary, merge_block_weights, merge_multiplier],
                        outputs=[merge_block_profile],
                        show_progress=False,
                        queue=False,
                    )
                block_weights_import.click(
                    fn=import_block_weights,
                    inputs=[block_weights_source],
                    outputs=[merge_block_weights],
                    queue=False,
                )

                merge_interp.change(
                    fn=merge_update_method,
                    inputs=[merge_interp],
                    outputs=[
                        merge_multiplier, secondary_col, tertiary_col,
                        merge_beta, merge_seed, merge_rank, multi_col, merge_mode_html, merge_config_source,
                    ],
                    show_progress=False,
                    queue=False,
                )

                with gr.Accordion("Save / Load Recipe", open=False):
                    gr.Markdown(
                        "Store every setting on this tab as a JSON file so a bake can be repeated or tweaked later. "
                        "Each model and LoRA is saved with its hash: loading finds files that were moved or renamed, "
                        "and lists any that are missing or were replaced by a different version under the same name."
                    )
                    with gr.Row():
                        recipe_dropdown = gr.Dropdown(label="Saved recipes", choices=list_recipes(), value=None, scale=3)
                        create_refresh_button([recipe_dropdown], lambda: None, lambda: {"choices": list_recipes()}, "merge_studio_recipe_refresh")
                        recipe_load_btn = gr.Button("Load", variant="secondary", scale=1)
                    with gr.Row():
                        recipe_name = gr.Textbox(label="Save as", placeholder="e.g. anima-turbo-bake", scale=3)
                        recipe_save_btn = gr.Button("Save", variant="secondary", scale=1)
                    recipe_status = gr.HTML("")

                # The merge gate. Set by loading a recipe: the files it names
                # that are missing or have changed. The box sits right above
                # the Merge button and only appears when there is something
                # to confirm.
                #
                # A hidden JSON rather than gr.State: the Merge button runs a
                # JS function first, and in Gradio 4.40 a State among the
                # inputs of such an event shifts every later value by one
                # position, so the component rows received the checkbox and
                # the format labels as slot names.
                recipe_review_state = gr.JSON(value=None, visible=False)
                recipe_review_ack = gr.Checkbox(
                    label="Merge anyway: the loaded recipe has missing or changed files (see Save / Load Recipe)",
                    value=False,
                    visible=False,
                )

                recipe_scalars = [
                    merge_primary, merge_secondary, merge_tertiary,
                    merge_interp, merge_multiplier, merge_beta, merge_seed,
                    merge_block_weights, anima_extend_ratio,
                    merge_save_mode, merge_device, merge_output_name, merge_discard,
                    merge_format, merge_clip_format, merge_vae_format,
                    merge_save_metadata, merge_config_source, merge_add_recipe, merge_bake_vae,
                    anima_extend_rule, merge_precision, merge_text_stage, merge_rank,
                ]
                recipe_scalars += multi_controls  # MULTI_FIELDS
                recipe_dds = [dd for dd, _ in merge_lora_rows]
                recipe_sts = [st for _, st in merge_lora_rows]

                recipe_save_btn.click(
                    fn=save_recipe_handler,
                    inputs=[recipe_name] + recipe_scalars + recipe_dds + recipe_sts + [lora_count_state],
                    outputs=[recipe_dropdown, recipe_status],
                    queue=False,
                )
                recipe_load_btn.click(
                    fn=load_recipe_handler,
                    inputs=[recipe_dropdown],
                    outputs=(
                        recipe_scalars + recipe_dds + recipe_sts
                        + [lora_count_state] + merge_lora_row_layouts
                        + [
                            secondary_col, tertiary_col, merge_beta, merge_seed, merge_rank,
                            multi_col, merge_mode_html, block_weights_accordion,
                            merge_block_profile, recipe_status,
                            recipe_review_state, recipe_review_ack,
                        ]
                    ),
                    queue=False,
                ).then(
                    fn=primary_badge_handler,
                    inputs=[merge_primary, merge_secondary, merge_tertiary],
                    outputs=[primary_badge, secondary_badge, tertiary_badge],
                    show_progress=False,
                    queue=False,
                ).then(
                    # A loaded recipe sets the models from the backend, and the
                    # slider has to follow the pair it just landed on. Chained
                    # rather than added to the load handler's outputs, because
                    # `anima_extend_ratio` is already in `recipe_scalars` there.
                    fn=anima_extend_ratio_visibility,
                    inputs=[merge_primary, merge_secondary, merge_interp],
                    outputs=[anima_extend_ratio, anima_extend_rule],
                    show_progress=False,
                    queue=False,
                )

                with gr.Row():
                    merge_btn = gr.Button("Merge / Process", variant="primary", scale=4)
                    merge_clear_btn = gr.Button("Clear All", variant="secondary", scale=1)
                    # Only on screen while a merge runs: shown by the first step
                    # of the Merge click, hidden again by its last.
                    merge_cancel_btn = gr.Button("Cancel", variant="stop", scale=1, visible=False)
                gr.Markdown(
                    "Cancel stops at the next step and saves nothing. A step already "
                    "running (loading a model, materializing LoRAs) finishes first, "
                    "and once the file is being written it can no longer be cancelled."
                )
                with gr.Group(elem_id="checkpoint_doctor_merge_panel"):
                    merge_html = gr.HTML("")

                # Still here after a reload or a restart, for as long as a
                # test merge is waiting.
                with gr.Column(visible=False) as trial_box:
                    with gr.Row():
                        trial_choice = gr.Dropdown(label="Test merge waiting for a decision", choices=[], value=None, scale=3)
                        trial_keep_btn = gr.Button("Keep", variant="primary", scale=1)
                        trial_discard_btn = gr.Button("Discard (deletes the file)", variant="stop", scale=1)
                trial_html = gr.HTML("")
                _trial_outputs = [trial_box, trial_choice, trial_html, merge_primary]
                trial_keep_btn.click(fn=keep_trial_handler, inputs=[trial_choice], outputs=_trial_outputs, show_progress=False)
                trial_discard_btn.click(
                    fn=discard_trial_handler,
                    js="mergeStudioConfirmDiscard",
                    inputs=[trial_choice],
                    outputs=_trial_outputs,
                    show_progress=False,
                )
                merge_studio_interface.load(fn=trial_panel, outputs=[trial_box, trial_choice], queue=False, show_progress=False)

                # Forge's own flag, reset by shared.state.begin() at the start
                # of every job, so a stray press between merges is harmless.
                merge_cancel_btn.click(fn=lambda: shared.state.interrupt(), queue=False, show_progress=False)

                # Read off the controls, so a field added later is covered and
                # its default cannot drift. Model B and C are in here too: they
                # hide under No Interpolation and keep their value.
                _merge_form_defaults = [c.value for c in recipe_scalars]

                def clear_merge_form():
                    return (
                        [gr.update(value=value) for value in _merge_form_defaults]
                        + clear_all_slots()
                        + ["", "", ""]
                    )

                merge_clear_btn.click(
                    fn=clear_merge_form,
                    inputs=[],
                    outputs=recipe_scalars + all_lora_outputs + [merge_lora_tags, merge_lora_tags_status, merge_html],
                    queue=False,
                    show_progress=False,
                )

                # Clear All empties the form, so nothing is left for the gate
                # to compare against.
                merge_clear_btn.click(
                    fn=lambda: (None, gr.update(value=False, visible=False)),
                    inputs=[],
                    outputs=[recipe_review_state, recipe_review_ack],
                    queue=False,
                    show_progress=False,
                )

                merge_btn.click(
                    fn=lambda: ("", gr.update(visible=True)),
                    outputs=[merge_html, merge_cancel_btn],
                    queue=False,
                    show_progress=False,
                ).then(
                    fn=call_queue.wrap_gradio_gpu_call(merge_handler, extra_outputs=lambda: [gr.skip()]),
                    js="checkpointDoctorMergeProgress",
                    inputs=[
                        dummy_component,
                        merge_primary,
                        merge_secondary,
                        merge_tertiary,
                        merge_interp,
                        merge_multiplier,
                        merge_beta,
                        merge_seed,
                        merge_rank,
                        merge_block_weights,
                        anima_extend_ratio,
                        anima_extend_rule,
                        merge_save_mode,
                        merge_device,
                        merge_output_name,
                        merge_test_first,
                        merge_discard,
                        merge_format,
                        merge_clip_format,
                        merge_vae_format,
                        merge_save_metadata,
                        merge_config_source,
                        merge_add_recipe,
                        merge_bake_vae,
                        merge_precision,
                        merge_text_stage,
                        recipe_review_state,
                        recipe_review_ack,
                        *[c for row in merge_component_rows for c in row],
                        *[c for pair in merge_lora_rows for c in pair],
                        *multi_controls,
                    ],
                    outputs=[merge_primary, merge_html],
                    show_progress=False,
                ).then(
                    # .then runs however the step before it ended: finished,
                    # cancelled, refused by the recipe gate or failed.
                    fn=lambda: gr.update(visible=False),
                    outputs=[merge_cancel_btn],
                    queue=False,
                    show_progress=False,
                ).then(
                    fn=trial_panel,
                    outputs=[trial_box, trial_choice],
                    queue=False,
                    show_progress=False,
                )

            with gr.Tab("Quant Format Doctor"):
                gr.Markdown(
                    "Some quantized checkpoints (e.g. community INT8 builds) have a metadata bug that causes "
                    "`ValueError: Unknown quantization format for layer ...` when loading. This tool diagnoses and fixes it."
                )
                with gr.Row():
                    doctor_checkpoint = gr.Dropdown(label="Checkpoint", choices=sorted(sd_models.checkpoint_tiles()), value=None)
                    create_refresh_button([doctor_checkpoint], sd_models.list_models, lambda: {"choices": sorted(sd_models.checkpoint_tiles())}, "merge_studio_refresh_doctor")

                doctor_diagnose_btn = gr.Button("Diagnose")
                doctor_diag_html = gr.HTML("")

                with gr.Row():
                    doctor_mode = gr.Radio(choices=[("Save as new file", "new"), ("Fix original file", "inplace")], value="new", label="Fix mode")
                    doctor_new_name = gr.Textbox(label="New filename", placeholder="e.g. model_fixed.safetensors")

                doctor_fix_btn = gr.Button("Fix", variant="primary")
                with gr.Group(elem_id="checkpoint_doctor_fix_panel"):
                    doctor_fix_html = gr.HTML("")

                doctor_diagnose_btn.click(fn=diagnose_handler, inputs=[doctor_checkpoint], outputs=[doctor_diag_html])
                doctor_fix_btn.click(fn=lambda: "", outputs=[doctor_fix_html], queue=False, show_progress=False).then(
                    fn=call_queue.wrap_gradio_gpu_call(repair_handler, extra_outputs=lambda: [gr.skip()]),
                    js="checkpointDoctorFixProgress",
                    inputs=[dummy_component, doctor_checkpoint, doctor_mode, doctor_new_name],
                    outputs=[doctor_checkpoint, doctor_fix_html],
                    show_progress=False,
                )

            # Was off from 2026-09-19 (nine minutes on an AMD GPU for the
            # smallest Anima at rank 64, 41% of the delta left behind); on
            # again since 2026-12-08. SHOW_EXTRACT_TAB still switches it.
            with gr.Tab("Extract LoRA", visible=SHOW_EXTRACT_TAB):
                gr.Markdown(
                    "Turn the difference between two checkpoints into a LoRA. Pick the model a tune **started from** "
                    "and the tuned result; what comes out is an adapter that reproduces the change, at a fraction of "
                    "the size. The panel below shows exactly what would be subtracted **before** anything runs."
                )
                gr.Markdown(
                    "Both checkpoints must be the same architecture, ideally stored in **FP32, FP16 or BF16**. "
                    "FP8 and INT8 checkpoints work too, with the option below; other quantized formats are refused."
                )

                with gr.Row():
                    with gr.Column():
                        extract_original = gr.Dropdown(
                            label="Original — what the tune started from",
                            choices=sorted(sd_models.checkpoint_tiles()), value=None,
                        )
                        extract_original_badge = gr.HTML("")
                    with gr.Column():
                        extract_tuned = gr.Dropdown(
                            label="Tuned — the finished model",
                            choices=sorted(sd_models.checkpoint_tiles()), value=None,
                        )
                        extract_tuned_badge = gr.HTML("")

                with gr.Row():
                    create_refresh_button(
                        [extract_original, extract_tuned],
                        sd_models.list_models,
                        lambda: {"choices": sorted(sd_models.checkpoint_tiles())},
                        "merge_studio_refresh_extract",
                    )

                extract_allow_quantized = gr.Checkbox(
                    label="Allow FP8 and INT8 checkpoints",
                    value=False,
                    info=(
                        "Converts their weights back before comparing. Part of the quantization's rounding "
                        "ends up in the LoRA, so use the full-precision version of a model when there is one."
                    ),
                )

                extract_preview = gr.HTML("")

                with gr.Row():
                    extract_rank = gr.Slider(
                        label="Rank", minimum=4, maximum=256, step=4, value=64,
                        info="Higher keeps more of the difference and costs more disk. 64 is a sane default.",
                    )
                    extract_conv_rank = gr.Slider(
                        label="Conv rank", minimum=1, maximum=128, step=1, value=16,
                        info="Used only by UNet models (SD 1.5 / SDXL). Kernels need less rank than linear layers.",
                    )

                with gr.Row():
                    extract_dtype = gr.Dropdown(
                        label="Output precision", choices=EXTRACT_DTYPE_CHOICES, value="BF16"
                    )
                    extract_device = gr.Radio(
                        label="Compute on",
                        choices=[("Auto", "auto"), ("GPU", "cuda"), ("CPU", "cpu")],
                        value="auto",
                        info="The decomposition is many SVDs; on CPU expect minutes to tens of minutes.",
                    )
                    extract_min_diff = gr.Number(
                        label="Difference floor (share of the weight)",
                        value=lora_extract.DEFAULT_MIN_DIFF,
                        info=(
                            "A module that moved less than this fraction of its own "
                            "magnitude is left out instead of contributing noise. "
                            "Relative rather than absolute, because architectures do "
                            "not share a magnitude scale: 0.01 is 1% of the weight."
                        ),
                    )

                extract_limit = gr.Checkbox(
                    label="Limit the strongest values (0.99)",
                    value=False,
                    info=(
                        "Off keeps the difference as it is. On trims the largest 1% of each layer, as kohya's extractor "
                        "does and Merge Studio did up to 0.9.0: the LoRA comes out weaker and further from the tuned model."
                    ),
                )

                extract_filename = gr.Textbox(
                    label="Save as", placeholder="picked automatically from the two model names"
                )
                extract_btn = gr.Button("Extract LoRA", variant="primary")
                # The panel the progress bar is drawn into (javascript/merge_studio.js).
                with gr.Group(elem_id="merge_studio_extract_panel"):
                    extract_result = gr.HTML("")

                _extract_inputs = [
                    extract_original, extract_tuned, extract_rank, extract_conv_rank, extract_dtype,
                    extract_allow_quantized,
                ]
                _extract_outputs = [
                    extract_original_badge, extract_tuned_badge, extract_preview, extract_filename,
                ]
                for _control in _extract_inputs:
                    _control.change(
                        fn=extract_preview_handler,
                        inputs=_extract_inputs,
                        outputs=_extract_outputs,
                        show_progress=False,
                    )

                extract_btn.click(fn=lambda: "", outputs=[extract_result], queue=False, show_progress=False).then(
                    fn=call_queue.wrap_gradio_gpu_call(_one_output(extract_run_handler), extra_outputs=[]),
                    # Without it the run reported progress to Forge and nothing
                    # on the page asked: a long extraction showed no sign of life.
                    js="mergeStudioExtractProgress",
                    inputs=[
                        dummy_component, extract_original, extract_tuned, extract_rank,
                        extract_conv_rank, extract_dtype, extract_device, extract_min_diff,
                        extract_filename, extract_allow_quantized, extract_limit,
                    ],
                    outputs=[extract_result],
                    show_progress=False,
                )

            # Its own tab rather than a mode on the merge tab: the inputs
            # are LoRA files with a weight each rather than three checkpoint
            # slots, the output is an adapter rather than a checkpoint (so
            # save mode, the component grid, the VAE bake and quantisation all
            # mean nothing here), and it refuses by algorithm -- a message no
            # checkpoint merge ever shows.
            with gr.Tab("LoRA Merge"):
                gr.Markdown(
                    "Combine two or more LoRAs into one. Adding the tensors of two adapters does **not** add their "
                    "effects — the delta is `up @ down`, and the sum of two products is not the product of two sums. "
                    "This stacks the factors instead, which is exact, and then optionally compresses the result back down."
                )
                gr.Markdown(
                    "Only plain **LoRA / LoCon** files can be combined this way. LoHa, LoKr, OFT, GLoRA and DoRA "
                    "store their change in a form that does not stack, and are refused by name rather than merged wrongly."
                )

                lora_merge_tags = gr.Textbox(
                    label="Paste LoRAs from a prompt",
                    placeholder=LORA_TAGS_PLACEHOLDER,
                    lines=2,
                    info="Paste a prompt or its <lora:name:weight> tags and the rows below are filled with each LoRA and its weight.",
                )
                lora_merge_tags_status = gr.HTML("")
                lora_merge_rows = []
                lora_merge_layouts = []
                for i in range(1, MAX_MERGE_SOURCES + 1):
                    with gr.Row(visible=(i <= 2)) as merge_source_row:
                        source_dd = gr.Dropdown(
                            label=f"LoRA {i}", choices=_lora_choices(), value=NONE_LABEL, scale=3
                        )
                        source_weight = gr.Slider(
                            label="Weight",
                            minimum=-2.0,
                            maximum=2.0,
                            value=1.0,
                            step=0.05,
                            scale=2,
                            info="Negative subtracts the adapter instead of adding it.",
                        )
                        create_refresh_button(
                            [source_dd],
                            lora_bake.reload_loras,
                            lambda: {"choices": _lora_choices()},
                            f"merge_studio_refresh_lora_merge_{i}",
                        )
                    lora_merge_rows.append((source_dd, source_weight))
                    lora_merge_layouts.append(merge_source_row)

                add_source_btn = gr.Button("Add LoRA", variant="secondary")

                def add_merge_source(count):
                    new_count = min(int(count) + 1, MAX_MERGE_SOURCES)
                    return [new_count] + [
                        gr.update(visible=(i < new_count)) for i in range(MAX_MERGE_SOURCES)
                    ]

                merge_source_count = gr.State(value=2)
                add_source_btn.click(
                    fn=add_merge_source,
                    inputs=[merge_source_count],
                    outputs=[merge_source_count] + lora_merge_layouts,
                    queue=False,
                )

                lora_merge_tags.change(
                    fn=lambda text: _lora_slots_from_tags(text, MAX_MERGE_SOURCES, -2.0, 2.0, min_visible=2),
                    inputs=[lora_merge_tags],
                    outputs=[merge_source_count]
                    + lora_merge_layouts
                    + [dd for dd, _ in lora_merge_rows]
                    + [w for _, w in lora_merge_rows]
                    + [lora_merge_tags_status],
                    show_progress=False,
                    queue=False,
                )

                lora_merge_preview = gr.HTML("")

                with gr.Row():
                    lora_merge_rank = gr.Slider(
                        label="Target rank",
                        minimum=0,
                        maximum=256,
                        step=4,
                        value=0,
                        info=(
                            "0 keeps the result exact: the ranks are simply stacked, so two "
                            "rank-64 adapters give a rank-128 file that reproduces both "
                            "perfectly. Any other value compresses back down to it, which "
                            "costs accuracy and disk in the other direction."
                        ),
                    )
                    lora_merge_dtype = gr.Dropdown(
                        label="Output precision", choices=EXTRACT_DTYPE_CHOICES, value="BF16"
                    )
                    lora_merge_device = gr.Radio(
                        label="Compute on",
                        choices=[("Auto", "auto"), ("GPU", "cuda"), ("CPU", "cpu")],
                        value="auto",
                        info="Only the compression step is heavy, and it works on the stacked rank rather than the layer.",
                    )

                lora_merge_filename = gr.Textbox(
                    label="Save as", placeholder="picked automatically from the LoRA names"
                )
                lora_merge_btn = gr.Button("Merge LoRAs", variant="primary")
                with gr.Group(elem_id="merge_studio_lora_merge_panel"):
                    lora_merge_result = gr.HTML("")

                _merge_source_inputs = (
                    [dd for dd, _ in lora_merge_rows]
                    + [w for _, w in lora_merge_rows]
                    + [lora_merge_rank, lora_merge_dtype]
                )
                for _control in _merge_source_inputs:
                    _control.change(
                        fn=lora_merge_preview_handler,
                        inputs=_merge_source_inputs,
                        outputs=[lora_merge_preview, lora_merge_filename],
                        show_progress=False,
                        queue=False,
                    )

                lora_merge_btn.click(
                    fn=lambda: "", outputs=[lora_merge_result], queue=False, show_progress=False
                ).then(
                    fn=call_queue.wrap_gradio_gpu_call(
                        _one_output(lora_merge_run_handler), extra_outputs=[]
                    ),
                    js="mergeStudioLoraMergeProgress",
                    inputs=[dummy_component] + _merge_source_inputs
                    + [lora_merge_device, lora_merge_filename],
                    outputs=[lora_merge_result],
                    show_progress=False,
                )

            with gr.Tab("Model Recipe & Inspector"):
                gr.Markdown(
                    "Inspect any model Forge can load, without reading weights into RAM/VRAM. "
                    "**Checkpoints:** components (UNet/DiT, Text Encoder, VAE), architecture, precision, and merge recipe provenance. "
                    "**LoRAs:** trigger word, which Anima generation it targets, rank, coverage, and whether it changes the LLM adapter. "
                    "**Text encoders / VAEs:** which one it actually is, so a checkpoint isn't paired with the wrong encoder."
                )
                with gr.Row():
                    inspector_checkpoint = gr.Dropdown(
                        label="Model",
                        choices=_inspect_choices(), value=None,
                        info="Checkpoints, LoRAs, text encoders and VAEs. Type to filter — e.g. 'lora'.",
                    )

                    def refresh_inspector_choices():
                        sd_models.list_models()
                        # The inspector lists LoRAs as well, so re-scanning
                        # only checkpoints and modules left a freshly
                        # downloaded one missing from a dropdown the button
                        # had just claimed to refresh.
                        try:
                            lora_bake.reload_loras()
                        except Exception:
                            pass
                        try:
                            from modules_forge import main_entry

                            main_entry.refresh_models()
                        except Exception:
                            pass

                    create_refresh_button(
                        [inspector_checkpoint],
                        refresh_inspector_choices,
                        lambda: {"choices": _inspect_choices()},
                        "merge_studio_refresh_inspector",
                    )
                inspector_btn = gr.Button("Inspect", variant="primary")
                inspector_html = gr.HTML(
                    "<div style='padding: 20px; color: #9ca3af;'>Select a model above to inspect it.</div>"
                )

                inspector_btn.click(
                    fn=run_inspection_handler,
                    inputs=[inspector_checkpoint],
                    outputs=[inspector_html],
                )
                inspector_checkpoint.change(
                    fn=run_inspection_handler,
                    inputs=[inspector_checkpoint],
                    outputs=[inspector_html],
                )

        for comp in (
            doctor_checkpoint,
            doctor_mode,
            doctor_new_name,
            merge_primary,
            merge_secondary,
            merge_tertiary,
            merge_interp,
            merge_multiplier,
            anima_extend_ratio,
            merge_save_mode,
            merge_device,
            merge_output_name,
            merge_discard,
            merge_format,
            merge_clip_format,
            merge_vae_format,
            merge_bake_vae,
            merge_precision,
            merge_text_stage,
            merge_rank,
            merge_test_first,
            trial_choice,
            inspector_checkpoint,
            merge_save_metadata,
            merge_config_source,
            merge_add_recipe,
            merge_metadata_preview,
            *[c for pair in merge_lora_rows for c in pair],
        ):
            comp.do_not_save_to_config = True

    return [(merge_studio_interface, "Merge Studio", "merge_studio")]


script_callbacks.on_ui_tabs(create_merge_studio_tab)


def _mount_api(_demo, app):
    """The HTTP API, under /merge-studio/v1 -- only when Forge runs with --api.
    It is handed this module so it uses the tab's own tables and resolvers.
    Forge loads scripts without putting them in sys.modules, so the module is
    passed as its namespace."""
    try:
        import types

        from merge_studio import forge_api

        forge_api.register(app, types.SimpleNamespace(**globals()))
    except Exception:
        print(f"[Merge Studio] API not mounted:\n{traceback.format_exc()}")


script_callbacks.on_app_started(_mount_api)
