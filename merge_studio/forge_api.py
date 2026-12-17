"""HTTP API for Merge Studio, mounted on Forge's own FastAPI app.

Every long action (merge, bake, quantize, LoRA extraction, LoRA merge, repair)
is a *job*: the POST checks the request against what is installed, answers at
once with a job id, and the work runs in the background. A merge takes minutes,
and an HTTP request held open that long is one a client or proxy will drop --
leaving a merge running that nobody is watching.

Jobs run one at a time, in the order they were sent, and each one holds Forge's
`queue_lock` -- the lock image generation holds -- so a merge never competes
with a generation for the GPU. While a job runs it reports through
`shared.state`, so Forge's own `/sdapi/v1/progress` sees it too.

Requests take the same keys the engine takes (`weighted_sum`, `bf16`,
`unet_only`), and also the labels the page shows, so a saved recipe -- which
records labels -- can be sent as it is.

Routes are only mounted when Forge runs with `--api`, and they honour
`--api-auth` the same way `/sdapi` does: they write files to the model
folders, which is not something to offer on a server that did not ask for an
API.

The parts below `register` need Forge; everything above it does not, so the
queue and the request checks can be tested on their own.
"""

import dataclasses
import itertools
import os
import queue
import threading
import time
import traceback
from typing import Any, Callable

API_PREFIX = "/merge-studio/v1"

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
FINISHED = (STATUS_DONE, STATUS_FAILED, STATUS_CANCELLED)

#: Finished jobs kept for `GET /jobs`. Older ones are forgotten; their files stay.
KEEP_FINISHED = 50


class ApiError(Exception):
    """A request that cannot run, with the HTTP status to answer it with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class JobCancelled(Exception):
    """Raised by a job that stopped because cancellation was asked for."""


# --- Request checks ----------------------------------------------------------


def pick_choice(value, choices, field: str, default=None):
    """The key for `value`, given as a key or as the label the page shows.

    `choices` holds (label, key) pairs. Matching is exact first, then
    case-insensitive, so `"Weighted Sum"` and `"weighted_sum"` both work.
    """
    if value is None or value == "":
        if default is not None:
            return default
        raise ApiError(400, f"'{field}' is required.")
    text = str(value)
    keys = [key for _, key in choices]
    if text in keys:
        return text
    for label, key in choices:
        if text == label:
            return key
    lowered = text.lower()
    for label, key in choices:
        if lowered in (str(key).lower(), str(label).lower()):
            return key
    raise ApiError(400, f"'{field}' must be one of: {', '.join(map(str, keys))} (got '{text}').")


def reject_unknown(body: dict, allowed, action: str) -> None:
    """A misspelt field would otherwise be ignored and its default used."""
    unknown = sorted(set(body) - set(allowed))
    if unknown:
        raise ApiError(400, f"Unknown field(s) for {action}: {', '.join(unknown)}. Allowed: {', '.join(sorted(allowed))}.")


def safetensors_name(name, field: str = "output_name") -> str:
    """A bare filename ending in .safetensors. Folders in it are refused, not
    stripped: writing somewhere other than where the caller thinks is worse
    than an error."""
    text = str(name or "").strip()
    if not text:
        raise ApiError(400, f"'{field}' is required.")
    if os.path.basename(text.replace("\\", "/")) != text or text in (".", ".."):
        raise ApiError(400, f"'{field}' must be a file name, not a path (got '{text}').")
    if not text.lower().endswith(".safetensors"):
        text += ".safetensors"
    return text


def as_float(value, field: str, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"'{field}' must be a number (got '{value}').")


def as_int(value, field: str, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"'{field}' must be a whole number (got '{value}').")


def as_bool(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def lora_list(value, field: str = "loras") -> list[tuple[str, float]]:
    """[(name, strength)] from a list of {"name", "strength"} or [name, strength]."""
    out = []
    for i, item in enumerate(value or ()):
        if isinstance(item, dict):
            name, strength = item.get("name"), item.get("strength", item.get("weight", 1.0))
        elif isinstance(item, (list, tuple)) and item:
            name, strength = item[0], (item[1] if len(item) > 1 else 1.0)
        else:
            name, strength = item, 1.0
        if not name:
            raise ApiError(400, f"'{field}[{i}]' has no name.")
        out.append((str(name), as_float(strength, f"{field}[{i}].strength", 1.0)))
    return out


def jsonable(obj, depth: int = 0):
    """Engine results hold dataclasses, sets and tuples; JSON holds none of them."""
    if depth > 12:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): jsonable(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [jsonable(v, depth + 1) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: jsonable(getattr(obj, f.name), depth + 1) for f in dataclasses.fields(obj)}
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return str(obj)


# --- Jobs --------------------------------------------------------------------


@dataclasses.dataclass
class Job:
    id: str
    kind: str
    params: dict
    cancellable: bool
    status: str = STATUS_QUEUED
    created_at: float = dataclasses.field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    result: Any = None
    error: str | None = None
    warnings: list = dataclasses.field(default_factory=list)
    cancel_requested: bool = False
    run: Callable | None = dataclasses.field(default=None, repr=False)


class JobQueue:
    """Runs jobs one at a time, in order, on one worker thread.

    Forge-free on purpose: the lock, the hooks around each job, the
    interrupt and the progress probe are handed in.

    `lock` is held for the whole job. `on_start(job)` / `on_end(job)` run
    inside it. `interrupt()` asks the running job to stop. `probe()` returns
    (fraction or None, message) for the running job.
    """

    def __init__(self, lock=None, on_start=None, on_end=None, interrupt=None, probe=None):
        self._lock = lock or threading.Lock()
        self._on_start = on_start or (lambda job: None)
        self._on_end = on_end or (lambda job: None)
        self._interrupt = interrupt or (lambda: None)
        self._probe = probe or (lambda: (None, ""))
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._pending: queue.Queue = queue.Queue()
        self._guard = threading.Lock()
        self._ids = itertools.count(1)
        self._current: Job | None = None
        self._worker = threading.Thread(target=self._loop, name="merge-studio-api", daemon=True)
        self._worker.start()

    def submit(self, kind: str, params: dict, run: Callable, cancellable: bool) -> Job:
        with self._guard:
            job = Job(id=f"ms-{next(self._ids)}", kind=kind, params=params, cancellable=cancellable, run=run)
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._forget_old()
        self._pending.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def all(self) -> list[Job]:
        return [self._jobs[i] for i in self._order if i in self._jobs]

    def cancel(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise ApiError(404, f"No job '{job_id}'.")
        with self._guard:
            if job.status in FINISHED:
                raise ApiError(409, f"Job '{job_id}' already {job.status}.")
            if job.status == STATUS_QUEUED:
                job.cancel_requested = True
                return job
            if not job.cancellable:
                raise ApiError(409, f"A running {job.kind} cannot be stopped; it finishes on its own.")
            job.cancel_requested = True
        self._interrupt()
        return job

    def describe(self, job: Job) -> dict:
        progress, message = None, ""
        if job.status == STATUS_RUNNING and job is self._current:
            try:
                progress, message = self._probe()
            except Exception:
                progress, message = None, ""
        elif job.status == STATUS_DONE:
            progress = 1.0
        return {
            "id": job.id,
            "kind": job.kind,
            "status": job.status,
            "progress": progress,
            "message": message,
            "cancellable": job.cancellable and job.status not in FINISHED,
            "cancel_requested": job.cancel_requested,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "params": job.params,
            "result": job.result,
            "error": job.error,
            "warnings": job.warnings,
        }

    def _forget_old(self):
        finished = [i for i in self._order if self._jobs[i].status in FINISHED]
        for job_id in finished[: max(0, len(finished) - KEEP_FINISHED)]:
            self._order.remove(job_id)
            self._jobs.pop(job_id, None)

    def _loop(self):
        while True:
            job = self._jobs.get(self._pending.get())
            if job is None:
                continue
            if job.cancel_requested:
                job.status, job.finished_at = STATUS_CANCELLED, time.time()
                continue
            with self._lock:
                with self._guard:
                    if job.cancel_requested:
                        job.status, job.finished_at = STATUS_CANCELLED, time.time()
                        continue
                    job.status, job.started_at = STATUS_RUNNING, time.time()
                    self._current = job
                try:
                    self._on_start(job)
                    job.result = jsonable(job.run(job))
                    job.status = STATUS_DONE
                except JobCancelled:
                    job.status = STATUS_CANCELLED
                except ApiError as e:
                    job.status, job.error = STATUS_FAILED, e.message
                except Exception as e:
                    job.status, job.error = STATUS_FAILED, f"{type(e).__name__}: {e}"
                    traceback.print_exc()
                finally:
                    try:
                        self._on_end(job)
                    except Exception:
                        traceback.print_exc()
                    job.finished_at = time.time()
                    self._current = None


# --- Forge wiring ------------------------------------------------------------

_registered = False


def register(app, ui) -> None:
    """Mount the routes on Forge's app. `ui` is the merge_studio_ui script
    module: the label tables and name resolvers live there, and are used as
    they are rather than copied."""
    global _registered
    from modules import shared

    if _registered or app is None or not getattr(shared.cmd_opts, "api", False):
        return
    _registered = True
    _Routes(app, ui).mount()


class _Routes:
    def __init__(self, app, ui):
        from modules import call_queue, sd_models, shared

        self.app = app
        self.ui = ui
        self.shared = shared
        self.sd_models = sd_models
        self.jobs = JobQueue(
            lock=call_queue.queue_lock,
            on_start=self._job_started,
            on_end=self._job_ended,
            interrupt=lambda: shared.state.interrupt(),
            probe=self._probe,
        )

    # -- plumbing --

    def mount(self):
        from fastapi import APIRouter, Body, Depends, HTTPException, Query
        from fastapi.security import HTTPBasic, HTTPBasicCredentials

        dependencies = []
        credentials = {}
        api_auth = getattr(self.shared.cmd_opts, "api_auth", None)
        if api_auth:
            for pair in api_auth.split(","):
                user, _, password = pair.partition(":")
                credentials[user] = password
            basic = HTTPBasic()

            def auth(creds: HTTPBasicCredentials = Depends(basic)):
                from secrets import compare_digest

                expected = credentials.get(creds.username)
                if expected is None or not compare_digest(creds.password, expected):
                    raise HTTPException(status_code=401, detail="Incorrect username or password", headers={"WWW-Authenticate": "Basic"})
                return True

            dependencies = [Depends(auth)]

        router = APIRouter(prefix=API_PREFIX, tags=["Merge Studio"], dependencies=dependencies)

        def guarded(fn):
            def call(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                except ApiError as e:
                    raise HTTPException(status_code=e.status, detail=e.message)
            call.__name__ = fn.__name__
            return call

        r = self

        @router.get("/info")
        def info():
            return guarded(r.info)()

        @router.get("/models")
        def models(refresh: bool = Query(False)):
            return guarded(r.models)(refresh)

        @router.get("/inspect")
        def inspect(name: str = Query(...), kind: str = Query("auto")):
            return guarded(r.inspect)(name, kind)

        @router.get("/components")
        def components(primary: str = Query(...)):
            return guarded(r.components)(primary)

        @router.get("/recipes")
        def recipes():
            return {"recipes": r.ui.list_recipes()}

        @router.get("/recipes/{name}")
        def recipe(name: str):
            return guarded(r.read_recipe)(name)

        @router.get("/diagnose")
        def diagnose(name: str = Query(...)):
            return guarded(r.diagnose)(name)

        @router.post("/merge")
        def merge(body: dict = Body(...)):
            return guarded(r.submit_merge)(body)

        @router.get("/test-merges")
        def test_merges():
            return {"test_merges": r.test_merges()}

        @router.post("/test-merges/keep")
        def keep_test_merge(body: dict = Body(...)):
            return guarded(r.settle_test_merge)(body, True)

        @router.post("/test-merges/discard")
        def discard_test_merge(body: dict = Body(...)):
            return guarded(r.settle_test_merge)(body, False)

        @router.post("/bake")
        def bake(body: dict = Body(...)):
            return guarded(r.submit_bake)(body)

        @router.post("/quantize")
        def quantize(body: dict = Body(...)):
            return guarded(r.submit_quantize)(body)

        @router.post("/extract-lora")
        def extract_lora(body: dict = Body(...)):
            return guarded(r.submit_extract)(body)

        @router.post("/lora-merge")
        def lora_merge(body: dict = Body(...)):
            return guarded(r.submit_lora_merge)(body)

        @router.post("/repair")
        def repair(body: dict = Body(...)):
            return guarded(r.submit_repair)(body)

        @router.get("/jobs")
        def jobs():
            return {"jobs": [r.jobs.describe(j) for j in reversed(r.jobs.all())]}

        @router.get("/jobs/{job_id}")
        def job(job_id: str):
            found = r.jobs.get(job_id)
            if found is None:
                raise HTTPException(status_code=404, detail=f"No job '{job_id}'.")
            return r.jobs.describe(found)

        @router.post("/jobs/{job_id}/cancel")
        def cancel(job_id: str):
            return r.jobs.describe(guarded(r.jobs.cancel)(job_id))

        self.app.include_router(router)
        print(f"[Merge Studio] API ready at {API_PREFIX}")

    def _job_started(self, job: Job):
        state = self.shared.state
        state.begin(job=f"merge_studio_{job.kind}")
        state.job_count = 1

    def _job_ended(self, job: Job):
        # What Forge's own wrapper resets after a UI job, so a cancel aimed at
        # this job does not linger and stop the next generation.
        state = self.shared.state
        state.end()
        state.interrupted = False
        state.skipped = False
        state.stopping_generation = False
        state.job_count = 0
        state.job = ""

    def _probe(self):
        state = self.shared.state
        steps = getattr(state, "sampling_steps", 0) or 0
        step = getattr(state, "sampling_step", 0) or 0
        fraction = min(1.0, max(0.0, step / steps)) if steps > 0 else None
        return fraction, str(getattr(state, "textinfo", "") or "")

    def _accepted(self, job: Job, warnings=()):
        job.warnings.extend(w for w in warnings if w)
        return {"job": self.jobs.describe(job)}

    # -- tables --

    def _choices(self):
        ui = self.ui
        from merge_studio import merge_modes

        return {
            "mode": [(m.label, m.key) for m in merge_modes.MERGE_MODES],
            "format": list(ui.OUTPUT_FORMAT_CHOICES),
            "save_mode": [c for c in ui.SAVE_MODE_CHOICES if c[1] != "full" or not ui.host.is_reforge()],
            "device": list(ui.DEVICE_CHOICES),
            "anima_extend_rule": list(ui.ANIMA_EXTEND_RULE_CHOICES),
            "merge_precision": list(ui.MERGE_PRECISION_CHOICES),
            "lora_dtype": list(ui.EXTRACT_DTYPE_CHOICES),
            "lora_device": [("Auto", "auto"), ("GPU", "cuda"), ("CPU", "cpu")],
        }

    def info(self):
        from merge_studio import merge_modes

        choices = self._choices()
        return {
            "api": API_PREFIX,
            "version": _extension_version(),
            "modes": [
                {
                    "key": m.key,
                    "label": m.label,
                    "needs_b": m.needs_b,
                    "needs_c": m.needs_c,
                    "needs_beta": m.needs_beta,
                    "beta_label": m.beta_label,
                    "needs_seed": m.needs_seed,
                    "needs_rank": m.needs_rank,
                    "optional_c": m.optional_c,
                    # Takes share_a, share_b and extra_models, not multiplier.
                    "multi": m.multi,
                }
                for m in merge_modes.MERGE_MODES
            ],
            "choices": {name: [{"key": k, "label": lbl} for lbl, k in pairs] for name, pairs in choices.items() if name != "mode"},
            "actions": {name: sorted(fields) for name, fields in _FIELDS.items()},
        }

    # -- lookups --

    def _checkpoint(self, name, field):
        if not name:
            raise ApiError(400, f"'{field}' is required.")
        try:
            return self.ui._checkpoint_path(name)
        except Exception:
            raise ApiError(404, f"Checkpoint not found for '{field}': {name}")

    def _loras(self):
        from merge_studio import lora_bake

        return lora_bake.available_loras()

    def _lora(self, name, library, field):
        if name not in library:
            aliases = {}
            try:
                from merge_studio import lora_bake

                aliases = lora_bake.available_lora_aliases()
            except Exception:
                pass
            if aliases.get(name) in library:
                name = aliases[name]
            else:
                raise ApiError(404, f"LoRA not found for '{field}': {name}")
        return name, library[name]

    def _free(self, path, overwrite):
        if os.path.exists(path) and not overwrite:
            raise ApiError(409, f"{os.path.basename(path)} already exists. Pick another name or send \"overwrite\": true.")
        return path

    def models(self, refresh=False):
        from merge_studio import lora_bake
        from merge_studio.checkpoint_inspector import available_vaes

        if refresh:
            self.sd_models.list_models()
            try:
                lora_bake.reload_loras()
            except Exception:
                pass
        try:
            vaes = sorted(available_vaes().keys())
        except Exception:
            vaes = []
        return {
            "checkpoints": sorted(self.sd_models.checkpoint_tiles()),
            "loras": sorted(self._loras().keys()),
            "vaes": vaes,
            "modules": self.ui._module_choices(),
        }

    def inspect(self, name, kind="auto"):
        from merge_studio import aux_inspector
        from merge_studio.checkpoint_inspector import inspect_checkpoint

        kind = (kind or "auto").lower()
        path = None
        if kind in ("auto", "checkpoint"):
            try:
                path = self.ui._checkpoint_path(name)
            except Exception:
                path = None
        if path is None and kind in ("auto", "lora"):
            path = self._loras().get(name)
        if path is None and kind in ("auto", "module"):
            try:
                path = self.ui._inspect_path(f"[module] {name}")
            except Exception:
                path = None
        if path is None:
            raise ApiError(404, f"Nothing named '{name}' among the {'models' if kind == 'auto' else kind + 's'}.")

        file_kind = aux_inspector.detect_file_kind(path)
        if file_kind == "lora":
            data = aux_inspector.inspect_lora(path)
        elif file_kind == "module":
            data = aux_inspector.inspect_module(path)
        else:
            data = inspect_checkpoint(path)
        return {"name": name, "path": path, "kind": file_kind, "info": jsonable(data)}

    def components(self, primary):
        self._checkpoint(primary, "primary")
        label = _label_for(self.ui.SAVE_MODE_CHOICES, "full")
        rows = self.ui._component_row_states(primary, label)
        return {
            "primary": primary,
            "slots": [
                {
                    "slot": row.slot_id,
                    "label": row.label,
                    "kind": row.kind,
                    "modules": list(row.choices),
                    "keep_allowed": bool(row.keep_embedded),
                    "formats": [k for _, k in row.format_choices],
                    "note": row.status or row.warning,
                }
                for row in rows
            ],
        }

    def read_recipe(self, name):
        import json

        path = self.ui._recipe_path(name)
        if not os.path.exists(path):
            raise ApiError(404, f"No recipe '{name}'.")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def diagnose(self, name):
        from merge_studio import quant_repair

        broken = quant_repair.diagnose(self._checkpoint(name, "name"))
        return {
            "name": name,
            "broken_layers": len(broken),
            "formats": sorted({b.inferred_format for b in broken if b.inferred_format}),
            "unresolved": sum(1 for b in broken if b.inferred_format is None),
            "examples": [b.key for b in broken[:5]],
        }

    # -- merge --

    def _recipe_as_request(self, name):
        """A saved recipe in this API's field names. Values stay as the labels
        the recipe recorded; `pick_choice` reads labels too."""
        recipe = self.read_recipe(name)
        settings = dict(recipe.get("settings") or {})
        out = {}
        for field, api_field in _RECIPE_TO_API.items():
            if field in settings and settings[field] not in (None, ""):
                out[api_field] = settings[field]
        out.update(self._recipe_shares(settings))
        loras = [
            {"name": e.get("name"), "strength": e.get("strength", 1.0)}
            for e in recipe.get("loras") or ()
            if e.get("name")
        ]
        if loras:
            out["loras"] = loras
        return out

    def _recipe_shares(self, settings):
        """A Multi Sum recipe's shares and extra slots. Any other mode has
        them too, unused, and passing those on would be refused."""
        from merge_studio import merge_modes, multi_sum

        mode = pick_choice(settings.get("interp"), self._choices()["mode"], "mode", merge_modes.INTERP_WEIGHTED_SUM)
        if not merge_modes.merge_mode(mode).multi:
            return {}
        extras = []
        for i in range(multi_sum.MAX_EXTRA_MODELS):
            role = multi_sum.extra_role(i)
            name = settings.get(f"model_{role}")
            if name:
                share = settings.get(f"share_{role}")
                extras.append({"checkpoint": name, "share": 1.0 if share is None else share})
        shares = {f: settings[f] for f in ("share_a", "share_b") if settings.get(f) is not None}
        return {**shares, "extra_models": extras}

    def _multi_sum_kwargs(self, mode, params):
        """The shares of a Multi Sum, checked before the job is queued."""
        from merge_studio import merge_modes, multi_sum

        given = [f for f in ("share_a", "share_b", "extra_models") if f in params]
        if not mode.multi:
            if given:
                raise ApiError(400, f"{', '.join(given)}: only for mode '{merge_modes.INTERP_MULTI_SUM}'.")
            return {}
        requested = params.get("extra_models") or []
        if not isinstance(requested, (list, tuple)):
            raise ApiError(400, "'extra_models' must be a list of {checkpoint, share}.")
        if len(requested) > multi_sum.MAX_EXTRA_MODELS:
            raise ApiError(400, f"At most {multi_sum.MAX_EXTRA_MODELS} extra models.")
        extras = []
        for i, item in enumerate(requested):
            if not isinstance(item, dict) or set(item) - {"checkpoint", "share"}:
                raise ApiError(400, f"'extra_models[{i}]' takes a 'checkpoint' and a 'share'.")
            self._checkpoint(item.get("checkpoint"), f"extra_models[{i}].checkpoint")
            extras.append((item["checkpoint"], as_float(item.get("share"), f"extra_models[{i}].share", 1.0)))
        kwargs = {
            "share_a": as_float(params.get("share_a"), "share_a", 1.0),
            "share_b": as_float(params.get("share_b"), "share_b", 1.0),
            "extra_models": extras,
        }
        try:
            multi_sum.plan_shares(
                params.get("primary"), kwargs["share_a"], params.get("secondary"), kwargs["share_b"], extras
            )
        except merge_modes.MergeError as e:
            raise ApiError(400, str(e))
        return kwargs

    def submit_merge(self, body):
        from merge_studio import anima_remap, checkpoint_merge, merge_modes, trial_merges

        reject_unknown(body, _FIELDS["merge"], "merge")
        params = dict(body)
        if params.get("recipe"):
            base = self._recipe_as_request(params["recipe"])
            base.update({k: v for k, v in params.items() if k != "recipe"})
            base["recipe"] = params["recipe"]
            params = base

        ui = self.ui
        choices = self._choices()
        mode_key = pick_choice(params.get("mode"), choices["mode"], "mode", merge_modes.INTERP_WEIGHTED_SUM)
        mode = merge_modes.merge_mode(mode_key)

        primary = params.get("primary")
        self._checkpoint(primary, "primary")
        secondary = params.get("secondary") or None
        tertiary = params.get("tertiary") or None
        if mode.needs_b:
            self._checkpoint(secondary, "secondary")
        if mode.needs_c and (tertiary or not mode.optional_c):
            self._checkpoint(tertiary, "tertiary")

        save_mode = pick_choice(params.get("save_mode"), choices["save_mode"], "save_mode", "unet_only")
        output_name = safetensors_name(params.get("output_name"))
        test_first = as_bool(params.get("test"), False)
        # A test merge never takes the place of an existing file, so there is
        # nothing for `overwrite` to allow.
        final_path = self._free(
            os.path.join(self.sd_models.model_path, output_name),
            as_bool(params.get("overwrite"), False) and not test_first,
        )

        library = self._loras() if params.get("loras") else {}
        loras, picked = [], []
        for i, (name, strength) in enumerate(lora_list(params.get("loras"))):
            name, path = self._lora(name, library, f"loras[{i}]")
            loras.append((path, strength))
            picked.append((name, path))
        if len(loras) > ui.MAX_LORAS:
            raise ApiError(400, f"At most {ui.MAX_LORAS} LoRAs per merge.")

        bake_vae = params.get("bake_vae") or "original"
        if bake_vae in ("original", ui.ORIGINAL_VAE_LABEL):
            bake_vae = "original"
        elif bake_vae in ("none", ui.NO_VAE_LABEL):
            bake_vae = "none"
        else:
            from merge_studio.checkpoint_inspector import available_vaes

            if bake_vae not in available_vaes():
                raise ApiError(404, f"VAE not found for 'bake_vae': {bake_vae}")

        components = self._component_selections(primary, save_mode, params.get("components"))

        config_source = params.get("config_source") or ["A", "B", "C"]
        if isinstance(config_source, str):
            config_source = [c.strip() for c in config_source.split(",") if c.strip()]

        warnings = [ui._lora_architecture_warning(primary, picked)] if picked else []

        kwargs = dict(
            output_format=pick_choice(params.get("format"), choices["format"], "format", "same"),
            clip_output_format=pick_choice(params.get("clip_format"), choices["format"], "clip_format", "same"),
            vae_output_format=pick_choice(params.get("vae_format"), choices["format"], "vae_format", "same"),
            discard_regex=str(params.get("discard") or ""),
            save_metadata=as_bool(params.get("save_metadata"), True),
            config_source=tuple(config_source),
            add_merge_recipe=as_bool(params.get("add_merge_recipe"), True),
            save_mode=save_mode,
            loras=loras or None,
            device_choice=pick_choice(params.get("device"), choices["device"], "device", "auto"),
            bake_vae=bake_vae,
            anima_extend_ratio=as_float(params.get("anima_extend_ratio"), "anima_extend_ratio"),
            anima_extend_rule=pick_choice(params.get("anima_extend_rule"), choices["anima_extend_rule"], "anima_extend_rule", anima_remap.EXTEND_RULE_BLEND),
            component_selections=components,
            beta=as_float(params.get("beta"), "beta", 0.5),
            block_weights=str(params.get("block_weights") or ""),
            seed=as_int(params.get("seed"), "seed"),
            rank=as_int(params.get("rank"), "rank", merge_modes.LOW_RANK_DEFAULT),
            merge_precision=pick_choice(params.get("merge_precision"), choices["merge_precision"], "merge_precision", "native"),
            quantize_text_stage=as_bool(params.get("quantize_text_stage"), False),
            **self._multi_sum_kwargs(mode, params),
        )
        multiplier = as_float(params.get("multiplier"), "multiplier", 0.5)

        def run(job):
            output_path = trial_merges.trial_path(final_path) if test_first else final_path
            result = checkpoint_merge.merge_checkpoints(
                primary, secondary if mode.needs_b else None, tertiary if mode.needs_c else None,
                mode_key, multiplier, output_path,
                progress_cb=self._progress(job, "merge"),
                **kwargs,
            )
            if test_first:
                trial_merges.trials.add(output_path, final_path)
            self.sd_models.list_models()
            return {**_merge_summary(result), "test": test_first}

        echo = {k: v for k, v in params.items() if k != "overwrite"}
        echo.update(mode=mode_key, output_name=output_name)
        job = self.jobs.submit("merge", echo, run, cancellable=True)
        return self._accepted(job, warnings)

    def test_merges(self):
        from merge_studio import trial_merges

        return [{"name": t["name"], "final_name": t["final_name"], "size_bytes": t["size"]} for t in trial_merges.trials.pending()]

    def settle_test_merge(self, body, keep):
        """Keep renames the file and discard deletes it, at once: neither is a
        job. Only files a test merge wrote can be named here."""
        from merge_studio import trial_merges

        reject_unknown(body, {"name"}, "test-merges")
        name = str(body.get("name") or "")
        if not name:
            raise ApiError(400, "'name' is required. See GET /test-merges.")
        if name not in {t["name"] for t in trial_merges.trials.pending()}:
            raise ApiError(404, f"No test merge called '{name}' is waiting.")
        try:
            path = self.ui.settle_trial(name, keep)
        except trial_merges.TrialError as e:
            raise ApiError(409, str(e))
        return {"kept": path} if keep else {"discarded": path}

    def _component_selections(self, primary, save_mode, requested):
        from merge_studio import component_ui

        if save_mode != "full":
            if requested:
                raise ApiError(400, "'components' only applies with save_mode 'full'.")
            return []
        needed = self.components(primary)["slots"]
        by_slot = {}
        for i, item in enumerate(requested or ()):
            if not isinstance(item, dict) or not item.get("slot"):
                raise ApiError(400, f"'components[{i}]' needs a 'slot' and a 'module'.")
            by_slot[item["slot"]] = item
        unknown = sorted(set(by_slot) - {s["slot"] for s in needed})
        if unknown:
            raise ApiError(400, f"No such component slot(s) for this checkpoint: {', '.join(unknown)}.")
        missing = [s["slot"] for s in needed if not (by_slot.get(s["slot"]) or {}).get("module")]
        if missing:
            raise ApiError(400, component_ui.missing_slot_message(missing, all_slots=[s["slot"] for s in needed]) + " See GET /components.")

        rows = []
        formats = self._choices()["format"]
        for slot in needed:
            item = by_slot[slot["slot"]]
            module = item["module"]
            if module == "keep":
                if not slot["keep_allowed"]:
                    raise ApiError(400, f"'{slot['slot']}' has nothing in the checkpoint to keep.")
                value = component_ui.KEEP_EMBEDDED
            else:
                try:
                    value = self.ui._inspect_path(f"[module] {module}")
                except Exception:
                    raise ApiError(404, f"Module not found for '{slot['slot']}': {module}")
            rows.append({
                "slot_id": slot["slot"],
                "value": value,
                "format": pick_choice(item.get("format"), formats, f"components.{slot['slot']}.format", "same"),
            })
        return component_ui.parse_component_rows(rows)

    def _progress(self, job, tag):
        """The page's own progress callback, which also raises at the next
        layer once cancellation is asked for."""
        from merge_studio.cancellation import Cancelled

        report = self.ui._make_progress_cb(tag)

        def progress(msg):
            try:
                report(msg)
            except Cancelled:
                raise JobCancelled()

        return progress

    # -- bake / quantize / repair --

    def submit_bake(self, body):
        from merge_studio import lora_bake

        reject_unknown(body, _FIELDS["bake"], "bake")
        choices = self._choices()
        checkpoint = body.get("checkpoint")
        checkpoint_path = self._checkpoint(checkpoint, "checkpoint")
        library = self._loras()
        loras, picked = [], []
        for i, (name, strength) in enumerate(lora_list(body.get("loras"))):
            name, path = self._lora(name, library, f"loras[{i}]")
            loras.append((path, strength))
            picked.append((name, path))
        if not loras:
            raise ApiError(400, "'loras' needs at least one LoRA.")
        output_name = safetensors_name(body.get("output_name"))
        output_path = self._free(os.path.join(self.sd_models.model_path, output_name), as_bool(body.get("overwrite"), False))

        bake_vae = body.get("bake_vae") or "original"
        if bake_vae not in ("original", "none"):
            from merge_studio.checkpoint_inspector import available_vaes

            if bake_vae not in available_vaes():
                raise ApiError(404, f"VAE not found for 'bake_vae': {bake_vae}")

        kwargs = dict(
            output_format=pick_choice(body.get("format"), choices["format"], "format", "same"),
            clip_output_format=pick_choice(body.get("clip_format"), choices["format"], "clip_format", "same"),
            vae_output_format=pick_choice(body.get("vae_format"), choices["format"], "vae_format", "same"),
            save_mode=pick_choice(body.get("save_mode"), choices["save_mode"], "save_mode", "unet_only"),
            device_choice=pick_choice(body.get("device"), choices["device"], "device", "auto"),
            bake_vae=bake_vae,
            merge_precision=pick_choice(body.get("merge_precision"), choices["merge_precision"], "merge_precision", "native"),
        )

        def run(job):
            try:
                result = lora_bake.bake_lora_into_checkpoint(
                    checkpoint_path, loras, output_path, progress_cb=self._progress(job, "bake"), **kwargs
                )
            except lora_bake.BakeError as e:
                raise ApiError(400, str(e))
            self.sd_models.list_models()
            return {
                "output": result["output"],
                "size_bytes": _size(result["output"]),
                "output_format": result.get("output_format"),
                "save_mode": kwargs["save_mode"],
                "loras": result.get("loras"),
                "baked_vae": result.get("baked_vae"),
            }

        echo = {k: v for k, v in body.items() if k != "overwrite"}
        echo["output_name"] = output_name
        job = self.jobs.submit("bake", echo, run, cancellable=True)
        return self._accepted(job, [self.ui._lora_architecture_warning(checkpoint, picked)])

    def submit_quantize(self, body):
        from merge_studio import checkpoint_quantize

        reject_unknown(body, _FIELDS["quantize"], "quantize")
        choices = self._choices()
        checkpoint_path = self._checkpoint(body.get("checkpoint"), "checkpoint")
        output_format = pick_choice(body.get("format"), choices["format"], "format")
        if output_format == "same":
            raise ApiError(400, "'format' must be a format other than 'same'.")
        save_mode = pick_choice(body.get("save_mode"), choices["save_mode"], "save_mode", "unet_only")
        device = pick_choice(body.get("device"), choices["device"], "device", "auto")
        output_name = safetensors_name(body.get("output_name"))
        output_path = self._free(os.path.join(self.sd_models.model_path, output_name), as_bool(body.get("overwrite"), False))

        def run(job):
            try:
                result = checkpoint_quantize.quantize_checkpoint(
                    checkpoint_path, output_path, output_format, save_mode=save_mode, device_choice=device,
                    progress_cb=self._progress(job, "quantize"),
                )
            except checkpoint_quantize.QuantizeError as e:
                raise ApiError(400, str(e))
            self.sd_models.list_models()
            return {
                "output": result["output"],
                "size_bytes": _size(result["output"]),
                "output_format": result.get("output_format"),
                "converted_layers": result.get("converted_layers"),
                "save_mode": save_mode,
            }

        echo = {k: v for k, v in body.items() if k != "overwrite"}
        echo.update(format=output_format, output_name=output_name)
        return self._accepted(self.jobs.submit("quantize", echo, run, cancellable=True))

    def submit_repair(self, body):
        from merge_studio import quant_repair
        from merge_studio.console_progress import ConsoleProgress

        reject_unknown(body, _FIELDS["repair"], "repair")
        path = self._checkpoint(body.get("checkpoint"), "checkpoint")
        in_place = as_bool(body.get("in_place"), False)
        if in_place:
            if body.get("output_name"):
                raise ApiError(400, "Send either 'in_place': true or an 'output_name', not both.")
            dst = None
        else:
            name = safetensors_name(body.get("output_name"))
            dst = self._free(os.path.join(os.path.dirname(path), name), as_bool(body.get("overwrite"), False))

        def run(job):
            console = ConsoleProgress("tensors")
            state = self.shared.state

            def progress_cb(done, total):
                if total:
                    state.sampling_steps = 100
                    state.sampling_step = int(100 * done / total)
                    state.textinfo = f"Repairing {os.path.basename(path)}: {100 * done / total:.0f}%"
                    console.update(f"Repairing {os.path.basename(path)}", done, total)

            try:
                result = quant_repair.repair_in_place(path, progress_cb=progress_cb) if in_place else quant_repair.repair(path, dst, progress_cb=progress_cb)
            finally:
                console.close()
            if result["output"] is None:
                return {"output": None, "fixed": 0, "formats": [], "note": "Nothing to repair."}
            self.sd_models.list_models()
            return {"output": result["output"], "size_bytes": _size(result["output"]), "fixed": result["fixed"], "formats": result["formats"]}

        echo = {k: v for k, v in body.items() if k != "overwrite"}
        return self._accepted(self.jobs.submit("repair", echo, run, cancellable=False))

    # -- LoRA extraction and LoRA merge --

    def submit_extract(self, body):
        from merge_studio import lora_extract
        from merge_studio.console_progress import ConsoleProgress

        reject_unknown(body, _FIELDS["extract-lora"], "extract-lora")
        choices = self._choices()
        original, tuned = body.get("original"), body.get("tuned")
        self._checkpoint(original, "original")
        self._checkpoint(tuned, "tuned")
        # The page's own defaults, so a request without them extracts the same LoRA.
        rank = as_int(body.get("rank"), "rank", 64)
        conv_rank = as_int(body.get("conv_rank"), "conv_rank", 16)
        dtype = pick_choice(body.get("dtype"), choices["lora_dtype"], "dtype", "BF16")
        device = pick_choice(_gpu_alias(body.get("device")), choices["lora_device"], "device", "auto")
        min_diff = as_float(body.get("min_diff"), "min_diff", lora_extract.DEFAULT_MIN_DIFF)
        allow_quantized = as_bool(body.get("allow_quantized"), False)
        clamp = lora_extract.CLAMP_QUANTILE if as_bool(body.get("limit"), False) else None

        plan = self.ui._extract_plan(original, tuned, rank, conv_rank, dtype, allow_quantized)
        summary = _extract_plan_summary(plan)
        if as_bool(body.get("dry_run"), False):
            return {"plan": summary}
        if not plan.ok:
            reasons = " ".join(plan.refusals)
            if "Allow FP8 and INT8" in reasons:
                reasons += ' Over the API, that is "allow_quantized": true.'
            raise ApiError(400, "Extraction refused: " + reasons)

        name = safetensors_name(body.get("output_name") or self.ui._suggested_extract_name(original, tuned, rank))
        output_path = self._free(os.path.join(self.ui._lora_output_dir(), name), as_bool(body.get("overwrite"), False))

        def run(job):
            console = ConsoleProgress("modules")
            state = self.shared.state

            def progress_cb(done, total, key):
                if job.cancel_requested:
                    raise JobCancelled()
                if total:
                    state.sampling_steps = 100
                    state.sampling_step = int(100 * done / total)
                    state.textinfo = f"Extracting {name}: module {done} of {total}"
                    console.update(f"Extracting {name}", done, total)

            try:
                result = lora_extract.extract_lora(
                    plan, output_path, min_diff=min_diff, clamp_quantile=clamp, device=device, progress_cb=progress_cb
                )
            finally:
                console.close()
            _refresh_loras()
            return {"output": output_path, "plan": summary, **{k: result.get(k) for k in ("tensors", "bytes", "skipped", "only_rounding")}}

        echo = {k: v for k, v in body.items() if k not in ("overwrite", "dry_run")}
        echo["output_name"] = name
        return self._accepted(self.jobs.submit("extract-lora", echo, run, cancellable=True), plan.warnings)

    def submit_lora_merge(self, body):
        from merge_studio import lora_merge
        from merge_studio.console_progress import ConsoleProgress

        reject_unknown(body, _FIELDS["lora-merge"], "lora-merge")
        choices = self._choices()
        library = self._loras()
        sources = lora_list(body.get("loras"))
        if len(sources) < 2:
            raise ApiError(400, "'loras' needs at least two LoRAs.")
        if len(sources) > self.ui.MAX_MERGE_SOURCES:
            raise ApiError(400, f"At most {self.ui.MAX_MERGE_SOURCES} LoRAs per merge.")
        names, weights = [], []
        for i, (name, weight) in enumerate(sources):
            name, _ = self._lora(name, library, f"loras[{i}]")
            names.append(name)
            weights.append(weight)
        target_rank = as_int(body.get("target_rank"), "target_rank", 0)
        dtype = pick_choice(body.get("dtype"), choices["lora_dtype"], "dtype", "BF16")
        device = pick_choice(_gpu_alias(body.get("device")), choices["lora_device"], "device", "auto")

        plan = self.ui._lora_merge_plan(names, weights, target_rank, dtype)
        summary = _lora_merge_plan_summary(plan)
        if as_bool(body.get("dry_run"), False):
            return {"plan": summary}
        if not plan.ok:
            raise ApiError(400, "LoRA merge refused: " + (" ".join(plan.refusals) or "nothing to merge."))

        name = safetensors_name(body.get("output_name") or self.ui._suggested_merge_name(names, target_rank))
        output_path = self._free(os.path.join(self.ui._lora_output_dir(), name), as_bool(body.get("overwrite"), False))

        def run(job):
            console = ConsoleProgress("modules")
            state = self.shared.state

            def progress_cb(done, total, key):
                if job.cancel_requested:
                    raise JobCancelled()
                if total:
                    state.sampling_steps = 100
                    state.sampling_step = int(100 * done / total)
                    state.textinfo = f"Merging into {name}: {100 * done / total:.0f}%"
                    console.update(f"Merging into {name}", done, total)

            try:
                result = lora_merge.merge_loras(plan, output_path, device=device, progress_cb=progress_cb)
            finally:
                console.close()
            _refresh_loras()
            return {"output": output_path, "plan": summary, **{k: result.get(k) for k in ("modules", "file_size", "compressed_modules")}}

        echo = {k: v for k, v in body.items() if k not in ("overwrite", "dry_run")}
        echo["output_name"] = name
        return self._accepted(self.jobs.submit("lora-merge", echo, run, cancellable=True), plan.warnings)


#: Fields each POST accepts. Anything else is refused, so a typo cannot fall
#: back to a default without anyone noticing.
_FIELDS = {
    "merge": {
        "recipe", "primary", "secondary", "tertiary", "mode", "multiplier", "beta", "seed", "rank",
        "block_weights", "anima_extend_ratio", "anima_extend_rule", "save_mode", "device",
        "output_name", "overwrite", "discard", "format", "clip_format", "vae_format",
        "save_metadata", "config_source", "add_merge_recipe", "bake_vae", "merge_precision",
        "quantize_text_stage", "loras", "components", "test",
        "share_a", "share_b", "extra_models",
    },
    "bake": {
        "checkpoint", "loras", "output_name", "overwrite", "format", "clip_format", "vae_format",
        "save_mode", "device", "bake_vae", "merge_precision",
    },
    "quantize": {"checkpoint", "format", "save_mode", "device", "output_name", "overwrite"},
    "repair": {"checkpoint", "in_place", "output_name", "overwrite"},
    "extract-lora": {"original", "tuned", "rank", "conv_rank", "dtype", "device", "min_diff", "allow_quantized", "limit", "output_name", "overwrite", "dry_run"},
    "lora-merge": {"loras", "target_rank", "dtype", "device", "output_name", "overwrite", "dry_run"},
}

#: Recipe setting -> merge request field.
_RECIPE_TO_API = {
    "primary": "primary", "secondary": "secondary", "tertiary": "tertiary",
    "interp": "mode", "multiplier": "multiplier", "beta": "beta", "seed": "seed",
    "block_weights": "block_weights", "anima_extend_ratio": "anima_extend_ratio",
    "anima_extend_rule": "anima_extend_rule", "save_mode": "save_mode", "device": "device",
    "output_name": "output_name", "discard": "discard", "format": "format",
    "clip_format": "clip_format", "vae_format": "vae_format", "save_metadata": "save_metadata",
    "config_source": "config_source", "add_merge_recipe": "add_merge_recipe",
    "bake_vae": "bake_vae", "merge_precision": "merge_precision",
    "quantize_text_stage": "quantize_text_stage", "rank": "rank",
}


def _label_for(choices, key):
    for label, k in choices:
        if k == key:
            return label
    return key


def _gpu_alias(value):
    return "cuda" if str(value or "").lower() == "gpu" else value


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def _refresh_loras():
    try:
        from merge_studio import lora_bake

        lora_bake.reload_loras()
    except Exception:
        pass


def _extension_version():
    try:
        import re

        readme = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")
        with open(readme, encoding="utf-8") as f:
            match = re.search(r"badge/Version-(\d+\.\d+\.\d+)", f.read(), re.IGNORECASE)
        return match.group(1) if match else None
    except Exception:
        return None


def _merge_summary(result: dict) -> dict:
    skipped = result.get("skipped") or {}
    validation = result.get("validation")
    plan = result.get("component_plan")
    return {
        "output": result.get("output"),
        "size_bytes": _size(result.get("output")),
        "output_format": result.get("output_format"),
        "save_mode": result.get("save_mode"),
        "merge_precision": result.get("merge_precision"),
        "merged": result.get("merged"),
        "skipped_layers": {k: len(v) for k, v in skipped.items()},
        "loras": result.get("loras"),
        "shares": result.get("shares") or None,
        "baked_vae": result.get("baked_vae"),
        "anima_remap": result.get("anima_remap"),
        "aio": bool(result.get("modular_full")),
        "validated": result.get("validated") if result.get("modular_full") else None,
        "validation_errors": list(getattr(validation, "errors", ()) or ()) if result.get("modular_full") else [],
        "components_attached": result.get("components_attached"),
        "experimental_architecture": plan is not None and str(getattr(plan, "support", "")).endswith("experimental"),
    }


def _extract_plan_summary(plan) -> dict:
    return {
        "ok": plan.ok,
        "architecture": plan.architecture_label("tuned"),
        "rank": plan.rank,
        "conv_rank": plan.conv_rank,
        "dtype": plan.output_dtype,
        "modules": len(plan.modules),
        "shared": plan.shared,
        "only_original": plan.only_original,
        "only_tuned": plan.only_tuned,
        "shape_mismatch": plan.shape_mismatch,
        "quantized_original": plan.quantized_original or None,
        "quantized_tuned": plan.quantized_tuned or None,
        "refusals": list(plan.refusals),
        "warnings": list(plan.warnings),
    }


def _lora_merge_plan_summary(plan) -> dict:
    return {
        "ok": plan.ok,
        "sources": len(plan.sources),
        "modules": len(plan.modules),
        "shared_modules": plan.shared_modules,
        "exclusive_modules": plan.exclusive_modules,
        "target_rank": plan.target_rank,
        "dtype": plan.output_dtype,
        "estimated_bytes": plan.estimated_bytes(),
        "refusals": list(plan.refusals),
        "warnings": list(plan.warnings),
    }
