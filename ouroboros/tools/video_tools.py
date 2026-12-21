"""Text-to-video takes: one paid create per order, collection by GET, the bill from the provider's own reply.

``generate_video`` places one order on one exact connected route and can wait for it within its call.
``recover_video`` lists this task's orders from the ledger alone, or observes one by its host attempt ID on the
order's original account. Nothing here sends a second create, changes route or key, prices a take from a table
or shows a clip to anyone: an unknown outcome or bill stays unknown, and a kept clip is answered from the task's
own records (docs/VIDEO_GENERATION.md).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from ouroboros import usage_accounting as usage, usage_store
from ouroboros._usage_response import BYOK_COST_BASIS, consumed_cost_value, provider_cost_value
from ouroboros.artifacts import (
    registered_task_artifact, store_task_artifact_bytes, stream_artifact_file, task_artifact_dir_path,
    task_id_for_artifacts,
)
from ouroboros.deadline_utils import deadline_clamped_timeout_sec
from ouroboros.gateways import video_api
from ouroboros.llm_attempt import CANDIDATE_CONTEXT_KEYS, PhysicalDispatchInterrupted, _candidate_before_dispatch
from ouroboros.model_concurrency import ModelSlotUnavailable, limit_physical_send
from ouroboros.observability import persist_call, read_call_payload, write_blob, write_call_manifest
from ouroboros.request_wire_contract import physical_candidate_bytes
from ouroboros.store import StoreError
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import TOOL_CODE_SPECS, ToolResult, _publish_tool_result
from ouroboros.transport_custody import ProviderNotDispatched
from ouroboros.usage_ledger import is_abandoned_settlement
from ouroboros.video_routes import discover_video_models, resolve_video_route

_CATEGORY = "video_generation"
_CLIP_KIND = "generated_video"
_TERMINAL = frozenset({"completed", "failed", "cancelled", "expired"})
_STATES = _TERMINAL | {"pending", "in_progress"}
_OPEN = frozenset({"dispatched", "unresolved"})
_MAX_PROMPT = 4000
_PAGE = 20
# Seconds. A call's own window; its executor's bound and the task deadline only narrow it.
_TOOL_SEC = 600
_CREATE_SEC = {"openrouter": 45.0, "gemini": 595.0}  # the longest wait for the one create
_MIN_CREATE_SEC = {"openrouter": 2.0, "gemini": 60.0}  # Gemini renders the clip inside its create
_READ_SEC, _MEDIA_SEC, _MIN_READ_SEC = 30.0, 120.0, 2.0
_RECORD_SEC = 5.0  # kept after an exchange to record what came back
_COLLECT_SEC = 60.0  # kept by a wait for its last read, the download and the file
_WAIT_SEC, _MAX_WAIT_SEC = 240, 540
_PAUSES = (10, 15, 20, 25, 30)  # between status reads, then every 30
_ORIGIN = re.compile(r"tool_dispatch_([0-9a-f]{32})")
_KEEP_ERRORS = (OSError, ValueError, TypeError, RecursionError, StoreError)
# The gateway gives these codes only to a provider's own validated 4xx refusal (never 408, never one naming a job).
_REFUSALS = frozenset({"VIDEO_PROVIDER_REJECTED", "VIDEO_RATE_LIMITED"})
_PROVEN_REFUSAL = "video_create_rejected"  # the ledger's $0 settlement of a documented create refusal without a job
_OWN_BOUND = "execution_deadline"  # this call's own execution bound: it ends a wait, never the caller's turn
_NO_TIME = ("VIDEO_NOT_DISPATCHED: too little of this call's or task's time is left to place the order safely. "
            "Nothing was sent or charged.")


def _root(ctx: ToolContext) -> Path:
    return Path(getattr(ctx, "budget_drive_root", None) or ctx.drive_root)


def _task(ctx: ToolContext) -> str:
    return task_id_for_artifacts(ctx)


def _call_id(attempt: str, stage: str) -> str:
    return f"{attempt}_video_{stage}"


def _clip_name(attempt: str) -> str:
    return f"video-{attempt}.mp4"  # one name per take: a later reader adopts the kept file, never replaces it


def _result(ctx, code, text, *, origin="", rejected=False, **facts):
    if facts:
        text += "\n" + json.dumps(facts, ensure_ascii=False, default=str)
    meta = {"artifact_registered": bool(facts.get("video"))}  # only a checked kept clip attests a file
    if attempt := facts.get("request_id"):
        meta["video_attempt_id"] = attempt
    if origin:
        meta["video_origin_invocation_id"] = origin
    if rejected:  # only the ledger's proven refusal of this order's create: no job was made
        meta["video_create_rejected"] = True
    return _publish_tool_result(ctx, ToolResult(status=TOOL_CODE_SPECS[code].status, code=code, text=text, meta=meta))


def _facts(attempt, model, row, notes, **extra):
    return {"request_id": attempt or None, "model": model, **extra, "actual_cost_usd": row.get("cost_usd"),
            "cost_final": bool(row.get("cost_final")), **({"notes": notes} if notes else {})}


def _bill(row) -> str:
    cost = row.get("cost_usd")
    if row.get("cost_final"):
        return f" Its bill: ${cost:g}, final."
    if cost is not None:
        return f" Its bill so far: ${cost:g}, not final."
    return " Its bill is not reported yet; it stays unknown, never zero."


def _seconds(value):
    return value if type(value) is int and 0 <= value <= _MAX_WAIT_SEC else None


class _Clock:
    """What is left of this call: its own window, the bound its executor set and the task deadline's clamp."""

    def __init__(self, ctx):
        self.ctx, self.started = ctx, time.monotonic()

    def left(self, keep: float = _RECORD_SEC) -> float:
        from ouroboros.model_wait import dispatch_deadline_remaining_sec

        window = _TOOL_SEC - (time.monotonic() - self.started)
        if (bound := dispatch_deadline_remaining_sec()) is not None:
            window = min(window, bound)
        if window <= keep:
            return 0.0
        return max(0.0, float(deadline_clamped_timeout_sec(self.ctx, window)) - keep)


class _Held(ProviderNotDispatched):
    """Nothing was sent: this call's time ran out (no ``control``) or the caller's ``control`` held the send."""

    def __init__(self, control: PhysicalDispatchInterrupted | None = None):
        reason = control.control_reason if control is not None else "call deadline"
        super().__init__(f"The video order was held before sending ({reason}).")
        self.control = control


def _admit(ctx) -> bool:
    """The caller's controls at one effect boundary, read by owner_pause: task controls, and a live call's End or
    drained Stop that its batch bound for this invocation. False once this call's own execution bound is spent; any
    other control propagates, for its owner to translate into its own terms."""
    from ouroboros.owner_pause import admit_tool_dispatch

    try:
        admit_tool_dispatch(ctx)
    except PhysicalDispatchInterrupted as exc:
        if exc.control_reason != _OWN_BOUND:
            raise
        return False
    return True


def _rest(ctx, seconds: float) -> bool:
    """Wait while the caller's controls allow, reading them every second; False when this call's own bound ends it."""
    end = time.monotonic() + max(0.0, seconds)
    while _admit(ctx):
        if (remaining := end - time.monotonic()) <= 0:
            return True
        time.sleep(min(1.0, remaining))
    return False


def _origin() -> str:
    """This call's dispatch invocation ID, kept with its order so a timed-out create can be matched to its take."""
    from ouroboros.tool_call_log import current_args_source

    source = current_args_source()
    ref = source.get("args_source_ref") if source.get("args_source_status") == "ready" else None
    match = _ORIGIN.fullmatch(str(ref.get("call_id") or "")) if isinstance(ref, dict) else None
    return match[1] if match else ""


def _original_account(route, request) -> bool:
    """The same route, payer and credential witness as the order's own request receipt."""
    identity = request.get("identity") if isinstance(request, dict) else None
    return (route is not None and isinstance(identity, list) and len(identity) >= 3
            and list(route.payer[:3]) == identity[:3] and route.recipient == request.get("recipient")
            and route.backend == request.get("backend", route.backend))


class _RouteChanged(ProviderNotDispatched):
    """The order's selected route or authority changed before the POST."""


def _same_route(ctx, route):
    """The route as it stands at the send: model, payer, key witness and owner constraints all unchanged."""
    current = resolve_video_route(route.model, _root(ctx), ctx=ctx)
    if current is None or (current.model, current.backend, current.payer, current.recipient, current.policy) != (
            route.model, route.backend, route.payer, route.recipient, route.policy):
        raise _RouteChanged("The video route, its key or its routing constraints changed before sending.")
    return current


class _Drift(Exception):
    """The order's original account, key or endpoint changed: its job is never read with another."""


def _guard(ctx, route):
    """Before each GET: the caller's controls (a live call's End included), then the order's exact original account,
    endpoint and key witness. Returns the current route to read with, or None when this call's own time ended; raises
    ``_Drift`` on change."""
    if not _admit(ctx):
        return None
    current = resolve_video_route(route.model, _root(ctx), ctx=ctx, for_recovery=True)
    if current is None or (current.model, current.backend, current.payer[:3], current.recipient) != (
            route.model, route.backend, route.payer[:3], route.recipient):
        raise _Drift()
    return current if _admit(ctx) else None  # read again after the lookup: an End meanwhile still holds the GET


def _attempt_request(ctx, route, body):
    from ouroboros.route_health import connection_revision_key

    raw = physical_candidate_bytes(body)
    context = physical_candidate_bytes({key: body[key] for key in CANDIDATE_CONTEXT_KEYS if key in body})
    revision = connection_revision_key(route.model, dispatch_account=str(route.target.get("dispatch_account") or ""),
                                       connection_document=str(route.target.get("connection_document") or ""))
    return usage.AttemptRequest(
        model=route.model, provider=str(route.target.get("provider") or ""), drive_root=_root(ctx), task_id=_task(ctx),
        category=_CATEGORY, source=_CATEGORY, force_unknown_reservation=True, allow_live_fetch=False,
        provider_reported_cost_only=True, prompt_count_basis="",  # a receipt must name this surface, key and model
        provider_receipt_binding={"api_surface": _CATEGORY, "recipient": route.recipient, "model": route.model},
        connection=str(route.target.get("connection") or "default"), connection_revision=revision,
        candidate_raw_sha256=hashlib.sha256(raw).hexdigest(), candidate_raw_size_bytes=len(raw),
        candidate_context_sha256=hashlib.sha256(context).hexdigest(), candidate_context_size_bytes=len(context),
        candidate_measurement_kind="canonical_json_v1")


def _usage_of(job) -> dict:
    return job.get("usage") if isinstance(job.get("usage"), dict) else {}


def _counters(backend: str, job, byok=False) -> tuple[dict, float | None, bool]:
    """``(counters, cost, final)`` of one validated reply: one reading for the create, every GET and a late bill.
    OpenRouter's ``usage.cost`` is the bill; with BYOK it is the gateway fee alone, the bill only with a numeric
    upstream share beside it (that sum carries the shared reader's ``cost_basis``). ``byok`` is the job's marker as
    its earlier replies set it (``_byok``): a reply that omits the marker keeps it, and one that denies it, a malformed
    marker or a malformed share leaves the bill unknown. Gemini reports tokens; a generic cost there is no price."""
    seen = _usage_of(job)
    if backend == "gemini":
        names = (("prompt_tokens", "total_input_tokens"), ("completion_tokens", "total_output_tokens"),
                 ("total_tokens", "total_tokens"))
        return {name: seen[key] for name, key in names if key in seen}, None, False
    counters = {key: seen[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if key in seen}
    raw = getattr(job, "source", None)
    raw = raw["usage"] if isinstance(raw, dict) and isinstance(raw.get("usage"), dict) else {}
    share = (raw.get("cost_details") if isinstance(raw.get("cost_details"), dict) else {}).get("upstream_inference_cost")
    numeric = type(share) in (int, float) and provider_cost_value(share) is not None  # as the gateway reads a cost
    stated, cost = seen.get("is_byok", byok), None
    if byok is not False and stated is False:
        stated = None  # a reply that denies the job's earlier marker is unreadable, never retail
    if type(stated) is bool and "cost" in seen:
        details = {"upstream_inference_cost": share if numeric else None}
        cost = provider_cost_value(consumed_cost_value({"cost": seen["cost"], "is_byok": stated, "cost_details": details}))
        if stated and cost is not None:
            counters["cost_basis"] = BYOK_COST_BASIS  # the gateway fee with its upstream share: the whole bill
    if cost is None and (stated is None or (raw.get("cost") is not None and "cost" not in seen)
                         or (stated and share is not None and not numeric)):
        counters["cost_invalid"] = True  # a reported amount or marker is unreadable here
    return counters, cost, cost is not None


def _private(backend: str, body):
    """A Gemini reply kept without a second copy of its clip: long inline data becomes its digest."""
    if backend != "gemini" or not isinstance(body, dict) or not isinstance(body.get("steps"), list):
        return body

    def part(item):
        data = item.get("data") if isinstance(item, dict) else None
        if not isinstance(data, str) or len(data) <= 4096:
            return item
        digest = hashlib.sha256(data.encode("utf-8", "replace")).hexdigest()
        return {**{key: value for key, value in item.items() if key != "data"},
                "data_omitted": {"chars": len(data), "sha256": digest}}

    def step(item):
        content = item.get("content") if isinstance(item, dict) else None
        return {**item, "content": [part(entry) for entry in content]} if isinstance(content, list) else item

    return {**body, "steps": [step(item) for item in body["steps"]]}


def _retain(ctx, attempt, model, stage, payload):
    kind = stage if stage in {"request", "submission"} else stage.partition("_")[0]
    return persist_call(_root(ctx), task_id=_task(ctx), call_id=_call_id(attempt, stage), call_type=f"video_api_{kind}",
                        payload=payload, keep_raw=True,
                        manifest={"invocation_id": attempt, "request_kind": "video", "model": model})


def _note(notes, text):
    if text not in notes:
        notes.append(text)


def _reply(backend, job) -> dict:
    """One validated reply as it is kept: its fields (the clip itself is kept as the file) and its private body."""
    return {"backend": backend, "job": {key: value for key, value in job.items() if key != "mp4"},
            "reply": _private(backend, getattr(job, "source", {}))}


def _keep(ctx, attempt, model, stage, backend, job, notes):
    """Keep one validated reply privately and return its ref; a storage failure is noted, never raised over a take."""
    try:
        return _retain(ctx, attempt, model, stage, _reply(backend, job))["manifest_ref"]
    except _KEEP_ERRORS as exc:
        _note(notes, f"A provider reply could not be kept in this task's records ({type(exc).__name__}).")
        return None


def _publish(ctx, attempt, model, kind, payload, notes):
    """Keep ``payload`` privately (no public projection) as this order's one ``kind`` record, created once at its fixed
    address, and return its ref; None when storage failed (noted). An existing record raises FileExistsError."""
    root, task = _root(ctx), _task(ctx)
    try:
        return write_call_manifest(root, task_id=task, call_id=_call_id(attempt, kind), create_only=True, manifest={
            "call_type": f"video_api_{kind}", "full_payload_ref": write_blob(root, payload, task_id=task),
            "full_payload_redacted": False, "full_payload_custody": "private_unredacted_cas",
            "invocation_id": attempt, "request_kind": "video", "model": model})
    except FileExistsError:
        raise
    except _KEEP_ERRORS as exc:
        _note(notes, f"The take's {kind} record could not be written ({type(exc).__name__}).")
        return None


def _keep_error(ctx, attempt, model, exc, notes):
    if isinstance(body := getattr(exc, "body", None), dict):
        try:
            _retain(ctx, attempt, model, f"error_{uuid.uuid4().hex}",
                    {"code": exc.code, "status_code": exc.status_code, "reply": body})
        except _KEEP_ERRORS as error:
            notes.append(f"A provider error reply could not be kept ({type(error).__name__}).")


def _read(ctx, attempt, stage, model):
    """``(payload, ref)`` of one of this order's records, or None when it was never kept."""
    try:
        manifest, payload, ref = read_call_payload(_root(ctx), task_id=_task(ctx), call_id=_call_id(attempt, stage))
    except FileNotFoundError as exc:
        if getattr(exc, "call_manifest_present", False):
            raise  # the record exists but its body is gone: unreadable, never "not kept"
        return None
    if (manifest.get("invocation_id"), manifest.get("model")) != (attempt, model) or not isinstance(payload, dict):
        raise ValueError("A video record does not belong to this order.")
    return payload, (ref or {}).get("manifest_ref")


def _observation(ctx, attempt, stage, model):
    """A kept reply as ``(job, stage, ref, backend)``, rebuilt from the fields validated when it arrived."""
    if (found := _read(ctx, attempt, stage, model)) is None:
        return None
    (payload, ref), fields = found, found[0].get("job")
    backend, reply = payload.get("backend"), payload.get("reply")
    if (backend not in _CREATE_SEC or not isinstance(fields, dict) or not isinstance(fields.get("id"), str)
            or fields.get("status") not in _STATES):
        raise ValueError("A kept video reply is malformed.")
    return usage.ProviderJob.Projection(reply if isinstance(reply, dict) else {}, **fields), stage, ref, backend


def _readable(backend, job) -> bool:
    """Whether a later GET can read this job: an OpenRouter reply must have named its validated status address."""
    return backend != "openrouter" or bool(job.get("polling_url"))


def _pointed(ctx, attempt, model, kind="terminal", notes=None):
    """The order's first ``kind`` reply, ``(job, kind, ref, backend)``: ``terminal`` is its first recorded outcome,
    ``bill`` the first that priced it. None before one is kept or, given ``notes``, when it is unreadable (noted)."""
    try:
        found = _observation(ctx, attempt, kind, model)
        if found and found[0]["status"] not in _TERMINAL:
            raise ValueError(f"The order's {kind} record is not a terminal reply.")
    except _KEEP_ERRORS as exc:
        if notes is None:
            raise
        _note(notes, f"The take's first {kind} record is unreadable ({type(exc).__name__}).")
        return None
    return found


def _claim(ctx, attempt, model, kind, backend, observed, notes):
    """The first reply of ``kind`` wins, as ``(job, kind, ref)``: kept itself once at the order's ``kind`` record, which
    every later reader adopts. When storage fails ``observed`` returns unchanged; the ledger revision orders writers."""
    if observed[1] == kind:
        return observed
    try:
        ref = _publish(ctx, attempt, model, kind, _reply(backend, observed[0]), notes)
    except FileExistsError:
        first = _pointed(ctx, attempt, model, kind, notes)
        return first[:3] if first else observed
    return (observed[0], kind, ref) if ref else observed


def _recorded(row):
    """The terminal job status the ledger already settled for this order, or None: the first outcome stands."""
    status = row.get("provider_job_status") if row.get("state") == "settled" else None
    return status if status in _TERMINAL else None


def _first_bill(ctx, attempt, model, backend, observed, byok, notes):
    """The order's first kept priced reply ``(job, stage, ref)`` for this outcome, claimed by ``observed`` when it is
    priced and none came before it; ``observed`` itself while no kept reply priced the take."""
    job = observed[0]
    first = (_claim(ctx, attempt, model, "bill", backend, observed, notes) if _counters(backend, job, byok)[2]
             else _pointed(ctx, attempt, model, "bill", notes))
    same = first and (first[0]["id"], first[0]["status"]) == (job["id"], job["status"])
    return first[:3] if same and _counters(backend, first[0], byok)[2] else observed


def _byok(ctx, attempt, model, backend, notes, job=None):
    """The retained BYOK indication for one job, including the reply itself when the marker write failed."""
    if backend != "openrouter":
        return False
    if job is not None and (stated := _usage_of(job).get("is_byok", False)) is not False:
        with contextlib.suppress(FileExistsError):
            if not _publish(ctx, attempt, model, "byok", {"job": job["id"], "is_byok": stated}, notes):
                _publish(ctx, attempt, model, "byok_reply", _reply(backend, job), notes)
    try:  # the gateway accepts an order's replies only under its job ID: these records describe one job
        found = _read(ctx, attempt, "byok", model)
        marks = [found[0].get("is_byok")] if found else [
            _usage_of(reply[0]).get("is_byok", False) for kind in ("submission", "byok_reply", "terminal", "bill")
            if (reply := _observation(ctx, attempt, kind, model))]
    except _KEEP_ERRORS as exc:
        _note(notes, f"The take's BYOK marker cannot be read ({type(exc).__name__}); its bill stays unknown.")
        return None
    stated = next((mark for mark in marks if mark is not False), False)
    return False if stated is False else (stated is True or None)


def _kept(ctx, attempt, model, backend, job, notes):
    """Claim the outcome or first matching bill before reading the ledger, where recovery can find it."""
    byok = _byok(ctx, attempt, model, backend, notes, job)
    if (backend == "openrouter" and job["status"] not in _TERMINAL and byok is False
            and _usage_of(job).get("is_byok", False) is not False):
        raise video_api.VideoAPIError("VIDEO_OUTCOME_UNKNOWN", "The job's billing mode could not be saved; polling stopped.")
    if job["status"] in _TERMINAL:
        first = _claim(ctx, attempt, model, "terminal", backend, (job, "", None), notes)
        if first[0] is job and first[2]:
            return first
        if (first[0]["id"], first[0]["status"]) == (job["id"], job["status"]) and _counters(backend, job, byok)[2]:
            with contextlib.suppress(FileExistsError):  # an earlier priced reply holds it: this one is kept below
                if ref := _publish(ctx, attempt, model, "bill", _reply(backend, job), notes):
                    return job, "bill", ref
    stage = f"obs_{uuid.uuid4().hex}"
    return job, stage, _keep(ctx, attempt, model, stage, backend, job, notes)


def _row(ctx, attempt) -> dict:
    with usage_store.read(_root(ctx)) as txn:
        return txn.attempt(attempt) or {}


def _safe_row(ctx, attempt) -> dict:
    try:
        return _row(ctx, attempt) if attempt else {}
    except (StoreError, OSError, usage.UsageAccountingError):
        return {}


def _reservation(root, row):
    return usage.AttemptReservation(
        row["attempt_id"], root, row["model"], row["provider"], row.get("reservation_upper_bound_usd"),
        provider_reported_cost_only=bool(row.get("provider_reported_cost_only")),
        connection=str(row.get("connection") or ""), connection_revision=str(row.get("connection_revision") or ""),
        manual_tariff=row.get("manual_tariff"))


def _settle(ctx, attempt, model, backend, observed, notes) -> dict:
    """Record one terminal reply ``(job, stage, ref)`` once. A known final bill is never replaced, a missing one stays
    unknown, the row's revision orders concurrent readers, and a reply contradicting the settled outcome claims nothing.
    Only its first kept priced reply prices a settled take, so a bill cut off from the ledger lands from it later."""
    root, row = _root(ctx), {}
    try:
        for _ in range(3):
            row = _row(ctx, attempt)
            if not row:
                raise ValueError("The order's ledger row is missing.")
            if _recorded(row) not in (None, observed[0]["status"]):
                notes.append("The ledger already records another outcome for this order; it was left unchanged.")
                return row
            byok = _byok(ctx, attempt, model, backend, notes)  # read again for each price: another reader may set it
            job, _, ref = _first_bill(ctx, attempt, model, backend, observed, byok, notes)
            counters, cost, final = _counters(backend, job, byok)
            if row["state"] in _OPEN or is_abandoned_settlement(row):
                row = usage.settle_attempt(_reservation(root, row), counters, cost_usd=cost, cost_final=final,
                                           expected_revision=row["revision"], token_source=job, job_status=job["status"])
                if row["state"] in _OPEN or is_abandoned_settlement(row):
                    continue  # another writer moved the row first: read it again
            if row["state"] != "settled" or row.get("provider_job_status") != job["status"]:
                notes.append("The ledger already records another outcome for this order; it was left unchanged.")
                return row
            if not final or row.get("cost_final"):
                return row
            if not ref:
                notes.append(f"The provider reported ${cost:g}, but its reply could not be kept, so the ledger was not "
                             "changed; recover_video with refresh_price=true asks again.")
                return row
            receipt = usage.apply_provider_price_receipt(root, attempt, {
                "attempt_id": attempt, "provider": row["provider"], "cost_usd": cost,
                "binding": row.get("provider_receipt_binding"), "evidence_ref": ref,
                **({"cost_basis": counters["cost_basis"]} if "cost_basis" in counters else {})},
                expected_revision=row["revision"])
            if receipt["status"] in {"applied", "duplicate"}:
                return receipt["row"]
            if receipt["status"] != "stale":
                notes.append(f"The provider's bill could not be recorded ({receipt.get('reason') or receipt['status']}).")
                return row
        notes.append("Other readers kept changing this order's ledger row; read it again with recover_video.")
    except (usage.UsageAccountingError, StoreError, OSError, ValueError) as exc:
        notes.append(f"The ledger could not record this reply now ({type(exc).__name__}); recover_video records it "
                     "later from the kept reply.")
        row = row or _safe_row(ctx, attempt)
    return row


def _clip(ctx, attempt):
    """This take's kept MP4 once its registration and bytes check out; None when it was never kept."""
    name, task = _clip_name(attempt), _task(ctx)
    record = registered_task_artifact(ctx.drive_root, task, name, strict=True)
    path = task_artifact_dir_path(ctx.drive_root, task) / name
    if record is None:
        return None
    if record.get("kind") != _CLIP_KIND or record.get("immutable") is not True:
        raise ValueError("The take's filename is registered to a different artifact.")
    if not path.is_file():
        return None
    stream_artifact_file(path, expected=record)
    return {"path": name, "sha256": record["sha256"], "bytes": record.get("size"), "absolute_path": str(path)}


def _store(ctx, attempt, data):
    """Keep the take's bytes under its own name; if another reader kept the take first, that file is its file."""
    if clip := _clip(ctx, attempt):  # a same-byte store can change a registration's kind: its owner is checked first
        return clip
    try:
        store_task_artifact_bytes(ctx.drive_root, _task(ctx), _clip_name(attempt), data, kind=_CLIP_KIND)
    except ValueError:
        if registered_task_artifact(ctx.drive_root, _task(ctx), _clip_name(attempt), strict=True) is None:
            raise
    if (clip := _clip(ctx, attempt)) is None:
        raise ValueError("The take's file is not registered.")
    return clip


def _media_ready(backend, job) -> bool:
    return bool(job.get("content_url") if backend == "openrouter" else job.get("mp4"))


def _collectable(backend, *replies):
    """Among one job's replies, newest first, the completed one to collect from: one naming its file wins, so a later
    reply (a late bill read) without the file's address never hides an earlier one's."""
    done = [reply for reply in replies if reply["status"] == "completed"]
    return next((reply for reply in done if _media_ready(backend, reply)), done[0] if done else replies[0])


def _media(ctx, route, attempt, job, clock, notes):
    """The reply naming a completed take's file, reading the same job once more when it does not: ``(job, observed)``.
    That read can name OpenRouter's content URL or carry Gemini's clip inline, and it can carry the first bill."""
    if _media_ready(route.backend, job) or not _readable(route.backend, job):
        return job, None
    try:
        observed = _poll(ctx, route, attempt, job, clock, 0, notes, read_now=True)  # exactly one GET, kept as it came
    except video_api.VideoAPIError:  # its error reply is kept; the reply in hand stays the source
        return job, None
    again = observed[0] if observed else None
    if again and again["status"] == "completed" and (_media_ready(route.backend, again) or not job.get("file_id")):
        return again, observed
    return job, observed  # the first reply's verified Gemini file stays the source


def _download(ctx, route, attempt, job, clock):
    """Keep a completed take once as this task's immutable MP4: a clip already in hand, else one download."""
    if route.backend == "gemini" and job.get("mp4"):  # it came inline in this reply: nothing more is requested
        return _store(ctx, attempt, video_api.download_video(route.target, job))
    current = _guard(ctx, route) if clock.left() >= _MIN_READ_SEC else None
    timeout = min(_MEDIA_SEC, clock.left())
    if current is None or timeout < _MIN_READ_SEC:
        raise video_api.VideoAPIError("VIDEO_DOWNLOAD_FAILED", "No time was left in this call to download the clip.")
    return _store(ctx, attempt, video_api.download_video(
        current.target, job, timeout_sec=timeout, before_content=lambda: _guard(ctx, route) is not None))


def _poll(ctx, route, attempt, submitted, clock, wait, notes, *, read_now, kept=None):
    """GET the job at its submitted locator until it ends or the wait does, never a create; the last reply read comes
    back as ``(job, stage, ref)``, None when none was. ``kept`` runs after each reply this task's records kept, so a
    receipt whose first keep failed is kept once storage works again."""
    stop = time.monotonic() + min(wait, clock.left(_COLLECT_SEC))
    pauses, last = iter(_PAUSES), None
    while True:
        if not read_now:
            pause = min(next(pauses, _PAUSES[-1]), stop - time.monotonic())
            if pause <= 0 or not _rest(ctx, pause):
                return last
        read_now = False
        if clock.left() < _MIN_READ_SEC or (current := _guard(ctx, route)) is None:
            return last
        try:  # the submitted locator: a status reply may omit it, and a terminal reply never replaces it
            job = video_api.poll_video(current.target, submitted, timeout_sec=min(_READ_SEC, clock.left()))
        except video_api.VideoAPIError as exc:
            _keep_error(ctx, attempt, route.model, exc, notes)
            raise
        last = _kept(ctx, attempt, route.model, route.backend, job, notes)
        if kept and last[2]:
            kept()
        if job["status"] in _TERMINAL:
            return last


def _done(ctx, attempt, model, clip, row, notes, origin=""):
    return _result(ctx, "OK", "OK: the take is kept as an immutable MP4 in this task's files; deliver it with send_video. "
                   "Recovering it again reads this file without contacting the provider." + _bill(row),
                   origin=origin, **_facts(attempt, model, row, notes, job_status="completed", video=clip))


def _pending(ctx, attempt, model, status, row, notes, *, read=True):
    state = (f"the provider is still making it (job {status})" if read
             else "no time was left in this call to read its status, so nothing was requested")
    return _result(ctx, "VIDEO_GENERATION_PENDING", f"VIDEO_GENERATION_PENDING: this order was accepted and {state}. "
                   "Only this task can collect it, and only before the task ends: "
                   f"recover_video(request_id=\"{attempt}\"). A new generate_video call is another take, charged "
                   "separately.", **_facts(attempt, model, row, notes, job_status=status))


def _read_failed(ctx, attempt, model, exc, notes):
    code = exc.code if exc.code in _REFUSALS else "VIDEO_OUTCOME_UNKNOWN"
    return _result(ctx, code, f"{code}: the provider accepted this order earlier, but reading it failed now ({exc}). "
                   f"Nothing was resent. Ask again with recover_video(request_id=\"{attempt}\").",
                   **_facts(attempt, model, _safe_row(ctx, attempt), notes))


def _refused(ctx, attempt, model, row, notes, code="", reason=""):
    """A refusal of this order's create. Only the ledger's proven refusal (no job made, nothing charged) is marked, so
    the same reading answers now and on every later recover_video, and a later take replaces it, never doubles it."""
    proven = row.get("settle_reason") == _PROVEN_REFUSAL
    failure = row.get("physical_failure") if isinstance(row.get("physical_failure"), dict) else {}
    code = code or ("VIDEO_RATE_LIMITED" if failure.get("provider_status_code") == 429 else "VIDEO_PROVIDER_REJECTED")
    return _result(ctx, code, f"{code}: the provider refused this order{reason}. Nothing was resent."
                   + (_bill(row) if row else ""), rejected=proven, **_facts(attempt, model, row, notes))


def _create_failed(ctx, attempt, model, exc, notes):
    row, refusal = _safe_row(ctx, attempt), exc.code in _REFUSALS
    if refusal or row.get("settle_reason") == _PROVEN_REFUSAL:
        return _refused(ctx, attempt, model, row, notes, exc.code if refusal else "", f" ({exc})")
    code = exc.code if exc.code in TOOL_CODE_SPECS else "VIDEO_OUTCOME_UNKNOWN"
    return _result(ctx, code, f"{code}: the order may have reached the provider, but no confirmed job receipt came back "
                   f"({exc}). Nothing was resent; recover_video(request_id) shows what is known, and generating again "
                   "can place a second paid take." + (_bill(row) if row else ""), **_facts(attempt, model, row, notes))


def _uncollectible(ctx, attempt, model, status, row, notes, why):
    return _result(ctx, "VIDEO_OUTCOME_UNKNOWN", f"VIDEO_OUTCOME_UNKNOWN: the provider accepted this order (job "
                   f"{status}), but {why}, so it cannot be checked or collected later. Nothing was resent; generating "
                   "again places and pays for another take." + _bill(row),
                   **_facts(attempt, model, row, notes, job_status=status, collectible=False))


def _unproven(ctx, attempt, model, row, notes, **extra):
    return _result(ctx, "VIDEO_RECIPIENT_UNPROVEN", "VIDEO_RECIPIENT_UNPROVEN: this order's original connection, key or "
                   "endpoint is not available as it was, and its job is never read with another account. Nothing more "
                   f"was requested or resent; with that key back, recover_video(request_id=\"{attempt}\") collects it."
                   + _bill(row), **_facts(attempt, model, row, notes, **extra))


def _finish(ctx, route, attempt, observed, clock, notes, *, origin="", clip=None):
    """Record a terminal reply ``(job, stage, ref)`` once, then keep a completed take's MP4. The order's first recorded
    outcome stands: its terminal record first, and the ledger's settled status over a later contradicting reply."""
    job, model, backend = observed[0], route.model, route.backend
    if _recorded(_safe_row(ctx, attempt)) in (None, job["status"]):
        outcome = _claim(ctx, attempt, model, "terminal", backend, observed, notes)
    else:  # the ledger settled another outcome first: this reply claims no record; a kept first one is adopted
        outcome = (_pointed(ctx, attempt, model, "terminal", notes) or observed)[:3]
    row = _settle(ctx, attempt, model, backend, outcome, notes)
    if job is not outcome[0] and job["status"] in (outcome[0]["status"], _recorded(row)):
        row = _settle(ctx, attempt, model, backend, observed, notes)  # a later reply of the settled outcome can price
    status, first = outcome[0]["status"], _recorded(row)
    if first and first != status:
        notes.append(f"The provider now reports {status}; this order's first recorded outcome, {first}, stands.")
        status = first
    if status != "completed":
        return _result(ctx, "VIDEO_GENERATION_ENDED", f"VIDEO_GENERATION_ENDED: the provider ended this take as {status} "
                       "without a clip; a failed take can still be charged." + _bill(row),
                       **_facts(attempt, route.model, row, notes, job_status=status))
    try:
        if clip is None:
            source, again = _media(ctx, route, attempt, _collectable(backend, job, outcome[0]), clock, notes)
            if again and again[0]["status"] == status:
                row = _settle(ctx, attempt, model, backend, again, notes)
            if not (_media_ready(backend, source) or _readable(backend, source)):
                return _uncollectible(ctx, attempt, model, status, row, notes, "its reply named no valid file or "
                                      "status address")
            clip = _download(ctx, route, attempt, source, clock)
    except _Drift:
        return _unproven(ctx, attempt, route.model, row, notes, job_status=status)
    except video_api.VideoAPIError as exc:
        _keep_error(ctx, attempt, route.model, exc, notes)
        # A GET that never connected cannot turn the paid create into an unsent order.
        code = exc.code if exc.code in _REFUSALS else "VIDEO_DOWNLOAD_FAILED"
        state = {"file_state": exc.file_state} if getattr(exc, "file_state", "") else {}  # Gemini's Files API state
        said = f"; the provider reports the file as {state['file_state']}" if state else ""
        return _result(ctx, code, f"{code}: the take completed, but its file could not be downloaded now ({exc}{said}). "
                       f"Its bill is kept. recover_video(request_id=\"{attempt}\") tries the download again while the "
                       "provider still holds the file; nothing is generated again." + _bill(row),
                       **_facts(attempt, route.model, row, notes, job_status=status, **state))
    except (OSError, ValueError, StoreError) as exc:
        return _result(ctx, "VIDEO_ARTIFACT_UNAVAILABLE", f"VIDEO_ARTIFACT_UNAVAILABLE: the take completed, but its file "
                       f"could not be kept in this task's files ({type(exc).__name__}). Its bill is kept; "
                       f"recover_video(request_id=\"{attempt}\") tries again." + _bill(row),
                       **_facts(attempt, route.model, row, notes, job_status=status))
    return _done(ctx, attempt, route.model, clip, row, notes, origin)


def _list_video_models(ctx: ToolContext, model: str = "") -> str:
    try:
        found = discover_video_models(ctx, model or "")
    except ValueError as exc:
        return _result(ctx, "TOOL_ARG_ERROR", str(exc))
    return _result(ctx, "OK", "OK: connected text-to-video routes and their public evidence. Nothing was ordered and "
                   "no default is chosen; pass one qualified model to generate_video.", **found)


def _generate_video(ctx: ToolContext, prompt: str, model: str, duration: int, resolution: str, aspect_ratio: str,
                    generate_audio: bool | None = None, wait_sec: int = _WAIT_SEC) -> str:
    """Place one paid text-to-video order on one exact route, then wait for it within this call."""
    if not getattr(ctx, "task_id", ""):
        return _result(ctx, "VIDEO_TASK_REQUIRED", "VIDEO_TASK_REQUIRED: an order, its bill and its file belong to a "
                       "task, and there is none here. Nothing was sent.")
    if (wait := _seconds(wait_sec)) is None:
        return _result(ctx, "TOOL_ARG_ERROR", f"wait_sec must be an integer from 0 to {_MAX_WAIT_SEC}.")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > _MAX_PROMPT:
        return _result(ctx, "VIDEO_INPUT_INVALID", f"VIDEO_INPUT_INVALID: the prompt must be text of 1 to {_MAX_PROMPT} "
                       "characters. Nothing was sent.")
    route = resolve_video_route(model, _root(ctx), ctx=ctx)
    if route is None:
        return _result(ctx, "VIDEO_ROUTE_UNAVAILABLE", "VIDEO_ROUTE_UNAVAILABLE: this model has no usable connected video "
                       "route here, or its owner constraints cannot be met. Choose a qualified model from "
                       "list_video_models(); nothing was sent.", model=model)
    try:
        body = video_api.generation_body(route.target, route.wire_model, prompt, duration=duration, resolution=resolution,
                                         aspect_ratio=aspect_ratio, generate_audio=generate_audio,
                                         provider_policy=route.policy)
    except video_api.VideoAPIError as exc:
        return _result(ctx, exc.code, f"{exc.code}: {exc} Nothing was sent.", model=route.model)
    clock, notes, take = _Clock(ctx), [], {"attempt": "", "ref": None, "job": None}
    if clock.left() < _MIN_CREATE_SEC[route.backend]:
        return _result(ctx, "VIDEO_NOT_DISPATCHED", _NO_TIME, model=route.model)
    origin, request = _origin(), _attempt_request(ctx, route, body)

    def prepare(reservation, **_):
        take["attempt"] = reservation.attempt_id
        _same_route(ctx, route)
        # Kept before the create: a later reader proves the account and matches the call from this receipt alone.
        _retain(ctx, reservation.attempt_id, route.model, "request", {
            "identity": list(route.payer), "recipient": route.recipient, "backend": route.backend,
            "policy": route.policy, "body": body, **({"video_origin_invocation_id": origin} if origin else {})})

    def dispatch():
        current = _same_route(ctx, route)
        try:  # the last boundary before the POST: a control here proves nothing was sent
            admitted = _admit(ctx)
        except PhysicalDispatchInterrupted as exc:
            raise _Held(exc) from None
        timeout = min(_CREATE_SEC[route.backend], clock.left())  # never shortened by wait_sec
        if not admitted or timeout < _MIN_CREATE_SEC[route.backend]:
            raise _Held()
        try:
            take["job"] = job = video_api.start_video(current.target, body, timeout_sec=timeout)
        except video_api.VideoAPIError as exc:  # kept in the sending thread, even after this call stopped waiting
            if type(exc) is video_api.VideoAPIError and exc.code in _REFUSALS:  # recovery answers the same refusal
                with contextlib.suppress(FileExistsError):  # and its price stays the ledger's to know
                    _publish(ctx, take["attempt"], route.model, "refusal", {"code": exc.code, "message": str(exc),
                             "status_code": exc.status_code, "reply": exc.body}, notes)  # the parsed error reply
            raise
        take["ref"] = _keep(ctx, take["attempt"], route.model, "submission", route.backend, job, notes)
        _byok(ctx, take["attempt"], route.model, route.backend, notes, job)  # a later reply may omit the marker
        return usage.ProviderJob(job, job["status"])

    def receipt():  # the create reply's receipt, kept again once storage works: a later call reads the job by it
        if take["ref"] is None:
            take["ref"] = _keep(ctx, take["attempt"], route.model, "submission", route.backend, take["job"], notes)

    try:
        job = usage.execute_physical_attempt(
            request, limit_physical_send(route.target, dispatch), task_receiver=False,
            before_dispatch=_candidate_before_dispatch(body, request, prepare=prepare),
            extractor=lambda observed: _counters(route.backend, observed))
    except _Held as exc:  # released unsent: a caller's control propagates to its owner, this call's own time answers
        if exc.control is not None and exc.control.control_reason not in {_OWN_BOUND, "deadline"}:
            raise exc.control from None
        return _result(ctx, "VIDEO_NOT_DISPATCHED", _NO_TIME, request_id=take["attempt"] or None, model=route.model)
    except PhysicalDispatchInterrupted as exc:  # a control at a ledger gate, before any send
        if exc.control_reason not in {_OWN_BOUND, "deadline"}:
            raise
        return _result(ctx, "VIDEO_NOT_DISPATCHED", _NO_TIME, request_id=take["attempt"] or None, model=route.model)
    except (ProviderNotDispatched, usage.PhysicalAttemptPreparationFailed, usage.PhysicalAttemptLimitExceeded) as exc:
        code = "VIDEO_NOT_DISPATCHED"
        if isinstance(exc, video_api.VideoAPIError):  # gateway messages are authored for the caller
            code, reason = exc.code, str(exc)
        elif isinstance(exc, _RouteChanged):
            reason = str(exc)
        elif isinstance(exc, usage.PhysicalAttemptPreparationFailed) and isinstance(exc.__cause__, _RouteChanged):
            reason = str(exc.__cause__)
        elif isinstance(exc, usage.PhysicalAttemptLimitExceeded):
            reason = "This call reached its limit on provider attempts."
        elif isinstance(exc, ModelSlotUnavailable):
            reason = "The video route had no sending slot within this call's limits."
        else:
            reason = "The order could not be prepared for sending."
        return _result(ctx, code, f"{code}: {reason} Nothing was sent or charged.",
                       request_id=take["attempt"] or getattr(exc, "attempt_id", None), model=route.model)
    except video_api.VideoAPIError as exc:  # BudgetExceeded and task controls are the loop's: they propagate
        return _create_failed(ctx, take["attempt"], route.model, exc, notes)
    attempt = take["attempt"]
    receipt()
    if job["status"] in _TERMINAL:
        return _finish(ctx, route, attempt, (job, "submission", take["ref"]), clock, notes)
    if not _readable(route.backend, job):  # no GET can ever reach it: say so now, never wait or resend
        return _uncollectible(ctx, attempt, route.model, job["status"], _safe_row(ctx, attempt), notes,
                              "its reply named no valid status address")
    observed = None
    if wait:
        try:
            observed = _poll(ctx, route, attempt, job, clock, wait, notes, read_now=False, kept=receipt)
        except video_api.VideoAPIError as exc:
            return _read_failed(ctx, attempt, route.model, exc, notes)
        except _Drift:
            return _unproven(ctx, attempt, route.model, _safe_row(ctx, attempt), notes)
    if observed and observed[0]["status"] in _TERMINAL:
        return _finish(ctx, route, attempt, observed, clock, notes)
    status, row = (observed or (job,))[0]["status"], _safe_row(ctx, attempt)
    if take["ref"] is None:  # without its kept receipt a later call cannot read this job
        return _uncollectible(ctx, attempt, route.model, status, row, notes, "its receipt could not be kept")
    return _pending(ctx, attempt, route.model, status, row, notes)


def _list_orders(ctx: ToolContext, after: str) -> str:
    """Name this task's recorded orders from the ledger alone: no provider request, settlement or file write. The row
    is reserved before any possible send, so a call that ended without its request_id is listed; a worker still
    running can record or change rows later, so an empty page proves nothing."""
    with usage_store.read(_root(ctx)) as txn:
        rows = txn.task_attempt_page(_task(ctx), _CATEGORY, after=after, limit=_PAGE + 1)
    if rows is None:
        return _result(ctx, "TOOL_ARG_ERROR", "after_request_id must be next_after_request_id from an earlier listing of "
                       "this task's orders; another task's attempt grants nothing.")
    page = [{"attempt_id": row["attempt_id"], "model": row.get("model"), "provider": row.get("provider"),
             "ledger_state": row.get("state"), "settle_reason": row.get("settle_reason"),
             "reserved_at": row.get("ts_reserved"), "dispatched_at": row.get("ts_dispatched"),
             "final_at": row.get("ts_final"), "last_change_at": row.get("ts_last")} for row in rows[:_PAGE]]
    more = len(rows) > _PAGE
    return _result(ctx, "OK", f"OK: {len(page)} recorded video order(s) of this task, newest first, read from the ledger "
                   "only; nothing was sent or settled. Collect one with recover_video(request_id=<attempt_id>); never "
                   "generate again to find out.", attempts=page, has_more=more,
                   next_after_request_id=page[-1]["attempt_id"] if more else None,
                   scope="Only the current task's orders.",
                   order="Newest first; next_after_request_id continues with older orders.",
                   empty_means="No order was recorded when read; a call still running may record one later.")


def _recover_video(ctx: ToolContext, request_id: str = "", after_request_id: str = "", refresh_price: bool = False,
                   wait_sec: int = _WAIT_SEC) -> str:
    """List this task's orders, or observe one by its host attempt ID: GET only, on its original account."""
    if not getattr(ctx, "task_id", ""):
        return _result(ctx, "VIDEO_TASK_REQUIRED", "VIDEO_TASK_REQUIRED: recovery reads the current task's own orders, "
                       "and there is no task here.")
    if not request_id:
        return _list_orders(ctx, str(after_request_id or ""))
    if after_request_id:
        return _result(ctx, "TOOL_ARG_ERROR", "after_request_id pages the order list; omit request_id with it.")
    if (wait := _seconds(wait_sec)) is None or type(refresh_price) is not bool:
        return _result(ctx, "TOOL_ARG_ERROR", f"wait_sec must be an integer from 0 to {_MAX_WAIT_SEC} and "
                       "refresh_price true or false.")
    attempt = str(request_id)
    row = _row(ctx, attempt)
    if row.get("task_id") != _task(ctx) or row.get("category") != _CATEGORY:
        return _result(ctx, "TOOL_ARG_ERROR", "request_id must name a video order of the current task; "
                       "recover_video() lists them. A new generation places another paid order.")
    model, notes = row["model"], []
    if row["state"] == "released":
        return _result(ctx, "VIDEO_NOT_DISPATCHED", "VIDEO_NOT_DISPATCHED: this order was never sent and nothing was "
                       "charged.", **_facts(attempt, model, row, notes))
    if row.get("settle_reason") == _PROVEN_REFUSAL:  # the ledger proved the create refused: no job exists to read
        return _refused(ctx, attempt, model, row, notes)
    try:
        clip = _clip(ctx, attempt)
    except (OSError, ValueError, StoreError) as exc:
        return _result(ctx, "VIDEO_ARTIFACT_UNAVAILABLE", f"VIDEO_ARTIFACT_UNAVAILABLE: the take's kept file no longer "
                       f"matches its record ({type(exc).__name__}); nothing was downloaded over it.",
                       **_facts(attempt, model, row, notes))
    try:
        request = _read(ctx, attempt, "request", model)
        submitted = _observation(ctx, attempt, "submission", model)
        terminal = _pointed(ctx, attempt, model, "terminal")
        refused = None if submitted or terminal else _read(ctx, attempt, "refusal", model)
    except _KEEP_ERRORS as exc:
        if clip:  # the checked file is the take; only its correlation and an open bill wait on these records
            notes.append(f"This order's provider records cannot be read ({type(exc).__name__}).")
            return _done(ctx, attempt, model, clip, row, notes)
        return _result(ctx, "VIDEO_OUTCOME_UNKNOWN", f"VIDEO_OUTCOME_UNKNOWN: this order's records cannot be read "
                       f"({type(exc).__name__}). Nothing was requested.", **_facts(attempt, model, row, notes))
    if refused and refused[0].get("code") in _REFUSALS:  # the create's own typed refusal, kept as it came back
        return _refused(ctx, attempt, model, row, notes, refused[0]["code"], f" ({refused[0].get('message')})")
    # Only this order's own request receipt correlates the take with the call that ordered it.
    origin = str(request[0].get("video_origin_invocation_id") or "") if request else ""
    if (terminal is None and submitted and submitted[0]["status"] in _TERMINAL
            and _recorded(row) in (None, submitted[0]["status"])):
        # The create itself ended the take (a foreground render) and its call stopped before recording that: the
        # kept receipt is claimed as the outcome, so no later reply can replace it, and is never learned again by GET.
        terminal = (*_claim(ctx, attempt, model, "terminal", submitted[3], submitted[:3], notes), submitted[3])
    # A priced reply is itself a terminal receipt, kept at its own record even when the outcome write failed.
    terminal = terminal or _pointed(ctx, attempt, model, "bill", notes)
    if terminal and (row["state"] in _OPEN or row["state"] == "settled") and not row.get("cost_final"):
        # Offline, from the kept replies, even beside a kept clip: a bill whose ledger write was cut off lands now.
        row = _settle(ctx, attempt, model, terminal[3], terminal[:3], notes)
    final = bool(row.get("cost_final"))
    found = submitted or terminal  # the job's locator, as it was kept
    readable = bool(found) and _readable(found[3], found[0])
    # Gemini returns tokens only. Asking it for a bill would fetch the same large inline clip again.
    can_price = row.get("provider") == "openrouter" and not final
    refresh_price = refresh_price and can_price and readable
    if clip and not refresh_price:
        if can_price:
            notes.append("refresh_price=true asks the provider once more for this take's bill." if readable else
                         "This take's bill cannot be asked for again: no valid status address was kept for it.")
        return _done(ctx, attempt, model, clip, row, notes, origin)
    ended = (_recorded(row) or terminal[0]["status"]) if terminal else None  # the ledger's first outcome stands
    if ended and ended != "completed" and not refresh_price:
        return _result(ctx, "VIDEO_GENERATION_ENDED", f"VIDEO_GENERATION_ENDED: the provider ended this take as "
                       f"{ended} without a clip." + _bill(row), **_facts(attempt, model, row, notes, job_status=ended))
    if found and not (readable or terminal):
        return _uncollectible(ctx, attempt, model, found[0]["status"], row, notes,
                              "its reply named no valid status address")
    if found is None:
        if row["state"] in {"reserved", "dispatched"}:
            state = "its create may still be running in another call, which records the job ID when it returns"
        else:
            reason = f", {row['settle_reason']}" if row.get("settle_reason") else ""
            state = f"no provider job ID is kept for it (ledger: {row['state']}{reason}), so it cannot be checked"
        return _result(ctx, "VIDEO_OUTCOME_UNKNOWN", f"VIDEO_OUTCOME_UNKNOWN: {state}. Whether a clip was made stays "
                       "unknown, and nothing was resent." + _bill(row),
                       **_facts(attempt, model, row, notes, ledger_state=row["state"]))
    if request is None:
        return _result(ctx, "VIDEO_OUTCOME_UNKNOWN", "VIDEO_OUTCOME_UNKNOWN: this order's request receipt is missing, "
                       "so its original account cannot be proven. Nothing was requested; its outcome stays unknown.",
                       **_facts(attempt, model, row, notes))
    route = resolve_video_route(model, _root(ctx), ctx=ctx, for_recovery=True)
    if route is None or route.model != model or not _original_account(route, request[0]):
        if clip:
            notes.append("The bill was not refreshed: this order's original key is not available here.")
            return _done(ctx, attempt, model, clip, row, notes, origin)
        return _unproven(ctx, attempt, model, row, notes)
    clock = _Clock(ctx)
    try:  # a known outcome is read once more only when asked for a bill still missing
        observed = (_poll(ctx, route, attempt, found[0], clock, 0 if terminal else wait, notes, read_now=True)
                    if refresh_price or not terminal else None)
    except _Drift:
        if clip:
            notes.append("The bill was not refreshed: this order's original key changed while reading.")
            return _done(ctx, attempt, model, clip, row, notes, origin)
        return _unproven(ctx, attempt, model, _safe_row(ctx, attempt), notes)
    except video_api.VideoAPIError as exc:
        if not (clip or terminal):
            return _read_failed(ctx, attempt, model, exc, notes)
        notes.append(f"The bill was not refreshed: reading the job failed ({exc.code}).")
        if clip:
            return _done(ctx, attempt, model, clip, row, notes, origin)
        observed = None
    if terminal and (observed is None or observed[0]["status"] not in _TERMINAL):
        observed = terminal[:3]
    if observed is None or observed[0]["status"] not in _TERMINAL:
        status = observed[0]["status"] if observed else str(row.get("provider_job_status") or "pending")
        return _pending(ctx, attempt, model, status, _safe_row(ctx, attempt), notes, read=observed is not None)
    return _finish(ctx, route, attempt, observed, clock, notes, origin=origin, clip=clip)


def get_tools():
    def schema(name, description, properties, required):
        return {"name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required}}

    text, wait = {"type": "string"}, {"type": "integer", "minimum": 0, "maximum": _MAX_WAIT_SEC}
    return [
        ToolEntry(name="list_video_models", handler=_list_video_models, is_code_tool=False, safety_policy="skip",
                  schema=schema("list_video_models", "Connected text-to-video routes; no probe, order or default.",
                                {"model": text}, [])),
        ToolEntry(name="generate_video", handler=_generate_video, is_code_tool=False, safety_policy="check",
                  timeout_sec=_TOOL_SEC,
                  schema=schema("generate_video", "Paid text-to-video MP4 kept as a task file; each call is a new take. "
                                "model: from list_video_models. Pending, unsure or timed out: recover_video(), never "
                                "repeat. Deliver: send_video.", {
                                    "prompt": {"type": "string", "maxLength": _MAX_PROMPT}, "model": text,
                                    "duration": {"type": "integer", "minimum": 1}, "resolution": text,
                                    "aspect_ratio": text, "generate_audio": {"type": "boolean"}, "wait_sec": wait},
                                ["prompt", "model", "duration", "resolution", "aspect_ratio"])),
        ToolEntry(name="recover_video", handler=_recover_video, is_code_tool=False, safety_policy="check",
                  timeout_sec=_TOOL_SEC,
                  schema=schema("recover_video", "No request_id: list this task's video orders. With one: GET its "
                                "status and MP4; never resubmits.", {
                                    "request_id": text, "after_request_id": text,
                                    "refresh_price": {"type": "boolean"}, "wait_sec": wait}, [])),
    ]
