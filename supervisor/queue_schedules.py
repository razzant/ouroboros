"""Durable schedules, their projections and due occurrence dispatch.

Owns state/scheduled_tasks.json and turns a due schedule into a queued task,
skipping any whose previous run is still pending or running.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime
import json
import logging
import os
import pathlib
import threading
import uuid
from functools import partial
from typing import Any, Callable, Dict, Optional
from ouroboros import utils
from ouroboros.consciousness_authority import apply_consciousness_authority
from ouroboros.contracts.task_contract import build_task_contract, normalize_allowed_resources
from ouroboros.dialogue_provenance import presence_metadata_binding, presence_metadata_relation
from ouroboros.schedule_contract import RESERVED_TEMPLATE_FIELDS as RESERVED_TEMPLATE_FIELDS
from ouroboros.schedule_contract import WATCH_TRIGGER_KEYS as _WATCH_KEYS, without_place_carrier
from ouroboros.utils import atomic_write_json, in_worker_process, read_json_dict, utc_now_iso
from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
from supervisor import schedule_notes as notes
from supervisor.schedule_time import (
    decode_schedule_table, encode_schedule_table, firing_point,
    note_pass,
    parse_schedule_time as _parse_schedule_time,
    prune_consumed_once_records as _prune_consumed_once,
    retention_time,
    schedule_next_run as _schedule_next_run,  # noqa: F401 -- lifecycle writer seam
    table_identity,
)
from supervisor.schedule_view import decorate, finished, schedule_display_definition, schedule_lifecycle_status, told_end, withdrawal_restorable
from supervisor.schedule_view import needs_outcome_scan as _needs_outcome_scan

log = logging.getLogger(__name__)


def _queue():
    """The parent module, read at call time.

    The parent owns the rebindable module state and the members tests
    monkeypatch there; reading them through the module at each call keeps
    one binding, where a from-import would freeze the value this leaf saw
    at import time (the owner-approved D18/D33 mechanical exception).
    """
    from supervisor import queue

    return queue


# Per-thread holds keyed by the table's resolved lock path. Both transaction
# forms share the same sidecar; only the mixed form needs Q, taken first.
_SCHEDULE_TX_STATE = threading.local()
_AUTOMATIC = contextvars.ContextVar("schedule_automatic_acquisitions", default=False)
_SCHEDULE_LOCK_SUFFIX = ".lock"
_SCHEDULE_LOCK_TIMEOUT_SEC = 8.0
_SCHEDULE_LOCK_STALE_SEC = 30.0
# The owner-governed actions over an EXISTING row; creation and editing stay on
# the upsert/patch seams, so this set is exactly "what happens to a future dispatch".
SCHEDULE_ACTIONS: frozenset[str] = frozenset({"disable", "delete", "restore"})
# Fields the RUNTIME owns. A caller builds its record from a GET that may already
# be stale, so these are always taken from the row on disk instead of the payload.
_RUNTIME_OWNED_FIELDS: tuple[str, ...] = (
    "source", "skill", "created_at", "last_run_at", "last_task_id", "last_error",
    "last_outcome", "previous_run_open", "paused_at_retirement",
    # The occurrence protocol's host facts (supervisor/schedule_occurrence.py).
    "occurrence", "hold", "continuation_of", "delete_requested_at", "delete_requested_by", "delete_reason",
    "watch_state",  # what a watch's reader observed (supervisor/schedule_watch.py)
)
# Audit only lifecycle and assignment facts, never the private task template.
_AUDIT_ROW_KEYS: tuple[str, ...] = (
    "id", "name", "enabled", "source", "skill", "trigger", "timezone", "keep_awake", "until",
    "created_at", "updated_at", "last_run_at", "last_task_id", "completed_at", "paused_at_retirement",
    "next_run_at", "delete_requested_at", "delete_requested_by", "delete_reason", "writer_kind",
    "followup_relation", "followup_origin", "followup_hold", "followup_wait",
)
# ``manage_schedules`` is a model-facing tool.  Keep one page comfortably below
# the tool result cap even when a schedule table contains many rows or hostile
# (but valid) long strings.  The owner HTTP surface retains its own full rows.
_SCHEDULE_PAGE_DEFAULT = 12
_SCHEDULE_PAGE_MAX = 20
_SCHEDULE_FIELD_CHARS = 96
_SCHEDULE_OBJECTIVE_PREVIEW_CHARS = 200
# Keep the serialized model result below the 15k tool envelope while allowing
# the requested 20-row page to remain intact for ordinary lifecycle rows.
_QUEUE_SNAPSHOT_MAX_AGE_SEC = 300.0


class ScheduleStoreUnreadable(RuntimeError):
    """The durable schedule table exists but cannot be parsed.

    Every mutation refuses on this: rewriting the file from an empty document
    would silently erase every row the unreadable bytes still hold.
    """


class ScheduleLockTimeout(ScheduleStoreUnreadable, TimeoutError):
    """The table could not be reached within the lock bound; nothing was changed.

    Typed on both axes: a ``TimeoutError`` for the callers that already treat a
    missed lock as one, a ``ScheduleStoreUnreadable`` for the owner surfaces
    whose contract is "the state is unknown, the write was refused". ``reason``
    keeps the acquisition outcome: only ``contention`` is a temporary gap.
    """

    def __init__(self, message: str, *, reason: str = "unknown") -> None:
        super().__init__(message)
        self.reason = str(reason)


class ScheduleRefused(RuntimeError):
    """A typed refusal from a schedule write (an owner-facing status + message)."""

    def __init__(self, status: str, message: str, *, audit_receipt: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.status = str(status)
        self.message = str(message)
        self.audit_receipt = audit_receipt or {"audit": "not_written"}


def _scheduled_tasks_path(drive_root: pathlib.Path | None = None) -> pathlib.Path:
    return pathlib.Path(drive_root or _queue().DRIVE_ROOT) / _queue().SCHEDULED_TASKS_FILE


def _schedule_lock_key(lock_path: pathlib.Path) -> str:
    """Canonical per-table reentrancy key, including Windows case folding."""
    return os.path.normcase(os.path.realpath(str(lock_path)))


@contextlib.contextmanager
def automatic_acquisitions():
    """An automatic caller's Q-held schedule work: the off-loop scan/admission and the
    worker launch's final start. Under it every ``schedule_transaction`` tries the table
    once and runs its body under ``store.acquisition_budget(0)``, and ``control_guard``
    tries the origin's cancellation and launch locks once: confirmed contention defers
    that caller instead of every queue reader. Preparation between transactions keeps waits."""
    token = _AUTOMATIC.set(True)
    try:
        yield
    finally:
        _AUTOMATIC.reset(token)


def automatic() -> bool:
    return _AUTOMATIC.get()


@contextlib.contextmanager
def _schedule_phase(phase: str, **outcome):
    measure = getattr(_queue()._queue_lock, "measure_schedule_phase", None)
    with measure(phase, **outcome) if measure is not None else contextlib.nullcontext():
        yield


@contextlib.contextmanager
def schedule_table_transaction(drive_root: pathlib.Path | None = None, *, timeout_sec: float | None = None):
    """Serialize the durable table without acquiring the live queue lock.

    A nested edit of the same table rides the existing sidecar hold (including
    under a mixed transaction); a different root still acquires its own lock.
    """
    from ouroboros.store import acquisition_budget

    table = _scheduled_tasks_path(drive_root)
    lock_path = table.with_name(table.name + _SCHEDULE_LOCK_SUFFIX)
    key = _schedule_lock_key(lock_path)
    held = getattr(_SCHEDULE_TX_STATE, "held", None)
    if held is None:
        _SCHEDULE_TX_STATE.held = held = set()
    if key in held:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    outcome: Dict[str, Any] = {}
    timeout = (0.0 if automatic() else _SCHEDULE_LOCK_TIMEOUT_SEC) if timeout_sec is None else timeout_sec
    with _schedule_phase("sidecar_acquire"):
        fd = acquire_exclusive_file_lock(
            lock_path, timeout_sec=timeout, stale_sec=_SCHEDULE_LOCK_STALE_SEC,
            owner_aware_stale=True, outcome=outcome)
        if fd is None:
            raise ScheduleLockTimeout(f"Could not acquire schedule lock {lock_path} within {timeout:g}s",
                                      reason=outcome.get("reason", "unknown"))
    held.add(key)
    try:
        with acquisition_budget(0) if automatic() else contextlib.nullcontext():
            yield
    finally:
        held.remove(key)
        release_exclusive_file_lock(lock_path, fd)


@contextlib.contextmanager
def schedule_transaction(drive_root: pathlib.Path | None = None, *, timeout_sec: float | None = None):
    """Keep queue admission/dispatch decisions under Q then the table, never the reverse."""
    lock = _queue()._queue_lock
    if getattr(_SCHEDULE_TX_STATE, "held", None) and not lock._is_owned():
        raise RuntimeError("A schedule table transaction cannot acquire the queue lock")
    with lock, schedule_table_transaction(drive_root, timeout_sec=timeout_sec):
        yield


def list_scheduled_tasks(drive_root: pathlib.Path | None = None) -> Dict[str, Any]:
    """Return the persisted scheduled task table (a lenient READ projection)."""
    data = read_json_dict(_scheduled_tasks_path(drive_root)) or {}
    if not isinstance(data, dict):
        data = {}
    tasks = data.get("tasks")
    if not isinstance(tasks, list):
        data["tasks"] = []
    data.setdefault("schema_version", 1)
    return decode_schedule_table(data)


@_schedule_phase("table_read")
def load_schedule_store(drive_root: pathlib.Path | None = None) -> Dict[str, Any]:
    """The same table, read under the rule a WRITER and an OWNER SURFACE need.

    ``list_scheduled_tasks`` renders an unreadable file as an empty table. That
    is wrong for a writer — the next atomic write would replace real rows with
    that emptiness — and wrong for a reader too, because "no schedules" is a
    claim, while an unparseable file means the state is UNKNOWN.

    Only an ABSENT path is a legitimate empty table (a store yet to be created).
    Everything else that is not a readable object-of-rows raises, and the cases
    stay distinguishable in the message because they need different owner
    responses: nothing there, something there that is not a regular file, a file
    the process cannot read, and bytes that do not parse. A row that is not an
    object raises too — the writers used to filter those out and then write the
    filtered list back, which is how a mutation about ONE schedule silently
    dropped another.
    """
    from ouroboros.installation_stop import confirm_absent

    path = _scheduled_tasks_path(drive_root)
    try:
        # lstat, not exists(): a dangling symlink at the table's path IS present.
        try:
            path.lstat()
        except FileNotFoundError:
            confirm_absent(path)
            return {"schema_version": 1, "tasks": []}
    except OSError as exc:
        raise ScheduleStoreUnreadable(
            f"{path} cannot be examined ({exc}); it is not a readable schedule "
            "table and will not be rewritten") from exc
    if not path.is_file():
        raise ScheduleStoreUnreadable(
            f"{path} is not a regular file, so it is not a readable schedule "
            "table; refusing to rewrite it")
    try:
        # Read the bytes here instead of through the lenient reader: it answers
        # None for "could not open" and for "could not parse" alike, and those
        # are different owner problems (a permission/IO fault vs a corrupt file).
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ScheduleStoreUnreadable(
            f"{path} could not be read ({exc}); it is not a readable schedule "
            "table and will not be rewritten") from exc
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ScheduleStoreUnreadable(
            f"{path} is not a readable schedule table ({exc}); refusing to rewrite it") from exc
    if not isinstance(data, dict) or not isinstance(data.get("tasks", []), list):
        raise ScheduleStoreUnreadable(
            f"{path} is not a readable schedule table; refusing to rewrite it")
    rows = list(data.get("tasks", []))
    malformed = [index for index, row in enumerate(rows) if not isinstance(row, dict)]
    if malformed:
        raise ScheduleStoreUnreadable(
            f"{path} is not a readable schedule table: {len(malformed)} row(s) are "
            f"not objects (first at index {malformed[0]}); refusing to rewrite it, "
            "because a write would drop them without saying so")
    data.setdefault("schema_version", 1)
    data["tasks"] = rows
    return decode_schedule_table(data)


def _bounded_projection_text(value: Any, limit: int = _SCHEDULE_FIELD_CHARS) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _schedule_projection_row(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Project one durable row without exposing its unbounded task template."""
    row: Dict[str, Any] = {}
    # Keep only lifecycle facts useful to a model.  In particular, the durable
    # task template (including context/attachments) never crosses this seam.
    # ``last_error`` says why a row did not do its job (a note whose chat write
    # was not confirmed reads "consumed" otherwise); it is bounded like any text.
    projection_keys = (
        "id", "name", "enabled", "source", "skill", "trigger",
        "created_at", "last_run_at", "last_task_id", "last_error", "completed_at", "next_run_at",
    )
    for key in projection_keys:
        value = raw.get(key)
        if key == "trigger":
            trigger = value if isinstance(value, dict) else {}
            # Trigger fields are a closed, small shape.  Bound strings anyway so
            # a manually edited table cannot inflate a model-facing response.
            row[key] = {
                "type": _bounded_projection_text(trigger.get("type"), 32),
                **({"expr": _bounded_projection_text(trigger.get("expr"), _SCHEDULE_FIELD_CHARS)}
                   if trigger.get("expr") is not None else {}),
                **({"run_at": _bounded_projection_text(trigger.get("run_at"), _SCHEDULE_FIELD_CHARS)}
                   if trigger.get("run_at") is not None else {}),
                **({name: _bounded_projection_text(trigger[name], 128) if isinstance(trigger[name], str) else trigger[name]
                    for name in _WATCH_KEYS[1:] if name in trigger} if trigger.get("type") == "watch" else {}),
            }
        elif key in {"id", "last_task_id", "skill"}:
            # Identities are selectors, not display previews. Truncating one can
            # address a different record on a later action or evidence read.
            row[key] = str(value) if value is not None else None
        elif isinstance(value, bool) or isinstance(value, (int, float)) or value is None:
            row[key] = value
        else:
            row[key] = _bounded_projection_text(value)

    template_key = "notification" if raw.get("kind") in {"notify", "note"} else "task"
    template = raw.get(template_key) if isinstance(raw.get(template_key), dict) else {}
    objective_source = ""
    for candidate in (template.get("objective"), template.get("text"),
                      template.get("description"), raw.get("description"), raw.get("name")):
        if candidate is not None and str(candidate).strip():
            objective_source = str(candidate)
            break
    objective_truncated = len(objective_source) > _SCHEDULE_OBJECTIVE_PREVIEW_CHARS
    row["objective_preview"] = _bounded_projection_text(
        objective_source, _SCHEDULE_OBJECTIVE_PREVIEW_CHARS)
    # Keep both spellings during the contract migration: callers can discover
    # that the useful objective is only a preview without receiving ``task`` or
    # its potentially enormous context/attachments.
    row["objective_truncated"] = objective_truncated
    row["objective_preview_truncated"] = objective_truncated

    status = schedule_lifecycle_status(raw)
    row["status"] = status
    row["active"] = status == "active"
    row["consumed"] = status == "consumed"
    row["retained"] = status in {"consumed", "held", "delete_pending"}
    row["restorable"] = withdrawal_restorable(raw) or bool(
        raw.get("followup_hold") and raw.get("hold_persisted", True))
    row["delete_pending"] = status == "delete_pending"
    if row["delete_pending"]:
        row["delete_requested_at"] = _bounded_projection_text(raw.get("delete_requested_at"), 64)
    from supervisor.followup_policy import relation_kind, origin_of
    row["relation"] = relation_kind(raw)
    row["followup_origin"] = origin_of(raw)
    row["followup_hold"] = raw.get("followup_hold")
    row["followup_wait"] = raw.get("followup_wait", "")
    row["hold_persisted"] = raw.get("hold_persisted", bool(raw.get("followup_hold")))
    relation = raw.get("followup_relation") or {}
    row["billing_group"] = relation.get("billing_group")
    row["deadline_at"] = relation.get("deadline_at", "")
    # A due occurrence that WAITS (#1315): the typed reason is the fact; what to say
    # about it, if anything, is the mind's call.
    hold = raw.get("hold") if isinstance(raw.get("hold"), dict) else None
    if hold:
        row["waiting"] = {key: _bounded_projection_text(hold.get(key), 200) for key in ("reason", "detail", "since")}
    occurrence = raw.get("occurrence") if isinstance(raw.get("occurrence"), dict) else None
    if occurrence:
        row["occurrence"] = {key: str(occurrence.get(key) or "") for key in ("phase", "task_id", "due_at")}
    facts = decorate(raw, datetime.datetime.now(datetime.timezone.utc))
    for key in ("display_name", "kind", "timezone", "destination", "outcome", "previous_run_open", "waiting_detail",
                "withdrawal", "author", "requires_consciousness", "watch_status", "keeps_awake"):
        if key in facts:
            row[key] = facts[key]
    row.update({**told_end(raw), **{key: _bounded_projection_text(raw[key], 16)
                                    for key in ("own_time_wait", "own_time_observation") if raw.get(key)}})
    row["display_name"] = _bounded_projection_text(row["display_name"])
    return row


def presence_promise(binding: Any, row: Any) -> bool:
    """Whether ``row`` is a follow-up the exact nonempty Presence ``binding`` scheduled (#1589).

    The one ownership predicate behind a Presence caller's schedule reads, its context
    listing and its withdrawal: the binding carrier ``tools/followup.py`` copies by value
    onto the row's task template, the relation of the owner's related work included. An
    owner or skill row, a note, another binding and an empty or malformed carrier never
    match; objective text, room or writer kind decide nothing.
    """
    wanted = str(binding or "").strip()
    template = row.get("task") if isinstance(row, dict) else None
    return bool(wanted and isinstance(template, dict) and row.get("source") == "task_followup"
                and row.get("kind") not in {"notify", "note"}
                and presence_metadata_relation(template.get("metadata")) == wanted)


def presence_promise_store(data: Dict[str, Any], binding: Any) -> Dict[str, Any]:
    """The store narrowed to ``binding``'s own follow-ups, filtered BEFORE any page is cut."""
    return {**data, "tasks": [row for row in data.get("tasks") or [] if presence_promise(binding, row)]}


def schedule_tool_projection(
    data: Dict[str, Any], *, offset: int = 0, limit: int = _SCHEDULE_PAGE_DEFAULT,
    result_limit: int = 15_000,
) -> Dict[str, Any]:
    """Return a compact, bounded, paginated Activity/model schedule view.

    The persisted ``task`` template deliberately does not cross this boundary:
    context, attachments and metadata may be arbitrarily large.  Each row keeps
    a bounded objective preview and says whether it was truncated.  ``total``
    and ``next_offset`` make a partial page explicit to both the UI and a model.
    """
    source = data if isinstance(data, dict) else {}
    try:
        page_limit = max(1, min(_SCHEDULE_PAGE_MAX, int(limit)))
    except (TypeError, ValueError):
        page_limit = _SCHEDULE_PAGE_DEFAULT
    rows = [raw for raw in (source.get("tasks") or []) if isinstance(raw, dict)]
    total = len(rows)
    try:
        # Clamp an untrusted offset to the table so even a giant integer cannot
        # inflate the envelope while still making the page boundary explicit.
        page_offset = min(total, max(0, int(offset)))
    except (TypeError, ValueError):
        page_offset = 0
    schema_version = source.get("schema_version", 1)
    if not isinstance(schema_version, int):
        schema_version = 1
    page = rows[page_offset: page_offset + page_limit]
    projected = [_schedule_projection_row(raw) for raw in page]
    # Keep the complete envelope valid even when a caller asks for the maximum
    # page and the table contains unusually long (but valid) values.  The next
    # offset advances by the rows actually returned, so no row is hidden behind
    # a truncation boundary.
    while projected:
        out = {"schema_version": schema_version,
               "tasks": projected, "total": total, "offset": page_offset,
               "limit": page_limit,
               "next_offset": (page_offset + len(projected)
                                if page_offset + len(projected) < total else None)}
        encoded = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
        # The outer truncator counts characters. Use its actual authority, with
        # room for the tool envelope; complete JSON must survive that boundary.
        if len(encoded) <= max(1_000, int(result_limit) - 1_000):
            return out
        projected.pop()
    if page:
        raise ScheduleRefused(
            "projection_too_large",
            f"Schedule at offset {page_offset} exceeds the tool result limit. "
            "Read state/scheduled_tasks.json for its full identity; "
            f"the following row is at offset {page_offset + 1}.")
    return {"schema_version": schema_version, "tasks": [],
            "total": total, "offset": page_offset, "limit": page_limit,
            "next_offset": page_offset if page_offset < total else None}


def schedule_activity_projection(data: Dict[str, Any], *, agent_audience=None) -> Dict[str, Any]:
    """Return the full owner/UI schedule view with truthful lifecycle labels.

    The HTTP Activity surface needs its existing rows and does not share the
    model tool's result cap.  ``schedule_tool_projection`` is the bounded page
    used by ``manage_schedules``.
    """
    from supervisor.schedule_lifecycle import assignment_revision

    out = {key: value for key, value in (data or {}).items() if key != "discarded_preparations"}  # host cleanup only
    tasks = []
    for raw in out.get("tasks") or []:
        if not isinstance(raw, dict):
            continue
        row = decorate(raw, datetime.datetime.now(datetime.timezone.utc))
        row = schedule_display_definition(row, agent_audience=agent_audience)
        if revision := assignment_revision(raw):
            row["assignment_revision"] = revision
        projected = _schedule_projection_row(row)
        for key in ("status", "active", "consumed", "retained", "restorable", "relation", "followup_origin",
                    "followup_hold", "followup_wait", "hold_persisted", "billing_group", "deadline_at", "delete_pending"):
            row[key] = projected[key]
        tasks.append(row)
    out["tasks"] = tasks
    return out


@_schedule_phase("table_write")
def _write_scheduled_tasks(data: Dict[str, Any], drive_root: pathlib.Path | None = None, *, note_drafts=None) -> None:
    """Stamp the durable schema for out-of-process readers, not just readers that default it (CPL4-C7)."""
    data.setdefault("schema_version", 1)
    path = _scheduled_tasks_path(drive_root)
    if note_drafts:
        return notes.write(path, data, note_drafts, lambda: datetime.datetime.now(datetime.timezone.utc), drive_root or _queue().DRIVE_ROOT)
    if atomic_write_json(path, encode_schedule_table(data), trailing_newline=True) is False:
        raise OSError("scheduled task store write returned False")


def _audit_row(record: Dict[str, Any] | None) -> Dict[str, Any]:
    from ouroboros.consciousness_authority import schedule_author

    return {**{key: record[key] for key in _AUDIT_ROW_KEYS if key in record},
            "author": schedule_author(record)} if isinstance(record, dict) and record else {}


def _audit_schedule_mutation(*, drive_root: pathlib.Path, operation_id: str, phase: str,
                             actor: str, task_id: str, action: str, schedule_id: str,
                             reason: str, result: str, before: Dict[str, Any] | None = None,
                             after: Dict[str, Any] | None = None,
                             changed_fields: list[str] | None = None, outcome: Dict[str, Any] | None = None) -> bool:
    """Append one bounded schedule audit fact to the EXISTING events log.

    Two facts share an ``operation_id``: the INTENT, written before anything is
    mutated, and the OUTCOME. A failed intent write stops the mutation, so the
    log cannot end up behind a change it never announced; a failed outcome write
    is disclosed to the caller instead of rolled back, because the change is
    already durable and an automatic undo would be a second unaudited mutation.
    """
    event = {
        "ts": utc_now_iso(), "type": "schedule_mutation", "phase": str(phase),
        "operation_id": str(operation_id), "actor": str(actor or "unknown"),
        "task_id": str(task_id or ""), "action": str(action),
        "id": str(schedule_id), "schedule_id": str(schedule_id),
        "reason": str(reason), "result": str(result),
    }
    if changed_fields is not None:
        event["changed_fields"] = [str(key)[:64] for key in changed_fields[:16]]
    for key, row in (("before", before), ("after", after)):
        if row is not None:
            event[key] = _audit_row(row)
    try:
        return bool(utils.append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl", event,
                                       require_lock=True, ensure_record_boundary=True, outcome=outcome))
    except Exception:
        log.exception("schedule audit %s write failed for %s", phase, schedule_id)
        return False


def _rows_hold_schedule(rows: Any, schedule_id: str, task_id: str = "") -> bool:
    """Whether any queue row (a PENDING task or a RUNNING/snapshot wrapper) is its task."""
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        task = row.get("task") if isinstance(row.get("task"), dict) else row
        meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        if (schedule_id and str(meta.get("schedule_id") or "") == schedule_id) or (task_id and task.get("id") == task_id):
            return True
    return False


def _schedule_running_or_queued(schedule_id: str, drive_root: pathlib.Path | None = None, *, task_id: str = "") -> bool | None:
    """Whether a task this schedule already admitted is still pending or running.

    ``None`` means UNKNOWN, and it is load-bearing: PENDING/RUNNING are the
    SUPERVISOR process's live dicts, and ``manage_schedules`` runs in a worker
    process where those dicts are this process's own empty copies. Answering
    ``False`` from there would claim nothing is in flight — exactly the claim a
    lifecycle action must not make, since it governs future dispatch only.

    A worker therefore reads the durable queue snapshot instead. That file is
    rewritten on the transitions that change this answer (a scheduled admission,
    a dispatch, a task finishing), so it is the authoritative out-of-process
    record; when it is absent or unreadable the answer is unknown, not false.
    """
    if not (schedule_id or task_id):
        return False
    if not in_worker_process():
        return (_rows_hold_schedule(_queue().PENDING, schedule_id, task_id)
                or _rows_hold_schedule(_queue().RUNNING.values(), schedule_id, task_id))
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.task_status import queue_snapshot_observation
    snapshot = load_queue_document(drive_root or _queue().DRIVE_ROOT)
    if not isinstance(snapshot, dict):
        return None
    # ``read_json_dict`` intentionally returns ``{}``/None for malformed or
    # absent state.  Missing rows are not evidence of an empty queue.  Require
    # both arrays and a recent supervisor timestamp before answering False.
    pending = snapshot.get("pending")
    running = snapshot.get("running")
    if not isinstance(pending, list) or not isinstance(running, list):
        return None
    for row in (*pending, *running):
        if not isinstance(row, dict):
            return None
        # Snapshot rows are either direct task dicts (legacy fixtures) or the
        # supervisor wrapper with a ``task`` object.  A present but malformed
        # wrapper cannot prove that this schedule is absent from flight.
        if "task" in row and not isinstance(row.get("task"), dict):
            return None
        task = row.get("task") if isinstance(row.get("task"), dict) else row
        if (
            "metadata" in task
            and task.get("metadata") is not None
            and not isinstance(task.get("metadata"), dict)
        ):
            return None
    observation = queue_snapshot_observation(snapshot)
    if observation["age_sec"] is None or observation["age_sec"] > _QUEUE_SNAPSHOT_MAX_AGE_SEC:
        return None
    return (_rows_hold_schedule(snapshot.get("pending"), schedule_id, task_id)
            or _rows_hold_schedule(snapshot.get("running"), schedule_id, task_id))


def _task_from_schedule(record: Dict[str, Any], *, task_id: str = "") -> Dict[str, Any]:
    from supervisor.followup_policy import bind_task, followup_definition, normalize_template, schedule_opening_text
    from supervisor.schedule_notes import is_note
    if is_note(record):  # a note is shown as written, never re-read as a model task's objective
        raise ValueError("a kind=notify row is a note, not a task template")
    template = normalize_template(record)
    from ouroboros.task_results import new_task_id

    task_id = task_id or new_task_id()
    # Membership, not truthiness: a template's explicit chat 0 is its hidden partition.
    has_chat = template.get("chat_id") not in (None, "")
    from supervisor.state import control_value

    known, owner_chat_id = (True, None) if has_chat else control_value(_queue().load_state(), "owner_chat_id")
    if not known:
        owner_chat_id = None
    session_id = str(template.get("session_id") or f"schedule-{record.get('id') or task_id}")
    raw_metadata = template["metadata"]
    # normalize_template already stripped the reserved metadata; this copy belongs to the occurrence.
    metadata = without_place_carrier(record, dict(raw_metadata))
    followup = followup_definition(record)
    text = schedule_opening_text(record, template, skip_blank=followup)
    label = template.get("description")
    task = {
        "id": task_id,
        "type": "task",
        "text": text,
        "description": str(label) if label and (not followup or str(label).strip()) else text,
        "chat_id": template.get("chat_id") if has_chat else owner_chat_id,
        "priority": int(template["priority"]) if str(template.get("priority") or "").strip().lstrip("-").isdigit() else None,
        "root_task_id": task_id,
        "session_id": session_id,
        "actor_id": "scheduler",
        "delegation_role": "root",
        "metadata": metadata,
    }
    for key in ("attachments", "context", "expected_output", "constraints", "deadline_at", "project_id"):
        if key in template:
            task[key] = template[key]
    from ouroboros.settings_scales import EFFORT_SCALE

    # The explicit start the upsert checked; a hand-edited unknown tier keeps the default.
    if template.get("reasoning_effort") in EFFORT_SCALE:
        task["reasoning_effort"] = template["reasoning_effort"]
    allowed_resources = normalize_allowed_resources(template.get("allowed_resources") or metadata.get("allowed_resources") or {})
    if allowed_resources:
        task["allowed_resources"] = allowed_resources
    existing_contract = template.get("task_contract") if isinstance(template.get("task_contract"), dict) else {}
    if existing_contract:
        task["task_contract"] = existing_contract
    bind_task(_queue().DRIVE_ROOT, task, record)
    # Keep the legacy top-level override for other schedules. A related task is already narrowed.
    if existing_contract and task.get("deadline_at"):
        existing_contract["deadline_at"] = task["deadline_at"]
    from ouroboros.consciousness_authority import stamp_scheduled_work
    stamp_scheduled_work(task, record, raw_metadata)
    task["task_contract"] = build_task_contract(apply_consciousness_authority(task))
    task["task_contract"].pop("context_requires_development", None)  # start_task's answer alone, no template's
    if followup:
        task["objective"] = task["task_contract"]["objective"]
        if not str(template.get("text") or "").strip():  # a legacy objective can live only in the saved contract
            task["text"] = task["objective"] or text
    # A saved name is authored; a placeholder instead coins a name from the effective request.
    from ouroboros.project_naming import admission_names
    from supervisor.schedule_view import authored_name

    title, coined = admission_names({"title": authored_name(record)}, task.get("objective") or task["description"])
    task.update({key: value for key, value in (("title", title), ("suggested_name", coined)) if value})
    workspace = task["task_contract"]["workspace"]
    if presence_metadata_binding(metadata) is not None and workspace["root"]:
        task.update(
            workspace_root=workspace["root"], workspace_mode=workspace["mode"],
            memory_mode="shared",
        )
    from supervisor.schedule_lifecycle import materialize_assignment_history
    task["metadata"].update(schedule_id=str(record.get("id") or ""), schedule_name=str(record.get("name") or ""),
                            schedule_trigger=dict(record.get("trigger") or {}), task_contract=task["task_contract"])
    materialize_assignment_history(record, task, drive_root=_queue().DRIVE_ROOT)
    if allowed_resources:
        task["metadata"]["allowed_resources"] = allowed_resources
    if task.get("deadline_at"):
        task["metadata"]["deadline_at"] = task.get("deadline_at")
    task["metadata"].setdefault("source", "scheduled_task")
    return task


def _scan_outcomes(root, snapshot, *, reads=None, recover=None):
    """Project signed outcomes; remove proven-terminal rows from the pending binding recovery.

    A body already prepared for another row's binding or retention is still owed.
    Missing, unsigned and failed reads keep their original binding treatment.
    """
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES
    from supervisor.task_ownership import TaskOwnershipRead
    from supervisor.schedule_view import project_last_outcome

    reads = reads if reads is not None else TaskOwnershipRead(root)
    recover = recover if recover is not None else {}
    observed, by_task = {}, {}
    rows = snapshot.get("tasks") or []
    for i, row in enumerate(rows):
        if (i in recover or _needs_outcome_scan(row)) and (tid := str(row["last_task_id"])) not in reads.errors:
            by_task.setdefault(tid, []).append(i)
    for tid, indices in by_task.items():
        mandatory = tid in reads.rows
        bindings = [i for i in indices if i in recover]
        try:
            with acquisition_budget(0):
                result, stamp = ((reads.prepared(tid), reads.stamps[tid]) if mandatory or bindings else
                                 load_task_result(root, tid, strict=True, signed=True))
        except Exception:
            log.debug("schedule result %s not observed this pass", tid, exc_info=True)
            continue
        if stamp is None or not result or result.get("status") not in SETTLED_STATUSES:
            continue
        for i in bindings:
            recover.pop(i)
        if bindings and not mandatory:
            del reads.rows[tid], reads.stamps[tid]
        for i in indices:
            row = rows[i]
            if _needs_outcome_scan(row):
                try:
                    observed[str(row.get("id") or "")] = project_last_outcome(row, result), stamp
                except Exception:
                    log.debug("schedule result %s not observed this pass", tid, exc_info=True)
    return observed


def _pass_candidates(rows, views, reads, outcomes, now):
    """Select possible effects; a sleeping claim only suppresses its own occurrence duty."""
    from supervisor.followup_policy import restriction_change
    from supervisor.schedule_lifecycle import needs_skill_adoption
    from supervisor.schedule_occurrence import binding_task_id, sleeping_claim_id

    candidates, sleeping = {}, set()
    for index, row in enumerate(rows):
        view = views.get(index)
        occurrence = isinstance(row.get("occurrence"), dict)
        asleep = sleeping_claim_id(row, reads, now) if occurrence else ""
        transition = needs_skill_adoption(row) or (occurrence and not asleep)
        timing = firing_point(row, now) if view is not None and not (transition or view.get("busy")) else None
        # A pending row and signed receipt can authorize repair even after disable.
        if (transition or row.get("previous_run_open") or str(row.get("id") or "") in outcomes or timing is not None
                or (view is not None and (restriction_change(row, view)[1]
                    or (reads.rows.get(binding_task_id(row)) or {}).get("status") == "scheduled"))):
            candidates[index] = timing
        elif asleep:
            sleeping.add(asleep)
    return candidates, sleeping


def _remove_withdrawn(data, root, cutoff_epoch, *, reads=None, rows=None):
    """Stage audited removals only after retention and settled work permit them.

    The caller records outcomes after its durable table write. Age is checked
    first: recent withdrawals never pay a receipt or settlement read for GC.
    """
    from supervisor.schedule_occurrence import owed, deletion_settled

    removals = []
    for record in list(data["tasks"] if rows is None else rows):
        at = _parse_schedule_time(record.get("delete_requested_at"), datetime.timezone.utc)
        if at is None or at.timestamp() >= cutoff_epoch:
            continue
        if (isinstance(record.get("occurrence"), dict) or owed(record, drive_root=root, reads=reads) is not False
                or not deletion_settled(record, drive_root=root, reads=reads)):
            continue
        audit = dict(drive_root=root, operation_id=uuid.uuid4().hex[:12], actor="host", task_id="",
                     action="remove", schedule_id=str(record.get("id") or ""), reason="withdrawal_retention_elapsed")
        if not _audit_schedule_mutation(phase="intent", result="intended", before=record, **audit):
            continue
        data["tasks"].remove(record)
        removals.append((record, audit))
    return removals


def own_time_waits(record: Dict[str, Any], root, reading: Optional[Dict[str, bool]] = None, *,
                   accepted_own: Optional[bool] = None) -> bool:
    """Keep a fresh firing due if its work is gated by own time. Republication uses its frozen receipt.

    First looks share one switch read; the note/admission boundary rechecks it.
    """
    from ouroboros.consciousness_authority import schedule_requires_own_time
    from supervisor.consciousness_carriers import own_time_enabled

    if not (schedule_requires_own_time(record) if accepted_own is None else accepted_own):
        return False
    if reading is None:
        return not own_time_enabled(root)
    if "on" not in reading:
        reading["on"] = own_time_enabled(root)
    return not reading["on"]


def check_scheduled_tasks(*, stop: Callable[[], bool] | None = None) -> None:
    """Admit due cron/once schedules through the occurrence protocol.

    The off-loop duty confirms quiet passes without Q. Mixed passes check the
    selected rows and current controls before effects; prepared task bodies
    still need their stamps. Notes are consumed here, then shown off-lock.
    Occurrences prepare resources/billing off-lock and admit separately under
    both locks. Confirmed contention defers; unreadable authority stays unknown."""
    from ouroboros.retention import age_cutoff, get_gc_retention_days
    from supervisor import schedule_occurrence as occurrences
    from supervisor.followup_policy import confirm_policy_result, control_guard, scan_policy, refresh_policy
    from supervisor.schedule_lifecycle import _adopt_stored_row
    from supervisor.task_ownership import TaskOwnershipRead

    if stop is not None and stop():
        return
    root = _queue().DRIVE_ROOT
    # Read identity first: a write during preparation invalidates the whole selection, even skipped rows.
    path = _scheduled_tasks_path(root)
    identity = table_identity(path)
    try:
        snapshot = load_schedule_store(root)
    except ScheduleStoreUnreadable:
        log.error("Scheduled task store is unreadable; skipping this scheduler pass")
        return
    policy_reads = TaskOwnershipRead(root)
    scanned_at = datetime.datetime.now(datetime.timezone.utc)
    views, observe_legacy, recover = scan_policy(root, snapshot, read_result=policy_reads.prepared, now=scanned_at)
    retention_clock = scanned_at.timestamp()
    cutoff = age_cutoff(get_gc_retention_days(), now=retention_clock)
    retention_sec = retention_clock - cutoff
    rows = snapshot["tasks"]
    aged = {i for i, row in enumerate(rows) if (at := _parse_schedule_time(
        retention_time(row), datetime.timezone.utc)) is not None and at.timestamp() <= cutoff}
    recovery_views = {i: views.pop(i) for i in recover - aged}
    reads = occurrences.prepare_receipts([rows[i] for i in views.keys() | aged], drive_root=root)
    outcomes = _scan_outcomes(root, snapshot, reads=reads, recover=recovery_views)
    views.update(recovery_views)
    relations = occurrences.prepare_relations([rows[i] for i in sorted(views.keys() | aged)], reads)
    candidates, sleeping = _pass_candidates(rows, views, reads, outcomes, scanned_at)
    if not candidates and not aged:
        with schedule_table_transaction(root):
            if ((stop is not None and stop()) or table_identity(path) != identity
                    or occurrences.observed_signatures(root, sleeping)):
                return
        note_pass(root, snapshot, identity, retention_sec, min(scanned_at, datetime.datetime.now(datetime.timezone.utc)),
                  observe_legacy=observe_legacy)
        occurrences.retain_deferred(rows)
        occurrences.release_discarded_preparations(root, snapshot, stop=stop)
        return

    claims, note_drafts, fresh_rollbacks = [], [], {}
    rollback_key = occurrences._DISCARDED_PREPARATIONS
    old_rollbacks = snapshot.get(rollback_key)
    own_reading: Dict[str, bool] = {}  # one switch reading for this pass's first look
    read_policy_result = partial(confirm_policy_result, policy_reads)
    with schedule_transaction(root):
        if (stop is not None and stop()) or table_identity(path) != identity:
            return
        try:
            data = load_schedule_store(root)
        except ScheduleStoreUnreadable:
            log.error("Scheduled task store is unreadable; skipping this scheduler pass")
            return
        changed, wake_cutoff = False, scanned_at  # an unselected neighbour may become due during the pass
        current = data["tasks"]
        if (data.get("followup_restart") != snapshot.get("followup_restart") or
                any(i >= len(current) or current[i] != rows[i] for i in candidates.keys() | aged)):
            return  # file identity is a wake, not authority to use changed rows
        signatures = occurrences.observed_signatures(root, sleeping | {p["task_id"] for p, _ in outcomes.values()})
        for index, timing in candidates.items():
            record = current[index]
            rid = str(record.get("id") or "")
            outcome, stamp = outcomes.get(rid, (None, None))
            if (signatures is not None and outcome and record.get("last_task_id") == outcome["task_id"]
                    and _needs_outcome_scan(record)
                    and signatures.get(outcome["task_id"]) == stamp):
                record["last_outcome"] = outcome
                changed = True
            previous_open = record.get("previous_run_open")
            previous_tid = previous_open.get("task_id") if isinstance(previous_open, dict) else None
            if previous_tid and _schedule_running_or_queued("", root, task_id=previous_tid) is False:
                record.pop("previous_run_open", None)
                changed = True
            try:
                adoption = _adopt_stored_row(root, data, record)
            except ScheduleRefused:
                continue
            if index not in views:
                continue
            try:
                with control_guard(root, record):
                    if occurrences.repair_followup_binding(record, reads=reads, relations=relations):
                        policy_reads.stamps.pop(occurrences.binding_task_id(record), None)  # our new receipt
                    view = refresh_policy(root, data, record, read_result=read_policy_result)
            except Exception as exc:
                if not isinstance(exc, occurrences.ReceiptChanged) and not occurrences.contention(exc):
                    log.exception("Follow-up policy persistence unavailable")
                continue
            if view.get("busy"):
                continue
            if (in_flight := isinstance(record.get("occurrence"), dict)):
                # Reconcile accepted work even on a disabled row: edits are future-only.
                if occurrences.holding(record, datetime.datetime.now(datetime.timezone.utc)):
                    continue
                try:
                    verdict, stored = occurrences.reconcile(record, reads=reads)
                except Exception as exc:
                    if occurrences.contention(exc):
                        continue
                    raise
                if verdict == "prepare" and own_time_waits(record, root, own_reading):
                    continue  # an unadmitted own claim is neither prepared nor rewritten while own time is off
                changed = changed or verdict not in {"live", "retry"}
                if verdict == "reconsider":
                    tid = str(record["occurrence"].get("task_id"))
                    occurrences.discard_claim(record, store=data)  # save any owned preparation's rollback address with the discard
                    if isinstance(obligations := data.get(rollback_key), dict) and (token := obligations.get(tid)) and (
                            not isinstance(old_rollbacks, dict) or old_rollbacks.get(tid) != token):
                        fresh_rollbacks[tid] = token
                elif verdict == "settled":
                    occurrences.settle(record)
                elif verdict in {"prepare", "republish"}:
                    claims.append(occurrences.view(record, stored))
                    continue
                else:
                    continue
            wake_cutoff = min(wake_cutoff, selected_at := datetime.datetime.now(datetime.timezone.utc))
            if adoption or in_flight or (timing is not None and (selected_at < scanned_at or "next_run_at" in timing[2] or record.get("until"))):
                timing = firing_point(record, selected_at)
            if timing is None:
                continue
            due_at, now, edits = timing
            schedule_id = rid.strip()
            if not schedule_id:
                schedule_id = record["id"] = uuid.uuid4().hex[:8]
                changed = True
            if edits:
                record.update(edits)
                changed = True
            if not due_at:
                continue
            running = _schedule_running_or_queued(schedule_id, root)
            if running is not False:
                previous = str(record.get("last_task_id") or "")
                if (running is True and previous and previous != previous_tid
                        and _schedule_running_or_queued("", root, task_id=previous) is True):
                    record["previous_run_open"] = {"task_id": previous, "since": utc_now_iso()}
                    changed = True
                continue  # unknown queue state never licenses a duplicate firing
            if view.get("hold") or view["wait"] or record.get("followup_hold"):
                continue
            if own_time_waits(record, root, own_reading):
                continue  # the mind's own schedule stays due, unconsumed, until the switch is on again
            is_note = notes.is_note(record)
            # Unlike a claim, consuming a note has no later admission fence.
            with control_guard(root, record) if is_note else contextlib.nullcontext():
                if is_note:
                    view = refresh_policy(root, data, record, read_result=read_policy_result)
                    if view.get("hold") or view["wait"] or record.get("followup_hold") or own_time_waits(record, root):
                        continue
                wake_cutoff = min(wake_cutoff, applied := datetime.datetime.now(datetime.timezone.utc))
                if (applied < selected_at and (occurrences.holding(record, applied)
                        or _parse_schedule_time(due_at, now.tzinfo).timestamp() > applied.timestamp())):
                    continue  # a backward step neither mints a claim nor consumes a reminder
                if is_note:
                    if draft := notes.consume(record, due_at, applied.astimezone(now.tzinfo)):
                        note_drafts.append(draft)
                else:
                    claims.append(occurrences.claim(record, due_at))
                    changed = True
        # Retention sees durable one-shot receipts, including any settled in this pass.
        retention_rows = [current[i] for i in sorted(candidates.keys() | aged)]
        removals = _remove_withdrawn(data, root, cutoff, reads=reads, rows=retention_rows)
        kept, pruned = _prune_consumed_once(retention_rows, cutoff,
            work_settled=lambda row: occurrences.deletion_settled(row, drive_root=root, reads=reads))
        if pruned:
            removed = {id(row) for row in retention_rows} - {id(row) for row in kept}
            data["tasks"], changed = [row for row in current if id(row) not in removed], True
        if changed or removals or note_drafts:
            if _write_scheduled_tasks(data, **({"note_drafts": note_drafts} if note_drafts else {})) is False:
                return
            for before, audit in removals:
                if not _audit_schedule_mutation(phase="outcome", result="removed", before=before, **audit):
                    log.error("schedule %s removed but its audit outcome is incomplete", before.get("id"))
        identity = table_identity(path)  # the exact version decided here; a later writer wakes the duty
    if signatures is None or sleeping.isdisjoint(signatures):  # busy keeps the observation wake; new receipt replans now
        note_pass(root, data, identity, retention_sec, min(wake_cutoff, datetime.datetime.now(datetime.timezone.utc)), observe_legacy=observe_legacy)
    notes.deliver([draft.note for draft in note_drafts if draft.note], root)
    if changed or removals or note_drafts:
        _queue().persist_queue_snapshot(reason="scheduled_tasks")  # a refresh, not the admission barrier below
    occurrences.retain_deferred(data.get("tasks") or [])
    if fresh_rollbacks:
        occurrences.release_discarded_preparations(root, {rollback_key: fresh_rollbacks}, stop=stop)
    prepared = []
    for claimed in claims:
        if stop is not None and stop():
            return  # the claims stay durable: a later generation prepares the same identities
        prepared.append(occurrences.prepare(claimed))
    if prepared:
        occurrences.admit(prepared, stop=stop)
    occurrences.release_discarded_preparations(root, snapshot, stop=stop)
