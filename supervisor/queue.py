"""Supervisor task queue, persistence, timeouts, and evolution scheduling."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
import os
import pathlib
import queue as _stdqueue  # noqa: F401 — re-exported for the test suite's reap-queue isolation
import threading
import time  # noqa: F401 -- facade name tests read (queue.time)
import uuid
from time import monotonic as _monotonic
from typing import Any, Callable, Dict, List, Optional, Tuple

from supervisor.loop_load import MeasuredRLock
from supervisor.state import (
    load_state,
    append_jsonl,  # noqa: F401 -- queue_snapshot leaf reads it via the _queue() handle
    atomic_write_text,  # noqa: F401 -- queue_snapshot leaf reads it via the _queue() handle
    budget_remaining,
    reconstruct_task_cost as reconstruct_task_cost,
)
from supervisor.message_bus import (
    coerce_chat_identity,  # noqa: F401 -- queue_timeouts leaf reads it via the _queue() handle
    notification_chat_route,
    send_with_budget,
)
from ouroboros.config import (
    DATA_DIR,
    FINALIZATION_GRACE_DEFAULT_SEC,
    get_finalization_grace_sec,
    get_task_abs_ceiling_sec,  # noqa: F401 -- queue_timeouts leaf reads it via the _queue() handle
    get_task_idle_timeout_sec,  # noqa: F401 -- queue_timeouts leaf reads it via the _queue() handle
)
from ouroboros.consciousness_authority import apply_consciousness_authority, is_consciousness_origin
from ouroboros.contracts.task_contract import attach_task_contract, build_task_contract, normalize_allowed_resources  # noqa: F401
from ouroboros.schedule_contract import RESERVED_TEMPLATE_FIELDS, schedule_slug  # noqa: F401
from ouroboros.host_notice import fixed_source, with_notice
from ouroboros.launch_roots import packaged_body
from ouroboros.outcomes import terminal_outcome_axes
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso  # noqa: F401
from supervisor.evolution_lifecycle import (  # noqa: F401 -- public queue API and lazy scheduler dependencies
    PACKAGED_BLOCK,
    _deliver_pending_owner_report,
    _read_evolution_campaign,
    begin_evolution_transaction,
    build_evolution_task_text,
    disable_evolution_authority,
    disable_evolution_projection,
    deliver_pending_owner_report,
    enqueue_evolution_task_if_needed,
    evolution_block_reason,
    notify_owner_cycle_outcome,
    pause_evolution_campaign,
    start_evolution_campaign,  # noqa: F401 -- historical queue API re-export
)
from supervisor.task_lifecycle import (  # noqa: F401 -- public queue API re-exports
    BUDGET_ROOT_FENCES, apply_budget_root_admission_fence, cancel_task_by_id,
    clear_acceptance_fence_for_root,
    resume_budget_paused_task, restore_queue_fences, transition_acceptance_fence,
)
log = logging.getLogger(__name__)


DRIVE_ROOT: pathlib.Path = pathlib.Path(DATA_DIR)
# The queue snapshot path has ONE authority (MIGRATION row 1030, D18): this
# module. init() rebinds it per drive root; the queue_snapshot leaf reads it
# through the _queue() handle.
QUEUE_SNAPSHOT_PATH: pathlib.Path = DRIVE_ROOT / "state" / "queue_snapshot.json"
HEARTBEAT_STALE_SEC: int = 120
QUEUE_MAX_RETRIES: int = 1
FINALIZATION_GRACE_SEC: int = FINALIZATION_GRACE_DEFAULT_SEC
SCHEDULED_TASKS_FILE = pathlib.Path("state") / "scheduled_tasks.json"


# Whether THIS process owns the supervisor's live maps (``init`` ran): a process that merely
# imports the module sees empty maps, which prove nothing (``task_settlement_liveness``).
# OWNER_PID names that process: a child forked after ``init`` inherits INITIALIZED, not the pid.
INITIALIZED = False
OWNER_PID: Optional[int] = None
QUEUE_PUBLICATION = None  # (path, encoded documents, snapshot generation) of the last successful publication.


def owns_live_queue(drive_root: Any) -> bool:
    """Whether THIS process holds the live queue of ``drive_root``: a process fact, never an
    actor's flag. A worker never does (its maps are empty or a forked copy), so it asks over the
    bus, where only the current RUNNING attempt may open a fence (#1183)."""
    from ouroboros.utils import in_worker_process

    if in_worker_process() or not INITIALIZED or OWNER_PID != os.getpid():
        return False  # a worker, never initialized here, or a child forked with a copy of the maps
    try:
        return pathlib.Path(DRIVE_ROOT).resolve() == pathlib.Path(drive_root).resolve()
    except (OSError, TypeError, ValueError):
        return False


def init(drive_root: pathlib.Path, *, restore_owed: bool = False) -> None:
    global DRIVE_ROOT, FINALIZATION_GRACE_SEC, INITIALIZED, OWNER_PID, QUEUE_SNAPSHOT_PATH, QUEUE_PUBLICATION
    from supervisor.queue_publication import reset as reset_publication
    from supervisor.queue_snapshot import RESTORE_PUBLICATION, RESTORE_RETURN_BASIS, owe_restore

    same_queue = owns_live_queue(drive_root)  # read before this call rebinds the queue
    # A latch the owner's Pause set before this process's first init, over this data, is still that command (#5136).
    first = not INITIALIZED and pathlib.Path(DRIVE_ROOT).absolute() == pathlib.Path(drive_root).absolute()
    QUEUE_PUBLICATION = None
    reset_publication()  # nothing marked or published by this generation, no tick publisher yet
    with _queue_lock:
        if same_queue and PENDING:
            # Restore returns early over a live PENDING and never rereads the saved latches, so this
            # process's own latches and its debt to reread unreadable saved pauses stay as they are.
            for key in PRIOR_DIRECT_ROOTS.keys() - {"retry_pausing_envelopes", RESTORE_PUBLICATION, RESTORE_RETURN_BASIS}:
                del PRIOR_DIRECT_ROOTS[key]
        else:
            if not first:
                BUDGET_ROOT_FENCES.clear()
            PRIOR_DIRECT_ROOTS.clear()
        DRIVE_ROOT, QUEUE_SNAPSHOT_PATH = drive_root, drive_root / "state" / "queue_snapshot.json"
        if restore_owed:  # a boot that restores: nothing accepted before its restore replaces the saved queue
            owe_restore(QUEUE_SNAPSHOT_PATH)
        INITIALIZED, OWNER_PID = True, os.getpid()
    FINALIZATION_GRACE_SEC = get_finalization_grace_sec()
    # A previous process's direct-chat turns must not outlive it in the roster:
    # the roster is taken over here and handed to snapshot restore, which fences
    # them like any other row the stop caught and removes the fragment once what it
    # decided is on disk (a stop, a failed write or an unread turn leaves it, #5136).
    # Durable direct rows of an ENDED server process that the roster never listed
    # (a crash before its tick rewrote the fragment) join the same handover, so no
    # direct result outlives the process that ran it.
    from supervisor.direct_roots import adopt_orphaned_direct_results, take_direct_roots

    adopted = adopt_orphaned_direct_results(drive_root, take_direct_roots(drive_root))
    with _queue_lock:
        PRIOR_DIRECT_ROOTS.update(adopted)


def refresh_timeouts_from_settings(settings: dict) -> None:
    """Hot-reload the active liveness settings."""
    global FINALIZATION_GRACE_SEC
    FINALIZATION_GRACE_SEC = get_finalization_grace_sec(settings)


# The previous process's direct-chat roots, taken from `state/direct_roots.json`
# by init above and consumed once by snapshot restore. A process-local handover
# of the SAME fragment, never a second store.
PRIOR_DIRECT_ROOTS: Dict[str, Any] = {}

# Set by workers.init_queue_refs().
PENDING: List[Dict[str, Any]] = []
RUNNING: Dict[str, Dict[str, Any]] = {}
QUEUE_SEQ_COUNTER_REF: Dict[str, int] = {"value": 0}
ACCEPTANCE_FENCES: Dict[str, Dict[str, Any]] = {}
ADMISSION_RESERVATIONS: Dict[str, str] = {}
# This generation's returning stop (planned or owner Restart) that copied PENDING for its
# returns, under Q (``name_queue_returns``). The off-loop schedule duty reads it under Q before its final
# enqueue: an admission after that copy would boot held (a planned stop's late step names only what came before it).
# Only that door ends it: its exit (a new process starts open) or ``reopen_queue_returns``, never a rebind in this
# process (``init_queue_refs``: a startup Restart may name its list before the first bind).
RETURNS_NAMED: Dict[str, str] = {}
# This generation's durable host admissions between their append and their outcome, by token: ``writing`` while their
# row is published outside Q, ``missed`` once a returning stop took its list without them (``enqueue_with_admission_receipt``).
# Its own condition, never Q: a returning stop waits on it outside Q (``settle_durable_admissions``); a capture reads it
# under Q through that condition, Q first (``queue_publication.admission_saved``).
DURABLE_ADMISSIONS: Dict[str, str] = {}
_UPDATE_RETURN_ADMISSION = "_update_return_admission"  # one held row's in-process right to finish saving, not dispatch
# Under Q: a required host admission whose receipt was written but read back unknown, by its hold's token (its row's id
# beside it). Its exact receipt is read again off Q (``release_read_receipts``); only its own accepted receipt ends
# that hold, never while a returning stop's list stands (``_returns_stand``): held when it was taken, a row stays held
# until that stop exits, or gives up and this generation reads its receipt again.
UNREAD_RECEIPTS: Dict[str, str] = {}
# Under Q: a durable admission's row withdrawn from PENDING while the saved queue that leaves it out is unconfirmed, by
# task id (its token beside it), from that removal to the hold that confirms it or queues the row again (``taken_out``).
WITHDRAWING: Dict[str, str] = {}
_DURABLE_SETTLED = threading.Condition()
_SETTLE_UNTIL: List[float] = [0.0]  # the monotonic end of the current stop's one wait for them, its later list's too

# Guards PENDING/RUNNING mutations across main loop, direct chat, watchdog. An RLock that
# times its outermost waits and holds for the per-minute supervisor_load row.
_queue_lock = MeasuredRLock()


class QueueReturnCut(list):
    """The rows the door could actually see, and whether the saved queue still owed rows then."""

    def __init__(self, rows, *, visible=None):
        from supervisor.queue_snapshot import return_selection_during_restore

        super().__init__(rows)
        self.visible = frozenset(str(task.get("id") or "") for task in (self if visible is None else visible)
                                 if isinstance(task, dict) and task.get("id"))
        self.incomplete = return_selection_during_restore()


def name_queue_returns(pending: Optional[List[Dict[str, Any]]] = None, door: str = "", *,
                       update_return_id: str = "") -> List[Dict[str, Any]]:
    """Copy the queue a returning stop names, once the durable admissions already writing settled
    (``settle_durable_admissions``), in ONE Q step that also leaves the rest out of it (``close_durable_admissions``).
    ``pending`` None copies this queue's own rows (the owner's Restart: a startup door's context carries none).
    Both Restart doors name their ``door`` here, closing automatic admission (``RETURNS_NAMED``): the owner's takes
    this one list, after its grace began. The managed update names none and may have no grace. It and the planned
    Restart name later work once more (``restart_retention.name_late_returns``) within what remains of the same wait."""
    if door and (pending is None or pending is PENDING):
        from supervisor.conversation_lane import queue_unstarted_turns

        queue_unstarted_turns()
    settle_durable_admissions()
    with _queue_lock:
        close_durable_admissions(update_return_id=update_return_id)
        if door:
            RETURNS_NAMED["door"] = door
        return QueueReturnCut(PENDING if pending is None else pending)


def settle_durable_admissions(*, late: bool = False) -> bool:
    """Before a returning stop takes its list, outside Q: wait for the durable admissions already writing when it
    starts, a finite set (one that starts meanwhile is not waited for, and the list leaves it out), to reach their
    outcome. One wait per stop: at most ``STOP_ADMISSION_DRAIN_SEC``, never past the grace a stop door already began
    (``owned_shutdown.stop_deadline``); the stop's later list (``late``, ``restart_retention.name_late_returns``)
    gets only what remains of it. Never under Q (Q spans memory only), never once a Panic owns termination. True
    when none of that set still writes."""
    from ouroboros.owned_shutdown import stop_deadline
    from ouroboros.runtime_limits import STOP_ADMISSION_DRAIN_SEC
    from ouroboros.server_control import panic_termination_requested

    if _queue_lock._is_owned():
        log.error("A returning stop takes its list under Q; durable admissions still writing miss it")
        return False
    grace = stop_deadline()
    if not late:
        _SETTLE_UNTIL[0] = _monotonic() + STOP_ADMISSION_DRAIN_SEC
    if grace is not None:
        _SETTLE_UNTIL[0] = min(_SETTLE_UNTIL[0], grace)
    deadline = _SETTLE_UNTIL[0]
    with _DURABLE_SETTLED:
        writing = [token for token, state in DURABLE_ADMISSIONS.items() if state == "writing"]
        while any(DURABLE_ADMISSIONS.get(token) == "writing" for token in writing):
            left = deadline - _monotonic()
            if left <= 0 or panic_termination_requested():
                return False
            _DURABLE_SETTLED.wait(min(left, 0.05))  # short waits: a Panic accepted meanwhile ends it
    return True


def close_durable_admissions(*, update_return_id: str = "") -> List[str]:
    """Under Q, in the step that takes a returning stop's list: a durable admission still writing misses that list and
    lands no receipt: refused once its withdrawal is saved, else kept under its id and held, never a return the list
    does not name. A row held for an unread receipt (``UNREAD_RECEIPTS``) is in the list held, the same row object: no
    read of its receipt ends that hold while the list stands (``_returns_stand``), so it is neither named after the list
    was taken nor dispatched past that cutoff, whichever door took it. The same Apply can still take an extension
    from a late quiz answer after its held row and receipt are saved, without waiting for it here. No other door
    leaves its publication open. Returns the durable tokens it closed out."""
    extending = {row.get(ADMISSION_RECEIPT_HOLD) for row in PENDING if isinstance(row, dict)
                 and row.get(_UPDATE_RETURN_ADMISSION) == update_return_id
                 and not row.get("_terminalization_retry")} if update_return_id else set()
    with _DURABLE_SETTLED:
        missed = [token for token, state in DURABLE_ADMISSIONS.items() if state == "writing" and token not in extending]
        DURABLE_ADMISSIONS.update(dict.fromkeys(missed, "missed"))
    return missed  # no log here: its caller holds Q


def _returns_stand() -> bool:
    """Under Q, memory only: a returning stop's list stands. A Restart door named it (``RETURNS_NAMED``, cleared when
    that stop raises: ``reopen_queue_returns``); the managed update takes its door-less list behind its closed writer
    gate, opened again only when work goes on (``workers.open_repo_writer_admission``), never by its exit."""
    from supervisor import workers

    with workers._repo_writer_gate_lock:
        return bool(RETURNS_NAMED or workers._repo_writer_gate_reason)


def reopen_queue_returns(door: str) -> None:
    """That door's stop raised before its exit: this generation goes on admitting, its admission lane too."""
    from supervisor.workspace_preparation import resume_admission

    with _queue_lock:
        if RETURNS_NAMED.get("door") == door:
            RETURNS_NAMED.clear()
    resume_admission()
from supervisor.task_admission import (  # noqa: E402,F401 - public queue API
    ADMISSION_RECEIPT_HOLD, coerce_queue_order, prefer_terminalization_retry_rows,
    reject_invalid_task_depth, release_task_admission, restore_invalid_depth_admission,
    restore_terminalization_retry, restore_terminalization_retry_rows,
    reserve_task_admission,
)
# Variant A off-loop worker reaper lives in supervisor/task_reaper.py (module size); re-export
# the thin names the enforce path and tests use — monkeypatching these queue names still works.
from supervisor.task_reaper import (  # noqa: E402,F401 — re-exported for enforce path + tests
    ensure_reaper_started as _ensure_reaper_started,
    reap_queue as _reap_queue,
    reap_timed_out_task as _reap_timed_out_task,
    request_finalization_grace as _request_finalization_grace,
    resolve_grace_episode_for_spared_task as _resolve_grace_episode_for_spared_task,
)


def init_queue_refs(pending: List[Dict[str, Any]], running: Dict[str, Dict[str, Any]],
                    seq_counter_ref: Dict[str, int]) -> None:
    """Bind queue structures owned by workers.py, under Q. A rebind in this process (a revived generation, or the
    first bind after a startup Restart named its list) ends nothing still deciding: a Restart door's list stands
    (``RETURNS_NAMED``), durable admissions keep their state and withdrawals, and an unread receipt stays readable
    while its row is held in ``pending``. Only a new process starts with none of them."""
    global PENDING, RUNNING, QUEUE_SEQ_COUNTER_REF
    with _queue_lock:
        PENDING = pending
        RUNNING = running
        QUEUE_SEQ_COUNTER_REF = seq_counter_ref
        ADMISSION_RESERVATIONS.clear()
        held = {row.get(ADMISSION_RECEIPT_HOLD) for row in pending if isinstance(row, dict)}
        for token in UNREAD_RECEIPTS.keys() - held:
            del UNREAD_RECEIPTS[token]


def _task_priority(task_type: str) -> int:
    t = str(task_type or "").strip().lower()
    if t in ("skill_publish", "task", "review", "deep_self_review"):
        return 0
    if t == "evolution":
        return 1
    return 2


def _queue_sort_key(task: Dict[str, Any]) -> Tuple[int, int]:
    pr = coerce_queue_order(task.get("priority"), _task_priority(str(task.get("type") or "")))
    seq = coerce_queue_order(task.get("_queue_seq"))
    return pr, seq


def sort_pending() -> None:
    """Sort pending queue by priority and insertion sequence."""
    PENDING.sort(key=_queue_sort_key)


def drain_all_pending(*, persist: bool = True) -> list:
    """Drain pending tasks; optionally defer snapshot persistence until custody settles."""
    drained = list(PENDING)
    PENDING.clear()
    if persist:
        persist_queue_snapshot(reason="drain_all_pending")
    return drained


# A root's billing a caller resolved before taking ``_queue_lock``: (task id, binding).
_PREPARED_ROOT_BILLING: contextvars.ContextVar = contextvars.ContextVar("prepared_root_billing", default=None)


def prepare_root_billing(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Ordinary admissions turn every unavailable authority into a refusal, never a group."""
    from ouroboros.usage_ledger import BillingAuthorityUnavailable

    try:
        return read_root_billing(task)
    except BillingAuthorityUnavailable as exc:
        return {"billing_authority_unavailable": exc.kind}


def read_root_billing(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The whole-work binding of a ROOT about to be admitted, resolved OFF the queue lock.

    Keep the ledger's typed failure for Restart's one preparation probe.
    A child has no binding to resolve here.
    """
    root_id = str(task.get("id") or "").strip()
    if not root_id or str(task.get("root_task_id") or root_id) != root_id:
        return None
    from ouroboros.config import runtime_setting
    from ouroboros.usage_admission import task_billing_fields

    limit = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
    return task_billing_fields(task, root_id, limit if limit > 0 else None,
                               task.get("budget_drive_root") or DRIVE_ROOT, pin_initial=True,
                               persist_initial=False)


_UNRESOLVED = object()


def _reads_subagents_settings(task: Dict[str, Any]) -> bool:
    """A root without an explicit subagents mode reads the settings for its subagent policy."""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return not (task.get("parent_task_id") or metadata.get("parent_task_id")) and "subagents_mode" not in metadata


def _reads_main_chat(task: Dict[str, Any]) -> bool:
    """A root still owed its model or tier stamp may read them from the Main chat's settings
    (``route_choice.capture_lead``): its admission reads the settings before Q for it too."""
    from ouroboros.route_choice import LEAD_KEY, PROCESSING_KEY

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return (not (task.get("parent_task_id") or metadata.get("parent_task_id"))
            and not (LEAD_KEY in metadata and PROCESSING_KEY in metadata))


def _root_lead_inputs(task: Dict[str, Any]) -> tuple[dict | None, dict]:
    """Read the current settings and resolve the Main chat's payer off Q."""
    from ouroboros.composer_cognition import main_chat_choice, main_chat_saved
    from ouroboros.config import load_settings
    from ouroboros.settings_integrity import SettingsIntegrityError

    capture_tier = _reads_main_chat(task)
    settings = load_settings() if capture_tier or _reads_subagents_settings(task) else None
    try:
        choice = main_chat_choice(settings) if capture_tier else {"model_choice": main_chat_saved(settings or {})[0]}
    except (OSError, ValueError, SettingsIntegrityError):
        log.warning("Main chat choice unreadable for admission", exc_info=True)
        choice = {}  # unproved; the stamp must not try a second read under Q
    return settings, choice


@contextlib.contextmanager
def prepared_root_billing(task: Dict[str, Any], *, resolved: Any = _UNRESOLVED):
    """Resolve what a root's admission reads BEFORE the caller takes ``_queue_lock``: its billing (the money
    ledger) and the settings its subagent policy needs. ``enqueue_task`` inside the block uses these instead of
    reading under the caller's hold (Q spans memory only); the call shape ``enqueue_task(task, ...)`` stays the
    same. ``resolved``: a ``prepare_root_billing`` result read before Q. The consciousness allowance window is
    the producer's own off-lock read, passed to ``enqueue_task`` explicitly.
    """
    billing = prepare_root_billing(task) if resolved is _UNRESOLVED else resolved
    prepared = {"billing": billing, "lead_inputs": _root_lead_inputs(task)}
    token = _PREPARED_ROOT_BILLING.set((str(task.get("id") or "").strip(), prepared))
    try:
        with bindings_before_q():  # and the task bindings: Q spans memory only
            yield
    finally:
        _PREPARED_ROOT_BILLING.reset(token)


@contextlib.contextmanager
def bindings_before_q(root: Any = None, *, fresh: bool = False):
    """The task bindings an admission or a launch reads under Q, read once before Q (``store_bindings.read_before``,
    within one acquisition slice): under Q they are served from that read, so a held store delays no queue reader
    and opens nothing under Q; a failure is the admission's typed contention, raised where it reads them. ``fresh``:
    a read of its own, never an enclosing operation's earlier one (a new child's put under the placement lock)."""
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros import store_bindings
    from ouroboros.project_placement import placement_read

    token = store_bindings._ONE_READ.set(None) if fresh else None
    try:
        root = DRIVE_ROOT if root is None else root
        with placement_read(root, fresh=fresh), store_bindings.read_before(root, ACQUISITION_SLICE_SEC):
            yield
    finally:
        if token is not None:
            store_bindings._ONE_READ.reset(token)


# The exact row its host readmits right now (``host_readmission``): (task id, kind).
_HOST_READMISSION: contextvars.ContextVar = contextvars.ContextVar("host_readmission", default=None)


@contextlib.contextmanager
def host_readmission(task_id: str, kind: str):
    """The host's own readmission of one row it already admitted: ``"crash_retry"`` (``worker_health``, the same
    RUNNING row after its worker died) or ``"accepted_republish"`` (``schedule_occurrence``, an accepted receipt's
    frozen row). Inside, an ``enqueue_task`` of exactly that id keeps the row's attested absence of a Project, as
    restore does, and reads its own room alone; a row with neither mark gets none minted and is refused when its
    lineage names a room now. A caller's own mark still proves nothing; the call shape stays ``enqueue_task(task,
    front)``."""
    token = _HOST_READMISSION.set((str(task_id or "").strip(), kind))
    try:
        yield
    finally:
        _HOST_READMISSION.reset(token)


# The already-read room that linearized this admission; the exact receipt's writer can use
# its closure without another registry read or a queue/snapshot field.
_ADMITTED_CLOSURE: contextvars.ContextVar = contextvars.ContextVar("admitted_closure", default=None)


@contextlib.contextmanager
def capture_admitted_closure(task: dict):
    observed: list = []
    token = _ADMITTED_CLOSURE.set((str(task.get("id") or ""), observed))
    try:
        yield observed
    finally:
        _ADMITTED_CLOSURE.reset(token)


def _record_admitted_closure(task_id: str, project_id: str, project: Optional[dict], *, fresh: bool) -> None:
    """Record the admitted view for this task's receipt, without rereading the registry."""
    captured = _ADMITTED_CLOSURE.get()
    if captured is None or captured[0] != task_id or project is None or not fresh:
        return
    from ouroboros.project_closure import closed_identity

    if (closure := closed_identity(project)) is not None:
        captured[1].append((project_id, closure))


def enqueue_task(
    task: Dict[str, Any], front: bool = False, *, restoring_snapshot: bool = False,
    consciousness_window: Optional[Dict[str, Any]] = None, continuation: bool = False,
    project_admission: Optional[Dict[str, Any]] = None, durable: bool = False, defer_barrier: bool = False,
) -> Dict[str, Any]:
    """Add task to PENDING (thread-safe: HTTP handlers enqueue concurrently
    with the supervisor main loop, so the mutation must hold the queue lock).

    A root's whole-work binding is resolved OFF the queue lock: here before the
    lock is taken, or earlier by a caller that holds the lock for its own
    admission transaction (``prepared_root_billing``).

    ``consciousness_window``: an allowance the caller already read OFF the queue lock
    (the scheduler). ``continuation``: host-derived only (a follow-up row's own
    ``continuation_of``) — a named continuation is not a spontaneous start, so it is
    outside the consciousness concurrency cap; money (the allowance) still applies.
    ``defer_barrier``: the caller holding Q publishes after its hold itself (``enqueue_with_admission_receipt``)."""
    t = dict(task)
    task_id = str(t.get("id") or "").strip()
    readmitted = (_HOST_READMISSION.get() or ("",))[0] == task_id != ""
    accepted = restoring_snapshot or readmitted  # this host admitted the row before, on the Project record it carries
    from ouroboros.consciousness_authority import is_own_work, work_kind
    from ouroboros.server_restart import agent_restart_pending
    from ouroboros.route_choice import capture_lead, start_refusal
    metadata = t.get("metadata") if isinstance(t.get("metadata"), dict) else {}
    metadata["work_kind"] = work_kind({"origin_message_ref": t.get("origin_message_ref"), **metadata})
    t["metadata"] = metadata
    if not restoring_snapshot:
        if not readmitted:  # A caller's mark proves nothing: this admission attests absence anew.
            t.pop("_project_scope_none", None)
        t.pop("_consciousness_continuation", None)  # never a caller-supplied marker
        if continuation:
            t["_consciousness_continuation"] = True
    prepared = _PREPARED_ROOT_BILLING.get()  # a caller holding Q read these off the lock (``prepared_root_billing``)
    prepared = prepared[1] if prepared is not None and prepared[0] == task_id else None
    lead_settings, main_chat = ((None, {}) if restoring_snapshot else prepared["lead_inputs"]
                                if prepared is not None else _root_lead_inputs(t))
    subagents_settings = lead_settings if _reads_subagents_settings(t) else None
    attach_task_contract(apply_consciousness_authority(t))
    from ouroboros.tool_access_roots import freeze_tool_profile
    freeze_tool_profile(t)
    # The allowance read takes the cross-process ledger lock: read it BEFORE the queue
    # lock so a contended ledger never stalls every queue reader; only the live-root
    # count and the append must be one transaction with the lock (the window gates
    # starts — a window stale by milliseconds changes nothing).
    if consciousness_window is None and not restoring_snapshot:
        consciousness_window = consciousness_admission_window(t)
    # The whole-work binding of a root may read the money ledger too (its own
    # cross-process lock; in a cold process a full parse): resolve it here, off
    # the queue lock, and only attach it inside. A caller whose admission
    # transaction already holds the lock resolved it earlier (``prepared_root_billing``).
    if prepared is not None:
        billing = prepared["billing"]
    else:
        billing = None if restoring_snapshot else prepare_root_billing(t)
    project_id = str(t.get("project_id") or "").strip()
    # The host preparation basis survives queue snapshots and retries. Legacy
    # tasks lacking one are checked against current authority without claiming
    # that their historical preparation generation is known.
    has_project_admission = project_admission is not None or "_project_admission" in t
    project_admission = t.get("_project_admission") if project_admission is None else project_admission
    with bindings_before_q(), _queue_lock:  # a caller already holding Q read them before it (prepared_root_billing)
        require_unique_id = bool(t.pop("_require_unique_task_id", False))
        require_worker_pool = bool(t.pop("_require_worker_pool", False))
        prepared_lineage = t.pop("_prepared_lineage", None)  # refuses a move; keeps its room (``events_schedule_task``)
        admission_token = str(t.pop("_admission_token", "") or "")
        reserved_token = str(ADMISSION_RESERVATIONS.get(task_id) or "")
        if (durable or agent_restart_pending()) and RETURNS_NAMED and not restoring_snapshot:
            if ADMISSION_RESERVATIONS.get(task_id) == admission_token:
                ADMISSION_RESERVATIONS.pop(task_id, None)
            t["_admission_blocked"] = "restart_intake_closed"
            return t
        if reserved_token and admission_token != reserved_token:
            # A reservation owns this id until its request either enqueues or releases it.
            # Tokenless internal callers and competing ingress must not consume/collide with it.
            t["_admission_blocked"] = "admission_reservation_owned"
            return t
        if require_unique_id and task_id:
            # Exact-id ownership wins over malformed-depth replay.
            if task_id in RUNNING or any(
                isinstance(row, dict) and str(row.get("id") or "") == task_id
                for row in PENDING
            ):
                id_refusal = "duplicate_task_id"
            else:
                try:
                    from ouroboros.routing_wait import is_own_admission_stub
                    from ouroboros.task_results import load_task_result

                    stored = load_task_result(DRIVE_ROOT, task_id, strict=True)
                    # The emitted promote stub (#1160) belongs to THIS admission token:
                    # its own enqueue reads around it, any other row still owns the id.
                    id_refusal = "duplicate_task_id" if stored and not is_own_admission_stub(stored, admission_token) else ""
                except Exception:
                    log.warning("Fresh task-id lookup failed for %s", task_id, exc_info=True)
                    id_refusal = "task_id_lookup_failed"
            if id_refusal:
                t["_admission_blocked"] = id_refusal
                if ADMISSION_RESERVATIONS.get(task_id) == admission_token:
                    ADMISSION_RESERVATIONS.pop(task_id, None)
                return t
        retry = restore_terminalization_retry(t, pending=PENDING, running=RUNNING, queue_seq_counter_ref=QUEUE_SEQ_COUNTER_REF, sort_pending=sort_pending) if restoring_snapshot else None
        if retry:
            return retry
        if reject_invalid_task_depth(t, reservations=ADMISSION_RESERVATIONS, admission_token=admission_token):
            return t
        if require_worker_pool:
            try:
                from supervisor import workers

                pool_state = workers._worker_pool_execution_state()
            except Exception:
                pool_state = {"available": False, "disabled_reason": "state_unavailable"}
            if not pool_state["available"]:
                if ADMISSION_RESERVATIONS.get(task_id) == admission_token:
                    ADMISSION_RESERVATIONS.pop(task_id, None)
                t["_admission_blocked"] = "worker_pool_unavailable"
                t["_worker_pool_disabled_reason"] = pool_state["disabled_reason"]
                return t
        consciousness_block = None if restoring_snapshot else _consciousness_admission_block(t, consciousness_window)
        if consciousness_block is not None:
            t["_admission_blocked"], t["_admission_detail"] = consciousness_block
            if ADMISSION_RESERVATIONS.get(task_id) == admission_token:
                ADMISSION_RESERVATIONS.pop(task_id, None)
            return t
        if admission_token and reserved_token != admission_token:
            t["_admission_blocked"] = "admission_reservation_lost"
            return t
        root_id = str(t.get("root_task_id") or "").strip()
        if root_id and not restoring_snapshot and apply_budget_root_admission_fence(t, root_id):
            if ADMISSION_RESERVATIONS.get(task_id) == admission_token:
                ADMISSION_RESERVATIONS.pop(task_id, None)
            return t
        fence = ACCEPTANCE_FENCES.get(root_id) if root_id else None
        if isinstance(fence, dict) and str(fence.get("status") or "") in {"active", "sealed"}:
            t["_admission_blocked"] = "task_acceptance_fence"
            t["_acceptance_fence_token"] = str(fence.get("token") or "")
            t["_acceptance_fence_status"] = str(fence.get("status") or "active")
            if ADMISSION_RESERVATIONS.get(task_id) == admission_token:
                ADMISSION_RESERVATIONS.pop(task_id, None)
            return t
        if billing is not None:
            if billing.get("billing_authority_unavailable"):
                t["_admission_blocked"] = "billing_authority_unavailable"
                return t
            t.setdefault("metadata", {})["billing_group"] = {k: v for k, v in billing.items()
                                                             if k.startswith("billing_group_")}
        QUEUE_SEQ_COUNTER_REF["value"] += 1
        seq = QUEUE_SEQ_COUNTER_REF["value"]
        t["priority"] = coerce_queue_order(t.get("priority"), _task_priority(str(t.get("type") or "")))
        _att = t.get("_attempt")
        t.setdefault("_attempt", int(_att) if _att is not None else 1)
        t["_queue_seq"] = -seq if front else seq
        if restoring_snapshot:  # restored work keeps its saved queue time; a lost one stays unknown (#1805)
            t.setdefault("queued_at", None)
        else:
            t["queued_at"] = utc_now_iso()
        if admission_token:
            t["_admission_owner_token"] = admission_token
        from supervisor.followup_policy import scheduled_start
        from ouroboros.project_admission import ASSIGNMENT_UNPROVEN, host_unscoped, own_room
        from ouroboros.projects_registry import (
            ProjectAdmissionError, project_admission_guard, project_admission_view,
            task_project_membership, validate_project_admission,
        )

        lookup = "project_routing_fence_lookup_failed"  # the authority whose read failed
        known_room = False
        try:
            from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
            from ouroboros.store import acquisition_budget
            from ouroboros.store_bindings import projection

            with acquisition_budget(ACQUISITION_SLICE_SEC):  # under Q: a busy store refuses typed, never a full wait
                bindings_snapshot = projection(DRIVE_ROOT)  # the current map, or the store's typed error
            if isinstance(prepared_lineage, list) and not restoring_snapshot:
                from ouroboros.project_admission import lineage_project

                # Its drive and inputs were prepared for the room it names; a move since refuses it, never re-glued.
                bound = lineage_project(DRIVE_ROOT, prepared_lineage, bindings_snapshot=bindings_snapshot)
                if bound not in ("", project_id):
                    raise ProjectAdmissionError(
                        "project_routing_fence_changed", "The Project of this work changed while the subagent was "
                        "prepared; scheduling it again prepares it for the current one.")
            if task_id not in RUNNING:
                from ouroboros.project_placement import execution_placement, refresh_pending_placement

                binding = execution_placement(DRIVE_ROOT, t, bindings_snapshot=bindings_snapshot)
                t.pop("_placement_folder", None)  # a saved lane projection is dropped: the chooser decides it again
                if binding:
                    if not refresh_pending_placement(DRIVE_ROOT, t, binding=binding):
                        raise ProjectAdmissionError(lookup, "The moved work could not be readmitted.")
                    project_id, project_admission = t["project_id"], t["_project_admission"]
                    has_project_admission = True
            if has_project_admission:
                validate_project_admission(project_admission)
            if project_admission is None or project_admission["project"] is None:
                unscoped = accepted and host_unscoped(t)
                # Host-attested absence is the admitted scope, read against the row's own room alone: a room bound
                # to its lineage since neither retargets nor refuses it, its own binding since does (hold release
                # applies the same rule). A host readmission of a row with neither mark mints nothing and is refused
                # when its lineage names a room it has none of (its scope was never recorded). A prepared child keeps
                # its prepared room, or none: its intent or lineage never chooses another (the reread above refuses).
                project_id, known_room = (own_room(t, bindings_snapshot) if unscoped or readmitted else
                                          (project_id, False) if isinstance(prepared_lineage, list) else
                                          task_project_membership(DRIVE_ROOT, t, bindings_snapshot=bindings_snapshot))
                if project_id and unscoped:
                    raise ProjectAdmissionError("project_routing_fence_changed",
                                                "The task's original unscoped assignment changed.")
                if readmitted and not (unscoped or project_id or project_admission) and task_project_membership(
                        DRIVE_ROOT, t, bindings_snapshot=bindings_snapshot)[0]:
                    raise ProjectAdmissionError("project_routing_fence_changed", "The task's Project at admission "
                                                "was not recorded, and its lineage is in a room now.")
                if project_id and project_admission is None and restoring_snapshot:
                    # A saved row with no basis keeps only its own room (a lineage's or intent's, perhaps bound
                    # since, is never borrowed; none: no room, never read as Main work) and waits held as unproven:
                    # its recaptured basis is a record, no reread releases it and nothing dispatches it. A possible
                    # earlier run it was held for stays named first (``revalidate_project_holds`` keeps that order).
                    project_id, known_room = own_room(t, bindings_snapshot)
                    if (t.get("_project_admission_restore_hold") or {}).get("reason") != "project_dispatch_unconfirmed":
                        t["_project_admission_restore_hold"] = {
                            "reason": ASSIGNMENT_UNPROVEN, "detail": "No admitted Project basis is recorded for this "
                            "saved task; automatic recovery is not authorized."}
                if project_id:
                    t["project_id"] = project_id
                    if project_admission is None:
                        project_admission = project_admission_view(
                            DRIVE_ROOT, project_id, allow_unregistered=not known_room, frozen=True)
                        project_admission["legacy_basis"] = True
            if project_admission is not None and project_admission["project_id"] != project_id:
                raise ProjectAdmissionError("project_routing_fence_changed", "The prepared Project scope changed.")
            # Take control locks after preparation and allowance reads. Restore grants no permission to launch.
            lookup = "followup_control_wait"
            with (contextlib.nullcontext(True) if restoring_snapshot else scheduled_start(DRIVE_ROOT, t)) as allowed:
                lookup = "project_routing_fence_lookup_failed"
                if not allowed:
                    t["_admission_blocked"] = "followup_control_wait"
                    return t
                with (project_admission_guard(DRIVE_ROOT, project_admission, admitted=accepted, bound=known_room) if project_id else contextlib.nullcontext(None)) as project:
                    if project_id:
                        if not accepted and t.get("admission_author") and "closed" in (project or {}):
                            raise ProjectAdmissionError("project_routing_fence", "The Project is closed to agent notes.")
                        # Keep the admitted folder across recovery, without the transient folder census.
                        t["_project_admission"] = {key: value for key, value in project_admission.items()
                                                   if key != "workspace_claims"}
                        t["_project_admission"]["frozen"] = True
                    elif not (accepted or has_project_admission):
                        t["_project_scope_none"] = True
                    if subagents_settings is not None:
                        from ouroboros.settings_integrity import record_subagents_admission
                        record_subagents_admission(t, DRIVE_ROOT, settings=subagents_settings, project=project)
                    if not restoring_snapshot:
                        # An uncited start meets my human's choice for its room as committed now, whenever they made
                        # it (``start_refusal``; the Main chat's is judged at the start alone). A refusal admits
                        # nothing; the room and binding its promotion registered stay.
                        promoted = require_unique_id and t.get("source") == "promote_chat_to_task"
                        if promoted and (refusal := start_refusal(t, project)):
                            raise ProjectAdmissionError("project_routing_fence_changed", refusal)
                        capture_lead(t, DRIVE_ROOT, project=project, admitted=True, settings=lead_settings, main_chat=main_chat)
                        if promoted and is_own_work(t["metadata"]):  # old event or ruled room, same host-stamped origin
                            from ouroboros.route_rules import INTENT_KEY

                            t["metadata"].pop(INTENT_KEY, None)
                    PENDING.append(t)
                    _record_admitted_closure(task_id, project_id, project, fresh=not accepted)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            from supervisor.schedule_occurrence import contention

            t.update(_admission_blocked=getattr(exc, "reason", lookup),
                     _admission_detail=str(exc), _project_id=project_id,
                     _project_lifecycle=getattr(exc, "lifecycle", ""),
                     _admission_never_admitted=True,
                     **({"_admission_contention": True} if contention(exc) else {}))
            if admission_token and ADMISSION_RESERVATIONS.get(task_id) == admission_token:
                ADMISSION_RESERVATIONS.pop(task_id, None)
            return t
        sort_pending()
        if not restoring_snapshot:
            # A live fresh admission is positive host evidence. Retry/resume
            # authority belongs to its existing owner; restore never backfills.
            t["admitted_dispatch"] = "possible" if (
                int(t.get("_attempt") or 1) > 1 or t.get("original_task_id")
                or t.get("timeout_retry_from") or t.get("_owner_wait_resume")
                or t.get("_budget_pause_resume")
                or t.get("admitted_dispatch") == "possible"
            ) else "none"
        if ADMISSION_RESERVATIONS.get(task_id) == admission_token:
            ADMISSION_RESERVATIONS.pop(task_id, None)
        durable_before_reply = not restoring_snapshot and not defer_barrier and (durable or agent_restart_pending())
    # Durable before the reply, after this function's own hold (Q spans memory only). A failed barrier
    # withdraws the row under Q again: no accepted reply, no dispatch; a partial publication boots held for Resume.
    if durable_before_reply and publish_queue_snapshot(reason="agent_restart_admission") is not True:
        with _queue_lock:
            PENDING[:] = [row for row in PENDING if row is not t]
        publish_queue_snapshot(reason="agent_restart_admission_unconfirmed")
        return {**t, "_admission_blocked": "restart_admission_unconfirmed"}
    return t


_INTAKE_CLOSED = {"_admission_blocked": "restart_intake_closed"}
_RECEIPT_MISSING = {"_admission_blocked": "scheduled_result_persist_failed",
                    "_admission_detail": "its durable scheduled receipt could not be persisted"}
_RECORD_TAKEN = {"_admission_blocked": "duplicate_task_id", "_admission_detail": "another record holds this task id"}


def _transfer_control_seed(row: dict, prior: dict) -> bool:
    """After the unbound turn left RUNNING, no control can create a running card for it anymore.

    Hurry may already have done so. Keep that card and use the existing zero-call return
    proof on the saved row, just as for a stopped carrier. A later control can only seed
    this admission's pending receipt, which the ordinary receipt writer completes.
    """
    from ouroboros.task_results import STATUS_RUNNING, load_task_result
    from supervisor.restart_returns import queued_stopped_seed
    from supervisor.task_admission import seed_returnable

    tid = row["id"]
    try:
        stored = load_task_result(DRIVE_ROOT, tid, strict=True) or {}
    except (OSError, ValueError, RuntimeError):
        return False  # still publish under the hold; only a proved receipt can release it
    if (stored.get("task_id") != tid or stored.get("status") != STATUS_RUNNING or stored.get("task_attempt") != 1
            or "admitted_dispatch_attempt" in stored or stored.get("admission_outcome") == "never_admitted"
            or stored.get("origin_message_ref") != row.get("origin_message_ref")
            or not seed_returnable(DRIVE_ROOT, row, 1)):
        return False
    with _queue_lock:
        if not any(item is row for item in PENDING) or row.get("_terminalization_retry"):
            return False
        row.update(queued_stopped_seed(row, prior, {"source_task_id": tid, "from_attempt": 1}))
        return True


def enqueue_with_admission_receipt(task: Dict[str, Any], *, receipt_required: bool = True,
                                   prepare_admission: Optional[Callable[[dict], bool]] = None, durable: bool = False,
                                   mark: str = "", update_return_id: str = "", transfer_from: Optional[dict] = None,
                                   **enqueue_kwargs: Any) -> Any:
    """Admit a host producer's row together with its positive scheduled receipt (``task_admission._host_receipt``).

    Optional host preparation runs after queue validation, before any publication; a refusal removes the row no
    capture has seen. It must never dispatch work. Without a durable barrier, append and receipt are ONE Q
    transaction (the receipt's short write and its one readback are named sites, ARCHITECTURE §10.24), and ``mark``
    names the caller's ordinary queue mark, made after Q for a row it kept (a late reason, ``queue_publication``: after
    an ending's export it keeps that form). A receipt that is not ``receipt_required`` (an update's resolver, under its
    own Q) keeps the former synchronous sequence: ``enqueue_task``'s own barrier (a refusal is its old block), then that
    receipt with its former card root (``physical_root``); it is never held or uncertain. A required durable admission
    (``durable``, or any while a restart is pending) appends under ``ADMISSION_RECEIPT_HOLD``, publishes the queue
    outside Q, then writes the receipt under Q: the row is saved before its receipt, so no crash leaves a ``scheduled``
    record without its row, and it makes no ordinary mark (a late one would rewrite a restart's export in the newer
    form). That publication counts only when the bundle written last carries this very row under this hold, its own
    capture's or one that overtook it, and no capture since its append left it out, since such a capture may land later
    (``queue_publication.admission_saved``): a True barrier proves a write, never this row in it. A row a Stop or a
    cancel took meanwhile (gone, or copied into its terminal custody) keeps that record, never this receipt. While it
    writes it is in ``DURABLE_ADMISSIONS``: a returning stop's list waits for it (``name_queue_returns``), and if that
    list was taken without it, no receipt of it lands (``restart_intake_closed`` once withdrawn). ``update_return_id``
    is the host's exact Apply return for a proven pre-start refusal: that door alone may take its list yet leave this
    admission writing, to add the saved row to its still-prepared receipt afterwards. One that would start
    after a Restart door named its list (``RETURNS_NAMED``, the owner's door too) is refused before its append, its id
    free for a later start: the list a restart names is the accepted work its answers promised. Its outcome is decided
    in one Q hold ending that state first: no control seeds its card after the read (``ensure_control_task_result``).

    The answer: the queued row (admitted); ``_admission_blocked`` with ``_admission_never_admitted``, refused only once
    its card is read absent and no saved queue holds the row; or ``_admission_uncertain``, the saved outcome unknown
    with the id kept and nothing to repeat (and ``_admission_blocked`` once the row no longer queues here). A card that
    may read as its own pending seed, unreadable or another record keeps a durable row under its hold, saved or not:
    no unknown outcome dispatches it, and unnamed it is held after a restart. A transfer from a live, unassigned
    conversation has already been accepted: even a missing receipt keeps its queued row under that same hold.
    For new work a receipt proved missing withdraws the
    row (after a publication, the next one confirms it; unconfirmed, the row queues again under its hold), or keeps it
    receipt-less when not ``receipt_required``; an unsaved row under another record's id is withdrawn
    (``duplicate_task_id``). A consciousness root's allowance is read before Q, as ``enqueue_task`` does.
    """
    from ouroboros.server_restart import agent_restart_pending
    from ouroboros.task_results import reopen_admitted_project
    from supervisor.task_admission import _host_receipt

    restoring = bool(enqueue_kwargs.get("restoring_snapshot"))
    if enqueue_kwargs.get("consciousness_window") is None and not restoring:
        window = consciousness_admission_window(task)
        if window is not None:
            enqueue_kwargs["consciousness_window"] = window
    token = uuid.uuid4().hex  # this admission's own: its hold and its receipt
    # A required receipt's row is held from its append until its outcome is proved: a reader off Q (Evolution's status)
    # never sees it queued while its receipt is still being written (#2799). Q-holding readers see no change.
    held = receipt_required and not restoring
    # A conversation transfer can already hold this task's off-Q reads so it can retry
    # a busy preparation without ever repeating the append or its receipt.
    inputs = _PREPARED_ROOT_BILLING.get() if transfer_from is not None else None
    billing = contextlib.nullcontext() if inputs and inputs[0] == task["id"] else prepared_root_billing(task)
    with capture_admitted_closure(task) as admitted_closure, billing, _queue_lock:
        # An optional receipt keeps its former synchronous sequence (an update's resolver, under its own Q):
        # enqueue_task's own barrier, then the receipt; a refused barrier answers its old block, never a hold.
        admitted = enqueue_task({**task, ADMISSION_RECEIPT_HOLD: token} if held else task,
                                defer_barrier=receipt_required, durable=durable, **enqueue_kwargs)
        if not isinstance(admitted, dict) or admitted.get("_admission_blocked"):
            return _unheld(admitted) if isinstance(admitted, dict) else admitted
        if prepare_admission is not None or transfer_from is not None:
            try:
                prepared = (transfer_from is None or held and durable and RUNNING.get(admitted["id"]) is transfer_from
                            and transfer_from.get("worker_id") is None)
                prepared = prepared and (prepare_admission is None or prepare_admission(admitted))
            except Exception:
                log.warning("Host admission preparation failed; unobserved row removed", exc_info=True)
                prepared = False
            if not prepared:
                PENDING[:] = [row for row in PENDING if row is not admitted]
                return {**_unheld(admitted), "_admission_blocked": "admission_preparation_failed",
                        "_admission_never_admitted": True}
            if transfer_from is not None:
                RUNNING.pop(admitted["id"])  # the held row owns the id from this same Q transaction
        kept = None
        if restoring or not receipt_required or not (durable or agent_restart_pending()):
            receipt = _host_receipt(DRIVE_ROOT, admitted, token, physical_root=not receipt_required)
            if receipt == "landed":
                reopen_admitted_project(DRIVE_ROOT, admitted.get("project_id"), str(admitted["id"]), admitted_closure)
            if receipt == "landed" and held:
                admitted.pop(ADMISSION_RECEIPT_HOLD, None)  # proved accepted: queued from here
            if receipt == "unknown" and held:  # unread: still held, no worker takes it, and no restart names it
                UNREAD_RECEIPTS[token] = str(admitted.get("id") or "")  # written: its own receipt may read accepted
            if receipt not in ("landed", "unknown") and receipt_required:
                PENDING[:] = [row for row in PENDING if row is not admitted]  # Q held since the append
                return {**_unheld(admitted), **(_RECEIPT_MISSING if receipt == "absent" else _RECORD_TAKEN),
                        "_admission_never_admitted": True}
            kept = _receipt_answer(admitted, receipt, receipt_required)
        else:
            admitted[ADMISSION_RECEIPT_HOLD] = token  # no worker takes it while the queue is published outside Q
            if update_return_id:
                admitted[_UPDATE_RETURN_ADMISSION] = update_return_id  # no snapshot reads this field
            with _DURABLE_SETTLED:
                DURABLE_ADMISSIONS[token] = "writing"
    if kept is not None:  # queued here, its receipt written or unread: the next publication saves it
        if mark:
            persist_queue_snapshot(reason=mark)
        return kept
    try:
        returned = transfer_from is not None and _transfer_control_seed(admitted, transfer_from)
        published = _admission_snapshot_confirmed(admitted, "agent_restart_admission")
        with _queue_lock:
            missed = _settle_durable(token) == "missed"  # a returning stop's list was taken without it
            admitted.pop(_UPDATE_RETURN_ADMISSION, None)
            row = next((row for row in PENDING if isinstance(row, dict) and row.get(ADMISSION_RECEIPT_HOLD) == token
                        and not row.get("_terminalization_retry")), None)  # a copy in a stop's terminal custody is taken
            if row is not None:  # its card is read whether or not it was saved: a control may have seeded it
                published = published and admission_saved(row, token)  # this row itself in the bundle written last
                if returned and (row is not admitted or not published or missed):
                    return {**_unheld(row), "_admission_uncertain": "the control seed transfer was not confirmed"}
                receipt = "landed" if returned else _host_receipt(DRIVE_ROOT, row, token, write=published and not missed)
                if published and receipt == "landed":
                    reopen_admitted_project(DRIVE_ROOT, row.get("project_id"), str(row["id"]), admitted_closure)
                    row.pop(ADMISSION_RECEIPT_HOLD, None)
                    return row
                if receipt != "absent":  # its card unread, its own seed pending or its id taken: held, unnamed, kept
                    if receipt == "unknown" and published and not missed:  # saved, then written but read back unknown
                        UNREAD_RECEIPTS[token] = str(row.get("id") or "")
                    return _receipt_answer(row, receipt, True)
                if transfer_from is not None:  # never publish a withdrawal of already accepted words
                    return {**_unheld(row), "_admission_uncertain": "the transfer has no scheduled receipt"}
                PENDING[:] = [entry for entry in PENDING if entry is not row]  # no card: withdrawn, then confirmed
                WITHDRAWING[str(row.get("id") or "")] = token
    finally:
        _settle_durable(token)
    answer = {key: value for key, value in (admitted if row is None else row).items() if key != ADMISSION_RECEIPT_HOLD}
    if row is None:
        log.warning("Host admission %s: the row left the queue before its receipt", admitted.get("id"))
        return {**answer, "_admission_blocked": "admission_row_left_queue",
                "_admission_uncertain": "the row left the queue before its receipt"}
    refusal = (_INTAKE_CLOSED if missed else _RECEIPT_MISSING if published
               else {"_admission_blocked": "restart_admission_unconfirmed"})
    confirmed = _admission_snapshot_confirmed(row, "agent_restart_admission_unconfirmed")  # after the removal
    # Unconfirmed, a saved queue may still hold it: it queues again under its hold, held and unnamed as that copy would
    # boot. Its withdrawal ends in the same hold either way.
    with _queue_lock:
        if WITHDRAWING.get(str(row.get("id") or "")) == token:
            del WITHDRAWING[str(row.get("id") or "")]
        requeued = not confirmed and row.get("id") not in RUNNING and not any(
            isinstance(entry, dict) and entry.get("id") == row.get("id") for entry in PENDING)
        if requeued:
            PENDING.append(row)
            sort_pending()
    if confirmed:
        return {**answer, **refusal, "_admission_never_admitted": True}
    log.warning("Host admission %s: its removal from the saved queue is unconfirmed; its id is kept", row.get("id"))
    return {**answer, **({} if requeued else {"_admission_blocked": "admission_row_left_queue"}),
            "_admission_uncertain": "its removal from the saved queue was not confirmed"}


def _unheld(row: Dict[str, Any]) -> Dict[str, Any]:
    """An answer never carries its admission's receipt hold: the hold belongs to the queued row alone."""
    return {key: value for key, value in row.items() if key != ADMISSION_RECEIPT_HOLD}


def _receipt_answer(row: Dict[str, Any], receipt: str, receipt_required: bool) -> Dict[str, Any]:
    """The kept row's answer: admitted, or (a required receipt unread, or its id taken) its saved outcome unknown."""
    if receipt in ("unknown", "occupied") and receipt_required:
        return {**{key: value for key, value in row.items() if key != ADMISSION_RECEIPT_HOLD}, "_admission_uncertain": (
            "its scheduled receipt could not be read back" if receipt == "unknown" else "another record holds its id")}
    return row


def _admission_snapshot_confirmed(row: dict, reason: str) -> bool:
    """A failed capture or encoding, like an unanswered write, confirms neither admission nor withdrawal."""
    try:
        return publish_queue_snapshot(reason=reason) is True
    except Exception:
        log.warning("Queue publication %s raised for host admission %s", reason, row.get("id"), exc_info=True)
        return False


def _settle_durable(token: str) -> str:
    """A durable admission's outcome is being decided: it leaves ``DURABLE_ADMISSIONS`` (a returning stop no longer
    waits for it, and no control seeds its card) and the state it had is returned (``missed``, ``writing`` or "")."""
    with _DURABLE_SETTLED:
        state = DURABLE_ADMISSIONS.pop(token, "")
        _DURABLE_SETTLED.notify_all()
    return state


def release_read_receipts() -> List[str]:
    """Before a tick assigns, off Q: read each unread receipt (``UNREAD_RECEIPTS``) again by its exact token, then
    decide it once in one short Q step. A row still queued under that same hold whose own ``accepted`` receipt reads
    on a ``scheduled`` card is admitted as that write left it: its hold alone ends (an owner, money or Project hold, a
    Stop or a cancel keeps its effect), and nothing is written but what its ordinary admission writes after its
    receipt, an Evolution cycle's count (``evolution_lifecycle.record_evolution_cycle``). Absent, its own pending
    seed, another record or a card that moved on leave it held for a restart's Resume, never read again; one still
    unreadable, or a busy store (never waited on here), waits for a later tick. None is read or decided while a
    returning stop's list stands (``_returns_stand``); a stop that gives up leaves them to be read again. Returns the
    ids it released."""
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import STATUS_SCHEDULED, load_task_result
    from supervisor.evolution_lifecycle import record_evolution_cycle
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD, _own_receipt

    if not UNREAD_RECEIPTS:  # the ordinary tick: nothing unread, no read and no lock
        return []
    with _queue_lock:
        unread = {} if _returns_stand() else dict(UNREAD_RECEIPTS)
    reads = {}
    with acquisition_budget(0):  # the assignment tick never waits on a busy store for these
        for token, tid in unread.items():
            try:
                stored = load_task_result(DRIVE_ROOT, tid, strict=True) or {}
            except Exception:
                continue  # still unreadable or busy: kept for a later tick
            reads[token] = stored.get("status") == STATUS_SCHEDULED and _own_receipt(stored, token) == "accepted"
    released, cycles = [], []
    with _queue_lock:
        if reads and not _returns_stand():  # a list taken meanwhile holds them as they were
            held = {row[ADMISSION_RECEIPT_HOLD]: row for row in PENDING if isinstance(row, dict)
                    and row.get(ADMISSION_RECEIPT_HOLD) and not row.get("_terminalization_retry")}
            for token, accepted in reads.items():
                tid = UNREAD_RECEIPTS.pop(token, None)  # None: decided, or its row no longer in a rebound queue
                row = held.get(token) if tid is not None and accepted else None
                if row is not None:
                    row.pop(ADMISSION_RECEIPT_HOLD, None)
                    released.append(tid)
                    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                    if row.get("type") == "evolution" and isinstance(meta.get("evolution_transaction"), dict):
                        cycles.append((meta["evolution_transaction"].get("cycle"), tid))
    for cycle, tid in cycles:  # off Q, once: its own transaction's cycle, as its ordinary admission counts it
        try:
            record_evolution_cycle(cycle, tid)
        except Exception:
            log.warning("Evolution cycle %s admitted; its count was not recorded", tid, exc_info=True)
    if released:
        log.info("Host admission receipts read back accepted; their holds ended: %s", ", ".join(released))
    return released


def taken_out(task_id: str) -> bool:
    """Whether a task id its reader found in no queue row is still decided outside its absence: its row back (re-read
    under Q with ``WITHDRAWING``, an admission's withdrawal whose saved queue is unconfirmed), or a Stop that took the
    row (its active cancel intent: claimed before that removal, settled only after its terminal card). An unreadable
    intent counts. False is a proven absence for this read; a reader that re-reads the card next sees a Stop's end."""
    from ouroboros.cancel_intents import active_intents

    if not task_id:
        return False
    with _queue_lock:
        if task_id in WITHDRAWING or task_id in RUNNING or any(
                isinstance(row, dict) and str(row.get("id") or "") == task_id for row in PENDING):
            return True
    try:
        return task_id in active_intents(DRIVE_ROOT, strict=True)
    except Exception:
        return True


def ensure_control_task_result(task_id: str) -> Dict[str, Any]:
    """Seed absent pooled lifecycle authority for a control, never from an ID alone.

    Queue membership owns the facts for every admission producer (review,
    evolution, assisted update and restore included). Keep the lock through
    create-only publication; a concurrent worker/terminal writer wins unchanged.
    Billing and direct-chat operations never create lifecycle rows here. A row under its admission's hold
    (``ADMISSION_RECEIPT_HOLD``) is seeded only while that durable admission still writes, as its ``pending`` seed the
    admission completes or reads as unknown; once its outcome is decided or left unknown, no control stands in for
    its receipt (the control is refused and its row stays held).
    """
    from ouroboros.task_results import initial_card, load_task_result, write_task_result

    with _queue_lock:
        meta = RUNNING.get(task_id)
        task = meta.get("task") if isinstance(meta, dict) else None
        status = "running" if isinstance(task, dict) else "scheduled"
        if not isinstance(task, dict):
            task = next((row for row in PENDING if row.get("id") == task_id), None)
        hold = task.get(ADMISSION_RECEIPT_HOLD) if isinstance(task, dict) else None
        if (not isinstance(task, dict) or task.get("id") != task_id or task.get("_admission_blocked")
                or hold and DURABLE_ADMISSIONS.get(hold) != "writing"):
            raise ValueError("control requires an admitted pooled task")
        root = pathlib.Path(task.get("budget_drive_root") or DRIVE_ROOT)
        existing = load_task_result(root, task_id, strict=True)
        if existing is not None:
            return existing
        fields = {**initial_card(task), **{key: task[key] for key in ("admitted_dispatch", "_admission_owner_token")
                                           if key in task}}
        # The host attempt key the assignment mirror and the executor's start copy write:
        # a split root's copyback authenticates its terminal time against it (terminal_time).
        fields["task_attempt"] = int((meta.get("attempt") if status == "running" else 0) or task.get("_attempt") or 1)
        if status == "running":
            fields["started_at"] = meta.get("started_at")
        if hold:  # a durable admission's row before its receipt: that admission completes it, or reads it unknown
            fields["host_admission"] = {"token": hold, "status": "pending"}
        return write_task_result(root, task_id, status, create_only=True, strict_existing_dict=True, **fields)


def live_consciousness_root_count() -> int:
    """Count exactly the independent autonomous roots shown to the mind."""
    return len(live_consciousness_roots())


def counts_as_consciousness_root(task: Dict[str, Any]) -> bool:
    """A root consciousness itself started (its origin mark), still its own work.

    Unknown provenance is checked at the consciousness level, but only work the
    mind started takes one of its task slots and its allowance: an owner-commissioned
    root (confirmed owner account) and unmarked system or owner work never do. Wakes,
    children and technical continuations take no slot either.
    """
    from ouroboros.consciousness_authority import WORK_KIND_CONSCIOUSNESS, wake_cause, work_kind

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    return (is_consciousness_origin(metadata) and work_kind(metadata) == WORK_KIND_CONSCIOUSNESS
            and str(task.get("delegation_role") or "root") == "root" and not task.get("parent_task_id")
            and not wake_cause(metadata))


def live_consciousness_roots() -> list[dict]:
    """Live roots by provenance; wakes, children and technical continuations consume no slot."""
    with _queue_lock:
        tasks = [*PENDING, *(meta.get("task") or {} for meta in RUNNING.values())]
        counted = {}
        for task in tasks:
            metadata = task.get("metadata") or {}
            task_id = str(task.get("id") or "")
            if not task_id or task.get("_consciousness_continuation") or not counts_as_consciousness_root(task):
                continue
            counted[task_id] = {"task_id": task_id, "title": str(task.get("title") or task.get("suggested_name") or task_id),
                                "consciousness_cause": str(metadata.get("consciousness_cause") or "started"),
                                "origin_wake_task_id": str(metadata.get("origin_wake_task_id") or "")}
        return list(counted.values())


def _consciousness_root(task: Dict[str, Any]) -> bool:
    return counts_as_consciousness_root(task)


def consciousness_admission_window(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The allowance a consciousness-started root's admission reads BEFORE Q; None otherwise."""
    if not _consciousness_root(task):
        return None
    from ouroboros.consciousness_allowance import allowance_window

    return allowance_window(DRIVE_ROOT)


def _consciousness_admission_block(task: Dict[str, Any], window: Optional[Dict[str, Any]] = None) -> Optional[Tuple[str, str]]:
    """The ONE admission door for the roots consciousness starts (owner decisions В11/В18).

    Called under the queue lock, so the live count and the admission are one
    transaction. Returns ``(reason, detail)`` in the queue's existing refusal
    vocabulary when a consciousness-origin ROOT may not start — the concurrency
    cap over live roots with the same marker (``OUROBOROS_CONSCIOUSNESS_MAX_TASKS``,
    0 = never) or the rolling-24h allowance (``OUROBOROS_CONSCIOUSNESS_DAILY_USD``,
    0 = consciousness may not spend; an unreadable ledger refuses honestly as
    ``allowance_unknown``) — and ``None`` when it may. Subagents are bounded by
    their root's own cap and the per-root child cap, never counted twice; a
    snapshot restore re-admits already-admitted work and is not gated here. ``window``
    is the allowance the caller read before taking the lock; read here only when absent.
    """
    if not _consciousness_root(task):
        return None
    from ouroboros.config import get_consciousness_max_tasks
    from ouroboros.consciousness_allowance import (
        STATUS_AVAILABLE, STATUS_UNKNOWN, allowance_window,
    )

    max_tasks = get_consciousness_max_tasks()
    live = live_consciousness_root_count()
    if live >= max_tasks and not task.get("_consciousness_continuation"):
        return ("consciousness_task_limit", (
            f"{live} of {max_tasks} consciousness-started tasks already live"
            if max_tasks else "OUROBOROS_CONSCIOUSNESS_MAX_TASKS=0: consciousness never starts tasks"
        ))
    if window is None:
        window = allowance_window(DRIVE_ROOT)
    if window["status"] == STATUS_UNKNOWN:
        return ("consciousness_allowance_unknown",
                f"the usage ledger could not be read: {window.get('error') or 'unknown error'}")
    if window["status"] != STATUS_AVAILABLE:
        if not window["limit_usd"]:
            return ("consciousness_allowance_exhausted",
                    "OUROBOROS_CONSCIOUSNESS_DAILY_USD=0: consciousness may not spend")
        at_least = " (at least)" if window.get("unknown_unmetered") else ""
        known = window.get("settled_usd")
        from ouroboros.cost_projection import uncounted_money_text  # each uncounted part by its ledger name (P8)
        holds = f" (plus {parts}, not counted)" if (parts := uncounted_money_text(window)) else ""
        spent = "unknown" if known is None else f"${float(known):.2f}{at_least}"
        return ("consciousness_allowance_exhausted", (
            f"{spent} of ${window['limit_usd']:.2f} "
            f"known spend in the last 24 h{holds}; a cost leaves this count at most 24 h after it was made, the oldest "
            f"counted call by {window['resets_at'] or 'an unknown time'}"
        ))
    return None


def queue_has_task_type(task_type: str) -> bool:
    """Return whether this task type is pending or running."""
    tt = str(task_type or "")
    if any(str(t.get("type") or "") == tt for t in PENDING):
        return True
    for meta in RUNNING.values():
        task = meta.get("task") if isinstance(meta, dict) else None
        if isinstance(task, dict) and str(task.get("type") or "") == tt:
            return True
    return False


# Cron/timezone schedule helpers live in supervisor/schedule_time.py (P7
# module-size relief); imported under their historical private names.
from supervisor.schedule_time import (  # noqa: E402
    next_cron_time as _next_cron_time,  # noqa: F401
    once_due as _once_due,  # noqa: F401
    parse_schedule_time as _parse_schedule_time,  # noqa: F401
    prune_consumed_once_records as _prune_consumed_once, record_last_error as _record_last_error,  # noqa: F401
    schedule_next_run as _schedule_next_run,  # noqa: F401
    timezone_for_schedule as _timezone_for_schedule,  # noqa: F401
)


def _emit_cancel_task_done(
    task: Optional[Dict[str, Any]],
    task_id: str,
    *,
    cost_fields: Optional[Dict[str, Any]] = None,
    status: str = "cancelled",
    published_at: Optional[str] = None,
    presence_waiter_retired: bool = False,
) -> None:
    """Emit a task_done event after a cancel so the UI live card resolves.
    Covers both the agent-tool path (_handle_cancel_task) and the HTTP path.
    ``status`` carries the STORED terminal truth: when a worker wrote its own
    natural result just before the kill, the card must resolve to THAT outcome
    rather than be left unresolved until a reload.
    ``cost_fields`` is the caller's accounting authority — a reconstructed
    ledger projection or a CONFIRMED pre-start zero. An absent projection emits
    an honest nullable unknown; the old default fabricated a final $0 for every
    cancel (Poltergeist A1.10, owner 10=B). ``published_at`` is supplied by the
    first publisher when it can date a new result's availability, not a replay.
    ``presence_waiter_retired`` leaves Host/row release to the Stop that already did it."""
    try:
        from supervisor import workers
        row = task if isinstance(task, dict) else {}
        chat_id = int(row.get("chat_id") or 0)
        workers.get_event_q().put({
                "type": "task_done",
                "task_id": str(task_id),
                # The tree identity survives even though the row already left
                # PENDING/RUNNING: the fence-release seam resolves the root
                # from the event when the queue no longer holds the task.
                "root_task_id": str(row.get("root_task_id") or ""),
                **({"parent_task_id": str(row["parent_task_id"])} if row.get("parent_task_id") else {}),
                "task_type": str(row.get("type") or ""),
                "chat_id": chat_id,
                "status": status,
                "outcome_axes": terminal_outcome_axes(
                    lifecycle=status, execution=status, reason_code=status,
                    review_trigger="supervisor_terminal",
                ),
                **(cost_fields or {
                    "cost_accounting_status": "unavailable", "cost_final": False,
                    # ABI-3: honest name only — the retired alias is read-only.
                    "accounted_upper_bound_usd": None,
                }),
                "metadata": row["metadata"] if isinstance(row.get("metadata"), dict) else {},
                **({"ts": published_at} if published_at is not None else {}),
                **({"_presence_waiter_retired": True} if presence_waiter_retired else {}),
        })
    except Exception:
        log.debug("Failed to emit task_done for cancelled task %s", task_id, exc_info=True)


# Cancellation custody and the terminal-cancel result-field builder live in
# supervisor.task_lifecycle (module-size boundary); re-exported so
# `supervisor.queue` stays the single import surface for callers.
from supervisor.task_lifecycle import (  # noqa: E402, F401 -- intentional public re-exports
    CANCEL_ALREADY_SETTLED,
    CANCEL_CANCELLED,
    CANCEL_FAILED,
    CANCEL_NOT_FOUND,
    _CANCEL_TERMINALIZED,
    _cancel_result_fields,
    cancel_task_custody,
    drive_cancel_intent_scope,
    task_has_live_ownership,
    task_subtree_is_live,
)
from supervisor.queue_transitions import (  # noqa: E402, F401 -- intentional public re-exports
    evolution_stop_report,
    stop_evolution_tasks,
    sweep_orphaned_budget_fences,
    task_settlement_interlock,
    task_settlement_liveness,
)


# Evolution-stop transitions (GR2-13) live in supervisor.queue_transitions
# (module-size boundary); re-exported below with the other transition helpers
# so `supervisor.queue` stays the single import surface for callers.


def queue_deep_self_review_task(reason: str, model: str = "", force: bool = False, chat_id: Optional[int] = None,
                                origin: Optional[Dict[str, Any]] = None, reviewer: str = "",
                                client_message_id: str = "") -> Optional[str]:
    """Queue a deep self-review task.

    ``chat_id`` targets a specific chat (e.g. the external transport chat that ran
    ``/review``) so the queued ack and the task results return to the requester
    instead of always defaulting to the web owner's ``owner_chat_id``. ``origin`` is
    the requester's consciousness origin (a wake-up or its tree), stamped on the
    root so the admission door and the ledger see it; empty for the owner.
    ``reviewer`` is the one enabled catalog row the requester named (id or handle,
    pool member or not); empty runs the Main model (decision 3A). A name that is not
    an enabled row is refused in the requester's chat before any worker is held.
    ``client_message_id`` is the owner's ``/review`` submission these rows answer.
    """
    from ouroboros.task_finalization import host_operation_reply_kwargs

    answers = host_operation_reply_kwargs(None, "", client_message_id)
    # Membership, not truthiness: a review asked for from the hidden partition
    # is answered there, not silently re-routed to the owner's main chat.
    target_chat_id = notification_chat_route(chat_id, load_state().get("owner_chat_id"))
    if target_chat_id is None:
        return None
    reviewer = str(reviewer or "").strip()
    if reviewer:
        from ouroboros.tools.review_change import ReviewChangeArgumentError, system_review_row

        try:
            system_review_row(reviewer)
        except ReviewChangeArgumentError as exc:  # the row's cause is the notice's detail (DESIGN principle 7)
            send_with_budget(int(target_chat_id), fixed_source("deep_self_review_unavailable", 1), role="system",
                             **with_notice(answers, "deep_self_review_unavailable", step="choose_reviewer", details=exc),
                             system_type="deep_self_review_unavailable")
            return None
    if (not force) and queue_has_task_type("deep_self_review"):
        return None
    from ouroboros.task_results import new_task_id

    tid = new_task_id()
    admitted = enqueue_with_admission_receipt({
        "id": tid,
        "type": "deep_self_review",
        "chat_id": int(target_chat_id),
        "text": reason or "Deep self-review",
        "model": model,
        "reviewer": reviewer,
        "_require_worker_pool": True,
        **({"metadata": dict(origin)} if origin else {}),
    }, mark="deep_self_review_enqueued")  # a row it kept, unconfirmed too, is marked; a durable one is already saved
    unknown = str(admitted.get("_admission_uncertain") or "")
    if admitted.get("_admission_blocked") and not unknown:
        reason = admitted.get("_worker_pool_disabled_reason") or admitted["_admission_blocked"]
        detail = str(admitted.get("_admission_detail") or "")
        # Restart restores a disabled worker pool and nothing else: a billing,
        # lookup or fence refusal keeps its own reason without that advice.
        restart = admitted["_admission_blocked"] == "worker_pool_unavailable"
        send_with_budget(int(target_chat_id), fixed_source("deep_self_review_not_admitted"), **with_notice(
            answers, "deep_self_review_not_admitted", step="restart" if restart and not detail else "",
            details=f"{reason}{': ' + detail if detail else ''}"), role="system", system_type="deep_self_review_unavailable")
        return None
    if unknown:  # neither queued nor refused: its id and reviewer in words (Telegram has no Details), nothing advised
        said = "Could not confirm that the deep self-review was queued (task {task_id}); reviewer: {reviewer}."
        values = {"task_id": tid, "reviewer": reviewer or "Main"}
        send_with_budget(int(target_chat_id), said.format(**values), task_id=tid, role="system",
                         system_type="task_start_unconfirmed", **with_notice(
                             answers, "deep_self_review_unconfirmed", details=unknown, template=said, values=values))
        return None
    # Typed SYSTEM row: an acknowledgement is never a task's answer, and the bench
    # trajectory reader takes the last UNTYPED outbound row as one.
    send_with_budget(int(target_chat_id), f"Deep self-review is queued; reviewer: {reviewer or 'Main'}.", role="system", system_type="deep_self_review_queued",
                     **with_notice(answers, "deep_self_review_queued", details=f"task {tid}; requested as {reason}",  # its origin: a detail
                                   template="Deep self-review is queued; reviewer: {reviewer}.", values={"reviewer": reviewer or "Main"}))
    return tid


def project_running() -> List[str]:
    """The RUNNING ids the evolution idle gate waits for: every row but the conversation lane's (an owner turn, a
    wake, a Presence turn), which base ran in the server and never let hold it."""
    from supervisor.conversation_lane import conversation_row

    return [task_id for task_id, meta in RUNNING.items() if not conversation_row(meta)]


def _evolution_refused_at_limit() -> Optional[bool]:
    """Owner 2A for a cycle opening on Main at a reached limit, asked as a display (``read="cache"``: no tariff read,
    none warmed): True when its next call needs paid admission, None when the money cannot be read now."""
    from ouroboros.usage_admission import global_limit_refuses

    try:
        return global_limit_refuses({"metadata": {}}, root=DRIVE_ROOT, read="cache")
    except Exception:
        return None


def get_evolution_status_snapshot(*, budget_projection: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Display Evolution state from published usage; the scheduler checks admission separately."""
    st = load_state()
    from supervisor.state import control_value
    from ouroboros.usage_store import published_display_reads

    enabled_known, enabled = control_value(st, "evolution_mode_enabled")
    enabled = bool(enabled)
    owner_chat_id = int(st.get("owner_chat_id") or 0)
    consecutive_failures = int(st.get("evolution_consecutive_failures") or 0)
    with published_display_reads():
        try:
            actual_remaining = budget_remaining(st, strict=True, projection=budget_projection, display_only=True)
        except Exception:
            actual_remaining = None
        # A reached limit blocks only paid admission. An unreadable display answers unknown.
        refused = actual_remaining is not None and actual_remaining <= 0 and _evolution_refused_at_limit()
    # Cents are for display; the status is classified on the amount admission itself reads.
    remaining = None if actual_remaining is None else round(actual_remaining, 2)
    accounting_available = actual_remaining is not None and refused is not None
    exhausted = bool(refused)
    queued_task = next((t for t in PENDING if str(t.get("type") or "") == "evolution"), None)
    running_task = next(
        (
            (meta.get("task") if isinstance(meta, dict) else None)
            for meta in RUNNING.values()
            if isinstance(meta, dict)
            and isinstance(meta.get("task"), dict)
            and str(meta["task"].get("type") or "") == "evolution"
        ),
        None,
    )
    project = project_running()  # what the idle gate waits for: never a conversation turn
    status = "disabled"
    detail = "Evolution mode is off."
    pause_unconfirmed = False

    campaign = _read_evolution_campaign()
    active_tx = campaign.get("active_transaction") if isinstance(campaign.get("active_transaction"), dict) else {}
    restart_blocked = bool(
        active_tx
        and str(active_tx.get("commit_sha") or "").strip()
        and (bool(active_tx.get("restart_required")) or not bool(active_tx.get("restart_verified")))
    )

    if packaged_body():  # a campaign or switch in this data is a checkout's and goes on there
        enabled_known, enabled, status, detail = True, False, "packaged_installation", PACKAGED_BLOCK
    elif not enabled_known:
        status = "state_unknown"  # never read an unknown control as on or off (#1307)
        detail = "Evolution control is unknown: runtime state is unavailable or recovering from a backup."
    elif restart_blocked:
        status = "waiting_for_restart_verify"
        detail = str(active_tx.get("restart_guidance") or "Waiting for restart verification before the next absorbed evolution cycle.")
    elif isinstance(running_task, dict):
        status = "running"
        detail = "Evolution task is running now."
    elif isinstance(queued_task, dict) and queued_task.get(ADMISSION_RECEIPT_HOLD):
        # Held for its receipt: no worker takes it, and queued_task_id still names it.
        status, detail = "state_unknown", "The queued cycle's admission is not confirmed yet."
    elif isinstance(queued_task, dict):
        from ouroboros.store_hot_facts import read_invalid, snapshot
        from ouroboros.work_stop import current_stop, queue_control

        status, detail = "queued", "Evolution task is queued."
        # Only a possible money stop needs the census's addressed control read here.
        if current_stop(queued_task, {"budget": BUDGET_ROOT_FENCES}).get("cause") == "money":
            task_id = str(queued_task.get("id") or "")
            root = queued_task.get("budget_drive_root") or DRIVE_ROOT
            with snapshot(((root, task_id), (root, queued_task.get("root_task_id") or task_id))):
                control = queue_control(root, queued_task, BUDGET_ROOT_FENCES)
                # An addressed read can recover without a write; a proved-invalid row is revision-covered.
                pause_unconfirmed = control["phase"] == "unknown" and not read_invalid(root, task_id, queued_task)
            view = control["view"]
            if control["phase"] == "unknown":
                status, detail = "state_unknown", "The queued cycle's pause state is unavailable."
            elif control["phase"] == "budget_paused" and view["stop"].get("cause") == "money" and view["resumable"]:
                status = "budget_stopped"
                detail = "This cycle paused at the spending limit. Resume the task in Activity to continue."
    elif enabled and not accounting_available:
        status = "accounting_unavailable"
        detail = "Could not check the spending limit for Evolution."
    elif enabled and not owner_chat_id:
        status = "waiting_for_owner_chat"
        detail = "Waiting for the first owner chat binding before scheduling evolution."
    elif enabled and exhausted:
        status = "budget_blocked"
        detail = "Global budget exhausted: no new cycle starts until the limit allows one. The campaign stays on."
    elif enabled and (PENDING or project):
        status = "waiting_for_idle"
        detail = "The next cycle starts once no other task is left, paused ones included. Activity lists them."
    elif enabled:
        status = "idle_ready"
        detail = "Idle and ready to queue the next evolution cycle."

    return {
        "enabled": enabled if enabled_known else None,
        "status": status,
        "detail": detail,
        "campaign": campaign,
        "cycle": int(st.get("evolution_cycle") or 0),
        "owner_chat_bound": bool(owner_chat_id),
        "last_task_at": str(st.get("last_evolution_task_at") or ""),
        "consecutive_failures": consecutive_failures,
        "cost_accounting_status": "available" if accounting_available else "unavailable",
        **({"_pause_unconfirmed": True} if pause_unconfirmed else {}),  # consumed by the state publisher
        # No global limit (the owner's non-positive TOTAL_BUDGET: the resolver's None)
        # is float('inf'), which strict JSON cannot carry — surface None so
        # /api/state stays serializable.
        "budget_remaining_usd": remaining if remaining is not None and math.isfinite(remaining) else None,
        "budget_reserve_usd": 0.0,  # frozen field: Evolution keeps no reserve of its own (owner, 2026-11-02)
        "pending_count": len(PENDING),
        "running_count": len(project),
        "queued_task_id": str((queued_task or {}).get("id") or ""),
        "running_task_id": str((running_task or {}).get("id") or ""),
    }


# v7next F1 (D08): moved spans live in their owner leaves; re-exported here
# so this facade stays the single import surface for callers and tests.
from supervisor.queue_schedules import (  # noqa: E402, F401 -- intentional public re-exports
    _schedule_running_or_queued,
    _scheduled_tasks_path,
    _task_from_schedule,
    _write_scheduled_tasks,
    SCHEDULE_ACTIONS,
    ScheduleLockTimeout,
    ScheduleRefused,
    ScheduleStoreUnreadable,
    check_scheduled_tasks,
    list_scheduled_tasks,
    load_schedule_store,
    schedule_activity_projection,
    schedule_tool_projection,
    schedule_lifecycle_status,
    schedule_table_transaction,
    schedule_transaction,
)
from supervisor.schedule_lifecycle import (  # noqa: E402, F401 -- intentional public re-exports
    mutate_scheduled_task,
    patch_scheduled_task,
    upsert_scheduled_task,
)
from supervisor.queue_snapshot import (  # noqa: E402, F401 -- intentional public re-exports
    _kept_service_pids,
    _retained_daemon_pids,
    parse_iso_to_ts,
    restore_pending_from_snapshot,
)
from supervisor.queue_publication import (  # noqa: E402, F401 -- intentional public re-exports
    admission_saved,
    persist_queue_snapshot,
    publish_queue_changes,
    publish_queue_snapshot,
    start_queue_writer,
    stop_queue_writer,
    tick_publisher_started,
)
from supervisor.queue_timeouts import (  # noqa: E402, F401 -- intentional public re-exports
    _enforce_task_timeouts_locked,
    _expire_pending_deadlines_locked,
    _has_pending_descendant,
    _is_descendant_of,
    _subtree_progressing,
    _task_deadline_ts,
    _task_drive_for_task,
    enforce_due_task_timeouts,
    enforce_task_timeouts,
)
