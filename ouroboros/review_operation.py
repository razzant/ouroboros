"""An already-paid review owns its lifetime, controls and free collection.

One wait owner spans panel workers/drain, union/slot quota clocks and settlement,
beyond the author execution scope (``model_wait.operation_wait_scope``); calendar,
money, lineage and Stop/Panic still bind. Joining an entirely live panel reuses
its operation; dispatch without a task wait owner creates none.

Before sends, a sending operation records a read-back ``review_operations`` result
pointer naming its controller, panel, slots and attempt; the pointer is removed when
the operation closes, and a missing one forbids remote decisions only. Decisions use
the wait's ``pending_action``, not the author's mailbox. Only a proven controller may
act: local registration, or another process in this server generation with exact pid
birth, custody session and an open pointer matching panel/slot/attempt, with
readable, clear Stop/Panic state (``review_operation_controller``). The maintenance pass
retires a dead controller's open pointer (``retire_dead_review_pointers``).

Collection reads exact outcomes and proven runs. Only admitted recovery may ask for a decision on a saved claim.
Never create, re-post, cancel, acknowledge or retire a run, ensure a daemon or call a model (Light included).
Missing records prove no absence of sends."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import json
import logging
import os
import pathlib
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from inspect import getattr_static
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros.model_wait import TaskModelWait, control_probe_requires_current, control_probe_active
# Seat gaps are built by the seat-outcome owner; their names stay importable here.
from ouroboros.review_seat_outcome import UNREAD_OUTCOME, row_gap_actor as _row_actor, unread_outcome_actor  # noqa: F401
from ouroboros.review_seat_outcome import raise_review_read_contention, read_gap, read_review_producer_receipt
from ouroboros.review_session_usage import START_UNBOUND  # noqa: F401 — custody readers also import the marker here
from ouroboros.review_session_usage import collected_run_usage, observe_retained_review_usage, recorded_source_delivery, recovered_producer_usage
from ouroboros.utils import utc_now_iso
from ouroboros.store import StoreBusy

log = logging.getLogger(__name__)

# Task-result field: controller owner id -> the operation's durable checkpoint pointer.
OPERATIONS_FIELD = "review_operations"
# ``retained``: pointer written, no worker released by this controller yet (a
# crash right after a release can leave it, so it never proves "not sent");
# ``dispatched``: released to physical workers. A pointer only proves liveness and
# is removed when its operation closes. ``preparing`` (and the ``closed``,
# ``unpublished`` and ``collected`` states) are only ever read on historical
# task-acceptance pointers; nothing writes them now.
OPERATION_RETAINED, OPERATION_DISPATCHED = "retained", "dispatched"
OPERATION_PREPARING = "preparing"
_OPEN_STATES = frozenset({OPERATION_PREPARING, OPERATION_RETAINED, OPERATION_DISPATCHED})
# Typed per-slot collection facts (never a verdict): a pending producer is not a
# never-dispatched one, and neither is an unknown outcome.
COLLECTED, DEFERRED, UNAVAILABLE, NEVER_DISPATCHED = (
    "collected", "deferred", "unavailable", "never_dispatched")
_OBSERVE_TIMEOUT_SEC = 10.0
_CONTROL_RECHECK_SEC = 1.0

_LOCK = threading.Lock()
_LIVE: Dict[str, "ReviewOperation"] = {}
_BOUND: contextvars.ContextVar[Optional["ReviewOperation"]] = contextvars.ContextVar(
    "ouroboros_review_operation", default=None)
_SELF: Dict[int, Dict[str, Any]] = {}
# Operations a paused author detached from that have since closed in THIS process
# (owner id -> closed at): what the resumed author's notice may state as known.
_CLOSED_DETACHED: Dict[str, str] = {}


def controller_identity() -> Dict[str, Any]:
    """This process as a review controller: pid, birth, validated ``kernel_birth``
    (``process_identity``) and custody session."""
    from ouroboros.platform_layer import process_start_time
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.process_identity import process_kernel_birth

    pid = os.getpid()
    if pid not in _SELF:
        _SELF.clear()
        _SELF[pid] = {"pid": pid, "birth": process_start_time(pid), "kernel_birth": process_kernel_birth(pid) or ""}
    return {**_SELF[pid], "session": str(current_custody_session_id() or "")}


def controller_state(identity: Any, *, observer: dict | None = None) -> str:
    """Return proven ``local``, ``alive``, ``dead`` or ``unknown``.
    Proven PID absence or a zombie proves the controller gone; a failed probe alone does not. Kernel births of one
    validated kind decide (``process_identity.same_birth``); without them an equal
    ``birth`` spelling proves it alive and a different one proves it gone only when both
    are one validated kind. Another zone or locale spells one live process's ``ps`` start
    differently, so that difference, like a missing or unreadable birth, is unknown: an old
    record on a reused pid stays unknown until that process ends. For our own pid
    (pid and birth survive exec; this process mints its identity
    once), a different birth names another holder, and distinct nonempty custody sessions
    prove the pre-exec controller gone; another process's session cannot prove that.
    A delegated read can carry the serving process's measured identity as observer."""
    from ouroboros.process_identity import process_kernel_birth, same_birth

    try:
        pid = int(identity.get("pid") or 0) if isinstance(identity, dict) else 0
    except (TypeError, ValueError):
        pid = 0
    if pid <= 0:
        return "unknown"
    birth, kernel = str(identity.get("birth") or ""), str(identity.get("kernel_birth") or "")
    if pid == (os.getpid() if observer is None else observer.get("pid")):
        own = controller_identity() if observer is None else observer
        same = same_birth(own.get("kernel_birth"), kernel)
        if same is None:
            if not birth or not own["birth"]:
                return "unknown"
            same = birth == own["birth"]
        if not same:
            return "dead"
        session = str(identity.get("session") or "")
        if not session or not own["session"]:
            return "unknown"
        return "local" if session == own["session"] else "dead"
    from ouroboros.platform_layer import pid_provably_gone, process_start_time
    from ouroboros.process_containment import pid_is_zombie

    if pid_provably_gone(pid) or pid_is_zombie(pid):
        return "dead"
    same = same_birth(process_kernel_birth(pid), kernel) if kernel else None
    if same is None and birth:
        live_birth = process_start_time(pid)
        same = True if live_birth and live_birth == birth else same_birth(live_birth, birth)
    return "unknown" if same is None else "alive" if same else "dead"


def attempt_owner_controller(attempt: Any) -> Optional[dict]:
    """The process that reserved ``attempt`` (``review_owner_custody.stamp_paid_review_owner``) as the controller of a seat
    row that stamped none of its own: another pid reads dead only once provably gone, else unknown; this process by its
    session is ``local``; another session on this pid is an earlier holder, gone (its stamp reads dead); no pid: ``None``."""
    pid = int(getattr(attempt, "review_owner_pid", 0) or 0)
    if pid <= 0:
        return None
    session = str(getattr(attempt, "review_owner_session_id", "") or "")
    if pid != os.getpid():
        return {"pid": pid, "session": session}
    own = controller_identity()
    if session and own["session"]:
        return {**own, "session": session}
    return {"pid": pid, "session": session}


def operation_stop_state(root: pathlib.Path, task_id: str, *, propagate_busy: bool = False) -> str:
    """Current Restart, immediate/settled cancellation, clear or unknown."""
    try:
        from ouroboros.delegate_recovery import owner_restart_in_progress
        if owner_restart_in_progress(root):
            return "owner_restart"
        from ouroboros.cancel_intents import cancel_pending, resolve_owner_stop_intent
        from ouroboros.task_results import load_task_result
        if cancel_pending(root, task_id, strict=True) and not resolve_owner_stop_intent(
                root, task_id, propagate_busy=propagate_busy or control_probe_active())[1]:
            return "cancelled"
        if str((load_task_result(root, task_id, strict=True) or {}).get("status") or "") == "cancelled":
            return "cancelled"
    except Exception as exc:
        if isinstance(exc, StoreBusy) and (control_probe_requires_current() or propagate_busy and exc.reason == "contention"):
            raise
        log.debug("review operation stop state unreadable for %s", task_id, exc_info=True)
        return "unknown"
    return ""


class _OperationWait(TaskModelWait):
    """The operation's wait owner: a decision is the canonical row's ``pending_action``.

    The gateway's durable claim on the wait row IS the delivery; the author's
    owner mailbox is released when the author settles and is never read here.
    """

    consumes_pending_action = True

    def _drain_controls(self) -> None:
        from ouroboros.task_store import signature

        try:
            stamp = signature(pathlib.Path(self.canonical_root), self.task_id)
        except Exception:
            return
        if stamp is None:
            return
        with self.lock:
            if stamp == self.mailbox_stamp:
                return
            waiting = [wait_id for wait_id, row in self.waits.items() if row.get("state") == "waiting"]
        try:
            stored = self.read_rows() if waiting else {}
        except (OSError, ValueError):
            return  # no control is applied without its canonical row; the next poll reads again
        with self.lock:
            for wait_id in waiting:
                row, canonical = self.waits.get(wait_id) or {}, stored.get(wait_id)
                action = canonical.get("pending_action") if isinstance(canonical, dict) else None
                if not isinstance(action, dict):
                    continue
                control_id = f"model_wait:{wait_id}:{action.get('request_id') or ''}"
                if (row.get("state") != "waiting" or canonical.get("state") != "waiting"
                        or not self._owns_wait(canonical) or control_id in self.seen_controls):
                    continue
                if action.get("action") == "auto_continue":
                    staged = dict(row, auto_continue=action["auto_continue"])
                    if self._publish(staged, applied_request_id=action["request_id"]) is not None:
                        continue  # The gateway withdrew this press after our read.
                    row.pop("pending_action", None)
                    row.update(staged)
                    row["_check_now"] = self.auto_continue[row["role"]] = staged["auto_continue"]
                elif action.get("action") in {"switch", "retry"}:
                    row["_action"] = dict(action)
                self.seen_controls.add(control_id)
            self.mailbox_stamp = stamp


class ReviewOperation:
    """Local review lifetime. A collection can hold it without a model wait or launch rights."""

    def __init__(self, *, parent: Any, request: Any, task_id: str, result_root: pathlib.Path,
                 owner_id: str = '', continuing: bool = False, wait_only: bool = False):
        from ouroboros.model_wait import mutate_wait
        from ouroboros.task_results import load_task_result
        from ouroboros.usage_admission import review_credit_cost_authority

        self.owner_id = owner_id or f"review-operation-{uuid.uuid4().hex}"
        self.surface = str(getattr(request, "surface", "") or "")
        self.retry_key = str(getattr(request, "retry_key", "") or "")
        self.identity = controller_identity()
        self.result_root = pathlib.Path(result_root)
        self.checkpointed = False
        self.continuation_author = None
        if continuing or wait_only:
            from ouroboros.review_pause import _author_coordinates
            drive, root_id, member = _author_coordinates(parent)
            self.continuation_author = SimpleNamespace(drive_root=drive, root_task_id=root_id, task_id=member)
        self.continuation_pause_seen = False
        self.closed = False
        self._closing = self._published = False  # one final publisher at a time
        self.control_state = ""
        self._drains = 0
        self._dispatched = False
        # A background caller already left its author slot; a synchronous author
        # can also detach later while its reviewers run (``review_custody``).
        self.author_detached = bool(getattr(parent, "author_detached", False))
        self._control, self._checked_at = "", float("-inf")
        self.task_id, self.wait = str(task_id or parent.task_id), None
        if wait_only:
            return
        parent_task = parent.task if isinstance(parent.task, dict) else {}
        metadata = getattr(parent.tool_context, "task_metadata", None)
        metadata = metadata if isinstance(metadata, dict) else parent_task.get("metadata")
        # A fresh snapshot, never the author's mutable context: explicit deadlines,
        # contract, chat and root lineage ride it; the author's live objects do not.
        task = {key: value for key, value in parent_task.items()
                if not str(key).startswith("_") or key == "_presence_turn"}
        task.update(id=self.task_id, _attempt=parent.attempt,
                    model_wait_owner_id=self.owner_id, metadata=metadata or {})
        try:
            task = copy.deepcopy(task)
        except Exception:
            task = json.loads(json.dumps(task, default=str))
        root, tid = self.result_root, self.task_id
        self.wait = _OperationWait(
            task=task, drive_root=parent.drive_root, event_queue=parent.event_queue, worker_slot_held=False,
            owner_control=self.control,
            # Its own rows in the canonical result, independent of the author's hooks.
            row_mutator=lambda wait_id, transform: mutate_wait(root, tid, wait_id, transform),
            rows_reader=lambda: (load_task_result(root, tid, strict=True) or {}).get("model_waits", {}))
        self.wait.canonical_root = str(root)
        self.wait.credit_cost_policy = review_credit_cost_authority(parent.tool_context, self.task_id)
        self.wait.overrides.update(copy.deepcopy(parent.overrides))
        # Owner-controlled, this wait has no execution clock: new sends and a remote START read the author's own frame,
        # its window and its origin on the wall clock (``fresh_send_window``, ``first_start_closes_at``).
        self.wait.author_frame = getattr(parent, "author_frame", None) or parent
        self.wait.row_facts = {"review_operation": self.public()}

    def public(self) -> Dict[str, Any]:
        """The exact controller a wait row names: owner, surface, panel, process and chat."""
        return {"owner_id": self.owner_id, "surface": self.surface, "retry_key": self.retry_key,
                "controller": dict(self.identity), "chat_id": self.wait.task.get("chat_id")}

    def control(self, *, strict_current: bool = False, propagate_busy: bool = False) -> Optional[str]:
        """Latch Stop/Panic/cancellation. Sent observers reuse the short cache; admission reads afresh.

        An unreadable state is unknown, not a stop or decision authority. The explicit strict probe
        returns that gap to its unsent caller. Failed probes never refresh the cache.
        """
        now = time.monotonic()
        if not self._control and (strict_current or control_probe_requires_current()
                                  or now - self._checked_at >= _CONTROL_RECHECK_SEC):
            try:
                probe = {"propagate_busy": True} if propagate_busy else {}
                state = operation_stop_state(self.result_root, self.task_id, **probe)
            except StoreBusy as exc:
                if control_probe_requires_current() or propagate_busy and exc.reason == "contention":
                    raise
                state = "unknown"  # A paid receiver keeps its operation and late result.
            self.control_state = state
            if state in {"panic", "cancelled", "owner_restart"}:
                self._control = state
            if state != "unknown":
                self._checked_at = now
            elif strict_current:
                return self._control or state
        return self._control or None

    def register(self) -> None:
        """Keep this operation in the process until its drains and workers return."""
        with _LOCK:
            _LIVE[self.owner_id] = self

    def enter(self) -> bool:
        with _LOCK:
            if self.closed:
                return False
            self._drains += 1
            return True

    def note_dispatch(self) -> None:
        """The panel released its first physical worker: a fact, never a gate."""
        if self._dispatched:
            return
        self._dispatched = True
        if self.checkpointed:
            _mark_operation(self.result_root, self.task_id, self.owner_id, OPERATION_DISPATCHED,
                            from_states={OPERATION_RETAINED})

    def drain_returned(self) -> None:
        with _LOCK:
            self._drains = max(0, self._drains - 1)
        self.maybe_close()

    def maybe_close(self) -> None:
        """Close after drains, workers and their settlement publication duties finish.

        ``closed`` ends the controller at once; registration includes the completion
        tail until the final pointer lands. A failed write or an exception keeps custody
        unknown and retryable (a later close or the idle probe), never an empty
        registry that authorizes worker death.
        """
        from ouroboros.review_custody import operation_has_live_workers

        with _LOCK:
            if self._closing or self._published or not self.closed and (
                    self._drains or operation_has_live_workers(self)):
                return
            self.closed = self._closing = True
        try:
            if self.wait is not None and not self.wait.closed:
                self.wait.close()
            # A liveness-only pointer leaves no history after close.
            self._published = not self.checkpointed or _mark_operation(
                self.result_root, self.task_id, self.owner_id, None, from_states=_OPEN_STATES)
        finally:
            with _LOCK:
                self._closing = False
                if self._published:
                    _LIVE.pop(self.owner_id, None)
                    if self.author_detached:
                        _CLOSED_DETACHED[self.owner_id] = utc_now_iso()


def local_reviews_settled() -> bool:
    """The idle probe's review half: no local operation or attempt is owed. Closed operations
    whose final pointer is unpublished retry first, bounded to this process's registry (no
    history scan; server maintenance reuses this retry); a failure keeps them registered."""
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK

    with _LOCK:
        pending = [op for op in _LIVE.values() if op.closed]
    for operation in pending:
        operation.maybe_close()
    with _LOCK, _ACTIVE_LOCK:
        return not _LIVE and not _ACTIVE


def drain_local_review_attempts(task_id: str, *, timeout_sec: float, spare_detached: bool = False) -> Dict[str, Any]:
    """Bounded quiescence barrier over THIS task's in-flight review attempts.

    Observation only: the fence already refuses new sends; this waits for the
    requests that were ALREADY sent to settle through their own custody path
    (``review_custody`` records each actor and its response reference before
    signalling the attempt's event). An attempt still open at the bound is
    recorded by operation id as ``unsettled`` — its durable identity is what the
    late-result custody adopts when the provider answers after release; it is
    never marked settled, PASS, failed or refunded here. ``spare_detached``: an
    attempt of an operation ``review_pause.live_detached_operations`` names is listed
    as ``spared``, never waited for; its operation and this process keep it.
    """
    settled: List[Dict[str, str]] = []
    unsettled: List[Dict[str, str]] = []
    spared: List[Dict[str, str]] = []
    try:
        from ouroboros import review_custody as rc

        live: set = set()
        if spare_detached:
            with _LOCK:  # the live_detached_operations predicate, read before (never under) the attempt lock
                live = {id(op) for op in _LIVE.values()
                        if op.task_id == str(task_id) and not op.closed and op.author_detached}
        with rc._ACTIVE_LOCK:
            # A successor's continued worker keeps its predecessor's wave and billing keys but is its own operation.
            mine = [entry for entry in rc._ACTIVE.values()
                    if str(task_id) in str(getattr(entry, "wave_key", "") or "").split("|")
                    or f"|{task_id}|" in f"|{getattr(entry, 'key', '')}|"
                    or getattr(rc.worker_custodian(entry), "task_id", None) == str(task_id)]
    except Exception:
        log.debug("Review attempt registry unavailable at budget pause", exc_info=True)
        return {"drained": False, "registry": "unavailable", "settled": settled, "unsettled": unsettled}
    deadline = time.monotonic() + max(0.0, float(timeout_sec or 0.0))
    for entry in mine:
        remaining = max(0.0, deadline - time.monotonic())
        row = {"operation_id": str(getattr(entry, "operation_id", "") or ""),
               "key": str(getattr(entry, "key", "") or "")[:120]}
        if id(rc.worker_custodian(entry)) in live and not entry.event.is_set():
            spared.append(row)
        elif entry.event.wait(remaining):
            settled.append(row)
        else:
            unsettled.append(row)
    return {"drained": not unsettled, "registry": "ok", "timeout_sec": float(timeout_sec or 0.0),
            "settled": settled, "unsettled": unsettled, "spared": spared}


@dataclass
class OperationBinding:
    """One caller's hold on an operation: the slots it may not send, with the reason."""

    operation: Optional[ReviewOperation] = None
    refused: Dict[str, str] = field(default_factory=dict)


def current_review_operation() -> Optional[ReviewOperation]:
    return _BOUND.get()


@contextlib.contextmanager
def bind_review_operation(operation):
    """Carry only this worker's own review operation, not the author's context."""
    token = _BOUND.set(operation)
    try:
        yield
    finally:
        _BOUND.reset(token)


def release_review_operation(entry: Any) -> None:
    """A settled worker may be the last physical seat or the last detached process hold."""
    from ouroboros.review_custody import worker_custodian
    operation = worker_custodian(entry)
    if operation is not None:
        operation.maybe_close()


def stamp_review_controller(actor: Any, entry: Any) -> None:
    """A row still owed by a live worker names that worker's controller."""
    operation = getattr(entry, "operation", None)
    usage = dict(getattr(actor, "usage", None) or {})
    usage["review_controller"] = {**controller_identity(), **({"owner_id": operation.owner_id} if operation else {})}
    actor.usage = usage


@contextlib.contextmanager
def review_operation_scope(*, request: Any, slots: List[Any], usage_ctx: Any,
                           task_id: str, reserved_operations: Dict[str, str]) -> Iterator[OperationBinding]:
    """Own one panel's wait, controls and lifetime before computing slot windows.

    Drain and workers share operation clocks. If every slot relays one live local operation, bind its
    controller/clocks/scopes; otherwise own only the new sends. Without a task wait owner (collection or
    dispatch outside a task frame), bind nothing; a cold read stays nonblocking. An explicit continuation
    owns its exact recorded invocation before a local worker exists: the wave's task keeps its evidence and
    charges, the deciding author its controls and drain (``continuation_author``)."""
    from ouroboros.model_wait import current_model_wait, operation_wait_scope
    from ouroboros.review_custody import review_dispatch_plan
    from ouroboros.review_live_join import live_join_operation
    from ouroboros.review_pause import author_drain, author_fence_closed, author_paused

    parent = current_model_wait()
    reconcile = bool(getattr(request, "reconcile_only", False))
    continuing = reconcile and bool(getattr(usage_ctx, "_review_receptive_continuation", False))
    live = live_join_operation(request, slots, usage_ctx) if parent is not None and reconcile else None
    if parent is None or (reconcile and live is None and not continuing):
        yield OperationBinding()
        return
    plan = review_dispatch_plan(request, slots, usage_ctx)
    sends = {slot_id: operation_id for slot_id, (kind, operation_id) in plan.items() if kind == "send"}
    relayed = {id(op): op for kind, op in plan.values() if kind == "relay" and op is not None and not op.closed}
    binding = OperationBinding()
    if live is not None or (not sends and len(relayed) == 1):
        binding.operation = live or next(iter(relayed.values()))  # never mint a new owner for a rejoin
    elif reconcile and not sends:
        yield binding
        return
    else:
        meta = getattr(usage_ctx, "task_metadata", None)
        root = ((meta if isinstance(meta, dict) else {}).get("budget_drive_root")
                or getattr(usage_ctx, "budget_drive_root", None) or getattr(usage_ctx, "drive_root", None)
                or getattr(parent, "canonical_root", None))
        operation = binding.operation = ReviewOperation(parent=parent, request=request,
            task_id=parent.task_id if continuing else str(task_id or ""),
            result_root=pathlib.Path(root or str(parent.canonical_root)), continuing=continuing)
        paused = bool(sends and author_fence_closed(parent))
        # Only a positively read Pause holds the selected send for Resume; an unreadable fence just refuses it.
        operation.continuation_pause_seen = continuing and paused and author_paused(operation)
        operation.register()
        if paused and not continuing:
            from ouroboros.owner_pause import NOT_STARTED_TEXT

            binding.refused = {slot_id: NOT_STARTED_TEXT for slot_id in sends}
        elif sends and not paused:
            owned = {slot_id: operation_id or str(reserved_operations.get(slot_id) or "")
                     for slot_id, operation_id in sends.items()}
            _retain_before_dispatch(operation, owned, usage_ctx, operation.result_root if root else None)
    operation = binding.operation
    operation.enter()
    try:
        with bind_review_operation(operation), author_drain(parent, operation), operation_wait_scope(operation.wait):
            yield binding
    finally:
        operation.drain_returned()


def _retain_before_dispatch(operation: ReviewOperation, owned: Dict[str, str],
                            usage_ctx: Any, root: Optional[pathlib.Path]) -> None:
    """Record the operation's pointer before sends.

    Each sending operation's task-result pointer names controller, panel, owned
    slots and attempt so other processes can address it; it is removed when the
    operation closes. A missing pointer forbids remote decisions only."""
    try:
        if usage_ctx is None or root is None:
            raise ValueError("the operation has no task-result root to retain its checkpoint")
        _write_operation_pointer(operation, owned)
    except Exception:
        log.debug("Review operation %s has no durable pointer", operation.owner_id, exc_info=True)
        return
    operation.checkpointed = True


def _write_operation_pointer(operation: ReviewOperation, owned: Dict[str, str]) -> None:
    """Write the pointer, then prove it landed."""
    entry = {"surface": operation.surface, "retry_key": operation.retry_key, "task_attempt": operation.wait.attempt,
             "controller": dict(operation.identity), "operations": dict(owned), "recorded_at": utc_now_iso(),
             "state": OPERATION_RETAINED}
    written = _update_operations(operation.result_root, operation.task_id,
                                 lambda rows: {**rows, operation.owner_id: entry}, create=True)
    stored = (written.get(OPERATIONS_FIELD) or {}).get(operation.owner_id)
    if not isinstance(stored, dict) or stored.get("recorded_at") != entry["recorded_at"]:
        raise ValueError("the operation checkpoint pointer did not land in the task result")


def _task_operation_entries(root: Any, task_id: str, *, result_loader=None) -> Iterator[tuple]:
    """Resolve the task's existing primary/control addresses without inventing liveness.

    A ``control_only`` link exists only on historical task-acceptance late reviews:
    it resolves to its subject task's primary pointer."""
    from ouroboros.task_results import load_task_result
    read = result_loader or (lambda tid: load_task_result(root, tid, strict=True) or {})
    row = read(task_id)
    for owner, entry in (row.get(OPERATIONS_FIELD) or {}).items():
        subject = task_id
        if entry.get("control_only"):
            subject = entry.get("subject_task_id")
            target = read(subject)
            primary = (target.get(OPERATIONS_FIELD) or {}).get(owner) or {}
            # The immutable intent survives the upgrade; Stop must remain
            # addressable between primary-pointer and control-link writes.
            keys = ("controller", "intent_ref") if entry.get("intent_ref") else ("controller", "source_ref")
            if any(primary.get(key) != entry.get(key) for key in keys):
                continue
            entry = primary
        yield owner, subject, entry


def live_review_owner_ids() -> list[str]:
    """Process-owned positive witnesses, without reviewer requests or state bodies."""
    with _LOCK:
        return [owner for owner, operation in _LIVE.items() if not operation.closed]


def task_has_live_review_operation(root: Any, task_id: str, *, exclude_owner_id: str = '',
                                   sent_only: bool = False, result_loader=None, probe_controller: bool = True,
                                   live_owners=None, observer=None, unsure=None) -> bool:
    """Physical review ownership; unsent preparation is excluded by ``sent_only``. In a custody write,
    ``probe_controller=False`` treats an open durable pointer as possibly live; the normal off-lock settle reader
    still checks the controller and can release it. A controller its probe proves neither alive nor gone still owns
    the task; a given ``unsure`` list collects that owner, so a display can tell this doubt from a proven owner."""
    for owner, _subject, entry in _task_operation_entries(root, task_id, result_loader=result_loader):
        if owner == exclude_owner_id:
            continue
        if entry.get("state") not in _OPEN_STATES or sent_only and entry.get("state") == OPERATION_PREPARING:
            continue
        if not probe_controller:
            return True
        if live_owners is None:
            with _LOCK:
                operation = _LIVE.get(owner)
                local_live = operation is not None and not operation.closed
        else:
            local_live = owner in live_owners
        if local_live:
            return True
        state = controller_state(entry.get("controller"), **({} if observer is None else {"observer": observer}))
        if state == "unknown" and unsure is not None:
            unsure.append(owner)
        if state in {"alive", "unknown"}:
            return True
    return False


def _update_operations(root: Any, task_id: str, transform: Callable[[Dict[str, Any]], Any], *,
                       create: bool = False) -> Dict[str, Any]:
    """Change only the operation pointers of one task result, under its lock; returns the stored row.

    Never a status writer: the projector re-asserts the stored status.
    """
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    def project(current: Dict[str, Any], fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not current:
            return None  # a pointer never creates a task result
        rows = current.get(OPERATIONS_FIELD)
        rows = dict(rows) if isinstance(rows, dict) else {}
        if not rows and not create:
            return None
        updated = transform(rows)
        if updated is None:
            return None
        return {OPERATIONS_FIELD: updated, "status": current.get("status") or fields["status"]}

    return write_task_result(root, task_id, STATUS_RUNNING, _field_projector=project, strict_existing_dict=True)


def _mark_operation(root: Any, task_id: str, owner_id: str, state: Optional[str], *, from_states: frozenset) -> bool:
    """Move one pointer from an expected state only (``None`` removes it); a fact, fail-soft."""
    def transform(rows: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        row = rows.get(owner_id)
        if not isinstance(row, dict) or row.get("state") not in from_states:
            return None
        if state is None:
            return {key: value for key, value in rows.items() if key != owner_id}
        return {**rows, owner_id: {**row, "state": state, f"{state}_at": utc_now_iso()}}

    try:
        _update_operations(root, task_id, transform)
        return True
    except Exception:
        log.warning("Review operation %s could not record %s", owner_id, state, exc_info=True)
        return False


# --- exact live controller recognition (gateway decisions, supervisor events) ---

def _open_pointer(result: Dict[str, Any], row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The still-open checkpoint pointer of the exact operation a wait row names."""
    block = row.get("review_operation") if isinstance(row, dict) else None
    owner = str(block.get("owner_id") or "") if isinstance(block, dict) else ""
    pointer = (result.get(OPERATIONS_FIELD) or {}).get(owner) if owner else None
    if (not isinstance(pointer, dict) or row.get("model_wait_owner_id") != owner
            or pointer.get("state") not in _OPEN_STATES or pointer.get("controller") != block.get("controller")
            or pointer.get("retry_key") != block.get("retry_key")
            or str(block.get("slot_id") or "") not in (pointer.get("operations") or {})
            or pointer.get("task_attempt") != row.get("task_attempt")):
        return None
    return pointer


def _remote_waiting_row(root: Any, task_id: str, wait_id: str) -> Optional[Dict[str, Any]]:
    """The canonical waiting row of a live operation in ANOTHER process of this server generation.

    The row must still be waiting under its operation's own owner id, and the
    operation's pointer must still be open (it closes when the operation ends)
    and name the same controller, panel, slot and attempt. The controller must
    be alive with its exact pid birth and this generation's custody session;
    Stop, Panic or an unreadable stop state refuse.
    """
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.task_results import load_task_result

    try:
        result = load_task_result(root, task_id, strict=True) or {}
    except Exception:
        return None
    row = (result.get("model_waits") or {}).get(str(wait_id))
    block = row.get("review_operation") if isinstance(row, dict) else None
    if (not isinstance(block, dict) or row.get("state") != "waiting" or not block.get("owner_id")
            or row.get("model_wait_owner_id") != block["owner_id"]):
        return None
    if _open_pointer(result, row) is None:
        return None
    identity = block.get("controller") or {}
    if (controller_state(identity) != "alive" or str(identity.get("session") or "") != current_custody_session_id()
            or operation_stop_state(pathlib.Path(root), str(task_id))):
        return None
    return row


class _RemoteOperationController:
    """A live review controller in another process, addressed by its exact wait row."""

    consumes_pending_action = True

    def __init__(self, root: Any, task_id: str, wait_id: str, row: Dict[str, Any]):
        self.owner_id = str(row["review_operation"]["owner_id"])
        self.root, self.task_id, self.wait_id = pathlib.Path(root), str(task_id), str(wait_id)
        self.attempt = int(row.get("task_attempt") or 1)
        self.task = {"id": self.task_id, "_attempt": self.attempt, "chat_id": row["review_operation"].get("chat_id")}
        self.lock = threading.RLock()

    @property
    def closed(self) -> bool:
        row = _remote_waiting_row(self.root, self.task_id, self.wait_id)
        return row is None or row["review_operation"].get("owner_id") != self.owner_id

    def mutate_row(self, wait_id: str, transform: Callable) -> dict:
        from ouroboros.model_wait import mutate_wait

        return mutate_wait(self.root, self.task_id, wait_id, transform)


def _live_operation_owner(task_id: str, wait_id: str) -> Any:
    with _LOCK:
        operations = [op for op in _LIVE.values() if op.task_id == str(task_id) and not op.closed and op.wait is not None]
    for operation in operations:
        with operation.wait.lock:
            held = str(wait_id) in operation.wait.waits
        if held and not operation.control() and operation.control_state != "unknown":
            return operation.wait
    return None


def names_review_operation(root: Any, task_id: str, wait_id: str) -> bool:
    """Whether the canonical wait row belongs to a review operation (then only its controller consumes it)."""
    from ouroboros.task_results import load_task_result

    row = ((load_task_result(root, task_id) or {}).get("model_waits") or {}).get(str(wait_id))
    return isinstance(row, dict) and isinstance(row.get("review_operation"), dict)


def review_operation_controller(root: Any, task_id: str, wait_id: str) -> Any:
    """The exact live controller of one review-operation wait, here or in another process.

    ``None`` whenever nobody can provably consume a decision now: no such row,
    not an operation's wait, a closed operation, a latched or unreadable
    Stop/Panic, or a controller that is dead, reused, of another server
    generation or not provably alive.
    """
    owner = _live_operation_owner(task_id, wait_id)
    if owner is not None:
        return owner
    row = _remote_waiting_row(root, task_id, wait_id)
    return _RemoteOperationController(root, task_id, wait_id, row) if row is not None else None


def review_operation_event_admitted(root: Any, payload: Dict[str, Any]) -> bool:
    """Whether a wait event of an ended author comes from its exact live operation.

    A resolution can only finish a card, never revive one; a waiting row needs
    a live controller whose canonical row still holds exactly this revision.
    """
    block = payload.get("review_operation")
    if not isinstance(block, dict) or not block.get("owner_id") or payload.get("model_wait_owner_id") != block.get("owner_id"):
        return False
    if payload.get("state") == "resolved":
        return True
    wait_id = str(payload.get("wait_id") or "")
    with _LOCK:
        operation = _LIVE.get(str(block["owner_id"]))
    if operation is not None and not operation.closed and operation.wait is not None:
        with operation.wait.lock:
            current = operation.wait.waits.get(wait_id) or {}
        return current.get("revision") == payload.get("revision")
    row = _remote_waiting_row(root, str(payload.get("task_id") or ""), wait_id)
    return row is not None and row.get("revision") == payload.get("revision")


# --- pure collection -----------------------------------------------------------

def recorded_review_assignment(root: Any, *, task_id: str = "", surface: str = "", row: dict,
                               retry_key: str = "", root_task_id: str = "",
                               review_contract: str = "", assignment: Optional[Tuple[Any, Any]] = None,
                               prompt_ref: Optional[dict] = None, wait: Optional[dict] = None) -> Tuple[Any, Any]:
    """Read a paid seat's original inputs, proving its wave and any supplied assignment.

    No current config: pointer, prompt and full binding must agree; missing is a gap.
    Absent session_access retains historical readonly. Old processing ``""`` meant
    unspecified (sent as None, omitted from keys); only its exact recorded binding
    restores that meaning. New captured-empty bindings stay ``""``. Evidence, never a new send.
    """
    from ouroboros.review_seat_outcome import assignment_inputs, keep_wait_assignment
    from ouroboros.review_dispatch import (
        recorded_binding_conflicts, recorded_invocation_tokens, recorded_review_slot, review_operation_binding,
    )
    from ouroboros.review_records import ReviewRequest, ReviewSlot, ReviewRouteKind

    if assignment is not None:
        current_request, current_slot = assignment
        task_id, surface, retry_key = current_request.task_id, current_request.surface, current_request.retry_key
    operation = str(row.get("operation_id") or "")
    if not operation:
        raise ValueError("recorded operation identity missing")
    manifest, prompt, ref = assignment_inputs(root, task_id or "review", operation, wait)
    request = ReviewRequest(**prompt["request"])
    recorded = dict(prompt["slot"])
    # A seat on a named remote engine (``route.engine``; "" is the owned one) is not restored here: its collector types
    if recorded.pop("engine", ""):  # it lost with this cause, and the rest of its wave is read as usual
        raise ValueError("recorded review seat ran on a remote engine this collector does not restore")
    slot = ReviewSlot(**{**recorded, "route": ReviewRouteKind(recorded["route"])})
    slot = recorded_review_slot(request, slot, operation, manifest.get("review_operation_binding"))
    expected = review_operation_binding(request, slot, operation)
    saved_binding = manifest.get("review_operation_binding")
    token = str(saved_binding.get("pending_invocation_id") or "") if isinstance(saved_binding, dict) else ""
    if (not saved_binding or recorded_binding_conflicts(saved_binding, expected)
            or (token and recorded_invocation_tokens(row) not in (set(), {token}))
            or not all(expected.get(key) for key in ("subject_hash", "review_contract", "roster_hash", "root_task_id"))):
        raise ValueError("original prompt operation binding mismatch")
    if (request.task_id != task_id or request.surface != surface or request.retry_key != retry_key
            or slot.slot_id != str(row.get("slot_id") or row.get("slot") or "")):
        raise ValueError("original request task/material/slot mismatch")
    if root_task_id and expected.get("root_task_id") != root_task_id:
        raise ValueError("original request root mismatch")
    if review_contract and expected.get("review_contract") != review_contract:
        raise ValueError("original request contract mismatch")
    if recorded_binding_conflicts(row.get("recovery_binding"), expected):
        raise ValueError("recorded wave binding mismatch")
    if assignment is not None:
        slot = recorded_review_slot(current_request, current_slot, operation, expected)
        if review_operation_binding(current_request, slot, operation) != expected:
            raise ValueError("operation/task/root/material/contract/roster binding mismatch")
    if prompt_ref is not None:
        prompt_ref.update(ref)
    keep_wait_assignment(wait, ref, request, recorded)
    return request, slot


def collect_recorded_review_actor(root: Any, *, task_id: str, surface: str, row: dict,
                                  retry_key: str, usage_ctx: Any = None, root_task_id: str = "",
                                  review_contract: str = "", attempt: Any = None, unattended: bool = False,
                                  decide_claim: bool = False, raise_source_busy: bool = False, wait: Optional[dict] = None,
                                  stop: Any = None, silent: Optional[dict] = None) -> dict:
    """Collect a frozen consumer row using its recorded assignment, never current slots (``unattended``: the after-end
    pass's final collection, which leaves Settings' last execution alone). A seat its own ``attempt``
    verifiably reserved and has not reached yet (``_unreached_reservation``) keeps the state its row records: no loss.
    A reserved seat that stamped no controller of its own is read under its ``attempt``'s owner
    (``attempt_owner_controller``): a reader in another process never takes an owner still working for dead.
    So is a saved answer whose prompt its writer still holds (``review_seat_outcome.answer_awaits_its_prompt``).
    ``raise_source_busy`` (the plan collector): contention raises instead of projecting a seat; corruption is a read gap.
    ``stop`` (a final collection's): asked once a run is read, before its first artifact read; Stop raises (#3813).
    ``silent``: the pass's memory of an engine that did not open (``review_state_custody.observe_bound_run``)."""
    from ouroboros.review_records import ReviewSlot

    try:
        prompt_ref: dict = {}
        address = dict(task_id=task_id, surface=surface, row=row, retry_key=retry_key,
                       root_task_id=root_task_id, review_contract=review_contract)
        try:
            request, slot = recorded_review_assignment(root, **address, prompt_ref=prompt_ref, wait=wait)
        except FileNotFoundError:
            from ouroboros.review_custody import _frozen_actor
            from ouroboros.review_seat_outcome import answer_awaits_its_prompt
            from ouroboros.review_wave import pending_without_prompt

            pending = pending_without_prompt(root, **address, nudge=usage_ctx is not None)
            if pending is not None:
                return asdict(pending)
            unreached = _unreached_reservation(root, task_id, row, retry_key, attempt)  # before the prompt's second read
            try:
                request, slot = recorded_review_assignment(root, **address, prompt_ref=prompt_ref, wait=wait)
            except FileNotFoundError:
                if not unreached and not answer_awaits_its_prompt(root, address, attempt):
                    raise
                held = asdict(_frozen_actor(row, ReviewSlot(slot_id=str(row.get("slot_id") or row.get("slot") or ""),
                                                            model=str(row.get("model") or row.get("model_id") or ""))))
                return {**held, **({"cost_usd": row["cost_usd"]} if row.get("cost_usd") is not None else {})}
        fallback = (attempt_owner_controller(attempt) if not (row.get("usage") or {}).get("review_controller")
                    and str(row.get("operation_state") or "") in {"in_flight", "pending_dispatch"} else None)
        actor, fact = _collect_pending_row(root, request, slot, row, usage_ctx, fallback,
                                           prompt_ref=prompt_ref, raise_source_busy=raise_source_busy, unattended=unattended,
                                           decide_claim=decide_claim and not unattended, wait=wait, stop=stop, silent=silent)
        actor.late_result_pending |= fact == DEFERRED  # this read owes an outcome even if the producer has returned
        if fact == COLLECTED:
            from ouroboros.review_seat_outcome import publish_seat_execution

            publish_seat_execution(request, slot, actor, usage_ctx, last_execution=not unattended,
                                   record_id=getattr(attempt, "review_record_id", ""))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise_review_read_contention(exc, enabled=raise_source_busy)
        slot = ReviewSlot(slot_id=str(row.get("slot_id") or row.get("slot") or ""), model=str(row.get("model") or row.get("model_id") or ""))
        actor = (unread_outcome_actor(slot, str(row.get("operation_id") or ""), row, exc) if read_gap(exc, corrupt=raise_source_busy)
                 else _row_actor(slot, str(row.get("operation_id") or ""), row, state="custody_lost",
                                 reason=f"Original review assignment unavailable: {exc}"))
    return asdict(actor)


def _unreached_reservation(root: Any, task_id: str, row: dict, retry_key: str, attempt: Any) -> bool:
    """Whether a tokenless seat without its prompt is no loss: a proven zero-send (``not_dispatched``), or an unreached
    seat (``in_flight``/``pending_dispatch``) whose reservation ``attempt`` proves (``review_owner_custody.reservation_stands``).
    A producer outcome (``_response``/``_error``), even unreadable, proves a send: never this reading
    (its held prompt is ``review_seat_outcome.answer_awaits_its_prompt``)."""
    from ouroboros.review_dispatch import recorded_invocation_tokens
    from ouroboros.review_owner_custody import reservation_stands

    operation, state = str(row.get("operation_id") or ""), str(row.get("operation_state") or "")
    if not operation or recorded_invocation_tokens(row) or not (state == "not_dispatched" or (
            state in {"in_flight", "pending_dispatch"} and reservation_stands(attempt, operation, retry_key))):
        return False
    try:
        return read_review_producer_receipt(root, task_id or "review", operation) is None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def recover_review_producer(root: Any, request: Any, slot: Any, row: dict, *, raise_unread: bool = False,
                            corrupt: bool = False, wait=None) -> Any:
    """Read complete, bound producer CAS; the caller owns aggregation, never a new send.
    Missing is pending; unreadable/differently bound is custody loss with its
    full source, never PASS. Positive pre-start evidence needs no invocation.
    ``raise_unread``: saved bytes that cannot be read now (``read_gap``: an ``OSError`` other than a missing file; with
    ``corrupt``, also ``EvidenceCorrupt``) raise instead, for a caller that keeps that seat's gap open, never lost."""
    from ouroboros.review_custody import finalize_review_actor
    from ouroboros.review_dispatch import keep_append_facts, recorded_invocation_tokens, review_operation_binding
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_seat_outcome import finalize_seat_outcome, in_flight_progress, keep_wait_producer

    operation = str(row.get("operation_id") or "")
    if not operation or not root:
        return None
    expected = dict(row.get("recovery_binding") or {})
    refs = {}
    try:
        receipt = read_review_producer_receipt(root, request.task_id or "review", operation, wait=wait)
        if receipt is None:
            return None
        suffix, (manifest, payload, refs) = receipt
        if payload is None:
            return None
        outcome = payload.get("producer_outcome") if isinstance(payload, dict) else None
        if not manifest.get("producer_complete") or not isinstance(outcome, dict):
            return None  # Historical/partial blobs carry no completed-producer receipt.
        prompt_ref: dict = {}
        try:
            original_request, original_slot = recorded_review_assignment(root, row=row, assignment=(request, slot),
                                                                       prompt_ref=prompt_ref, wait=wait)
        except FileNotFoundError:
            if manifest.get("collection") != "attach_only_observation":
                raise
            original_request, original_slot = request, slot  # no retained prompt: the recorded assignment binds
        expected = review_operation_binding(original_request, original_slot, operation)
        binding = outcome.get("recovery_binding")
        if not isinstance(binding, dict) or manifest.get("review_operation_binding") != binding:
            raise ValueError("producer binding missing or inconsistent")
        if {k: v for k, v in binding.items() if k != "pending_invocation_id"} != expected:
            raise ValueError("operation/task/root/material/contract/roster binding mismatch")
        token = str(binding.get("pending_invocation_id") or "")
        frozen_tokens = recorded_invocation_tokens(row)
        if frozen_tokens and frozen_tokens != {token}:
            raise ValueError("recorded pending invocation mismatch")
        invocation = None
        if str(getattr(slot.route, "value", slot.route)) == "agent_session":
            from ouroboros.review_session_custody import validate_producer_invocation
            in_flight_wait = wait if in_flight_progress(outcome.get("failure_code"), payload.get("usage")) else None
            kept = payload.get("message")  # a stop whose output is still owed leaves its START's body to that one read
            stop_read_owed = isinstance(kept, dict) and kept.get("session_transcript_retry") == "transient"
            invocation = validate_producer_invocation(root, token, expected, payload, outcome, wait=in_flight_wait,
                                                      error_source=suffix == "error", retry_unavailable=raise_unread,
                                                      start_body=not stop_read_owed)
        if outcome.get("operation_id") != operation or outcome.get("slot_id") != slot.slot_id:
            raise ValueError("producer actor identity mismatch")
        actor = ReviewActorRecord(**{**outcome, "error_event_unconfirmed": payload.get("error_event_unconfirmed") is True})
        message = payload.get("message")
        actor.raw_text = str(message.get("content") or "") if isinstance(message, dict) else ""
        actor.usage = recovered_producer_usage(payload, invocation)
        if actor.usage.get("earlier_answer_read_pending"):
            actor._producer_payload = payload  # this collection already verified the durable source
        from ouroboros.review_seat_outcome import unvoted_output  # the masked words of its own a seat shows, as read
        unvoted_output(actor, message if isinstance(message, dict) else {})
        actor.prompt_ref = prompt_ref or None
        actor.response_ref = {**refs, "redaction": manifest["redaction"]} if "redaction" in manifest else refs
        if request.surface == "plan_review":
            if refs.get("full_payload_redacted"):
                actor.response_ref["producer_projection"] = True  # replayed projection, not the live answer
            if "plan_original" in manifest:
                actor.response_ref["plan_original"] = manifest["plan_original"]
        finalize_review_actor(actor, operation_id=operation, late=True)
        if actor.operation_state in {"in_flight", "custody_lost"}:
            actor.status, actor.raw_text = "error", ""
            actor.error = actor.error or "Producer outcome still lacks terminal custody; full partial source retained"
        keep_append_facts(actor, row)  # #5691: a verified append outcome belongs to this operation
        finalize_seat_outcome(original_request, original_slot, actor)
        keep_wait_producer(wait, suffix, refs, outcome, actor, invocation, payload)
        return actor
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if raise_unread and read_gap(exc, corrupt=corrupt):
            raise
        actor = _row_actor(slot, operation, row, state="custody_lost",
                           reason=f"Exact persisted review result unavailable: {exc}")
        actor.response_ref = refs or actor.response_ref
        actor.recovery_binding = dict(row.get("recovery_binding") or expected)
        return actor


def retained_original_run_answer(root, *, task_id, surface, row, retry_key, root_task_id, review_contract, usage_ctx=None,
                                 local=False, wait=None, halt=lambda: None):
    """Read an original successful run without needing a verdict producer receipt or calling a model: its masked text
    and what its words are (``review_seat_outcome.answer_words``: a ``redacted_copy`` named by the bytes kept, the
    source's identity unknown), or ``unavailable`` without text where only a preview was retained. Its earlier
    assistant output rides beside it the same way, as its named gap, or as ``unknown`` where nothing read it (a
    checkpoint kept before the earlier answer was looked for included): it comes only from the checkpoint or a
    collected resolution, never from a bare observation. A pending read of either text may fill the source gap
    without changing a settled verdict or starting an engine or model; ``local`` reads only what this host keeps, so a
    preview or an earlier gap stays as kept and no gateway is opened. A late duty's ``wait`` and Stop (``halt``)."""
    from ouroboros import delegate_collection, delegate_custody_current, delegate_invocation
    from ouroboros.delegate_custody_usage import summary_of
    from ouroboros.delegate_output import _resolve_full_primary_output, resolve_terminal_primary
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK, _attempt_key
    from ouroboros.review_dispatch import recorded_binding_conflicts, recorded_invocation_tokens, review_operation_binding
    from ouroboros.review_session_preparation import sent_review_output_schema
    from ouroboros.review_seat_outcome import (
        contract_parts, output_answer_words, output_earlier_words, read_session_answer_checkpoint, retained_terminal_detail,
        terminal_primary,
    )
    from ouroboros.review_verdict_extraction import canonicalize_session_verdict, successful_ask_answer
    from ouroboros.triad_review import request_output_shape

    operation, wait = row["operation_id"], {} if wait is None else wait  # one packed read serves the legacy receipt too
    request, slot = recorded_review_assignment(root, task_id=task_id, surface=surface, row=row, retry_key=retry_key,
                                               root_task_id=root_task_id, review_contract=review_contract, wait=wait)
    if slot.route.value != "agent_session":
        return None
    key = _attempt_key(request, slot)
    with _ACTIVE_LOCK:
        live = _ACTIVE.get(key)
        if live is not None and (not live.event.is_set() or live.operation_id != operation):
            return None
        actor = live.actor if live else None
    expected = review_operation_binding(request, slot, operation)
    halt()  # Stop, asked again between the assignment's read and its checkpoint's, and before each source read after it
    checkpoint = read_session_answer_checkpoint(root, expected)
    tokens = recorded_invocation_tokens(row)
    if checkpoint is not None:
        token, run_id = checkpoint["invocation_id"], checkpoint["run_id"]
        if tokens and tokens != {token}:
            return None
    else:  # Older producers only attest this recovery with a bound extraction-failure receipt.
        actor = actor or (getattr(usage_ctx, "_review_settled_attempts", None) or {}).get(key)
        if actor is None:  # a receipt that did not read now raises: the reader may try again
            halt()
            actor = recover_review_producer(root, request, slot, row, raise_unread=True, wait=wait)
        if (actor is None or actor.operation_id != operation or actor.slot_id != slot.slot_id
                or actor.failure_code != "provider_outcome_unknown" or not actor.recovery_binding
                or recorded_binding_conflicts(actor.recovery_binding, expected)):
            return None
        tokens |= recorded_invocation_tokens(asdict(actor))
        if len(tokens) != 1:
            return None
        token, run_id = tokens.pop(), (actor.usage or {}).get("delegated_run_id")
    halt()
    invocation = delegate_invocation.read_review_invocation(root, operation, str(slot.slot_id), token, None) or {}
    if (not run_id or invocation.get("state") != "started" or invocation.get("run_id") != run_id
            or any(invocation.get(k) != expected[k] for k in ("task_id", "root_task_id", "surface", "slot_id", "operation_id"))
            or any(v and v != run_id for v in (row.get("delegated_run_id"), (row.get("usage") or {}).get("delegated_run_id")))):
        return None
    run = delegate_custody_current.run(root, run_id)
    if (run is None or run.task_id != task_id or run.invocation_id != token or run.terminal_state != "succeeded"):
        return None
    ask_answer_framed = False
    if checkpoint is not None:
        text, conformed, words = checkpoint["text"], checkpoint.get("conformance_passed") is True, checkpoint["words"]
        earlier = checkpoint.get("earlier_assistant_output", {"unknown": "not_read"})  # absent: never looked for
        ask_answer_framed = checkpoint.get("ask_answer_framed") is True
        if earlier.get("official_final_retry") == "transient" and not local:
            text, words, earlier = _kept_final_gap_filled(root, task_id, run, invocation, run_id, text, words, earlier)
        if earlier.get("retry") == "transient":
            from ouroboros.review_seat_outcome import owed_earlier_source
            earlier = owed_earlier_source(root, run, invocation, expected, earlier, local=local, halt=halt)
    else:
        halt()
        full, detail = delegate_collection.retained_payload(root, run), None
        if full is not None:  # a collected resolution: what it read of the earlier answer is in it
            if full.get("run_id") != run_id or full.get("state") != "succeeded":
                return None
            primary, conformance = full.get("primary_output"), full.get("output_conformance")
        else:
            halt()  # Stop may have arrived while looking for the collected resolution
            if not run.terminal_source or not (detail := retained_terminal_detail(root, task_id, run_id, "succeeded", run.terminal_source)):
                return None
            primary, conformance = terminal_primary(detail), summary_of(detail).get("outputConformance")
            ask_answer_framed = successful_ask_answer(detail, run_id)
        read = output_answer_words(primary)  # the stored masking, before anything shows it
        if read is not None and not read[0] and not local:  # only a preview kept: the engine may hold the whole
            if detail is not None:
                whole = _engine_read(invocation, run_id, lambda gateway: resolve_terminal_primary(
                    gateway, run_id, detail, timeout_sec=_OBSERVE_TIMEOUT_SEC))
            else:
                strict = (full.get("primary_output_full") or {}).get("check") == "prefix"
                whole = _engine_read(invocation, run_id, lambda gateway: _resolve_full_primary_output(
                    gateway, run_id, primary, check="prefix" if strict else "size_or_prefix",
                    timeout_sec=_OBSERVE_TIMEOUT_SEC))
            primary = whole[0] if whole is not None and whole[1] else primary
            read = output_answer_words(primary) or read
        if read is None:
            return None
        (text, words), conformed = read, conformance == "passed"
        earlier = output_earlier_words(primary) if full is not None else {"unknown": "not_read"}
    if not text:
        return {"operation_id": operation, "invocation_id": token, "run_id": run_id,
                **({"earlier_assistant_output": earlier} if earlier else {}), **words}
    output_schema = sent_review_output_schema(invocation.get("request"))
    _, method, _ = canonicalize_session_verdict(text, conformance_passed=conformed and output_schema != {},
                                                shape=request_output_shape(request), allow_extraction=False,
                                                parts=tuple(contract_parts(request, slot)),
                                                earlier_assistant_output=earlier, ask_answer_framed=ask_answer_framed,
                                                severity_policy=(request.policy or {}).get("severity_policy"),
                                                output_schema=output_schema)
    return {"operation_id": operation, "invocation_id": token, "run_id": run_id, "method": method, "text": text,
            **({"earlier_assistant_output": earlier} if earlier else {}), **words}


def _engine_read(invocation: dict, run_id: str, read: Callable[[Any], Any]) -> Any:
    """``read(gateway)`` through the read-only owned gateway the invocation was bound to (``execution_domain``), or None
    when that daemon cannot answer or the read fails. Nothing is sent, started or retried, and no engine is started."""
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.execution_domain import run_gateway

    try:
        gateway = run_gateway(invocation, read_owned_gateway)
    except Exception:
        log.debug("terminal output of %s: daemon unavailable", run_id, exc_info=True)
        return None
    try:
        return read(gateway)
    except Exception:
        log.debug("terminal output of %s could not be read", run_id, exc_info=True)
        return None
    finally:
        try:
            gateway.close()
        except Exception:
            log.debug("terminal output gateway close failed", exc_info=True)


def _kept_final_gap_filled(root: Any, task_id: str, run: Any, invocation: dict, run_id: str, text: str, words: dict,
                           earlier: dict) -> tuple:
    """Read an owed final artifact from its own terminal observation, never the earlier answer."""
    from ouroboros.delegate_output import _resolve_full_primary_output
    from ouroboros.review_seat_outcome import output_answer_words, retained_terminal_detail, terminal_primary

    detail = retained_terminal_detail(root, task_id, run_id, "succeeded", run.terminal_source) if run.terminal_source else None
    if detail is None or not isinstance(observed := terminal_primary(detail), dict):
        return text, words, earlier
    whole = _engine_read(invocation, run_id, lambda gateway: _resolve_full_primary_output(
        gateway, run_id, observed, check="prefix"))
    read = output_answer_words(whole[0]) if whole is not None and whole[1] else None
    if read is not None and read[0]:
        text, words = read
        earlier = {key: value for key, value in earlier.items() if not key.startswith("official_final_")}
    return text, words, earlier


def _invocation_for_operation(root: Any, slot: Any, operation_id: str, row: dict, wait=None) -> Optional[Dict[str, Any]]:
    """The durable delegated invocation this operation requested, if one is on record."""
    from ouroboros import delegate_invocation

    token = str(row.get("pending_invocation_id") or (row.get("usage") or {}).get("pending_invocation_id")
                or (row.get("recovery_binding") or {}).get("pending_invocation_id") or "")
    return delegate_invocation.read_review_invocation(root, operation_id, str(slot.slot_id), token, wait)


def stopped_review_start(root: Any, *, task_id: str, root_task_id: str, surface: str, seat_id: str, row: dict,
                         named: str, run_id: str, decision: dict) -> Tuple[dict, str, str, str, dict]:
    """An explicit continuation's one reading for its offer and its choice (#4281): ``named``'s own start (the row's
    one token, else the operation index, else the start bound to ``run_id``, the run the seat's record shows), proven
    as below, and the run it leads to: ``(start, run, "", "", original)`` or ``(start, "", reason, text, {})``.
    A recorded choice proven never sent keeps its own target and needs the original start named by that choice."""
    from ouroboros import delegate_invocation as inv
    from ouroboros.review_dispatch import invocation_mismatch, recorded_invocation_tokens
    from ouroboros.review_session_custody import review_continuation_descends_from as descends

    tokens, lost, roots = recorded_invocation_tokens(row), "no_stopped_run", {v for v in (
        root_task_id, str((row.get("recovery_binding") or {}).get("root_task_id") or "")) if v}
    try:
        token = next(iter(tokens)) if len(tokens) == 1 else ""
        found = inv.invocation_record(root, token) if token else inv.operation_record(root, named, seat_id, run_id=run_id)
        start = {**found, **({"invocation_id": token} if token else {})} if found else {}
        state, own = "pending" if inv.sealed_later(start) else str(start.get("state") or ""), str(start.get("run_id") or "")
        never_sent = bool(decision) and not run_id and (
            state in ("", "failed_definite") or (state, start.get("handoff")) == ("pending", inv.HANDOFF_UNSENT))
        expected = {"task_id": task_id, "surface": surface, "slot_id": seat_id, "operation_id": named, "root_task_id": next(iter(roots), task_id)}
        gap = (f"its start record is incomplete ({start.get('reason') or state})" if state == inv.LEGACY_GAP
               else "its recorded roots disagree" if len(roots) > 1 else "the start record found belongs to another "
               "task, seat or operation" if start and invocation_mismatch(start, expected, tokens)
               else "" if never_sent or (state == "started" and own)
               else {"": "no start record of it is on file here", "pending": "its start was never bound to a run",
                             "failed_definite": "its start was refused before any run"}.get(state, "its start names no run"))
        gap = gap or (f"run {run_id} is not proven to continue its run {own}" if run_id not in ("", own) and not descends(root, run_id, start) else "")
        origin = str(decision.get("origin_invocation_id") or ("" if never_sent else start.get("invocation_id")) or "")
        original = {}
        if not gap and origin:
            original = start if origin == start.get("invocation_id") else inv.invocation_record(root, origin) or {}
        body = original.get("request")
        if not gap and (not isinstance(body, dict) or not isinstance(body.get("prompt"), str) or "continueFrom" in body):
            lost, gap = "original_request_unavailable", "its original start body is not retained"
        target = str(decision.get("continues_run") or "") if never_sent else (run_id or own)
    except (OSError, ValueError, RuntimeError):  # storage diagnostics do not belong in the returned per-seat reason
        start, lost, gap = {}, "start_unreadable", "its start record cannot be read now"
    if gap:
        stopped = f"seat {seat_id} stopped" + (f" in run {run_id}" if run_id else "")
        return start, "", lost, f"{stopped}, but {gap}: the run it would continue is not established", {}
    return start, target, "", "", original


def _observe_delegated_review(root: Any, request: Any, slot: Any, row: dict, operation_id: str,
                              *, controller_known: bool = True, usage_ctx: Any = None, lookup_only: Any = None,
                              decide_claim: bool = False, delivery_status: Any = None, prompt_ref: Optional[dict] = None,
                              raise_source_busy: bool = False, unattended: bool = False, wait=None,
                              held_refusal: Any = None, stop: Any = None, producer=None, silent: Optional[dict] = None) -> Tuple[Any, str]:
    """Attach to a verified seat: only a terminal run or exact closure settles it; missing history proves nothing.
    An unknown controller may still bind a run. Open rows keep their own service gap and lookup-only fence; a start
    left unresolved names the transport status its verified producer recorded (``delivery_status``), never a bound one."""
    from ouroboros.review_custody import _frozen_actor
    from ouroboros.review_dispatch import (
        invocation_mismatch, recorded_binding_conflicts, recorded_invocation_tokens, review_operation_binding)
    from ouroboros.delegate_invocation import NOTHING_RAN, QUEUED_WITHOUT_RUN_ID, start_is_unsent
    from ouroboros.review_session_custody import with_transport_status
    from ouroboros.review_session_usage import bound_run_pending, join_pending_source_delivery
    from ouroboros.review_state_custody import lookup_recorded_continuation_start, pending_claim_observation

    if recorded_binding_conflicts(row.get("recovery_binding"), review_operation_binding(request, slot, operation_id)):
        return _row_actor(slot, operation_id, row, state="custody_lost",
                          reason="The recorded review assignment binding is inconsistent."), UNAVAILABLE
    record = _invocation_for_operation(root, slot, operation_id, row, wait)
    if record is not None and record.get("state") == "legacy_gap":
        actor = _frozen_actor(row, slot) if not controller_known else _row_actor(
            slot, operation_id, row, state="custody_lost", reason=(
                f"Legacy invocation custody is incomplete (legacy_gap: {record['reason']}); "
                "it cannot prove nothing was sent, so the reviewer is never re-sent."))
        actor.failure_code = "review_custody_legacy_gap"
        actor.usage["custody_state"] = "legacy_gap"
        return actor, UNAVAILABLE if controller_known else DEFERRED
    tokens = recorded_invocation_tokens(row)
    if record is not None and invocation_mismatch(record, {
            "task_id": request.task_id, "surface": request.surface, "slot_id": slot.slot_id, "operation_id": operation_id,
            "root_task_id": (request.reconciliation_identity or {}).get("root_task_id") or request.task_id}, tokens):
        return _row_actor(slot, operation_id, row, state="custody_lost",
                          reason="The recorded delegated invocation belongs to another operation."), UNAVAILABLE
    if (request.surface == "plan_review" and row.get("superseded_operation_ids") and len(tokens) == 1
            and record is not None and not lookup_only and start_is_unsent(record)
            and isinstance(record.get("request"), dict) and record["request"]):
        actor = held_refusal or _row_actor(slot, operation_id, row, state="in_flight",
                                          reason="This Plan continuation has not been sent.")
        return join_pending_source_delivery(actor, recorded_source_delivery(record)), DEFERRED
    if observed := pending_claim_observation(root, request, slot, row, operation_id, record, decide=decide_claim, usage_ctx=usage_ctx,
                                             prompt_ref=prompt_ref, wait=wait, raise_source_busy=raise_source_busy,
                                             delivery_status=delivery_status, stop=stop, silent=silent):
        return observed
    gap = recorded_source_delivery(record) if record is not None and record.get("state") != "failed_definite" else {}
    plan = request.surface == "plan_review"
    exact = record is not None and tokens == {record.get("invocation_id")}
    credit = exact and "creditApproval" in (record.get("request") or {})
    queued = exact and plan and QUEUED_WITHOUT_RUN_ID in (getattr(lookup_only, "failure_code", None), row.get("failure_code"))
    credit_reader = plan or (unattended and request.surface in {"multi_model_review", "scope_review"}
                             and record is not None and record.get("handoff") != "unsent")
    if (queued or credit and credit_reader and (controller_known or lookup_only)) and record.get("state") == "pending":
        bound, pending = lookup_recorded_continuation_start(root, request, slot, row, record["invocation_id"], attach_only=True,
                                                            known=record, silent=silent)
        if not bound:
            # A miss, refusal or changed store cannot close this exact recorded start as lost.
            pending.operation_state = "in_flight"
            return with_transport_status(pending, delivery_status), DEFERRED
        record = _invocation_for_operation(root, slot, operation_id, row, wait)
    if record is not None and record.get("state") == "started" and record.get("run_id"):
        observed = _attach_only_run(root, request, slot, operation_id, str(record["run_id"]), record, usage_ctx, prompt_ref,
                                    wait, raise_source_busy=raise_source_busy, stop=stop, producer=producer,
                                    **({"row": row, "silent": silent} if plan else {}))
        if observed is not None and observed is not False:
            return observed, COLLECTED
        if wait is not None:
            from ouroboros.review_seat_outcome import stage_terminal_answer_candidate
            stage_terminal_answer_candidate(root, request, slot, row, record, wait)
        pending = bound_run_pending(_frozen_actor(row, slot), record["run_id"], gap, lookup_only=bool(lookup_only))
        if observed is None and plan and (credit or queued):
            pending.usage["start_lookup"] = "bound"
        return pending, DEFERRED
    if not controller_known:
        return join_pending_source_delivery(lookup_only or _frozen_actor(row, slot), gap), DEFERRED
    if record is None:
        return _row_actor(slot, operation_id, row, state="custody_lost", reason=(
            "No durable start request was found for this reviewer; the custody history cannot prove "
            "nothing was sent, so its outcome stays unknown and it is never re-sent.")), UNAVAILABLE
    if record.get("state") == "failed_definite":
        actor = _row_actor(slot, operation_id, row, state="not_dispatched",
                           reason=NOTHING_RAN)
        # Refusal changes delivery state, not what was prepared on this operation (legacy Plan checkpoints).
        from ouroboros.review_session_usage import prompt_page_delivery

        if page := prompt_page_delivery(recorded_source_delivery(record)):
            actor.usage["review_source_delivery"] = page
        return actor, NEVER_DISPATCHED
    actor = with_transport_status(lookup_only or _row_actor(slot, operation_id, row, state="custody_lost", reason=(
        "A start was requested but no run was ever bound to it; its outcome stays unknown and it is never re-posted.")), delivery_status)
    actor.operation_state = "custody_lost"  # no worker to wait for; final collection can still close this as unknown
    # Only the seat's own token and the retained exact body let its review's collection replay it.
    if (lookup_only or tokens) and isinstance(record.get("request"), dict) and record["request"]:
        actor.usage["custody_state"] = START_UNBOUND
    return join_pending_source_delivery(actor, gap), UNAVAILABLE


def _attach_only_run(root: Any, request: Any, slot: Any, operation_id: str, run_id: str, invocation: dict,
                     usage_ctx: Any = None, prompt_ref: Optional[dict] = None, wait: Optional[dict] = None, *,
                     raise_source_busy: Optional[bool] = None, stop: Any = None, producer=None, row: Optional[dict] = None, silent=None) -> Any:
    """Read one existing run: authenticate, check its bound store, then GET the run and, on success, the catalog, its
    earlier-output opt-in and the full output (``full_session_answer``, bounded like the run read); parse locally.
    Handshake aside, nothing sends, cancels, acknowledges or retires. ``None``: a live run, or an unread source that stays
    owed; ``False``: an engine/record mismatch; ``stop``, asked after the read of the run, its cost and each answer, raises. A verified saved
    final (producer receipt or answer checkpoint) needs only its earlier look; an owed final likewise preserves that look.
    A Plan seat's ``row`` admits one stand-in for an engine that gave no answer at all: the whole final this host kept
    (``review_state_custody.observe_bound_run``), read on without a gateway, asking nothing. A row checkpointed before its
    barrier bound it reads under the binding its original prompt was proven to carry (``prompt_ref``)."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_collection import complete_terminal_facts
    from ouroboros.gateways.claudexor import final_attempt_facts
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_execution import session_identity_deltas
    from ouroboros.review_pause import _ask_stop, _StopAsked
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_seat_outcome import contract_parts, owe_session_read, retain_collected_outcome, retry_producer_earlier
    from ouroboros.review_session_custody import collected_session_answer, stopped_review_failure
    from ouroboros.review_session_preparation import sent_review_output_schema
    from ouroboros.review_session_usage import observe_collected_review_usage, record_observed_review_money, session_usage_chain
    from ouroboros.review_state_custody import close_observer, observe_bound_run
    from ouroboros.review_thread_continuity import collected_plan_thread_facts
    from ouroboros.review_verdict_extraction import canonicalize_session_verdict, verdict_disclosure
    from ouroboros.triad_review import default_output_contract, request_output_shape

    halt = lambda: _ask_stop(stop)  # noqa: E731
    if row is not None and prompt_ref and not row.get("recovery_binding"):
        row = {**row, "recovery_binding": review_operation_binding(request, slot, operation_id)}
    gateway = None
    try:
        gateway, detail, invocation, store = observe_bound_run(root, request, slot, row, invocation, run_id, _OBSERVE_TIMEOUT_SEC,
                                                               stop=stop, silent=silent)
        if detail is None:
            return None
        halt()  # a final collection's Stop: before any artifact read, money record or terminal completion
        if custody.names_another_run(detail, run_id):
            return False
        if not custody.is_terminal(detail):
            return None
        detail = complete_terminal_facts(gateway, run_id, detail)
        halt()  # a remote run's facts are another read
        summary = custody.summary_of(detail)
        state = str(summary.get("state") or "")
        observed = final_attempt_facts(detail, run_id)
        routes = (invocation.get("request") or {}).get("harnesses") or []
        booked = record_observed_review_money(root, request.task_id, invocation, gateway, detail)
        usage = session_usage_chain(run_id, requested_route=str(routes[0]) if len(routes) == 1 else "", observed_attempt=observed,
                                    summary=summary, attempt_execution=detail.get("attemptExecution"), budget=detail.get("budget"),
                                    previous=[], ledger_recorded=booked is not None, ledger_root=root, entry=booked)
        observe_collected_review_usage(usage_ctx, request, slot, invocation, usage)  # before any read of its text may defer
        halt()  # its cost was a read of the ledger: after a Stop during it the engine is asked nothing more
        read = retry_producer_earlier(root, producer, invocation, gateway, detail, wait=wait, store=store, timeout_sec=_OBSERVE_TIMEOUT_SEC, halt=halt)
        if (replayed := read is not None) and read[1].get("retry") == "transient":
            return None
        if state == "succeeded":
            read = read if replayed else collected_session_answer(
                root, gateway, request, slot, operation_id, run_id, invocation, detail, wait, _OBSERVE_TIMEOUT_SEC, store=store, halt=halt)
            if read is None:
                return None  # still unreadable: only the one read of the pair this wait already found owed
            text, earlier, ask_answer_framed, pinned = read
            usage = collected_run_usage(root, producer, usage, booked, invocation, detail, read, wait, replayed=replayed)
            if request.surface == "plan_review":
                usage.update(collected_plan_thread_facts(gateway, invocation, detail, run_id, observed, summary))

        # A stop's engine facts and whole partial output, read while the daemon answers.
        stopped = stopped_review_failure(gateway, run_id, detail, summary, store=store) if state != "succeeded" else None
        if getattr(stopped, "review_partial_output_retry", "") == "transient":
            return None  # its whole stopped output may still read: owed at $0, never closed as a gap
        halt()  # and once more after the last read, before anything of this seat is kept or settled
    except _StopAsked:
        raise
    except Exception as exc:
        # The claim reader calls here directly for a newly bound Plan run; it owes the same typed retry.
        raise_review_read_contention(exc, enabled=request.surface == "plan_review" if raise_source_busy is None else raise_source_busy)
        log.debug("attach-only review observation of %s did not complete", run_id, exc_info=True)
        return None
    finally:
        close_observer(gateway)
    shape = request_output_shape(request)
    if state == "succeeded":  # a pure local reading: nothing is captured or kept before it may defer
        output_schema = sent_review_output_schema(invocation.get("request"))
        canonical, method, _unused = canonicalize_session_verdict(
            text, conformance_passed=(output_schema != {} and (usage.get("verdict_provenance", {}).get("conformance_trusted")
                if replayed else str(summary.get("outputConformance") or "").lower() == "passed")),
            contract=str((request.policy or {}).get("output_contract") or "") or default_output_contract(shape),
            shape=shape, allow_extraction=False, earlier_assistant_output=earlier,
            parts=tuple(contract_parts(request, slot)), ask_answer_framed=ask_answer_framed,
            severity_policy=(request.policy or {}).get("severity_policy"),
            output_schema=output_schema)
        if earlier.get("retry") == "transient" and (method == "paired_verdict_unavailable"
                or pinned and method == "paired_final_blocker"):
            owe_session_read(wait, "earlier", pinned, run_id, invocation)  # while that final is unchanged, only the look
            return None  # keep a proven blocker only behind a verified checkpoint; a refused save must not lose it
    usage.update(invocation_id=str(invocation.get("invocation_id") or ""),
                 collection="attach_only_observation", run_state=state)
    try:
        from ouroboros.review_checking import terminal_seat_evidence

        # The receipt is written before the seat's one-shot copy is deleted.
        evidence = usage.get("checking_evidence") or terminal_seat_evidence(
            root, request.task_id, operation_id, detail, hold=state != "succeeded" and bool(summary.get("resumable") or detail.get("resumable")))
    except Exception as exc:
        # The paid verdict remains collectible even if retaining its checking
        # artifacts fails; leave the original area in custody and name the gap.
        log.warning("Collected review evidence capture failed: %s", operation_id, exc_info=True)
        evidence = {"status": "capture_failed", "operation_id": operation_id,
                    "error": f"{type(exc).__name__}: {exc}"}
    if evidence:
        usage["checking_evidence"] = evidence
    if isinstance(observed.get("effort_resolution"), dict):
        usage["effort_resolution"] = observed["effort_resolution"]
    # Requested identity comes only from this paid invocation, never live settings
    # or the summary's request echoes. Absent final-attempt facts stay unknown.
    if delivery := recorded_source_delivery(invocation):
        usage["review_source_delivery"] = delivery
    usage.update(applied_profile=observed.get("profile_id", ""),
                 applied_access=str(summary.get("effectiveAccess") or ""))
    usage["capability_delta"] = session_identity_deltas(slot, {
        "model": usage["resolved_model"], "observed_attempt": observed, "route_id": str(routes[0]) if len(routes) == 1 else "",
        "effective_route_ids": [usage["delegated_route"]] if usage["delegated_route"] else [], "custody_drive": root, "run_id": run_id})
    binding = review_operation_binding(request, slot, operation_id)
    if invocation.get("invocation_id"):
        binding["pending_invocation_id"] = str(invocation["invocation_id"])
    if state != "succeeded":
        interrupted = state in {"cancelled", "interrupted"}
        actor = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="error", usage=usage,
                                  error=f"delegated review run {run_id} ended {state or 'without a state'}",
                                  failure_code="review_run_cancelled" if interrupted else "review_run_failed",
                                  transport_status="interrupted" if interrupted else "provider_transport_error",
                                  reported_cause=str(getattr(stopped, "reported_cause", "") or ""),
                                  failure_details=dict(getattr(stopped, "failure_details", None) or {}),
                                  operation_id=operation_id, operation_state="late_settled", recovery_binding=binding, prompt_ref=prompt_ref)
        return retain_collected_outcome(root, request, slot, actor,
                                        transcript=str(getattr(stopped, "review_partial_output", "") or ""),
                                        transcript_gap=str(getattr(stopped, "review_partial_output_gap", "") or ""))
    usage.update(verdict_method=method,
                 verdict_provenance=verdict_disclosure(text, earlier, canonical, method, ask_answer_framed=ask_answer_framed)[0])
    actor = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model,
                              status="ok" if canonical.strip() else "empty", raw_text=canonical, usage=usage,
                              operation_id=operation_id, operation_state="late_settled", recovery_binding=binding, prompt_ref=prompt_ref)
    return retain_collected_outcome(root, request, slot, actor, transcript=text, wait=wait,
                                    earlier_assistant_output=earlier if earlier or replayed or pinned or gateway is None or
                                    getattr_static(gateway, "get_run_with_earlier_output", None) is not None else None)


def _collect_pending_row(root: Any, request: Any, slot: Any, row: dict, usage_ctx: Any, controller: Any, *,
                         decide_claim: bool = False, prompt_ref: Optional[dict] = None, raise_source_busy: bool = False,
                         unattended: bool = False, wait=None, stop=None, silent=None) -> Tuple[Any, str]:
    from ouroboros.evidence_packs import EvidenceCorrupt
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK, _attempt_key, _frozen_actor
    from ouroboros.review_dispatch import recorded_review_slot
    from ouroboros.review_records import actor_held_before_send, review_lookup_only

    operation_id = str(row.get("operation_id") or "")
    slot = recorded_review_slot(request, slot, operation_id, row.get("recovery_binding"))
    if not prompt_ref and not row.get("recovery_binding") and root and str(getattr(slot.route, "value", slot.route)) == "agent_session":
        prompt_ref = {}
        try:
            request, slot = recorded_review_assignment(root, row=row, assignment=(request, slot), prompt_ref=prompt_ref)
        except FileNotFoundError:
            pass  # Older invocation-only rows may have no retained prompt.
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return _row_actor(slot, operation_id, row, state="custody_lost",
                              reason=f"Original review assignment unavailable: {exc}"), UNAVAILABLE
    key = _attempt_key(request, slot)
    earlier_pending = bool((row.get("usage") or {}).get("earlier_answer_read_pending"))
    with _ACTIVE_LOCK:
        live = _ACTIVE.get(key)
        if live is not None and live.operation_id == operation_id:
            if usage_ctx is not None and live.save_requested is not None:
                live.save_requested.set()  # explicit collection only nudges the original writer
            if not live.event.is_set() or live.actor is None:
                return _frozen_actor(row, slot), DEFERRED  # its own worker settles it
            earlier_pending = bool((live.actor.usage or {}).get("earlier_answer_read_pending"))
            if not (earlier_pending or review_lookup_only(live.actor) or actor_held_before_send(live.actor)):
                return copy.deepcopy(live.actor), COLLECTED
    cached = (getattr(usage_ctx, "_review_settled_attempts", None) or {}).get(key)
    if (cached is not None and str(getattr(cached, "operation_id", "") or "") == operation_id
            and not (review_lookup_only(cached) or actor_held_before_send(cached))):
        return copy.deepcopy(cached), COLLECTED
    try:
        recovered, unread = recover_review_producer(root, request, slot, row, raise_unread=True,
                                                  corrupt=raise_source_busy, wait=wait), None
    except (OSError, EvidenceCorrupt) as exc:  # saved bytes that did not read now: a worker that may still own them is waited on below
        raise_review_read_contention(exc, enabled=raise_source_busy)
        recovered, unread = None, exc
    lookup_only = recovered if review_lookup_only(recovered, queued_plan=request.surface == "plan_review") else None
    held_refusal = recovered if actor_held_before_send(recovered) else None
    if recovered is not None and recovered.operation_state != "in_flight" and not (lookup_only or held_refusal):
        if recovered.operation_state != "custody_lost":
            observe_retained_review_usage(root, request, slot, recovered, usage_ctx)
        return recovered, UNAVAILABLE if recovered.operation_state == "custody_lost" else COLLECTED
    identity = controller if isinstance(controller, dict) else (row.get("usage") or {}).get("review_controller")
    # A row with no controller on record keeps the pre-operation reading (its
    # worker's custody is gone); a recorded controller that cannot be verified
    # is not presumed dead.
    state = controller_state(identity) if isinstance(identity, dict) and identity else "dead"
    if unread is not None:
        # The original receipt exists but did not read now: a session observation would re-read the run without
        # its extraction and overwrite that receipt (``retain_collected_outcome``). Its gap is retried at $0.
        return ((_frozen_actor(row, slot), DEFERRED) if state in {"alive", "unknown"}
                else (unread_outcome_actor(slot, operation_id, row, unread), UNAVAILABLE))
    # An owed earlier answer or a fenced replay can be observed while the earlier controller lives.
    earlier_pending |= bool(recovered and (recovered.usage or {}).get("earlier_answer_read_pending"))
    if earlier_pending or lookup_only or held_refusal or ((decide_claim or state != "alive") and slot.route == "agent_session"):
        return _observe_delegated_review(root, request, slot, row, operation_id, lookup_only=lookup_only, prompt_ref=prompt_ref,
                                         delivery_status=getattr(recovered, "http_status", None), held_refusal=held_refusal,
                                         controller_known=earlier_pending or state != "unknown", usage_ctx=usage_ctx,
                                         raise_source_busy=raise_source_busy, decide_claim=decide_claim, wait=wait, stop=stop,
                                         unattended=unattended and bool(lookup_only or state in {"dead", "local"}),
                                         producer=getattr(recovered, "_producer_payload", None), silent=silent)
    if state in {"alive", "unknown"}:
        return _frozen_actor(row, slot), DEFERRED  # another process owns or may own this worker
    return _row_actor(slot, operation_id, row, state="custody_lost", reason=(
        "The review worker ended without a retained producer outcome; its API outcome is unknown "
        "and is never re-sent.")), UNAVAILABLE


# --- dead controllers' liveness pointers, through the existing maintenance pass --------

def retire_dead_review_pointers_softly(drive_root: Any, *, stop: Optional[Callable[[], bool]] = None) -> None:
    """The maintenance hook: one fail-soft pass that never stops the sweep around it."""
    try:
        report = retire_dead_review_pointers(drive_root, stop=stop)
        if report.get("retired") or report.get("reclassified"):
            log.info("Dead review operation pointers retired: %s", report)
    except Exception:
        log.warning("Dead review operation pointer retirement failed", exc_info=True)


def retire_dead_review_pointers(drive_root: Any, *, stop: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Remove the open review-operation pointers nobody live will close, for ended tasks.

    Runs inside the existing off-loop maintenance pass, after this process's closed operations
    retried their own failed final pointer (``local_reviews_settled``; no history scan). An open
    pointer only proves liveness (the evidence packer keeps its task's loose files for a session
    reader, ``obligations.review_collection_pending``) and its controller removes it at close.
    Once the task's actor has ended and the pointer's controller is proven dead (or is this
    process without a registration) it is removed, never settled; a live or unverifiable
    controller keeps it. The retired task acceptance's pointers are such pointers too: nothing
    settles them any more; a row an older body flagged for that collection with nothing open is
    written back to 0 (``task_store.reclassify_review_collection``), so its evidence packs."""
    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import reclassify_review_collection, review_collection_candidates

    local_reviews_settled()
    root = pathlib.Path(drive_root)
    report: Dict[str, Any] = {"retired": [], "reclassified": []}
    for task_id in review_collection_candidates(root, stop=stop):
        if stop is not None and stop():
            break
        try:
            row = load_task_result(root, task_id) or {}
            if reclassify_review_collection(root, task_id):  # nothing open: an older body's flag, never owed work
                report["reclassified"].append(task_id)
                continue
        except (OSError, ValueError, StoreError):
            continue
        if not _actor_ended(root, task_id, row):
            continue
        for owner_id, entry in list((row.get(OPERATIONS_FIELD) or {}).items()):
            if not isinstance(entry, dict) or entry.get("control_only") or entry.get("state") not in _OPEN_STATES:
                continue
            with _LOCK:
                registered = owner_id in _LIVE
            controller = ("dead" if not registered and entry.get("controller") == controller_identity()
                          else controller_state(entry.get("controller")))
            if controller == "dead" and _mark_operation(root, task_id, owner_id, None, from_states=_OPEN_STATES):
                report["retired"].append({"task_id": task_id, "owner_id": owner_id})
    return report


def _actor_ended(root: pathlib.Path, task_id: str, row: Dict[str, Any]) -> bool:
    """Canonical completion or a positively ended actor drain; unknown is not ended. The maintenance
    pass has no live context, so it reads the row's own child binding (file copyback may keep the
    canonical row running after the solve loop ended)."""
    from ouroboros.owner_mailbox import mailbox_drain_ended
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES
    from ouroboros.task_status import _child_drive_candidates

    if str(row.get("status") or "") in _TRULY_TERMINAL_STATUSES:
        return True
    return mailbox_drain_ended(next(iter(_child_drive_candidates(row)), root), task_id)
