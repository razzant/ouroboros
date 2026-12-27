"""Reviewer dispatch primitives: the row-identity mint (moved whole from
``review_substrate.py`` at the module-size gate, same split shape as
``tools/review_change_custody.py``) and the write-ahead PAID stamp seam (owner
Q16/Q17; Max-Review-Cycles fix round).

The ``paid`` fact of Max-Review-Cycles accounting is recorded at PHYSICAL
dispatch: a gate that must durably record "this wave spent reviewer money"
installs a :class:`ReviewPaidStamp` on ``ctx._review_paid_stamp`` for the
duration of its wave. Its optional reservation write records the wave's roster
before any worker starts (``parallel_review``); the coordinator captures the
once-only stamp itself: session routes first record the durable
``START_REQUESTED`` row, then stamp the physical attempt immediately before
POST (or after an ambiguous write), while API routes bind it at their
canonical physical-attempt boundary. The custody entry
(``review_custody.run_custodied_review_slots``) invokes it only for an
executor that owns no route stamp. Assembly-only refusals, proven-unsent
replays and refusals before a send never reach it, so a $0 attempt stays
outside every ceiling; a worker that outlives its logical caller stamps the
row its reservation wrote, and a crash after dispatch keeps the durable paid
fact. Commit review verifies these writes fail-closed; other callers retain
historical fail-open accounting. This seam also hosts the L-review lane's
two-phase admission.
"""

from __future__ import annotations

import logging
import threading
import weakref
from types import SimpleNamespace
from typing import Any, Callable

from ouroboros.physical_attempt_context import (
    ReviewStampControlRefused,
    bind_api_review_paid_stamp as bind_api_review_paid_stamp,
    bound_api_review_paid_stamp,
    check_review_stamp_control,
    invoke_review_paid_stamp as invoke_review_paid_stamp,
)

log = logging.getLogger(__name__)

# Identity prefixes for the configured reviewer surfaces. A surface that fans
# rows out registers its prefix here rather than spelling one inline, so
# ``slot_id_for_row`` stays the only place a row id is built.
SLOT_ID_PREFIX = "slot"
SCOPE_SLOT_ID_PREFIX = "scope_slot"
PLAN_SLOT_ID_PREFIX = "plan_slot"


def slot_id_for_row(index: int, *, prefix: str = SLOT_ID_PREFIX) -> str:
    """Identity of the ``index``-th (1-based) configured reviewer row.

    The single mint for reviewer-slot identity, and the reason the substrate
    contract says slot identity is separate from model identity. Naming a row
    after its own model instead collides two rows that share a model (a supported
    configuration — the factory pool repeats Main on purpose),
    collides two model spellings that sanitize alike (``openai::gpt-5`` and
    ``openai/gpt/5``), and moves a row's identity the moment the owner edits its
    model, so the row's receipts stop lining up with its own history. The model,
    the route and the effort are PROPERTIES of a row, never its name.
    """
    return f"{prefix}_{int(index)}"


class ReviewPaidStamp:
    """Idempotent, thread-safe stamp shared by the seats of one review wave.

    The first caller attempts the durable write-ahead; siblings wait for its
    result. A failed write is not retried here and still marks the stamp fired.
    Ordinary cost accounting fails open, with the terminal record authoritative.
    Commit-gate, review_change and resumed-skill stamps use
    ``fail_closed=True``: every caller observes the failure and no reviewer
    transport proceeds.
    """

    def __init__(
        self, write: Callable[[], None], *, fail_closed: bool = False,
        reserve: Callable[[], None] | None = None,
        on_release: Callable[[], None] | None = None,
    ) -> None:
        self._write: Callable[[], None] | None = write
        # The wave's roster row, written before any worker starts; ``write`` then
        # adds only the paid fact to it at the first physical send.
        self.reserve = reserve
        self._on_release = on_release
        self._lock = threading.Lock()
        self._release_lock = threading.Lock()
        self.fail_closed = bool(fail_closed)
        self._failure: Exception | None = None
        self.fired = False

    def release_live_context(self) -> None:
        """Drop live turn context references held by stamp closures without waiting on an in-flight write."""
        with self._release_lock:
            release = self._on_release
            self._on_release = None
        if callable(release):
            release()

    def __call__(self) -> None:
        with self._lock:
            check_review_stamp_control()
            if self.fired:
                if self.fail_closed and self._failure is not None:
                    raise RuntimeError(str(self._failure)) from self._failure
                return
            try:
                write = self._write
                if write is not None:
                    write()
            except ReviewStampControlRefused:
                raise  # No paid write; this seat's expired authority does not govern the others.
            except BaseException as exc:
                self.fired = True
                self._write = None
                if isinstance(exc, Exception):
                    self._failure = exc
                raise
            self.fired = True
            self._write = None


def invoke_late_review_paid_stamp(stamp: Any, *, error: BaseException | None = None) -> bool:
    """Stamp a send that already failed after dispatch; True when a strict stamp failed.

    Only a transport that crossed the boundary without usage accounting's canonical
    marker (a compatibility or test adapter) reaches this. A transport that owns its
    creating handoff stamps at that boundary, not on a ledger claim whose release
    may have failed. For the fallback, the send's own exception, with its capture and
    attempt ids, stays the failure the caller raises for the retry rail, the native
    cache and the failed-send observer (#1652). A strict stamp's failure is logged
    here, never raised. The stamp keeps the failure for the canonical pre-send
    marker; this fallback neither grants dispatch nor changes the retry policy.
    """
    if getattr(error, "review_stamp_at_handoff", False):
        return False
    try:
        invoke_review_paid_stamp(stamp)
    except Exception:
        log.warning("review paid stamp failed after a dispatched send; the send's own failure stays raised",
                    exc_info=True)
        return True
    return False


def invoke_bound_api_review_paid_stamp(
    *, fail_closed: bool | None = None,
) -> None:
    """Invoke the bound API stamp at its matching dispatch phase.

    A strict (fail-closed) stamp runs immediately before the usage ledger
    crosses into ``dispatched`` so a veto remains an honest released attempt;
    a fail-open stamp keeps its existing post-transition write-ahead point.
    ``None`` retains the historical unconditional helper behavior for direct
    callers.
    """
    stamp = bound_api_review_paid_stamp()
    if fail_closed is not None and bool(getattr(stamp, "fail_closed", False)) != fail_closed:
        return
    invoke_review_paid_stamp(stamp)


def stamp_review_paid_on_dispatch(ctx: Any) -> None:
    """Invoke the caller-installed stamp at the shared dispatch boundary."""
    invoke_review_paid_stamp(
        getattr(ctx, "_review_paid_stamp", None) if ctx is not None else None
    )


def reserve_review_roster(ctx: Any) -> None:
    """Write the caller-installed stamp's roster reservation; its failure propagates."""
    reserve = getattr(getattr(ctx, "_review_paid_stamp", None), "reserve", None) if ctx is not None else None
    if callable(reserve):
        reserve()


def review_operation_binding(request: Any, slot: Any, operation_id: str) -> dict:
    """Bind one physical result to its existing task, material and panel owners."""
    from ouroboros.review_custody import _attempt_key

    return {
        **dict(getattr(request, "reconciliation_identity", {}) or {}),
        "task_id": str(getattr(request, "task_id", "") or ""),
        "surface": str(getattr(request, "surface", "") or ""),
        "slot_id": str(getattr(slot, "slot_id", "") or ""),
        "operation_id": str(operation_id or ""),
        "request_key": _attempt_key(request, slot),
    }


def recorded_binding_conflicts(binding: Any, expected: dict) -> bool:
    """Does a recorded binding name another operation than ``expected``? An absent or
    empty one is no conflict; its pending invocation token is a separate fact."""
    if binding is None:
        return False
    return not isinstance(binding, dict) or bool(binding) and (
        {key: value for key, value in binding.items() if key != "pending_invocation_id"} != expected)


def invocation_mismatch(record: dict, expected: dict, tokens: set) -> bool:
    """Does a durable start record belong to another operation than ``expected`` (task, surface, seat, operation,
    root) or to another token than its seat row recorded? The attach-only reading of a reviewer
    (``review_operation._observe_delegated_review``) and an explicit continuation's reading of its stopped start
    (``review_operation.stopped_review_start``) ask it alike (#4281)."""
    return (any(str(record.get(key) or "") != str(value or "") for key, value in expected.items())
            or bool(tokens) and tokens != {str(record.get("invocation_id") or "")})


def recorded_review_slot(request: Any, slot: Any, operation_id: str, binding: Any) -> Any:
    """Interpret a historical blank only when its full saved binding proves it.

    Old writers omitted blank processing from identity; new captured blanks are
    distinct from unspecified processing. Never change new requests or saved bytes.
    Both prompt reconstruction and pending collection use this interpretation.
    """
    from dataclasses import replace

    if slot.processing_preference == "" and isinstance(binding, dict):
        saved = {key: value for key, value in binding.items() if key != "pending_invocation_id"}
        if (all(saved.get(key) for key in ("subject_hash", "review_contract", "roster_hash", "root_task_id"))
                and saved != review_operation_binding(request, slot, operation_id)):
            legacy = replace(slot, processing_preference=None)
            if saved == review_operation_binding(request, legacy, operation_id):
                return legacy
    return slot


def keep_append_facts(actor: Any, *holders: Any) -> Any:
    """``actor`` keeps what its own operation's saved rows or actors recorded of that operation's
    ``review_model_error`` append (#1578, #5691), and nothing of another operation. What was recorded
    while the outcome was still open does not cover a terminal outcome read later: that one is written."""
    unsettled = ("in_flight", "pending_dispatch", "custody_lost")
    for held in holders:
        facts = held if isinstance(held, dict) else vars(held) if held is not None else {}
        if not actor.operation_id or str(facts.get("operation_id") or "") != actor.operation_id or (
                facts.get("operation_state") in unsettled and actor.operation_state not in unsettled):
            continue
        for key in ("error_event_logged", "error_event_unconfirmed"):
            if facts.get(key) is True:
                setattr(actor, key, True)
    return actor


def recorded_invocation_tokens(row: dict) -> set:
    """Every pending invocation token a frozen seat row recorded (row, usage, binding)."""
    return {str(value) for value in (
        row.get("pending_invocation_id"), (row.get("usage") or {}).get("pending_invocation_id"),
        (row.get("recovery_binding") or {}).get("pending_invocation_id")) if value}


def non_send_operations(rows, *, reserved=None):
    """Named terminal non-sends only. ``None`` is a gap, not an empty roster.

    A reserved seat has an operation even when unsent. A fit-withheld seat never
    had one; callers must also prove it was withheld, not merely operation-less.
    """
    from ouroboros.review_ledger import ANSWERED_STATUSES

    named = {}
    for row in rows:
        if not isinstance(row, dict):
            return None
        seat = row.get("seat_id") or row.get("slot_id")
        op, status, usage = str(row.get("operation_id") or ""), row.get("status"), row.get("usage") or {}
        if (not seat or seat in named or (reserved is not None and bool(op) != reserved)
                or row.get("operation_state") != "not_dispatched" or status in ANSWERED_STATUSES
                or status == "pending" or (not op and status != "not_dispatched")
                or row.get("late_result_pending") or row.get("continuations") or row.get("physical_dispatch_observed")
                or recorded_invocation_tokens(row) or row.get("delegated_run_id") or usage.get("delegated_run_id")
                or (row.get("usage_ref") or {}).get("delegated_run_id") or usage.get("stream_incomplete")
                or usage.get("physical_attempt_state") not in (None, "", "reserved", "released")):
            return None
        named[seat] = op
    return named


def compacted_non_send_digest(attempt, operations):
    """Bind the whole checked roster to this stamped commit attempt, not to its verdict."""
    import json

    from ouroboros.utils import sha256_text

    if (not operations or not any(operations.values()) or not attempt.paid
            or attempt.tool_name != "commit_reviewed" or not attempt.review_record_id
            or not attempt.review_retry_key or not attempt.pre_review_fingerprint):
        return ""
    return sha256_text(json.dumps(
        [attempt.repo_key, attempt.task_id, attempt.attempt, attempt.review_retry_key,
         attempt.review_record_id, attempt.pre_review_fingerprint, operations],
        sort_keys=True, separators=(",", ":")))


def attempt_non_send_digest(attempt):
    """Compaction must not filter damaged roster entries into a smaller proof."""
    triad, scope = attempt.triad_raw_results, attempt.scope_raw_result
    if not isinstance(triad, list) or not isinstance(scope, dict):
        return ""
    extra = scope.get("raw_results", [scope] if scope else [])
    if not isinstance(extra, list):
        return ""
    try:
        return compacted_non_send_digest(attempt, non_send_operations((*triad, *extra)))
    except (AttributeError, TypeError, ValueError):
        return ""  # unreadable proof is absent, not a failure to save unrelated attempts


def fit_withheld(row):
    """A positive decision at packet fit, before the admitted roster is reserved."""
    return row.get("withheld_before_dispatch") is True and bool(non_send_operations([row], reserved=False))


def recorded_withheld_operations(record):
    """A ledger's withheld proof is separate from, and disjoint with, its admitted seats."""
    withheld = (record.get("panel") or {}).get("withheld_before_dispatch", [])
    named = non_send_operations(withheld, reserved=False) if isinstance(withheld, list) else None
    return named if named is not None and not any(row.get("seat_id") in named for row in record.get("rows") or []) else None


def panel_submission_facts(facts):
    """Keep the request metadata; for a fit drop the admitted rows own the tallies."""
    panel = dict(facts.get("panel") or {})
    withheld = [row for row in facts.get("triad_raw") or [] if isinstance(row, dict) and fit_withheld(row)]
    if withheld:
        for key in ("seats", "additional_seats", "assigned", "additional"):
            panel.pop(key, None)
        panel["withheld_before_dispatch"] = withheld
    return panel


def review_reconciliation_identity(request: Any, slots: list, *, root_task_id: str, contract: Any = "") -> dict:
    """Reuse the caller's material/cycle identity and the exact configured roster."""
    import hashlib
    import json
    from dataclasses import asdict, is_dataclass
    from ouroboros.review_execution import review_output_contract

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                         default=str).encode("utf-8")).hexdigest()

    supplied = dict(getattr(request, "reconciliation_identity", None) or {})
    roster = []
    for slot in slots:
        values = asdict(slot) if is_dataclass(slot) else dict(getattr(slot, "__dict__", {}) or {})
        # A read-only seat keeps the roster identity recorded before seats carried
        # rights (#1609); writable rights are identity, as in ``_attempt_key``.
        roster.append({k: v for k, v in values.items()
                       if k not in {"timeout_sec", "transport_timeout_sec"}
                       and (k != "processing_preference" or v is not None)
                       and (k != "session_access" or str(v or "readonly") != "readonly")
                       and (k != "engine" or v)})  # a seat on the owned engine keeps its recorded identity
    retry_key = getattr(request, "retry_key", None)
    return {
        "subject_hash": digest(retry_key or {
            "subject": getattr(request, "subject", ""), "goal": getattr(request, "goal", ""),
            "scope": getattr(request, "scope", ""), "evidence": getattr(request, "evidence", ""),
            "evidence_refs": getattr(request, "evidence_refs", []), "messages": getattr(request, "messages", []),
            "slot_messages": getattr(request, "slot_messages", []),
        }),
        "review_contract": str(contract or digest({
            "rendered": review_output_contract(request) if hasattr(request, "policy") else "",
            "policy": getattr(request, "policy", ""),
        })),
        "roster_hash": digest(roster), "epoch": str(retry_key or ""),
        **supplied,
        "root_task_id": str(root_task_id), "task_attempt": getattr(request, "task_attempt", None),
    }


def _noop_emit_progress(_text: str = "", **_kw: Any) -> None:
    return None


def _weak_emit_progress(ctx_ref: Any) -> Callable[..., Any]:
    """Forward late progress while the originating ToolContext is still alive; no-op once collected."""
    def _emit(text: str = "", **kw: Any) -> Any:
        target = ctx_ref() if ctx_ref is not None else None
        fn = getattr(target, "emit_progress_fn", None) if target is not None else None
        return fn(text, **kw) if callable(fn) else None

    return _emit


def _weak_target_for_release(target: Any) -> Any:
    """Resolve the underlying live context for weak-referencing after wave exit."""
    resolver = getattr(target, "_live_weak_target", None)
    return resolver() if callable(resolver) else target


def live_progress_ctx_ref(ctx: Any) -> weakref.ReferenceType | None:
    """Weak-reference the originating turn ``ToolContext`` behind ``ctx``, preserving an
    already-recorded ref across nested ``copy.copy`` collectors and unwrapping ``ReviewCallView``."""
    existing = getattr(ctx, "_live_progress_ctx_ref", None)
    if isinstance(existing, weakref.ReferenceType):
        return existing
    owner = _weak_target_for_release(ctx)
    try:
        return weakref.ref(owner)
    except TypeError:
        return None


_REVIEW_USAGE_SNAPSHOT_ATTRS = (
    "drive_root",
    "budget_drive_root",
    "repo_dir",
    "serving_repo_dir",
    "system_repo_dir",
    "workspace_root",
    "branch_dev",
    "project_id",
    "task_id",
    "root_task_id",
    "task_attempt",
    "task_started_at",
    "execution_id",
    "task_lifecycle_bound",
    "current_chat_id",
    "server_usage_bus",
    "event_queue",
    "pending_events",
    "_review_continuation_sends",
    "_review_continuation_first_send_only",
    "_review_continuation_seats",
    "_review_settled_attempts",
    "_review_pending_invocations",
    "_review_detached_operations",
    "_review_custody_lost",
    "_last_review_slot_executions",
    "_review_receptive_continuation",
    "_current_review_contract_fingerprint",
    "_current_review_retry_key",
    "_current_review_tool_name",
    "_current_review_attempt_number",
    "_current_review_rebuttal_sha256",
    "_current_review_record_id",
    "_review_reconcile_only",
    "_review_read_only",
    "_review_reserved_roster",
    "_pending_review_attempt",
    "_review_frozen_rows",
    "_review_frozen_scope_raw",
    "_review_live_join_only",
    "_last_triad_raw_results",
    "_last_scope_raw_result",
)

_REVIEW_DETACHED_CALL_EXTRA_ATTRS = (
    "_review_paid_stamp",
    "_review_pending_invocation_checkpoint",
    "_review_reserved_operations",
)

_REVIEW_LATE_CONTAINERS = (
    ("_review_settled_attempts", dict),
    ("_review_pending_invocations", dict),
    ("_review_detached_operations", list),
)


def snapshot_review_context(live: Any, *, include_call_state: bool = False) -> SimpleNamespace:
    """Copy only allowlisted review/custody fields off a live ``ToolContext``.

    Turn-scoped state (``messages``, ``_schema_reference_registry``, ``context_fit_plan``,
    agent callbacks, waiter handles, and any future dynamic attributes) is excluded by
    construction. ``emit_progress_fn`` forwards weakly while an originating context (when
    recorded via ``_live_progress_ctx_ref``) is still alive and becomes a no-op once collected,
    so an outliving seat never pins ``Agent`` while durable ledger/plan/mailbox settlement
    continues normally.
    """
    progress_ref = None if include_call_state else getattr(live, "_live_progress_ctx_ref", None)
    emitter = _weak_emit_progress(progress_ref) if isinstance(progress_ref, weakref.ReferenceType) else _noop_emit_progress
    snapshot = SimpleNamespace(emit_progress_fn=emitter)
    names = _REVIEW_USAGE_SNAPSHOT_ATTRS + (_REVIEW_DETACHED_CALL_EXTRA_ATTRS if include_call_state else ())
    for name in names:
        if hasattr(live, name):
            setattr(snapshot, name, getattr(live, name))
    meta = getattr(live, "task_metadata", None)
    if isinstance(meta, dict):
        snapshot.task_metadata = dict(meta)
    return snapshot


class ReviewUsageProxy:
    """Forward ``usage_ctx`` while a review wave runs; drop the strong reference afterwards.

    While ``ReviewCoordinator.run`` executes, reads and writes reach the live context directly.
    Once ``run`` returns, ``release_live_context`` drops the strong reference and keeps only a
    weak reference plus an allowlisted snapshot of review/custody fields (never ``messages``,
    registry/agent references, or other heavy turn state). Same-turn callers keep seeing
    mutations (and live ``emit_progress_fn``) through the weak reference; once the turn ends
    and ``ToolContext`` is collected, an outliving review worker settles against the snapshot
    with a no-op progress emitter (matching ``TaskModelWait.close()`` clearing
    ``reply_wait.emit_progress``) without pinning the ended turn.
    """

    def __init__(self, target: Any) -> None:
        object.__setattr__(self, "_lock", threading.RLock())
        object.__setattr__(self, "_live", target)
        try:
            ref = weakref.ref(target)
        except TypeError:
            ref = None
        object.__setattr__(self, "_weak", ref)
        object.__setattr__(self, "_detached", None)

    def _active_target(self) -> Any:
        with object.__getattribute__(self, "_lock"):
            live = object.__getattribute__(self, "_live")
            if live is not None:
                return live
            ref = object.__getattribute__(self, "_weak")
            if ref is not None:
                alive = ref()
                if alive is not None:
                    return alive
            return object.__getattribute__(self, "_detached")

    def release_live_context(self) -> None:
        with object.__getattribute__(self, "_lock"):
            live = object.__getattribute__(self, "_live")
            if live is None:
                return
            weak_target = _weak_target_for_release(live)
            try:
                ref = weakref.ref(weak_target)
            except TypeError:
                ref = None
            if ref is None:
                # Non-weakrefable context stubs (e.g. SimpleNamespace) cannot be reached via
                # weakref after release, so pre-bind shared late-custody containers on live
                # before snapshotting: late settlements still land on the caller's context
                # while the snapshot holds zero reference back to live or its turn transcript.
                for attr, factory in _REVIEW_LATE_CONTAINERS:
                    if not isinstance(getattr(live, attr, None), factory):
                        try:
                            setattr(live, attr, factory())
                        except (AttributeError, TypeError):
                            pass
            snapshot = snapshot_review_context(live)
            object.__setattr__(self, "_weak", ref)
            object.__setattr__(self, "_detached", snapshot)
            object.__setattr__(self, "_live", None)

    def __getattr__(self, name: str) -> Any:
        target = self._active_target()
        if target is None:
            raise AttributeError(name)
        return getattr(target, name)

    def __setattr__(self, name: str, value: Any) -> None:
        with object.__getattribute__(self, "_lock"):
            target = self._active_target()
            if target is not None:
                setattr(target, name, value)
            detached = object.__getattribute__(self, "_detached")
            if detached is not None and target is not detached and name in _REVIEW_USAGE_SNAPSHOT_ATTRS:
                setattr(detached, name, value)
