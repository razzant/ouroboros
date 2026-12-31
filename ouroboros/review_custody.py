"""Runs the threads that ask reviewers; a repeated review call joins the same thread instead of asking again.

The review substrate owns parsing and quorum semantics.  This module owns only
the physical-worker lifecycle: a logical slot deadline may return a typed
in-flight actor, while a retry with the same caller identity discovers the
existing worker or consumes its late result instead of dispatching twice.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import json
import logging
import math
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from ouroboros.credit_admission_evidence import HOST_REFUSAL, captured_create_refusal
from ouroboros.deadline_utils import parse_deadline_ts, review_operation_timeout_sec, utc_now
from ouroboros.delegate_custody import custody_root, invocation_record, run_timing
from ouroboros.observability import new_call_id
from ouroboros import review_pause, usage_accounting
from ouroboros.review_pause import author_detaches
from ouroboros.delegate_registration_policy import SCOPE_REFUSALS
from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
from ouroboros.review_session_preparation import (
    first_start_closes_at, fresh_send_window, review_calendar_bounds, review_first_start_window)
from ouroboros.model_wait import (
    calendar_scope, copy_wait_context, execution_deadline_scope, monotonic_now,
)
from ouroboros.review_dispatch import keep_append_facts, review_operation_binding, slot_id_for_row
from ouroboros.review_operation import (
    current_review_operation, recover_review_producer, release_review_operation, review_operation_scope,
    stamp_review_controller, unread_outcome_actor,
)
from ouroboros.usage_accounting import (
    PHYSICAL_ATTEMPT_STATES, POSITIVE_PHYSICAL_ATTEMPT_STATES,
)
from ouroboros.utils import emit_cognitive_operation_event, utc_now_iso
from ouroboros.zai_chat import captured_interrupted_batch_end

log = logging.getLogger("review_custody")


@dataclass
class ActiveReviewAttempt:
    key: str
    operation_id: str
    event: threading.Event = field(default_factory=threading.Event)
    actor: Any = None
    timed_out: bool = False
    released_early: bool = False  # the caller left at its drain deadline; not a logical timeout
    # The owner paused the author while this physical operation ran: the author
    # returned a pending row and parked; the worker finishes and settles late.
    detached: bool = False
    # ``owner_pause.review_episode``'s marker, bound by the worker around its slot:
    # armed only when this attempt's first launch was admitted before a Pause.
    episode: Optional[Dict[str, Any]] = None
    # Pause detached the author before this worker's handoff. Its eventual
    # launch must refuse even after Resume; recovery may still observe an earlier run.
    pause_before_launch: bool = False
    author_launch_fence: Any = None  # the author's (coordinates, Pause generation, held) at binding
    wave_key: str = ""
    retry_state: Dict[str, Any] = field(default_factory=dict)
    pending_invocation_checkpoint: Callable[[str], None] | None = None
    recovery_binding: Dict[str, Any] = field(default_factory=dict)
    # Wall clock of the send THIS process performs; empty when it rejoins an
    # operation an earlier process paid for, whose send moment it cannot know.
    started_at: str = ""
    logical_deadline: Optional[float] = None  # in this operation's slot clock
    waiting_for_capacity: bool = False
    assignment: tuple = ()  # original inputs, including preparation before prompt persistence
    storage_root: Optional[Path] = None
    # The operation-owned wait/lifetime this worker belongs to (None: no owner).
    operation: Any = field(default_factory=current_review_operation)
    # A detached author's process hold on a replay with no operation of its own; never a dispatch owner.
    detached_custodian: Any = None
    # The answer is in hand: settled (``event``) or held for a save-only retry (#3139).
    returned: threading.Event = field(default_factory=threading.Event)
    save_requested: Optional[threading.Event] = None
    save_error: str = ""


_ACTIVE_LOCK = threading.Lock()
_ACTIVE: Dict[str, ActiveReviewAttempt] = {}
# A provider response whose physical outcome is unknown may never be bought a
# second time under the same logical identity.  Keep only the compact identity,
# not the full actor/prompt, until process exit.
_NO_RESEND: Dict[str, str] = {}
_PENDING_STATES = {"in_flight", "custody_lost", "pending_dispatch"}
# Slots released at a caller's drain deadline, per wave: {"slots": {slot_id: settled
# status or ''}, "total": roster size}; registered whole (_register_released_roster).
_RELEASED_WAVES: Dict[str, Dict[str, Any]] = {}
_PHYSICAL_CAPTURE_STATES = frozenset({"", *POSITIVE_PHYSICAL_ATTEMPT_STATES})


@dataclass
class _ReviewAttemptHistory:
    """The strongest physical fact observed across one actor's retry rail."""

    dispatched: bool = False
    capture_state: str = ""
    provider_status_code: Optional[int] = None
    unknown_outcome_seen: bool = False
    interrupted_batch_end_attempt_id: str = ""
    # Bound by the actor before its retry rail starts. This immutable receipt
    # belongs to the incoming caller, not to this actor's physical history.
    incoming_capture: Any = field(default=None, repr=False, compare=False)

    def observe(self, error: Any = None) -> None:
        from ouroboros.transport_custody import ProviderNotDispatched, stream_incomplete_on_chain

        if captured_create_refusal(error):
            return
        capture = getattr(error, "physical_attempt_capture", None)
        # A metadata refusal before this attempt acquired physical custody has no capture; the last one is not its fact.
        if capture is None and not isinstance(error, ProviderNotDispatched):
            capture = usage_accounting.last_physical_attempt_capture()
            if capture is self.incoming_capture:
                return
        state = str(getattr(capture, "state", "") or "").strip().lower()
        if state and state not in PHYSICAL_ATTEMPT_STATES:
            # A malformed capture leaves earlier sends and new dispatch unknown, never replayable.
            self.dispatched = True
            self.capture_state = "unresolved"
            self.unknown_outcome_seen = True
            self.provider_status_code = None
            return
        if state not in POSITIVE_PHYSICAL_ATTEMPT_STATES:
            return
        self.dispatched = True
        self.capture_state = state
        status = getattr(capture, "provider_status_code", None)
        ended = captured_interrupted_batch_end(capture, error)
        self.interrupted_batch_end_attempt_id = capture.attempt_id if ended else ""
        if ended is False or (ended is None and (state in {"dispatched", "unresolved"}
                or stream_incomplete_on_chain(error, exclude_rejected=True))
                and not (isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599)):
            self.unknown_outcome_seen = True
        elif isinstance(status, int) and not isinstance(status, bool):
            self.provider_status_code = status

    def preserve(self, failure_custody: Dict[str, Any], current_state: str) -> None:
        if not self.dispatched or current_state not in {"", "reserved", "released"}:
            return
        failure_custody["physical_attempt_state"] = (
            "unresolved" if self.unknown_outcome_seen else self.capture_state or "unresolved"
        )
        if self.provider_status_code is not None and not self.unknown_outcome_seen:
            failure_custody["provider_status_code"] = self.provider_status_code
        elif self.unknown_outcome_seen:
            failure_custody.pop("provider_status_code", None)
        if self.interrupted_batch_end_attempt_id and not self.unknown_outcome_seen:
            failure_custody["interrupted_batch_end_attempt_id"] = self.interrupted_batch_end_attempt_id


def _review_exception_projection(
    exc: BaseException,
    executor_custody: Any,
    history: _ReviewAttemptHistory,
    retry_state: Optional[Dict[str, Any]],
) -> tuple[Dict[str, Any], str, Optional[int], str, str]:
    """Project one failed actor while retaining earlier rail custody."""
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.usage_accounting import BillingAuthorityUnavailable, BudgetExceeded, ControlAuthorityUnavailable, UsageAccountingError
    from ouroboros.review_session_usage import claim_exception_usage, price_unrequested_start
    from ouroboros.transport_custody import ProviderNotDispatched, stream_incomplete_on_chain

    failure_custody = {**(executor_custody or {}), **claim_exception_usage(exc)}
    failure_custody.pop("interrupted_batch_end_attempt_id", None)  # Rebind only the error or its own history below.
    capture = getattr(exc, "physical_attempt_capture", None)
    refused = captured_create_refusal(exc)
    capture_state = "" if refused else str(getattr(capture, "state", "") or "").strip().lower()
    malformed_capture = bool(capture_state and capture_state not in PHYSICAL_ATTEMPT_STATES)
    if refused:
        failure_custody[HOST_REFUSAL] = capture.attempt_id  # no send; the ledger release is still owed
    if malformed_capture:
        # Unknown capture values are custody loss, even when the exception also
        # carries an HTTP status.  The status cannot repair malformed physical
        # provenance, and retaining it would make the row appear replayable.
        capture_state = "unresolved"
        history.dispatched = True
        history.capture_state = capture_state
        history.unknown_outcome_seen = True
        history.provider_status_code = None
    if capture_state:
        failure_custody["physical_attempt_state"] = capture_state
    if (ended := captured_interrupted_batch_end(capture, exc)) is not None:
        history.unknown_outcome_seen |= not ended
        if ended and not history.unknown_outcome_seen and capture_state in POSITIVE_PHYSICAL_ATTEMPT_STATES:
            failure_custody["interrupted_batch_end_attempt_id"] = capture.attempt_id
    if stream_incomplete_on_chain(exc, exclude_rejected=True):
        failure_custody["stream_incomplete"] = True
    http_status = next((value for value in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(capture, "provider_status_code", None),
        failure_custody.get("provider_status_code"),
    ) if isinstance(value, int) and not isinstance(value, bool)), None)
    if http_status is not None and not malformed_capture:
        failure_custody["provider_status_code"] = http_status
    elif malformed_capture:
        http_status = None
        failure_custody.pop("provider_status_code", None)
    if int(failure_custody.get("native_rounds") or 0) > 0 and not history.dispatched:
        # The executor's own proven fact: a native episode that ran paid rounds
        # was dispatched whatever the exception's capture says — a mid-episode
        # deadline or transport end must never read as a $0 retryable row. The
        # rounds that ran are SETTLED ledger rows; only an exception's own
        # positive capture may say the last send's outcome is unknown.
        history.dispatched = True
        history.capture_state = "settled"
    history.preserve(failure_custody, capture_state)
    dispatched = history.dispatched
    if history.unknown_outcome_seen:
        http_status = None
    if (
        history.provider_status_code is not None
        and not history.unknown_outcome_seen
        and capture_state in {"", "reserved", "released"}
    ):
        http_status = history.provider_status_code
    physical_state = str(failure_custody.get("physical_attempt_state") or "").strip().lower()
    route_state = "not_dispatched" if not dispatched and failure_custody.get("delegated_start_unrequested") is True else ""
    if failure_custody.get("engine_claim") or (not dispatched and not route_state and (
            isinstance(exc, ReviewRouteUnavailable) or getattr(exc, "delegated_start_unsent", False))):
        route_state = _worker_exception_operation_state(exc, {**(retry_state or {}), **failure_custody})
    operation_state = (
        "custody_lost" if history.unknown_outcome_seen else "settled" if refused else route_state
        or ("not_dispatched" if not dispatched and (
            capture_state in {"reserved", "released"}
            or isinstance(exc, (BudgetExceeded, BillingAuthorityUnavailable, ControlAuthorityUnavailable, ProviderNotDispatched))
            or str(getattr(exc, "code", "") or "") == "deadline_exhausted"
        ) else "settled")
    )
    failure_code = (
        "provider_outcome_unknown"
        if dispatched and (history.unknown_outcome_seen or physical_state in {"dispatched", "unresolved"})
        and not (isinstance(http_status, int) or failure_custody.get("interrupted_batch_end_attempt_id"))
        else str((exc.cause if isinstance(exc, ControlAuthorityUnavailable) else getattr(exc, "code", "")) or "")
    )
    terminal = str(getattr(exc, "review_run_state", "") or "")
    if terminal:
        failure_custody.update(review_run_state=terminal, review_run_failure_code=getattr(exc, "code", ""))
    if terminal in {"cancelled", "interrupted"}:
        operation_state, failure_code = "settled", "review_run_cancelled"
    # Origin is a producer fact, not the rendered transport label (which can
    # contain error prose). Ledger/admission and authority refusals stay
    # independent of the review's outcome.
    if isinstance(exc, UsageAccountingError) or failure_code in {
        "subscription_window_exhausted", "credential_pool_exhausted",
    }:
        phase = "admission"
    elif failure_code == "deadline_exhausted":
        phase = "deadline"
    elif isinstance(exc, ReviewRouteUnavailable) and failure_code not in {
        "api_chat_unavailable", "route_unavailable", "harness_unavailable",
        "provider_unavailable", "native_inspection_unavailable",
        "native_bound_below_first_send", "native_round_without_progress",
        "native_transcript_cap_exceeded", "review_poll_unavailable",
    }:
        phase = "authority"
    else:
        phase = "delivery"
    from ouroboros.owner_pause import _REVIEW_EPISODE

    if not dispatched and operation_state != "in_flight" and (_REVIEW_EPISODE.get() or {}).get("pause_before_launch"):
        failure_custody["owner_pause_preparing"] = True
    price_unrequested_start(failure_custody, operation_state, exc=exc)
    failure_custody["review_failure_phase"] = phase
    return failure_custody, capture_state, http_status, operation_state, failure_code


# Typed refusals emitted BEFORE a route's paid write-ahead boundary (window
# refusals from route health or a spent owner window, admission, native refusals
# raised before the first send): retryable $0 rows. Later custody/checkpoint
# failures stay settled — absent provider-capture metadata cannot erase the stamp.
_WINDOW_REFUSALS = frozenset({"deadline_exhausted", "subscription_window_exhausted", "credential_pool_exhausted"})
_PRE_DISPATCH_REFUSALS = _WINDOW_REFUSALS | {
    "api_chat_unavailable", "route_unavailable", "harness_unavailable", "provider_unavailable",
    "session_task_missing", "session_target_unparsable", "session_route_unconfigured",
    "custody_root_missing", "session_root_missing", "unknown_review_route",
    "review_route_not_implemented", "native_inspection_unavailable",
    "native_bound_below_first_send", "degraded_source_unreachable",
    "owner_pause_before_review_launch", "owner_pause_generation_unreadable",
}


def _worker_exception_operation_state(exc: BaseException, retry_state: Dict[str, Any]) -> str:
    """Project a worker exception onto custody: one ordered table, the first fact that holds names the state.
    A live delegated session whose OBSERVATION failed stays in flight (#1547); a pending invocation or lost custody
    never retries. A held unsent continuation and a lookup-only start both keep their exact key in flight."""
    from ouroboros.review_execution import ReviewPollUnavailable, ReviewRouteUnavailable

    code = str(getattr(exc, "code", "") or "")
    capture = str(getattr(getattr(exc, "physical_attempt_capture", None), "state", "") or "").strip().lower()
    started = getattr(exc, "delegated_run_started", False) or str(getattr(exc, "delegated_run_id", "") or "").strip()
    pending = str(retry_state.get("pending_invocation_id") or "").strip()
    route_refusal = isinstance(exc, ReviewRouteUnavailable)
    table = (
        (fate := getattr(exc, "engine_claim", ""), "not_dispatched" if fate == "unsent" else
         "settled" if fate == "refused" else "in_flight" if pending else "custody_lost"),
        (capture and capture not in PHYSICAL_ATTEMPT_STATES, "custody_lost"),
        (capture in POSITIVE_PHYSICAL_ATTEMPT_STATES, "settled"),
        (isinstance(exc, ReviewPollUnavailable), "in_flight"),
        (started, "settled"),
        (route_refusal and pending and (getattr(exc, "held_before_send", False) or code == REVIEW_START_LOOKUP_ONLY), "in_flight"),
        (route_refusal and (code == "review_custody_lost" or pending), "custody_lost"),
        ((not pending and getattr(exc, "delegated_start_unsent", False)) or (route_refusal and code in _PRE_DISPATCH_REFUSALS) or code in _WINDOW_REFUSALS, "not_dispatched"),
    )
    return next((state for fact, state in table if fact), "settled")


def _attach_worker_exception_facts(
    actor: Any, exc: BaseException, retry_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Carry typed capture/status facts onto a synthetic worker actor."""
    from ouroboros.transport_custody import stream_incomplete_on_chain

    usage = dict((actor.get("usage") if isinstance(actor, dict) else getattr(actor, "usage", None)) or {})
    usage.pop("interrupted_batch_end_attempt_id", None)
    from ouroboros.review_session_usage import claim_exception_usage, claim_failure_details
    usage.update(claim_exception_usage(exc))
    capture = getattr(exc, "physical_attempt_capture", None)
    capture_state = str(getattr(capture, "state", "") or "").strip().lower()
    if capture_state:
        usage["physical_attempt_state"] = capture_state
    ended = captured_interrupted_batch_end(capture, exc)
    if ended and capture_state in POSITIVE_PHYSICAL_ATTEMPT_STATES:
        usage["interrupted_batch_end_attempt_id"] = capture.attempt_id
    if ended is False or stream_incomplete_on_chain(exc, exclude_rejected=True):
        usage["stream_incomplete"] = True
    for key in ("pending_invocation_id", "delegated_run_id"):
        value = str((retry_state or {}).get(key) or "").strip()
        if value and key not in usage:
            usage[key] = value
    status = getattr(capture, "provider_status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        usage["provider_status_code"] = status
        if not isinstance(actor, dict) and getattr(actor, "http_status", None) is None:
            actor.http_status = status
    if isinstance(actor, dict):
        actor["usage"] = usage
        if details := claim_failure_details(usage):
            actor["failure_details"] = {**(actor.get("failure_details") or {}), **details}
    else:
        actor.usage = usage
        actor.failure_details.update(claim_failure_details(usage))
    for target, source in (("failure_code", "code"), ("reset_at", "reset_at")):
        value = str(getattr(exc, source, "") or "")
        if value:
            if isinstance(actor, dict):
                actor[target] = value
            elif not str(getattr(actor, target, "") or ""):
                setattr(actor, target, value)


def _terminal_provider_status(actor: Any, failure_custody: Dict[str, Any]) -> int | None:
    """A terminal HTTP status carried by this actor, never by an unrelated attempt or error prose."""
    for value in (getattr(actor, "http_status", None), failure_custody.get("provider_status_code"), failure_custody.get("http_status")):
        try:
            status = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if 400 <= status <= 599:
            return status
    return None


def _row_is_pending(row: Dict[str, Any]) -> bool:
    return bool(row.get("late_result_pending")) or str(
        row.get("operation_state") or ""
    ) in _PENDING_STATES


def _custody_lost_row(
    surface: str, index: Any, reason: str, row: Any = None,
) -> Dict[str, Any]:
    lost = copy.deepcopy(row) if isinstance(row, dict) else {}
    if not str(lost.get("slot_id") or lost.get("slot") or ""):
        try:
            position = int(index) + 1
        except (TypeError, ValueError):
            position = 0
        prefix = (
            "custody_lost_scope_slot"
            if surface == "scope_review"
            else "custody_lost_slot"
        )
        lost["slot_id"] = slot_id_for_row(position, prefix=prefix)
    lost.setdefault("status", "error")
    lost.setdefault("error", reason)
    lost["operation_state"] = "custody_lost"
    lost["late_result_pending"] = True
    return lost


def empty_roster_placeholder() -> Dict[str, Any]:
    """The one lost seat the freeze invents for an empty roster; ``review_state_model.attempt_sent_nothing``
    recognises exactly this row, so the two cannot drift."""
    return _custody_lost_row("multi_model_review", "empty", "review roster is empty")


def _freeze_roster_rows(usage_ctx: Any, surface: str, raw: Any) -> Dict[str, Dict[str, Any]]:
    if raw is None:
        rows: List[Any] = []
    elif isinstance(raw, (list, tuple)):
        rows = list(raw)
    else:
        rows = [_custody_lost_row(surface, "container", "review roster is not a list")]
        setattr(usage_ctx, "_review_custody_lost", True)
    by_slot: Dict[str, Dict[str, Any]] = {}
    for index, value in enumerate(rows):
        row = copy.deepcopy(value) if isinstance(value, dict) else _custody_lost_row(
            surface, index, "review roster row is not an object",
        )
        slot_id = str(row.get("slot_id") or row.get("slot") or "")
        if not slot_id:
            row = _custody_lost_row(surface, index, "review roster row has no slot id", row)
            slot_id = str(row["slot_id"])
        if (
            not isinstance(value, dict)
            or slot_id in by_slot
            or str(row.get("operation_state") or "") == "custody_lost"
        ):
            setattr(usage_ctx, "_review_custody_lost", True)
        if slot_id in by_slot:
            by_slot[slot_id] = _custody_lost_row(
                surface, index, "review roster contains duplicate slot ids", by_slot[slot_id],
            )
            continue
        by_slot[slot_id] = row
    return by_slot


def prepare_frozen_review_reconciliation(usage_ctx: Any, attempt: Any) -> None:
    """Expose one durable commit attempt as the exact reconciliation roster."""
    triad = _freeze_roster_rows(
        usage_ctx, "multi_model_review", getattr(attempt, "triad_raw_results", None),
    )
    raw_scope = getattr(attempt, "scope_raw_result", None)
    scope_wrapper = copy.deepcopy(raw_scope) if isinstance(raw_scope, dict) else {}
    if isinstance(raw_scope, dict):
        scope_input = (
            raw_scope.get("raw_results")
            if "raw_results" in raw_scope
            else [raw_scope] if raw_scope else []
        )
    else:
        scope_input = raw_scope
    scope = _freeze_roster_rows(usage_ctx, "scope_review", scope_input)
    frozen = {"multi_model_review": triad, "scope_review": scope}
    if not triad and not scope:
        empty_row = empty_roster_placeholder()
        triad[str(empty_row["slot_id"])] = empty_row
        setattr(usage_ctx, "_review_custody_lost", True)
    setattr(usage_ctx, "_review_frozen_rows", frozen)
    setattr(usage_ctx, "_review_frozen_scope_raw", scope_wrapper)


def reconcile_reserved_review_roster(usage_ctx: Any, reserved: Any) -> None:
    """Reconcile a first paid wave against its write-ahead roster.

    The durable reservation is the same actor authority used by a later retry.
    Reusing the frozen-roster merge here prevents an executor exception from
    silently dropping a reserved operation before the first caller returns.
    """
    if not isinstance(reserved, dict):
        return
    prepare_frozen_review_reconciliation(
        usage_ctx,
        SimpleNamespace(
            triad_raw_results=copy.deepcopy(
                reserved.get("multi_model_review") or []
            ),
            scope_raw_result={
                "raw_results": copy.deepcopy(reserved.get("scope_review") or [])
            },
        ),
    )
    merge_frozen_review_reconciliation(usage_ctx)


def _frozen_actor(row: Dict[str, Any], slot: Any) -> Any:
    from ouroboros.review_substrate import ReviewActorRecord

    status = str(row.get("status") or "")
    raw_text = str(row.get("raw_text") or row.get("text") or "")
    actor_status = (
        "not_dispatched" if status == "not_dispatched"
        else "error" if status == "error"
        else "ok" if raw_text or status in {"responded", "ok", "empty", "parse_failure", "partial"}
        else "error"
    )
    usage = copy.deepcopy(row.get("usage") or {}) if isinstance(row.get("usage"), dict) else {}
    for key in (
        "pending_invocation_id", "delegated_run_id", "physical_attempt_state",
        "provider_status_code", "interrupted_batch_end_attempt_id", "delegated_run_started", "review_thread_id",
        "review_turn_id", "review_thread_receipt", "auth_route_receipt",
        "profile_continuity_receipt", "applied_profile", "capability_delta",
    ):
        value = row.get(key)
        if value not in (None, "") and key not in usage:
            usage[key] = copy.deepcopy(value)
    if row.get("failure_phase"):
        usage["review_failure_phase"] = str(row["failure_phase"])
    operation_state = str(row.get("operation_state") or "settled")
    http_status = row.get("http_status")
    if isinstance(http_status, bool):
        http_status = None
    elif http_status is not None:
        try:
            http_status = int(http_status)
        except (TypeError, ValueError, OverflowError):
            http_status = None
    if http_status is not None and "http_status" not in usage:
        usage["http_status"] = http_status
    pending = bool(row.get("late_result_pending")) or operation_state in _PENDING_STATES
    return ReviewActorRecord(
        slot_id=str(getattr(slot, "slot_id", "") or ""),
        model=str(row.get("model_id") or row.get("model") or getattr(slot, "model", "")),
        status=actor_status,
        raw_text=raw_text,
        outcome=copy.deepcopy(row.get("outcome") or {}),
        usage=usage,
        prompt_ref=dict(row.get("prompt_ref") or {}),
        response_ref=dict(row.get("response_ref") or {}),
        late_result_pending=pending,
        http_status=http_status,
        coverage=copy.deepcopy(row.get("coverage") or {}) if isinstance(row.get("coverage"), dict) else {},
        failure_details=copy.deepcopy(row.get("failure_details") or {}) if isinstance(row.get("failure_details"), dict) else {},
        quorum_contribution=bool(row.get("quorum_contribution")),
        operation_state=operation_state,
        recovery_binding=dict(row.get("recovery_binding") or {}),
        **{key: row.get(key) is True for key in ("error_event_logged", "error_event_unconfirmed")},
        **{key: str(row.get(key) or "") for key in (
            "error", "operation_id", "transport_status", "failure_code", "reset_at",
            "reported_cause", "parse_status", "semantic_verdict", "provider",
            "actor_role", "reason", "enforcement_impact", "review_wave_id",
        )},
    )


def merge_frozen_review_reconciliation(usage_ctx: Any) -> None:
    """Keep the original roster; only its exact pending operation may change."""
    frozen = getattr(usage_ctx, "_review_frozen_rows", None)
    if not isinstance(frozen, dict):
        return

    def _merge(surface: str, current: List[Any]) -> List[Dict[str, Any]]:
        originals = frozen.get(surface) if isinstance(frozen.get(surface), dict) else {}
        current_groups: Dict[str, List[Dict[str, Any]]] = {}
        invalid_rows: List[Dict[str, Any]] = []
        for index, row in enumerate(current):
            slot_id = str(row.get("slot_id") or row.get("slot") or "") if isinstance(row, dict) else ""
            if not slot_id:
                invalid_rows.append(_custody_lost_row(
                    surface, index,
                    "current review roster row has no slot id" if isinstance(row, dict)
                    else "current review roster row is not an object", row,
                ))
                setattr(usage_ctx, "_review_custody_lost", True)
                continue
            current_groups.setdefault(slot_id, []).append(row)
        ambiguous_slots = {
            slot_id for slot_id, rows in current_groups.items() if len(rows) != 1
        }
        if ambiguous_slots:
            setattr(usage_ctx, "_review_custody_lost", True)
        current_by_slot = {
            slot_id: rows[0]
            for slot_id, rows in current_groups.items()
            if slot_id not in ambiguous_slots
        }
        merged: List[Dict[str, Any]] = []
        for slot_id, original in originals.items():
            if str(original.get("operation_state") or "") == "custody_lost":
                merged.append(copy.deepcopy(original))
                setattr(usage_ctx, "_review_custody_lost", True)
                continue
            if slot_id in ambiguous_slots:
                merged.append(_custody_lost_row(
                    surface, slot_id, "current review roster contains duplicate slot ids", original,
                ))
                setattr(usage_ctx, "_review_custody_lost", True)
                continue
            if not _row_is_pending(original):
                merged.append(copy.deepcopy(original))
                continue
            candidate = current_by_slot.get(slot_id)
            operation_id = str(original.get("operation_id") or "")
            if candidate is not None and operation_id and str(
                candidate.get("operation_id") or ""
            ) == operation_id:
                collected = copy.deepcopy(candidate)
                if isinstance(original.get("review_plan"), dict):
                    collected["review_plan"] = copy.deepcopy(original["review_plan"])
                merged.append(collected)
                continue
            lost = copy.deepcopy(original)
            lost["operation_state"] = "custody_lost"
            lost["late_result_pending"] = True
            merged.append(lost)
            setattr(usage_ctx, "_review_custody_lost", True)
        for slot_id in sorted(current_by_slot):
            row = current_by_slot[slot_id]
            if slot_id not in originals:
                extra = copy.deepcopy(row)
                extra["operation_state"] = "custody_lost"
                extra["late_result_pending"] = True
                merged.append(extra)
                setattr(usage_ctx, "_review_custody_lost", True)
        for slot_id in sorted(ambiguous_slots - set(originals)):
            rows = current_groups[slot_id]
            row = min(
                rows,
                key=lambda item: json.dumps(
                    item, sort_keys=True, ensure_ascii=True, default=str,
                ),
            )
            merged.append(_custody_lost_row(
                surface, slot_id, "current review roster contains duplicate slot ids", row,
            ))
        for row in sorted(
            invalid_rows,
            key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=True, default=str),
        ):
            merged.append(copy.deepcopy(row))
        return merged

    triad_now = getattr(usage_ctx, "_last_triad_raw_results", None)
    triad_rows = (
        list(triad_now) if isinstance(triad_now, (list, tuple))
        else [] if triad_now is None else [triad_now]
    )
    triad = _merge(
        "multi_model_review",
        triad_rows,
    )
    scope_now = getattr(usage_ctx, "_last_scope_raw_result", None)
    scope_wrapper = copy.deepcopy(scope_now) if isinstance(scope_now, dict) else {}
    if isinstance(scope_now, dict):
        raw_rows = scope_now.get("raw_results") if "raw_results" in scope_now else None
        scope_rows = (
            list(raw_rows) if isinstance(raw_rows, (list, tuple))
            else [raw_rows] if raw_rows is not None
            else [scope_now] if scope_now else []
        )
    else:
        scope_rows = [] if scope_now is None else [scope_now]
    merged_scope = _merge("scope_review", scope_rows)
    if not scope_wrapper:
        frozen_wrapper = getattr(usage_ctx, "_review_frozen_scope_raw", None)
        scope_wrapper = copy.deepcopy(frozen_wrapper) if isinstance(frozen_wrapper, dict) else {}
    if merged_scope:
        scope_wrapper["raw_results"] = merged_scope
    usage_ctx._last_triad_raw_results = triad
    usage_ctx._last_scope_raw_result = scope_wrapper


def review_retry_cancelled(usage_ctx: Any) -> bool:
    """Return whether durable cancellation forbids another review send.

    Retry rails have more than one entry point (transport exceptions and
    format-repair/empty responses). Keep the durable stop check in one seam so
    every path observes the same fail-closed owner decision before dispatch.
    """
    return bool(review_stop_cause(usage_ctx))


REVIEW_STOP_WORDS = {"stopped": "this work was stopped",  # by the owner, an agent, a restart or a shutdown alike
                     "owner_deadline": "the owner's deadline for this work has passed",
                     "stop_unreadable": "whether this work was stopped could not be read, so it is treated as stopped"}


def review_stop_cause(usage_ctx: Any, *, propagate_busy: bool = False, tree_root_id: str = "") -> str:
    """What durably stops this work's review now: ``stopped`` (a cancel of the task or its retry root, whoever
    recorded it), ``stop_unreadable`` or ``""`` on the canonical root. Only a caller retrying admission opts into contention."""
    from ouroboros import cancel_intents
    from ouroboros.store import StoreBusy
    from ouroboros.tool_access_paths import canonical_data_root

    task_id = str(getattr(usage_ctx, "task_id", "") or "")
    if not task_id or not getattr(usage_ctx, "drive_root", None):
        return ""
    try:
        drive_root = canonical_data_root(usage_ctx)
        if cancel_intents.cancel_pending(drive_root, task_id, strict=True, **({"tree_root_id": tree_root_id} if tree_root_id else {})):
            return "stopped"
        retry_root = cancel_intents._validated_retry_root_cancel_key(drive_root, task_id)
        return "stopped" if retry_root and cancel_intents.cancel_pending(drive_root, retry_root, strict=True) else ""
    except Exception as exc:
        busy = exc.__cause__ if isinstance(exc, cancel_intents.CancelIntentLineageIndeterminate) else exc
        if not (propagate_busy and isinstance(busy, StoreBusy) and busy.reason == "contention"
                and getattr(busy, "rollback_confirmed", None) is not False):
            return "stop_unreadable"
    raise busy


def retryable_review_exception(
    exc: Exception, usage_ctx: Any,
    attempt_history: Optional[_ReviewAttemptHistory] = None,
) -> bool:
    """Whether a second byte-identical review send has a terminal basis."""
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.owner_pause import OwnerPauseRefused

    # A claimed send is lookup-only. A start closed unsent has nothing left to send, and a stop or deadline met before a
    # second attempt would replace its failure. Owner controls and a scope refusal also end this send attempt.
    if (getattr(exc, "engine_claim", "") or getattr(exc, "delegated_start_unsent", False)
            or isinstance(exc, OwnerPauseRefused) or isinstance(exc.__cause__, OwnerPauseRefused)
            or captured_create_refusal(exc) or getattr(exc, "code", "") in (REVIEW_START_LOOKUP_ONLY, *SCOPE_REFUSALS) or review_retry_cancelled(usage_ctx)):
        return False

    history = attempt_history
    if history is None:
        history = _ReviewAttemptHistory()
        history.observe(exc)
    classification = None if history.unknown_outcome_seen else classify_llm_exception(exc)
    if history.unknown_outcome_seen or classification.kind == "provider_outcome_unknown":
        if usage_ctx is not None:
            setattr(usage_ctx, "_review_custody_lost", True)
        # Read-only provider exception properties must not replace the failure
        # or weaken the no-resend decision; the annotation is diagnostic only.
        try:
            if not str(getattr(exc, "code", "") or ""):
                setattr(exc, "code", "provider_outcome_unknown")
        except Exception:
            pass
        return False
    return classification.retry_same_request


def _attempt_key(request: Any, slot: Any) -> str:
    retry_key = str(getattr(request, "retry_key", "") or "").strip()
    slot_messages = (getattr(request, "slot_messages", {}) or {}).get(
        str(getattr(slot, "slot_id", "") or "")
    )
    slot_data = {
        key: getattr(slot, key, None) for key in (
            "slot_id", "model", "effort", "max_tokens", "temperature", "role_hint",
            "use_local", "route", "session_target", "session_profile",
            # Actor binding is operation identity: a changed configured-subagent
            # reference mints a new attempt key, exactly like a changed route.
            "subagent_id",
        )
    }
    if getattr(slot, "default_temperature", None) is not None:
        slot_data["default_temperature"] = slot.default_temperature
    if getattr(slot, "processing_preference", None) is not None:
        slot_data["processing_preference"] = slot.processing_preference
    if str(getattr(slot, "session_access", "") or "readonly") != "readonly":
        slot_data["session_access"] = slot.session_access  # writable rights are identity
    slot_data.update({"engine": slot.engine} if getattr(slot, "engine", "") else {})  # where a seat runs; owned: old key
    identity = {
        "retry_key": retry_key,
        "surface": getattr(request, "surface", ""),
        "task_id": getattr(request, "task_id", ""),
        "call_type": getattr(request, "call_type", ""),
        "session_root": getattr(request, "session_root", ""),
        "slot": slot_data,
    }
    # An explicit retry key is the logical-operation identity. Mutable prompt
    # history must not turn a retry of that operation into a second paid send.
    # Callers change the key for genuinely new material/cycles; old callers
    # without one retain the full content-addressed behavior byte-for-byte.
    if retry_key:
        payload = identity
    else:
        payload = {
            **identity,
            "task_attempt": getattr(request, "task_attempt", None),
            "max_tokens": getattr(request, "max_tokens", None),
            "temperature": getattr(request, "temperature", None),
            "no_proxy": getattr(request, "no_proxy", None),
            "messages": slot_messages if slot_messages is not None else getattr(request, "messages", []),
            "goal": getattr(request, "goal", ""),
            "scope": getattr(request, "scope", ""),
            "subject": getattr(request, "subject", ""),
            "evidence_refs": getattr(request, "evidence_refs", []),
            "evidence": getattr(request, "evidence", {}),
            "policy": getattr(request, "policy", {}),
            "session_task": getattr(request, "session_task", ""),
        }
        if getattr(request, "default_temperature", None) is not None:
            payload["default_temperature"] = request.default_temperature
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()


def _logical_timeout(slot: Any, calendar: Dict[str, Any]) -> Optional[float]:
    """The slot's logical window, ``None`` when nothing true bounds it: the delivery fact
    decides, so a retrieving api row's episode never borrows one send's socket timeout."""
    from ouroboros.review_execution import delivery_retrieves

    return review_operation_timeout_sec(
        getattr(slot, "timeout_sec", None),
        retrieves=delivery_retrieves(getattr(slot, "route", None), getattr(slot, "native_retrieval", None)),
        transport_timeout_sec=getattr(slot, "transport_timeout_sec", None),
        **calendar,
    )


def _rejoin_window(root: Any, token: str, frozen_row: Any, logical_window: Optional[float]) -> Optional[float]:
    """Remaining ORIGINAL window of the paid operation a rejoin attaches to (#1547):
    saved facts only (durable STARTED/START_REQUESTED start + ``max_seconds``, else the
    frozen row's ``awaiting_since`` + this slot's logical window), floored at the
    settlement margin — so a repeated collect never extends it and an expired run
    gets exactly the margin, never a fresh full window. A recorded cap keeps its number;
    without one, a stored request with no ``maxSeconds`` sent the run with its clock off, so
    the rejoin has no window either (``None``); an unreadable body keeps the saved facts."""
    from ouroboros.config import NESTED_SETTLEMENT_MARGIN_SEC

    started, max_seconds, clock_off = "", 0.0, False
    if root is not None and token:
        try:
            record = invocation_record(root, token) or {}
            started, cap = run_timing(root, str(record.get("run_id") or ""), window=True)
            # A start never bound to a run still began at its durable request row.
            started = started or str(record.get("requested_at") or "")
            max_seconds = float(cap or record.get("max_seconds") or 0)
            body = record.get("request")
            clock_off = max_seconds <= 0 and isinstance(body, dict) and bool(body) and "maxSeconds" not in body
        except Exception:
            log.debug("rejoin window: durable custody unreadable", exc_info=True)
    if clock_off:
        return None
    if not (started and max_seconds > 0) and isinstance(frozen_row, dict) and logical_window is not None:
        started, max_seconds = str(frozen_row.get("awaiting_since") or ""), float(logical_window)
    sent = parse_deadline_ts(started) if max_seconds > 0 else None
    remaining = (sent - utc_now()).total_seconds() + max_seconds if sent is not None else 0.0
    return max(remaining, float(NESTED_SETTLEMENT_MARGIN_SEC))


def _emit_operation(
    usage_ctx: Any,
    *,
    task_id: str,
    request: Any,
    entry: ActiveReviewAttempt,
    slot: Any,
    phase: str,
    actor: Any = None,
    **extra: Any,
) -> None:
    if usage_ctx is None:
        return
    try:
        event_queue = getattr(usage_ctx, "event_queue", None)
        values = {
            "task_id": task_id,
            "operation_id": entry.operation_id,
            "phase": phase,
            "kind": "review",
            "task_attempt": getattr(request, "task_attempt", None),
            "execution_id": str(getattr(usage_ctx, "execution_id", "") or ""),
            # ReviewRequest has no separate round carrier; the unique physical
            # operation is the stable round identity for both terminal events.
            "round_id": str(getattr(request, "round_id", "") or entry.operation_id),
            "slot_id": str(getattr(slot, "slot_id", "") or ""),
            # The panel this seat serves, as its wait rows name it (``review_pause.panel_activity``).
            "model_wait_owner_id": str(getattr(getattr(entry, "operation", None), "owner_id", "") or ""),
            **extra,
        }
        if event_queue is not None:
            emit_cognitive_operation_event(event_queue, **values)
        else:
            from ouroboros.tools.review_helpers import emit_review_event

            emit_review_event(usage_ctx, {"type": "cognitive_operation", **values})
        if phase == "started":
            # The cue may have gone idle before this panel acquired its first seat.
            # Both frames share the control FIFO: publish the seat before waking its reader.
            from ouroboros.model_sleep import announce_resumed

            operation = getattr(entry, "operation", None)
            wait = getattr(operation, "wait", None)
            if wait is not None and not operation.author_detached:
                announce_resumed(SimpleNamespace(event_queue=wait.event_queue, task_id=task_id,
                                                  current_chat_id=wait.task.get("chat_id")))
    except Exception:
        log.debug("review operation event failed", exc_info=True)
    try:
        emit = getattr(usage_ctx, "emit_progress_fn", None)
        if callable(emit) and phase in {"started", "finished", "failed"}:
            from ouroboros.review_execution_projection import review_actor_progress_text

            emit(review_actor_progress_text(request.reporting_surface, phase, slot, actor))
    except Exception:
        # Publish custody before best-effort UI disclosure.
        log.debug("review actor progress failed", exc_info=True)


def _late_or_timeout_actor(
    slot: Any, entry: Any, timeout: Optional[float], error_actor: Callable[..., Any],
    *, released_early: bool = False,
) -> Any:
    if entry is not None:
        with _ACTIVE_LOCK:
            if entry.event.is_set() and entry.actor is not None:
                try:
                    return copy.deepcopy(entry.actor)
                except Exception:
                    return entry.actor
            if released_early:
                entry.released_early = True  # the roster itself was registered by the caller
            else:
                entry.timed_out = True
    window = "no logical window" if timeout is None else f"window {timeout:g}s"
    if released_early and entry is not None:
        # Paid iff dispatched: a $0 presence until the settled row proves a physical send.
        message = f"Pending dispatch; the physical review operation is in flight ({window})"
        state = "pending_dispatch"
    else:
        message = (f"Timeout after {timeout:g}s" if timeout is not None else "Wait ended (no logical window)") + (
            "; physical review operation remains in flight")
        state = "in_flight" if entry is not None else "settled"
    actor = error_actor(
        slot, message, entry.operation_id if entry is not None else "", state,
    )
    if entry is not None:
        if released_early:
            actor.late_result_pending = True
        if entry.retry_state:  # a released wait may already own an exact run ID, and its start's recorded gap
            from ouroboros.review_session_usage import pending_custody_facts

            actor.usage = {**(getattr(actor, "usage", None) or {}), **pending_custody_facts(entry.retry_state)}
        actor.awaiting_since = entry.started_at
        stamp_review_controller(actor, entry)
    return actor


def finalize_review_actor(actor: Any, *, operation_id: str, late: bool = False) -> tuple:
    """Apply the same physical-outcome facts at production and exact recovery."""
    failure_custody = getattr(actor, "usage", None) or {}
    physical_attempt_state = str(failure_custody.get("physical_attempt_state") or "").strip().lower()
    malformed_physical_state = bool(physical_attempt_state and physical_attempt_state not in PHYSICAL_ATTEMPT_STATES)
    if malformed_physical_state:
        # Treat malformed provenance as an unknown paid outcome.  A typed
        # HTTP status cannot make an unrecognized state safe to replay.
        physical_attempt_state = "unresolved"
        failure_custody["physical_attempt_state"] = physical_attempt_state
        failure_custody.pop("provider_status_code", None)
        if hasattr(actor, "usage"):
            actor.usage = failure_custody
    pending_invocation = str(failure_custody.get("pending_invocation_id") or "")
    terminal_response = not malformed_physical_state and bool(
        _terminal_provider_status(actor, failure_custody) or failure_custody.get("interrupted_batch_end_attempt_id"))
    capture_outcome_unknown = (
        (physical_attempt_state in {"dispatched", "unresolved"} or failure_custody.get("stream_incomplete") is True)
        and not terminal_response
    )
    legacy_unknown = str(getattr(actor, "failure_code", "") or "") == "provider_outcome_unknown"
    # An explicit loss still wins over a terminal answer on a later physical attempt.
    explicit_custody_lost = str(
        getattr(actor, "operation_state", "") or ""
    ).strip().lower() == "custody_lost"
    custody_lost = (
        explicit_custody_lost
        or malformed_physical_state
        or (legacy_unknown and not terminal_response)
        or capture_outcome_unknown
    )
    if (malformed_physical_state or capture_outcome_unknown) and str(getattr(actor, "failure_code", "") or "") != "provider_outcome_unknown":
        # The physical capture is stronger than a legacy/mocked actor code:
        # without a terminal provider response, a second paid send is unsafe.
        actor.failure_code = "provider_outcome_unknown"
    if malformed_physical_state and hasattr(actor, "http_status"):
        actor.http_status = None
    positive_physical_custody = physical_attempt_state in POSITIVE_PHYSICAL_ATTEMPT_STATES
    synthetic_not_dispatched = (
        str(getattr(actor, "operation_state", "") or "").strip().lower()
        == "not_dispatched"
        or str(getattr(actor, "status", "") or "").strip().lower()
        == "not_dispatched"
    )
    not_dispatched = synthetic_not_dispatched and not positive_physical_custody
    if positive_physical_custody and str(
        getattr(actor, "status", "") or ""
    ).strip().lower() == "not_dispatched":
        actor.status = "error"
        if not str(getattr(actor, "error", "") or ""):
            actor.error = (
                "Positive physical-attempt custody contradicted a synthetic "
                "not-dispatched status"
            )
    actor.operation_id = operation_id
    actor.operation_state = (
        "custody_lost" if custody_lost else
        "not_dispatched" if not_dispatched else
        "in_flight" if pending_invocation else "late_settled" if late else "settled"
    )
    actor.late_result_pending = bool(pending_invocation or custody_lost)
    return failure_custody, physical_attempt_state, terminal_response, pending_invocation, custody_lost


def _settle_review_attempt(
    entry: ActiveReviewAttempt,
    slot: Any,
    actor: Any,
    *,
    usage_ctx: Any,
    request: Any,
    task_id: str,
    result_queue: "queue.Queue[Any]",
    settle_actor: Any = None,
) -> Optional[Callable[[], bool]]:
    """Save one physical review settlement, then publish it to process-local custody.

    A failed save keeps the answer under its operation id, never ready and never re-sent,
    and returns a pending row to every observer (``review_wave.hold_unsaved_answer``)."""
    late = bool(entry.timed_out or entry.detached)
    usage = getattr(actor, "usage", None) or {}
    if (entry.pause_before_launch and entry.started_at and str(getattr(actor, "operation_state", "")) != "custody_lost"
            and not (usage.get("pending_invocation_id") or usage.get(HOST_REFUSAL) or usage.get("engine_claim") in {"refused", "accepted", "unknown"})):
        # The first handoff lost to Pause under the launch lock. Its worker
        # has now actually ended: this exact unsent refusal can be collected.
        # Known claim outcomes and positive/unknown physical custody still win.
        actor.operation_state = "not_dispatched"
    facts = finalize_review_actor(actor, operation_id=entry.operation_id, late=late)
    publish = functools.partial(_publish_settlement, entry, slot, actor, facts, usage_ctx=usage_ctx,
                                request=request, task_id=task_id, result_queue=result_queue)
    if settle_actor is not None:
        try:
            if getattr(actor, "_producer_payload", None) is not None and not actor.response_ref:
                # The route already tried to save these bytes. Leave before trying again.
                raise OSError("the returned review outcome is not durable")
            settle_actor(slot, actor)
        except Exception as exc:
            from ouroboros.review_wave import hold_unsaved_answer

            return hold_unsaved_answer(entry, slot, actor, exc, save=functools.partial(settle_actor, slot, actor),
                                       publish=publish, result_queue=result_queue)
    publish(late=late)
    return None


def _publish_settlement(entry: ActiveReviewAttempt, slot: Any, actor: Any, facts: tuple, *, late: bool,
                        usage_ctx: Any, request: Any, task_id: str, result_queue: "queue.Queue[Any]") -> None:
    """Make one durably saved settlement ready, collectable and released from the registry."""
    failure_custody, physical_attempt_state, terminal_response, pending_invocation, custody_lost = facts
    with _ACTIVE_LOCK:
        entry.actor, entry.save_requested = actor, None
        entry.event.set()
        entry.returned.set()
        code = getattr(actor, "failure_code", "")
        # A failed recheck blocks this sender. The next collector must prove the claim slot is still empty.
        reserved = (pending_invocation and entry.retry_state.get("unposted_reservation") == pending_invocation
                    and getattr(usage_ctx, "_review_continuation_first_send_only", False))
        if _ACTIVE.get(entry.key) is entry and (custody_lost or (code == REVIEW_START_LOOKUP_ONLY and not reserved)):
            _NO_RESEND.setdefault(entry.key, entry.operation_id)
        # API transport errors may retry after settlement. A delegated session
        # has already spent its one run even when it settled as an error.
        pending = getattr(usage_ctx, "_review_pending_invocations", None)
        if pending_invocation and usage_ctx is not None:
            if not isinstance(pending, dict):
                pending = {}
                setattr(usage_ctx, "_review_pending_invocations", pending)
            pending[entry.key] = {
                "pending_invocation_id": pending_invocation,
                "operation_id": entry.operation_id,
            }
        if code == "review_custody_lost" and getattr(request, "reconcile_only", False) and usage_ctx is not None:
            setattr(usage_ctx, "_review_custody_lost", True)
        retry_key = str(getattr(request, "retry_key", "") or "")
        explicit_retry = bool(retry_key.strip())
        route = getattr(slot, "route", "")
        route_value = str(getattr(route, "value", route) or "")
        # A keyed plan/commit cycle owns one exact paid API attempt. Retain a
        # terminal API actor while the sibling cycle is still settling; otherwise
        # a retry can buy this already-settled slot again before the wave closes.
        keyed_terminal_api_error = bool(
            explicit_retry
            and (str(getattr(request, "surface", "") or "") == "plan_review" or retry_key.startswith("commit_review:"))
            and route_value != "agent_session"
            and not pending_invocation
            # The actor's terminal state is the canonical settlement fact;
            # adapters are not required to populate the optional physical
            # capture metadata just to make same-cycle custody replayable.
            and actor.status == "error"
            and str(getattr(actor, "operation_state", "") or "")
            not in {"not_dispatched", "in_flight", "custody_lost"}
            # Explicit reserved/released states are pre-dispatch and stay
            # eligible for a real retry. An unresolved bill can still have a terminal reply to replay.
            and physical_attempt_state in _PHYSICAL_CAPTURE_STATES
            and (physical_attempt_state in {"", "settled"} or terminal_response)
        )
        replayable = (
            actor.status in {"ok", "empty"}
            or keyed_terminal_api_error
            or bool(failure_custody.get("delegated_run_started") and not pending_invocation)
            # A typed $0 refusal settled after the author left replays at collection.
            # Pause's unsent slot must not turn a pending-row rejoin into a new send;
            # an ordinary same-cycle refusal before any release remains retryable.
            or (explicit_retry and str(getattr(actor, "operation_state", "") or "") == "not_dispatched"
                and (entry.released_early or (entry.pause_before_launch and (late or entry.detached or entry.timed_out))))
        )
        plan_wave: Dict[str, Any] = {}
        if entry.released_early and (roster := _RELEASED_WAVES.get(entry.wave_key)) and (
                roster.get("operations", {}).get(slot.slot_id, entry.operation_id) == entry.operation_id):
            slot_id = str(getattr(slot, "slot_id", "") or "")
            # A worker that ended without a terminal answer leaves an operation whose
            # outcome is unknown: the wave still wakes its task, but the seat is
            # neither settled nor failed (#1547).
            unresolved = released_slot_unresolved(actor)
            roster["slots"][slot_id] = RELEASED_UNRESOLVED if unresolved else str(actor.status or "settled")
            # Custody's own copy of this settled seat, taken NOW: the hook that composes the wave's frame
            # absorbs the seats whose record write has not landed (a sibling's hook still running, or a
            # store failure) at $0 instead of reporting them as still owed. The live registry cannot
            # serve it — a settled entry leaves it as soon as its worker's publication ends.
            roster.setdefault("actors", {})[slot_id] = {"actor": copy.deepcopy(actor), "slot": slot}
            if getattr(request, "surface", "") == "plan_review":
                plan_wave = copy.deepcopy(roster)  # counted completion may precede physical adviser completion
            if all(roster["slots"].values()):
                _RELEASED_WAVES.pop(entry.wave_key)  # every seat settled: the wave's roster is done
        if replayable and not failure_custody.get("earlier_answer_read_pending") and usage_ctx is not None and (late or explicit_retry):
            settled = getattr(usage_ctx, "_review_settled_attempts", None)
            if not isinstance(settled, dict):
                settled = {}
                setattr(usage_ctx, "_review_settled_attempts", settled)
            try:
                settled[entry.key] = copy.deepcopy(actor)
            except Exception:
                log.debug("late review actor copy failed", exc_info=True)
    if not pending_invocation and not custody_lost:
        _emit_operation(
            usage_ctx, task_id=task_id, request=request, entry=entry, slot=slot,
            phase="failed" if actor.status == "error" else "finished",
            actor=actor,
        )
    if entry.released_early:  # each reply lands; the recorded counted council decides its completion
        from ouroboros.tools.plan_ask import settle_released_reply

        settle_released_reply(usage_ctx, request=request, task_id=task_id, actor=actor, slot=slot,
                              settled_wave=dict(plan_wave.get("slots") or {}), roster_size=int(plan_wave.get("total") or 0),
                              settled_actors=plan_wave.get("actors") or {})
    if late and not pending_invocation and not custody_lost and usage_ctx is not None:
        try:
            from ouroboros.tools.review_helpers import emit_review_event

            emit_review_event(usage_ctx, {
                "type": "review_late_result",
                "task_id": task_id,
                "surface": getattr(request, "surface", ""),
                "slot_id": getattr(slot, "slot_id", ""),
                "operation_id": entry.operation_id,
                "status": actor.status,
                "response_ref": actor.response_ref,
                "operation_state": actor.operation_state,
            })
        except Exception:
            log.debug("late review result event failed", exc_info=True)
    result_queue.put(actor)
    # A settled actor is collectable, but its worker still owns publication.
    # Siblings must not close the operation before durable notice/retry custody.
    with _ACTIVE_LOCK:
        if _ACTIVE.get(entry.key) is entry:
            _ACTIVE.pop(entry.key, None)
    release_review_operation(entry)


RELEASED_UNRESOLVED = "unresolved"


def released_slot_unresolved(actor: Any) -> bool:
    """A released seat whose physical operation has no known outcome yet."""
    state = actor.get("operation_state") if isinstance(actor, dict) else getattr(actor, "operation_state", "")
    return str(state or "") in {"in_flight", "custody_lost"}


def _wave_key(request: Any) -> str:
    return "|".join(str(getattr(request, key, "") or "") for key in ("surface", "task_id", "retry_key"))


def _pending_checkpoint(usage_ctx: Any, request: Any, slot_id: str, operation_id: str) -> Any:
    """Bind the surface's existing write-ahead callback to one exact operation."""
    checkpoint = getattr(usage_ctx, "_review_pending_invocation_checkpoint", None)
    if not callable(checkpoint):
        return None
    surface = str(getattr(request, "surface", "") or "")
    def record(invocation_id: str) -> None:
        checkpoint(surface=surface, slot_id=slot_id, operation_id=operation_id, invocation_id=invocation_id)
    return record


def worker_custodian(entry: Any) -> Any:
    """The process lifetime this worker holds; only ``entry.operation`` owns execution."""
    return getattr(entry, "operation", None) or getattr(entry, "detached_custodian", None)


def operation_has_live_workers(operation: Any) -> bool:
    with _ACTIVE_LOCK:
        return any(worker_custodian(entry) is operation for entry in _ACTIVE.values())


def _slot_record(usage_ctx: Any, name: str, request: Any, slot_id: str) -> Any:
    """``usage_ctx.<name>[surface][slot_id]``: a seat's reserved operation id or frozen roster row; else ``None``."""
    table = getattr(usage_ctx, name, None)
    table = table.get(str(getattr(request, "surface", "") or "")) if isinstance(table, dict) else None
    return table.get(slot_id) if isinstance(table, dict) else None


def _another_purchase(request: Any, usage_ctx: Any, slot_id: str, actor: Any) -> bool:
    """Whether a cached settlement answered another purchase than the change, result or skill review asking (#3418):
    its key omits the question, so a changed question, or a repeat whose earlier row was compacted, shares the retry
    key while this purchase reserved its own operation for the seat. A commit (its narrower policy is its own), a
    rejoin or collection (it reserves nothing) and an unreserved seat keep the cache; live and unknown seats too."""
    operation = str(_slot_record(usage_ctx, "_review_reserved_operations", request, slot_id) or "")
    return bool(actor is not None and operation and not getattr(request, "reconcile_only", False)
                and getattr(usage_ctx, "_current_review_tool_name", "") in ("review_change", "review_result", "review_skill")
                and str(getattr(actor, "operation_id", "") or "") != operation)


def review_dispatch_plan(request: Any, slots: List[Any], usage_ctx: Any) -> Dict[str, tuple]:
    """How each slot of this call will proceed, read before any window or send.

    ``("relay", operation)``: a live worker of this process already owns it;
    ``("settled", None)``: a no-resend refusal or a cached settlement it may replay (``_another_purchase``) answers it;
    ``("send", operation_id)``: a physical operation this call owns — the exact pending delegated
    operation it rejoins (cold: its frozen row's, as ``start`` rejoins it), or ``""`` for a new one.
    """
    settled = getattr(usage_ctx, "_review_settled_attempts", None)
    pending = getattr(usage_ctx, "_review_pending_invocations", None)
    cold = bool(getattr(request, "reconcile_only", False))
    settled = settled if isinstance(settled, dict) else {}
    pending = pending if isinstance(pending, dict) else {}
    plan: Dict[str, tuple] = {}
    with _ACTIVE_LOCK:
        for slot in slots:
            key = _attempt_key(request, slot)
            entry = _ACTIVE.get(key)
            retry = pending.get(key) if isinstance(pending.get(key), dict) else {}
            if entry is not None:
                plan[str(slot.slot_id)] = ("relay", entry.operation)
            elif not retry.get("observe_bound_run_id") and (_NO_RESEND.get(key) or (key in settled and (retry or not _another_purchase(
                    request, usage_ctx, str(slot.slot_id), settled[key])))):  # as ``start`` below decides
                plan[str(slot.slot_id)] = ("settled", None)
            else:
                row = _slot_record(usage_ctx, "_review_frozen_rows", request, str(slot.slot_id)) if cold else None
                retry = retry or (row if isinstance(row, dict) and _row_is_pending(row) else {})
                plan[str(slot.slot_id)] = ("send", str(retry.get("operation_id") or ""))
    return plan


def run_custodied_review_slots(*, request: Any, slots: List[Any], usage_ctx: Any,
                              reserved_operations: Optional[Dict[str, str]] = None, **custody: Any) -> List[Any]:
    """Bind wait, controls and lifetime before sends; retained refusals at $0 leave other seats running."""
    from ouroboros.review_wave import review_wave_scope

    if reserved_operations is None:  # legacy surfaces reserve on their call view
        maps = getattr(usage_ctx, "_review_reserved_operations", None)
        table = maps.get(str(getattr(request, "surface", "") or "")) if isinstance(maps, dict) else None
        reserved_operations = table if isinstance(table, dict) else {}
    drain_args = dict(request=request, usage_ctx=usage_ctx, reserved_operations=reserved_operations, **custody)
    with review_wave_scope(), review_operation_scope(request=request, slots=slots, usage_ctx=usage_ctx,
                                reserved_operations=reserved_operations, task_id=str(custody.get("task_id") or "")) as binding:
        if not binding.refused:
            return _run_custodied_review_slots(slots=slots, **drain_args)
        refused = [custody["error_actor"](slot, binding.refused[str(slot.slot_id)],
                                          str(reserved_operations.get(str(slot.slot_id)) or ""), "not_dispatched")
                   for slot in slots if str(slot.slot_id) in binding.refused]
        runnable = [slot for slot in slots if str(slot.slot_id) not in binding.refused]
        actors = refused + (_run_custodied_review_slots(slots=runnable, **drain_args) if runnable else [])
        order = {str(slot.slot_id): index for index, slot in enumerate(slots)}
        return sorted(actors, key=lambda actor: order.get(str(actor.slot_id), len(order)))


def _execute_review_attempt(*, admitted, request, slot, entry, usage_ctx, task_id,
                            review_usage_scope, run_slot, error_actor, settle_actor,
                            result_queue, logical_deadline, first_window, opened_at, closes_at):
    _emit_operation(
        usage_ctx, task_id=task_id, request=request, entry=entry, slot=slot,
        phase="started",
    )
    # No window (``inf``) scopes no execution deadline and reaches the executor as ``None``.
    bounded = math.isfinite(logical_deadline)
    try:
        if not admitted:
            actor = error_actor(slot, "Owner paused before review dispatch", entry.operation_id, "not_dispatched")
            actor.usage["owner_pause_preparing"] = True
        else:
            with (usage_accounting.usage_scope(review_usage_scope),
                  calendar_scope(str(getattr(request, "deadline_at", "") or "")),
                  execution_deadline_scope(logical_deadline, review_slot_id=str(slot.slot_id)) if bounded
                  else contextlib.nullcontext(),
                  review_pause.slot_episode(entry, review_usage_scope),
                  review_first_start_window(first_window, opened_at, lambda: monotonic_now(str(slot.slot_id)),
                                            closes_at=closes_at)):
                actor = run_slot(
                    slot, entry.operation_id, entry.retry_state,
                    logical_deadline if bounded else None,
                    entry.pending_invocation_checkpoint,
                )
    except Exception as exc:
        operation_state = _worker_exception_operation_state(exc, entry.retry_state)
        actor = error_actor(
            slot, f"{type(exc).__name__}: {exc}", entry.operation_id,
            operation_state,
        )
        _attach_worker_exception_facts(actor, exc, entry.retry_state)
    return _settle_review_attempt(
        entry, slot, actor, usage_ctx=usage_ctx, request=request,
        task_id=task_id, result_queue=result_queue, settle_actor=settle_actor,
    )


def _run_custodied_review_slots(
    *,
    request: Any,
    slots: List[Any],
    usage_ctx: Any,
    reserved_operations: Dict[str, str],
    task_id: str,
    usage_meta: Dict[str, Any],
    review_usage_scope: Any,
    run_slot: Callable[[Any, str, Dict[str, Any], float, Any], Any],
    error_actor: Callable[..., Any],
    settle_actor: Any = None,
) -> List[Any]:
    """Run slots with independent logical windows and late-result custody."""
    from ouroboros.review_price import note_left_workers
    from ouroboros.review_records import review_lookup_only
    from ouroboros.review_wave import (ReviewThreadUnstarted, current_review_wave, relay_answer,
                                       retry_unsaved_answer, start_observed, worker_unstarted)

    wave, operation = current_review_wave(), current_review_operation()
    wave.keep_continuation_wait(operation)
    result_queue: "queue.Queue[Any]" = queue.Queue()
    slot_entries: Dict[str, ActiveReviewAttempt] = {}
    slot_deadlines: Dict[str, float] = {}
    slot_windows: Dict[str, Optional[float]] = {}
    immediate_actors: Dict[str, Any] = {}
    owned: List[ActiveReviewAttempt] = []  # the workers this call starts (``review_price.note_left_workers``)
    paid_stamped = False

    def set_slot_window(slot_id: str, window: Optional[float], opened_at: float) -> float:
        """Record duration and end together; infinity is compared, never waited on."""
        deadline = math.inf if window is None else opened_at + window
        slot_windows[slot_id], slot_deadlines[slot_id] = window, deadline
        return deadline

    def start(slot: Any) -> None:
        nonlocal paid_stamped
        key = _attempt_key(request, slot)
        slot_id = str(getattr(slot, "slot_id", "") or "")
        route = getattr(slot, "route", "")
        route_value = str(getattr(route, "value", route) or "")
        def binding_matches(binding, operation):
            return not binding or {k: v for k, v in binding.items() if k != "pending_invocation_id"} == review_operation_binding(request, slot, operation)
        reserved_operation_id = str(reserved_operations.get(slot_id) or "")
        closes_at = first_start_closes_at(calendar := review_calendar_bounds(request, usage_meta))
        window, opened_at = _logical_timeout(slot, calendar), monotonic_now(slot_id)
        set_slot_window(slot_id, window, opened_at)
        frozen_row = _slot_record(usage_ctx, "_review_frozen_rows", request, slot_id)
        rejoining = getattr(request, "reconcile_only", False) and isinstance(frozen_row, dict)
        receipt = getattr(usage_ctx, "_review_reserved_lookup", None)
        root = custody_root(usage_ctx) if getattr(usage_ctx, "drive_root", None) else None
        first_only = getattr(usage_ctx, "_review_continuation_first_send_only", False)
        options = {"raise_unread": True} if receipt or first_only else {}
        try:
            recovered = recover_review_producer(root, request, slot, frozen_row, **options) if rejoining else None
        except OSError as exc:
            immediate_actors[slot_id] = unread_outcome_actor(slot, frozen_row["operation_id"], frozen_row, exc)
            immediate_actors[slot_id].operation_state = "in_flight"  # A held start can have no lookup-only receipt.
            return
        custody_lost = receipt is not None and recovered is None
        with _ACTIVE_LOCK:
            pending_attempts = getattr(usage_ctx, "_review_pending_invocations", None)
            pending_attempts = pending_attempts if isinstance(pending_attempts, dict) else {}
            retry_state = dict(pending_attempts.get(key, {}))
            settled = getattr(usage_ctx, "_review_settled_attempts", None)
            cached_actor = settled.get(key) if isinstance(settled, dict) else None
            if not retry_state and _another_purchase(request, usage_ctx, slot_id, cached_actor):
                cached_actor = None  # another purchase's answer: this one sends its own reserved operation
            if rejoining:
                if _row_is_pending(frozen_row):
                    retry_state = retry_state or {name: str(frozen_row.get(name) or "")
                                                  for name in ("pending_invocation_id", "operation_id")}
                elif not frozen_row.get("recovery_binding"):
                    cached_actor = _frozen_actor(frozen_row, slot)
            retry_token = str(retry_state.get("pending_invocation_id") or "")
            retry_operation_id = str(retry_state.get("operation_id") or "")
            # Only a delegated invocation can rejoin live work after process loss.
            # API rows recover complete CAS outcomes; a token never authorizes a send.
            joined = getattr(usage_ctx, "_review_live_join_only", None)
            exact_recovery = bool(retry_token and retry_operation_id and route_value == "agent_session" and joined is None)
            if recovered is not None:
                # Only the pre-handoff receipt verified by this collector may yield to
                # a first send. Never displace a live worker or a local no-resend fence.
                reserved = (exact_recovery and key not in _ACTIVE and key not in _NO_RESEND
                            and receipt == (retry_operation_id, retry_token, recovered.response_ref))
                cached_actor = recovered
                if recovered.operation_state == "in_flight" and (
                        reserved or (joined is not None and joined is _ACTIVE.get(key))
                        or (receipt is None and not review_lookup_only(recovered))):
                    cached_actor = None  # Existing exact invocation rejoin owns partial/error custody.
            bound_run = retry_state.get("observe_bound_run_id") if exact_recovery else None
            if bound_run and (getattr(cached_actor, "usage", None) or {}).get("delegated_run_id") != bound_run:
                cached_actor = None
            if cached_actor is not None:
                try:
                    cached_actor = copy.deepcopy(cached_actor)
                except Exception:
                    log.debug("cached review actor copy failed", exc_info=True)
            if cached_actor is not None and (
                    not binding_matches(getattr(cached_actor, "recovery_binding", {}), cached_actor.operation_id)
                    or retry_operation_id and cached_actor.operation_id != retry_operation_id):
                cached_actor, custody_lost = None, True
            entry = _ACTIVE.get(key)
            if entry is not None and not binding_matches(entry.recovery_binding, entry.operation_id):
                entry, custody_lost = None, True
            no_resend_operation_id = str(_NO_RESEND.get(key) or "")
            if bound_run and no_resend_operation_id == retry_operation_id:
                no_resend_operation_id = ""  # the executor can only read the already-bound run; leave the resend fence intact
            owner = False
            # The live join was already bound to this producer. Its returned receipt survives
            # removal from _ACTIVE, including a lookup-only result published after the CAS read.
            returned_join = (joined if joined is not None and not custody_lost and joined.key == key
                             and joined.operation_id == (frozen_row or {}).get("operation_id")
                             and binding_matches(joined.recovery_binding, joined.operation_id)
                             and joined.returned.is_set() else None)
            if returned_join is not None or no_resend_operation_id:
                entry = None
            elif (
                entry is not None
                and retry_operation_id
                and entry.operation_id != retry_operation_id
            ):
                # Preserve a different live physical operation; this caller cannot join it.
                custody_lost = True
                entry = None
            elif cached_actor is not None:
                entry = ActiveReviewAttempt(
                    key=key,
                    operation_id=str(cached_actor.operation_id or new_call_id("review_replay")),
                    actor=cached_actor,
                )
                entry.event.set()
            elif entry is None and not exact_recovery and (
                    bool(getattr(request, "reconcile_only", False)) or retry_state):
                custody_lost = True
            elif entry is None and not custody_lost:
                if exact_recovery:
                    # Rejoin the same paid operation for what remains of ITS window (#1547).
                    window = _rejoin_window(root, retry_token, frozen_row, window)
                    set_slot_window(slot_id, window, opened_at if window is None else monotonic_now(slot_id))
                else:  # a new send also ends with its author's task (#4917)
                    set_slot_window(slot_id, window := fresh_send_window(slot, window), opened_at)
                if window is None or window > 0:
                    entry = ActiveReviewAttempt(
                        key=key,
                        operation_id=retry_operation_id or reserved_operation_id or new_call_id(
                            f"review_{getattr(request, 'surface', 'review')}_{getattr(slot, 'slot_id', 'slot')}"),
                        retry_state={name: value for name, value in retry_state.items() if name != "operation_id"},
                        # A rejoin inherits an EARLIER process's send; only a new
                        # physical operation is sent from here, and only now.
                        started_at="" if exact_recovery else utc_now_iso(),
                        logical_deadline=slot_deadlines[slot_id],
                        waiting_for_capacity=wave.capacity is not None and not exact_recovery,
                        assignment=copy.deepcopy((request, slot)),
                        storage_root=root,
                        author_launch_fence=(review_pause._RECEPTIVE.get() or {}).get("author_launch_fence"),
                    )
                    entry.recovery_binding = review_operation_binding(request, slot, entry.operation_id)
                    entry.wave_key = _wave_key(request)
                    entry.pending_invocation_checkpoint = _pending_checkpoint(usage_ctx, request, slot_id, entry.operation_id)
                    _ACTIVE[key] = entry
                    owner = True
                    pending_attempts.pop(key, None)
        if returned_join is not None:
            immediate_actors[slot_id] = (cached_actor if cached_actor is not None
                and cached_actor.operation_state not in {"in_flight", "custody_lost"}
                else relay_answer(returned_join, slot, request_save=True))
            return
        if no_resend_operation_id or custody_lost:
            if (not custody_lost and cached_actor is not None and cached_actor.operation_state == "in_flight"
                    and review_lookup_only(cached_actor)
                    and cached_actor.operation_id == retry_operation_id == no_resend_operation_id
                    and retry_token and cached_actor.recovery_binding.get("pending_invocation_id") == retry_token):
                immediate_actors[slot_id] = cached_actor  # no-resend fences the POST, not an exact receipt
                return
            if usage_ctx is not None:
                setattr(usage_ctx, "_review_custody_lost", True)
            actor = error_actor(
                slot,
                "Provider outcome remains unknown; refusing a second physical review dispatch"
                if no_resend_operation_id else "Exact review custody is unavailable; refusing a second paid dispatch",
                no_resend_operation_id or retry_operation_id, "custody_lost",
            )
            if no_resend_operation_id:
                actor.failure_code = "provider_outcome_unknown"
                actor.late_result_pending = True
                if recovered is not None and recovered.operation_id == no_resend_operation_id:
                    actor.response_ref = recovered.response_ref
            immediate_actors[slot_id] = keep_append_facts(actor, frozen_row, recovered, cached_actor)
            return
        if entry is None:
            immediate_actors[slot_id] = error_actor(
                slot, "No review window remains (owner deadline or task execution window spent) "
                "before physical review dispatch", reserved_operation_id, "not_dispatched",
            )
            return
        slot_entries[slot_id] = entry
        wave.register(entry)
        if not owner and bool(getattr(request, "reconcile_only", False)) and entry.logical_deadline is not None:
            # A live rejoin uses the original clock/window, never another full
            # slot timeout. The operation scope has rebound that same clock.
            slot_deadlines[slot_id] = min(slot_deadlines[slot_id], entry.logical_deadline)
            window = (None if math.isinf(slot_deadlines[slot_id])
                      else max(0.0, slot_deadlines[slot_id] - monotonic_now(slot_id)))
            slot_windows[slot_id] = window
        if not owner and entry.returned.is_set() and cached_actor is None:
            immediate_actors[slot_id] = relay_answer(entry, slot, request_save=True)
            return
        if window is not None and window <= 0 and cached_actor is None:
            immediate_actors[slot_id] = _late_or_timeout_actor(
                slot, entry, window, error_actor,
            )
            return
        if owner:
            if not paid_stamped and not retry_state:
                from ouroboros.review_dispatch import stamp_review_paid_on_dispatch

                try:
                    stamp_review_paid_on_dispatch(usage_ctx)
                except Exception:
                    with _ACTIVE_LOCK:
                        if _ACTIVE.get(entry.key) is entry:
                            _ACTIVE.pop(entry.key, None)
                    slot_entries.pop(slot_id, None)
                    raise
                paid_stamped = True
            if entry.operation is not None:
                entry.operation.note_dispatch()
            def worker() -> None:
                first_window, first_opened_at = (None if exact_recovery else window), opened_at
                # Observing an existing paid run needs no new worker permit.
                permit = contextlib.nullcontext(True) if exact_recovery else wave.worker(entry)
                with permit as admitted:
                    if entry.waiting_for_capacity:
                        # The old fan-out semaphore waited before opening the slot window; closes_at stays as measured.
                        first_window = fresh_send_window(slot, _logical_timeout(slot, calendar))
                        first_opened_at = monotonic_now(slot_id)
                        entry.logical_deadline = set_slot_window(slot_id, first_window, first_opened_at)
                        entry.waiting_for_capacity = False
                    retry = _execute_review_attempt(
                        admitted=admitted, request=request, slot=slot, entry=entry, usage_ctx=usage_ctx,
                        task_id=task_id, review_usage_scope=review_usage_scope, run_slot=run_slot,
                        error_actor=error_actor, settle_actor=settle_actor, result_queue=result_queue,
                        logical_deadline=slot_deadlines[slot_id], first_window=first_window, opened_at=first_opened_at,
                        closes_at=None if exact_recovery else closes_at)
                if retry is not None:
                    retry_unsaved_answer(entry, retry)  # only the ended worker writes a held answer

            owned.append(entry)
            try:
                start_observed(worker, context=copy_wait_context(), name=f"ouroboros-review-{request.surface}-{slot_id}",
                               report_uncaught=True, unstarted=lambda: worker_unstarted(entry, slot, retry_state if exact_recovery else {},
                                                                 pending_attempts, usage_ctx, result_queue))
            except ReviewThreadUnstarted:
                pass  # the rejected job's callback handed the observer its no-reader row
        elif cached_actor is not None:
            result_queue.put(cached_actor)
        else:
            def relay() -> None:
                entry.returned.wait()
                result_queue.put(relay_answer(entry, slot))

            threading.Thread(target=relay, name=f"ouroboros-review-relay-{slot_id}", daemon=True).start()

    try:
        for slot in slots:
            start(slot)

        actors, detached = wave.collect(request, slot_entries, slot_deadlines, immediate_actors, result_queue,
                                        clock=monotonic_now, operation=operation, detaches=author_detaches)
        drain_deadline = getattr(request, "drain_deadline", None)
        returned = {str(getattr(actor, "slot_id", "") or ""): actor for actor in actors}
        released_ids = wave.release_roster(request, slots, slot_entries, returned, slot_deadlines,
                                           monotonic_now) if drain_deadline is not None else set()
        wait_operation = operation or wave.continuation_wait
        for slot in slots:
            slot_id = str(getattr(slot, "slot_id", "") or "")
            if slot_id in returned:
                continue
            entry = slot_entries.get(slot_id)
            # Report the host window selected at opening, capacity admission or rejoin.
            actors.append(review_pause.detached_actor(slot, entry, error_actor, usage_ctx=usage_ctx, request=request,
                                                      operation=wait_operation) if detached and entry is not None else
                          _late_or_timeout_actor(slot, entry, slot_windows[slot_id], error_actor, released_early=slot_id in released_ids))
    finally:  # returning or failing, this call's own ledger notes what its workers may still pay
        note_left_workers(getattr(usage_ctx, "_review_continuation_sends", None), owned)
    return actors
