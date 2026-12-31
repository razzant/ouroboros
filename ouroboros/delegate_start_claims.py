"""Saves a delegated start before it is sent, sets its time limit and has the owner confirm a named computer.

Atomic custody and zero-run decisions before delegated transport."""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from ouroboros import delegate_custody as custody

log = logging.getLogger(__name__)

PENDING_START_RETRY = ("Use delegate_start(retry_of=pending_invocation_id, prompt='') for this request. "
                       "After a Resume risk decision it can only look up the start. A plain call starts a new run.")


# Claudexor's own schema bound on maxSeconds (packages/schema/src/control.ts).
_CLAUDEXOR_MAX_SECONDS = 604_800

class MaxSecondsBound(NamedTuple):
    """One decided ``maxSeconds``: the seconds, HOW they were decided
    (``delegate_registration_policy.CAP_BASIS_*``), or the typed refusal. ``until``: the epoch second the earlier of
    the deadline as written and the finite lifetime as measured ends, before any rounding (``None``: neither)."""

    seconds: int
    basis: str
    refusal_code: str = ""
    refusal_detail: str = ""
    until: Optional[float] = None


def bounded_max_seconds(ctx: Any, requested: Optional[int], *, handoff_reserve: int = 0) -> MaxSecondsBound:
    """Narrow-only: the delegated run may never outlive the nanny's own deadline
    or its finite lifetime, and the decision is RECORDED beside the number.

    A caller must ask ``deadline_expired`` FIRST: an expired deadline cannot
    produce an honest bound at all. Less than one second of deadline or of
    lifetime is refused typed (``task_deadline_too_close`` /
    ``task_lifetime_exhausted``): ``int()`` would truncate it to 0, which the
    fallback branch read as "no bound" and answered with hours of delegated
    work. An explicit ask is ``requested`` unless the deadline, the lifetime or
    the engine's schema bound narrowed it (each named); an omitted ask derives
    from the tighter of deadline and lifetime, else no cap (``seconds`` 0).
    A fresh paid body may leave one wire quantum before the final admission;
    this narrows the body, never gives the host another second of authority.
    """
    from ouroboros.config import resolve_task_execution_timeout_sec
    from ouroboros.deadline_utils import deadline_remaining_sec, execution_window_bounds, has_deadline, parse_deadline_ts
    from ouroboros.delegate_registration_policy import (
        CAP_BASIS_DEADLINE_DERIVED, CAP_BASIS_LIFETIME_DERIVED, CAP_BASIS_REQUESTED,
        CAP_BASIS_REQUESTED_CLAMPED_DEADLINE, CAP_BASIS_REQUESTED_CLAMPED_LIFETIME,
        CAP_BASIS_REQUESTED_CLAMPED_SCHEMA, CAP_BASIS_UNBOUNDED,
    )

    try:
        asked = max(0, int(requested)) if requested is not None else 0
    except (TypeError, ValueError):
        asked = 0
    now = time.time()  # read before the lifetime's remainder so its remote wall end can only narrow
    deadline_left: Optional[float] = None
    if has_deadline(ctx):
        deadline_left = float(deadline_remaining_sec(ctx))
        if deadline_left < 1.0:
            return MaxSecondsBound(0, "", "task_deadline_too_close",
                                   "Less than one second of this task's deadline remains: no delegated run "
                                   "can be started under it. Finalize with what you have.")
    # Seconds of the task's FINITE execution bound still unspent (``None`` = unlimited):
    # the narrower of its API/CLI ``execution_timeout_sec`` and the global ceiling (#939).
    # Cumulative EXECUTION time decides, never a reset clock: the live model-wait
    # owner's window (offset plus elapsed minus the quota union minus the budget-paused
    # carrier) when this task's is bound, else the same arithmetic over the
    # original ``task_started_at`` and the paused carrier the resume handed over
    # (quota waits unknown here count as execution — the narrower direction).
    # No recorded start uses the operation-bounded ceiling; a failed clock read
    # is a typed unknown-lifetime refusal, never a fresh finite window.
    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    lifetime_left: Optional[float] = resolve_task_execution_timeout_sec(metadata)
    lifetime_end = None
    if lifetime_left is not None:
        try:
            from ouroboros.model_wait import current_model_wait, execution_elapsed_seconds

            waiter = current_model_wait()
            remaining = None
            if (waiter is not None
                    and str(getattr(waiter, "task_id", "") or "") == str(getattr(ctx, "task_id", "") or "")):
                remaining, lifetime_end = execution_window_bounds(waiter, now)
            started = getattr(ctx, "task_started_at", None)
            if remaining is not None:
                lifetime_left = float(remaining)
            elif started:
                paused = getattr(ctx, "_budget_paused_sec", None)
                if paused is None:
                    paused = (getattr(ctx, "budget_pause_resume", None) or {}).get("paused_duration_sec")
                executed = execution_elapsed_seconds(
                    {"_execution_consumed_sec": metadata.get("_execution_consumed_sec"),
                     "started_at": float(started), "budget_paused_sec": float(paused or 0.0),
                     "model_wait_quota_clock": {}}, now)
                lifetime_left = max(0.0, float(lifetime_left) - executed)
            else:
                lifetime_left = float(lifetime_left)
            if lifetime_end is None:
                lifetime_end = now + lifetime_left
        except Exception:
            return MaxSecondsBound(0, "", "task_lifetime_unknown",
                                   "This task's remaining finite lifetime could not be established; no delegated run started.")
    if lifetime_left is not None and lifetime_left < 1.0:
        return MaxSecondsBound(0, "", "task_lifetime_exhausted",
                               "This task's finite lifetime is spent (cumulative execution time, the "
                               "paused interval excluded): no delegated run can be started. Finalize.")
    ends = [lifetime_end] if lifetime_end is not None else []
    if deadline_left is not None and (written := parse_deadline_ts(metadata.get("deadline_at"))) is not None:
        ends.append(written.timestamp())  # the deadline as written, never a second wall read added to ``now``
    until = min(ends, default=None)  # the real end: no whole-second tie or wire reserve moves it
    if handoff_reserve:
        if deadline_left is not None:
            deadline_left = max(1.0, deadline_left - handoff_reserve)
        if lifetime_left is not None:
            lifetime_left = max(1.0, lifetime_left - handoff_reserve)
    if asked > 0:
        seconds, basis = asked, CAP_BASIS_REQUESTED
        if deadline_left is not None and int(deadline_left) < seconds:
            seconds, basis = int(deadline_left), CAP_BASIS_REQUESTED_CLAMPED_DEADLINE
        if lifetime_left is not None and int(lifetime_left) < seconds:
            seconds, basis = int(lifetime_left), CAP_BASIS_REQUESTED_CLAMPED_LIFETIME
        if seconds > _CLAUDEXOR_MAX_SECONDS:
            # Clamp HERE too, not only on the fallback below: `max_seconds` is a model-supplied
            # tool argument with no maximum in its schema (control.ts `.max(604_800)`).
            seconds, basis = _CLAUDEXOR_MAX_SECONDS, CAP_BASIS_REQUESTED_CLAMPED_SCHEMA
        return MaxSecondsBound(max(1, seconds), basis, until=until)
    candidates = []
    if deadline_left is not None:
        candidates.append((int(deadline_left), CAP_BASIS_DEADLINE_DERIVED))
    if lifetime_left is not None:
        candidates.append((int(lifetime_left), CAP_BASIS_LIFETIME_DERIVED))
    if candidates:
        seconds, basis = min(candidates, key=lambda item: item[0])
        return MaxSecondsBound(max(1, min(_CLAUDEXOR_MAX_SECONDS, seconds)), basis, until=until)
    # Neither a deadline nor a finite lifetime: no cap. `maxSeconds` is omitted, which the pinned
    # engine reads as its run clock off; Stop, money and custody (the start row plus reconciliation) remain.
    return MaxSecondsBound(0, CAP_BASIS_UNBOUNDED)


def freeze_start_cap(ctx, gateway, request, requested, initial):
    """The body's cap, its basis and the earliest absolute end either measurement saw (``MaxSecondsBound.until``)."""
    from ouroboros.claudexor_credit_dispatch import add_session_approval

    add_session_approval(gateway, request, ctx=ctx)
    current = _current_start_cap(ctx, requested, handoff_reserve=int("creditApproval" in request))
    cap = min((initial, current), key=lambda bound: bound.seconds or float("inf"))
    if cap.seconds:
        request["maxSeconds"] = cap.seconds
    return cap.seconds, cap.basis, min((bound.until for bound in (initial, current) if bound.until is not None), default=None)


def _current_start_cap(ctx, requested, *, frozen=None, handoff_reserve=0):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    bound = bounded_max_seconds(ctx, requested, handoff_reserve=handoff_reserve)
    if bound.refusal_code:
        raise ClaudexorUnavailable(bound.refusal_code, bound.refusal_detail)
    if frozen is not None and bound.seconds and (not frozen or frozen > bound.seconds):
        raise ClaudexorUnavailable("task_start_cap_changed", "The recorded run cap no longer fits this task's "
                                   "remaining time. Nothing was sent; a new start must take a fresh bound.")
    return bound


def admit_credited_start(ctx, request, requested, frozen):
    from ouroboros._usage_wait import retry_presend
    from ouroboros.claudexor_credit_dispatch import require_paid_dispatch
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.owner_pause import _caller_context, _start_phase, launch_admission
    from ouroboros.store import physical_acquisition

    def admit():
        # A money read reserves nothing. Repeat it after contention, outside the launch lock and
        # with its usual acquisition policy, before rechecking the controls and the frozen cap.
        with physical_acquisition():
            require_paid_dispatch(request, ctx=ctx)
        with launch_admission(ctx, dispatch=True, wait=False):
            _current_start_cap(ctx, requested, frozen=frozen)

    try:
        retry_presend(admit, check=False, controls=_caller_context(ctx))
    except PhysicalDispatchInterrupted as exc:
        raise _start_phase(exc, ctx)


def admit_fresh_credit_claim(ctx, key, request, requested, frozen, *, claimed):
    """Gate only a fresh create. The engine rechecks the original grant; lookup needs no new approval."""
    if not claimed:
        admit_credited_start(ctx, request, requested, frozen)
        return
    from functools import partial

    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.cancel_intents import immediate_stop
    from ouroboros.claudexor_credit_dispatch import require_paid_dispatch
    from ouroboros.delegate_engine_claims import before_create
    from ouroboros.delegate_recovery import owner_restart_in_progress
    from ouroboros.delegate_resume import StartHeld
    from ouroboros.owner_pause import _member_coordinates, current_tool_operation, require_tool_dispatch

    def before_arm():
        if not current_tool_operation(ctx, "delegate_start"):
            require_tool_dispatch(ctx)  # Direct callers have no registry invocation for operation_start to check.
        drive, _tree, task = _member_coordinates(ctx)
        if drive and owner_restart_in_progress(drive):
            raise StartHeld("owner_restart")
        if drive and task and immediate_stop(drive, task) is not None:
            raise StartHeld("cancelled")
        if dispatch_fenced(task):
            raise StartHeld("budget_pausing_no_send")
        _current_start_cap(ctx, requested, frozen=frozen)

    before_create(key, check_payment=partial(require_paid_dispatch, request, ctx=ctx), before_arm=before_arm)


def claim_refusal_fields(refusal: Dict[str, Any], replay_token: str, recorded: Any = None) -> Tuple[str, str, Dict[str, Any]]:
    """A refused replay reports the pending invocation and the preparation its request record kept as failed
    (``service_gap`` of RECORDED); it cannot disprove the first POST, so it keeps no word that nothing was sent
    (``definitely_unrun``, ``workspace_unprepared``). A fresh refusal records no start and carries no gap."""
    if not refusal:
        refusal = {"reason": "start_request_row_unwritable", "detail":
                   "The durable start-request row could not be written. Fix the drive/event log before retrying.",
                   "definitely_unrun": True}
    facts = dict(refusal)
    reason = str(facts.pop("reason", "") or "replacement_custody_unknown")
    detail = str(facts.pop("detail", "") or "Actor start claim unavailable.")
    if replay_token:
        from ouroboros.helper_receipt import service_gap_fact

        facts.pop("definitely_unrun", None)
        facts.pop("workspace_unprepared", None)
        facts.update(pending_invocation_id=replay_token, retry_hint=PENDING_START_RETRY, **service_gap_fact(recorded))
    return reason, detail, facts


def _authority_refusal(exc: Any) -> Dict[str, Any]:
    """Refused before any START row or POST; not a budget limit."""
    return {"reason": "billing_authority_unavailable", "billing_authority": exc.kind, "detail": (
        f"{exc}. No delegated session was started. "
        + ("This task's billing lineage is missing or not its own; neither waiting nor a budget change repairs it."
           if exc.kind == "refused" else
           "The authority could not be read; a later start rereads it once the cause is fixed."))}


def spent_work_refusal(drive: pathlib.Path, task_id: str) -> Dict[str, Any]:
    """The first question of a fresh start, before it prepares anything: what a reservation asks for every model call
    of the tree, since a subscription session reserves no money and nothing else asked it. ``BudgetExceeded`` leaves
    for a work whose own limit is spent, so the caller rests as on its next model call. The installation's total pays
    for no subscription and is not read. A ledger that cannot be read is the refusal returned here, never room. A
    replay, a lookup and an adoption start nothing new and do not ask."""
    from ouroboros import usage_accounting as ua, usage_store
    from ouroboros._usage_wait import retry_presend
    from ouroboros.usage_admission import authority_unavailable, raise_work_refusal
    from ouroboros.usage_ledger import BillingAuthorityUnavailable, UsageAccountingError

    def ask() -> None:
        _request, scope = ua._merge_scope(ua.AttemptRequest(model="", provider="", task_id=task_id, drive_root=drive))
        with usage_store.read(ua._drive_root(scope.drive_root)) as view:
            raise_work_refusal(view, scope, stash=False)

    try:
        retry_presend(ask, check=False)
    except ua.BudgetExceeded as spent:
        spent.effect_not_started = True  # the calls beside it in one response keep their results (``batch_member_text``)
        raise
    except BillingAuthorityUnavailable as exc:
        return _authority_refusal(exc)
    except UsageAccountingError as exc:
        return _authority_refusal(authority_unavailable("unreadable", task_id, f"read_failed:{type(exc).__name__}"))
    return {}


def claimed_start_request(
    drive: pathlib.Path, *, actor_ctx: Any = None, initial_bootstrap: bool = False,
    after_initial_refusal: str = "",
    serving_store_id: Any = "", gateway: Any = None, registration_resolution=None, first_start: bool = False,
    **request_row: Any,
) -> Tuple[bool, Dict[str, Any]]:
    """Record an independent invocation without limiting other runs or captures.

    A replay of an already recorded invocation (``retry_of``) goes only to the engine store
    it was submitted to (``delegate_pending.replay_store_unproven``). The row records the
    handshake's store as ``handshake_store_id``, an observation and never admission proof;
    a fresh start's ``daemon_store_id`` stays empty until its POST receipt names a store.

    A start that continues IN a predecessor's snapshot (``capture_id``) claims
    under that snapshot's one disposition lock, so no apply/reject of the
    predecessor can interleave with its hand-over (``delegate_continuation``).
    A start bound to a managed work engine whose request names a path that
    engine does not see is refused before its row (``execution_domain``).
    The actor lock fences the initial assignment and its explicit successor after a recorded
    claim refusal; a stale competing claim never writes START_REQUESTED.
    With the start's ``gateway`` the row is claimed while the registration it
    adopted is held (``delegate_registration_policy.registration_held``), inside
    that disposition lock and outside the actor's decision lock; ``first_start`` names the caller's own new start,
    never a replay to deny (``_replay_denied``).
    """
    from ouroboros.delegate_registration_policy import registration_held
    from ouroboros.execution_domain import is_work_ref, request_paths_refusal
    from ouroboros.usage_ledger import BillingAuthorityUnavailable

    if is_work_ref(request_row.get("engine_ref")) and (
            unseen := request_paths_refusal(request_row.get("request") or {})):
        from ouroboros.delegate_invocation import invocation_record

        fresh = invocation_record(drive, str(request_row.get("invocation_id") or "")) is None
        return False, {"reason": "work_path_unmapped", "detail": unseen, **({"definitely_unrun": True} if fresh else {})}
    # This is only the identity observed during the current handshake. It
    # distinguishes a legacy identity-less engine from a named engine that
    # changed identity between attempts; it is never admitting-store proof.
    request_row = dict(request_row)
    request_row.setdefault("handshake_store_id", str(serving_store_id or ""))
    request_row.setdefault("daemon_store_id", "")
    request_row.setdefault("store_identity_unproven", True)
    # A retry keeps the task's id, so the row also names the attempt this start is made by (None: a turn's first).
    if (attempt := getattr(actor_ctx, "task_attempt", None)) is not None:
        request_row["task_attempt"] = int(attempt or 1)
    if not first_start and (denied := _replay_denied(drive, gateway, request_row, serving_store_id)):
        return False, denied
    try:
        with ExitStack() as locks:
            if request_row.get("capture_id") and request_row.get("continuation_of"):
                from ouroboros.delegate_continuation import snapshot_handover
                if refusal := locks.enter_context(snapshot_handover(drive, request_row)):
                    return False, refusal
            if refusal := locks.enter_context(registration_held(drive, gateway, request_row, registration_resolution)):
                return False, refusal
            return _claimed(drive, actor_ctx, initial_bootstrap, request_row, serving_store_id, after_initial_refusal)
    except BillingAuthorityUnavailable as exc:
        return False, _authority_refusal(exc)


def _replay_denied(drive: pathlib.Path, gateway: Any, row: Dict[str, Any], serving_store_id: Any) -> Dict[str, Any]:
    """Before a local delegate replay of a full start re-sends, outside every lock, its scope's written denial is read
    as its first send read it. Bound runs, claim-mode observation and a store refusal do not read trust."""
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.delegate_plan import read_start_scope_trust
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if gateway is None or getattr(gateway, "stages_workspace", False) or (row.get("request") or {}).get("access") != "full":
        return {}
    try:
        prior = custody.invocation_record(drive, str(row.get("invocation_id") or ""))
    except (OSError, TimeoutError, ValueError):
        prior = None  # its claim below reads it again under the actor's lock
    if prior is not None and (prior.get("state") != "pending" or opted_in(prior)
                              or custody.replay_store_unproven(prior, serving_store_id)):
        return {}
    try:
        read_start_scope_trust(gateway, drive, row["request"],
                               str(row.get("execution_root") or "") if row.get("snapshot_id") else "")
    except ClaudexorUnavailable as exc:
        return {"reason": exc.code, "detail": (
            f"Nothing was re-sent: {str(exc).rstrip('.')}. The recorded start stays pending and its outcome unknown; "
            "this refusal is no evidence that its first POST started no run.")}
    return {}


def _claimed(drive: pathlib.Path, actor_ctx: Any, initial_bootstrap: bool,
             request_row: Dict[str, Any], serving_store_id: Any = "", after_initial_refusal: str = "") -> Tuple[bool, Dict[str, Any]]:
    task_id = str(request_row.get("task_id") or "").strip()
    try:
        with custody.actor_decision_lock(drive, task_id):
            if custody.custody_log_unreadable(drive):
                return False, {
                    "reason": "replacement_custody_unknown",
                    "custody_log_unreadable": True,
                    "detail": "The host cannot read the actor's custody authority.",
                }
            bootstrap = (
                getattr(actor_ctx, "_configured_actor_bootstrap", None)
                if actor_ctx is not None else None
            )
            if isinstance(bootstrap, dict):
                from ouroboros.subagent_bootstrap import _durable_zero_run_receipt

                gaps: set[str] = set()
                zero_run = _durable_zero_run_receipt(actor_ctx, gap_reasons=gaps)
                if zero_run:
                    return False, {
                        "reason": "zero_run_already_recorded",
                        "detail": (
                            "The actor recorded a terminal delegation_zero_run decision "
                            "before this physical start could be claimed."
                        ),
                        "zero_run_decision": str(
                            zero_run.get("zero_run_decision") or "unknown"
                        ),
                    }
                if gaps:
                    return False, {
                        "reason": "zero_run_evidence_unavailable",
                        "detail": (
                            "The host cannot prove whether the actor already recorded "
                            "a terminal delegation_zero_run decision."
                        ),
                        "zero_run_evidence_status": "unknown",
                        "zero_run_evidence_gaps": sorted(gaps),
                    }
            prior = custody.invocation_record(drive, str(request_row.get("invocation_id") or ""))
            # The new claim's empty daemon_store_id describes this POST's
            # unproven admission, not the store that admitted a prior retry.
            # Compare the prior durable facts with the current handshake only.
            if prior and (unproven := custody.replay_store_unproven(prior, serving_store_id)):
                return False, {"reason": "invocation_store_unproven", "detail": (
                    f"Nothing was re-sent: {unproven}. The recorded start stays pending and its outcome "
                    "unknown; this refusal is no evidence that its first POST started no run.")}
            if initial_bootstrap or after_initial_refusal:
                from ouroboros.delegate_bootstrap_identity import record_initial_start

                return record_initial_start(drive, task_id, request_row, after_refusal=after_initial_refusal,
                                            assignment=bootstrap if isinstance(bootstrap, dict) else None)
            return custody.record_start_requested(drive, **request_row), {}
    except (OSError, TimeoutError, ValueError) as exc:
        return False, {
            "reason": "replacement_custody_unknown",
            "detail": f"actor decision claim unavailable: {type(exc).__name__}: {exc}. This call sent no POST.",
        }


class ComputerRefusal(ValueError):
    """One action's answer, not a route or a replacement instruction."""
    def __init__(self, code: str, words: str, **facts: Any):
        super().__init__(words)
        self.code, self.facts = code, facts

    def delegate_result(self):
        from ouroboros.delegate_shared import _fail

        return _fail("delegate_start", self.code, str(self), **self.facts)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"),
                                     allow_nan=False).encode("ascii")).hexdigest()


def _recipient_digest(ref: Any) -> str:
    from ouroboros.execution_domain import engine_key
    from ouroboros.remote_deadline import proven_ref

    if ref is None or ref == {}:
        return _digest("owned")
    return _digest(engine_key(ref)) if isinstance(ref, dict) and proven_ref(ref) else ""


def _choice_recipient(engine: str) -> tuple[str, str]:
    from ouroboros.execution_domain import REMOTE_ENGINE, current
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_engines import engine_connection

    if current() is not None:
        raise ComputerRefusal("computer_not_permitted", "This deployment owns where work runs.", definitely_unrun=True)
    if not engine:
        return _recipient_digest(None), "This computer (built-in Claudexor)"
    try:
        row = engine_connection(engine)  # current saved trust, not a network call
    except ClaudexorUnavailable as exc:
        raise ComputerRefusal(exc.code, str(exc), definitely_unrun=True) from exc
    proof = _recipient_digest({"kind": REMOTE_ENGINE, "connection": engine, "ssh_host": row["ssh_host"],
                               "engine_home": row["engine_home"], "store": row["trusted_store"],
                               "principal": row["trusted_principal"]})
    if not proof:
        raise ComputerRefusal("computer_identity_unavailable", "The computer has no complete trust record.",
                              definitely_unrun=True)
    return proof, f'{row["label"] or engine} ({engine}; SSH {row["ssh_host"]})'


def computer_candidate(ctx: Any, snapshot: Any, args: Mapping[str, Any]) -> tuple[Any, str]:
    """Resolve the route before its consumers freeze it. A candidate carries no admission authority."""
    from ouroboros.remote_placement import _engine, _placeable, normalize_computer, place_delegated, place_helper

    requested, error = normalize_computer(args.get("computer"), key="computer")
    if error:
        raise ComputerRefusal("computer_invalid", error, definitely_unrun=True)
    if args.get("computer_confirmation") is not None and not requested:
        raise ComputerRefusal("computer_selection_changed", "Repeat with the computer named on the card.")
    if not requested:
        return place_delegated(ctx, snapshot), ""
    route = snapshot.get("route") if isinstance(snapshot, Mapping) else None
    if not isinstance(route, Mapping) or not _placeable(route):
        raise ComputerRefusal("computer_not_applicable", "This route has no selectable Claudexor computer.",
                              definitely_unrun=True)
    engine = _engine(requested)
    proof, display = _choice_recipient(engine)
    placed = place_helper(snapshot, engine=engine, basis="request")
    return {**placed, "placement": {**(placed.get("placement") or {}), "by": "request", "engine": engine,
                                    "recipient_digest": proof}}, display


@dataclass(frozen=True)
class ComputerChoice:
    root: Any
    task_id: str
    chat: int
    quiz_id: str
    door: str
    fingerprint: str
    recipient: str

    def _read(self, block: Any) -> None:
        from ouroboros.owner_quiz import STATE_ANSWERED, STATE_OPEN

        if not isinstance(block, dict):
            raise ComputerRefusal("computer_confirmation_missing", "The named confirmation is absent; inspect it first.")
        if block.get("computer_offer") != self.fingerprint:
            raise ComputerRefusal("computer_selection_changed", "The confirmation does not name this job and recipient.")
        if block.get("state") == STATE_OPEN:
            raise ComputerRefusal("computer_confirmation_pending", "Wait for Run once on this card.", definitely_unrun=True)
        if (block.get("state") != STATE_ANSWERED or block.get("publication_chat_id") != self.chat
                or not block.get("published_at") or block.get("answer_source") != "web"
                or not block.get("request_id") or type(block.get("answered_index")) is not int
                or block["answered_index"] != 0 or any(block.get(key) for key in (
                    "comment", "attachments", "answered_after_terminal", "delivery_after_terminal"))):
            raise ComputerRefusal("computer_not_confirmed", "No Run once press approved this job.", definitely_unrun=True)

    def _used(self, admission: str) -> ComputerRefusal:
        """Only the ordinary child or invocation record can turn a claim into an observed outcome."""
        from ouroboros.delegate_invocation import invocation_record
        from ouroboros.helper_receipt import service_gap_fact
        from ouroboros.task_store import read_document

        try:
            if self.door == "schedule_subagent":
                row = read_document(self.root, admission) or {}
                placement = (row.get("configured_subagent") or {}).get("placement") or {}
                if row.get("parent_task_id") == self.task_id and placement.get("recipient_digest") == self.recipient:
                    if status := row.get("status"):
                        return ComputerRefusal("computer_already_claimed",
                            f"The recorded child is {admission} ({status}); read it with get_task_result. No new request was sent.",
                            task_id=admission, observed_status=status)
            else:
                row = invocation_record(self.root, admission) or {}
                if row.get("task_id") == self.task_id and _recipient_digest(row.get("engine_ref")) == self.recipient:
                    if row.get("state") == "started" and row.get("run_id"):
                        return ComputerRefusal("computer_already_claimed", "Read the recorded run with delegate_wait.",
                                               run_id=row["run_id"], **service_gap_fact(row))
                    if row.get("state") == "pending" and isinstance(row.get("request"), dict):
                        return ComputerRefusal("computer_already_claimed", "Use retry_of for this recorded start only.",
                                               pending_invocation_id=admission, **service_gap_fact(row))
                    if row.get("state") == "failed_definite":
                        return ComputerRefusal("computer_already_claimed", "The recorded start was refused.",
                                               observed_status="failed_definite")
        except (OSError, RuntimeError, ValueError):
            log.debug("One-job computer admission could not be read", exc_info=True)
        return ComputerRefusal("computer_admission_unconfirmed",
                               "The confirmation was used, but the admission is unconfirmed. Do not send a replacement.")

    def consume(self, admission: str) -> None:
        """Claim exactly one ordinary ID at its door, under the existing owner-quiz lock."""
        from ouroboros.owner_quiz import _KEEP, _mutate_projection
        from ouroboros.store import StoreError

        used = ""

        def claim(quizzes):
            nonlocal used
            block = quizzes.get(self.quiz_id)
            self._read(block)
            if used := str(block.get("computer_admission_id") or ""):
                return _KEEP
            block["computer_admission_id"] = admission
            return True

        try:
            _mutate_projection(self.root, self.task_id, claim)
        except StoreError as exc:
            raise ComputerRefusal("computer_confirmation_unreadable", "Could not confirm the claim. Do not resend.") from exc
        if used:
            raise self._used(used)


def _choice_context(ctx: Any) -> tuple[str, int]:
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.presence_owner_contact import contact_origin

    meta = getattr(ctx, "task_metadata", None) or {}
    contract = getattr(ctx, "task_contract", None) or meta.get("task_contract") or {}
    task = str(getattr(ctx, "task_id", "") or "")
    try:
        chat = int(getattr(ctx, "current_chat_id", None) or 0)
        allowed = (task and chat > 0 and not is_a2a_chat_id(chat) and not meta.get("presence")
                   and "capability_ceiling" not in contract and "capability_ceiling" not in meta
                   and not any(row.get("parent_task_id") or row.get("delegation_role") not in (None, "", "root")
                               for row in (meta, contract, contract.get("lineage") or {}))
                   and contact_origin(ctx, allow_unattributed=True) is None)
    except (OSError, TypeError, ValueError):
        allowed = False
    if not allowed:
        raise ComputerRefusal("computer_confirmation_unavailable",
                              "Only the owner’s Main or Project can confirm this one-job move.")
    return task, chat


def confirm_computer(ctx: Any, snapshot: Mapping[str, Any], label: str, *, door: str,
                     args: Mapping[str, Any], geometry: Any, supervisor: Optional[Mapping] = None) -> Optional[ComputerChoice]:
    """Open/read one ordinary host quiz. Actual admission is a separate, later claim."""
    from ouroboros.owner_quiz import ComputerOffer
    from ouroboros.presence_owner_contact import contact_identity
    from ouroboros.store import StoreError
    from ouroboros.task_store import read_document
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.tools.core_artifacts import _escalate

    if not label:
        return None
    task, chat = _choice_context(ctx)
    raw = {key: value for key, value in args.items() if key not in {"computer_confirmation", "_resolved_binding"}}
    # A change to the payer or the tier since this card was issued needs a new answer.
    selected = {key: value for key, value in snapshot.items() if key not in ("selected_at", "work_effort")}
    if supervisor:
        from ouroboros.supervisor_route import processing_source

        selected["supervisor_processing"] = {**processing_source(supervisor), "tier": supervisor.get("processing_preference")}
    fingerprint = _digest([door, task, chat, getattr(ctx, "project_id", "") or "", geometry, raw, selected])
    key = f"one-computer:{fingerprint}"
    quiz, _ = contact_identity(task, "quiz", {}, key)
    choice = ComputerChoice(canonical_data_root(ctx), task, chat, quiz, door, fingerprint,
                            snapshot["placement"]["recipient_digest"])
    given = args.get("computer_confirmation")
    if given is not None and given != quiz:
        raise ComputerRefusal("computer_selection_changed", "The card is not for this exact call and recipient.")
    try:
        block = ((read_document(choice.root, task) or {}).get("owner_quiz") or {}).get(quiz)
    except StoreError as exc:
        raise ComputerRefusal("computer_confirmation_unreadable", "Could not read the confirmation. Do not resend.") from exc
    if given is not None or block is not None:
        choice._read(block)
        if used := block.get("computer_admission_id"):
            raise choice._used(used)
        if given is None:
            raise ComputerRefusal("computer_confirmation_required", f"Repeat with computer_confirmation={quiz}.",
                                  quiz_id=quiz, definitely_unrun=True)
        return choice

    route = snapshot["route"]
    job = str(raw.get("objective") or raw.get("prompt") or "").strip()
    excerpt = job[:420] + ("…" if len(job) > 420 else "")
    # Indented text keeps the job's own formatting from mimicking this card's controls.
    description = "\n".join("    " + line for line in (
        f'{snapshot["selected_subagent_id"]} · {route["target_id"]} → {label}\n'
        f'Folder: {geometry[0] or "the job’s own folder"}\n'
        f'{"Job excerpt" if len(job) > 420 else "Job"}: {excerpt}').splitlines())
    prior = getattr(ctx, "_owner_wait_requested", "")
    result = _escalate(ctx, question="**Run this job once on the named computer?**\n\n" + description
                       + "\n\nThe job carries its instructions, applicable memory and selected files. Agents and Settings stay as they are.",
                       options=[{"label": "Run once on this computer"}, {"label": "Do not start"}],
                       wait_for_answer=True, request_id=key, _computer_offer=ComputerOffer(fingerprint))
    if prior != quiz and getattr(ctx, "_owner_wait_requested", "") == quiz:
        raise ComputerRefusal("computer_confirmation_required", result + f" After Run once, repeat with computer_confirmation={quiz}.",
                              quiz_id=quiz, definitely_unrun=True)
    raise ComputerRefusal("computer_confirmation_unavailable", result, definitely_unrun=True)


def check_computer_gateway(gateway: Any, placement: Any) -> None:
    if not isinstance(placement, Mapping) or "recipient_digest" not in placement:
        return
    expected = placement["recipient_digest"]
    if not expected or _recipient_digest(getattr(gateway, "engine_ref", None)) != expected:
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        raise ClaudexorUnavailable("computer_recipient_changed", "The confirmed computer is not the engine reached now. Nothing was sent.")


def _native_computer_actor(role: str, waiter: Any) -> dict:
    from ouroboros.remote_recipients import send_purpose

    if send_purpose(role) == "safety":
        return {}  # a check keeps its own reader and does not inherit an executor choice
    task = getattr(waiter, "task", None)
    if not isinstance(task, Mapping):
        return {}
    metadata = task.get("task_metadata", task.get("metadata", {})) or {}
    actor = task.get("configured_subagent", metadata.get("configured_subagent")) or {}
    selected = actor.get("selected_subagent_id")
    return actor if (selected and (role == f"subagent:{selected}" or role.startswith("fallback:"))
                     and (actor.get("route") or {}).get("kind") == "api_model"
                     and "recipient_digest" in (actor.get("placement") or {})) else {}


def check_computer_model(model: str, use_local: bool, role: str) -> None:
    from ouroboros.model_wait import current_model_wait

    actor = _native_computer_actor(role, current_model_wait())
    if actor and (use_local or model != actor["route"]["target_id"]):
        from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

        raise ClaudexorModelNotDispatched({"code": "computer_route_changed", "message":
            "This job was confirmed on a different route. Nothing was sent by a fallback."}, model_role=role)


def check_computer_model_gateway(gateway: Any, role: str, waiter: Any) -> None:
    check_computer_gateway(gateway, _native_computer_actor(role, waiter).get("placement"))


def place_start(ctx: Any, snapshot: Any, options: Dict[str, Any], *, request: Optional[Mapping[str, Any]] = None,
                prior: Any = None, settings: Optional[dict] = None) -> Tuple[Any, Any]:
    """Place an explicit delegate_start; the admitted choice crosses only the private call stack."""
    from ouroboros.delegate_shared import SubagentSelectionError, _fail
    from ouroboros.remote_placement import place_continuation, place_delegated
    from ouroboros.supervisor_route import with_work_tier

    args = dict(request if request is not None else options)
    options.pop("computer", None)
    options.pop("computer_confirmation", None)
    try:
        if options.get("continue_from"):
            if any(args.get(key) is not None for key in ("computer", "computer_confirmation")):
                raise ComputerRefusal("computer_continuation_conflict", "Continue keeps the predecessor’s computer.",
                                      definitely_unrun=True)
            placed = (place_continuation(snapshot, prior) if prior is not None
                      else place_delegated(ctx, snapshot, options["continue_from"]))
            label = ""
        else:
            placed, label = computer_candidate(ctx, snapshot, args)
        placed = with_work_tier(ctx, placed, settings, prior)
        if label:
            if placed["route"]["kind"] != "agent_session":
                return None, _fail("delegate_start", "api_actor_requires_schedule_subagent",
                                   "Use schedule_subagent for this API-model row.", definitely_unrun=True)
            from ouroboros.tools.tool_resolution import active_repo_dir_for

            if args.get("root") not in (None, "", "active_workspace"):
                raise ComputerRefusal("computer_not_applicable", "A one-job computer choice needs an ordinary work folder.",
                                      definitely_unrun=True)
            if not str(args.get("prompt") or "").strip():
                return None, _fail("delegate_start", "empty_prompt", "A fresh delegated start needs a prompt.",
                                   definitely_unrun=True)
            path = active_repo_dir_for(ctx).resolve()
            bound = getattr(args.get("_resolved_binding"), "target_path", None)
            options["_computer_choice"] = confirm_computer(ctx, placed, label, door="delegate_start", args=args,
                                                             geometry=(str(path), str(bound or "")))
        return placed, None
    except ComputerRefusal as exc:
        return None, exc.delegate_result()
    except SubagentSelectionError:
        raise
    except ValueError as exc:
        return None, _fail("delegate_start", "computer_invalid", str(exc), definitely_unrun=True)


def computer_start_facts(snapshot: Mapping[str, Any], selection: Mapping[str, Any]) -> dict:
    """A scheduled selection retains its recipient without borrowing the parent's one-time claim."""
    placement = snapshot.get("placement") or {}
    return {"placement": placement, "computer_choice": selection.get("computer_choice")} if "recipient_digest" in placement else {}


def use_delegate_computer(actor: Mapping[str, Any], invocation_id: str, snapshot_id: str):
    choice = actor.get("computer_choice")
    if choice is not None:
        try:
            choice.consume(invocation_id)
        except ComputerRefusal as exc:
            if snapshot_id:  # fresh attempt; no registration, document upload or START has happened
                from ouroboros.subagent_worktrees import remove_execution_snapshot

                try:
                    remove_execution_snapshot(snapshot_id)
                except (OSError, RuntimeError, ValueError):
                    log.warning("Could not retire unused one-job execution snapshot %s", snapshot_id, exc_info=True)
            return exc.delegate_result()
    return None
