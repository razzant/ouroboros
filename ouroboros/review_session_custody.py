"""Recovery and pre-dispatch custody helpers for delegated review sessions."""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Dict, Optional, Tuple

log = logging.getLogger(__name__)
_SESSION_ANSWER = "review_session_answer"
REVIEW_START_LOOKUP_ONLY = "review_start_lookup_only"  # a new POST is fenced, not the original handoff


def owned_started_review_custody(
    custody: Any,
    custody_drive: Any,
    record: Dict[str, Any],
    claimant_task_id: str,
) -> tuple[str, Any]:
    """Return existing run custody only after exact owner corroboration."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    run_id = str(record.get("run_id") or "")
    ownership, found = custody.lookup(custody_drive, claimant_task_id, run_id)
    invocation_owner = str(record.get("task_id") or "")
    custody_owner = str(getattr(found, "task_id", "") or "")
    if (
        ownership != custody.OWNED
        or found is None
        or invocation_owner != claimant_task_id
        or custody_owner != claimant_task_id
    ):
        raise ReviewRouteUnavailable(
            "delegated review started-run recovery could not corroborate "
            f"ownership for run {run_id} (lookup={ownership}, "
            f"claimant={claimant_task_id!r}, invocation_owner={invocation_owner!r}, "
            f"custody_owner={custody_owner!r})",
            code="review_recovery_ownership_unverified",
        )
    return run_id, found


def bind_review_session_run(custody, drive, existing, handle, *, route, shape, coordinates, seconds, **facts):
    """An addressed rejoin owns its existing receipt. Otherwise bind the newly returned handle before observation."""
    if existing is not None:
        return existing, True
    entry = custody.RunCustody(
        route_id=route.route_id, model=str(route.model or ""), profile_id=str(getattr(route, "profile_id", "") or ""),
        daemon_store_id=custody.admitted_store_id(handle), ledger_root=str(drive), **facts)
    # A missing STARTED row leaves the run process-local and unresumable; a reader may have bound it first.
    return custody.bind_started(drive, entry, shape={
        "effort": route.effort, "access": shape.access, "mode": shape.mode, "isolation": shape.isolation,
        "delegated": shape.delegated, "max_seconds": seconds, **coordinates,
    })[:2]


def recover_review_start(custody, drive, token, task_id, surface):
    """Read an exact pending or started invocation, including one whose request body is missing."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    record = custody.invocation_record(drive, token) if token else None
    if record is not None:
        if record["state"] == "legacy_gap":
            raise ReviewRouteUnavailable(f"legacy_gap: {record['reason']}; delegated invocation needs repair",
                                         code="review_custody_legacy_gap")
        if record["state"] == "started" and record["run_id"]:
            return (record, *owned_started_review_custody(custody, drive, record, task_id))
        if record["state"] == "pending":
            return record, "", None
    if token and surface != "skill_review":
        raise ReviewRouteUnavailable("delegated retry token has no durable invocation; refusing a second paid run",
                                     code="review_custody_lost")
    return None, "", None


def recorded_review_shape(run_request: Any) -> Optional[Any]:
    """The run shape a stored review request recorded, or None when no review runs it.

    Ask/readonly is every request recorded before configured reviewer rights and
    every read-only seat. A seat with configured ``workspace_write``/``full``
    access recorded Agent mode with its private checking copy as the delegated
    live ``workspaceRoot``. Recovery replays exactly this shape — never today's
    configuration — so an old read-only invocation is never relabelled.
    """
    from ouroboros.subagents import DelegatedRunShape

    mode, access = run_request.get("mode"), run_request.get("access")
    execution = run_request.get("execution")
    if mode == "ask" and access == "readonly" and "execution" not in run_request:
        return DelegatedRunShape(access="readonly", mode="ask")
    if mode == "agent" and access in {"workspace_write", "full"} and (run_request.get("_use_thread") is True and (
            "execution" not in run_request) or isinstance(execution, dict) and execution.get("isolation") == "live"
            and execution.get("delegated") is True and str(execution.get("workspaceRoot") or "")):
        return DelegatedRunShape(access=access, mode="agent", isolation="live", delegated=True,
                                 investigation=True)
    return None


def review_recovery_facts(
    record: Dict[str, Any],
    run_request: Any,
    started_custody: Any,
    *,
    prompt: str,
    root: str,
    claimant_task_id: str,
    claimant_surface: str,
    claimant_slot_id: str,
    claimant_operation_id: str,
) -> tuple[Any, str, str, str, bool]:
    """Validate one stored request and restore immutable delivery facts."""
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.subagents import DelegationRoute

    if not isinstance(run_request, dict) or not run_request:
        raise ReviewRouteUnavailable(
            "delegated review recovery has no canonical stored request; "
            "the existing invocation is not re-derived",
            code="review_recovery_request_missing",
        )
    invocation_owner = str(record.get("task_id") or "")
    if invocation_owner != claimant_task_id:
        raise ReviewRouteUnavailable(
            "delegated review pending-invocation recovery could not corroborate "
            f"ownership (claimant={claimant_task_id!r}, "
            f"invocation_owner={invocation_owner!r})",
            code="review_recovery_ownership_unverified",
        )
    stored_binding = (
        str(record.get("surface") or ""), str(record.get("slot_id") or ""),
        str(record.get("operation_id") or ""),
    )
    claimant_binding = (
        str(claimant_surface or ""), str(claimant_slot_id or ""),
        str(claimant_operation_id or ""),
    )
    if stored_binding != claimant_binding:
        raise ReviewRouteUnavailable(
            "delegated review retry token belongs to a different surface, slot, "
            "or physical operation; the recorded invocation is not replayed",
            code="review_recovery_request_mismatch",
        )
    scope = run_request.get("scope")
    route_id = str(run_request.get("primaryHarness") or "")
    if (
        not isinstance(scope, dict)
        or str(scope.get("kind") or "") != "project"
        or not str(scope.get("root") or "")
        or not route_id
        or run_request.get("harnesses") != [route_id]
        or str(record.get("route") or "") != route_id
        or str(run_request.get("authPreference") or "") != "subscription"
        or recorded_review_shape(run_request) is None
    ):
        raise ReviewRouteUnavailable(
            "delegated review recovery has an invalid canonical stored request; "
            "the durable retry token remains untouched and nothing was re-posted",
            code="review_recovery_request_invalid",
        )
    stored_root = str(scope.get("root") or "")
    if str(run_request.get("prompt") or "") != prompt or stored_root != root:
        raise ReviewRouteUnavailable(
            "delegated review retry replays a recorded invocation whose "
            f"{'prompt' if stored_root == root else 'session root'} differs from "
            "this call's; the durable retry token remains untouched and the "
            "recorded invocation is not replayed against a different review",
            code="review_recovery_request_mismatch",
        )
    if started_custody is not None:
        route_id = str(started_custody.route_id or "")
        model = str(started_custody.model or "")
        project_id = str(started_custody.project_id or "")
        project_owned = bool(started_custody.project_owned)
        key = str(started_custody.idempotency_key or "")
    else:
        model = str(run_request.get("model") or "")
        project_id = str(record.get("project_id") or "")
        project_owned = bool(record.get("project_owned"))
        key = str(record.get("idempotency_key") or "")
    route = DelegationRoute(
        route_id=route_id,
        model=model,
        effort=str(run_request.get("effort") or ""),
        profile_id=str(run_request.get("credentialProfileId") or ""),
    )
    existing_project = "" if project_owned else project_id
    return route, project_id, existing_project, key, "outputSchema" in run_request


def fresh_credit_checkpoint_root(task_id: str, expected: dict) -> str:
    """Prove this worker's fresh START, without changing anything or authorizing its transport."""
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.usage_accounting import current_usage_scope

    scope = current_usage_scope()
    if not (scope and scope.drive_root and (scope.task_id, scope.review_slot_id) == (task_id, expected["slot_id"])):
        return ""
    start = invocation_record(scope.drive_root, expected["invocation_id"]) or {}
    binding = {key: expected[key] for key in ("operation_id", "surface", "slot_id")}
    return scope.root_task_id if fresh_credit_start_matches(start, {
        **binding, "task_id": task_id, "root_task_id": scope.root_task_id,
    }) and start.get("state") == "pending" else ""


def fresh_credit_start_matches(start: dict, binding: dict) -> bool:
    """Match a first, credit-approved reviewer START, not an entered or selected continuation."""
    from ouroboros.review_continuation import PREFIX

    body = start.get("request")
    return (all(binding.values()) and all(start.get(key) == value for key, value in binding.items())
            and not binding["operation_id"].startswith(PREFIX)
            and not any(start.get(key) for key in ("run_id", "handoff", "resume_decisions", "continuation_of"))
            and isinstance(body, dict) and bool(body.get("creditApproval")) and "continueFrom" not in body)


def checkpoint_pending_invocation(
    *,
    checkpoint: Any,
    invocation_id: str,
    state: Dict[str, Any],
    on_failure: Callable[[], None],
) -> None:
    """Bind a pending invocation to its durable slot before provider POST.

    The binding waits out a busy review-state lock itself. A refusal names its cause: a reserved
    slot that cannot take this token keeps its own reason (``review_custody_slot_refused``); a
    review state that could not be written keeps its lock or I/O facts
    (``review_custody_checkpoint_unwritable``)."""
    if not callable(checkpoint):
        return
    try:
        checkpoint(invocation_id)
    except Exception as exc:
        from ouroboros.review_execution import ReviewRouteUnavailable
        from ouroboros.gateways.claudexor import run_failure_cause
        from ouroboros.review_state import ReservedReviewSlotRefused

        cause = str(getattr(exc, "reported_cause", "") or f"{type(exc).__name__}: {exc}")
        try:
            on_failure()
        except Exception as cleanup_error:
            cause += f"; cleanup failed: {type(cleanup_error).__name__}: {cleanup_error}"
        state.pop("pending_invocation_id", None)
        state.pop("service_gap", None)  # the gap its start recorded leaves the shared cell with its token
        if isinstance(exc, ReservedReviewSlotRefused):
            refusal = ReviewRouteUnavailable(
                f"the delegated review invocation was refused by its reserved commit-review slot ({exc}); "
                "no run was started", code="review_custody_slot_refused")
        else:
            refusal = ReviewRouteUnavailable(
                "the delegated review invocation could not be bound to its durable "
                "commit-review slot before dispatch; no run was started",
                code="review_custody_checkpoint_unwritable",
            )
        refusal.reported_cause = run_failure_cause({"safeMessage": cause})
        raise refusal from exc


def exact_recovery_join(executor: Any, custody_root: Any, retry_state: Optional[Dict[str, Any]],
                        operation_id: str, slot: Any, *, replay: bool) -> bool:
    """Is this seat an exact delegated recovery? When it only collects, restore its RAW request.

    Such a recovery has already crossed the paid boundary: a session seat carrying
    both its pending invocation token and its operation id. A collection (``replay``)
    sends nothing of its own: the RAW request recorded before the POST is the
    transport source, never a prompt rebuilt from mutable history or the redacted,
    overwritable ``{operation}_prompt`` record (#1582).
    """
    from ouroboros.delegate_custody import invocation_record

    token = str((retry_state or {}).get("pending_invocation_id") or "").strip()
    session = str(getattr(slot.route, "value", slot.route) or "") == "agent_session"
    if not (token and str(operation_id or "").strip() and session):
        return False
    stored = (invocation_record(custody_root, token) or {}).get("request") if replay else None
    if isinstance(stored, dict) and isinstance(stored.get("prompt"), str):
        executor._session_prompt = stored["prompt"]
    return True


def validate_producer_invocation(root: Any, token: str, expected: dict, payload: dict,
                                outcome: dict, *, error_source: bool, retry_unavailable: bool = False) -> None:
    """Session-specific proof behind a complete, already-bound producer outcome.

    Only positive preparation provenance needs no START_REQUESTED row. An absent
    token, contradictory start facts or a legacy source never establish that proof.
    """
    from ouroboros.delegate_custody import invocation_record

    usage = payload.get("usage") or {}
    if (error_source and usage.get("delegated_start_unrequested") is True
            and outcome.get("status") == "error" and bool(outcome.get("error"))
            and not (token or usage.get("delegated_run_id") or usage.get("delegated_run_started"))):
        return
    invocation = invocation_record(root, token) if token else None
    if invocation is not None and invocation.get("state") == "legacy_gap":
        raise ValueError(f"legacy_gap: {invocation['reason']}; completed producer custody needs repair")
    # A binding names the facts its request carried: a request without a reconciliation
    # identity binds no root, which is an unbound fact, never a contradiction.
    if not invocation or any(str(invocation.get(k) or "") != str(expected[k] or "")
                             for k in ("task_id", "root_task_id", "surface", "slot_id", "operation_id")
                             if k in expected):
        raise ValueError("completed producer has no exact delegated invocation")
    run_id = str(usage.get("delegated_run_id") or "")
    if run_id and run_id != str(invocation.get("run_id") or ""):
        if not review_continuation_descends_from(root, run_id, invocation, retry_unavailable=retry_unavailable):
            raise ValueError("completed producer delegated run mismatch")


def review_continuation_descends_from(root: Any, run_id: str, anchor: dict, *, retry_unavailable: bool = False) -> bool:
    """Prove the successor's lineage; a retention caller retries an otherwise exact but unreadable request."""
    from ouroboros import delegate_custody as custody

    seen = set()
    while run_id and run_id not in seen:
        if run_id == str(anchor.get("run_id") or ""):
            return True
        seen.add(run_id)
        ownership, entry = custody.lookup(root, anchor["task_id"], run_id)
        if ownership != custody.OWNED or entry is None or not entry.continuation_of:
            return False
        record = custody.invocation_record(root, entry.invocation_id)
        if not record or any(record.get(k) != anchor.get(k)
                             for k in ("task_id", "root_task_id", "surface", "slot_id", "operation_id")):
            return False
        if retry_unavailable and record.get("request") is None:
            raise OSError("retained review continuation request unavailable")
        if record.get("request") != {"continueFrom": entry.continuation_of}:
            return False
        run_id = entry.continuation_of
    return False


def join_recorded_review_continuation(gateway: Any, root: Any, entry: Any, detail: dict, invocation: Any,
                                      *, seen: set[str], checking: Optional[Dict[str, Any]] = None) -> Any:
    """Join a successor an older host recorded automatically under this seat's anchor; never create one.

    Continuation is now the author's explicit choice (``review_continuation``): a new operation
    collected through the existing exact recovery. A legacy successor already recorded under
    ``("review_continue", invocation, run)`` is joined when started, or read through the engine's
    noncreating lookup using its recorded body and key. An early 4xx can belong to an accepted
    command with no native run yet: its job id binds just like a late 202 handle. A missing,
    refused, unavailable or foreign-store lookup leaves the start pending and the predecessor's
    original stop untouched; it never licenses a creating POST, even after the owner ended.
    A bound successor whose checking copy is missing or foreign is still returned for observation: the gap
    rides ``checking["legacy_capture_gap"]`` (``_legacy_capture``), which then answers its evidence.
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_accepted import bind_started, locate
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.review_execution import ReviewRouteUnavailable

    token = custody.idempotency_key("review_continue", entry.invocation_id, entry.run_id)
    record = custody.invocation_record(root, token)
    body = {"continueFrom": entry.run_id}
    if not record or record["state"] == "failed_definite":
        return None
    if (record.get("request") != body or record.get("task_id") != entry.task_id
            or record.get("surface") != invocation.surface or record.get("slot_id") != invocation.slot_id
            or record.get("operation_id") != invocation.operation_id):
        raise ReviewRouteUnavailable("Review continuation custody does not match this seat",
                                     code="review_recovery_request_mismatch")
    if record["state"] == "started":
        run_id, successor = owned_started_review_custody(custody, root, record, entry.task_id)
        if run_id in seen or successor.continuation_of != entry.run_id:
            return None
        return _legacy_capture(root, entry, invocation, successor, checking)
    located = locate(gateway, {**record, "invocation_id": token})
    if not located.bindable or located.run_id in seen:
        return None  # Reading accepted work needs no generation window or permission to start another run.
    run_id = located.run_id
    record_terminal_money(root, entry, detail)  # the stopped run's money; the final settlement takes the successor's
    successor = custody.RunCustody(run_id=run_id, invocation_id=token, idempotency_key=token,
        continuation_of=entry.run_id, ledger_root=str(root), daemon_store_id=located.store_id,
        engine_ref=entry.engine_ref, access=entry.access, mode=entry.mode, isolation=entry.isolation,
        delegated=entry.delegated, max_seconds=entry.max_seconds,
        **{key: getattr(entry, key) for key in ("task_id", "route_id", "model", "profile_id", "project_id",
            "project_owned", "project_persistent", "root_task_id", "parent_task_id", "category", "source",
            "review_skill", "review_wave_id", "review_slot_id", "authority_source", "execution_root", "target_root")})
    successor, landed, _adopted = bind_started(root, successor, exclusive=True, shape={
            "accepted_start_lookup": located.outcome,
            "access": entry.access, "mode": entry.mode, "isolation": entry.isolation,
            "delegated": entry.delegated, "max_seconds": entry.max_seconds,
            "surface": invocation.surface, "slot_id": invocation.slot_id})
    if successor is None or not landed:
        raise ReviewRouteUnavailable("Review successor start remains pending in custody",
                                     code="review_continuation_checkpoint_unwritable")
    if getattr(gateway, "stages_workspace", False):  # the same seam as ``recover``: its permission, no second POST
        from ouroboros.remote_stops import grant_found

        grant_found(gateway, token, successor.run_id)
    if successor.run_id in seen or successor.continuation_of != entry.run_id:
        return None
    return _legacy_capture(root, entry, invocation, successor, checking)


def _legacy_capture(root: Any, entry: Any, invocation: Any, successor: Any, checking: Optional[Dict[str, Any]]) -> Any:
    """Advance the capture generation for a bound legacy successor, or name why it cannot.

    The successor is this seat's own bound run, so it is observed and settled whatever its copy's state. A
    missing or foreign copy (``CheckingAreaUnavailable``) never re-materializes or takes over a copy and never
    reuses the predecessor's capture receipt: the seat's evidence becomes this typed gap instead, and every
    earlier capture stays as it is. A later successor whose generation advances replaces the gap."""
    from ouroboros.review_checking import CheckingAreaUnavailable, prepare_legacy_successor_capture

    try:
        prepare_legacy_successor_capture(root, entry.task_id, invocation.operation_id, run_id=successor.run_id,
                                         execution_root=successor.execution_root, access=successor.access)
    except CheckingAreaUnavailable as exc:
        if checking is None:
            raise
        log.warning("legacy review successor %s is observed without a capture: %s", successor.run_id, exc)
        checking["legacy_capture_gap"] = {
            "status": "capture_failed", "capture_gap": "legacy_successor_checking_copy_unavailable",
            "run_id": successor.run_id, "operation_id": str(invocation.operation_id or ""),
            "area": str(successor.execution_root or ""), "error": f"CheckingAreaUnavailable: {exc}"}
        return successor
    if checking is not None:
        checking.pop("legacy_capture_gap", None)
    return successor


def _recover_recorded_review_start(root: Any, gateway: Any, record: dict, token: str) -> tuple[Any, dict]:
    """Reuse the keyed lookup with the credit start's original store as its read scope, not as proof of admission."""
    from ouroboros.delegate_accepted import recover

    expected = (record.get("daemon_store_id") or record.get("handshake_store_id")) if (
        "creditApproval" in (record.get("request") or {})) else None
    mismatch = {"lookup": "store_mismatch", "reason": "accepted_start_store_mismatch"}
    if expected and (serving := getattr(gateway, "store_identity", "")) and serving != expected:
        return None, mismatch
    held, read = recover(root, gateway, {**record, "invocation_id": token, **(
        {"daemon_store_id": expected} if expected else {})})
    return (None, mismatch) if expected and read.get("bound_elsewhere") else (held, read)


def lookup_recorded_review_start(root: Any, request: Any, slot: Any, row: Dict[str, Any], token: str,
                                 *, subject_error: str = "", attach_only: bool = False) -> tuple[bool, Any]:
    """Non-creating lookup when a recorded start may be observed but not POSTed.

    Returns ``(True, None)`` once ``delegate_accepted.recover`` binds an accepted run (``STARTED``) so the caller
    joins and observes it without POSTing. On any miss, refusal or transport gap returns ``(False, actor)`` without
    persisting an outcome. A damaged checkout leaves its verified pending start in flight, not terminally lost in
    the commit ledger. Cold Continue's ``START_UNBOUND`` observation keeps its existing projection. Both can still
    bind by the same key; the bare ``service_gap`` comes only from a verified start (``review_recovery_facts``).
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_accepted import NO_REPLAY
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.execution_domain import run_gateway, seat_gateway
    from ouroboros.review_dispatch import invocation_mismatch, recorded_invocation_tokens
    from ouroboros.review_operation import START_UNBOUND, _row_actor
    from ouroboros.review_session_usage import join_service_gap

    operation_id = str(row.get("operation_id") or "")
    gateway, owned, state, lookup = None, {}, "custody_lost", ""
    attach_only = attach_only or bool(subject_error)
    code = ("review_subject_unavailable" if subject_error else "review_start_ack_unavailable" if attach_only
            else "review_continuation_handoff_unknown")
    reason = (f"the recorded checkout is unavailable ({subject_error})" if subject_error else
              "this reviewer's start acknowledgement is missing" if attach_only else
              "this continuation's recorded start is not proven unsent")
    reason += "; no accepted run could be bound now, nothing was re-posted and its outcome stays unknown"
    try:
        record = custody.invocation_record(root, token)
        expected = {"task_id": request.task_id, "surface": request.surface, "slot_id": slot.slot_id,
                    "operation_id": operation_id,
                    "root_task_id": (request.reconciliation_identity or {}).get("root_task_id") or request.task_id}
        if (record and recorded_invocation_tokens(row) == {token}
                and not invocation_mismatch({**record, "invocation_id": token}, expected, {token})):
            run_request = record.get("request")
            review_recovery_facts(
                record, run_request, None, root=str(request.session_root or ""),
                prompt=str((run_request or {}).get("prompt") or ""),
                claimant_task_id=str(request.task_id or ""), claimant_surface=str(request.surface or ""),
                claimant_slot_id=str(slot.slot_id or ""), claimant_operation_id=operation_id)
            owned = recorded_source_delivery(record)  # only now proven this seat's: what it recorded is said below
            if record.get("state") == "started" and record.get("run_id"):
                owned_started_review_custody(custody, root, record, request.task_id)
                return True, None
            if record.get("state") == "pending":
                lookup = "unsent" if record.get("handoff") == "unsent" else "unavailable"
                if attach_only or "creditApproval" in run_request:
                    state = "in_flight"
                    if not attach_only:  # a foreign continuation already lacks first-handoff proof on this path
                        code = REVIEW_START_LOOKUP_ONLY
                gateway = (run_gateway(record, read_owned_gateway) if attach_only else
                           seat_gateway(record, str(request.session_root or ""))[1])
                held, read = _recover_recorded_review_start(root, gateway, record, token)
                if held is not None:
                    return True, None
                if lookup != "unsent":
                    lookup = str(read["lookup"])
                if read["reason"] in NO_REPLAY:
                    code = str(read["reason"])
                    reason = f"the engine's lookup returned {read['lookup']}; {reason}"
    except Exception:
        pass
    finally:
        if gateway is not None:
            try:
                gateway.close()
            except Exception:
                pass
    actor = _row_actor(slot, operation_id, row, state=state, reason=reason)
    actor.failure_code = code  # every miss stays retryable, a found run its bind could not take included
    actor.usage.update(pending_invocation_id=token, custody_state=START_UNBOUND, start_lookup=lookup)
    return False, join_service_gap(actor, owned)


def recorded_source_delivery(invocation: dict) -> Dict[str, Any]:
    """A cold receipt's ``review_source_delivery``: this start's recorded TTL, strict model and preparation gap."""
    import copy

    from ouroboros.workspace_preflight import preparation_failure

    recorded = invocation.get("work_order_source_request")
    recorded = recorded if isinstance(recorded, dict) else {}
    strict_model, gap = recorded.get("strict_model"), preparation_failure(recorded.get("service_gap"))
    delivery = {"prompt_cache_ttl": invocation.get("prompt_cache_ttl"), "service_gap": gap,
                "strict_model": strict_model if isinstance(strict_model, dict) else None}
    return {key: copy.deepcopy(value) for key, value in delivery.items() if value}


def observe_recorded_review_start(root, request, slot, row, *, usage_ctx, subject_error=""):
    """Read a recorded session seat without preparing its checkout or POSTing a start."""
    from ouroboros.review_dispatch import recorded_invocation_tokens
    from ouroboros.review_operation import COLLECTED, _observe_delegated_review
    from ouroboros.review_seat_outcome import publish_seat_execution

    tokens = recorded_invocation_tokens(row)
    if len(tokens) == 1:
        bound, actor = lookup_recorded_review_start(root, request, slot, row, next(iter(tokens)),
                                                    attach_only=True, subject_error=subject_error)
        if not bound:
            return actor
    actor, fact = _observe_delegated_review(root, request, slot, row, str(row["operation_id"]), usage_ctx=usage_ctx)
    if fact == COLLECTED:
        publish_seat_execution(request, slot, actor, usage_ctx)
    return actor


def rejoin_recorded_review(invocation: Any, data_root: Any, gateway: Any, record: Dict[str, Any],
                           run_id: str, started: Any) -> tuple[str, Any, Optional[float]]:
    """A recovered seat's first step on its recorded engine: ``(run_id, started custody, generation end)``.

    A pending start (its key: the seat's own token, ``retry_state["pending_invocation_id"]``) is first
    read for the work the engine already accepted (#3138, ``delegate_accepted.recover``); found, it is
    bound once and joined like a started one. The panel owns this read (the sweep leaves review starts
    to it), after ``review_recovery_facts`` proved the seat owns the record. It precedes the checking-copy restoration
    and the generation window, which bound only a new POST: accepted work is collected after its window
    closed or its checkout went. A miss never permits a credit-bearing POST unless the continuation still
    has its durable first-handoff proof."""
    body = record.get("request") or {}
    credit = "creditApproval" in body
    if not run_id and record.get("state") == "pending":
        from ouroboros.delegate_accepted import NO_REPLAY
        from ouroboros.delegate_invocation import HANDOFF_UNSENT

        token = str((getattr(invocation, "retry_state", None) or {}).get("pending_invocation_id") or "")
        held, read = _recover_recorded_review_start(data_root, gateway, record, token)
        if held is not None:
            run_id, started = held.run_id, held
        elif read["reason"] in NO_REPLAY:
            from ouroboros.review_execution import ReviewRouteUnavailable

            raise ReviewRouteUnavailable(f"the engine answered for this review's recorded start ({read['lookup']}) but no "
                                         "run could be bound to it now; nothing was re-sent and its outcome stays unknown",
                                         code=read["reason"])
        elif (credit and not (continuation_send(invocation) and record.get("handoff") == HANDOFF_UNSENT)
              or getattr(invocation, "first_send_only", False) and record.get("handoff") != HANDOFF_UNSENT):
            from ouroboros.review_execution import ReviewRouteUnavailable

            raise ReviewRouteUnavailable("this review's recorded start is not proven unsent and no accepted run "
                                         "could be bound to it now; nothing was re-posted and its outcome stays unknown",
                                         code=REVIEW_START_LOOKUP_ONLY if credit else "review_continuation_handoff_unknown")
    end = continuation_generation_end(invocation, record, run_id)
    if not run_id and credit:  # Only the frozen first-handoff grant is eligible for this read, never a known run.
        require_review_credit(body, first_handoff=True, retained_gateway=gateway)
    return run_id, started, end


def continuation_send(invocation: Any) -> bool:
    """Is this send an explicit continuation's successor (``review_continuation``), whose start its decision recorded?"""
    from ouroboros.review_continuation import PREFIX

    return str(getattr(invocation, "operation_id", "") or "").startswith(PREFIX)


def continuation_send_source(invocation: Any) -> Any:
    """The deciding author's launch coordinates, not the review's historical billing coordinates."""
    from ouroboros.review_operation import current_review_operation

    operation = current_review_operation() if continuation_send(invocation) else None
    return operation.continuation_author if operation is not None else None


def refuse_budget_pausing_send(invocation: Any, task_id: str, end: Optional[float] = None,
                               root: Any = None) -> None:
    """Observation-only while the owning task pauses (#1196): a fresh start AND a pending-invocation replay are both a
    new POST, so neither is sent while ``task_id`` (a selected continuation's deciding task) enters an exact budget
    pause; the row stays pending. A selected continuation meets its other refusals first (``_continuation_ended``)
    and is held for Resume only while its START is durably never handed off (``never_handed_off``)."""
    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.review_execution import ReviewRouteUnavailable

    if not dispatch_fenced(task_id):
        return
    if continuation_send(invocation):
        _continuation_ended(invocation, end)
    raise ReviewRouteUnavailable("the owning task is entering an exact pause; no delegated review is started or "
                                 "re-posted while it pauses", code="budget_pausing_no_send",
                                 held_before_send=never_handed_off(root, invocation))


def _start_token(invocation: Any) -> str:
    return str((getattr(invocation, "retry_state", None) or {}).get("pending_invocation_id") or "")


def never_handed_off(root: Any, invocation: Any) -> bool:
    """Whether a selected continuation's START is durably proven never handed to a transport: still pending, recorded
    ``unsent`` by its choice and never marked (``delegate_invocation.HANDOFF_UNSENT``, read now from the shared store).
    An unreadable record, an older row without the fact or any entered handoff proves nothing."""
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.delegate_invocation import HANDOFF_UNSENT

    token = _start_token(invocation)
    if root is None or not token or not continuation_send(invocation):
        return False
    try:
        record = invocation_record(root, token) or {}
    except Exception:  # an unread record is no proof
        return False
    return record.get("state") == "pending" and record.get("handoff") == HANDOFF_UNSENT


def paused_review_launch(exc, root, invocation, end, *, recovering):
    """Classify a Pause at START registration or final launch separately from the earlier START's disposition.

    An earlier handoff cannot be cancelled by refusing this replay. Preserve its key for lookup only.
    Only a proven unsent continuation, with no other closed send rail, may still send after Resume.
    """
    from ouroboros.review_execution import ReviewRouteUnavailable

    pause_fenced = exc.held or str(exc) == "owner_pause_generation_unreadable"
    held = pause_fenced and never_handed_off(root, invocation)
    if recovering and pause_fenced and not held:
        return ReviewRouteUnavailable("Pause or its unreadable generation fenced this replay. Its earlier start is unconfirmed; "
                                      "only its recorded key can be looked up.", code=REVIEW_START_LOOKUP_ONLY)
    if held:
        try:
            _continuation_ended(invocation, end)
        except ReviewRouteUnavailable:
            held = False
    return ReviewRouteUnavailable("New delegated review start is fenced.", code=getattr(exc, "code", str(exc)),
                                  held_before_send=held)


def prepare_continuation_send(invocation: Any, data_root: Any, record: Optional[Dict[str, Any]], run_id: str,
                              *, handoff: Any = None, hold: Optional[ExitStack] = None) -> None:
    """Before EVERY POST of an explicit continuation's recorded start (no run bound yet), the first send and a crash or
    restart replay alike: the released read-only checkout its START names is put back from the START row's exact
    mapping (``review_continuation.RESTORE_KEY``, ``review_subject.restore_released_subject``), marked for the task now
    sending it (``continuation_send_source``), whose live operation the checkout pass keeps, else the recorded decider.
    An older START that names a wave checkout without a mapping refuses before POST; that does not prove prior
    non-send. Live readers have their own check. Restore locks can follow the local handoff, but never its transport.
    Restoring itself is not a launch, so the author can still Pause while it prepares."""
    if run_id or not continuation_send(invocation):
        return
    from ouroboros.review_continuation import RESTORE_KEY
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.tools.review_subject import is_wave_checkout, readonly_scope_root, restore_released_subject

    saved = record or {}
    mapping, read = saved.get(RESTORE_KEY), readonly_scope_root(saved.get("request") or {})
    try:
        if not isinstance(mapping, dict) or not mapping.get("root"):
            if read and is_wave_checkout(data_root, read):
                raise ValueError("the recorded start has no exact restore mapping")
            if handoff is not None:
                handoff()
            return
        if read and mapping["root"] != read:
            raise ValueError("the restore mapping does not name the recorded start's checkout")
        author = continuation_send_source(invocation)
        restore_released_subject(data_root, {**mapping, "owner_task": getattr(author, "task_id", "") or mapping.get("owner_task")},
                                 record_task=str(saved.get("task_id") or ""), handoff=handoff, hold=hold)
    except ReviewRouteUnavailable:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        unsent = never_handed_off(data_root, invocation)
        raise ReviewRouteUnavailable(f"the reviewed checkout this continuation reads is unavailable: {exc}; its "
                                     "recorded start was not POSTed by this call", held_before_send=unsent,
                                     code="review_subject_unavailable" if unsent or hold is None
                                     else REVIEW_START_LOOKUP_ONLY) from exc


def prepare_live_review_reader(invocation: Any, data_root: Any, start: Optional[Dict[str, Any]], launch_source: Any) -> None:
    """Prepare a recorded Git reader before handing a possible POST to the transport worker.

    Change, commit and preflight share the panel transports with result/skill; their ledger subject is authoritative.
    A plan thread has no Git review record to prove. An ordinary in-wave retry retains the active wave's preparation.
    """
    if not start or invocation.surface not in {"multi_model_review", "scope_review"}:
        return
    continuing = continuation_send(invocation)
    if not (invocation.reconcile_only or continuing):
        return
    from ouroboros.owner_pause import remember_review_launch_fence
    from ouroboros.review_continuation import RESTORE_KEY
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_ledger import load_record
    from ouroboros.tools.review_subject import (
        SUBJECT_KIND_INDEX, SUBJECT_KINDS, is_wave_checkout, readonly_scope_root, require_live_index_reader,
    )

    body, restore = start.get("request") or {}, start.get(RESTORE_KEY)
    reader = readonly_scope_root(body)
    if not reader or (continuing and isinstance(restore, dict) and restore.get("root")):
        return  # writable and restored readers already have their own checking-copy proof
    try:
        record = load_record(data_root, invocation.review_record_id) if invocation.review_record_id else None
        if record is None or record.get("task_id") != invocation.task_id:
            raise ValueError("the start's original review record could not be verified")
        if record.get("surface") in {"result", "skill"}:
            return
        subject = record.get("subject")
        if (record.get("surface") not in {"commit_gate", "change", "preflight"}
                or not isinstance(subject, dict) or subject.get("kind") not in SUBJECT_KINDS):
            raise ValueError("the start's original Git subject could not be verified")
        if subject["kind"] == SUBJECT_KIND_INDEX:
            if is_wave_checkout(data_root, reader):
                return  # the isolated-root owners prove this reader, including whether it needs a restore mapping
            remember_review_launch_fence(launch_source)  # keep a quick Pause/Resume visible even to a synchronous reader
            require_live_index_reader(subject, body)
    except (ValueError, OSError, RuntimeError) as exc:
        unsent = never_handed_off(data_root, invocation)
        effect = "this start is still unsent" if unsent else "the earlier handoff can only be looked up"
        raise ReviewRouteUnavailable(f"{exc}; nothing was POSTed now, {effect}", held_before_send=unsent,
                                     code="review_subject_unavailable" if unsent else REVIEW_START_LOOKUP_ONLY) from exc


def continuation_generation_end(invocation: Any, record: Optional[Dict[str, Any]], run_id: str) -> Optional[float]:
    """When an explicit continuation's successor must stop generating, on this process's monotonic clock: the instant
    its START recorded (``generation_end_at``: the original window narrowed by the owner deadline and task window
    when the projection read it, ``review_continuation._start_requested``), never rebased on the START's own later
    timestamp, whatever cap its immutable bytes carry. The executor polls no longer than that and cancels; custody's
    settlement margin collects receipts only. Past it, a start with no run bound is never POSTed, because that POST
    could begin new work: its outcome stays unknown (``custody_lost``), its key and bytes kept. ``None`` for any
    other send, or a start recorded with no window. Read on custody's clock (``review_custody.utc_now``)."""
    import time

    from ouroboros import review_custody
    from ouroboros.deadline_utils import parse_deadline_ts

    closes = parse_deadline_ts(str((record or {}).get("generation_end_at") or ""))
    if not continuation_send(invocation) or closes is None:
        return None
    end = time.monotonic() + (closes - review_custody.utc_now()).total_seconds()
    if not run_id:
        _refuse_past(end)
    return end


def require_replay_author(source: Any) -> None:
    """A replay with no deciding operation still meets its original owner's durable Stop."""
    from ouroboros.review_custody import review_retry_cancelled
    from ouroboros.review_execution import ReviewRouteUnavailable

    if source is not None and review_retry_cancelled(source):
        raise ReviewRouteUnavailable("The owning task no longer admits this review start's replay.",
                                     code="review_replay_author_fenced")


def require_review_credit(request, *, first_handoff=False, retained_gateway=None):
    """Keep a local refusal on the review's custody rails, not the engine's failed-POST path."""
    from ouroboros.claudexor_credit_dispatch import require_paid_dispatch
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import ReviewRouteUnavailable

    try:
        require_paid_dispatch(request, retained_gateway=retained_gateway)
    except ClaudexorUnavailable as exc:
        raise ReviewRouteUnavailable(str(exc), code=exc.code, held_before_send=first_handoff) from exc


def pin_credit_review_launch(gateway, route, launch_source):
    """Observe the deciding generation before slow credit health and grant reads; hold no lock during either."""
    from ouroboros.claudexor_credit_dispatch import native_credit_route
    from ouroboros.owner_pause import remember_review_launch_fence

    if native_credit_route(route.route_id, gateway):
        remember_review_launch_fence(launch_source)


def keep_unbound_credit_start(request, exc):
    """A failed create with frozen credit approval and no bound run remains observable, never replayable."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    if "creditApproval" in request:
        raise ReviewRouteUnavailable(f"This credit-approved start remains unconfirmed after {exc.code}: {exc}. "
                                     "Only its recorded key can be looked up.", code=REVIEW_START_LOOKUP_ONLY) from exc


def review_start_submission(invocation, end, root, launch_source, submit, *, request, replay_source=None,
                            fresh_credit=False):
    """An ordinary send keeps its launch path. For a continuation the executor waits for the durable claim."""
    from ouroboros.owner_pause import CheckedSubmission
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_price import note_send

    def check_before_stamp():
        require_fresh_credit_review_controls(invocation, launch_source, request, before_stamp=True,
                                             may_wait=not callable(invocation.dispatch_stamp))

    def send(first_handoff=None):
        require_replay_author(replay_source)
        if fresh_credit:
            # CheckedSubmission releases this worker only after the launch and actor locks exit.
            require_fresh_credit_review_controls(invocation, launch_source, request, may_wait=True)
        if first_handoff is not None or getattr(invocation, "reconcile_only", False):
            note_send(getattr(invocation, "continuation_sends", None), invocation.operation_id, first_handoff is True)
        return submit()

    if not continuation_send(invocation):
        if "creditApproval" in request:
            @contextmanager
            def admit_credit():
                require_review_credit(request)  # live usage scope, after slow preparation and before executor handoff
                if fresh_credit:
                    # A contended stamp must not arm the launch against a later Pause.
                    invoke_review_paid_stamp(invocation.dispatch_stamp, require_current=check_before_stamp)
                yield

            return CheckedSubmission(send, admit_credit)
        return send
    claimed = None  # None: no durable claim; False: re-post; True: first handoff

    @contextmanager
    def admit():
        nonlocal claimed
        with _continuation_submission(invocation, end, root, request, launch_source, replay_source) as first_handoff:
            yield  # the existing launcher submits under Pause exclusion, without holding it during store or Git waits
        claimed = first_handoff

    def send_claimed():
        if claimed is None:  # a submitted worker is also released when writing the claim fails
            raise ReviewRouteUnavailable("the recorded continuation handoff failed; nothing was POSTed",
                                         code="review_continuation_handoff_unrecorded")
        return send(claimed)

    return CheckedSubmission(send_claimed, admit)


def require_fresh_credit_review_controls(invocation, launch_source, request, *, before_stamp=False, may_wait=False):
    """Strictly re-read local controls; only callers outside all admission locks may wait for the store."""
    from ouroboros.config import get_finalization_grace_sec
    from ouroboros.deadline_utils import dispatch_window_remaining_sec, owner_deadline_exhausted
    from ouroboros.owner_pause import _validate_launch
    from ouroboros.review_custody import review_stop_cause
    from ouroboros.review_execution import ReviewRouteUnavailable, _deadline_exhausted_error
    from ouroboros.review_operation import current_review_operation, operation_stop_state
    from ouroboros.review_session_preparation import first_start_remaining, fresh_review_seconds
    from ouroboros.store import acquisition_budget
    from ouroboros.tool_access_paths import canonical_data_root

    read_wait = 0.0
    if may_wait:
        from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

        owner_left = dispatch_window_remaining_sec(deadline_at=invocation.owner_deadline_at,
                                                   reserve_sec=get_finalization_grace_sec())
        read_wait = max(0.0, min(left for left in (ACQUISITION_SLICE_SEC, owner_left, first_start_remaining())
                                 if left is not None))

    def check_stop():
        cause = review_stop_cause(launch_source)  # includes the validated retry-root alias
        if not cause:
            operation = current_review_operation()
            stopped = (operation.control(strict_current=True) if operation is not None
                       else operation_stop_state(canonical_data_root(launch_source), launch_source.task_id))
            cause = {"cancelled": "stopped", "unknown": "stop_unreadable"}.get(stopped, stopped)
        if cause:
            raise ReviewRouteUnavailable(f"The owning task does not admit this review start ({cause}).", code=cause)

    with acquisition_budget(float(read_wait)):
        check_stop()
        if before_stamp:
            # This probe does not arm the episode. The launcher still serializes the actual handoff with Pause.
            _validate_launch(launch_source)
    refuse_budget_pausing_send(invocation, launch_source.task_id)

    def check_window():
        if owner_deadline_exhausted(deadline_at=invocation.owner_deadline_at, reserve_sec=get_finalization_grace_sec()):
            raise _deadline_exhausted_error()
        fresh_review_seconds(frozen=request.get("maxSeconds"))

    check_window()
    if may_wait and not before_stamp:
        # The earlier money result may predate the read's wait. A zero lock wait does not bound the money query itself.
        with acquisition_budget(0):
            require_review_credit(request)
            check_stop()
        refuse_budget_pausing_send(invocation, launch_source.task_id)
        check_window()


def continuation_send_admitted(invocation: Any, end: Optional[float], root: Any = None) -> None:
    """Exercise the same local claim without a transport executor."""
    if continuation_send(invocation):
        with _continuation_submission(invocation, end, root, None, None, None):
            pass


@contextmanager
def _continuation_submission(invocation, end, root, request, launch_source, replay_source):
    """Keep restore custody through local executor admission and record START_HANDOFF before that worker may POST."""
    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.delegate_custody import START_HANDOFF, actor_decision_lock, emit, invocation_record
    from ouroboros.delegate_custody_current import defer_outbox
    from ouroboros.delegate_invocation import HANDOFF_UNSENT
    from ouroboros.owner_pause import remember_review_launch_fence
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_operation import current_review_operation

    token = _start_token(invocation)
    record = invocation_record(root, token) if root is not None and token else None
    if not record or record.get("state") != "pending" or (request is not None and record.get("request") != request):
        raise ReviewRouteUnavailable("the continuation's exact START is no longer pending; nothing was POSTed",
                                     code="review_continuation_handoff_unknown")
    if launch_source is not None:
        remember_review_launch_fence(launch_source)
    with defer_outbox(), ExitStack() as hold:
        prepare_continuation_send(invocation, root, record, "", hold=hold)
        body = record.get("request")
        credit = "creditApproval" in (body or {})
        credit_refusal = None
        if credit and record.get("handoff") == HANDOFF_UNSENT:
            try:
                # The payer's rolling allowance may require a window read. Never do it under the actor lock.
                require_review_credit(body, first_handoff=True)
            except ReviewRouteUnavailable as exc:
                credit_refusal = exc
        owner_task = str(invocation.task_id or "")
        try:
            hold.enter_context(actor_decision_lock(root, owner_task))
            current = invocation_record(root, token) or {}
        except Exception as exc:
            raise ReviewRouteUnavailable(f"the continuation's handoff could not be serialized ({exc}); nothing was "
                                         "POSTed", code="review_continuation_handoff_unrecorded") from exc
        unsent = current.get("handoff") == HANDOFF_UNSENT
        if current.get("state") != "pending" or current.get("request") != body or (
                (credit or getattr(invocation, "first_send_only", False)) and not unsent):
            raise ReviewRouteUnavailable("this continuation's exact start is no longer eligible to send; nothing "
                                         "was re-posted", code=REVIEW_START_LOOKUP_ONLY if credit
                                         else "review_continuation_handoff_unknown")
        require_replay_author(replay_source)
        _continuation_ended(invocation, end)  # Stop, unknown control, window and budget precede a Pause hold
        operation = current_review_operation()
        author = operation.continuation_author if operation is not None else None
        if author is not None and (operation.continuation_pause_seen or dispatch_fenced(author.task_id)):
            raise ReviewRouteUnavailable("The deciding task's Pause holds this continuation's send until Resume.",
                                         code="review_continuation_author_paused", held_before_send=unsent)
        if credit_refusal is not None:
            raise credit_refusal
        yield unsent
        if not emit(root, START_HANDOFF, {"invocation_id": token, "task_id": owner_task}):
            raise ReviewRouteUnavailable("this continuation's handoff could not be recorded, so its recorded "
                                         "start was not POSTed", code="review_continuation_handoff_unrecorded")


def _continuation_ended(invocation: Any, end: Optional[float]) -> None:
    """The refusals no pause turns into a hold, in order: the deciding task's Stop or unreadable control, the known
    spend at a budget fence, the original window closed."""
    from types import SimpleNamespace

    from ouroboros.review_custody import review_retry_cancelled
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_operation import current_review_operation
    from ouroboros.tools.review_helpers import review_wave_binding_fence, review_wave_budget_gate

    operation = current_review_operation()
    author = operation.continuation_author if operation is not None else None
    if author is not None and (operation.control() or operation.control_state == "unknown"
                               or review_retry_cancelled(author)):
        raise ReviewRouteUnavailable("The deciding task no longer admits this continuation's send.",
                                     code="review_continuation_author_fenced")
    admission = review_wave_budget_gate(  # a continuation's seat is a session seat: counted as one, never priced
        SimpleNamespace(task_id=invocation.task_id), surface=invocation.surface, models=[], prompt_chars=[],
        session_slots=1, extra={"continuation": True, "at_send": True, "seats": [invocation.slot_id]})
    if admission is not None:
        fence, remedy = review_wave_binding_fence(admission)
        if admission.get("reason") == "billing_authority_unavailable":
            raise ReviewRouteUnavailable(
                f"{fence}, so this continuation's recorded start was not POSTed: its outcome stays unknown, "
                f"its key and bytes kept, and no collection re-posts it. To review again, {remedy} first.",
                code="continuation_billing_authority_unavailable")
        raise ReviewRouteUnavailable(f"known spend has reached the {fence}, so this continuation's recorded start was "
                                     "not POSTed: its outcome stays unknown, its key and bytes kept, and no collection "
                                     f"re-posts it. To review again, {remedy} first.", code="continuation_budget_insufficient")
    _refuse_past(end)


def _refuse_past(end: Optional[float]) -> None:
    """Refuse the POST of a continuation start at or after ``end``: UNKNOWN, its key and bytes kept."""
    import time

    from ouroboros.review_execution import ReviewRouteUnavailable

    if end is not None and end <= time.monotonic():
        raise ReviewRouteUnavailable("this continuation's original review window ended before its recorded start was "
                                     "sent; a POST now could begin new work, so its outcome stays unknown and it is "
                                     "never re-posted", code="continuation_window_ended")


def full_session_text(gateway: Any, run_id: str, detail: Dict[str, Any], *, checkpoint: Optional[tuple] = None) -> str:
    return full_session_answer(gateway, run_id, detail, checkpoint=checkpoint)[0]


def full_session_answer(gateway: Any, run_id: str, detail: Dict[str, Any], *, checkpoint: Optional[tuple] = None,
                        timeout_sec: Optional[float] = None, earlier_on_record: Optional[dict] = None) -> tuple:
    """``(text, earlier)``: the session's final answer from the verified FULL primary output (D7), and the earlier
    assistant output beside it as evidence, never as the answer (``session_earlier_evidence``).

    ``checkpoint`` (root, entry, binding; the binding None where the seat is bound to no operation) keeps the whole
    words of either answer, masked, before anything decides, and what the look for the earlier answer found (``{}``
    when it found none): a final that cannot be read whole now is kept as its gap beside the earlier answer
    (``official_final_unavailable``, with ``official_final_retry`` saying whether a later read may still fill it); the
    engine's own summary, which stands in as the text for a run with no primary output, never is kept. A final that
    may still be read whole refuses rather than judging a head-cut transcript, and so does one with no earlier answer
    beside it. Where the engine attested an earlier answer (or one is still owed) and the final can never be read
    whole, the pair returns without text for every contract, a plan's or a report's too: the earlier answer stays
    readable evidence and never becomes the reply. ``timeout_sec`` is what the caller has left; each optional read
    asks the transport for ``delegate_progress.poll_bound`` of it. If A was already observed, a reader collecting B
    again preserves that observation, including a gap, without retrying A."""
    from ouroboros.delegate_output import _resolve_full_primary_output, _without_earlier_output, resolve_terminal_primary
    from ouroboros.delegate_progress import poll_bound
    from ouroboros.review_verdict_extraction import pairs_with_final

    if earlier_on_record is None:
        primary, full_ok, disclosure = resolve_terminal_primary(
            gateway, run_id, detail, timeout_sec=None if timeout_sec is None else poll_bound(timeout_sec))
        earlier = session_earlier_evidence(primary)
    else:
        observed = detail.get("primaryOutput")
        primary, full_ok, disclosure = _resolve_full_primary_output(
            gateway, run_id, _without_earlier_output(observed) if isinstance(observed, dict) else observed, check="prefix")
        earlier = {key: value for key, value in earlier_on_record.items() if not key.startswith("official_final_")}
    answer = complete_session_primary_text(primary)
    paired = pairs_with_final(earlier)
    final_retry = str((disclosure or {}).get("retry") or "changed_input") if not full_ok else ""
    if earlier and (not full_ok or (paired and not answer)):
        earlier = {**earlier, "official_final_unavailable": ((disclosure or {}).get("reason") or "artifact_unavailable")
                   if not full_ok else "malformed_primary_output", "official_final_retry": final_retry or "changed_input"}
    if checkpoint and checkpoint[2] and (answer or earlier.get("text")):
        _checkpoint_session_answer(*checkpoint, detail, answer, delivered_answer(primary, answer) if answer else None,
                                   earlier=earlier, delivered_earlier=delivered_answer(
                                       primary["earlierAssistantOutput"], earlier["text"]) if earlier.get("text") else None)
    if not full_ok and (final_retry == "transient" or not paired):
        raise RuntimeError(
            f"delegated review session {run_id} produced a truncated primary "
            f"output whose full artifact could not be matched to the size or the "
            f"preview the run reported ({(disclosure or {}).get('reason')}); a "
            "verdict is never read from a preview"
        )
    if paired and (not full_ok or not answer):
        return "", earlier
    text = answer if paired else (
        str(primary.get("text") or "") if isinstance(primary, dict) else "" if primary is None else str(primary)
    )
    if not text.strip() and not earlier:
        final_summary = detail.get("finalSummary")
        text = final_summary if isinstance(final_summary, str) else ""
    return text, earlier


def session_earlier_evidence(primary: Any) -> dict:
    """The earlier assistant turn a resolved primary output carries, as evidence and never as the answer: ``{"text"}``
    when whole, ``{"unavailable": reason}`` for the engine's or this host's named gap, ``{"unknown": reason}`` where no
    read established whether the engine has one (``catalog_unreadable``, ``no_transport``), and ``{}`` where a read did
    establish there is none. ``retry: "transient"`` marks what a later read may still fill. It carries no identity of
    its own: a stored copy is masked, so its words are named where it is read (``earlier_answer_words``)."""
    from ouroboros.delegate_output import earlier_read_retry

    if not isinstance(primary, dict):
        return {}
    retry = {"retry": "transient"} if earlier_read_retry(primary) == "transient" else {}
    if reason := primary.get("earlierAssistantOutputUnavailable"):
        return {"unavailable": str(reason), **retry}
    if "earlierAssistantOutput" in primary:
        text = complete_session_primary_text(primary["earlierAssistantOutput"])
        return {"text": text} if text else {"unavailable": "artifact_unavailable"}
    note = primary.get("earlierAssistantOutputRead")
    if isinstance(note, dict):
        return {"unknown": {"catalog": "catalog_unreadable", "transport": "no_transport"}.get(
            str(note.get("stage") or ""), "not_read"), **retry}
    return {}


def earlier_answer_words(earlier: Any, delivered: Any, rules: Any) -> dict:
    """An earlier answer as a retained reader shows it: its masked text with ``answer_words`` over its own delivery and
    the masks recorded on ``$.earlier_assistant_output.text``; a gap passes as it is. A text whose change no recorded
    masking explains raises, like the final's."""
    if not isinstance(earlier, dict):
        raise ValueError("the earlier assistant output is not an object")
    if not earlier.get("text"):
        return dict(earlier)
    masks = _text_masks(rules, "$.earlier_assistant_output.text")
    return {**earlier, **answer_words(delivered, earlier["text"], masks)}


def output_earlier_words(primary: Any) -> dict:
    """The earlier answer of a resolved primary output (an older producer's run, read without a checkpoint), masked
    as ``persist_call(keep_raw=False)`` stores it before anything shows or keeps it, with its words."""
    from ouroboros.redaction import redact_projection

    earlier = session_earlier_evidence(primary)
    if not earlier.get("text"):
        return earlier
    masked = redact_projection({"earlier_assistant_output": earlier})
    return earlier_answer_words(masked.value["earlier_assistant_output"],
                                delivered_answer(primary["earlierAssistantOutput"], earlier["text"]),
                                masked.manifest()["rules"])


def complete_session_primary_text(primary: Any) -> str:
    """A complete textual primary output, not a preview or engine summary."""
    if isinstance(primary, dict):
        primary = primary.get("text") if primary.get("truncated", False) is False else None
    return primary if isinstance(primary, str) and primary.strip() else ""


def answer_identity(text: str) -> Dict[str, Any]:
    """The identity of a text, as the standard readers measure it: its UTF-8 bytes' sha256 and its characters. The
    delivery binds it before any stored copy is masked; a retained copy names its own."""
    import hashlib

    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "chars": len(text)}


def delivered_answer(primary: Any, text: str) -> Dict[str, Any]:
    """The identity of the text the engine delivered and the check its own report of the output passed, under the check's
    existing name: ``size`` or ``preview_prefix`` for a fetched full artifact
    (``delegate_output._resolve_full_primary_output``), ``untruncated`` for the engine's whole inline text. The engine
    serves text through ``redactSecrets`` and publishes no hash of the file, so a matching length, a shared prefix or an
    untruncated flag compare the text with the engine's description of the output, never with the source's bytes: the
    identity binds this delivery only (``answer_words``). A truncated preview is no delivered answer."""
    fetched = isinstance(primary, dict) and primary.get("full_fetched") is True
    if isinstance(primary, dict) and primary.get("truncated") is True and not fetched:
        raise ValueError("a truncated preview is not a delivered answer")
    checked_by = str(primary.get("verified_by") or "") if fetched else "untruncated"
    return {**answer_identity(text), "checked_by": checked_by or "unrecorded"}


def _text_masks(rules: Any, path: str = "$.text") -> list:
    """The masking rules a stored projection recorded on one answer's text (the final's by default)."""
    return sorted({str(rule.get("rule") or "") for rule in rules or []
                   if isinstance(rule, dict) and rule.get("path") == path})


def answer_words(delivered: Any, shown: str, masked: list) -> Dict[str, Any]:
    """The one reading of what a retained answer's words are, from its checkpoint or from an older run's output alike.
    What the engine delivered is a ``redacted_copy`` (retained as ``redacted_run_answer``, an earlier assistant output as
    ``redacted_earlier_assistant_output``): the source's bytes are never confirmed, so ``words_identity`` stays
    ``unknown`` and no ``sha256``/``chars`` is offered as the run's own.
    ``copy_sha256``/``copy_chars`` name exactly the bytes shown and retained, after the host's own masking (``masked``:
    the stored projection's rules, empty when it changed nothing), which the retained ref and ``read_source`` repeat.
    ``checked_by`` keeps the delivery's check. A delivery bound to no recorded check, or shown words it does not explain
    (changed, no recorded masking), prove nothing."""
    delivered = delivered if isinstance(delivered, dict) else {}
    bound = {"sha256": delivered.get("sha256"), "chars": delivered.get("chars")}
    if not isinstance(bound["sha256"], str) or not bound["sha256"] or not delivered.get("checked_by"):
        raise ValueError("the answer's delivered words are not bound to a recorded check")
    copy = answer_identity(shown)
    unchanged = copy == bound
    if not (unchanged or masked):
        raise ValueError("the shown words differ from the run's delivered answer and no recorded masking explains it")
    return {"provenance": "redacted_copy", "masked": [] if unchanged else list(masked),
            "checked_by": delivered["checked_by"], "words_identity": "unknown",
            "copy_sha256": copy["sha256"], "copy_chars": copy["chars"]}


_PREVIEW_ONLY = ("only a truncated preview of this run's answer is retained: its full text is unavailable, "
                 "so none of its words are shown")


def output_answer_words(primary: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
    """A run's retained primary output read as its answer without a checkpoint (an older producer's run):
    ``(text, words)`` with the text masked as ``persist_call(keep_raw=False)`` stores it, before anything shows or keeps
    it, and ``answer_words`` over its delivery. A truncated preview is ``("", unavailable)``: the gap is named and
    nothing of the preview is kept. No textual output is None."""
    from ouroboros.redaction import redact_projection

    raw = complete_session_primary_text(primary)
    if not raw:
        truncated = isinstance(primary, dict) and primary.get("truncated") is True
        return ("", {"provenance": "unavailable", "reason": _PREVIEW_ONLY}) if truncated else None
    masked = redact_projection({"text": raw})
    text = masked.value["text"]
    return text, answer_words(delivered_answer(primary, raw), text, _text_masks(masked.manifest()["rules"]))


def _checkpoint_session_answer(root: Any, entry: Any, binding: Optional[dict], detail: dict, text: str,
                               delivered: Optional[Dict[str, Any]], *, earlier: Optional[dict] = None,
                               delivered_earlier: Optional[Dict[str, Any]] = None) -> None:
    """Persist this run's full answers, not a completed review producer outcome, with what the look for its earlier
    answer found (``{}`` when it found none; a checkpoint kept before that look existed has no such key, which proves
    nothing about it). The stored payload is masked (no raw copy), so the manifest binds each delivery's identity and
    check first (``read_session_answer_checkpoint``). A final that can never be read whole is kept as its gap beside the
    earlier answer (``text`` empty, ``earlier`` naming ``official_final_unavailable``)."""
    from ouroboros.delegate_custody_usage import run_names, summary_of
    from ouroboros.observability import persist_call
    from ouroboros.review_verdict_extraction import successful_ask_answer

    summary = summary_of(detail)
    if (not binding or not binding.get("operation_id") or not entry.invocation_id
            or entry.task_id != binding.get("task_id") or entry.run_id not in run_names(detail)
            or summary.get("state") != "succeeded"):
        return
    try:
        if read_session_answer_checkpoint(root, binding) is not None:
            return  # A rejoin cannot replace the original words with a later observation.
        persist_call(root, task_id=entry.task_id, call_id=f"{binding['operation_id']}_{_SESSION_ANSWER}",
                     call_type=_SESSION_ANSWER, keep_raw=False,
                     manifest={"review_operation_binding": binding, "verified_answer": delivered,
                               **({"verified_earlier": delivered_earlier} if delivered_earlier else {})},
                     payload={"run_id": entry.run_id, "invocation_id": entry.invocation_id, "text": text,
                              "earlier_assistant_output": dict(earlier or {}),  # the look ran; ``{}`` found none
                              **({"ask_answer_framed": True} if text and successful_ask_answer(detail, entry.run_id) else {}),
                              "conformance_passed": str(summary.get("outputConformance") or "").strip().lower() == "passed"})
    except Exception:
        log.warning("Original review session answer could not be retained: %s", entry.run_id, exc_info=True)


def read_session_answer_checkpoint(root: Any, binding: dict) -> Optional[dict]:
    """Read the original-answer CAS, independently of parser settlement, with what its words are (``words``:
    ``answer_words`` over the delivery the manifest bound before masking and the masks it recorded; the earlier
    answer's the same way, ``earlier_answer_words``). A final kept only as its gap reads ``unavailable``. Missing is
    None; a foreign binding, an unbound delivery, or a change no masking records raise."""
    from ouroboros.observability import read_call_payload

    try:
        manifest, answer, _ = read_call_payload(root, task_id=binding["task_id"],
                                              call_id=f"{binding['operation_id']}_{_SESSION_ANSWER}")
    except FileNotFoundError:
        return None
    earlier = answer.get("earlier_assistant_output") if isinstance(answer, dict) else None
    gap = earlier.get("official_final_unavailable") if isinstance(earlier, dict) else None
    if (manifest.get("call_type") != _SESSION_ANSWER or manifest.get("review_operation_binding") != binding
            or not isinstance(answer, dict) or not all(isinstance(answer.get(k), str) and answer[k].strip()
                                                       for k in ("run_id", "invocation_id"))
            or not isinstance(answer.get("text"), str) or not (answer["text"].strip() or gap)):
        raise ValueError("original session answer binding or payload mismatch")
    rules = (manifest.get("redaction") or {}).get("rules")
    if earlier is not None:
        earlier = earlier_answer_words(earlier, manifest.get("verified_earlier"), rules)
    words = answer_words(manifest.get("verified_answer"), answer["text"], _text_masks(rules)) if answer["text"].strip() else {
        "provenance": "unavailable", "reason": f"the final answer could not be read whole ({gap}), so none of its words are shown"}
    return {**answer, **({"earlier_assistant_output": earlier} if earlier is not None else {}), "words": words}


def stopped_review_failure(gateway: Any, run_id: str, detail: Dict[str, Any], summary: Dict[str, Any]) -> Any:
    """The typed failure of a run that did not succeed, with its stop facts and whole partial output.

    ``failure_details`` keeps the engine's own failure plus ``resumable`` and ``outcomeFacts`` (what an
    explicit continuation is offered from); ``review_partial_output`` is the run's complete primary
    output when it is readable: retained evidence, never parsed into a verdict."""
    from ouroboros.gateways.claudexor import run_failure_error
    from ouroboros.observability import redact_projection

    run_state = str(summary.get("state") or "")
    failure = run_failure_error(run_id, run_state, summary.get("failure"))
    failure.review_run_state = run_state
    stop = {key: summary.get(key) or detail.get(key) for key in ("resumable", "outcomeFacts")
            if isinstance(summary.get(key) or detail.get(key), dict)}
    if stop:
        failure.failure_details = {**dict(failure.failure_details or {}), **redact_projection(stop).value}
    try:
        failure.review_partial_output = full_session_text(gateway, run_id, detail)
    except Exception as exc:  # an unreadable output is a named gap beside the typed failure
        failure.review_partial_output_gap = f"{type(exc).__name__}: {exc}"
    return failure


def failed_start_seat_evidence(custody_drive: Any, task_id: str, operation_id: str, exc: BaseException,
                               checking: Dict[str, Any], invocation_id: str, *, unrequested: bool,
                               posted: bool, remote_unrun: bool = False) -> Dict[str, Any]:
    """Keep the failure, capture an observed terminal as ever, and release only this attempt's proven unused copy.

    Before START_REQUESTED, its allocation suffices. After it, the exact durable refusal and the copy's binding
    must agree. A handoff alone proves nothing; ``remote_unrun`` is the fresh remote gateway's no-start proof.
    """
    from ouroboros.review_checking import terminal_seat_evidence

    if checking.get("legacy_capture_gap"):  # a bound legacy successor without its copy: never the old receipt
        return dict(checking["legacy_capture_gap"])
    try:
        proven = unrequested or _start_never_ran(custody_drive, task_id, operation_id, checking, invocation_id,
                                                 possibly_accepted=posted and not remote_unrun)
        return terminal_seat_evidence(custody_drive, task_id, operation_id, getattr(exc, "checking_terminal_detail", None),
                                      unsent=checking.get("allocation") if proven else None)
    except Exception as error:  # e.g. an unreadable install identity at the release: the copy stays for the prune
        log.warning("checking evidence after the failed start of %s failed", operation_id, exc_info=True)
        return {"status": "capture_failed", "operation_id": operation_id, "error": f"{type(error).__name__}: {error}"}


def _start_never_ran(custody_drive: Any, task_id: str, operation_id: str, checking: Dict[str, Any],
                     invocation_id: str, *, possibly_accepted: bool) -> bool:
    """Verify ``failed_definite`` without a run for this task, operation, copy and reviewed root.

    A possible acceptance or pending, started, legacy, absent or unreadable custody never releases the copy.
    """
    from ouroboros import delegate_custody as custody

    if not invocation_id or possibly_accepted:
        return False
    try:
        record = custody.invocation_record(custody_drive, invocation_id) or {}
    except Exception:
        log.debug("review start %s: its custody fate is unreadable; the copy stays", invocation_id, exc_info=True)
        return False
    request, bound = record.get("request") or {}, checking.get("custody") or {}
    return (record.get("state") == "failed_definite" and not record.get("run_id")
            and (record.get("task_id"), record.get("operation_id")) == (task_id, operation_id)
            and bool(bound.get("execution_root"))
            and (request.get("execution") or {}).get("workspaceRoot") == bound["execution_root"]
            and (request.get("scope") or {}).get("root") == bound.get("target_root"))


def retire_orphaned_review_registration(
    custody: Any, gateway: Any, custody_drive: Any, project_id: str, *,
    definite_refusal: bool, reason: str, invocation_id: str = "", resolution=None,
    surface: str = "", slot_id: str = "", start_sent: bool = False,
    task_id: str = "", root_task_id: str = "", parent_task_id: str = "",
) -> bool:
    """Record START_FAILED; only a proven no-start may release its registration.

    An entered POST may still have created a run unless its gateway proved non-admission (``start_sent``).
    For a definite nonstart, retire_unstarted checks other users and preserves the duty when shared.
    """
    from ouroboros.delegate_registration_policy import retire_unstarted

    def publish(retired, kept, owed=None):
        return custody.emit(custody_drive, custody.START_FAILED, {
            "run_id": "", "project_id": project_id, "project_retired": retired,
            "reason": reason, "invocation_id": invocation_id,
            "task_id": task_id, "root_task_id": root_task_id, "parent_task_id": parent_task_id,
            "definite": bool(definite_refusal), "surface": surface, "slot_id": slot_id,
            "project_retention_reason": kept, **({"start_sent": True} if start_sent else {}),
            **({"registration_owed": owed} if owed is not None else {})})

    if project_id and definite_refusal:
        retired, _ = retire_unstarted(custody_drive, gateway, project_id, task_id=task_id,
                                      invocation_id=invocation_id, resolution=resolution, publish=publish)
        return retired
    publish(False, "" if definite_refusal else "start_outcome_unknown_run_may_exist")
    return False


def settle_unbound_review_start(custody: Any, custody_drive: Any, state: Dict[str, Any], invocation_id: str, *,
                                definite: bool, remote_unrun: bool, retire: Callable[..., Any],
                                verify_closure: bool = False, **facts: Any) -> bool:
    """Record the start's fate, then let its pending token go only with a proven nonstart.

    Fresh credit refusals after recording the START and remote non-admissions require this seat's own START_FAILED
    (``_own_closure``): a neighbour's closure or an unconfirmed write keeps the token, as any unknown start.
    """
    verify_closure = remote_unrun or verify_closure
    try:
        retire(definite_refusal=definite, invocation_id=invocation_id, **facts)
        if verify_closure:
            definite = _own_closure(custody, custody_drive, invocation_id, facts)
    except Exception:
        definite = definite and not verify_closure
        log.warning("Review start cleanup failed for %s", invocation_id, exc_info=True)
    if definite:
        state.pop("pending_invocation_id", None)
        state.pop("service_gap", None)  # with its token; an unknown start keeps both
    elif invocation_id:
        state["pending_invocation_id"] = invocation_id
    return definite


def fresh_credit_close_error(exc: BaseException, *, closed: bool) -> BaseException:
    """An unconfirmed closure retains the token in lookup-only custody, whatever failed before POST."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    if closed:
        exc.delegated_start_unsent = True
    elif not closed and isinstance(exc, Exception):
        return ReviewRouteUnavailable(f"{exc}; no review POST was made, but its saved start could not be confirmed "
                                      "closed. Only the recorded key may be looked up.", code=REVIEW_START_LOOKUP_ONLY)
    return exc


def _own_closure(custody: Any, custody_drive: Any, invocation_id: str, facts: Dict[str, Any]) -> bool:
    """Whether this seat's own definite START_FAILED closed ``invocation_id``: its fate reads ``failed_definite``
    without a run, and the closing failure custody kept (``custody_refused``) names this seat, reason and send."""
    from ouroboros import store

    record = custody.invocation_record(custody_drive, invocation_id) or {}
    with store.open_store(custody_drive, write=False) as txn:
        failure = (txn.get_row("custody_refused", invocation_id) or {}).get("failure") or {}
    return (record.get("state") == "failed_definite" and not record.get("run_id") and not failure.get("run_id")
            and failure.get("type") == custody.START_FAILED and failure.get("definite") is True
            and failure.get("invocation_id") == invocation_id
            and all(failure.get(key, "") == facts.get(key, "") for key in ("reason", "task_id", "surface", "slot_id"))
            and bool(failure.get("start_sent")) is bool(facts.get("start_sent")))
