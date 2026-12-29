"""Recovery and pre-dispatch custody helpers for delegated review sessions."""

from __future__ import annotations

import logging
import time
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Dict, Optional

from ouroboros.review_seat_outcome import (
    SESSION_ANSWER_CHECKPOINT, complete_session_primary_text, delivered_answer, owe_session_read, owed_session_read,
    checkpoint_verdict_input, read_session_answer_checkpoint, session_earlier_evidence, terminal_primary,
)
from ouroboros.review_session_preparation import (
    continuation_budget_refusal, continuation_window_ended, require_review_start_current, require_replay_author, review_copy_watch)
from ouroboros.review_state_custody import (  # noqa: F401 — session collection API
    close_observer, lookup_recorded_continuation_start, observe_recorded_review_start, open_review_checkout_gap,
    pending_claim_observation, review_run_store,
)

log = logging.getLogger(__name__)
REVIEW_START_LOOKUP_ONLY = "review_start_lookup_only"  # a new POST is fenced, not the original handoff


def _route_unavailable(message: str, *, code: str = "", held_before_send: bool = False, **marks: Any) -> Exception:
    """A ``ReviewRouteUnavailable`` refusal carrying ``marks`` (its claim fate, lookup or reset) as attributes. Its class
    is read at call time because ``review_execution`` imports this module."""
    from ouroboros.review_execution import ReviewRouteUnavailable

    refusal = ReviewRouteUnavailable(message, code=code, held_before_send=held_before_send)
    vars(refusal).update(marks)
    return refusal


def with_transport_status(actor: Any, status: Any, *, recorded_failure: Any = None) -> Any:
    """``actor`` of an unresolved start, its error led once by the transport status (400-599) its verified producer
    recorded. A neutral fact: a lookup may have answered and a 503 may be the client's own, so it proves neither an
    HTTP reply nor that no request reached the engine. A bound run or a closed claim never carries it.
    A verified invocation's claim failure supplies the original status when settlement masked it."""
    if not (type(status) is int and 400 <= status < 600) and isinstance(recorded_failure, dict):
        status = recorded_failure.get("status_code")
    note = f"Recorded transport status {status}. " if type(status) is int and 400 <= status < 600 else ""
    if note and not str(actor.error or "").startswith(note):
        actor.error = note + str(actor.error or "")
    return actor


def owned_started_review_custody(
    custody: Any,
    custody_drive: Any,
    record: Dict[str, Any],
    claimant_task_id: str,
) -> tuple[str, Any]:
    """Return existing run custody only after exact owner corroboration."""
    run_id = str(record.get("run_id") or "")
    ownership, found = custody.lookup(custody_drive, claimant_task_id, run_id)
    invocation_owner = str(record.get("task_id") or "")
    custody_owner = str(getattr(found, "task_id", "") or "")
    if ownership != custody.OWNED or found is None or {invocation_owner, custody_owner} != {claimant_task_id}:
        raise _route_unavailable(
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


def recover_review_start(custody, drive, token, task_id, surface, *, slot_id="", operation_id="", record=None):
    """Read an exact pending or started invocation, including one whose request body is missing."""
    if record is None and token:
        record = custody.invocation_record(drive, token)
    if record is not None:
        if record["state"] == "legacy_gap":
            raise _route_unavailable(f"legacy_gap: {record['reason']}; delegated invocation needs repair",
                                     code="review_custody_legacy_gap")
        if record["state"] == "started" and record["run_id"]:
            return (record, *owned_started_review_custody(custody, drive, record, task_id))
        if record["state"] == "pending":
            return record, "", None
        from ouroboros.delegate_engine_claims import closed_result, opted_in, words
        from ouroboros.delegate_invocation import CLAIM, NOTHING_RAN, RECEIPT

        closed = closed_result(record)  # also of a start that had no claim until the engine sealed one
        binding = tuple(str(record.get(key) or "") for key in ("task_id", "surface", "slot_id", "operation_id"))
        ours = binding == (task_id, surface, slot_id, operation_id)
        if closed or opted_in(record):
            if ours:
                if closed:
                    facts = closed["facts"]
                    raise review_claim_failure(closed["reason"], closed["detail"], facts["claim_resolution"],
                                               reset_at=facts.get("reset_at", ""))
                if record["state"] == "failed_definite" and CLAIM in record and record[CLAIM] is None and not record.get(RECEIPT):
                    raise review_claim_failure("engine_claim_not_issued", words({"action": "invocation_closed"}), None)
            raise _route_unavailable("The recorded claim cannot be sent again", code="review_custody_lost")
        if ours and record["state"] == "failed_definite" and surface != "skill_review":  # that one may start anew
            from ouroboros import store
            from ouroboros.review_session_usage import plain_start_refusal
            with store.open_store(drive, write=False) as txn:
                kind, code = plain_start_refusal(txn, token, task_id, record)
            raise _route_unavailable(NOTHING_RAN, code=code, plain_refusal=kind,
                                     engine_claim="refused" if kind == "sent_refusal" else "unsent")
    if token and surface != "skill_review":
        raise _route_unavailable("delegated retry token has no durable invocation; refusing a second paid run",
                                 code="review_custody_lost")
    return None, "", None


def recorded_review_shape(run_request: Any) -> Optional[Any]:
    """Replay recorded rights, never today's. Old and read-only requests use Ask; writable seats
    use Agent with their private checking copy as the delegated live workspaceRoot."""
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
    from ouroboros.subagents import DelegationRoute

    if not isinstance(run_request, dict) or not run_request:
        raise _route_unavailable(
            "delegated review recovery has no canonical stored request; "
            "the existing invocation is not re-derived",
            code="review_recovery_request_missing",
        )
    invocation_owner = str(record.get("task_id") or "")
    if invocation_owner != claimant_task_id:
        raise _route_unavailable(
            "delegated review pending-invocation recovery could not corroborate "
            f"ownership (claimant={claimant_task_id!r}, "
            f"invocation_owner={invocation_owner!r})",
            code="review_recovery_ownership_unverified",
        )
    claimed = (claimant_surface, claimant_slot_id, claimant_operation_id)
    if [str(record.get(key) or "") for key in ("surface", "slot_id", "operation_id")] != [str(v or "") for v in claimed]:
        raise _route_unavailable(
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
        raise _route_unavailable(
            "delegated review recovery has an invalid canonical stored request; "
            "the durable retry token remains untouched and nothing was re-posted",
            code="review_recovery_request_invalid",
        )
    stored_root = str(scope.get("root") or "")
    if str(run_request.get("prompt") or "") != prompt or stored_root != root:
        raise _route_unavailable(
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


def review_prepaid_start(invocation: Any, request: dict, *, first: bool) -> dict:
    """Stamp the first START's owner only on the strictly reserved, pay-before-send path."""
    from os import getpid

    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.review_dispatch import ReviewPaidStamp

    stamp = invocation.dispatch_stamp
    if (first and "creditApproval" in request and not continuation_send(invocation)
            and isinstance(stamp, ReviewPaidStamp) and stamp.fail_closed and stamp.created_with_reserve
            and callable(invocation.pending_invocation_checkpoint)):
        return {"review_prepaid_owner": {"pid": getpid(), "session": current_custody_session_id()}}
    return {}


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
    """Match a pristine credit START, not an issued claim or a selected continuation."""
    from ouroboros.delegate_invocation import CLAIM, MODE
    from ouroboros.review_continuation import PREFIX

    body = start.get("request")
    return (all(binding.values()) and all(start.get(key) == value for key, value in binding.items())
            and not binding["operation_id"].startswith(PREFIX)
            and start.get(CLAIM) is None and (MODE not in start or CLAIM in start)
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
            refusal = _route_unavailable(
                f"the delegated review invocation was refused by its reserved commit-review slot ({exc}); "
                "no run was started", code="review_custody_slot_refused")
        else:
            refusal = _route_unavailable(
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
                                outcome: dict, *, error_source: bool, retry_unavailable: bool = False,
                                wait=None, start_body: bool = True) -> Optional[dict]:
    """Session-specific proof behind a complete, already-bound producer outcome.

    Only positive preparation provenance needs no START_REQUESTED row. An absent
    token, contradictory start facts or a legacy source never establish that proof. Return the verified
    invocation so its own delivery can accompany a retained answer without reading it again. ``start_body=False``: from
    the START's recorded facts alone (its body, which nothing here compares, stays unread and ``request`` is None), for
    a stop whose owed read opens that body itself, after Stop (``reread_stopped_output``).
    """
    from ouroboros.delegate_custody import invocation_record

    usage = payload.get("usage") or {}
    if (error_source and usage.get("delegated_start_unrequested") is True
            and outcome.get("status") == "error" and bool(outcome.get("error"))
            and not (token or usage.get("delegated_run_id") or usage.get("delegated_run_started"))):
        return None
    if token and wait is not None:
        from ouroboros.delegate_invocation import read_review_invocation

        invocation = read_review_invocation(root, expected["operation_id"], expected["slot_id"], token, wait)
    elif token and not start_body:
        from ouroboros.delegate_invocation import _request_facts, read

        invocation = read(root, token, lambda at, start: _request_facts(at, start, wire=None))
    else:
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
    return invocation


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

    token = custody.idempotency_key("review_continue", entry.invocation_id, entry.run_id)
    record = custody.invocation_record(root, token)
    body = {"continueFrom": entry.run_id}
    if not record or record["state"] == "failed_definite":
        return None
    if (record.get("request") != body or record.get("task_id") != entry.task_id
            or record.get("surface") != invocation.surface or record.get("slot_id") != invocation.slot_id
            or record.get("operation_id") != invocation.operation_id):
        raise _route_unavailable("Review continuation custody does not match this seat",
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
        raise _route_unavailable("Review successor start remains pending in custody",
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
    """Reuse the keyed lookup with the credit start's original store as its read scope, not as proof of admission. A
    gateway that proves no store now (its descriptor moved under it) is sent nothing: a later read attaches again."""
    from ouroboros.delegate_accepted import recover

    expected = (record.get("daemon_store_id") or record.get("handshake_store_id")) if (
        "creditApproval" in (record.get("request") or {})) else None
    retained = {"invocation_id": token, "task_id": str(record.get("task_id") or ""), "action": "invocation_retained"}
    mismatch = {**retained, "lookup": "store_mismatch", "reason": "accepted_start_store_mismatch"}
    if expected and (serving := getattr(gateway, "store_identity", "")) != expected:
        return None, mismatch if serving else {**retained, "lookup": "unavailable", "reason": "accepted_start_unavailable"}
    held, read = recover(root, gateway, {**record, "invocation_id": token, **(
        {"daemon_store_id": expected} if expected else {})})
    return (None, mismatch) if expected and read.get("bound_elsewhere") else (held, read)


def rejoin_recorded_review(invocation: Any, data_root: Any, gateway: Any, record: Dict[str, Any],
                           run_id: str, started: Any) -> tuple[str, Any, Optional[float]]:
    """A recovered seat's first step on its recorded engine: ``(run_id, started custody, generation end)``.

    A pending start (its key: the seat's own token, ``retry_state["pending_invocation_id"]``) is first
    read for the work the engine already accepted (#3138, ``delegate_accepted.recover``); found, it is
    bound once and joined like a started one. The panel owns this read (the sweep leaves review starts
    to it), after ``review_recovery_facts`` proved the seat owns the record. Claimed starts settle without
    reposting, except a selected continuation with its first handoff still reserved. Rejoin precedes
    copy restoration and checking the generation window: neither gates receipt recovery."""
    from ouroboros.delegate_engine_claims import first_handoff, opted_in, settle_saved, words
    from ouroboros.execution_domain import run_store_matches

    body = record.get("request") or {}
    credit = "creditApproval" in body
    reservation = None
    if not run_id and record.get("state") == "pending":
        from ouroboros.delegate_accepted import NO_REPLAY
        from ouroboros.delegate_invocation import start_is_unsent

        token = _start_token(invocation)
        claimed = opted_in(record)
        selected = continuation_send(invocation) and (continuation_send_source(invocation) is not None
                                                      or getattr(invocation, "first_send_only", False))
        if claimed and selected and first_handoff(record):
            reservation = data_root, token, invocation.task_id
            held, read = None, {"reason": ""}
        elif claimed:
            held, read = settle_saved(data_root, gateway, {**record, "invocation_id": token},
                                     decide=_can_decide_review_claim(data_root, record, continuation_send_source(invocation)))
        else:
            held, read = _recover_recorded_review_start(data_root, gateway, record, token)
        if held is not None:
            run_id, started = held.run_id, held
        elif claimed and reservation is None:
            facts = read.get("claim_resolution")
            if read["action"] == "invocation_closed":
                raise review_claim_failure(read["reason"], words(read), facts, reset_at=read.get("reset_at", ""))
            raise _route_unavailable(words(read), code=REVIEW_START_LOOKUP_ONLY, claim_resolution=facts,
                                     engine_claim="accepted" if (facts or {}).get("accepted_as") else "unknown")
        elif read["reason"] in NO_REPLAY:
            raise _route_unavailable(f"the engine answered for this review's recorded start ({read['lookup']}) but no "
                                     "run could be bound to it now; nothing was re-sent and its outcome stays unknown",
                                     code=read["reason"])
        elif ((credit or getattr(invocation, "first_send_only", False)) and
              (not start_is_unsent(record) or (credit and not continuation_send(invocation)))):
            raise _route_unavailable("this review's recorded start is not proven unsent and no accepted run "
                                     "could be bound to it now; nothing was re-posted and its outcome stays unknown",
                                     code=REVIEW_START_LOOKUP_ONLY if credit else "review_continuation_handoff_unknown")
    if run_id and (getattr(started, "daemon_store_id", "") or opted_in(record)) and not run_store_matches(gateway, started):
        from ouroboros.review_execution import ReviewPollUnavailable

        raise ReviewPollUnavailable("This gateway does not serve the review run's admitting store. "
                                    "The original run remains owed; nothing was re-sent.", run_id=run_id)
    end = continuation_generation_end(invocation, record, run_id, reservation=reservation)
    if not run_id and credit:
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


def review_claim_failure(code, reason, resolution, *, reset_at=""):
    return _route_unavailable(reason, code=code, engine_claim="refused" if resolution else "unsent",
                              claim_resolution=resolution,
                              reset_at=reset_at)  # Retained provider metadata, not a fresh quota or admission check.


def claim_closure_actor(slot, operation_id, row, reason, resolution, *, code, reset_at=""):
    from ouroboros.review_operation import _row_actor
    from ouroboros.review_session_usage import claim_failure_details, claim_usage

    actor = _row_actor(slot, operation_id, row, state="settled" if resolution else "not_dispatched", reason=reason)
    actor.failure_code, actor.reset_at = code, reset_at
    actor.usage.pop("pending_invocation_id", None)
    actor.usage.pop("custody_state", None)
    actor.usage.update(claim_usage("refused" if resolution else "unsent", resolution))
    actor.failure_details.update(claim_failure_details(actor.usage))
    return actor


def _can_decide_review_claim(root, record, author):
    """Local review controls can reduce an admitted recovery to observation only.

    The claim owner separately rechecks sender/lease, stored identity and the original Pause at settlement.
    A foreign continuation must also respect its deciding task's controls.
    """
    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.review_custody import review_retry_cancelled
    from ouroboros.review_operation import operation_stop_state

    task, tree = record["task_id"], record.get("root_task_id")
    actor = getattr(author, "task_id", "")
    actor_tree = (getattr(author, "root_task_id", "") or
                  (getattr(author, "task_metadata", None) or {}).get("root_task_id") or actor)
    if any(operation_stop_state(root, item) for item in {task, tree, actor, actor_tree} if item) or review_retry_cancelled(author):
        return False
    if not actor or actor == task:
        return True
    try:
        return not (dispatch_fenced(actor) or fence_closed(read_fence(root, actor_tree)))
    except (OSError, ValueError, RuntimeError):
        return False


def review_start_submission(invocation, end, root, launch_source, submit, *, request, start=None, token="", claimed=False,
                            first=False, replay_source=None, submit_first=None, sender=None, fresh_credit=False, gateway=None):
    """Legacy continuations restore before executor admission; claims restore within their single sender's lease."""
    from ouroboros.delegate_engine_claims import armed
    from ouroboros.delegate_resume import checked_start
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.owner_pause import CheckedSubmission
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from ouroboros.review_price import note_send

    token = token or _start_token(invocation)
    task_id = str(invocation.task_id or "")
    prepare_live_review_reader(invocation, root, start, launch_source)

    def credit_controls(*, recheck_consent=False):
        require_fresh_credit_review_controls(invocation, launch_source, request, may_wait=True,
                                             retained_gateway=gateway if recheck_consent else None)

    def stamp_credit():
        invoke_review_paid_stamp(invocation.dispatch_stamp, require_current=lambda:
            require_fresh_credit_review_controls(invocation, launch_source, request, before_stamp=True,
                                                 may_wait=not callable(invocation.dispatch_stamp)))

    def prepare_claim_create():
        credit_controls(recheck_consent=True)
        stamp_credit()

    def send():  # the claimed door already has exclusive sender custody here
        entered = continuation_send_admitted(invocation, end, root, start=start, launch_source=launch_source,
                                             replay_source=replay_source, token=token, request=request,
                                             fresh_request=request if first and (fresh_credit or request.get("access") == "full") else None,
                                             prepare_claim_create=prepare_claim_create if fresh_credit and claimed else None)
        if fresh_credit and not claimed:
            credit_controls()
        return (submit_first if entered and submit_first is not None else submit)()

    continuing = continuation_send(invocation)
    entered = None  # the transport worker waits for the durable mark
    launch = checked_start(root, task_id, token, send, first=first, claimed=True, defer_review_arm=True, ordinary=sender) if claimed else None

    @contextmanager
    def admit(*, wait=True):
        nonlocal entered
        try:
            if launch is not None:  # also used by admitted_again for issue and create
                with launch.admission(wait=wait):
                    yield
            elif continuing:
                with _continuation_submission(invocation, end, root, token, request, launch_source, replay_source) as first_handoff:
                    yield
                entered = first_handoff
            else:
                if "creditApproval" in request:
                    require_review_credit(request)
                    if fresh_credit:
                        stamp_credit()
                if start is not None:
                    _require_reissue_open(root, token)
                yield
        except PhysicalDispatchInterrupted as exc:
            if exc.control_reason == "cancelled":
                require_review_start_current(launch_source, continuing=continuing, replay_source=replay_source, interrupted=True)
            raise

    if launch is not None:
        return CheckedSubmission(launch.function, admit, defer_review_arm=True)
    if not continuing:
        return CheckedSubmission(armed(root, token, task_id, send, first=False), admit)

    def send_entered():
        if entered is None:
            raise _route_unavailable("the continuation handoff failed; nothing was POSTed",
                                     code="review_continuation_handoff_unrecorded")
        require_review_start_current(launch_source, continuing=True, replay_source=replay_source)
        _refuse_past(end)
        note_send(getattr(invocation, "continuation_sends", None), invocation.operation_id, entered)
        return (submit_first if entered and submit_first is not None else submit)()

    return CheckedSubmission(send_entered, admit)


def _require_reissue_open(root, token):
    """Send no recorded start again that its first sender closed without a run. Read after this reissue's own request row,
    which from then on keeps such a closure out (``delegate_unsent_start.unsent_admits``)."""
    from ouroboros.delegate_custody import invocation_record
    from ouroboros.delegate_resume import UNREADABLE

    try:
        closed = (invocation_record(root, token) or {}).get("state") == "failed_definite"
    except Exception as exc:
        raise _route_unavailable(f"the recorded review start could not be read again ({exc}); nothing was re-sent",
                                 code=UNREADABLE) from exc
    if closed:
        raise _route_unavailable("the recorded review start closed without a run before this reissue; nothing was "
                                 "re-sent", code="review_custody_lost")


def send_review_start(gateway, thread_id, request, token, recovering):
    """Project the recorded start at the real gateway, including a thread's own wire shape."""
    if thread_id is not None:
        from ouroboros.review_thread_continuity import start_review_thread_turn

        return start_review_thread_turn(gateway, thread_id, request, idempotency_key=token)
    remote_replay = recovering and getattr(gateway, "stages_workspace", False)
    return gateway.start_run(request, idempotency_key=token, **({"recovering": True} if remote_replay else {}))


def review_start_after_refusal(root, gateway, token, error, *, claimed, delivery_facts, request):
    """Consume an exact claim read through the recovery binder, never through the fresh STARTED writer."""
    from ouroboros.delegate_accepted import accepted_after_refusal
    from ouroboros.execution_domain import run_store_matches

    located = getattr(error, "claim_lookup", None)
    if claimed and located is None:
        raise error  # no second lookup, or fallback to the old start protocol
    measured = None
    if claimed and delivery_facts.get("first_send_basis") == "remote_http_body":
        measured = {key: delivery_facts[key] for key in ("first_send_basis", "first_send_chars", "first_send_bytes", "input_limit")
                    if key in delivery_facts}
    held, read = accepted_after_refusal(root, gateway, token, error, bound=claimed, source_observation=measured)
    error.accepted_start_lookup = read
    if claimed and (held is None or not run_store_matches(gateway, held) or read.get("reason") == "start_state_not_recorded"):
        raise _route_unavailable("The engine accepted this review start, but its local binding is unconfirmed. "
                                 "The original start remains pending; nothing was re-sent.", code="accepted_start_unbound",
                                 engine_claim="accepted", accepted_start_lookup=read) from error
    if held is None:
        keep_unbound_credit_start(request, error)
        raise error
    handle = {"runId": held.run_id}
    if located is not None and held.run_id == located.run_id:
        handle["turnId"] = (located.facts or {}).get("turnId")
    return held, handle


def refuse_budget_pausing_send(invocation: Any, task_id: str, end: Optional[float] = None,
                               root: Any = None, *, final_claim: bool = False) -> None:
    """Observation-only while the owning task pauses (#1196): a fresh start AND a pending-invocation replay are both a
    new POST, so neither is sent while ``task_id`` (a selected continuation's deciding task) enters an exact budget
    pause; the row stays pending. A selected continuation meets its other refusals first (``_continuation_ended``)
    and is held for Resume only while its START is durably never handed off (``never_handed_off``)."""
    from ouroboros.budget_pause import dispatch_fenced

    if not dispatch_fenced(task_id):
        return
    if not final_claim and continuation_send(invocation):
        _continuation_ended(invocation, end)
    raise _route_unavailable("the owning task is entering an exact pause; no delegated review is started or "
                             "re-posted while it pauses", code="budget_pausing_no_send",
                             held_before_send=not final_claim and never_handed_off(root, invocation))


def _start_token(invocation: Any) -> str:
    return str((getattr(invocation, "retry_state", None) or {}).get("pending_invocation_id") or "")


def never_handed_off(root: Any, invocation: Any) -> bool:
    """Only an explicit unsent fact on this continuation's pending START proves it was never handed off.

    An unreadable record, an older row without that fact or an entered handoff proves nothing.
    """
    from ouroboros.delegate_invocation import start_is_unsent
    from ouroboros.delegate_custody import invocation_record

    token = _start_token(invocation)
    if root is None or not token or not continuation_send(invocation):
        return False
    try:
        record = invocation_record(root, token) or {}
    except Exception:  # an unread record is no proof
        return False
    return start_is_unsent(record)


def review_start_failure(exc, root, invocation, end, *, recovering, claimed, attempted, run_id, unrequested=False, reserved=False):
    from ouroboros.delegate_resume import StartHeld
    from ouroboros.owner_pause import OwnerPauseRefused

    unknown = claimed and not run_id and (attempted or isinstance(exc, StartHeld))
    fate = getattr(exc, "engine_claim", "") or ("unknown" if unknown else "")
    # Only the sender's confirmed closure supersedes a provisional hold or lookup, even after START_HANDOFF.
    if fate == "unsent" and (refusal := getattr(exc, "if_unsent", None)):
        exc = review_claim_failure(*refusal, None)
    elif isinstance(exc, OwnerPauseRefused) and not run_id and (claimed or not attempted):
        if isinstance(exc, StartHeld) or fate == "unsent":
            reason = "Pause prevented this review start. Nothing was sent." if exc.held else str(exc)
            wrapped = _route_unavailable(reason, code=getattr(exc, "code", "") or str(exc))
        else:
            wrapped = paused_review_launch(exc, root, invocation, end, recovering=recovering or bool(fate))
        wrapped.engine_claim, wrapped.claim_resolution = fate, getattr(exc, "claim_resolution", None)
        exc = wrapped
    if reserved and not run_id and not getattr(exc, "held_before_send", False):
        exc.engine_claim = fate = fate or "unknown"  # Only the claim owner can close this reservation.
        if (not attempted and fate == "unknown" and getattr(exc, "code", "") == REVIEW_START_LOOKUP_ONLY
                and (token := _start_token(invocation))):
            invocation.retry_state["unposted_reservation"] = token
    if attempted:
        exc.delegated_start_attempted = True
    if unrequested:  # fresh preparation only: no paid stamp or START_REQUESTED write
        exc.delegated_start_unrequested = True
    return exc, fate


def paused_review_launch(exc, root, invocation, end, *, recovering):
    """Pause at registration or launch leaves any earlier handoff open for lookup.
    Only a proven unsent continuation passing the other controls may send after Resume."""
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
                              *, handoff: Any = None, hold: Optional[ExitStack] = None, end: Optional[float] = None) -> None:
    """Restore the exact isolated reader before a new handoff, including legacy replay; an accepted run skips it.

    Keep the checkout under the deciding task (or the recorded decider), written no later than ``end``. An isolated
    START without a restore mapping refuses. Restore locks may follow local admission, never transport; preparation
    does not bar Pause."""
    if run_id or not continuation_send(invocation):
        return
    from ouroboros.review_continuation import RESTORE_KEY
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.tools.review_subject import is_wave_checkout, readonly_scope_root, restore_released_subject
    from ouroboros.tools.shell_process import CommandStopped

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
        watch = review_copy_watch(invocation, author, data_root, end=end)
        restore_released_subject(data_root, {**mapping, "owner_task": getattr(author, "task_id", "") or mapping.get("owner_task")},
                                 record_task=str(saved.get("task_id") or ""), handoff=handoff, hold=hold, watch=watch)
    except ReviewRouteUnavailable:
        raise
    except CommandStopped as exc:
        raise watch.refusal() from exc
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
        raise _route_unavailable(f"{exc}; nothing was POSTed now, {effect}", held_before_send=unsent,
                                 if_unsent=("review_subject_unavailable", f"{exc}. This review start was never sent."),
                                 code="review_subject_unavailable" if unsent else REVIEW_START_LOOKUP_ONLY) from exc


def continuation_generation_end(invocation: Any, record: Optional[dict], run_id: str, *, reservation=None) -> Optional[float]:
    """Project the original generation end saved by ``review_continuation._start_requested`` onto this process's
    monotonic clock. Never rebase on the START timestamp or spend settlement time on generation. A bound run
    can still be collected. Only the selected first sender can close an expired reservation before preparation."""
    from ouroboros import review_custody
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.delegate_engine_claims import armed
    from ouroboros.delegate_resume import StartHeld

    closes = parse_deadline_ts(str((record or {}).get("generation_end_at") or ""))
    if not continuation_send(invocation) or closes is None:
        return None
    end = time.monotonic() + (closes - review_custody.utc_now()).total_seconds()
    if not run_id and end <= time.monotonic():
        if reservation is None:
            raise continuation_window_ended()
        try:
            armed(*reservation, _refuse_past, first=False, required=True)(end)
        except StartHeld as exc:
            exc.engine_claim = "unknown"  # no lease or no longer our slot: leave the sender's start alone
            raise
    return end


def continuation_send_admitted(invocation: Any, end: Optional[float], root: Any = None, *, start: Any = None,
                               launch_source: Any = None, replay_source: Any = None, token: str = "", request=None,
                               fresh_request=None, prepare_claim_create=None) -> bool:
    """Record a continuation handoff under its reader hold; only claim create entry can price that handoff."""
    from functools import partial

    from ouroboros.delegate_engine_claims import before_create
    from ouroboros.gateways.claudexor_start_claims import routed
    from ouroboros.review_price import note_send

    token = token or _start_token(invocation)
    continuing, claimed = continuation_send(invocation), routed(token) is not None
    first = False
    if continuing and root is not None and token:
        with _continuation_submission(invocation, end, root, token, request, launch_source, replay_source,
                                      claimed=claimed) as first:
            pass
    else:
        _check_review_send(invocation, end, root, start, launch_source, replay_source, continuing)
    note = (partial(note_send, getattr(invocation, "continuation_sends", None), invocation.operation_id, first)
            if continuing or getattr(invocation, "reconcile_only", False) else None)
    if claimed:
        check = partial(_check_review_send, invocation, end, root, start, launch_source, replay_source,
                        continuing, claim_egress=True)
        gates = {}
        if getattr(launch_source, "task_id", ""):
            gates["before_issue"] = partial(require_review_start_current, launch_source, continuing=continuing,
                                             replay_source=replay_source)
        if fresh_request is not None or continuing or "before_issue" in gates:
            gates["before_arm"] = partial(_review_claim_create_controls, invocation, launch_source, end, fresh_request, replay_source)
        if continuing or prepare_claim_create is not None:
            def check_payment():  # after trust and outside launch locks, on every create admission
                if "creditApproval" in (request or {}):
                    require_review_credit(request)
                else:
                    _continuation_ended(invocation, end)

            gates.update(prepare_create=prepare_claim_create, check_payment=check_payment)
        before_create(token, check, on_create=note, **gates)
    else:
        require_review_start_current(launch_source, continuing=continuing, replay_source=replay_source)
        if note is not None:
            note()
    return first


def require_review_credit(request, *, first_handoff=False, retained_gateway=None):
    """Keep a local refusal on the review's custody rails, not the engine's failed-POST path."""
    from ouroboros.claudexor_credit_dispatch import require_paid_dispatch
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        require_paid_dispatch(request, retained_gateway=retained_gateway)
    except ClaudexorUnavailable as exc:
        raise _route_unavailable(str(exc), code=exc.code, held_before_send=first_handoff) from exc


def pin_credit_review_launch(gateway, route, launch_source):
    """Observe the deciding generation before slow credit health and grant reads; hold no lock during either."""
    from ouroboros.claudexor_credit_dispatch import native_credit_route
    from ouroboros.owner_pause import remember_review_launch_fence

    if native_credit_route(route.route_id, gateway):
        remember_review_launch_fence(launch_source)


def keep_unbound_credit_start(request, exc):
    """A failed create with frozen credit approval and no bound run remains observable, never replayable."""
    if "creditApproval" in request:
        raise _route_unavailable(f"This credit-approved start remains unconfirmed after {exc.code}: {exc}. "
                                 "Only its recorded key can be looked up.", code=REVIEW_START_LOOKUP_ONLY) from exc


def _review_start_clock(invocation, end=None, fresh_request=None):
    from ouroboros.config import get_finalization_grace_sec
    from ouroboros.deadline_utils import owner_deadline_exhausted
    from ouroboros.review_execution import _deadline_exhausted_error
    from ouroboros.review_session_preparation import fresh_review_seconds

    if owner_deadline_exhausted(deadline_at=invocation.owner_deadline_at, reserve_sec=get_finalization_grace_sec()):
        raise _deadline_exhausted_error()
    if fresh_request is not None:
        fresh_review_seconds(frozen=fresh_request.get("maxSeconds") if "creditApproval" in fresh_request else None)
    _refuse_past(end)


def _review_claim_create_controls(invocation, launch_source, end, fresh_request, replay_source=None):
    """Under final launch admission: read local controls without waiting, then check the clocks before arm."""
    require_review_start_current(launch_source, continuing=continuation_send(invocation), replay_source=replay_source,
                                 propagate_busy=True)
    refuse_budget_pausing_send(invocation, launch_source.task_id, final_claim=True)
    _review_start_clock(invocation, end, fresh_request)


def require_fresh_credit_review_controls(invocation, launch_source, request, *, before_stamp=False, may_wait=False,
                                         retained_gateway=None):
    """Strictly re-read local controls; only callers outside all admission locks may wait for the store."""
    from ouroboros.config import get_finalization_grace_sec
    from ouroboros.deadline_utils import dispatch_window_remaining_sec
    from ouroboros.owner_pause import _validate_launch
    from ouroboros.review_session_preparation import first_start_remaining
    from ouroboros.store import acquisition_budget

    read_wait = 0.0
    if may_wait:
        from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

        owner_left = dispatch_window_remaining_sec(deadline_at=invocation.owner_deadline_at,
                                                   reserve_sec=get_finalization_grace_sec())
        read_wait = max(0.0, min(left for left in (ACQUISITION_SLICE_SEC, owner_left, first_start_remaining())
                                 if left is not None))

    with acquisition_budget(float(read_wait)):
        require_review_start_current(launch_source)
        if before_stamp:
            # This probe does not arm the episode. The launcher still serializes the actual handoff with Pause.
            _validate_launch(launch_source)
    refuse_budget_pausing_send(invocation, launch_source.task_id)
    _review_start_clock(invocation, fresh_request=request)
    if may_wait and not before_stamp:
        # The earlier money result may predate the read's wait. A zero lock wait does not bound the money query itself.
        with acquisition_budget(0):
            require_review_credit(request, retained_gateway=retained_gateway)
            require_review_start_current(launch_source)
        refuse_budget_pausing_send(invocation, launch_source.task_id)
        _review_start_clock(invocation, fresh_request=request)


def _check_review_send(invocation, end, root, start, launch_source, replay_source, continuing, *, claim_egress=False):
    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.review_operation import current_review_operation, operation_stop_state

    require_replay_author(replay_source)
    if claim_egress:
        operation = current_review_operation()
        if operation is not None and (operation.control() or operation_stop_state(operation.result_root, operation.task_id)
                                      in {"panic", "cancelled", "owner_restart", "unknown"}):
            raise _route_unavailable("The owning task no longer admits this review start.", code="review_claim_author_fenced")
        refuse_budget_pausing_send(invocation, launch_source.task_id, end, root)
        _review_start_clock(invocation)
    if continuing:
        _continuation_ended(invocation, end)  # never a hold: Stop, unknown control, window, budget
        operation = current_review_operation()
        author = operation.continuation_author if operation is not None else None
        if author is not None and (operation.continuation_pause_seen or dispatch_fenced(author.task_id)):
            held = never_handed_off(root, invocation)
            raise _route_unavailable("The deciding task's Pause holds this continuation until Resume." if held else
                                     "The deciding task's Pause blocked this continuation.",
                                     code="review_continuation_author_paused", held_before_send=held)
    prepare_live_review_reader(invocation, root, start, launch_source)


@contextmanager
def _continuation_submission(invocation, end, root, token, request, launch_source, replay_source, *, claimed=False):
    """Hold the restored reader until the exact local handoff. No checkout/actor lock spans engine I/O."""
    from ouroboros.delegate_custody import START_HANDOFF, actor_decision_lock, emit, invocation_record
    from ouroboros.delegate_custody_current import defer_outbox
    from ouroboros.delegate_engine_claims import first_handoff, note_handoff, opted_in
    from ouroboros.delegate_invocation import CLAIM_SENDER, start_is_unsent
    from ouroboros.owner_pause import remember_review_launch_fence
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_operation import controller_identity

    owner_task = str(invocation.task_id or "")
    record = invocation_record(root, token) or {}
    body = record.get("request") if request is None else request
    if record.get("state") != "pending" or record.get("request") != body:
        raise ReviewRouteUnavailable("the continuation's exact START is no longer pending; nothing was POSTed",
                                     code="review_continuation_handoff_unknown")
    credit = "creditApproval" in (body or {})
    if launch_source is not None:
        remember_review_launch_fence(launch_source)
    with defer_outbox(), ExitStack() as hold:
        prepare_continuation_send(invocation, root, record, "", hold=hold, end=end)
        if launch_source is not None:
            prepare_live_review_reader(invocation, root, record, launch_source)
        credit_refusal = None
        if credit and start_is_unsent(record):
            try:
                # The payer's rolling allowance may require a window read. Never do it under the actor lock.
                require_review_credit(body, first_handoff=True)
            except ReviewRouteUnavailable as exc:
                credit_refusal = exc
        try:
            if owner_task:
                hold.enter_context(actor_decision_lock(root, owner_task))
            current = invocation_record(root, token) or {}
        except Exception as exc:
            raise ReviewRouteUnavailable(f"the continuation's handoff could not be serialized ({exc}); nothing was "
                                         "POSTed", code="review_continuation_handoff_unrecorded") from exc
        unsent = start_is_unsent(current)
        first_only = claimed or credit or getattr(invocation, "first_send_only", False)
        if (current.get("state") != "pending" or current.get("request") != body or current.get("resume_decisions")
                or (request is not None and opted_in(current) != claimed)
                or (claimed and not first_handoff(current)) or (first_only and not unsent)):
            raise ReviewRouteUnavailable("this continuation's recorded start is no longer eligible (a first send must be "
                                         "proven unsent); nothing was re-posted", code=REVIEW_START_LOOKUP_ONLY if credit else "review_continuation_handoff_unknown")
        _check_review_send(invocation, end, root, None, launch_source, replay_source, True)
        if credit_refusal is not None:
            raise credit_refusal
        yield unsent
        # On exit the launch wait is over; a refused handoff must still be durably unsent.
        require_review_start_current(launch_source, continuing=True, replay_source=replay_source)
        _refuse_past(end)
        sender = {CLAIM_SENDER: controller_identity()} if claimed else {}
        if not emit(root, START_HANDOFF, {"invocation_id": token, "task_id": owner_task, **sender}):
            raise ReviewRouteUnavailable("this continuation's handoff could not be recorded; nothing was POSTed",
                                         code="review_continuation_handoff_unrecorded")
        note_handoff(root, token, owner_task, sender.get(CLAIM_SENDER))


def _continuation_ended(invocation: Any, end: Optional[float]) -> None:
    """The refusals no pause turns into a hold, in order: the deciding task's Stop or unreadable control, the known
    spend at a budget fence, the original window closed."""
    from types import SimpleNamespace

    from ouroboros.review_custody import review_retry_cancelled
    from ouroboros.review_operation import current_review_operation
    from ouroboros.tools.review_helpers import review_wave_budget_gate

    operation = current_review_operation()
    author = operation.continuation_author if operation is not None else None
    if author is not None and (operation.control() or operation.control_state == "unknown"
                               or review_retry_cancelled(author)):
        raise _route_unavailable("The deciding task no longer admits this continuation's send.",
                                 code="review_continuation_author_fenced")
    admission = review_wave_budget_gate(  # a continuation's seat is a session seat: counted as one, never priced
        SimpleNamespace(task_id=invocation.task_id), surface=invocation.surface, models=[], prompt_chars=[],
        session_slots=1, extra={"continuation": True, "at_send": True, "seats": [invocation.slot_id]})
    if admission is not None:
        raise continuation_budget_refusal(admission)
    _refuse_past(end)


def _refuse_past(end: Optional[float]) -> None:
    if end is not None and end <= time.monotonic():
        raise continuation_window_ended()


def collect_session_output(root, gateway, entry, detail, *, binding, timeout_sec, halt=lambda: None):
    """``(text, earlier, failure)`` of a terminal run's live read. A gap a later read may still fill keeps its retry; a
    stop, or a final nothing can read whole, returns the failure whose receipt keeps the words or that gap. This read
    never ends the use of the run's registration: the saved receipt does (``delegate_registration_policy.review_use``)."""
    from ouroboros.delegate_custody_usage import summary_of
    from ouroboros.delegate_output import terminal_answer_identity

    if (summary := summary_of(detail)).get("state") != "succeeded":
        return "", {}, stopped_review_failure(gateway, entry.run_id, detail, summary, store=getattr(entry, "daemon_store_id", ""))
    try:
        text, earlier = full_session_answer(gateway, entry.run_id, detail, checkpoint=(root, entry, binding),
                                            timeout_sec=timeout_sec, halt=halt)
    except RuntimeError as exc:
        if getattr(exc, "final_retry", None) != "changed_input":
            raise
        exc.review_partial_output_gap = f"{type(exc).__name__}: {exc}"  # ends the read and its token, never a verdict
        return "", {}, exc
    if text and earlier.get("retry") == "transient":
        earlier["terminal_answer_identity"] = terminal_answer_identity(detail, entry.run_id)
    return text, earlier, None


def full_session_text(gateway: Any, run_id: str, detail: Dict[str, Any], *, checkpoint: Optional[tuple] = None, store: str = "") -> str:
    return full_session_answer(gateway, run_id, detail, checkpoint=checkpoint, store=store)[0]


def full_session_answer(gateway: Any, run_id: str, detail: Dict[str, Any], *, checkpoint: Optional[tuple] = None, store: str = "",
                        timeout_sec: Optional[float] = None, earlier_on_record: Optional[dict] = None,
                        final_read: Optional[tuple] = None, checkpoint_owed: Optional[tuple] = None, halt: Any = lambda: None) -> tuple:
    """Return the verified whole final (D7) and earlier evidence, never a vote from a preview or an earlier report.
    A bound ``checkpoint`` (root, entry, binding) saves masked whole answers and the earlier lookup before judgment
    (``_checkpoint_session_answer``); no binding means no save. A summary can replace missing output, never a checkpoint.
    An unreadable final raises with ``final_retry`` unless permanently lost beside an attested or still owed earlier
    report. Even plans and reports then get no final text. ``earlier`` records ``official_final_unavailable`` and
    ``official_final_retry``. Reuse ``earlier_on_record`` (even a gap) and any accompanying ``final_read``.
    ``poll_bound`` limits optional lookups against ``timeout_sec``. After each read a raising ``halt`` ends all work.
    ``checkpoint_owed`` keeps one half while the other may still arrive, for explicit and background collection alike."""
    from ouroboros.delegate_output import _resolve_full_primary_output, resolve_terminal_primary
    from ouroboros.delegate_progress import poll_bound
    from ouroboros.review_verdict_extraction import pairs_with_final

    store = store or getattr((checkpoint or checkpoint_owed or (None, None))[1], "daemon_store_id", "")
    if earlier_on_record is None:
        primary, full_ok, disclosure = resolve_terminal_primary(
            gateway, run_id, detail, expected_store=store, timeout_sec=None if timeout_sec is None else poll_bound(timeout_sec), halt=halt)
        earlier = session_earlier_evidence(primary)
    else:
        primary, full_ok, disclosure = final_read or _resolve_full_primary_output(
            gateway, run_id, terminal_primary(detail), check="prefix", expected_store=store)
        earlier = {key: value for key, value in earlier_on_record.items() if not key.startswith("official_final_")}
    halt()
    answer = complete_session_primary_text(primary)
    paired = pairs_with_final(earlier)
    final_retry = str((disclosure or {}).get("retry") or "changed_input") if not full_ok else ""
    if not full_ok or (paired and not answer):
        earlier = {**earlier, "official_final_unavailable": ((disclosure or {}).get("reason") or "artifact_unavailable")
                   if not full_ok else "malformed_primary_output", "official_final_retry": final_retry or "changed_input"}
    if checkpoint is None and "transient" in (full_ok and answer and earlier.get("retry"), earlier.get("text") and final_retry):
        checkpoint = checkpoint_owed
    if checkpoint and checkpoint[2] and (answer or earlier.get("text")):
        _checkpoint_session_answer(*checkpoint, detail, answer, delivered_answer(primary, answer) if answer else None,
                                   earlier=earlier, delivered_earlier=delivered_answer(
                                       primary["earlierAssistantOutput"], earlier["text"]) if earlier.get("text") else None)
    if not full_ok and (final_retry == "transient" or not paired):
        refusal = RuntimeError(
            f"delegated review session {run_id} produced a truncated primary "
            f"output whose full artifact could not be matched to the size or the "
            f"preview the run reported ({(disclosure or {}).get('reason')}); a "
            "verdict is never read from a preview"
        )
        refusal.final_retry = final_retry
        refusal.final_gap = earlier
        raise refusal
    if paired:
        return answer if full_ok else "", earlier
    text = str(primary.get("text") or "") if isinstance(primary, dict) else "" if primary is None else str(primary)
    if not text.strip() and not earlier:
        final_summary = detail.get("finalSummary")
        text = final_summary if isinstance(final_summary, str) else ""
    return text, earlier


def collected_session_answer(root, gateway, request, slot, operation_id, run_id, invocation, detail, wait, timeout_sec, store="", halt=lambda: None):
    """Return the final, earlier evidence, framing and checkpoint digest, or None while a pinned read is owed.
    Keep the verified half and retry only the other against the same terminal; ask halt between reads.
    A Plan final kept by this host needs no gateway. Its checkpoint's earlier evidence stands, including {} for
    confirmed absence. Without a recorded lookup, name the transport gap instead of claiming absence."""
    from types import SimpleNamespace

    from ouroboros.delegate_output import _resolve_full_primary_output, earlier_output_read, terminal_answer_identity
    from ouroboros.review_verdict_extraction import successful_ask_answer

    binding, digest, owed, witness = owed_session_read(root, request, slot, operation_id, run_id, invocation, wait)
    if witness and witness != terminal_answer_identity(detail, run_id):
        return None
    owed = "" if gateway is None else owed
    look = dict(timeout_sec=timeout_sec, expected_store=store, halt=halt)
    retried = session_earlier_evidence(earlier_output_read(gateway, run_id, detail, **look, owed=True)) if owed == "earlier" else None
    final = (_resolve_full_primary_output(gateway, run_id, terminal_primary(detail), check="prefix", expected_store=store)
             if owed == "final" else None)
    if (retried or {}).get("retry") == "transient" or (final and not final[1] and (final[2] or {}).get("retry") == "transient"):
        return None
    checkpoint = read_session_answer_checkpoint(root, binding, manifest_sha256=digest)
    if checkpoint is not None and (checkpoint["run_id"], checkpoint["invocation_id"]) != (run_id, invocation.get("invocation_id")):
        raise ValueError("session answer checkpoint belongs to another invocation")
    if not witness and checkpoint and (stamp := checkpoint["terminal_answer_identity"]) and stamp != terminal_answer_identity(detail, run_id):
        return None  # an explicit read has no pinned wait; do not pair an earlier report with another completion
    recorded = (checkpoint or {}).get("earlier_assistant_output")
    if gateway is None:
        earlier = ({key: value for key, value in recorded.items() if not key.startswith("official_final_")}
                   if isinstance(recorded, dict) else {"unknown": "no_transport", "retry": "transient"})
        return complete_session_primary_text(terminal_primary(detail)), earlier, bool(successful_ask_answer(detail, run_id)), digest
    recorded = recorded if isinstance(recorded, dict) and recorded.get("retry") != "transient" else retried
    if checkpoint is not None and checkpoint["text"]:
        earlier = recorded if recorded is not None else session_earlier_evidence(
            earlier_output_read(gateway, run_id, detail, **look, owed="earlier_assistant_output" in checkpoint))
        return checkpoint_verdict_input(root, gateway, run_id, detail, checkpoint, earlier, digest, store, timeout_sec)
    # The caller verified this exact START and the run's admitting store before reading its terminal detail.
    entry = SimpleNamespace(task_id=invocation.get("task_id"), invocation_id=invocation.get("invocation_id"), run_id=run_id)
    checkpoint_owed = (root, entry, binding) if checkpoint is None and invocation.get("run_id") == run_id else None
    try:
        text, earlier = full_session_answer(gateway, run_id, detail, timeout_sec=timeout_sec, earlier_on_record=recorded, store=store,
                                            final_read=final, checkpoint_owed=checkpoint_owed, halt=halt)
    except RuntimeError as exc:
        if getattr(exc, "final_retry", "") == "transient":  # beside the checkpoint's whole earlier answer
            owe_session_read(wait, "final", digest, run_id, invocation)
        elif getattr(exc, "final_retry", "") == "changed_input":
            return "", exc.final_gap, False, digest  # a permanent gap, not an endlessly pending collection
        raise
    if wait is not None and not digest and checkpoint_owed and text and earlier.get("retry") == "transient":  # a wait holds the pin
        try:
            pinned = read_session_answer_checkpoint(root, binding, manifest_only=True, require_final=True)
            digest = (pinned or {}).get("manifest_sha256", "")
        except (OSError, ValueError, RuntimeError):
            log.debug("The fetched final was read but its checkpoint could not be pinned: %s", run_id, exc_info=True)
    return text, earlier, bool(text and successful_ask_answer(detail, run_id)), digest


def _checkpoint_session_answer(root: Any, entry: Any, binding: Optional[dict], detail: dict, text: str,
                               delivered: Optional[Dict[str, Any]], *, earlier: Optional[dict] = None,
                               delivered_earlier: Optional[Dict[str, Any]] = None) -> None:
    """Persist this run's full answers, not a completed review producer outcome, with what the look for its earlier
    answer found (``{}`` when it found none; a checkpoint kept before that look existed has no such key, which proves
    nothing about it). The stored payload is masked (no raw copy), so the manifest binds each delivery's identity and
    check first (``read_session_answer_checkpoint``). A final that can never be read whole is kept as its gap beside the
    earlier answer (``text`` empty, ``earlier`` naming ``official_final_unavailable``)."""
    from ouroboros.delegate_custody_usage import run_names, summary_of
    from ouroboros.delegate_output import terminal_answer_identity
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
        persist_call(root, task_id=entry.task_id, call_id=f"{binding['operation_id']}_{SESSION_ANSWER_CHECKPOINT}",
                     call_type=SESSION_ANSWER_CHECKPOINT, keep_raw=False,
                     manifest={"review_operation_binding": binding, "verified_answer": delivered,
                               "terminal_answer_identity": terminal_answer_identity(detail, entry.run_id),
                               **({"verified_earlier": delivered_earlier} if delivered_earlier else {})},
                     payload={"run_id": entry.run_id, "invocation_id": entry.invocation_id, "text": text,
                              "earlier_assistant_output": dict(earlier or {}),  # the look ran; ``{}`` found none
                              **({"ask_answer_framed": True} if text and successful_ask_answer(detail, entry.run_id) else {}),
                              "conformance_passed": str(summary.get("outputConformance") or "").strip().lower() == "passed"})
    except Exception:
        log.warning("Original review session answer could not be retained: %s", entry.run_id, exc_info=True)


def stopped_review_failure(gateway: Any, run_id: str, detail: Dict[str, Any], summary: Dict[str, Any], *, store: str = "") -> Any:
    """The typed failure of a run that did not succeed, with its stop facts and whole partial output.

    ``failure_details`` keeps the engine's own failure plus ``resumable`` and ``outcomeFacts`` (what an
    explicit continuation is offered from); ``review_partial_output`` is the run's complete primary
    output when it is readable: retained evidence, never parsed into a verdict. Otherwise its gap is named, and
    ``review_partial_output_retry`` says whether a later read may still fill it (``transient``)."""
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
        failure.review_partial_output = full_session_text(gateway, run_id, detail, store=store)
    except Exception as exc:  # an unreadable output is a named gap beside the typed failure
        failure.review_partial_output_gap = f"{type(exc).__name__}: {exc}"
        failure.review_partial_output_retry = str(getattr(exc, "final_retry", "") or "")
    return failure


def reread_stopped_output(root: Any, outcome: Dict[str, Any], *, wait: Optional[Dict[str, Any]] = None,
                          stop: Any = None) -> Dict[str, Any]:
    """Save the stopped seat's outstanding read under its own binding before showing it (#3813 C3). After a crash,
    reuse the saved words: registration may be gone. An outcome without an operation is only read."""
    from ouroboros.review_seat_outcome import keep_stopped_output, read_stopped_output

    binding = outcome.get("recovery_binding") or {}
    if not binding.get("operation_id"):
        return _engine_stopped_output(root, outcome, wait=wait, stop=stop)
    return (read_stopped_output(root, binding)
            or keep_stopped_output(root, binding, _engine_stopped_output(root, outcome, wait=wait, stop=stop), stop=stop))


def _engine_stopped_output(root: Any, outcome: Dict[str, Any], *, wait: Optional[Dict[str, Any]] = None,
                           stop: Any = None) -> Dict[str, Any]:
    """Read a stopped run's whole partial output after a transient gap, as in ``review_operation._attach_only_run``.
    Use the engine bound to the receipt's START and only that run or its proven legacy successor. No send, start,
    retry or write. A verified ``wait`` saves rereading the START body. Check ``stop`` between run and artifact;
    Stop raises. Return masked ``partial_output`` or a permanent gap (missing or unproven run, no stop). Raise
    ``OSError`` if a later read may still succeed."""
    from ouroboros import delegate_custody as custody, delegate_invocation, review_pause
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.delegate_collection import complete_terminal_facts
    from ouroboros.delegate_custody_current import run as custody_run
    from ouroboros.execution_domain import run_gateway
    from ouroboros.review_operation import _OBSERVE_TIMEOUT_SEC
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_seat_outcome import stopped_partial

    actor = ReviewActorRecord(slot_id=str(outcome.get("slot_id") or ""), model="", status="error",
                              failure_code=str(outcome.get("failure_code") or ""),
                              usage={"review_run_state": "failed"})  # only its masked ``partial_output`` is returned

    def told(words="", gap=""):
        gap = gap or ("" if str(words or "").strip() else "its stopped run left no output")
        stopped_partial(actor, {"session_transcript": words, "session_transcript_gap": gap})
        return actor.usage["partial_output"]

    token = str((outcome.get("recovery_binding") or {}).get("pending_invocation_id") or "")
    invocation = (delegate_invocation.read_review_invocation(root, str(outcome.get("operation_id") or ""),
                                                             str(outcome.get("slot_id") or ""), token,
                                                             {} if wait is None else wait) or {}) if token else {}
    if not invocation.get("run_id") or invocation.get("operation_id") != outcome.get("operation_id"):
        return told(gap="its receipt names no started run of its own")
    run_id = str((outcome.get("usage") or {}).get("delegated_run_id") or "") or str(invocation["run_id"])
    try:  # a legacy Continue's successor, proven under this start as collection proves it
        if run_id != invocation["run_id"] and not review_continuation_descends_from(root, run_id, invocation,
                                                                                     retry_unavailable=True):
            return told(gap="its receipt names a run its own start does not prove")
        bound = custody_run(root, run_id) if run_id != invocation["run_id"] else None
    except Exception as exc:
        raise OSError(f"run {run_id}: its custody does not read now ({type(exc).__name__})") from exc
    invocation_id = bound.invocation_id if bound is not None else invocation["invocation_id"]
    try:
        gateway = run_gateway(invocation, lambda: read_owned_gateway(timeout_sec=_OBSERVE_TIMEOUT_SEC),
                              timeout_sec=_OBSERVE_TIMEOUT_SEC)
    except Exception as exc:
        raise OSError(f"the engine holding run {run_id} does not answer now ({type(exc).__name__})") from exc
    try:
        if (store := review_run_store(root, gateway, {**invocation, "invocation_id": invocation_id}, run_id)) is None:
            raise OSError(f"run {run_id}: its store does not answer now")
        detail = gateway.get_run(run_id, timeout_sec=_OBSERVE_TIMEOUT_SEC)
        review_pause._ask_stop(stop)
        if custody.names_another_run(detail, run_id):
            return told(gap=f"run {run_id} answers as another run")
        if not custody.is_terminal(detail):
            raise OSError(f"run {run_id}: not terminal now")
        detail = complete_terminal_facts(gateway, run_id, detail)
        summary = custody.summary_of(detail)
        if str(summary.get("state") or "") in ("", "succeeded"):
            return told(gap=f"run {run_id} did not stop")
        review_pause._ask_stop(stop)  # before the artifact read
        stopped = stopped_review_failure(gateway, run_id, detail, summary, store=store)
    except (OSError, review_pause._StopAsked):
        raise
    except Exception as exc:
        raise OSError(f"run {run_id}: its stopped output does not read now ({type(exc).__name__})") from exc
    finally:
        close_observer(gateway)
    if getattr(stopped, "review_partial_output_retry", "") == "transient":
        raise OSError(f"run {run_id}: its stopped output still does not read whole now")
    return told(getattr(stopped, "review_partial_output", ""), getattr(stopped, "review_partial_output_gap", ""))


def failed_start_seat_evidence(custody_drive: Any, task_id: str, operation_id: str, exc: BaseException,
                               checking: Dict[str, Any], invocation_id: str, *, unrequested: bool,
                               posted: bool, remote_unrun: bool = False) -> Dict[str, Any]:
    """Keep the failure, capture an observed terminal as ever, and release only this attempt's proven unused copy.

    Before START_REQUESTED, its allocation suffices. After it, the exact durable refusal and the copy's binding
    must agree. A handoff alone proves nothing; ``remote_unrun`` is this fresh start's own no-start proof
    (``remote_deadline.start_proven_unrun``).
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
    surface: str = "", slot_id: str = "", start_sent: bool = False, unsent_proof: Optional[Dict[str, Any]] = None,
    task_id: str = "", root_task_id: str = "", parent_task_id: str = "",
) -> bool:
    """Record START_FAILED; only a proven no-start may release its registration.

    An entered POST may still have created a run unless its gateway proved non-admission (``start_sent``)
    or that our client could not send it (``unsent_proof``).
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
            **({"unsent_proof": unsent_proof} if unsent_proof else {}),
            **({"registration_owed": owed} if owed is not None else {})})

    if project_id and definite_refusal:
        retired, _ = retire_unstarted(custody_drive, gateway, project_id, task_id=task_id,
                                      invocation_id=invocation_id, resolution=resolution, publish=publish)
        return retired
    publish(False, "" if definite_refusal else "start_outcome_unknown_run_may_exist")
    return False


def settle_unbound_review_start(custody: Any, custody_drive: Any, state: Dict[str, Any], invocation_id: str, *,
                                definite: bool, remote_unrun: bool, retire: Callable[..., Any], claim_fate: str = "",
                                verify_closure: bool = False,
                                **facts: Any) -> bool:
    """A review start that bound no run: ``retire`` (``_retire_orphaned_review_registration``) records its fate, then
    its pending token goes only with a proven nonstart. Fresh credit, Stop and remote refusals release it only when what
    closed its invocation is this seat's own START_FAILED (``_own_closure``): a neighbour's closure (a sweep's, another
    writer's) or an unconfirmed write keeps the token, as any unknown start. Returns that proof: the seat's copy follows it."""
    verify_closure = remote_unrun or verify_closure
    if claim_fate:
        definite = claim_fate in {"refused", "unsent"}  # the claim owner already closed it; no second START_FAILED
    else:
        try:
            retire(definite_refusal=definite, invocation_id=invocation_id, **facts)
            if verify_closure:
                definite = _own_closure(custody, custody_drive, invocation_id, facts)
        except Exception:
            definite = definite and not verify_closure  # retain the token if its remote closure was not confirmed
            log.warning("Review start cleanup failed for %s", invocation_id, exc_info=True)
    if definite:
        state.pop("pending_invocation_id", None)
        state.pop("service_gap", None)  # with its token; an unknown start keeps both
    elif invocation_id:
        state["pending_invocation_id"] = invocation_id
    return definite


def fresh_unsent_close_error(exc: BaseException, *, closed: bool) -> BaseException:
    """An unconfirmed closure retains the token in lookup-only custody, whatever kept this send from a run."""
    if closed:
        exc.delegated_start_unsent = True
    elif isinstance(exc, Exception):
        return _route_unavailable(f"{exc}; this send began no run, but the recorded start could not be confirmed "
                                  "closed. Look up the recorded key to determine its outcome.",
                                  code=REVIEW_START_LOOKUP_ONLY)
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
