"""One delegated create, admitted only by the writer that saved the engine claim (#5147).

The current invocation and its open row agree on an explicit empty slot or on the
exact saved tuple. The open row's cached request projection and forensic history
are not authority. A failed save is not permission to send, even if the same
value shows up later. Once saved, only a matching engine refusal can close the
request without a run. Lookups remain reads; settlement is noncreating but may
seal a refusal, so only the initiating sender or an admitted recovery may use it.
"""
from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from os.path import realpath
from threading import Lock
from typing import Any, Callable
from uuid import uuid4

from ouroboros.delegate_invocation import (CLAIM, CLAIM_FAILURE, CLAIM_RETURNED, CLAIM_SENDER, HANDOFF_ENTERED, HANDOFF_UNSENT,
                                           INVOCATIONS, MODE, RECEIPT, sealed_later)
from ouroboros.gateways import claudexor_start_claims as wire

log = logging.getLogger(__name__)
_TUPLE = ("claim_id", "store_id", "operation", "thread_id", "request_digest")
_CLOSED = ("refused", "turn_sealed")
_NO_HANDLE = ("accepted_unretained", "accepted_unavailable")
# A continuation's own refusals that end its recorded start: known spend at a budget fence, its window closed.
_ENDS_START = ("continuation_budget_insufficient", "continuation_window_ended")
_SUBMISSION: ContextVar = ContextVar("delegate_engine_claim_submission", default=None)
_ACTIVE: set = set()
_LOCK = Lock()


@dataclass
class _Submission:
    checks: list = field(default_factory=list)
    create_checks: list = field(default_factory=list)
    prepare_create: Callable[[], None] | None = None  # one-time work, e.g. consent and the review stamp
    check_payment: Callable[[], None] | None = None  # a fresh read before each final admission attempt
    before_issue: Callable[[], None] | None = None  # issue only, never the outcome read after create
    before_arm: Callable[[], None] | None = None  # nonwaiting controls and clocks only
    on_create: Callable[[], None] | None = None  # accounting only, after the final admission
    issue_entered: bool = False
    offered_claim: dict | None = None  # a receipt to compare on return, never a grant to create
    saved: bool = False
    failure: dict = field(default_factory=dict)
    request_event_id: str = ""  # the ordinary sender's own START_REQUESTED
    handoff_sender: dict | None = None  # only this submission's confirmed START_HANDOFF


@contextmanager
def _send_lease(root, key):
    """Serialize local send/recovery until this call leaves; foreign observers also need durable proof."""
    address = (realpath(root), key)
    with _LOCK:
        acquired = address not in _ACTIVE
        if acquired:
            _ACTIVE.add(address)
    try:
        yield "" if acquired else "engine_claim_sender_active"
    finally:
        if acquired:
            with _LOCK:
                _ACTIVE.remove(address)


def opted_in(record: Any) -> bool:
    """Any claim marker (even a damaged one) bars a plain replay."""
    return isinstance(record, dict) and (MODE in record or CLAIM in record)


def opt_in(gateway: Any) -> dict:
    """Only a fresh start selects the protocol; no global negative capability cache."""
    from ouroboros.execution_domain import is_peer_ref

    store_id = getattr(gateway, "store_identity", "")
    if (isinstance(store_id, str) and store_id and not is_peer_ref(getattr(gateway, "engine_ref", None))
            and wire.served(gateway)):
        from ouroboros.review_operation import controller_identity

        return {MODE: True, CLAIM_SENDER: controller_identity()}
    return {}


def start_claim_policy(gateway: Any, *, first: bool, record: Any = None) -> tuple[dict, bool]:
    """Return fresh START metadata and whether the caller must require the claim door.

    Replay writes no new claim metadata. A marker already seen in the recorded invocation
    requires the claim door even if a later read cannot corroborate it; ``armed`` still checks custody.
    """
    if not first:
        return {}, opted_in(record)
    fields = opt_in(gateway)
    return fields, bool(fields)


def _tuple(value: Any) -> dict | None:
    if not isinstance(value, dict) or not set(_TUPLE) <= value.keys():
        return None
    claim = {name: value[name] for name in _TUPLE}
    return claim if wire.valid_identity(claim) else None


def _recorded_store(request: dict) -> str:
    from ouroboros.execution_domain import recorded_ref

    return str(request.get("daemon_store_id") or recorded_ref(request).get("store")
               or request.get("handshake_store_id") or "")


def recorded_run_refusal(record: dict) -> dict:
    """The saved decision for the original run claim, never a transport error or an observed turn."""
    request, claim, receipt = record.get("request") or {}, _tuple(record.get(CLAIM)), record.get(RECEIPT)
    if (record.get("state") == "failed_definite" and record.get("run_id") == ""
            and request.get(MODE) is True and claim and claim["operation"] == wire.RUN
            and claim["store_id"] == _recorded_store(request) and wire.valid_closure(receipt, claim)):
        return resolution(receipt)
    return {}


def _current(txn, key: str, *, positive_only=False) -> tuple[dict, bool]:
    """The addressed invocation and whether its claim slot can govern an effect."""
    from ouroboros.delegate_invocation import bound_runs

    raw = txn.get_row(INVOCATIONS, key) or {}
    opened = txn.get_row("custody_open", f"invocation:{key}") or {}
    request, source = raw.get("request") or {}, opened.get("request") or {}
    claimed = any(opted_in(row) for row in (raw, opened, request, source))
    if not claimed:
        return raw, False
    slot = raw.get(CLAIM, ...)
    bound = bound_runs(txn, key)
    provisional = positive_only and len(bound) == 1 and _provisional_stop(next(iter(bound.values())), request, key)
    return {**raw, MODE: True, "containment_fault": opened.get("containment_fault"),
            "remote_start_phase": opened.get("remote_start_phase"),
            **({"provisional_stop": next(iter(bound))} if provisional else {})}, (
        raw.get("state") == "pending" and not raw.get("legacy_gap") and (not bound or provisional)
        and isinstance(request, dict)
        and request.get(MODE) is True and request == source and request.get("invocation_id") == key
        and bool(request.get("task_id")) and bool(_recorded_store(request))
        and (raw.get("resume_decisions") or {}) == (opened.get("resume_decisions") or {})
        and slot is not ... and slot == opened.get(CLAIM, ...) and raw.get(RECEIPT) == opened.get(RECEIPT)
        and raw.get(CLAIM_RETURNED) == opened.get(CLAIM_RETURNED)
        and (slot is None or (_tuple(slot) == slot and slot["store_id"] == _recorded_store(request)))
    )


def _provisional_stop(row, request, key):
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_stops import PANIC_STOP_UNCONFIRMED

    ref = recorded_ref(request)
    return (is_remote_ref(ref) and recorded_ref(row) == ref and row.get("task_id") == request.get("task_id")
            and row.get("invocation_id") == key and not row.get("started_ts") and not row.get("_invocation_started_ordinal")
            and (row.get("_pending_stop_binding") is True
                 or (row.get("containment_fault") or {}).get("reason") == PANIC_STOP_UNCONFIRMED))


def _read(root: Any, key: str, *, positive_only=False) -> tuple[dict, bool]:
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        return _current(txn, key, positive_only=positive_only)


def _error(code: str, words: str, fate: str = "unknown", *, resolution=None) -> Exception:
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    error = ClaudexorUnavailable(code, words)
    error.engine_claim = fate
    if resolution:
        error.claim_resolution = resolution
    return error


def first_handoff(record: dict) -> bool:
    """A recorded review choice that may still have its first handoff. `armed` rechecks the authority."""
    return record.get("handoff") == HANDOFF_UNSENT and record.get(CLAIM, ...) is None


@contextmanager
def ordinary_sender(root, key, task_id, claim_mode):
    """Hold a fresh start's sender lease from publication through executor return, even on refused admission."""
    from ouroboros.delegate_resume import StartHeld

    if not claim_mode:
        yield None, claim_mode  # legacy, replay and reserved review continuations use their existing doors
        return
    with _send_lease(root, key) as blocked:
        if blocked:
            raise StartHeld(blocked)
        state = _Submission(request_event_id=uuid4().hex)
        try:
            yield state, {**claim_mode, "event_id": state.request_event_id}
        finally:
            _record_return(root, key, task_id, state.request_event_id, claim_mode[CLAIM_SENDER], state)


def armed(root: Any, key: str, task_id: str, send, *, first: bool, required: bool = False,
          history: dict | None = None, register=None, ordinary=None):
    """Route exactly this submission to the claim door, including the final wire projection."""
    def submission(*args, **kwargs):
        from ouroboros.delegate_resume import StartHeld
        from ouroboros.review_operation import controller_identity

        if register is None and not opted_in(_start_record(root, key)[0]):
            if required:
                raise StartHeld("engine_claim_custody_unproven")
            return send(*args, **kwargs)  # older engines keep their original send/replay rules
        with (nullcontext("") if ordinary is not None else _send_lease(root, key)) as blocked:
            if blocked:
                raise StartHeld(blocked)
            if register is not None:  # a taskless producer publishes only while its sender is already active
                register()
            raw, intact = _start_record(root, key)
            reserved = ordinary is None and first_handoff(raw)
            owned = intact and (raw.get(CLAIM_SENDER) or raw["request"].get(CLAIM_SENDER)) == controller_identity()
            if ordinary is not None and owned:
                owned = not first_handoff(raw) and raw["request"].get("event_id") == ordinary.request_event_id
            if not intact or raw[CLAIM] is not None or raw.get(CLAIM_RETURNED) or not (reserved or (first and owned)):
                raise StartHeld("engine_claim_lookup_only")  # never settle another sender's claim here
            return _submit_claimed(root, key, task_id, history, raw, send, args, kwargs, ordinary)
    return submission


def _start_record(root, key):
    from ouroboros.delegate_resume import UNREADABLE, StartHeld

    try:
        return _read(root, key)
    except Exception as exc:
        raise StartHeld(UNREADABLE) from exc


def _submit_claimed(root, key, task_id, history, raw, send, args, kwargs, ordinary):
    from ouroboros.review_operation import controller_identity

    state = ordinary if ordinary is not None else _Submission()
    token = _SUBMISSION.set(((root, key, task_id), state))
    try:
        with wire.routing(key, partial(_send, root, key, task_id, state, history)):
            return send(*args, **kwargs)
    except Exception as exc:
        if (not state.issue_entered and getattr(exc, "engine_claim", "") != "unsent"
                and _close_local_unsent(root, key, raw, exc, history, state.handoff_sender)):
            exc.engine_claim = "unsent"  # only after the exact empty row closed; no legacy lookup or replay
        elif not getattr(exc, "engine_claim", ""):
            exc.engine_claim = "unknown"
        raise
    finally:
        _SUBMISSION.reset(token)
        if ordinary is None and (not first_handoff(raw) or state.handoff_sender or state.issue_entered):
            _record_return(root, key, task_id, raw["request"].get("event_id"), controller_identity(), state)


def note_handoff(root, key, task_id, sender):
    if sender and (current := _SUBMISSION.get()) and current[0] == (root, key, task_id):
        current[1].handoff_sender = sender


def _record_return(root, key, task_id, request_event_id, sender, state):
    """Publish only this sender's local return. A write gap owes that fact, not another engine call."""
    from ouroboros import custody_owed, delegate_custody as custody, store

    def publish():
        with store.acquisition_budget(0):
            raw, intact = _read(root, key)
            request = raw.get("request") or {}
            if (not intact or not request_event_id or request.get("event_id") != request_event_id
                    or request.get("task_id") != task_id or first_handoff(raw) or raw.get(CLAIM_RETURNED)
                    or (raw.get(CLAIM_SENDER) or request.get(CLAIM_SENDER)) != sender
                    or not (state.request_event_id or state.issue_entered or raw.get("remote_start_phase") == "posting"
                            or state.handoff_sender == sender == raw.get(CLAIM_SENDER) and raw.get("handoff") == HANDOFF_ENTERED)
                    or raw[CLAIM] not in (None, state.offered_claim)
                    or state.saved and raw[CLAIM] is None):
                return
            if not custody.emit(root, custody.ENGINE_CLAIM_RETURNED, {"invocation_id": key, "task_id": task_id,
                    "request_event_id": request_event_id, CLAIM: raw[CLAIM], CLAIM_RETURNED: True, CLAIM_SENDER: sender,
                    **({CLAIM_FAILURE: state.failure} if state.failure else {})}):
                raise store.StoreError("Start sender return was not published")

    for _ in range(2):  # one immediate retry, without waiting on the store; a lost ACK is read back first
        try:
            publish()
            return
        except Exception:
            continue
    state = replace(state, checks=[], create_checks=[], prepare_create=None, check_payment=None,
                    before_issue=None, before_arm=None, on_create=None)
    custody_owed.owe(("engine_claim_return", realpath(root), key, request_event_id), publish, label=key)


def before_create(key: str, check=None, *, on_create=None, create_check=None, prepare_create=None,
                  check_payment=None, before_arm=None, before_issue=None) -> None:
    """Bind egress checks and open-slot-only work to the exact submission.

    The scope read and payment gate follow the saved claim. Neither authorizes or prevents reading its outcome.
    """
    current = _SUBMISSION.get()
    if current is not None and current[0][1] == key:
        if check is not None:
            current[1].checks.append(check)
        if create_check is not None:
            current[1].create_checks.append(create_check)
        if prepare_create is not None:
            current[1].prepare_create = prepare_create
        if check_payment is not None:
            current[1].check_payment = check_payment
        if before_issue is not None:
            current[1].before_issue = before_issue
        if before_arm is not None:
            current[1].before_arm = before_arm
        if on_create is not None:
            current[1].on_create = on_create


def _require_claim_slot(root, key, task_id, slot, gateway, checks):
    from ouroboros.delegate_resume import UNREADABLE, StartHeld
    from ouroboros.execution_domain import same_engine

    for check in checks:  # expensive source/recipient reads stay outside locks
        check()
    try:
        raw, intact = _read(root, key)
    except Exception as exc:
        raise StartHeld(UNREADABLE) from exc
    if not (intact and raw[CLAIM] == slot and raw["request"]["task_id"] == task_id
            and not raw.get("resume_decisions") and not raw.get("containment_fault")):
        raise StartHeld("delegated_start_custody_changed")
    if not same_engine(gateway, raw["request"]) or getattr(gateway, "store_identity", "") != _recorded_store(raw["request"]):
        raise StartHeld("engine_claim_store_mismatch")
    return raw


def _admit(root, key, task_id, slot, gateway, checks, *, create=False):
    from ouroboros.owner_pause import admitted_again

    raw = _require_claim_slot(root, key, task_id, slot, gateway, checks)
    admitted_again(create=create)
    return raw


def _send(root, key, task_id, state, history, gateway, operation, thread_id, body):
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_resume import StartHeld
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.owner_pause import admitted_again
    from ouroboros.review_operation import controller_identity
    from ouroboros.subscription_census import note_limit_failure

    raw = _admit(root, key, task_id, None, gateway, state.checks)
    if state.before_issue is not None:
        state.before_issue()
    state.issue_entered = True
    try:
        issued = wire.issue(gateway, operation, thread_id, body, key)
    except ClaudexorUnavailable as exc:
        # Issuing never starts work. Another producer or an unreadable write can
        # still own the request, so this error must not drive resource cleanup.
        raise _error("engine_claim_issue_failed", f"Could not obtain the start claim ({exc.code}); nothing was re-sent.") from exc
    claim = {name: issued[name] for name in _TUPLE}
    if claim["store_id"] != _recorded_store(raw["request"]):
        raise StartHeld("engine_claim_store_mismatch")
    state.offered_claim = claim
    if not custody.emit(root, custody.ENGINE_CLAIM, {"run_id": "", "invocation_id": key, "task_id": task_id,
                                                    CLAIM: claim, CLAIM_SENDER: controller_identity()}):
        raise StartHeld("engine_claim_save_unconfirmed")  # no read-back can award this sender the write
    state.saved = True
    error = scope_refusal = None
    if issued["state"] == "open":
        if state.prepare_create is not None:
            _admit(root, key, task_id, claim, gateway, state.checks)
            state.prepare_create()  # Consent or stamp can wait; this work happens only once, before the final gate.

        def before_admission():
            nonlocal scope_refusal
            _require_claim_slot(root, key, task_id, claim, gateway, state.checks)
            try:
                for check in state.create_checks:
                    check()
            except ClaudexorUnavailable as exc:
                scope_refusal = exc
                state.failure = {"code": exc.code}  # this read says nothing about the start's transport
                raise
            if state.check_payment is not None:
                state.check_payment()

        with ExitStack() as wait_observation:
            try:
                if state.check_payment is None and state.before_arm is None and not state.create_checks:
                    _admit(root, key, task_id, claim, gateway, state.checks, create=True)
                else:
                    admitted_again(create=True, before_admission=before_admission, before_arm=state.before_arm,
                                   wait_observation=wait_observation)
            except ClaudexorUnavailable as exc:
                if exc is not scope_refusal:
                    raise
            else:
                if state.on_create is not None:
                    state.on_create()
                try:
                    return wire.create(gateway, claim, body, key)  # one create; only settle after loss or refusal
                except ClaudexorUnavailable as exc:
                    error = exc
        if error is not None:
            state.failure = {**_transport_failure(error),
                             **_continuation_hint(root, gateway, key, claim, raw, body, error, allow_alias=False)}
            note_limit_failure(error.code, getattr(error, "problem", None))
    try:
        _admit(root, key, task_id, claim, gateway, state.checks)  # authority may have changed while create answered
    except Exception as refusal:
        if error is not None:
            error.engine_claim = "unknown"  # ordinary caller may check its already-bound local invocation, never replay
            refusal.claim_create_error = error
        raise refusal from (error or scope_refusal)
    return _send_decision(root, gateway, key, claim, raw, error, history, body, scope_refusal=scope_refusal)


def _decided(gateway, claim, key, *, observe_only=False):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if getattr(gateway, "store_identity", "") != claim["store_id"]:
        return None
    try:
        return wire.settle(gateway, claim, key, observe_only=observe_only)
    except ClaudexorUnavailable:
        return None  # a typed problem (even a remote refusal) is not a settlement


def _looked(gateway, claim, decision):
    """Reuse the existing accepted binding validator, not an independent cost path."""
    from ouroboros.delegate_accepted import _validated

    store = claim["store_id"]
    answer = {"status": "found", "storeId": store, "handle": decision["handle"]}
    return _validated(answer, {"daemon_store_id": store}, claim["thread_id"] or "", getattr(gateway, "engine_ref", None))


def resolution(receipt):
    """Public facts only: distinguish a recorded turn, unavailable acceptance and admission from cost."""
    if not isinstance(receipt, dict) or receipt.get("status") not in (*_CLOSED, *_NO_HANDLE):
        return {}
    return {**{k: receipt[k] for k in ("status", "accepted_as", "thread_id", "turn_id", "decided_at", "sealed_at", "reason")
               if receipt.get(k) is not None}, "cost_kind": "unknown"}


def _remember(root, task, key, claim, decision):
    from ouroboros import delegate_custody as custody

    receipt = {**claim, **decision}
    try:
        raw, intact = _read(root, key)
    except Exception:  # preserve the read in the caller even if we could not retain it
        return
    if intact and raw.get(RECEIPT) != receipt:
        custody.emit(root, custody.ENGINE_CLAIM_OBSERVED, {"run_id": "", "invocation_id": key, "task_id": task,
                                                           RECEIPT: receipt})


def _continuation_hint(root, gateway, key, claim, raw, body, error, *, allow_alias=True):
    """A hint from the actual claimed RUN POST, never a substitute for the engine decision."""
    from ouroboros.delegate_accepted import prove_job_run_alias
    from ouroboros.execution_domain import recorded_ref, same_engine

    if (claim["operation"] != wire.RUN or getattr(error, "_problem_parsed", False) is not True
            or getattr(error, "_response_route", None) != ("POST", wire.create_path(claim), False)
            or getattr(error, "status_code", None) != 409 or getattr(error, "code", None) != "continuation_superseded"):
        return {}
    problem = getattr(error, "problem", None)
    if not isinstance(problem, dict):
        return {}
    context, pred, store_id = problem.get("context"), body.get("continueFrom"), claim["store_id"]
    request = raw["request"]
    if (not isinstance(context, dict) or problem.get("code") != "continuation_superseded"
            or problem.get("retryable") is not False or request.get("continuation_of") != pred
            or not same_engine(gateway, request) or gateway.store_identity != store_id
            or any(values.get("storeId", store_id) != store_id for values in (problem, context))
            or any(name in values for values in (problem, context) for name in ("jobId", "state", "handle"))):
        return {}
    reported, head = context.get("runId"), context.get("head")
    if (not all(isinstance(v, str) and v and v == v.strip() for v in (pred, reported, head))
            or head in (key, pred, reported) or key in (pred, reported)):
        return {}
    if reported != pred and (not allow_alias or not prove_job_run_alias(
            root, gateway, pred, reported, store_id=store_id, engine_ref=recorded_ref(request), exclude_invocation_id=key)):
        return {}
    if gateway.store_identity != store_id:
        return {}
    return {"continuation_of": pred, "superseded_by_head": head}


def _send_decision(root, gateway, key, claim, raw, error, history, body, *, scope_refusal=None):
    decision = _decided(gateway, claim, key)
    if decision is None:
        if scope_refusal is not None:
            raise _error(scope_refusal.code, f"{scope_refusal} This claim remains pending; no create was sent.") from scope_refusal
        raise _error("engine_claim_unsettled", "The start is still pending; no create will be repeated.") from error
    receipt = {**claim, **decision}
    if decision["status"] in _CLOSED:
        code = "engine_claim_turn_sealed" if decision["status"] == "turn_sealed" else "engine_claim_refused"
        facts = resolution(receipt)
        hint = _continuation_hint(root, gateway, key, claim, raw, body, error)
        failure = ({"code": scope_refusal.code} if scope_refusal is not None else {**_transport_failure(error), **hint})
        if _close(root, gateway, key, raw, code, receipt, history, failure=failure):
            detail = words({"action": "invocation_closed", "claim_resolution": facts})
            if error is not None:
                error.engine_claim, error.claim_resolution, error.claim_failure = "refused", facts, failure
                error.args = (f"{error} {detail}",)
                raise error  # keep the transport subtype, cause, response, reset and advice
            if scope_refusal is not None:
                raise _error(scope_refusal.code, f"{scope_refusal} {detail}", "refused", resolution=facts) from scope_refusal
            raise _error(code, detail, "refused", resolution=facts)
        raise _error("engine_claim_close_not_recorded", "The original command cannot start, but the custody closure was not recorded.",
                     resolution=facts) from error
    if decision["status"] in _NO_HANDLE:
        _remember(root, raw["request"]["task_id"], key, claim, decision)
        facts = resolution(receipt)
        raise _error("accepted_start_unbound", words({"claim_resolution": facts}), "accepted", resolution=facts) from error
    if (looked := _looked(gateway, claim, decision)).bindable:
        # This is recovery, not a create receipt. Only the accepted-start binder may publish it.
        accepted = error if error is not None else _error(
            "engine_claim_already_accepted", "The engine had already accepted this start; this call sent no create.")
        accepted.engine_claim, accepted.claim_lookup = "accepted", looked
        accepted.claim_create_skipped = error is None
        raise accepted
    raise _error("accepted_start_unbound", "The engine accepted this start, but no local binding is confirmed; "
                 "nothing will be re-sent.", "accepted") from error


def _transport_failure(error):
    if error is None:
        return {}
    return {"code": error.code, "status_code": error.status_code,
            **({"reset_at": reset} if (reset := getattr(error, "reset_at", "")) else {})}


def closing_facts(gateway, key, reason, facts, history=None):
    """The definite end of one start that never ran, from its own saved facts: who it was, and the registration it owes."""
    from ouroboros.delegate_registration_policy import engine_facts, record_persistent, registration_proof, review_owned_source
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_workspace import run_folder
    from ouroboros.subagent_history import session_request_facts

    resolution = facts.get("project_resolution") or {}
    owed = (facts.get("project_id") and facts.get("project_owned") and not record_persistent(facts)
            and "creator_invocation" not in resolution)
    if history is None and not review_owned_source(facts.get("source")):
        history = session_request_facts(facts.get("request") or {}, selected_subagent_id=facts.get("selected_subagent_id", ""),
                                        task_id=facts["task_id"], route=facts.get("route", ""),
                                        processing=facts.get("processing") or {}, row_processing=facts.get("row_processing"))
    ref = recorded_ref(facts)
    folder = run_folder(ref["remote_root"], key) if is_remote_ref(ref) and ref.get("remote_root") and not ref.get("workspace") else ""
    return {**(history or {}), "run_id": "", "invocation_id": key, "task_id": facts["task_id"],
            **{name: facts.get(name, "") for name in ("root_task_id", "parent_task_id", "surface", "slot_id")},
            "project_id": facts.get("project_id", ""), "project_retired": False, "reason": reason, "definite": True,
            **({"project_retention_reason": "retirement_owed", "registration_owed": {
                **engine_facts(resolution or gateway or facts), **registration_proof(resolution)}} if owed else {}),
            **({"remote_folder": folder} if folder else {})}


def _close_local_unsent(root, key, raw, error, history, handoff_sender):
    """An actual sender refused before issue may close its intact empty slot. A review handoff still reserved closes only
    on a refusal that ends the start; a hold, an unread control or an unproven record keeps it for its author."""
    code = str(getattr(error, "code", "") or "")
    if code == "remote_start_not_replayed":
        return False
    return _close(root, None, key, raw, code or "engine_claim_not_issued", history=history, sender_returned=True,
                  ended=code in _ENDS_START, handoff_sender=handoff_sender)


def _close(root, gateway, key, raw, reason, receipt=None, history=None, *, failure=None, reset=False,
           sender_returned=False, ended=False, handoff_sender=None, wait=True) -> bool:
    from ouroboros import delegate_custody as custody, store

    try:
        with custody.actor_decision_lock(root, raw["request"]["task_id"], wait=wait):
            facts = custody.invocation_record(root, key) or {}
            with store.open_store(root, write=False) as txn:
                prior = (txn.get_row("custody_refused", key) or {}).get("failure") or {}
                current, intact = _current(txn, key)
            same = (receipt is not None and prior.get(RECEIPT) == receipt
                    and facts.get("state") == "failed_definite")
            ours = intact and current["request"] == raw["request"]
            if first_handoff(current):
                mine = reset or ended
            else:  # entered since RAW was read, it is only its own controller's: the send lease is local to a process
                mine = not reset and (not first_handoff(raw) or handoff_sender and current.get(CLAIM_SENDER) == handoff_sender)
            safe = receipt is not None or (current.get(CLAIM, ...) is None and mine
                                           and not current.get("resume_decisions") and not current.get("containment_fault")
                                           and (not sender_returned or current.get("remote_start_phase") != "posting"))
            written = ours and safe and custody.emit(root, custody.START_UNSENT if receipt is None else custody.START_FAILED, {
                **closing_facts(gateway, key, reason, facts, history),
                # A settlement does not say that the create crossed the transport.
                **({RECEIPT: receipt} if receipt is not None else {"basis": "the intact claim slot was never filled"}),
                **({CLAIM_RETURNED: True} if sender_returned or reset or current.get(CLAIM_RETURNED) is True else {}),
                **({CLAIM_FAILURE: failure} if failure else {})})
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        log.warning("The closure of claim-mode start %s was not recorded", key, exc_info=True)
        return False
    return bool(written or same)


def retire_reserved_start(root, record, wait=True):
    """Retire a reservation no sender entered, for a caller that proved nobody is left to use it: Reset's after the stops,
    or an ended review's. A claimed one stays until its recorded controller died; one from before claims goes at once, for
    its sender reads it again under the lock this closing takes. Without WAIT a lock that somebody holds keeps it: the
    holder may be a Continue that uses the reservation after all."""
    from ouroboros.remote_stops import owed
    from ouroboros.review_operation import controller_state

    if owed(record):
        closed = close_stopped_empty(root, record, reset=True)
        return closed is not None and closed["action"] == "invocation_closed_unsent"
    if not opted_in(record):
        from ouroboros.delegate_accepted import close_unclaimed

        return close_unclaimed(root, None, record, "continuation_start_unsent", unsent=True, wait=wait,
                               basis="its handoff was never entered")["action"] == "invocation_closed"
    key = record["invocation_id"]
    with _send_lease(root, key) as held:
        try:
            raw, intact = _read(root, key)
        except Exception:
            return False
        if held or not intact or not first_handoff(raw) or raw["request"]["task_id"] != record.get("task_id"):
            return False
        sender = raw.get(CLAIM_SENDER) or raw["request"].get(CLAIM_SENDER)
        return (controller_state(sender) == "dead"
                and _close(root, None, key, raw, "engine_claim_not_issued", reset=True, wait=wait))


def close_stopped_empty(root, record, *, reset=False):
    """Delayed remote Stop: an intact empty slot before staging or at posting never held a create grant."""
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_stops import owed, resolve_unsent_start
    from ouroboros.review_operation import controller_state

    phase = record.get("remote_start_phase")
    if not (opted_in(record) and owed(record) and phase in (None, "posting") and (not reset or phase is None)
            and record.get(CLAIM, ...) is None and is_remote_ref(recorded_ref(record))):
        return None
    key = record["invocation_id"]
    with _send_lease(root, key) as held:
        if held:
            return None
        try:
            raw, intact = _read(root, key)
        except Exception:
            return None
        if (not intact or raw[CLAIM] is not None or raw.get(RECEIPT) or raw.get("resume_decisions")
                or raw.get("remote_start_phase") != phase or not owed(raw) or first_handoff(raw) != reset):
            return None
        request = raw["request"]
        if request["task_id"] != record["task_id"] or recorded_ref(request) != recorded_ref(record):
            return None
        sender = raw.get(CLAIM_SENDER) or request.get(CLAIM_SENDER)
        intent = raw["containment_fault"].get("event_id")
        source = request.get("event_id")
        if not intent or not source or intent != record["containment_fault"].get("event_id") or not sender:
            return None
        if (reset or raw.get(CLAIM_RETURNED) is not True) and controller_state(sender) != "dead":
            return None
        return resolve_unsent_start(root, record, basis="the intact claim slot was never filled", expected_phase=phase,
                                   stop_proof={"stop_intent_id": intent, "request_event_id": source, CLAIM_SENDER: sender,
                                               **({"handoff": HANDOFF_UNSENT} if reset else {})})


def _may_seal(root, request, resume_fence):
    """Ordinary recovery and the addressed explicit Resume. The periodic Pause exception checks its own proof."""
    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.control_actor import owner_door_bound
    from ouroboros.installation_stop import installation_panic
    from ouroboros.owner_pause import fence_closed, read_fence

    task = request["task_id"]
    tree = request.get("root_task_id") or task
    try:
        if installation_panic(root) or dispatch_fenced(task):
            return False
        fence = read_fence(root, tree)
        if resume_fence is not None and (fence != resume_fence or any(cancel_pending(root, who, strict=True)
                                                                    for who in {task, tree})):
            return False
    except Exception:
        return False
    return not fence_closed(fence) or (resume_fence == fence and owner_door_bound().get("door") == "api_task_resume")


def _paused_sweep_matches(record, raw):
    from ouroboros.execution_domain import recorded_ref

    request = raw["request"]
    # The host's logical lookup hash is not the invocation id on the wire.
    return (all(request.get(name) == record.get(name)
                for name in ("invocation_id", "idempotency_key", "task_id", "request_ref"))
            and (request.get("root_task_id") or request["task_id"]) == (record.get("root_task_id") or record["task_id"])
            and _recorded_store(request) == _recorded_store(record) and recorded_ref(request) == recorded_ref(record))


def paused_sweep_check(root, record, owner_guard):
    """Capture one ordinary orphan's Pause before engine I/O. None means ordinary recovery; a denied check
    means observe only, even if the Pause releases while the engine is being reached."""
    from ouroboros.budget_pause import LIVE_PAUSE_STATES, STATE_RESUMED
    from ouroboros.cancel_intents import active_intents
    from ouroboros.delegate_registration_policy import review_owned_source
    from ouroboros.installation_stop import installation_panic
    from ouroboros.owner_pause import answered_phase_work, fence_closed, launch_lock, read_fence
    from ouroboros.review_operation import controller_state
    from ouroboros.store import acquisition_budget, open_store
    from ouroboros.store_hot_facts import lineage_root
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED, STATUS_CANCELLED, STATUS_COMPLETED, STATUS_FAILED, load_task_result
    from ouroboros.task_store import signature

    task, key = record["task_id"], record["invocation_id"]
    tree = record.get("root_task_id") or task
    blocked = lambda *_: False  # noqa: E731
    try:
        with acquisition_budget(0):
            fence = read_fence(root, tree)
            if not fence_closed(fence):
                return None
            if (fence.get("root_task_id") != tree or not fence.get("fence_id") or not fence.get("generation")
                    or fence.get("observe_only") or fence.get("active_delegated_start")
                    or task in (fence.get("selected_members") or {})):
                return blocked
            snapshots = {who: load_task_result(root, who, strict=True, signed=True) for who in {task, tree}}
        member = snapshots[task][0] or {}
        if (member.get("status") not in (STATUS_COMPLETED, STATUS_FAILED) or lineage_root(member) != tree
                or any(answered_phase_work(root, task, member))):
            return blocked
        for who, (row, stamp) in snapshots.items():
            if (not stamp or row.get("status") in (STATUS_CANCELLED, STATUS_CANCEL_REQUESTED)
                    or row.get("superseded_by") or row.get("retry_task_id")):
                return blocked
            pause = row.get("budget_pause") or {}
            grant = pause.get("grant") or {}
            if ((who == task and pause.get("state") in LIVE_PAUSE_STATES)
                    or (pause.get("state") in (*LIVE_PAUSE_STATES, STATE_RESUMED) and grant.get("grant_id")
                        and not grant.get("revoked_at")
                        and (grant.get("owner_pause_fence_id") or pause.get("owner_fence_id")) == fence["fence_id"])):
                return blocked  # a member's grant can change even when its tree's fence id does not
    except Exception:
        return blocked

    def check(raw):
        request = raw["request"]
        sender = raw.get(CLAIM_SENDER) or request.get(CLAIM_SENDER)
        try:
            if (raw[CLAIM] != record.get(CLAIM, ...) or not request.get("idempotency_key")
                    or review_owned_source(request.get("source")) or raw.get("handoff") == HANDOFF_UNSENT
                    or raw.get("resume_decisions")
                    or raw.get("containment_fault") or not sender
                    or not (raw.get(CLAIM_RETURNED) is True or controller_state(sender) == "dead")):
                return False
            # Send lease -> nonwaiting tree launch lock -> try Q at the local handoff.
            # Read durable authority before taking Q. Neither control lock goes on wire.
            with launch_lock(root, tree, wait=False), acquisition_budget(0):
                handoff = owner_guard(task, tree, fence["fence_id"], member)
                if (handoff is None or any(answered_phase_work(root, task, member))
                        or active_intents(root, strict=True).keys() & snapshots.keys() or installation_panic(root)
                        or read_fence(root, tree) != fence):
                    return False
                with open_store(root, write=False) as txn:
                    if (_current(txn, key) != (raw, True)
                            or any(signature(root, who, txn=txn) != stamp for who, (_, stamp) in snapshots.items())):
                        return False
                return handoff()
        except Exception:
            return False

    return check


def settle_saved(root: Any, gateway: Any, record: dict, *, bind: bool = True,
                 decide: bool = True, resume_fence=None, pause_check=None, adviser_check=None, raise_source_busy: bool = False):
    """Ask only the recorded claim. Advisers have no first-sender authority; opted-in readers keep contention typed."""
    key = str(record.get("invocation_id") or "")
    with (_send_lease(root, key) if decide else nullcontext("engine_claim_pending")) as hold:
        return _settle_saved(root, gateway, record, key, bind, hold, resume_fence, pause_check, adviser_check, raise_source_busy)


def _settle_saved(root, gateway, record, key, bind, hold, resume_fence, pause_check, adviser_check, raise_source_busy):
    from ouroboros.delegate_pending import request_body
    from ouroboros.delegate_resume import UNREADABLE
    from ouroboros.execution_domain import same_engine

    base = {"invocation_id": key, "task_id": str(record.get("task_id") or ""), "lookup": "engine_claim"}
    retained = {**base, "action": "invocation_retained"}
    try:
        raw, intact = _read(root, key, positive_only=not bind)
    except Exception as exc:
        if raise_source_busy:
            from ouroboros.review_seat_outcome import raise_review_read_contention

            raise_review_read_contention(exc)
        return None, {**retained, "reason": UNREADABLE}
    if (not intact or raw["request"]["task_id"] != base["task_id"]
            or (pause_check is not None and not _paused_sweep_matches(record, raw))):
        return None, {**retained, "reason": "engine_claim_custody_unproven"}
    if not same_engine(gateway, raw["request"]) or getattr(gateway, "store_identity", "") != _recorded_store(raw["request"]):
        return None, {**retained, "reason": "engine_claim_store_mismatch"}
    claim = raw[CLAIM]
    provisional = raw.get("provisional_stop")
    if first_handoff(raw):
        return None, {**retained, "reason": "engine_claim_first_handoff_reserved"}
    if not hold and raw.get(CLAIM_RETURNED) is not True:
        # An unrecorded return may still be a live send. Use the sender of the intact claim slot,
        # not its display projection. An adviser cannot use the ordinary same-controller exception.
        from ouroboros.review_operation import controller_identity, controller_state

        sender = raw.get(CLAIM_SENDER) or raw["request"].get(CLAIM_SENDER)
        if not (adviser_check is None and sender == controller_identity()) and controller_state(sender) != "dead":
            hold = "engine_claim_sender_unproven"
    if not hold:
        admitted = not provisional and (adviser_check is None or (
            raw.get("handoff") != HANDOFF_UNSENT and not raw.get("resume_decisions") and not raw.get("containment_fault")
            and adviser_check()))
        if not admitted or not (pause_check(raw) if pause_check is not None else _may_seal(root, raw["request"], resume_fence)):
            hold = "engine_claim_control_held"
    decide = not hold
    decision = _decided(gateway, claim, key, observe_only=not decide) if claim is not None else None
    status = (decision or {}).get("status")
    if provisional and status != "accepted":
        return None, {**retained, "reason": "engine_claim_provisional_stop"}
    if (claim is None and decide) or status in _CLOSED:
        reason = ("engine_claim_not_issued" if claim is None else
                  "engine_claim_turn_sealed" if status == "turn_sealed" else "engine_claim_refused")
        receipt = {**claim, **decision} if claim is not None else None
        failure = raw.get(CLAIM_FAILURE) or {}
        if not _close(root, gateway, key, raw, reason, receipt, failure=failure):
            return None, {**retained, "reason": "engine_claim_close_not_recorded"}
        facts = resolution(receipt)
        return None, {**base, "action": "invocation_closed", "reason": failure.get("code", reason),
                      **{k: failure[k] for k in ("reset_at", "continuation_of", "superseded_by_head") if k in failure},
                      **({"claim_resolution": facts} if facts else {})}
    if decision is None:
        facts = resolution(raw.get(RECEIPT))  # a later read failure cannot erase a previously recorded positive
        return None, {**retained, "reason": "engine_claim_unsettled" if decide else hold,
                      **({"claim_resolution": facts} if facts else {})}
    if status in _NO_HANDLE:
        _remember(root, base["task_id"], key, claim, decision)
        return None, {**retained, "reason": "accepted_start_unbound", "claim_resolution": resolution({**claim, **decision})}
    looked = _looked(gateway, claim, decision)
    if not looked.bindable or (provisional and provisional not in (looked.run_id, (looked.facts or {}).get("jobId"))):
        return None, {**retained, "reason": "engine_claim_malformed_handle"}
    if not bind:  # remote Stop must record the stop on the exact job before binding it
        return looked._replace(run_id=provisional) if provisional else looked, retained
    body = request_body(root, raw["request"], raise_source_busy=raise_source_busy)
    if not body:
        return None, {**retained, "reason": "accepted_start_unbound"}
    from ouroboros.delegate_accepted import recover

    return recover(root, gateway, {**record, "request": body}, located=looked, propagate_contention=raise_source_busy)


def words(read: dict) -> str:
    facts = read.get("claim_resolution") or {}
    if facts.get("status") == "turn_sealed":
        return "The engine recorded the turn and sealed its original command without starting it. Diagnostic cost is unknown."
    if facts.get("status") == "refused":
        return "The engine sealed this start as refused; no work was accepted. Diagnostic cost is unknown."
    if read.get("action") == "invocation_closed":
        return "This start never sent a create request."
    if facts.get("status") in _NO_HANDLE:
        return "The engine accepted the start, but its original command cannot be reached here. Cost is unknown; nothing was re-sent."
    return "The original start remains pending. Nothing was re-sent."


def closed_result(record):
    facts = resolution(record.get(RECEIPT))
    if facts.get("status") in _CLOSED:
        reason = "engine_claim_turn_sealed" if facts["status"] == "turn_sealed" else "engine_claim_refused"
        failure = record.get(CLAIM_FAILURE) or {}
        late = sealed_later(record)
        return {"reason": failure.get("code", reason), "detail": words({"claim_resolution": facts}) if not late else (
                    "The engine held no work of this start and refused it. "
                    "Whether it had forgotten an earlier run of it, and what that cost, is unknown."),
                "facts": {**({} if late else {"definitely_unrun": True}), "claim_resolution": facts,
                          **{k: failure[k] for k in ("reset_at", "continuation_of", "superseded_by_head") if k in failure}}}
    return None


def retry_refusal(read, record, token, beside, *, claimed):
    """Project an explicit retry refusal, keeping saved acceptance beside a read gap."""
    from ouroboros.helper_receipt import service_gap_fact

    if read is None:  # the claimed lookup did not return; keep the empty field even without saved facts
        read = {"action": "invocation_retained", "reason": "engine_claim_recovery_unavailable", "claim_resolution": {}}
    if (claimed and read.get("action") != "invocation_closed" and not read.get("claim_resolution")
            and (retained := resolution(record.get(RECEIPT)))):
        read = {**read, "claim_resolution": retained}
    detail = words(read) if claimed else (
        "The engine answered for this start, but no run could be bound to it now, so nothing was re-sent: "
        "its outcome stays unknown and the invocation pending. This is no evidence that it started nothing.")
    return {"code": read["reason"], "detail": detail, "retry_of": token, "lookup": read,
            **({"claim_resolution": read["claim_resolution"]} if read.get("claim_resolution") else {}),
            **{k: read[k] for k in ("reset_at", "continuation_of", "superseded_by_head") if k in read},
            **({"definitely_unrun": True} if read.get("action") == "invocation_closed"
               else {"pending_invocation_id": token, **service_gap_fact(beside)})}


def claim_error_facts(error):
    resolution = getattr(error, "claim_resolution", None)
    failure = getattr(error, "claim_failure", None) or {}
    return {**({"claim_resolution": resolution} if resolution else {}),
            **{k: failure[k] for k in ("continuation_of", "superseded_by_head") if k in failure}}


def review_cost_gap(facts):
    """The review ledger's usage fields, never a synthetic free call."""
    return ({"claim_resolution": facts, "cost": None, "cost_disclosed_usd": None, "cost_final": False}
            if facts else {})


def admits(txn, event: dict) -> bool:
    """Custody transaction: select exactly one writer, or close without erasing an acceptance."""
    from ouroboros import delegate_custody as c

    iid, kind = str(event.get("invocation_id") or ""), event.get("type")
    closing = kind in (c.START_FAILED, c.START_UNSENT) and event.get("definite") is True
    empty_stop = closing and (event.get("expected_phase") == "posting" or "stop_intent_id" in event)
    stop_binding = kind in (c.CONTAINMENT_FAULT, c.STARTED) and event.get("_pending_stop_binding") is True
    transitions = (c.ENGINE_CLAIM, c.ENGINE_CLAIM_OBSERVED, c.ENGINE_CLAIM_RETURNED)
    if not (kind in transitions or closing or RECEIPT in event or stop_binding):
        return True
    if not iid:
        return not stop_binding and not empty_stop
    raw, intact = _current(txn, iid, positive_only=stop_binding)
    if not opted_in(raw):
        if RECEIPT in event and closing:  # ``delegate_accepted.decide_unclaimed``: a claim sealed for a plain create
            from ouroboros.delegate_invocation import _read as addressed, bound_runs

            bound, claim = bound_runs(txn, iid), _tuple(event[RECEIPT])
            held = addressed(txn, iid, bound=bound) or {}
            return (kind == c.START_FAILED and not bound and held.get("state") == "pending" and claim is not None
                    and held["request"]["task_id"] == event.get("task_id")
                    and claim["store_id"] == _recorded_store(held["request"]) and wire.valid_closure(event[RECEIPT], claim))
        return kind not in transitions and RECEIPT not in event and not (empty_stop or stop_binding)
    if not intact or raw["request"]["task_id"] != event.get("task_id"):
        return False
    if empty_stop or stop_binding:
        return _admits_remote_stop(txn, raw, event, empty=empty_stop, binding=kind == c.STARTED)
    if kind == c.ENGINE_CLAIM:
        claim = event.get(CLAIM)
        return (raw[CLAIM] is None and not raw.get(CLAIM_RETURNED) and not raw.get("resume_decisions")
                and not raw.get("containment_fault") and _tuple(claim) == claim
                and isinstance(claim, dict) and claim["store_id"] == _recorded_store(raw["request"]))
    if kind == c.ENGINE_CLAIM_RETURNED:
        request = raw["request"]
        sender, request_event_id = raw.get(CLAIM_SENDER) or request.get(CLAIM_SENDER), request.get("event_id")
        return (event[CLAIM_RETURNED] is True and raw.get(CLAIM_RETURNED) is not True
                and sender and sender == event.get(CLAIM_SENDER) and not first_handoff(raw)
                and request_event_id and request_event_id == event.get("request_event_id")
                and raw[CLAIM] == event.get(CLAIM, ...) and RECEIPT not in event)
    if RECEIPT in event:
        receipt = event[RECEIPT]
        if raw[CLAIM] is None:
            return False
        known = raw.get(RECEIPT)
        if kind == c.ENGINE_CLAIM_OBSERVED:
            return (isinstance(receipt, dict) and receipt.get("status") in _NO_HANDLE and known != receipt
                    and all(receipt.get(key, ...) == value for key, value in raw[CLAIM].items()))
        return kind == c.START_FAILED and closing and not known and wire.valid_closure(receipt, raw[CLAIM])
    return raw[CLAIM] is None  # a local no-send may close only an intact empty slot


def _admits_remote_stop(txn, raw, event, *, empty, binding):
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_stops import PANIC_STOP_UNCONFIRMED, owed

    request = raw["request"]
    ref = recorded_ref(request)
    if not (is_remote_ref(ref) and owed(raw) and ref == recorded_ref(event)):
        return False
    if empty:  # No OS read here: compare the exact evidence consumed by the decision under the local lease.
        sender = raw.get(CLAIM_SENDER) or request.get(CLAIM_SENDER)
        stop = raw["containment_fault"]
        phase, source = event.get("expected_phase", ...), request.get("event_id")
        reset = event.get("handoff") == HANDOFF_UNSENT
        if phase is None and "remote_start_phase" in txn.get_row("custody_open", f"invocation:{event['invocation_id']}"):
            return False  # an explicit malformed phase is not a missing staging fact
        return (raw[CLAIM] is None and not raw.get(RECEIPT) and RECEIPT not in event
                and phase in (None, "posting") and phase == raw.get("remote_start_phase")
                and not raw.get("resume_decisions") and first_handoff(raw) == reset and (not reset or phase is None)
                and sender and sender == event.get(CLAIM_SENDER) and source and source == event.get("request_event_id")
                and stop.get("event_id") and stop["event_id"] == event.get("stop_intent_id")
                and stop.get("task_id") == request["task_id"] and stop.get("invocation_id") == request["invocation_id"]
                and not stop.get("run_id"))
    rid = event.get("run_id")
    if not (rid and raw[CLAIM] is not None and event.get("daemon_store_id") == raw[CLAIM]["store_id"]):
        return False
    exact = raw.get("provisional_stop") == rid
    if binding:
        return exact
    # The event names the Stop directly; the folded invocation has a nested incident.
    return event.get("reason") == PANIC_STOP_UNCONFIRMED and (exact or txn.custody_row(rid) is None)
