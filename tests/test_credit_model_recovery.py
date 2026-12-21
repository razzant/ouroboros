"""The terminal duty follows one frozen raw request without reopening a reviewed outcome."""

from dataclasses import replace

import pytest

from ouroboros import claudexor_credit_dispatch as dispatch
from ouroboros import claudexor_credits, claudexor_daemon, claudexor_model_recovery as recovery
from ouroboros import llm_claudexor as transport, obligations, review_operation, usage_store
from ouroboros import server_maintenance as maintenance
from ouroboros import store, usage_accounting as usage
from ouroboros.credit_admission_evidence import HOST_REFUSAL
from ouroboros.gateways.claudexor import MODEL_OPERATION_LOOKUP_PATH, ClaudexorUnavailable
from ouroboros.observability import call_manifest_path
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.utils import read_json_dict
from supervisor import queue
from tests._native_model_testing import MODEL, REF, ROUTE, result
from tests._native_model_testing import setup as setup


CLIENT = "ouroboros-" + "f" * 32
ADMISSION = {"client": CLIENT, "harnessId": ROUTE["source"],
             "profileId": ROUTE["credentialProfileId"], "payerId": "payer-a"}
APPROVAL = {"client": CLIENT, "revisions": ["revision-a"]}
ASK = [{"role": "user", "content": "fixture"}]
TASK = "task-one"


def _attempt(root, key):
    with usage_store.read(root) as txn:
        return txn.attempt(key)


def _request_manifest(root, key):
    return read_json_dict(call_manifest_path(root, TASK, f"{key}_model_request"))


def _expire_due(root, row):
    with usage_store.hold(root) as txn:
        assert txn.record_recovery(row["attempt_id"], {**row["recovery"], "due_at": "2000-01-01T00:00:00+00:00"},
                                   expected_revision=row["revision"])


@pytest.fixture
def engine(setup, monkeypatch):
    root, gateway, client = setup
    create, original_detail, original_get = gateway.create_model_operation, gateway.detail, gateway.get_model_operation
    catalog = [{"method": method, "path": "/v2/account-credits"} for method in ("GET", "PATCH")]
    gate = {"miss": True, "gone": False}
    lookups, opens, wrote_before_create = [], [], []
    gateway.operation_catalog = [*catalog, {"method": "POST", "path": MODEL_OPERATION_LOOKUP_PATH}]
    gateway.lose_create = True

    def own_gateway(*_args, **_kw):
        opens.append(True)
        return gateway

    def read_grant(method, path, *, timeout_sec):
        assert (method, path) == ("GET", f"/v2/account-credits?client={CLIENT}&model={ROUTE['model']}")
        assert timeout_sec > 0
        return {"client": CLIENT, "accounts": [{
            **{key: ADMISSION[key] for key in ("harnessId", "profileId", "payerId")},
            "mode": "native_credits", "payerLabel": "Fixture A", "enabled": True,
            "eligible": True, "revision": "revision-a", "reason": None,
        }]}

    def first_send(ref, *, idempotency_key, **kwargs):
        address = obligations.members(root, recovery.REVIEW_RECOVERY_SET).get(idempotency_key)
        assert ref == REF and kwargs["credit_approval"] == APPROVAL
        assert _request_manifest(root, idempotency_key)["creditApproval"] == APPROVAL
        wrote_before_create.append(address)
        return create(ref, idempotency_key=idempotency_key, **kwargs)

    def detail(index):
        found = original_detail(index)
        found["dispatch"]["creditAdmission"] = ADMISSION
        return found

    def lookup(ref, *, idempotency_key, credit_approval, capture_failure_evidence=False,
               capture_effort_evidence=False, timeout_sec):
        assert ref == REF and credit_approval == APPROVAL and timeout_sec > 0
        assert not capture_failure_evidence and not capture_effort_evidence
        lookups.append(idempotency_key)
        if gate["miss"]:
            raise ClaudexorUnavailable("model_operation_not_found", "No accepted operation yet", status_code=404)
        return gateway.detail(gateway.accepted_operations[idempotency_key])

    def get(operation_id, **kwargs):
        if gate["gone"]:
            gateway.reads.append(operation_id)
            raise ClaudexorUnavailable("model_operation_not_found", "Accepted operation unavailable", status_code=404)
        return original_get(operation_id, **kwargs)

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", own_gateway)
    monkeypatch.setattr(transport, "model_gateway", lambda factory: factory())
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda *_a, **_kw: True)
    monkeypatch.setattr(claudexor_credits, "credit_client", lambda: CLIENT)
    monkeypatch.setattr(gateway, "_request", read_grant, raising=False)
    monkeypatch.setattr(gateway, "create_model_operation", first_send)
    monkeypatch.setattr(gateway, "lookup_model_operation", lookup, raising=False)
    monkeypatch.setattr(gateway, "get_model_operation", get)
    monkeypatch.setattr(gateway, "detail", detail)
    monkeypatch.setattr(queue, "DRIVE_ROOT", root)
    return root, gateway, client, gate, lookups, opens, wrote_before_create


def test_running_control_evidence_survives_a_later_exact_get_miss(engine, monkeypatch):
    root, gateway, client, gate, lookups, opens, owed = engine
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    with pytest.raises(transport.ClaudexorModelError, match="model_outcome_unknown"):
        client.chat(ASK, MODEL)
    key, = gateway.creates
    assert owed == [None]
    write_task_result(root, TASK, "cancelled", result="Kept task answer")
    maintenance._reconcile_abandoned_usage(root)
    first = _attempt(root, key)
    assert first["state"] == "unresolved" and first["recovery"]["basis"]["code"] == "model_lookup_missing"
    assert HOST_REFUSAL not in first["physical_failure"]
    assert first.get("cost_usd") is None and not first.get("cost_final")
    assert "credit_admissions" not in first and "credit_operation_id" not in first
    gate["miss"] = False
    gateway.pending = True
    usage_store.forget(root)  # a new money connection reads the durable due date
    maintenance._reconcile_abandoned_usage(root)
    assert lookups == [key, key] and len(opens) == 1 and _attempt(root, key) == first

    _expire_due(root, first)
    maintenance._reconcile_abandoned_usage(root)
    running = _attempt(root, key)
    assert running["state"] == "unresolved" and running.get("cost_usd") is None and not running.get("cost_final")
    assert running["credit_admissions"] == [ADMISSION] and running["credit_operation_id"] == "op-0"
    assert _request_manifest(root, key)["operation_id"] == "op-0"

    gate["gone"] = True
    maintenance._reconcile_abandoned_usage(root)
    ended = _attempt(root, key)
    assert ended["state"] == "settled" and ended["settle_reason"] == "abandoned"
    assert ended["credit_admissions"] == [ADMISSION] and ended["recovery"]["outcome"] == "operation_gone"
    assert ended["cost_usd"] is None and not ended["cost_final"]
    assert gateway.creates == [key] and lookups == [key, key, key] and gateway.reads == ["op-0"]
    assert not gateway.acks and not gateway.cancels


@pytest.mark.parametrize("review_owned", [False, True])
@pytest.mark.parametrize("interruption", ["result-get", "ledger-cas"])
def test_lookup_keeps_selection_before_result_io_or_ledger_cas(engine, monkeypatch, review_owned, interruption):
    root, gateway, client, gate, lookups, _, _ = engine
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    scope = usage.current_usage_scope()
    if review_owned:
        scope = replace(scope, review_slot_id="paid-seat", review_wave_id="review-wave")
    with usage.usage_scope(scope), pytest.raises(transport.ClaudexorModelError, match="model_outcome_unknown"):
        client.chat(ASK, MODEL)
    key, = gateway.creates
    write_task_result(root, TASK, "cancelled", result="Kept task answer")
    gate["miss"] = False
    result_reads = []

    def result_gone(operation_id, **kwargs):
        assert kwargs["expected_ref"] == REF and kwargs["raw_bytes"] is True
        result_reads.append(operation_id)
        raise ClaudexorUnavailable("model_result_not_found", "Result temporarily absent", status_code=404)

    if interruption == "result-get":
        monkeypatch.setattr(gateway, "get_model_result", result_gone)
    else:
        gateway.pending = True
        lookup = gateway.lookup_model_operation

        def raced_lookup(*args, **kwargs):
            detail = lookup(*args, **kwargs)
            # Another writer publishes a newer unresolved revision before evidence CAS.
            latest = _attempt(root, key)
            with usage_store.hold(root) as txn:
                assert txn.record_recovery(key, {"outcome": "unresolved", "basis": "simultaneous observation"},
                                           expected_revision=latest["revision"])
            return detail

        monkeypatch.setattr(gateway, "lookup_model_operation", raced_lookup)

    maintenance._reconcile_abandoned_usage(root)
    interrupted = _attempt(root, key)
    assert interrupted["state"] == "unresolved" and not interrupted.get("credit_admissions")
    assert result_reads == (["op-0"] if interruption == "result-get" else [])
    request = _request_manifest(root, key)
    assert request["operation_id"] == request["credit_operation_id"] == "op-0"
    assert request["credit_admissions"] == [ADMISSION]
    assert request["creditApproval"] == APPROVAL and request["request_ref"] == REF and request["invocation_id"] == key

    usage_store.forget(root)
    gate["gone"] = True
    maintenance._reconcile_abandoned_usage(root)
    ended = _attempt(root, key)
    assert ended["credit_admissions"] == [ADMISSION] and ended["credit_operation_id"] == "op-0"
    assert ended["state"] == "settled" and ended["settle_reason"] == "abandoned"
    assert ended["recovery"]["outcome"] == "operation_gone"
    assert ended["cost_usd"] is None and not ended["cost_final"]
    assert gateway.creates == [key] and lookups == [key, key] and gateway.reads == ["op-0"]
    assert not gateway.acks and not gateway.cancels and not obligations.members(root, recovery.REVIEW_RECOVERY_SET)
    assert load_task_result(root, TASK)["result"] == "Kept task answer"

    # Losing operation custody ends read retries, not the original attempt's late bill right.
    reservation = usage.AttemptReservation(key, root, MODEL, "claudexor", None)
    settled = usage.settle_attempt(reservation, cost_usd=.31, cost_final=True, expected_revision=ended["revision"])
    assert settled["settle_reason"] == "late_receipt" and settled["cost_usd"] == .31
    assert settled["credit_admissions"] == [ADMISSION]


@pytest.mark.parametrize("conflict", [False, True], ids=["cas-race", "operation-conflict"])
def test_terminal_recovers_host_create_refusal_without_reposting(engine, monkeypatch, conflict):
    root, gateway, client, _, lookups, opens, _ = engine
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    freeze, transition = transport._ModelInvocation.hold_row_engine, usage._transition
    frozen = []
    failures = iter(("busy", "race"))

    def close_budget_after_freeze(invocation):
        freeze(invocation)
        assert _request_manifest(root, invocation.invocation_id)["creditApproval"] == APPROVAL
        frozen.append(invocation.invocation_id)

    def release(reservation, state, **fields):
        if state == "released" and reservation.attempt_id in frozen:
            fault = next(failures, None)
            if fault == "busy":
                raise store.StoreBusy("release could not acquire the ledger", reason="contention")
            if fault == "race":
                key = reservation.attempt_id
                with usage_store.hold(root) as txn:
                    assert txn.record_recovery(key, {"outcome": "unresolved", "basis": "concurrent observation"},
                                               expected_revision=fields["_expected_revision"])
        return transition(reservation, state, **fields)

    monkeypatch.setattr(transport._ModelInvocation, "hold_row_engine", close_budget_after_freeze)
    monkeypatch.setattr(dispatch, "paid_dispatch_allowed", lambda *_a, **_kw: not frozen)
    monkeypatch.setattr(usage, "_transition", release)
    review = replace(usage.current_usage_scope(), review_slot_id="paid-seat", review_wave_id="review-wave")
    with usage.usage_scope(review), pytest.raises(transport.ClaudexorModelNotDispatched, match="credit_dispatch_not_admitted"):
        client.chat(ASK, MODEL)
    key, = frozen
    assert not gateway.creates and not lookups and not opens
    before = _attempt(root, key)
    assert before["state"] == "unresolved" and before["physical_failure"][HOST_REFUSAL] == key
    if conflict:
        with usage_store.hold(root) as txn:
            assert txn.record_evidence(key, {"credit_operation_id": "other-op", "credit_admissions": [ADMISSION]},
                                       expected_revision=before["revision"])
    write_task_result(root, TASK, "cancelled", result="Keep the original verdict")
    usage_store.forget(root)

    maintenance._reconcile_abandoned_usage(root)
    pending = _attempt(root, key)
    assert pending["state"] == "unresolved" and not pending.get("cost_final")
    assert obligations.members(root, recovery.REVIEW_RECOVERY_SET) == {key: {"task_id": TASK}}
    if conflict:
        assert pending["credit_operation_id"] == "other-op" and pending["credit_admissions"] == [ADMISSION]
        assert pending["recovery"]["basis"]["code"] == "model_lookup_missing"
        assert opens == [True] and lookups == [key]
    else:
        assert pending["recovery"]["basis"] == "concurrent observation"
        maintenance._reconcile_abandoned_usage(root)
        released = _attempt(root, key)
        assert released["state"] == "released" and released["physical_failure"] == before["physical_failure"]
        assert not obligations.members(root, recovery.REVIEW_RECOVERY_SET)
        assert not lookups and not opens
    assert not gateway.creates and not gateway.reads and not gateway.acks and not gateway.cancels
    assert load_task_result(root, TASK)["result"] == "Keep the original verdict"


@pytest.mark.parametrize("outcome", ["worker-error", "ack-error"])
def test_live_keeps_first_selection_across_later_detail_and_result_failure(engine, monkeypatch, outcome):
    root, gateway, client, gate, lookups, _, _ = engine
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    gateway.lose_create = False
    detail, update = gateway.detail, transport.update_call_manifest_metadata
    checkpoints = []

    def live_detail(index):
        value = detail(index)
        if len(gateway.reads) < 3:
            value.update(state="running", response={"state": "absent"})
            value["dispatch"]["state"] = "started"
        if not gateway.reads:  # the CREATE reply establishes only the ID
            value["dispatch"].pop("creditAdmission")
        if len(gateway.reads) == 2:
            value["dispatch"]["creditAdmission"] = {"payerId": None}
        if len(gateway.reads) == 3:
            value["dispatch"]["creditAdmission"] = {**ADMISSION, "payerId": "contradiction"}
        return value

    def observe(*args, **kwargs):
        checkpoints.append(kwargs["metadata"])
        return update(*args, **kwargs)

    def lose_result(*_args, **_kwargs):
        raise OSError("Worker stopped before retaining the result")

    monkeypatch.setattr(gateway, "detail", live_detail)
    monkeypatch.setattr(transport, "update_call_manifest_metadata", observe)
    if outcome == "worker-error":
        monkeypatch.setattr(gateway, "get_model_result", lose_result)
        with pytest.raises(OSError, match="Worker stopped"):
            client.chat(ASK, MODEL)
    else:
        gateway.ack_error = ClaudexorUnavailable("daemon_unreachable", "Lost ACK")
        _, answer = client.chat(ASK, MODEL)
        assert answer["claudexor"]["result_custody"]["state"] == "pending"
    key, = gateway.creates
    assert checkpoints == [
        {"creditApproval": APPROVAL}, {"operation_id": "op-0"},
        {"operation_id": "op-0", "credit_operation_id": "op-0", "credit_admissions": [ADMISSION]},
    ]
    assert _request_manifest(root, key)["credit_admissions"] == [ADMISSION]
    row = _attempt(root, key)
    if outcome == "worker-error":
        assert row["state"] == "unresolved" and not row.get("credit_admissions")
        write_task_result(root, TASK, "cancelled")
        gate["gone"] = True
        maintenance._reconcile_abandoned_usage(root)
        row = _attempt(root, key)
        assert row["recovery"]["outcome"] == "operation_gone" and not gateway.acks
    else:
        assert len(gateway.acks) == 1
    assert row["state"] == "settled" and row["credit_admissions"] == [ADMISSION]
    assert row["cost_usd"] is None and not row["cost_final"]
    assert not lookups and not gateway.cancels


def test_lookup_does_not_replace_a_contradictory_operation_binding(engine, monkeypatch):
    root, gateway, client, gate, lookups, _, _ = engine
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    with pytest.raises(transport.ClaudexorModelError, match="model_outcome_unknown"):
        client.chat(ASK, MODEL)
    key, = gateway.creates
    gate["miss"] = False
    prior = {"credit_operation_id": "other-op", "credit_admissions": [{**ADMISSION, "payerId": "other-payer"}]}
    with usage_store.hold(root) as txn:
        assert txn.record_evidence(key, prior, expected_revision=txn.attempt(key)["revision"])
    before = _attempt(root, key)
    monkeypatch.setattr(gateway, "get_model_result", lambda *_a, **_kw: pytest.fail("contradictory operation"))
    write_task_result(root, TASK, "cancelled")
    maintenance._reconcile_abandoned_usage(root)
    assert _attempt(root, key) == before
    assert _request_manifest(root, key).get("operation_id") is None
    assert not gateway.acks and lookups == [key, key]


def test_absent_lookup_waits_for_a_changed_descriptor_even_after_due(engine, monkeypatch):
    root, gateway, client, gate, lookups, opens, _owed = engine
    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *_a, **_kw: False)
    generation = "old-engine"
    monkeypatch.setattr(recovery, "_lookup_generation", lambda _endpoint: generation)
    monkeypatch.setattr(recovery, "owned_lookup_generation", lambda: generation)
    with pytest.raises(transport.ClaudexorModelError):
        client.chat(ASK, MODEL)
    key, = gateway.creates
    gateway.operation_catalog.pop()
    write_task_result(root, TASK, "cancelled")
    maintenance._reconcile_abandoned_usage(root)
    row = _attempt(root, key)
    assert row["recovery"]["basis"] == {"code": "model_lookup_unsupported", "engine_generation": "old-engine"}
    _expire_due(root, row)
    usage_store.forget(root)
    maintenance._reconcile_abandoned_usage(root)
    assert lookups == [key] and len(opens) == 1

    generation = "new-engine"
    gate["miss"] = False
    gateway.operation_catalog.append({"method": "POST", "path": MODEL_OPERATION_LOOKUP_PATH})
    maintenance._reconcile_abandoned_usage(root)
    assert lookups == [key, key] and len(opens) == 2 and gateway.creates == [key]
    assert _attempt(root, key)["state"] == "settled"


def test_host_collects_only_the_released_raw_review_money(engine, monkeypatch):
    root, gateway, client, gate, lookups, opens, owed = engine
    review = replace(usage.current_usage_scope(), review_slot_id="paid-seat", review_wave_id="review-wave")
    request = usage.AttemptRequest(model=MODEL, provider="claudexor", drive_root=root, task_id=TASK, root_task_id=TASK)
    with usage.usage_scope(review):
        legacy = usage.reserve_attempt(request)
        usage.mark_dispatched(legacy)
        usage.mark_unresolved(legacy, "Old, unaddressed review")
        with pytest.raises(transport.ClaudexorModelError):
            client.chat(ASK, MODEL)
    key, = gateway.creates
    assert owed == [{"task_id": TASK}]
    write_task_result(root, TASK, "completed", result="Author verdict remains", review_operations={
        "seat-owner": {"state": "dispatched", "controller": {"pid": 123}, "operations": {"paid-seat": "seat-op"}}})
    life = "alive"
    monkeypatch.setattr(review_operation, "controller_state", lambda *_a, **_kw: life)
    gate["miss"] = False
    gateway.results = [result(knowledge="exact", cash=0.23)]
    for life in ("alive", "unknown"):
        maintenance._reconcile_abandoned_usage(root)
        assert lookups == [key] and not opens and _attempt(root, key)["state"] == "unresolved"

    life = "dead"
    usage_store.forget(root)
    maintenance._reconcile_abandoned_usage(root)
    recovered = _attempt(root, key)
    assert recovered["credit_admissions"] == [ADMISSION] and recovered["credit_operation_id"] == "op-0"
    assert recovered["state"] == "settled" and recovered["cost_usd"] == 0.23 and recovered["cost_final"]
    assert recovered["review_slot_id"] == "paid-seat" and recovered["review_wave_id"] == "review-wave"
    assert load_task_result(root, TASK)["result"] == "Author verdict remains"
    assert _attempt(root, legacy.attempt_id)["state"] == "unresolved"
    assert not obligations.members(root, recovery.REVIEW_RECOVERY_SET)
    maintenance._reconcile_abandoned_usage(root)
    assert gateway.creates == [key] and lookups == [key, key] and len(opens) == 1
    assert not gateway.acks and not gateway.cancels


def test_live_success_discharges_its_review_money_address_without_reopening_it(engine):
    root, gateway, client, _gate, lookups, opens, owed = engine
    gateway.lose_create = False
    review = replace(usage.current_usage_scope(), review_slot_id="paid-seat", review_wave_id="review-wave")
    with usage.usage_scope(review):
        client.chat(ASK, MODEL)
    key, = gateway.creates
    assert owed == [{"task_id": TASK}]
    settled = _attempt(root, key)
    assert settled["state"] == "settled" and settled["credit_admissions"] == [ADMISSION]
    maintenance._reconcile_abandoned_usage(root)
    assert not obligations.members(root, recovery.REVIEW_RECOVERY_SET)
    assert _attempt(root, key) == settled and not lookups and not opens
