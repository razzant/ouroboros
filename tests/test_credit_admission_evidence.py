"""Account credits: exact physical custody, no inferred charge, and an addressed Costs view."""

from datetime import datetime, timezone

import pytest

from ouroboros import credit_admission_evidence as evidence
from ouroboros import llm_claudexor as transport
from ouroboros import usage_store
from ouroboros.delegate_custody_usage import session_attempt_id
from ouroboros.gateway.cost_period import cost_period
from tests._native_model_testing import MODEL, result
from tests._native_model_testing import setup as setup
from tests._usage_store_testing import ledger_rows
from tests._usage_store_testing import root as root

ONE = {"client": "ouroboros", "harnessId": "codex", "profileId": "work", "payerId": "payer-a"}
OTHER = {**ONE, "payerId": "payer-b"}


def _detail(admission, *, op="op-0"):
    return {"id": op, "dispatch": {"creditAdmission": admission}}


@pytest.mark.parametrize("value", [None, [ONE], {**ONE, "payerId": 7}, {**ONE, "profileId": " "},
                                 {key: value for key, value in ONE.items() if key != "client"}])
def test_expected_operation_must_carry_one_complete_control_object(value):
    assert evidence.from_dispatch(_detail(value), "op-0") == {}
    assert evidence.from_dispatch(_detail(ONE, op="foreign"), "op-0") == {}
    assert evidence.from_dispatch({"id": "op-0", "usage": {"creditAdmission": ONE}}, "op-0") == {}
    assert evidence.from_dispatch(_detail({**ONE, "extra": "ignored"}), "op-0") == {
        "credit_admissions": [ONE], "credit_operation_id": "op-0"}


@pytest.mark.parametrize(("prior_unknown", "marker", "settled"), [
    (True, "refused", False), (False, "other", False), (False, "refused", True),
], ids=["older-send-is-still-unknown", "foreign-veto-cannot-hide-send", "settlement-outranks-local-proof"])
def test_review_veto_is_bound_to_its_attempt_without_erasing_other_sends(prior_unknown, marker, settled):
    from types import SimpleNamespace

    from ouroboros.review_custody import _ReviewAttemptHistory, _review_exception_projection
    from ouroboros.transport_custody import ProviderNotDispatched

    history = _ReviewAttemptHistory()
    if prior_unknown:
        history.observe(SimpleNamespace(physical_attempt_capture=SimpleNamespace(
            state="unresolved", attempt_id="earlier", provider="claudexor")))
    refusal = ProviderNotDispatched("Typed host error")
    refusal.physical_attempt_capture = SimpleNamespace(
        state="settled" if settled else "unresolved", provider="claudexor", attempt_id="refused")
    setattr(refusal, evidence.HOST_REFUSAL, marker)
    history.observe(refusal)
    facts, _, _, state, code = _review_exception_projection(refusal, {}, history, {})
    if settled:
        assert state == "settled" and code != "provider_outcome_unknown"
        assert facts["physical_attempt_state"] == "settled"
    else:
        assert state == "custody_lost" and code == "provider_outcome_unknown"
        assert facts["physical_attempt_state"] == "unresolved"


def _engine_credit(monkeypatch, gateway, value):
    detail = gateway.detail

    def with_credit(index):
        row = detail(index)
        row["dispatch"]["creditAdmission"] = value
        return row

    monkeypatch.setattr(gateway, "detail", with_credit)


@pytest.mark.parametrize(("knowledge", "cash", "expected", "final"), [("exact", .25, .25, True),
                                                                       ("unknown", 0, None, False)])
def test_raw_selection_and_price_travel_separately_through_model_operation(setup, monkeypatch, knowledge, cash, expected, final):
    root, gateway, client = setup
    _engine_credit(monkeypatch, gateway, ONE)
    gateway.results = [result(knowledge=knowledge, cash=cash)]
    gateway.results[0]["usage"]["credit_admissions"] = [OTHER]  # not a control observation
    _, usage = client.chat([], MODEL)
    row, = ledger_rows(root)
    assert row["attempt_id"] == gateway.creates[0]
    assert usage["claudexor"]["operation_id"] == row["credit_operation_id"] == "op-0"
    assert row["credit_admissions"] == [ONE] and row["state"] == "settled"
    assert (row["cost_usd"], row["cost_final"]) == (expected, final)
    assert cost_period(root, "24h")["account_credits"] == [
        {"harness": "codex", "profile": "work", "payer": "payer-a", "admissions": 1},
    ]


def test_provider_usage_alone_cannot_create_a_ledger_admission(setup):
    root, gateway, client = setup
    gateway.results[0]["usage"]["credit_admissions"] = [ONE]
    gateway.results[0]["usage"]["credit_operation_id"] = "op-0"
    client.chat([], MODEL)
    row, = ledger_rows(root)
    assert "credit_admissions" not in row and "credit_operation_id" not in row


def test_openai_compatible_usage_extensions_do_not_attest_to_credits(root):
    from ouroboros import usage_accounting as ua
    from ouroboros._usage_response import usage_from_response
    from ouroboros.delegate_custody_usage import ReviewAttemptCosts
    from ouroboros.llm import LLMClient
    from ouroboros.review_session_usage import review_credit_observed
    from tests._usage_store_testing import request

    forged = {"credit_operation_id": "op-0", "credit_admissions": [ONE], "credit_selection_observed": True,
              "attempt_execution": [{"creditAdmissions": [OTHER]}]}
    body = {"id": "example", "model": "example/test", "choices": [
        {"message": {"role": "assistant", "content": "Result"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 321, "completion_tokens": 8, "cost": .24, **forged}}
    provider = "openai-compatible"
    physical = request(root, provider=provider, model=body["model"])
    accounted, _, _ = usage_from_response(body, provider=provider, provider_reported_cost_only=True)
    assert forged.keys().isdisjoint(accounted) and accounted["prompt_tokens"] == 321
    with ua.capture_attempt_ids() as ids:
        ua.execute_physical_attempt(physical, lambda: body)
    message, usage = LLMClient(api_key="unused")._normalize_remote_response(
        body, {"provider": provider, "resolved_model": body["model"]}, skip_cost_fetch=True)
    assert message["content"] == "Result" and usage["prompt_tokens"] == 321
    assert forged.keys().isdisjoint(usage) and forged.keys() <= body["usage"].keys()
    # Even a caller-supplied expansion on the internal accounting path is not a checked engine dispatch.
    r = ua.reserve_attempt(physical)
    ua.mark_dispatched(r)
    ua.settle_attempt(r, {**usage, **forged}, cost_usd=.24, cost_final=True)
    rows = ledger_rows(root)
    assert {row["attempt_id"] for row in rows} == {*ids, r.attempt_id}
    assert all(forged.keys().isdisjoint(row) for row in rows)
    assert next(row for row in rows if row["attempt_id"] == r.attempt_id)["cost_usd"] == .24
    review = ReviewAttemptCosts()
    returned = {**usage, "ledger_attempt_ids": ids, **forged}
    with ua.usage_scope(ua.UsageScope(drive_root=root, non_task_operation=True)):
        review.observe(returned, None)
        assert not review_credit_observed(review.project(returned))
    assert cost_period(root, "24h")["account_credits"] == []


def test_unknown_dispatch_after_selection_keeps_the_observation_without_a_price(setup, monkeypatch):
    root, gateway, client = setup
    _engine_credit(monkeypatch, gateway, ONE)
    gateway.results = [result(outcome="unknown")]
    gateway.dispatch = ["unknown"]
    with pytest.raises(transport.ClaudexorModelError):
        client.chat([], MODEL)
    row, = ledger_rows(root)
    assert row["attempt_id"] == gateway.creates[0]
    assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")
    assert row["credit_admissions"] == [ONE] and row["credit_operation_id"] == "op-0"


def test_recovery_checks_the_operation_and_keeps_admission_on_second_offline_read(setup, monkeypatch):
    root, gateway, client = setup
    _engine_credit(monkeypatch, gateway, ONE)

    def crash(_self, _raw):
        raise OSError("Lost worker before keeping the result")

    monkeypatch.setattr(transport._ModelInvocation, "retain", crash)
    with pytest.raises(OSError, match="Lost worker"):
        client.chat([], MODEL)
    row, = ledger_rows(root)
    assert row["state"] == "unresolved" and "credit_admissions" not in row
    read = gateway.get_model_operation
    with monkeypatch.context() as patch:
        patch.setattr(gateway, "get_model_operation", lambda *args, **kw: {**read(*args, **kw), "id": "foreign"})
        assert transport.recover_model_attempt(root, row, gateway_factory=lambda: gateway) is None
    outcome, reported, price, final = transport.recover_model_attempt(root, row, gateway_factory=lambda: gateway)
    assert outcome == "settled" and price is None and final is False
    assert reported["credit_admissions"] == [ONE] and reported["credit_operation_id"] == "op-0"
    assert transport.recover_model_attempt(root, row, gateway_factory=lambda: pytest.fail("read again")) == (
        outcome, reported, price, final)
    assert gateway.creates == [row["attempt_id"]] and gateway.reads == ["op-0", "op-0"]


@pytest.mark.parametrize(("dispatch", "expected_state"), [("unknown", "settled"), ("not_started", "released")])
def test_terminal_reconciliation_keeps_late_selection_without_monetary_proof(setup, monkeypatch, dispatch, expected_state):
    from ouroboros import claudexor_daemon, terminal_cost_reconciliation
    from ouroboros.task_results import write_task_result

    root, gateway, client = setup

    def crash(_self, _raw):
        raise OSError("Lost worker before retaining its detail")

    monkeypatch.setattr(transport._ModelInvocation, "retain", crash)
    with pytest.raises(OSError, match="Lost worker"):
        client.chat([], MODEL)
    row, = ledger_rows(root)
    assert row["state"] == "unresolved" and "credit_admissions" not in row
    write_task_result(root, "task-one", "completed", root_task_id="task-one", result="Kept partial work.")
    _engine_credit(monkeypatch, gateway, ONE)
    gateway.results = [result(outcome="unknown" if dispatch == "unknown" else "failed")]
    gateway.dispatch = [dispatch]
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kwargs: gateway)
    terminal_cost_reconciliation.reconcile_abandoned_usage(root)
    after, = ledger_rows(root)
    assert (after["attempt_id"], after["state"]) == (row["attempt_id"], expected_state)
    assert (after["credit_admissions"], after["credit_operation_id"]) == ([ONE], "op-0")
    assert after.get("cost_usd") is None and not after.get("cost_final")
    if dispatch == "unknown":
        assert after["settle_reason"] == "abandoned"
    assert gateway.creates == [row["attempt_id"]]


def test_late_credit_evidence_preserves_d14_recovery_hint_and_cash(root):
    from ouroboros import _usage_open_sets as open_sets
    from ouroboros import usage_accounting as usage
    from tests._usage_store_testing import request

    reservation = usage.reserve_attempt(request(root, provider="claudexor", model=MODEL))
    usage.mark_dispatched(reservation)
    assert usage.terminalize_abandoned_attempt(reservation, reason="owner_task_terminal") == "settled"
    aid = reservation.attempt_id
    with usage_store.hold(root) as txn:
        before = txn.attempt(aid)
        cash = txn.summary()
        assert txn.record_recovery(aid, {"outcome": "terminal"}, expected_revision=before["revision"])
        closed = txn.attempt(aid)
        credit = evidence.from_dispatch(_detail(ONE), "op-0")
        assert not txn.record_evidence(aid, credit, expected_revision=before["revision"])
        assert txn.attempt(aid) == closed
        assert txn.record_evidence(aid, credit, expected_revision=closed["revision"])
        observed = txn.attempt(aid)
        assert observed == {**closed, **credit, "revision": closed["revision"] + 1}
        assert observed["transport_outcome"] == "unknown" and observed.get("cost_usd") is None
        assert txn.summary() == cash
        assert txn.conn.execute(f"SELECT {open_sets.CLOSED_REVISION} FROM attempts WHERE attempt_id=?",
                                (aid,)).fetchone()[0] == observed["revision"]
        replacement = evidence.from_dispatch(_detail(OTHER, op="op-1"), "op-1")
        assert txn.record_evidence(aid, replacement, expected_revision=observed["revision"])
        assert txn.attempt(aid) == observed
    settled = usage.settle_attempt(reservation, cost_usd=.25, cost_final=True, expected_revision=observed["revision"])
    assert (settled["settle_reason"], settled["cost_usd"], settled["cost_final"]) == ("late_receipt", .25, True)
    assert (settled["credit_operation_id"], settled["credit_admissions"]) == ("op-0", [ONE])


@pytest.mark.parametrize("review_owned", [False, True])
def test_terminal_session_ledger_keeps_each_attempts_selection_and_unrelated_cash(tmp_path, review_owned):
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.tools import delegate

    # The second execution has real cash but did not carry a credit admission. The failed first one still counts;
    # malformed and partial control evidence never supply another payer or borrow this cash.
    attempts = [
        {"attemptId": "a01", "outcome": "failed", "usageCost": {"cashKnowledge": "unknown"}, "creditAdmissions": [ONE]},
        {"attemptId": "a02", "outcome": "succeeded", "usageCost": {"cashKnowledge": "exact", "cashUsd": .25}},
        {"attemptId": "a03", "outcome": "failed", "usageCost": {"cashKnowledge": "estimated", "cashUsd": .10},
         "creditAdmissions": [OTHER, OTHER, {"payerId": "bad"}]},
    ]
    options = ({"category": "review", "source": "review_substrate", "review_wave_id": "wave", "review_slot_id": "seat"}
               if review_owned else {})
    entry = delegate._RunCustody(run_id="run-credits", task_id="task-credits", route_id="claudexor::codex", model="m",
                                 project_id="p", project_owned=False, root_task_id="task-credits", ledger_root=str(tmp_path),
                                 **options)
    detail = {"summary": {"runId": entry.run_id, "state": "failed", "spendUsd": 100}, "attemptExecution": attempts}
    assert entry.review_owned is review_owned
    assert record_terminal_money(tmp_path, entry, detail)["ledger_recorded"]
    with usage_store.read(tmp_path) as txn:
        row = txn.attempt(session_attempt_id(entry.run_id))
    assert row["run_id"] == entry.run_id and row["attempt_execution"] == attempts
    assert "credit_admissions" not in row and "credit_operation_id" not in row
    assert (row["cost_usd"], row["cost_estimated"], row["cost_partial"], row["cost_final"]) == (.35, True, True, False)
    assert row["review_slot_id"] == ("seat" if review_owned else "")
    assert cost_period(tmp_path, "24h")["account_credits"] == [
        {"harness": "codex", "profile": "work", "payer": "payer-b", "admissions": 2},
        {"harness": "codex", "profile": "work", "payer": "payer-a", "admissions": 1},
    ]


def test_cost_period_excludes_admissions_outside_both_bounds(tmp_path, monkeypatch):
    from ouroboros.usage_accounting import record_subscription_session

    now = datetime(2026, 12, 15, 8, 0, 0, 500_000, tzinfo=timezone.utc)
    stamps = ("2026-12-14T08:00:00.499999+00:00", "2026-12-14T08:00:00.500000+00:00", now.isoformat())
    for suffix, stamp in enumerate(stamps):
        monkeypatch.setattr(usage_store, "utc_now_iso", lambda: stamp)
        record_subscription_session(f"run-{suffix}", drive_root=tmp_path, route="claudexor::codex", model="m",
                                    task_id="t", attempt_execution=[{"creditAdmissions": [ONE]}])
    view = cost_period(tmp_path, "24h", now=now.timestamp())
    assert view["models"] == []
    assert view["account_credits"] == [
        {"harness": "codex", "profile": "work", "payer": "payer-a", "admissions": 1},
    ]
