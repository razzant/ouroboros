"""Task money includes execution coverage, without manufacturing ledger rows."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import usage_accounting as usage
from ouroboros.cost_projection import cost_display
from supervisor.state import reconstruct_task_cost
from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport, fake_route  # noqa: F401


def start(root, run="run-one", task="task-one", tree="task-one", **fields):
    entry = custody.RunCustody(run_id=run, task_id=task, root_task_id=tree,
                               route_id="test", **fields)
    assert custody.record_started(root, entry)
    return entry


def attempts():
    return [{"usageCost": {"cashUsd": 2, "cashKnowledge": "exact"}},
            {"usageCost": {"cashUsd": None, "cashKnowledge": "unknown"}}]


def unknown_cash_reply(state="interrupted", *, spend=None, attempts=None, **budget):
    """A control reply whose engine states that the run's cash is unknown: the vendor's list price is only a valuation.
    ``spend`` is an amount no such reply should carry; a run stopped before its telemetry has no ``attemptExecution``."""
    return {"summary": {"state": state, "spendUsd": spend, "spendEstimated": True,
                        "outcomeFacts": {"lifecycle": state, "reason": state}},
            "budget": {"source": "events", "cashKnowledge": "unknown", "spendUsd": spend, "controllableSpendUsd": None,
                       "remainingUsd": None, "estimated": True, "valuationUsd": 3.21,
                       "valuationKnowledge": "estimated", **budget},
            **({} if attempts is None else {"attemptExecution": attempts})}


def cash_reply(spend, *, estimated=False, **budget):
    """A reply that prices the run; without ``cashKnowledge`` it is an older engine's."""
    return {"summary": {"state": "succeeded", "spendUsd": spend, "spendEstimated": estimated},
            "budget": {"source": "events", "spendUsd": spend, "estimated": estimated, "valuationUsd": 3.21, **budget}}


def card_consumers(frames):
    """The task card's own JS words for real producer frames: label and detail, frame as context."""
    import json
    import subprocess
    from pathlib import Path

    script = """
        import fs from 'node:fs';
        import {taskCostMeta, costPresentationDetail} from './web/modules/chat_activity.js';
        const frames = JSON.parse(fs.readFileSync(0, 'utf8'));
        console.log(JSON.stringify(frames.map(frame => ({label: taskCostMeta(frame),
            detail: costPresentationDetail(frame.cost_presentation, frame)}))));
    """
    rendered = subprocess.run(['node', '--input-type=module', '-e', script], cwd=Path(__file__).parents[1],
                              input=json.dumps(frames), capture_output=True, text=True, check=True)
    return json.loads(rendered.stdout)


@pytest.mark.parametrize("ambiguous_failure", [False, True])
def test_accepted_pending_start_is_not_free_and_final(tmp_path, ambiguous_failure):
    assert custody.record_start_requested(tmp_path, invocation_id="pending", task_id="task-one",
                                          root_task_id="task-one", request={"prompt": "work"}, route="test")
    if ambiguous_failure:
        assert custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": "pending", "task_id": "task-one",
                                                           "definite": False})
    fields = reconstruct_task_cost("task-one", fields=True, drive_root=tmp_path)
    assert fields["cost_final"] is False
    assert fields["cost_presentation"]["accounting_open"] is True
    assert fields["cost_presentation"]["has_rows"] is False
    assert fields["accounted_upper_bound_usd"] is None
    assert usage.read_usage_records(tmp_path) == []


def test_live_run_keeps_root_subtotal_open_without_charging_it(tmp_path):
    start(tmp_path, task="child", tree="root")
    usage.record_subscription_session("paid", drive_root=tmp_path, route="test", task_id="root",
                                       root_task_id="root", spend_usd=2)
    summary = usage.usage_breakdown(tmp_path, include_custody=True, root_task_id="root")
    assert summary["cost_final"] is False
    assert summary["settled_usd"] == 2
    assert summary["attempt_counts"] == {"settled": 1}
    assert summary["non_final_rows"] == 0


def test_terminal_custody_claim_without_receipt_is_not_money(tmp_path):
    entry = start(tmp_path)
    assert custody.emit(tmp_path, custody.LEDGER_RECORDED, {"run_id": entry.run_id, "task_id": entry.task_id})
    assert custody.emit(tmp_path, custody.SETTLED, {"run_id": entry.run_id, "task_id": entry.task_id,
                                                  "state": "succeeded", "cost_usd": 0, "cost_final": True})
    assert reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)["cost_final"] is False


def test_another_tasks_receipt_cannot_close_the_held_run(tmp_path):
    entry = start(tmp_path)
    usage.record_subscription_session(entry.run_id, drive_root=tmp_path, route="test", task_id="foreign",
                                       root_task_id="foreign", spend_usd=0)
    custody.emit(tmp_path, custody.SETTLED, {"run_id": entry.run_id, "task_id": entry.task_id, "state": "succeeded"})
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    assert fields["cost_final"] is False
    assert fields["cost_custody"]["unrecorded_run_ids"] == [entry.run_id]
    assert fields["cost_presentation"]["has_rows"] is False


def test_collector_keeps_exact_debit_and_unpriced_remainder(tmp_path):
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.tools.delegate_terminal_evidence import _reported_cost

    entry = start(tmp_path)
    detail = {"summary": {"state": "succeeded", "spendUsd": 2, "spendEstimated": True},
              "attemptExecution": attempts()}
    assert record_terminal_money(tmp_path, entry, detail)["ledger_recorded"]
    row, = usage.read_usage_records(tmp_path)
    assert row["cost_usd"] == 2
    assert row["reservation_upper_bound_usd"] is None
    summary = usage.usage_breakdown(tmp_path, include_custody=True, task_id=entry.task_id)
    assert summary["unknown_unmetered"] == 1
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    assert fields["cost_presentation"]["has_unpriced"] is True
    assert fields["cost_presentation"]["tracked_final"] is True
    assert "upper bound" not in cost_display(fields)
    assert "Tracked" in cost_display(fields)
    nanny = _reported_cost(detail["summary"], attempt_execution=attempts())
    assert nanny["cost_usd"] == 2 and nanny["cost_final"] is False
    assert "ESTIMATED" not in nanny["note"]


EXACT_ATTEMPT = {"usageCost": {"cashUsd": 2, "cashKnowledge": "exact"}}


@pytest.mark.parametrize("detail,amount,final,partial", [
    pytest.param(unknown_cash_reply(), None, False, True, id="unknown-events-interrupted"),
    pytest.param(unknown_cash_reply("failed"), None, False, True, id="unknown-events-failed"),
    pytest.param(unknown_cash_reply("succeeded", source="decision"), None, False, True, id="unknown-decision-succeeded"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[]), None, False, True, id="unknown-no-attempts"),
    pytest.param(unknown_cash_reply(spend=3.21), None, False, True, id="unknown-beside-an-amount"),
    pytest.param(unknown_cash_reply(spend=0), None, False, True, id="unknown-beside-a-zero"),
    pytest.param(unknown_cash_reply(attempts=[{"usageCost": {"cashUsd": 0, "cashKnowledge": "unknown"}}]),
                 None, False, True, id="unknown-attempt"),
    pytest.param(unknown_cash_reply(attempts=attempts()), 2, False, True, id="known-part-and-unknown-attempt"),
    pytest.param(unknown_cash_reply(attempts=[EXACT_ATTEMPT]), 2, False, True, id="known-part-of-an-unknown-total"),
    pytest.param(cash_reply(1.25, estimated=True), 1.25, False, False, id="older-engine-estimate"),
    pytest.param(cash_reply(1.25), 1.25, True, False, id="older-engine-exact"),
    pytest.param({"summary": {"state": "interrupted", "spendUsd": 1.25, "spendEstimated": True}},
                 1.25, False, False, id="older-engine-without-budget"),
    pytest.param(cash_reply(1.25, cashKnowledge="exact"), 1.25, True, False, id="exact"),
    pytest.param(cash_reply(1.25, estimated=True, cashKnowledge="estimated"), 1.25, False, False, id="estimated"),
    pytest.param(cash_reply(0, cashKnowledge="exact"), 0, True, False, id="exact-zero"),
    pytest.param({**cash_reply(9, cashKnowledge="exact"), "attemptExecution": [EXACT_ATTEMPT]}, 2, True, False,
                 id="exact-attempts-win"),
])
def test_every_surface_states_the_engines_own_cash_knowledge(tmp_path, detail, amount, final, partial):
    """Ledger, budget, delegation receipt, review and delegate_wait: one amount, one finality, and unknown is no $0."""
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.delegate_evidence import task_execution_evidence
    from ouroboros.review_session_usage import incomplete_review_cash, session_usage_chain
    from ouroboros.tools.delegate_terminal_evidence import _reported_cost

    usage.record_subscription_session("paid", drive_root=tmp_path, route="test", task_id="task-one",
                                      root_task_id="task-one", spend_usd=2)
    assert usage.usage_projection(tmp_path, global_limit_usd=10)["remaining_known_usd"] == 8
    assert record_terminal_money(tmp_path, start(tmp_path), detail)["ledger_recorded"]

    row = usage.read_usage_records(tmp_path)[1]
    bound = None if partial else amount
    assert (row["cost_usd"], row["reservation_upper_bound_usd"], row["cost_final"]) == (amount, bound, final)
    assert row["pricing_known"] is (amount is not None) and "cost_invalid" not in row  # undisclosed, not malformed
    after = usage.usage_projection(tmp_path, global_limit_usd=10)
    assert after["remaining_known_usd"] == 8 - (amount or 0) and after["unknown_unmetered"] == int(partial)
    assert after["cost_final"] is final
    fields = reconstruct_task_cost("task-one", fields=True, drive_root=tmp_path)
    assert fields["cost_presentation"]["has_unpriced"] is partial

    receipt = task_execution_evidence(tmp_path, "task-one")
    assert (receipt["subscription_cost_usd"], receipt["subscription_cost_partial"]) == (amount, partial)
    chain = session_usage_chain("run-one", requested_route="test", observed_attempt=None, summary=detail["summary"],
                                attempt_execution=detail.get("attemptExecution"), budget=detail.get("budget"), previous=[])
    assert (chain["cost_disclosed_usd"], chain["cost_final"], chain["cost_partial"]) == (amount, final, partial)
    assert incomplete_review_cash(chain) is not final
    told = _reported_cost(detail["summary"], attempt_execution=detail.get("attemptExecution"), budget=detail.get("budget"))
    assert (told["cost_usd"], told["cost_final"]) == (amount, final)


def usage_cost(cash, knowledge, *, valuation=0, unknown=0):
    return {"cashUsd": cash, "cashKnowledge": knowledge, "valuationUsd": valuation,
            "valuationKnowledge": "unknown" if unknown or not valuation else "estimated", "unknownUsd": unknown}


def crashed(*costs):
    """Attempts of a run stopped before its telemetry: the engine knows only their identity and amounts."""
    return [{"attemptId": f"a{i:02d}", "harnessId": "test", "usageCost": cost} for i, cost in enumerate(costs, 1)]


def included(cost, **basis):
    return {**crashed(cost)[0], "processingCostBasis": {"kind": "included", "source": "allowance", **basis}}


def settle_and_read(root, detail):
    """Book ``detail`` as a reviewer session and return (row, ledger projection, review reading, seat measured).

    Every reading is taken before booking, after it and after the same reply is collected again; they must agree."""
    from ouroboros import usage_store
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.review_price import REVIEW_USAGE_CATEGORY
    from ouroboros.review_session_usage import session_usage_chain

    def review(**ledger):
        chain = session_usage_chain("run-one", requested_route="test", observed_attempt=None, summary=detail["summary"],
                                    attempt_execution=detail.get("attemptExecution"), budget=detail.get("budget"),
                                    previous=[], **ledger)
        return {key: chain[key] for key in ("cost", "cost_disclosed_usd", "cost_partial", "cost_final")}

    entry = start(root, category=REVIEW_USAGE_CATEGORY, review_wave_id="wave", review_slot_id="critic")
    entry.model = "observed"
    seen = [review()]
    for _ in range(2):
        entry.ledger_recorded = entry.settled = False
        assert record_terminal_money(root, entry, detail)["ledger_recorded"]
        seen += [review(ledger_root=root, entry=entry), usage.read_usage_records(root)]
    assert seen[0] == seen[1] == seen[3] and seen[2] == seen[4] and len(seen[2]) == 1
    with usage_store.read(root) as txn:
        (seat,) = txn.review_seat_costs("category=?", (REVIEW_USAGE_CATEGORY,), limit=5)
    return seen[2][0], usage.usage_projection(root, global_limit_usd=10), seen[0], bool(seat["priced"])


ORDINARY = included(usage_cost(0, "unknown", valuation=5), debit="unobserved")
PROVEN_ZERO = included(usage_cost(0, "exact", unknown=2))  # the engine's own case: plan work, a vendor figure of unknown basis
UNCHOSEN_SPEED = included(usage_cost(0, "exact", unknown=2), kind="unknown")  # no speed was requested: the engine marks no plan work
UNMARKED_CODEX = included(usage_cost(0, "unknown"), kind="unknown", debit="unobserved")  # the same request on Codex
PLAN, OPEN = "subscription", "unknown"


# ``known``: the cash that counts. ``rest``: what the review says of the remainder (None: nothing remains open).
@pytest.mark.parametrize("detail,known,final,rest", [
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(0, "unknown", valuation=5))), None, False, OPEN, id="valuation"),
    pytest.param({**cash_reply(2, estimated=True, cashKnowledge="estimated"),
                  "attemptExecution": crashed(usage_cost(2, "estimated"))}, 2, False, None, id="payment"),
    pytest.param({**cash_reply(2, estimated=True, cashKnowledge="estimated"), "attemptExecution": [
        *crashed(usage_cost(2, "estimated")), {"attemptId": "a02", "harnessId": "test"}]}, 2, False, OPEN, id="payment-beside-a-silent-attempt"),
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(.25, "estimated", valuation=.5))),
                 .25, False, OPEN, id="payment-and-valuation"),
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(.25, "estimated"), usage_cost(0, "unknown", valuation=.5))),
                 .25, False, OPEN, id="payment-and-valuation-apart"),
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(.25, "estimated", unknown=.5))),
                 .25, False, OPEN, id="payment-and-unclassified"),
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(0, "unknown", unknown=.5))), None, False, OPEN, id="unclassified"),
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(0, "exact"), usage_cost(2, "estimated"))),
                 2, False, OPEN, id="zero-then-payment"),
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(0, "exact"), usage_cost(0, "unknown"))),
                 None, False, OPEN, id="a-known-zero-is-no-known-part"),
    pytest.param(cash_reply(0, cashKnowledge="exact"), 0, True, None, id="all-settled-at-zero"),
    pytest.param(cash_reply(.25), .25, True, None, id="older-cash"),
    pytest.param(cash_reply(.25, estimated=True), .25, False, None, id="older-amount-of-unrecorded-meaning"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[ORDINARY]), None, False, PLAN, id="codex-or-grok"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[included(usage_cost(0, "exact")), ORDINARY]),
                 None, False, PLAN, id="wholly-included-beside-an-exact-zero"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[
        ORDINARY, included(usage_cost(0, "unknown", unknown=.5), debit="unobserved")]), None, False, OPEN, id="included-but-one-unclassified"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[ORDINARY, *crashed(usage_cost(0, "unknown"))]),
                 None, False, OPEN, id="included-but-one-unmarked"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[ORDINARY, *crashed(usage_cost(.25, "exact"))]),
                 .25, False, OPEN, id="included-beside-a-payment"),
    *(pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[included(usage_cost(0, "exact")), other]),
                   None, False, OPEN, id=f"exact-plan-zero-beside-{name}") for name, other in {
        "paid-credits": included(usage_cost(0, "unknown"), kind="paid_credits"),
        "unclassified": crashed(usage_cost(0, "unknown", unknown=.5))[0],
        "unmarked": crashed(usage_cost(0, "unknown"))[0]}.items()),
    pytest.param({**cash_reply(0, cashKnowledge="exact"), "attemptExecution": [PROVEN_ZERO]}, 0, True, None,
                 id="exact-plan-zero-keeps-its-unclassified-amount"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[PROVEN_ZERO]), None, False, OPEN,
                 id="exact-plan-zero-under-an-unknown-total"),
    pytest.param({**cash_reply(0, cashKnowledge="exact"), "attemptExecution": [UNCHOSEN_SPEED]}, 0, True, None,
                 id="exact-zero-of-an-unchosen-speed"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[UNCHOSEN_SPEED]), None, False, OPEN,
                 id="unchosen-speed-under-an-unknown-total"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[
        included(usage_cost(0, "unknown", unknown=2), kind="unknown")]),
                 None, False, OPEN, id="unchosen-speed-of-unknown-cash"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[UNMARKED_CODEX]), None, False, OPEN,
                 id="codex-without-a-chosen-speed"),
    pytest.param({**cash_reply(None, estimated=True), "attemptExecution": [included(usage_cost(0, "unknown", unknown=.5))]},
                 None, False, OPEN, id="unclassified-without-the-budget-field"),
    pytest.param({**cash_reply(2, estimated=True, cashKnowledge="estimated"),
                  "attemptExecution": [included(usage_cost(2, "estimated", unknown=.5))]}, 2, False, OPEN, id="unclassified-beside-estimated-budget"),
    pytest.param({**cash_reply(None, estimated=True), "attemptExecution": [
        {"usageCost": {"cashUsd": 0, "cashKnowledge": "unknown"}}]}, None, False, PLAN, id="older-attempt-without-the-fields"),
    pytest.param(unknown_cash_reply(attempts=crashed(usage_cost(2, "unknown", valuation=5))), 2, False, OPEN,
                 id="known-part-named-by-an-attempt-of-unknown-cash"),
    pytest.param(unknown_cash_reply("succeeded", source="decision", attempts=[included(usage_cost(0, "estimated"))]),
                 None, False, OPEN, id="estimated-zero-is-no-plan-work"),
    pytest.param({**cash_reply(None, estimated=True), "attemptExecution": [included(usage_cost(0, "assumed"))]},
                 None, False, OPEN, id="zero-of-unrecognized-knowledge"),
    pytest.param({**cash_reply(None, estimated=True), "attemptExecution": [included(usage_cost(2, "assumed"))]},
                 None, False, OPEN, id="amount-of-unrecognized-knowledge"),
    pytest.param({**cash_reply(5), "attemptExecution": crashed(usage_cost(None, "unknown"))}, None, False, OPEN,
                 id="summary-amount-beside-silent-attempts"),
])
def test_ledger_and_review_agree_on_what_the_engine_knows(tmp_path, detail, known, final, rest):
    row, ledger, review, measured = settle_and_read(tmp_path, detail)
    assert (row["cost_usd"], row["cost_final"]) == (known, final)
    assert row["reservation_upper_bound_usd"] == (known if rest is None else None)
    assert ledger["remaining_known_usd"] == 10 - (known or 0) and ledger["cost_final"] is final
    assert ledger["unknown_unmetered"] == int(rest is not None)
    assert (review["cost_disclosed_usd"], review["cost_final"], review["cost_partial"]) == (known, final, rest == OPEN)
    assert measured is (final or rest == PLAN)


@pytest.mark.parametrize("first,later,amount", [
    (unknown_cash_reply(), cash_reply(5), None),
    (cash_reply(1.25, cashKnowledge="exact"), unknown_cash_reply(), 1.25),
], ids=["unknown-then-amount", "amount-then-unknown"])
def test_a_later_reading_never_departs_from_the_booked_row(tmp_path, first, later, amount):
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.delegate_evidence import task_execution_evidence
    from ouroboros.review_session_usage import session_usage_chain

    entry = start(tmp_path)
    first["summary"]["state"] = later["summary"]["state"] = "failed"
    with pytest.MonkeyPatch.context() as patch:  # the row lands, its settled receipt does not
        emit = custody.emit
        patch.setattr(custody, "emit", lambda root, kind, row: kind != custody.SETTLED and emit(root, kind, row))
        assert record_terminal_money(tmp_path, entry, first)["settled"] is False
    booked = usage.read_usage_records(tmp_path)
    assert record_terminal_money(tmp_path, entry, later)["settled"] is True
    assert usage.read_usage_records(tmp_path) == booked and len(booked) == 1 and booked[0]["cost_usd"] == amount
    receipt = task_execution_evidence(tmp_path, "task-one")
    assert receipt["subscription_cost_usd"] == amount and receipt["subscription_cost_partial"] is (amount is None)
    chain = session_usage_chain("run-one", requested_route="test", observed_attempt=None, summary=later["summary"],
                                attempt_execution=None, budget=later["budget"], previous=[], ledger_root=tmp_path, entry=entry)
    assert chain["cost_disclosed_usd"] == amount and chain["cost_partial"] is (amount is None)


@pytest.mark.parametrize("first,later,amount", [
    (unknown_cash_reply(), cash_reply(5), None),
    (cash_reply(1.25, cashKnowledge="exact"), unknown_cash_reply(), 1.25),
], ids=["unknown-then-amount", "amount-then-unknown"])
def test_a_booked_row_that_cannot_be_read_keeps_its_settlement_owed(tmp_path, monkeypatch, first, later, amount):
    """The row may state another amount than this reading, so neither is written into the one final receipt."""
    from ouroboros import usage_store
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.review_session_usage import session_usage_chain
    from ouroboros.store import StoreBusy

    entry = start(tmp_path)
    usage.record_subscription_session(entry.run_id, drive_root=tmp_path, route=entry.route_id, task_id=entry.task_id,
        root_task_id=entry.root_task_id, spend_usd=first["summary"]["spendUsd"], budget=first["budget"])

    def busy(*_args, **_kwargs):
        raise StoreBusy("synthetic ledger contention", reason="contention")

    later["summary"]["state"] = "failed"
    with monkeypatch.context() as patch:
        patch.setattr(usage_store, "read", busy)
        owed = record_terminal_money(tmp_path, entry, later)
        chain = session_usage_chain("run-one", requested_route="test", observed_attempt=None, summary=later["summary"],
                                    attempt_execution=None, budget=later["budget"], previous=[], ledger_root=tmp_path, entry=entry)
    assert owed["settled"] is False and owed["ledger_recorded"] is True and not entry.settled
    assert (chain["cost_disclosed_usd"], chain["cost_final"], chain["cost_partial"]) == (None, False, True)
    assert chain["cost_unread"] is True and "cost_unsettled" not in chain  # not read, which is no correction to unknown
    assert record_terminal_money(tmp_path, entry, later)["settled"] is True
    assert entry.settled and custody.replay(tmp_path)["run-one"].cost_usd == amount
    assert [row["cost_usd"] for row in usage.read_usage_records(tmp_path)] == [amount]


@pytest.mark.parametrize("basis,covered", [("paid_credits", False), ("cash", False), ("included", True)])
def test_a_booked_row_says_itself_whether_its_missing_amount_is_plan_work(tmp_path, basis, covered):
    """A row booked before the marker existed; the later reading of the same run claims the opposite."""
    from ouroboros.review_session_usage import incomplete_review_cash, session_usage_chain

    row, later = ([included(usage_cost(0, "unknown"), kind=kind)]
                  for kind in (basis, "paid_credits" if covered else "included"))
    usage.record_subscription_session("run-one", drive_root=tmp_path, route="test", task_id="task-one",
                                      root_task_id="task-one", attempt_execution=row)
    assert not usage.read_usage_records(tmp_path)[0].get("cost_unsettled")
    route = {"requested_route": "test", "observed_attempt": None, "ledger_root": tmp_path, "entry": start(tmp_path)}
    first = session_usage_chain("run-one", **route, summary={"state": "failed"}, attempt_execution=later, previous=[])
    assert first["cost_disclosed_usd"] is None and first["cost_partial"] is not covered
    assert first["attempt_execution"] == later
    chain = session_usage_chain("run-two", **{**route, "entry": None}, summary={"state": "succeeded"}, previous=[first],
                                attempt_execution=crashed(usage_cost(2, "exact")))
    assert (chain["cost_disclosed_usd"], chain["cost_final"], chain["cost_partial"]) == (2, covered, not covered)
    assert incomplete_review_cash(chain) is not covered


def test_a_row_of_another_task_states_no_price_of_this_run(tmp_path):
    """The run's ID finds a row somebody else paid for: its amount is not this run's, and no later reading changes that."""
    from ouroboros.delegate_evidence import task_execution_evidence
    from ouroboros.owner_stop_receipt import capture_receipt
    from ouroboros.review_session_usage import session_usage_chain
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_result

    from ouroboros.delegate_collection import collect_terminal

    write_task_result(tmp_path, "task-one", "running", root_task_id="task-one")
    entry = start(tmp_path)
    usage.record_subscription_session(entry.run_id, drive_root=tmp_path, route="test", task_id="foreign",
                                      root_task_id="foreign", spend_usd=5)
    assert custody.emit(tmp_path, custody.LEDGER_RECORDED, {"run_id": entry.run_id, "task_id": entry.task_id})
    reply = {**cash_reply(2), "lastSeq": 4, "primaryOutput": {"text": "answer", "bytes": 6, "truncated": False}}
    reply["summary"].update(runId=entry.run_id, effectiveAccess="readonly")
    collect_terminal(tmp_path, entry.run_id, detail=reply)
    settled = custody.replay(tmp_path)[entry.run_id]
    evidence = task_execution_evidence(tmp_path, entry.task_id)
    [run] = capture_receipt(tmp_path, entry.task_id, {}, stop=("task-one", "ci_stop"))["owner_stop_children"]["runs"]
    answer = retained_terminal_result(SimpleNamespace(task_id="task-one", drive_root=tmp_path, budget_drive_root=tmp_path,
                                                      task_metadata={}), entry.run_id)
    amounts = (settled.cost_usd, evidence["subscription_cost_usd"], run["accounting"]["cost_usd"], answer["cost"]["cost_usd"])
    assert settled.settled and amounts == (None,) * 4
    assert evidence["subscription_cost_partial"] is True and "subscription_cost_unread" not in evidence
    assert "cost_unread" not in run["accounting"] and run["accounting"]["cost_final"] is False
    chain = session_usage_chain(entry.run_id, requested_route="test", observed_attempt=None, summary=reply["summary"],
                                attempt_execution=None, budget=reply["budget"], previous=[], ledger_root=tmp_path, entry=settled)
    assert (chain["cost_disclosed_usd"], chain["cost_final"], chain["cost_partial"]) == (None, False, True)
    assert "cost_unread" not in chain


@pytest.mark.parametrize("booked", [True, False])
def test_a_later_credit_selection_never_reopens_a_session_booked_as_plan_work(tmp_path, booked):
    """The booked row decides; an unbooked session is still judged by what its reading selected."""
    from ouroboros.review_session_usage import incomplete_review_cash, review_cost_facts, session_usage_chain

    entry = start(tmp_path)
    if booked:
        usage.record_subscription_session(entry.run_id, drive_root=tmp_path, route="test", task_id=entry.task_id,
            root_task_id=entry.root_task_id, attempt_execution=[included(usage_cost(0, "unknown"))])
    later = [{**included(usage_cost(0, "unknown")), "creditAdmissions": [
        {"client": "review", "harnessId": "test", "profileId": "profile", "payerId": "payer"}]}]
    chain = session_usage_chain(entry.run_id, requested_route="test", observed_attempt=None, summary={"state": "succeeded"},
                                attempt_execution=later, previous=[], ledger_recorded=booked, ledger_root=tmp_path, entry=entry)
    assert chain["attempt_execution"] == later  # the later selection stays readable as evidence
    assert incomplete_review_cash(chain) is not booked
    assert review_cost_facts(chain["cost"], route="agent_session", incomplete=incomplete_review_cash(chain),
                             credit_selected=chain.get("credit_selection_observed") is True) == {
        "cost_usd": None, "cost_kind": "subscription" if booked else "unknown"}


def test_receipt_and_terminal_observation_close_money_despite_cleanup_hold(tmp_path):
    from ouroboros import delegate_custody_current as current
    from ouroboros.delegate_collection import record_terminal_money

    entry = start(tmp_path, snapshot_id="held", project_owned=True)
    record_terminal_money(tmp_path, entry, {"summary": {"state": "succeeded", "spendUsd": 0}})
    assert entry.run_id in current.runs(tmp_path, "state=?", (current.HELD,))
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    assert fields["accounted_upper_bound_usd"] == 0
    assert fields["cost_final"] is True
    assert fields["cost_presentation"]["accounting_open"] is False


def test_closed_absent_is_unknown_execution_cost_without_ledger_row(tmp_path):
    entry = start(tmp_path)
    custody.emit(tmp_path, custody.CLOSED_ABSENT, {"run_id": entry.run_id, "task_id": entry.task_id})
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    assert fields["cost_final"] is False
    assert fields["cost_custody"]["unrecorded_run_ids"] == [entry.run_id]
    assert fields["cost_presentation"]["has_rows"] is False


def test_collector_write_failure_and_ledger_to_custody_handoff(tmp_path, monkeypatch):
    from ouroboros.delegate_collection import record_terminal_money

    entry = start(tmp_path)
    record = usage.record_subscription_session
    def fail(*a, **kw):
        raise OSError("synthetic receipt write failure")
    monkeypatch.setattr(usage, "record_subscription_session", fail)
    detail = {"summary": {"state": "succeeded", "spendUsd": 2}}
    assert record_terminal_money(tmp_path, entry, detail)["ledger_recorded"] is False
    assert reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)["cost_final"] is False
    observations = []
    def write_then_read(*a, **kw):
        result = record(*a, **kw)
        observations.append(reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path))
        return result
    monkeypatch.setattr(usage, "record_subscription_session", write_then_read)
    assert record_terminal_money(tmp_path, entry, detail)["ledger_recorded"] is True
    assert observations[0]["accounted_upper_bound_usd"] == 2
    assert observations[0]["cost_final"] is False  # custody read preceded terminal publication
    assert reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)["cost_final"] is True
    assert len(usage.read_usage_records(tmp_path)) == 1


def test_settlement_between_custody_and_money_read_is_conservative(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_current as current
    from ouroboros.delegate_collection import record_terminal_money

    entry = start(tmp_path)
    observe = current.task_snapshot
    def finish_after_snapshot(*a, **kw):
        snapshot = observe(*a, **kw)
        record_terminal_money(tmp_path, entry, {"summary": {"state": "succeeded", "spendUsd": 3}})
        return snapshot
    monkeypatch.setattr(current, "task_snapshot", finish_after_snapshot)
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    assert fields["accounted_upper_bound_usd"] == 3
    assert fields["cost_final"] is False
    assert fields["cost_custody"]["unrecorded_run_ids"] == []
    monkeypatch.setattr(current, "task_snapshot", observe)
    assert reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)["cost_final"] is True


def test_receipts_and_amounts_share_one_ledger_transaction(tmp_path, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.delegate_collection import record_terminal_money

    entry = start(tmp_path)
    record_terminal_money(tmp_path, entry, {"summary": {"state": "succeeded", "spendUsd": 2}})
    reads = []
    original = usage_store.read
    @contextlib.contextmanager
    def counted(*a, **kw):
        with original(*a, **kw) as txn:
            seen = []
            class View:
                def __getattr__(self, key): return getattr(txn, key)
                def bucket(self, *a, **kw):
                    seen.append("amount")
                    return txn.bucket(*a, **kw)
                def summary_rows(self, *a, **kw):  # the amounts captured in one step (store_capture)
                    seen.append("amount")
                    return txn.summary_rows(*a, **kw)
                def attempt_rows(self, *a, **kw):
                    seen.append("receipt")
                    return txn.attempt_rows(*a, **kw)
            yield View()
            reads.append(seen)
    monkeypatch.setattr(usage_store, "read", counted)
    assert reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)["cost_final"] is True
    assert len(reads) == 1 and "amount" in reads[0] and "receipt" in reads[0]


def test_a_trees_receipts_are_one_statement_and_a_peers_run_asks_none(tmp_path, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.delegate_collection import record_terminal_money

    start(tmp_path, run="letter", task="peer", tree="peer",
          engine_ref={"kind": "peer", "place_id": "place", "link_id": "link"})
    for spend in range(3):
        entry = start(tmp_path, run=f"run-{spend}", task="root", tree="root")
        if spend:  # the first run still owes its receipt
            record_terminal_money(tmp_path, entry, {"summary": {"state": "succeeded", "spendUsd": spend}})
    asked = []
    for name in ("attempt", "attempt_rows"):
        real = getattr(usage_store.Txn, name)
        monkeypatch.setattr(usage_store.Txn, name, lambda *a, real=real, **kw: (asked.append(a[1]), real(*a, **kw))[1])
    tree = usage.usage_breakdown(tmp_path, root_task_id="root", include_custody=True)
    assert len(asked) == 1, asked
    assert tree["settled_usd"] == 3 and tree["cost_custody"]["unrecorded_run_ids"] == ["run-0"]
    asked.clear()
    peer = usage.usage_breakdown(tmp_path, root_task_id="peer", include_custody=True)
    assert asked == [] and peer["cost_custody"]["unrecorded_run_ids"] == [], "it is booked on the receiving Ouroboros"


def test_own_tree_sibling_and_review_scopes(tmp_path):
    from supervisor.events_task_done import _authoritative_terminal_cost

    start(tmp_path, task="child", tree="root")
    start(tmp_path, run="review", task="root", tree="root", category="review", source="independent_review",
          review_slot_id="seat")
    start(tmp_path, run="elsewhere", task="foreign", tree="foreign")
    sibling = reconstruct_task_cost("sibling", fields=True, drive_root=tmp_path)
    assert sibling["cost_final"] is True and sibling["cost_presentation"]["accounting_open"] is False
    own = reconstruct_task_cost("child", fields=True, drive_root=tmp_path)
    assert own["cost_custody"]["open_run_ids"] == ["run-one"]
    root = _authoritative_terminal_cost("root", {}, {}, {}, tmp_path)
    assert root["cost_custody"]["open_run_ids"] == ["review", "run-one"]
    assert root["cost_presentation"]["scope"] == "root_tree"
    assert root["cost_final"] is False and root["cost_with_children_partial"] is True


def test_grouped_root_buckets_keep_their_addressed_coverage(tmp_path):
    from ouroboros.task_results import write_task_result

    for tree in ("root-a", "root-b"):
        write_task_result(tmp_path, tree, "running", root_task_id=tree)
        usage.record_subscription_session(tree, drive_root=tmp_path, route="test", task_id="same-task",
                                           root_task_id=tree, spend_usd=1)
    start(tmp_path, task="same-task", tree="root-a")
    summary = usage.usage_breakdown(tmp_path, include_custody=True, task_id="same-task")
    assert summary["cost_final"] is False
    assert summary["by_root"]["root-a"]["cost_final"] is False
    assert summary["by_root"]["root-b"]["cost_final"] is True
    assert summary["by_task"]["same-task"]["cost_final"] is False


def test_split_execution_custody_and_canonical_ledger(tmp_path):
    from ouroboros.delegate_collection import record_terminal_money
    from supervisor.events_task_done import _authoritative_terminal_cost, _terminal_cost_probe

    canonical, execution = tmp_path / "money", tmp_path / "execution"
    entry = start(execution, ledger_root=str(canonical))
    row = {"task_id": entry.task_id, "root_task_id": entry.task_id, "status": "completed",
           "budget_drive_root": str(canonical)}
    fields = _authoritative_terminal_cost(entry.task_id, row, row, {}, execution)
    assert fields["cost_final"] is False and fields["accounted_upper_bound_usd"] is None
    record_terminal_money(execution, entry, {"summary": {"state": "succeeded", "spendUsd": 2}})
    _, fields, _ = _terminal_cost_probe(execution, entry.task_id, row)
    assert fields["cost_final"] is True
    assert fields["accounted_upper_bound_usd_with_children"] == 2
    assert len(usage.read_usage_records(canonical)) == 1
    assert usage.read_usage_records(execution) == []


def test_unreadable_custody_keeps_known_money_but_not_finality(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_current as current
    usage.record_subscription_session("paid", drive_root=tmp_path, route="test", task_id="task-one", spend_usd=2)
    def unreadable(*a, **kw): raise OSError("synthetic unreadable coverage")
    monkeypatch.setattr(current, "task_snapshot", unreadable)
    fields = reconstruct_task_cost("task-one", fields=True, drive_root=tmp_path)
    assert fields["accounted_upper_bound_usd"] == 2
    assert fields["cost_final"] is False
    assert fields["cost_custody"]["status"] == "unavailable"
    assert fields["cost_presentation"]["has_unpriced"] is True
    assert fields["non_final_rows"] == 0
    # The card keeps the known $2 as a qualified subtotal; only a missing amount reads unknown.
    [card] = card_consumers([fields])
    assert card["label"] == ["Tracked: $2.00"]
    assert "only the priced steps" in card["detail"]


@pytest.mark.parametrize("spend,final,tracked", [(0, True, 0), (None, False, None)])
def test_exact_zero_and_unknown_terminal_receipts(tmp_path, spend, final, tracked):
    from ouroboros.delegate_collection import record_terminal_money
    entry = start(tmp_path)
    record_terminal_money(tmp_path, entry, {"summary": {"state": "succeeded", "spendUsd": spend}})
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    assert fields["cost_final"] is final
    assert fields["cost_presentation"]["tracked_amount"] == tracked
    assert fields["cost_presentation"]["has_rows"] is True


def test_continued_review_retains_exact_cash_and_unknown_total(monkeypatch):
    from ouroboros import delegate_custody_usage as dcu
    from ouroboros.review_records import reported_review_cost
    from ouroboros.review_session_usage import session_usage_chain

    monkeypatch.setattr(dcu, "_EMITTED_SESSION_USAGE", {})
    route = {"requested_route": "codex", "observed_attempt": None}
    stopped = session_usage_chain("continued-1", **route, summary={"state": "failed"},
                                  attempt_execution=attempts(), previous=[])
    chain = session_usage_chain("continued-2", **route, summary={"state": "succeeded", "spendUsd": 0},
                                attempt_execution=None, previous=[stopped])
    assert chain["cost_disclosed_usd"] == 2 and chain["cost_estimated"] is False
    assert chain["cost_partial"] is True and chain["cost_final"] is False
    assert reported_review_cost(chain) is None
    seen = []
    dcu.observe_session_usage(seen.append, chain)
    assert [row["delegated_run_id"] for row in seen] == ["continued-1", "continued-2"]
    assert seen[0]["cost_disclosed_usd"] == 2 and seen[0]["cost_partial"] is True
    assert seen[0]["cost_estimated"] is False and seen[0]["cost"] is None
    assert seen[1]["cost"] == 0 and seen[1]["cost_final"] is True


@pytest.mark.parametrize(("row", "disclosed", "mark"), [
    ("booked", 2.5, None), ("unknown", 2, "cost_unsettled"), ("unread", 2, "cost_unread")], ids=["booked", "unknown", "unread"])
def test_a_rejoined_chain_restates_only_its_last_run(tmp_path, monkeypatch, row, disclosed, mark):
    """An older host's continued reviewer saved both its runs and their subtotal while the last one was not booked yet. The
    collection that rejoins its answer reads that last run's ledger row alone: the run before it stays as saved and the
    subtotal still counts both. What the row does not state leaves the subtotal a known part, named on its own run."""
    from ouroboros import usage_store
    from ouroboros.review_session_usage import replayed_producer_usage, session_usage_chain

    def unreadable(*_args, **_kwargs):
        raise OSError("synthetic unreadable ledger")

    route, entry = {"requested_route": "test", "observed_attempt": None, "attempt_execution": None}, start(tmp_path)
    stopped = session_usage_chain("run-stopped", **route, summary={"state": "failed", "spendUsd": 2}, previous=[])
    saved = session_usage_chain(entry.run_id, **route, summary={"state": "succeeded", "spendUsd": 0.25}, previous=[stopped],
                                ledger_recorded=False)
    assert (saved["cost"], saved["cost_disclosed_usd"], saved["cost_partial"]) == (None, 2.25, True)
    spend = {"spend_usd": None, "budget": unknown_cash_reply()["budget"]} if row == "unknown" else {"spend_usd": 0.5}
    usage.record_subscription_session(entry.run_id, drive_root=tmp_path, route=entry.route_id, task_id=entry.task_id,
                                      root_task_id=entry.root_task_id, **spend)
    if row == "unread":
        monkeypatch.setattr(usage_store, "read", unreadable)
    reading = session_usage_chain(entry.run_id, **route, summary={"state": "succeeded", "spendUsd": 9}, previous=[],
                                  ledger_root=tmp_path, entry=entry)
    rejoined = replayed_producer_usage({"usage": {**saved, "earlier_answer_read_pending": True}}, reading, entry)
    exact = mark is None
    assert tuple(rejoined[key] for key in ("cost", "cost_disclosed_usd", "cost_final", "cost_partial")) == (
        disclosed if exact else None, disclosed, exact, not exact)
    before, last = rejoined["session_usage_events"]
    assert before == stopped and last["delegated_run_id"] == entry.run_id
    assert last["cost_disclosed_usd"] == (0.5 if exact else None)
    assert [key for key in ("cost_unsettled", "cost_unread") if key in last] == ([mark] if mark else [])
    assert not {"cost_unsettled", "cost_unread", "earlier_answer_read_pending"} & set(rejoined)


@pytest.mark.parametrize("prior", ["included", "unclassified", "legacy-included", "unbooked", "unbooked-cash", "unpriced-credit",
                                   "unobserved", "cash", "paid_credits"])
def test_continued_review_counts_booked_included_runs_without_hiding_paid_successor(prior):
    from ouroboros.review_records import reported_review_cost
    from ouroboros.review_session_usage import incomplete_review_cash, session_usage_chain

    route = {"requested_route": "codex", "observed_attempt": {"harness_id": "codex", "model": "observed"}}
    selection = {"client": "review", "harnessId": "codex", "profileId": "profile", "payerId": "payer"}
    attempt = {"attemptId": "a01", "usageCost": {"cashKnowledge": "unknown", "cashUsd": 0}}
    if prior in {"included", "unclassified", "cash", "paid_credits"}:
        attempt["processingCostBasis"] = {"kind": "included" if prior == "unclassified" else prior}
        attempt["usageCost"]["unknownUsd"] = 0.89 if prior in {"unclassified", "cash"} else 0
    if prior == "unpriced-credit":
        attempt["creditAdmissions"] = [selection]
    if prior == "unbooked-cash":
        attempt["usageCost"] = {"cashUsd": 0.25, "cashKnowledge": "exact"}
    first = session_usage_chain("run-first", **route,
        summary={} if prior == "unobserved" else {"state": "failed", "spendUsd": None, "spendEstimated": True}, previous=[],
        attempt_execution=None if prior in {"legacy-included", "unobserved"} else [attempt],
        ledger_recorded=prior not in {"unbooked", "unbooked-cash", "unobserved"})
    paid = {"attemptId": "a02", "creditAdmissions": [selection], "usageCost": {"cashUsd": 0.37, "cashKnowledge": "exact"}}
    chain = session_usage_chain("run-successor", **route, summary={"state": "succeeded"},
                                attempt_execution=[paid], previous=[first])
    covered = prior in {"included", "legacy-included"}
    assert first["cost"] is None and first["cost_final"] is False
    assert first["cost_partial"] is not covered
    assert incomplete_review_cash(first) is not covered
    assert chain["cost_disclosed_usd"] == pytest.approx(0.62 if prior == "unbooked-cash" else 0.37)
    assert chain["cost_partial"] is not covered and chain["cost_final"] is covered
    assert reported_review_cost(chain) == (0.37 if covered else None)
    assert incomplete_review_cash(chain) is not covered
    assert chain["credit_selection_observed"] is True
    before, after = chain["session_usage_events"]
    assert before == first and after["delegated_run_id"] == "run-successor"
    assert after["attempt_execution"] == [paid] and after["cost"] == 0.37
    assert "attempt_execution" not in chain


def test_cost_refresh_after_author_final_needs_no_new_money(tmp_path, monkeypatch):
    from ouroboros import delegate_terminal, store, task_results
    from supervisor import queue
    from supervisor.events_task_done import _refresh_terminal_task_cost

    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **kw: False)
    for tid in ("root", "child"):
        task_results.write_task_result(tmp_path, tid, "completed", result="kept answer",
            root_task_id="root", parent_task_id="root" if tid == "child" else "")
        assert _refresh_terminal_task_cost(tmp_path, tid)
    entry = start(tmp_path, task="child", tree="root")
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    for tid in ("root", "child"):
        row = task_results.load_task_result(tmp_path, tid)
        assert row["cost_final"] is False and row["cost_presentation"]["accounting_open"] is True
    # A definite failure closes a pending invocation without a money row too.
    custody.emit(tmp_path, custody.CLOSED_ABSENT, {"run_id": entry.run_id, "task_id": entry.task_id})
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    with store.open_store(tmp_path, write=False) as txn:
        assert not any(facts.get("cost_revision") for facts in txn.set_rows("delegated_runs").values())
    assert usage.read_usage_records(tmp_path) == []


def test_cli_partial_grace_returns_unsettled_result(tmp_path, monkeypatch):
    from ouroboros import cli
    start(tmp_path)
    row = {"status": "completed", "cost_with_children_partial": False,
           **reconstruct_task_cost("task-one", fields=True, drive_root=tmp_path)}
    clock = [0.0]
    monkeypatch.setattr(cli, "time", SimpleNamespace(time=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    calls = []
    def request(*a):
        calls.append(a)
        return dict(row)
    answer = cli._await_cost_finality(SimpleNamespace(request=request), "task-one", row, grace_sec=5)
    assert clock[0] == 5 and len(calls) == 3
    assert answer["cost_final"] is False and answer["cost_presentation"]["accounting_open"] is True


@pytest.mark.parametrize("cost_recorded", [False, True])
def test_actual_continued_review_collects_partial_cost_once(tmp_path, monkeypatch, fake_route, cost_recorded):  # noqa: F811
    """Joining a legacy successor records the stopped run's partial cost once, whether an older host left it
    unrecorded or already collected it. The current host creates no new continuation."""
    from ouroboros.review_session_custody import read_session_answer_checkpoint
    from tests._review_session_route_shared import FakeGateway
    from tests.test_review_session_continuation import _engine, _run, accept_legacy_successor, legacy_successor

    posts = _engine(monkeypatch)
    get = FakeGateway.get_run
    def detail(self, rid, **kw):
        result = get(self, rid, **kw)
        result["summary"]["runId"] = rid
        result["summary"]["spendUsd"] = 2 if rid == "run-1" else 0
        result["summary"]["spendEstimated"] = rid == "run-1"
        if rid == "run-1":
            result["attemptExecution"] = attempts()
        return result
    monkeypatch.setattr(FakeGateway, "get_run", detail)
    checkpoints = []
    with monkeypatch.context() as legacy_host:
        if not cost_recorded:
            # The retired automatic loop continued before settling the stopped run.
            legacy_host.setattr(custody, "settle_run", lambda *args, **kwargs: None)
        token = legacy_successor(tmp_path, checkpoints)
    stopped = custody.lookup(tmp_path, "t-review", "run-1")[1]
    assert stopped.settled is cost_recorded
    assert len(usage.read_usage_records(tmp_path)) == int(cost_recorded)
    accept_legacy_successor(monkeypatch, tmp_path, token)
    binding = {"task_id": "t-review", "operation_id": "op-review"}
    facts = _run(tmp_path, {"pending_invocation_id": checkpoints[0]}, checkpoints, [], reconcile=True,
                 answer_binding=binding)
    assert [(request, key) for request, key in posts if "continueFrom" in request] == [({"continueFrom": "run-1"}, token)]
    assert FakeGateway.lookup_requests == [({"continueFrom": "run-1"}, token)]
    assert facts["run_id"] == "run-2" and facts["answer_read_invocation_id"] == token
    answer = read_session_answer_checkpoint(tmp_path, binding)
    assert (answer["run_id"], answer["invocation_id"], answer["text"]) == ("run-2", token, facts["text"])
    assert answer["text"] == "[]"
    assert facts["spend"] == 2 and facts["spend_estimated"] is False
    assert facts["usage"]["cost_partial"] is True and facts["usage"]["cost_final"] is False
    rows = usage.read_usage_records(tmp_path)
    assert len(rows) == 2 and {row["run_id"]: row["cost_usd"] for row in rows} == {"run-1": 2, "run-2": 0}
    fields = reconstruct_task_cost("t-review", fields=True, drive_root=tmp_path)
    assert fields["cost_presentation"] == {"scope": "own", "tracked_amount": 2, "has_unpriced": True,
                                           "tracked_final": True, "accounting_open": True, "has_rows": True}
    assert fields["unknown_unmetered"] == 1
    assert fields["cost_custody"]["unrecorded_run_ids"] == []


def test_unreadable_coverage_is_published_but_does_not_retire_refresh_debt(tmp_path, monkeypatch):
    from ouroboros import delegate_custody_current as current
    from ouroboros import delegate_terminal, store, task_results
    from supervisor import queue

    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **kw: False)
    task_results.write_task_result(tmp_path, "task-one", "completed", result="kept", cost_final=True,
                                    accounted_upper_bound_usd=0)
    entry = start(tmp_path)
    observe = current.task_snapshot
    def unavailable(*a, **kw): raise OSError("temporarily unavailable")
    monkeypatch.setattr(current, "task_snapshot", unavailable)
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    assert task_results.load_task_result(tmp_path, entry.task_id)["cost_final"] is False
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row("delegated_runs", entry.task_id)["cost_revision"]
    monkeypatch.setattr(current, "task_snapshot", observe)
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    with store.open_store(tmp_path, write=False) as txn:
        assert not (txn.get_row("delegated_runs", entry.task_id) or {}).get("cost_revision")


def test_custody_change_during_cost_publication_keeps_new_revision(tmp_path, monkeypatch):
    from ouroboros import delegate_terminal, store, task_results
    from supervisor import events_task_done as done
    from supervisor import queue

    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **kw: False)
    task_results.write_task_result(tmp_path, "task-one", "completed", result="kept")
    start(tmp_path)
    refresh = done._refresh_terminal_task_cost
    changed = []
    def racing(*a, **kw):
        result = refresh(*a, **kw)
        if not changed:
            changed.append(True)
            start(tmp_path, run="late-review", source="independent_review", category="review")
        return result
    monkeypatch.setattr(done, "_refresh_terminal_task_cost", racing)
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row("delegated_runs", "task-one")["cost_revision"]
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    fields = task_results.load_task_result(tmp_path, "task-one")
    assert fields["cost_custody"]["open_run_ids"] == ["late-review", "run-one"]


def test_definite_refusal_updates_terminal_cost_without_a_ledger_write(tmp_path, monkeypatch):
    from ouroboros import delegate_terminal, task_results
    from supervisor import queue

    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **kw: False)
    custody.record_start_requested(tmp_path, invocation_id="request", task_id="task-one",
                                   root_task_id="task-one", request={"prompt": "work"}, route="test")
    task_results.write_task_result(tmp_path, "task-one", "completed", result="kept",
                                   **reconstruct_task_cost("task-one", fields=True, drive_root=tmp_path))
    assert task_results.load_task_result(tmp_path, "task-one")["cost_final"] is False
    custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": "request", "task_id": "task-one", "definite": True})
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    fields = task_results.load_task_result(tmp_path, "task-one")
    assert fields["cost_final"] is True and fields["cost_presentation"]["accounting_open"] is False
    assert usage.read_usage_records(tmp_path) == []


def test_projection_reads_addressed_custody_and_never_history(tmp_path, monkeypatch):
    from ouroboros import store
    start(tmp_path)
    select = store.Txn.custody_raw_rows
    def addressed(self, where="", params=()):
        assert where and params
        return select(self, where, params)
    monkeypatch.setattr(store.Txn, "custody_raw_rows", addressed)
    monkeypatch.setattr(custody, "_iter_rows", lambda *a, **kw: pytest.fail("custody history replay"))
    monkeypatch.setattr(usage, "read_usage_records", lambda *a, **kw: pytest.fail("monetary history scan"))
    assert reconstruct_task_cost("task-one", fields=True, drive_root=tmp_path)["cost_final"] is False
    assert usage.usage_breakdown(tmp_path, root_task_id="task-one", include_custody=True)["cost_final"] is False


def test_public_result_queue_gateway_and_heartbeat_carry_pending_cost(tmp_path, monkeypatch):
    import json

    from starlette.requests import Request

    from ouroboros import task_results
    from ouroboros.cost_projection import live_root_cost_projection
    from ouroboros.gateway.tasks import _task_get_response
    from ouroboros.task_status import load_effective_task_result
    from supervisor.events_task_done import _authoritative_terminal_cost

    # The real result/queue reader and HTTP detail receive one frozen cost observation.
    start(tmp_path, task="child", tree="root")
    task = {"id": "root", "root_task_id": "root"}
    fields = _authoritative_terminal_cost("root", task, {}, {}, tmp_path)
    task_results.write_task_result(tmp_path, "root", "completed", root_task_id="root", result="done", **fields)
    effective = load_effective_task_result(tmp_path, "root")
    assert effective["cost_presentation"]["accounting_open"] is True
    request = Request({"type": "http", "method": "GET", "path": "/api/tasks/root", "query_string": b"",
                       "path_params": {"task_id": "root"},
                       "app": SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path))})
    response = _task_get_response(request)
    payload = json.loads(response.body)
    assert payload["cost_final"] is False and payload["cost_presentation"]["has_rows"] is False
    heartbeat = live_root_cost_projection("root", task, {}, tmp_path)
    assert heartbeat["cost_presentation"] == fields["cost_presentation"]


def test_actual_cost_frames_use_existing_card_labels(tmp_path):
    import json

    from ouroboros.delegate_collection import record_terminal_money

    custody.record_start_requested(tmp_path, invocation_id="pending", task_id="pending", root_task_id="pending",
                                   request={"prompt": "work"}, route="test")
    partial = start(tmp_path, task="partial", tree="partial")
    record_terminal_money(tmp_path, partial, {"summary": {"state": "succeeded", "spendUsd": 2},
                                            "attemptExecution": attempts()})
    zero = start(tmp_path, run="zero", task="zero", tree="zero")
    record_terminal_money(tmp_path, zero, {"summary": {"state": "succeeded", "spendUsd": 0}})
    frames = [reconstruct_task_cost(tid, fields=True, drive_root=tmp_path) for tid in ("pending", "partial", "zero")]
    cards = card_consumers(frames)
    assert [card["label"] for card in cards] == [["Cost pending"], ["Tracked: $2.00"], ["$0.00"]]
    assert "only the priced steps" in cards[1]["detail"]
    print(json.dumps({"cost_observations": frames, "card_consumers": cards}, sort_keys=True))


# ---- #2828: closed-empty, awaiting collection and closed without a receipt ----

GATEWAY = SimpleNamespace(store_identity="", remove_project=lambda project_id: None)
SOURCE = {"sha256": "0" * 64, "path": "synthetic"}


def card_sticky(steps):
    """The card's sticky money after each real frame, in order: ``taskCostProjection`` then ``mergeStickyCostMeta``."""
    import json
    import subprocess
    from pathlib import Path

    script = """
        import fs from 'node:fs';
        import {taskCostProjection, mergeStickyCostMeta} from './web/modules/chat_activity.js';
        let sticky = null;
        const out = [];
        for (const [frame, ts] of JSON.parse(fs.readFileSync(0, 'utf8'))) {
            sticky = mergeStickyCostMeta(sticky, taskCostProjection(frame, ts));
            out.push(sticky ? {meta: sticky.meta, detail: sticky.detail || '', cleared: Boolean(sticky.cleared)} : null);
        }
        console.log(JSON.stringify(out));
    """
    rendered = subprocess.run(['node', '--input-type=module', '-e', script], cwd=Path(__file__).parents[1],
                              input=json.dumps(steps), capture_output=True, text=True, check=True)
    return json.loads(rendered.stdout)


def _observe_terminal(root, entry):
    assert custody.emit(root, custody.TERMINAL_OBSERVED, {"run_id": entry.run_id, "task_id": entry.task_id,
                                                         "state": "succeeded", "observation_seq": 1, "source_ref": SOURCE})


def _close_absent(root, entry):
    from ouroboros import delegate_custody_current as current
    from tests._shared import run_absent_in
    custody.close_absent_run(root, GATEWAY, current.run(root, entry.run_id), "synthetic: the engine has no such run",
                            absence=run_absent_in(str(getattr(GATEWAY, "store_identity", "") or "")))


def _ledger_claim(root, entry):
    assert custody.emit(root, custody.LEDGER_RECORDED, {"run_id": entry.run_id, "task_id": entry.task_id})


def _settled_claim(root, entry):
    assert custody.emit(root, custody.SETTLED, {"run_id": entry.run_id, "task_id": entry.task_id, "state": "succeeded"})


def _collect(root, entry, spend=0.25):
    from ouroboros.delegate_collection import record_terminal_money
    assert record_terminal_money(root, entry, {"summary": {"state": "succeeded", "spendUsd": spend}})["ledger_recorded"]


@pytest.mark.parametrize("name,steps,expected", [
    # Custody closed, no matching receipt: no collector follows, so the cost is unknown, never pending.
    ("production close_absent_run", [_close_absent], "closed"),
    ("unmatched LEDGER_RECORDED claim, then production close", [_ledger_claim, _close_absent], "closed"),
    ("SETTLED claim without a receipt (integrity gap)", [_settled_claim], "closed"),
    # Custody still open: money may still arrive.
    ("live run", [], "open"),
    ("terminal run awaiting collection", [_observe_terminal], "awaiting"),
    # A real receipt closes money: a known zero and a known amount.
    ("collected zero", [_observe_terminal, lambda r, e: _collect(r, e, 0)], "zero"),
    ("collected amount", [_observe_terminal, _collect], "amount"),
])
def test_custody_settlement_and_receipt_decide_pending_unknown_or_known(tmp_path, name, steps, expected):
    import json

    entry = start(tmp_path)
    for step in steps:
        step(tmp_path, entry)
    if expected == "awaiting":  # production refuses to call a terminal-observed run absent
        with pytest.raises(Exception, match="absence is unproven"):
            _close_absent(tmp_path, entry)
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    coverage, carrier = fields["cost_custody"], fields["cost_presentation"]
    [card] = card_consumers([fields])
    observed = {"coverage": coverage, "carrier": carrier, "card": card, "text": cost_display(fields)}
    print(json.dumps({name: observed}, sort_keys=True))
    run = [entry.run_id]
    if expected == "closed":
        assert coverage["unrecorded_run_ids"] == run and coverage["closed_unrecorded_run_ids"] == run
        assert coverage["open_run_ids"] == []
        assert (carrier["has_rows"], carrier["accounting_open"], carrier["has_unpriced"]) == (False, False, True)
        assert fields["cost_final"] is False and fields["accounted_upper_bound_usd"] is None
        assert card["label"] == ["Cost unknown"]
        assert observed["text"] == "unknown (a delegated run closed without a cost record)"
    elif expected in {"open", "awaiting"}:
        assert coverage["unrecorded_run_ids"] == run and coverage["closed_unrecorded_run_ids"] == []
        assert coverage["open_run_ids"] == (run if expected == "open" else [])
        assert (carrier["has_rows"], carrier["accounting_open"], carrier["has_unpriced"]) == (False, True, True)
        assert card["label"] == ["Cost pending"]
        assert observed["text"] == "unknown (not settled yet)"
    else:
        assert coverage["unrecorded_run_ids"] == [] and coverage["closed_unrecorded_run_ids"] == []
        assert fields["cost_final"] is True and carrier["accounting_open"] is False
        assert card["label"] == (["$0.00"] if expected == "zero" else ["$0.25"])
        assert observed["text"] == ("$0.00" if expected == "zero" else "$0.25")


def test_closed_unrecorded_run_beside_priced_money_keeps_the_known_subtotal(tmp_path):
    """A settled run without a receipt leaves the scope's priced money known but not total, and settled."""
    entry = start(tmp_path)
    usage.record_subscription_session("priced", drive_root=tmp_path, route="test", task_id=entry.task_id,
                                       root_task_id=entry.task_id, spend_usd=1.5)
    _close_absent(tmp_path, entry)
    fields = reconstruct_task_cost(entry.task_id, fields=True, drive_root=tmp_path)
    carrier = fields["cost_presentation"]
    assert (carrier["tracked_amount"], carrier["accounting_open"], carrier["has_unpriced"]) == (1.5, False, True)
    assert fields["cost_final"] is False
    [card] = card_consumers([fields])
    assert card["label"] == ["Tracked: $1.50"]
    assert cost_display(fields) == "Tracked: $1.50 (total unknown)"


def _terminal_frames(tmp_path, monkeypatch, close, *, task="task-one", parent=""):
    """The terminal record written while custody is open, then the refresh after ``close``: real frames."""
    import json

    from ouroboros import delegate_terminal, task_results
    from ouroboros.cost_projection import carry_cost_meta
    from supervisor import queue
    from supervisor.events_task_done import _authoritative_terminal_cost

    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **kw: False)
    lineage = {"root_task_id": parent or task, **({"parent_task_id": parent, "delegation_role": "subagent"} if parent else {})}
    row = {"id": task, **lineage}
    task_results.write_task_result(tmp_path, task, "completed", result="kept", **lineage,
                                   **_authoritative_terminal_cost(task, row, {}, {}, tmp_path))
    first = carry_cost_meta(task_results.load_task_result(tmp_path, task))
    assert first["cost_presentation"]["scope"] == ("own" if parent else "root_tree")
    close()
    delegate_terminal.refresh_recently_settled_terminals(tmp_path, live_task_ids=set())
    events = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text().splitlines()]
    finalized = [row for row in events if row.get("type") == "task_cost_finalized" and row.get("task_id") == task]
    assert finalized, "the custody change owes a cost refresh frame"
    return first, finalized[-1], task_results.load_task_result(tmp_path, task)


def test_healthy_closed_empty_clears_the_earlier_pending_and_stale_replay_cannot_revive_it(tmp_path, monkeypatch):
    custody.record_start_requested(tmp_path, invocation_id="request", task_id="task-one",
                                   root_task_id="task-one", request={"prompt": "work"}, route="test")
    pending, cleared, stored = _terminal_frames(tmp_path, monkeypatch, lambda: custody.emit(
        tmp_path, custody.START_FAILED, {"invocation_id": "request", "task_id": "task-one", "definite": True}))
    assert pending["cost_presentation"]["accounting_open"] is True
    assert (cleared["cost_presentation"]["has_rows"], cleared["cost_presentation"]["accounting_open"],
            cleared["cost_presentation"]["has_unpriced"]) == (False, False, False)
    # Python surfaces read the stored closed-empty record as no money, never a manufactured $0.00.
    assert stored["accounted_upper_bound_usd"] == 0.0 and cost_display(stored) == "unknown (no usage recorded)"
    evidence_free = {"cost_usd": 0.03}  # an llm_round_finished delta: no task-scope evidence
    t0, t1, t2, t3 = "2026-11-09T00:00:00Z", cleared["ts"], "2099-01-01T00:00:00Z", "2099-01-01T00:01:00Z"
    from ouroboros.cost_projection import live_root_cost_projection
    from supervisor.events_task_done import _authoritative_terminal_cost

    row = {"id": "task-one", "root_task_id": "task-one"}
    custody.record_start_requested(tmp_path, invocation_id="retry", task_id="task-one",
                                   root_task_id="task-one", request={"prompt": "again"}, route="test")
    retry = live_root_cost_projection("task-one", row, {}, tmp_path)  # the running root's heartbeat figure
    assert retry["cost_presentation"]["scope"] == "root_tree" and retry["cost_presentation"]["accounting_open"] is True
    entry = start(tmp_path, run="retry-run")
    _collect(tmp_path, entry, 0.4)
    custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": "retry", "task_id": "task-one", "definite": True})
    final = _authoritative_terminal_cost("task-one", row, {}, {}, tmp_path)
    assert final["cost_final"] is True and final["cost_presentation"]["scope"] == "root_tree"
    cards = card_sticky([[pending, t0], [cleared, t1], [pending, t0], [evidence_free, t2],
                         [retry, t2], [cleared, t1], [final, t3], [cleared, t3]])
    assert [card["meta"] for card in cards] == [
        ["Cost pending"],
        [],               # the clear settles the earlier pending: no money line
        [],               # an older replayed pending loses to the clear's timestamp
        [],               # an evidence-free frame keeps the clear
        ["Cost pending"], # a newer retry is pending again
        ["Cost pending"], # the older clear cannot hide it
        ["$0.40"],        # a final amount wins
        ["$0.40"],        # and a later clear does not erase a final amount
    ]
    assert cards[1]["cleared"] is True


def test_closed_absent_after_the_terminal_record_turns_pending_into_unknown(tmp_path, monkeypatch):
    entry = start(tmp_path)
    _ledger_claim(tmp_path, entry)  # an unmatched claim must not hide the closure
    pending, closed, stored = _terminal_frames(tmp_path, monkeypatch, lambda: _close_absent(tmp_path, entry))
    assert closed["cost_custody"]["closed_unrecorded_run_ids"] == [entry.run_id]
    assert cost_display(stored) == "unknown (a delegated run closed without a cost record)"
    cards = card_sticky([[pending, "2026-11-09T00:00:00Z"], [closed, closed["ts"]], [pending, "2026-11-09T00:00:00Z"]])
    assert [card["meta"] for card in cards] == [["Cost pending"], ["Cost unknown"], ["Cost unknown"]]


def test_terminal_run_awaiting_collection_stays_pending_then_settles_on_collection(tmp_path, monkeypatch):
    entry = start(tmp_path)
    _observe_terminal(tmp_path, entry)
    pending, collected, stored = _terminal_frames(tmp_path, monkeypatch, lambda: _collect(tmp_path, entry, 0.25))
    assert pending["cost_custody"]["closed_unrecorded_run_ids"] == []
    assert pending["cost_presentation"]["accounting_open"] is True
    assert stored["cost_final"] is True and cost_display(stored) == "$0.25"
    cards = card_sticky([[pending, "2026-11-09T00:00:00Z"], [collected, collected["ts"]],
                         [pending, "2026-11-09T00:00:00Z"]])
    assert [card["meta"] for card in cards] == [["Cost pending"], ["$0.25"], ["$0.25"]]


@pytest.mark.ui_browser
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("ending,expected", [("empty", ""), ("absent", "Cost unknown"), ("zero", "$0.00")])
@pytest.mark.parametrize("relation", ["root", "child"])
def test_settled_money_reaches_the_rendered_card_and_survives_reload(tmp_path, monkeypatch, engine, ending, expected, relation):
    """Real custody/ledger writers feed the actual chat module, through its log and history consumers."""
    import json
    from tests.test_task_card_b_browser import card_room, _done, _evidence, _say, _settle, _skip_without_smoke

    playwright = _skip_without_smoke()
    task_id, old = "task-one", "2000-01-01T00:00:00Z"
    parent = "w-root" if relation == "child" else ""
    if parent:
        from ouroboros import task_results
        task_results.write_task_result(tmp_path, parent, "running", root_task_id=parent)
    if ending == "empty":
        custody.record_start_requested(tmp_path, invocation_id="request", task_id=task_id,
                                       root_task_id=parent or task_id, request={"prompt": "work"}, route="test")
        close = lambda: custody.emit(tmp_path, custody.START_FAILED, {
            "invocation_id": "request", "task_id": task_id, "definite": True})
    else:
        entry = start(tmp_path, tree=parent or task_id)
        close = (lambda: _close_absent(tmp_path, entry)) if ending == "absent" else (lambda: _collect(tmp_path, entry, 0))
    pending, settled, stored = _terminal_frames(tmp_path, monkeypatch, close, parent=parent)
    assert pending["cost_presentation"]["accounting_open"]
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", 1100, 750, now=None) as room:
        page = room["page"]
        anchors = ([_say(parent, "Parent work", old)] if parent else []) + [_say(task_id, "Cost settlement", old, **({
            "parent_task_id": parent, "root_task_id": parent, "delegation_role": "subagent",
            "subagent_task_id": task_id, "subagent_role": "Cost checker", "subagent_event": "running",
        } if parent else {}))]
        room["emit"](anchors + [_done(task_id, old, **pending)])
        card = page.locator(f'.chat-live-card[data-task-id="{task_id}"]')
        meta = card.locator(':scope > .chat-live-foot > .chat-live-meta')
        page.wait_for_function("() => [...document.querySelectorAll('.chat-live-meta')].some(e => e.textContent.includes('Cost pending'))")
        room["emit"]([("log", {"chat_id": 1, "data": settled})])
        page.wait_for_function("([id, expected]) => document.querySelector(`.chat-live-card[data-task-id=\"${id}\"] > .chat-live-foot > .chat-live-meta`)?.textContent.trim() === expected", arg=[task_id, expected], timeout=5000)
        _settle(page)
        assert meta.text_content().strip() == expected
        assert card.get_attribute("data-finished") == "1"
        live = room["facts"](task_id)
        shot = _evidence(f"cost-settled-{relation}-{engine}-{ending}.png")
        if shot:
            page.screenshot(path=shot)
        # A stale pending event cannot resurrect the old line.
        room["emit"]([("log", {"chat_id": 1, "data": {
            "type": "task_cost_finalized", "task_id": task_id, "ts": old, **pending}})])
        _settle(page)
        assert meta.text_content().strip() == expected
        room["details"][task_id] = stored
        # History retains the original card anchor as well as the later summary;
        # a summary is metadata, not a substitute for the task's own visible row.
        room["rows"][:] = [{**row, "history_id": f"cost-start-{index}"} for index, (_, row) in enumerate(anchors)] + [
            {**stored, "chat_id": 1, "task_id": task_id, "role": "system",
             "system_type": "task_summary", "task_terminal_status": "completed", "text": "",
             "ts": settled["ts"], "history_id": "settled-money"},
        ]
        room["load"]()
        meta.wait_for(state="attached")
        _settle(page)
        assert meta.text_content().strip() == expected
        if ending != "zero":
            assert "$0" not in meta.text_content()
        assert card.get_attribute("data-finished") == "1"
        replay_shot = _evidence(f"cost-reloaded-{relation}-{engine}-{ending}.png")
        if replay_shot:
            page.screenshot(path=replay_shot)
        print(json.dumps({"ending": ending, "engine": engine, "relation": relation, "live": live,
                          "reloaded": room["facts"](task_id)}, ensure_ascii=False))


@pytest.mark.parametrize("state,code,asks", [
    ("failed", "vendor_limit_rejected", True), ("failed", "subscription_window_exhausted", True),
    ("failed", "credential_pool_exhausted", True), ("failed", "rate_limited", False),  # a plain rate limit
    ("failed", "internal_error", False), ("succeeded", "", False),
])
def test_a_run_settled_on_a_limit_code_asks_the_subscription_census_for_a_read(tmp_path, monkeypatch, state, code,
                                                                               asks):
    """The settlement seam itself (``record_terminal_money``): each limit code leaves the census duty's request, an
    ordinary failure or a success does not."""
    from ouroboros import claudexor_daemon, config
    from ouroboros import subscription_census as census
    from ouroboros.delegate_collection import record_terminal_money

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(claudexor_daemon, "owned_daemon_provisioned", lambda: True)
    entry = start(tmp_path)
    summary = {"state": state, "spendUsd": 0, **({"failure": {"code": code}} if code else {})}
    record_terminal_money(tmp_path, entry, {"summary": summary})
    assert entry.settled
    assert (census.request_mtime() is not None) is asks
