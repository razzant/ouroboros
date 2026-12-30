"""What one review by one reviewer row costs, measured from the usage ledger.

A review is every attempt of one seat in one wave — a reading reviewer's turns and the light
verdict-extraction call summed — so the price of a row is the median of its recent waves on its
model, with their count and range. No history is "cost unknown", never a one-call estimate;
Settings → Agents prints the same words.
"""
from __future__ import annotations

import json
import os
import stat
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import review_price as rp, usage_store
from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.review_price import PLAN_USAGE_CATEGORY, REVIEW_USAGE_CATEGORY, review_price, review_price_text
from tests._usage_store_testing import ledger_rows, root, write_journal  # noqa: F401 -- the fixture

LEGACY_PANEL_CATEGORY = "multi_model_review_review"
REPO = Path(__file__).resolve().parents[1]
MODEL, LIGHT = "openrouter/fake-reviewer", "openrouter/fake-light"


def _attempt(index, *, wave, row, model, cost, priced=True, category=REVIEW_USAGE_CATEGORY, settled=True, **closing):
    """One attempt's journal records. ``priced`` is the reservation's fact (did the catalog know a price before the
    send); ``cost`` is what its settlement recorded (``None``: closed without a sum); ``settled=False`` leaves it open."""
    base = dict(attempt_id=f"a-{index}", root_task_id="r", task_id="t", **({"kind": kind} if (
                    kind := closing.pop("kind", "attempt")) else {}),
                provider=closing.pop("provider", "openrouter"), model=model, category=category, review_wave_id=wave,
                review_slot_id=row, reservation_upper_bound_usd=5.0, pricing_known=priced, ts=f"2026-10-17T10:{index:02d}:00Z")
    closed = {**base, "state": "settled", "cost_usd": None if cost is None else float(cost), "cost_final": True, **closing}
    return [{**base, "state": "reserved"}, {**base, "state": "dispatched"}, *([closed] if settled else [])]


def _seed(data_root):
    write_journal(data_root, _history())
    ledger_rows(data_root)  # the server's one-time import; a display read never imports


def _history():
    rows, index = [], 0
    for wave, (first, second, extraction) in enumerate([(0.10, 0.20, 0.01), (0.50, 0.40, 0.01), (1.00, 1.50, 0.02)]):
        # The last wave ran on a model the catalog had no price for before the send: its exact sums are the bill.
        for model, cost in ((MODEL, first), (MODEL, second), (LIGHT, extraction)):  # two turns + the extraction call
            rows += _attempt(index, wave=f"w{wave}", row="critic", model=model, cost=cost, priced=wave != 2)
            index += 1
    rows += _attempt(index, wave="w-old", row="critic", model="openrouter/previous-model", cost=9.0)  # another model
    rows += _attempt(index + 1, wave="w-plan", row="critic", model=MODEL, cost=7.0, category="plan_review_review")
    # A subscription call inside a review (its verdict read by a Light model on a subscription) closes without a
    # sum: a seat and time, no API money, so the wave keeps its measured API cost.
    rows += _attempt(index + 2, wave="w-subscription", row="critic", model=MODEL, cost=0.91)
    rows += _attempt(index + 3, wave="w-subscription", row="critic", model="claudexor::codex=light", cost=None,
                     provider="claudexor")
    # Seats with a paid call whose sum is not all there stay unmeasured, whatever the catalog knew beforehand:
    # still open, closed without a sum (also in a record that names no ``kind``, which reads as an attempt), a known
    # subtotal with an unpriced remainder, an estimate, a subscription call closed administratively.
    abandoned = dict(cost=None, provider="claudexor", cost_final=False, settle_reason="abandoned")
    for offset, (wave, unsure) in enumerate((("w-open", dict(settled=False)), ("w-no-sum", dict(cost=None)),
                                             ("w-no-kind", dict(cost=None, kind=None)),
                                             ("w-partial", dict(cost_partial=True)), ("w-abandoned", abandoned),
                                             ("w-estimated", dict(cost_final=False, cost_estimated=True)))):
        rows += _attempt(index + 4 + 2 * offset, wave=wave, row="critic", model=MODEL, cost=40.0)
        rows += _attempt(index + 5 + 2 * offset, wave=wave, row="critic", model=MODEL, **{"cost": 40.0, **unsure})
    # A row whose every call runs on a subscription: its review cost no API money. A seat that sent nothing has no cost.
    rows += _attempt(index + 20, wave="w-seat-only", row="seated", model=MODEL, cost=None, provider="claudexor")
    rows += [record for record in _attempt(index + 21, wave="w-unsent", row="idle", model=MODEL, cost=None)
             if record["state"] == "reserved"] + [dict(attempt_id=f"a-{index + 21}", kind="attempt", root_task_id="r",
             task_id="t", provider="openrouter", model=MODEL, category=REVIEW_USAGE_CATEGORY, review_wave_id="w-unsent",
             review_slot_id="idle", reservation_upper_bound_usd=5.0, pricing_known=True, state="released",
             ts="2026-10-17T10:59:00Z")]
    # A released reservation on another model beside this seat's settled call: only the
    # model whose send was witnessed enters the seat's `models`.
    rows += _attempt(index + 22, wave="w-mixed", row="mixed", model=MODEL, cost=0.60)
    reserve, *_ = _attempt(index + 23, wave="w-mixed", row="mixed", model="openrouter/reserved-only", cost=None)
    rows.extend([reserve, {**reserve, "state": "released", "ts": "2026-10-17T11:00:00Z"}])
    return rows


def test_one_review_costs_the_median_of_its_measured_waves(root):  # noqa: F811
    from ouroboros._usage_rows import summary_delta
    from ouroboros.usage_ledger import is_abandoned_settlement

    _seed(root)

    price = review_price(root, "critic", MODEL)

    assert price is not None and price.reviews == 4, (
        "a wave is measured by its recorded sums (a price unknown before the send is still a bill, a subscription "
        "call is no API money); another model, other surfaces and a wave with an open, sum-less or partial paid "
        "call are not this price")
    assert (round(price.usd, 2), round(price.low, 2), round(price.high, 2)) == (0.91, 0.31, 2.52)
    assert review_price_text(price) == "≈$0.91 per review (median of 4 measured, $0.31–$2.52)"
    assert review_price(root, "critic", "openrouter/never-used") is None
    assert review_price(root, "stranger", MODEL) is None
    assert review_price_text(None) == "cost unknown"
    # «Priced» for this view is stricter than landed spend: it accepts only final, non-partial sums and
    # subscription calls that settled without a sum. The accounting ledger still books estimates.
    with usage_store.read(root) as txn:
        seat_rows = txn.review_seat_costs("category=?", (REVIEW_USAGE_CATEGORY,), limit=50)
    seats = {seat["wave_id"]: bool(seat["priced"]) for seat in seat_rows}
    mixed = next(seat for seat in seat_rows if seat["wave_id"] == "w-mixed")
    by_wave: dict = {}
    for row in ledger_rows(root):
        if row.get("category") == REVIEW_USAGE_CATEGORY and row.get("state") != "released":
            delta = summary_delta(row)
            by_wave.setdefault(row["review_wave_id"], []).append(row["state"] == "settled" and (
                (row.get("provider") == "claudexor" and not is_abandoned_settlement(row))
                or (bool(delta.priced) and not delta.unknown and row.get("cost_final") is True)))
    assert {wave: measured for wave, measured in seats.items() if wave != "w-unsent"} == {
        wave: all(flags) for wave, flags in by_wave.items()}
    assert {wave for wave, measured in seats.items() if not measured} == {
        "w-open", "w-no-sum", "w-no-kind", "w-partial", "w-abandoned", "w-estimated"}
    # A review made only of subscription calls cost no API money; a seat that sent nothing is not a review.
    assert review_price_text(review_price(root, "seated", MODEL)) == "no API cost per review"
    assert review_price(root, "idle", MODEL) is None
    # A released reservation beside this seat's settled call: the send was never witnessed, so the
    # seat's `models` names only the model that ran, and only that one carries the seat's price.
    assert mixed["models"] == MODEL and mixed["priced"]
    assert review_price(root, "mixed", "openrouter/reserved-only") is None
    assert review_price(root, "mixed", MODEL).reviews == 1


def test_a_plan_ask_has_its_own_price_and_never_moves_a_reviews(root):  # noqa: F811
    _seed(root)

    plan = review_price(root, "critic", MODEL, category=PLAN_USAGE_CATEGORY)

    assert plan is not None and (plan.reviews, plan.usd) == (1, 7.0)
    assert review_price_text(plan, "plan ask") == "≈$7.00 per plan ask (1 measured)"
    assert review_price(root, "critic", MODEL).reviews == 4, "the plan wave never enters a review's median"
    assert review_price(root, "critic", LIGHT, category=PLAN_USAGE_CATEGORY) is None


def _booked_seats(drive_root, details):
    """Settle one review session per wave; return its ledger rows and priced seats, both by wave."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_collection import record_terminal_money
    from ouroboros.delegate_custody_usage import session_attempt_id

    for wave, detail in details.items():
        entry = custody.RunCustody(run_id=wave, task_id="r", root_task_id="r", route_id="codex", model=MODEL,
                                   category=REVIEW_USAGE_CATEGORY, review_wave_id=wave, review_slot_id="critic")
        assert custody.record_started(drive_root, entry)
        assert record_terminal_money(drive_root, entry, detail)["ledger_recorded"]
    with usage_store.read(drive_root) as txn:
        seats = txn.review_seat_costs("category=?", (REVIEW_USAGE_CATEGORY,), limit=20)
        return ({wave: txn.attempt(session_attempt_id(wave)) for wave in details},
                {row["wave_id"]: (row["priced"], row["usd"]) for row in seats})


def test_a_seat_whose_cash_the_engine_calls_unknown_is_not_included_usage(root):  # noqa: F811
    from ouroboros.delegate_custody_usage import ReviewAttemptCosts, session_attempt_id
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests.test_session_cost_coverage import unknown_cash_reply

    unknown = {"cashUsd": 0, "cashKnowledge": "unknown"}
    details = {"older": {"summary": {"state": "succeeded", "spendUsd": None}},
               "stopped": unknown_cash_reply(), "amount": unknown_cash_reply(spend=3.21),
               "decision": unknown_cash_reply("succeeded", source="decision"),
               "no-attempts": unknown_cash_reply("succeeded", source="decision", attempts=[]),
               "one-unexplained": unknown_cash_reply("succeeded", source="decision", attempts=[
                   {"processingCostBasis": {"kind": "included"}, "usageCost": unknown}, {"usageCost": unknown}])}
    _, seats = _booked_seats(root, details)
    assert seats == {wave: (int(wave == "older"), 0) for wave in details}
    folded = {}
    for wave in details:
        costs = ReviewAttemptCosts()
        with usage_scope(UsageScope(task_id="r", root_task_id="r", drive_root=root)):
            costs.observe({"ledger_attempt_ids": [session_attempt_id(wave)]}, None)
            folded[wave] = costs.project({})["cost_partial"]
    assert folded == {wave: wave != "older" for wave in details}


def test_unknown_cash_of_wholly_included_attempts_stays_subscription_work(root):  # noqa: F811
    """An ordinary Codex or Grok session: the engine sees no allowance debit, so it calls the cash unknown."""
    from ouroboros import delegate_custody as custody
    from ouroboros.review_session_usage import session_usage_chain
    from tests.test_session_cost_coverage import unknown_cash_reply

    detail = unknown_cash_reply("succeeded", source="decision", attempts=[
        {"processingCostBasis": {"kind": "included", "debit": "unobserved"},
         "usageCost": {"cashUsd": 0, "cashKnowledge": "unknown", "valuationUsd": 3.21}}])
    rows, seats = _booked_seats(root, {"ordinary": detail})
    row = rows["ordinary"]
    assert (row["cost_usd"], row["reservation_upper_bound_usd"], row["cost_final"]) == (None, None, False)
    assert seats == {"ordinary": (1, 0)}
    chain = session_usage_chain("ordinary", requested_route="codex", observed_attempt=None, summary=detail["summary"],
                                attempt_execution=detail["attemptExecution"], budget=detail["budget"], previous=[],
                                ledger_root=root, entry=custody.replay(root)["ordinary"])
    assert chain["cost_disclosed_usd"] is None and chain["cost_partial"] is chain["cost_final"] is False


def test_a_codex_seat_without_a_chosen_speed_is_unmeasured_beside_its_unmarked_earlier_row(root):  # noqa: F811
    """No speed was chosen, so the engine does not mark plan work: the new row is ``cost_unsettled``. A row
    booked before that mark existed is never rewritten and keeps its place in the same seat's sample."""
    from ouroboros.delegate_custody_usage import session_attempt_id
    from ouroboros.usage_accounting import record_subscription_session, usage_projection
    from tests.test_session_cost_coverage import UNMARKED_CODEX, unknown_cash_reply

    detail = unknown_cash_reply("succeeded", source="decision", attempts=[UNMARKED_CODEX])
    rows, seats = _booked_seats(root, {"new": detail})
    assert rows["new"]["cost_unsettled"] is True and seats == {"new": (0, 0)}
    assert review_price(root, "critic", MODEL) is None  # no measured wave is left
    record_subscription_session("earlier", drive_root=root, task_id="r", root_task_id="r", route="codex", model=MODEL,
                                category=REVIEW_USAGE_CATEGORY, review_wave_id="earlier", review_slot_id="critic",
                                attempt_execution=[UNMARKED_CODEX])  # as booked then: the total's meaning was not read
    with usage_store.read(root) as txn:
        earlier = txn.attempt(session_attempt_id("earlier"))
        seats = {row["wave_id"]: row["priced"] for row in txn.review_seat_costs("category=?", (REVIEW_USAGE_CATEGORY,), limit=5)}
    money = ("cost_usd", "cost_final", "cost_partial", "reservation_upper_bound_usd", "pricing_known")
    assert "cost_unsettled" not in earlier and [earlier[key] for key in money] == [rows["new"][key] for key in money]
    assert seats == {"new": 0, "earlier": 1}
    ledger = usage_projection(root, global_limit_usd=10)
    assert (ledger["remaining_known_usd"], ledger["unknown_unmetered"]) == (10, 2)  # both take nothing and both stay unpriced
    rp._tables.clear()
    (rp_file,) = (Path(root) / "state").glob("review_price_table.*.json")
    rp_file.unlink()  # past the half hour in which the first answer stands
    price = review_price(root, "critic", MODEL)
    assert (price.reviews, price.usd) == (1, 0)


def test_credit_spend_without_a_final_bill_never_enters_the_measured_median(root):  # noqa: F811
    from ouroboros.delegate_custody_usage import ReviewAttemptCosts, session_attempt_id
    from ouroboros.usage_accounting import UsageScope, record_subscription_session, usage_scope

    selection = {"client": "review", "harnessId": "codex", "profileId": "profile", "payerId": "payer"}
    light = "claudexor::codex=light"
    unknown = {"creditAdmissions": [selection], "usageCost": {"cashKnowledge": "unknown"}}
    exact = {"creditAdmissions": [selection], "usageCost": {"cashKnowledge": "exact", "cashUsd": 0.14}}
    sessions = {"unpriced-session": [unknown], "partial-session": [exact, unknown],
                "paid-session": [exact]}
    for kind in ("included", "unclassified", "cash", "paid_credits"):
        sessions[kind] = [{"processingCostBasis": {"kind": "included" if kind == "unclassified" else kind},
                           "usageCost": {"cashKnowledge": "unknown", "cashUsd": 0,
                                         "unknownUsd": 0.89 if kind in ("unclassified", "cash") else 0}}]
    raw = {"unpriced-raw": None, "paid-exact": 0.37, "paid-zero": 0.0, "paid-basis-raw": None}
    rows = []
    for i, wave in enumerate([*raw, *sessions]):
        rows += _attempt(i * 2, wave=wave, row="critic", model=MODEL, cost=0.42)
        if wave in raw:
            rows += _attempt(i * 2 + 1, wave=wave, row="critic", model=light, cost=raw[wave],
                             provider="claudexor", **({"attempt_execution": sessions["paid_credits"]} if wave == "paid-basis-raw"
                                                      else {"credit_admissions": [selection], "credit_operation_id": f"op-{i}"}))
    write_journal(root, rows)
    ledger_rows(root)
    # Sessions are one-shot terminal rows, not three physical-attempt transitions.
    for wave, execution in sessions.items():
        record_subscription_session(wave, drive_root=root, route="codex", model=light, task_id="r", root_task_id="r",
                                    category=REVIEW_USAGE_CATEGORY, review_wave_id=wave, review_slot_id="critic",
                                    spend_estimated=True, attempt_execution=execution)
    with usage_store.read(root) as txn:
        seats = {row["wave_id"]: row for row in txn.review_seat_costs("category=?", (REVIEW_USAGE_CATEGORY,), limit=20)}
        for kind in ("included", "unclassified", "cash", "paid_credits"):
            assert txn.attempt(session_attempt_id(kind))["cost_usd"] is None
    assert {wave: row["priced"] for wave, row in seats.items()} == {
        "included": 1, "paid-exact": 1, "paid-zero": 1, "paid-session": 1,
        "unpriced-raw": 0, "unpriced-session": 0, "partial-session": 0, "cash": 0, "paid_credits": 0,
        "unclassified": 0, "paid-basis-raw": 0,
    }
    # A known subtotal does not make an incomplete wave a measured sample.
    assert {wave: row["usd"] for wave, row in seats.items()} == pytest.approx({
        "included": 0.42, "paid-exact": 0.79, "paid-zero": 0.42, "paid-session": 0.56,
        "unpriced-raw": 0.42, "unpriced-session": 0.42, "partial-session": 0.56, "cash": 0.42, "paid_credits": 0.42,
        "unclassified": 0.42, "paid-basis-raw": 0.42,
    })
    folded = {}
    ids = {**{wave: session_attempt_id(wave) for wave in sessions},
           **{wave: f"a-{i * 2 + 1}" for i, wave in enumerate(raw) if raw[wave] is None}}
    for wave, attempt_id in ids.items():  # a finished seat's own fold reads the same row by the same rule
        costs = ReviewAttemptCosts()
        with usage_scope(UsageScope(task_id="r", root_task_id="r", drive_root=root)):
            costs.observe({"ledger_attempt_ids": [attempt_id]}, None)
            folded[wave] = costs.project({})["cost_partial"]
    assert folded == {wave: not seats[wave]["priced"] for wave in ids}
    price = review_price(root, "critic", MODEL)
    assert price is not None and price.reviews == 4
    assert (price.low, price.usd, price.high) == pytest.approx((0.42, 0.49, 0.79))


def test_settings_prints_the_same_words(root, monkeypatch):  # noqa: F811
    from ouroboros.gateway import settings as settings_mod
    from ouroboros.review_price import SKILL_USAGE_CATEGORY, ReviewPrice

    write_journal(root, _history() + _attempt(44, wave="skill", row="critic", model=MODEL, cost=0.75,
                                              review_skill="weather", category=SKILL_USAGE_CATEGORY))
    ledger_rows(root)
    monkeypatch.setattr(settings_mod, "DATA_DIR", root)
    rows = [{"subagent_id": "critic", "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}},
            {"subagent_id": "newcomer", "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}}]
    costs = settings_mod._review_pool_costs(rows)
    assert costs["critic"]["basis"] == "observed_reviews" and costs["critic"]["reviews"] == 4
    assert costs["newcomer"] == {"usd_per_review": None, "basis": "unknown"}
    # Above the toFixed threshold the page and Python must agree, including the endpoints of a range.
    huge = ReviewPrice(usd=1e26, reviews=1, low=1e26, high=1e26)
    spread = ReviewPrice(usd=2.5e21, reviews=2, low=1e21, high=3e21)
    rows += [{"subagent_id": row, "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}}
             for row in ("huge", "spread")]
    costs.update({"huge": huge.as_cost(), "spread": spread.as_cost()})
    script = ("import fs from 'node:fs'; import { reviewCostText } from './web/modules/subagent_status_primitives.js';"
              "const { rows, costs } = JSON.parse(fs.readFileSync(0, 'utf8'));"
              "console.log(JSON.stringify(rows.map((row) => reviewCostText(row, costs[row.subagent_id] || null))));")
    shown = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], cwd=REPO, check=True,
                                      capture_output=True, text=True, encoding="utf-8",
                                      input=json.dumps({"rows": rows, "costs": costs})).stdout)
    commit = review_price_text(review_price(root, "critic", MODEL), "commit review")
    assert shown == [f"{commit} · ≈$0.75 per skill review (1 measured)", "cost unknown",
                     review_price_text(huge), review_price_text(spread)]
    assert shown[2:] == ["≈$1e+26 per review (1 measured)",
                         "≈$2.5e+21 per review (median of 2 measured, $1e+21–$3e+21)"]


def test_a_charge_below_the_printed_precision_is_never_a_zero():
    from ouroboros.review_price import ReviewPrice

    tiny = ReviewPrice(usd=0.00003, reviews=1, low=0.00003, high=0.00003)
    assert review_price_text(tiny, "first call") == "<$0.0001 per first call (1 measured)"
    spread = ReviewPrice(usd=0.02, reviews=3, low=0.00003, high=0.05)
    assert review_price_text(spread) == "≈$0.02 per review (median of 3 measured, <$0.0001–$0.05)"
    assert review_price_text(ReviewPrice(usd=0.0, reviews=2, low=0.0, high=0.0)) == "no API cost per review"


def test_skill_progress_and_price_are_bound_to_one_wave(root):  # noqa: F811
    from types import SimpleNamespace

    from ouroboros.review_price import SKILL_USAGE_CATEGORY, skill_review_progress
    from ouroboros.skill_loader import SkillReviewState, load_review_state, save_review_state
    from ouroboros.skill_review import _outcome_from_result, render_skill_review_block
    from ouroboros.tools.review_change import review_result

    records = []
    for i, (wave, category, skill, cost) in enumerate([
        ("commit", REVIEW_USAGE_CATEGORY, "", 5.0),
        ("skill", LEGACY_PANEL_CATEGORY, "weather", 0.2),  # earlier writer
        ("skill", SKILL_USAGE_CATEGORY, "weather", None),
        ("other", SKILL_USAGE_CATEGORY, "weather", 0.0),
    ]):
        records += _attempt(i, wave=wave, row="critic", model=MODEL, cost=cost, category=category,
                            review_skill=skill, prompt_tokens=100, cached_tokens=82, completion_tokens=7)
    write_journal(root, records)
    ledger_rows(root)
    assert review_price(root, "critic", MODEL).usd == 5
    assert review_price(root, "critic", MODEL, category=SKILL_USAGE_CATEGORY).reviews == 1
    assert skill_review_progress(root, "weather", "skill") == {"rounds": 2, "total_tokens": 214, "total_usd": None, "priced_usd": .2}

    subject = SimpleNamespace(tree_sha="a", delivery={"seats": {"critic": {"delivery": "retrieving", "brief_chars": 334}}})
    for wave, known, is_unknown, tokens in [("skill", 0.2, True, 214), ("other", 0.0, False, 107)]:
        record = {"surface": "skill", "state": "settled", "review_wave_id": wave,
                  "rows": [{"seat_id": "critic", "usd": None if is_unknown else known}],
                  "cost": {"usd": known, "unknown": is_unknown}, "verdict": {"aggregate": "PASS"}}
        result = review_result(record, reused=True)
        assert result["cost"]["usd"] == 0  # reading the result is free
        outcome = _outcome_from_result(SimpleNamespace(name="weather"), subject, result, usage_root=root, rebuttal_sha="")
        assert outcome.prompt_chars == 334 and outcome.total_tokens == tokens
        save_review_state(root, "weather", SkillReviewState(content_hash="a", total_tokens=outcome.total_tokens,
                          cost_usd=outcome.total_usd, seats=outcome.seats))
        saved = load_review_state(root, "weather")
        assert saved.cost_usd == (None if is_unknown else known) and saved.total_tokens == tokens
        assert f"{tokens} tokens, " + ("cost unknown" if is_unknown else "$0.00") in render_skill_review_block(outcome)


def test_settled_skill_cost_includes_verdict_extraction_and_unclosed_sends(root):  # noqa: F811
    from types import SimpleNamespace

    from ouroboros import review_ledger
    from ouroboros.skill_review import _outcome_from_result
    from ouroboros.skill_review_history import _render_ledger_review_detail
    from ouroboros.tools.review_change import review_result

    history = []
    for index, (wave, model, usd, state) in enumerate([
        ("complete", MODEL, 0.2, "settled"), ("complete", LIGHT, 0.1, "settled"),
        ("open", MODEL, 0.2, "settled"), ("open", LIGHT, None, "dispatched"),
    ]):
        attempts = _attempt(index, wave=wave, row="critic", model=model, cost=usd, settled=state == "settled",
                            prompt_tokens=10, completion_tokens=2)
        history.extend({**row, "review_skill": "weather"} for row in attempts)
    write_journal(root, history)
    ledger_rows(root)
    for wave, expected in [("complete", pytest.approx(0.3)), ("open", None)]:
        record = {"surface": "skill", "subject": {"skill": "weather", "tree_sha": "a"},
                  "review_wave_id": wave, "state": "settled", "verdict": {"aggregate": "PASS"},
                  "cost": {"usd": 0.2, "unknown": False}, "rows": [{"seat_id": "critic", "usd": 0.2}]}
        for reused in (False, True):
            outcome = _outcome_from_result(SimpleNamespace(name="weather"), SimpleNamespace(tree_sha="a", delivery={}),
                                           review_result(record, reused=reused), usage_root=root, rebuttal_sha="")
            assert outcome.total_usd == expected
        detail = _render_ledger_review_detail(root, "weather", record)
        assert ("$0.30" if expected is not None else "cost unknown") in detail["markdown"]
        written = review_ledger.write_record(root, {**record, "record_id": wave})
        assert review_ledger.load_record(root, written["record_id"])["cost"] == {
            "usd": 0.2 if expected is None else expected, "unknown": expected is None}


def test_cost_unknown_when_an_undispatched_roster_is_incomplete(root):  # noqa: F811
    from ouroboros.review_price import skill_result_usage

    partial = {"aggregate": "NOT_DISPATCHED", "panel": {"assigned": ["one", "two"]},
               "rows": [{"seat_id": "one", "operation_state": "not_dispatched"}]}
    assert skill_result_usage(root, "weather", partial).get("total_usd") is None


def test_history_never_attributes_another_purchase_in_a_shared_legacy_wave(root):  # noqa: F811
    from ouroboros.skill_review_history import _render_ledger_review_detail

    attempts = []
    for i in (1, 2):
        attempts += _attempt(i, wave="legacy-retry-key", row="critic", model=MODEL, cost=i / 1000,
                             review_skill="weather", prompt_tokens=10 * i, completion_tokens=5 * i)
    write_journal(root, attempts)
    ledger_rows(root)
    for i in (1, 2):
        record = {"surface": "skill", "state": "settled", "record_id": f"purchase-{i}",
                  "review_wave_id": "legacy-retry-key", "verdict": {"aggregate": "PASS"},
                  "rows": [{"seat_id": "critic", "status": "responded", "operation_id": f"op-{i}"}]}
        markdown = _render_ledger_review_detail(root, "weather", record)["markdown"]
        assert "cost unknown" in markdown and "45 tokens" not in markdown


def test_skill_price_needs_the_waves_own_session_receipt(root):  # noqa: F811
    from ouroboros import delegate_custody as custody
    from ouroboros import review_ledger, usage_accounting
    from ouroboros.review_price import skill_result_usage

    wave = "purchase"
    write_journal(root, _attempt(1, wave=wave, row="critic", model=MODEL, cost=.04, review_skill="weather",
                                 prompt_tokens=10, completion_tokens=5))
    ledger_rows(root)
    record = {"record_id": wave, "review_wave_id": wave, "subject": {"skill": "weather"}, "task_id": "t",
              "surface": "skill", "state": "settled", "verdict": {"aggregate": "PASS"},
              "rows": [{"seat_id": "critic", "status": "responded", "usd": .04}]}
    other = custody.RunCustody(run_id="other-review", task_id="t", root_task_id="t", review_skill="weather",
                               review_wave_id="other", route_id="test")
    assert custody.record_started(root, other)
    assert skill_result_usage(root, "weather", record)["total_usd"] == .04
    record["rows"].append({"seat_id": "session", "outcome": {"usage_ref": {"delegated_run_id": "owed-session"}}})
    assert skill_result_usage(root, "weather", record)["total_usd"] is None  # seat known, custody still missing
    run = custody.RunCustody(run_id="owed-session", task_id="t", root_task_id="t", review_skill="weather",
                             review_wave_id=wave, review_slot_id="session", route_id="test")
    assert custody.record_started(root, run)
    assert skill_result_usage(root, "weather", record)["total_usd"] is None
    assert review_ledger.write_record(root, record)["cost"] == {"usd": .04, "unknown": True}

    # A collected receipt gets counted once; the other review's live run is irrelevant.
    usage_accounting.record_subscription_session(run.run_id, drive_root=root, route="test", task_id="t",
        root_task_id="t", review_skill="weather", review_wave_id=wave, review_slot_id="session", spend_usd=.30)
    assert skill_result_usage(root, "weather", record)["total_usd"] is None  # the session is still live
    custody.emit(root, custody.SETTLED, {"run_id": run.run_id, "task_id": "t", "state": "succeeded"})
    assert skill_result_usage(root, "weather", record)["total_usd"] == pytest.approx(.34)


def test_partial_mixed_panel_keeps_only_the_measured_subtotal(root):  # noqa: F811
    from ouroboros import review_ledger
    from ouroboros.skill_review_history import _render_ledger_review_detail

    wave = "mixed"
    journal = _attempt(1, wave=wave, row="api", model=MODEL, cost=.04, review_skill="weather")
    journal.append(_attempt(2, wave=wave, row="session", model=LIGHT, cost=None, kind="subscription_session",
                            provider="claudexor", review_skill="weather")[-1])  # one-shot receipt
    write_journal(root, journal)
    ledger_rows(root)
    record = review_ledger.write_record(root, {"surface": "skill", "state": "settled", "record_id": wave,
        "review_wave_id": wave, "subject": {"skill": "weather"}, "verdict": {"aggregate": "PASS"},
        "rows": [{"seat_id": "api", "status": "responded"}, {"seat_id": "session", "status": "responded"}]})
    assert record["cost"] == {"usd": .04, "unknown": True}
    detail = _render_ledger_review_detail(root, "weather", record)["markdown"]
    assert "cost unknown" in detail and "$0.04 for the priced calls" in detail


def test_unrelated_record_revision_preserves_a_bill_from_the_billing_drive(root):  # noqa: F811
    from ouroboros import review_ledger
    from ouroboros.usage_accounting import UsageScope, usage_scope

    billing = root / "payer"
    wave = "purchase"
    write_journal(billing, _attempt(1, wave=wave, row="critic", model=MODEL, cost=.04, review_skill="weather"))
    ledger_rows(billing)
    record = {"record_id": wave, "review_wave_id": wave, "subject": {"skill": "weather"},
              "surface": "skill", "state": "settled", "verdict": {"aggregate": "PASS"}}
    with usage_scope(UsageScope(drive_root=billing, review_wave_id=wave, review_skill="weather")):
        assert review_ledger.write_record(root, record)["cost"] == {"usd": .04, "unknown": False}
    revised = review_ledger.revise_record(root, wave, lambda row: {**row, "author_note": "read"})
    assert revised["cost"] == {"usd": .04, "unknown": False}


def test_durable_skill_bill_on_a_different_readers_drive(root, monkeypatch):  # noqa: F811
    from ouroboros import review_ledger
    from ouroboros.skill_review_history import _render_ledger_review_detail
    from ouroboros.tools.skill_exec import _handle_review_skill
    from ouroboros.tools.registry import ToolContext
    from ouroboros.usage_accounting import UsageScope, usage_scope

    payer = root / "payer"
    wave = "settled-purchase"
    write_journal(payer, _attempt(1, wave=wave, row="critic", model=MODEL, cost=.04, review_skill="weather",
                                  prompt_tokens=20, completion_tokens=5))
    ledger_rows(payer)
    record = {"record_id": wave, "review_wave_id": wave, "subject": {"skill": "weather", "tree_sha": "bytes"},
              "task_id": "t", "surface": "skill", "state": "settled", "verdict": {"aggregate": "PASS"}}
    with usage_scope(UsageScope(drive_root=payer, review_wave_id=wave, review_skill="weather")):
        record = review_ledger.write_record(root, record)
    assert record["cost"] == {"usd": .04, "unknown": False}
    assert "$0.04" in _render_ledger_review_detail(root, "weather", record)["markdown"]
    from tests._skill_review_shared import _build_script_skill as _build_skill

    _build_skill(root / "skills" / "external", "weather")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="t")
    read = _handle_review_skill(ctx, skill="weather", review_reference={"record_id": wave, "content_hash": "bytes"})
    detail = json.loads(read.split("\n", 1)[1])
    assert detail["wave_cost"] == record["cost"] and detail["total_tokens"] is None
    assert detail["cost"] == {"usd": 0, "unknown": False}


def test_skill_price_excludes_legacy_retries_with_one_billing_key(root):  # noqa: F811
    from ouroboros.review_price import SKILL_USAGE_CATEGORY

    attempts = []
    for i, (wave, category, cost) in enumerate([
        ("review:repo:skill:abc:skill", LEGACY_PANEL_CATEGORY, .10),
        ("review:repo:skill:abc:skill", LEGACY_PANEL_CATEGORY, .20),
        ("review:repo:skill:abc:skill", SKILL_USAGE_CATEGORY, .05),  # continuation of the old roster
        ("rl-20261130T185029-2eab9120cdef", SKILL_USAGE_CATEGORY, .07),
        ("rl-20261130T185029-2eab9120cdef", LEGACY_PANEL_CATEGORY, .02),  # same purchase's light call
    ]):
        attempts += _attempt(i, wave=wave, row="critic", model=MODEL, cost=cost, review_skill="weather", category=category)
    write_journal(root, attempts)
    ledger_rows(root)
    price = review_price(root, "critic", MODEL, category=SKILL_USAGE_CATEGORY)
    assert price.reviews == 1 and price.usd == pytest.approx(.09)
    assert review_price(root, "critic", MODEL) is None


def test_commit_price_excludes_legacy_change_retries_with_one_billing_key(root):  # noqa: F811
    """A change wave once billed its round's retry key, which joins every repeat of that round (a new purchase after no
    verdict among them) into one sample; a purchase id and the commit gate's own key each still price one review."""
    attempts = []
    for i, (wave, cost) in enumerate([("review:repo:change:abc:index", .10), ("review:repo:change:abc:index", .20),
                                      ("rl-20261213T101500-2eab9120cdef", .07), ("commit_review:gate", .05)]):
        attempts += _attempt(i, wave=wave, row="critic", model=MODEL, cost=cost)
    write_journal(root, attempts)
    ledger_rows(root)
    price = review_price(root, "critic", MODEL)
    assert price.reviews == 2 and (round(price.low, 2), round(price.high, 2)) == (.05, .07)


def test_settled_verdict_keeps_bill_partial_until_adviser_finishes(root):  # noqa: F811
    from ouroboros import review_ledger, usage_accounting as ua
    from ouroboros.review_price import skill_result_usage
    from ouroboros.tools.review_change import review_result

    wave = "adviser"
    scope = ua.UsageScope(drive_root=root, task_id="t", review_skill="weather", review_wave_id=wave)

    def charge(usd):
        with ua.usage_scope(scope):
            held = ua.reserve_attempt(ua.AttemptRequest(model=MODEL, provider="fixture", reservation_usd=usd))
            ua.mark_dispatched(held)
            ua.settle_attempt(held, {"prompt_tokens": 10, "completion_tokens": 2}, cost_usd=usd, cost_final=True)

    charge(.06)
    voter = {"seat_id": "voter", "status": "responded"}
    adviser = {"seat_id": "adviser", "additional": True, "operation_state": "pending_dispatch"}
    record = review_ledger.write_record(root, {"record_id": wave, "review_wave_id": wave, "surface": "skill",
        "subject": {"skill": "weather"}, "state": "settled", "verdict": {"aggregate": "PASS"}, "rows": [voter, adviser]})
    assert record["cost"] == {"usd": .06, "unknown": True}
    read = review_result(record, reused=True)
    assert read["aggregate"] == "PASS" and read["cost"]["usd"] == 0
    assert skill_result_usage(root, "weather", read)["total_usd"] is None
    charge(.12)
    record = review_ledger.revise_record(root, wave, lambda r: {**r, "rows": [voter, {
        **adviser, "operation_state": "responded", "status": "responded"}]})
    assert record["cost"] == {"usd": pytest.approx(.18), "unknown": False}


def test_a_continuation_never_sent_keeps_the_answered_advisers_measured_bill(root, monkeypatch):  # noqa: F811
    """The only counted seat stopped with its call still open, its continuation was never sent (NOT_DISPATCHED),
    and the additional seat had answered for a measured $0.04 under this purchase. The record and its free read keep
    that subtotal while the whole bill stays unknown; only a wave that bought nothing at all reads as $0."""
    from ouroboros import review_ledger
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.skill_exec import _handle_review_skill
    from tests._skill_review_shared import _build_script_skill as _build_skill

    wave = "continued-purchase"
    stopped = [dict(row, review_skill="weather") for row in _attempt(1, wave=wave, row="voter", model=MODEL,
                                                                     cost=None, settled=False)]
    answered = _attempt(2, wave=wave, row="adviser", model=MODEL, cost=.04, review_skill="weather",
                        prompt_tokens=12, completion_tokens=2)
    write_journal(root, stopped + answered)
    ledger_rows(root)
    rows = [{"seat_id": "voter", "operation_state": "not_dispatched", "prior_operations": [{"operation_id": "op-1"}]},
            {"seat_id": "adviser", "additional": True, "operation_state": "responded", "status": "responded"}]
    record = review_ledger.write_record(root, {"record_id": wave, "review_wave_id": wave, "task_id": "t",
        "subject": {"skill": "weather", "tree_sha": "bytes"}, "surface": "skill", "state": "settled",
        "verdict": {"aggregate": "NOT_DISPATCHED"}, "panel": {"assigned": ["voter"], "additional": ["adviser"]},
        "rows": rows})
    assert record["cost"] == {"usd": .04, "unknown": True}
    _build_skill(root / "skills" / "external", "weather")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    read = _handle_review_skill(ToolContext(repo_dir=root, drive_root=root, task_id="t"), skill="weather",
                                review_reference={"record_id": wave, "content_hash": "bytes"})
    detail = json.loads(read.split("\n", 1)[1])
    assert detail["cost"] == {"usd": 0, "unknown": False} and detail["wave_cost"] == record["cost"]


def test_result_only_and_unidentified_past_panels_have_no_commit_price(root):  # noqa: F811
    from ouroboros.review_records import ReviewRequest
    from ouroboros.review_substrate import review_usage_category

    rows = []
    for i, (seat, wave, parts) in enumerate([
        ("result-only", "result", ["result"]), ("unidentified", "historic", []),
        ("commit", "code", ["change", "coupling"]), ("resumed", "older", []),
        ("resumed", "older", ["change"]),
    ]):
        request = ReviewRequest(surface="multi_model_review", goal="review", policy={"parts": parts})
        category = review_usage_category(request.reporting_surface)
        rows += _attempt(i, row=seat, wave=wave, category=category, model=MODEL, cost=.12)
    write_journal(root, rows)
    ledger_rows(root)
    assert review_price(root, "result-only", MODEL) is None
    assert review_price(root, "result-only", MODEL, category="result_review_review").usd == .12
    assert review_price(root, "unidentified", MODEL) is None
    assert review_price(root, "resumed", MODEL) is None
    assert review_price(root, "commit", MODEL).usd == .12


def test_pending_wave_cost_is_a_subtotal_on_record_and_free_read(root, monkeypatch):  # noqa: F811
    from ouroboros import review_ledger
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.skill_exec import _handle_review_skill
    from tests._skill_review_shared import _build_script_skill as _build_skill

    wave = "pending-purchase"
    completed = _attempt(1, wave=wave, row="critic", model=MODEL, cost=.04, review_skill="weather",
                         prompt_tokens=12, completion_tokens=2)
    pending = [dict(row, review_skill="weather") for row in _attempt(2, wave=wave, row="second", model=MODEL,
                                                                     cost=None, settled=False)]
    write_journal(root, completed + pending)
    ledger_rows(root)
    record = review_ledger.write_record(root, {"record_id": wave, "review_wave_id": wave, "task_id": "t",
        "subject": {"skill": "weather", "tree_sha": "bytes"}, "surface": "skill", "state": "pending",
        "verdict": {"aggregate": "NOT_PERFORMED"}, "rows": [
            {"seat_id": "critic", "status": "responded"}, {"seat_id": "second", "status": "pending"}]})
    _build_skill(root / "skills" / "external", "weather")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    read = _handle_review_skill(ToolContext(repo_dir=root, drive_root=root, task_id="t"), skill="weather",
                                review_reference={"record_id": wave, "content_hash": "bytes"})
    detail = json.loads(read.split("\n", 1)[1])
    assert detail["cost"] == {"usd": 0, "unknown": False}
    assert detail["progress"]["rounds"] == 1 and detail["progress"]["total_tokens"] == 14
    assert detail["wave_cost"] == record["cost"] == {"usd": .04, "unknown": True}


def test_commit_price_excludes_only_matching_legacy_wave_and_seat(root):  # noqa: F811
    rows = []
    for i, (wave, seat, category, skill) in enumerate([
        ("overlap", "one", REVIEW_USAGE_CATEGORY, ""), ("overlap", "one", LEGACY_PANEL_CATEGORY, ""),
        ("overlap", "two", REVIEW_USAGE_CATEGORY, ""), ("other", "one", REVIEW_USAGE_CATEGORY, ""),
        ("other", "one", LEGACY_PANEL_CATEGORY, "weather"), ("other", None, LEGACY_PANEL_CATEGORY, ""),
        (None, "two", LEGACY_PANEL_CATEGORY, ""),
    ]):
        rows += _attempt(i, wave=wave, row=seat, model=MODEL, cost=.10 + i, category=category, review_skill=skill)
    write_journal(root, rows)
    ledger_rows(root)
    assert review_price(root, "one", MODEL).as_cost()["usd_per_review"] == 3.10
    assert review_price(root, "two", MODEL).as_cost()["usd_per_review"] == 2.10


def _published(data_root, category=REVIEW_USAGE_CATEGORY):
    return data_root / "state" / f"review_price_table.{category}.json"


def _ledger_reads(monkeypatch):
    reads, real_read = [], usage_store.read

    def counting(*args, **kwargs):
        reads.append(1)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(usage_store, "read", counting)
    return reads


def _clock(monkeypatch):
    """The price module's clock, moved by hand."""
    now = [time.time()]
    monkeypatch.setattr(rp, "time", SimpleNamespace(time=lambda: now[0]))
    return now


def _another_process():
    rp._tables.clear()  # nothing held in memory: only the publication and the ledger are left


def _reviews(row, model, waves, *, day, unpriced=()):
    """``waves`` reviews by ``row``, one a minute: a reviewer call of (wave+1) cents, then a 0.1-cent extraction."""
    records = []
    for wave in range(waves):
        for call, (name, cost) in enumerate(((model, (wave + 1) / 100), (LIGHT, 0.001))):
            cost = None if wave in unpriced and not call else cost
            records += [{**record, "attempt_id": f"{row}-{wave}-{call}", "ts": f"2026-10-{day:02d}T10:{wave:02d}:00Z"}
                        for record in _attempt(0, wave=f"{row}-wave-{wave}", row=row, model=name, cost=cost)]
    return records


def test_the_publication_holds_only_each_pairs_answer_for_common_and_quiet_rows(root, monkeypatch):  # noqa: F811
    rare = "openrouter/rare-reviewer"
    write_journal(root, [*_reviews("quiet", rare, 1, day=1), *_reviews("busy", MODEL, 45, day=17, unpriced=(30, 44))])
    ledger_rows(root)
    assert review_price(root, "busy", MODEL) is not None
    _another_process()
    reads = _ledger_reads(monkeypatch)
    busy = review_price(root, "busy", MODEL)
    assert not reads, "the publication itself answers"
    # The 20 newest priced waves (23-43 without the unpriced 30; 44 is unpriced too), each the whole seat's sum.
    assert (busy.reviews, busy.low, busy.usd, busy.high) == (20, *map(pytest.approx, (0.241, 0.346, 0.441)))
    quiet = review_price(root, "quiet", rare)
    assert (quiet.reviews, quiet.usd) == (1, pytest.approx(0.011)), "older than every busy wave, still answered"

    with usage_store.read(root) as txn:
        seats = txn.review_seat_costs(*rp._seat_selection(REVIEW_USAGE_CATEGORY), limit=rp._SCAN_LIMIT)
    pairs = {(seat["row_id"], model) for seat in seats for model in seat["models"].split(",")}
    assert len(seats) == 46 and len(pairs) == 4
    for row, model in pairs:  # the historical answer, read pair by pair from the selection itself
        costs = [seat["usd"] for seat in seats if seat["row_id"] == row and seat["priced"]
                 and seat["usd"] is not None and model in seat["models"].split(",")][:rp.RECENT_REVIEWS]
        assert review_price(root, row, model) == rp.ReviewPrice(
            statistics.median(costs), len(costs), min(costs), max(costs)), (row, model)
    stored = _published(root).read_text(encoding="utf-8")
    payload = json.loads(stored)
    assert set(payload) == {SCHEMA_VERSION_KEY, "category", "published_at", "prices"}
    assert sorted((row, model) for row, model, *_ in payload["prices"]) == sorted(pairs)
    assert all(len(entry) == 6 for entry in payload["prices"]) and "wave" not in stored and len(stored) < 600


def test_a_publication_serves_another_process_for_half_an_hour_from_its_computation(root, monkeypatch):  # noqa: F811
    _seed(root)
    now, reads = _clock(monkeypatch), _ledger_reads(monkeypatch)

    def both():
        return [review_price(root, "critic", MODEL, category=category)
                for category in (REVIEW_USAGE_CATEGORY, PLAN_USAGE_CATEGORY)]

    first = both()
    assert len(reads) == 2 and first[0] != first[1], "each category computes and publishes its own table"
    now[0] += 29 * 60
    _another_process()
    assert both() == first and len(reads) == 2
    now[0] += 2 * 60  # minute 31: the warm read at minute 29 renewed nothing
    assert both() == first and len(reads) == 4


def test_a_successful_empty_read_is_published_and_a_refused_one_keeps_nothing(root, monkeypatch):  # noqa: F811
    write_journal(root, _history())  # not imported yet: the store refuses a display read
    reads, empty = _ledger_reads(monkeypatch), root / "other-store"
    assert review_price(root, "critic", MODEL) is None and review_price(root, "critic", MODEL) is None
    assert len(reads) == 2 and not _published(root).exists()
    assert review_price(empty, "critic", MODEL) is None
    _another_process()
    assert review_price(empty, "critic", MODEL) is None and len(reads) == 3
    assert json.loads(_published(empty).read_text(encoding="utf-8"))["prices"] == []
    ledger_rows(root)  # the import lands, and the very next lookup has the price
    assert review_price(root, "critic", MODEL).reviews == 4


def test_a_refusal_after_expiry_reads_cost_unknown_until_a_later_lookup_succeeds(root, monkeypatch):  # noqa: F811
    _seed(root)
    now = _clock(monkeypatch)
    good = review_price(root, "critic", MODEL)
    stored = _published(root).read_bytes()
    now[0] += 31 * 60  # the held table and the published one are both expired
    real_read, refused = usage_store.read, []

    def refusing(*args, **kwargs):
        refused.append(1)
        raise usage_store.UsageLockUnavailable("the ledger is busy", reason="contention")

    monkeypatch.setattr(usage_store, "read", refusing)
    for _ in range(2):
        assert review_price_text(review_price(root, "critic", MODEL)) == "cost unknown"
    assert len(refused) == 2 and _published(root).read_bytes() == stored
    monkeypatch.setattr(usage_store, "read", real_read)
    assert review_price(root, "critic", MODEL) == good
    assert json.loads(_published(root).read_text(encoding="utf-8"))["published_at"] == now[0]


def _entry(usd=9.0, reviews=1, low=9.0, high=9.0):
    return ["critic", MODEL, usd, reviews, low, high]


@pytest.mark.parametrize("spoil", [
    lambda table: "{",
    lambda table: "[]",
    lambda table: {**table, SCHEMA_VERSION_KEY: 1},  # an older selection's, which merged a round's purchases
    pytest.param(lambda table: {**table, SCHEMA_VERSION_KEY: 2, "prices": [_entry()]}, id="before-credit-selection"),
    pytest.param(lambda table: {**table, SCHEMA_VERSION_KEY: rp._TABLE_SCHEMA + 1, "prices": [_entry()]}, id="future-schema"),
    lambda table: {**table, "category": PLAN_USAGE_CATEGORY},
    lambda table: {key: value for key, value in table.items() if key != "prices"} | {"rows": []},
    lambda table: {**table, "prices": {}},
    lambda table: {**table, "prices": ["not a price"]},
    lambda table: {**table, "prices": [_entry(usd="9.0")]},
    lambda table: {**table, "prices": [_entry(usd=float("nan"))]},
    lambda table: {**table, "prices": [_entry(reviews=0)]},
    lambda table: {**table, "prices": [_entry(reviews=rp.RECENT_REVIEWS + 1)]},
    lambda table: {**table, "prices": [_entry(low=-1.0)]},
    lambda table: {**table, "prices": [_entry(low=9.5, high=10.0)]},
    lambda table: {**table, "prices": [_entry(low=8.0, high=8.5)]},
    lambda table: {**table, "prices": [_entry(), _entry()]},
    lambda table: {**table, "published_at": None},
    lambda table: {**table, "published_at": float("nan"), "prices": []},
    lambda table: {**table, "published_at": table["published_at"] + 60, "prices": []},
])
def test_a_broken_foreign_or_future_publication_is_replaced_from_the_ledger(root, spoil):  # noqa: F811
    _seed(root)
    good = review_price(root, "critic", MODEL)
    path = _published(root)
    spoiled = spoil(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(spoiled if isinstance(spoiled, str) else json.dumps(spoiled), encoding="utf-8")
    _another_process()
    assert review_price(root, "critic", MODEL) == good
    landed = json.loads(path.read_text(encoding="utf-8"))
    assert (landed[SCHEMA_VERSION_KEY], landed["category"]) == (rp._TABLE_SCHEMA, REVIEW_USAGE_CATEGORY) and landed["prices"]
    assert landed["published_at"] <= time.time()


@pytest.mark.parametrize("amount", [1e26, sys.float_info.max / 2])
def test_a_huge_amount_in_a_well_formed_publication_still_prints(root, amount):  # noqa: F811
    _seed(root)
    assert review_price(root, "critic", MODEL) is not None
    path = _published(root)
    table = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**table, "prices": [_entry(amount, 2, amount, amount)]}), encoding="utf-8")
    _another_process()
    price = review_price(root, "critic", MODEL)
    assert price.usd == amount, "no cap: a well-formed amount is read as it stands"
    assert review_price_text(price) == f"≈${amount!r} per review (median of 2 measured, ${amount!r}–${amount!r})"


def test_an_unusual_category_is_queried_as_written_and_stays_one_file_name(root, monkeypatch):  # noqa: F811
    odd = "x/../../escape\\y"  # even read as a path it would stay inside this synthetic root
    write_journal(root, _attempt(0, wave="w-odd", row="critic", model=MODEL, cost=0.5, category=odd))
    ledger_rows(root)
    reads = _ledger_reads(monkeypatch)
    price = review_price(root, "critic", MODEL, category=odd)
    _another_process()
    assert price.usd == 0.5 and review_price(root, "critic", MODEL, category=odd) == price and len(reads) == 1
    assert list(root.rglob("*review_price_table*")) == [
        root / "state" / "review_price_table.x_.._.._escape_y.json"]
    assert not list(root.rglob("*escape\\y*"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
def test_the_publication_is_owner_only_even_over_a_wider_file(root):  # noqa: F811
    _seed(root)
    path = _published(root)
    assert review_price(root, "critic", MODEL) is not None
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.write_text("{", encoding="utf-8")
    path.chmod(0o644)
    _another_process()
    assert review_price(root, "critic", MODEL) is not None
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and json.loads(path.read_text(encoding="utf-8"))["prices"]


def test_a_publication_that_cannot_land_costs_the_consumer_nothing(root):  # noqa: F811
    _seed(root)
    _published(root).mkdir(parents=True)
    assert review_price(root, "critic", MODEL).reviews == 4


def _pool_get(monkeypatch, data_root, *targets):
    """``row_costs`` of the real ``GET /api/review-pool`` payload for one marked row per ``(row id, target)``."""
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(settings_mod, "DATA_DIR", data_root)
    items = [{"subagent_id": row_id, "recommended_use": "Reviews diffs.", "review_eligible": True,
              "route": {"kind": "api_model", "target_id": target}} for row_id, target in targets]
    payload = settings_mod.review_pool_payload({"OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": items})})
    assert not payload["config_error"] and [row["cost"] for row in payload["pool"]] == [
        payload["row_costs"][row_id] for row_id, _target in targets]
    return payload["row_costs"]


PAID_ROWS = (("critic", MODEL), ("mixed", MODEL), ("newcomer", MODEL))
# A pool GET prices both a commit review and a skill review: one table read each per build (``review_price_reader``).
POOL_CATEGORIES = 2


def _commit_part(cost):
    """A row's commit-review price, without the skill-review price the pool GET shows beside it."""
    return {key: value for key, value in cost.items() if key != "skill_review"}


@pytest.mark.parametrize("stored", [None, "empty", "{"])
def test_the_pool_get_prices_from_the_ledger_without_writing_the_publication(root, monkeypatch, stored):  # noqa: F811
    _seed(root)
    path = _published(root)
    if stored == "empty":  # a well-formed but long expired empty table
        stored = json.dumps({SCHEMA_VERSION_KEY: rp._TABLE_SCHEMA, "category": REVIEW_USAGE_CATEGORY, "published_at": 0.0, "prices": []})
    if stored is not None:
        path.write_text(stored, encoding="utf-8")

    def untouched():
        return not path.exists() if stored is None else path.read_bytes() == stored.encode("utf-8")

    reads = _ledger_reads(monkeypatch)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert (costs["critic"]["reviews"], round(costs["critic"]["usd_per_review"], 2)) == (4, 0.91)
    assert costs["mixed"]["reviews"] == 1 and costs["newcomer"]["basis"] == "unknown"
    assert len(reads) == POOL_CATEGORIES and untouched()
    assert _pool_get(monkeypatch, root, *PAID_ROWS) == costs and len(reads) == POOL_CATEGORIES and untouched()
    _another_process()  # a new worker, with nothing in memory, computes and publishes
    assert review_price(root, "critic", MODEL).as_cost() == _commit_part(costs["critic"]) and len(reads) == POOL_CATEGORIES + 1
    published = path.read_bytes()
    assert json.loads(published)["prices"]
    _another_process()  # and a GET with nothing in memory reads that publication as it stands (the skill price, never
    # published by a passive read, is read again)
    assert _pool_get(monkeypatch, root, *PAID_ROWS) == costs and len(reads) == POOL_CATEGORIES + 2
    assert path.read_bytes() == published


@pytest.mark.parametrize("shared_first", [False, True])
def test_a_passive_sample_publishes_once_at_its_own_clock_and_a_fresh_file_stands(root, monkeypatch, shared_first):  # noqa: F811
    _seed(root)
    path = _published(root)
    now, ledger_reads = _clock(monkeypatch), _ledger_reads(monkeypatch)
    shared_reads, read_shared = [], rp._read_shared

    def observe(*args):
        shared_reads.append(1)
        return read_shared(*args)

    monkeypatch.setattr(rp, "_read_shared", observe)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    computed = now[0]
    assert len(ledger_reads) == len(shared_reads) == POOL_CATEGORIES and not path.exists()
    now[0] += 30
    if shared_first:  # a different process published after this one computed its passive sample
        path.write_text(json.dumps({SCHEMA_VERSION_KEY: rp._TABLE_SCHEMA, "category": REVIEW_USAGE_CATEGORY,
                                    "published_at": now[0], "prices": [_entry()]}), encoding="utf-8")
        existing = path.read_bytes()
    active = review_price(root, "critic", MODEL)
    published = path.read_bytes()
    if shared_first:
        assert published == existing and active.usd == 9.0
    else:
        assert active.as_cost() == _commit_part(costs["critic"]) and json.loads(published)["published_at"] == computed
    assert review_price(root, "critic", MODEL) == active
    assert len(ledger_reads) == POOL_CATEGORIES and len(shared_reads) == POOL_CATEGORIES + 1, (
        "a held active hit touches neither disk nor ledger")
    _another_process()
    assert review_price(root, "critic", MODEL) == active and len(ledger_reads) == POOL_CATEGORIES


def test_a_passive_read_takes_a_fresh_file_over_its_pending_sample(root, monkeypatch):  # noqa: F811
    _seed(root)
    now, reads = _clock(monkeypatch), _ledger_reads(monkeypatch)
    path = _published(root)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert len(reads) == POOL_CATEGORIES and not path.exists()
    assert _pool_get(monkeypatch, root, *PAID_ROWS) == costs and len(reads) == POOL_CATEGORIES and not path.exists()
    now[0] += 60
    path.write_text(json.dumps({SCHEMA_VERSION_KEY: rp._TABLE_SCHEMA, "category": REVIEW_USAGE_CATEGORY,
                                "published_at": now[0], "prices": [_entry()]}), encoding="utf-8")
    worker = path.read_bytes()
    taken = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert _commit_part(taken["critic"]) == rp.ReviewPrice(usd=9.0, reviews=1, low=9.0, high=9.0).as_cost()
    assert taken["mixed"]["basis"] == taken["newcomer"]["basis"] == "unknown"
    assert path.read_bytes() == worker and len(reads) == POOL_CATEGORIES
    assert review_price(root, "critic", MODEL).usd == 9.0 and len(reads) == POOL_CATEGORIES
    assert path.read_bytes() == worker


@pytest.mark.parametrize("publish", [False, True], ids=["passive", "active"])
@pytest.mark.parametrize("refused", [False, True], ids=["new-measurement", "refused"])
def test_a_sample_that_expires_during_the_file_read_is_never_kept(root, monkeypatch, publish, refused):  # noqa: F811
    from ouroboros import usage_store

    _seed(root)
    now, reads = _clock(monkeypatch), _ledger_reads(monkeypatch)
    costs = _pool_get(monkeypatch, root, *PAID_ROWS)
    assert len(reads) == POOL_CATEGORIES and not _published(root).exists()
    if refused:
        def refuse(*_args, **_kwargs):
            reads.append("refused")
            raise usage_store.UsageLockUnavailable("the ledger is busy", reason="contention")

        monkeypatch.setattr(usage_store, "read", refuse)
    read_shared = rp._read_shared

    def slow_read(*args):
        now[0] += 31 * 60
        return read_shared(*args)

    monkeypatch.setattr(rp, "_read_shared", slow_read)
    if publish:
        price = review_price(root, "critic", MODEL)
        assert (None if price is None else price.as_cost()) == (None if refused else _commit_part(costs["critic"]))
    else:
        price = _pool_get(monkeypatch, root, *PAID_ROWS)["critic"]
        assert price["basis"] == "unknown" if refused else price == costs["critic"]
    # The expired sample is discarded and the ledger tried again; a GET's skill sample expired too.
    assert len(reads) == POOL_CATEGORIES + (1 if publish else POOL_CATEGORIES)
    path = _published(root)
    if refused or not publish:
        assert not path.exists()
    else:
        assert json.loads(path.read_text(encoding="utf-8"))["published_at"] == now[0]


def test_a_refused_ledger_is_read_once_per_pool_get_and_the_next_get_recovers(root, monkeypatch):  # noqa: F811
    write_journal(root, _history())  # not imported yet: the store refuses a display read
    reads = _ledger_reads(monkeypatch)
    for attempt in (1, 2):
        costs = _pool_get(monkeypatch, root, *PAID_ROWS)
        assert [cost["basis"] for cost in costs.values()] == ["unknown"] * 3 and len(reads) == POOL_CATEGORIES * attempt
    ledger_rows(root)  # the import lands
    reads.clear()
    assert _pool_get(monkeypatch, root, *PAID_ROWS)["critic"]["reviews"] == 4 and len(reads) == POOL_CATEGORIES
    assert not _published(root).exists()


def test_a_pool_without_a_paid_api_row_never_reads_the_ledger(root, monkeypatch):  # noqa: F811
    _seed(root)
    reads = _ledger_reads(monkeypatch)
    costs = _pool_get(monkeypatch, root, ("critic", "qwen-coder (local)"), ("mixed", "claudexor::codex-models=gpt"))
    assert [cost["basis"] for cost in costs.values()] == ["local_route", "subscription_seat"]
    assert not reads and not _published(root).exists()
