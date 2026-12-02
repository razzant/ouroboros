"""What one review by one reviewer row costs, measured from the usage ledger.

A review is every attempt of one seat in one wave — a reading reviewer's turns and the light
verdict-extraction call summed — so the price of a row is the median of its recent waves on its
model, with their count and range. No history is "cost unknown", never a one-call estimate;
Settings → Agents prints the same words.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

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
    from ouroboros import usage_store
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


def test_settings_prints_the_same_words(root, monkeypatch):  # noqa: F811
    from ouroboros.gateway import settings as settings_mod
    from ouroboros.review_price import SKILL_USAGE_CATEGORY

    write_journal(root, _history() + _attempt(44, wave="skill", row="critic", model=MODEL, cost=0.75,
                                              review_skill="weather", category=SKILL_USAGE_CATEGORY))
    ledger_rows(root)
    monkeypatch.setattr(settings_mod, "DATA_DIR", root)
    rows = [{"subagent_id": "critic", "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}},
            {"subagent_id": "newcomer", "review_eligible": True, "route": {"kind": "api_model", "target_id": MODEL}}]
    costs = settings_mod._review_pool_costs(rows)
    assert costs["critic"]["basis"] == "observed_reviews" and costs["critic"]["reviews"] == 4
    assert costs["newcomer"] == {"usd_per_review": None, "basis": "unknown"}
    script = ("import fs from 'node:fs'; import { reviewCostText } from './web/modules/subagent_status_primitives.js';"
              "const { rows, costs } = JSON.parse(fs.readFileSync(0, 'utf8'));"
              "console.log(JSON.stringify(rows.map((row) => reviewCostText(row, costs[row.subagent_id] || null))));")
    shown = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], cwd=REPO, check=True,
                                      capture_output=True, text=True, encoding="utf-8",
                                      input=json.dumps({"rows": rows, "costs": costs})).stdout)
    commit = review_price_text(review_price(root, "critic", MODEL), "commit review")
    assert shown == [f"{commit} · ≈$0.75 per skill review (1 measured)", "cost unknown"]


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
    assert skill_review_progress(root, "weather", "skill") == {"rounds": 2, "total_tokens": 214, "cost_usd": None, "priced_usd": .2}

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
                          cost_usd=outcome.cost_usd, seats=outcome.seats))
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
            assert outcome.cost_usd == expected
        detail = _render_ledger_review_detail(root, "weather", record)
        assert ("$0.30" if expected is not None else "cost unknown") in detail["markdown"]
        written = review_ledger.write_record(root, {**record, "record_id": wave})
        assert review_ledger.load_record(root, written["record_id"])["cost"] == {
            "usd": 0.2 if expected is None else expected, "unknown": expected is None}


def test_cost_unknown_when_an_undispatched_roster_is_incomplete(root):  # noqa: F811
    from ouroboros.review_price import skill_result_usage

    partial = {"aggregate": "NOT_DISPATCHED", "panel": {"assigned": ["one", "two"]},
               "rows": [{"seat_id": "one", "operation_state": "not_dispatched"}]}
    assert skill_result_usage(root, "weather", partial).get("cost_usd") is None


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
    assert skill_result_usage(root, "weather", record)["cost_usd"] == .04
    record["rows"].append({"seat_id": "session", "outcome": {"usage_ref": {"delegated_run_id": "owed-session"}}})
    assert skill_result_usage(root, "weather", record)["cost_usd"] is None  # seat known, custody still missing
    run = custody.RunCustody(run_id="owed-session", task_id="t", root_task_id="t", review_skill="weather",
                             review_wave_id=wave, review_slot_id="session", route_id="test")
    assert custody.record_started(root, run)
    assert skill_result_usage(root, "weather", record)["cost_usd"] is None
    assert review_ledger.write_record(root, record)["cost"] == {"usd": .04, "unknown": True}

    # A collected receipt gets counted once; the other review's live run is irrelevant.
    usage_accounting.record_subscription_session(run.run_id, drive_root=root, route="test", task_id="t",
        root_task_id="t", review_skill="weather", review_wave_id=wave, review_slot_id="session", spend_usd=.30)
    assert skill_result_usage(root, "weather", record)["cost_usd"] is None  # the session is still live
    custody.emit(root, custody.SETTLED, {"run_id": run.run_id, "task_id": "t", "state": "succeeded"})
    assert skill_result_usage(root, "weather", record)["cost_usd"] == pytest.approx(.34)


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
    from tests.test_skill_exec import _build_skill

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
    assert skill_result_usage(root, "weather", read)["cost_usd"] is None
    charge(.12)
    record = review_ledger.revise_record(root, wave, lambda r: {**r, "rows": [voter, {
        **adviser, "operation_state": "responded", "status": "responded"}]})
    assert record["cost"] == {"usd": pytest.approx(.18), "unknown": False}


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
    from tests.test_skill_exec import _build_skill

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
