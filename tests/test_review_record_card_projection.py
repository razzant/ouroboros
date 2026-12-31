"""A review-ledger record reaches the task card through the production path.

The record is built by the ledger's own builder (``build_commit_gate_record``) and
written where the gate writes it; the real terminal write (``_store_task_result``), the
chat history row (``_record_task_facts``) and the task_done selection carry the
projection, and the real card formatter (``review_record_card.js``) and the task card's
Reviews section (``review_presentation.js``) print it. No hand-built projection.
"""

from tests import _dialogue as dialogue_test
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger as rl
from ouroboros.agent_task_pipeline import _store_task_result
from ouroboros.post_task_synthesis import _record_task_facts
from ouroboros.review_projection import task_review_history
from ouroboros.task_results import load_task_result
from supervisor.events_task_done import _task_done_review_projection

REPO = Path(__file__).resolve().parents[1]
SHOWN = 5  # a card carries the five newest records, as ``## Review records`` lists them
CRITICAL = {"item": "unbounded retry loop", "verdict": "FAIL", "severity": "critical", "reason": "retries forever"}
RENDER = """
import fs from 'node:fs';
import { formatReviewProjection } from './web/modules/review_record_card.js';
import { reviewGroupsFromTaskDetail } from './web/modules/review_presentation.js';
const detail = JSON.parse(fs.readFileSync(0, 'utf8'));
const groups = reviewGroupsFromTaskDetail(detail, detail.task_id);
console.log(JSON.stringify({ card: formatReviewProjection(detail.review_projection), groups }));
"""


def _answer(part, verdict, findings=()):
    findings = [dict(item) for item in findings]
    return {"status": "responded", "verdict": verdict, "findings": findings,
            "critical": sum(1 for item in findings if item.get("severity") == "critical"),
            "coverage": "n/a" if part == "change" else "full"}


def _gate_record(task_id, *, root_task_id="", opus_findings=12, opus_pending=False, critic_answers=False,
                 witnessed=()):
    """One composed commit-gate wave: ``sol`` retrieves (asked both parts), ``opus`` is a
    packet seat whose change answer FAILs with one critical among ``opus_findings`` (or, with
    ``opus_pending``, whose operation is still in flight), and ``critic`` was added beside the
    pool and errored (``critic_answers``: it answered PASS, heard and not counted). Only the
    ``witnessed`` seats have an execution row naming the model they ran; the others carry only
    their request's label, which is no observation."""
    notes = [{"item": f"note {n}", "verdict": "FAIL", "severity": "advisory"} for n in range(opus_findings - 1)]
    opus = ({"slot_id": "opus", "model_id": "anthropic/claude-opus-5", "status": "pending", "parts": ["change"],
             "operation_state": "in_flight", "late_result_pending": True} if opus_pending else
            {"slot_id": "opus", "model_id": "anthropic/claude-opus-5", "status": "responded", "parts": ["change"],
             "answers": {"change": _answer("change", "FAIL", [CRITICAL, *notes])}})
    raws = [
        {"slot_id": "sol", "model_id": "openai/gpt-5.6-sol", "status": "responded", "parts": ["change", "coupling"],
         "answers": {"change": _answer("change", "PASS"),
                     "coupling": _answer("coupling", "PASS", [{"item": "doc drift", "verdict": "PASS"}])}},
        opus,
        ({"slot_id": "critic", "model_id": "google/gemini-3.6-flash", "status": "responded", "parts": ["change"],
          "answers": {"change": _answer("change", "PASS")}} if critic_answers else
         {"slot_id": "critic", "model_id": "", "status": "error", "parts": ["change"]}),
    ]
    plans = [
        {"slot_id": "sol", "model": "openai/gpt-5.6-sol", "route": "api_chat", "parts": ["change", "coupling"],
         "retrieves": True},
        {"slot_id": "opus", "model": "anthropic/claude-opus-5", "route": "api_chat", "parts": ["change"]},
        {"slot_id": "critic", "model": "google/gemini-3.6-flash", "route": "api_chat", "parts": ["change"],
         "additional": True},
    ]
    executions = {plan["slot_id"]: {"ts": "2026-10-08T00:00:01+00:00", "reported_model": plan["model"],
                                    "effective": {"route": "api_chat", "model": plan["model"]}}
                  for plan in plans if plan["slot_id"] in witnessed}
    return rl.build_commit_gate_record({
        "task_id": task_id, "root_task_id": root_task_id or task_id, "enforcement": "blocking",
        "enforcement_blocks": True, "composition": "composed", "chosen_by": "author",
        "composition_reason": "two engines are enough for a docs fix",
        "triad_raw": raws, "structured": {"rows": plans, "started_ts": "2026-10-08T00:00:00+00:00"},
        "slot_executions": executions,
        "binding": {"tree_sha": "t" * 40, "parents": ["p" * 40], "diff_sha256": "d" * 64},
    })


def _terminal(tmp_path, task_id):
    """The task's terminal write, its task_done projection and the chat history row."""
    env, task = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), {"id": task_id, "type": "task"}
    _store_task_result(env, task, "done", {"rounds": 1, "cost": 0}, {"tool_calls": []})
    stored = load_task_result(tmp_path, task_id) or {}
    _record_task_facts(env, task, {"rounds": 1}, {"tool_calls": []}, tmp_path / "logs")
    rows = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    history = next(row for row in rows if row.get("summary_kind") == "host_task_facts" and row["task_id"] == task_id)
    return stored, _task_done_review_projection(stored, {}), history


def _render(task_id, projection):
    result = subprocess.run(["node", "--input-type=module", "-e", RENDER], cwd=REPO, capture_output=True,
                            input=json.dumps({"task_id": task_id, "review_projection": projection}),
                            text=True, encoding="utf-8", check=True)
    return json.loads(result.stdout)


def test_ledger_record_reaches_the_task_card_with_panel_facts_and_per_part_answers(tmp_path):
    # sol's execution row names its model; opus answered with only its request's label, which observes nothing.
    record = rl.write_record(tmp_path, _gate_record("t-rev", witnessed=("sol",)))
    stored, event_projection, history = _terminal(tmp_path, "t-rev")
    projection = stored["review_projection"]
    assert event_projection == projection and history["review_projection"] == projection
    (panel,) = projection["panels"]
    assert panel["record_id"] == record["record_id"] and panel["panel_facts"] == record["panel"]
    assert panel["panel_answers"] == {"counted_answers": 2, "adviser_answers": 0,
                                      "known_answer_models": 1, "unknown_answer_models": 1}
    assert {actor["slot_id"]: actor["observed_model"] for actor in panel["actors"]} == {
        "sol": "openai/gpt-5.6-sol", "opus": "", "critic": ""}
    assert projection["review_records_omitted"] == 0
    # Bounded like every actor projection, and the bound loses no verdict: twelve
    # findings are counted, eight bodies ride, four are said to be omitted.
    opus = next(actor for actor in panel["actors"] if actor["slot_id"] == "opus")
    assert len(opus["findings"]) == 8 and opus["findings_omitted"] == 4
    assert opus["answers"]["change"]["findings"] == 12 and panel["aggregate_signal"] == record["verdict"]["aggregate"] == "FAIL"

    shown = _render("t-rev", projection)
    lines = shown["card"].splitlines()
    assert f"Review panel {record['record_id']}: commit_gate · authority=review_ledger · verdict=FAIL" in lines[0]
    assert "quorum=2/2" in lines[0] and "enforcement=blocking" in lines[0]
    assert "Panel reason: critical_findings" in lines
    composition = next(line for line in lines if line.startswith("Panel composition: "))
    assert composition.startswith("Panel composition: composed · chosen by author · seats=2")
    assert "additional seats=1" in composition and "model not observed on 2 seat(s)" in composition
    assert "2 counted answers" in composition and "1 known model among answers" in composition
    assert "model not observed for 1 answer" in composition and "repeated runs" not in composition
    assert composition.endswith("reason: two engines are enough for a docs fix")
    assert ("Reviewer sol answers: change=responded PASS (findings 0, critical 0)"
            " · coupling=responded PASS (findings 1, critical 0, coverage full)") in lines
    assert "Reviewer opus answers: change=responded FAIL (findings 12, critical 1)" in lines
    assert "Reviewer opus finding: [critical FAIL] unbounded retry loop — reason: retries forever" in lines
    assert "Reviewer opus findings omitted: 4" in lines
    assert any(line.startswith("Reviewer critic: role=commit_gate additional reviewer")
               and "model=not reported · requested=google/gemini-3.6-flash · transport=error · parse=none" in line
               and "quorum=abstains" in line for line in lines)
    assert panel["actors"][-1]["requested_model"] == "google/gemini-3.6-flash"
    assert panel["actors"][-1]["observed_model"] == ""
    assert "Reviewer critic answers: change=error (findings 0, critical 0)" in lines

    # The task card's Reviews section shows the same record under its own group.
    (group,) = [g for g in shown["groups"] if g["surface"] == "review_record"]
    assert group["label"] == "Review records" and group["verdict"] == "FAIL" and group["tone"] == "error"
    assert group["countIsAuthoritative"] is True and group["attemptCount"] == 1
    detail = group["attempts"][0]["detailText"]
    assert composition in detail and "Reviewer opus answers: change=responded FAIL (findings 12, critical 1)" in detail
    assert detail.endswith(f"Full record: state/review_ledger/{record['record_id']}.json")


def test_card_shows_only_this_tasks_records_and_says_when_older_ones_exist(tmp_path):
    # Nothing recorded: no record panel, no composition or answers lines, no group.
    stored, _event, _history = _terminal(tmp_path, "t-none")
    assert not any(panel.get("record_id") for panel in (stored.get("review_projection") or {}).get("panels", []))
    shown = _render("t-none", stored.get("review_projection") or {})
    assert "Panel composition" not in shown["card"] and "answers:" not in shown["card"]
    assert not [g for g in shown["groups"] if g["surface"] == "review_record"]

    # A child's record names the root as its root task; it belongs to the child's card.
    rl.write_record(tmp_path, _gate_record("t-child", root_task_id="t-root"))
    stored, _event, _history = _terminal(tmp_path, "t-root")
    assert not (stored.get("review_projection") or {}).get("panels")

    # More records than a card carries: the newest ones, oldest first, and "1+" more.
    written = [rl.write_record(tmp_path, _gate_record("t-many"))["record_id"] for _ in range(SHOWN + 1)]
    stored, _event, _history = _terminal(tmp_path, "t-many")
    projection = stored["review_projection"]
    assert [panel["record_id"] for panel in projection["panels"]] == written[1:]
    assert projection["review_records_omitted"] == "1+"
    (group,) = [g for g in _render("t-many", projection)["groups"] if g["surface"] == "review_record"]
    assert group["countIsAuthoritative"] is False and group["attemptCount"] == SHOWN


def test_a_review_whose_index_row_went_to_the_archive_is_still_on_the_card(tmp_path, monkeypatch):
    """The index rotated between a review and the end of its work: the finished card named no reviewer at all, while the
    delivery of the same work found the review."""
    # A root publishes its ending once. Each state of the index needs a task still open at that point.
    archived = {task: rl.write_record(tmp_path, _gate_record(task))["record_id"]
                for task in ("t-old", "t-mixed", "t-partial")}
    with monkeypatch.context() as full:
        full.setattr(rl, "INDEX_MAX_BYTES", 1)
        rl.write_record(tmp_path, _gate_record("t-other"))
    hot = rl.index_path(tmp_path).read_text(encoding="utf-8")
    assert all(record_id not in hot for record_id in archived.values())
    projection = _terminal(tmp_path, "t-old")[0]["review_projection"]
    assert [panel["record_id"] for panel in projection["panels"]] == [archived["t-old"]]
    assert projection["review_records_omitted"] == 0, "every part of the index was read"
    (group,) = [g for g in _render("t-old", projection)["groups"] if g["surface"] == "review_record"]
    assert group["verdict"] == "FAIL" and group["countIsAuthoritative"] is True
    # A damaged line names nobody. A part that could not be read may hold more, and the card says so, alone too.
    with rl.index_path(tmp_path).open("a", encoding="utf-8") as index:
        index.write('{"record_id": "rl-torn", "task_\n')
    recent = rl.write_record(tmp_path, _gate_record("t-mixed"))["record_id"]
    mixed = _terminal(tmp_path, "t-mixed")[0]["review_projection"]
    assert [panel["record_id"] for panel in mixed["panels"]] == [archived["t-mixed"], recent]
    assert mixed["review_records_omitted"] == 0
    newer = rl.write_record(tmp_path, _gate_record("t-partial"))["record_id"]
    monkeypatch.setattr(rl, "_index_segments", lambda _root, gaps=None: gaps.add("unlistable_archive") or [])
    assert _terminal(tmp_path, "t-mixed")[0]["review_projection"] == mixed, "a repeated finish keeps the saved evidence"
    projection = _terminal(tmp_path, "t-partial")[0]["review_projection"]
    assert [panel["record_id"] for panel in projection["panels"]] == [newer]
    assert projection["review_records_omitted"] == "unknown"
    alone = _terminal(tmp_path, "t-never-read")[0]["review_projection"]
    assert alone["panels"] == [] and [gap["review_gap"] for gap in alone["gaps"]] == ["index_unavailable"]
    with pytest.raises(OSError, match="read in part: unlistable_archive"):  # the history route answers 503, never an early end
        task_review_history(tmp_path, "t-partial", offset=0, limit=5)


# What the strictness-keyed composer records (IMPL_SPEC §4.6, names as L1 writes them): the pool
# snapshot, strictness, who chose, the seats never reached; per seat its cost. Added here to a
# record the real builder made, so the projection and the card read exactly the stored shape.
SECRET = "sk-or-v1-" + "0123456789abcdef" * 3


def _pool_record(task_id, strictness="advisory", opus_pending=False, **panel):
    record = _gate_record(task_id, opus_pending=opus_pending)
    if strictness in ("advisory", "blocking"):  # the enforcement the wave ran under says the same
        record.enforcement, record.enforcement_blocks = strictness, strictness == "blocking"
    record.panel = {**record.panel, "strictness": strictness, "chosen_by": "ouroboros", "pool": ["sol", "opus", "grok"],
                    "not_reached": [{"seat_id": "critic", "cause": f"engine refused token {SECRET}"}], **panel}
    costs = {"sol": {"cost_usd": 0.4213, "cost_kind": "measured"}, "opus": {"cost_usd": None, "cost_kind": "subscription"},
             "critic": {"cost_usd": None, "cost_kind": "unknown"}}
    for seat in record.rows:
        seat.update(costs[seat["seat_id"]])
    return record


def test_pool_facts_reach_the_card_in_words_while_an_older_record_projects_as_before(tmp_path):
    old = rl.write_record(tmp_path, _gate_record("t-old"))
    rl.write_record(tmp_path, _pool_record("t-pool"))
    (old_panel,) = _terminal(tmp_path, "t-old")[0]["review_projection"]["panels"]
    # The older record: its own panel block, no cost, no seat additions, the card's old lines.
    assert old_panel["panel_facts"] == old["panel"] and "cost" not in old_panel
    assert not any({"cost", "additional"} & set(actor) for actor in old_panel["actors"])
    old_lines = _render("t-old", {"panels": [old_panel]})["card"].splitlines()
    assert any(line.startswith("Panel composition: composed · chosen by author · seats=2") for line in old_lines)
    assert not any(line.startswith(("Panel: ", "Wave total", "Why these reviewers")) for line in old_lines)

    stored, _event, history = _terminal(tmp_path, "t-pool")
    projection = stored["review_projection"]
    assert history["review_projection"] == projection
    (panel,) = projection["panels"]
    facts = panel["panel_facts"]
    assert facts["strictness"] == "advisory" and facts["pool"] == ["sol", "opus", "grok"] and facts["chosen_by"] == "ouroboros"
    assert facts["not_reached"] == [{"seat_id": "critic", "cause": "engine refused token ***REDACTED***"}]
    assert SECRET not in json.dumps(projection)
    actors = {actor["slot_id"]: actor for actor in panel["actors"]}
    assert actors["sol"]["cost"] == {"kind": "usd", "usd": 0.4213} and actors["sol"]["additional"] is False
    assert actors["opus"]["cost"] == {"kind": "subscription", "usd": None}
    assert actors["critic"]["cost"] == {"kind": "unknown", "usd": None} and actors["critic"]["additional"] is True
    assert panel["cost"] == {"usd": 0.4213, "seats": {"usd": 1, "subscription": 1, "unknown": 1}}

    shown = _render("t-pool", projection)
    lines = shown["card"].splitlines()
    assert "Panel: chosen by Ouroboros · 2 of 3 ticked reviewers · 1 adviser, not counted" in lines
    assert "Why these reviewers: two engines are enough for a docs fix" in lines
    assert "Not reached: critic (engine refused token ***REDACTED***)" in lines
    assert "Wave total: $0.42 for the priced seats · 1 seat on a subscription · 1 seat cost unknown" in lines
    assert any(line.startswith("Reviewer sol: counted · $0.42 · role=commit_gate reviewer") for line in lines)
    assert any(line.startswith("Reviewer critic: adviser, not counted · cost unknown · role=") for line in lines)
    assert not any(line.startswith("Panel composition:") for line in lines)
    (group,) = [g for g in shown["groups"] if g["surface"] == "review_record"]
    assert "Panel: chosen by Ouroboros · 2 of 3 ticked reviewers" in group["attempts"][0]["detailText"]


@pytest.mark.parametrize("surface", ["change", "plan"])
@pytest.mark.parametrize("price", ["exact", "partial", "unpriced", "included", "unbooked", "unfinished", "invalid",
                                  "estimated", "unknown-positive", "invalid-zero", "no-placeholder", "cash", "paid_credits",
                                  "unclassified", "unchosen-speed"])
def test_mixed_review_card_separates_observed_session_cash_from_its_route(surface, price):
    from ouroboros.plan_intention_ledger import _ledger_seat
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.review_records import ReviewActorRecord, ReviewSlot
    from ouroboros.review_session_usage import session_usage_chain
    from ouroboros.reviewer_slot_config import reviewer_slot_execution_rows
    from ouroboros.tools.plan_review_runtime import _plan_row_from_actor, plan_participant_observation
    from tests.test_review_cost_knowledge import _through_actor
    from tests.test_review_ledger import _facts

    session = ReviewSlot("seat", "codex=selected", route=ReviewRouteKind.AGENT_SESSION)
    api = ReviewSlot("api", "openrouter/critic")
    admission = {"client": "review", "harnessId": "codex", "profileId": "profile", "payerId": "payer"}
    bill = {"cashKnowledge": "unknown", "cashUsd": 0}
    if price == "no-placeholder":
        del bill["cashUsd"]
    if price in {"unknown-positive", "invalid-zero"}:
        bill["cashUsd"] = 0.37 if price == "unknown-positive" else False
    if price in {"exact", "partial", "estimated", "invalid"}:
        bill = {"cashKnowledge": "estimated" if price == "estimated" else "exact",
                "cashUsd": -0.37 if price == "invalid" else 0.37}
    attempt = {"attemptId": "a01", "usageCost": bill}
    if price in {"included", "unclassified", "cash", "paid_credits"}:
        attempt["processingCostBasis"] = {"kind": "included" if price == "unclassified" else price}
        bill["unknownUsd"] = 0.89 if price in {"unclassified", "cash"} else 0
    if price == "unchosen-speed":  # an ordinary Codex seat: the engine marks no plan work and calls the total unknown
        attempt["processingCostBasis"] = {"kind": "unknown", "debit": "unobserved"}
    if price in {"exact", "partial", "unpriced", "estimated"}:
        attempt["creditAdmissions"] = [admission]
    session_usage = session_usage_chain("run-observed", requested_route="codex=selected",
        observed_attempt={"harness_id": "codex", "model": "observed"},
        summary={"state": "running" if price == "unfinished" else "succeeded",
                 "spendUsd": 0.37 if price == "exact" else None, "spendEstimated": price != "exact"},
        attempt_execution=[attempt, {}] if price == "partial" else [attempt],
        budget={"cashKnowledge": "unknown"} if price == "unchosen-speed" else None, previous=[], ledger_recorded=price != "unbooked")
    kind, cash = {"exact": ("measured", .37), "included": ("subscription", None),
                  "no-placeholder": ("subscription", None)}.get(price, ("unknown", None))
    if price in {"included", "unpriced", "cash", "paid_credits"}:
        assert session_usage["cost_disclosed_usd"] is None and not session_usage["cost_final"]
    seats = [(session, session_usage), (api, {"cost": 0.42, "cost_final": True, "provider": "openrouter"})]
    panel_facts = {"pool": ["seat", "api"], "seats": 2, "strictness": "advisory"}
    if surface == "change":
        actors = [ReviewActorRecord(slot.slot_id, slot.model, "ok", usage=usage) for slot, usage in seats]
        executions = reviewer_slot_execution_rows("commit_gate", actors, {slot.slot_id: slot for slot, _ in seats})
        assert (executions["seat"]["cost_kind"], executions["seat"]["cost_usd"]) == (kind, cash)
        plans = [{"slot_id": slot.slot_id, "model": slot.model, "route": slot.route.value, "parts": ["change"]} for slot, _ in seats]
        results = [{**_through_actor("responded", "settled", usage), "slot_id": slot.slot_id} for slot, usage in seats]
        record = rl.build_commit_gate_record(_facts(results, rows=plans, slot_executions=executions,
                                                    panel=panel_facts)).to_dict()
    else:
        rows = []
        for slot, usage in seats:
            row = _plan_row_from_actor({"slot_id": slot.slot_id, "status": "ok", "usage": usage}, slot)
            facts = {**plan_participant_observation(row), "status": "answered"}
            rows.append(_ledger_seat(SimpleNamespace(slot=slot, seat_id=slot.slot_id, owner_marked=True, host_added=False), facts))
        record = {"record_id": "plan", "surface": "intention", "rows": rows, "panel": panel_facts}
    panel = ledger_record_panel(record)
    dollars, unknown = (0.79 if price == "exact" else 0.42), int(kind == "unknown")
    subscriptions = int(kind == "subscription")
    actor = next(actor for actor in panel["actors"] if actor["slot_id"] == "seat")
    assert record["rows"][0]["requested"]["route"] == "agent_session"
    assert actor["observed_model"] == "observed"
    assert actor["cost"] == {"kind": "usd" if price == "exact" else kind, "usd": cash}
    assert panel["cost"] == {"usd": dollars, "seats": {
        "usd": 2 - unknown - subscriptions, "subscription": subscriptions, "unknown": unknown}}
    shown = _render("t-mixed", {"panels": [panel]})["card"]
    assert ("Wave total: $0.79" if price == "exact" else
            "Wave total: $0.42 · 1 seat on a subscription" if subscriptions else
            "Wave total: $0.42 for the priced seats · 1 seat cost unknown") in shown
    if price in {"included", "unchosen-speed"}:  # beside a paid earlier operation only the unknown one leaves a gap
        record["rows"][0]["prior_operations"] = [{"operation_id": "earlier", "cost_kind": "measured", "cost_usd": 0.37}]
        partial = {"partial": True} if unknown else {}
        assert ledger_record_panel(record)["cost"] == {
            "usd": 0.79, "seats": {"usd": 2 - unknown, "subscription": 0, "unknown": unknown}, **partial}
    if price == "exact":
        # The prior writer labelled even this measured number by its route. A
        # bound saved run was positive evidence; the requested Codex slot alone never was.
        seat = record["rows"][0]
        seat.update(cost_kind="subscription", usage_ref={"delegated_run_id": "run-observed"})
        assert ledger_record_panel(record)["cost"]["usd"] == 0.79
        seat.pop("usage_ref")
        seat["effective"] = {"route": "agent_session", "source": "requested"}
        assert ledger_record_panel(record)["cost"]["usd"] == 0.42


def test_malformed_pool_facts_are_dropped_never_guessed(tmp_path):
    from ouroboros.review_projection import ledger_record_panel

    # A Blocking wave that widened the requested subset: named seats survive, junk entries do not.
    record = rl.write_record(tmp_path, _pool_record("t-wide", strictness="blocking", chosen_by="owner", not_reached="x",
                                                     widened_from=["sol", {"seat_id": "opus"}, 7, ""]))
    facts = ledger_record_panel(record)["panel_facts"]
    assert facts["widened_from"] == ["sol", "opus"] and "not_reached" not in facts
    # A seat's own cost facts decide (an explicit unknown outranks the older `usd` carrier, a
    # measured kind needs an amount); a seat recorded without them shows the money it reported.
    sol, opus, critic = record["rows"]
    sol.update(cost_kind="unknown", cost_usd=None, usd=0.5)
    opus.pop("cost_kind"), opus.pop("cost_usd"), opus.update(usd=0.25)
    critic.update(cost_kind="measured", cost_usd=None)
    assert {actor["slot_id"]: actor["cost"] for actor in ledger_record_panel(record)["actors"]} == {
        "sol": {"kind": "unknown", "usd": None}, "opus": {"kind": "usd", "usd": 0.25},
        "critic": {"kind": "unknown", "usd": None}}
    lines = _render("t-wide", {"panels": [ledger_record_panel(record)]})["card"].splitlines()
    assert "Why these reviewers: widened to every ticked reviewer (Blocking) from the requested sol, opus · reason given: two engines are enough for a docs fix" in lines
    # Neither a pool nor a strictness the card can read: the record prints as before it existed.
    broken = rl.write_record(tmp_path, _pool_record("t-broken", strictness=" ", pool={"sol": True}))
    projected = ledger_record_panel(broken)
    assert "cost" not in projected and not {"pool", "strictness"} & set(projected["panel_facts"])
    assert "Panel composition: composed" in _render("t-broken", {"panels": [projected]})["card"]


def test_an_open_seat_reads_as_awaiting_and_a_preflight_keeps_its_pre_pool_line(tmp_path):
    from ouroboros.review_projection import ledger_record_panel

    # A wave whose opus seat is still in flight, built by the real ledger builder. Its `not_reached`
    # is whatever the producer lists (before fix round 1 the open seat too); the card reads opus's own
    # status, so opus is awaited and only the critic that failed is not reached.
    open_record = _pool_record("t-open", opus_pending=True)
    open_record.panel["not_reached"] = [entry for entry in rl.panel_not_reached(open_record.rows)
                                        if entry["seat_id"] != "opus"] + [{"seat_id": "opus", "cause": "in_flight"}]
    record = rl.write_record(tmp_path, open_record)
    assert record["state"] == "pending"
    (opus,) = [actor for actor in ledger_record_panel(record)["actors"] if actor["slot_id"] == "opus"]
    assert (opus["transport_status"], opus["operation_state"]) == ("pending", "in_flight")
    lines = _render("t-open", {"panels": [ledger_record_panel(record)]})["card"].splitlines()
    assert "Awaiting an answer: opus" in lines, lines
    assert not any(line.startswith("Not reached: opus") for line in lines)
    assert any(line.startswith("Not reached: critic (") for line in lines)

    # A preflight seats one named row and owes no reason: its card keeps the pre-pool line, also for
    # a record written while the composer still stamped pool facts on preflights, and the projection
    # adds no pool-era cost to it. The same record on the commit gate is a pool panel.
    preflight = _pool_record("t-pre")
    preflight.surface = "preflight"
    projected = ledger_record_panel(rl.write_record(tmp_path, preflight))
    assert "cost" not in projected and not any({"cost", "additional"} & set(actor) for actor in projected["actors"])
    lines = _render("t-pre", {"panels": [projected]})["card"].splitlines()
    assert any(line.startswith("Panel composition: composed · chosen by ouroboros · seats=2") for line in lines), lines
    assert not any(line.startswith(("Panel: ", "Why these reviewers", "Wave total", "Awaiting")) for line in lines)
    gate = ledger_record_panel(rl.write_record(tmp_path, _pool_record("t-gate")))
    assert "cost" in gate and gate["actors"][0]["cost"]["kind"] == "usd"


@pytest.mark.parametrize("witnessed", [False, True], ids=["request-label-only", "execution-receipt"])
@pytest.mark.parametrize("legacy_missing_keys", [False, True])
def test_late_model_observation_updates_card_and_public_merge_receipt(tmp_path, legacy_missing_keys, witnessed):
    """A late answer's model is known only through its execution receipt; the label its request carried stays
    unknown. The saved panel snapshot is never rewritten: card and receipt read the current rows."""
    from ouroboros.merge_receipts import load_review_record, public_block
    from ouroboros.review_projection import ledger_record_panel

    task_id = "t-late-model"
    record = _pool_record(task_id, opus_pending=True)
    for row in record.rows:
        if legacy_missing_keys:
            row.pop("observed_model", None)
        else:
            row["observed_model"] = ""
    record.panel.update(rl.distinct_model_facts(row.get("observed_model") for row in record.rows))
    saved = rl.write_record(tmp_path, record)

    def show(source):
        panel = ledger_record_panel(source)
        card = _render(task_id, {"panels": [panel]})["card"]
        receipt = public_block({"receipt_id": "synthetic", "outcome": {"status": "merged"},
                                "requested": {"method": "merge", "expected_head_sha": "1" * 40},
                                "review": {"record": load_review_record(tmp_path, saved["record_id"])}})
        return card, receipt

    old_card, old_receipt = show(saved)
    receipt_facts = {"operation_state": "settled", "usage": {"physical_dispatch_observed": True, "provider": "anthropic",
                     "resolved_model": "anthropic/claude-opus-5", "reported_model": "anthropic/claude-opus-5"}} if witnessed else {}
    settled = rl.settle_from_collected(tmp_path, saved["record_id"], [{
        "slot_id": "opus", "model_id": "anthropic/claude-opus-5", "status": "responded", "parts": ["change"],
        "answers": {"change": _answer("change", "FAIL", [CRITICAL])}, **receipt_facts,
    }])
    assert settled and settled["revision"] > saved["revision"] and settled["state"] == "settled"
    assert settled["panel"]["observed_unknown_seats"] == saved["panel"]["observed_unknown_seats"] == 3
    assert settled["panel"]["distinct_models"] == saved["panel"]["distinct_models"] == 0
    (opus,) = [row for row in settled["rows"] if row["seat_id"] == "opus"]
    # A seat that stays unobserved (no receipt, or a receipt that named no model) keeps
    # its sentinel '' — or no field at all, on a legacy row that never carried one —
    # never the request's label standing in for what served: UNKNOWN is the ledger's
    # own "never observed" word, and a late answer names what served or nothing.
    assert opus.get("observed_model", "") == ("anthropic/claude-opus-5" if witnessed else "")
    assert opus["requested"]["model"] == "anthropic/claude-opus-5", "the request's label stays the request's"
    late_card, late_receipt = show(settled)

    for old in (old_card, old_receipt):
        assert "1 counted answer" in old and "model not observed on 3 seats" in old, old
    for late in (late_card, late_receipt):
        assert "2 counted answers" in late, late
        if witnessed:
            assert "model not observed for 1 answer" in late and "1 known" in late, late
            assert "model not observed on 2 seats" in late and "model not observed on 3 seats" not in late, late
        else:
            # the card says "model not observed for 2 answers", the receipt "models not observed for the 2 answers"
            assert re.search(r"models? not observed for (the )?2 answers", late) and "1 known" not in late, late
            assert "model not observed on 3 seats" in late, late
        assert "repeated runs" not in late and "0 distinct models" not in late, late
    assert "Not reached: critic (" in late_card


@pytest.mark.parametrize("served", [None, "claude-opus-5-20261101"], ids=["reply-names-none", "reply-names-another"])
def test_a_late_answer_is_observed_only_as_the_model_its_reply_names(tmp_path, served):
    """A late answer normalized by the native Messages adapter keeps the target it is priced under (spelled here like
    the request's own label) and names what answered only in its own ``model``: none leaves the seat unknown on the
    record, the card and the merge receipt, another model is observed as that model."""
    from ouroboros.llm import LLMClient
    from ouroboros.merge_receipts import load_review_record, public_block
    from ouroboros.review_projection import ledger_record_panel

    task_id, label = "t-late-reply-model", "anthropic/claude-opus-5"
    saved = rl.write_record(tmp_path, _pool_record(task_id, opus_pending=True))
    target = {"provider": "anthropic", "resolved_model": "claude-opus-5", "usage_model": label,
              "base_url": "https://api.anthropic.example/v1", "contract_headers": {"anthropic-version": "2023-06-01"},
              "api_key": "test-only", "default_headers": {}}
    _message, usage = LLMClient(api_key="unused")._normalize_anthropic_response(
        {"content": [{"type": "text", "text": "[]"}], "stop_reason": "end_turn", "usage": {}, "model": served}, target)
    assert (usage["resolved_model"], usage["provider"]) == (label, "anthropic")
    settled = rl.settle_from_collected(tmp_path, saved["record_id"], [{
        "slot_id": "opus", "model_id": label, "status": "responded", "parts": ["change"],
        "answers": {"change": _answer("change", "FAIL", [CRITICAL])},
        "operation_state": "settled", "usage": {**usage, "physical_dispatch_observed": True},
    }])
    assert settled and settled["state"] == "settled"
    (opus,) = [row for row in settled["rows"] if row["seat_id"] == "opus"]
    assert opus["observed_model"] == (served or "unknown") and opus["requested"]["model"] == label
    panel = ledger_record_panel(settled)
    assert panel["panel_answers"] == {"counted_answers": 2, "adviser_answers": 0,
                                      "known_answer_models": 1 if served else 0, "unknown_answer_models": 1 if served else 2}
    (actor,) = [actor for actor in panel["actors"] if actor["slot_id"] == "opus"]
    assert (actor["observed_model"], actor["requested_model"], actor["provider"]) == (served or "", label, "anthropic")

    card = _render(task_id, {"panels": [panel]})["card"]
    receipt = public_block({"receipt_id": "synthetic-reply-model", "outcome": {"status": "merged"},
                            "requested": {"method": "merge", "expected_head_sha": "1" * 40},
                            "review": {"record": load_review_record(tmp_path, saved["record_id"])}})
    if served:
        assert f"model={served} " in card and "1 known model among answers" in card, card
        assert "model not observed for 1 answer" in card and "model not observed for 1 answer" in receipt, receipt
        assert "1 known distinct model among answers" in receipt, receipt
    else:
        assert f"model=not reported · requested={label}" in card and f"model={label}" not in card, card
        assert "model not observed for 2 answers" in card and "1 known" not in card, card
        assert "models not observed for the 2 answers" in receipt and "1 known" not in receipt, receipt


@pytest.mark.parametrize("effective, expected", [
    pytest.param({"route": "agent_session:claude"}, "claudexor", id="legacy-harness-receipt"),
    pytest.param({"route": "agent_session:claude", "provider": "observed-provider"},
                 "observed-provider", id="explicit-provider"),
    pytest.param({"route": "agent_session:claude", "provider": None}, "unknown", id="explicit-gap"),
    pytest.param({"route": "agent_session"}, "unknown", id="no-harness-observed"),
    pytest.param({"route": "agent_session:claude", "source": "requested"}, "unknown", id="requested-only"),
])
def test_review_card_provider_follows_witnessed_session_not_model_name(effective, expected):
    from ouroboros.review_projection import ledger_record_panel

    record = _gate_record("t-session-provider", witnessed=("sol",))
    seat = record.rows[0]
    seat["requested"].update(route="agent_session", model="claude=requested-model")
    seat["observed_model"] = "engine-final-model"
    seat["effective"].update(model="engine-final-model", **effective)

    actor = ledger_record_panel(record.to_dict())["actors"][0]
    assert actor["observed_model"] == "engine-final-model"
    assert actor["provider"] == expected


def test_upgrade_reads_each_answer_source_and_refreshes_equal_revision_without_writing(tmp_path):
    from copy import deepcopy
    from ouroboros.gateway.completion_gist import short_gist
    from ouroboros.gateway.task_events import _event_from_log_entry
    from ouroboros.gateway.tasks import _task_get_response
    from ouroboros.plan_intention_ledger import write_intention_record
    from ouroboros.provider_models import provider_for_model
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_records import ReviewSlot
    from ouroboros.task_results import write_task_result
    from ouroboros.merge_receipts import load_review_record
    from ouroboros.review_projection import current_ledger_panels, ledger_record_panel

    task = "t-upgrade"
    record = _gate_record(task, critic_answers=True, witnessed=("sol", "opus", "critic"))
    sol, opus, critic = record.rows
    # The old writer copied the API request even when its last execution named the billing target.
    sol.pop("reported_model")
    sol["effective"]["model"] = "priced-target"
    opus.pop("reported_model")
    opus["effective"].update(route="agent_session:claude", model="engine-final-model")
    critic["reported_model"] = "provider-reply-model"
    stored = rl.write_record(tmp_path, record)
    record_path = rl.record_path(tmp_path, stored["record_id"])
    original = record_path.read_bytes()
    panel = ledger_record_panel(stored)
    assert panel["attribution_from_ledger"] is True
    assert [a["observed_model"] for a in panel["actors"]] == ["", "engine-final-model", "provider-reply-model"]
    assert "model" not in panel["actors"][0]["executions"][0]
    assert panel["panel_answers"] == dict(counted_answers=2, adviser_answers=1, known_answer_models=2, unknown_answer_models=1)
    receipt = load_review_record(tmp_path, stored["record_id"])["panel"]
    assert {k: receipt[k] for k in panel["panel_answers"]} == panel["panel_answers"]
    assert (receipt["distinct_models"], receipt["observed_unknown_seats"]) == (2, 1)

    legacy = deepcopy(panel)
    legacy.pop("models_from_receipts")
    legacy.pop("attribution_from_ledger")
    legacy["actors"][0].update(model=sol["requested"]["model"], observed_model=sol["requested"]["model"])
    legacy["actors"][0]["executions"][0]["model"] = "priced-target"
    legacy["panel_answers"].update(known_answer_models=3, unknown_answer_models=0)
    legacy["panel_facts"].update(distinct_models=3, observed_unknown_seats=0)
    projection = {"panels": [legacy]}
    before = deepcopy(projection)

    write_task_result(tmp_path, task, "completed", review_projection=projection)
    frozen = load_task_result(tmp_path, task)
    request = SimpleNamespace(path_params={"task_id": task}, app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)))
    response = _task_get_response(request)
    assert response.status_code == 200 and json.loads(response.body)["review_projection"]["panels"] == [panel]
    assert load_task_result(tmp_path, task) == frozen
    detail = {"task_id": task, "review_projection": projection}
    history = short_gist(detail)["review_projection"]
    events = _event_from_log_entry("chat", 1, detail, tmp_path)["data"]["review_projection"]
    assert history == events == current_ledger_panels(projection, tmp_path / "offline", task)
    assert "attribution_from_ledger" not in history["panels"][0]
    assert [a["observed_model"] for a in history["panels"][0]["actors"]] == ["", "engine-final-model", ""]
    assert history["panels"][0]["panel_facts"]["distinct_models"] == 1
    assert history["panels"][0]["panel_answers"] == dict(counted_answers=2, adviser_answers=1, known_answer_models=1, unknown_answer_models=2)
    assert current_ledger_panels(history, tmp_path, task)["panels"] == [panel]
    assert current_ledger_panels(projection, tmp_path, "another-task") == history
    assert projection == before and record_path.read_bytes() == original

    # This writer already knew which model answered, but still inferred the provider from its bare name.
    assert panel["actors"][1]["provider"] == "claudexor"
    flagged = deepcopy(panel)
    flagged.pop("attribution_from_ledger")
    actor = flagged["actors"][1]
    assert actor["executions"] == [{"kind": "harness", "harness_id": "claude", "model": "engine-final-model"}]
    actor["provider"] = provider_for_model(actor["observed_model"])
    assert (flagged["models_from_receipts"], flagged["revision"], actor["provider"]) == (True, stored["revision"], "openrouter")
    stale = {"panels": [flagged]}
    write_task_result(tmp_path, task, "completed", review_projection=stale)
    frozen = load_task_result(tmp_path, task)
    assert frozen["review_projection"] == stale
    response = _task_get_response(request)
    assert response.status_code == 200 and json.loads(response.body)["review_projection"]["panels"] == [panel]
    assert current_ledger_panels(stale, tmp_path / "offline", task) == stale
    assert current_ledger_panels(stale, tmp_path, "another-task") == stale
    ahead = {"panels": [{**flagged, "revision": stored["revision"] + 1}]}
    assert current_ledger_panels(ahead, tmp_path, task) == ahead
    assert load_task_result(tmp_path, task) == frozen and record_path.read_bytes() == original

    # Plan can know the answering model without storing a provider or an execution for the seat.
    slot = ReviewSlot("plan-codex", "codex=selected", route=ReviewRouteKind.AGENT_SESSION)
    participant = SimpleNamespace(slot=slot, seat_id=slot.slot_id, owner_marked=True, host_added=False)
    prepared = SimpleNamespace(participants=[participant], delivery={"slot_messages": {}, "slot_session_tasks": {}},
                               panel={"pool": [slot.slot_id]}, retry_key="upgrade-plan", active_root=tmp_path,
                               system_root=tmp_path, ask_id="upgrade-plan", body=True, message="")
    plan_id = rl.new_record_id()
    write_intention_record(SimpleNamespace(), prepared,
                           {slot.slot_id: {"status": "answered", "resolved_model": "observed-codex-model",
                                           "cost": 0.37, "cost_kind": "measured"}},
                           record_id=plan_id, state_root=tmp_path, task_id=task, revision=None)
    plan_record = rl.load_record(tmp_path, plan_id)
    plan_path = rl.record_path(tmp_path, plan_id)
    plan_bytes = plan_path.read_bytes()
    effective = plan_record["rows"][0]["effective"]
    assert effective["source"] == "requested" and "provider" not in effective
    plan = ledger_record_panel(plan_record)
    (plan_actor,) = plan["actors"]
    assert (plan_actor["observed_model"], plan_actor["provider"], plan_actor["executions"]) == (
        "observed-codex-model", "unknown", [])
    assert plan_actor["cost"] == {"kind": "usd", "usd": 0.37} and plan["cost"]["usd"] == 0.37
    stale_plan = deepcopy(plan)
    stale_plan.pop("attribution_from_ledger")
    stale_plan["actors"][0]["provider"] = provider_for_model(plan_actor["observed_model"])
    assert (stale_plan["models_from_receipts"], stale_plan["revision"], stale_plan["actors"][0]["provider"]) == (
        True, plan_record["revision"], "openrouter")
    write_task_result(tmp_path, task, "completed", review_projection={"panels": [flagged, stale_plan]})
    frozen = load_task_result(tmp_path, task)
    assert frozen["review_projection"]["panels"] == [flagged, stale_plan]
    response = _task_get_response(request)
    assert response.status_code == 200 and json.loads(response.body)["review_projection"]["panels"] == [panel, plan]
    assert load_task_result(tmp_path, task) == frozen
    assert plan_path.read_bytes() == plan_bytes and record_path.read_bytes() == original


def _plan_actor(slot_id, role, **fact):
    return {"slot_id": slot_id, "actor_role": role, "parse_status": "valid", "transport_status": "success",
            "quorum_contribution": True, "model": "", "observed_model": "", "executions": [], **fact}


def _saved_plan_card(actors=None, **panel):
    """A Plan ask as an older writer saved it on its task's card, its journal not on this root: a marked seat and an
    adviser, both with a readable reply, and the tally that counted both (2 of 1)."""
    return {"panel_id": "rl-plan", "record_id": "rl-plan", "surface": "intention", "authority": "review_ledger", "revision": 2,
            "record_state": "settled", "aggregate_signal": "NOT_PERFORMED", "reason": "intention_no_verdict_question",
            "quorum": {"required": 0, "contributed": 2, "configured": 1}, "panel_facts": {"seats": 1, "additional_seats": 1},
            "actors": actors if actors is not None else [_plan_actor("s1", "intention reviewer"),
                                                         _plan_actor("critic", "intention additional reviewer")], **panel}


def _saved_tally(card):
    from ouroboros.review_projection import saved_review_projection

    return saved_review_projection({"panels": [card]})["panels"][0]["quorum"]


def test_a_saved_plan_card_counts_only_its_marked_seats_from_its_actors(tmp_path):
    from copy import deepcopy
    from ouroboros.review_projection import current_ledger_panels, saved_review_projection

    one_of_one = {"required": 0, "contributed": 1, "configured": 1}
    projection = {"panels": [_saved_plan_card()]}
    before = deepcopy(projection)
    # Only the compact card survives: every saved path reads the older writer's 2 of 1 again from its actors.
    for shown in (saved_review_projection(projection), current_ledger_panels(projection, tmp_path / "offline", "t-plan")):
        (panel,) = shown["panels"]
        assert panel["quorum"] == one_of_one
        assert [(actor["slot_id"], actor["quorum_contribution"]) for actor in panel["actors"]] == [("s1", True), ("critic", True)]
        assert (panel["aggregate_signal"], panel["record_state"]) == ("NOT_PERFORMED", "settled")
    assert projection == before, "the saved card is read, never rewritten"
    line = _render("t-plan", saved_review_projection(projection))["card"].splitlines()[0]
    assert "quorum=1/1 (required 0)" in line and "quorum=2/1" not in line

    # The same tally whichever way the adviser is said (the role the writer emits, the explicit flag, or both agreeing),
    # with or without the receipts flag a current writer saves, with the panel facts' seat counts or without them.
    for card in (_saved_plan_card(models_from_receipts=True),
                 _saved_plan_card([_plan_actor("s1", "", additional=False), _plan_actor("critic", "", additional=True)]),
                 _saved_plan_card([_plan_actor("s1", "intention reviewer", additional=False),
                                   _plan_actor("critic", "intention additional reviewer", additional=True)]),
                 _saved_plan_card(panel_facts={}),
                 _saved_plan_card(quorum=one_of_one)):
        assert _saved_tally(card) == one_of_one
    # A marked seat's reply known unread is no contribution, whatever its saved `quorum_contribution` said: a known zero.
    for word in ("malformed", "none", "awaiting", "unavailable"):
        broken = _saved_plan_card([_plan_actor("s1", "intention reviewer", parse_status=word),
                                   _plan_actor("critic", "intention additional reviewer")])
        assert _saved_tally(broken) == {"required": 0, "contributed": 0, "configured": 1}, word
    # Another surface keeps the tally its own record wrote, adviser or not.
    assert _saved_tally(_saved_plan_card(surface="commit_gate", quorum={"required": 2, "contributed": 2, "configured": 2})) == {
        "required": 2, "contributed": 2, "configured": 2}


@pytest.mark.parametrize("card", [
    {"actors": []},
    {"actors": [_plan_actor("s1", ""), _plan_actor("critic", "")]},
    {"actors": [_plan_actor("s1", "unknown"), _plan_actor("critic", "additional notes on the plan")]},
    {"actors": [_plan_actor("s1", "intention reviewer"), _plan_actor("critic", "intention additional reviewer", additional=False)]},
    {"panel_facts": {"seats": 2, "additional_seats": 0}},
    {"panel_facts": {"seats": 1}},
    {"actors": [_plan_actor("s1", "intention reviewer"), _plan_actor("s2", "intention reviewer")]},
    {"actors": [_plan_actor("s1", "intention reviewer"), "lost", _plan_actor("critic", "intention additional reviewer")]},
    {"actors": [_plan_actor("s1", "intention reviewer"), "lost", _plan_actor("critic", "intention additional reviewer")],
     "models_from_receipts": True},
], ids=["no-actors", "nobody-says-who-was-marked", "other-role-words-say-nothing", "flag-and-role-disagree",
        "facts-count-the-adviser-as-a-seat", "facts-leave-the-adviser-out", "two-marked-seats-against-facts-of-one",
        "a-member-was-lost", "a-member-was-lost-flagged"])
def test_a_saved_plan_card_whose_actors_cannot_say_keeps_no_numeric_total(card):
    assert _saved_tally(_saved_plan_card(**card)) == {"required": 0, "contributed": "unknown", "configured": "unknown"}


@pytest.mark.parametrize("flagged", [False, True], ids=["old-card", "flagged-card"])
def test_a_lost_plan_member_stays_unknown_on_every_repeated_read_and_known_tallies_stay(tmp_path, flagged):
    """The task page reads a saved card three times (``public_task_result``, ``short_gist``, ``current_ledger_panels``);
    the first read of an old card used to drop the lost member, so the next counted 1 of 1 without it. The ledger record
    is not on this root and the saved task is never rewritten."""
    from copy import deepcopy
    from ouroboros.gateway.completion_gist import short_gist
    from ouroboros.gateway.tasks import _task_get_response
    from ouroboros.outcomes import public_task_result
    from ouroboros.review_projection import current_ledger_panels
    from ouroboros.task_results import write_task_result

    receipts = {"models_from_receipts": True} if flagged else {}
    marked, adviser = _plan_actor("s1", "intention reviewer"), _plan_actor("critic", "intention additional reviewer")
    unknown = {"required": 0, "contributed": "unknown", "configured": "unknown"}
    cases = (([marked, "lost", adviser], unknown), ([marked, ["raw", {"bytes": 1}], adviser], unknown),
             ([marked, adviser], {"required": 0, "contributed": 1, "configured": 1}),
             ([{**marked, "parse_status": "none", "transport_status": "error"}, adviser], {"required": 0, "contributed": 0, "configured": 1}))
    for n, (actors, tally) in enumerate(cases):
        task = f"t-plan-{n}"
        data = {"task_id": task, "status": "completed", "review_projection": {"panels": [_saved_plan_card(actors, **receipts)]}}
        before = deepcopy(data)
        # The lost member's absence is kept as a null in its place; its saved bytes never reach the public payload.
        held = [actor["slot_id"] if isinstance(actor, dict) else None for actor in actors]
        first = public_task_result(data)
        second = short_gist(first)
        third = current_ledger_panels(second["review_projection"], tmp_path / "offline", task)
        fourth = current_ledger_panels(third, tmp_path / "offline", task)
        for shown in (first["review_projection"], second["review_projection"], third, fourth):
            (panel,) = shown["panels"]
            assert panel["quorum"] == tally, (actors, shown)
            assert [actor and actor["slot_id"] for actor in panel["actors"]] == held
        assert data == before, "the saved card is read, never rewritten"
        write_task_result(tmp_path, task, "completed", review_projection=before["review_projection"])
        frozen = load_task_result(tmp_path, task)
        request = SimpleNamespace(path_params={"task_id": task}, app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)))
        response = _task_get_response(request)
        (public,) = json.loads(response.body)["review_projection"]["panels"]
        assert response.status_code == 200 and public["quorum"] == tally
        assert [actor and actor["slot_id"] for actor in public["actors"]] == held
        assert load_task_result(tmp_path, task) == frozen
    # A neighbouring surface's old card keeps its own tally and only its actors, as before: no null, no saved bytes.
    gate = _saved_plan_card([marked, "lost", ["raw"], adviser], surface="commit_gate", quorum={"required": 1, "contributed": 1, "configured": 1})
    for shown in (public_task_result({"review_projection": {"panels": [gate]}})["review_projection"],
                  short_gist(public_task_result({"review_projection": {"panels": [gate]}}))["review_projection"]):
        (panel,) = shown["panels"]
        assert [actor["slot_id"] for actor in panel["actors"]] == ["s1", "critic"] and panel["quorum"] == gate["quorum"]
    line = _render("t-plan", short_gist(public_task_result(
        {"review_projection": {"panels": [_saved_plan_card(cases[0][0], **receipts)]}}))["review_projection"])["card"].splitlines()[0]
    assert "quorum=unknown/unknown (required 0)" in line and "quorum=1/1" not in line


def test_a_marked_seat_with_no_recorded_reply_word_is_unknown_never_zero():
    from ouroboros.review_projection import saved_review_projection

    def card(**fact):
        return _saved_plan_card([_plan_actor("s1", "intention reviewer", **fact), _plan_actor("critic", "intention additional reviewer")])

    absent = card()
    del absent["actors"][0]["parse_status"]
    # The headcount is said by the roles and the facts, so it stays; only the contribution is not known.
    for gap in (card(parse_status=None), card(parse_status=""), card(parse_status="unknown"), card(parse_status="garbled"),
                card(parse_status=3), absent):
        assert _saved_tally(gap) == {"required": 0, "contributed": "unknown", "configured": 1}
    # An adviser's own missing reply word says nothing about the count.
    adviser = _saved_plan_card([_plan_actor("s1", "intention reviewer"), _plan_actor("critic", "intention additional reviewer",
                                                                                     parse_status=None)])
    assert _saved_tally(adviser) == {"required": 0, "contributed": 1, "configured": 1}
    # The card says so in words: no number for what is not known, and no zero for it.
    nobody = _saved_plan_card([_plan_actor("s1", ""), _plan_actor("critic", "")], panel_id="rl-a", record_id="rl-a")
    unread = {**absent, "panel_id": "rl-b", "record_id": "rl-b"}
    shown = saved_review_projection({"panels": [nobody, unread]})
    headers = {line.split(":")[0]: line for line in _render("t-plan", shown)["card"].splitlines() if line.startswith("Review panel")}
    assert "quorum=unknown/unknown (required 0)" in headers["Review panel rl-a"]
    assert "quorum=unknown/1 (required 0)" in headers["Review panel rl-b"]


def test_legacy_nested_acceptance_keeps_only_witnessed_models():
    from ouroboros.gateway.completion_gist import short_gist
    from ouroboros.review_projection import merge_panel_words

    panel = {"surface": "task_acceptance", "authority": "host_root", "panel_facts": {"seats": 2}, "actors": [
        {"model": "pricing-only", "executions": [{"kind": "api", "model": "pricing-only"}]},
        {"model": "engine-witness", "executions": [{"kind": "harness", "model": "engine-witness"}]},
    ]}
    historical = {"review_projection": {"panels": [panel]}}
    row = {**historical, "current_outcome": historical, "task_outcome": historical}
    projected = short_gist(row)
    for container in (projected, projected["current_outcome"], projected["task_outcome"]):
        [card] = container["review_projection"]["panels"]
        assert [actor["observed_model"] for actor in card["actors"]] == ["", "engine-witness"]
        assert (card["panel_facts"]["distinct_models"], card["panel_facts"]["observed_unknown_seats"]) == (1, 1)
    assert panel["actors"][0]["model"] == "pricing-only"
    assert "model diversity not established" in merge_panel_words({"seats": 2, "distinct_models": 2})


def test_ollama_reply_tags_distinguish_model_sizes_but_free_alias_does_not():
    from ouroboros.review_execution_projection import distinct_model_facts

    assert distinct_model_facts(["llama3.2:1b", "ollama/llama3.2:3b", "llama3.2:3b:free"]) == {
        "distinct_models": 2, "observed_unknown_seats": 0, "single_model_panel": False,
    }
