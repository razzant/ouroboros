"""C4 (BUG 3 Layer A): feed past attempt outcomes + the saved campaign into the chooser prompt.

Past attempts are evidence the chooser weighs, not a permanent ban; no sentence pushes it to
promote because a schedule fired, and it is not told to prefer the backlog."""
import json

import pytest

from ouroboros.evolution_checkpoints import CHECKPOINTS_REL, build_solve_capability_digest
from ouroboros.evolution_fingerprint import _PLAN_REVIEW_SUFFIX, canonical_objective_fingerprint
from ouroboros.outcomes import normalize_outcome_axes
from ouroboros.post_task_evolution import _DECISION_PROMPT, _closed_objectives_digest

GOAL_MET = {"execution": {"status": "ok"},
            "objective": {"status": "pass", "source": "result_review", "outcome_tier": "solved"},
            "review": {"status": "pass", "source": "result_review", "outcome_tier": "solved"}}


def test_decision_prompt_has_its_record_sections_and_formats():
    rendered = _DECISION_PROMPT.format(
        task_facts="f", backlog="b", capability="c",
        closed="- [NO_OP] X", campaign="Y", official="Z", means="M.",
    )
    assert "[PAST ATTEMPTS" in rendered and "not a permanent verdict" in rendered
    assert "needs a reason its earlier outcome does not cover" in rendered
    assert "The cadence already decided" not in rendered and "Prefer items already in the backlog" not in rendered
    assert "CLOSED / DROPPED" not in rendered
    assert "[CAMPAIGN ON RECORD" in rendered and "\nY\n" in rendered
    assert "[OFFICIAL VERSION" in rendered and "\nZ\n" in rendered
    assert "- [NO_OP] X" in rendered and " M. " in rendered
    # the JSON example's escaped braces must survive .format()
    assert '"promote": true|false' in rendered


def _write_ledger(tmp_path, rows):
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    (state / "evolution_checkpoints.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_closed_digest_from_structured_ledger(tmp_path):
    _write_ledger(tmp_path, [
        {"task_id": "t1", "campaign_objective": "Add API key guard",
         "transaction": {"cycle_outcome": "waiting_for_restart"}},
        {"task_id": "t1", "kind": "cycle_outcome", "cycle_outcome": "no_op",
         "campaign_objective": "Add API key guard"},
        # blocked_with_evidence: execution ok, but the OBJECTIVE axis is blocked (the bug's signal
        # the capability digest is blind to)
        {"task_id": "t2", "campaign_objective": "Modify the evolution machinery",
         "outcome_axes": {"execution": {"status": "ok"},
                          "objective": {"outcome_tier": "blocked_with_evidence"}}},
        {"task_id": "t3", "kind": "cycle_outcome", "cycle_outcome": "absorbed",
         "campaign_objective": "Add CLI ref tool"},
    ])
    digest = _closed_objectives_digest(tmp_path)
    assert "Add API key guard" in digest                 # no_op -> dropped
    assert "Modify the evolution machinery" in digest     # blocked_with_evidence (structural source)
    assert "Add CLI ref tool" in digest                   # absorbed = already shipped
    assert "[BLOCKED]" in digest
    assert "[NO_OP]" in digest or "[ABANDONED]" in digest


def test_closed_digest_dedups_by_fingerprint(tmp_path):
    _write_ledger(tmp_path, [
        {"task_id": "a", "kind": "cycle_outcome", "cycle_outcome": "no_op",
         "campaign_objective": "Add API key guard"},
        {"task_id": "b", "kind": "cycle_outcome", "cycle_outcome": "no_op",
         "campaign_objective": "Add  API  key  guard"},  # whitespace-only variant
    ])
    assert _closed_objectives_digest(tmp_path).count("Add ") == 1  # one deduped line


def test_the_plan_review_hint_makes_no_second_objective(tmp_path):
    ended = [{"task_id": str(n), "campaign_objective": text, "transaction": {"cycle_outcome": "no_op"}}
             for n, text in enumerate(("Restyle the page", "Restyle the page" + _PLAN_REVIEW_SUFFIX))]
    _write_ledger(tmp_path, ended)
    assert _closed_objectives_digest(tmp_path).count("[NO_OP]") == 1
    # The newest attempt was stopped by the review limit alone: the objective stays open under either wording.
    _write_ledger(tmp_path, [*ended, {**ended[1], "task_id": "2", "outcome_axes": {"objective": {
        "outcome_tier": "blocked_with_evidence", "reason": "review_cycles_exhausted"}}}])
    assert _closed_objectives_digest(tmp_path) == ""


@pytest.mark.parametrize("kept", [True, False], ids=["its own text is kept", "its own text is lost"])
@pytest.mark.parametrize("tag_first", [False, True])
def test_an_old_row_naming_a_later_objective_is_not_an_attempt_at_it(tmp_path, kept, tag_first):
    """The campaign took objective B while A's cycle ran, and an older body wrote B's text on A's rows. The cycle's
    fingerprint tells: A has its own outcome, or an unknown objective, and B's latest attempt stays B's own."""
    a, b = "Fix the merge hint", "Restyle the page"
    rows = [
        {"task_id": "a", "campaign_objective": a if kept else b, "outcome_axes": GOAL_MET, "transaction": {
            "objective_fp": canonical_objective_fingerprint(a), "commit_sha": "8" * 40,
            "cycle_outcome": "waiting_for_restart"}},
        # A start's tag holds the normalizer's defaults where its transaction had no axes: they erase no judged goal.
        {"task_id": "a", "kind": "cycle_outcome", "cycle_outcome": "absorbed", "campaign_objective": b,
         "outcome_axes": normalize_outcome_axes({})},
    ]
    _write_ledger(tmp_path, [{"task_id": "b", "campaign_objective": b, "transaction": {"cycle_outcome": "no_op"}},
                             *(reversed(rows) if tag_first else rows)])
    closed, digest = _closed_objectives_digest(tmp_path), build_solve_capability_digest(tmp_path)
    assert f"[NO_OP] {b}\n" in closed and f"[ABSORBED] {b}" not in closed
    assert (f"[ABSORBED] {a}\n" in closed) is kept
    entry = digest.split(f"- ABSORBED: {a if kept else '(objective unknown)'}\n", 1)[1]
    assert "goal: pass by result_review (solved)" in entry


def test_a_digest_past_its_room_drops_whole_cycles_and_counts_what_it_lists(tmp_path):
    _write_ledger(tmp_path, [{"task_id": f"t{n}", "campaign_objective": f"Objective {n} " + "z" * 300, "rounds": 4,
                              "cost_usd": 0.5, "outcome_axes": GOAL_MET, "transaction": {"cycle_outcome": "no_op"}}
                             for n in range(30)])
    whole, cut = build_solve_capability_digest(tmp_path), build_solve_capability_digest(tmp_path, max_chars=2000)
    listed = cut.split("\n- ")[1:]
    assert len(cut) <= 2000 and "no_op=30" in cut and CHECKPOINTS_REL.as_posix() in cut
    assert 0 < len(listed) < 12 and f"newest {len(listed)} of them" in cut
    assert listed == whole.split("\n- ")[1:][:len(listed)]
    assert all(f"task t{29 - n};" in entry for n, entry in enumerate(listed))


def test_closed_digest_empty_when_no_ledger(tmp_path):
    assert _closed_objectives_digest(tmp_path) == ""


def test_review_cap_stop_is_not_permanent_closure_even_when_cycle_is_no_op(tmp_path):
    _write_ledger(tmp_path, [
        {"task_id": "old", "campaign_objective": "Retained correction",
         "transaction": {"cycle_outcome": "no_op"}},
        {"task_id": "current", "campaign_objective": "Retained correction",
         "transaction": {"cycle_outcome": "no_op", "cleanup_stash": "retained-current"},
         "outcome_axes": {"objective": {"outcome_tier": "blocked_with_evidence",
                                        "reason": "review_cycles_exhausted"}}},
        {"task_id": "unavailable", "campaign_objective": "Reviewer unavailable",
         "transaction": {"cycle_outcome": "no_op"},
         "outcome_axes": {"review": {"status": "degraded", "acceptance_decision": {
             "status": "finalized_unaccepted", "reason": "review_degraded"}}}},
        {"task_id": "plan", "campaign_objective": "Retained plan",
         "outcome_axes": {"objective": {"outcome_tier": "blocked_with_evidence",
                                        "reason": "plan_review_quorum_unreachable"}}},
    ])
    assert _closed_objectives_digest(tmp_path) == ""


def test_actual_absorption_or_abandonment_still_closes_a_review_blocked_cycle(tmp_path):
    _write_ledger(tmp_path, [
        {"task_id": "shipped", "campaign_objective": "Shipped objective",
         "outcome_axes": {"objective": {"reason": "review_cycles_exhausted"}}},
        {"task_id": "shipped", "kind": "cycle_outcome", "cycle_outcome": "absorbed"},
        {"task_id": "abandoned", "campaign_objective": "Abandoned objective",
         "outcome_axes": {"objective": {"reason": "review_cycles_exhausted"}}},
        {"task_id": "abandoned", "kind": "cycle_outcome", "cycle_outcome": "abandoned"},
    ])
    digest = _closed_objectives_digest(tmp_path)
    assert "Shipped objective" in digest
    assert "Abandoned objective" in digest


def test_a_running_result_review_holds_closure_only_when_it_seats_a_counted_reviewer(tmp_path):
    """A task whose own result review still runs is waiting, not closed (``_pending_result_review_tasks``). An
    advisers-only one (Cyber Pro, #3194: heard, never counted) holds nothing, so its no-op stays a past attempt."""
    from ouroboros import review_ledger as ledger
    from tests.test_review_ledger import _facts, _plan, _raw

    for task_id, additional in (("counted", False), ("adviser", True)):
        running = [_raw("seat", "model-seat", "pending", parts=("result",), operation_state="in_flight",
                        late_result_pending=True)]
        plan = [_plan("seat", "model-seat", parts=("result",), additional=additional)]
        record = ledger.build_wave_record(_facts(running, rows=plan, task_id=task_id, pending=True), surface="result")
        assert record.state == ledger.STATE_PENDING, "both records are still running"
        ledger.write_record(tmp_path, record)
    _write_ledger(tmp_path, [
        {"task_id": "counted", "kind": "cycle_outcome", "cycle_outcome": "no_op", "campaign_objective": "Counted review runs"},
        {"task_id": "adviser", "kind": "cycle_outcome", "cycle_outcome": "no_op", "campaign_objective": "Adviser alone runs"},
    ])
    digest = _closed_objectives_digest(tmp_path)
    assert "Counted review runs" not in digest and "[NO_OP] Adviser alone runs" in digest, digest
