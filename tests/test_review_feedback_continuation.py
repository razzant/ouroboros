"""A stored author completion reads as the author's decision, never as a rewritten review.

The task-acceptance decisions recorded before the result review replaced that machine
still render: an advisory author finish over a failed critic is the author's own pass
on the objective axis while the review axis keeps its FAIL; blocking enforcement or an
author stop never turns green.
"""


def test_current_author_completion_does_not_rewrite_critic_or_independent_failure(monkeypatch):
    from ouroboros.outcome_ending import outcome_ending
    from ouroboros.outcomes import _objective_axis
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.review_records import build_author_disposition
    author = build_author_disposition(disposition="partial", rationale="Corrected and verified.", subject_hash="current", reviewer_signal="FAIL", enforcement="advisory")
    review = {"status": "fail", "acceptance_decision": {"reason": "author_finish", "author_disposition": author}}
    objective = _objective_axis(review)
    assert objective["status"] == "pass" and review["status"] == "fail"
    row = {"status": "completed", "outcome_axes": {"objective": objective, "review": review, "execution": {"status": "ok"}}}
    # The critic's FAIL stays visible: an author's acceptance over it is Done with warnings (owner, 8 Nov 2026).
    assert outcome_phase(row, {}) == "warn"
    row["outcome_axes"]["execution"]["status"] = "failed"
    # An independent technical failure is not rewritten either: the work was cut off, whatever its author accepted.
    assert (outcome_ending(row, {}), outcome_phase(row, {})) == ("cut", "cancelled")
    author["enforcement"] = "blocking"
    assert _objective_axis(review)["status"] != "pass"
    review["acceptance_decision"].update(status="finalized_unaccepted", reason="author_stop")
    assert _objective_axis(review)["outcome_tier"] == "blocked_with_evidence"
