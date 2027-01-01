"""#6073: a rejection beside a later technical cause names the rejection first.

Since #6071 the ``error`` ending (the card's word Failed) means only a result that was checked and not
accepted. When the record also names a technical cause beside that rejection — a provider failure that ended
the task after the reviewers rejected the draft, or a round limit that delivered a corrected answer nobody
reviewed — the line says the rejection FIRST and the technical cause after it: the review's own cause when
its decision names one, the table's rejection phrase otherwise. A degraded review (not a rejection) beside
a technical cause keeps the cause alone. Twins: ``taskReasonView`` in web/modules/log_events.js;
web/tests/fixtures/outcome_phase_parity.json pins both sides.
"""

from ouroboros.project_dialogue import TASK_CAUSE_PHRASES, _completion_verdict

REJECTION = TASK_CAUSE_PHRASES["review_rejected"]
OUTAGE = TASK_CAUSE_PHRASES["provider_unavailable"]
ROUND_LIMIT = TASK_CAUSE_PHRASES["round_limit"]

# A draft went to review and the reviewers rejected it; the work went on revising, then its provider went away.
REJECTED_THEN_OUTAGE = {
    "status": "failed",
    "reason_code": "provider_unavailable",
    "outcome_axes": {
        "execution": {"status": "infra_failed", "reason_code": "provider_unavailable"},
        "objective": {"status": "fail", "source": "task_acceptance_review"},
        "review": {"status": "fail"},
    },
}


def test_a_rejected_result_beside_a_later_outage_names_the_rejection_first():
    """The outage no longer stands alone beside the word Failed: the rejection is named first, the outage after."""
    expected = REJECTION[:-1] + f" · {OUTAGE}."
    assert _completion_verdict(REJECTED_THEN_OUTAGE, {}) == expected
    # The live event frame reads the same record to the same line.
    assert _completion_verdict({}, REJECTED_THEN_OUTAGE) == expected
    # The mind's own reading (details suppressed) names it alike.
    assert _completion_verdict(REJECTED_THEN_OUTAGE, {}, include_review_details=False) == expected


def test_the_reviews_own_cause_speaks_first_when_its_decision_names_one():
    """A rejected draft whose decision carries its own cause: that cause speaks first, the technical cause after."""
    record = {
        "status": "failed",
        "reason_code": "round_limit",
        "outcome_axes": {
            "execution": {"status": "failed", "reason_code": "round_limit"},
            "objective": {"status": "fail", "source": "task_acceptance_review"},
            "review": {"status": "fail", "acceptance_decision": {
                "status": "finalized_unaccepted", "reason": "reviewer_fail_no_capsule"}},
        },
    }
    cause = TASK_CAUSE_PHRASES["reviewer_fail_no_capsule"]
    verdict = _completion_verdict(record, {})
    assert verdict.startswith(cause[:-1] + " · ")
    assert verdict.endswith(f"{ROUND_LIMIT}.")
    # The rejection phrase is not doubled beside the decision's own cause.
    assert REJECTION not in verdict


def test_a_corrected_answer_at_the_round_limit_nobody_reviewed_names_the_rejection():
    """The rejected run stays current on purpose: a corrected answer delivered at the round limit that nobody
    reviewed still reads Failed, and its line names the rejection beside the limit."""
    record = {
        "status": "failed",
        "reason_code": "round_limit",
        "outcome_axes": {
            "execution": {"status": "failed", "reason_code": "round_limit"},
            "objective": {"status": "fail", "source": "task_acceptance_review"},
            "review": {"status": "fail"},
        },
    }
    assert _completion_verdict(record, {}) == REJECTION[:-1] + f" · {ROUND_LIMIT}."


def test_a_rejected_result_with_no_technical_cause_still_says_only_the_review():
    """The surviving positive path: with no technical cause beside it, the review's own cause is the whole
    line — the rejection phrase never doubles it."""
    record = {
        "status": "failed",
        "reason_code": "final_message",
        "outcome_axes": {
            "execution": {"status": "ok", "reason_code": "final_message"},
            "objective": {"status": "fail", "source": "task_acceptance_review"},
            "review": {"status": "fail", "acceptance_decision": {
                "status": "finalized_unaccepted", "reason": "reviewer_fail_no_capsule"}},
        },
    }
    verdict = _completion_verdict(record, {})
    assert verdict == TASK_CAUSE_PHRASES["reviewer_fail_no_capsule"]
    assert REJECTION not in verdict


def test_a_degraded_review_beside_a_technical_cause_says_no_rejection():
    """Only the review axis's own verdict says rejection: a degraded review whose decision kept the record
    Failed beside a technical cause keeps that cause alone, never a rejection the reviewers never made."""
    record = {
        "status": "failed",
        "reason_code": "empty_final_text",
        "outcome_axes": {
            "execution": {"status": "failed", "reason_code": "empty_final_text"},
            "objective": {"status": "fail", "source": "task_acceptance_review"},
            "review": {"status": "degraded", "acceptance_decision": {
                "status": "finalized_unaccepted", "reason": "identical_acceptance_refused",
                "source": "task_acceptance_review", "enforcement": "advisory"}},
        },
    }
    assert _completion_verdict(record, {}) == TASK_CAUSE_PHRASES["empty_final_text"] + "."
