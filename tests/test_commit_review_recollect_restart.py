"""#6775: recollecting an interrupted commit review after a restart exposes the finished reviewer's answer.

The author's wait ends with a message while its reviewers still run; the author saves the returned
``review_reference`` and the host restarts: the process-local settlement listener (``notify_when_settled``)
is process-local memory and does not survive, so nothing in the new host settles the left wave. The
reviewer's run then finishes after the restart with a valid change + coupling answer, durably recorded.
Collecting the same reference again reconciles the recorded run and returns its outcome: a finished
reviewer is never left pending, no reviewer is asked again, and the collection commits nothing.
"""
from __future__ import annotations

from ouroboros import review_pause
from ouroboros.owner_mailbox import write_owner_message
from tests.test_receptive_commit_review import (  # noqa: F401
    TASK, _commit, _git, _join, _parent, _produce, _read_mail, _reference, _restarted, until,
)
from tests.test_receptive_commit_review import author as author  # noqa: F401 - pytest fixture


def _forget_this_process(a):
    """The restarted host: no in-memory registry replays the earlier wave (only the disk speaks)."""
    from ouroboros import delegate_custody, review_custody

    for name in ("_review_settled_attempts", "_review_pending_invocations"):
        setattr(a.ctx, name, {})
    with review_custody._ACTIVE_LOCK:
        review_custody._ACTIVE.clear()
        review_custody._NO_RESEND.clear()
    delegate_custody._CUSTODY.clear()


def _named_row(a, reference):
    from ouroboros.review_state import load_state

    return next(row for row in load_state(a.data).attempts
                if row.task_id == TASK and row.review_record_id == reference["review_record_id"])


def _answers_durable(a, reference):
    """Both seats' producer answers are durably on disk: the receipts a later collection reads."""
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.review_seat_outcome import read_review_producer_receipt

    try:
        record = load_record(ledger_root(a.ctx), reference["review_record_id"]) or {}
    except (OSError, ValueError):
        return False
    ops = [str(row.get("operation_id") or "") for row in record.get("rows") or [] if row.get("operation_id")]
    return bool(ops) and all(read_review_producer_receipt(a.data, TASK, op) is not None for op in ops)


def test_recollect_after_restart_exposes_the_finished_reviewer(author, monkeypatch):
    a = author
    # The restarted host keeps no process-local settlement: a left wave's record is settled in no process.
    monkeypatch.setattr(review_pause, "notify_when_settled", lambda *args, **kwargs: False)
    head = _git(a.repo, "rev-parse", "HEAD")
    outcome = {}
    thread = _commit(a, outcome)
    assert a.reviewer.sent["m1"].wait(60) and a.reviewer.preparing_m2.wait(60)
    write_owner_message(a.data, "How is the commit going?", TASK)  # ends only the author's wait
    _join(thread)
    assert "REVIEW_PENDING" in outcome["result"], outcome["result"]
    reference = _reference(outcome["result"])
    _restarted(a)  # the host restarted: a fresh context holding nothing of the earlier worker's memory
    _forget_this_process(a)
    a.reviewer.release()  # the reviewer's run finishes after the restart, with a valid answer
    until(lambda: len(a.reviewer.read) == 2)
    until(lambda: _answers_durable(a, reference))  # its answers are durably recorded
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], a.reviewer.rounds
    collected = {}
    _join(_commit(a, collected, review_reference=reference))
    text = collected["result"]
    assert text.startswith("Review outcome returned before commit. "), text
    # The finished wave's stale "still in flight" narrative is gone from the returned outcome (#6775): the row's
    # block facts were cleared when the wave settled, and the collection's merge cannot restore them.
    assert "REVIEW_PENDING" not in text, text
    row = _named_row(a, reference)
    assert (row.status, row.phase, row.late_result_pending) == ("reviewed", "review_only", False), row
    assert row.block_reason == "author_decision_required" and row.block_details == "", (
        row.block_reason, row.block_details)
    # The reference names a record that carries the finished reviewers' verdict, exposed in the outcome.
    from ouroboros.review_ledger import ledger_root, load_record
    record = load_record(ledger_root(a.ctx), reference["review_record_id"]) or {}
    assert (record.get("verdict") or {}).get("aggregate") == "PASS", record.get("verdict")
    assert "seat_verdicts" in text, text
    assert sorted(a.reviewer.rounds) == ["m1", "m2"], "no reviewer was asked again"
    assert _git(a.repo, "rev-parse", "HEAD") == head, "the collection committed nothing"
