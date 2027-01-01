"""#6870: a busy review-state lock refuses a roster reservation as CONTENTION — nothing
reserved or paid, no seat started — and an unchanged retry resumes preparation without a
duplicate review. A failed state write stays its own, repairable refusal; the two are
distinguishable from the refusal alone, with the lock's structured acquisition facts."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

import ouroboros.review_state as review_state
from ouroboros.review_state import ReviewStateLockError, load_state, make_repo_key
from ouroboros.tools import parallel_review
from ouroboros.tools.git import _install_paid_dispatch_stamp

LOCK_BUDGET_SEC = 0.3


def _short_budget(monkeypatch):
    """The real locked RMW with a shorter acquisition budget; the lock itself stays real."""
    real = review_state.update_state

    def bounded(root, mutator, **kwargs):
        kwargs.setdefault("lock_timeout_sec", LOCK_BUDGET_SEC)
        return real(root, mutator, **kwargs)

    monkeypatch.setattr(review_state, "update_state", bounded)


def _fixture(tmp_path, monkeypatch):
    """A temporary drive, a one-seat wave's context with the commit gate's stamp installed and
    a fake panel: everything below the wave is real (the locked RMW, the durable row, the
    roster); no reviewer is ever started and no provider is ever called."""
    repo = tmp_path / "repo"
    repo.mkdir()
    drive = tmp_path / "drive"
    ctx = SimpleNamespace(
        repo_dir=repo, drive_root=drive, task_id="task-busy-lock",
        task_metadata={},
        _current_review_tool_name="commit_reviewed",
        _current_review_retry_key="commit_review:busy-lock",
        _current_review_contract_fingerprint="contract-1",
        _current_review_rebuttal_sha256="",
        _review_reconcile_only=False,
        _review_advisory=[],
        _triad_withheld_seat_records=[],
    )
    _install_paid_dispatch_stamp(ctx, "reserve roster", time.time(), {"fingerprint": "binding-1"})

    prepared = {"row_plan": {
        "models": ["test/model"], "routes": ["api_chat"], "efforts": ["high"],
        "slot_ids": ["slot-1"], "parts": [("change",)],
    }}
    dispatched = []

    def fake_prepare(_ctx, *_args, **_kwargs):
        _ctx._review_iteration_count = int(getattr(_ctx, "_review_iteration_count", 0)) + 1
        _ctx._last_review_block_reason = ""  # reset per attempt, as the real assembly does
        return prepared, None, False

    monkeypatch.setattr("ouroboros.tools.review._prepare_unified_review", fake_prepare)
    monkeypatch.setattr("ouroboros.tools.review_admission.admit_commit_gate_wave", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.tools.review_admission.commit_gate_paid_seats", lambda *_a, **_k: [])
    monkeypatch.setattr("ouroboros.tools.review._dispatch_unified_review",
                        lambda run_ctx, _message, wave: dispatched.append(wave))
    monkeypatch.setattr("ouroboros.review_history_view.queue_review_history_context",
                        lambda *_a, **_k: None)
    return repo, drive, ctx, dispatched


def _held_lock(drive):
    """Another review's state write, still holding the installation-wide lock."""
    held, release = threading.Event(), threading.Event()

    def hold():
        fd = review_state.acquire_review_state_lock(drive, timeout_sec=15.0)
        assert fd is not None
        held.set()
        try:
            release.wait(60)
        finally:
            review_state.release_review_state_lock(drive, fd)

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    assert held.wait(15), "the holding review never took the state lock"
    return release, thread


def _rows(drive, repo, ctx):
    return load_state(drive).filter_attempts(
        repo_key=make_repo_key(repo), tool_name="commit_reviewed", task_id=ctx.task_id)


def test_busy_state_lock_refuses_the_reservation_as_contention_and_an_unchanged_retry_resumes(
    tmp_path, monkeypatch,
):
    repo, drive, ctx, dispatched = _fixture(tmp_path, monkeypatch)
    _short_budget(monkeypatch)
    release, holder = _held_lock(drive)
    try:
        review_err, _coupling, block_reason, _advisory = parallel_review.run_parallel_review(
            ctx, "review the staged change")
    finally:
        release.set()
        holder.join(15)

    # No seat starts without a durable reservation: the wave never reached dispatch.
    assert dispatched == []
    assert block_reason == "infra_failure"
    assert ctx._last_review_block_reason == "infra_failure"
    # The refusal names the fact: contention, not a failed state write — carrying the
    # lock's structured acquisition outcome instead of only the exception string.
    assert "REVIEW_BLOCKED" in review_err and "No reviewer was started" in review_err
    assert "contention" in review_err.lower()
    failure = ctx._last_review_reservation_failure
    assert failure["kind"] == "review_state_lock_contention"
    assert failure["lock_outcome"]["reason"] == "contention"
    assert failure["lock_outcome"]["timeout_sec"] == LOCK_BUDGET_SEC
    # Nothing durable: the failed reservation left no row, no roster, no paid send.
    assert ctx._review_reserved_roster is None
    assert ctx._review_reserved_operations == {}
    assert load_state(drive).attempts == []

    # The unchanged subject retries after the hold cleared: preparation resumes with exactly
    # one durable reservation and one wave — no second review, no duplicate send.
    review_err2, _coupling2, _block2, _advisory2 = parallel_review.run_parallel_review(
        ctx, "review the staged change")
    assert review_err2 is None, review_err2
    assert len(dispatched) == 1
    rows = _rows(drive, repo, ctx)
    assert len(rows) == 1
    assert rows[0].paid is False  # the reservation stays unpaid until a physical send stamps it
    assert rows[0].late_result_pending is True
    assert rows[0].triad_raw_results[0]["operation_id"] == (
        ctx._review_reserved_operations["multi_model_review"]["slot-1"])
    assert ctx._last_review_reservation_failure is None  # the resumed attempt clears the marker


def test_a_failed_state_write_stays_its_own_refusal_and_the_unchanged_retry_survives(
    tmp_path, monkeypatch,
):
    repo, drive, ctx, dispatched = _fixture(tmp_path, monkeypatch)

    def refuse_save(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as broken:
        broken.setattr(review_state, "_save_state_unlocked", refuse_save)
        review_err, _coupling, block_reason, _advisory = parallel_review.run_parallel_review(
            ctx, "review the staged change")

    assert dispatched == []
    assert block_reason == "infra_failure"
    assert "durable review custody could not be reserved before dispatch" in review_err
    assert "No space left on device" in review_err
    assert "No reviewer was started" in review_err
    failure = ctx._last_review_reservation_failure
    assert failure["kind"] == "review_state_write_failed"
    assert failure["lock_outcome"] is None  # the lock was never the failing fact
    assert load_state(drive).attempts == []  # the failed save left nothing durable

    review_err2, _coupling2, _block2, _advisory2 = parallel_review.run_parallel_review(
        ctx, "review the staged change")
    assert review_err2 is None, review_err2
    assert len(dispatched) == 1
    assert len(_rows(drive, repo, ctx)) == 1


@pytest.mark.parametrize(("reason", "kind"), [
    ("contention", "review_state_lock_contention"),
    ("kernel_refused", "review_state_lock_unverified"),
    ("identity_unreadable", "review_state_lock_unverified"),
    ("unknown", "review_state_lock_unverified"),
])
def test_the_refusal_reads_the_structured_lock_outcome(tmp_path, reason, kind):
    error = ReviewStateLockError(tmp_path / "state" / "lock", {
        "reason": reason, "errno": None, "elapsed_sec": 4.0, "timeout_sec": 4.0})
    refusal = parallel_review._reservation_refusal(error)
    assert refusal["kind"] == kind
    assert refusal["fact"]["kind"] == kind
    assert refusal["fact"]["lock_outcome"]["reason"] == reason
    assert reason in refusal["text"]  # the acquisition facts ride the refusal, not just the type
    assert "No reviewer was started" in refusal["text"]
    if kind == "review_state_lock_contention":
        assert "retry of the unchanged subject" in refusal["text"]
    else:
        assert "may need repair" in refusal["text"]


def test_a_non_lock_failure_keeps_the_classic_write_refusal():
    refusal = parallel_review._reservation_refusal(OSError(28, "No space left on device"))
    assert refusal["kind"] == "review_state_write_failed"
    assert "durable review custody could not be reserved before dispatch" in refusal["text"]
    assert "No space left on device" in refusal["text"]
    assert "No reviewer was started" in refusal["text"]
    assert refusal["fact"]["lock_outcome"] is None
