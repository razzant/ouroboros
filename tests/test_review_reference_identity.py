"""A paid reference is an exact author/attempt identity, never new dispatch authority."""
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger as ledger
from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state
from ouroboros.tools.review_collection import reference_for, resolve_reference, prepare_commit_collection
from tests.test_review_ledger_settlement import _record


def _source(tmp_path, *, commit=False, **fields):
    ctx = SimpleNamespace(task_id="task-1", drive_root=tmp_path, budget_drive_root=tmp_path, repo_dir=tmp_path / "repo")
    ctx.repo_dir.mkdir()
    record = _record(tmp_path)
    record = ledger.revise_record(tmp_path, record["record_id"],
                                  lambda now: {**now, "surface": "commit_gate" if commit else "change"})
    row = CommitAttemptRecord(ts="2026-10-21T00:00:00Z", commit_message="original", status="reviewing",
        task_id=ctx.task_id, repo_key=make_repo_key(ctx.repo_dir), tool_name="commit_reviewed" if commit else "review_change",
        attempt=1, paid=True, review_record_id=record["record_id"], pre_review_fingerprint="original-bytes")
    for key, value in fields.items():
        setattr(row, key, value)
    update_state(tmp_path, lambda state: state.record_attempt(row))
    return ctx, row, record, reference_for(record, row)


@pytest.mark.parametrize("fault", ["not_paid", "identity", "tool", "repository"])
def test_identity_rejects_only_the_uncollectible_source(tmp_path, fault):
    commit = fault == "repository"
    fields = {"paid": False} if fault == "not_paid" else {"raw_stripped": True} if fault == "stripped" else {}
    ctx, row, record, ref = _source(tmp_path, commit=commit, **fields)
    if fault == "foreign_author":
        ctx.task_id = "another-author"
    elif fault == "identity":
        ref["attempt"] = row.attempt + 1
    elif fault == "repository":
        ctx.repo_dir = tmp_path / "another-repo"
    elif fault == "tool":
        commit = True
    if fault == "none":
        root, recovered, loaded = resolve_reference(ctx, ref)
        assert root == tmp_path and recovered.review_record_id == record["record_id"] and loaded == record
    else:
        with pytest.raises(ValueError):
            resolve_reference(ctx, ref, commit=commit)


def test_compacted_attempt_still_collects_its_settled_record(tmp_path):
    ctx, _, record, ref = _source(tmp_path, raw_stripped=True)
    ledger.revise_record(tmp_path, record["record_id"], lambda now: {**now, "state": "settled"})
    assert resolve_reference(ctx, ref)[2]["state"] == "settled"


@pytest.mark.parametrize("fault", ["none", "changed", "already_committed", "brief"])
def test_commit_resume_cannot_repeat_an_effect_or_change_intent(tmp_path, monkeypatch, fault):
    """Only this task's collection of the exact staged bytes resumes the paid gate; changed bytes collect read-only
    (#2797), before anything is staged."""
    from ouroboros.tools import git as git_mod
    from ouroboros.tools import review_collection

    ctx, row, _, ref = _source(tmp_path, commit=True, status="succeeded" if fault == "already_committed" else "reviewing")
    staged = "original-bytes" if fault != "changed" else "edited-bytes"
    monkeypatch.setattr(git_mod, "_fingerprint_staged_diff", lambda _repo: {"ok": True, "fingerprint": staged})
    monkeypatch.setattr(review_collection, "read_only_collection", lambda *_a, **_k: "read-only outcome")
    kwargs = {"commit_message": "other"} if fault == "message" else {"mutations": ("other brief",)} if fault == "brief" else {}
    if fault == "none":
        assert prepare_commit_collection(ctx, ref, **kwargs).attempt == row.attempt
        assert ctx._review_resume_pending and ctx._current_review_attempt_number == row.attempt
    elif fault == "changed":
        assert prepare_commit_collection(ctx, ref, **kwargs) == "read-only outcome"
        assert not getattr(ctx, "_review_resume_pending", False) and getattr(ctx, "_collect_commit_source", None) is None
    else:
        with pytest.raises(ValueError):
            prepare_commit_collection(ctx, ref, **kwargs)


def test_the_authors_conclusion_by_reference_is_a_free_decision_that_changes_no_verdict(tmp_path):
    """Owner 1A (28.11): ``review_change(review_reference, author_disposition)`` records at $0 that a code review's
    change ended (``abandoned``; ``merged`` with no receipt) or, ``deferred``, is in work again: the record's author
    decision, the work's accounts told at this tool boundary, no seat sent, the verdict, the answers and the paid
    attempt as they were. Another disposition, a missing reason, a mixed call, another task's record and a record of
    another kind are refused and change nothing."""
    import json

    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_state import load_state
    from ouroboros.tools.review_change import _handle_review_change

    ctx, _row, record, ref = _source(tmp_path)
    record = ledger.revise_record(tmp_path, record["record_id"], lambda now: {**now, "state": "settled"})
    rid, attempts, ctx._pending_review_context = record["record_id"], len(load_state(tmp_path).attempts), {}
    payload = json.loads(_handle_review_change(ctx, review_reference=ref, author_disposition={
        "disposition": "abandoned", "rationale": "The variant was dropped for the simpler design."}))
    after = ledger.load_record(tmp_path, rid)
    assert payload["dispatched"] is False and payload["cost"] == {"usd": 0.0, "unknown": False}
    assert after["author_decision"]["disposition"] == "abandoned" and after["author_decision"]["rationale"].startswith("The variant")
    assert after["verdict"] == record["verdict"] and after["rows"] == record["rows"]
    assert len(load_state(tmp_path).attempts) == attempts and ctx._pending_review_context == {"commit": "", "record:" + rid: rid}
    assert review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True)[
        "concluded"][rid]["by"] == "author"
    for refused in ({"author_disposition": {"disposition": "accepted", "rationale": "x"}},
                    {"author_disposition": {"disposition": "abandoned"}},
                    {"author_disposition": {"disposition": "abandoned", "rationale": "x"}, "continue_seats": []},
                    {"author_disposition": {"disposition": "abandoned", "rationale": "x"}, "goal": "a new ask"}):
        assert "TOOL_ARG_ERROR" in _handle_review_change(ctx, review_reference=ref, **refused), refused
    assert ledger.load_record(tmp_path, rid)["revision"] == after["revision"]
    stranger = SimpleNamespace(**{**vars(ctx), "task_id": "another-author"})
    assert "TOOL_ARG_ERROR" in _handle_review_change(stranger, review_reference=ref, author_disposition={
        "disposition": "abandoned", "rationale": "not mine"})
    ledger.revise_record(tmp_path, rid, lambda now: {**now, "surface": "result"})
    assert "TOOL_ARG_ERROR" in _handle_review_change(ctx, review_reference=ref, author_disposition={
        "disposition": "abandoned", "rationale": "a result is not a change"})
    ledger.revise_record(tmp_path, rid, lambda now: {**now, "surface": "change"})
    json.loads(_handle_review_change(ctx, review_reference=ref, author_disposition={
        "disposition": "deferred", "rationale": "Picked up again in the next copy."}))
    assert rid not in review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1",
                                             discover=True).get("concluded", {})
