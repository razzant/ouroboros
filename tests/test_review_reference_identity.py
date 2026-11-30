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


def test_the_authors_conclusion_by_reference_is_a_free_word_apart_from_every_decision(tmp_path):
    """Owner 1A (28.11), RQ1: ``review_change(review_reference, author_conclusion)`` keeps at $0 the author's word on a
    code review's change (``abandoned``; ``merged`` with no receipt; ``in_work``) on the record's own list
    (``author_conclusions``), never as a decision on its findings: no seat is sent, and the verdict, the answers, the
    author decision (the next brief's anchor, the card, the cap count read it: Carbon F2/F3, Astra F3/F4) and the paid
    attempt are as they were. The work's accounts are told by the family alone: no record is named, so no body a cut
    removed returns (Fable F1/F2, Astra F7). ``in_work`` is no open decision and withdraws the conclusion; a later word
    concludes again. Refused, changing nothing, each refusal naming the contract (Astra F12): another state, a missing
    or non-text rationale, a list-valued state, an extra field, a mixed call, a reference whose fields disagree with
    the record or its paid attempt (Astra F11), another task's record and a record of another kind."""
    import json

    from ouroboros.review_history import review_dispute_history
    from ouroboros.review_records import build_author_disposition
    from ouroboros.review_state import load_state
    from ouroboros.tools.review_change import _handle_review_change

    import dataclasses

    ctx, row, record, ref = _source(tmp_path)
    rid = record["record_id"]
    ledger.revise_record(tmp_path, rid, lambda now: {**now, "state": "settled"})
    later = dataclasses.replace(row, attempt=row.attempt + 1, status="succeeded", paid=False)  # a continuation's row
    update_state(tmp_path, lambda state: state.record_attempt(later))  # the reference still names its own attempt
    assert ledger.note_author_decision(tmp_path, rid, build_author_disposition(
        disposition="accepted", rationale="Findings answered in the next copy.", subject_hash="s" * 64,
        enforcement="advisory"))
    record, attempts, ctx._pending_review_context = ledger.load_record(tmp_path, rid), len(load_state(tmp_path).attempts), {}
    reading = lambda: review_dispute_history(drive_root=tmp_path, repo_root=None, task_id="task-1", discover=True)  # noqa: E731
    shown = lambda history: [{k: v for k, v in row.items() if k != "revision"}  # noqa: E731
                             for row in history["decision_rows"] if row.get("review_record_id") == rid]
    rows_before = shown(reading())

    def mark(state, rationale, who=ctx, reference=ref):
        return json.loads(_handle_review_change(who, review_reference=reference, author_conclusion={
            "state": state, "rationale": rationale}))
    payload = mark("abandoned", "The variant was dropped for the simpler design.")
    after = ledger.load_record(tmp_path, rid)
    assert payload["dispatched"] is False and payload["cost"] == {"usd": 0.0, "unknown": False}
    assert [word["state"] for word in after["author_conclusions"]] == ["abandoned"]
    assert after["author_conclusions"][0]["rationale"] == "The variant was dropped for the simpler design."
    assert after["author_conclusions"][0]["revision"] == after["revision"]  # a merge card reads no later review
    assert after["author_decision"] == record["author_decision"] and after["verdict"] == record["verdict"]
    assert after["rows"] == record["rows"] and len(load_state(tmp_path).attempts) == attempts
    assert ctx._pending_review_context == {"commit": ""}
    history = reading()
    assert history["concluded"][rid]["by"] == "author" and history["concluded"][rid]["state"] == "abandoned"
    assert shown(history) == rows_before  # the author decision row as it was, no new row
    contract = "{state: abandoned | merged | in_work, rationale: why}"
    for refused in ({"author_conclusion": {"state": "accepted", "rationale": "x"}},
                    {"author_conclusion": {"state": "deferred", "rationale": "x"}},
                    {"author_conclusion": {"state": "abandoned"}},
                    {"author_conclusion": {"state": "abandoned", "rationale": "  "}},
                    {"author_conclusion": {"state": "abandoned", "rationale": {"why": "x"}}},
                    {"author_conclusion": {"state": ["abandoned"], "rationale": "x"}},
                    {"author_conclusion": {"state": "abandoned", "rationale": "x", "disposition": "merged"}},
                    {"author_conclusion": "abandoned"},
                    {"author_conclusion": {"state": "abandoned", "rationale": "x"}, "continue_seats": []},
                    {"author_conclusion": {"state": "abandoned", "rationale": "x"}, "goal": "a new ask"}):
        text = _handle_review_change(ctx, review_reference=ref, **refused)
        assert "TOOL_ARG_ERROR" in text, refused
        assert contract in text or "review_reference alone" in text, (refused, text)
    for reference in ({**ref, "review_record_id": "rl-another-record"}, {**ref, "attempt": ref["attempt"] + 5},
                      {**ref, "task_id": "task-2"}, {"record_id": rid, "tool_name": "commit_reviewed"}):
        assert "TOOL_ARG_ERROR" in _handle_review_change(ctx, review_reference=reference, author_conclusion={
            "state": "merged", "rationale": "x"}), reference
    assert ledger.load_record(tmp_path, rid)["revision"] == after["revision"]
    stranger = SimpleNamespace(**{**vars(ctx), "task_id": "another-author"})
    assert "TOOL_ARG_ERROR" in _handle_review_change(stranger, review_reference=ref, author_conclusion={
        "state": "abandoned", "rationale": "not mine"})
    ledger.revise_record(tmp_path, rid, lambda now: {**now, "surface": "result"})
    assert "TOOL_ARG_ERROR" in _handle_review_change(ctx, review_reference=ref, author_conclusion={
        "state": "abandoned", "rationale": "a result is not a change"})
    ledger.revise_record(tmp_path, rid, lambda now: {**now, "surface": "change"})
    assert ledger.load_record(tmp_path, rid).get("author_conclusions") == after["author_conclusions"]
    mark("in_work", "Picked up again in the next copy.")
    history = reading()
    assert rid not in history.get("concluded", {}) and shown(history) == rows_before  # no open decision either
    assert ledger.load_record(tmp_path, rid)["author_decision"] == record["author_decision"]
    mark("merged", "Merged by hand in the hub, no receipt.")
    assert reading()["concluded"][rid]["state"] == "merged"
    bare = {"record_id": rid, "review_record_id": rid, "task_id": "task-1"}  # no paid attempt needed for a mark
    mark("in_work", "Again.", reference=bare)
    assert rid not in reading().get("concluded", {})


def test_a_legacy_commit_attempt_is_referenced_as_the_commit_it_was(tmp_path):
    """RQ1D (Carbon A1): an attempt row the legacy ``vcs_commit_reviewed`` spelling recorded is a commit review, as the
    commit collection and the continuation's own reference name it (``surface: commit``); ``commit_reviewed`` rows the
    same, a ``review_change`` row a change. The author's word by that reference is kept."""
    import json

    from ouroboros.tools.review_change import _handle_review_change

    ctx, row, record, ref = _source(tmp_path, commit=True, tool_name="vcs_commit_reviewed")
    assert ref["surface"] == "commit" and ref["tool_name"] == "vcs_commit_reviewed"
    (tmp_path / "plain").mkdir()
    assert reference_for(record, _source(tmp_path / "plain")[1])["surface"] == "change"
    named = {"surface": "commit", "repo_key": row.repo_key, "task_id": row.task_id, "tool_name": row.tool_name,
             "attempt": row.attempt, "pre_review_fingerprint": row.pre_review_fingerprint,
             "review_record_id": record["record_id"]}  # as default_commit_continuation names it
    ledger.revise_record(tmp_path, record["record_id"], lambda now: {**now, "state": "settled"})
    ctx._pending_review_context = {}
    kept = json.loads(_handle_review_change(ctx, review_reference=named, author_conclusion={
        "state": "merged", "rationale": "Landed by the legacy spelling."}))
    assert kept["dispatched"] is False and ledger.load_record(tmp_path, record["record_id"])["author_conclusions"]
