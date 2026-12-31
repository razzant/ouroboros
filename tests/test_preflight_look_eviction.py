"""A preflight look's freshness outlives the bounded hot-index window (D5-002).

The stale marker speaks only against the checkout's newest ``surface=preflight`` look; a
marker no look precedes is the retired advisory lane's archive (owner decision). The look
used to be found among the 50 newest preflight rows of the hot index, filtered by checkout
AFTER that cut: newer looks of other checkouts, or a rotation of the hot index, hid it. A
real marker then vanished from the task evidence and the review context, the first
mutation after the look marked nothing, and an unreadable record read as no look. Real
ledger writes, real rotation, the ordinary mutation path and the three durable readers.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import types

import pytest

from ouroboros import review_ledger
from ouroboros.review_evidence import collect_review_evidence
from ouroboros.review_state import (
    CommitAttemptRecord,
    invalidate_advisory_after_mutation,
    load_state,
    make_repo_key,
    replay_look_head,
    save_state,
    update_state,
)
from ouroboros.review_status_projection import build_review_projection
from tests._cases import case_folders

_HEADS = ("state", "review_ledger", "preflight_heads.json")
_EVICTIONS = ("newer_foreign_looks", "hot_index_rotation")


def _checkout(tmp_path, name):
    repo = tmp_path / name
    (repo / ".git").mkdir(parents=True, exist_ok=True)
    (repo / "tracked.py").write_text("x = 1\n", encoding="utf-8")
    return repo


def _drive(tmp_path):
    drive = tmp_path / "drive"
    (drive / "state").mkdir(parents=True)
    (drive / "logs").mkdir()
    return drive


def _reviewed(drive, repo):
    """A reviewed attempt on the checkout, so its Review Continuity section renders."""
    update_state(drive, lambda state: state.record_attempt(CommitAttemptRecord(
        ts="2026-09-28T00:01:00+00:00", commit_message="reviewed", status="reviewed",
        repo_key=make_repo_key(repo), tool_name="commit_reviewed", task_id="task-history", attempt=1)))


def _look(drive, repo, task_id="task-look"):
    """The author's preflight look: a settled preflight record with its input capture time."""
    return review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "state": "settled", "surface": "preflight",
        "task_id": task_id, "verdict": {"aggregate": "PASS"},
        "subject": {"root": str(repo), "capture_started_at": review_ledger.utc_now_iso()},
        "rows": []})["record_id"]


def _in_hot_window(drive, record_id):
    """Whether the bounded read the lookup used (50 newest preflight rows, hot index) still shows the record."""
    return record_id in {row["record_id"] for row in review_ledger.recent_records(
        drive, limit=50, hot_only=True, surface="preflight")}


def _evict(eviction, drive, tmp_path, monkeypatch):
    """Newer looks of other checkouts beyond the 50-row window, or the hot index at its rotation size."""
    if eviction == "newer_foreign_looks":
        others = [_checkout(tmp_path, f"other-{n}") for n in range(3)]
        for n in range(60):
            _look(drive, others[n % len(others)], task_id="task-other")
        return
    hot = review_ledger.index_path(drive)
    with monkeypatch.context() as patch:
        patch.setattr(review_ledger, "INDEX_MAX_BYTES", hot.stat().st_size)  # this index is now full
        _look(drive, _checkout(tmp_path, "rotation-writer"), task_id="task-other")
    assert review_ledger.archived_segments_exist(drive)


def _edit(drive, repo, task_id, canonical=None):
    """The ordinary tool path: ``commit_gate._invalidate_advisory`` with the task's ctx (a split
    drive's task names its canonical root as ``budget_drive_root``)."""
    from ouroboros.tools.commit_gate import _invalidate_advisory

    (repo / "tracked.py").write_text(f"x = {task_id!r}\n", encoding="utf-8")
    ctx = types.SimpleNamespace(drive_root=str(drive), repo_dir=str(repo), task_id=task_id,
                                drive_logs=lambda: drive / "logs",
                                **({"budget_drive_root": str(canonical)} if canonical else {}))
    _invalidate_advisory(ctx, changed_paths=["tracked.py"], source_tool="edit_text")


def _surfaces(drive, repo, reader="task-reader"):
    """The task evidence's checkout panel, the Review Continuity context and the review_status projection."""
    from ouroboros.agent_task_pipeline import build_review_context

    return (collect_review_evidence(drive, task_id=reader, repo_dir=repo)["current_repo"],
            build_review_context(types.SimpleNamespace(drive_root=drive, repo_dir=repo)),
            build_review_projection(drive, repo_dir=repo, reader_task_id=reader))


def _assert_stale(drive, repo, look_id, editor):
    panel, context, projection = _surfaces(drive, repo)
    assert "edit_text mutated the worktree" in panel["stale_reason"] and panel["stale_ts"], panel
    assert (panel["stale_task_id"], panel["stale_repo_key"]) == (editor, make_repo_key(repo))
    assert "stale_marker=" in context and f"invalidated_by=task {editor}" in context, context
    assert (projection["stale_from_edit"], projection["effective_status"]) == (True, "stale")
    assert (projection["preflight"] or {}).get("record_id") == look_id and projection["preflight"]["marked"]


def _assert_marker_retired(drive, repo, look_id):
    panel, context, projection = _surfaces(drive, repo)
    assert panel["stale_reason"] == panel["stale_ts"] == panel["stale_task_id"] == "", panel
    assert "stale_marker=" not in context, context
    assert (projection["stale_from_edit"], projection["effective_status"]) == (False, "unknown")
    assert (projection["preflight"] or {}).get("record_id") == look_id


@pytest.mark.parametrize("legacy", [False, True], ids=["pending-then-unsent", "upgraded-refusal-head"])
def test_unsent_preflight_cannot_supplant_an_edited_look(tmp_path, legacy, monkeypatch):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "reviewed")
    _reviewed(drive, repo)
    first = _look(drive, repo)
    _edit(drive, repo, "first-editor")
    refusal = review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "surface": "preflight",
        "state": "pending" if not legacy else "settled", "task_id": "refused-task",
        "subject": {"root": str(repo)}, "rows": [],
        "verdict": {"aggregate": "NOT_PERFORMED" if not legacy else "NOT_DISPATCHED"},
    })
    if not legacy:
        _assert_stale(drive, repo, first, "first-editor")  # pending is not the last completed look
    if legacy:
        path = drive.joinpath(*_HEADS)
        saved = json.loads(path.read_text())
        saved["heads"] = dict.fromkeys(saved["heads"], refusal["record_id"])
        path.write_text(json.dumps(saved))
    else:
        review_ledger.write_record(drive, {**refusal, "state": "settled", "revision": refusal["revision"] + 1,
                                          "verdict": {"aggregate": "NOT_DISPATCHED"}})
    def no_replay(*args, **kwargs):
        pytest.fail("addressed head lookup must not replay an index")

    monkeypatch.setattr(review_ledger, "recent_records", no_replay)
    if legacy:
        panel, context, projection = _surfaces(drive, repo)
        assert panel["stale_task_id"] == "first-editor"
        assert "answered nothing; the earlier look is not established" in panel["preflight_unreadable"]
        assert "marker unverified" in context
        assert projection["effective_status"] == "unknown" and projection["stale_from_edit"]
        _edit(drive, repo, "second-editor")  # recorded beside the earliest marker, which still speaks while unread
        assert _surfaces(drive, repo)[0]["stale_task_id"] == "first-editor"
        assert load_state(drive).last_stale_task_id == "second-editor", "the later edit is kept, never dropped"
    else:
        _assert_stale(drive, repo, first, "first-editor")
        _edit(drive, repo, "second-editor")
        _assert_stale(drive, repo, first, "first-editor")
    assert review_ledger.load_record(drive, refusal["record_id"])["verdict"]["aggregate"] == "NOT_DISPATCHED"


def _unanswered(drive, repo, task_id="no-answer"):
    return review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "state": "settled", "surface": "preflight",
        "task_id": task_id, "subject": {"root": str(repo)}, "verdict": {"aggregate": "QUORUM_FAILED"},
        "rows": [{"seat_id": "reader", "status": "unanswered", "operation_state": "settled"}]})["record_id"]


def test_an_unanswered_look_leaves_the_last_answered_one_in_place(tmp_path):
    """PASS, edit A, PASS, then a look that answered nothing, then edit B: A stays retired and B is never lost."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "reviewed")
    _reviewed(drive, repo)
    _unanswered(drive, repo, "first-attempt")
    assert _surfaces(drive, repo)[2]["effective_status"] == "none", "no answered look yet: nothing is fresh"
    _look(drive, repo)
    _edit(drive, repo, "task-a")
    second = _look(drive, repo)
    _assert_marker_retired(drive, repo, second)
    unanswered = _unanswered(drive, repo)
    _assert_marker_retired(drive, repo, second)  # the unanswered wave is no look: A stays retired by the second look
    assert json.loads(drive.joinpath(*_HEADS).read_text())["heads"][make_repo_key(repo)] == second
    _edit(drive, repo, "task-b")
    _assert_stale(drive, repo, second, "task-b")
    assert review_ledger.load_record(drive, unanswered)["verdict"]["aggregate"] == "QUORUM_FAILED", "kept for audit"


def test_a_revision_of_an_older_look_moves_neither_the_head_nor_its_freshness(tmp_path):
    """Retained input, a decision or a landing written onto a look later never makes it the checkout's look again,
    and a revision of the current look keeps its input capture time, not the revision's."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "reviewed")
    _reviewed(drive, repo)
    older = _look(drive, repo)
    newer = _look(drive, repo)
    captured_at = review_ledger.load_record(drive, newer)["subject"]["capture_started_at"]
    _edit(drive, repo, "task-a")
    for record_id in (older, newer):
        review_ledger.revise_record(drive, record_id, lambda payload: {
            **payload, "brief": {**(payload.get("brief") or {}), "dispute_input": {"previous_records": [], "gaps": []}}})
    revised = review_ledger.load_record(drive, newer)
    assert revised["revision"] == 2 and revised["ts"] > captured_at and revised["subject"]["capture_started_at"] == captured_at
    assert json.loads(drive.joinpath(*_HEADS).read_text())["heads"][make_repo_key(repo)] == newer
    _assert_stale(drive, repo, newer, "task-a")  # the edit after the look still stales it


@pytest.mark.parametrize("legacy", [False, True])
def test_a_first_answer_settled_late_does_not_supplant_newer_input(tmp_path, legacy):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    first = review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "surface": "preflight", "state": "pending",
        "subject": {"root": str(repo), "capture_started_at": "2026-09-27T23:59:59.100Z"},
        "verdict": {"aggregate": "NOT_PERFORMED"}, "rows": [],
    })
    second = review_ledger.write_record(drive, {
        **first, "record_id": review_ledger.new_record_id(), "state": "settled",
        "subject": {"root": str(repo), "capture_started_at": "2026-09-28T01:59:59.200+02:00"},
        "verdict": {"aggregate": "PASS"},
    })
    review_ledger.revise_record(drive, first["record_id"], lambda row: {
        **row, "state": "settled", "verdict": {"aggregate": "FAIL"},
    })
    if legacy:
        head = drive.joinpath(*_HEADS)
        head.write_text(json.dumps({"heads": {make_repo_key(repo): first["record_id"]}, "complete": True}))
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(repo))["record_id"] == second["record_id"]


def _undated(drive, repo, **facts):
    """A look as an earlier writer kept it: no input time, only when its record was written."""
    return review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "state": "settled", "surface": "preflight", "rows": [],
        "subject": {"root": str(repo)}, "verdict": {"aggregate": "PASS"}, **facts})


def _captured(drive, repo, at):
    return _undated(drive, repo, subject={"root": str(repo), "capture_started_at": at})["record_id"]


def _earlier_heads(drive, *looked, written):
    """The heads file of an earlier writer: each write of a look moved its checkout's pointer, last at ``written``."""
    path, at = drive.joinpath(*_HEADS), datetime.datetime.fromisoformat(written).timestamp()
    heads = {make_repo_key(repo): record["record_id"] for repo, record in looked}
    path.write_text(json.dumps({"heads": {"": looked[-1][1]["record_id"], **heads}, "complete": True}))
    os.utime(path, (at, at))


@pytest.mark.parametrize("rotated", [False, True], ids=["whole-window", "rotated-index"])
def test_a_new_look_succeeds_earlier_undated_ones_and_known_absence_stays(tmp_path, monkeypatch, rotated):
    drive, repo, never = _drive(tmp_path), _checkout(tmp_path, "repo"), _checkout(tmp_path, "never")
    _undated(drive, repo)
    last = _undated(drive, repo)
    if rotated:
        _evict("hot_index_rotation", drive, tmp_path, monkeypatch)
    _earlier_heads(drive, (repo, last), written=last["ts"])
    with pytest.raises(ValueError, match="newest input is not established"):  # two earlier looks, no input times
        review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(repo))
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(never)) is None

    pending = review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "state": "pending", "surface": "preflight", "rows": [],
        "subject": {"root": str(repo), "capture_started_at": review_ledger.utc_now_iso()},
        "verdict": {"aggregate": "NOT_PERFORMED"}})
    review_ledger.revise_record(drive, pending["record_id"], lambda row: {
        **row, "state": "settled", "verdict": {"aggregate": "PASS"}})
    for key in (make_repo_key(repo), ""):
        assert review_ledger.latest_preflight_record(drive, repo_key=key)["record_id"] == pending["record_id"]
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(never)) is None


def test_looks_that_may_overlap_leave_only_their_checkout_unknown_until_a_later_one(tmp_path):
    """An undated record's write time is the latest its input can have begun, never when it did."""
    drive, repo, other = _drive(tmp_path), _checkout(tmp_path, "repo"), _checkout(tmp_path, "other")
    key = make_repo_key(repo)
    other_look = _captured(drive, other, "2026-12-01T00:00:01+00:00")
    _earlier_heads(drive, (other, {"record_id": other_look}),
                   (repo, _undated(drive, repo, ts="2026-12-01T00:00:10+00:00")), written="2026-12-01T00:00:10+00:00")

    def unknown():
        with pytest.raises(ValueError, match="newest input is not established"):
            review_ledger.latest_preflight_record(drive, repo_key=key)
        assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(other))["record_id"] == other_look

    _captured(drive, repo, "2026-12-01T00:00:05+00:00")  # began before the earlier record was written
    unknown()
    newer = _captured(drive, repo, "2026-12-01T00:00:11+00:00")
    assert review_ledger.latest_preflight_record(drive, repo_key=key)["record_id"] == newer
    _undated(drive, repo, ts="2026-12-01T00:00:20+00:00")  # an earlier look settling now may have begun on either side
    unknown()
    latest = _captured(drive, repo, "2026-12-01T00:00:21+00:00")
    assert review_ledger.latest_preflight_record(drive, repo_key=key)["record_id"] == latest


@pytest.mark.parametrize("rotated", [False, True], ids=["whole-window", "rotated-index"])
def test_the_undated_look_written_last_need_not_have_begun_last(tmp_path, monkeypatch, rotated):
    """Record times are prepared before the ledger lock, so write order is not their order either."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _undated(drive, repo, ts="2026-12-01T00:00:10+00:00")
    last = _undated(drive, repo, ts="2026-12-01T00:00:08+00:00")
    if rotated:
        _evict("hot_index_rotation", drive, tmp_path, monkeypatch)
    _earlier_heads(drive, (repo, last), written="2026-12-01T00:00:10+00:00")
    _captured(drive, repo, "2026-12-01T00:00:09+00:00")  # after the last written record's time, not after the other's
    with pytest.raises(ValueError, match="newest input is not established"):
        review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(repo))
    newer = _captured(drive, repo, "2026-12-01T00:00:11+00:00")
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(repo))["record_id"] == newer


@pytest.mark.parametrize("dated", [True, False], ids=["captured", "undated"])
@pytest.mark.parametrize("writer", ["other-surface", "unanswered"])
def test_earlier_heads_are_converted_before_any_write_rotates_their_looks_away(tmp_path, monkeypatch, dated, writer):
    """A single earlier look is the checkout's look whatever it dated: the write that archives it keeps it as the head."""
    drive, repo, never = _drive(tmp_path), _checkout(tmp_path, "repo"), _checkout(tmp_path, "never")
    look = _undated(drive, repo, **({"subject": {"root": str(repo), "capture_started_at": "2026-12-01T00:00:00+00:00"}}
                                    if dated else {}))
    _earlier_heads(drive, (repo, look), written=look["ts"])

    def write():
        if writer == "unanswered":
            return _unanswered(drive, repo)
        return review_ledger.write_record(drive, {
            "record_id": review_ledger.new_record_id(), "state": "settled", "surface": "change", "rows": [],
            "subject": {"root": str(repo)}, "verdict": {"aggregate": "PASS"}})

    with monkeypatch.context() as patch:
        patch.setattr(review_ledger, "INDEX_MAX_BYTES", review_ledger.index_path(drive).stat().st_size)
        write()
    assert review_ledger.archived_segments_exist(drive) and not _in_hot_window(drive, look["record_id"])

    def no_replay(*args, **kwargs):
        pytest.fail("converted heads are read and kept without the index")

    monkeypatch.setattr(review_ledger, "recent_records", no_replay)
    write()
    for key in (make_repo_key(repo), ""):
        assert review_ledger.latest_preflight_record(drive, repo_key=key)["record_id"] == look["record_id"]
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(never)) is None


def test_unreadable_archive_listing_cannot_confirm_absence(tmp_path, monkeypatch):
    drive = _drive(tmp_path)

    def unreadable_segments(_, gap_reasons=None):
        if gap_reasons is not None:
            gap_reasons.add("archive_listing_unreadable")
        return []

    monkeypatch.setattr(review_ledger, "_index_segments", unreadable_segments)
    with pytest.raises(ValueError, match="history incomplete"):
        review_ledger.latest_preflight_record(drive)


def test_a_mutation_while_the_look_cannot_be_read_keeps_the_earliest_marker_beside_it(tmp_path):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _reviewed(drive, repo)
    _look(drive, repo)
    _edit(drive, repo, "task-a")
    look_id = _look(drive, repo)  # A is retired by this look
    _edit(drive, repo, "task-b")  # B stales it
    heads = drive.joinpath(*_HEADS)
    saved = heads.read_bytes()
    heads.write_text("{broken", encoding="utf-8")
    _edit(drive, repo, "task-c")  # recorded while no look can be read
    state = load_state(drive)
    assert state.last_stale_task_id == "task-c"
    assert state.earlier_stale_markers[make_repo_key(repo)]["task_id"] == "task-b"
    assert _surfaces(drive, repo)[2]["effective_status"] == "unknown"
    heads.write_bytes(saved)
    _assert_stale(drive, repo, look_id, "task-b")  # once readable: the first after the look, never A, C kept


def test_a_split_drive_reads_its_look_on_the_canonical_root(tmp_path):
    canonical, own, repo = _drive(tmp_path), tmp_path / "child-drive", _checkout(tmp_path, "repo")
    (own / "state").mkdir(parents=True)
    look_id = _look(canonical, repo)
    projection = build_review_projection(own, repo_dir=repo, reader_task_id="child", canonical_root=canonical)
    assert (projection["preflight"] or {}).get("record_id") == look_id and projection["effective_status"] == "unknown"
    assert build_review_projection(own, repo_dir=repo, reader_task_id="child")["effective_status"] == "none"
    # The ordinary writer measures its edit against that look and marks its own drive, naming the editor.
    _edit(own, repo, "child", canonical=canonical)
    projection = build_review_projection(own, repo_dir=repo, reader_task_id="child", canonical_root=canonical)
    assert (projection["effective_status"], projection["stale_task_id"]) == ("stale", "child")
    panel = collect_review_evidence(own, task_id="child", repo_dir=repo, canonical_root=canonical)["current_repo"]
    assert panel["stale_task_id"] == "child" and "edit_text mutated the worktree" in panel["stale_reason"]


@pytest.mark.parametrize("canonical_history", [False, True])
def test_split_review_continuity_keeps_local_marker_and_canonical_history(tmp_path, canonical_history):
    from ouroboros.agent_task_pipeline import build_review_context
    from ouroboros.context_sections import review_status_host_section

    canonical, own, repo = _drive(tmp_path), tmp_path / "child", _checkout(tmp_path, "repo")
    (own / "state").mkdir(parents=True)
    _look(canonical, repo)
    if canonical_history:
        _reviewed(canonical, repo)
    _edit(own, repo, "child-editor", canonical=canonical)
    env = types.SimpleNamespace(drive_root=own, repo_dir=repo)
    for section in (build_review_context(env, canonical_root=canonical),
                    review_status_host_section(load_state(canonical), repo, canonical, execution_root=own)):
        for text in (section.full_text, section.operative_view):
            assert "invalidated_by=task child-editor" in text
        assert ("subject=reviewed" in section.full_text) == canonical_history


@pytest.mark.parametrize("damage", ["missing", "no checkout"])
def test_bounded_import_keeps_only_heads_newer_than_an_unplaced_record(tmp_path, damage):
    drive, repo, other = _drive(tmp_path), _checkout(tmp_path, "repo"), _checkout(tmp_path, "other")
    _look(drive, repo)
    path = review_ledger.record_path(drive, _look(drive, repo))
    newest = _look(drive, other)
    drive.joinpath(*_HEADS).unlink()
    if damage == "missing":
        path.unlink()
    else:
        path.write_text(json.dumps({**json.loads(path.read_bytes()), "subject": {}}))
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(other))["record_id"] == newest
    with pytest.raises(ValueError, match="history incomplete"):
        review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(repo))


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_edit_between_snapshot_and_first_pending_write_survives_late_answer(tmp_path, verdict):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _look(drive, repo)
    captured = review_ledger.utc_now_iso()
    _edit(drive, repo, "editor")
    pending = review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "surface": "preflight", "state": "pending",
        "subject": {"root": str(repo), "capture_started_at": captured}, "verdict": {"aggregate": "NOT_PERFORMED"}})
    rid = pending["record_id"]
    review_ledger.revise_record(drive, rid, lambda row: {**row, "state": "settled", "verdict": {"aggregate": verdict}})
    _assert_stale(drive, repo, rid, "editor")
    assert _surfaces(drive, repo)[2]["preflight"]["aggregate"] == verdict


@pytest.mark.parametrize("previously_stale", [False, True], ids=["first-look", "coalesced-edits"])
def test_changed_input_without_a_marker_for_this_look_has_no_known_editor(tmp_path, monkeypatch, previously_stale):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    if previously_stale:
        _look(drive, repo)
        _edit(drive, repo, "previous-editor")
    capture = review_ledger.utc_now_iso()
    _edit(drive, repo, "unrecorded-editor")
    record = review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "surface": "preflight", "state": "settled",
        "subject": {"root": str(repo), "kind": "worktree", "capture_started_at": capture, "tree_sha": "a" * 40},
        "verdict": {"aggregate": "PASS"}})
    for current, expected in [("", "unknown"), ("b" * 40, "stale"), ("a" * 40, "fresh")]:
        monkeypatch.setattr("supervisor.update_candidate.worktree_snapshot_tree", lambda *a, **kw: (current, ""))
        projection = build_review_projection(drive, repo_dir=repo)
        assert projection["preflight"]["record_id"] == record["record_id"]
        assert not projection["preflight"]["marked"] and not projection["stale_task_id"]
        assert projection["effective_status"] == expected


def test_legacy_answer_without_input_time_keeps_verdict_and_unknown_freshness(tmp_path):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "surface": "preflight", "state": "settled",
        "looked_at": review_ledger.utc_now_iso(), "subject": {"root": str(repo)}, "verdict": {"aggregate": "FAIL"}})
    projection = build_review_projection(drive, repo_dir=repo)
    assert projection["effective_status"] == "unknown"
    assert projection["preflight"]["ts"] == "" and projection["preflight"]["aggregate"] == "FAIL"
    assert projection["preflight"]["freshness_gap"] == "preflight input time not recorded"


def test_an_undated_look_is_staled_by_the_first_edit_after_its_last_write_once(tmp_path):
    """An earlier writer's look kept only when its record was last written, the latest its input can have been
    read. The first edit after that stales it and is named, as no held marker came before; a later edit is
    already covered and leaves the state file as it is."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _reviewed(drive, repo)
    look_id = _undated(drive, repo)["record_id"]
    _edit(drive, repo, "task-a")
    _assert_stale(drive, repo, look_id, "task-a")
    state_file = drive / "state" / "advisory_review.json"
    written = state_file.stat().st_ino, state_file.read_bytes()
    _edit(drive, repo, "task-b")
    assert (state_file.stat().st_ino, state_file.read_bytes()) == written, "a covered edit writes nothing"
    _assert_stale(drive, repo, look_id, "task-a")


def test_an_undated_look_never_names_an_editor_its_input_may_have_followed(tmp_path):
    """A marker held from before the undated look's last write may be the first edit after its input or one the
    look read: it neither stales the look nor is named. An edit after that write stales it, still unnamed."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _reviewed(drive, repo)
    update_state(drive, lambda state: state.mark_look_stale(  # kept in the state file by an earlier writer
        "2026-01-01T00:00:00+00:00", reason_ts="2026-01-01T00:00:01+00:00", reason="an earlier edit",
        stale_repo_key=make_repo_key(repo), stale_task_id="earlier-editor"))
    look_id = _undated(drive, repo)["record_id"]
    panel, context, projection = _surfaces(drive, repo)
    assert (projection["effective_status"], projection["stale_task_id"]) == ("unknown", "")
    assert projection["preflight"]["freshness_gap"] == "preflight input time not recorded"
    assert (panel["stale_task_id"], panel["preflight_unreadable"]) == ("", "preflight input time not recorded")
    assert "earlier-editor" not in context and "invalidated_by=an unrecorded writer" in context, context
    assert "(marker unverified)" in context
    _edit(drive, repo, "task-a")
    panel, context, projection = _surfaces(drive, repo)
    assert (projection["effective_status"], projection["stale_task_id"]) == ("stale", "")
    assert projection["preflight"]["record_id"] == look_id and projection["preflight"]["marked"]
    assert panel["stale_task_id"] == "" and "kept no input time" in panel["stale_reason"]
    assert "preflight_unreadable" not in panel and "(marker unverified)" not in context
    assert "invalidated_by=task " not in context and "invalidated_by=an unrecorded writer" in context, context


class _Stopped(BaseException):
    """A process stop: no handler on the write path catches it."""


@pytest.mark.parametrize("replay", ["same_revision_retry", "unchanged_revision", "later_revision"])
def test_a_head_write_a_stop_cut_off_is_placed_by_the_looks_next_write(tmp_path, monkeypatch, replay):
    """The answered record is written before its checkout head: a stop between them left the old head readable,
    a retry of that revision returned early and a later revision skipped the head as already answered. The next
    write of a look with its input time places it by capture; one that moves no head writes no heads file."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    key = make_repo_key(repo)
    undated = _undated(drive, repo)["record_id"]
    older = _look(drive, repo)
    rid = review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "state": "pending", "surface": "preflight", "rows": [],
        "subject": {"root": str(repo), "capture_started_at": review_ledger.utc_now_iso()},
        "verdict": {"aggregate": "NOT_PERFORMED"}})["record_id"]
    keep = review_ledger._keep_preflight_head

    def stop(*args, **kwargs):
        raise _Stopped()

    monkeypatch.setattr(review_ledger, "_keep_preflight_head", stop)
    with pytest.raises(_Stopped):
        review_ledger.revise_record(drive, rid, lambda row: {**row, "state": "settled", "verdict": {"aggregate": "PASS"}})
    monkeypatch.setattr(review_ledger, "_keep_preflight_head", keep)
    assert review_ledger.load_record(drive, rid)["verdict"]["aggregate"] == "PASS"
    assert review_ledger.latest_preflight_record(drive, repo_key=key)["record_id"] == older, "the old head reads"

    def unchanged(row):
        raise review_ledger.RecordUnchanged()

    if replay == "same_revision_retry":
        review_ledger.write_record(drive, review_ledger.load_record(drive, rid))
    else:
        review_ledger.revise_record(drive, rid, unchanged if replay == "unchanged_revision" else (
            lambda row: {**row, "brief": {"dispute_input": {"previous_records": [], "gaps": []}}}))
    for checkout in (key, ""):
        assert review_ledger.latest_preflight_record(drive, repo_key=checkout)["record_id"] == rid
    writes, write = [], review_ledger.write_text_atomic
    monkeypatch.setattr(review_ledger, "write_text_atomic",
                        lambda path, *args, **kwargs: (writes.append(path.name), write(path, *args, **kwargs))[1])
    review_ledger.write_record(drive, review_ledger.load_record(drive, rid))  # already placed
    for earlier in (older, undated):  # an older capture, and a look whose input time is unknown
        review_ledger.revise_record(drive, earlier, lambda row: {**row, "brief": {"note": "written later"}})
    assert review_ledger.PREFLIGHT_HEADS_NAME not in writes and len(writes) == 2, writes
    assert review_ledger.latest_preflight_record(drive, repo_key=key)["record_id"] == rid


def _stopped(monkeypatch, write):
    """``write`` as a stop cut it off after its record file: no head, no index row."""
    def stop(*args, **kwargs):
        raise _Stopped()

    with monkeypatch.context() as patch:
        patch.setattr(review_ledger, "_keep_preflight_head", stop)
        with pytest.raises(_Stopped):
            write()


def _cut_off_undated(drive, repo, monkeypatch, first=False):
    """An undated look whose answering write a stop cut off after its record: after its indexed pending revision or,
    as in the delivery's witness, as its first revision, so that no index row of it exists at all."""
    look = {"record_id": review_ledger.new_record_id(), "state": "pending", "surface": "preflight", "rows": [],
            "subject": {"root": str(repo)}, "verdict": {"aggregate": "NOT_PERFORMED"}}
    answer = {"state": "settled", "verdict": {"aggregate": "PASS"}}
    if first:
        _stopped(monkeypatch, lambda: review_ledger.write_record(drive, {**look, **answer}))
    else:
        review_ledger.write_record(drive, look)
        _stopped(monkeypatch, lambda: review_ledger.revise_record(drive, look["record_id"], lambda row: {**row, **answer}))
    return look["record_id"]


def _replay(drive, rid, replay):
    """The look's next write: a same-revision retry, a rejoin finding it settled, a free replay (its reference
    collected again, a same-subject reuse) or a later revision."""
    record = review_ledger.load_record(drive, rid)
    if replay == "same_revision_retry":
        review_ledger.write_record(drive, record)
    elif replay == "settled_rejoin":
        review_ledger.settle_from_collected(drive, rid, [])
    elif replay == "free_replay":
        replay_look_head(drive, record)
    else:
        review_ledger.revise_record(drive, rid, lambda row: {**row, "brief": {
            **(row.get("brief") or {}), "dispute_input": {"previous_records": [], "gaps": []}}})


def _unlistable(drive):
    """``os.scandir`` refusing the ledger folder, as a permission or I/O error would; other folders list as usual."""
    scandir, folder = os.scandir, os.fspath(review_ledger.ledger_dir(drive))

    def listing(path="."):
        if not isinstance(path, int) and os.fspath(path) == folder:
            raise PermissionError(13, "listing refused", folder)
        return scandir(path)
    return listing


@pytest.mark.parametrize("replay", ["same_revision_retry", "settled_rejoin", "free_replay", "later_revision"])
def test_a_cut_off_undated_answer_takes_only_a_checkout_without_a_known_look_once_its_stop_is_proven(
        tmp_path, monkeypatch, replay):
    """An undated look's answer was saved, then a stop cut off its head and index row: it opened by its id while the
    status read no look, and each next write skipped it as already answered. Where its checkout holds no look on
    complete history, its pending revision as the newest hot row (no row at all for a first revision) with no
    rotation since proves that stop: the look is placed, its freshness unknown, and a rejoin of the placed look lists
    no segment and reads no index row. Existing, newer and unknown heads stay exactly, a missing pointer on incomplete
    history stays unknown. A rotation, listing failure or full hot-index read leaves an unproven head unknown;
    a visible settled hot row still proves prior indexing."""
    writes, write = [], review_ledger.write_text_atomic
    monkeypatch.setattr(review_ledger, "write_text_atomic",
                        lambda path, *args, **kwargs: (writes.append(path.name), write(path, *args, **kwargs))[1])
    for case in ("after_pending", "witness"):  # the witness: an answered first revision with no index row at all
        drive, repo = _drive(tmp_path / case), _checkout(tmp_path / case, "repo")
        key = make_repo_key(repo)
        rid = _cut_off_undated(drive, repo, monkeypatch, first=case == "witness")
        assert review_ledger.load_record(drive, rid)["verdict"]["aggregate"] == "PASS", "the answer opens by its id"
        assert review_ledger.latest_preflight_record(drive, repo_key=key) is None, "while the status reads no look"
        writes.clear()
        _replay(drive, rid, replay)
        assert review_ledger.PREFLIGHT_HEADS_NAME in writes, (case, writes)
        for checkout in (key, ""):
            assert review_ledger.latest_preflight_record(drive, repo_key=checkout)["record_id"] == rid, case
        projection = build_review_projection(drive, repo_dir=repo)
        assert (projection["preflight"]["record_id"], projection["effective_status"]) == (rid, "unknown")
        assert projection["preflight"]["freshness_gap"] == "preflight input time not recorded", "a bound, not a capture"
        reads = []
        with monkeypatch.context() as patch:  # the placed look's rejoin needs neither the listing nor the hot index
            patch.setattr(review_ledger, "iter_jsonl_objects", lambda *args, **kwargs: reads.append(args) or iter(()))
            patch.setattr(review_ledger, "_index_segments", lambda *args, **kwargs: reads.append(args) or [])
            writes.clear()
            review_ledger.write_record(drive, review_ledger.load_record(drive, rid))
            assert writes == [], "a placed look writes nothing more"
            _replay(drive, rid, replay)
        assert reads == [] and review_ledger.PREFLIGHT_HEADS_NAME not in writes, (case, reads, writes)

    for case in ("newer", "older", "unknown", "incomplete", "rotated", "unlistable", "full_hot",
                 "indexed", "indexed_rotated", "indexed_unlistable"):
        drive, repo = _drive(tmp_path / case), _checkout(tmp_path / case, "repo")
        if case == "incomplete":  # an archive the first heads could not order: a missing pointer is unknown
            review_ledger.ledger_dir(drive, create=True).joinpath("index.20260101T000000.jsonl").write_text("", encoding="utf-8")
        if case.startswith("indexed"):  # answered and indexed whole while its folder was away, then a later revision stopped
            shutil.rmtree(repo)
            rid = _undated(drive, repo)["record_id"]
            repo = _checkout(tmp_path / case, "repo")
            _stopped(monkeypatch, lambda: review_ledger.revise_record(drive, rid, lambda row: {**row, "brief": {"note": "later"}}))
        else:
            rid = _cut_off_undated(drive, repo, monkeypatch)
        if case == "newer":  # its input captured after the cut-off answer was written
            head = _look(drive, repo)
        elif case == "older":  # captured before that answer, answered after it: an existing head, not provably newer
            head = _captured(drive, repo, "2026-01-01T00:00:00+00:00")
        elif case == "unknown":  # two looks without input times: which read the newest input is not established
            for _ in range(2):
                _undated(drive, repo)
        if case.endswith("rotated") or case == "unlistable":  # a rotation may hide a row not still hot
            (review_ledger.ledger_dir(drive) / f"index.{review_ledger._stamp()}.jsonl").write_text("", encoding="utf-8")
        heads = drive.joinpath(*_HEADS).read_bytes()
        writes.clear()
        with monkeypatch.context() as patch:
            if case.endswith("unlistable"):
                patch.setattr(os, "scandir", _unlistable(drive))
            elif case == "full_hot":  # the pending row already fills this bounded read
                patch.setattr(review_ledger, "INDEX_MAX_BYTES", 1)
            _replay(drive, rid, replay)
        key = make_repo_key(repo)
        if case in ("rotated", "unlistable", "full_hot"):
            if case == "unlistable" and replay == "later_revision":
                saved = review_ledger.load_record(drive, rid)
                assert (saved["revision"], saved["brief"]["dispute_input"]) == (3, {"previous_records": [], "gaps": []})
                hot = review_ledger.recent_records(drive, hot_only=True, surface="preflight")
                assert [(row["revision"], row["state"]) for row in hot if row["record_id"] == rid] == [(3, "settled")]
                _replay(drive, rid, "free_replay")  # this metadata row cannot prove the original head write
            _assert_rotated_answer_unknown(drive, repo, rid, writes, replay, monkeypatch)
            continue
        assert review_ledger.PREFLIGHT_HEADS_NAME not in writes and drive.joinpath(*_HEADS).read_bytes() == heads, case
        if case in ("newer", "older"):
            assert review_ledger.latest_preflight_record(drive, repo_key=key)["record_id"] == head, case
        elif case in ("unknown", "incomplete"):  # the checkout, and on incomplete history the any-checkout head too
            for checkout in (key, "") if case == "incomplete" else (key,):
                with pytest.raises(ValueError, match="not established" if case == "unknown" else "incomplete"):
                    review_ledger.latest_preflight_record(drive, repo_key=checkout)
        else:  # the answer was indexed while its checkout was away; the settled row still proves it
            assert review_ledger.latest_preflight_record(drive, repo_key=key) is None, case


def _assert_rotated_answer_unknown(drive, repo, rid, writes, replay, monkeypatch):
    """A cut-off undated answer a rotation may have archived: its checkout and the any-checkout head read unknown with
    no pointer, on every status reader; its next writes read neither the listing nor the hot index and write nothing;
    a later look whose input was captured after it settles both heads as usual, and an edit marks that look stale."""
    key = make_repo_key(repo)
    assert review_ledger.PREFLIGHT_HEADS_NAME in writes, writes
    assert review_ledger.load_record(drive, rid)["verdict"]["aggregate"] == "PASS", "the answer still opens by its id"
    saved = json.loads(drive.joinpath(*_HEADS).read_text(encoding="utf-8"))
    assert saved["heads"] == {} and set(saved["unordered"]) == {key, ""} and saved["complete"] is True, saved
    for checkout in (key, ""):
        with pytest.raises(ValueError, match="not established"):
            review_ledger.latest_preflight_record(drive, repo_key=checkout)
    projection = build_review_projection(drive, repo_dir=repo)
    assert projection["effective_status"] == "unknown" and "not established" in projection["preflight"]["unreadable"]
    heads, reads = drive.joinpath(*_HEADS).read_bytes(), []
    with monkeypatch.context() as patch:
        patch.setattr(review_ledger, "iter_jsonl_objects", lambda *args, **kwargs: reads.append(args) or iter(()))
        patch.setattr(review_ledger, "_index_segments", lambda *args, **kwargs: reads.append(args) or [])
        writes.clear()
        _replay(drive, rid, replay)
    assert reads == [] and review_ledger.PREFLIGHT_HEADS_NAME not in writes, (reads, writes)
    assert drive.joinpath(*_HEADS).read_bytes() == heads
    newer = _look(drive, repo)  # its input captured after the answer was written
    for checkout in (key, ""):
        assert review_ledger.latest_preflight_record(drive, repo_key=checkout)["record_id"] == newer
    assert build_review_projection(drive, repo_dir=repo)["preflight"]["record_id"] == newer


def test_the_marker_of_a_real_look_survives_the_look_leaving_the_hot_window(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for eviction in _EVICTIONS:
        tmp_path = next(case_paths)
        with subtests.test(eviction=eviction), monkeypatch.context() as monkeypatch:
            drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
            _reviewed(drive, repo)
            look_id = _look(drive, repo)
            _edit(drive, repo, "task-a")
            _assert_stale(drive, repo, look_id, "task-a")

            _evict(eviction, drive, tmp_path, monkeypatch)

            assert not _in_hot_window(drive, look_id), "the scenario: the old bounded read no longer shows the look"
            assert review_ledger.load_record(drive, look_id)["surface"] == "preflight", "its source record is kept"
            _assert_stale(drive, repo, look_id, "task-a")
            # A later mutation keeps the first one's attribution: the marker names the edit that staled the look.
            _edit(drive, repo, "task-b")
            _assert_stale(drive, repo, look_id, "task-a")


def test_the_first_mutation_after_the_look_left_the_hot_window_marks_it_stale(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for eviction in _EVICTIONS:
        tmp_path = next(case_paths)
        with subtests.test(eviction=eviction), monkeypatch.context() as monkeypatch:
            drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
            _reviewed(drive, repo)
            look_id = _look(drive, repo)
            _evict(eviction, drive, tmp_path, monkeypatch)
            assert not _in_hot_window(drive, look_id)
            _assert_marker_retired(drive, repo, look_id)  # still the checkout's look, and nothing has moved since it

            _edit(drive, repo, "task-a")

            state = load_state(drive)
            assert (state.last_stale_task_id, state.last_stale_repo_key) == ("task-a", make_repo_key(repo))
            _assert_stale(drive, repo, look_id, "task-a")


def test_a_newer_look_retires_the_marker_even_once_it_left_the_hot_window(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for eviction in _EVICTIONS:
        tmp_path = next(case_paths)
        with subtests.test(eviction=eviction), monkeypatch.context() as monkeypatch:
            drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
            _reviewed(drive, repo)
            _look(drive, repo)
            _edit(drive, repo, "task-a")
            newer = _look(drive, repo)  # the author looks again after the edit
            _assert_marker_retired(drive, repo, newer)

            _evict(eviction, drive, tmp_path, monkeypatch)

            assert not _in_hot_window(drive, newer)
            _assert_marker_retired(drive, repo, newer)  # the older marker stays retired: it never resurfaces as current
            assert load_state(drive).last_stale_task_id == "task-a", "the retired marker itself stays in the file"
            _edit(drive, repo, "task-b")  # the first mutation after the newer look stales it, naming its editor
            _assert_stale(drive, repo, newer, "task-b")


def test_a_marker_no_look_precedes_stays_archived_while_looks_come_and_leave(tmp_path, monkeypatch):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _reviewed(drive, repo)
    state = load_state(drive)
    state.last_stale_from_edit_ts = "2026-09-20T00:00:00+00:00"
    state.last_stale_reason = "run_command mutated the worktree; advisory freshness invalidated."
    state.last_stale_repo_key = make_repo_key(repo)
    save_state(drive, state)

    for situation in ("no look of this checkout", "a look after the marker, evicted", "rotated away"):
        panel, context, projection = _surfaces(drive, repo)
        assert panel["stale_reason"] == panel["stale_ts"] == panel["stale_task_id"] == "", situation
        assert "stale_marker=" not in context and "advisory freshness" not in context, situation
        assert projection["stale_from_edit"] is False and projection["stale_reason"] is None, situation
        assert load_state(drive).last_stale_from_edit_ts == "2026-09-20T00:00:00+00:00", "history stays in the file"
        if situation == "no look of this checkout":
            _evict("newer_foreign_looks", drive, tmp_path, monkeypatch)
            _look(drive, repo)
            _evict("newer_foreign_looks", drive, tmp_path, monkeypatch)
        else:
            _evict("hot_index_rotation", drive, tmp_path, monkeypatch)


def test_per_checkout_scope_holds_after_eviction(tmp_path, monkeypatch):
    drive, one, two = _drive(tmp_path), _checkout(tmp_path, "one"), _checkout(tmp_path, "two")
    _reviewed(drive, one)
    _reviewed(drive, two)
    look_one, look_two = _look(drive, one), _look(drive, two)
    _edit(drive, one, "task-a")
    _evict("newer_foreign_looks", drive, tmp_path, monkeypatch)

    _assert_stale(drive, one, look_one, "task-a")
    _assert_marker_retired(drive, two, look_two)  # the marker scoped to one checkout never stales another

    # A mutation of no single checkout stales every look before it — but not a look taken after it.
    update_state(drive, lambda state: state.on_successful_commit(repo_key=make_repo_key(one)))
    invalidate_advisory_after_mutation(drive, mutation_root=None, changed_paths=[], source_tool="run_shell",
                                       mutating_task_id="task-c")
    look_two_again = _look(drive, two)
    _evict("hot_index_rotation", drive, tmp_path, monkeypatch)

    panel, context, projection = _surfaces(drive, one)
    assert "run_shell mutated the worktree" in panel["stale_reason"] and panel["stale_repo_key"] == ""
    assert "applies to every checkout" in context and projection["preflight"]["record_id"] == look_one
    assert projection["stale_from_edit"] is True
    _assert_marker_retired(drive, two, look_two_again)


@pytest.mark.parametrize("unreadable", ["look_record", "checkout_heads"])
def test_an_unreadable_look_is_named_and_never_read_as_no_look(tmp_path, unreadable):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _reviewed(drive, repo)
    look_id = _look(drive, repo)
    _edit(drive, repo, "task-a")
    target = review_ledger.record_path(drive, look_id) if unreadable == "look_record" else drive.joinpath(*_HEADS)
    original = target.read_bytes()
    target.write_text("{not json", encoding="utf-8")

    panel, context, projection = _surfaces(drive, repo)

    # A read error hides nothing: the marker still shows, and the gap is named beside it.
    assert "edit_text mutated the worktree" in panel["stale_reason"] and panel["stale_task_id"] == "task-a"
    assert "ValueError" in panel["preflight_unreadable"]
    assert "stale_marker=" in context and "preflight_unreadable=ValueError" in context, context
    assert (projection["stale_from_edit"], projection["effective_status"]) == (True, "unknown")
    assert "ValueError" in projection["preflight"]["unreadable"] and projection["stale_task_id"] == "task-a"

    # A mutation while the look cannot be read is still recorded, never dropped as "no look" ...
    update_state(drive, lambda state: state.on_successful_commit(repo_key=make_repo_key(repo)))
    _edit(drive, repo, "task-b")
    assert load_state(drive).last_stale_task_id == "task-b"
    # ... and is measured against the look once the look reads again.
    target.write_bytes(original)
    _assert_stale(drive, repo, look_id, "task-b")


def test_looks_from_before_the_heads_are_seeded_once_and_heads_follow_live_checkouts(tmp_path, monkeypatch):
    drive, repo, gone = _drive(tmp_path), _checkout(tmp_path, "repo"), _checkout(tmp_path, "gone")
    gone_key = make_repo_key(gone)
    _reviewed(drive, repo)
    look_id = _look(drive, repo)
    _look(drive, gone)
    _edit(drive, repo, "task-a")
    heads = drive.joinpath(*_HEADS)
    heads.unlink(missing_ok=True)  # a ledger written before checkout heads were kept
    _assert_stale(drive, repo, look_id, "task-a")  # read as before: the bounded hot-index window
    shutil.rmtree(gone)

    # The first ledger write seeds the heads from that window before its rotation archives the window.
    _evict("hot_index_rotation", drive, tmp_path, monkeypatch)
    _assert_stale(drive, repo, look_id, "task-a")
    _evict("newer_foreign_looks", drive, tmp_path, monkeypatch)
    _assert_stale(drive, repo, look_id, "task-a")

    kept = json.loads(heads.read_text(encoding="utf-8"))["heads"]
    assert kept[make_repo_key(repo)] == look_id and gone_key not in kept, "a removed checkout drops out"
    assert set(kept) == {"", *(make_repo_key(tmp_path / name) for name in
                               ("repo", "rotation-writer", "other-0", "other-1", "other-2"))}


@pytest.mark.parametrize("eviction", _EVICTIONS)
@pytest.mark.parametrize("heads_state", ["missing", "corrupt"])
def test_incomplete_head_import_never_erases_an_archived_modern_marker(tmp_path, monkeypatch, eviction, heads_state):
    """Upgrade/lost-heads paths cannot certify absence from a bounded miss."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _reviewed(drive, repo)
    look_id = _look(drive, repo)
    _edit(drive, repo, "task-a")
    _evict(eviction, drive, tmp_path, monkeypatch)
    heads = drive.joinpath(*_HEADS)
    if heads_state == "missing":
        heads.unlink()
    else:
        heads.write_text("{broken", encoding="utf-8")
    assert not _in_hot_window(drive, look_id)
    assert review_ledger.load_record(drive, look_id)["surface"] == "preflight"

    def unknown_surfaces():
        panel, context, projection = _surfaces(drive, repo)
        assert panel["stale_reason"] and panel["preflight_unreadable"]
        assert "stale_marker=" in context and "marker unverified" in context
        assert projection["effective_status"] == "unknown" and projection["stale_from_edit"]

    unknown_surfaces()
    _look(drive, _checkout(tmp_path, "new-writer"))
    unknown_surfaces()  # the next write cannot launder an incomplete import into absence
    if heads_state == "corrupt":
        assert heads.read_text(encoding="utf-8") == "{broken", "do not overwrite corrupt history"
    else:
        assert json.loads(heads.read_text())["complete"] is False
        newer = _look(drive, repo)
        _assert_marker_retired(drive, repo, newer)  # an actual new look resolves this checkout


def test_first_edit_after_incomplete_import_is_recorded_with_a_gap(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for eviction in _EVICTIONS:
        tmp_path = next(case_paths)
        with subtests.test(eviction=eviction), monkeypatch.context() as monkeypatch:
            drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
            _reviewed(drive, repo)
            _look(drive, repo)
            _evict(eviction, drive, tmp_path, monkeypatch)
            drive.joinpath(*_HEADS).unlink()
            _look(drive, _checkout(tmp_path, "new-writer"))
            _edit(drive, repo, "task-a")
            panel, context, projection = _surfaces(drive, repo)
            assert panel["stale_task_id"] == "task-a" and panel["preflight_unreadable"]
            assert "marker unverified" in context and projection["effective_status"] == "unknown"


def test_legacy_hot_index_parse_gap_cannot_certify_no_look(tmp_path):
    drive, repo, other = _drive(tmp_path), _checkout(tmp_path, "repo"), _checkout(tmp_path, "other")
    _reviewed(drive, repo)
    _look(drive, repo)
    _edit(drive, repo, "first-editor")
    other_look = _look(drive, other)
    drive.joinpath(*_HEADS).unlink()
    hot = review_ledger.index_path(drive)
    first, retained = hot.read_bytes().splitlines(keepends=True)
    assert json.loads(first)["surface"] == json.loads(retained)["surface"] == "preflight"
    assert not review_ledger.archived_segments_exist(drive)
    # A clean legacy index containing only a different checkout can establish absence.
    hot.write_bytes(retained)
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(repo)) is None
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(other))["record_id"] == other_look
    # The same readable subset with a lost row's parse gap cannot establish it.
    hot.write_bytes(b"{damaged row\n" + retained)
    panel, context, projection = _surfaces(drive, repo)
    assert projection["effective_status"] == "unknown", projection
    assert panel["stale_task_id"] == "first-editor" and "history incomplete" in panel["preflight_unreadable"]
    assert "marker unverified" in context
    with pytest.raises(ValueError, match="history incomplete"):
        review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(other))
    newer = _look(drive, repo)
    _assert_marker_retired(drive, repo, newer)
    assert json.loads(drive.joinpath(*_HEADS).read_text())["complete"] is False


def test_current_head_read_does_not_replay_the_index(tmp_path, monkeypatch):
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    look_id = _look(drive, repo)
    def no_replay(*args, **kwargs):
        raise AssertionError("current checkout lookup must not replay an index")
    monkeypatch.setattr(review_ledger, "recent_records", no_replay)
    monkeypatch.setattr(review_ledger, "archived_segments_exist", no_replay)
    assert review_ledger.latest_preflight_record(drive, repo_key=make_repo_key(repo))["record_id"] == look_id


def _unread(drive):
    """No checkout's look can be read until the returned call restores the heads."""
    heads = drive.joinpath(*_HEADS)
    saved = heads.read_bytes()
    heads.write_text("{broken", encoding="utf-8")
    return lambda: heads.write_bytes(saved)


@pytest.mark.parametrize("second_look", [False, True], ids=["edited-look", "look-after-the-edit"])
def test_edits_while_unread_keep_the_first_editor_after_whichever_look_reads(tmp_path, second_look):
    """A look, edit A, perhaps a second look retiring A, then B, C and D while no look can be read.
    Once it reads, the marker names the first edit after it, A or B, never a later one."""
    drive, repo = _drive(tmp_path), _checkout(tmp_path, "repo")
    _reviewed(drive, repo)
    look_id = _look(drive, repo)
    _edit(drive, repo, "task-a")
    if second_look:
        look_id = _look(drive, repo)
    restore = _unread(drive)
    for editor in ("task-b", "task-c", "task-d"):
        _edit(drive, repo, editor)
    restore()
    _assert_stale(drive, repo, look_id, "task-b" if second_look else "task-a")
    state = load_state(drive)
    held = state.earlier_stale_markers[make_repo_key(repo)]
    assert (held["task_id"], held["then"]["task_id"], state.last_stale_task_id) == ("task-a", "task-b", "task-d")
    assert held["then"]["dropped_through"], "C keeps its time, not its name"


def test_another_checkouts_edit_never_overwrites_the_markers_a_checkout_holds(tmp_path):
    drive, one, two = _drive(tmp_path), _checkout(tmp_path, "one"), _checkout(tmp_path, "two")
    _reviewed(drive, one)
    _reviewed(drive, two)
    look_one, look_two = _look(drive, one), _look(drive, two)
    _edit(drive, one, "one-first")
    restore = _unread(drive)
    for repo, editor in ((one, "one-second"), (two, "two-first"), (one, "one-third"), (two, "two-second")):
        _edit(drive, repo, editor)
    restore()
    _assert_stale(drive, one, look_one, "one-first")
    _assert_stale(drive, two, look_two, "two-first")


def test_a_dropped_marker_reads_as_a_gap_never_another_edits_name():
    """Past the two markers a checkout holds by name, an unread edit keeps only its time: a look it may
    have been the first after (its own time included) is stale with no editor and no edit's reason."""
    from ouroboros.review_state import AdvisoryReviewState

    state, at = AdvisoryReviewState(), lambda n: f"2026-12-01T00:00:00.{n:06d}+00:00"
    for n in (10, 20, 30, 40):  # while unread, each mutation's own time stands in for the look
        state.mark_look_stale(at(n), reason_ts=at(n), reason=f"edit {n}", stale_repo_key="r",
                              stale_task_id=f"task-{n}", unread_look=True)
    assert [state.stale_marker("r", at(n))["task_id"] for n in (5, 10, 15, 20, 35, 40)] == [
        "task-10", "task-10", "task-20", "task-20", "task-40", "task-40"]
    for look in (at(25), at(30)):  # task-30 was dropped: it, or nothing named, came first
        gap = state.stale_marker("r", look)
        assert (gap["ts"], gap["task_id"]) == (at(30), "") and gap["reason"] not in {
            f"edit {n}" for n in (10, 20, 30, 40)}, gap
    assert state.stale_marker("r", at(45)) == {}


def test_review_status_does_not_snapshot_the_calling_checkout_for_a_foreign_look(tmp_path, monkeypatch):
    from supervisor import update_candidate

    drive, caller, other = _drive(tmp_path), _checkout(tmp_path, "caller"), _checkout(tmp_path, "other")
    record = review_ledger.write_record(drive, {
        "record_id": review_ledger.new_record_id(), "surface": "preflight", "state": "settled",
        "subject": {"root": str(other), "tree_sha": "a" * 40, "capture_started_at": review_ledger.utc_now_iso()},
        "verdict": {"aggregate": "PASS"}, "rows": [],
    })
    monkeypatch.setattr(update_candidate, "worktree_snapshot_tree", lambda *a, **k: pytest.fail("foreign checkout compared"))
    result = build_review_projection(drive, repo_dir=caller, repo_key=make_repo_key(other))
    assert result["preflight"]["record_id"] == record["record_id"]
    assert result["effective_status"] == "unknown"
