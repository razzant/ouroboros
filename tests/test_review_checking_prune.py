"""The prune retires review checking copies only on positive evidence that their run ended.

Custody is a stub (``task_snapshot`` answers which runs executed in which copy); copies,
receipts, locks and deletions are real. Runs with unknown execution, failed captures and
their frozen views stay past retention; complete captures release their copies.
"""
from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path

import pytest

from ouroboros import delegate_custody_current as current
from ouroboros import review_checking as rc
from ouroboros import review_checking_prune as rp
from ouroboros import server_maintenance as sm
from ouroboros.delegate_custody import RunCustody
from ouroboros.utils import utc_now_iso
from tests.test_review_checkout_lifecycle import (
    EDIT, LOG, TASK, _boom, _frozen, _seat, _thread, _work, directory_source,
)

LATER = 400 * 86400  # past any retention period


def _custody(monkeypatch, *, running=(), settled=(), pending=(), unreadable=False, calls=None, started=None):
    """Runs that executed in ``running`` (not settled) or ``settled`` copies (started now, or at
    ``started``), and invocations pending for ``pending`` copies, whatever the task id."""
    runs = {f"run-{index}": RunCustody(run_id=f"run-{index}", execution_root=str(path), settled=False, terminal_state="", started_ts="")
            for index, path in enumerate(running)}
    runs.update({f"done-{index}": RunCustody(run_id=f"done-{index}", execution_root=str(path), settled=True, terminal_state="succeeded",
                                                  started_ts=started or utc_now_iso())
                 for index, path in enumerate(settled)})

    def snapshot(_root, task_id):
        if calls is not None:
            calls.append(task_id)
        return {"runs": dict(runs), "pending": [{"execution_root": str(path)} for path in pending]}

    monkeypatch.setattr(current, "unreadable", lambda _root: unreadable)
    monkeypatch.setattr(current, "task_snapshot", snapshot)


def test_only_positive_evidence_releases_a_copy(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    running, pending, done, unknown = (_seat(root, source, f"op-{name}")
                                       for name in ("running", "pending", "done", "unknown"))
    skill = _seat(root, source, "op-skill", task="api_skill_review")  # an owner that is never a live task
    skill_done = _seat(root, source, "op-skill-done", task="api_skill_review")
    _custody(monkeypatch, running=[running, skill], pending=[pending], settled=[done, skill_done])
    report = rp.prune_review_checkouts(root, set())
    assert running.is_dir() and pending.is_dir() and skill.is_dir() and unknown.is_dir() and not done.exists() and not skill_done.exists()
    assert (report["released"], report["errors"]) == (2, []) and report.get("rested") is None
    receipt = rc._receipt(root, TASK, "op-done")
    assert receipt["status"] == "retained"
    assert (Path(receipt["evidence_dir"]) / "files" / "check.py").read_bytes() == EDIT
    rp.prune_review_checkouts(root, set(), now=time.time() + LATER)  # a run that never started
    assert unknown.is_dir() and running.is_dir() and pending.is_dir() and skill.is_dir()


def test_custody_is_read_again_for_each_seat(tmp_path, monkeypatch):
    """A run registered after the pass began is seen when the pass reaches its seat."""
    root, source = _frozen(tmp_path)
    late = [_seat(root, source, f"op-{index}") for index in range(3)]
    calls = []
    _custody(monkeypatch, pending=late, calls=calls)
    rp.prune_review_checkouts(root, set())
    assert len(calls) == 3 and all(area.is_dir() for area in late)


def test_a_seat_a_worker_holds_is_skipped(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    done = _seat(root, source, "op-done")
    _custody(monkeypatch, settled=[done])
    with rc._seat_locked(done.parent):
        report = rp.prune_review_checkouts(root, set())
    assert report["busy"] == 1 and done.is_dir() and report.get("rested") is None
    assert rp.prune_review_checkouts(root, set())["released"] == 1 and not done.exists()


def test_custody_that_cannot_be_read_removes_nothing(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-done")
    _custody(monkeypatch, settled=[area], unreadable=True)
    report = rp.prune_review_checkouts(root, set(), views_since=time.time(), now=time.time() + LATER)
    assert report["skipped"] == "custody_unreadable" and report["rested"] is True and "views_done" not in report
    assert area.is_dir() and Path(source["view"]).is_dir()


def test_a_copy_an_older_host_kept_after_its_receipt_is_released(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-old")
    evidence = area.parent / "evidence"
    evidence.mkdir()
    older = {"status": "retained", "evidence_dir": str(evidence), "gaps": [], "area": str(area),
             "refresh_safe": False, "retention_reason": "writer_quiescence_unverified"}
    (evidence / "summary.json").write_text(json.dumps(older), encoding="utf-8")
    _custody(monkeypatch)
    assert rp.prune_review_checkouts(root, set())["released"] == 1 and not area.exists()
    assert json.loads((evidence / "summary.json").read_text(encoding="utf-8")) == older


def test_a_failed_capture_retries_and_keeps_unique_work_beyond_retention(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-failed")
    (area / rc.EVIDENCE_DIRNAME / "summary.json").write_bytes(b'{"test": "failed"}')
    _custody(monkeypatch, settled=[area])
    compare = rc._directory_delta
    monkeypatch.setattr(rc, "_directory_delta", _boom)
    assert rp.prune_review_checkouts(root, set())["capture_failed"] == 1 and area.is_dir()
    assert rp.prune_review_checkouts(root, set(), retention_days=7)["capture_failed"] == 1
    later = rp.prune_review_checkouts(root, set(), retention_days=7, now=time.time() + 8 * 86400)
    assert later["removed"] == 0 and area.is_dir()
    assert rc._receipt(root, TASK, "op-failed")["status"] == "capture_failed"
    assert len(list(area.parent.glob("evidence*"))) == 1, "identical failures reuse their retained generation"
    monkeypatch.setattr(rc, "_directory_delta", compare)
    assert rp.prune_review_checkouts(root, set())["released"] == 1
    receipt = rc._receipt(root, TASK, "op-failed")
    assert receipt["status"] == "retained" and not area.exists()
    assert (Path(receipt["evidence_dir"]) / "files" / "check.py").read_bytes() == EDIT


def test_leftovers_without_a_marker_expire_and_older_staging_goes_at_once(tmp_path, monkeypatch):
    seats = tmp_path / "data" / "state" / "review_checkouts" / "seats"
    bare, documented = seats / "bare", seats / "documented"
    for home in (bare, documented):
        (home / "area").mkdir(parents=True)
        (home / "area" / "big.bin").write_bytes(b"x" * 4096)
    (bare / ".next-0123").mkdir()  # an older body's first thread materialization: a pristine copy
    (documented / "evidence").mkdir()
    _custody(monkeypatch)
    rp.prune_review_checkouts(tmp_path / "data", set(), views_since=time.time())
    assert (bare / "area").is_dir() and not (bare / ".next-0123").exists() and (documented / "area").is_dir()
    rp.prune_review_checkouts(tmp_path / "data", set(), views_since=time.time(), now=time.time() + LATER)
    assert not (bare / "area").exists()
    assert (documented / "evidence").is_dir() and not (documented / "area").exists()


@pytest.mark.parametrize("torn", ["{torn", "[]"], ids=["not-json", "not-an-object"])
def test_a_marker_that_cannot_be_read_keeps_the_copy_and_every_view(tmp_path, monkeypatch, torn):
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-torn")
    (area.parent / "checking.json").write_text(torn, encoding="utf-8")
    finished = _seat(root, source, "op-done")
    _custody(monkeypatch, settled=[finished])
    report = rp.prune_review_checkouts(root, set(), views_since=time.time() + 1)
    assert area.is_dir() and report["errors"] and "views_done" not in report
    assert Path(source["view"]).is_dir()
    # Unknown original sources stay recoverable even after the retention period.
    later = rp.prune_review_checkouts(root, set(), views_since=time.time() + 1, now=time.time() + LATER)
    assert "views_done" not in later and area.is_dir() and Path(source["view"]).exists()
    assert later["errors"] and rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["errors"]


def test_a_thread_copy_lives_while_its_task_is_live(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _thread(root, source, "turn-1")
    _work(area)
    (area.parent / ".next-0123").mkdir()  # an interrupted refresh
    asked = []
    _custody(monkeypatch, settled=[area])
    rp.prune_review_checkouts(root, lambda: asked.append(True) or {TASK})
    assert area.is_dir() and asked == [True]
    rp.prune_review_checkouts(root, set())
    assert not area.exists() and not (area.parent / ".next-0123").exists()
    assert rc._receipt(root, TASK, "turn-1")["status"] == "retained"
    assert _thread(root, source, "turn-2") == area and (area / "check.py").read_bytes() == b"# candidate\n"


def test_a_turn_prepared_before_the_pass_keeps_its_copy(tmp_path, monkeypatch):
    """Turn 1 ended; turn 2 was prepared but has no receipt or custody yet: nothing proves it ended."""
    root, source = _frozen(tmp_path)
    area = _thread(root, source, "turn-1")
    turn_one_started = utc_now_iso()
    _work(area)
    assert rc.capture_seat_evidence(root, TASK, "turn-1")["status"] == "retained"
    time.sleep(0.01)
    assert _thread(root, source, "turn-2") == area
    (area / "turn-2.log").write_bytes(LOG)
    _custody(monkeypatch, settled=[area], started=turn_one_started)  # only turn 1's run, settled
    rp.prune_review_checkouts(root, set())
    assert (area / "turn-2.log").read_bytes() == LOG


def test_views_used_since_the_process_began_are_kept(tmp_path, monkeypatch):
    root, subject = tmp_path / "data", tmp_path / "subject"
    subject.mkdir()
    (subject / "a.txt").write_bytes(b"1")
    reused = directory_source(subject, root)
    done = _seat(root, reused, "op-reused-done")
    (subject / "a.txt").write_bytes(b"2")
    finished = directory_source(subject, root)
    gone = _seat(root, finished, "op-done")
    views = root / "state" / "review_checkouts" / "views"
    (views / ".discarded-x.1234").mkdir()
    _custody(monkeypatch, settled=[done, gone])
    rp.prune_review_checkouts(root, set())  # the periodic pass releases copies, never views
    assert not done.exists() and not gone.exists()
    since = time.time()
    time.sleep(0.05)
    os.utime(Path(reused["view"]))  # a new wave's freeze reused it after the process began
    report = rp.prune_review_checkouts(root, set(), views_since=since)
    assert report["views_done"] is True
    assert Path(reused["view"]).is_dir() and not Path(finished["view"]).exists()
    assert not (views / ".discarded-x.1234").exists() and (views.parent / rc.VIEWS_LOCK_NAME).exists()


def test_an_unnamed_view_goes_only_unused_and_past_retention(tmp_path, monkeypatch):
    root, subject = tmp_path / "data", tmp_path / "subject"
    subject.mkdir()
    (subject / "a.txt").write_bytes(b"1")
    inventory = Path(directory_source(subject, root)["view"])  # no seat names it
    _custody(monkeypatch)
    rp.prune_review_checkouts(root, set(), views_since=time.time() + LATER)
    assert inventory.is_dir()  # unused since the process began, but younger than the retention period
    rp.prune_review_checkouts(root, set(), views_since=time.time() + LATER, now=time.time() + LATER)
    assert not inventory.exists()


def test_the_views_pass_waits_for_a_freeze_holding_the_views_lock(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    gone = _seat(root, source, "op-done")
    _custody(monkeypatch, settled=[gone])
    views = root / "state" / "review_checkouts" / "views"
    with rc._seat_locked(views.parent, name=rc.VIEWS_LOCK_NAME):
        busy = rp.prune_review_checkouts(root, set(), views_since=time.time() + 1)
    assert busy["skipped"] == "views_busy" and "views_done" not in busy and Path(source["view"]).is_dir()
    assert rp.prune_review_checkouts(root, set(), views_since=time.time() + 1)["views_done"] is True
    assert not Path(source["view"]).exists()


def test_a_reuse_touches_the_view(tmp_path):
    root, subject = tmp_path / "data", tmp_path / "subject"
    subject.mkdir()
    (subject / "a.txt").write_bytes(b"1")
    view = Path(directory_source(subject, root)["view"])
    os.utime(view, (1, 1))
    assert directory_source(subject, root)["view"] == str(view)
    assert view.stat().st_mtime > time.time() - 60


def test_stop_ends_the_pass_before_the_next_seat(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    done = _seat(root, source, "op-done")
    _custody(monkeypatch, settled=[done])
    report = rp.prune_review_checkouts(root, set(), views_since=time.time() + 1, stop=lambda: True)
    assert report["skipped"] == "stopped" and report["rested"] is True and done.is_dir() and Path(source["view"]).is_dir()


def test_the_periodic_pass_reads_only_seats_that_still_hold_a_copy(tmp_path, monkeypatch):
    """Released seats keep their evidence; a pass every ten minutes must not reread them all, nor their markers,
    a Skills-page seat included, while a seat that still holds its copy is read."""
    root, source = _frozen(tmp_path)
    _seat(root, source, "op-done")
    _seat(root, source, "op-skill", task="api_skill_review")
    assert rc.terminal_seat_evidence(root, TASK, "op-done", {"summary": {"state": "succeeded"}})["status"] == "retained"
    assert rc.terminal_seat_evidence(root, "api_skill_review", "op-skill", {"summary": {"state": "succeeded"}})["status"] == "retained"
    read, markers = [], []
    real, real_text = rp._view_containers, Path.read_text
    monkeypatch.setattr(rp, "_view_containers", lambda *args: read.append(True) or real(*args))
    monkeypatch.setattr(Path, "read_text", lambda self, *args, **kwargs: (
        markers.append(self.parent.name) if self.name == "checking.json" else None) or real_text(self, *args, **kwargs))
    _custody(monkeypatch)
    for _ in range(3):
        rp.prune_review_checkouts(root, set())
    assert read == [] and markers == [], "released seats cost no read"
    held = _seat(root, source, "op-open").parent  # a copy still held
    rp.prune_review_checkouts(root, set())
    assert markers and set(markers) == {held.name}, "a seat that holds its copy is read"
    before = len(read)
    rp.prune_review_checkouts(root, set(), views_since=time.time())
    assert len(read) - before == 3, "the views pass reads every seat"


def test_stray_files_never_block_the_views_pass(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    done = _seat(root, source, "op-done")
    views = root / "state" / "review_checkouts" / "views"
    for folder in (done.parent.parent, views):
        (folder / ".DS_Store").write_bytes(b"finder")
    _custody(monkeypatch, settled=[done])
    report = rp.prune_review_checkouts(root, set(), views_since=time.time() + 1, now=time.time() + LATER)
    assert report["views_done"] is True and report["errors"] == [] and not Path(source["view"]).exists()
    assert (views / ".DS_Store").read_bytes() == b"finder" and not list(views.glob(".discarded-*"))


def test_a_busy_seat_defers_the_views_pass(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    busy = _seat(root, source, "op-busy")
    _custody(monkeypatch, settled=[busy])
    with rc._seat_locked(busy.parent):  # a worker preparing or capturing it
        report = rp.prune_review_checkouts(root, set(), views_since=time.time() + 1)
    assert report["busy"] == 1 and report["skipped"] == "views_busy" and report.get("rested") is None and "views_done" not in report
    assert busy.is_dir() and Path(source["view"]).is_dir()
    assert rp.prune_review_checkouts(root, set(), views_since=time.time() + 1)["views_done"] is True
    assert not busy.exists() and not Path(source["view"]).exists()


def test_a_settled_run_whose_capture_saves_nothing_keeps_its_copy(tmp_path, monkeypatch):
    """A full volume: the capture writes no receipt, and an old marker is no reason to delete the work."""
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-old")
    _custody(monkeypatch, settled=[area])
    real = rc.atomic_write_json
    with monkeypatch.context() as patch:
        patch.setattr(rc, "atomic_write_json", lambda path, *args, **kwargs: _boom() if Path(
            path).name == "summary.json" else real(path, *args, **kwargs))
        report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert report["capture_failed"] == 1 and (area / "check.py").read_bytes() == EDIT
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()


def test_a_reused_failed_copy_is_not_released_on_its_previous_run(tmp_path, monkeypatch):
    """A re-dispatch reuses the copy its failed capture kept; until the new run registers,
    custody shows only the previous run, which proves nothing about this use."""
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-1")
    previous_run = utc_now_iso()
    with monkeypatch.context() as patch:
        patch.setattr(rc, "_directory_delta", _boom)
        assert rc.capture_seat_evidence(root, TASK, "op-1")["status"] == "capture_failed"
    time.sleep(0.01)
    assert Path(rc.prepare_seat_area(root, TASK, "op-1", source)) == area
    _custody(monkeypatch, settled=[area], started=previous_run)
    rp.prune_review_checkouts(root, set())
    assert (area / "check.py").read_bytes() == EDIT


def test_a_failed_capture_stays_recoverable_after_the_data_root_moves(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-failed")
    monkeypatch.setattr(rc, "_directory_delta", _boom)
    assert rc.capture_seat_evidence(root, TASK, "op-failed")["status"] == "capture_failed"
    moved = tmp_path / "bigger-disk"
    root.rename(moved)  # the receipt's stored evidence_dir now names nothing
    area = moved / area.relative_to(root)
    _custody(monkeypatch, settled=[area])
    assert rp.prune_review_checkouts(moved, set(), now=time.time() + LATER)["removed"] == 0 and area.is_dir()
    assert (area / "check.py").read_bytes() == EDIT


def test_an_old_copy_whose_capture_fails_keeps_its_unique_bytes(tmp_path, monkeypatch):
    """Neither the materialization age nor the failure's age expires uncaptured work."""
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-old")
    _custody(monkeypatch, settled=[area])
    real = rp._last_use
    monkeypatch.setattr(rp, "_last_use", lambda path: 0.0 if path.name == "checking.json" else real(path))
    monkeypatch.setattr(rc, "_directory_delta", _boom)
    assert rp.prune_review_checkouts(root, set(), retention_days=7)["capture_failed"] == 1 and area.is_dir()
    rp.prune_review_checkouts(root, set(), retention_days=7, now=time.time() + 8 * 86400)
    assert (area / "check.py").read_bytes() == EDIT


def test_a_failing_ownership_read_keeps_every_view_its_seat_names(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _thread(root, source, "turn-1")
    (tmp_path / "subject" / "check.py").write_bytes(b"# another wave\n")
    other = directory_source(tmp_path / "subject", root)
    done = _seat(root, other, "op-done")
    _custody(monkeypatch, settled=[done])
    monkeypatch.setattr(rp, "_last_use", lambda _path: 0.0)  # every marker and view looks long unused

    def unreadable():
        raise ValueError("live ownership unreadable")

    report = rp.prune_review_checkouts(root, unreadable, views_since=time.time() + 1)
    assert report["errors"] and area.is_dir() and Path(source["view"]).is_dir()
    # Its views are known, so it holds back only those: the finished wave's view still goes.
    assert report["views_done"] is True and not done.exists() and not Path(other["view"]).exists()


def test_a_refresh_staging_left_behind_goes_in_the_periodic_pass(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _thread(root, source, "turn-1")
    staging = area.parent.parent / f".next-{area.parent.name}.0123"
    staging.mkdir()
    (staging / "big.bin").write_bytes(b"x" * 4096)
    _custody(monkeypatch)
    with rc._seat_locked(area.parent):  # a refresh building it right now
        rp.prune_review_checkouts(root, {TASK})
    assert staging.is_dir()
    rp.prune_review_checkouts(root, {TASK})
    assert not staging.exists() and area.is_dir()


def test_a_second_concurrent_pass_skips(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-done")
    _custody(monkeypatch, settled=[area])
    with rp._PASS_LOCK:
        skipped = rp.prune_review_checkouts(root, set())
        assert skipped["skipped"] == "pass_in_progress" and skipped["rested"] is True
    assert area.is_dir()


def test_repeated_folder_reviews_leave_only_evidence(tmp_path, monkeypatch):
    """The 2026-10-16 class: 14 acceptance waves of two writable seats over a working folder
    left 14 folder views and 28 copies. The folder is now read in place: no wave copies it,
    and each seat keeps only what it publishes."""
    root, subject = tmp_path / "data", tmp_path / "subject"
    subject.mkdir()
    (subject / "model.bin").write_bytes(os.urandom(2 * 1024 * 1024))
    for wave in range(14):
        (subject / "notes.txt").write_text(f"wave {wave}", encoding="utf-8")
        source = rc.freeze_checking_source(subject, data_root=root)
        for seat in (f"op-{wave}-a", f"op-{wave}-b"):
            area = Path(rc.prepare_seat_area(root, TASK, seat, source))
            (area / rc.EVIDENCE_DIRNAME).mkdir()
            (area / rc.EVIDENCE_DIRNAME / "verdict.log").write_bytes(LOG)
            receipt = rc.terminal_seat_evidence(root, TASK, seat, {"summary": {"state": "succeeded"}})
            assert receipt["status"] == "retained" and not area.exists()
    checkouts = root / "state" / "review_checkouts"
    assert not (checkouts / "views").exists()
    assert sum(path.stat().st_size for path in checkouts.rglob("*") if path.is_file()) < 1024 * 1024

def test_the_custody_pass_runs_the_prune_and_owes_views_until_done(monkeypatch, tmp_path):
    calls, answers = [], [{"skipped": "views_busy"}, {"views_done": True}, {}]
    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sm, "_REVIEW_VIEWS_OWED", [True])
    monkeypatch.setattr(sm, "_startup_live_task_ids", lambda _root, include_pending=False: {"task-live"})
    monkeypatch.setattr(rp, "prune_review_checkouts", lambda root, live, **kwargs: calls.append(
        (root, live(), kwargs["views_since"])) or answers.pop(0))
    for _pass in range(3):
        sm._prune_review_checkouts()
    assert calls == [(tmp_path, {"task-live"}, sm._PROCESS_STARTED)] * 2 + [(tmp_path, {"task-live"}, None)]
    assert "_prune_review_checkouts(stop_event=stop_event)" in inspect.getsource(sm._run_periodic_custody_sweep)


def test_unreadable_live_ownership_prunes_nothing(monkeypatch, tmp_path):
    def unreadable(_root, include_pending=False):
        raise ValueError("startup pending ownership is unreadable")

    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sm, "_startup_live_task_ids", unreadable)
    monkeypatch.setattr(rp, "prune_review_checkouts", lambda *_args, **_kwargs: pytest.fail("pruned blind"))
    sm._prune_review_checkouts()


@pytest.mark.parametrize('door', ['live_task', 'ended_task', 'skills_api'])
@pytest.mark.parametrize('window', ['unbounded', 'open', 'spent', 'recovered_spent', 'recovered_unknown'])
def test_continuation_copy_follows_an_available_continuation_door(tmp_path, monkeypatch, door, window):
    from tests.test_review_checkout_lifecycle import _seat as make_seat
    root, source = _frozen(tmp_path)
    task = 'api_skill_review' if door == 'skills_api' else TASK
    area = make_seat(root, source, 'stopped', task=task)
    rc.terminal_seat_evidence(root, task, 'stopped', {'summary': {'id':'run', 'state':'failed'}}, hold=True)
    marker_path = area.parent / 'checking.json'
    marker = json.loads(marker_path.read_text())
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    marker_path.write_text(json.dumps({**marker, 'created_at': (now - timedelta(seconds=180)).isoformat()}))
    start = (now - timedelta(seconds=120)).isoformat()
    _custody(monkeypatch, settled=[area], started=start)
    for entry in current.task_snapshot(root, task)['runs'].values():
        entry.max_seconds = {'unbounded': 0, 'open': 3600, 'spent': 60,
                             'recovered_spent': 3600, 'recovered_unknown': 60}[window]
        if window.startswith('recovered_'):
            # The request predates this copy, but custody was published after it was prepared.
            entry.window_started_at = (now - timedelta(seconds=7200)).isoformat() if window == 'recovered_spent' else ''
    result = rp.prune_review_checkouts(root, {task} if door == 'live_task' else set())
    retained = door != 'ended_task' and window not in ('spent', 'recovered_spent')
    assert result['released'] == (0 if retained else 1)
    assert area.exists() is retained


def test_an_expired_local_git_seat_whose_capture_failed_is_captured_and_released(tmp_path, monkeypatch):
    import subprocess

    from ouroboros import owner_keep, remote_workspace, task_source_store as tss, workspace_residual as wr

    repo, root = tmp_path / "author", tmp_path / "data"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    (repo / "f.txt").write_bytes(b"v0\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True, capture_output=True)
    source = rc.freeze_checking_source(repo, data_root=root, subject=rc.SUBJECT_INDEX)
    local, kept = _seat(root, source, "op-local"), _seat(root, source, "op-kept", task="task-kept")
    remote = Path(rc.prepare_seat_area(root, TASK, "op-remote", source, remote=True))
    _work(remote)
    _custody(monkeypatch, settled=[local, kept, remote])
    monkeypatch.setattr(rc, "_git_delta", _boom)
    monkeypatch.setattr(remote_workspace, "mirror_seat_result", _boom)  # the remote seat's return failed
    monkeypatch.setattr(owner_keep, "is_kept", lambda _root, task_id: task_id == "task-kept")
    prepared, real = [], wr.prepare_review_seat_release
    monkeypatch.setattr(wr, "prepare_review_seat_release", lambda *a, **k: (prepared.append(a[2]), real(*a, **k))[1])

    rp.prune_review_checkouts(root, set(), retention_days=7)  # inside the retention window every seat stays
    assert local.is_dir() and kept.is_dir() and remote.is_dir() and not prepared
    assert rc._receipt(root, TASK, "op-local")["status"] == "capture_failed"

    rp.prune_review_checkouts(root, set(), retention_days=7, now=time.time() + LATER)
    assert prepared == [local] and not local.exists()
    assert rc._receipt(root, TASK, "op-local")["auto_captured"] is True
    rows = [r["path"] for r in tss.list_sources(root, TASK, category="workspace_residual")]
    assert any(tss.get_source_bytes(root, TASK, r) == EDIT for r in rows if "/blobs/" in r)
    assert kept.is_dir()  # the owner's Keep
    assert remote.is_dir() and rc._receipt(root, TASK, "op-remote")["status"] == "capture_failed"
    assert rp.seat_capture_owed(root, type("Row", (), {"execution_root": str(remote)})())


def test_a_receipted_local_git_seat_saves_what_its_patch_rules_leave_out_before_it_goes(tmp_path, monkeypatch):
    """A local Git seat released on its own receipt: a non-ignored file the patch-transport rules exclude (here under
    ``.cache``) reaches the task's container first, at the run's end and in the prune pass alike."""
    import subprocess

    from ouroboros import task_source_store as tss

    repo, root = tmp_path / "author", tmp_path / "data"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    (repo / "f.txt").write_bytes(b"v0\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True, capture_output=True)
    source = rc.freeze_checking_source(repo, data_root=root, subject=rc.SUBJECT_INDEX)
    at_end, in_pass = _seat(root, source, "op-end"), _seat(root, source, "op-pass")
    for area, operation in ((at_end, "op-end"), (in_pass, "op-pass")):
        (area / ".cache").mkdir()
        (area / ".cache" / "model.bin").write_bytes(f"weights {operation}".encode("utf-8"))

    assert rc.capture_seat_evidence(root, TASK, "op-end")["status"] == "retained" and not at_end.exists()
    _custody(monkeypatch, settled=[in_pass])
    assert rp.prune_review_checkouts(root, set())["released"] == 1 and not in_pass.exists()
    blobs = [row["path"] for row in tss.list_sources(root, TASK, category="workspace_residual") if "/blobs/" in row["path"]]
    saved = {tss.get_source_bytes(root, TASK, rel) for rel in blobs}
    assert {b"weights op-end", b"weights op-pass"} <= saved, blobs


def test_a_receipted_local_git_seat_whose_named_gap_the_residual_capture_cannot_take_still_goes(tmp_path, monkeypatch):
    """A local Git seat whose own receipt names a gap (a populated gitlink folder) goes in the prune pass as at the
    run's end: the residual capture cannot take that folder, and the receipt already names it."""
    import subprocess

    repo, root = tmp_path / "author", tmp_path / "data"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    (repo / "f.txt").write_bytes(b"v0\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True, capture_output=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "update-index", "--add", "--cacheinfo", f"160000,{head},nested"], cwd=repo, check=True,
                   capture_output=True)
    source = rc.freeze_checking_source(repo, data_root=root, subject=rc.SUBJECT_INDEX)
    area = _seat(root, source, "op-pass")
    (area / "nested").mkdir(exist_ok=True)
    (area / "nested" / "probe.txt").write_bytes(b"nested reviewer output")
    _custody(monkeypatch, settled=[area])

    assert rp.prune_review_checkouts(root, set())["released"] == 1 and not area.exists()
    receipt = rc._receipt(root, TASK, "op-pass")
    assert receipt["status"] == "partial"
    assert receipt["gaps"] == [{"path": "nested", "reason": "nested_git_worktree_not_captured"}]


def _receipted_seat_with_cache_file(tmp_path, operation, *, gitlink, tracked=(), work=True):
    """A local Git seat whose reviewer wrote a non-ignored file the patch rules leave out (``.cache/``); with
    ``gitlink`` the subject also tracks a gitlink the reviewer populated, a gap the seat's own receipt names;
    ``tracked`` names further files the subject tracks (``component/old.txt`` makes ``component`` a folder);
    without ``work`` the reviewer wrote nothing else (no ``check.py``, no evidence folder)."""
    import subprocess

    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    repo, root = tmp_path / "author", tmp_path / "data"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        git(repo, *args)
    (repo / "f.txt").write_bytes(b"v0\n")
    for rel in tracked:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(b"baseline\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "init")
    if gitlink:
        git(repo, "update-index", "--add", "--cacheinfo", f"160000,{git(repo, 'rev-parse', 'HEAD')},nested")
    source = rc.freeze_checking_source(repo, data_root=root, subject=rc.SUBJECT_INDEX)
    area = _seat(root, source, operation) if work else Path(rc.prepare_seat_area(root, TASK, operation, source))
    if gitlink:
        (area / "nested").mkdir(exist_ok=True)
        (area / "nested" / "probe.txt").write_bytes(b"nested reviewer output")
    output = area / ".cache" / "calibration.bin"
    output.parent.mkdir()
    output.write_bytes(f"calibration {operation}".encode("utf-8"))
    return root, area, output.read_bytes()


def _saved_residual(root, wanted):
    from ouroboros import task_source_store as tss

    rows = tss.list_sources(root, TASK, category="workspace_residual")
    return any(tss.get_source_bytes(root, TASK, row["path"]) == wanted for row in rows if "/blobs/" in row["path"])


@pytest.mark.parametrize("release", ["terminal", "prune"])
def test_a_receipted_seat_saves_its_ordinary_files_beside_a_named_gap_before_it_goes(tmp_path, monkeypatch, release):
    """A gap the seat's own receipt names (a populated gitlink) does not stop the residual capture: the ordinary file
    beside it reaches the task's container, then the copy goes with the gap, at the run's end and in the prune pass."""
    operation = "op-" + release
    root, area, wanted = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=True)
    _custody(monkeypatch, settled=[area])
    if release == "terminal":
        rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
    else:
        assert rp.prune_review_checkouts(root, set())["released"] == 1
    receipt = rc._receipt(root, TASK, operation)
    assert receipt["status"] == "partial"
    assert receipt["gaps"] == [{"path": "nested", "reason": "nested_git_worktree_not_captured"}]
    assert _saved_residual(root, wanted) and not area.exists()

@pytest.mark.parametrize("release", ["terminal", "prune"])
def test_a_receipted_seat_whose_residual_the_container_refuses_now_stays_for_the_next_pass(tmp_path, monkeypatch,
                                                                                          release):
    """While another reader holds the task's container past its wait, the residual of a receipted seat cannot be
    saved: the copy stays with the file, and the next prune pass saves the file and releases the copy."""
    import contextlib

    from ouroboros import task_source_store as tss

    operation = "op-" + release
    root, area, wanted = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False)
    _custody(monkeypatch, settled=[area])
    seed = "source_handles/context_checkpoints/other.bin"
    tss.put_source(root, TASK, seed, b"another readable source", category="context_checkpoints", source_id="seed")
    with monkeypatch.context() as short_wait, contextlib.closing(tss.iter_source_chunks(root, TASK, seed)) as reader:
        short_wait.setattr(tss, "_remaining_timeout", lambda _deadline: 0.1)
        assert next(reader) == b"another readable source"
        if release == "terminal":
            rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
        else:
            assert rp.prune_review_checkouts(root, set())["kept"] == 1
    assert rc._receipt(root, TASK, operation)["status"] == "retained"
    assert area.is_dir() and (area / ".cache" / "calibration.bin").read_bytes() == wanted
    assert not _saved_residual(root, wanted)

    assert rp.prune_review_checkouts(root, set())["released"] == 1
    assert _saved_residual(root, wanted) and not area.exists()


def _finish(monkeypatch, root, area, operation, release):
    """End a settled seat's run (``terminal``) or let the prune pass find it (``prune``); its receipt."""
    _custody(monkeypatch, settled=[area])
    if release == "terminal":
        rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
    else:
        rp.prune_review_checkouts(root, set())
    return rc._receipt(root, TASK, operation)


@pytest.mark.parametrize("release", ["terminal", "prune"])
@pytest.mark.parametrize("tracked", [False, True], ids=["new", "tracked"])
def test_a_regular_file_the_receipt_names_only_for_its_name_is_saved_before_the_seat_goes(tmp_path, monkeypatch,
                                                                                         release, tracked):
    """A reviewer's report written to a regular file at the evidence folder's name: the receipt names it as a gap,
    yet the residual capture saves its bytes before the copy goes, at the run's end and in the prune pass."""
    operation = "op-" + release
    root, area, cache = _receipted_seat_with_cache_file(
        tmp_path, operation, gitlink=False, tracked=(rc.EVIDENCE_DIRNAME,) if tracked else (), work=False)
    wanted = b"test result from the project, cold 12.41 ms\n"
    (area / rc.EVIDENCE_DIRNAME).write_bytes(wanted)
    receipt = _finish(monkeypatch, root, area, operation, release)
    assert receipt["gaps"] == [{"path": rc.EVIDENCE_DIRNAME, "reason": "evidence_root_not_directory"}]
    assert _saved_residual(root, wanted) and _saved_residual(root, cache) and not area.exists()


@pytest.mark.parametrize("release", ["terminal", "prune"])
@pytest.mark.parametrize("shape", ["file_to_directory", "directory_to_file"])
def test_a_receipted_seat_whose_file_and_folder_swap_places_saves_its_sibling_and_goes(tmp_path, monkeypatch,
                                                                                      release, shape):
    """A tracked file replaced by a folder, or the reverse: the seat's own patch holds the change and its receipt
    names no gap, so the copy goes at once, after the ordinary file beside the replacement reaches the container."""
    operation = "op-" + release
    before = "component" if shape == "file_to_directory" else "component/old.txt"
    root, area, cache = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False, tracked=(before,))
    component = area / "component"
    if shape == "file_to_directory":
        component.unlink()
        component.mkdir()
        component = component / "new.txt"
    else:
        (component / "old.txt").unlink()
        component.rmdir()
    component.write_bytes(b"refactored component\n")
    receipt = _finish(monkeypatch, root, area, operation, release)
    assert receipt["status"] == "retained" and receipt["gaps"] == []
    assert _saved_residual(root, cache) and not area.exists()


@pytest.mark.parametrize("release", ["terminal", "prune"])
def test_a_seat_without_a_receipt_keeps_its_copy_when_its_residual_cannot_be_taken(tmp_path, monkeypatch, release):
    """A seat whose own capture failed has no receipt: at the run's end its copy stays, and past retention the prune
    pass's residual capture refuses a file replaced by a folder as a whole, so the copy and its files stay."""
    operation = "op-" + release
    root, area, cache = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False, tracked=("component",))
    (area / "component").unlink()
    (area / "component").mkdir()
    (area / "component" / "new.txt").write_bytes(b"refactored component\n")
    monkeypatch.setattr(rc, "_git_delta", _boom)
    _custody(monkeypatch, settled=[area])
    if release == "terminal":
        rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
    else:
        assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["kept"] == 1
    assert rc._receipt(root, TASK, operation)["status"] == "capture_failed"
    assert area.is_dir() and not _saved_residual(root, cache)


@pytest.mark.parametrize("release", ["terminal", "prune"])
@pytest.mark.parametrize("fault", ["stage_refused", "file_size_limit"])
def test_a_receipted_seat_whose_file_cannot_be_copied_now_stays_and_the_next_pass_saves_it(tmp_path, monkeypatch,
                                                                                          release, fault):
    """An opened file whose bytes cannot be copied to the private stage (a refused stage write, a file-size limit)
    is a failed write, not an entry the capture cannot take: the copy stays with both files, and the next pass, with
    the fault gone, saves both and releases the copy."""
    import contextlib
    import errno

    operation = "op-" + release
    root, area, cache = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False)
    large = area / ".cache" / "calibration.tsv"
    large.write_bytes(b"16\t193\t37.12378\n" * 150_000)
    wanted = large.read_bytes()
    with contextlib.ExitStack() as faults:
        if fault == "stage_refused":
            real_open = os.open

            def refuse_stage(name, flags, *args, **kwargs):
                if Path(name).parent.name.startswith("obo-residual-stage-") and flags & os.O_CREAT:
                    raise OSError(errno.ENOSPC, "no space left at the private stage")
                return real_open(name, flags, *args, **kwargs)

            faults.enter_context(monkeypatch.context()).setattr(os, "open", refuse_stage)
        else:
            resource = pytest.importorskip("resource")
            signal = pytest.importorskip("signal")
            if not hasattr(signal, "SIGXFSZ"):
                pytest.skip("no file-size limit signal on this platform")
            soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
            previous = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            faults.callback(signal.signal, signal.SIGXFSZ, previous)
            resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, hard))
            faults.callback(resource.setrlimit, resource.RLIMIT_FSIZE, (soft, hard))
        receipt = _finish(monkeypatch, root, area, operation, release)
    assert receipt["status"] == "retained" and receipt["gaps"] == []
    assert area.is_dir() and large.read_bytes() == wanted and not _saved_residual(root, wanted)

    assert rp.prune_review_checkouts(root, set())["released"] == 1
    assert _saved_residual(root, wanted) and _saved_residual(root, cache) and not area.exists()


@pytest.mark.parametrize("release", ["terminal", "prune"])
@pytest.mark.parametrize("named", [False, True, "evidence"], ids=["unnamed", "named", "held_as_evidence"])
def test_an_untracked_repository_the_receipt_does_not_name_keeps_the_seat(tmp_path, monkeypatch, release, named):
    """A reviewer's own repository under ``.cache/`` (the patch rules leave it out, so the seat's receipt does not see
    it): its commits are in no capture, so the copy stays with a ``nested_repository`` hold; the same repository named
    by the receipt's gaps goes with the copy, and so does one in the evidence folder, which the seat's own capture
    holds whole with its Git folder."""
    import subprocess

    def git(cwd, *args):
        return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    operation = "op-" + release
    root, area, cache = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False)
    nested = area / (rc.EVIDENCE_DIRNAME if named == "evidence" else ".cache") / "bisect-fixture"
    nested.mkdir(parents=True)
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        git(nested, *args)
    for value in (b"134.26\n", b"136.20\n"):
        (nested / "sample.tsv").write_bytes(value)
        git(nested, "add", "sample.tsv")
        git(nested, "commit", "-qm", "measure")
    tip = git(nested, "rev-parse", "HEAD")
    (nested / "measurement.txt").write_bytes(b"fixture result 12.73\n")
    if named is True:
        real_delta = rc._git_delta

        def naming_delta(area_, source, evidence, gaps, *args, **kwargs):
            delta = real_delta(area_, source, evidence, gaps, *args, **kwargs)
            gaps.append({"path": ".cache/bisect-fixture", "reason": "nested_git_worktree_not_captured"})
            return delta

        monkeypatch.setattr(rc, "_git_delta", naming_delta)
    _custody(monkeypatch, settled=[area])
    holds = []
    if release == "terminal":
        rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
    else:
        holds = rp.prune_review_checkouts(root, set())["holds"]
    receipt = rc._receipt(root, TASK, operation)
    assert receipt["status"] in ("retained", "partial")
    if named == "evidence":
        kept = Path(receipt["evidence_dir"]) / "files" / rc.EVIDENCE_DIRNAME / "bisect-fixture"
        assert (kept / "measurement.txt").read_bytes() == b"fixture result 12.73\n"
        assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=kept, capture_output=True, text=True).stdout.strip() == tip
    if named:
        assert not area.exists()
    else:
        assert area.is_dir() and git(nested, "rev-parse", "HEAD") == tip
        assert (nested / "measurement.txt").read_bytes() == b"fixture result 12.73\n"
        if release == "prune":
            assert "nested_repository" in json.dumps(holds)
