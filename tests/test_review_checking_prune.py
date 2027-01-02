"""The prune retires review checking copies only on positive evidence that nobody can use them any more.

Custody is a stub (``task_snapshot`` answers which runs executed in which copy); copies,
receipts, locks and deletions are real. While their task lives, runs with unknown execution,
failed captures and their frozen views stay past retention; complete captures release their
copies, and an ended task's copy goes once its only save reads back.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import errno
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

import pytest

from ouroboros import delegate_custody_current as current
from ouroboros import maintenance_jobs
from ouroboros import review_checking as rc
from ouroboros import review_checking_prune as rp
from ouroboros import review_continuation
from ouroboros import server_maintenance as sm
from ouroboros.delegate_custody import RunCustody
from ouroboros.utils import utc_now_iso
from tests import _worlds
from tests._review_checkout import _unreadable_summary
from tests._store_shared import seed_result
from tests.test_review_checkout_lifecycle import (
    EDIT, LOG, TASK, _boom, _frozen, _seat, _thread, _work, directory_source,
)

LATER = 400 * 86400  # past any retention period
OVER = lambda _task_id: False  # noqa: E731 -- the supervisor's probe: proven not live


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


@pytest.mark.parametrize("found, asked, goes", [("turn-1", "2026-01-01T00:00:00+00:00", False), ("turn-1", "", True),
                                                ("turn-2", "2026-01-01T00:00:00+00:00", True)],
                         ids=["the_turn_before", "a_copy_handed_on_in_place", "its_own_start"])
def test_a_run_found_late_proves_only_the_copy_it_worked_in(tmp_path, monkeypatch, found, asked, goes):
    """A read that finds the run of a lost start dates it by the finding (#5843). Turn 1's says nothing about the copy
    turn 2 took in the same folder before its own start was recorded; turn 2's own run ends that copy, and so does
    turn 1's where the copy itself passed to turn 2, for that run was asked for after the copy was made."""
    root, source = _frozen(tmp_path)
    area = _thread(root, source, "turn-1")
    _work(area)
    assert rc.capture_seat_evidence(root, TASK, "turn-1")["status"] == "retained"
    assert _thread(root, source, "turn-2") == area
    (area / "turn-2.log").write_bytes(LOG)
    _custody(monkeypatch, settled=[area])
    for run in current.task_snapshot(root, TASK)["runs"].values():
        run.window_started_at, run.request_event = "", {"operation_id": found, "ts": asked or utc_now_iso()}
    rp.prune_review_checkouts(root, set())
    assert area.exists() is not goes


@pytest.mark.parametrize("found, asked_after_copy, goes", [
    ("op-before", False, False), ("op-before", True, False), ("", True, False), ("op-holder", False, True),
], ids=["earlier_start", "start_in_original_copy", "unknown_operation", "holder"])
def test_a_one_shot_copy_handed_to_a_continuation_goes_by_its_holders_run(tmp_path, monkeypatch, found, asked_after_copy, goes):
    """A one-shot handover keeps the original birth timestamp: a late-found run needs the holder's identity,
    not just a start after the copy was made."""
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-before")
    rc.terminal_seat_evidence(root, TASK, "op-before", {"summary": {"id": "run", "state": "interrupted"}}, hold=True)
    review_continuation.transfer_checking_copy(root, TASK, "op-before", "op-holder")
    _custody(monkeypatch, settled=[area])
    for run in current.task_snapshot(root, TASK)["runs"].values():
        run.window_started_at, run.request_event = "", {
            "operation_id": found, "ts": utc_now_iso() if asked_after_copy else "2026-01-01T00:00:00+00:00"}
    rp.prune_review_checkouts(root, set())
    assert area.exists() is not goes


def test_a_handed_on_copy_waits_for_its_holders_own_run(tmp_path):
    """A predecessor's ordinary terminal STARTED row cannot prove the new holder has finished."""
    from ouroboros import delegate_custody as custody

    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-before")

    def start(operation):
        token = f"inv-{operation}"
        assert custody.record_start_requested(root, run_id="", task_id=TASK, root_task_id=TASK,
            invocation_id=token, idempotency_key=token, operation_id=operation, surface="scope_review",
            slot_id="scope_slot_1", execution_root=str(area), route="test")
        run = custody.RunCustody(run_id=f"run-{operation}", task_id=TASK, root_task_id=TASK,
            invocation_id=token, idempotency_key=token, execution_root=str(area), route_id="test")
        assert custody.record_started(root, run)
        return run.run_id

    def settle(run_id, state):
        assert custody.emit(root, custody.SETTLED, {"run_id": run_id, "task_id": TASK, "state": state})

    predecessor = start("op-before")
    settle(predecessor, "interrupted")
    rc.terminal_seat_evidence(root, TASK, "op-before",
                              {"summary": {"id": predecessor, "state": "interrupted"}}, hold=True)
    review_continuation.transfer_checking_copy(root, TASK, "op-before", "op-holder")
    assert current.task_snapshot(root, TASK)["runs"][predecessor].request_event["operation_id"] == "op-before"

    report = rp.prune_review_checkouts(root, {TASK})
    assert report["released"] == 0 and (area / "check.py").read_bytes() == EDIT
    assert rc._receipt(root, TASK, "op-holder") == {}

    successor = start("op-holder")
    assert rp.prune_review_checkouts(root, {TASK})["released"] == 0 and area.is_dir()
    (area / "check.py").write_bytes(b"# continued work\n")
    settle(successor, "succeeded")
    assert rp.prune_review_checkouts(root, {TASK})["released"] == 1 and not area.exists()
    receipt = rc._receipt(root, TASK, "op-holder")
    assert (Path(receipt["evidence_dir"]) / "files" / "check.py").read_bytes() == b"# continued work\n"


@pytest.mark.parametrize("layout", ["git", "folder"])
@pytest.mark.parametrize("successor_attempt", ["never_recorded", "retired_unsent"])
def test_a_handed_on_copy_whose_holder_never_starts_is_captured_when_its_task_ends(
        tmp_path, layout, successor_attempt):
    """If the continued reviewer never starts (never recorded, or recorded and then retired as unsent), its handed-on copy stays
    while the task lives and within retention, then is captured under the holder and removed once the task ends."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_engine_claims import retire_reserved_start
    from ouroboros.delegate_invocation import HANDOFF_UNSENT

    root, source = _candidate(tmp_path) if layout == "git" else _frozen(tmp_path)
    area = _seat(root, source, "op-before")
    if layout == "git":
        (area / "committed.txt").write_bytes(b"committed work\n")
        _git(area, "add", "committed.txt")
        _git(area, "commit", "-qm", "the reviewer's commit")
        (area / "f.txt").write_bytes(b"edited\n")
        (area / "note.txt").write_bytes(b"a new file\n")
        (area / "run.log").write_bytes(b"an ignored output\n")
    tip = _git(area, "rev-parse", "HEAD") if layout == "git" else ""

    pre_tok = "inv-op-before"
    assert custody.record_start_requested(
        root, run_id="", task_id=TASK, root_task_id=TASK, invocation_id=pre_tok, idempotency_key=pre_tok,
        operation_id="op-before", surface="scope_review", slot_id="scope_slot_1", execution_root=str(area),
        route="test", request={"prompt": "check", "access": "workspace_write"})
    predecessor = "run-op-before"
    assert custody.record_started(root, custody.RunCustody(
        run_id=predecessor, task_id=TASK, root_task_id=TASK, invocation_id=pre_tok, idempotency_key=pre_tok,
        execution_root=str(area), route_id="test"))
    assert custody.emit(root, custody.SETTLED, {"run_id": predecessor, "task_id": TASK, "state": "interrupted"})
    prior_receipt = rc.terminal_seat_evidence(
        root, TASK, "op-before", {"summary": {"id": predecessor, "state": "interrupted"}}, hold=True)
    assert prior_receipt["status"] == "retained" and area.is_dir()
    review_continuation.transfer_checking_copy(root, TASK, "op-before", "op-holder")
    assert current.task_snapshot(root, TASK)["runs"][predecessor].request_event["operation_id"] == "op-before"

    if successor_attempt == "retired_unsent":
        hold_tok = "inv-op-holder"
        req = {"invocation_id": hold_tok, "task_id": TASK, "slot_id": "scope_slot_1", "operation_id": "op-holder"}
        assert custody.record_start_requested(
            root, run_id="", root_task_id=TASK, idempotency_key=hold_tok, surface="scope_review",
            execution_root=str(area), route="test", handoff=HANDOFF_UNSENT,
            request={"prompt": "check", "access": "workspace_write"}, **req)
        pending = rp.prune_review_checkouts(root, {TASK}, now=time.time() + LATER)
        assert (pending["released"], _held(pending)) == (0, ["run_open"]) and area.is_dir()
        assert retire_reserved_start(root, req)
        assert custody.invocation_record(root, hold_tok)["state"] == "failed_definite"

    live = rp.prune_review_checkouts(root, {TASK}, now=time.time() + LATER)
    assert (live["released"], _held(live)) == (0, ["capture_unproven"]) and area.is_dir()
    assert rc._receipt(root, TASK, "op-holder") == {}

    seed_result(root, TASK, {"status": "completed"})
    young = rp.prune_review_checkouts(root, set())
    assert (young["released"], _held(young)) == (0, ["younger_than_retention"]) and area.is_dir()
    assert rc._receipt(root, TASK, "op-holder") == {}

    done = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (done["released"], done["errors"]) == (1, []) and not area.exists()
    receipt = rc._receipt(root, TASK, "op-holder")
    assert receipt["status"] == "retained"
    if layout == "git":
        assert receipt.get("auto_captured") is True
        files, ignored, bundle = _saved(root, receipt)
        assert files["f.txt"] == b"edited\n" and files["note.txt"] == b"a new file\n"
        assert files["check.py"] == EDIT and files[f"{rc.EVIDENCE_DIRNAME}/out.log"] == LOG
        assert ignored == ["run.log"]
        elsewhere = tmp_path / "elsewhere"
        _git(tmp_path, "clone", "-q", "--no-local", str(tmp_path / "author"), str(elsewhere))
        (tmp_path / "commits.bundle").write_bytes(bundle)
        _git(elsewhere, "fetch", "-q", str(tmp_path / "commits.bundle"), "HEAD")
        assert _git(elsewhere, "rev-parse", "FETCH_HEAD") == tip
        assert _git(elsewhere, "show", "FETCH_HEAD:committed.txt") == "committed work"
    else:
        assert "auto_captured" not in receipt
        kept = Path(receipt["evidence_dir"]) / "files"
        assert (kept / "check.py").read_bytes() == EDIT
        assert (kept / rc.EVIDENCE_DIRNAME / "out.log").read_bytes() == LOG
    assert rc._receipt(root, TASK, "op-before") == prior_receipt
    assert review_continuation.checking_copy_holder(root, TASK, "op-holder")[0] is False


def test_a_handed_on_copy_keeps_its_predecessors_continuation_deadline(tmp_path, monkeypatch):
    """When a handed-on copy runs and stops again, its continuation window keeps the earlier expiry."""
    from ouroboros import delegate_custody as custody

    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-before")
    base = time.time() + 5
    pre_ts = datetime.fromtimestamp(base, timezone.utc).isoformat()
    hold_ts = datetime.fromtimestamp(base + 200, timezone.utc).isoformat()
    within = datetime.fromtimestamp(base + 590, timezone.utc)
    past_pre = datetime.fromtimestamp(base + 610, timezone.utc)

    for op, ts, cap in (("op-before", pre_ts, 600), ("op-holder", hold_ts, 420)):
        tok = f"inv-{op}"
        assert custody.record_start_requested(
            root, run_id="", task_id=TASK, root_task_id=TASK, invocation_id=tok, idempotency_key=tok,
            operation_id=op, surface="scope_review", slot_id="scope_slot_1", execution_root=str(area),
            route="test", request={"prompt": "check", "access": "workspace_write", "max_seconds": cap})
        assert custody.record_started(root, custody.RunCustody(
            run_id=f"run-{op}", task_id=TASK, root_task_id=TASK, invocation_id=tok, idempotency_key=tok,
            execution_root=str(area), route_id="test", started_ts=ts, window_started_at=ts, max_seconds=cap),
            shape={"max_seconds": cap})
        assert custody.emit(root, custody.SETTLED, {"run_id": f"run-{op}", "task_id": TASK, "state": "interrupted"})
        assert rc.terminal_seat_evidence(
            root, TASK, op, {"summary": {"id": f"run-{op}", "state": "interrupted"}}, hold=True)["status"] == "retained"
        if op == "op-before":
            review_continuation.transfer_checking_copy(root, TASK, "op-before", "op-holder")

    now = [within]
    monkeypatch.setattr("ouroboros.deadline_utils.utc_now", lambda: now[0])
    held = rp.prune_review_checkouts(root, {TASK}, now=time.time() + LATER)
    assert (held["released"], _held(held)) == (0, ["task_live"]) and area.is_dir()

    now[0] = past_pre
    report = rp.prune_review_checkouts(root, {TASK}, now=time.time() + LATER)
    assert (report["released"], report["holds"]) == (1, []) and not area.exists()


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


@pytest.mark.parametrize("form", [".next-0a1b2c3d.{home}.noindex", ".next-{home}.0a1b2c3d", ".next-{home}"])
def test_an_unfinished_copy_goes_first_and_outside_its_seats_lock(tmp_path, monkeypatch, form):
    """A pass that has time for one copy still removes it, a reviewer's next start never waits for the removal, and a
    removal that failed is finished by the next pass, whether or not Git still lists the copy."""
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-done")
    staging = area.parent.parent / form.format(home=area.parent.name)
    staging.mkdir()
    (staging / "big.bin").write_bytes(b"x" * 4096)
    _custody(monkeypatch, settled=[area])
    release, order, broken = rp._release_area, [], [True]

    def observed(path, *args, **kwargs):
        with rc._seat_locked(area.parent, wait=False) as free:
            order.append((path.name, free))
        if path == staging and broken:
            return {"cleanup_error": f"{path}: still there"}
        return release(path, *args, **kwargs)
    monkeypatch.setattr(rp, "_release_area", observed)
    with rc._seat_locked(area.parent):  # its writer is still at it
        rp.prune_review_checkouts(root, set())
    assert order == [] and staging.is_dir()
    report = rp.prune_review_checkouts(root, set(), enough=lambda: True)
    assert order[0] == (staging.name, True) and f"{staging}: still there" in report["errors"]
    assert staging.is_dir() and not area.exists()  # its failure holds no other copy up
    broken.clear()
    rp.prune_review_checkouts(root, set(), stop=lambda: True)
    assert staging.is_dir()
    assert rp.prune_review_checkouts(root, set())["errors"] == [] and not staging.exists()


def test_an_unfinished_copy_whose_seat_is_gone_goes_and_makes_no_seat(tmp_path, monkeypatch):
    """Its writer makes the seat's home first, so nobody writes it; an empty home would be held as unreadable for good."""
    root, source = _frozen(tmp_path)
    area = _seat(root, source, "op-done")
    staging = area.parent.parent / ".next-0a1b2c3d.gone.noindex"
    staging.mkdir()
    _custody(monkeypatch, settled=[area])
    for _pass in range(2):
        report = rp.prune_review_checkouts(root, set())
        assert report["errors"] == [] and report["holds"] == [], report
    assert not staging.exists() and not (staging.parent / "gone").exists()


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

def test_a_lap_goes_on_from_the_copy_the_last_pass_reached(tmp_path, monkeypatch):
    """Every pass here has time for one copy. Only the one that judged the last ends the lap, and what a copy judged
    passes ago needs stays then."""
    root, source = _frozen(tmp_path)
    kept = _seat(root, source, "op-kept")
    other = directory_source(tmp_path / "subject", root)
    (tmp_path / "subject" / "check.py").write_bytes(b"# another candidate\n")
    done = [_seat(root, directory_source(tmp_path / "subject", root) if n else other, f"op-{n}") for n in range(3)]
    views = {Path(json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))["source"]["view"]) for area in done}
    _custody(monkeypatch, running=[kept], settled=done)
    turn, reached = {"after": "", "lap": []}, []
    for left in (3, 2, 1, 0):
        report = rp.prune_review_checkouts(root, set(), views_since=time.time() + 1, now=time.time() + LATER,
                                           enough=lambda: True, **turn)
        turn = {"after": report["cursor"], "lap": json.loads(json.dumps(report["lap"]))}
        reached.append(report["cursor"])
        assert report["errors"] == [] and report.get("partial", False) is bool(left) is not ("views_done" in report)
        assert Path(source["view"]).exists() and all(view.exists() for view in views) is bool(left)
    assert reached == [*sorted(area.parent.name for area in (kept, *done))[:3], ""] and turn["lap"] == []
    assert kept.is_dir() and not any(area.exists() for area in done)
    assert report["holds"] == [{"class": "run_open", "count": 1, "example": kept.parent.name}], "of the whole lap"
    assert rp.prune_review_checkouts(root, set(), **turn)["holds"] == report["holds"], "the next lap counts anew"


def test_a_restart_does_not_begin_the_lap_again(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    areas = sorted((_seat(root, source, f"op-{n}") for n in range(4)), key=lambda area: area.parent.name)
    _custody(monkeypatch, running=areas[:1], settled=areas[1:])
    monkeypatch.setattr(sm, "DATA_DIR", root)
    monkeypatch.setattr(sm, "_startup_live_task_ids", lambda _root, include_pending=False: set())
    judged, copy_run_state = [], rp._copy_run_state
    monkeypatch.setattr(rp, "_copy_run_state", lambda *args: judged.append(Path(args[2])) or copy_run_state(*args))

    monkeypatch.setattr(sm, "CUSTODY_SWEEP_SEC", -1)  # a pass has time for one copy
    sm._prune_review_checkouts()
    monkeypatch.setattr(sm, "CUSTODY_SWEEP_SEC", 600)
    stopping = threading.Event()
    monkeypatch.setattr(rp, "_copy_present", lambda home: judged[-1:] == areas[1:2] and stopping.set() or home.is_dir())
    sm._prune_review_checkouts(stop_event=stopping)
    assert judged == areas[:2] and not areas[1].exists(), "the second pass went on, and a Restart ended it"
    row = maintenance_jobs.job(root, "review_checkout_prune")
    assert (row["cursor"], row["released"]) == (areas[1].parent.name, 1), "with what it released on record"
    sm._prune_review_checkouts()
    assert judged == areas and [area.is_dir() for area in areas] == [True, False, False, False]
    row = maintenance_jobs.job(root, "review_checkout_prune")
    assert row["cursor"] == "" and row["lap"] == [] and [(hold["class"], hold["count"]) for hold in row["holds"]] == [("run_open", 1)]


def test_a_stop_among_the_checkouts_leaves_the_laps_end_to_the_next_pass(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    done, running = _seat(root, source, "op-done"), _seat(root, source, "op-running")
    _custody(monkeypatch, settled=[done], running=[running])
    for name in ("a-checkout", "b-checkout"):  # nobody recorded whose they are: each is held
        (root / "state" / "review_checkouts" / name).mkdir()
    stopping, hold, asked = threading.Event(), rp._checkout_hold, []
    monkeypatch.setattr(rp, "_checkout_hold", lambda *args, **kw: (asked.append(args[1].name), stopping.set(), hold(*args, **kw))[2])
    cut = rp.prune_review_checkouts(root, set(), stop=stopping.is_set)
    assert (cut["cursor"], cut["released"], cut.get("rested")) == (max(done, running).parent.name, 1, None) and cut["partial"]
    assert asked == ["a-checkout"] and _held(cut) == ["owner_unknown", "run_open"]
    whole = rp.prune_review_checkouts(root, set(), after=cut["cursor"], lap=cut["lap"])
    assert asked == ["a-checkout", "a-checkout", "b-checkout"] and whole["cursor"] == "" and not whole.get("partial")
    assert [(hold["class"], hold["count"]) for hold in whole["holds"]] == [("owner_unknown", 2), ("run_open", 1)], "each once"


@pytest.mark.parametrize("pointer", ["kept", "overwritten", "junction"])
def test_git_takes_a_linked_copy_whole_in_its_own_process(tmp_path, monkeypatch, pointer):
    """The server's threads share one interpreter: unlinked there, a copy of thousands of files took minutes."""
    from ouroboros import subagent_worktrees

    root, area, _ = _receipted_seat_with_cache_file(tmp_path, "op-1", gitlink=False)
    marker = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))
    if pointer == "overwritten":  # by the reviewer: Git refuses such a copy, and its files go here
        (area / ".git").unlink()  # Git hides it on Windows, where a hidden file is not opened to be written over
        (area / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
    if pointer == "junction":  # what ``Path.is_symlink`` does not see on Windows
        monkeypatch.setattr(rc.delegate_named_evidence, "linked", lambda path: Path(path) == area)
    here, remove = [], subagent_worktrees._force_rmtree
    monkeypatch.setattr(subagent_worktrees, "_force_rmtree", lambda path: here.append(path) or remove(path))
    assert rc._release_area(area, {}, marker["git"]) == {} and not area.exists()
    assert here == ([] if pointer == "kept" else [area])
    assert str(area) not in _git(tmp_path / "author", "worktree", "list", "--porcelain")


def test_a_copy_replaced_by_a_link_never_takes_the_worktree_it_names(tmp_path):
    root, area, _ = _receipted_seat_with_cache_file(tmp_path, "op-1", gitlink=False)
    git, own = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))["git"], tmp_path / "own"
    _git(tmp_path / "author", "worktree", "add", "-q", "--detach", str(own))
    area.rename(tmp_path / "aside")
    _git(tmp_path / "author", "worktree", "prune")  # now only the other worktree answers to that path
    try:
        area.symlink_to(own, target_is_directory=True)
    except OSError:
        pytest.skip("no link can be made here")
    assert rc._release_area(area, {}, git) == {}
    assert (own / "f.txt").is_file() and not area.is_symlink()


def test_a_stop_among_the_homes_without_a_copy_leaves_a_whole_lap(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    running, done = (_seat(root, source, f"op-{name}") for name in ("running", "done"))
    empty = rc.seat_dir(root, TASK, "op-empty")
    empty.mkdir()
    _custody(monkeypatch, running=[running], settled=[done])
    monkeypatch.setattr(sm, "DATA_DIR", root)
    monkeypatch.setattr(sm, "_startup_live_task_ids", lambda _root, include_pending=False: set())
    stopping, locked = threading.Event(), rp._seat_locked
    monkeypatch.setattr(rp, "_seat_locked", lambda home, **kw: (stopping.set() if home == empty else None, locked(home, **kw))[1])
    monkeypatch.setattr(sm, "_REVIEW_VIEWS_OWED", [True])
    sm._prune_review_checkouts(stop_event=stopping)
    row = maintenance_jobs.job(root, "review_checkout_prune")
    assert (row["released"], row["held"], row.get("cursor")) == (1, 1, None) and sm._REVIEW_VIEWS_OWED == [True]


def test_the_review_copy_prune_owes_views_until_done(monkeypatch, tmp_path):
    calls, answers = [], [{"skipped": "views_busy"}, {"views_done": True}, {}]
    monkeypatch.setattr(sm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sm, "_REVIEW_VIEWS_OWED", [True])
    monkeypatch.setattr(sm, "_startup_live_task_ids", lambda _root, include_pending=False: {"task-live"})
    monkeypatch.setattr(rp, "prune_review_checkouts", lambda root, live, **kwargs: calls.append(
        (root, live(), kwargs["views_since"])) or answers.pop(0))
    for _pass in range(3):
        sm._prune_review_checkouts()
    assert calls == [(tmp_path, {"task-live"}, sm._PROCESS_STARTED)] * 2 + [(tmp_path, {"task-live"}, None)]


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


def _residual_entries(root, rel):
    """What each residual manifest of the task records for ``rel`` (absent: the capture left it out)."""
    from ouroboros import task_source_store as tss

    rows = tss.list_sources(root, TASK, category="workspace_residual")
    return [json.loads(tss.get_source_bytes(root, TASK, row["path"]))["files"].get(rel)
            for row in rows if row["path"].endswith("/manifest.json")]


def _stage_gone(failed):
    """``os.open`` whose private stage folder disappears for one creation (a temporary volume lost at its mount point):
    the kernel's ENOENT on the destination while the input is open and readable."""
    real_open = os.open

    def stage_open(path, flags, *args, **kwargs):
        stage = Path(os.fspath(path))
        if flags & os.O_EXCL and stage.parent.name.startswith("obo-residual-stage-") and not failed:
            parked = stage.parent.with_name(stage.parent.name + ".parked")
            stage.parent.rename(parked)
            try:
                return real_open(path, flags, *args, **kwargs)
            except FileNotFoundError as exc:
                failed.append(exc.errno)
                raise
            finally:
                parked.rename(stage.parent)
        return real_open(path, flags, *args, **kwargs)

    return stage_open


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

def _git(cwd, *args):
    import subprocess

    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _own_repository(path):
    """A Git repository of the reviewer's own with two commits at ``path``; its tip."""
    path.mkdir(parents=True)
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        _git(path, *args)
    for value in (b"134.26\n", b"136.20\n"):
        (path / "sample.tsv").write_bytes(value)
        _git(path, "add", "sample.tsv")
        _git(path, "commit", "-qm", "measure")
    return _git(path, "rev-parse", "HEAD")


@pytest.mark.parametrize("release", ["terminal", "prune"])
@pytest.mark.parametrize("obstacle", ["container_busy", "copy_fails", "stage_gone", "own_repository"])
def test_a_receipted_seat_goes_whatever_its_second_capture_could_not_save(tmp_path, monkeypatch, release, obstacle):
    """The second capture of a receipted seat is best effort and never keeps the copy (the owner's decision: save what
    can be saved and always release, as before that capture existed). The task's container held by another reader past
    its wait: nothing more is saved. A file whose private stage copy cannot be written, and a repository of the
    reviewer's own under a folder the patch rules leave out: the ordinary file beside it is saved. A stage folder lost
    under an open input: that file is left out (never recorded as missing) and the one beside it saved. The copy goes
    at once in all four, at the run's end and in the prune pass."""
    import contextlib
    import errno

    from ouroboros import task_source_store as tss

    operation = "op-" + release
    root, area, wanted = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False)
    (area / ".cache" / "summary.txt").write_bytes(b"summary of the calibration")
    _custody(monkeypatch, settled=[area])

    def finish():
        if release == "terminal":
            rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
        else:
            assert rp.prune_review_checkouts(root, set())["released"] == 1

    if obstacle == "container_busy":
        seed = "source_handles/context_checkpoints/other.bin"
        tss.put_source(root, TASK, seed, b"another readable source", category="context_checkpoints", source_id="seed")
        from ouroboros import store

        with store.acquisition_budget(0.1), contextlib.closing(tss.iter_source_chunks(root, TASK, seed)) as reader:
            assert next(reader) == b"another readable source"
            finish()
        saved = {"calibration": False, "summary": False}
    elif obstacle == "copy_fails":
        real_open, failed = os.open, []

        def full_stage(path, flags, *args, **kwargs):  # the first private stage copy meets a full volume
            if flags & os.O_EXCL and Path(os.fspath(path)).name.startswith("blob-") and not failed:
                failed.append(os.fspath(path))
                raise OSError(errno.ENOSPC, "No space left on device", os.fspath(path))
            return real_open(path, flags, *args, **kwargs)

        with monkeypatch.context() as full:
            full.setattr(os, "open", full_stage)
            finish()
        assert len(failed) == 1
        saved = {"calibration": False, "summary": True}  # entries are staged in sorted order
    elif obstacle == "stage_gone":
        failed = []
        with monkeypatch.context() as lost:
            lost.setattr(os, "open", _stage_gone(failed))
            finish()
        assert failed == [errno.ENOENT] and _residual_entries(root, ".cache/calibration.bin") == [None]
        saved = {"calibration": False, "summary": True}
    else:
        _own_repository(area / ".cache" / "bisect-fixture")
        finish()
        saved = {"calibration": True, "summary": True}
    assert rc._receipt(root, TASK, operation)["status"] == "retained" and not area.exists()
    assert _saved_residual(root, wanted) is saved["calibration"]
    assert _saved_residual(root, b"summary of the calibration") is saved["summary"]


@pytest.mark.parametrize("layout", ["thread", "successor"])
def test_a_finished_seat_whose_receipt_lives_under_another_operation_goes_with_a_repository_in_its_evidence(
        tmp_path, monkeypatch, layout):
    """A thread seat's copy and a copy handed to a successor run keep their receipt under the holder operation's
    folder, not under the copy's own. A reviewer's repository inside the evidence folder is held whole by that
    receipt's capture (its Git folder included), and the finished copy is released."""
    import subprocess

    from ouroboros import review_continuation

    repo, root = tmp_path / "author", tmp_path / "data"
    _own_repository(repo)
    source = rc.freeze_checking_source(repo, data_root=root, subject=rc.SUBJECT_INDEX)
    operation = "turn-b"
    if layout == "thread":
        area = Path(rc.thread_seat_area(root, TASK, "plan_review:seat", source, operation_id=operation))
    else:
        area = Path(rc.prepare_seat_area(root, TASK, "turn-a", source))
        rc.terminal_seat_evidence(root, TASK, "turn-a", {"summary": {"state": "interrupted"}}, hold=True)
        review_continuation.transfer_checking_copy(root, TASK, "turn-a", operation)
    tip = _own_repository(area / rc.EVIDENCE_DIRNAME / "comparison")
    _custody(monkeypatch, settled=[area])
    for run in current.task_snapshot(root, TASK)["runs"].values():
        run.request_event["operation_id"] = operation
    if layout == "thread":
        assert rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})["status"] == "retained"
        assert rp.prune_review_checkouts(root, {TASK})["kept"] == 1 and area.is_dir()  # its task lives: the thread stays
    assert rp.prune_review_checkouts(root, set())["released"] == 1 and not area.exists()
    receipt = rc._receipt(root, TASK, operation)
    kept = Path(receipt["evidence_dir"]) / "files" / rc.EVIDENCE_DIRNAME / "comparison"
    assert receipt["status"] == "retained" and area.parent != Path(receipt["evidence_dir"]).parent
    assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=kept, capture_output=True, text=True).stdout.strip() == tip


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


def test_a_seat_without_a_receipt_keeps_its_only_copy_when_its_stage_is_lost_and_saves_it_on_a_healthy_pass(
        tmp_path, monkeypatch):
    """A seat whose own capture failed has no receipt, so past retention its residual capture is the only one. Its
    stage folder lost under an open, readable input is a failed copy, not a missing input: the copy stays with the
    file and nothing is recorded; the next pass, with a healthy stage, saves the same bytes and releases the copy."""
    import errno

    operation = "op-stage"
    root, area, cache = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False)
    monkeypatch.setattr(rc, "_git_delta", _boom)
    _custody(monkeypatch, settled=[area])
    rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
    assert rc._receipt(root, TASK, operation)["status"] == "capture_failed" and area.is_dir()
    failed = []
    with monkeypatch.context() as lost:
        lost.setattr(os, "open", _stage_gone(failed))
        report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert failed == [errno.ENOENT] and (report["kept"], report["released"]) == (1, 0)
    assert "capture_unproven" in json.dumps(report["holds"])
    assert (area / ".cache" / "calibration.bin").read_bytes() == cache
    assert not _residual_entries(root, ".cache/calibration.bin") and not _saved_residual(root, cache)

    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()
    assert [entry["type"] for entry in _residual_entries(root, ".cache/calibration.bin")] == ["file"]
    assert _saved_residual(root, cache)


# ---- the strict residual capture: the only save of a copy no receipt describes -------------------------------------

FINDING = b"the reviewer's own finding\n"


def _lay_subject(folder):
    """An author's repository that ignores the reviewer's evidence folder, as this body's own ``.gitignore`` does."""
    repo = folder / "author"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        _git(repo, *args)
    (repo / ".gitignore").write_text(f"*.log\n{rc.EVIDENCE_DIRNAME}/\n", encoding="utf-8")
    (repo / "f.txt").write_bytes(b"v0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")


def _candidate(tmp_path, files=()):
    """``(data root, what a review freezes)`` of an author's staged candidate: ``FILES`` join it, each a name and its bytes
    or, for a link, the text of its target."""
    root, repo = tmp_path / "data", tmp_path / "author"
    _worlds.clone_repository(_worlds.world("review-copy-subject", _lay_subject) / "author", repo)
    for name, content in (("candidate.txt", b"the author's staged candidate\n"), *files):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).symlink_to(content) if isinstance(content, str) else (repo / name).write_bytes(content)
        _git(repo, "add", "-f", name)
    return root, rc.freeze_checking_source(repo, data_root=root, subject=rc.SUBJECT_INDEX)


def _kept_copy(tmp_path, layout="one_shot", *, seat="plan_review:seat"):
    """A local Git copy of a staged candidate with everything a reviewer can leave in it, as ``(root, copy, the
    operation that holds it)``. ``thread``: a sticky thread's current turn; ``successor``: a stopped seat's copy handed
    to its explicit successor; ``..._home_gone``: a cleanup removed the home of the operation that holds it;
    ``..._renamed``: its turn was set aside by a plain rename, since Git refused the move; ``..._older_marker``: a body that
    did not record Git's entry for the copy (until December 2026) made it."""
    root, source = _candidate(tmp_path)
    operation = "turn-1" if layout.startswith("thread") else "op-1"
    area = Path(rc.thread_seat_area(root, TASK, seat, source, operation_id=operation) if layout.startswith("thread")
                else rc.prepare_seat_area(root, TASK, operation, source))
    if layout.startswith("successor"):
        (area / "first.txt").write_bytes(b"the stopped run's file\n")
        rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "interrupted"}}, hold=True)
        operation = "op-2"
        review_continuation.transfer_checking_copy(root, TASK, "op-1", operation)
    (area / "committed.txt").write_bytes(b"committed work\n")
    _git(area, "add", "committed.txt")
    _git(area, "commit", "-qm", "the reviewer's commit")
    (area / "f.txt").write_bytes(b"edited\n")
    (area / "note.txt").write_bytes(b"a new file\n")
    (area / "run.log").write_bytes(b"an ignored output\n")
    (area / rc.EVIDENCE_DIRNAME).mkdir()
    (area / rc.EVIDENCE_DIRNAME / "finding.txt").write_bytes(FINDING)
    if layout.endswith("home_gone"):
        shutil.rmtree(rc.seat_dir(root, TASK, operation))
    elif layout.endswith("renamed"):
        area = area.rename(rc.seat_dir(root, TASK, operation) / area.name)
    elif layout.endswith("older_marker"):
        path = area.parent / "checking.json"
        marker = json.loads(path.read_text(encoding="utf-8"))
        del marker["git"]["git_dir"]
        path.write_text(json.dumps(marker), encoding="utf-8")
    return root, area, operation


def _saved(root, receipt):
    """What RECEIPT's save holds, through its readers: ``(each saved file's bytes by path, from the task's container and
    the reviewer's evidence from the receipt's own folder; the ignored entries it only lists; the commit bundle)``."""
    from ouroboros import task_source_store as tss

    capture, read = receipt["residual_capture"], lambda rel: tss.get_source_bytes(root, TASK, rel)
    files = {rel: read(entry["blob"]) for rel, entry in json.loads(read(capture["manifest"]))["files"].items()
             if entry["type"] == "file"}
    files.update((row["path"], (Path(receipt["evidence_dir"]) / "files" / row["path"]).read_bytes())
                 for row in receipt["named_evidence"])
    return files, [row["path"] for row in json.loads(read(capture["receipt"]))["released_ignored"]], read(capture["bundle"])


def _held(report):
    return [row["class"] for row in report["holds"]]


def _half_removed(monkeypatch, area, gone=("f.txt", "note.txt")):
    """A removal of AREA that stops after some of its files went (a file a process still holds): Git's own, then ours."""
    from ouroboros import subagent_worktrees as sw

    real, worktree = sw._force_rmtree, rc._worktree
    monkeypatch.setattr(rc, "_worktree", lambda common, *args: False if args[-1] == str(area) else worktree(common, *args))
    monkeypatch.setattr(sw, "_force_rmtree", lambda path: [(area / name).unlink() for name in gone]
                        if Path(path) == area else real(path))


def _over(monkeypatch, root, area, proof):
    """What proves that nobody uses the copy any more. ``own_run``: a run born in it is terminal (its own capture failed
    or found no operation home). ``ended_task``: no custody row names it, and its whole task is over and closed."""
    if proof == "own_run":
        monkeypatch.setattr(rc, "_git_delta", _boom)
        _custody(monkeypatch, settled=[area])
        marker = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))
        for run in current.task_snapshot(root, TASK)["runs"].values():
            run.request_event["operation_id"] = marker.get("holder_operation_id") or marker["operation_id"]
    else:
        seed_result(root, TASK, {"status": "completed"})
        _custody(monkeypatch)


@pytest.mark.parametrize("proof, layout", [
    *(("own_run", layout) for layout in ("one_shot", "thread", "thread_home_gone", "successor", "successor_home_gone")),
    *(("ended_task", layout) for layout in ("one_shot", "thread", "thread_home_gone", "successor_home_gone",
                                            "thread_renamed", "one_shot_older_marker"))])
def test_a_copy_without_a_receipt_goes_once_everything_it_holds_reads_back(tmp_path, monkeypatch, layout, proof):
    """A copy without a receipt has one save left, whichever proof says nobody uses it any more. It holds what the
    reviewer changed, added and committed and, whole, the evidence folder the host promises to keep, though the
    repository ignores it; other ignored outputs are listed. Its receipt stands where the pass reads it, in the home of
    the operation that holds the copy (made again when a cleanup removed it), never on the predecessor's receipt. Git's
    entry stays the copy's own where it still names the folder that a rename took away, or only the copy points to it."""
    root, area, operation = _kept_copy(tmp_path, layout)
    predecessor, tip = rc._receipt(root, TASK, "op-1"), _git(area, "rev-parse", "HEAD")
    source = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))["source"]
    _over(monkeypatch, root, area, proof)

    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"]) == (1, []) and not area.exists()
    receipt = rc._receipt(root, TASK, operation)
    assert (receipt["status"], receipt["auto_captured"], receipt["source"], receipt["gaps"]) == ("retained", True, source, [])
    files, listed, bundle = _saved(root, receipt)
    assert (files["f.txt"], files["note.txt"]) == (b"edited\n", b"a new file\n")
    assert files[f"{rc.EVIDENCE_DIRNAME}/finding.txt"] == FINDING and listed == ["run.log"]
    elsewhere = tmp_path / "elsewhere"  # a repository that never had the commit: only the bundle can bring it
    _git(tmp_path, "clone", "-q", "--no-local", str(tmp_path / "author"), str(elsewhere))
    (tmp_path / "commits.bundle").write_bytes(bundle)
    _git(elsewhere, "fetch", "-q", str(tmp_path / "commits.bundle"), "HEAD")
    assert _git(elsewhere, "rev-parse", "FETCH_HEAD") == tip
    assert _git(elsewhere, "show", "FETCH_HEAD:committed.txt") == "committed work"
    if layout.startswith("successor"):
        assert predecessor["status"] == "retained" and rc._receipt(root, TASK, "op-1") == predecessor


@pytest.mark.parametrize("proof, lost", [("own_run", "a_saved_file"), ("own_run", "the_receipt"), ("ended_task", "a_saved_file")])
def test_a_save_that_does_not_read_back_keeps_the_copy_and_is_never_overwritten(tmp_path, monkeypatch, lost, proof):
    """The save answered, yet what it wrote is not there when it is read back: a file's row in the container (each row
    was verified as it was written), or the receipt itself. Nothing is left that a later pass could release the copy on,
    a home made for that receipt included, and the copy stays as it was. The next pass saves the copy and lets it go: it
    adds what was lost and nothing else, and every row that survived stands as first saved."""
    from ouroboros import task_source_store as tss
    from ouroboros import workspace_residual as wr

    root, area, operation = _kept_copy(tmp_path, "thread_home_gone" if lost == "a_saved_file" else "one_shot")
    gone, home = set(), rc.seat_dir(root, TASK, operation)
    _over(monkeypatch, root, area, proof)
    name = "capture_workspace_to_container" if lost == "a_saved_file" else "prepare_review_seat_release"
    real = getattr(wr, name)

    def loses(*args, **kwargs):
        done = real(*args, **kwargs)
        if lost == "the_receipt":
            (Path(done["receipt"]["evidence_dir"]) / "summary.json").unlink()
        else:
            gone.add(json.loads(tss.get_source_bytes(root, TASK, done["manifest"]))["files"]["note.txt"]["blob"])
            assert all(tss.retire_source(root, TASK, row, reason="lost after its write was verified") for row in gone)
        return done

    def rows():
        return {row["path"]: (row["sha256"], row["stored_at"])
                for row in tss.list_sources(root, TASK, category="workspace_residual")}

    with monkeypatch.context() as fault:
        fault.setattr(wr, name, loses)
        report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], _held(report)) == (0, ["capture_unproven"])
    assert rc._receipt(root, TASK, operation) == {} and home.exists() == (lost == "the_receipt")
    assert (area / "note.txt").read_bytes() == b"a new file\n" and (area / rc.EVIDENCE_DIRNAME / "finding.txt").is_file()
    first = rows()

    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()
    assert _saved(root, rc._receipt(root, TASK, operation))[0]["note.txt"] == b"a new file\n"
    again = rows()
    assert first and {path: again[path] for path in first} == first and set(again) - set(first) == gone


@pytest.mark.parametrize("obstacle, reason", [
    ("owner_live", "capture_unproven"), ("start_pending_elsewhere", "run_open"), ("run_open_elsewhere", "run_open"),
    ("run_closed_without_a_terminal", "run_fate_unknown"), ("pseudo_owner", "capture_unproven"), ("remote_seat", "capture_unproven"),
    ("no_frozen_tree", "capture_unproven"), ("no_operation_named", "capture_unproven"),
    ("held_for_continuation", "capture_unproven"),
    ("inside_the_term", "younger_than_retention"), ("owner_keep", "owner_keep")])
def test_a_copy_no_run_was_born_in_stays_while_anything_speaks_for_it(tmp_path, monkeypatch, obstacle, reason):
    """No receipt describes the copy and no custody row names it, which alone proves nothing. It stays, unsaved and with
    its typed reason, while one condition of the exit is missing: a start or a run of its task that names another folder
    too, because rows name a copy by a path it may no longer have. The same copy goes, saved, once nothing speaks for it."""
    from ouroboros import owner_keep
    from ouroboros import task_source_store as tss

    root, area, operation = _kept_copy(tmp_path)
    seed_result(root, TASK, {"status": "completed"})
    path, another = area.parent / "checking.json", tmp_path / "another-folder"
    recorded = json.loads(path.read_text(encoding="utf-8"))
    marks = {"pseudo_owner": {"task_id": "api_skill_review"}, "remote_seat": {"remote": True},
             "held_for_continuation": {"held_for_continuation": True},
             "no_frozen_tree": {"source": {key: value for key, value in recorded["source"].items() if key != "tree"}},
             "no_operation_named": {"operation_id": ""}}
    path.write_text(json.dumps({**recorded, **marks.get(obstacle, {})}), encoding="utf-8")
    rows = {"start_pending_elsewhere": {"pending": [another]}, "run_open_elsewhere": {"running": [another]},
            "run_closed_without_a_terminal": {"settled": [another]},
            "pseudo_owner": {"settled": [area.with_name("area")]}}  # its run ended under the folder's older name
    _custody(monkeypatch, **rows.get(obstacle, {}))
    if obstacle == "run_closed_without_a_terminal":  # closed as absent: nobody saw it end
        for run in current.task_snapshot(root, TASK)["runs"].values():
            run.terminal_state = ""
    if obstacle == "owner_keep":
        owner_keep.set_owner_keep(root, TASK, keep=True, source={"basis": "test"})

    report = rp.prune_review_checkouts(root, {TASK} if obstacle == "owner_live" else set(),
                                       now=time.time() + (0 if obstacle == "inside_the_term" else LATER))
    assert (report["released"], report["errors"], _held(report)) == (0, [], [reason])
    assert (area / "note.txt").read_bytes() == b"a new file\n" and rc._receipt(root, TASK, operation) == {}
    assert not tss.container_path_for_task(root, TASK).exists()

    path.write_text(json.dumps(recorded), encoding="utf-8")
    _custody(monkeypatch, settled=[another])  # the start got its run, and that run is over
    if obstacle == "owner_keep":
        owner_keep.set_owner_keep(root, TASK, keep=False, source={"basis": "test"})
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()
    assert _saved(root, rc._receipt(root, TASK, operation))[0]["note.txt"] == b"a new file\n"


def test_a_task_continued_after_its_proof_keeps_its_copy(tmp_path, monkeypatch):
    """The proof that a task is over is read before its custody lock and kept for the pass; the recorded status is read
    again under the lock, so a task continued in between keeps its copies, and a stale proof removes nothing."""
    from ouroboros import subagent_worktrees as sw

    root, area, operation = _kept_copy(tmp_path)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    proof = sw._task_proven_over

    def then_continued(*args, **kwargs):
        over = proof(*args, **kwargs)
        seed_result(root, TASK, {"status": "running"})
        return over

    with monkeypatch.context() as continued:
        continued.setattr(sw, "_task_proven_over", then_continued)
        report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], _held(report)) == (0, ["task_not_terminal"]) and (area / "note.txt").is_file()
    assert rc._receipt(root, TASK, operation) == {}
    seed_result(root, TASK, {"status": "completed"})
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()


def test_the_start_that_could_still_bind_a_run_is_recorded_under_the_copys_own_task(tmp_path):
    """The real custody rows, no stub: a review start is recorded under the task the copy's marker names, whatever
    folder it names, and holds that task's unproven copies until its fate is recorded. Another task's start does not."""
    from ouroboros import delegate_custody as custody

    root, area, _operation = _kept_copy(tmp_path)
    for task in ("another-task", TASK):
        assert custody.record_start_requested(
            root, run_id="", task_id=task, invocation_id=f"inv-{task}", idempotency_key=f"inv-{task}", operation_id="op-9",
            request={"prompt": "review"}, execution_root=str(tmp_path / "another-folder"), surface="multi_model_review",
            slot_id="seat")
    seed_result(root, TASK, {"status": "completed"})
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["errors"], _held(report)) == ([], ["run_open"]) and area.is_dir()
    assert custody.emit(root, custody.START_FAILED, {
        "run_id": "", "invocation_id": f"inv-{TASK}", "task_id": TASK, "reason": "refused", "definite": True,
        "surface": "multi_model_review", "slot_id": "seat"})
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()


@pytest.mark.parametrize("fate", ["accepted", "sealed", "unknown", "task_lives", "review_runs_on"])
def test_an_ended_reviews_copy_follows_what_became_of_its_lost_start(tmp_path, monkeypatch, fate):
    """The server's pass over real custody (#5843). The engine is asked about a start that lost its answer once its task
    and every review operation of it are over. An accepted run is bound, the sweep settles it, and its copy goes, saved.
    What the engine does not know it is made to refuse, and the copy goes in that very pass, on the save an ended
    task's copy gets. An engine that cannot (it keeps no claims) leaves the copy whatever its age, counted apart with the
    oldest such start's date."""
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_reconcile as reconcile
    from tests._delegated_transport_shared import Engine
    from tests.test_review_checkout_retirement import _alive_controller

    from tests._claim_engine_shared import ClaimEngine

    root, area, operation = _kept_copy(tmp_path)
    engine = (ClaimEngine if fate == "sealed" else Engine)(tmp_path)
    request = {"prompt": "review", "mode": "ask", "access": "readonly"}
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    for token, asked_by in (("inv-1", operation), ("inv-2", "op-another")):
        assert custody.record_start_requested(
            root, run_id="", task_id=TASK, invocation_id=token, idempotency_key=token, operation_id=asked_by,
            request=request, execution_root=str(area), surface="plan_review", slot_id="seat", route="some-route",
            source="review_substrate", handshake_store_id=engine.store, store_identity_unproven=True)
        if fate not in ("sealed", "unknown"):
            engine.accept(token, request, state="succeeded")
    running = {"review_operations": {"op": {"state": "dispatched", "controller": _alive_controller()}}}
    seed_result(root, TASK, {"status": "completed", **(running if fate == "review_runs_on" else {})})

    def server_pass():
        live = {TASK} if fate == "task_lives" else set()
        return rp.prune_in_turns(root, lambda: live, 600, now=time.time() + LATER)

    first, asked = server_pass(), len(engine.lookups)
    if fate == "sealed":
        assert (first["released"], first["errors"], first["holds"], engine.creates) == (1, [], [], []) and not area.exists()
        receipt = rc._receipt(root, TASK, operation)
        assert receipt["auto_captured"] is True and custody.pending_invocations(root) == []
        return
    assert (first["released"], first["errors"], engine.creates) == (0, [], []) and (area / "note.txt").is_file()
    custody.reconcile_orphaned_runs(root, set(), gateway_factory=engine.gateway)  # the custody pass's part
    second = server_pass()
    assert len(engine.lookups) == asked == (2 if fate in ("accepted", "unknown") else 0)
    if fate == "accepted":
        assert _held(first) == ["run_open"] and second["released"] == 1 and not area.exists()
        receipt = rc._receipt(root, TASK, operation)
        assert receipt["status"] == "retained" and "auto_captured" not in receipt, "the capture any finished run gets"
        assert b"+a new file" in (Path(receipt["evidence_dir"]) / "delta.patch").read_bytes()
        return
    oldest = custody.invocation_record(root, "inv-1")["requested_at"]
    assert first["holds"] == second["holds"] == [{
        "class": "run_fate_unknown", "count": 1, "example": area.parent.name, "since": oldest} if fate == "unknown" else {
        "class": "run_open", "count": 1, "example": area.parent.name}]
    assert {row["invocation_id"] for row in custody.pending_invocations(root)} == {"inv-1", "inv-2"} and area.is_dir()


@pytest.mark.parametrize("obstacle, reason", [
    ("nested_repository", "nested_repository"), ("symlinked_git", "capture_unproven"), ("busy_store", "capture_unproven")])
def test_an_ended_tasks_copy_its_capture_refuses_stays_whole(tmp_path, monkeypatch, obstacle, reason):
    """The end of the task is no reason to lose what the capture cannot take: a repository of the reviewer's own, a copy
    whose Git pointer was replaced by a link its marker cannot make up for, a container another reader holds past its
    wait. The copy stays whole with the capture's own reason and goes once the capture can take it."""
    import contextlib

    from ouroboros import store
    from ouroboros import task_source_store as tss

    root, area, operation = _kept_copy(tmp_path)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    path, pointer = area.parent / "checking.json", (area / ".git").read_text(encoding="utf-8")
    if obstacle == "symlinked_git":  # a copy made before its marker recorded where Git keeps it
        if os.name == "nt":
            pytest.skip("symlinks need privileges on Windows")
        path.write_text(json.dumps({key: value for key, value in json.loads(path.read_text(encoding="utf-8")).items()
                                    if key != "git"}), encoding="utf-8")
        (area / ".git").unlink()
        (area / ".git").symlink_to(tmp_path / "author" / ".git")
    elif obstacle == "nested_repository":
        _own_repository(area / "fixture.log")  # under an ignored name: Git lists it as one entry
    seed = "source_handles/context_checkpoints/other.bin"
    tss.put_source(root, TASK, seed, b"another readable source", category="context_checkpoints", source_id="seed")
    with contextlib.ExitStack() as reader:
        if obstacle == "busy_store":
            reader.enter_context(store.acquisition_budget(0.1))
            assert next(reader.enter_context(contextlib.closing(tss.iter_source_chunks(root, TASK, seed))))
        report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], _held(report)) == (0, [reason]) and rc._receipt(root, TASK, operation) == {}
    assert (area / "note.txt").read_bytes() == b"a new file\n" and (area / "f.txt").read_bytes() == b"edited\n"

    if obstacle == "symlinked_git":
        (area / ".git").unlink()
        (area / ".git").write_text(pointer, encoding="utf-8")
    elif obstacle == "nested_repository":
        for path in (area / "fixture.log").rglob("*"):
            path.chmod(0o700)  # Git writes its objects read-only, and Windows removes no such file
        shutil.rmtree(area / "fixture.log")
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()
    assert _saved(root, rc._receipt(root, TASK, operation))[0]["note.txt"] == b"a new file\n"


@pytest.mark.parametrize("body", ["this", "older"])
def test_an_interrupted_removal_never_lands_on_the_save_that_allowed_it(tmp_path, monkeypatch, body):
    """A removal that stops half way leaves a remnant under the receipt its save wrote. Its release at a later pass saves
    nothing again: a second capture would put "missing" over the reviewer's files. An older body, after a Restore, does
    capture such a remnant a second time, under the address its own seats have always had: never this save's."""
    import hashlib

    from ouroboros import task_source_store as tss
    from ouroboros import workspace_residual as wr

    root, area, operation = _kept_copy(tmp_path)
    monkeypatch.setattr(rc, "_git_delta", _boom)
    _custody(monkeypatch, settled=[area])
    with monkeypatch.context() as stopped:
        _half_removed(stopped, area)
        report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert _held(report) == ["removal_failed"] and area.is_dir() and not (area / "note.txt").exists()
    first, rows = _saved(root, rc._receipt(root, TASK, operation)), tss.list_sources(root, TASK)
    assert (first[0]["f.txt"], first[0]["note.txt"]) == (b"edited\n", b"a new file\n")
    if body == "older":  # the second capture of 35ff88b6: its key, its writer
        marker = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))
        slot = ":".join(filter(None, ("seat", area.parent.name, str(area), marker.get("capture_id"))))
        for key in (slot, f"seat:{area.parent.name}:{area}"):
            work = wr.safe_checkout_work(area, marker["git"])
            wr.capture_workspace_to_container(
                root, TASK, area, work, work["ignored"], commit_base=wr._seat_commit_base(area, work, marker),
                source_tag="seat-" + hashlib.sha256(key.encode()).hexdigest()[:12], git=marker["git"], skip_untakeable=True)
    else:
        assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()
        assert tss.list_sources(root, TASK) == rows
    assert _saved(root, rc._receipt(root, TASK, operation)) == first


def test_a_failed_attempt_keeps_its_record_beside_the_save_that_let_the_copy_go(tmp_path, monkeypatch):
    """What a seat's own capture could not do, and what it kept, is history: its folder and summary stay byte for byte.
    The save that follows is a generation of its own, named by the marker only once its receipt stands; an attempt that
    ends without a receipt leaves none."""
    from ouroboros import delegate_named_evidence

    root, area, operation = _kept_copy(tmp_path)
    monkeypatch.setattr(rc, "_git_delta", _boom)
    _custody(monkeypatch, settled=[area])
    home = area.parent
    assert _held(rp.prune_review_checkouts(root, set())) == ["younger_than_retention"]  # its own capture failed first
    failed = {path: path.read_bytes() for path in (home / "evidence").rglob("*") if path.is_file()}
    assert rc._receipt(root, TASK, operation)["status"] == "capture_failed" and len(failed) == 2
    marker = (home / "checking.json").read_bytes()

    real, calls = delegate_named_evidence.retain_named_evidence, []

    def second_copier_fails(*args, **kwargs):  # the seat's own capture runs first in every pass
        calls.append(args)
        kept = real(*args, **kwargs)
        return _boom() if len(calls) == 2 else kept

    with monkeypatch.context() as fault:
        fault.setattr(delegate_named_evidence, "retain_named_evidence", second_copier_fails)
        assert _held(rp.prune_review_checkouts(root, set(), now=time.time() + LATER)) == ["capture_unproven"]
    assert len(calls) == 2 and [path.name for path in home.glob("evidence*")] == ["evidence"]
    assert (home / "checking.json").read_bytes() == marker

    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()
    receipt = rc._receipt(root, TASK, operation)
    assert receipt["auto_captured"] is True and Path(receipt["evidence_dir"]) != home / "evidence"
    assert {path: path.read_bytes() for path in failed} == failed


@pytest.mark.parametrize("fixture", ["bare_repository", "file_named_head", "repository_beside_a_staged_file", "link",
                                     "settings_value", "other_spelling"])
def test_what_a_reviewer_keeps_in_the_evidence_folder_is_saved_whole_or_holds_the_copy(tmp_path, monkeypatch, fixture):
    """The folder is kept by its ordinary owner, which walks it itself, however a case-insensitive disk spells its name.
    A repository Git lists as one, a bare one too, holds the copy as it does anywhere among ignored entries; a file that
    is only named HEAD does not. A repository Git does not list, since the outer index holds a file beside it, is kept
    with its objects. A link and a file with this installation's settings are gaps the receipt names, and the container
    does not take that file either where the repository does not ignore the folder."""
    from ouroboros import secret_masking
    from ouroboros import task_source_store as tss

    root, area, operation = _kept_copy(tmp_path)
    folder, value = area / rc.EVIDENCE_DIRNAME, b"a-key-of-this-installation"
    lab = folder / "lab"
    if fixture == "other_spelling":
        folder.rename(folder.with_name(folder.name.upper()))
    elif fixture == "settings_value":
        monkeypatch.setattr(secret_masking, "installation_secret_bytes", lambda: (value,))
        (area / ".gitignore").write_text("*.log\n", encoding="utf-8")
        lab.write_bytes(b"settings: " + value)
    elif fixture == "link":
        if os.name == "nt":
            pytest.skip("symlinks need privileges on Windows")
        lab.symlink_to(area / "f.txt")
    elif fixture == "file_named_head":
        lab.mkdir()
        (lab / "HEAD").write_bytes(b"where the measurement started\n")
    else:
        tip = _own_repository(tmp_path / "measured")
        if fixture == "bare_repository":
            _git(tmp_path, "clone", "-q", "--bare", str(tmp_path / "measured"), str(lab))
        else:
            lab.mkdir()
            (lab / "outer.txt").write_bytes(b"a file of the outer index\n")
            _git(area, "add", "-f", f"{rc.EVIDENCE_DIRNAME}/lab/outer.txt")
            shutil.copytree(tmp_path / "measured", lab, dirs_exist_ok=True)
    monkeypatch.setattr(rc, "_git_delta", _boom)
    _custody(monkeypatch, settled=[area])

    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    receipt = rc._receipt(root, TASK, operation)
    if fixture == "bare_repository":
        assert (report["released"], _held(report)) == (0, ["nested_repository"]) and (lab / "HEAD").is_file()
        assert receipt["status"] == "capture_failed"
        return
    files = _saved(root, receipt)[0]
    assert report["released"] == 1 and not area.exists() and FINDING in files.values()
    if fixture == "file_named_head":
        assert files[f"{rc.EVIDENCE_DIRNAME}/lab/HEAD"] == b"where the measurement started\n"
    elif fixture == "repository_beside_a_staged_file":
        kept = Path(receipt["evidence_dir"]) / "files" / rc.EVIDENCE_DIRNAME / "lab"
        assert _git(kept, "rev-parse", "HEAD") == tip and _git(kept, "show", "HEAD:sample.tsv") == "136.20"
    reason = {"link": "evidence_symlink", "settings_value": "installation_settings"}.get(fixture)
    assert [(gap["path"], gap["reason"]) for gap in receipt["gaps"]] == (
        [(f"{rc.EVIDENCE_DIRNAME}/lab", reason)] if reason else [])
    assert receipt["status"] == ("partial" if reason else "retained")
    assert not any(value in tss.get_source_bytes(root, TASK, row["path"]) for row in tss.list_sources(root, TASK))


@pytest.mark.parametrize("layout", ["thread_home_gone", "successor_home_gone"])
def test_a_home_made_again_for_its_receipt_is_held_by_the_copy_and_finished_after_it(tmp_path, monkeypatch, layout):
    """The home a cleanup removed comes back with the receipt of the copy's only save. While that copy still stands (its
    removal stopped), Storage -> Free holds the home as any home a copy names, so the receipt is not taken from under
    the copy again, and no successor is given a copy on its way out. With the copy gone it is an ordinary finished home:
    offered, and removed whole."""
    root, area, operation = _kept_copy(tmp_path, layout)
    home = rc.seat_dir(root, TASK, operation)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch, settled=[area])
    released = (False, "the copy was already released; its saved receipt is evidence, not a restored copy")
    with monkeypatch.context() as stopped:
        _half_removed(stopped, area)
        assert _held(rp.prune_review_checkouts(root, set(), now=time.time() + LATER)) == ["removal_failed"]
    assert area.is_dir() and rc._receipt(root, TASK, operation)["status"] == "retained"
    assert _listed(root)[home.name] == ("in_use", "seat_checking")
    assert rp.retire_seat_home(root, home, OVER, {}) == "in_use" and home.is_dir()
    assert review_continuation.checking_copy_holder(root, TASK, operation) == released
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()
    assert review_continuation.checking_copy_holder(root, TASK, operation) == released
    assert _listed(root)[home.name] == ("offer", "")
    assert rp.retire_seat_home(root, home, OVER, {}) == "" and not home.exists()


def test_a_copy_that_names_no_operation_waits(tmp_path, monkeypatch):
    """Its save would have no address the pass can read back, and two such copies of one task would share it: the copy
    stays, nothing is written, and no home is made for the empty name. With its operation named again it goes."""
    root, area, operation = _kept_copy(tmp_path)
    path = area.parent / "checking.json"
    recorded = path.read_text(encoding="utf-8")
    path.write_text(json.dumps({**json.loads(recorded), "operation_id": ""}), encoding="utf-8")
    monkeypatch.setattr(rc, "_git_delta", _boom)
    _custody(monkeypatch, settled=[area])
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], _held(report)) == (0, ["capture_unproven"]) and (area / "note.txt").is_file()
    assert not rc.seat_dir(root, TASK, "").exists()
    path.write_text(recorded, encoding="utf-8")
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()


def test_a_copy_never_takes_the_receipt_of_the_copy_its_operation_keeps(tmp_path, monkeypatch):
    """A crash between a thread's refreshed copy and its new marker leaves two copies one operation names: its own work,
    moved aside into the operation's home, and the fresh one in the thread's home. The fresh copy's save must not become
    the receipt of the other, whose work would then go unsaved; it waits for that copy to go on its own save."""
    root = tmp_path / "data"
    seat = next(name for name in (f"plan_review:{number}" for number in range(64))  # the pass meets the fresh copy first
                if rc.seat_dir(root, TASK, f"thread:{name}").name < rc.seat_dir(root, TASK, "turn-1").name)
    root, area, operation = _kept_copy(tmp_path, "thread", seat=seat)
    marker = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))
    aside = rc.seat_dir(root, TASK, operation) / area.name
    rc._move_area(area, aside, marker["git"])
    rc._materialize(area, marker["source"])
    monkeypatch.setattr(rc, "_git_delta", _boom)
    _custody(monkeypatch, settled=[area, aside])

    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], _held(report)) == (1, ["capture_unproven"]) and area.is_dir() and not aside.exists()
    assert _saved(root, rc._receipt(root, TASK, operation))[0]["note.txt"] == b"a new file\n"
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()


@pytest.mark.parametrize("release", ["terminal", "prune"])
def test_an_io_error_on_the_first_look_at_a_receipted_copy_keeps_the_answer_and_releases_it(tmp_path, monkeypatch,
                                                                                             release):
    """One I/O error on the first metadata read of a receipted copy inside the owner's gate (its residual capture's
    first look): the residual capture refuses, the durable receipt and its evidence stay as they were (at the run's
    end: byte for byte those of the same seat finished without the fault), the run's end answers with that receipt
    and the copy goes at once, at the run's end and in the prune pass."""
    import contextlib
    import errno

    from ouroboros import owner_keep

    operation = "op-" + release
    root, area, _cache = _receipted_seat_with_cache_file(tmp_path, operation, gitlink=False)
    _custody(monkeypatch, settled=[area])
    if release == "prune":  # captured, not yet released: the prune pass finds the receipted copy
        with rc._seat_locked(rc.seat_dir(root, TASK, operation)) as held:
            assert held
            receipt = rc._capture_locked(root, TASK, operation, release=False)
        assert receipt["status"] == "retained" and area.is_dir()
    evidence_before = None
    inside, seen = [], []
    real_gate, real_stat = owner_keep.gate, Path.stat

    @contextlib.contextmanager
    def gate(*args, **kwargs):
        with real_gate(*args, **kwargs) as why:
            inside.append(True)
            try:
                yield why
            finally:
                inside.pop()

    def one_eio(path, *args, **kwargs):
        if inside and path == area and not seen:
            seen.append(errno.EIO)
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_stat(path, *args, **kwargs)

    def snapshot(receipt):  # its patch and named files (the summary names its own paths)
        evidence = Path(receipt["evidence_dir"])
        return {f.relative_to(evidence).as_posix(): f.read_bytes() for f in sorted(evidence.rglob("*"))
                if f.is_file() and f.name != "summary.json"}

    if release == "prune":
        evidence_before = snapshot(receipt)
    with monkeypatch.context() as fault:
        fault.setattr(owner_keep, "gate", gate)
        fault.setattr(rp, "gate", gate)
        fault.setattr(Path, "stat", one_eio)
        if release == "terminal":
            answer = rc.terminal_seat_evidence(root, TASK, operation, {"summary": {"state": "succeeded"}})
        else:
            answer = rp.prune_review_checkouts(root, set())
    assert seen == [errno.EIO] and not area.exists()
    stored = rc._receipt(root, TASK, operation)
    assert stored["status"] == "retained" and stored.get("evidence_dir") and "cleanup_error" not in stored
    saved = snapshot(stored)
    assert saved[f"files/{rc.EVIDENCE_DIRNAME}/out.log"] == LOG  # the named evidence
    assert b"\n+" + EDIT.strip() + b"\n" in saved["delta.patch"]  # the patch adds the reviewer's line
    if release == "terminal":
        (tmp_path / "control").mkdir()
        control_root, control_area, _ = _receipted_seat_with_cache_file(tmp_path / "control", operation, gitlink=False)
        _custody(monkeypatch, settled=[control_area])
        control = rc.terminal_seat_evidence(control_root, TASK, operation, {"summary": {"state": "succeeded"}})
        assert answer == stored and not control_area.exists() and saved == snapshot(control)
    else:
        assert (answer["released"], answer["errors"]) == (1, []) and saved == evidence_before


# ---- Storage -> Free: a seat home whose operation a copy kept in another home still names -------------------------

def _two_homes(root, source, layout):
    """A finished task's copy that lives apart from its receipt: ``(the home of the operation the copy names, the
    copy, that operation)``. ``thread``: a sticky thread's copy, its turn captured and kept; ``successor``: a stopped
    one-shot seat's copy handed to its explicit successor, which captured it and holds it."""
    seed_result(root, TASK, {"status": "completed"})
    if layout == "thread":
        area, operation = _thread(root, source, "turn-1"), "turn-1"
        _work(area)
        assert rc.capture_seat_evidence(root, TASK, operation)["status"] == "retained"
    else:
        area, operation = _seat(root, source, "stopped"), "successor"
        rc.terminal_seat_evidence(root, TASK, "stopped", {"summary": {"state": "interrupted"}}, hold=True)
        review_continuation.transfer_checking_copy(root, TASK, "stopped", operation)
        assert rc.capture_seat_evidence(root, TASK, operation, hold=True)["status"] == "retained"
    home = rc.seat_dir(root, TASK, operation)
    assert area.is_dir() and area.parent != home and not (home / area.name).exists()
    return home, area, operation


def _listed(root, **kwargs):
    """``finished_seat_homes`` as the Storage page asks it: each home's verdict and exact cause, by home name."""
    causes = {}
    homes = rp.finished_seat_homes(root, OVER, lambda: False, causes=causes, **kwargs)
    return {home.name: (verdict, causes.get(home, "")) for home, verdict, _task in homes}


@pytest.mark.parametrize("ending", ["released", "renamed"])
@pytest.mark.parametrize("layout", ["thread", "successor"])
def test_a_home_whose_operation_a_copy_kept_elsewhere_names_is_neither_offered_nor_removed(
        tmp_path, monkeypatch, layout, ending):
    """The receipt of a thread's copy, and of a copy handed to a successor, lives in the home of the operation the
    copy names, and the retirer releases the copy on it. While the copy is present and names that home, Storage ->
    Free neither offers nor removes it. Once the copy is ``released``, or ``renamed`` to a later operation (the next
    turn, the next successor), the same home is offered and goes: an earlier operation pins nothing, and the copy and
    the home it names now stay."""
    root, source = _frozen(tmp_path)
    home, area, operation = _two_homes(root, source, layout)
    receipt = rc._receipt(root, TASK, operation)
    assert _listed(root)[home.name] == ("in_use", "seat_checking")
    assert rp.retire_seat_home(root, home, OVER, {}) == "in_use"
    assert receipt["status"] == "retained" and rc._receipt(root, TASK, operation) == receipt
    assert review_continuation.checking_copy_holder(root, TASK, operation) == (True, "")  # and it can still be handed on
    later = {"thread": "turn-2", "successor": "successor-2"}[layout]
    if ending == "released":  # by the retirer, on the receipt this home still holds
        _custody(monkeypatch, settled=[area])
        assert rp.prune_review_checkouts(root, set())["released"] == 1 and not area.exists()
    elif layout == "thread":
        assert _thread(root, source, later) == area
    else:
        review_continuation.transfer_checking_copy(root, TASK, operation, later)
    listed = _listed(root)
    assert listed[home.name] == ("offer", "")
    keeper_first = (layout, ending) == ("successor", "released")  # the home that kept the copy may go first
    assert not keeper_first or rp.retire_seat_home(root, area.parent, OVER, {}) == ""
    assert rp.retire_seat_home(root, home, OVER, {}) == "" and not home.exists()
    assert not keeper_first or not area.parent.exists(), "a lock taken on the gone home brought it back empty"
    if ending == "renamed":
        now = rc.seat_dir(root, TASK, later)
        assert listed[now.name] == ("in_use", "seat_checking")
        assert area.is_dir() and rp.retire_seat_home(root, now, OVER, {}) == "in_use" and now.is_dir()


def test_a_copy_that_comes_to_name_a_home_after_the_preview_keeps_it_at_the_removal(tmp_path, monkeypatch):
    """The owner's list is a preview. The retirer released a thread's copy, so its turn's home was offered; the same
    turn then rejoins and its copy is made again, naming the home before the click: the removal's own check, under
    the thread's lock, sees it."""
    root, source = _frozen(tmp_path)
    home, area, operation = _two_homes(root, source, "thread")
    _custody(monkeypatch, settled=[area])
    assert rp.prune_review_checkouts(root, set())["released"] == 1
    proven = {}
    assert (home, "offer", TASK) in rp.finished_seat_homes(root, OVER, lambda: False, proven)  # the preview
    assert _thread(root, source, operation) == area and area.is_dir()
    assert rp.retire_seat_home(root, home, OVER, proven) == "in_use"
    assert home.is_dir() and rc._receipt(root, TASK, operation)["status"] == "retained"


@pytest.mark.parametrize("layout", ["thread", "successor"])
def test_a_removal_is_serialized_with_the_copy_by_the_lock_of_the_home_that_keeps_it(tmp_path, monkeypatch, layout):
    """A capture, a refresh and a hand-on of the copy take the lock of the home that keeps it. The removal of the
    home that copy can name gives way to a worker holding that lock, and its move happens under it, so no turn or
    successor comes to name the home between the check and the move."""
    root, source = _frozen(tmp_path)
    home, area, _operation = _two_homes(root, source, layout)
    _custody(monkeypatch, settled=[area])
    assert rp.prune_review_checkouts(root, set())["released"] == 1  # nothing names the home any more
    with rc._seat_locked(area.parent) as held:  # a worker at the home that keeps the copy
        assert held and rp.retire_seat_home(root, home, OVER, {}) == "busy" and home.is_dir()
    moved, replace = [], Path.replace

    def observed(path, target):
        if path == home:
            with rc._seat_locked(area.parent, wait=False) as free:
                moved.append(free)
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", observed)
    assert rp.retire_seat_home(root, home, OVER, {}) == "" and not home.exists()
    assert moved == [False], "the lock of the home that keeps the copy was free during the move"


@pytest.mark.parametrize("torn", ["{torn", "[]"], ids=["not-json", "not-an-object"])
def test_an_unreadable_marker_of_the_home_that_keeps_the_copy_keeps_the_home_it_may_name(tmp_path, torn):
    """Whether the copy names this home is then unknown, and unknown is not "no": the home is shown unreadable, never
    offered or removed. With the copy gone nothing is left to name it, whatever that marker says."""
    root, source = _frozen(tmp_path)
    home, area, _operation = _two_homes(root, source, "thread")
    (area.parent / "checking.json").write_text(torn, encoding="utf-8")
    assert _listed(root)[home.name] == ("unreadable", "marker_unreadable")
    assert rp.retire_seat_home(root, home, OVER, {}) == "marker_unreadable" and home.is_dir()
    assert "cleanup_error" not in rc._release_area(area, {}) and not area.exists()
    assert _listed(root)[home.name] == ("offer", "")
    assert rp.retire_seat_home(root, home, OVER, {}) == "" and not home.exists()


@pytest.mark.parametrize("keeps", ["its own copy", "a copy kept elsewhere"])
def test_a_copy_under_the_older_folder_name_that_cannot_be_looked_at_is_still_a_copy(tmp_path, monkeypatch, keeps):
    """An install older than ``area.noindex`` may still hold a copy named ``area``. A look at that entry that fails (a
    disk error) is not its absence: neither the home that holds the copy nor the one the copy names is offered or
    removed while the look fails. The same look answering, it is the same hold; the copy gone, both homes go."""
    root, source = _frozen(tmp_path)
    home, area, _operation = _two_homes(root, source, "thread")
    older = area.rename(area.with_name("area"))
    asked = older.parent if keeps == "its own copy" else home
    lexists, lstat = os.path.lexists, Path.lstat

    def refused(path):
        if Path(path) == older:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return lstat(path)

    with monkeypatch.context() as fault:
        fault.setattr(os.path, "lexists", lambda path: Path(path) != older and lexists(path))  # it answers False on any error
        fault.setattr(Path, "lstat", refused)
        assert _listed(root)[asked.name] == ("in_use", "seat_checking")
        assert rp.retire_seat_home(root, asked, OVER, {}) == "in_use" and asked.is_dir()
    assert _listed(root)[asked.name] == ("in_use", "seat_checking")
    older.rename(tmp_path / "gone")
    assert _listed(root)[asked.name] == ("offer", "")
    assert rp.retire_seat_home(root, asked, OVER, {}) == "" and not asked.exists()


def test_the_listing_reads_one_marker_more_only_for_a_home_whose_copy_is_kept_elsewhere(tmp_path, monkeypatch):
    """The Storage page and the compression job list every seat home of an install. A home that points at no other
    costs its own marker; one whose copy another home keeps costs that home's marker too; the job, which leaves
    every home in place, reads none of them twice. Nothing is written: no lock is taken."""
    root, source = _frozen(tmp_path)
    home, area, _operation = _two_homes(root, source, "thread")
    plain = _seat(root, source, "op-done").parent
    assert rc.capture_seat_evidence(root, TASK, "op-done")["status"] == "retained"
    entries = sorted(home.parent.rglob("*"))
    read, real = [], Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *args, **kwargs: (
        read.append(self.parent.name) if self.name == "checking.json" else None) or real(self, *args, **kwargs))
    assert _listed(root) == {plain.name: ("offer", ""), home.name: ("in_use", "seat_checking"),
                             area.parent.name: ("in_use", "seat_checking")}
    assert sorted(read) == sorted([plain.name, home.name, area.parent.name, area.parent.name])
    read.clear()
    assert _listed(root, in_place=True)[home.name] == ("offer", "")
    assert sorted(read) == sorted([plain.name, home.name, area.parent.name])
    assert sorted(home.parent.rglob("*")) == entries


# ---- copies that no save of a Git tree covers (#5844): never finished, their repository gone, a folder's -------------


def _broken_off(tmp_path, monkeypatch, kind):
    """``(root, source, copy)``: an older release wrote directly in place and stopped after a few files."""
    root, source = _candidate(tmp_path) if kind == "git_tree" else _frozen(tmp_path)
    git = rc.copy_git

    def out_of_time(cmd, *, cwd, **kwargs):
        if "read-tree" not in cmd:
            return git(cmd, cwd=cwd, **kwargs)
        (Path(cwd) / "f.txt").write_bytes(b"v")
        raise subprocess.TimeoutExpired(cmd, 600)

    def full_volume(_view, area):
        area.mkdir()
        (area / "check.py").write_bytes(b"#")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as broken:
        broken.setattr(rc, "_next_area", lambda home: rc.unindexed(home, "area"))  # pre-staging layout
        broken.setattr(rc, "copy_git", out_of_time)
        broken.setattr(rc, "_copy_folder", full_volume)
        with pytest.raises(rc.CheckingAreaUnavailable, match="could not be created"):
            rc.prepare_seat_area(root, TASK, "op-1", source)
    home = rc.seat_dir(root, TASK, "op-1")
    assert json.loads((home / "checking.json").read_text(encoding="utf-8"))["materializing"] is True
    area = rc.unindexed(home, "area")
    assert area.is_dir()
    return root, source, area


@pytest.mark.parametrize("live", [{TASK}, set()], ids=["live_task", "ended_task"])
@pytest.mark.parametrize("kind, before", [("git_tree", ""), ("git_tree", "ended_run"), ("git_tree", "failed_capture"),
                                          ("directory", "")])
def test_a_copy_whose_making_broke_off_goes_at_once_and_can_be_made_again(tmp_path, monkeypatch, kind, before, live):
    """Nobody was ever given the path of a copy still marked as being made, so nothing in it is a reviewer's: the first pass
    that finds its lock free removes it, saves nothing and claims nothing, whatever its task does: a capture would take the
    files that were never written for a reviewer's removals, even beside a run of an earlier copy of the operation or the
    failed capture an older pass made of it. Git forgets the copy too, and the same operation can still be prepared, whole."""
    from ouroboros import task_source_store as tss

    root, source, area = _broken_off(tmp_path, monkeypatch, kind)
    if not live:
        seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch, settled=[area] if before else [])
    if before == "failed_capture":
        rc._capture_locked(root, TASK, "op-1", release=False)
    receipt, evidence = rc._receipt(root, TASK, "op-1"), sorted(area.parent.glob("evidence*"))
    assert receipt.get("status") == ("capture_failed" if before == "failed_capture" else None)
    report = rp.prune_review_checkouts(root, live)
    assert (report["released"], report["errors"], report["holds"]) == (1, [], []) and not area.exists()
    assert rc._receipt(root, TASK, "op-1") == receipt and sorted(area.parent.glob("evidence*")) == evidence
    assert not tss.container_path_for_task(root, TASK).exists()
    if kind == "git_tree":
        assert _git(tmp_path / "author", "worktree", "list", "--porcelain").count("worktree ") == 1
    again = Path(rc.prepare_seat_area(root, TASK, "op-1", source))
    assert again == area and "materializing" not in json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))
    assert _git(area, "write-tree").strip() == source["tree"] if kind == "git_tree" else (
        (area / "check.py").read_bytes() == b"# candidate\n")


@pytest.mark.parametrize("obstacle, reason", [
    ("being_made", "seat_busy"), ("start_pending_here", "run_open"), ("run_open_here", "run_open"),
    ("owner_keep", "owner_keep"), ("made_whole", "capture_unproven")])
def test_an_unfinished_copy_stays_while_somebody_can_be_in_it(tmp_path, monkeypatch, obstacle, reason):
    """The mark alone removes nothing: not under the lock of whoever is making the copy, not while a start or a run that may
    still be open names its folder, not against the owner's Keep. And without the mark the same copy is a copy somebody may
    have worked in."""
    from ouroboros import owner_keep

    root, _source, area = _broken_off(tmp_path, monkeypatch, "git_tree")
    seed_result(root, TASK, {"status": "running"})
    _custody(monkeypatch, **{"start_pending_here": {"pending": [area]}, "run_open_here": {"running": [area]}}.get(obstacle, {}))
    if obstacle == "owner_keep":
        owner_keep.set_owner_keep(root, TASK, keep=True, source={"basis": "test"})
    path = area.parent / "checking.json"
    marker = json.loads(path.read_text(encoding="utf-8"))
    if obstacle == "made_whole":
        path.write_text(json.dumps({key: value for key, value in marker.items() if key != "materializing"}), encoding="utf-8")
    with rc._seat_locked(area.parent) if obstacle == "being_made" else contextlib.nullcontext():
        report = rp.prune_review_checkouts(root, {TASK}, now=time.time() + LATER)
    assert (report["released"], report["errors"], _held(report)) == (0, [], [reason]) and (area / "f.txt").is_file()

    path.write_text(json.dumps(marker), encoding="utf-8")
    if obstacle == "owner_keep":
        owner_keep.set_owner_keep(root, TASK, keep=False, source={"basis": "test"})
    _custody(monkeypatch)
    assert rp.prune_review_checkouts(root, {TASK})["released"] == 1 and not area.exists()


# What a repository can hold that its raw bytes alone would misread: files Git writes with another line ending, by a rule
# of their own or as its config says, beside one whose endings are its content, a file it tracks although it ignores the
# name, a name outside ASCII.
AWKWARD = ((".gitattributes", b"*.cmd text eol=crlf\n*.native text\n"), ("run.cmd", b"@echo off\r\n"),
           ("lines.native", b"first\nsecond\n"), ("mixed.txt", b"first\r\nsecond\n"), ("tracked.log", b"kept\n"),
           ("\u0437\u0430\u043c\u0435\u0442\u043a\u0430.txt", b"note\n"))


def _orphaned(tmp_path, first=lambda copy: None, files=(), config=(), rules=""):
    """``(root, copy)``: the author's project, and with it the repository the copy was cut from, was deleted meanwhile, after
    what FIRST did in the copy. FILES join the project's, CONFIG (a key and its value) its Git config, RULES the attributes
    it keeps outside its tree."""
    from ouroboros.subagent_worktrees import _force_rmtree

    root, source = _candidate(tmp_path, (*AWKWARD, *files))
    if config:
        _git(tmp_path / "author", "config", *config)
    if rules:
        (tmp_path / "author" / ".git" / "info").mkdir(exist_ok=True)
        (tmp_path / "author" / ".git" / "info" / "attributes").write_text(rules, encoding="utf-8")
    area = Path(rc.prepare_seat_area(root, TASK, "op-1", source))
    assert (area / "run.cmd").read_bytes() == b"@echo off\r\n"
    first(area)
    _force_rmtree(tmp_path / "author")
    return root, area


def _other_endings(path):
    """Write a file again with the line endings it does not have."""
    lines = path.read_bytes()
    path.write_bytes(lines.replace(b"\r\n", b"\n") if b"\r" in lines else lines.replace(b"\n", b"\r\n"))


def _compared(monkeypatch):
    """The Git calls that compare a copy with the tree its review froze, each as it ended."""
    from ouroboros import workspace_residual as wr

    calls, git = [], wr._git

    def sent(copy, *args, **kwargs):
        assert "--stdin" not in args or kwargs["input_bytes"], "with nothing to read it waits on the server's own input"
        calls.append(git(copy, *args, **kwargs))
        return calls[-1]

    monkeypatch.setattr(wr, "_git", sent)
    return calls


@pytest.mark.parametrize("proof", ["ended_task", "own_run"])
@pytest.mark.parametrize("evidence", [(), (rc.EVIDENCE_DIRNAME, ".review-drive")], ids=["untouched", "with_evidence"])
def test_an_unchanged_copy_whose_repository_is_gone_goes_with_its_evidence_saved(tmp_path, monkeypatch, proof, evidence):
    """Git cannot compare a copy with a repository that no longer exists. The copy's own files still name the frozen tree when
    nobody changed them: nothing of theirs is left to save. Its receipt keeps the two evidence folders whole, for nothing
    tells a reviewer's note among the frozen inputs from them, and names what went with the repository, the reviewer's own
    commits. A removal that stops half way goes on that receipt. Git is silent in every command of the comparison: told of an
    object store that is gone, some versions warn early, which holds the copy, and others only in the last command. A trace
    Git is asked for elsewhere is no warning. A link to a folder is one entry, and a pipe holds nothing to save."""
    monkeypatch.setenv("GIT_TRACE", "1")
    linked = (("inputs/first.txt", b"first\n"), ("inputs/second.txt", b"second\n"), ("linked", "inputs"))
    root, area = _orphaned(tmp_path, files=() if os.name == "nt" else linked)  # Windows writes a plain file for a link
    kept = [f"{folder}/{name}" for folder in evidence for name in ("case/.git/config", "finding.txt")]
    for name in kept:
        (area / name).parent.mkdir(parents=True, exist_ok=True)
        (area / name).write_bytes(FINDING)
    if evidence and os.name != "nt":
        os.mkfifo(area / "pipe")
    if proof == "own_run":
        _custody(monkeypatch, settled=[area])
    else:
        seed_result(root, TASK, {"status": "completed"})
        _custody(monkeypatch)
    calls = _compared(monkeypatch)
    with monkeypatch.context() as stopped:
        _half_removed(stopped, area, gone=("f.txt",))
        report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
        assert {done.stderr for done in calls} == {b""}
        assert _held(report) == ["removal_failed"] and area.is_dir()
    receipt = rc._receipt(root, TASK, "op-1")
    assert (receipt["status"], receipt["gaps"]) == ("partial", [{"path": ".git", "reason": "repository_gone"}])
    assert "residual_capture" not in receipt
    assert {row["path"]: (Path(receipt["evidence_dir"]) / "files" / row["path"]).read_bytes()
            for row in receipt["named_evidence"]} == dict.fromkeys(kept, FINDING)
    assert rp.prune_review_checkouts(root, set(), now=time.time() + LATER)["released"] == 1 and not area.exists()


@pytest.mark.parametrize("edited", [False, True], ids=["as_checked_out", "edited"])
def test_line_endings_that_git_normalizes_hold_no_copy(tmp_path, monkeypatch, edited):
    """``git diff`` shows no change of a ``text`` file's line endings, and nothing tells which its checkout wrote: the
    project's own config may have chosen another system's, and it went with the repository. So a copy goes with either. A
    rule that went as well holds none where every file has the same line ending rule without it."""
    foreign = "lf" if os.linesep == "\r\n" else "crlf"
    root, area = _orphaned(tmp_path, config=("core.eol", foreign), rules="* -diff\nlines.native text\n")
    assert (b"\r" in (area / "lines.native").read_bytes()) is (foreign == "crlf")
    for name in ("lines.native", "run.cmd") if edited else ():
        _other_endings(area / name)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"], _held(report)) == (1, [], []) and not area.exists()


def test_a_name_git_treats_in_its_own_way_does_not_hold_an_unchanged_copy(tmp_path, monkeypatch):
    """Git leaves out the evidence FOLDER alone, so a tracked file of that name is on its list, and on macOS it lists composed
    a name the disk keeps decomposed. Both are files of the frozen tree like any other, so the copy goes."""
    composed = "\u0439.txt"
    root, area = _orphaned(tmp_path, files=((rc.EVIDENCE_DIRNAME, b"tracked regular file\n"), (composed, b"note\n")))
    if sys.platform == "darwin":
        (area / composed).rename(area / unicodedata.normalize("NFD", composed))
        assert composed not in os.listdir(area)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"], _held(report)) == (1, [], []) and not area.exists()
    assert rc._receipt(root, TASK, "op-1")["gaps"] == [{"path": ".git", "reason": "repository_gone"},
                                                       {"path": rc.EVIDENCE_DIRNAME, "reason": "evidence_root_not_directory"}]


@pytest.mark.parametrize("spelled", [".Review-Drive", ".REVIEW-EVIDENCE"])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside_the_evidence_folder"])
def test_evidence_under_another_spelling_goes_only_where_the_disk_takes_it_for_the_evidence_folder(tmp_path, monkeypatch, beside,
                                                                                                   spelled):
    """A disk that ignores case opens ``.Review-Drive`` as ``.review-drive``: the receipt saves it and the copy goes. On any
    other disk it is a folder of the reviewer's own that nothing would save, so the copy stays, a real ``.review-drive``
    beside it or not."""
    root, area = _orphaned(tmp_path)
    (area / spelled).mkdir()
    (area / spelled / "finding.txt").write_bytes(FINDING)
    one_folder = (area / spelled.lower()).exists()
    if beside:
        (area / spelled.lower()).mkdir(exist_ok=True)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"], area.exists()) == (int(one_folder), [], not one_folder)
    receipt = rc._receipt(root, TASK, "op-1")
    assert [(Path(receipt["evidence_dir"]) / "files" / row["path"]).read_bytes()
            for row in receipt.get("named_evidence", ())] == [FINDING] * one_folder


@pytest.mark.parametrize("folders", [(".review-drive",), (".review-drive", "case"), (".Review-Drive",)], ids="+".join)
def test_a_disk_that_numbers_no_entry_makes_no_other_folder_the_evidence_folder(tmp_path, monkeypatch, folders):
    """Where a disk answers 0 for every inode, any two of its folders look like one. The evidence folder is known by its exact
    name, and nothing else passes for it: the copy with a folder of the reviewer's own stays, and so does one whose folder
    only another spelling names."""
    root, area = _orphaned(tmp_path)
    for name in folders:
        (area / name).mkdir()
        (area / name / "finding.txt").write_bytes(FINDING)
    lstat = os.lstat

    def unnumbered(path, **kwargs):
        seen = lstat(path, **kwargs)
        if Path(os.fsdecode(path)).parent != area:
            return seen
        kind, (fields, more) = seen.__reduce__()
        return kind((fields[0], 0, *fields[2:]), more)

    monkeypatch.setattr(os, "lstat", unnumbered)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    exact = folders == (".review-drive",)
    assert (report["released"], report["errors"], area.exists()) == (int(exact), [], not exact)
    assert [row["path"] for row in rc._receipt(root, TASK, "op-1").get("named_evidence", ())] == [".review-drive/finding.txt"] * exact


@pytest.mark.parametrize("proof", ["ended_task", "own_run"])
@pytest.mark.parametrize("left", ["nothing", "work", "half_a_repository", "another_repository", "another_review",
                                  "its_repository", "its_unborn_repository"])
def test_an_empty_frozen_tree_does_not_pass_by_the_comparison(tmp_path, monkeypatch, proof, left):
    """Git knows the empty tree without its repository, so the seat's own capture could still write a patch, and its receipt
    let the copy go without a word of the commits that went with the repository. Such a copy is judged like any other, and
    it stays while its repository lacks the objects alone: that one was not deleted. It stays as well once another repository
    was made at the same address, which has objects but never knew the copy, even if a review of that one was registered where
    this copy had been: a patch would name neither those commits nor the ``.git`` folder Git leaves out. While its own
    repository stands, born or not, the work is saved and the copy goes."""
    from ouroboros import task_source_store as tss
    from ouroboros.subagent_worktrees import _force_rmtree

    root, _source = _candidate(tmp_path)
    author = tmp_path / "author"
    _git(author, "rm", "-rqf", ".")
    if left == "its_unborn_repository":
        _git(author, "update-ref", "-d", "HEAD")
    source = rc.freeze_checking_source(author, data_root=root, subject=rc.SUBJECT_INDEX)
    assert (source["tree"], source["parent"] == "") == (rc._EMPTY_TREE, left == "its_unborn_repository")
    area = Path(rc.prepare_seat_area(root, TASK, "op-1", source))
    if left.startswith("another_"):
        (area / "case" / ".git").mkdir(parents=True)
        (area / "case" / ".git" / "config").write_bytes(b"work\n")
    elif left not in ("nothing", "half_a_repository"):
        (area / "new.txt").write_bytes(b"work\n")
    if not left.startswith("its_"):
        _force_rmtree(author / ".git" / "objects" if left == "half_a_repository" else author)
    if left.startswith("another_"):
        author.mkdir()
        _git(author, "init", "-q")
    if left == "another_review":
        _git(author, "-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "--allow-empty", "-m", "other")
        _git(author, "worktree", "add", "-q", "--detach", str(tmp_path / "other" / "area.noindex"))
        recorded = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))["git"]["git_dir"]
        (author / ".git" / "worktrees" / "area.noindex").rename(recorded)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch, settled=[area] if proof == "own_run" else [])
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    receipt = rc._receipt(root, TASK, "op-1")
    if left == "nothing":
        assert (report["released"], _held(report), area.exists()) == (1, [], False)
        assert (receipt["status"], receipt["gaps"]) == ("partial", [{"path": ".git", "reason": "repository_gone"}])
    elif left.startswith("its_"):
        assert (report["released"], _held(report), area.exists()) == (1, [], False)
        assert (receipt["status"], receipt["gaps"]) == ("retained", [])
        saved = receipt["changed"] if proof == "own_run" else json.loads(tss.get_source_bytes(
            root, TASK, receipt["residual_capture"]["manifest"]))["files"]
        assert ("A\tnew.txt" if proof == "own_run" else "new.txt") in saved
    else:
        assert (report["released"], _held(report), area.exists()) == (0, ["capture_unproven"], True)
        assert receipt.get("status") == ("capture_failed" if proof == "own_run" else None)


@pytest.mark.parametrize("left", ["nothing", "work"])
@pytest.mark.parametrize("entry", ["lost", "another_worktrees"])
def test_a_project_cloned_again_does_not_answer_for_the_copy_of_the_one_it_replaced(tmp_path, monkeypatch, entry, left):
    """The same project cloned again to the same path has the frozen commit and tree, but neither Git's entry for the copy nor
    the commits that went with it, and under that entry's name another worktree can stand. A patch against it would name
    neither those commits nor the ``.git`` folder Git leaves out. So the seat's own capture refuses it, the save after it
    reads the copy's own files alone, and the copy goes only as nobody changed it. The other worktree stays as it was."""
    from ouroboros.subagent_worktrees import _force_rmtree

    root, _staged = _candidate(tmp_path)
    author, again = tmp_path / "author", tmp_path / "again"
    _git(author, "commit", "-qm", "the candidate")
    source = rc.freeze_checking_source(author, data_root=root, subject=rc.SUBJECT_INDEX)
    area = Path(rc.prepare_seat_area(root, TASK, "op-1", source))
    if left == "work":
        (area / "case" / ".git").mkdir(parents=True)
        (area / "case" / ".git" / "config").write_bytes(b"work\n")
    _git(tmp_path, "clone", "-q", "--no-local", str(author), str(again))
    _force_rmtree(author)
    again.rename(author)
    recorded = Path(json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))["git"]["git_dir"])
    other = tmp_path / "other" / recorded.name
    if entry == "another_worktrees":
        _git(author, "worktree", "add", "-q", "--detach", str(other))
        (other / "f.txt").write_bytes(b"somebody else's edit\n")
    assert recorded.is_dir() is (entry == "another_worktrees")
    _custody(monkeypatch, settled=[area])
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    receipt = rc._receipt(root, TASK, "op-1")
    if left == "nothing":
        assert (report["released"], _held(report), area.exists()) == (1, [], False)
        assert (receipt["status"], receipt["gaps"]) == ("partial", [{"path": ".git", "reason": "repository_gone"}])
    else:
        assert (report["released"], _held(report), receipt["status"]) == (0, ["capture_unproven"], "capture_failed")
        assert (area / "case" / ".git" / "config").read_bytes() == b"work\n"
    if entry == "another_worktrees":
        assert _git(other, "status", "--porcelain") == "M f.txt" and (other / "candidate.txt").is_file()


@pytest.mark.parametrize("where, rule, authored, written, edit", [
    ("tree", "working-tree-encoding=UTF-16LE", b"N\0O\0", b"N\0O\0", "\u4f4e".encode("utf-16-le")),
    ("tree", "filter=unspecified", b"no\n", b"NO\n", b"no\n"), ("tree", "ident", b"$Id$\n", b"$Id: ", b"$Id$\n"),
    ("tree", "ident", b"$Id$\n", b"$Id: ", b"$Id: a trial build $\n"),
    ("info", "working-tree-encoding=UTF-16LE", b"NO", b"N\0O\0", "\u4f4e".encode("utf-16-le")),
    ("config", "ident", b"$Id$\n", b"$Id: ", b"$Id$\n"),
    ("relative", "working-tree-encoding=UTF-16LE", b"NO", b"N\0O\0", "\u4f4e".encode("utf-16-le")),
    ("home", "ident", b"$Id$\n", b"$Id: ", b"$Id$\n")],
    ids=["encoding", "filter", "keyword", "words_in_a_keyword", "encoding_by_a_local_rule", "keyword_by_a_configured_file",
         "encoding_by_a_file_named_from_the_copy", "keyword_by_a_home_named_from_the_copy"])
def test_a_file_git_converts_on_checkout_holds_the_copy(tmp_path, monkeypatch, where, rule, authored, written, edit):
    """By a rule a checkout can write other words than the tree holds. Then a reviewer's edit can have the very bytes of the
    tree, as one letter in UTF-16 reads ``NO``, or bytes that Git takes back to them, as it drops what stands in a keyword;
    what a filter did went with the repository's config, and its driver may bear Git's own word for none. The rule itself
    may have gone too: a project keeps such rules in its tree, beside it in ``.git/info`` or in a file its config names, in
    full or from the checkout's own folder, and a relative home leads to the user's own file from there too. So such a
    file proves nothing and the copy stays, without being read."""
    rule = f"words.txt {rule}\n"
    (tmp_path / "rules").write_text(rule, encoding="utf-8")
    if where == "home":
        (tmp_path / "xdg" / "git").mkdir(parents=True)
        (tmp_path / "xdg" / "git" / "attributes").write_text(rule, encoding="utf-8")
        monkeypatch.setenv("XDG_CONFIG_HOME", "../../../../../xdg")  # from where a copy is written
    tree = "*.cmd text eol=crlf\n" + (rule if where == "tree" else "")
    named = {"config": str(tmp_path / "rules"), "relative": "../../../../../rules"}  # from where a copy is written
    root, area = _orphaned(tmp_path, files=((".gitattributes", tree.encode()), ("words.txt", authored)),
                           rules=rule if where == "info" else "", config=("filter.unspecified.smudge", "tr a-z A-Z")
                           if where == "tree" else ("core.attributesFile", named[where]) if where in named else ())
    words = area / "words.txt"
    assert words.read_bytes().startswith(written) and words.read_bytes() != edit
    words.write_bytes(edit)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    calls = _compared(monkeypatch)
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"], _held(report)) == (0, [], ["capture_unproven"])
    assert words.read_bytes() == edit and rc._receipt(root, TASK, "op-1") == {}
    assert not any("update-index" in done.args for done in calls)


@pytest.mark.parametrize("where, lost, left", [
    ("info", "sample.bin -text !ident\n", "sample.bin text ident"), ("home", "[attr]raw -text\n", "sample.bin text raw"),
    ("config", "", "*.BIN text")], ids=["a_local_rule", "a_macro_at_home", "the_case_of_a_pattern"])
def test_an_edit_of_line_endings_that_only_a_lost_rule_told_holds_the_copy(tmp_path, monkeypatch, where, lost, left):
    """A checkout keeps a file's line endings by a rule that can go with the repository: one beside the tree, a macro of the
    user's own, or its config's word on the case of names. The rules LEFT in the copy may call that file text. Then one more
    CR is an edit that Git told of while the repository stood, and that they take for none. No list of files names every such
    source, so the marker keeps the digest of what they all came to for each path, and a copy whose own rules come to
    something else stays."""
    if where == "home":
        (tmp_path / "xdg" / "git").mkdir(parents=True)
        (tmp_path / "xdg" / "git" / "attributes").write_text(lost, encoding="utf-8")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    def edited(copy):
        assert (copy / "sample.bin").read_bytes() == b"\x00\n\xff"
        (copy / "sample.bin").write_bytes(b"\x00\r\n\xff")
        assert _git(copy, "diff", "--name-only") == "sample.bin"

    root, area = _orphaned(tmp_path, edited, rules=lost if where == "info" else "",
                           config=("core.ignorecase", "false") if where == "config" else (),
                           files=((".gitattributes", f"*.cmd text eol=crlf\n{left}\n".encode()), ("sample.bin", b"\x00\n\xff")))
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"], _held(report)) == (0, [], ["capture_unproven"])
    assert (area / "sample.bin").read_bytes() == b"\x00\r\n\xff" and rc._receipt(root, TASK, "op-1") == {}


@pytest.mark.parametrize("silent", ["an_older_marker", "git_warned"])
def test_an_unchanged_copy_stays_when_its_marker_does_not_say_what_the_checkout_wrote(tmp_path, monkeypatch, silent):
    """The rules a checkout went by can go with the repository, so only the marker of the copy can still say that they
    converted nothing. One an older body wrote does not say it, nor one whose question Git answered with a warning, although
    that copy is made as any other. Nothing else tells an edit from what the checkout wrote, so the copy stays, unread."""
    root, area = _orphaned(tmp_path, rules="!f.txt ident\n" if silent == "git_warned" else "")
    path = area.parent / "checking.json"
    marker = json.loads(path.read_text(encoding="utf-8"))
    if silent == "an_older_marker":
        marker["git"].pop("unconverted", None)
        path.write_text(json.dumps(marker), encoding="utf-8")
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    calls = _compared(monkeypatch)
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"], _held(report)) == (0, [], ["capture_unproven"])
    assert (area / "f.txt").read_bytes() == b"v0\n" and rc._receipt(root, TASK, "op-1") == {} and not calls


TREE_TELLS = ("changed", "changed_in_line_endings", "changed_in_a_keyword", "added", "removed", "all_removed", "ignored_output")


@pytest.mark.parametrize("left", [*TREE_TELLS, "own_repository", "own_repository_on_top", "refused_name", "unlistable",
                                  "link_among_the_inputs", "git_folder", "git_file", "git_link", "git_in_capitals",
                                  "git_folder_beside_evidence_file"])
def test_a_changed_copy_whose_repository_is_gone_stays_and_is_read_once(tmp_path, monkeypatch, left):
    """What a reviewer left in such a copy cannot be told from the frozen files any more, so it stays with its typed reason,
    whatever its age. Reading it whole again would give the same answer, so the process does that once, and not at all
    while the task lives. A changed file names another tree, by its line endings too where no rule lets Git normalize them.
    So do words in a keyword, though the tree's own rule would drop them, where the project had lifted that rule for its
    checkouts. What Git leaves out names the frozen one: it warns of that, except of a ``.git`` that is no repository, for
    which no other file makes up, not even a tracked one with the evidence folder's name."""
    if left == "unlistable" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("this user lists every folder")
    beside = {"git_folder_beside_evidence_file": ((rc.EVIDENCE_DIRNAME, b"tracked regular file\n"),),
              "changed_in_a_keyword": ((".gitattributes", b"*.cmd text eol=crlf\nf.txt ident\n"), ("f.txt", b"$Id$\n"))}
    root, area = _orphaned(tmp_path, files=beside.get(left, ()), rules="f.txt !ident\n" if left == "changed_in_a_keyword" else "")
    if left == "changed_in_a_keyword":
        assert (area / "f.txt").read_bytes() == b"$Id$\n"
        (area / "f.txt").write_bytes(b"$Id: a trial build $\n")
    elif left == "removed":
        (area / "f.txt").unlink()
    elif left == "all_removed":
        for path in area.iterdir():
            if path.name != ".git":
                path.unlink()
    elif left == "own_repository":
        (area / "inner").mkdir()
        _git(area / "inner", "init", "-q")
        (area / "inner" / "work.txt").write_bytes(b"work\n")
    elif left in ("link_among_the_inputs", "git_link"):
        link = area / {"link_among_the_inputs": ".review-drive/failing", "git_link": "case/.git"}[left]
        link.parent.mkdir()
        try:
            link.symlink_to("run-b.txt")
        except OSError:  # Windows without the privilege
            pytest.skip("this user makes no links")
    elif left == "own_repository_on_top":
        (area / ".git").unlink()
        _git(area, "init", "-q")
    elif left == "unlistable":
        (area / "closed").mkdir()
        (area / "closed" / "work.txt").write_bytes(b"work\n")
        (area / "closed").chmod(0)
    elif left == "changed_in_line_endings":
        _other_endings(area / "mixed.txt")
    else:
        name = {"changed": "candidate.txt", "added": "new.txt", "ignored_output": "run.log", "refused_name": "notes/GIT~1",
                "git_folder": "case/.git/config", "git_file": "case/.git", "git_in_capitals": "case/.GIT/config",
                "git_folder_beside_evidence_file": "case/.git/config"}[left]
        (area / name).parent.mkdir(parents=True, exist_ok=True)  # beside ``.git``, Windows can take GIT~1 for ``.git`` itself
        (area / name).write_bytes(b"work\n")
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch)
    calls = _compared(monkeypatch)
    try:
        assert _held(rp.prune_review_checkouts(root, {TASK}, now=time.time() + LATER)) == ["capture_unproven"] and not calls
        for _pass in range(2):
            report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
            assert (report["released"], report["errors"], _held(report)) == (0, [], ["capture_unproven"])
        assert (area / ".git").exists() and rc._receipt(root, TASK, "op-1") == {}
    finally:
        if left == "unlistable":
            (area / "closed").chmod(0o700)
    trees = [done.stdout.decode().strip() for done in calls if "write-tree" in done.args]
    frozen = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))["source"]["tree"]
    assert len(trees) == 1 and (trees[0] != frozen) is (left in TREE_TELLS)


def test_a_copy_without_a_repository_goes_on_the_receipt_it_has_unread(tmp_path, monkeypatch):
    """Its seat's own capture saved the work while the repository stood: nothing about the copy is left to prove."""
    root, area = _orphaned(tmp_path, first=lambda copy: ((copy / "candidate.txt").write_bytes(b"edited\n"),
                                                         rc._capture_locked(tmp_path / "data", TASK, "op-1", release=False)))
    _custody(monkeypatch)
    asked = []
    monkeypatch.setattr("ouroboros.workspace_residual._frozen_work", lambda *copy: asked.append(copy) or {})
    assert rp.prune_review_checkouts(root, {TASK})["released"] == 1 and not area.exists() and not asked
    assert "M\tcandidate.txt" in rc._receipt(root, TASK, "op-1")["changed"]


def _folder_copy(tmp_path, layout):
    """``(root, copy, operation)`` of a seat that reviews no Git tree, a reviewer's work in it: a skill's folder, or a plan
    thread's own folder beside an ordinary one (``..._home_gone``: a cleanup removed the home of its operation)."""
    root, source = _frozen(tmp_path)
    if layout == "skill":
        return root, _seat(root, source, "op-1"), "op-1"
    folder = {"kind": "workspace", "root": str(tmp_path / "subject")}
    area = Path(rc.thread_seat_area(root, TASK, "plan_review:seat", folder, operation_id="turn-1"))
    (area / rc.EVIDENCE_DIRNAME).mkdir()
    (area / rc.EVIDENCE_DIRNAME / "out.log").write_bytes(FINDING)
    if layout.endswith("home_gone"):
        shutil.rmtree(rc.seat_dir(root, TASK, "turn-1"))
    return root, area, "turn-1"


@pytest.mark.parametrize("layout, own_run", [("skill", False), ("thread", False), ("thread_home_gone", False),
                                             ("thread_home_gone", True)])
def test_a_folders_copy_leaves_with_its_ended_task_on_its_own_capture(tmp_path, monkeypatch, layout, own_run):
    """No Git holds such a copy, so its seat's own capture is its save, against the view it was copied from. It gets it as a
    Git tree's copy does: past the retention term, once its task is over, with a receipt where the operation's reader
    looks. A copy whose own run ended goes the same way when a cleanup removed the home that run's capture needs."""
    root, area, operation = _folder_copy(tmp_path, layout)
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch, settled=[area] if own_run else [])
    assert _held(rp.prune_review_checkouts(root, set())) == ["younger_than_retention"] and rc._receipt(root, TASK, operation) == {}
    report = rp.prune_review_checkouts(root, set(), now=time.time() + LATER)
    assert (report["released"], report["errors"]) == (1, []) and not area.exists()
    receipt = rc._receipt(root, TASK, operation)
    kept = Path(receipt["evidence_dir"]) / "files"
    assert receipt["status"] == "retained" and (kept / rc.EVIDENCE_DIRNAME / "out.log").is_file()
    assert layout != "skill" or (kept / "check.py").read_bytes() == EDIT


@pytest.mark.parametrize("obstacle, reasons", [
    ("owner_live", ["capture_unproven"]), ("pseudo_owner", ["capture_unproven"]), ("remote_seat", ["capture_unproven"]),
    ("unknown_kind", ["capture_unproven"] * 2), ("run_open_elsewhere", ["run_open"]),
    ("nothing_to_compare_with", ["capture_failed"] * 2)])
def test_a_folders_copy_stays_while_it_can_be_used_or_its_capture_fails(tmp_path, monkeypatch, obstacle, reasons):
    """The same conditions hold a folder's copy as a Git tree's, and a capture that fails keeps it, pass after pass."""
    root, area, _operation = _folder_copy(tmp_path, "skill")
    path = area.parent / "checking.json"
    marker = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**marker, **{"pseudo_owner": {"task_id": "api_skill_review"}, "remote_seat": {"remote": True},
                                             "unknown_kind": {"source": {"kind": "other"}}}.get(obstacle, {})}), encoding="utf-8")
    if obstacle == "nothing_to_compare_with":
        shutil.rmtree(marker["source"]["view"])
    seed_result(root, TASK, {"status": "completed"})
    _custody(monkeypatch, running=[tmp_path / "another-folder"] if obstacle == "run_open_elsewhere" else [])
    for reason in reasons:
        report = rp.prune_review_checkouts(root, {TASK} if obstacle == "owner_live" else set(), now=time.time() + LATER)
        assert (report["released"], _held(report)) == (0, [reason]) and (area / "check.py").read_bytes() == EDIT


def _receipted_kept_copy(tmp_path, monkeypatch, operation="op-1"):
    """A directory seat captured with ``release=False``: its receipt stands, its copy is still there."""
    root, source = _frozen(tmp_path)
    area = _seat(root, source, operation)
    with rc._seat_locked(rc.seat_dir(root, TASK, operation)) as held:
        assert held and rc._capture_locked(root, TASK, operation, release=False)["status"] == "retained"
    assert area.is_dir() and rc._receipt(root, TASK, operation)["status"] == "retained"
    _custody(monkeypatch, settled=[area])
    return root, area


def test_an_unreadable_receipt_keeps_the_copy_with_a_typed_reason(tmp_path, monkeypatch):
    """A receipt that cannot be read is not "nothing saved yet": the prune neither re-saves nor removes the
    copy over a save that may already stand for it, and keeps it as ``receipt_unreadable`` (#5840). Once the
    read works again the same pass releases it on the first receipt."""
    root, area = _receipted_kept_copy(tmp_path, monkeypatch)
    summary = Path(rc._receipt(root, TASK, "op-1")["evidence_dir"]) / "summary.json"
    kept = summary.read_bytes()
    with monkeypatch.context() as fault:
        _unreadable_summary(fault)
        report = rp.prune_review_checkouts(root, set())
        assert (report["released"], _held(report)) == (0, ["receipt_unreadable"])
    assert area.is_dir() and (area / "check.py").read_bytes() == EDIT
    assert summary.read_bytes() == kept and [path.name for path in area.parent.glob("evidence*")] == ["evidence"]
    assert rp.prune_review_checkouts(root, set())["released"] == 1 and not area.exists()
    assert rc._receipt(root, TASK, "op-1")["status"] == "retained"


def test_save_unreceipted_keeps_the_copy_when_its_receipt_cannot_be_read_back(tmp_path, monkeypatch):
    """The save path's own read-back distinguishes unreadable from absent: an unreadable receipt keeps the
    copy with a typed reason instead of reporting a save that cannot be verified (#5840)."""
    root, area = _receipted_kept_copy(tmp_path, monkeypatch)
    marker = json.loads((area.parent / "checking.json").read_text(encoding="utf-8"))
    summary = Path(rc._receipt(root, TASK, "op-1")["evidence_dir"]) / "summary.json"
    kept = summary.read_bytes()
    with monkeypatch.context() as fault:
        _unreadable_summary(fault)
        assert rp._save_unreceipted(root, area.parent, area, marker, "op-1") == ({}, "receipt_unreadable")
    assert area.is_dir() and summary.read_bytes() == kept
