"""TZ-1 A: ``task_custody.settle_child_drive`` is the one owner that deletes a task's own
execution drive. It deletes only after the canonical row durably holds the drive's
deliverables (recorded identity first), unread mail and receipts, re-read after the write;
anything missing, unreadable or mismatched keeps the drive, and a restore converges."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import (
    artifacts, drive_use, headless, launch_custody, observability, owned_shutdown, owner_mailbox, process_census,
    process_custody, store, task_custody,
)
from ouroboros.outcome_receipt_store import read_verification_receipts, verification_receipts_path
from ouroboros.outcomes import append_verification_receipt
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.utils import append_jsonl
from supervisor import queue
from tests._child_drive_fixtures import TASK, _cancelled_with_capture, _capture, _drive, _pending_foreground, _settle, not_live
from tests._store_shared import unreadable_result


def _canonical(data: Path, name: str, task: str = TASK) -> Path:
    return artifacts.task_artifact_dir_path(data, task) / name


@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_a_finished_grandchild_waits_for_its_live_tree_and_then_settles(tmp_path, kind):
    data = tmp_path / "data"
    drive = _drive(data, kind)
    (drive / "only-copy").write_bytes(b"still used by another branch")
    write_task_result(data, "lead", "completed")
    write_task_result(data, "middle", "completed", parent_task_id="lead", root_task_id="lead")
    write_task_result(data, TASK, "cancelled", parent_task_id="middle", root_task_id="lead",
                      delegation_role="subagent", child_drive_root=str(drive))
    write_task_result(data, "sibling", "interrupted", parent_task_id="lead", root_task_id="lead")
    other = _drive(data, kind, "unrelated")
    write_task_result(data, "unrelated", "completed", child_drive_root=str(other))

    assert _settle(data, drive)["reason"] == "related_work_active"
    assert (drive / "only-copy").read_bytes() == b"still used by another branch"
    assert task_custody.settle_child_drive(data, "unrelated", other, live=not_live)["status"] == "removed"
    write_task_result(data, "sibling", "completed")
    assert _settle(data, drive)["status"] == "removed"


def _bound_continue(data):
    from ouroboros.owner_continue import claim_on_predecessor

    binding = {"predecessor_task_id": "lead", "successor_task_id": "next", "action_nonce": "press-retention"}
    claim_on_predecessor(data, "lead", binding["action_nonce"], binding)
    return binding


def test_continue_bound_before_publication_wins_against_the_drive_move(tmp_path):
    from ouroboros.owner_continue import binding_sha

    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, "lead", "failed", reason_code="provider_failure")
    write_task_result(data, TASK, "completed", parent_task_id="lead", root_task_id="lead",
                      delegation_role="subagent", child_drive_root=str(drive))
    claim = {}

    @contextmanager
    def guard():
        claim.update(_bound_continue(data))  # actual claim between preparation and Phase B
        yield True

    assert _settle(data, drive, guard=guard)["reason"] == "canonical_changed" and drive.is_dir()
    assert load_task_result(data, "lead")["continued_by"]["binding"] == claim
    assert _settle(data, drive)["reason"] == "continuation_pending"
    write_task_result(data, "next", "running", root_task_id="next",
                      continuation_admission={"binding": claim, "binding_sha256": binding_sha(claim)})
    assert load_task_result(data, "lead")["continued_by"]["state"] == "bound", "the later mark can lag the receipt"
    assert _settle(data, drive)["reason"] == "related_work_active"
    write_task_result(data, "next", "completed")
    write_task_result(data, "different", "running", metadata={"continuation": {"predecessor_task_id": "lead"}})
    assert _settle(data, drive)["status"] == "removed", "unauthenticated continuation metadata holds nothing"


@pytest.mark.parametrize("meanwhile", ["the root's own history is carried home", "a Continue binds the work first", "a Continue comes second"])
def test_a_removal_meets_a_continue_in_the_rows_and_awaits_no_lock_of_the_root(tmp_path, monkeypatch, meanwhile):
    """A large work's root has its history copied and compressed for hours after the work ended, under its custody lock:
    that kept every helper's folder of the work. The removal needs that lock for nothing. A Continue binds the work by one
    write of the root's row: before the removal's barrier on that store the folder stays; from there to the move itself the
    claim cannot be written, and lands after it, as one made any time later."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, "lead", "failed", reason_code="provider_failure")
    write_task_result(data, TASK, "completed", parent_task_id="lead", root_task_id="lead", delegation_role="subagent",
                      child_drive_root=str(drive))
    real_move, second = os.replace, []

    def claim_without_waiting():
        try:
            with store.acquisition_budget(0):
                second.append(_bound_continue(data))
        except store.StoreBusy as busy:
            second.append(busy)

    def move(source, destination):
        if meanwhile == "a Continue comes second" and Path(source) == drive.parent:
            other = threading.Thread(target=claim_without_waiting)
            other.start()
            other.join(30)
        return real_move(source, destination)

    monkeypatch.setattr(os, "replace", move)
    guard = _queue_guard(lambda _entry: meanwhile == "a Continue binds the work first" and _bound_continue(data))
    busy_root = task_custody.task_custody_lock(data, "lead") if meanwhile.startswith("the root's") else nullcontext(True)
    with busy_root as held:
        assert held
        outcome = _settle(data, drive, guard=guard)

    if meanwhile == "a Continue binds the work first":
        assert (outcome["status"], outcome["reason"]) == ("retained", "canonical_changed") and drive.is_dir()
        return
    assert outcome["status"] == "removed" and not drive.exists()
    assert [type(answer) for answer in second] == ([store.StoreBusy] if meanwhile == "a Continue comes second" else [])
    assert _bound_continue(data) and load_task_result(data, "lead")["continued_by"]["state"] == "bound"


@pytest.mark.parametrize("legacy", ["receipt", "admitted_hint"])
def test_continue_successor_drive_waits_for_predecessors_other_live_members(tmp_path, legacy):
    from ouroboros.owner_continue import binding_sha, mark_claim_admitted

    data = tmp_path / "data"
    drive = _drive(data, "task_drives")
    write_task_result(data, "lead", "failed", reason_code="provider_failure")
    binding = _bound_continue(data)
    hint = {"predecessor_task_id": "lead"}
    if legacy == "receipt":
        hint["admission"] = {"binding": binding, "binding_sha256": binding_sha(binding)}
    else:
        mark_claim_admitted(data, "lead", binding["action_nonce"])
    write_task_result(data, "next", "completed", metadata={"continuation": hint})
    write_task_result(data, TASK, "completed", parent_task_id="next", root_task_id="next")
    write_task_result(data, "sibling", "running", parent_task_id="lead", root_task_id="lead")
    assert _settle(data, drive)["reason"] == "related_work_active" and drive.is_dir()
    write_task_result(data, "sibling", "completed")
    assert _settle(data, drive)["status"] == "removed"


@pytest.mark.parametrize("event", ["new_member", "scope_outcome", "launch_pending"])
def test_late_family_evidence_keeps_the_published_drive_at_its_address(tmp_path, monkeypatch, event):
    from ouroboros import platform_layer, process_census
    from ouroboros.process_scope import UNVERIFIED_DENIED

    data, drive, record = _cancelled_with_capture(tmp_path, "task_drives")
    write_task_result(data, "lead", "completed")
    write_task_result(data, TASK, "cancelled", parent_task_id="lead", root_task_id="lead")
    write_task_result(data, "sibling", "completed", parent_task_id="lead", root_task_id="lead")
    pid, birth = 4123, "Fri Nov 22 15:00:00 2019"
    gone = False
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda read_pid: read_pid == pid and gone)

    @contextmanager
    def publish_before_lock():
        if event == "new_member":
            write_task_result(data, "late", "running", parent_task_id="sibling", root_task_id="lead")
        elif event == "launch_pending":
            assert _pending_foreground(data, monkeypatch, pid) is not None
        else:
            write_task_result(data, "sibling", "completed", process_scope={
                "marker_role": "task", "settled": True,
                "unverified": [{"pid": pid, "birth": birth, "reason": UNVERIFIED_DENIED}]})
        yield True

    assert _settle(data, drive, guard=publish_before_lock)["reason"] == (
        "task_process_exit_unconfirmed" if event == "launch_pending" else "canonical_changed")
    assert drive.is_dir() and _canonical(data, record["name"]).is_file()
    if event == "new_member":
        assert _settle(data, drive)["reason"] == "related_work_active"
        write_task_result(data, "late", "completed")
    elif event == "launch_pending":
        assert _settle(data, drive)["reason"] == "task_process_exit_unconfirmed"
        gone = True
    else:
        identity = process_census._Identity(process_census.IDENTITY_ALIVE, birth)
        monkeypatch.setattr(process_census, "read_identities", lambda ids: {item: identity for item in ids})
        assert _settle(data, drive)["reason"] == "owner_processes_live"
        identity = process_census._Identity(process_census.IDENTITY_ABSENT)
    assert _settle(data, drive)["status"] == "removed"


def test_a_measured_launch_keeps_its_family_drive_until_its_record_and_tree_are_read(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown, platform_layer, process_census, process_custody, process_scope, workspace_executor

    data, drive, artifact = _cancelled_with_capture(tmp_path, "task_drives")
    write_task_result(data, "lead", "completed")
    write_task_result(data, TASK, "cancelled", parent_task_id="lead", root_task_id="lead")
    write_task_result(data, "sibling", "completed", parent_task_id="lead", root_task_id="lead")
    pid, member = 7_004_123, 7_004_124
    birth = "Fri Nov 22 15:00:00 2019"
    marker = process_census.mint_marker(process_census.LAUNCH_SCOPE_PREFIX)
    # Only the launch is POSIX. Keep the host's file locks native throughout settlement.
    for module in (process_custody, workspace_executor):
        monkeypatch.setattr(module, "IS_WINDOWS", False)
    monkeypatch.setattr(process_scope, "_pl", SimpleNamespace(
        IS_WINDOWS=False, IS_LINUX=False, current_process_group_id=lambda: 7_000_000))
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda candidate: candidate == pid)
    monkeypatch.setattr(process_custody, "spared_daemon_roots", lambda _root: set())
    monkeypatch.setattr(process_scope, "read_identities", lambda pids, **_kw: {
        item: process_census._Identity(process_census.IDENTITY_ABSENT) for item in pids})
    rows = {member: process_census._Row(member, 1, member, birth, process_census.birth_epoch(birth), markers={marker})}
    monkeypatch.setattr(process_scope, "census", lambda *_a, **_kw: rows)
    path = _pending_foreground(data, monkeypatch, pid, scope_marker=marker, host_birth=birth)
    assert path is not None

    assert _settle(data, drive)["reason"] == "owner_processes_live", "the leader exited, its marked descendant did not"
    with monkeypatch.context() as unreadable:
        unreadable.setattr(workspace_executor, "_load_process_record", lambda _path: None)
        assert _settle(data, drive)["reason"] == "task_process_custody_unreadable" and drive.is_dir()

    rows.clear()  # a later synthetic census proves the member gone
    @contextmanager
    def unlink_after_proof():
        path.unlink()  # the real executor retires its file before removing the ownership-index row
        yield True

    assert _settle(data, drive, guard=unlink_after_proof)["reason"] == "task_process_exit_unconfirmed"
    assert drive.is_dir() and _canonical(data, artifact["name"]).is_file()
    assert owned_shutdown.forget_executor_process(path)
    assert _settle(data, drive)["status"] == "removed"


def test_a_verified_timeout_retry_holds_a_child_until_the_new_attempt_is_over(tmp_path):
    from tests._cancel_intents_shared import _write_root_retry_pair

    data = tmp_path / "data"
    drive = _drive(data, "task_drives")
    _write_root_retry_pair(data, "lead", "retry")
    write_task_result(data, TASK, "completed", parent_task_id="lead", root_task_id="lead",
                      delegation_role="subagent", child_drive_root=str(drive))
    assert _settle(data, drive)["reason"] == "related_work_active"
    write_task_result(data, "retry", "completed")
    assert _settle(data, drive)["status"] == "removed", "the earlier interrupted attempt is proven superseded"


@pytest.mark.parametrize(("status", "reason"), [("running", "related_work_active"), ("completed", "canonical_changed")])
def test_a_family_change_during_unanswered_mail_settlement_restarts_the_retention_proof(tmp_path, monkeypatch, status, reason):
    from ouroboros import unanswered_owner_mail
    from ouroboros.retention import task_result_timestamp

    data, drive, record = _cancelled_with_capture(tmp_path, "task_drives")
    old = "2026-12-01T00:00:00Z"
    write_task_result(data, "lead", "completed", finished_at=old)
    write_task_result(data, TASK, "cancelled", parent_task_id="lead", root_task_id="lead", finished_at=old)
    cutoff = task_result_timestamp({"finished_at": old}) + 1
    actual = unanswered_owner_mail.settle_unanswered_owner_words

    def settle(root, task_id, **kwargs):
        result = actual(root, task_id, **kwargs)
        if task_id == TASK and kwargs.get("result") is None:
            assert _canonical(data, record["name"]).is_file(), "Phase A's publication already happened"
            write_task_result(data, "late", status, parent_task_id="lead", root_task_id="lead",
                              finished_at="2026-12-02T00:00:00Z")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(unanswered_owner_mail, "settle_unanswered_owner_words", settle)
        assert _settle(data, drive, related_cutoff=cutoff)["reason"] == reason
    assert drive.is_dir() and _canonical(data, record["name"]).is_file()
    if status == "running":
        write_task_result(data, "late", "completed")
    assert _settle(data, drive, related_cutoff=cutoff + 86400)["status"] == "removed"


@pytest.mark.parametrize("debt,boundary", [("start", "published"), ("capture", "published"),
                                           ("start", "move"), ("capture", "move")])
def test_late_delegated_debt_holds_until_its_publisher_clears_it(tmp_path, monkeypatch, debt, boundary):
    from ouroboros import delegate_custody as custody, drive_use

    data, drive, record = _cancelled_with_capture(tmp_path, "task_drives")
    write_task_result(data, "lead", "completed")
    write_task_result(data, TASK, "cancelled", parent_task_id="lead", root_task_id="lead")
    member = {"task_id": "lead", "root_task_id": "lead"}
    start = {**member, "invocation_id": "inv-late"}
    run = {**member, "run_id": "run-late", "execution_root": str(tmp_path / "capture-workspace")}
    job = {"id": "capture-late"}
    if debt == "capture":
        assert custody.emit(data, custody.STARTED, run)
        assert custody.emit(data, custody.SETTLED, {**run, "state": "succeeded"})

    def publish():
        assert _canonical(data, record["name"]).is_file(), "Phase A has already published"
        if debt == "start":
            assert custody.emit(data, custody.START_REQUESTED, {**start, "request": {"prompt": "fixture"}})
        else:
            assert custody.emit(data, custody.CAPTURE_JOB_CHANGED, {
                **run, "expected_id": "", "outcome": {**job, "state": "pending"}})

    def after(function):
        def crossed(*args, **kwargs):
            result = function(*args, **kwargs)
            publish()
            return result
        return crossed

    @contextmanager
    def publish_before_lock():
        publish()
        yield True

    with monkeypatch.context() as patch:
        if boundary == "published":
            patch.setattr(drive_use.DriveUse, "for_move", after(drive_use.DriveUse.for_move))
        # An open start that could still have written names its own hold class (#6952); a still-owed capture is
        # the work's open run, named as related work always was.
        expected = "open_start_unanswered" if debt == "start" else "related_work_active"
        assert _settle(data, drive, guard=publish_before_lock if boundary == "move" else None)[
            "reason"] == expected
    assert drive.is_dir()
    if debt == "start":
        assert custody.emit(data, custody.START_FAILED, {**start, "definite": True, "error": "fixture refused"})
    else:
        for state in ("ready", "consumed"):
            assert custody.emit(data, custody.CAPTURE_JOB_CHANGED, {
                **run, "expected_id": job["id"], "outcome": {**job, "state": state}})
            if state == "ready":
                assert _settle(data, drive)["reason"] == "related_work_active"
    assert _settle(data, drive)["status"] == "removed"


@pytest.mark.parametrize("where", ["canonical", "execution"])
def test_denied_scope_keeps_the_drive_until_its_saved_birth_exits(tmp_path, monkeypatch, where):
    from ouroboros import process_census as pc
    from ouroboros.process_scope import UNVERIFIED_DENIED

    data = tmp_path / "data"
    drive = _drive(data, "task_drives")
    (drive / "unreleased").touch()
    pid, birth = 4123, "Fri Nov 22 15:00:00 2019"
    write_task_result(data, TASK, "cancelled", child_drive_root=str(drive))
    write_task_result(data if where == "canonical" else drive, TASK, "cancelled", process_scope={
        "marker_role": "task", "settled": True, "unverified": [{"pid": pid, "birth": birth, "reason": UNVERIFIED_DENIED}]})
    evidence = pc._Identity(pc.IDENTITY_ALIVE, birth)

    def read(requested):
        assert set(requested) == {pid}, "query only the identity we hold, not the process table"
        return {pid: evidence}

    monkeypatch.setattr(pc, "read_identities", read)
    assert _settle(data, drive)["reason"] == "owner_processes_live"
    evidence = pc._Identity(pc.IDENTITY_UNREADABLE)
    assert _settle(data, drive)["reason"] == "task_process_exit_unconfirmed"
    assert (drive / "unreleased").is_file()
    evidence = pc._Identity(pc.IDENTITY_ALIVE, "Fri Nov 22 15:01:00 2019")
    assert _settle(data, drive)["status"] == "removed", "a reused PID is no longer the recorded owner"


# ---- launches elsewhere -----------------------------------------------------------------------------------------
# Every task's launch, exit and stop moves the installation's process ledger, ownership set and pending copies.
# These tests drive the pruner as the automatic pass calls it and as Storage -> Free does, in both drive layouts.


def _finished_family(tmp_path, kind):
    """A finished work: its lead, this task with a drive of ``kind`` it ran in, and a sibling."""
    data = tmp_path / "data"
    drive = _drive(data, kind)
    (drive / "state").mkdir(exist_ok=True)  # where a task that ran keeps its store and its own process ledger
    write_task_result(data, "lead", "completed")
    write_task_result(data, TASK, "completed", parent_task_id="lead", root_task_id="lead", child_drive_root=str(drive))
    write_task_result(data, "sibling", "completed", parent_task_id="lead", root_task_id="lead")
    return data, drive


def _process_table(monkeypatch):
    """What the custody readers see of processes: ``table[pid]`` is the birth of the process on that pid, None when
    it cannot be read, and no entry once it is gone. ``table.asked`` collects every pid a reader named."""
    class Table(dict):
        pass

    def born(row):
        return (row.get("fingerprint") or {}).get("start_time")

    def identities(pids):
        pids = list(pids)
        table.asked.update(pids)
        return {pid: process_census._Identity(
            process_census.IDENTITY_ABSENT if pid not in table else
            process_census.IDENTITY_UNREADABLE if table[pid] is None else process_census.IDENTITY_ALIVE) for pid in pids}

    table = Table()
    table.asked = set()
    monkeypatch.setattr(process_custody, "IS_WINDOWS", False)
    monkeypatch.setattr(process_census, "read_identities", identities)
    monkeypatch.setattr(launch_custody, "_exit_proven", lambda pid: pid not in table)
    monkeypatch.setattr(process_custody, "process_fingerprint_matches",
                        lambda row, *, require_measured=False: table.get(row["pid"]) is not None and table[row["pid"]] == born(row))
    monkeypatch.setattr(process_custody, "measured_identity_mismatch",
                        lambda row: {"mismatches": ["start_time"]} if table.get(row["pid"]) not in (None, born(row)) else {})
    return table


class _Elsewhere:
    """Launches of a task outside the family, one a call, each written as its real writer moves that carrier: the
    ledger row ``record_process`` appends, the ownership set its registration replaces under the ledger lock, or
    the pending copy a contended registration leaves."""

    def __init__(self, data, carrier):
        self.data, self.carrier, self.pids, self.paused, self.clock = data, carrier, [], False, 0

    def __call__(self, *_):
        if self.paused:
            return
        self.pids.append(7_466_000 + len(self.pids))
        row = {"pid": self.pids[-1], "owner_task": "elsewhere", "purpose": "query_data", "scope": "task"}
        if self.carrier == "ledger":
            assert append_jsonl(process_custody.ledger_path(self.data), row)
        else:
            assert owned_shutdown.record_ledgered_process(self.data, row, contended=self.carrier == "pending")
        if self.carrier == "pending":
            # A folder has no size to grow, and a file clock can give two writes inside one of its ticks the same
            # time: each copy here lands a tick later, as launches seconds apart do.
            folder = owned_shutdown.installation_root(self.data) / "state" / owned_shutdown.PENDING_DIRNAME
            self.clock = max(self.clock + 1_000_000_000, folder.stat().st_mtime_ns)
            os.utime(folder, ns=(self.clock, self.clock))


def _move_reads(monkeypatch, overtake=lambda count: None):
    """The owners of every read of the custody union a move takes, in order. None is taken under the queue lock.
    ``overtake(n)`` runs once the n-th has read its carriers, before it is judged: where a launch overtakes a read."""
    real, taken = drive_use.DriveUse._read_launches, []

    def read(self, owners=None):
        assert not queue._queue_lock._is_owned(), "the custody union is never read under the queue lock"
        if self.moving:
            taken.append(sorted(owners))
        launches = real(self, owners)  # an unreadable carrier raises here: the read was taken all the same
        if self.moving:
            overtake(len(taken))
        return launches

    monkeypatch.setattr(drive_use.DriveUse, "_read_launches", read)
    return taken


def _queue_guard(before=lambda entry: None):
    """The supervisor's interlock as both doors pass it. ``before(n)`` runs ahead of the n-th taking of the queue
    lock: between a proof and its last check. ``guard.entries`` lists the takings."""
    entries = []

    @contextmanager
    def guard():
        entries.append(len(entries) + 1)
        before(entries[-1])
        with queue.task_settlement_interlock() as allowed:
            yield allowed

    guard.entries = entries
    return guard


def _through(door, data, kind, guard=None):
    """This task's drive through the pruner as that door calls it: the automatic pass (a budget, a cursor, rested
    verdicts, a layout rest) or Storage -> Free (the previewed folder alone, reported as it is judged). Both pass
    their own retention term; here none waits. Returns the layout's report and this drive's one row in it."""
    prune = headless.prune_headless_task_drives if kind == "headless" else headless.prune_task_drives
    options = ({"budget": headless.DRIVE_SETTLEMENTS_PER_PASS, "after": "", "rested": {}, "rest": {}} if door == "pass"
               else {"budget": None, "only": [TASK], "progress": lambda _report: None})
    report = prune(data, retention_days=0, live=not_live, guard=guard, stop=lambda: False, **options)
    [row] = [row for rows in ("pruned", "skipped") for row in report[rows] if row["task_id"] == TASK]
    return report, row


_FAMILY = sorted(("lead", TASK, "sibling"))


def _copy_recorded_elsewhere(data):
    """A copy another work just made: its record moves the generation of the whole records folder."""
    folder = data / "state" / "private_copies"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"elsewhere-{len(list(folder.iterdir())):012d}"
    (folder / f"{name}.json").write_text(json.dumps({"path": f"/copies/{name}", "repo_dir": "/elsewhere"}), encoding="utf-8")


def _older_releases_command(data, monkeypatch, task, pid):
    """A local command of ``task`` as an older release recorded it: its record on disk, named by no ownership set
    until the start's one import of inherited records indexes it."""
    from ouroboros import workspace_executor

    monkeypatch.setattr(workspace_executor, "invocation_binding", lambda: {})
    monkeypatch.setattr(workspace_executor, "_host_fingerprint", lambda _pid: {})
    with monkeypatch.context() as older_release:
        older_release.setattr(owned_shutdown, "record_executor_process", lambda *_: True)
        path = workspace_executor._register_process(data, {
            "record_type": "foreground", "executor_type": "local", "executor_id": "host", "task_id": task,
            "root_task_id": "lead", "host_pid": pid})
    assert path is not None and owned_shutdown.owned_records(data) == []
    return path


@pytest.mark.parametrize("carrier", ["ledger", "ownership_set", "pending"])
@pytest.mark.parametrize("door", ["pass", "free"])
@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_launches_elsewhere_do_not_keep_a_finished_familys_drive(tmp_path, monkeypatch, kind, door, carrier):
    """One launch elsewhere after the pass read the carriers, another while the move reads them again: each time the
    family is read again, off the lock. A third comes between the move's proof and its last check under the queue
    lock: the carriers are asked by name there, and the clean drive moves at once. No other task's process is
    looked at."""
    data, drive = _finished_family(tmp_path, kind)
    table = _process_table(monkeypatch)
    elsewhere = _Elsewhere(data, carrier)
    real_probe, proofs = drive_use.DriveUse.for_move, []

    def for_move(self):
        proofs.append(len(proofs) + 1)
        if proofs[-1] == 1:
            elsewhere()  # the pass's own read is behind before the first proof
        return real_probe(self)

    monkeypatch.setattr(drive_use.DriveUse, "for_move", for_move)
    reads = _move_reads(monkeypatch, lambda count: count == 1 and elsewhere())
    guard = _queue_guard(lambda entry: entry == 1 and elsewhere())

    report, row = _through(door, data, kind, guard)

    assert "path" in row and not drive.exists(), report
    assert len(list((data / "state" / "custody_trash").iterdir())) == 1
    assert door == "pass" or list(report["trash"]) == [TASK]
    assert reads == [_FAMILY] * 2, "a read overtaken while it was taken, and one that stood"
    assert (proofs, guard.entries) == ([1], [1])
    assert [set(steps) for steps in report["under_q_sec"]] == [{"task_id", "rechecks", "locks", "move"}]
    assert len(elsewhere.pids) == 3 and not table.asked, "a move looks only at the processes of the family it judges"


@pytest.mark.parametrize("fact", [
    "shared_ledger",  # a launch naming a family member, as the ledger row its registration appends first
    "ownership_set",  # the same launch only as its record in the installation's ownership set
    "pending_copy",  # only as the pending copy a contended registration leaves
    "own_ledger",  # only in the drive's own ledger: a carrier of the family, never an installation-wide one
    "exit_unconfirmed",  # a family launch whose process can be neither read nor proven gone
    "pid_reused",  # the pid of an ended family process, registered again with a new verified birth
    "stop_owed",  # a stop marks the record of an ended family launch: what it still owes stands beside an unchanged id
    "damaged_pending",  # a pending copy that cannot be read and that no store attributes to any owner
    "unreadable_set",  # the ownership set itself cannot be read: it may name more launches
    "unreadable_ledger",  # the installation's ledger cannot be read
])
@pytest.mark.parametrize("arrives", [
    "while_read",  # once the move has read the carriers, before it judges that read: no read saw it, the carriers moved
    "before_last_check",  # once the family is proven, before the last check under the queue lock
])
@pytest.mark.parametrize("door", ["pass", "free"])
@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_a_family_fact_among_launches_elsewhere_keeps_the_drive_until_it_is_resolved(
        tmp_path, monkeypatch, kind, door, arrives, fact):
    """The fact arrives beside a launch elsewhere that moves the installation's ledger. Moved carriers alone do not
    say whose launch it was, and a read they moved under is not taken for current: the family is read again and
    its own fact holds the drive under its own reason, on that look and on every quiet one after, until it ends."""
    data, drive = _finished_family(tmp_path, kind)
    table = _process_table(monkeypatch)
    pid, shared = 7_455_321, process_custody.ledger_path(data)
    row = {"pid": pid, "owner_task": "sibling", "purpose": "query_data", "scope": "task", "fingerprint": {"start_time": "born"}}
    torn = owned_shutdown.installation_root(data) / "state" / owned_shutdown.PENDING_DIRNAME / f"launch-{'0' * 32}.torn.json"
    owned = owned_shutdown.owned_processes_path(data)
    if fact == "pid_reused":  # the family's earlier process on that pid ended: its row alone holds nothing
        assert append_jsonl(shared, {**row, "fingerprint": {"start_time": "earlier"}})
    elif fact == "stop_owed":  # an ended launch whose record waits for the next sweep holds nothing either
        assert owned_shutdown.record_ledgered_process(data, row)

    def arrive():
        if fact == "damaged_pending":
            torn.parent.mkdir(parents=True, exist_ok=True)
            torn.write_text("{", encoding="utf-8")
        elif fact == "unreadable_set":
            owned.write_text("{", encoding="utf-8")
        elif fact == "unreadable_ledger":
            with shared.open("ab") as ledger:
                ledger.write(b"{\n")
        elif fact == "stop_owed":
            assert owned_shutdown._stamp(data, "unconfirmed_since", lambda entry: entry.get("owner_task") == "sibling")
        else:
            table[pid] = None if fact == "exit_unconfirmed" else "born"
            if fact == "own_ledger":
                assert append_jsonl(process_custody.ledger_path(drive), {**row, "owner_task": TASK})
            elif fact in ("ownership_set", "pending_copy"):
                assert owned_shutdown.record_ledgered_process(data, row, contended=fact == "pending_copy")
            else:
                assert append_jsonl(shared, row)

    def resolve():
        if fact == "damaged_pending":
            torn.unlink()
        elif fact == "unreadable_set":
            owned.unlink()
        elif fact == "unreadable_ledger":
            shared.write_bytes(b"".join(line for line in shared.read_bytes().splitlines(keepends=True) if line != b"{\n"))
        elif fact == "stop_owed":
            assert owned_shutdown.forget_ledgered_rows(data, [row])
        else:
            del table[pid]

    unreadable = fact in ("damaged_pending", "unreadable_set", "unreadable_ledger")
    later = (drive_use.PROCESS_UNKNOWN if unreadable else
             drive_use.PROCESS_PENDING if fact in ("exit_unconfirmed", "stop_owed") else drive_use.PROCESS_LIVE)
    elsewhere = _Elsewhere(data, "ledger")

    def beside_a_launch_elsewhere(count):
        if count == 1:
            elsewhere()
            arrive()

    if arrives == "while_read":
        real_probe = drive_use.DriveUse.for_move
        monkeypatch.setattr(drive_use.DriveUse, "for_move", lambda self: (elsewhere(), real_probe(self))[1])
        reads, guard = _move_reads(monkeypatch, beside_a_launch_elsewhere), _queue_guard()
        # The read it overtook is taken again; that one, or the drive's own ledger read after it, names the fact.
        first, taken = later, (2, [])
    else:
        reads, guard = _move_reads(monkeypatch), _queue_guard(beside_a_launch_elsewhere)
        # The family's own ledger moving, or a launch of the family that the carriers now name, holds at once: whether it
        # still runs is the next look's to read. What they cannot say, or say of a known launch, is read again off the lock.
        named = ("own_ledger", "shared_ledger", "ownership_set", "pending_copy", "exit_unconfirmed", "pid_reused")
        first, taken = (drive_use.PROCESS_PENDING, (0, [1])) if fact in named else (later, (1, [1]))

    assert _through(door, data, kind, guard)[1] == {"task_id": TASK, "reason": first} and drive.is_dir()
    assert (len(reads), guard.entries) == taken
    assert _through(door, data, kind)[1] == {"task_id": TASK, "reason": later} and drive.is_dir()
    resolve()
    assert "path" in _through(door, data, kind)[1] and not drive.exists()


@pytest.mark.parametrize("overtaken", ["every_read", "every_last_check"])
@pytest.mark.parametrize("door", ["pass", "free"])
@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_carriers_that_never_answer_keep_the_drive_after_a_bound_and_say_so(tmp_path, monkeypatch, kind, door, overtaken):
    """Launches that overtake every read of the carriers a move takes, or carriers that at every last check cannot
    say whose launch moved them (a copy torn just then), are not waited out: the drive stays after ``LAUNCH_READS``
    reads or ``MOVE_PROOFS`` proofs, its row says that only installation-wide carriers moved, and the first quiet
    look moves it."""
    data, drive = _finished_family(tmp_path, kind)
    _process_table(monkeypatch)
    elsewhere = _Elsewhere(data, "ledger")
    if overtaken == "every_read":
        real_probe = drive_use.DriveUse.for_move
        monkeypatch.setattr(drive_use.DriveUse, "for_move", lambda self: (elsewhere(), real_probe(self))[1])
        reads, guard = _move_reads(monkeypatch, elsewhere), _queue_guard()
        bound = (drive_use.LAUNCH_READS, 0)  # the queue lock is not taken for a proof already overtaken
    else:
        torn = owned_shutdown.installation_root(data) / "state" / owned_shutdown.PENDING_DIRNAME / f"launch-{'0' * 32}.torn.json"
        torn.parent.mkdir(parents=True, exist_ok=True)
        real_probe = drive_use.DriveUse.for_move
        monkeypatch.setattr(drive_use.DriveUse, "for_move", lambda self: (torn.unlink(missing_ok=True), real_probe(self))[1])
        reads, guard = _move_reads(monkeypatch), _queue_guard(lambda _entry: torn.write_text("{", encoding="utf-8"))
        bound = (drive_use.MOVE_PROOFS - 1, drive_use.MOVE_PROOFS)  # the first proof rests on the pass's read

    report, row = _through(door, data, kind, guard)

    kept = {"task_id": TASK, "reason": drive_use.PROCESS_PENDING, "detail": drive_use.SHARED_MOVED}
    assert row == kept and report["custody_pending"] == [kept] and drive.is_dir()
    assert (reads, len(guard.entries)) == ([_FAMILY] * bound[0], bound[1])
    assert len(report.get("under_q_sec", [])) == bound[1], "one row of seconds for each taking of the queue lock"
    elsewhere.paused = True
    if overtaken == "every_last_check":
        torn.unlink()
    assert "path" in _through(door, data, kind)[1] and not drive.exists()


@pytest.mark.parametrize(("fact", "takings"), [
    ("a writer of the canonical store", [1]),  # no one waits for that store while the family's files are compared
    ("another work's copy is torn", [1]),  # its launch stands in the set under that work's name: it says nothing of this one
    ("a launch lands as the carriers are read", [1, 2]),  # that read could have missed one of the family: proven again
])
def test_what_the_last_check_finds_beside_a_launch_elsewhere(tmp_path, monkeypatch, fact, takings):
    data, drive = _finished_family(tmp_path, "task_drives")
    _process_table(monkeypatch)
    elsewhere, real = _Elsewhere(data, "ownership_set"), launch_custody.read_custody
    real_check, real_ledger = drive_use.DriveUse.sources_changed, process_custody._read_ledger_records
    elsewhere()

    def check(self, proof):
        if fact.startswith("a writer"):
            with store.acquisition_budget(0):
                write_task_result(data, "neighbour", "completed")
        return real_check(self, proof)

    def ledger(root, **kwargs):
        assert not queue._queue_lock._is_owned() or Path(root) == data, "another work's ledger opened under the queue lock"
        return real_ledger(root, **kwargs)

    monkeypatch.setattr(drive_use.DriveUse, "sources_changed", check)
    monkeypatch.setattr(process_custody, "_read_ledger_records", ledger)

    def read(*args, **kwargs):
        custody = real(*args, **kwargs)
        if fact.startswith("a launch lands") and queue._queue_lock._is_owned() and len(elsewhere.pids) == 2:
            elsewhere()
        return custody

    monkeypatch.setattr(launch_custody, "read_custody", read)

    def beside(entry):
        if entry == 1:
            elsewhere()
            if fact.startswith("another work's"):
                torn = owned_shutdown.installation_root(data) / "state" / owned_shutdown.PENDING_DIRNAME / f"pid-{elsewhere.pids[0]}.torn.json"
                torn.parent.mkdir(parents=True, exist_ok=True)
                torn.write_text("{", encoding="utf-8")

    guard = _queue_guard(beside)
    assert _settle(data, drive, guard=guard)["status"] == "removed" and guard.entries == takings


def _ended(owner, command):
    """An unmarked process of ``owner`` that has ended. All share one PID and one second, and differ in what they ran."""
    return {"pid": 7_455_321, "owner_task": owner, "purpose": "query_data", "scope": "task",
            "fingerprint": {"start_time": "Wed Dec 23 16:36:00 2026", "cmd_sha256": command}}


@pytest.mark.parametrize(("seen", "reason"), [
    ("its own ledger, beside a copy made elsewhere", drive_use.PROCESS_PENDING),
    ("a process given an ended one's number within its second", drive_use.PROCESS_PENDING),
    ("a torn copy two works could own", drive_use.PROCESS_UNKNOWN),
    ("a stop's mark while the rows are read", drive_use.PROCESS_PENDING),
    ("a commit in the drive's own store while the rows are read", "drive_occupant_changed"),
])
def test_what_a_move_has_seen_of_its_family_is_not_forgotten_by_a_fresh_proof(tmp_path, monkeypatch, seen, reason):
    """The files were saved before the first proof. Whatever sends the move back for another, a sign that the family
    wrote since keeps the drive, though the writer has ended and the next proof alone would find nothing."""
    data, drive = _finished_family(tmp_path, "task_drives")
    _process_table(monkeypatch)
    _copy_recorded_elsewhere(data)
    shared, real_rows = process_custody.ledger_path(data), drive_use.DriveUse.recheck
    if seen.startswith("a process given"):
        assert append_jsonl(shared, _ended("sibling", "first"))
    elif seen.startswith("a torn copy"):
        assert append_jsonl(shared, _ended("elsewhere", "first"))
        assert owned_shutdown.record_ledgered_process(drive, _ended("sibling", "second"))
    elif seen.startswith("a stop's mark"):
        assert owned_shutdown.record_ledgered_process(data, _ended("sibling", "first"))
    else:
        write_task_result(drive, TASK, "completed")

    def before_the_last_check(entry):
        if entry != 1:
            return
        if seen.startswith("its own ledger"):
            assert append_jsonl(process_custody.ledger_path(drive), _ended(TASK, "first"))
            _copy_recorded_elsewhere(data)
        elif seen.startswith("a process given"):
            assert append_jsonl(shared, _ended("sibling", "second"))
        elif seen.startswith("a torn copy"):
            torn = owned_shutdown.installation_root(data) / "state" / owned_shutdown.PENDING_DIRNAME / "pid-7455321.torn.json"
            torn.parent.mkdir(parents=True, exist_ok=True)
            torn.write_text("{", encoding="utf-8")

    def rows(self, proof, txn):
        if seen.startswith("a stop's mark"):
            assert owned_shutdown._stamp(data, "unconfirmed_since", lambda entry: entry.get("owner_task") == "sibling")
        elif seen.startswith("a commit"):
            outside = sqlite3.connect(store.store_path(drive), isolation_level=None)
            outside.execute("INSERT INTO tasks(task_id, status) VALUES ('late', 'running')")
            outside.close()
        return real_rows(self, proof, txn)

    monkeypatch.setattr(drive_use.DriveUse, "recheck", rows)
    guard = _queue_guard(before_the_last_check)
    outcome = _settle(data, drive, guard=guard)
    assert (outcome["status"], outcome["reason"]) == ("retained", reason) and drive.is_dir() and guard.entries == [1]


def test_a_late_write_in_the_drives_own_store_is_not_proven_away(tmp_path, monkeypatch):
    """A move publishes what the drive's store said before its first proof. A copy recorded elsewhere costs a fresh
    proof; a child row written meanwhile must not become that proof's own reading, or its words would go unsaved."""
    data, drive = _finished_family(tmp_path, "task_drives")
    write_task_result(drive, TASK, "completed", result="Early.")
    write_task_result(data, TASK, "completed", result="Early.")
    _process_table(monkeypatch)
    _copy_recorded_elsewhere(data)
    guard, real_probe, proofs = _queue_guard(lambda _entry: _copy_recorded_elsewhere(data)), drive_use.DriveUse.for_move, []

    def for_move(self):
        proofs.append(len(proofs) + 1)
        if proofs == [1, 2]:
            write_task_result(drive, TASK, "completed", result="Late.")
        return real_probe(self)

    monkeypatch.setattr(drive_use.DriveUse, "for_move", for_move)
    assert _settle(data, drive, guard=guard)["reason"] == drive_use.PROCESS_PENDING and drive.is_dir()
    assert guard.entries == [1] and load_task_result(drive, TASK)["result"] == "Late."


@pytest.mark.parametrize("pauses", [True, False])
@pytest.mark.parametrize("beside", ["copy_records_changed", "store_busy"])
def test_what_other_work_does_for_an_instant_costs_a_fresh_proof_not_the_drives_turn(tmp_path, monkeypatch, beside, pauses):
    """Between a move's proof and its last check another work records a copy, or another writer takes the store.
    The move leaves the queue lock and proves the drive again, ``MOVE_PROOFS`` proofs in all: a drive kept for such an
    instant would wait for the walk's next lap. One that meets every proof keeps the drive under its own name."""
    data, drive = _finished_family(tmp_path, "task_drives")
    _process_table(monkeypatch)
    _copy_recorded_elsewhere(data)
    writer = sqlite3.connect(store.store_path(data), isolation_level=None, timeout=0)
    real_probe = drive_use.DriveUse.for_move
    monkeypatch.setattr(drive_use.DriveUse, "for_move", lambda self: (writer.rollback(), real_probe(self))[1])

    def instant(entry):
        if pauses and entry >= drive_use.MOVE_PROOFS:
            return
        _copy_recorded_elsewhere(data) if beside == "copy_records_changed" else writer.execute("BEGIN IMMEDIATE")

    guard = _queue_guard(instant)
    report, row = _through("pass", data, "task_drives", guard)
    writer.rollback()

    assert guard.entries == list(range(1, drive_use.MOVE_PROOFS + 1))
    if pauses:
        assert "path" in row and not drive.exists(), report
        return
    assert row == {"task_id": TASK, "reason": beside} and drive.is_dir()
    assert "path" in _through("pass", data, "task_drives")[1] and not drive.exists()
    writer.close()


def test_a_moves_own_read_never_answers_for_the_next_drives_family(tmp_path, monkeypatch):
    """One pass shares one read of the carriers between its drives. A move that had to read again reads for its
    own family only, so that read must not become the pass's: the next drive's work launched meanwhile, and its
    drive stays for that launch although the drive before it just moved on a read that never looked at it."""
    data, drive = _finished_family(tmp_path, "task_drives")
    later = _drive(data, "task_drives", "zeta")  # another finished work, next in the pass's order
    write_task_result(data, "zeta", "completed", child_drive_root=str(later))
    table = _process_table(monkeypatch)
    pid, real_probe, proofs = 7_455_321, drive_use.DriveUse.for_move, []

    def for_move(self):
        proofs.append(len(proofs) + 1)
        if proofs[-1] == 1:  # after the pass read the carriers, before the first drive's proof
            table[pid] = "born"
            assert append_jsonl(process_custody.ledger_path(data), {
                "pid": pid, "owner_task": "zeta", "purpose": "query_data", "scope": "task", "fingerprint": {"start_time": "born"}})
        return real_probe(self)

    monkeypatch.setattr(drive_use.DriveUse, "for_move", for_move)
    reads = _move_reads(monkeypatch)

    report = headless.prune_task_drives(data, retention_days=0, live=not_live, guard=_queue_guard(), stop=lambda: False,
                                        budget=headless.DRIVE_SETTLEMENTS_PER_PASS, after="", rested={}, rest={})

    assert [row["task_id"] for row in report["pruned"]] == [TASK] and not drive.exists()
    assert report["skipped"] == [{"task_id": "zeta", "reason": drive_use.PROCESS_LIVE}] and later.is_dir()
    assert reads == [_FAMILY, ["zeta"]], "each move read for its own family"
    del table[pid]
    assert headless.prune_task_drives(data, retention_days=0, live=not_live)["pruned"][0]["task_id"] == "zeta"


def test_two_works_in_one_drive_read_across_a_launch_elsewhere_keep_it_and_say_so(tmp_path, monkeypatch):
    """A drive whose occupants belong to two unrelated works is proven work by work. A launch elsewhere between
    their two reads of the carriers leaves no one read under the whole proof: the drive stays, told as a move that
    only installation-wide carriers overtook, and the next quiet look moves it."""
    data, drive = _finished_family(tmp_path, "task_drives")
    write_task_result(data, "guest", "completed")
    artifacts.task_artifact_dir_path(drive, "guest").mkdir(parents=True)  # another work's task kept files here
    _process_table(monkeypatch)
    elsewhere = _Elsewhere(data, "ledger")
    real_family, proven = drive_use.DriveUse._family, []

    def family(self, logical):
        use = real_family(self, logical)
        if self.moving:
            proven.append(logical)
            if len(proven) == 1:
                elsewhere()
        return use

    monkeypatch.setattr(drive_use.DriveUse, "_family", family)
    reads = _move_reads(monkeypatch)

    outcome = _settle(data, drive)

    assert (outcome["reason"], outcome["detail"]) == (drive_use.PROCESS_PENDING, drive_use.SHARED_MOVED) and drive.is_dir()
    assert (proven, reads) == (["guest", "lead"], [_FAMILY]), "the first work rested on the pass's read, the second read again"
    elsewhere.paused = True
    assert _settle(data, drive)["status"] == "removed"


@pytest.mark.parametrize("event", [
    "seen_before_the_first_proof",  # this task's launch is registered after the files were saved, before the first proof
    "seen_before_the_last_check",  # between that proof and its last check under the queue lock
    "stale_hold_on_the_other_work",  # the pass's read names an ended launch of the other work; no launch elsewhere
    "launch_elsewhere_only",  # nothing new for either work: the drive moves all the same
])
@pytest.mark.parametrize("door", ["pass", "free"])
@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_every_work_of_a_shared_drive_is_measured_against_the_passs_read(tmp_path, monkeypatch, kind, door, event):
    """One move proves every work whose task keeps a folder in the drive, one after another, on one probe. The
    first work's own read replaces the probe's caches; the pass's read stays the measure for the next work all the
    same: a launch of that work the pass's read did not name keeps the drive, and the next look saves the bytes
    it wrote. With nothing new for either work the drive still moves, launches elsewhere or not."""
    from ouroboros import platform_layer

    data, drive = _finished_family(tmp_path, kind)
    write_task_result(data, "alpha", "completed")  # an unrelated finished work; this task kept a folder under its name
    artifacts.task_artifact_dir_path(drive, "alpha").mkdir(parents=True)
    table = _process_table(monkeypatch)
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: pid not in table)
    notes = artifacts.task_artifact_dir_path(drive, TASK) / "notes.txt"
    notes.parent.mkdir(parents=True)
    notes.write_text("before", encoding="utf-8")
    _older_releases_command(data, monkeypatch, TASK, 7_455_321)  # this task's own; ended whenever a reader asks
    other = {"pid": 7_455_999, "owner_task": "alpha", "purpose": "query_data", "scope": "task", "fingerprint": {"start_time": "born"}}
    if event == "stale_hold_on_the_other_work":
        table[other["pid"]] = "born"
        assert owned_shutdown.record_ledgered_process(data, other)  # it runs while the pass reads the carriers
    elsewhere = _Elsewhere(data, "ledger")
    real_probe, real_read, proofs = drive_use.DriveUse.for_move, drive_use.DriveUse._read_launches, []

    def last_write():
        assert _canonical(data, "notes.txt").read_text(encoding="utf-8") == "before", "the files were saved first"
        assert owned_shutdown.import_inherited_records(data) == 1
        notes.write_text("after", encoding="utf-8")

    def for_move(self):
        proofs.append(len(proofs) + 1)
        if proofs == [1] and event in ("seen_before_the_first_proof", "stale_hold_on_the_other_work"):
            last_write()
        return real_probe(self)

    def read(self, owners=None):
        assert not queue._queue_lock._is_owned(), "the custody union is never read under the queue lock"
        launches = real_read(self, owners)
        if owners is None and other["pid"] in table:  # once the pass has read the other work's launch running, it ends
            del table[other["pid"]]
            assert owned_shutdown.forget_ledgered_rows(data, [other])
        return launches

    monkeypatch.setattr(drive_use.DriveUse, "for_move", for_move)
    monkeypatch.setattr(drive_use.DriveUse, "_read_launches", read)
    guard = _queue_guard(lambda entry: entry == 1 and (
        last_write() if event == "seen_before_the_last_check" else elsewhere() if event == "launch_elsewhere_only" else None))

    report, row = _through(door, data, kind, guard)

    if event == "launch_elsewhere_only":
        assert "path" in row and not drive.exists() and guard.entries == [1], report
        assert _canonical(data, "notes.txt").read_text(encoding="utf-8") == "before"
        return
    assert row == {"task_id": TASK, "reason": drive_use.PROCESS_PENDING} and drive.is_dir(), report
    assert guard.entries == ([1] if event == "seen_before_the_last_check" else []), "held by the proof, off the lock"
    assert "path" in _through(door, data, kind)[1] and not drive.exists()
    saved = {path.read_text(encoding="utf-8") for path in _canonical(data, "notes.txt").parent.glob("notes*")}
    assert saved == {"before", "after"}, "the last bytes are in canonical custody, not only in the trash"


def test_a_family_proven_again_meets_the_whole_barrier_again(tmp_path, monkeypatch):
    """Leaving the queue lock for another proof reopens everything the barrier closes, not the process carriers
    alone: a Continue claimed on the family while it is read again is refused by the next barrier."""
    from ouroboros.owner_continue import binding_sha

    data = tmp_path / "data"
    drive = _drive(data, "task_drives")
    write_task_result(data, "lead", "failed", reason_code="provider_failure")
    write_task_result(data, TASK, "completed", parent_task_id="lead", root_task_id="lead", child_drive_root=str(drive))
    _process_table(monkeypatch)
    elsewhere, claim = _Elsewhere(data, "ledger"), {}
    reads = _move_reads(monkeypatch, lambda count: count == 1 and claim.update(_bound_continue(data)))
    guard = _queue_guard(lambda entry: entry == 1 and (elsewhere(), _copy_recorded_elsewhere(data)))

    assert _settle(data, drive, guard=guard)["reason"] == "canonical_changed" and drive.is_dir()
    assert (len(reads), guard.entries) == (1, [1, 2]), "claimed off the lock, while the second proof read the carriers"
    assert load_task_result(data, "lead")["continued_by"]["binding"] == claim
    assert _settle(data, drive)["reason"] == "continuation_pending"
    write_task_result(data, "next", "completed", root_task_id="next",
                      continuation_admission={"binding": claim, "binding_sha256": binding_sha(claim)})
    assert _settle(data, drive)["status"] == "removed"


@pytest.mark.parametrize("named_by", [
    "ledger_row",  # the row a registration appends to the installation's ledger
    "imported_record",  # a command's record an older release left on disk, indexed by the start's one import
])
@pytest.mark.parametrize("registered", [
    "after_publication",  # between the move's proof and its last check: the drive's files were published before it
    "before_the_pass",  # the pass's own read already names it, ended
])
@pytest.mark.parametrize(("kind", "door"), [("headless", "pass"), ("task_drives", "free")])
def test_a_family_launch_the_pass_did_not_name_keeps_the_drive_until_its_files_are_published_again(
        tmp_path, monkeypatch, kind, door, registered, named_by):
    """A move publishes the drive's files, then proves that no process of the family runs. A family launch first
    seen after the pass's read may have written since the files were saved, and an ended one leaves no hold of its
    own: the drive stays under the family's own reason, and the next look publishes what the drive holds now. A
    launch the pass's read already named, ended, keeps nothing, also beside a launch elsewhere at the last check."""
    from ouroboros import platform_layer

    data, drive = _finished_family(tmp_path, kind)
    table = _process_table(monkeypatch)
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: pid not in table)
    notes = artifacts.task_artifact_dir_path(drive, TASK) / "notes.txt"
    notes.parent.mkdir(parents=True)
    notes.write_text("before", encoding="utf-8")
    pid = 7_455_321  # never in the table: whenever a reader asks, the family's command has already ended
    if named_by == "imported_record":
        _older_releases_command(data, monkeypatch, "sibling", pid)

    def register():
        if named_by == "imported_record":
            assert owned_shutdown.import_inherited_records(data) == 1
        else:
            assert append_jsonl(process_custody.ledger_path(data), {
                "pid": pid, "owner_task": "sibling", "purpose": "query_data", "scope": "task", "fingerprint": {"start_time": "born"}})

    def last_write():
        register()
        notes.write_text("after", encoding="utf-8")  # the command's last bytes, in a file the move already published

    elsewhere = _Elsewhere(data, "ledger")
    reads = _move_reads(monkeypatch)
    if registered == "before_the_pass":
        register()
        guard = _queue_guard(lambda entry: entry == 1 and elsewhere())
        assert "path" in _through(door, data, kind, guard)[1] and not drive.exists()
        assert (reads, guard.entries) == ([], [1]), "named as the proof judged it: moved on that proof"
        assert _canonical(data, "notes.txt").read_text(encoding="utf-8") == "before"
        return
    guard = _queue_guard(lambda entry: entry == 1 and last_write())

    assert _through(door, data, kind, guard)[1] == {"task_id": TASK, "reason": drive_use.PROCESS_PENDING}
    assert drive.is_dir() and notes.read_text(encoding="utf-8") == "after"
    assert (reads, guard.entries) == ([], [1]), "the last check itself names the launch: no second proof, which it may be gone by"
    assert "path" in _through(door, data, kind)[1] and not drive.exists()
    saved = {path.read_text(encoding="utf-8") for path in _canonical(data, "notes.txt").parent.glob("notes*")}
    assert saved == {"before", "after"}, "the last bytes are in canonical custody, not only in the trash"


class _StartsImport:
    """This process's one import of inherited records, on its own thread as the server's start runs it, kept from
    ending until ``finish()``. With ``landed``, its records are already in the ownership set while it still runs."""

    def __init__(self, monkeypatch, data, *, landed=False):
        self.data, self.thread, self.reached, self.release = data, None, threading.Event(), threading.Event()
        real = owned_shutdown.import_inherited_records

        def held(root):
            records = real(root) if landed else None
            self.reached.set()
            assert self.release.wait(30), "the import was never let go"
            return records if landed else real(root)

        monkeypatch.setattr(owned_shutdown, "import_inherited_records", held)

    def start(self):
        self.thread = owned_shutdown.start_inherited_import(self.data)
        assert self.thread is not None and self.reached.wait(30) and owned_shutdown.inherited_import_running()

    def finish(self):
        self.release.set()
        if self.thread is not None:
            self.thread.join(30)
            assert not self.thread.is_alive() and not owned_shutdown.inherited_import_running()


@pytest.mark.parametrize("door", ["pass", "free"])
def test_a_read_taken_while_the_starts_import_runs_keeps_every_drive_and_publishes_nothing(tmp_path, monkeypatch, door):
    """Until this process's one import of inherited records has ended, the ownership set does not name what an
    older release left running. A pass whose read was taken meanwhile keeps every drive, also once the import
    has ended (its read is older than those records), spends no settlement attempt and publishes nothing; the
    next pass reads a set that names them. Here a command an older release left is indexed, writes its last bytes
    and is stopped while that pass runs: the next pass saves them."""
    from ouroboros import workspace_executor

    data, drive = _finished_family(tmp_path, "task_drives")
    later = _drive(data, "task_drives", "zeta")  # another finished work, next in the pass's order
    write_task_result(data, "zeta", "completed", child_drive_root=str(later))
    _process_table(monkeypatch)
    notes = artifacts.task_artifact_dir_path(drive, TASK) / "notes.txt"
    notes.parent.mkdir(parents=True)
    notes.write_text("before", encoding="utf-8")
    record = _older_releases_command(data, monkeypatch, "sibling", 7_455_321)
    importing = _StartsImport(monkeypatch, data)
    real_look, looked = task_custody.drive_use_observation, []

    def look(use, drive_root, task_id):
        proof = real_look(use, drive_root, task_id)
        looked.append(task_id)
        if looked == [TASK]:  # once the first drive is judged: the import lands, its command writes and is stopped
            importing.finish()
            assert [entry["task_id"] for entry in owned_shutdown.owned_records(data)] == ["sibling"]
            notes.write_text("after", encoding="utf-8")
            workspace_executor._forget_process(record)
            assert owned_shutdown.owned_records(data) == []
        return proof

    monkeypatch.setattr(task_custody, "drive_use_observation", look)
    options = ({"budget": headless.DRIVE_SETTLEMENTS_PER_PASS, "after": "", "rested": {}, "rest": {}} if door == "pass"
               else {"budget": None, "only": [TASK, "zeta"], "progress": lambda _report: None})
    importing.start()
    try:
        report = headless.prune_task_drives(data, retention_days=0, live=not_live, guard=_queue_guard(), stop=lambda: False, **options)
    finally:
        importing.finish()

    assert report["pruned"] == [] and looked == [TASK, "zeta"], report
    assert report["skipped"] == [{"task_id": task, "reason": drive_use.PROCESS_PENDING} for task in (TASK, "zeta")]
    assert report["cursor"] == "" and not {"custody_pending", "under_q_sec"} & report.keys(), "no attempt was spent"
    assert not _canonical(data, "notes.txt").exists() and drive.is_dir() and later.is_dir(), "nothing was published"
    report = headless.prune_task_drives(data, retention_days=0, live=not_live, guard=_queue_guard(), stop=lambda: False, **options)
    assert [row["task_id"] for row in report["pruned"]] == [TASK, "zeta"], report
    assert _canonical(data, "notes.txt").read_text(encoding="utf-8") == "after"


@pytest.mark.parametrize(("kind", "door"), [("headless", "pass"), ("task_drives", "free")])
def test_a_moves_read_taken_while_the_starts_import_runs_keeps_the_drive(tmp_path, monkeypatch, kind, door):
    """The same holds for a read a move takes itself. The import indexes a command an older release left, the
    command writes its last bytes into a file the move already published, and the owner stops it: its record is
    gone again before any read could name it. The move's read was taken while the import ran, so the drive
    stays, and the next look saves both versions."""
    from ouroboros import workspace_executor

    data, drive = _finished_family(tmp_path, kind)
    _process_table(monkeypatch)
    notes = artifacts.task_artifact_dir_path(drive, TASK) / "notes.txt"
    notes.parent.mkdir(parents=True)
    notes.write_text("before", encoding="utf-8")
    record = _older_releases_command(data, monkeypatch, "sibling", 7_455_321)
    importing = _StartsImport(monkeypatch, data, landed=True)

    def indexed_written_stopped():
        assert _canonical(data, "notes.txt").read_text(encoding="utf-8") == "before", "the files were saved first"
        importing.start()  # its record is in the set; the import's thread has not ended
        assert [entry["task_id"] for entry in owned_shutdown.owned_records(data)] == ["sibling"]
        notes.write_text("after", encoding="utf-8")
        workspace_executor._forget_process(record)  # what a confirmed stop leaves: no record file, no entry in the set
        assert owned_shutdown.owned_records(data) == []

    guard = _queue_guard(lambda entry: entry == 1 and indexed_written_stopped())
    try:
        assert _through(door, data, kind, guard)[1] == {"task_id": TASK, "reason": drive_use.PROCESS_PENDING}
    finally:
        importing.finish()
    assert drive.is_dir() and guard.entries == [1]
    assert "path" in _through(door, data, kind)[1] and not drive.exists()
    saved = {path.read_text(encoding="utf-8") for path in _canonical(data, "notes.txt").parent.glob("notes*")}
    assert saved == {"before", "after"}, "the last bytes are in canonical custody, not only in the trash"


@pytest.mark.parametrize("ended", [True, False])
@pytest.mark.parametrize("door", ["pass", "free"])
def test_a_hold_the_passs_read_names_is_asked_of_the_family_alone_before_it_keeps_a_drive(tmp_path, monkeypatch, door, ended):
    """One pass shares one read of the carriers, taken before its first drive. By a later drive's turn a launch
    that read saw running may be over: the family is read alone before the hold keeps its drive, so the drive
    leaves in the same pass. A launch that still runs keeps it, however it is read."""
    data, drive = _finished_family(tmp_path, "task_drives")
    later = _drive(data, "task_drives", "zeta")  # another finished work, next in the pass's order
    write_task_result(data, "zeta", "completed", child_drive_root=str(later))
    table = _process_table(monkeypatch)
    pid, real_probe, proofs = 7_455_321, drive_use.DriveUse.for_move, []
    row = {"pid": pid, "owner_task": "zeta", "purpose": "query_data", "scope": "task", "fingerprint": {"start_time": "born"}}
    table[pid] = "born"
    assert owned_shutdown.record_ledgered_process(data, row)  # it runs while the pass reads the carriers

    def for_move(self):
        proofs.append(len(proofs) + 1)
        if proofs[-1] == 1 and ended:  # after the pass's read, before the first drive's proof
            del table[pid]
            assert owned_shutdown.forget_ledgered_rows(data, [row])
        return real_probe(self)

    monkeypatch.setattr(drive_use.DriveUse, "for_move", for_move)
    options = ({"budget": headless.DRIVE_SETTLEMENTS_PER_PASS, "after": "", "rested": {}, "rest": {}} if door == "pass"
               else {"budget": None, "only": [TASK, "zeta"], "progress": lambda _report: None})

    report = headless.prune_task_drives(data, retention_days=0, live=not_live, guard=_queue_guard(), stop=lambda: False, **options)

    if ended:
        assert [row["task_id"] for row in report["pruned"]] == [TASK, "zeta"] and report["skipped"] == [], report
        assert not later.exists()
        return
    assert [row["task_id"] for row in report["pruned"]] == [TASK]
    assert report["skipped"] == [{"task_id": "zeta", "reason": drive_use.PROCESS_LIVE}] and later.is_dir()
    del table[pid]
    assert headless.prune_task_drives(data, retention_days=0, live=not_live)["pruned"][0]["task_id"] == "zeta"


@pytest.mark.parametrize("unread", ["another_tasks", "its_own"])
def test_only_its_own_unread_process_keeps_a_family(tmp_path, monkeypatch, unread):
    """One census judges every owner's launches together, and a process it cannot read leaves all of them
    unknown. Asked alone, a family whose own launch has ended is not kept by another task's unread process, in
    selection or in the move; its own unread process keeps it until it can be read."""
    from ouroboros import process_scope

    data, drive = _finished_family(tmp_path, "task_drives")
    _process_table(monkeypatch)
    birth, leaders = "Fri Nov 22 15:00:00 2019", {"sibling": 7_004_123, "elsewhere": 7_004_555}
    hidden = {leaders["elsewhere" if unread == "another_tasks" else "sibling"]}
    monkeypatch.setattr(process_scope, "_pl", SimpleNamespace(
        IS_WINDOWS=False, IS_LINUX=False, current_process_group_id=lambda: 7_000_000))
    monkeypatch.setattr(process_custody, "spared_daemon_roots", lambda _root: set())
    monkeypatch.setattr(process_scope, "census", lambda *_a, **_kw: {})  # the table shows neither leader
    monkeypatch.setattr(process_scope, "read_identities", lambda asked, **_kw: {
        pid: process_census._Identity(process_census.IDENTITY_UNREADABLE if pid in hidden else process_census.IDENTITY_ABSENT)
        for pid in asked})
    for owner, pid in leaders.items():  # two measured launches, each ended as far as its own leader can be read
        assert owned_shutdown.record_ledgered_process(data, {
            "pid": pid, "owner_task": owner, "purpose": "service:keeper", "scope": "task", "scope_birth": birth,
            "scope_marker": process_census.mint_marker(process_census.LAUNCH_SCOPE_PREFIX)})

    if unread == "its_own":
        assert _through("pass", data, "task_drives")[1] == {"task_id": TASK, "reason": drive_use.PROCESS_PENDING}
        assert drive.is_dir()
        hidden.clear()
    assert "path" in _through("pass", data, "task_drives")[1] and not drive.exists()


@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_missing_immutable_source_retains_each_drive_and_a_restore_converges(tmp_path, kind):
    data, drive, record = _cancelled_with_capture(tmp_path, kind)
    Path(record["path"]).unlink()

    assert _settle(data, drive) == {"status": "retained", "reason": "artifact_source_missing", "published": 0}
    assert drive.is_dir() and not _canonical(data, record["name"]).exists()

    Path(record["path"]).write_text("changed bytes", encoding="utf-8")
    assert _settle(data, drive)["reason"] == "artifact_source_mismatch"  # never a downgrade to current bytes
    Path(record["path"]).write_text("captured report", encoding="utf-8")
    assert _settle(data, drive) == {"status": "removed", "reason": "", "published": 1}
    assert not drive.exists()
    assert _canonical(data, record["name"]).read_text(encoding="utf-8") == "captured report"
    row = next(item for item in load_task_result(data, TASK)["artifacts"] if item["name"] == record["name"])
    assert (row["sha256"], row["size"], row["immutable"]) == (record["sha256"], record["size"], True)
    assert row["path"] == str(_canonical(data, record["name"]).resolve())


def test_a_foreign_canonical_copy_is_never_replaced_and_the_capture_publishes_beside_it(tmp_path):
    data, drive, record = _cancelled_with_capture(tmp_path)
    target = _canonical(data, record["name"])
    target.parent.mkdir(parents=True)
    target.write_text("someone else's bytes", encoding="utf-8")

    assert _settle(data, drive) == {"status": "removed", "reason": "", "published": 1}
    assert target.read_text(encoding="utf-8") == "someone else's bytes"  # never replaced, never trusted
    row = next(item for item in load_task_result(data, TASK)["artifacts"] if item["sha256"] == record["sha256"])
    stem, suffix = record["name"].rsplit(".", 1)
    assert row["name"] == f"{stem}.{record['sha256'][:8]}.{suffix}" and row["immutable"] is True
    assert Path(row["path"]).read_text(encoding="utf-8") == "captured report"

    data, drive, record = _cancelled_with_capture(tmp_path / "again")
    target = _canonical(data, record["name"])
    target.parent.mkdir(parents=True)
    target.write_text("captured report", encoding="utf-8")  # the exact capture: held, nothing to copy
    assert _settle(data, drive) == {"status": "removed", "reason": "", "published": 0}
    assert record["name"] in {row["name"] for row in load_task_result(data, TASK)["artifacts"]}


def test_a_recorded_capture_whose_source_is_gone_stays_held_by_its_verified_canonical_copy(tmp_path):
    data, drive, record = _cancelled_with_capture(tmp_path)
    target = _canonical(data, record["name"])
    target.parent.mkdir(parents=True)
    target.write_text("captured report", encoding="utf-8")
    Path(record["path"]).unlink()
    # A stat-only listing of the canonical copy never outranks the recorded capture.
    from ouroboros.task_status import load_effective_task_result

    listed = next(row for row in load_effective_task_result(data, TASK)["artifacts"] if row["name"] == record["name"])
    assert (listed["sha256"], listed.get("immutable")) == (record["sha256"], True)
    assert _settle(data, drive)["status"] == "removed"
    row = next(item for item in load_task_result(data, TASK)["artifacts"] if item["name"] == record["name"])
    assert (row["sha256"], row["immutable"]) == (record["sha256"], True)


@pytest.mark.parametrize("material", ["child_result", "registration", "file", "directory", "receipts"])
def test_unreadable_material_retains_the_drive(tmp_path, monkeypatch, material):
    data, drive, record = _cancelled_with_capture(tmp_path)
    store = artifacts.task_artifact_dir_path(drive, TASK)
    if material == "child_result":
        unreadable_result(monkeypatch, TASK)
        expected = "task_result_unreadable"
    elif material == "registration":
        (store / ".artifact_manifest.json").write_text("{torn", encoding="utf-8")
        expected = "artifact_registration_unreadable"
    elif material == "file":
        extra = store / "notes.txt"
        extra.write_text("mutable note", encoding="utf-8")
        original_open = Path.open

        def unreadable_open(path, *args, **kwargs):
            if path == extra:
                raise PermissionError("file read denied")
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", unreadable_open)
        expected = "child_artifact_store_unreadable"
    elif material == "directory":
        (store / "tree").mkdir()
        (store / "tree" / "leaf.txt").write_text("leaf", encoding="utf-8")
        original_scandir = os.scandir

        def unreadable_scandir(path):
            if Path(path) == store / "tree":
                raise PermissionError("directory read denied")
            return original_scandir(path)

        monkeypatch.setattr(os, "scandir", unreadable_scandir)
        expected = "child_artifact_store_unreadable"
    elif material == "mailbox":
        mailbox = owner_mailbox._mailbox_path(drive, TASK)
        mailbox.parent.mkdir(parents=True, exist_ok=True)
        mailbox.write_text('{"msg_id": "m1", "kind": "owner_text", "text": "hel', encoding="utf-8")
        expected = "unread_mailbox_unreadable"
    else:
        verification_receipts_path(drive, TASK, create=True).write_text("{torn\n", encoding="utf-8")
        expected = "verification_receipts_uncustodied"
    # chmod(0) does not deny Windows reads and is bypassed by POSIX root. Inject
    # the actual read failure so retention and recovery are tested on every host.
    outcome = _settle(data, drive)
    assert outcome["status"] == "retained" and outcome["reason"] == expected, outcome
    assert drive.is_dir() and not _canonical(data, record["name"]).exists()
    if material in {"file", "directory"}:
        if material == "file":
            monkeypatch.setattr(Path, "open", original_open)
        else:
            monkeypatch.setattr(os, "scandir", original_scandir)
        assert _settle(data, drive)["status"] == "removed"
        assert not drive.exists()
        extra_name = "notes.txt" if material == "file" else "tree/leaf.txt"
        assert _canonical(data, extra_name).read_text(encoding="utf-8") == (
            "mutable note" if material == "file" else "leaf"
        )


def test_a_write_that_does_not_land_or_read_back_deletes_and_seals_nothing(tmp_path, monkeypatch):
    data, drive, record = _cancelled_with_capture(tmp_path)
    owner_mailbox.write_owner_message(drive, "late words", TASK, msg_id="late1")
    monkeypatch.setattr(task_custody, "write_task_result", lambda *args, **kwargs: {})

    outcome = _settle(data, drive)

    assert outcome["status"] == "retained" and outcome["reason"] == "canonical_listing_missing"
    assert owner_mailbox._mailbox_path(drive, TASK).is_file() and drive.is_dir()
    assert "unread_mailbox" not in load_task_result(data, TASK)
    monkeypatch.undo()
    assert _settle(data, drive)["status"] == "removed"
    assert json.loads(load_task_result(data, TASK)["unread_mailbox"]["rows"][0])["text"] == "late words"


def test_a_crash_between_publication_and_the_row_write_converges_without_duplicates(tmp_path, monkeypatch):
    data, drive, record = _cancelled_with_capture(tmp_path)
    real = task_custody._write_custody_fields
    calls = []

    def crash_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("process died after the rename")
        return real(*args, **kwargs)

    monkeypatch.setattr(task_custody, "_write_custody_fields", crash_once)
    assert _settle(data, drive)["reason"].startswith("custody_error")
    assert _canonical(data, record["name"]).is_file() and drive.is_dir()  # unlisted, never served as a row
    assert _settle(data, drive)["status"] == "removed"
    rows = [row for row in load_task_result(data, TASK)["artifacts"] if row["name"] == record["name"]]
    assert len(rows) == 1 and rows[0]["sha256"] == record["sha256"]
    assert not (data / "task_results" / "artifact_versions").exists()


def test_a_settled_drive_leaves_only_unserved_trash_for_the_maintenance_child(tmp_path):
    data, drive, _record = _cancelled_with_capture(tmp_path)
    assert _settle(data, drive)["status"] == "removed"
    trash = data / "state" / "custody_trash"
    assert not drive.exists() and len(list(trash.iterdir())) == 1  # moved, not deleted, by the server
    task_custody.sweep_custody_leftovers(data, min_age_sec=0)
    assert len(list(trash.iterdir())) == 1, "the staging sweep never touches the moved drives"
    staging = data / "state" / "custody_staging" / "crashed-settlement"
    staging.mkdir(parents=True)
    # One second old: where time.time ticks at 15.6 ms (Windows) a just-made entry can read newer than "now".
    stamp = time.time() - 1
    os.utime(staging, (stamp, stamp))
    task_custody.sweep_custody_leftovers(data, min_age_sec=3600)
    assert staging.exists()  # a young entry may belong to a running settlement
    task_custody.sweep_custody_leftovers(data, min_age_sec=0)
    assert not staging.exists()
    assert task_custody.remove_custody_trash(data) == {"removed": 1, "stuck": {}, "holds": []}
    assert list(trash.iterdir()) == []


_CLOSED_LOG = b"READY\r\nsynthetic output\xff\n"


def _closed_child_log(tmp_path, kind="task_drives"):
    data, drive, _record = _cancelled_with_capture(tmp_path, kind)
    log = drive / "services" / TASK / "devserver.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(_CLOSED_LOG)
    private = data / "observability" / "service_logs" / f"{sha256(_CLOSED_LOG).hexdigest()}.log"
    return data, drive, log, private


@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_a_leftover_service_log_leaves_with_its_drive_only_as_the_canonical_private_copy(tmp_path, monkeypatch, kind):
    """A refused copy retains the source in place; a successful retry moves the original with the drive."""
    data, drive, log, private = _closed_child_log(tmp_path, kind)
    real_copy = artifacts.copy_artifact_file

    def refuse_the_private_copy(source, destination, **kwargs):
        if Path(destination).parent.name == "service_logs":
            raise OSError("no space left for the copy")
        return real_copy(source, destination, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", refuse_the_private_copy)
    outcome = _settle(data, drive)
    assert outcome == {"status": "retained", "reason": "service_logs_uncustodied", "published": 0}
    assert log.read_bytes() == _CLOSED_LOG and not private.exists()
    rested = {}
    base = drive.parent if kind == "headless" else drive
    task_custody.record_rest(rested, kind, data, TASK, base, drive, outcome)
    assert rested == {}, "the next ordinary pass tries the copy again"

    monkeypatch.undo()
    assert _settle(data, drive) == {"status": "removed", "reason": "", "published": 1}
    assert not drive.exists() and private.read_bytes() == _CLOSED_LOG
    [trash] = (data / "state" / "custody_trash").iterdir()
    assert (trash / log.relative_to(base)).read_bytes() == _CLOSED_LOG
    events = (data / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    [preserved] = [row for line in events if (row := json.loads(line)).get("type") == "service_log_preserved"]
    assert preserved["launch_id"] is None  # task-owned, not attributed to a guessed launch
    assert "full_log_ref" not in preserved and "source_ref" not in preserved
    assert task_custody.remove_custody_trash(data)["removed"] == 1
    assert private.read_bytes() == _CLOSED_LOG, "the verified private copy survives actual trash removal"


@pytest.mark.parametrize("failure", ["directory-stat", "list", "file-stat", "unknown-owner"])
def test_uncertain_child_service_log_inventory_retains_the_original(tmp_path, monkeypatch, failure):
    data, drive, log, private = _closed_child_log(tmp_path)
    if failure == "unknown-owner":
        unknown = log.parent.with_name("unattributed")
        unknown.mkdir()
        log = log.rename(unknown / log.name)
    else:
        method = "iterdir" if failure == "list" else "lstat"
        target = {"directory-stat": log.parent.parent, "list": log.parent, "file-stat": log}[failure]
        actual = getattr(Path, method)

        def denied(path, *args, **kwargs):
            if path == target:
                raise PermissionError("synthetic read refused")
            return actual(path, *args, **kwargs)

        monkeypatch.setattr(Path, method, denied)
    assert _settle(data, drive)["reason"] == "service_logs_uncustodied"
    assert log.read_bytes() == _CLOSED_LOG and not private.exists()


@pytest.mark.parametrize("hold", ["keep", "move", "late-log"])
def test_verified_child_log_stays_in_place_until_the_guarded_move(tmp_path, monkeypatch, hold):
    from ouroboros.owner_keep import set_owner_keep

    data, drive, log, private = _closed_child_log(tmp_path)
    late = log.with_name("late.log")

    @contextmanager
    def guard():
        assert private.read_bytes() == _CLOSED_LOG and log.read_bytes() == _CLOSED_LOG
        if hold == "keep":
            assert set_owner_keep(data, TASK, keep=True, source={"basis": "test"})["keep"]
        elif hold == "late-log":
            late.write_bytes(b"another closed log")
        yield True

    if hold == "move":
        actual = os.replace

        def refused_move(source, target):
            if Path(source) == drive.resolve():
                raise OSError("synthetic drive rename refused")
            return actual(source, target)

        monkeypatch.setattr(task_custody.os, "replace", refused_move)
    outcome = _settle(data, drive, guard=guard)
    assert outcome["status"] == "retained", outcome
    assert outcome["reason"] == {"keep": "owner_keep", "move": "custody_error: OSError",
                                 "late-log": "service_logs_uncustodied"}[hold]
    assert log.read_bytes() == private.read_bytes() == _CLOSED_LOG
    if hold == "late-log":
        assert late.read_bytes() == b"another closed log"


@pytest.mark.parametrize("executor", [False, True])
def test_two_launches_with_one_service_name_keep_their_own_logs(tmp_path, monkeypatch, executor):
    from ouroboros import launch_custody
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX

    data, drive, _record = _cancelled_with_capture(tmp_path)
    name = "devserver"
    # A previous task-scoped launch left the bare name. A kept launch must never read those bytes as its own.
    previous, stream = launch_custody.open_local_service_log(drive, TASK, name, LAUNCH_SCOPE_PREFIX + "b" * 32,
                                                            keep_alive=False, executor=executor)
    with stream:
        stream.write(_CLOSED_LOG)
    marker = LAUNCH_SCOPE_PREFIX + "a" * 32
    payload = b"current http://127.0.0.1:8123/\r\n"
    path, stream = launch_custody.open_local_service_log(drive, TASK, name, marker, keep_alive=True, executor=executor)
    with stream:
        stream.write(payload)
    assert previous != path and previous.read_bytes() == _CLOSED_LOG

    launch_id = "launch-" + "a" * 32
    purpose = ("workspace_service:" if executor else "service:") + name
    row = {"purpose": purpose, "scope_marker": marker, "scope": "session", "owner_task": TASK, "pid": 1}
    record = {"record_id": launch_id, "drive_root": str(drive), "ledger_entry": row}
    with monkeypatch.context() as observed:
        observed.setattr(launch_custody, "read_custody", lambda *a, **kw: launch_custody.LaunchCustody(
            True, [row], {}, set(), "", b"", [record]))
        observed.setattr(launch_custody, "unsettled_selection", lambda *a: [(row, "live")])
        [kept] = launch_custody.kept_services(data)["services"]
        assert (kept["log_path"], kept["address"]) == (str(path), "http://127.0.0.1:8123")
        parked = path.rename(tmp_path / "parked.log")
        [kept] = launch_custody.kept_services(data)["services"]
        assert (kept["log_path"], kept["address"]) == ("", ""), "the missing launch never borrows the bare log"
        parked.rename(path)

    assert _settle(data, drive)["status"] == "removed"
    archive = data / "observability" / "service_logs"
    assert {file.read_bytes() for file in archive.iterdir()} == {_CLOSED_LOG, payload}


def test_the_moves_steps_under_the_interlock_reach_the_passs_report(tmp_path):
    """Phase B runs under the supervisor's queue lock (the ``guard``): the pass's report carries its steps' seconds
    (``under_q_sec``), all three for a drive that moved, as far as it got for one kept inside it, none for one kept
    before it; nothing else is written for them."""
    import contextlib

    data, drive, _record = _cancelled_with_capture(tmp_path)
    moved = {}
    assert _settle(data, drive, report=moved, guard=lambda: contextlib.nullcontext(True))["status"] == "removed"
    [row] = moved["under_q_sec"]
    assert set(row) == {"task_id", "rechecks", "locks", "move"} and row["task_id"] == TASK
    assert all(seconds >= 0 for key, seconds in row.items() if key != "task_id")
    (tmp_path / "kept").mkdir()
    data, drive, _record = _cancelled_with_capture(tmp_path / "kept")
    inside, before = {}, {}
    assert _settle(data, drive, report=inside, guard=lambda: contextlib.nullcontext(False))["reason"] == "generation_closed"
    assert [set(row) for row in inside["under_q_sec"]] == [{"task_id", "rechecks"}]
    assert _settle(data, drive, report=before, live=lambda _task: None)["reason"] == "liveness_unknown"
    assert "under_q_sec" not in before


def test_a_steps_seconds_under_the_interlock_end_where_the_interlock_ends(tmp_path, monkeypatch):
    """The move's seconds are those spent under the guard, on success and on failure alike: a move that fails counts
    the time it took inside the guard, never the warning logged after the guard released the queue lock."""
    import contextlib

    clock, active, busy = [0.0], [], []
    real_replace, real_mkdir = os.replace, Path.mkdir

    @contextlib.contextmanager
    def guard():
        clock[0] += 7  # the wait for the guard must not enter under_q_sec
        active.append(True)
        try:
            yield True
        finally:
            active.pop()

    def replace(old, new):
        if active:
            clock[0] += 3  # the move's own time, under the guard
        if Path(old) in busy:
            raise OSError("drive in use")
        return real_replace(old, new)

    def mkdir(path, *args, **kwargs):
        if path.name == "custody_trash":
            assert not active, "preparing trash must not hold Q"
            clock[0] += 5
        return real_mkdir(path, *args, **kwargs)

    def warning(*_args, **_kwargs):
        assert not active, "the warning comes after the guard released Q"
        clock[0] += 12

    monkeypatch.setattr(task_custody, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(task_custody.os, "replace", replace)
    monkeypatch.setattr(Path, "mkdir", mkdir)
    monkeypatch.setattr(task_custody.log, "warning", warning)
    for name, fails in (("moved", False), ("in_use", True)):
        (tmp_path / name).mkdir()
        data, drive, _record = _cancelled_with_capture(tmp_path / name, "task_drives")
        busy[:] = [drive] if fails else []
        report = {}
        outcome = _settle(data, drive, report=report, guard=guard)
        assert outcome["status"] == ("retained" if fails else "removed"), outcome
        assert report["under_q_sec"][0]["move"] == 3, report["under_q_sec"]
        [phases] = report["move_phases_sec"]
        assert (phases["trash_mkdir"], phases["interlock_wait"], phases["rename"]) == (5, 7, 3)


def test_read_only_folders_in_custody_leftovers_never_strand_them(tmp_path):
    """A moved drive or a crashed settlement's staging carrying read-only folders and files (a Git
    object store, a tool's own modes) is removed whole by the permission-granting removal, so no
    trash entry waits forever for its identity to change; a staging entry younger than an hour (a
    settlement may still be running) is still left alone."""
    import stat

    data = tmp_path / "data"
    sealed = []

    def read_only_tree(entry: Path) -> Path:
        objects = entry / "data" / ".git" / "objects" / "ab"
        objects.mkdir(parents=True)
        (objects / "cdef").write_bytes(b"object")
        os.chmod(objects / "cdef", stat.S_IREAD)
        os.chmod(objects, stat.S_IREAD | stat.S_IEXEC)
        sealed.append(objects)
        return entry

    moved = read_only_tree(data / "state" / "custody_trash" / f"{TASK}-0123456789ab")
    staging = read_only_tree(data / "state" / "custody_staging" / f"{TASK}-fedcba987654")
    try:
        task_custody.sweep_custody_leftovers(data, min_age_sec=3600)
        assert staging.exists(), "a young staging entry may belong to a running settlement"
        task_custody.sweep_custody_leftovers(data, min_age_sec=0)
        assert not staging.exists()
        assert task_custody.remove_custody_trash(data) == {"removed": 1, "stuck": {}, "holds": []}
        assert not moved.exists()
    finally:
        for objects in sealed:
            if objects.exists():
                os.chmod(objects, stat.S_IRWXU)


@pytest.mark.parametrize("probe", [None, lambda _task: True, lambda _task: None])
def test_unknown_or_live_ownership_deletes_nothing(tmp_path, probe):
    data, drive, record = _cancelled_with_capture(tmp_path)
    outcome = task_custody.settle_child_drive(data, TASK, drive, live=probe)
    assert outcome["status"] == "retained" and outcome["reason"] in {"liveness_unknown", "task_live"}
    assert drive.is_dir() and not _canonical(data, record["name"]).exists()


def test_reassignment_after_preparation_serves_no_prepared_bytes_or_rows(tmp_path, monkeypatch):
    data, drive, record = _cancelled_with_capture(tmp_path)
    staged = []
    real_plan = task_custody._child_store_plan

    def stage_then_reassign(*args, **kwargs):
        plan = real_plan(*args, **kwargs)
        staged.extend(item["staged"] for item in plan if item.get("staged") is not None)
        assert staged and all(path.is_file() for path in staged), "the old attempt prepared real bytes"
        return plan

    with monkeypatch.context() as patch:
        patch.setattr(task_custody, "_child_store_plan", stage_then_reassign)
        assert _settle(data, drive, live=lambda _tid: bool(staged))["reason"] == "task_live"
    assert not artifacts.task_artifact_dir_path(data, TASK).exists()
    assert list((data / "state" / "custody_staging").iterdir()) == []
    assert "artifacts" not in load_task_result(data, TASK)

    def plan_then_new_attempt(*args, **kwargs):
        plan = real_plan(*args, **kwargs)
        # Reassignment changes custody's drive witness; ordinary terminal
        # enrichment cannot invent a new attempt by replacing started_at.
        write_task_result(data, TASK, "cancelled", child_drive_root=str(tmp_path / "reassigned"))
        return plan

    monkeypatch.setattr(task_custody, "_child_store_plan", plan_then_new_attempt)
    assert _settle(data, drive)["reason"] == "canonical_changed"
    assert not artifacts.task_artifact_dir_path(data, TASK).exists() and drive.is_dir()


def test_an_unadopted_terminal_child_result_waits_for_copy_back(tmp_path, monkeypatch):
    from ouroboros import workspace_residual

    data = tmp_path / "data"
    drive = _drive(data, "headless")
    record = _capture(tmp_path, drive)
    write_task_result(drive, TASK, "completed", result="child answer", artifacts=[record], artifact_status="ready")
    write_task_result(data, TASK, "failed", result="orphan reconciled", child_drive_root=str(drive))

    with monkeypatch.context() as patch:
        patch.setattr(workspace_residual, "try_adopt_unadopted_drive", lambda *_a, **_k: False)
        assert _settle(data, drive)["reason"] == "child_result_unadopted"
        assert drive.is_dir()

    # 2A adopt-first: bounded adoption merges the unadopted child result (preserving canonical failure + child_status)
    # and removes the healthy child drive once refs are safely in canonical custody.
    report = _settle(data, drive)
    assert report["status"] == "removed", report
    settled = load_task_result(data, TASK)
    assert (settled["status"], settled["result"], settled["child_status"]) == ("failed", "orphan reconciled", "completed")


def test_a_pending_artifact_may_be_adopted_before_the_move_gate(tmp_path):
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    record = _capture(tmp_path, drive)
    write_task_result(drive, TASK, "completed", result="answer", artifacts=[record], artifact_status="ready")
    write_task_result(data, TASK, "completed", result="", child_drive_root=str(drive), artifact_status="pending")

    outcome = _settle(data, drive)
    assert outcome["status"] == "removed", outcome
    assert load_task_result(data, TASK)["artifact_status"] == "ready"
    assert _canonical(data, record["name"]).is_file()


def test_a_timeout_retry_occupying_the_original_drive_keeps_it_until_its_own_custody(tmp_path, monkeypatch):
    from ouroboros import workspace_residual

    data, drive, _record = _cancelled_with_capture(tmp_path)
    retry = "settle1r"
    write_task_result(drive, retry, "completed", result="retry answer")
    write_task_result(data, retry, "running", child_drive_root=str(drive))

    # The retry's canonical row is still running: only its DURABLE settlement counts, and when bounded
    # adoption fails its finished child result still waits for copy-back.
    assert _settle(data, drive)["reason"] == "canonical_not_settled"
    write_task_result(data, retry, "completed", result="retry answer")
    with monkeypatch.context() as patch:
        patch.setattr(workspace_residual, "try_adopt_unadopted_drive", lambda *_a, **_k: False)
        assert _settle(data, drive)["reason"] == "child_result_unadopted"
        assert drive.is_dir()
    assert _settle(data, drive)["status"] == "removed"


def test_a_drive_that_is_not_the_tasks_own_is_never_touched(tmp_path):
    data, drive, _record = _cancelled_with_capture(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert _settle(data, elsewhere)["reason"] == "not_own_drive" and elsewhere.is_dir()
    linked_base = data / "state" / "headless_tasks" / "linked1"
    linked_base.mkdir(parents=True)
    try:
        (linked_base / "data").symlink_to(drive, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    write_task_result(data, "linked1", "cancelled", result="cancelled")
    outcome = task_custody.settle_child_drive(data, "linked1", linked_base / "data", live=not_live)
    assert outcome["reason"] == "not_own_drive" and drive.is_dir()


def test_child_verification_receipts_are_unioned_before_the_drive_goes(tmp_path):
    data, drive, _record = _cancelled_with_capture(tmp_path)
    assert append_verification_receipt(drive, TASK, {"status": "pass", "criterion_id": "child-check"})
    assert _settle(data, drive)["status"] == "removed"
    assert [row.get("criterion_id") for row in read_verification_receipts(data, TASK)] == ["child-check"]


def test_unrecorded_files_are_carried_at_their_relpaths_without_invented_rows_and_a_collision_keeps_both(tmp_path):
    from ouroboros.task_status import load_effective_task_result

    data, drive, record = _cancelled_with_capture(tmp_path)
    store = artifacts.task_artifact_dir_path(drive, TASK)
    (store / "reports" / "a").mkdir(parents=True)
    (store / "reports" / "a" / "summary.txt").write_text("alpha", encoding="utf-8")
    (store / "notes.txt").write_text("child notes", encoding="utf-8")
    canonical_notes = _canonical(data, "notes.txt")
    canonical_notes.parent.mkdir(parents=True)
    canonical_notes.write_text("canonical notes", encoding="utf-8")
    write_task_result(data, TASK, "cancelled", artifacts=[artifacts.artifact_record(canonical_notes)])

    assert _settle(data, drive) == {"status": "removed", "reason": "", "published": 3}

    # Only recorded obligations become rows; a file nobody recorded keeps its bytes, not a row.
    recorded = {row.get("relpath") or row["name"] for row in load_task_result(data, TASK)["artifacts"]}
    assert recorded == {"notes.txt", record["name"]}
    assert _canonical(data, "reports/a/summary.txt").read_text(encoding="utf-8") == "alpha"
    assert canonical_notes.read_text(encoding="utf-8") == "canonical notes"  # the listed canonical file wins
    listed = {row.get("relpath") or row["name"]: row for row in load_effective_task_result(data, TASK)["artifacts"]}
    assert listed["reports/a/summary.txt"]["measured"] is False  # listed from the canonical store now
    assert listed["reports/a/summary.txt"]["path"] == str(_canonical(data, "reports/a/summary.txt").resolve())
    kept = [row for name, row in listed.items() if name.startswith("notes.") and name != "notes.txt"]
    assert len(kept) == 1 and Path(kept[0]["path"]).read_text(encoding="utf-8") == "child notes"


def test_a_file_named_like_the_index_of_a_link_to_a_database_is_stored(tmp_path):
    """The child's folder holds actual.sqlite, a link report -> actual.sqlite and the user's own
    report-shm. SQLite's index of actual.sqlite would be actual.sqlite-shm, beside the real file, so
    report-shm is an ordinary artifact the settlement stores before the drive goes (taken for an index
    through the link, it was left out and removed with the drive, never stored)."""
    data, drive, _record = _cancelled_with_capture(tmp_path)
    store = artifacts.task_artifact_dir_path(drive, TASK)
    conn = sqlite3.connect(store / "actual.sqlite")
    conn.execute("CREATE TABLE t(v)")
    conn.close()
    try:
        (store / "report").symlink_to("actual.sqlite")
    except OSError:
        pytest.skip("symbolic links need a privilege here")
    (store / "report-shm").write_text("the user's report\n", encoding="utf-8")

    assert _settle(data, drive)["status"] == "removed"
    assert _canonical(data, "report-shm").read_text(encoding="utf-8") == "the user's report\n"
    assert _canonical(data, "actual.sqlite").is_file()


def test_admission_rollback_removes_only_a_never_started_drive(tmp_path):
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    assert not headless.remove_subagent_task_drive(data, TASK, live=not_live)  # no settled row: custody owed
    assert headless.remove_subagent_task_drive(data, TASK, live=not_live, admission_rollback=True)
    assert not drive.exists()

    shared = tmp_path / "shared"
    shared_drive = _drive(shared, "headless")
    write_task_result(shared_drive, "retry", "running")
    write_task_result(shared, "retry", "cancelled")
    assert not headless.remove_subagent_task_drive(shared, TASK, live=not_live, admission_rollback=True)
    assert shared_drive.is_dir()  # another occupant rules out the admission exception

    drive = _drive(data, "headless")
    owner_mailbox.write_task_message(drive, "early words", TASK, source_task_id="parent1")
    assert not headless.remove_subagent_task_drive(data, TASK, live=not_live, admission_rollback=True)
    assert drive.is_dir()


def test_late_mail_before_terminal_between_terminal_and_gc_and_after_gc(tmp_path):
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    owner_mailbox.write_task_message(drive, "before terminal", TASK, source_task_id="parent1", msg_id="m1")
    write_task_result(data, TASK, "cancelled", result="Cancelled before start.")
    held = load_task_result(data, TASK)["unread_mailbox"]
    assert [json.loads(row)["msg_id"] for row in held["rows"]] == ["m1"] and held["read_complete"] is True
    assert not owner_mailbox._ack_path(drive, TASK).exists()  # the capture acknowledges nothing

    owner_mailbox.write_task_message(drive, "after terminal", TASK, source_task_id="parent1", msg_id="m2")
    before = load_task_result(data, TASK)["updated_at"]
    assert _settle(data, drive)["status"] == "removed"
    assert [json.loads(row)["msg_id"] for row in load_task_result(data, TASK)["unread_mailbox"]["rows"]] == ["m1", "m2"]
    assert load_task_result(data, TASK)["updated_at"] != before

    # A sender after the drive went recreates only its mailbox; the next settlement holds it.
    assert owner_mailbox.write_task_message(drive, "after gc", TASK, source_task_id="parent1", msg_id="m3")
    assert drive.is_dir()
    assert _settle(data, drive)["status"] == "removed"
    rows = load_task_result(data, TASK)["unread_mailbox"]["rows"]
    assert [json.loads(row)["msg_id"] for row in rows] == ["m1", "m2", "m3"]
    stamp = load_task_result(data, TASK)["updated_at"]
    assert task_custody.settle_task_mailbox(data, TASK, data)  # nothing owed: no rewrite
    assert load_task_result(data, TASK)["updated_at"] == stamp


def test_a_sender_racing_the_settlement_is_held_or_waits_never_lost(tmp_path, monkeypatch):
    """A row appended while the publication phase runs (the mail lock is free then) is seen by
    the final check and keeps the drive; one appended while the final check holds the mail
    lock waits and lands in a recreated mailbox; each is held by the next settlement."""
    data, drive, _record = _cancelled_with_capture(tmp_path)
    real_publish, real_recheck = task_custody._publish, task_custody._recheck_occupant

    def send(text, msg_id):
        landed = threading.Event()
        threading.Thread(target=lambda: owner_mailbox.write_task_message(
            drive, text, TASK, source_task_id="parent1", msg_id=msg_id) and landed.set(), daemon=True).start()
        return landed

    def publish_while_a_sender_lands(*args, **kwargs):
        # After the publication phase read the mailbox and before its row write: no lock stops the sender.
        assert send("during publication", "a").wait(5), "the publication phase never blocks a sender"
        return real_publish(*args, **kwargs)

    monkeypatch.setattr(task_custody, "_publish", publish_while_a_sender_lands)
    assert _settle(data, drive)["reason"] == "unread_mailbox_uncustodied"
    assert drive.is_dir()
    monkeypatch.undo()
    waiting = []

    def recheck_while_a_sender_waits(*args, **kwargs):
        landed = send("during the move", "b")
        assert not landed.wait(0.3), "an append landed inside the mail lock"
        waiting.append(landed)
        return real_recheck(*args, **kwargs)

    monkeypatch.setattr(task_custody, "_recheck_occupant", recheck_while_a_sender_waits)
    assert _settle(data, drive)["status"] == "removed"
    assert waiting and waiting[0].wait(5)
    rows, complete = task_custody.unread_mail_rows(drive, TASK)
    assert complete and [json.loads(row)["msg_id"] for row in rows] == ["b"]  # recreated: only the late row
    monkeypatch.undo()
    assert _settle(data, drive)["status"] == "removed"
    assert [json.loads(row)["msg_id"] for row in load_task_result(data, TASK)["unread_mailbox"]["rows"]] == ["a", "b"]


def _nested_child(tmp_path):
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    store = artifacts.task_artifact_dir_path(drive, TASK, create=True)
    for sub, text in (("a", "alpha"), ("b", "beta")):
        (store / "reports" / sub).mkdir(parents=True)
        (store / "reports" / sub / "summary.txt").write_text(text, encoding="utf-8")
    write_task_result(drive, TASK, "completed", result="done", artifacts=artifacts.collect_task_artifact_records(drive, TASK))
    write_task_result(data, TASK, "running", child_drive_root=str(drive))
    return data, drive, store


def test_copy_back_keeps_nested_relpaths_and_versions_a_changed_mutable_copy(tmp_path):
    data, drive, store = _nested_child(tmp_path)
    task = {"id": TASK, "drive_root": str(drive)}

    copied = headless.copy_child_task_result(data, task)

    canonical = artifacts.task_artifact_dir_path(data, TASK)
    assert (canonical / "reports/a/summary.txt").read_text(encoding="utf-8") == "alpha"
    assert (canonical / "reports/b/summary.txt").read_text(encoding="utf-8") == "beta"
    assert sorted(row["relpath"] for row in copied["artifacts"]) == ["reports/a/summary.txt", "reports/b/summary.txt"]
    (store / "reports/a/summary.txt").write_text("alpha v2", encoding="utf-8")
    again = headless.copy_child_task_result(data, task)
    assert (canonical / "reports/a/summary.txt").read_text(encoding="utf-8") == "alpha v2"
    row = next(item for item in again["artifacts"] if item["relpath"] == "reports/a/summary.txt")
    assert row["sha256"] == artifacts.stream_artifact_file(canonical / "reports/a/summary.txt")["sha256"]
    versions = data / "task_results" / "artifact_versions" / TASK / "summary.txt"
    assert [path.read_text(encoding="utf-8") for path in versions.iterdir()] == ["alpha"]


def test_relpath_is_result_identity_but_the_physical_store_is_not(tmp_path):
    from ouroboros.tools.join_ledger import _child_result_sha256

    data, drive, store = _nested_child(tmp_path)
    row = next(item for item in artifacts.collect_task_artifact_records(drive, TASK)
               if item.get("relpath") == "reports/a/summary.txt")
    relocated = {**row, "path": str(artifacts.task_artifact_dir_path(data, TASK) / row["relpath"])}
    renamed = {**relocated, "relpath": "reports/b/summary.txt"}
    changed = {**relocated, "sha256": "0" * 64}

    def result(artifact):
        return {"status": "completed", "result": "done", "artifacts": [artifact]}

    assert _child_result_sha256(result(row)) == _child_result_sha256(result(relocated))  # publication moves nothing
    assert _child_result_sha256(result(row)) != _child_result_sha256(result(renamed))
    assert _child_result_sha256(result(row)) != _child_result_sha256(result(changed))  # content is identity
    (store / "flat.txt").write_text("flat", encoding="utf-8")
    flat = next(item for item in artifacts.collect_task_artifact_records(drive, TASK) if item["name"] == "flat.txt")
    assert "relpath" not in flat  # a top-level legacy row keeps its historical identity


# ----------------------------------------------------------------------------- structural probes
# One probe per review finding: the class of failure, not the local example.


@pytest.mark.parametrize(("recorded_by", "kind"), [
    ("child_result", "headless"),
    ("canonical_row", "task_drives"),
    ("registration", "headless"),
])
def test_obligations_are_derived_before_the_store_is_looked_at(tmp_path, kind, recorded_by):
    """F1: a WHOLE child store that is gone is a missing source for every recorded row, not
    permission: no row is dropped, the drive stays, a restore converges (both layouts)."""
    import shutil

    data, drive, record = _cancelled_with_capture(tmp_path, kind)
    store = artifacts.task_artifact_dir_path(drive, TASK)
    if recorded_by == "canonical_row":
        write_task_result(drive, TASK, "running", artifacts=[])
        write_task_result(data, TASK, "cancelled", artifacts=[record])  # a legacy row naming the child path
    elif recorded_by == "registration":
        write_task_result(drive, TASK, "running", artifacts=[])  # only the store's own registration remains
        registration = store / ".artifact_manifest.json"
        assert json.loads(registration.read_text(encoding="utf-8"))["artifacts"][record["name"]]["immutable"] is True
    canonical_before = load_task_result(data, TASK).get("artifacts")
    if recorded_by == "registration":
        Path(record["path"]).unlink()  # the file is gone, the registration stays
    else:
        shutil.rmtree(store)

    outcome = _settle(data, drive)

    assert outcome == {"status": "retained", "reason": "artifact_source_missing", "published": 0}, outcome
    assert drive.is_dir() and not _canonical(data, record["name"]).exists()
    assert load_task_result(data, TASK).get("artifacts") == canonical_before  # nothing dropped
    store.mkdir(parents=True, exist_ok=True)
    Path(record["path"]).write_text("captured report", encoding="utf-8")
    if recorded_by == "registration":
        pass  # the registration still names the capture
    assert _settle(data, drive) == {"status": "removed", "reason": "", "published": 1}
    row = next(item for item in load_task_result(data, TASK)["artifacts"] if item["name"] == record["name"])
    assert (row["sha256"], row["immutable"], row["path"]) == (record["sha256"], True, str(_canonical(data, record["name"]).resolve()))


def test_a_recorded_mutable_file_whose_source_is_gone_retains_unless_a_canonical_row_holds_it(tmp_path):
    """F1: a mutable obligation without its source is not permission either; only a canonical
    row recording the same relpath at a verified canonical copy supersedes it."""
    data, drive, _record = _cancelled_with_capture(tmp_path)
    store = artifacts.task_artifact_dir_path(drive, TASK)
    notes = store / "notes.txt"
    notes.write_text("child notes", encoding="utf-8")
    mutable = artifacts.artifact_record(notes)
    write_task_result(drive, TASK, "running", artifacts=[mutable])
    notes.unlink()

    assert _settle(data, drive)["reason"] == "artifact_source_missing" and drive.is_dir()

    canonical_notes = _canonical(data, "notes.txt")
    canonical_notes.parent.mkdir(parents=True)
    canonical_notes.write_text("child notes", encoding="utf-8")
    write_task_result(data, TASK, "cancelled", artifacts=[artifacts.artifact_record(canonical_notes)])
    assert _settle(data, drive)["status"] == "removed"
    canonical_notes.write_text("someone changed it", encoding="utf-8")  # an unverified copy proves nothing


def test_a_raw_nonterminal_row_is_never_settled_on_an_effective_projection(tmp_path):
    """F2: the durable row alone settles; a status-only projection (an orphan the reconciler
    has not persisted) is not custody, however terminal it reads."""
    from ouroboros.task_status import load_effective_task_result

    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(drive, TASK, "running")
    write_task_result(data, TASK, "running", child_drive_root=str(drive), result_status="infra_failed",
                      reason_code="provider_failure", result="provider failed")
    (data / "state" / "queue_snapshot.json").write_text('{"pending": [], "running": []}', encoding="utf-8")
    assert load_effective_task_result(data, TASK)["status"] == "failed"

    assert _settle(data, drive)["reason"] == "canonical_not_settled" and drive.is_dir()


@pytest.mark.parametrize("event", ["new_occupant", "live_again", "interlock_closed", "generation_closed"])
def test_the_move_happens_only_under_the_interlock_with_a_fresh_census_and_probe(tmp_path, event):
    """F2: the drive moves inside the caller's ownership interlock (the supervisor's queue
    lock): an occupant that landed after the last probe, ownership that came back, a closed
    interlock or a closed generation each keep the drive; the next open pass converges."""
    import contextlib

    data, drive, record = _cancelled_with_capture(tmp_path)
    interlocked = False

    @contextlib.contextmanager
    def guard():
        nonlocal interlocked
        if event == "new_occupant":  # what a timeout retry's mailbox copy does under the queue lock
            owner_mailbox.write_task_message(drive, "retry words", "settle1r", source_task_id="parent1")
        interlocked = True
        try:
            yield event != "interlock_closed"
        finally:
            interlocked = False

    def probe(_task):
        return event == "live_again" and interlocked  # ownership returns at the move, not staging or publication

    outcome = _settle(data, drive, live=probe, guard=guard,
                      stop=(lambda: True) if event == "generation_closed" else None)
    assert outcome["reason"] == {"new_occupant": "drive_occupant_changed", "live_again": "task_live",
                                 "interlock_closed": "generation_closed", "generation_closed": "generation_closed"}[event]
    assert drive.is_dir() and Path(record["path"]).read_text(encoding="utf-8") == "captured report"
    if event == "generation_closed":
        assert not artifacts.task_artifact_dir_path(data, TASK).exists(), "closed before any publication"
    else:
        assert _canonical(data, record["name"]).is_file()  # the publication phase already secured the bytes
        assert record["sha256"] in {row.get("sha256") for row in load_task_result(data, TASK)["artifacts"]}
    if event == "new_occupant":
        write_task_result(data, "settle1r", "cancelled", result="never ran")
    assert _settle(data, drive)["status"] == "removed"


@pytest.mark.parametrize("kind", ["headless", "task_drives"])
def test_the_move_releases_the_store_handles_the_pass_itself_opened_inside_the_drive(tmp_path, monkeypatch, kind):
    """Windows moves no folder while a file below it is open, and the pass itself reads the
    drive's store through the per-thread connection cache: the move releases those handles
    first. A lease still active inside the drive keeps it, as a transient retention the
    next pass attempts again."""
    from ouroboros import store

    data, drive, _record = _cancelled_with_capture(tmp_path, kind)
    real_replace = os.replace

    def windows_replace(source, target):  # the Windows rule, applied to the store cache
        prefix = os.path.join(os.path.realpath(source), "")
        held = [name for pool in list(store._CONNECTION_POOLS) for name in pool.entries
                if os.path.realpath(name).startswith(prefix)]
        if held:
            raise PermissionError(5, "Access is denied", str(source))
        return real_replace(source, target)

    monkeypatch.setattr(task_custody.os, "replace", windows_replace)
    leased, release = threading.Event(), threading.Event()

    def hold():
        with store.open_store(drive, write=False):
            leased.set()
            release.wait()  # the finally below releases it; join bounds the test

    worker = threading.Thread(target=hold)
    worker.start()
    try:
        assert leased.wait(5)
        outcome = _settle(data, drive)
        assert outcome["status"] == "retained" and outcome["reason"] == "store_busy" and drive.is_dir()
        rested = {}
        task_custody.record_rest(rested, kind, data, TASK, tmp_path, drive, outcome)
        assert rested == {}, "a busy store is attempted again on the next pass"
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive()
    assert _settle(data, drive)["status"] == "removed" and not drive.exists()



def test_the_worker_that_ran_the_task_releases_its_own_handles_on_the_drive(tmp_path):
    """The settlement can close only the server's cached handles: the pool worker that ran the
    task read the drive's store in its own process and releases those once the task ends. A
    late thread still leasing one keeps it, and that thread's end closes it; every idle
    handle goes at once, so the drive never waits on a cache nothing will use again."""
    from ouroboros import store
    from supervisor.worker_process import _release_drive_stores

    data, drive, _record = _cancelled_with_capture(tmp_path)
    with store.open_store(drive, write=False) as txn:
        idle = txn.conn
    leased, release, late = threading.Event(), threading.Event(), []

    def late_thread():
        with store.open_store(drive, write=False) as txn:
            late.append(txn.conn)
            leased.set()
            release.wait()  # the finally below releases it; join bounds the test

    worker = threading.Thread(target=late_thread)
    worker.start()
    try:
        assert leased.wait(5)
        _release_drive_stores(drive)
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            idle.execute("SELECT 1")
        assert late[0].execute("SELECT 1").fetchone()[0] == 1, "a late lease is never closed under it"
    finally:
        release.set()
        worker.join(10)
    assert not worker.is_alive()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        late[0].execute("SELECT 1")  # the late thread's end disposed of its own handle

def test_a_copy_back_between_preparation_and_publication_is_seen_by_the_revision(tmp_path, monkeypatch):
    """F3: a publisher that changed the row's custody fields after the plan was prepared
    (same status, same attempt) aborts the publication; the next pass converges."""
    data, drive, store = _nested_child(tmp_path)
    task = {"id": TASK, "drive_root": str(drive)}
    headless.copy_child_task_result(data, task)
    assert load_task_result(data, TASK)["status"] == "completed"
    headless.retry_child_task_refs(data, drive, TASK)
    real = task_custody._child_store_plan

    def plan_then_republish(*args, **kwargs):
        plan = real(*args, **kwargs)
        (store / "reports/a/summary.txt").write_text("alpha v2", encoding="utf-8")
        headless.copy_child_task_result(data, task)  # a same-status enrichment of the artifact rows
        return plan

    monkeypatch.setattr(task_custody, "_child_store_plan", plan_then_republish)
    assert _settle(data, drive)["reason"] == "canonical_changed" and drive.is_dir()
    monkeypatch.undo()
    headless.retry_child_task_refs(data, drive, TASK)
    assert _settle(data, drive)["status"] == "removed"
    row = next(item for item in load_task_result(data, TASK)["artifacts"] if item.get("relpath") == "reports/a/summary.txt")
    assert Path(row["path"]).read_text(encoding="utf-8") == "alpha v2"


def test_a_destination_created_after_preparation_is_never_overwritten(tmp_path, monkeypatch):
    """F3: destination identity is checked before every effect; different bytes that appeared
    meanwhile keep their name and the capture publishes beside them on the next pass."""
    data, drive, record = _cancelled_with_capture(tmp_path)
    target = _canonical(data, record["name"])
    real = task_custody._child_store_plan

    def plan_then_intruder(*args, **kwargs):
        plan = real(*args, **kwargs)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("intruder", encoding="utf-8")
        return plan

    monkeypatch.setattr(task_custody, "_child_store_plan", plan_then_intruder)
    assert _settle(data, drive)["reason"] == "destination_changed"
    assert target.read_text(encoding="utf-8") == "intruder" and drive.is_dir()
    assert list((data / "state" / "custody_staging").iterdir()) == []
    monkeypatch.undo()
    assert _settle(data, drive)["status"] == "removed"
    assert target.read_text(encoding="utf-8") == "intruder"
    beside = next(item for item in load_task_result(data, TASK)["artifacts"] if item["sha256"] == record["sha256"])
    assert Path(beside["path"]).read_text(encoding="utf-8") == "captured report" and beside["name"] != record["name"]


def test_a_row_change_after_the_publication_readback_keeps_the_drive(tmp_path, monkeypatch):
    """F3: the final check under the interlock re-reads the row against the revision the
    publication phase left; a concurrent same-status enrichment after that readback
    retains, and the next pass merges without dropping either row."""
    data, drive, record = _cancelled_with_capture(tmp_path)
    late = data / "late.txt"
    late.write_text("late", encoding="utf-8")
    real = task_custody._recheck_occupant

    def enrich_then_recheck(*args, **kwargs):
        current = load_task_result(data, TASK)
        write_task_result(data, TASK, "cancelled", artifacts=[*current["artifacts"], artifacts.artifact_record(late)])
        return real(*args, **kwargs)

    monkeypatch.setattr(task_custody, "_recheck_occupant", enrich_then_recheck)
    assert _settle(data, drive)["reason"] == "canonical_changed" and drive.is_dir()
    monkeypatch.undo()
    assert _settle(data, drive)["status"] == "removed"
    names = {row["name"] for row in load_task_result(data, TASK)["artifacts"]}
    assert {record["name"], "late.txt"} <= names


def test_copy_back_and_settlement_share_one_publication_lock(tmp_path, monkeypatch):
    """F3: copy-back publishes under the same custody lock a settlement holds, answers
    ``CustodyBusy`` while it is held (no artifact failure is stamped), and publishes
    nothing for a drive a settlement already carried."""
    monkeypatch.setattr(headless, "PUBLICATION_LOCK_SEC", 0.2)
    data, drive, store = _nested_child(tmp_path)
    task = {"id": TASK, "drive_root": str(drive)}
    with task_custody.task_custody_lock(data, TASK) as locked:
        assert locked
        with pytest.raises(task_custody.CustodyBusy):
            headless.copy_child_task_result(data, task)
        report = headless.prepare_terminal_task_files(data, task)
    assert report["error"].startswith("CustodyBusy") and report["terminal_source_present"] is True
    assert load_task_result(data, TASK).get("artifact_status") != "failed"
    assert not artifacts.task_artifact_dir_path(data, TASK).exists()

    headless.copy_child_task_result(data, task)
    assert _settle(data, drive)["reason"] == "child_refs_pending"
    headless.retry_child_task_refs(data, drive, TASK)
    assert _settle(data, drive)["status"] == "removed"
    settled = load_task_result(data, TASK)
    assert headless.copy_child_task_result(data, task) is None  # the drive is gone: nothing to publish
    assert load_task_result(data, TASK) == settled
    assert headless.retry_child_task_refs(data, drive, TASK) == settled


def _attached(data, drive, count, *, msg_id):
    """Owner mail with COUNT staged attachments in the recipient's own store."""
    sources = []
    for index in range(count):
        source = data.parent / f"input-{msg_id}-{index}.txt"
        source.write_text(f"input {index} of {msg_id}", encoding="utf-8")
        sources.append(str(source))
    manifest = artifacts.stage_task_attachments(drive, TASK, sources)
    assert all(row["status"] == "staged" for row in manifest), manifest
    assert owner_mailbox.write_owner_message(drive, "see the files", TASK, msg_id=msg_id, attachment_manifest=manifest)
    return manifest


@pytest.mark.parametrize("count", [2, 30])
def test_unread_mail_inputs_are_carried_with_a_canonical_resolvable_closure(tmp_path, count):
    """F4: the exact row text is kept AND its attachments (inline, or the >25 manifest source)
    reach the canonical store with their captured identity, projected per row."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    _attached(data, drive, count, msg_id="m1")
    write_task_result(data, TASK, "cancelled", result="Cancelled before start.")
    row = load_task_result(data, TASK)["unread_mailbox"]["rows"][0]
    entry = json.loads(row)
    assert (count > 25) == ("attachment_manifest_ref" in entry)

    assert _settle(data, drive)["status"] == "removed"

    custody = load_task_result(data, TASK)["unread_mailbox"]
    assert custody["rows"] == [row]  # the exact line, byte for byte
    projection = custody["inputs"][task_custody._row_key(row)]
    resolved = artifacts.resolve_attachment_manifest(data, TASK, projection)
    assert len(resolved) == count
    canonical_store = artifacts.task_artifact_dir_path(data, TASK).resolve()
    for item in resolved:
        assert Path(item["abs_path"]).is_relative_to(canonical_store)
        artifacts.stream_artifact_file(Path(item["abs_path"]), expected=item)
    assert not drive.exists()


def test_inputs_that_cannot_be_carried_keep_the_drive(tmp_path, monkeypatch):
    """F4: a copy, write or read-back failure of an input closure retains; late mail
    attachments after a complete copy-back are carried by the settlement, not by the
    promotion mark."""
    data, drive, store = _nested_child(tmp_path)
    headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    headless.retry_child_task_refs(data, drive, TASK)
    assert load_task_result(data, TASK)["child_ref_promotion"]["status"] == "complete"
    manifest = _attached(data, drive, 1, msg_id="late")  # after the promotion completed
    staged = Path(manifest[0]["abs_path"])
    original = artifacts.copy_artifact_file

    def refuse_inputs(source, destination, **kwargs):
        if "attachments" in str(destination):
            raise OSError("input copy failed")
        return original(source, destination, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", refuse_inputs)
    assert _settle(data, drive)["reason"] == "inputs_uncustodied" and drive.is_dir()
    monkeypatch.undo()
    staged.unlink()
    assert _settle(data, drive)["reason"] == "inputs_uncustodied"  # a missing input is no permission either
    staged.write_text("input 0 of late", encoding="utf-8")
    assert _settle(data, drive)["status"] == "removed"
    projection = next(iter(load_task_result(data, TASK)["unread_mailbox"]["inputs"].values()))
    assert artifacts.resolve_attachment_manifest(data, TASK, projection)[0]["abs_path"].startswith(
        str(artifacts.task_artifact_dir_path(data, TASK).resolve()))


def test_the_view_ranks_identity_apart_from_location_and_refuses_a_conflict(tmp_path):
    """F5: the highest-ranked identity claim wins wherever it was recorded (both drive orders),
    a registration whose file is gone still shows its identity, and a canonical measured row
    that names different bytes than the child's immutable capture is a refusal, never a
    downgrade."""
    from ouroboros.task_status import load_effective_task_result

    data = tmp_path / "data"
    headless_drive = _drive(data, "headless")
    direct_drive = _drive(data, "task_drives")
    capture = _capture(tmp_path, headless_drive)  # an immutable registration in one drive
    twin = artifacts.task_artifact_dir_path(direct_drive, TASK, create=True) / capture["name"]
    twin.write_text("captured report", encoding="utf-8")  # the same relpath listed unmeasured in the other
    write_task_result(data, TASK, "cancelled", result="x")
    for order in (True, False):
        rows = task_custody.store_artifact_view(data, TASK, [], {} if order else None)
        row = next(item for item in rows if item["name"] == capture["name"])
        assert (row["sha256"], row["immutable"], row.get("measured")) == (capture["sha256"], True, None)

    Path(capture["path"]).unlink()  # registration only, file gone
    twin.unlink()
    row = next(item for item in load_effective_task_result(data, TASK)["artifacts"] if item["name"] == capture["name"])
    assert (row["sha256"], row["immutable"]) == (capture["sha256"], True)

    canonical_copy = _canonical(data, capture["name"])
    canonical_copy.parent.mkdir(parents=True)
    canonical_copy.write_text("someone else's bytes", encoding="utf-8")
    write_task_result(data, TASK, "cancelled", artifacts=[artifacts.artifact_record(canonical_copy)])
    row = next(item for item in load_effective_task_result(data, TASK)["artifacts"] if item["name"] == capture["name"])
    assert row["status"] == "failed" and "conflict" in row["errors"][-1]
    assert (row["sha256"], row["immutable"], row["path"]) == (capture["sha256"], True, str(canonical_copy))


def test_a_file_its_copy_back_holds_pending_shows_the_failure_its_canonical_row_notes(tmp_path):
    """The canonical row of a file its copy-back holds pending in the child's store is the row shown, its failure
    noted, before the child's own row of the same bytes: Files (``web/modules/result_files.js``) links no copy that
    has not come home."""
    from ouroboros.history_retention import DEFERRED_KIND
    from ouroboros.task_status import load_effective_task_result

    data = tmp_path / "data"
    artifacts.task_artifact_dir_path(data, TASK, create=True)
    drive = _drive(data, "headless")
    notes = artifacts.task_artifact_dir_path(drive, TASK, create=True) / "notes.md"
    notes.write_bytes(b"# Notes\n\nthe child's own\n")
    own = artifacts.artifact_record(notes)
    failed = {**own, "copy_status": "failed", "copy_error": "OSError: kept"}  # the copy-back's row of it
    write_task_result(drive, TASK, "running", artifacts=[own])
    write_task_result(data, TASK, "running", artifacts=[failed], child_drive_root=str(drive), child_ref_promotion={
        "schema_version": 1, "status": "incomplete", "pending_refs": [
            {"kind": DEFERRED_KIND, "path": str(drive), "reason": "background_history_retention"},
            {"kind": "task_artifact", "path": own["path"], "reason": "OSError: kept"}]})
    [shown] = [item for item in load_effective_task_result(data, TASK)["artifacts"] if item.get("name") == "notes.md"]
    assert (shown["sha256"], shown.get("copy_status"), shown.get("copy_error")) == (
        own["sha256"], "failed", "OSError: kept") and not shown.get("errors"), shown


@pytest.mark.parametrize("spelling", ["resolved", "linked"])
@pytest.mark.parametrize("held", ["release_pending", "canonical_unreadable"])
def test_a_copy_back_held_short_names_the_childs_own_file_and_its_retry_settles_that_row(
        tmp_path, monkeypatch, held, spelling):
    """A copy-back that cannot finish keeps the child's row, its failure noted, with a pending reference to the
    child's own file as the copy-back read it, never to a canonical copy found holding the same bytes; the retry
    selects that row also where the configured data root reaches the resolved one through a link, and settles it:
    once the owner's decided move of its address is accounted, as the released file (never copied back over the
    release); once the canonical copy reads again, as that copy."""
    from ouroboros import payload_release_state as release_state
    from ouroboros.task_store import patch_document

    real = tmp_path / "real"
    real.mkdir()
    if spelling == "linked":
        (tmp_path / "link").symlink_to(real, target_is_directory=True)
    data = (tmp_path / "link" if spelling == "linked" else real) / "data"
    drive = _drive(data, "headless")
    record = _capture(tmp_path, drive)
    child_file, canonical = Path(record["path"]), _canonical(data, record["name"])
    assert (str(child_file) != str(child_file.resolve())) == (spelling == "linked")  # the row keeps its spelling
    canonical.parent.mkdir(parents=True, exist_ok=True)
    canonical.write_bytes(child_file.read_bytes())  # the canonical store already holds these very bytes
    write_task_result(drive, TASK, "running", artifacts=[record])
    write_task_result(data, TASK, "running", child_drive_root=str(drive))

    def releases(operations, released):
        patch_document(data, TASK, lambda doc: {**(doc or {}), release_state.KEY: {
            "offers": {}, "operations": operations, "released": released}})

    copy = artifacts.copy_artifact_file
    if held == "release_pending":  # the owner's decided move of this address is not accounted yet
        releases({"op-1": {"state": "moving", "staging": "st-1", "files": [{"path": canonical.name, "slot": "0"}]}},
                 {})
    else:  # the canonical copy holding these bytes cannot be read back this time
        def unreadable(source, destination, **kwargs):
            if Path(destination).resolve() == canonical.resolve():
                raise OSError(errno.EIO, "Input/output error", str(destination))
            return copy(source, destination, **kwargs)

        monkeypatch.setattr(artifacts, "copy_artifact_file", unreadable)
    copied, state = observability.promote_child_task_refs(data, drive, TASK, {"artifacts": [record]})
    [row] = copied["artifacts"]
    refs = [ref for ref in state["pending_refs"] if ref.get("kind") == "task_artifact"]
    assert row.get("copy_status") == "failed" and row["path"] == record["path"], row
    assert [ref["path"] for ref in refs] == [str(child_file.resolve())], refs  # never the canonical copy
    write_task_result(data, TASK, "running", artifacts=copied["artifacts"], child_ref_promotion=state)
    if held == "release_pending":  # the move is accounted: the canonical copy left with it
        canonical.unlink()
        releases({"op-1": {"state": "accounted", "staging": "st-1", "files": [{"path": canonical.name, "slot": "0"}],
                           "not_moved": [], "staging_held": []}},
                 {canonical.name: {"at": "2026-12-08T00:00:00Z", "operation": "op-1", "bytes": record["size"],
                                   "sha256": record["sha256"]}})
    else:
        monkeypatch.setattr(artifacts, "copy_artifact_file", copy)
    headless.retry_child_task_refs(data, drive, TASK)
    result = load_task_result(data, TASK)
    [settled] = result["artifacts"]
    assert not {"copy_status", "copy_error"} & set(settled), settled
    assert Path(settled["path"]).resolve() == canonical.resolve() and settled["sha256"] == record["sha256"], settled
    assert canonical.exists() == (held == "canonical_unreadable")  # a released file is never copied back
    assert not [ref for ref in (result.get("child_ref_promotion") or {}).get("pending_refs", [])
                if ref.get("kind") == "task_artifact"], result.get("child_ref_promotion")


def test_a_prunes_own_adoption_brings_a_childs_file_home_beside_a_returned_file_of_its_name(tmp_path):
    """A settlement that adopts a finished result nobody copied back (``try_adopt_unadopted_drive``) publishes through
    the same copy-back: a helper's returned file keeps its bytes and registration, the child's own file of that name
    comes home once, beside it, and the child's source container is merged before its drive goes."""
    from ouroboros.delegate_folder_results import RESULT_KIND

    data = tmp_path / "data"
    drive = _drive(data, "headless")
    returned = artifacts.task_artifact_dir_path(data, TASK, create=True) / "report.md"
    returned.write_bytes(b"the helper's report\n")
    artifacts._register_task_artifact_records(returned.parent, [{
        **artifacts.artifact_record(returned, kind=RESULT_KIND), "immutable": True}])
    registered = artifacts.registered_task_artifact(data, TASK, "report.md")
    own = artifacts.task_artifact_dir_path(drive, TASK, create=True) / "report.md"
    own.write_bytes(b"the child's own draft\n")
    row = artifacts.artifact_record(own)
    saved = artifacts.store_actor_source_bytes(drive, TASK, category="context_checkpoints", source_id="state",
                                               data=b"a saved state", extension="txt")
    write_task_result(drive, TASK, "completed", result="The child's answer.", artifacts=[row], artifact_status="ready")
    write_task_result(data, TASK, "completed", result="", child_drive_root=str(drive))

    assert _settle(data, drive)["status"] == "removed" and not drive.exists()
    result, beside = load_task_result(data, TASK), task_custody._collision(returned, row["sha256"])
    assert result["result"] == "The child's answer." and returned.read_bytes() == b"the helper's report\n"
    assert artifacts.registered_task_artifact(data, TASK, "report.md") == registered
    [home] = [item for item in result["artifacts"] if item.get("sha256") == row["sha256"]]
    assert (home["name"], Path(home["path"]).resolve(), beside.read_bytes()) == (
        beside.name, beside.resolve(), b"the child's own draft\n") and "copy_status" not in home, home
    assert sorted(path.name for path in returned.parent.glob("report*")) == sorted((returned.name, beside.name))
    assert artifacts.read_actor_source_bytes(data, TASK, saved) == b"a saved state"


def test_exact_rows_never_collapse_on_a_shared_msg_id(tmp_path):
    """F6: two different payloads under one msg_id are two unread rows; an acknowledgement
    reads only the first (delivered) one; the mailbox goes only under the post-work predicate."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    owner_mailbox.write_task_message(drive, "first payload", TASK, source_task_id="parent1", msg_id="dup")
    owner_mailbox.write_task_message(drive, "second payload", TASK, source_task_id="parent1", msg_id="dup")
    rows, complete = task_custody.unread_mail_rows(drive, TASK)
    assert complete and [json.loads(row)["text"] for row in rows] == ["first payload", "second payload"]
    assert owner_mailbox.acknowledge_task_messages(drive, TASK, ["dup"], wake_id="w1")
    rows, complete = task_custody.unread_mail_rows(drive, TASK)
    assert complete and [json.loads(row)["text"] for row in rows] == ["second payload"]
    write_task_result(data, TASK, "cancelled", result="x")
    held = load_task_result(data, TASK)["unread_mailbox"]
    assert [json.loads(row)["text"] for row in held["rows"]] == ["second payload"]
    assert task_custody.merge_unread_mail(held, {"rows": rows, "read_complete": True, "captured_at": "z"})["total"] == 1

    write_task_result(data, TASK, "cancelled", root_phase_checkpoint={"post_task_synthesis": "pending_once"})
    assert not owner_mailbox.cleanup_task_mailbox(drive, TASK) and owner_mailbox._mailbox_path(drive, TASK).is_file()
    assert _settle(data, drive)["reason"] == "post_work_open"
    empty = tmp_path / "empty"
    assert not task_custody.settle_task_mailbox(empty, "nobody1", empty)  # no canonical result: nothing goes
    write_task_result(data, TASK, "cancelled", root_phase_checkpoint={"post_task_synthesis": "completed"})
    assert owner_mailbox.cleanup_task_mailbox(drive, TASK) and not owner_mailbox._mailbox_path(drive, TASK).exists()


def test_a_closed_generation_stops_each_walk_before_its_next_commit(tmp_path, monkeypatch):
    """F7: the ref-promotion retry and the prune re-ask the generation predicate per item and
    at each publication's commit, so a first item held past the close publishes nothing more."""
    from ouroboros.observability import retry_pending_child_ref_promotions

    data = tmp_path / "data"
    pending = []
    for name in ("first1", "second1"):
        drive = headless.prepare_task_drive(data, name, "empty")
        source = drive / "report.txt"
        source.write_text(f"report of {name}", encoding="utf-8")
        record = artifacts.copy_file_to_task_artifacts(SimpleNamespace(drive_root=drive, task_id=name), source, immutable=True)
        write_task_result(drive, name, "completed", result="done", artifacts=[record], artifact_status="ready")
        write_task_result(data, name, "running", headless_child_drive_root=str(drive))
        Path(record["path"]).write_text("changed", encoding="utf-8")
        copied = headless.copy_child_task_result(data, {"id": name, "drive_root": str(drive)})
        assert copied["child_ref_promotion"]["status"] == "incomplete"
        Path(record["path"]).write_text(f"report of {name}", encoding="utf-8")
        pending.append(name)
    owner_mailbox.write_task_message(headless.task_state_dir(data, "first1") / "data", "late", "first1",
                                     source_task_id="parent1", msg_id="late")
    copies = []
    real_copy = artifacts.copy_artifact_file
    monkeypatch.setattr(artifacts, "copy_artifact_file", lambda *a, **k: copies.append(1) or real_copy(*a, **k))
    closed = []
    report = retry_pending_child_ref_promotions(data, stop=lambda: bool(closed) or closed.append(1))
    assert report["deferred"] == ["second1"] and report["retried"] == ["first1"]
    assert load_task_result(data, "first1")["child_ref_promotion"]["status"] == "incomplete", \
        "the generation closed at the first commit: nothing was published"
    assert load_task_result(data, "second1")["child_ref_promotion"]["status"] == "incomplete"
    assert copies == [], "a walk observed the close before it promoted any file"
    first_mailbox = owner_mailbox._mailbox_path(headless.task_state_dir(data, "first1") / "data", "first1")
    assert first_mailbox.is_file(), "a declined publication cleans no mailbox"
    monkeypatch.undo()
    assert retry_pending_child_ref_promotions(data)["completed"] == ["first1", "second1"]
    assert not first_mailbox.exists()
    assert [json.loads(row)["msg_id"] for row in load_task_result(data, "first1")["unread_mailbox"]["rows"]] == ["late"]

    later = 4_000_000_000
    report = headless.prune_headless_task_drives(data, retention_days=1, now=later, live=not_live, stop=lambda: True)
    assert report["deferred"] == ["first1", "second1"] and not report["pruned"]
    report = headless.prune_headless_task_drives(data, retention_days=1, now=later, live=not_live, budget=1)
    assert [row["task_id"] for row in report["pruned"]] == ["first1"] and report["deferred"] == ["second1"]
    assert report["cursor"] == "first1"
    report = headless.prune_headless_task_drives(data, retention_days=1, now=later, live=not_live, budget=1, after="first1")
    assert [row["task_id"] for row in report["pruned"]] == ["second1"]


def test_pure_custody_relocation_keeps_the_child_result_identity(tmp_path):
    """The parent's decision hash covers recorded identities, never the physical store: a
    settlement that only relocates recorded rows keeps it, a listing nobody recorded
    never enters it, and a content change still invalidates."""
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.join_ledger import _child_result_sha256

    data, drive, store = _nested_child(tmp_path)
    (store / "unrecorded.txt").write_text("nobody recorded me", encoding="utf-8")
    write_task_result(data, TASK, "completed", result="done", child_drive_root=str(drive))
    headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    before = _child_result_sha256(load_effective_task_result(data, TASK))
    assert _settle(data, drive)["reason"] == "child_refs_pending"
    headless.retry_child_task_refs(data, drive, TASK)
    assert _child_result_sha256(load_effective_task_result(data, TASK)) == before
    assert _settle(data, drive)["status"] == "removed"
    after_view = load_effective_task_result(data, TASK)
    assert _child_result_sha256(after_view) == before
    assert {row["name"] for row in after_view["artifacts"]} == {"summary.txt", "unrecorded.txt"}
    changed = next(row for row in after_view["artifacts"] if row.get("relpath") == "reports/a/summary.txt")
    Path(changed["path"]).write_text("alpha v3", encoding="utf-8")
    write_task_result(data, TASK, "completed", artifacts=[
        {**row, **artifacts.stream_artifact_file(row["path"])} if row is changed else row for row in after_view["artifacts"]
        if row.get("measured") is not False])
    assert _child_result_sha256(load_effective_task_result(data, TASK)) != before


# ------------------------------------------------------------------ exact-review repair probes
# One probe per finding of the whole-diff review: the class of failure, never the local example.


def test_a_mutable_child_edit_after_copy_back_is_published_not_lost(tmp_path):
    """P1: copy-back recorded A for a mutable file, so the child row and the canonical row AGREE;
    the child then rewrote it to same-length B without re-recording. Settlement compares the
    child's CURRENT bytes, never agreeing metadata: B publishes beside A, then the drive goes."""
    data, drive, store = _nested_child(tmp_path)
    headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    headless.retry_child_task_refs(data, drive, TASK)
    canonical = artifacts.task_artifact_dir_path(data, TASK)
    (store / "reports/a/summary.txt").write_text("ALPHA", encoding="utf-8")  # same length, no re-registration

    outcome = _settle(data, drive)

    assert outcome == {"status": "removed", "reason": "", "published": 1}
    assert (canonical / "reports/a/summary.txt").read_text(encoding="utf-8") == "alpha"  # never replaced
    current = next(row for row in load_task_result(data, TASK)["artifacts"]
                   if row["sha256"] == sha256(b"ALPHA").hexdigest())
    assert Path(current["path"]).read_text(encoding="utf-8") == "ALPHA"
    assert current["relpath"].startswith("reports/a/summary.") and current["name"] != "summary.txt"
    assert not drive.exists()


@pytest.mark.parametrize("claim", ["stale_child_claim", "digestless_canonical_row"])
def test_a_missing_mutable_source_is_held_only_by_agreeing_recorded_digests(tmp_path, claim):
    """P1: with the source gone, the canonical copy proves custody only when the canonical row
    records a digest it verifies against AND no child-side claim names other bytes; a stale or
    digest-less canonical row is convenient metadata, not preserved proof."""
    data, drive, store = _nested_child(tmp_path)
    headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    headless.retry_child_task_refs(data, drive, TASK)
    rel = "reports/a/summary.txt"
    child_rows = load_task_result(drive, TASK)["artifacts"]
    if claim == "stale_child_claim":
        write_task_result(drive, TASK, "completed", artifacts=[
            {**row, "sha256": "f" * 64} if row.get("relpath") == rel else row for row in child_rows])
    else:
        canonical_rows = load_task_result(data, TASK)["artifacts"]
        write_task_result(data, TASK, "completed", artifacts=[
            {key: value for key, value in row.items() if key != "sha256"} if row.get("relpath") == rel else row
            for row in canonical_rows])
    (store / rel).unlink()

    assert _settle(data, drive)["reason"] == "artifact_source_missing" and drive.is_dir()

    if claim == "stale_child_claim":
        write_task_result(drive, TASK, "completed", artifacts=child_rows)  # the claims agree again
    else:
        (store / rel).write_text("alpha", encoding="utf-8")  # the source is back: current bytes decide
    assert _settle(data, drive)["status"] == "removed"


@pytest.mark.parametrize("count", [2, 30])
def test_a_mailbox_cleanup_before_the_settlement_never_strands_unread_attachments(tmp_path, count):
    """P1: the loop thread's cheap cleanup keeps a mailbox whose unread rows carry inputs that
    are not in verified canonical custody; the off-loop cleanup carries them (one verified
    canonical projection per exact row) before it unlinks; the later settlement re-verifies the
    held closure and the drive goes with nothing stranded."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    _attached(data, drive, count, msg_id="m1")
    write_task_result(data, TASK, "cancelled", result="Cancelled before start.")
    row = load_task_result(data, TASK)["unread_mailbox"]["rows"][0]

    assert owner_mailbox.cleanup_task_mailbox(drive, TASK, canonical_root=data, carry_inputs=False) is False
    assert owner_mailbox._mailbox_path(drive, TASK).is_file()
    assert "inputs" not in load_task_result(data, TASK)["unread_mailbox"]

    assert owner_mailbox.cleanup_task_mailbox(drive, TASK, canonical_root=data) is True
    assert not owner_mailbox._mailbox_path(drive, TASK).exists()
    custody = load_task_result(data, TASK)["unread_mailbox"]
    assert custody["rows"] == [row]
    resolved = artifacts.resolve_attachment_manifest(data, TASK, custody["inputs"][task_custody._row_key(row)])
    canonical_store = artifacts.task_artifact_dir_path(data, TASK).resolve()
    assert len(resolved) == count and all(Path(item["abs_path"]).is_relative_to(canonical_store) for item in resolved)

    assert _settle(data, drive)["status"] == "removed"
    for item in resolved:
        artifacts.stream_artifact_file(Path(item["abs_path"]), expected=item)
    assert load_task_result(data, TASK)["unread_mailbox"]["rows"] == [row]


def test_a_held_projection_is_re_verified_not_trusted_by_its_key(tmp_path):
    """P1: a recorded closure whose canonical bytes are gone is not custody; the settlement
    re-carries it from the drive (and retains when the drive cannot supply it either)."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    manifest = _attached(data, drive, 1, msg_id="m1")
    write_task_result(data, TASK, "cancelled", result="Cancelled before start.")
    assert owner_mailbox.cleanup_task_mailbox(drive, TASK, canonical_root=data) is True
    row = load_task_result(data, TASK)["unread_mailbox"]["rows"][0]
    projection = load_task_result(data, TASK)["unread_mailbox"]["inputs"][task_custody._row_key(row)]
    canonical_copy = Path(artifacts.resolve_attachment_manifest(data, TASK, projection)[0]["abs_path"])
    canonical_copy.unlink()  # the key is still there; the bytes are not
    source = Path(manifest[0]["abs_path"])
    source.rename(source.with_name("hidden"))

    assert _settle(data, drive)["reason"] == "inputs_uncustodied" and drive.is_dir()

    source.with_name("hidden").rename(source)
    assert _settle(data, drive)["status"] == "removed"
    artifacts.stream_artifact_file(canonical_copy, expected=projection["attachment_manifest"][0])


@pytest.mark.parametrize("late", ["attachments", "text"])
def test_a_row_landing_between_preparation_and_publication_is_carried_in_the_same_pass(tmp_path, monkeypatch, late):
    """P1: the input closure is derived under the custody lock from the CURRENT mailbox and the
    durable rows, so mail that lands after preparation is carried, never marked complete on
    the strength of the rows prepared earlier."""
    data, drive, _record = _cancelled_with_capture(tmp_path)
    real = task_custody._child_store_plan

    def plan_then_late_mail(*args, **kwargs):
        plan = real(*args, **kwargs)
        if late == "attachments":
            _attached(data, drive, 1, msg_id="late")
        else:
            owner_mailbox.write_owner_message(drive, "late words", TASK, msg_id="late")
        return plan

    monkeypatch.setattr(task_custody, "_child_store_plan", plan_then_late_mail)
    assert _settle(data, drive)["status"] == "removed"
    custody = load_task_result(data, TASK)["unread_mailbox"]
    row = next(item for item in custody["rows"] if json.loads(item)["msg_id"] == "late")
    if late == "attachments":
        resolved = artifacts.resolve_attachment_manifest(data, TASK, custody["inputs"][task_custody._row_key(row)])
        artifacts.stream_artifact_file(Path(resolved[0]["abs_path"]), expected=resolved[0])
        assert Path(resolved[0]["abs_path"]).is_relative_to(artifacts.task_artifact_dir_path(data, TASK).resolve())
    else:
        assert "inputs" not in custody


def test_publication_never_overwrites_bytes_that_appear_between_the_check_and_the_placement(tmp_path, monkeypatch):
    """F3: the identity check and the placement are two steps for the OS, so the placement
    itself is create-only: an intruder landing between them keeps its bytes, the pass retains,
    and the capture publishes beside it on the next pass."""
    data, drive, record = _cancelled_with_capture(tmp_path)
    real = task_custody._identity
    intruded = []

    def identity_then_intruder(path):
        observed = real(path)
        if path.name == record["name"] and path.parent.name == TASK and observed is None and not intruded:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("intruder", encoding="utf-8")
            intruded.append(path)
        return observed

    monkeypatch.setattr(task_custody, "_identity", identity_then_intruder)
    assert _settle(data, drive)["reason"] == "destination_changed"
    monkeypatch.undo()
    assert intruded and intruded[0].read_text(encoding="utf-8") == "intruder" and drive.is_dir()
    assert list((data / "state" / "custody_staging").iterdir()) == []
    assert _settle(data, drive)["status"] == "removed"
    assert intruded[0].read_text(encoding="utf-8") == "intruder"
    beside = next(item for item in load_task_result(data, TASK)["artifacts"] if item["sha256"] == record["sha256"])
    assert Path(beside["path"]).read_text(encoding="utf-8") == "captured report" and beside["name"] != record["name"]


def test_every_canonical_store_publisher_takes_the_one_custody_lock(tmp_path):
    """F3: host artifact finalization publishes into the same canonical store as copy-back and
    settlement, so it takes the same custody lock and answers ``CustodyBusy`` while it is held."""
    data, drive, _store = _nested_child(tmp_path)
    task = {"id": TASK, "drive_root": str(drive)}
    lock_budget = 0.01  # Exercise real contention without waiting out the production budget.
    with task_custody.task_custody_lock(data, TASK) as locked:
        assert locked
        with pytest.raises(task_custody.CustodyBusy):
            headless.finalize_task_artifacts(data, task, lock_timeout_sec=lock_budget)
    assert not (artifacts.task_artifact_dir_path(data, TASK) / "memory_export.json").exists()
    assert headless.finalize_task_artifacts(data, task, lock_timeout_sec=lock_budget)  # released: the same work completes


def test_artifact_publication_keeps_the_production_lock_budget(tmp_path, monkeypatch):
    from contextlib import nullcontext

    budgets = []

    def unavailable(_root, _task_id, *, timeout_sec):
        budgets.append(timeout_sec)
        return nullcontext(False)

    monkeypatch.setattr(task_custody, "task_custody_lock", unavailable)
    with pytest.raises(task_custody.CustodyBusy):
        headless.finalize_task_artifacts(tmp_path, {"id": TASK})
    assert budgets == [30.0]  # Production publication may wait for a competing writer.


@pytest.mark.parametrize("when", ["before_the_custody_lock", "before_the_row_lock"])
def test_a_cancel_after_the_copy_back_read_declines_every_child_field(tmp_path, monkeypatch, when):
    """P2: cancellation is re-asked under the custody lock and again in the row projector; a
    row cancelled after copy-back's first read adopts nothing from the child, while the child's
    files still reach canonical custody through the settlement."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    record = _capture(tmp_path, drive)
    write_task_result(drive, TASK, "completed", result="child done", artifacts=[record], artifact_status="ready")
    write_task_result(data, TASK, "running", headless_child_drive_root=str(drive))
    cancelled = []

    def cancel_once():
        if not cancelled:
            cancelled.append(1)
            write_task_result(data, TASK, "cancelled", result="Cancelled.")

    if when == "before_the_custody_lock":
        real_lock = task_custody.task_custody_lock

        def lock_after_a_cancel(*args, **kwargs):
            cancel_once()
            return real_lock(*args, **kwargs)
        monkeypatch.setattr(task_custody, "task_custody_lock", lock_after_a_cancel)
    else:
        real_project = headless.project_replica_task_result_fields

        def project_after_a_cancel(*args, **kwargs):
            cancel_once()
            return real_project(*args, **kwargs)
        monkeypatch.setattr(headless, "project_replica_task_result_fields", project_after_a_cancel)

    returned = headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    monkeypatch.undo()

    row = load_task_result(data, TASK)
    assert returned["status"] == row["status"] == "cancelled" and row["result"] == "Cancelled."
    assert not any(key in row for key in ("artifacts", "child_ref_promotion", "child_status", "artifact_bundle"))
    # The files are separate custody: placed by the copy that observed the cancel only at its
    # row commit, or by the settlement; either way the cancelled row lists the capture afterwards.
    assert _settle(data, drive)["status"] == "removed"
    assert _canonical(data, record["name"]).read_text(encoding="utf-8") == "captured report"
    settled = load_task_result(data, TASK)
    assert settled["status"] == "cancelled" and [item["sha256"] for item in settled["artifacts"]] == [record["sha256"]]


@pytest.mark.parametrize("boundary", ["lock_wait", "before_files", "row_commit"])
def test_a_generation_closed_during_the_lock_wait_or_preparation_starts_no_effect(tmp_path, monkeypatch, boundary):
    """F7: the generation is re-asked at the real publication boundaries - after the locks are
    taken, before any file or manifest moves, and at the row commit - so a close observed
    during the lock wait or preparation leaves nothing behind but, at worst, one create-only
    file the next pass lists without duplicating."""
    data, drive, record = _cancelled_with_capture(tmp_path)
    _attached(data, drive, 1, msg_id="m1")
    assert append_verification_receipt(drive, TASK, {"status": "pass", "criterion_id": "child-check"})
    closed = []

    def stop():
        return bool(closed)

    if boundary == "lock_wait":
        real_lock = task_custody.task_custody_lock

        def lock_then_close(*args, **kwargs):
            closed.append(1)
            return real_lock(*args, **kwargs)
        monkeypatch.setattr(task_custody, "task_custody_lock", lock_then_close)
    elif boundary == "before_files":
        from ouroboros import outcome_receipt_store

        def union_then_close(*args, **kwargs):
            closed.append(1)
            return True
        monkeypatch.setattr(outcome_receipt_store, "publish_verification_receipt_union", union_then_close)
    else:
        real_publish = task_custody._publish

        def publish_then_close(*args, **kwargs):
            published = real_publish(*args, **kwargs)
            closed.append(1)
            return published
        monkeypatch.setattr(task_custody, "_publish", publish_then_close)

    assert _settle(data, drive, stop=stop)["reason"] == "generation_closed" and drive.is_dir()
    monkeypatch.undo()
    row = load_task_result(data, TASK)
    assert "artifacts" not in row and "inputs" not in (row.get("unread_mailbox") or {})
    if boundary != "row_commit":
        assert not _canonical(data, record["name"]).exists()
        assert not (artifacts.task_artifact_dir_path(data, TASK) / "attachments").exists()
        assert read_verification_receipts(data, TASK) == [] if boundary == "lock_wait" else True
    closed.clear()
    assert _settle(data, drive, stop=stop)["status"] == "removed"
    rows = [item for item in load_task_result(data, TASK)["artifacts"] if item["sha256"] == record["sha256"]]
    assert len(rows) == 1 and Path(rows[0]["path"]).read_text(encoding="utf-8") == "captured report"
    assert [item.get("criterion_id") for item in read_verification_receipts(data, TASK)] == ["child-check"]


def test_the_liveness_probe_is_never_asked_under_a_custody_lock(tmp_path, monkeypatch):
    """F7: the probe takes the supervisor's queue lock and Phase B takes custody locks under
    that queue lock, so asking the probe while holding a custody lock would invert the order."""
    import contextlib

    data, drive, _record = _cancelled_with_capture(tmp_path)
    held = []
    real = task_custody.task_custody_lock

    @contextlib.contextmanager
    def tracked(*args, **kwargs):
        with real(*args, **kwargs) as locked:
            held.append(1)
            try:
                yield locked
            finally:
                held.pop()

    monkeypatch.setattr(task_custody, "task_custody_lock", tracked)
    under_lock = []

    def probe(_task):
        if held:
            under_lock.append(1)
        return False

    assert _settle(data, drive, live=probe)["status"] == "removed"
    assert not under_lock


@pytest.mark.parametrize("state", ["child_healthy", "child_missing", "canonical_foreign"])
def test_a_canonical_manifest_missing_a_member_is_carried_whole_from_the_child(tmp_path, state):
    """R2: a >25-row input closure whose manifest already resolves in the canonical store but lacks
    one member is no closure: it is carried whole from the child's intact store. With the child's
    member gone too the drive is retained (and a restore converges); canonical bytes that differ
    from the captured identity are never replaced and never claimed complete."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    manifest = _attached(data, drive, 30, msg_id="m1")
    write_task_result(data, TASK, "cancelled", result="Cancelled before start.")
    assert owner_mailbox.cleanup_task_mailbox(drive, TASK, canonical_root=data) is True  # manifest now canonical
    row = load_task_result(data, TASK)["unread_mailbox"]["rows"][0]
    member = artifacts.task_artifact_dir_path(data, TASK) / manifest[7]["relpath"]
    child_member = Path(manifest[7]["abs_path"])
    member.unlink()

    if state == "child_missing":
        child_member.rename(child_member.with_name("hidden"))
        assert _settle(data, drive)["reason"] == "inputs_uncustodied" and drive.is_dir() and not member.exists()
        child_member.with_name("hidden").rename(child_member)
    elif state == "canonical_foreign":
        member.write_text("someone else's bytes", encoding="utf-8")
        assert _settle(data, drive)["reason"] == "inputs_uncustodied" and drive.is_dir()
        assert member.read_text(encoding="utf-8") == "someone else's bytes", "a canonical file was replaced"
        assert "inputs" in load_task_result(data, TASK)["unread_mailbox"]  # the old projection, never re-claimed
        return
    assert _settle(data, drive)["status"] == "removed"
    projection = load_task_result(data, TASK)["unread_mailbox"]["inputs"][task_custody._row_key(row)]
    resolved = artifacts.resolve_attachment_manifest(data, TASK, projection)
    assert len(resolved) == 30
    for item in resolved:
        assert Path(item["abs_path"]).is_relative_to(artifacts.task_artifact_dir_path(data, TASK).resolve())
        artifacts.stream_artifact_file(Path(item["abs_path"]), expected=item)
    assert member.read_text(encoding="utf-8") == "input 7 of m1"


def _close_after_placed_copies(monkeypatch, store: Path, count: int = 1):
    """Close the generation after COUNT copies placed into STORE; ``written_after`` collects any
    copy that still wrote into it afterwards (an attempt refused by the fence never returns)."""
    state: dict = {"closed": False, "placed": 0, "written_after": [], "attempted_after": 0}
    real = artifacts.copy_artifact_file

    def copy(source, destination, **kwargs):
        placed = Path(destination).resolve().is_relative_to(store.resolve()) \
            and Path(source).resolve() != Path(destination).resolve()
        was_closed = state["closed"]
        state["attempted_after"] += int(placed and was_closed)
        measured = real(source, destination, **kwargs)
        if placed:
            if was_closed:
                state["written_after"].append(str(destination))
            state["placed"] += 1
            state["closed"] = state["closed"] or state["placed"] >= count
        return measured

    monkeypatch.setattr(artifacts, "copy_artifact_file", copy)
    return state


def test_a_close_inside_the_input_closure_places_no_further_input(tmp_path, monkeypatch):
    """R3: the settlement fences every copy of its input closure, not only its phase boundaries:
    a generation closed after the first of 30 unread inputs landed places none of the others,
    writes no row and keeps the drive and its mailbox; the next generation converges."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    manifest = _attached(data, drive, 30, msg_id="m1")
    write_task_result(data, TASK, "cancelled", result="Cancelled before start.")
    before = load_task_result(data, TASK)
    state = _close_after_placed_copies(monkeypatch, artifacts.task_artifact_dir_path(data, TASK))

    assert _settle(data, drive, stop=lambda: state["closed"])["reason"] == "generation_closed"
    assert state["placed"] == 1 and state["attempted_after"] >= 1 and state["written_after"] == []
    assert load_task_result(data, TASK) == before and owner_mailbox._mailbox_path(drive, TASK).is_file()
    monkeypatch.undo()
    assert _settle(data, drive)["status"] == "removed"
    store = artifacts.task_artifact_dir_path(data, TASK)
    for row in manifest:
        artifacts.stream_artifact_file(store / row["relpath"], expected=row)


def test_a_close_between_placements_places_nothing_more(tmp_path, monkeypatch):
    """R3: each create-only placement asks the generation first: closed after the first of two
    captures was placed, the second is never placed and no row lists either; the next pass
    recognizes the placed bytes and publishes each capture exactly once."""
    data = tmp_path / "data"
    drive = _drive(data, "headless")
    records = [_capture(tmp_path, drive, text) for text in ("first report", "second report")]
    write_task_result(drive, TASK, "running", artifacts=records)
    write_task_result(data, TASK, "cancelled", result="Cancelled.", child_drive_root=str(drive))
    closed, real_link = [], os.link

    def link_then_close(source, destination, *args, **kwargs):
        real_link(source, destination, *args, **kwargs)
        closed.append(str(destination))
    monkeypatch.setattr(os, "link", link_then_close)

    assert _settle(data, drive, stop=lambda: bool(closed))["reason"] == "generation_closed" and drive.is_dir()
    assert len(closed) == 1, "a second capture was placed after the close"
    placed = [record for record in records if _canonical(data, record["name"]).exists()]
    assert len(placed) == 1 and "artifacts" not in load_task_result(data, TASK)
    monkeypatch.undo()
    assert _settle(data, drive)["status"] == "removed"
    rows = load_task_result(data, TASK)["artifacts"]
    assert sorted(row["sha256"] for row in rows) == sorted(record["sha256"] for record in records)
    for record in records:
        artifacts.stream_artifact_file(_canonical(data, record["name"]), expected=record)


def test_a_close_inside_the_ref_retry_walk_promotes_nothing_more_and_keeps_its_evidence(tmp_path, monkeypatch):
    """R3: the pending-ref retry threads the generation into every file it promotes, not only
    before its walk and at its commit: closed after the first pending artifact was copied, the
    rest are refused, the row keeps its exact pending refs, and the next retry completes without
    duplicating the copy that landed."""
    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    records = []
    for name in ("one", "two", "three"):
        source = drive / f"{name}.txt"
        source.write_text(f"report {name}", encoding="utf-8")
        records.append(artifacts.copy_file_to_task_artifacts(SimpleNamespace(drive_root=drive, task_id=TASK),
                                                             source, immutable=True))
    write_task_result(drive, TASK, "completed", result="done", artifacts=records, artifact_status="ready")
    write_task_result(data, TASK, "running", headless_child_drive_root=str(drive))
    for record in records:
        Path(record["path"]).write_text("changed", encoding="utf-8")
    copied = headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    pending = copied["child_ref_promotion"]["pending_refs"]
    assert len([ref for ref in pending if ref.get("kind") != "history_retention_deferred"]) == 3
    assert any(ref.get("kind") == "history_retention_deferred" for ref in pending)
    for record, name in zip(records, ("one", "two", "three")):
        Path(record["path"]).write_text(f"report {name}", encoding="utf-8")
    before = load_task_result(data, TASK)
    state = _close_after_placed_copies(monkeypatch, artifacts.task_artifact_dir_path(data, TASK))

    assert headless.retry_child_task_refs(data, drive, TASK, stop=lambda: state["closed"]) == before
    assert state["placed"] == 1 and state["attempted_after"] == 2 and state["written_after"] == []
    assert load_task_result(data, TASK) == before, "the pending refs are the retry evidence"
    monkeypatch.undo()
    settled = headless.retry_child_task_refs(data, drive, TASK)
    assert settled["child_ref_promotion"]["status"] == "complete"
    assert sorted(row["sha256"] for row in settled["artifacts"]) == sorted(record["sha256"] for record in records)
    for record in records:
        artifacts.stream_artifact_file(_canonical(data, record["name"]), expected=record)


def test_a_close_after_the_version_backup_deletes_no_retained_version(tmp_path, monkeypatch):
    """R3: the version retention is a fenced unlink too: a generation closed after the backup of
    the current copy landed deletes none of the five retained versions, replaces nothing and keeps
    the pending ref; the next generation publishes the restored bytes and bounds the history."""
    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    source = artifacts.task_artifact_dir_path(drive, TASK, create=True) / "report.txt"
    source.write_text("v0", encoding="utf-8")
    write_task_result(drive, TASK, "completed", result="done", artifacts=[artifacts.artifact_record(source)],
                      artifact_status="ready")
    write_task_result(data, TASK, "running", headless_child_drive_root=str(drive))
    task = {"id": TASK, "drive_root": str(drive)}
    for version in range(6):
        source.write_text(f"v{version}", encoding="utf-8")
        headless.copy_child_task_result(data, task)
    versions = data / "task_results" / "artifact_versions" / TASK / "report.txt"
    history = sorted(versions.iterdir())
    assert [path.read_text(encoding="utf-8") for path in history] == ["v0", "v1", "v2", "v3", "v4"]
    source.unlink()
    assert headless.copy_child_task_result(data, task)["child_ref_promotion"]["pending_refs"]
    source.write_text("v6", encoding="utf-8")  # restored: the retry has a newer copy to publish
    before = load_task_result(data, TASK)
    state = _close_after_placed_copies(monkeypatch, versions)

    assert headless.retry_child_task_refs(data, drive, TASK, stop=lambda: state["closed"]) == before
    assert state["placed"] == 1 and state["written_after"] == []
    assert [path.read_text(encoding="utf-8") for path in history] == ["v0", "v1", "v2", "v3", "v4"]
    assert sorted(path.read_text(encoding="utf-8") for path in versions.iterdir()) == ["v0", "v1", "v2", "v3", "v4", "v5"]
    assert _canonical(data, "report.txt").read_text(encoding="utf-8") == "v5"
    assert load_task_result(data, TASK) == before, "the pending ref is the retry evidence"
    monkeypatch.undo()
    settled = headless.retry_child_task_refs(data, drive, TASK)
    assert settled["child_ref_promotion"]["status"] == "complete"
    assert _canonical(data, "report.txt").read_text(encoding="utf-8") == "v6"
    row = next(item for item in settled["artifacts"] if item["name"] == "report.txt")
    assert row["sha256"] == artifacts.stream_artifact_file(_canonical(data, "report.txt"))["sha256"]
    assert len(list(versions.iterdir())) == 5  # the open generation applies the bounded retention
