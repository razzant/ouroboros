"""#2709: the ownership read a drive settlement carries into its interlock is refreshed after Phase A.

``settle_child_drive`` asks the supervisor's probe (``task_settlement_liveness``) outside the queue lock,
publishes the drive's deliverables and writes the canonical row (Phase A), then asks once more under the
queue lock (Phase B). The locked probe re-checks the ownership read prepared before the lock against the
store's signature; a signature Phase A itself moved used to read as "changed" and the drive stayed with the
reason ``task_live`` although nothing ran. The read is now refreshed after Phase A and before the interlock,
so the drive goes; a row another writer moves after that refresh still refuses; a store busy under the
lock is reported as ``store_busy``, never as a live task. Real supervisor queue maps, real store, real
probe; isolated roots only.
"""
from __future__ import annotations

import contextlib
import os
import threading

import pytest

from ouroboros import headless, store, task_custody, task_results, task_store
from ouroboros.store import StoreBusy
from supervisor import queue, queue_transitions, workers
from supervisor.task_ownership import TaskOwnershipRead
from tests._child_drive_fixtures import TASK, _capture

PROBE = queue_transitions.task_settlement_liveness


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A supervisor process with empty live maps whose durable rows live in ``data``."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(queue, "DRIVE_ROOT", data)
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "QUEUE_MAX_RETRIES", 3)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "direct_chat_turn", lambda _: None)
    monkeypatch.setattr(queue_transitions, "post_task_synthesis_in_flight", lambda *_: False)
    return data


def _publishing_drive(data, tmp_path):
    """A cancelled split task whose child captured a file copy-back never published: Phase A has a
    publication to make and a custody row to write."""
    drive = headless.prepare_task_drive(data, TASK, "empty")
    record = _capture(tmp_path, drive)
    task_results.write_task_result(drive, TASK, "running", artifacts=[record])
    task_results.write_task_result(data, TASK, "cancelled", result="Cancelled.", child_drive_root=str(drive))
    return drive


def _settle(data, drive, live=PROBE):
    return task_custody.settle_child_drive(data, TASK, drive, live=live,
                                           guard=lambda: queue_transitions.task_settlement_interlock())


def test_a_drive_whose_phase_a_wrote_its_own_custody_row_is_freed_in_phase_b(env, tmp_path):
    drive = _publishing_drive(env, tmp_path)
    assert _settle(env, drive) == {"status": "removed", "reason": "", "published": 1}
    assert not drive.exists()
    row = task_results.load_task_result(env, TASK)
    assert row["status"] == "cancelled" and any(item.get("immutable") for item in row["artifacts"])


def test_a_row_another_writer_moves_after_the_refresh_still_refuses(env, tmp_path, monkeypatch):
    """The interlock's recheck keeps its teeth: a write that lands between the refreshed read and the
    queue lock is seen there and the drive stays (its reason names the moved row, not a live task)."""
    drive = _publishing_drive(env, tmp_path)
    real = queue_transitions.task_settlement_interlock

    def interlock_after_a_foreign_write(stop=None):
        task_results.write_task_result(env, TASK, "cancelled", result="Cancelled.", child_drive_root=str(drive),
                                       foreign_note="another publisher")
        return real(stop=stop)

    outcome = task_custody.settle_child_drive(env, TASK, drive, live=PROBE, guard=interlock_after_a_foreign_write)
    assert outcome["status"] == "retained" and outcome["reason"] == "liveness_unknown", outcome
    assert drive.is_dir()
    assert _settle(env, drive)["status"] == "removed", "the next pass, with nothing else moving, settles it"


def test_a_running_occupant_still_keeps_its_drive_and_is_named_live(env, tmp_path):
    drive = _publishing_drive(env, tmp_path)
    queue.RUNNING[TASK] = {"task": {"id": TASK}}
    assert _settle(env, drive) == {"status": "retained", "reason": "task_live", "published": 0}
    assert drive.is_dir()
    queue.RUNNING.clear()
    assert _settle(env, drive)["status"] == "removed"


def test_a_store_busy_under_the_lock_is_reported_busy_never_live(env, tmp_path, monkeypatch):
    """The locked recheck never waits; a busy store is unknown ownership with its cause, so the drive
    waits for the next pass as ``store_busy`` (Free's "busy right now"), not as a task that runs."""
    drive = _publishing_drive(env, tmp_path)
    real = TaskOwnershipRead._stamp

    def busy_under_the_lock(self, task_id):
        if queue._queue_lock._is_owned():
            raise StoreBusy("ownership re-check found the store busy", reason="contention")
        return real(self, task_id)

    monkeypatch.setattr(TaskOwnershipRead, "_stamp", busy_under_the_lock)
    with pytest.raises(StoreBusy):
        PROBE(TASK)
    assert _settle(env, drive) == {"status": "retained", "reason": "store_busy", "published": 0}
    assert drive.is_dir()
    monkeypatch.setattr(TaskOwnershipRead, "_stamp", real)
    assert _settle(env, drive)["status"] == "removed"


def test_the_probe_answers_false_only_for_proven_absence(env):
    task_results.write_task_result(env, TASK, "completed", result="done")
    assert PROBE(TASK) is False
    queue.PENDING.append({"id": TASK})
    assert PROBE(TASK) is True


@pytest.mark.parametrize("members", [1, 16, 100])
def test_moving_a_family_reuses_only_signed_unchanged_compact_rows(env, monkeypatch, members):
    from collections import Counter
    from pathlib import Path

    from ouroboros import drive_use

    monkeypatch.setattr(queue, "owns_live_queue", lambda base: Path(base).resolve() == env.resolve())
    lead, drives = env / "task_drives" / "lead", {}
    lead.mkdir(parents=True)
    task_results.write_task_result(env, "lead", "completed")
    task_results.write_task_result(env, "unrelated", "completed")
    for index in range(members):
        child = f"member-{index}"
        drives[child] = lead.parent / child
        drives[child].mkdir()
        task_results.write_task_result(env, child, "completed", parent_task_id="lead", root_task_id="lead")
    reads = Counter()
    load = task_results.load_task_result

    def count(base, task, **kwargs):
        if kwargs.get("signed"):
            reads[task] += 1
        return load(base, task, **kwargs)

    monkeypatch.setattr(drive_use, "load_task_result", count)
    monkeypatch.setattr(task_results, "load_task_result", count)  # the real supervisor's full-body reader
    probe = drive_use.DriveUse(env, PROBE, before_publish=True)

    @contextlib.contextmanager
    def lead_returns():
        with queue.task_settlement_interlock() as allowed:
            queue.PENDING.append({"id": "lead"})  # a new owner with unchanged durable signatures
            try:
                yield allowed
            finally:
                queue.PENDING.clear()

    first = drives["member-0"]
    refused = task_custody.settle_child_drive(env, "member-0", first, live=PROBE, use=probe, guard=lead_returns)
    assert refused["reason"] == drive_use.RELATED_ACTIVE and first.is_dir()
    for child, path in drives.items():
        assert task_custody.settle_child_drive(env, child, path, live=PROBE, guard=queue.task_settlement_interlock,
                                              use=probe)["status"] == "removed"
    assert reads["lead"] == 1 and "unrelated" not in reads and sum(reads.values()) <= 5 * (members + 1) + 1
    before = reads["member-0"]
    task_results.write_task_result(env, "member-0", "completed", artifact_status="pending")
    assert probe.for_move().observe(lead, ["lead"]).reason == drive_use.RELATED_ACTIVE
    assert reads["lead"] == 1 and reads["member-0"] == before + 1


@pytest.mark.parametrize("members", [1, 40])
def test_a_move_checks_its_relatives_rows_once_at_its_barrier(env, monkeypatch, members):
    """Each relative's ownership is asked of the row the family proof already signed. Asking the store again at every
    step (seven times a relative, most of them under the queue lock) made one move of a large family thousands of
    reads; the barrier compares every one of those rows in the transaction the drive moves under. A relative's row
    written after the proof, and one outside the family that its review names, still hold the drive there."""
    from pathlib import Path

    from ouroboros.review_operation import OPERATIONS_FIELD

    monkeypatch.setattr(queue, "owns_live_queue", lambda base: Path(base).resolve() == env.resolve())
    drive = env / "task_drives" / TASK
    drive.mkdir(parents=True)
    task_results.write_task_result(env, "lead", "completed")
    task_results.write_task_result(env, "outside", "completed")
    task_results.write_task_result(env, TASK, "completed", parent_task_id="lead", root_task_id="lead", child_drive_root=str(drive))
    for index in range(members):
        link = {OPERATIONS_FIELD: {"review": {"control_only": True, "subject_task_id": "outside"}}} if not index else {}
        task_results.write_task_result(env, f"member-{index}", "completed", parent_task_id="lead", root_task_id="lead", **link)
    asked, real = [], task_store.signature

    def signature(root, task, *, txn=None):
        asked.extend([task] if txn is None else ())  # a store read of its own, not the stamp of a body being loaded
        return real(root, task, txn=txn)

    monkeypatch.setattr(task_store, "signature", signature)

    def written_late(task):
        @contextlib.contextmanager
        def guard():
            task_results.write_task_result(env, task, "completed", note=f"{len(asked)}")
            with queue_transitions.task_settlement_interlock() as allowed:
                yield allowed
        return guard

    for task in ("member-0", "outside"):
        held = task_custody.settle_child_drive(env, TASK, drive, live=PROBE, guard=written_late(task))
        assert (held["status"], held["reason"]) == ("retained", "canonical_changed") and drive.is_dir(), task
    asked.clear()
    assert _settle(env, drive)["status"] == "removed" and not drive.exists()
    assert not {f"member-{index}" for index in range(members)} & set(asked), "a relative is compared at the barrier alone"


@pytest.mark.parametrize("returns", [False, True], ids=["neighbor-only", "owner-returns"])
def test_a_slow_drive_close_allows_neighbor_queue_and_store_work(env, tmp_path, monkeypatch, returns):
    """Force physical SQLite close to stop after preparation. Another queue user both
    acquires Q and writes its unrelated store through the same pool while it is stopped."""
    drive = _publishing_drive(env, tmp_path)
    with store.open_store(drive, write=False) as txn:
        victim = txn.conn
    entered, release, neighbor_done = (threading.Event() for _ in range(3))
    real_close = store._StoreConnection.close

    def close(conn):
        if conn is victim:
            entered.set()
            assert release.wait(10), "only the test releases this artificial close"
        real_close(conn)

    monkeypatch.setattr(store._StoreConnection, "close", close)
    results = []

    def neighbor():
        with queue._queue_lock:
            task_results.write_task_result(env, "settle-neighbor", "completed", result="neighbor finished")
            if returns:
                queue.PENDING.append({"id": TASK})
        neighbor_done.set()

    sweeper = threading.Thread(target=lambda: results.append(_settle(env, drive)))
    other = threading.Thread(target=neighbor)
    sweeper.start()
    try:
        assert entered.wait(5), "settlement must physically close the cached child handle"
        other.start()
        assert neighbor_done.wait(5), "the close must not hold Q or the process-wide pool lock"
    finally:
        release.set()
        sweeper.join(10)
        if other.ident is not None:
            other.join(10)
    assert not (sweeper.is_alive() or other.is_alive())
    [outcome] = results
    assert (outcome["status"], outcome["reason"]) == (("retained", "task_live") if returns else ("removed", ""))
    assert drive.is_dir() == returns
    assert task_results.load_task_result(env, "settle-neighbor")["result"] == "neighbor finished"


def test_a_new_database_occupant_after_census_retains_the_drive(env, tmp_path, monkeypatch):
    drive = _publishing_drive(env, tmp_path)
    new_id = "settle-retry"
    drain = store.drained_connections_under

    def drain_after_retry(root):
        assert not queue._queue_lock._is_owned()
        # No mailbox or artifact for this new occupant: only the child's durable SQLite row changes.
        task_results.write_task_result(drive, new_id, "running")
        return drain(root)

    with monkeypatch.context() as patch:
        patch.setattr(store, "drained_connections_under", drain_after_retry)
        outcome = _settle(env, drive)
    assert (outcome["status"], outcome["reason"]) == ("retained", "drive_occupant_changed"), outcome
    assert task_results.load_task_result(drive, new_id)["status"] == "running"
    assert _settle(env, drive)["reason"] == "canonical_not_settled"
    task_results.write_task_result(env, new_id, "cancelled", result="retry closed")
    assert _settle(env, drive)["status"] == "removed"


@pytest.mark.parametrize(("journal", "reason"), [("PERSIST", "drive_occupant_changed"), ("WAL", "store_busy")])
def test_a_late_commit_outside_the_pool_still_retains_the_drive(env, tmp_path, monkeypatch, journal, reason):
    """The pool fence is local. A later commit changes the witness even when it
    only touched SQLite, and in WAL may live entirely outside the main file."""
    monkeypatch.setattr(store, "_journal_mode", lambda *_: journal)
    drive = _publishing_drive(env, tmp_path)
    database = store.store_path(drive)
    new_id = "settle-foreign"

    @contextlib.contextmanager
    def interlock_after_commit():
        # Model an already-running writer from another process without another test process.
        with contextlib.closing(store.connect(database, store.TIER_ENFORCED)) as conn:
            conn.execute("INSERT INTO tasks(task_id, status) VALUES (?, 'running')", (new_id,))
            with queue_transitions.task_settlement_interlock() as allowed:
                yield allowed

    outcome = task_custody.settle_child_drive(env, TASK, drive, live=PROBE, guard=interlock_after_commit)
    assert (outcome["status"], outcome["reason"]) == ("retained", reason), outcome
    assert drive.is_dir() and new_id in task_store.task_ids(drive)


def test_the_file_backed_child_store_is_never_opened_under_the_interlock(env, tmp_path, monkeypatch):
    drive = _publishing_drive(env, tmp_path)
    database = store.store_path(drive)
    real, borrow = store.connection, store._borrow
    attempts, header_opens = [], []

    def connection(path, *args, **kwargs):
        if path == database:
            attempts.append(queue._queue_lock._is_owned())
        return real(path, *args, **kwargs)

    def borrow_header(path, *args, **kwargs):
        if path == database:
            header_opens.append(queue._queue_lock._is_owned())
        return borrow(path, *args, **kwargs)

    monkeypatch.setattr(store, "connection", connection)
    monkeypatch.setattr(store, "_borrow", borrow_header)
    assert _settle(env, drive)["status"] == "removed"
    assert attempts and not any(attempts), "even a cached child lease here could reopen SQLite before rename"
    if os.name != "nt":
        assert header_opens and not any(header_opens), "the POSIX recheck must use its pre-opened witness"


def test_a_new_file_for_a_storeless_drive_is_checked_under_the_interlock(env):
    drive = env / "task_drives" / TASK
    drive.mkdir(parents=True)
    task_results.write_task_result(env, TASK, "cancelled", result="Cancelled.")

    def interlock_after_file_arrival():
        (drive / "task_results").mkdir(exist_ok=True)
        (drive / "task_results" / "legacy-row.json").write_text("{}", encoding="utf-8")
        return queue_transitions.task_settlement_interlock()

    outcome = task_custody.settle_child_drive(env, TASK, drive, live=PROBE, guard=interlock_after_file_arrival)
    assert (outcome["status"], outcome["reason"]) == ("retained", "drive_occupant_unknown"), outcome
    assert (drive / "task_results" / "legacy-row.json").is_file()


def test_a_replacement_drive_with_the_same_occupant_names_is_not_moved(env, tmp_path):
    drive = env / "task_drives" / TASK
    drive.mkdir(parents=True)
    prior = tmp_path / "prior-drive"
    task_results.write_task_result(env, TASK, "cancelled", result="Cancelled.")

    def replace_before_interlock():
        drive.rename(prior)
        drive.mkdir()  # same name, no facts in either database; the folder itself changed
        return queue_transitions.task_settlement_interlock()

    outcome = task_custody.settle_child_drive(env, TASK, drive, live=PROBE, guard=replace_before_interlock)
    assert (outcome["status"], outcome["reason"]) == ("retained", "drive_occupant_changed"), outcome
    assert drive.is_dir() and prior.is_dir()


@pytest.mark.parametrize("alias", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.name == "nt", reason="symlink creation is not available to ordinary Windows accounts"))])
def test_a_late_connection_cannot_reopen_the_drive_during_rename(env, tmp_path, monkeypatch, alias):
    drive = _publishing_drive(env, tmp_path)
    opening = drive
    if alias:
        opening = tmp_path / "also-the-drive"
        opening.symlink_to(drive, target_is_directory=True)
    path = store.store_path(opening)
    base = drive.parent.resolve()
    real_replace = os.replace
    attempts = []

    def replace(source, destination):
        if source == base:
            assert queue._queue_lock._is_owned()
            with pytest.raises(StoreBusy, match="directory is being moved"):
                with store.connection(path, store.TIER_ENFORCED):
                    pytest.fail("admitted a file-backed lease during the move")
            attempts.append(path)
            raise PermissionError("the filesystem refused the directory move")
        real_replace(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        assert _settle(env, drive)["reason"] == "custody_error: PermissionError"
    assert attempts == [path] and drive.is_dir()
    # A failed move releases its fence and leaves the original store readable.
    assert task_results.load_task_result(drive, TASK)["status"] == "running"
    assert _settle(env, drive)["status"] == "removed"
