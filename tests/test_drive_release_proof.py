"""Storage-drive proof: related work and the processes the existing carriers can name."""

from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ouroboros import drive_use, headless, launch_custody, owned_shutdown, process_census, process_custody, task_custody
from ouroboros.task_results import write_task_result
from ouroboros.utils import append_jsonl
from tests._child_drive_fixtures import TASK, _drive, _pending_foreground, _settle, not_live
from tests._store_shared import seed_old_task


def _family(root, *, sibling_status="completed"):
    drive, sibling, other = (_drive(root, "task_drives", key) for key in (TASK, "sibling", "other"))
    write_task_result(root, "lead", "completed")
    for task, path in ((TASK, drive), ("sibling", sibling)):
        write_task_result(root, task, sibling_status if task == "sibling" else "completed",
                          parent_task_id="lead", root_task_id="lead", child_drive_root=str(path))
    write_task_result(root, "other", "completed", child_drive_root=str(other))
    return drive, sibling, other


@pytest.mark.parametrize("source", ["indexed", "execution_only", "windows", "pending"])
def test_drive_release_reads_real_ordinary_custody_and_keeps_only_its_family(tmp_path, monkeypatch, source):
    root = tmp_path / "data"
    drive, sibling, other = _family(root)
    pid = 7_455_321
    identity = "live"
    checked = []
    monkeypatch.setattr(process_custody, "IS_WINDOWS", source == "windows")

    def read_identities(pids):
        checked.extend(pids)
        return {item: process_census._Identity({"live": process_census.IDENTITY_ALIVE,
                                                "unknown": process_census.IDENTITY_UNREADABLE,
                                                "gone": process_census.IDENTITY_ABSENT}[identity]) for item in checked}

    monkeypatch.setattr(process_census, "read_identities", read_identities)
    monkeypatch.setattr(launch_custody, "_exit_proven", lambda item: item == pid and identity == "gone")
    monkeypatch.setattr(process_custody, "process_fingerprint_matches",
                        lambda row, *, require_measured: row["pid"] == pid and require_measured and identity == "live")
    monkeypatch.setattr(process_custody, "measured_identity_mismatch", lambda _row: {})
    ledger = {"pid": pid, "owner_task": "sibling", "purpose": "service:keeper" if source == "windows" else "query_data",
              "scope": "session" if source == "windows" else "task",
              "fingerprint": {"start_time": "saved-birth", "cmd_sha256": "saved-command"}}
    if source == "execution_only":  # record_process writes the actual ledger even if the installation cannot index it
        monkeypatch.setattr(owned_shutdown, "record_ledgered_process", lambda *_: False)
        monkeypatch.setattr(process_custody, "process_group_id", lambda _pid: 0)
        monkeypatch.setattr(process_custody, "process_fingerprint", lambda *_: ledger["fingerprint"])
        process_custody.record_process(sibling, pid=pid, cmd=["fixture"], purpose="query_data", scope="task",
                                       owner_task_id="sibling")
        assert owned_shutdown.owned_records(root) == []
    else:
        assert owned_shutdown.record_ledgered_process(sibling, ledger, contended=source == "pending")
        assert owned_shutdown.owned_records(root)[0]["ledger_entry"] == ledger
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_LIVE
    assert task_custody.settle_child_drive(root, "other", other, live=not_live)["status"] == "removed"
    identity = "unknown"
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING
    assert drive.is_dir()
    identity = "gone"
    if source == "pending":
        [entry] = owned_shutdown._stamp(root, "unconfirmed_since", lambda row: row.get("owner_task") == "sibling")
        assert entry["unconfirmed_since"]
        assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING, "a pending stop still owes settlement"
        assert owned_shutdown.forget_ledgered_rows(sibling, [ledger])
    assert _settle(root, drive)["status"] == "removed"
    assert set(checked) == (set() if source == "windows" else {pid})


def test_late_ledger_without_index_is_rechecked_under_the_move_guard(tmp_path, monkeypatch):
    from ouroboros.utils import append_jsonl

    root = tmp_path / "data"
    drive, sibling, _ = _family(root)
    pid = 7_455_321
    ledger = {"pid": pid, "owner_task": "sibling", "purpose": "query_data", "scope": "task"}
    reads = []

    def sample(pids):
        reads.append(set(pids))
        return {pid: process_census._Identity(process_census.IDENTITY_UNREADABLE)}

    monkeypatch.setattr(process_census, "read_identities", sample)
    monkeypatch.setattr(process_custody, "IS_WINDOWS", False)
    monkeypatch.setattr(launch_custody, "_exit_proven", lambda _pid: False)
    monkeypatch.setattr(process_custody, "process_fingerprint_matches", lambda *_a, **_kw: False)
    monkeypatch.setattr(process_custody, "measured_identity_mismatch", lambda _row: {})

    @contextmanager
    def guard():
        assert append_jsonl(process_custody.ledger_path(sibling), ledger)
        yield True

    assert _settle(root, drive, guard=guard)["reason"] == drive_use.PROCESS_PENDING
    assert reads == [] and drive.is_dir(), "only changed file stamps are read under the guard"
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING
    assert reads == [{pid}]


@pytest.mark.parametrize("arrival", ["before_checkpoint", "after_checkpoint"])
def test_late_execution_scope_outcome_keeps_the_drive_before_its_store_closes(tmp_path, monkeypatch, arrival):
    """A newly durable denied scope cannot become the mover's first accepted stamp, even with the same occupants."""
    from ouroboros import store
    from ouroboros.process_scope import UNVERIFIED_DENIED
    from supervisor import queue

    root = tmp_path / "data"
    drive = _drive(root, "task_drives")
    write_task_result(root, TASK, "cancelled")
    write_task_result(drive, TASK, "cancelled")
    pid, birth = 7_455_321, "Fri Nov 22 15:00:00 2019"
    identity = process_census._Identity(process_census.IDENTITY_ALIVE, birth)
    monkeypatch.setattr(process_census, "read_identities", lambda pids: {p: identity for p in pids})
    arrived = False

    def publish():
        nonlocal arrived
        assert not queue._queue_lock._is_owned()
        write_task_result(drive, TASK, "cancelled", process_scope={"marker_role": "task", "settled": True,
            "unverified": [{"pid": pid, "birth": birth, "reason": UNVERIFIED_DENIED}]})
        arrived = True
    real_prepare, real_stamp = task_custody.prepare_store_move, store.drained_store_stamp

    def prepare(*args, **kwargs):
        publish()
        return real_prepare(*args, **kwargs)

    def stamp(database, pinned=None):
        if not arrived and database == store.store_path(drive.resolve()):
            publish()  # after the initial checkpoint, before the stamped census
            store.close_connections_under(drive)  # even if the writer's WAL is already clean
        return real_stamp(database, pinned)

    with monkeypatch.context() as patch:
        if arrival == "before_checkpoint":
            patch.setattr(task_custody, "prepare_store_move", prepare)
        else:
            patch.setattr(store, "drained_store_stamp", stamp)
        assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING
    assert arrived and drive.is_dir()
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_LIVE
    identity = process_census._Identity(process_census.IDENTITY_ABSENT)
    assert _settle(root, drive)["status"] == "removed"


def test_launch_reads_that_never_stand_leave_the_next_drive_usable(tmp_path, monkeypatch):
    root = tmp_path / "data"
    drive, sibling, _ = _family(root)
    target = process_custody.ledger_path(sibling.resolve())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"")  # forces the next drive to inspect its own ledger even on a cached family
    use = drive_use.DriveUse(root, not_live, before_publish=True)
    real_read, real_stamp = use._read_launches.__func__, drive_use._scope_stamp
    reads = []

    def read(self, owners=None):
        reads.append(self.moving)
        return real_read(self, owners)

    monkeypatch.setattr(drive_use.DriveUse, "_read_launches", read)
    assert not task_custody.drive_use_observation(use, drive, TASK).reason
    shared = process_custody.ledger_path(root.resolve())
    calls = 0

    def stamp(path):
        nonlocal calls
        if path == shared:
            calls += 1
            return (1, 2, 0, calls, 0, 0)
        return real_stamp(path)

    with monkeypatch.context() as churn:
        churn.setattr(drive_use, "_scope_stamp", stamp)
        outcome = _settle(root, drive, use=use)
    assert (outcome["reason"], outcome["detail"]) == (drive_use.PROCESS_PENDING, drive_use.SHARED_MOVED)
    taken = [False, *[True] * drive_use.LAUNCH_READS]  # the pass's own read, then the move's bounded reads
    assert reads == taken and drive.is_dir()
    assert not task_custody.drive_use_observation(use, sibling, "sibling").reason
    assert task_custody.settle_child_drive(root, "sibling", sibling, live=not_live, use=use)["status"] == "removed"
    assert reads == taken, "a refused probe did not destroy the pass's last usable sample"


def test_executor_source_fault_outranks_a_live_record_and_settled_docker_does_not_hold(tmp_path, monkeypatch):
    from ouroboros import platform_layer, workspace_executor

    root = tmp_path / "data"
    drive, _sibling, _ = _family(root)
    unreadable = _pending_foreground(root, monkeypatch, 7_455_321)
    assert unreadable is not None
    unreadable.write_text("{", encoding="utf-8")
    record = workspace_executor._register_process(root, {"record_type": "service", "executor_type": "docker_exec",
        "task_id": "sibling", "container_name": "fixture-container", "backend_pid": "188", "host_pid": 0})
    assert record is not None
    backend = "running"
    monkeypatch.setattr(workspace_executor, "_docker_pid_state", lambda *_: backend)
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda _pid: True)

    assert _settle(root, drive)["reason"] == drive_use.PROCESS_UNKNOWN
    workspace_executor._forget_process(unreadable)
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_LIVE
    backend = "exited"
    assert _settle(root, drive)["status"] == "removed", "the Docker exit proof is sufficient despite the saved row"


@pytest.mark.parametrize("first", [TASK, "sibling"])
def test_family_liveness_is_order_independent_for_an_occupied_drive_without_the_queue(tmp_path, monkeypatch, first):
    from supervisor import queue

    root = tmp_path / "data"
    drive, sibling, _ = _family(root)
    write_task_result(drive, "sibling", "completed")  # a physical occupant is a live family member too
    monkeypatch.setattr(queue, "owns_live_queue", lambda _root: False)
    seen = Counter()

    def live(task):
        seen[task] += 1
        return task == "sibling"

    probe = drive_use.DriveUse(root, live)
    paths = {TASK: drive, "sibling": sibling}
    for task in (first, next(task for task in paths if task != first)):
        proof = task_custody.drive_use_observation(probe, paths[task], task)
        assert proof.reason in {"task_live", drive_use.RELATED_ACTIVE}
    assert seen["sibling"] == 1 and all(count == 1 for count in seen.values())


@pytest.mark.parametrize("verified", [True, False])
def test_retried_physical_child_can_stop_holding_a_neighbour_but_its_own_row_still_matters(tmp_path, verified):
    root = tmp_path / "data"
    drive, original, _ = _family(root, sibling_status="running")
    lineage = {"parent_task_id": "lead", "root_task_id": "lead", "delegation_role": "subagent"}
    write_task_result(root, "retry", "running", supersedes_task_id="sibling", original_task_id="sibling",
                      timeout_retry_from="sibling" if verified else "other", **lineage)
    write_task_result(root, "sibling", "interrupted", superseded_by="retry", retry_task_id="retry", **lineage)
    assert _settle(root, drive)["reason"] == drive_use.RELATED_ACTIVE
    write_task_result(root, "retry", "completed", **lineage)
    assert task_custody.settle_child_drive(root, "sibling", original, live=not_live)["reason"] == "canonical_not_settled"
    outcome = _settle(root, drive, live=lambda task: task == "sibling")
    assert outcome["reason"] == drive_use.RELATED_ACTIVE
    assert _settle(root, drive)["status"] == ("removed" if verified else "retained")


@pytest.mark.parametrize("owner", [TASK, "sibling"])
def test_a_plan_reply_still_due_holds_the_drive_and_a_ledger_debt_alone_does_not(tmp_path, owner):
    """A seat whose reply may still arrive keeps its ended task's drive and a relative's. Once settled it can owe only
    the intention ledger a write that may never land: selected for the free repair, it keeps neither."""
    from ouroboros import task_store
    from tests.test_plan_record import _participant, _record

    root = tmp_path / "data"
    drive, _sibling, _other = _family(root)

    def seat(**facts):
        plan = _record([{**_participant("s1"), **facts}])
        task_store.patch_document(root, owner, lambda row: {**row, "plan_record": plan})

    seat()
    assert _settle(root, drive)["reason"] == ("post_work_open" if owner == TASK else drive_use.RELATED_ACTIVE)
    seat(status="answered", ledger_owed=True)
    assert list(task_store.plan_collection_candidates(root)) == [owner]
    assert _settle(root, drive)["status"] == "removed"


def test_addressed_corrupt_unlinked_member_is_a_named_wait_not_a_move_race(tmp_path, monkeypatch):
    from ouroboros import drive_pruning, store

    root = tmp_path / "data"
    drive = _drive(root, "task_drives")
    write_task_result(root, "lead", "completed")
    write_task_result(root, TASK, "completed", parent_task_id="lead", root_task_id="lead")
    with store.open_store(root, write=True) as txn:
        seed_old_task(txn, "copied", root_task_id="lead", status="")
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='copied'",
                         ('{"task_id":"foreign","status":"running"}',))
    rest = {}
    first = headless.prune_task_drives(root, retention_days=0, live=not_live, rest=rest)
    assert first["skipped"] == [{"task_id": TASK, "reason": drive_use.RELATED_UNKNOWN}]
    assert rest["waiting"] == [TASK] and "basis" in rest

    def no_listing(_path):
        pytest.fail("re-evaluate the named wait, not all layout paths")

    monkeypatch.setattr(drive_pruning, "_drive_names", no_listing)
    second = headless.prune_task_drives(root, retention_days=0, live=not_live, rest=rest)
    assert second["skipped"] == first["skipped"] and second["cursor"] == "" and drive.is_dir()


def test_legacy_metadata_root_in_two_tree_proofs_with_unattributed_damage(tmp_path, monkeypatch):
    from ouroboros import store, store_hot_facts

    root = tmp_path / "data"
    drive, sibling, other = _family(root)
    with store.open_store(root, write=True) as txn:
        seed_old_task(txn, "legacy", status="interrupted", metadata={"root_task_id": "lead"})
        seed_old_task(txn, "stray")
        txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id='stray'")
        assert txn.row("legacy", "root_task_id", "parent_task_id") == (None, None)
    actual, batches = drive_use.underived_tree_rows, []

    def legacy_rows(*args):
        batches.append(args[1])
        return actual(*args)

    monkeypatch.setattr(drive_use, "underived_tree_rows", legacy_rows)
    probe = drive_use.DriveUse(root, not_live)
    for path, owner in ((drive, TASK), (other, "other"), (sibling, "sibling")):
        verdict = probe.observe(path, (owner,))
        assert verdict.reason == ("" if owner == "other" else drive_use.RELATED_ACTIVE)
    assert batches == [None], "one legacy selection for the whole listing, including both trees"
    outcome = task_custody.settle_child_drive(root, "other", other, live=not_live, use=probe)
    assert outcome["status"] == "removed" and not other.exists(), outcome

    with pytest.raises(ValueError, match=r"^task body body_unreadable: task:stray$"):
        store_hot_facts.run_hot_facts(root)
    with store.open_store(root, write=False) as txn:
        assert txn.row("legacy", "root_task_id", "parent_task_id") == ("lead", None)
        assert txn.row("stray", "root_task_id", "parent_task_id") == (None, None)
        assert txn.conn.execute("SELECT body FROM task_bodies WHERE task_id='stray'").fetchone()[0] == "{"
    held = _settle(root, drive)
    assert held["reason"] == drive_use.RELATED_ACTIVE and drive.is_dir(), held
    write_task_result(root, "legacy", "completed")
    assert _settle(root, drive)["status"] == "removed", "the still-damaged unrelated row is not a permanent hold"


def test_late_metadata_only_legacy_row_is_detected_without_decoding_under_q(tmp_path, monkeypatch):
    from ouroboros import store, task_store
    from supervisor import queue

    root = tmp_path / "data"
    drive, _, _ = _family(root)
    actual = task_store._with_bodies

    def materialize(*args):
        assert not queue._queue_lock._is_owned(), "the last recheck reads the index, not legacy bodies"
        return actual(*args)

    monkeypatch.setattr(task_store, "_with_bodies", materialize)

    @contextmanager
    def guard():
        with store.open_store(root, write=True) as txn:
            seed_old_task(txn, "late", status="interrupted", metadata={"root_task_id": "lead"})
            assert txn.row("late", "root_task_id", "parent_task_id") == (None, None)
        with queue.task_settlement_interlock() as allowed:
            yield allowed

    assert _settle(root, drive, guard=guard)["reason"] == "canonical_changed" and drive.is_dir()
    assert _settle(root, drive)["reason"] == drive_use.RELATED_ACTIVE
    write_task_result(root, "late", "completed")
    assert _settle(root, drive)["status"] == "removed"


def _denied_sibling():
    from ouroboros.process_scope import UNVERIFIED_DENIED

    pid, birth = 7_455_321, "Fri Nov 22 15:00:00 2019"
    return pid, birth, {"marker_role": "task", "settled": True,
                       "unverified": [{"pid": pid, "birth": birth, "reason": UNVERIFIED_DENIED}]}


@contextmanager
def _last_check(before=lambda: None):
    """The supervisor's interlock around a move's last check; ``before()`` runs between the proof and it."""
    from supervisor import queue

    before()
    with queue.task_settlement_interlock() as allowed:
        yield allowed


def _with_stores(root, *more):
    """``_family`` with further members, each drive holding a store of its own."""
    drive, sibling, _other = _family(root)
    drives = {"sibling": sibling, **{task: _drive(root, "task_drives", task) for task in more}}
    for task, path in drives.items():
        write_task_result(root, task, "completed", parent_task_id="lead", root_task_id="lead", child_drive_root=str(path))
        write_task_result(path, task, "completed")
    return {TASK: drive, **drives}


def test_the_moves_of_a_pass_read_an_execution_address_again_only_once_a_stamp_there_moved(tmp_path, monkeypatch):
    """Every drive of a family is proven against all its members, hundreds of them in a large work. What an execution
    address holds is read once for however many of the family's drives a pass moves. A scope marker that comes to one
    between two moves keeps the next drive, at that move's last check or read anew before it."""
    from ouroboros import process_scope

    root = tmp_path / "data"
    drives, real, read = _with_stores(root, "third", "fourth", "last"), drive_use.DriveUse._execution_processes, Counter()
    use, last = drive_use.DriveUse(root, not_live, before_publish=True), drives["last"]

    def execution(self, address, *args, **kwargs):
        read.update([address.name] if self.moving else [])
        return real(self, address, *args, **kwargs)

    monkeypatch.setattr(drive_use.DriveUse, "_execution_processes", execution)

    def settle(task, before=lambda: None):
        read.clear()
        return task_custody.settle_child_drive(root, task, drives[task], live=not_live, use=use, guard=lambda: _last_check(before))

    assert settle(TASK)["status"] == "removed" and read == {TASK: 2, "sibling": 1, "third": 1, "fourth": 1, "last": 1}
    assert settle("sibling")["status"] == "removed" and read == {"sibling": 1}, "its own, for what its move writes there"
    assert settle("third")["status"] == "removed" and read == {"third": 1}, "one that left is not thought to stand"
    held = settle("fourth", lambda: process_scope.task_scope_marker(last, "last"))
    assert held["reason"] == drive_use.PROCESS_PENDING and read == {"fourth": 1} and drives["fourth"].is_dir()
    assert settle("fourth")["reason"] == drive_use.PROCESS_PENDING and read["last"] == 1
    marker = process_scope.task_scope_record(last, "last")["marker"]
    assert process_scope._retire_record(process_scope.task_scope_path(last, "last"), marker)
    assert settle("fourth")["status"] == "removed"


def test_a_relative_that_another_prune_moved_does_not_stop_the_rest_of_the_pass(tmp_path, monkeypatch):
    """Storage -> Free takes a folder of the family between two moves of a pass. Its ended launch is still in the
    installation's set, which names the ledger that left with it: what the pass remembers of that address is read anew,
    not held against each drive that follows."""
    root = tmp_path / "data"
    drives = _with_stores(root, "third")
    monkeypatch.setattr(process_custody, "IS_WINDOWS", False)
    monkeypatch.setattr(process_census, "read_identities", lambda _pids: {})
    monkeypatch.setattr(launch_custody, "_exit_proven", lambda _pid: True)
    ended = {"pid": 7_455_321, "owner_task": "sibling", "purpose": "query_data", "scope": "task", "fingerprint": {"start_time": "born"}}
    assert append_jsonl(process_custody.ledger_path(drives["sibling"]), ended)
    assert owned_shutdown.record_ledgered_process(drives["sibling"], ended)
    use = drive_use.DriveUse(root, not_live, before_publish=True)

    assert _settle(root, drives[TASK], use=use)["status"] == "removed"
    assert task_custody.settle_child_drive(root, "sibling", drives["sibling"], live=not_live)["status"] == "removed"
    assert owned_shutdown.owned_records(root), "the record outlives the drive"
    assert task_custody.settle_child_drive(root, "third", drives["third"], live=not_live, use=use)["status"] == "removed"


@pytest.mark.parametrize("returned", ["before the move's proof", "at the guard"])
def test_what_comes_to_stand_at_a_gone_relatives_address_keeps_the_drive(tmp_path, returned):
    """A relative whose drive left is asked one thing: whether something stands at its recorded address. A folder that
    stands there again with a launch still open is read by the move's own proof when it came after the pass's selection,
    and moves that proof when it came later. With nothing there the drive goes."""
    from ouroboros import process_scope

    root = tmp_path / "data"
    drive, sibling, _other = _family(root)
    away = sibling.rename(tmp_path / "away")
    process_scope.task_scope_marker(away, "sibling")
    use = drive_use.DriveUse(root, not_live, before_publish=True)
    assert not use.observe(drive, [TASK]).reason

    @contextmanager
    def guard():
        if away.exists():
            away.rename(sibling)
        yield True

    if returned != "at the guard":
        away.rename(sibling)
    held = task_custody.settle_child_drive(root, TASK, drive, live=not_live, use=use, guard=guard)
    assert (held["status"], held["reason"]) == ("retained", drive_use.PROCESS_PENDING) and drive.is_dir()
    sibling.rename(tmp_path / "gone")
    assert _settle(root, drive)["status"] == "removed"


def test_a_relatives_address_is_followed_before_it_counts_as_gone(tmp_path):
    """An address whose way in broke still names the folder it stood for, and a launch recorded there holds the family's
    drives. One outside the installation's own layouts names no relative's drive, whatever stands or comes to stand there."""
    from ouroboros import process_scope

    root, outside = tmp_path / "data", tmp_path / "former"
    drive, sibling, _other = _family(root)
    process_scope.task_scope_marker(sibling, "sibling")
    broken = root / "task_drives" / "gone" / ".." / "sibling"

    def settled(address, guard=None):
        write_task_result(root, "sibling", "completed", child_drive_root=str(address))
        outcome = task_custody.settle_child_drive(root, TASK, drive, live=not_live, guard=guard)
        return outcome["status"], outcome["reason"]

    @contextmanager
    def comes_to_stand():
        outside.mkdir()
        yield True

    assert settled(broken) == ("retained", drive_use.PROCESS_PENDING)
    outside.write_text("a file where a data root was", encoding="utf-8")
    use = drive_use.DriveUse(root, not_live, before_publish=True)
    write_task_result(root, "sibling", "completed", child_drive_root=str(outside / "task_drives" / "sibling"))
    assert not use.observe(drive, [TASK]).reason
    outside.unlink()
    assert settled(outside, comes_to_stand) == ("removed", "")


def test_a_sibling_marker_then_its_local_denied_birth_hold_only_known_execution_addresses(tmp_path, monkeypatch):
    from ouroboros import process_scope

    root = tmp_path / "data"
    drive, sibling, other = _family(root)
    unnamed = _drive(root, "task_drives", "no-address")
    write_task_result(root, "no-address", "completed", root_task_id="lead", parent_task_id="lead")
    process_scope.task_scope_marker(unnamed, "no-address")
    write_task_result(sibling, "sibling", "completed")  # a same-status receipt update starts no cleanup thread
    marker = process_scope.task_scope_marker(sibling, "sibling")
    pid, birth, scope = _denied_sibling()
    identity = process_census._Identity(process_census.IDENTITY_ALIVE, birth)
    monkeypatch.setattr(process_census, "read_identities", lambda keys: {key: identity for key in keys if key == pid})

    assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING and drive.is_dir()
    assert task_custody.settle_child_drive(root, "other", other, live=not_live)["status"] == "removed"
    write_task_result(sibling, "sibling", "completed", process_scope=scope)
    assert process_scope._retire_record(process_scope.task_scope_path(sibling, "sibling"), marker)
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_LIVE
    identity = process_census._Identity(process_census.IDENTITY_UNREADABLE)
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING
    identity = process_census._Identity(process_census.IDENTITY_ABSENT)
    assert _settle(root, drive)["status"] == "removed" and unnamed.exists()


def test_a_bound_split_launch_is_settled_at_its_canonical_scope_address(tmp_path, monkeypatch):
    from ouroboros import platform_layer, process_scope, tool_custody
    from ouroboros.owner_pause import _TOOL_OPERATION
    from ouroboros.task_results import load_task_result

    root = tmp_path / "data"
    drive, sibling, other = _family(root, sibling_status="running")
    write_task_result(sibling, "sibling", "running")
    source = SimpleNamespace(task_id="sibling", drive_root=sibling,
                             task_metadata={"budget_drive_root": str(root), "root_task_id": "lead"},
                             task_lifecycle_bound=True)
    monkeypatch.setattr(tool_custody, "owner_proof", lambda: {})
    outcome = tool_custody.invocation_outcome(source, "run_command", "op-sibling")
    token = _TOOL_OPERATION.set((source, "run_command", outcome))
    try:
        binding = tool_custody.invocation_binding()
        assert binding == {"drive_root": str(root), "root_task_id": "lead", "task_id": "sibling",
                           "launch_operation_id": "op-sibling"}
        target = process_scope.task_launch_target(binding)
        assert target == (root, "sibling")
        env = process_scope.scoped_child_env({"FIXTURE": "1"}, target)
    finally:
        _TOOL_OPERATION.reset(token)

    marker_path = process_scope.task_scope_path(root, "sibling")
    assert marker_path.is_file() and not process_scope.task_scope_path(sibling, "sibling").exists()
    marker = process_scope.task_scope_record(root, "sibling")["marker"]
    assert env == {"FIXTURE": "1", marker: process_scope.SCOPE_VALUE}
    census_calls = []

    def empty_census(markers, **_options):
        census_calls.append(tuple(markers))
        return {}

    def unexpected_process_effect(*_args, **_kwargs):
        pytest.fail("the fixture owns no process to look up or signal")

    monkeypatch.setattr(process_scope, "census", empty_census)
    monkeypatch.setattr(process_scope, "_signal_pass", unexpected_process_effect)
    monkeypatch.setattr(process_census, "read_identities", unexpected_process_effect)
    assert process_scope.settle_task_scopes(root, set()) == []  # no terminal row yet

    # Keep the terminal writers real; defer just the thread handoff, as after a lost wake.
    notifications = []
    monkeypatch.setattr(process_scope, "note_task_terminal_transition",
                        lambda data, task: notifications.append((data, task)))
    write_task_result(sibling, "sibling", "completed")
    write_task_result(root, "sibling", "completed")
    assert notifications == [(sibling, "sibling"), (root, "sibling")]
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING and drive.is_dir()
    assert not census_calls

    [swept] = process_scope.settle_task_scopes(root, set())
    stored = load_task_result(root, "sibling")["process_scope"]
    assert swept == {"task_id": "sibling", **stored}
    assert stored["reason"] == "sweep" and stored["marker_role"] == "task"
    if platform_layer.IS_WINDOWS:
        assert stored["coverage"] == process_scope.COVERAGE_UNSUPPORTED and not census_calls
    else:
        assert stored["settled"] is True and census_calls == [(marker,)]
    assert not marker_path.exists() and "process_scope" not in load_task_result(sibling, "sibling")
    assert _settle(root, drive)["status"] == "removed" and not drive.exists()
    assert sibling.is_dir() and other.is_dir()


def test_a_canonical_terminal_cannot_discharge_an_execution_only_scope(tmp_path, monkeypatch):
    from ouroboros import process_scope

    root = tmp_path / "data"
    drive, sibling, _ = _family(root)  # the canonical sibling is completed, with this exact execution root
    write_task_result(sibling, "sibling", "running")  # the writer died without a local terminal transition
    marker = process_scope.task_scope_marker(sibling, "sibling")
    monkeypatch.setattr(process_scope, "end_scope", lambda **_: pytest.fail("no authority to stop this scope"))

    assert process_scope.settle_task_scopes(root, set()) == []  # boot/periodic scope pass uses the canonical root
    assert process_scope.settle_task_scope(sibling, "sibling") is None  # even addressed, no local terminal proof
    assert process_scope.task_scope_record(sibling, "sibling")["marker"] == marker
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING and drive.is_dir()


def test_late_legacy_sibling_result_blocks_a_move_only_for_the_observed_task(tmp_path):
    from ouroboros import store

    root = tmp_path / "data"
    drive, sibling, _ = _family(root)
    results = sibling / "task_results"
    results.mkdir(exist_ok=True)

    @contextmanager
    def guard(task):
        assert not store.store_path(sibling).exists()
        (results / f"{task}.json").write_text("{}", encoding="utf-8")
        yield True

    assert _settle(root, drive, guard=lambda: guard("sibling"))["reason"] == drive_use.PROCESS_PENDING
    assert drive.is_dir()
    (results / "sibling.json").unlink()
    assert _settle(root, drive, guard=lambda: guard("unrelated"))["status"] == "removed"
    assert not drive.exists() and (results / "unrelated.json").is_file()


@pytest.mark.parametrize("boundary", ["during-read", "before-lock", "marker-before-lock", "during-move-stamp"])
@pytest.mark.parametrize("journal", ["WAL", "PERSIST"])
def test_late_sibling_scope_evidence_invalidates_off_lock_observation(tmp_path, monkeypatch, boundary, journal):
    from ouroboros import process_scope, store
    from supervisor import queue

    root = tmp_path / "data"
    monkeypatch.setattr(store, "_journal_mode", lambda *_: journal)
    drive, sibling, _ = _family(root)
    write_task_result(sibling, "sibling", "completed")
    pid, birth, scope = _denied_sibling()
    identity = process_census._Identity(process_census.IDENTITY_ALIVE, birth)
    reads = []

    def identities(pids):
        assert not queue._queue_lock._is_owned()
        reads.extend(pids)
        return {pid: identity}

    monkeypatch.setattr(process_census, "read_identities", identities)
    real, real_stamp = drive_use.process_scope_outcomes, store.drained_store_stamp

    def read(base, owners):
        assert not queue._queue_lock._is_owned(), "neither a sibling nor this drive reopens SQLite under Q"
        old = real(base, owners)
        if base == sibling.resolve() and boundary == "during-read":
            write_task_result(sibling, "sibling", "completed", process_scope=scope)
        return old

    @contextmanager
    def guard():
        if boundary == "before-lock":
            write_task_result(sibling, "sibling", "completed", process_scope=scope)
        elif boundary == "marker-before-lock":
            process_scope.task_scope_marker(sibling, "sibling")
        with queue.task_settlement_interlock() as allowed:
            yield allowed

    def move_stamp(database, pinned=None):
        value = real_stamp(database, pinned)
        if (boundary == "during-move-stamp" and queue._queue_lock._is_owned()
                and database == store.store_path(drive.resolve())):
            # Model a neighbouring writer from outside the canonical barrier.
            write_task_result(sibling, "sibling", "completed", process_scope=scope)
        return value

    with monkeypatch.context() as patch:
        patch.setattr(drive_use, "process_scope_outcomes", read)
        patch.setattr(store, "drained_store_stamp", move_stamp)
        assert _settle(root, drive, guard=guard)["reason"] == drive_use.PROCESS_PENDING
    assert drive.is_dir() and not reads
    if boundary == "marker-before-lock":
        assert _settle(root, drive)["reason"] == drive_use.PROCESS_PENDING
        write_task_result(sibling, "sibling", "completed", process_scope=scope)
        record = process_scope.task_scope_record(sibling, "sibling")
        assert process_scope._retire_record(process_scope.task_scope_path(sibling, "sibling"), record["marker"])
    assert _settle(root, drive)["reason"] == drive_use.PROCESS_LIVE and set(reads) == {pid}
    identity = process_census._Identity(process_census.IDENTITY_ABSENT)
    assert _settle(root, drive)["status"] == "removed" and not drive.exists()


def test_schedule_refusal_releases_its_never_dispatched_drive_beside_a_live_parent(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result
    from supervisor import queue
    from supervisor.events_schedule_task import _reject_schedule_task

    root = tmp_path / "data"
    drive = _drive(root, "headless")
    lineage = {"parent_task_id": "lead", "root_task_id": "lead", "delegation_role": "subagent"}
    write_task_result(root, "lead", "running")
    write_task_result(root, TASK, "requested", child_drive_root=str(drive), **lineage)
    monkeypatch.setattr(queue, "task_settlement_liveness", not_live)
    ctx = SimpleNamespace(DRIVE_ROOT=root)
    assert _reject_schedule_task(ctx, tid=TASK, chat_id=None, delegation_role="subagent", parent_id="lead",
                                  root_task_id="lead", role="", result_fields=lineage, detail="refused",
                                  extra_fields={"admission_outcome": "never_admitted"})
    row = load_task_result(root, TASK)
    assert row["status"] == "failed" and row["admission_outcome"] == "never_admitted" and row["_admission_refusal_token"]
    assert load_task_result(root, "lead")["status"] == "running" and not drive.exists()


@pytest.mark.parametrize("case", ["plain-failure", "no-token", "diverged-token", "dispatched", "occupied"])
def test_refusal_rollback_cannot_skip_other_work_on_unproven_evidence(tmp_path, case):
    root = tmp_path / "data"
    drive = _drive(root, "headless")
    write_task_result(root, "lead", "running")
    fields = {} if case == "plain-failure" else {"admission_outcome": "never_admitted"}
    if case not in {"plain-failure", "no-token"}:
        fields["_admission_refusal_token"] = "own-refusal"
    if case == "dispatched":
        fields.update(admitted_dispatch="possible", admitted_dispatch_attempt=1)
    if case == "occupied":
        write_task_result(drive, "late-occupant", "completed")
    write_task_result(root, TASK, "failed", parent_task_id="lead", root_task_id="lead", **fields)

    @contextmanager
    def guard():
        assert case == "diverged-token", "the ordinary failed path must not reach the move guard"
        write_task_result(root, TASK, "failed", _admission_refusal_token="other-refusal")
        yield True

    outcome = _settle(root, drive, admission_rollback=True, guard=guard)
    assert outcome["reason"] == ({"diverged-token": "admission_rollback_evidence", "occupied": "canonical_not_settled"}
                                 .get(case, drive_use.RELATED_ACTIVE)), outcome
    assert drive.is_dir()
