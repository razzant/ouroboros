"""Worker recovery uses the same identity ledger as other supervised processes.

A pool child writes its own row (``worker_process._register_own_process``). The pool only measures births: what it
reads of a child from outside may already belong to another program that was given the child's number."""

import json
import multiprocessing
import os
import re
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import platform_layer, process_identity
from ouroboros import process_custody as custody
from ouroboros.platform_process_target import HeldChild
from ouroboros.server_maintenance import _startup_worker_pids
from ouroboros.utils import jsonl_append_lock_path
from supervisor import worker_pool_lifecycle, worker_process, workers


def _registers_itself(monkeypatch, root, pid):
    """The child's own step under a synthetic number: this process never enters a ledger."""
    with monkeypatch.context() as child:
        child.setattr(multiprocessing, "parent_process", lambda: SimpleNamespace(pid=1))
        child.setattr(os, "getpid", lambda: pid)
        worker_process._register_own_process(0, str(root))


@pytest.mark.parametrize("same_session,matches", [(False, True), (False, False), (True, True)])
def test_worker_registration_and_restart_reaping(tmp_path, monkeypatch, same_session, matches):
    monkeypatch.setattr(custody, "process_group_id", lambda pid: pid)
    monkeypatch.setattr(custody, "process_start_time_legacy", lambda pid: "observed birth")
    monkeypatch.setattr(custody, "process_start_time", lambda pid: "observed birth")
    monkeypatch.setattr(custody, "_live_cmd_sha256", lambda pid: "fake-command-digest")
    _registers_itself(monkeypatch, tmp_path, 111)
    assert not (tmp_path / "state/worker_pids.json").exists()
    readable, entries = custody._read_ledger_strict(tmp_path)
    assert readable and len(entries) == 1
    assert entries[0]["purpose"] == "worker:0" and entries[0]["scope"] == "session"
    assert entries[0]["pgid"] == 0, "it leads a group by now; its end is by its measured tree, as before"
    assert _startup_worker_pids(tmp_path) == {111: entries[0]}
    if not same_session:
        monkeypatch.setattr(custody, "_SESSION_ID", "next-generation")
    monkeypatch.setattr(custody, "pid_is_alive", lambda pid: True)
    monkeypatch.setattr(custody, "pid_is_zombie", lambda pid: False)
    killed = []
    monkeypatch.setattr(custody, "_fingerprint_matches", lambda row, **_: matches and not killed)
    monkeypatch.setattr(custody, "kill_process_group_id", lambda *_a, **_kw: pytest.fail("a worker's row names no group"))
    # ``birth`` is the proof read again just before the end: the tree is measured from its bearer
    monkeypatch.setattr(platform_layer, "kill_pid_tree", lambda pid, *, birth: killed.append((pid, birth)))

    def end_tree(pid, birth, _spared=(), *, before=None, **_how):  # Windows: by the proven birth, once the row says so
        assert before is not None and before()
        killed.append((pid, birth))
        return True

    monkeypatch.setattr(custody, "windows_end_tree", end_tree)
    reaped = custody.reap_orphaned_processes(tmp_path)
    ended = matches and not same_session
    assert reaped == ([111] if ended else []) and killed == ([(111, "observed birth")] if ended else [])


@pytest.mark.parametrize("answers,measured", [((True, True), True), ((False,), False), ((True, False), False)],
                         ids=["runs", "ended-before", "ended-meanwhile"])
def test_the_pool_measures_a_child_between_two_answers_and_ledgers_nobody(tmp_path, monkeypatch, answers, measured):
    """``is_alive()`` may still say yes of an ended child (a forkserver frees its number before it reports the end, and
    a ``waitpid`` on another thread hides it), and what is then read is a stranger's. No row may name that stranger."""
    said = iter(answers)
    slot = workers.Worker(wid=0, proc=SimpleNamespace(pid=111, is_alive=lambda: next(said)), in_q=None)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "WORKERS", {0: slot})
    monkeypatch.setattr(platform_layer, "process_start_time", lambda pid: "a stranger's birth")
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda pid: None)
    worker_pool_lifecycle._measure_worker_births({0: slot})
    assert slot.process_birth == ("a stranger's birth" if measured else "") and next(said, None) is None
    assert not custody.ledger_path(tmp_path).exists() and _startup_worker_pids(tmp_path) == {}
    if measured:  # the ended child's own ``worker_ready``, read only now, opens no slot that measured a stranger
        ready = {"pid": 111, "process_birth": "the child's birth"}
        assert worker_pool_lifecycle._own_ready_row(slot, [ready]) is None


@pytest.mark.parametrize("began, boot, birth", [
    (4242, "ab" * 16, "4242." + "ab" * 16), (0, "ab" * 16, ""), (4242, "", "")],
    ids=["proven at its launch", "unproven", "the boot unread"])
def test_the_pool_has_a_held_childs_births_from_its_launch_and_measures_no_number(
        tmp_path, monkeypatch, began, boot, birth):
    """On Linux any later look at the number may show a stranger. What the launch did not prove stays open until the
    child's own ``worker_ready`` row tells it."""
    child = type("Popen", (HeldChild,), {"began": began, "runs": lambda _self: pytest.fail("no answer is needed")})()
    slot = workers.Worker(wid=0, proc=SimpleNamespace(pid=111, is_alive=lambda: True, _popen=child), in_q=None)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(platform_layer, "_proc_boot_id", lambda: boot)
    for owner, name in ((platform_layer, "process_start_time"), (process_identity, "process_kernel_birth")):
        monkeypatch.setattr(owner, name, lambda _pid: pytest.fail("a number was measured"))
    worker_pool_lifecycle._measure_worker_births({0: slot})
    assert (slot.process_birth, slot.kernel_birth) == (birth, birth)
    assert not custody.ledger_path(tmp_path).exists()


@pytest.fixture
def worker_ledger(tmp_path, monkeypatch):
    """A synthetic child never looks up a real process by its number."""
    monkeypatch.setattr(custody, "process_group_id", lambda pid: 0)
    monkeypatch.setattr(custody, "process_fingerprint", lambda pid, cmd: {})
    return custody.ledger_path(tmp_path)


def test_worker_registration_lock(tmp_path, worker_ledger, monkeypatch):
    """The child waits in one acquisition. Only publishing to the ownership set takes a second lock."""
    from ouroboros import config, owned_shutdown

    lock = jsonl_append_lock_path(worker_ledger)
    acquire = platform_layer.acquire_exclusive_file_lock
    fd = acquire(lock, owner_aware_stale=True)
    assert fd is not None
    release = threading.Timer(3, platform_layer.release_exclusive_file_lock, args=(lock, fd))
    waits = []

    def observed(path, **kwargs):
        if path == lock:
            waits.append(kwargs["timeout_sec"])
            if len(waits) > 1:
                return None  # the ownership set must still accept the row as pending
        return acquire(path, **kwargs)

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", observed)
    started = time.monotonic()
    release.start()
    try:
        _registers_itself(monkeypatch, tmp_path, 111)
        assert time.monotonic() - started >= 3
    finally:
        release.join()
    [row] = [json.loads(line) for line in worker_ledger.read_bytes().splitlines()]
    assert (row["pid"], row["purpose"]) == (111, "worker:0")
    assert waits == [config.WORKER_READY_WINDOW_SEC / config.WORKER_READY_MAX_ATTEMPTS, 2.0]
    [pending] = (tmp_path / "state" / owned_shutdown.PENDING_DIRNAME).glob("*.json")
    assert json.loads(pending.read_bytes())["host_pid"] == 111


def test_worker_registration_expired(tmp_path, worker_ledger, monkeypatch):
    """Exercise the worker's real crash path without running a lifeline in the test runner."""
    from ouroboros import config, preflight_receipts

    lock = jsonl_append_lock_path(worker_ledger)
    monkeypatch.setattr(config, "WORKER_READY_WINDOW_SEC", 0.125 * config.WORKER_READY_MAX_ATTEMPTS)
    monkeypatch.setattr(preflight_receipts, "capture_executing_source_baseline", lambda: "")
    monkeypatch.setattr(worker_process, "_bind_worker_repo_root", lambda *_: None)
    monkeypatch.setattr(worker_process, "_configure_worker_logging", lambda: None)
    monkeypatch.setattr(worker_process, "write_bytecode_to_prefix_only", lambda *_: None)
    monkeypatch.setattr(custody, "start_parent_lifeline", lambda **_: None)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    monkeypatch.setattr(platform_layer, "create_new_session", lambda: pytest.fail("worker escaped custody"))
    monkeypatch.setenv("OUROBOROS_IN_WORKER", "1")
    holder = os.getpid()
    fd = platform_layer.acquire_exclusive_file_lock(lock, owner_aware_stale=True)
    assert fd is not None
    try:
        monkeypatch.setattr(os, "getpid", lambda: 111)
        with pytest.raises(SystemExit) as stopped:
            worker_process.worker_main(0, None, None, str(tmp_path), str(tmp_path))
        assert stopped.value.code == worker_process.WORKER_CUSTODY_FAILED == 74
        assert not worker_ledger.exists()
    finally:
        platform_layer.release_exclusive_file_lock(lock, fd)
    log = (tmp_path / "logs/supervisor.jsonl").read_text(encoding="utf-8")
    [crash] = [json.loads(line) for line in log.splitlines()]
    assert (crash["type"], crash["phase"], crash["pid"]) == ("worker_crash", "process_custody", 111)
    assert f"stamp_pid={holder}" in crash["error"]
    waited = re.search(r"waited ([\d.]+)s", crash["error"])
    assert waited and float(waited[1]) >= 0.125


def test_worker_registration_unknown_write(tmp_path, worker_ledger, monkeypatch):
    """Losing confirmation after the bytes landed must neither retry nor blame contention."""
    append = custody.append_jsonl

    def unconfirmed(*args, **kwargs):
        assert append(*args, **kwargs)
        return False

    monkeypatch.setattr(custody, "append_jsonl", unconfirmed)
    with pytest.raises(OSError, match="^process custody record could not be written$"):
        _registers_itself(monkeypatch, tmp_path, 111)
    assert len(worker_ledger.read_bytes().splitlines()) == 1


def test_a_worker_cannot_register_while_the_ledger_is_being_replaced(tmp_path, worker_ledger, monkeypatch):
    lock = jsonl_append_lock_path(worker_ledger)
    acquire = platform_layer.acquire_exclusive_file_lock
    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock",
                        lambda path, **kw: None if path == lock else acquire(path, **kw))
    with pytest.raises(OSError, match="process custody record could not be written"):
        _registers_itself(monkeypatch, tmp_path, 111)
    assert not worker_ledger.exists()


def test_a_worker_run_inside_another_process_enters_no_ledger(tmp_path, monkeypatch):
    """Its number is its host's: a next start would take that program for a worker of an earlier server."""
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)
    monkeypatch.setattr(custody, "record_process", lambda *_a, **_kw: pytest.fail("the host was ledgered as a worker"))
    worker_process._register_own_process(0, str(tmp_path))


def test_corrupt_worker_ledger_never_proves_empty_ownership(tmp_path):
    assert _startup_worker_pids(tmp_path) == {}
    path = custody.ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{broken\n", encoding="utf-8")
    assert _startup_worker_pids(tmp_path) is None
