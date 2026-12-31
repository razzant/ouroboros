"""The import owner must reconcile both queues against the rebuilt store before recovery."""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from ouroboros import store, store_import, store_switch
from ouroboros.queue_observation import read_saved_queue
from ouroboros.work_stop import current_stop
from supervisor import queue_return, queue_snapshot, queue_transfer
from tests._legacy_store_fixture import result, write_result
from tests._queue_transfer import INTENT, _read, _results, _save, _switch, _task, _write
from tests._queue_transfer import boot as boot
from tests._queue_transfer import profile as profile
from tests._queue_transfer import root as root


def _queue_files(root):
    # Never open the SQLite file as ordinary bytes while the importer owns connections.
    state = root / "state"
    return {p.relative_to(state): p.read_bytes() if p.is_file() else None
            for p in state.rglob("*") if p.relative_to(state).parts[0].startswith("queue")}


def test_new_file_ending_wins_inside_import_window(root, monkeypatch, boot):
    # Retire only this synthetic database. The exported row changes while the packet is away.
    _results(root, done={"chat_id": 1, "task_attempt": 1})
    packet = _switch(root, _task("done"), _task("waiting"))
    step = _read(packet / "receipt")["step"]
    with monkeypatch.context() as previous:
        previous.setattr(store, "_HANDED_OFF", set())
        store_import.export_facts(root)
        store_switch._retire(root)
    assert _read(root / "task_results/done.json")["status"] == "scheduled"
    assert store.probe(root)[0] == "absent"
    write_result(root, result("done", "completed", task_attempt=1, chat_id=1))
    _save(root, _task("later"), legacy=True)

    def before_publication():
        assert not store.store_ready(root)
        with store.open_store(root, write=False, wait_sec=0) as txn:
            assert txn.phase() == store.PUBLISHED
            assert txn.load("done")["status"] == "completed"
        queue_return.verify_returned(root, intent=INTENT, step=step)
        saved = read_saved_queue(root, schema_version=queue_snapshot.QUEUE_SNAPSHOT_SCHEMA_VERSION)
        assert saved.status == "ok" and not saved.document["running"]
        rows = saved.document["pending"]
        assert sorted(row["id"] for row in rows) == ["later", "waiting"]
        assert all(current_stop(row["task"])["door"] == "app_stop" for row in rows)

    outcome, events = boot(before_publication)
    assert outcome["status"] == "published" and outcome["report"]["imported"], outcome
    assert events == [("publish", True), ("recovery", True)]


@pytest.mark.parametrize("case", ["import_timeout", "store_timeout", "refused_result", "writer_conflict"])
def test_failure_keeps_packet_and_old_publication(root, monkeypatch, boot, case):
    packet = _switch(root, _task("done"), _task("waiting"))
    _save(root, _task("waiting", text="other assignment") if case == "writer_conflict" else _task("later"),
          legacy=True)
    source = write_result(root, result("done", chat_id=1, task_attempt=1))
    if case == "refused_result":
        _write(source, result("different"))
    before, original = _queue_files(root), source.read_bytes()
    faults = []
    if case == "import_timeout":
        read = Path.read_bytes

        def read_once(path):
            if path == source and not faults:
                faults.append(path)
                raise TimeoutError(errno.ETIMEDOUT, "result read")
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", read_once)
    elif case == "store_timeout":
        # Arm only on the return's private receipt, after the import and the publication probe.
        lstat, stat = Path.lstat, os.stat
        database = store.store_path(root)

        def stat_once(path, *args, **kwargs):
            if path == database and not faults:
                faults.append(path)
                raise TimeoutError(errno.ETIMEDOUT, "store read")
            return stat(path, *args, **kwargs)

        def observe(path):
            if path == packet / "receipt" and os.stat is stat:
                monkeypatch.setattr(os, "stat", stat_once)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", observe)

    outcome, events = boot()
    assert not events and store.migrating(root) and not store.store_ready(root), outcome
    with pytest.raises(store.StoreMigrating):
        store_switch.require_published(root)
    with pytest.raises(store.StoreMigrating), store.open_store(root, write=True, barrier=True, wait_sec=0):
        pytest.fail("writer admitted")
    if case == "import_timeout":
        assert faults == [source] and outcome["status"] == "unavailable", outcome
        assert store.probe(root)[0] == "absent"
    else:
        assert outcome["status"] == "failed", outcome
        if case == "store_timeout":
            assert faults == [database] and "StoreBusy" in outcome["error"], outcome
        elif case == "refused_result":
            assert store_import.occupied_reason(root, "done") == "task_id_mismatch"
            assert "done" in outcome["error"]
        else:
            assert "waiting" in outcome["error"]
    assert _queue_files(root) == before and source.read_bytes() == original
    queue_transfer.read_packet(root, intent=INTENT, step=_read(packet / "receipt")["step"])


def test_ordinary_import_creates_no_queue_state(root, boot):
    (root / store_switch.INTENT_REL).unlink()
    outcome, events = boot()
    assert outcome["status"] == "published", outcome
    assert events == [("publish", True), ("recovery", True)]
    assert not _queue_files(root) and not (root / store_switch.RECEIPT_REL).exists()
