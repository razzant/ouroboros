"""A power cut can leave the foreground filename alone. Its address rules out only unrelated work."""
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import config, install_identity, owned_shutdown, owner_pause, tool_custody
from ouroboros import workspace_executor as executor


@pytest.fixture
def drive(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(config, "DATA_DIR", root)
    assert install_identity.initialize_install()["root"] == str(root)
    monkeypatch.setattr(executor, "_host_fingerprint", lambda _pid: {})
    return root


def _publish(drive, monkeypatch, *, task="left", tree="left", backend="docker_exec", indexed=False):
    source = SimpleNamespace(drive_root=drive, task_id=task, root_task_id=tree)
    token = owner_pause._TOOL_OPERATION.set((source, "run_command", {"operation_id": "test"}))
    try:
        with monkeypatch.context() as patch:
            if not indexed:
                # Interruption between the two publications: no ownership entry at all.
                patch.setattr(owned_shutdown, "record_executor_process", lambda *_: False)
                patch.setattr(tool_custody, "retain_unconfirmed_host_operation", lambda _: None)
            payload = {"record_type": "foreground", "executor_type": backend, "host_pid": 6789}
            if backend == "docker_exec":
                payload.update(container_name="no-container", backend_pidfile="/tmp/ouroboros-exec-test.pid")
            path = executor._register_process(drive, payload)
    finally:
        owner_pause._TOOL_OPERATION.reset(token)
    assert path is not None
    assert (path in owned_shutdown.executor_record_paths(drive, "foreground")) is indexed
    return path


@pytest.mark.parametrize("backend", ["local", "docker_exec"])
@pytest.mark.parametrize("indexed", [False, True])
def test_continue_holds_only_affected_work(drive, monkeypatch, backend, indexed):
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations
    from supervisor.events_budget import budget_hold_fact
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    _, _, workers = _install_queue(drive, monkeypatch)
    _interrupted(drive, "left")
    _interrupted(drive, "right", chat_id=8)
    path = _publish(drive, monkeypatch, backend=backend, indexed=indexed)
    damaged = b"\x00" * 512
    path.write_bytes(damaged)
    left = admit_continuation("left", action_nonce=NONCE)
    right = admit_continuation("right", action_nonce=NONCE + "2")
    assert left["ok"] and left["held"], left
    assert {"kind": "process_custody_unreadable", "detail": "workspace_executor_custody_unreadable"} in left["blockers"]
    assert right["ok"] and not right["held"], right
    assert recheck_held_continuations() == []
    holds = {row["id"]: bool(budget_hold_fact(row)) for row in workers.PENDING}
    assert holds == {left["successor_task_id"]: True, right["successor_task_id"]: False}
    assert path.read_bytes() == damaged
    assert (path in owned_shutdown.executor_record_paths(drive, "foreground")) is indexed


def test_flat_schema_and_docker_evidence_survive(drive, monkeypatch):
    from ouroboros import platform_layer

    task = "длинная/" * 100
    path = _publish(drive, monkeypatch, task=task, indexed=True)
    [receipt] = (drive / "state/workspace_executor_processes").glob("foreground-*.json")
    record = json.loads(receipt.read_bytes())
    assert receipt == path and record["schema_version"] == 1 and record["id"] == path.stem
    assert executor._valid_process_record(path, record, check_identity=False)
    assert executor._owned_process_records(drive, "foreground") == [(path, record)]
    assert len(path.name) == len('foreground-' + '0' * 32 + '.json')
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda _: True)
    # A CLI exit does not end a Docker command. A reader checking just the root can exclude a known live helper.
    assert tool_custody.task_process_blockers(drive, {"left"}) == []
    [hold] = tool_custody.task_process_blockers(drive, {task})
    assert hold["record_id"] == path.stem and hold["executor_type"] == "docker_exec"
    path.write_bytes(b"{")
    for selected in ({"left"}, {task}, {"right", task}):
        with pytest.raises(ValueError, match="custody_unreadable"):
            tool_custody.task_process_blockers(drive, selected)
    assert not tool_custody.task_process_blockers(drive, {"right"})


@pytest.mark.parametrize("damage", ["task", "tree", "nonce", "checksum", "extension", "legacy", "other-task", "object"])
def test_missing_or_conflicting_coordinates_never_exclude(drive, monkeypatch, damage):
    path = _publish(drive, monkeypatch)
    if damage in {"other-task", "object"}:
        record = json.loads(path.read_bytes())
        record["task_id"] = "other"
        path.write_text(json.dumps(record if damage == "other-task" else {}), encoding="utf-8")
    else:
        name = path.stem
        slot = {"task": 12, "tree": 16, "nonce": 20, "checksum": 36}.get(damage)
        if slot:
            name = name[:slot] + ("b" if name[slot] == "a" else "a") + name[slot+1:]
        if damage == 'legacy':
            name = 'foreground-' + '0' * 32
        path = path.rename(path.with_name(name + (".js" if damage == "extension" else ".json")))
        path.write_bytes(b"")
    with pytest.raises(ValueError, match="custody_(invalid|unreadable)"):
        tool_custody.task_process_blockers(drive, {"right"})
    assert path.exists()


def test_unbound_command_keeps_legacy_name_and_strict_read(drive):
    path = executor._register_process(drive, {"record_type": "foreground", "executor_type": "local",
                                               "host_pid": 0, "task_id": "payload-only"})
    assert re.fullmatch(r"foreground-[a-f0-9]{32}\.json", path.name)
    path.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="custody_unreadable"):
        tool_custody.task_process_blockers(drive, {"unrelated"})


@pytest.mark.parametrize("field,other", [("task_id", "right"), ("root_task_id", "right"),
                                          ("executor_type", "local"), ("kind", "service"),
                                          ("host_pid", 9999), ("record_path", "wrong.json")])
def test_pending_copy_cannot_hide_a_contradictory_registration(drive, monkeypatch, field, other):
    path = _publish(drive, monkeypatch, indexed=True)
    index = owned_shutdown.owned_processes_path(drive)
    doc = json.loads(index.read_bytes())
    entry = doc["records"][path.stem]
    assert owned_shutdown._write_pending(drive, entry)
    entry[field] = other
    index.write_text(json.dumps(doc), encoding="utf-8")
    for damaged in (False, True):
        if damaged:
            path.write_bytes(b"\0" * 512)
        with pytest.raises(ValueError, match="custody_invalid"):
            tool_custody.task_process_blockers(drive, {"right"})


@pytest.mark.parametrize("case", ["ok", "unbound", "missing", "conflict", "torn", "pending-stop", "pending-zero",
                                  "retired", "backend"])
def test_legacy_zero_needs_exact_local_ownership_to_exclude_other_work(drive, case):
    folder = drive / "state" / executor._PROCESS_STATE_DIR
    folder.mkdir()
    path = folder / ("foreground-" + "a" * 32 + ".json")
    path.write_bytes(b"{" if case == "torn" else b"\0" * 472)
    if case != "missing":
        record = {"record_type": "foreground", "executor_type": "local", "host_pid": 6789,
                  "task_id": "helper", "root_task_id": "left" if case != "unbound" else "",
                  "created_at": "2026-12-30T00:00:00+00:00"}
        if case == "backend":
            record.update(executor_type="docker_exec", container_name="test", backend_pidfile="/tmp/ouroboros-exec-a.pid")
        assert owned_shutdown.record_executor_process(path, record)
        if case == "retired":
            assert owned_shutdown._write_pending(drive, {"forget": {path.stem: None}, "drive_root": str(drive)})
        if case in ("conflict", "pending-stop"):
            copy = owned_shutdown._executor_entry(path, record)
            copy["stop_requested_at"] = "2026-12-30T00:00:01+00:00"
            if case == "conflict":
                copy["task_id"] = "another-helper"
            assert owned_shutdown._write_pending(drive, copy)
        if case == "pending-zero":
            pending = drive / "state" / owned_shutdown.PENDING_DIRNAME
            pending.mkdir()
            (pending / f"{path.stem}.copy.json").write_bytes(b"\0" * 256)
    for selected in ("helper", "left", "right"):
        if selected == "right" and case in ("ok", "pending-stop"):
            assert not tool_custody.task_process_blockers(drive, {selected})
        else:
            with pytest.raises(ValueError, match="custody_(invalid|unreadable)"):
                tool_custody.task_process_blockers(drive, {selected})


def test_backend_evidence_cannot_be_passed_off_as_a_local_exit(drive, monkeypatch):
    from ouroboros import platform_layer

    path = _publish(drive, monkeypatch)
    record = json.loads(path.read_bytes())
    path.write_text(json.dumps({**record, "executor_type": "local"}), encoding="utf-8")
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda _: True)
    with pytest.raises(ValueError, match="custody_invalid"):
        tool_custody.task_process_blockers(drive, {"left"})


def test_unindexed_legacy_empty_object_has_no_attribution(drive):
    folder = drive / "state" / executor._PROCESS_STATE_DIR
    folder.mkdir()
    path = folder / ("foreground-" + "a" * 32 + ".json")
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="custody_invalid"):
        tool_custody.task_process_blockers(drive, {"right"})


def test_reader_uses_physical_root_and_accepts_intact_pre_root_uuid(drive, monkeypatch):
    from ouroboros import platform_layer
    path = executor._register_process(drive, {'record_type': 'foreground', 'executor_type': 'local',
                                              'host_pid': 41000, 'task_id': 'left'})
    doc = json.loads(owned_shutdown.owned_processes_path(drive).read_bytes())
    doc['records'][path.stem].pop('root_task_id')
    owned_shutdown.owned_processes_path(drive).write_text(json.dumps(doc), encoding='utf-8')
    monkeypatch.setattr(platform_layer, 'pid_provably_gone', lambda _: False)
    monkeypatch.setattr('ouroboros.process_containment.pid_is_zombie', lambda _: False)
    alias = drive / 'state' / '..'
    assert tool_custody.task_process_blockers(alias, {'right'}) == []
    assert tool_custody.task_process_blockers(alias, {'left'})[0]['record_id'] == path.stem
    path.write_bytes(b'\0' * 508)
    with pytest.raises(ValueError, match='custody_unreadable'):
        tool_custody.task_process_blockers(alias, {'right'})


def test_copied_foreground_may_exclude_unrelated_work_but_not_its_owner(drive, monkeypatch):
    import shutil
    from supervisor.continuation_admission import admit_continuation
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    path = _publish(drive, monkeypatch, indexed=True)
    copied = drive / 'independent'
    shutil.copytree(drive / 'state', copied / 'state')
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(copied))
    monkeypatch.setattr(config, 'DATA_DIR', copied)
    assert str(drive) in install_identity.initialize_install()['copied_from']
    _install_queue(copied, monkeypatch)
    _interrupted(copied, 'right')
    original = path.read_bytes()
    assert tool_custody.task_process_blockers(copied, {'right'}) == []
    with pytest.raises(ValueError, match='custody_invalid'):
        tool_custody.task_process_blockers(copied, {'left'})
    ack = admit_continuation('right', action_nonce=NONCE)
    assert ack['ok'] and not ack['held'], ack
    assert path.read_bytes() == original
    assert (copied / path.relative_to(drive)).read_bytes() == original


@pytest.mark.parametrize("fault", [None, "file"])
def test_executor_flush_before_index_and_unconfirmed_publication(drive, monkeypatch, fault):
    folder = drive / "state/workspace_executor_processes"
    calls, failed = [], []
    monkeypatch.setattr(tool_custody, "retain_unconfirmed_host_operation", failed.append)
    monkeypatch.setattr(owned_shutdown, "record_executor_process", lambda path, _row: calls.append(("index", path)) or True)
    monkeypatch.setattr(owned_shutdown, "forget_executor_process", lambda path: calls.append(("forget", path)))

    def sync(fd):
        calls.append(("stage", os.fstat(fd).st_size, list(folder.glob("*.json"))))
        if fault == "file":
            raise OSError("sync refused before rename")

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(executor, "IS_WINDOWS", True)
    result = executor._register_process(drive, {"record_type": "foreground", "executor_type": "local", "host_pid": 0})
    assert calls[0][0] == "stage" and calls[0][1] > 0 and not calls[0][2]
    assert failed == (["executor_custody_write_failed"] if fault else [])
    if fault == "file":
        assert result is None and len(calls) == 1 and not list(folder.iterdir())
    else:
        [path] = folder.glob("*.json")
        assert result == path and calls[1:] == [("index", path)]
        assert executor._valid_process_record(path, executor._load_process_record(path), check_identity=False)


def test_panic_reaches_handle_during_stalled_flush(drive, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    proc = Mock(pid=41001)
    request = Mock(return_value={'requested': True})
    monkeypatch.setattr(executor, '_FOREGROUND', {})
    monkeypatch.setattr(executor, '_panic_requested', False)
    monkeypatch.setattr(executor, 'IS_WINDOWS', True)
    monkeypatch.setattr(executor, '_host_fingerprint', lambda _: {})
    monkeypatch.setattr(executor, 'request_process_tree_kill', request)
    monkeypatch.setattr(owned_shutdown, 'record_executor_process', lambda *_: True)

    def stall(_fd):
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(os, 'fsync', stall)
    with ThreadPoolExecutor(2) as pool:
        writer = pool.submit(executor._hold_foreground, proc, Mock(kind='local', executor_id='fake'), Mock(), drive, {})
        try:
            assert entered.wait(5)
            panic = pool.submit(executor.kill_all_foreground, drive, request_only=True)
            assert panic.result(timeout=3) == [{'executor_type': 'local', 'requested': True}]
            request.assert_called_once_with(proc)
            assert not writer.done()
        finally:
            release.set()
        assert writer.result() is not None
