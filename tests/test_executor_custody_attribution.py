"""A power cut can leave the foreground filename alone. Its address rules out only unrelated work."""
import base64
import hashlib
import json
import re
from types import SimpleNamespace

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


def test_offline_repair_of_stamped_records_with_contended_stop(drive, monkeypatch):
    from pathlib import Path
    from ouroboros import custody_recovery, platform_layer, utils

    monkeypatch.setattr(custody_recovery, '_host', lambda _: 'synthetic-host')
    monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 10)
    local = _publish(drive, monkeypatch, backend='local', indexed=True)
    docker = _publish(drive, monkeypatch, backend='docker_exec', indexed=True)
    index = owned_shutdown.owned_processes_path(drive)
    original = index.read_bytes()
    entry = json.loads(original)['records'][local.stem]
    assert owned_shutdown._write_pending(drive, {**entry, 'stop_requested_at': utils.utc_now_iso()})
    for path in (local, docker):
        path.write_bytes(b'\0' * 472)
    plan = custody_recovery.recover(drive)
    assert plan['files'] == [local.name] and plan['held'] == [docker.name]
    monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 11)
    assert custody_recovery.recover(drive, apply=plan['receipt'])['held'] == [docker.name]
    assert not local.exists() and index.read_bytes() == original
    assert (Path(plan['backup']) / local.name).read_bytes() == docker.read_bytes() == b'\0' * 472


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
    stem, check = path.stem[:-7], path.stem[-7:]
    assert check == base64.b32encode(hashlib.sha256(stem.encode()).digest()).decode().lower()[:7]
    assert tool_custody.foreground_task_tokens(path.stem) == tuple(
        base64.b32encode(hashlib.sha256(name.encode()).digest()).decode().lower()[:4] for name in (task, "left"))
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
    from ouroboros.custody_recovery import _plan
    assert _plan(drive, 'synthetic-host')[0]['held'] == [path.name]
    assert path.exists()


def test_unbound_command_keeps_legacy_name_and_strict_read(drive):
    path = executor._register_process(drive, {"record_type": "foreground", "executor_type": "local",
                                               "host_pid": 0, "task_id": "payload-only"})
    assert re.fullmatch(r"foreground-[a-f0-9]{32}\.json", path.name)
    path.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="custody_unreadable"):
        tool_custody.task_process_blockers(drive, {"unrelated"})
