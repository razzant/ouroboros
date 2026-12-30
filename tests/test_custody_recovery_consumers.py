"""A power loss in one task's custody must not keep an installation unusable.

Exercise the normal strict readers, not the repair report. No process, daemon,
external request or repository operation is started by these fixtures.
"""
from unittest.mock import Mock

import pytest


@pytest.fixture
def damaged(tmp_path, monkeypatch):
    from ouroboros import config, install_identity, owned_shutdown, process_custody as pc
    from ouroboros.utils import utc_now_iso

    root = tmp_path.resolve()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(config, "DATA_DIR", root)
    assert install_identity.initialize_install()["root"] == str(root)

    # Real publications around one lost line. Neither surviving row is a service to stop.
    monkeypatch.setattr(pc, "process_group_id", lambda pid: 0)
    monkeypatch.setattr(pc, "process_fingerprint", lambda pid, cmd: {"start_time": f"birth-{pid}"})
    monkeypatch.setattr(pc, "_fingerprint_matches", lambda *_a, **_kw: False)
    for pid, scope, purpose in [(41001, "daemon", "claudexor_daemon"), (41002, "session", "worker")]:
        pc.record_process(root, pid=pid, cmd=["synthetic"], scope=scope, purpose=purpose)
    ledger = pc.ledger_path(root)
    first, last = ledger.read_bytes().splitlines(keepends=True)
    ledger.write_bytes(first + b"\0" * 512 + b"\n" + last)

    folder = root / "state" / "workspace_executor_processes"
    folder.mkdir()
    path = folder / f"foreground-{'a' * 32}.json"
    path.write_bytes(b"\0" * 768)
    assert owned_shutdown.record_executor_process(path, {
        "id": path.stem, "record_type": "foreground", "executor_type": "local", "host_pid": 41003,
        "created_at": utc_now_iso(), "task_id": "other-work", "root_task_id": "other-work",
    })
    assert not (root / "state" / owned_shutdown.PENDING_DIRNAME).exists()
    return root


def _recover(root, monkeypatch):
    from ouroboros import custody_recovery, platform_layer, process_custody as pc

    ledger = pc.ledger_path(root)
    first, _, last = ledger.read_bytes().splitlines(keepends=True)
    monkeypatch.setattr(custody_recovery, "_host", lambda _root: "one-machine")
    monkeypatch.setattr(platform_layer, "windows_boot_id", lambda: 72)
    receipt = custody_recovery.recover(root)["receipt"]
    monkeypatch.setattr(platform_layer, "windows_boot_id", lambda: 73)
    custody_recovery.recover(root, apply=receipt)
    assert ledger.read_bytes() == first + last


def test_cold_daemon_start_reaches_spawn_only_after_recovery(damaged, monkeypatch):
    from ouroboros import claudexor_daemon as daemon, claudexor_runtime
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    manager = daemon.OwnedClaudexorDaemon()
    monkeypatch.setattr(daemon, "attach_home", lambda: None)
    monkeypatch.setattr(daemon, "run_cap_from_env", lambda: None)
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", object)
    select, spawn, endpoint = Mock(), Mock(), object()
    monkeypatch.setattr(daemon.served_runtime, "select_daemon_runtime", select)
    monkeypatch.setattr(manager, "_classify_liveness", lambda **kw: (None, "not_provisioned", ""))
    monkeypatch.setattr(manager, "_spawn", spawn)
    monkeypatch.setattr(manager, "_wait_for_start", lambda *_: endpoint)

    with pytest.raises(ClaudexorUnavailable) as refused:
        manager.ensure_running()
    assert refused.value.code == "daemon_startup_unknown"
    select.assert_not_called()
    spawn.assert_not_called()
    _recover(damaged, monkeypatch)
    assert manager.ensure_running() is endpoint
    spawn.assert_called_once_with(select.return_value, manager._generation)


@pytest.mark.parametrize("door", ["auto_merge", "manual_rollback"])
def test_update_and_restore_writer_fence(damaged, monkeypatch, door):
    from ouroboros import delegate_recovery, maintenance, owner_wait
    from ouroboros.gateway import control
    from ouroboros.tools import services
    from supervisor import conversation_lane, git_ops, queue, restart_retention, workers

    # Empty pool: reach the real custody sweep at the end of both stop paths.
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", damaged)
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "begin_repo_writer_drain", Mock())
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: [])
    monkeypatch.setattr(maintenance.child, "settle", lambda *_: [])
    monkeypatch.setattr(conversation_lane, "awaiting_turns", lambda **kw: [])
    monkeypatch.setattr(restart_retention, "_update_returns", {})
    monkeypatch.setattr(owner_wait, "prepare_owner_wait_handoffs", Mock(return_value=set()))
    monkeypatch.setattr(delegate_recovery, "prepare_planned_restart_handoffs", Mock(return_value=set()))
    monkeypatch.setattr(queue, "name_queue_returns", Mock(return_value=[]))
    monkeypatch.setattr(workers, "direct_chat_turns", lambda: [])
    monkeypatch.setattr(restart_retention, "prepare_restart_returns", Mock(return_value=set()))
    monkeypatch.setattr(restart_retention, "name_late_returns", Mock())
    monkeypatch.setattr(workers, "kill_workers_for_update", lambda **kw: [])
    monkeypatch.setattr(services, "kill_all_services", lambda *a, **kw: [])
    monkeypatch.setattr(control.update_progress, "advance", Mock())
    assert control._stop_repo_writers(door) == ["custody_ledger:unreadable"]
    _recover(damaged, monkeypatch)
    assert control._stop_repo_writers(door) == []


@pytest.mark.parametrize("external", [False, True], ids=["unrelated-work", "unknown-MCP-effect"])
def test_continue_releases_only_the_local_custody_hold(damaged, monkeypatch, external):
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import patch_document
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations
    from supervisor.events_budget import budget_hold_fact
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    queue, _, workers = _install_queue(damaged, monkeypatch)
    predecessor = "unrelated"
    _interrupted(damaged, predecessor)
    if external:
        claim = {"task_id": predecessor, "root_task_id": predecessor, "tool": "call_mcp_tool",
                 "state": "owner_dead", "external_pending": {"token": "mcp_transport"},
                 "effect_outcome": "unknown", "replay_authorized": False}
        patch_document(damaged, predecessor, lambda row: {**row, "launch_handoffs": {"lost": claim}})

    ack = admit_continuation(predecessor, action_nonce=NONCE)
    assert ack["ok"] and ack["held"], ack
    assert {"kind": "process_custody_unreadable", "detail": "workspace_executor_custody_unreadable"} in ack["blockers"]
    successor = ack["successor_task_id"]
    [pending] = workers.PENDING
    assert pending["id"] == successor and budget_hold_fact(pending)
    _recover(damaged, monkeypatch)
    assert budget_hold_fact(pending), "offline repair cannot grant a Continue"
    if not external:
        assert recheck_held_continuations() == [successor]
        assert budget_hold_fact(pending) is None
        return

    assert recheck_held_continuations() == []
    refusal = queue.resume_budget_paused_task(successor)
    assert refusal["error"] == "predecessor_writers_unsettled", refusal
    [blocker] = refusal["blockers"]
    assert (blocker["kind"], blocker["reason"], blocker["operation_id"]) == (
        "tool_handoff", "owner_ended_effect_unknown", "lost")
    assert load_task_result(damaged, predecessor, strict=True)["launch_handoffs"] == {"lost": claim}
    assert budget_hold_fact(pending)
