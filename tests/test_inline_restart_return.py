"""A planned Restart must not finalize an inline turn it just named to return (#6845).

``_finish_supervisor_restart`` names saved returns and only then tears the pool
down; ``InlineCarrier.terminate`` -> ``arm_inline_stop`` writes a
``finalize_now`` frame naming ``server_shutdown``. If the dying attempt drains
it, the turn ends ``failed / owner_requested_finalization`` and boot has
nothing to return. If it survives unread, the successor's pre-start check
sees the old frame and ends ``cancelled / finalize_requested``. Both orders
are covered here, as are a return that was never named (failed checkpointing
keeps the host stop meaningful) and a concurrent actual owner Stop.
"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from ouroboros import cancel_intents, owner_mailbox
from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, drain_owner_entries, write_owner_message
from supervisor import inline_carrier, workers
from supervisor.owner_stop import (
    HOST_STOP_PREFIX,
    REASON_OWNER_STOPPED_DIRECT_TURN as STOPPED,
    handle_finalize_now_entry,
    restart_return_named,
    revoke_host_shutdown_controls,
)

HOST_TEXT = f"{STOPPED}\n{HOST_STOP_PREFIX}server_shutdown"


@pytest.fixture
def root(tmp_path):
    (tmp_path / "logs").mkdir()
    return tmp_path


def _name_return(root, task_id="turn-1", tx="tx-6845"):
    from supervisor.restart_returns import record_named_returns

    assert record_named_returns(root, tx, extension_only=False, return_ids={task_id})
    assert restart_return_named(root, task_id)


def _write_host_control(root, task_id="turn-1", msg_id="host-1"):
    assert write_owner_message(root, HOST_TEXT, task_id, msg_id=msg_id, kind=KIND_FINALIZE_NOW)


def _live_agent(task_id="turn-1"):
    return SimpleNamespace(
        _busy=True, _current_task_id=task_id, _accepting_owner_messages=True, _current_chat_id=1,
        _current_task_metadata={}, _current_task_text="hello", _task_started_ts=0.0,
        _owner_message_admission_lock=threading.Lock())


def _install_live(monkeypatch, root, agent):
    from supervisor import queue as supervisor_queue

    monkeypatch.setattr(workers, "get_direct_chat_agent", lambda tid: agent if tid == agent._current_task_id else None)
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", root)


def _finalize_rows(root, task_id="turn-1"):
    from ouroboros.owner_mailbox import _mailbox_path, mail_records

    return [row for row in mail_records(_mailbox_path(root, task_id)) if row.get("kind") == KIND_FINALIZE_NOW]


# ---------------------------------------------------------------- arm (the dying attempt)


def test_arm_inline_stop_writes_nothing_for_a_named_restart_return(root, monkeypatch):
    _name_return(root)
    agent = _live_agent()
    _install_live(monkeypatch, root, agent)
    inline_carrier.arm_inline_stop("turn-1")
    assert not getattr(agent, "_direct_turn_stamps", {})
    assert _finalize_rows(root) == []


def test_arm_inline_stop_still_writes_for_unnamed_work(root, monkeypatch):
    # Failed checkpointing / no naming: the turn was not selected to return,
    # so the host shutdown frame keeps its ordinary meaning.
    agent = _live_agent()
    _install_live(monkeypatch, root, agent)
    inline_carrier.arm_inline_stop("turn-1")
    assert agent._direct_turn_stamps["stop_control_msg_id"]
    (row,) = _finalize_rows(root)
    assert row["text"] == HOST_TEXT


# ---------------------------------------------------------------- order 1: the dying attempt drains it


def test_original_attempt_draining_host_frame_does_not_finalize_a_named_return(root):
    _name_return(root)
    _write_host_control(root)
    owner_ctx, controls = SimpleNamespace(), {}
    handle_finalize_now_entry({"text": HOST_TEXT, "msg_id": "host-1"}, owner_ctx, root, "turn-1", controls)
    assert controls == {}
    assert owner_ctx._host_stop_source == ""


def test_original_attempt_draining_host_frame_still_finalizes_unnamed_work(root):
    _write_host_control(root)
    owner_ctx, controls = SimpleNamespace(), {}
    handle_finalize_now_entry({"text": HOST_TEXT, "msg_id": "host-1"}, owner_ctx, root, "turn-1", controls)
    assert controls["finalize_now"] == HOST_TEXT
    assert owner_ctx._host_stop_source == "server_shutdown"


# ---------------------------------------------------------------- order 2: successor pre-start check


def _control_reason(root, *, attempt=2):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.task_results import write_task_result

    write_task_result(root, "turn-1", "running", chat_id=1)
    with task_model_wait_scope(task={"id": "turn-1", "_attempt": attempt}, drive_root=root,
                               event_queue=None, worker_slot_held=False) as owner:
        owner.tool_context = SimpleNamespace(_loop_mailbox_seen_ids=set(), task_metadata={})
        return owner.control_reason()


def test_successor_prestart_ignores_host_frame_for_named_return(root):
    _name_return(root)
    _write_host_control(root)
    assert _control_reason(root) is None


def test_successor_prestart_still_cancels_unnamed_work_on_host_frame(root):
    _write_host_control(root)
    assert _control_reason(root) == "finalize_requested"


def test_transport_repeat_ignores_host_frame_for_named_return(root):
    from ouroboros.loop_transport import transport_repeat_stop_requested

    _name_return(root)
    _write_host_control(root)
    ctx = SimpleNamespace(task_id="turn-1", drive_root=root, _loop_mailbox_seen_ids=set(), task_attempt=2)
    assert transport_repeat_stop_requested(ctx) is False


def test_transport_repeat_still_accepts_host_frame_for_unnamed_work(root):
    from ouroboros.loop_transport import transport_repeat_stop_requested

    _write_host_control(root)
    ctx = SimpleNamespace(task_id="turn-1", drive_root=root, _loop_mailbox_seen_ids=set(), task_attempt=2)
    assert transport_repeat_stop_requested(ctx) is True


# ---------------------------------------------------------------- concurrent actual Stop still wins


def test_concurrent_owner_stop_wins_over_named_return_at_prestart(root):
    _name_return(root)
    _write_host_control(root)
    cancel_intents.request_cancel(root, "turn-1", source="http_single", requested_stop_policy="immediate")
    assert _control_reason(root) == "cancelled"


def test_concurrent_owner_stop_control_is_not_skipped_at_drain(root):
    _name_return(root)
    owner_ctx, controls = SimpleNamespace(), {}
    handle_finalize_now_entry({"text": STOPPED, "msg_id": "inline-stop:turn-1"}, owner_ctx, root, "turn-1", controls)
    assert controls["finalize_now"] == STOPPED
    assert owner_ctx._host_stop_source == ""


# ---------------------------------------------------------------- revocation of stray host frames


def test_revoke_host_shutdown_controls_keeps_owner_controls(root):
    _write_host_control(root)
    assert write_owner_message(root, STOPPED, "turn-1", msg_id="inline-stop:turn-1", kind=KIND_FINALIZE_NOW)
    assert revoke_host_shutdown_controls(root, "turn-1") is True
    remaining = drain_owner_entries(root, "turn-1", set())
    assert [row["msg_id"] for row in remaining] == ["inline-stop:turn-1"]


def test_recover_saved_running_revokes_host_frame_for_the_successor(tmp_path, monkeypatch):
    from supervisor.restart_retention import recover_saved_running
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_restart_saved_work import _working_run

    _queue, _state, workers_pool = _install_queue(tmp_path, monkeypatch)
    _working_run(tmp_path, workers_pool, "saved-inline")
    _write_host_control(tmp_path, "saved-inline")
    recovered = recover_saved_running(workers_pool.RUNNING.values(), tmp_path,
                                      transaction={"return_ids": ["saved-inline"]}, cause="restart")
    assert [row["id"] for row in recovered] == ["saved-inline"]
    assert recovered[0]["_attempt"] == 2
    assert [row for row in drain_owner_entries(tmp_path, "saved-inline", set()) if row.get("kind") == KIND_FINALIZE_NOW] == []


# ---------------------------------------------------------------- fail-closed naming


def test_restart_return_named_is_fail_closed_when_receipt_is_unreadable(root, monkeypatch):
    from ouroboros import delegate_recovery

    _name_return(root, "other-task")
    assert not restart_return_named(root, "turn-1")  # named, but a different task
    monkeypatch.setattr(delegate_recovery, "active_restart_transaction",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("synthetic unreadable receipt")))
    assert not restart_return_named(root, "other-task")
