"""Restart-saved-work fixtures shared across suites: the acknowledged restart transaction and the real
stop-and-boot cycle through the queue snapshot.

Moved out of ``tests/test_restart_saved_work.py``, which imports them back, so restart-custody suites read
them here, never through a test module.
"""

import copy
import json
import os
import queue as bus
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue


def prepare_split_drive(root, task):
    """Place the queued task before assignment records the drive for this handoff."""
    from ouroboros.headless import prepare_task_drive

    drive = prepare_task_drive(root, task["id"], "empty")
    assert drive is not None and drive != root
    task.update(drive_root=str(drive), budget_drive_root=str(root))
    return drive


def _start_record(root, task):
    from ouroboros.agent import OuroborosAgent

    actor = SimpleNamespace(env=SimpleNamespace(drive_root=root), _task_started_ts=time.time())
    assert OuroborosAgent._persist_running_record(actor, task)


@contextmanager
def saved_work_boot(root):
    """Bracket restore and any delegate pre-adoption as in server.py. These slots have
    no OS processes and these attempts left saved work without a terminal answer."""
    from ouroboros import config, server_maintenance as startup
    from ouroboros.queue_observation import prior_workers_ended

    prior = startup._startup_worker_pids(root)
    assert prior == {}
    yield
    with pytest.MonkeyPatch.context() as isolated:
        # Keep the saved queue, live ownership and execution-drive reads real. No
        # unrelated repairs, outside runs, model calls or delivery on this boot.
        def skip(*args, **kwargs):
            pass

        isolated.setattr(config, "DATA_DIR", root)
        isolated.setattr(startup, "DATA_DIR", root)
        isolated.setattr(startup, "_reconcile_cold_custody", skip)
        isolated.setattr("supervisor.workspace_preparation.recover_interrupted_preparations",
                         lambda *a, **kw: {"retained": [], "uncertain": [], "errors": []})
        isolated.setattr("ouroboros.gateway.routing_decision.reconcile_picker_intents", skip)
        isolated.setattr("ouroboros.task_status.reconcile_orphaned_running_tasks", skip)
        isolated.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", skip)
        isolated.setattr(startup, "recheck_recovery_gaps", skip)
        isolated.setattr("ouroboros.server_boot.resume_peer_replies", skip)
        report = startup._run_startup_task_recovery(root, root, skip_live_data=False, prior_worker_pids=prior)
    assert report["errors"] == report["unresolved"] == report["recovered"] == [], report
    assert report["prior_workers_ended"] and prior_workers_ended(root) is True, report


def restore_ready_queue(queue, *, restart_id=None):
    if restart_id:
        from ouroboros import delegate_recovery

        # Only the launcher's observation is simulated. Let its writer verify the prepared restart.
        assert delegate_recovery.acknowledge_observed_restart_exit(
            queue.DRIVE_ROOT, supervisor_pid=os.getpid(), exit_code=42)
        assert delegate_recovery._read_restart_transaction(queue.DRIVE_ROOT, restart_id)["exit_code"] == 42
    with saved_work_boot(queue.DRIVE_ROOT):
        return queue.restore_pending_from_snapshot()


def _stop_and_boot(queue, workers, *, age_sec=0, ready=False, restart_id=None):
    """Stop and restore the snapshot. Only a ready server has checked the previous pool."""
    stopped = workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                                   stop_source="server_shutdown", retain_saved_work=True)
    if ready:
        assert stopped
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    if age_sec:
        snap["ts"] = "2000-01-01T00:00:00+00:00"
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snap), encoding="utf-8")
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    return restore_ready_queue(queue, restart_id=restart_id) if ready else queue.restore_pending_from_snapshot()


def _ack(root, transaction_id):
    from ouroboros import delegate_recovery as dr

    row = dr._read_restart_transaction(root, transaction_id)
    dr._write_restart_transaction(root, {**row, "status": "normal_exit_acknowledged", "exit_code": 42})


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    host = restart_runtime(tmp_path, monkeypatch)
    monkeypatch.setattr(host.queue, "prepare_root_billing", lambda task: None)
    monkeypatch.setattr(host.workers, "repo_writer_admission_closed", lambda: "")
    monkeypatch.setattr(host.workers, "repo_writer_task_allowed", lambda task: True)
    return host


def restart_runtime(tmp_path, monkeypatch):
    """Isolate the queue and requester, keeping real billing and writer admission."""
    import server
    from ouroboros import server_restart
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import control_runtime
    from supervisor import workspace_preparation

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(workspace_preparation, "_CURRENT", [None])
    monkeypatch.setattr(server, "_pending_restart", {})
    monkeypatch.setattr(server, "_planned_delegate_restart_transaction_id", "")
    if hasattr(server_restart, "_AGENT_RESTART"):
        monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
        monkeypatch.setattr(server_restart, "_AGENT_RESTART_REPLY", {})
    monkeypatch.setattr(server_restart, "_restart_requested", threading.Event())
    monkeypatch.setattr(control_runtime, "run_cmd", lambda *a, **k: "a" * 40)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **k: 10.0)
    task = {"id": "requester", "root_task_id": "requester", "type": "task", "_attempt": 1}
    workers.RUNNING["requester"] = {"task": task, "attempt": 1, "last_heartbeat_at": time.time()}
    write_task_result(tmp_path, "requester", "running", task_attempt=1)
    events = bus.Queue()
    ctx = SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, budget_drive_root=tmp_path,
                          task_id="requester", task_attempt=1, current_task_type="task",
                          task_metadata={}, pending_events=[], event_queue=events)
    host = SimpleNamespace(DRIVE_ROOT=tmp_path, REPO_DIR=tmp_path, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                           load_state=lambda: {}, persist_queue_snapshot=queue.persist_queue_snapshot)
    return SimpleNamespace(server=server, restart=server_restart, queue=queue, workers=workers,
                           state=state, ctx=ctx, host=host, events=events, root=tmp_path)


def enqueue(runtime, tid, **fields):
    task = runtime.queue.enqueue_with_admission_receipt({"id": tid, "type": "task", "chat_id": 0,
        "text": tid, "root_task_id": tid, **fields})
    assert not task.get("_admission_blocked"), task
    return task


def accept(runtime):
    replies, done, thread = request(runtime)
    event = runtime.events.get(timeout=5)
    from ouroboros.server_liveness import drain_worker_events

    runtime.events.put(event)
    drain_worker_events(runtime.events, runtime.host, [time.monotonic(), {}, 0, None],
                        on_restart=runtime.server._handle_restart_in_supervisor)
    assert done.wait(5)
    thread.join(5)
    assert replies[0].startswith("Restart requested."), replies
    return event


def worker(runtime, monkeypatch):
    from tests.worker_pool_support import affirm_ready

    def forbid_signal(*args, **kwargs):
        pytest.fail("fixture workers must never reach physical process termination")

    monkeypatch.setattr("supervisor.worker_pool_lifecycle.kill_worker_tree", forbid_signal)
    monkeypatch.setattr(runtime.workers, "kill_worker_tree", forbid_signal)
    delivered = []
    slot = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None,
        in_q=SimpleNamespace(put=lambda task: delivered.append(copy.deepcopy(task)))))
    monkeypatch.setattr(runtime.workers, "WORKERS", {0: slot})
    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(1))
    return slot, delivered


def request(runtime):
    from ouroboros.tools.control_runtime import _request_restart

    replies = []
    done = threading.Event()

    def call():
        try:
            replies.append(_request_restart(runtime.ctx, "finish first"))
        finally:
            done.set()

    thread = threading.Thread(target=call)
    thread.start()
    return replies, done, thread
