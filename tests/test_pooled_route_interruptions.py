"""Synthetic pooled workers. Only the dispatch and accounting store are real."""
import json
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import platform_layer as platform, process_identity, tool_custody, usage_accounting as ua, usage_store
from supervisor import queue, task_lifecycle, task_reaper, worker_health, worker_pool_lifecycle, workers
from tests._usage_store_testing import ledger_rows, root as root
from tests.test_route_interruptions import _ask, _live_wait


_FORCED_EXIT = 1 if platform.IS_WINDOWS else -9


class Observed(Exception):
    """End a synthetic stop before any further lifecycle work."""


def _done(*args, **kwargs):
    raise Observed


def _birth(pid):
    return f"darwin-start:{pid}.000001"


def _send(root, monkeypatch, pid=202, *, task="child", birth=None, vision=True):
    """Use the API child entry without a Stop reader, clock, operation or checkpoint."""
    from ouroboros import llm
    from ouroboros.tools import vision_process

    attempt = ua.reserve_attempt(replace(_ask(root), task_id=task))

    def dispatch():
        ua.mark_dispatched(attempt, local_answer_owner_pid=pid, task_receiver=False)
        return "", {}

    with monkeypatch.context() as patch:
        local = Mock(wraps=os, getpid=lambda: pid)
        patch.setattr(tool_custody, "os", local)
        patch.setattr(ua, "os", local)
        patch.setattr(tool_custody, "_OWNER_PROOF", {})
        patch.setattr(process_identity, "process_kernel_birth", lambda _: birth or _birth(pid))
        if vision:
            patch.setattr(llm, "LLMClient", lambda: SimpleNamespace(vision_query=dispatch))
            payload = root / "payload.json"
            payload.write_text(json.dumps({"_receipt_id": "test", "_subscription": False,
                "_usage_scope": {"drive_root": str(root), "task_id": task, "root_task_id": "dominant"}}))
            vision_process.child_main(str(payload))
            assert not (root / "receipt.json").exists()
        else:
            dispatch()
    row = next(row for row in ledger_rows(root) if row["attempt_id"] == attempt.attempt_id)
    assert (row["state"], row.get("local_answer_owner_pid")) == ("dispatched", pid)
    assert bool(row["local_answer_owner_proof"].get("vision_child")) == vision
    return attempt


@pytest.fixture
def pool(root, monkeypatch):
    host, worker, meta, _ = _live_wait(root, monkeypatch)
    host.main = {key: meta.pop(key) for key in ("active_llm_call", "context_attempt")}
    proc = worker.proc
    proc.join = lambda **_: None
    host.proc, host.meta = proc, meta
    host.targets, host.denied, host.asked = [202, proc.pid], set(), []
    host.exitcode = _FORCED_EXIT
    monkeypatch.setattr(workers, "RUNNING", host.RUNNING)
    monkeypatch.setattr(workers, "PENDING", host.PENDING)
    # Simulate the tree and signals, leaving real dispatch locks on the host OS.
    monkeypatch.setattr(platform, "IS_LINUX", False)  # synthetic numbers, no kernel handles
    monkeypatch.setattr(platform, "_tree_kill_targets", lambda *_: (host.targets, set()))
    monkeypatch.setattr(platform, "process_start_time", _birth)
    monkeypatch.setattr(process_identity, "observe_process", lambda pid: (_birth(pid), True))
    monkeypatch.setattr(worker_health, "observe_process", lambda pid: (None, False))

    def signal(pid):
        host.asked.append(pid)
        if pid == proc.pid:
            proc.exitcode = host.exitcode
        return pid not in host.denied

    def stop(*args, **kwargs):
        if proc.is_alive():
            platform.kill_measured_tree(proc.pid, _birth(proc.pid))
        return True

    monkeypatch.setattr(platform, "force_kill_pid", signal)
    monkeypatch.setattr(worker_pool_lifecycle, "kill_worker_tree", stop)
    monkeypatch.setattr(worker_pool_lifecycle, "remember_launch_groups", lambda *_: None)
    monkeypatch.setattr(task_lifecycle, "_reconcile_dead_review_owner", _done)
    monkeypatch.setattr(workers, "_reconcile_confirmed_dead_review_owner", _done)
    host.kill_workers = stop
    return host


def _deadline(pool, rail="deadline_reached"):
    with pytest.raises(Observed):
        task_reaper.reap_timed_out_task(dict(worker_id=7, task_id="child", task=pool.meta["task"],
                                            proc=pool.proc, meta=pool.meta, **{rail: True}))


def _causes(root):
    return {r["attempt_id"]: r["interruption_cause"] for r in ledger_rows(root) if "interruption_cause" in r}


@pytest.mark.parametrize("exitcode,delivered", [
    (-11, True), (-15, True), (0, True), (255, True),
    pytest.param(_FORCED_EXIT, False, id="-9-False"),  # keep the existing CI recheck ID on both hosts
])
def test_deadline_needs_its_own_signal_and_matching_exit(root, pool, exitcode, delivered):
    pool.meta.update(pool.main)
    pool.exitcode = exitcode
    if not delivered:
        pool.denied.add(pool.proc.pid)

    _deadline(pool)
    assert not _causes(root)


@pytest.mark.parametrize("outcome", ["update", "refused", "survivor", "service", "assisted", "other",
                                     "failed_smoke", "other_apply", "failed_snapshot"])
def test_update_must_reach_its_own_restart(root, monkeypatch, pool, outcome):
    from ouroboros import server_restart
    from ouroboros.delegate_recovery import PLANNED_RESTART_TRANSACTION_ENV
    from ouroboros.gateway import control
    from supervisor import restart_retention as retention, update_merge, update_quiz_turn

    send = _send(root, monkeypatch)
    monkeypatch.setattr("supervisor.git_ops.DRIVE_ROOT", pool.DRIVE_ROOT)
    monkeypatch.setattr(control, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(control.update_progress, "advance", lambda *_: None)
    monkeypatch.setattr(retention, "_update_returns", {})
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    monkeypatch.setattr(workers, "_repo_writer_return_id", "")
    monkeypatch.setattr(workers, "_repo_writer_boot_quiz_proof", None)
    monkeypatch.setattr(workers, "drain_repo_writers", list)
    monkeypatch.setattr(workers, "direct_chat_turns", list)
    monkeypatch.setattr("ouroboros.owner_wait.prepare_owner_wait_handoffs", lambda *_: set())
    monkeypatch.setattr("ouroboros.delegate_recovery.prepare_planned_restart_handoffs", lambda *a, **kw: set())
    monkeypatch.setattr(queue, "name_queue_returns", lambda *a, **kw: [])
    monkeypatch.setattr(retention, "prepare_restart_returns", lambda *a, **kw: {"child"})
    monkeypatch.setattr(retention, "name_late_returns", lambda *_: None)
    monkeypatch.setattr("ouroboros.tools.services.kill_all_services", lambda *a, **kw: [])
    monkeypatch.setattr("ouroboros.process_custody.quiesce_custodied_services",
                        lambda *_: (False, ["blocked"]) if outcome == "service" else (True, []))

    def stop(**kwargs):
        pool.kill_workers()
        pool.RUNNING.clear()  # Restart will no longer find either the task or its original worker
        workers.WORKERS.clear()
        return ["worker:survivor"] if outcome == "survivor" else []

    monkeypatch.setattr(workers, "kill_workers_for_update", stop)
    blocked = control._stop_repo_writers("smart")
    assert pool.asked == [202, 101] and not _causes(root)
    if outcome in {"survivor", "service"}:
        assert blocked and "interrupted_calls" not in retention._update_returns
        return
    assert not blocked
    if outcome in {"update", "refused"}:
        monkeypatch.delenv(PLANNED_RESTART_TRANSACTION_ENV, raising=False)
        monkeypatch.setattr(control, "_request_restart", lambda _: outcome == "update")
        response = control._restart_response(None, strategy="auto_merge", plan={})
        assert json.loads(response.body)["status"] == ("ok" if outcome == "update" else "restart_required")
    else:
        tx = {"phase": "pending_boot_smoke", "attempt_id": "test", "merge_commit": "test", "task_id": "resolver",
              "pre_restart_smoke": "failed" if outcome == "failed_smoke" else "passed"}
        gate = update_merge.assisted_writer_gate_reason(tx)
        workers.handoff_repo_writer_admission(gate if outcome != "other_apply" else "other", replacing="managed_update:smart")
        monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", tx))
        monkeypatch.setattr(update_quiz_turn, "checkout_reads_quiz_interval", lambda *_: False)
        monkeypatch.setattr(server_restart, "agent_restart_snapshot", lambda: {
            "status": "ready", "request_id": "request", "task_id": "unrelated" if outcome == "other" else "resolver"})
        monkeypatch.setattr(queue, "publish_queue_snapshot", lambda **kw: outcome != "failed_snapshot")
        server = SimpleNamespace(_begin_task_teardown=lambda **_: ("cancelled", ""), _managed_update_pending_kwargs=dict)
        pool.update_state = lambda *_: None
        if outcome == "failed_snapshot":
            with pytest.raises(OSError, match="queue snapshot"):
                server_restart._finish_supervisor_restart(server, pool)
        else:
            server_restart._finish_supervisor_restart(server, pool)
    expected = {send.attempt_id: "app_restart"} if outcome in {"update", "assisted"} else {}
    assert _causes(root) == expected


def test_crash_between_live_snapshot_and_kill_is_unknown(root, monkeypatch, pool):
    pool.meta.update(pool.main)
    _send(root, monkeypatch)
    monkeypatch.setattr(worker_pool_lifecycle, "remember_launch_groups", lambda *_: setattr(pool.proc, "exitcode", -11))
    _deadline(pool)
    assert pool.asked == [] and not _causes(root)


@pytest.mark.parametrize("door", ["stop", "deadline_reached", "ceiling_reached", "owner_restart"])
def test_only_the_owned_vision_send_is_interrupted(root, monkeypatch, pool, door):
    send = _send(root, monkeypatch)
    _send(root, monkeypatch, 202, birth=_birth(999))  # reused PID
    _send(root, monkeypatch, 203, vision=False)  # a different tool in the tree
    _send(root, monkeypatch, 204, task="other")
    _send(root, monkeypatch, 205)  # same task and payer, outside this worker's tree
    pool.targets[1:1] = [203, 204]
    original = usage_store.Txn.attempt_rows
    reads = []

    def read(txn, where, params, *, index):
        assert not queue._queue_lock._is_owned() and pool.proc.exitcode == _FORCED_EXIT
        plan = txn.conn.execute(f"EXPLAIN QUERY PLAN SELECT seq FROM attempts INDEXED BY {index} WHERE {where}", params)
        reads.append([r[3] for r in plan])
        return original(txn, where, params, index=index)

    with monkeypatch.context() as patch:
        patch.setattr(usage_store.Txn, "attempt_rows", read)
        if door == "stop":
            with pytest.raises(Observed):
                task_lifecycle._finish_captured_running("child", workers.WORKERS[7], pool.meta, intent={"source": "http_single"})
        elif door == "owner_restart":
            _owner_restart(pool, patch)
        else:
            _deadline(pool, door)
    assert len(reads) == 1 and any("SEARCH attempts USING INDEX attempts_open" in line for line in reads[0])
    cause = {"stop": "cancelled", "owner_restart": "app_restart"}.get(door, "host_timeout")
    assert _causes(root) == {send.attempt_id: cause}
    assert all(r["state"] == "dispatched" for r in ledger_rows(root))
    assert not (pool.DRIVE_ROOT / usage_store.STORE_REL).exists()


def _owner_restart(pool, patch):
    from ouroboros import server_restart as restart

    patch.setattr(restart, "DATA_DIR", pool.DRIVE_ROOT)
    patch.setattr(restart, "_OWNER_STOP_BEGAN", Mock())
    patch.setattr(restart, "_LAST_RETURNING", set())
    patch.setattr(restart, "_LAST_RETURN_TX", {})
    patch.setattr(restart, "_prepare_owner_restart_returns", lambda *_: (set(), set()))
    patch.setattr(restart, "_owned_live_task_ids", lambda *a, **kw: [])
    patch.setattr(restart, "_managed_update_pending_kwargs", dict)
    patch.setattr("supervisor.restart_retention.census_without_saved_pauses", lambda *_: [])
    patch.setattr("ouroboros.owned_shutdown.begin_owned_stop", lambda *a, **kw: None)
    patch.setattr("ouroboros.owned_shutdown.stop_owned_work", _done)
    patch.setattr(restart, "end_task_runs", _done)
    with pytest.raises(Observed):
        restart._stop_owned_work(pool)


@pytest.mark.parametrize("gap", ["refused", "zombie", "dead_worker", "unknown", "alive", "ambiguous", "reply"])
def test_no_child_label_without_a_unique_interrupted_wait(root, monkeypatch, pool, gap):
    send = _send(root, monkeypatch)
    if gap == "refused":
        pool.denied.add(202)
    elif gap in {"zombie", "dead_worker"}:
        dead = 202 if gap == "zombie" else pool.proc.pid
        monkeypatch.setattr(process_identity, "observe_process", lambda pid: (_birth(pid), pid != dead))
    elif gap in {"unknown", "alive"}:
        monkeypatch.setattr(worker_health, "observe_process", lambda pid: (_birth(pid), True if gap == "alive" else None))
    elif gap == "ambiguous":
        _send(root, monkeypatch)
    else:
        ua.settle_attempt(send, cost_usd=.12, cost_final=True)
    _deadline(pool)
    assert not _causes(root)
