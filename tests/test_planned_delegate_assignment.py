"""Planned delegated restart through cleanup, snapshot, assignment and adoption.

Only process, gateway and Win32 observations are doubles. Queue admission,
custody, transaction proof, cleanup, restore and worker assignment are real.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody, delegate_recovery as recovery
from ouroboros.delegate_restart_records import active_path
from ouroboros.subagent_work_order import work_order_fingerprint
from ouroboros.task_results import load_task_result
from ouroboros.utils import atomic_write_json
from supervisor import queue, workers
from tests.test_available_subagents_runtime import _session_row, _settings, _snapshot
from tests.test_owner_wait_restart import InertProcess, kill_inert, windows_successor
from tests.test_project_hold_recovery import accepted, worker
from tests.test_swarm_host_admission import host  # noqa: F401
from tests.test_windows_restart_proof import Gateway
from tests.test_pending_deadline_continuations import expiry  # noqa: F401
from tests.worker_pool_support import affirm_ready



@pytest.fixture
def prepared(host, tmp_path, monkeypatch, request):  # noqa: F811
    import ouroboros.claudexor_daemon as daemon

    options = request.param if isinstance(request.param, tuple) else (request.param, False)
    scoped, timed = options[:2]
    saved = len(options) > 2 and options[2] in {"saved", "saved_unreadable"}
    if timed:
        from datetime import datetime, timezone
        import time

        enqueue = queue.enqueue_task
        deadline = datetime.fromtimestamp(time.time() + 600, timezone.utc).isoformat()
        timed_enqueue = lambda row, **kwargs: enqueue({**row, "deadline_at": deadline}, **kwargs)
        monkeypatch.setattr(queue, "enqueue_task", timed_enqueue)
        monkeypatch.setattr(host.ctx, "enqueue_task", timed_enqueue)
    task = (accepted(host, tmp_path, tid="child1") if scoped else queue.enqueue_task({
        "id": "child1", "type": "task", "chat_id": 1, "text": "Continue the saved work", "depth": 0,
        "workspace_root": str(tmp_path), "drive_root": str(host.root),
    }))
    if timed:
        assert task["deadline_at"] == deadline
    task["configured_subagent"] = _snapshot(_settings(_session_row()), "session-builder")
    if saved:
        from ouroboros.contracts.task_contract import build_task_contract
        from ouroboros.tools.control_delegation import stamp_depth_provenance

        task["delegation_role"] = "subagent"
        task["parent_cognitive_route"] = {"model": "same-model", "effort": "high"}
        # This is a newly admitted child, not a legacy row lacking depth authority.
        contract = build_task_contract(task)
        contract["delegation_budget"]["depth_remaining"] = 3
        task["task_contract"], _ = stamp_depth_provenance(
            contract, attempted_depth=task["depth"], max_depth=3)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert len(sent) == 1 and not host.pending
    task = host.running["child1"]["task"]
    from ouroboros.agent import OuroborosAgent

    if saved:
        from ouroboros import subagents
        from ouroboros.agent_dispatch import resolve_dispatch_axes

        # A real first worker resolves its profile before starting the leaf and
        # recording the authority fingerprint; restore must compare that binding.
        with monkeypatch.context() as first_dispatch:
            first_dispatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())
            first_dispatch.setattr(subagents, "route_health", lambda *_a, **_kw: ("", ""))
            assert resolve_dispatch_axes(task).executor == "harness"
    OuroborosAgent._persist_running_record(SimpleNamespace(env=SimpleNamespace(drive_root=host.root)), task)
    assert task["admitted_dispatch"] == "possible"
    assert load_task_result(host.root, "child1")["admitted_dispatch"] == "possible"
    from ouroboros.contracts.task_contract import build_task_contract
    initial_authority = build_task_contract(task)
    process = InertProcess()
    from supervisor import worker_pool_lifecycle
    for module in (workers, worker_pool_lifecycle):  # an inert handle's fake PID reaches no OS process
        monkeypatch.setattr(module, "kill_worker_tree", kill_inert)
    monkeypatch.setattr(workers, "WORKERS", {
        0: workers.Worker(0, process, SimpleNamespace(), busy_task_id="child1", active_capacity=False),
    })
    monkeypatch.setattr(custody, "_CUSTODY", {})
    snapshot = task["configured_subagent"]
    custody.record_started(host.root, custody.RunCustody(
        run_id="run-1", task_id="child1", route_id="codex", selected_subagent_id="session-builder",
        config_fingerprint=snapshot["config_fingerprint"],
        authority_fingerprint=recovery.authority_fingerprint_from_task(task),
        work_order_fingerprint=work_order_fingerprint(task),
    ))
    atomic_write_json(host.root / "state/delegate_supervision/child1.json", {
        "schema": 1, "run_id": "run-1", "status": "sleeping", "journal_cursor": 7,
    })
    if saved:
        from tests.test_working_checkpoint import _saved_working_state

        _saved_working_state(host.root, monkeypatch, "child1")
    if len(options) > 2 and options[2] == "resumed":
        from ouroboros.budget_pause import STATE_RESUMED, set_budget_pause

        # The loop has consumed its explicit Resume and is now supervising run-1.
        grant = {"grant_id": "spent-resume", "authority": "explicit_resume", "generation": 1,
                 "consumed_at": "2026-10-20T00:00:00Z", "selected_by": "owner"}
        source = {"path": "saved-source", "sha256": "a" * 64}
        set_budget_pause(host.root, "child1", {"state": STATE_RESUMED, "pause_id": "prior-pause",
            "source_ref": source, "grant": grant, "task_attempt": 1, "resume_generation": 1})
        task["_budget_pause_resume"] = {"pause_id": "prior-pause", "grant_id": "spent-resume",
            "source_ref": source, "authority": "explicit_resume", "grant_generation": 1,
            "pause": {"exact_continuation": True, "checkpoint": {"pause_id": "prior-pause"}}}
    selected = recovery.prepare_planned_restart_handoffs(host.root, host.running)
    assert selected == {"child1"}
    handoff = recovery._read(host.root, "child1")
    if saved:
        from supervisor.restart_retention import prepare_restart_returns

        assert prepare_restart_returns(host.root, host.running, host.pending,
            transaction_id=handoff["restart_transaction_id"]) == {"child1"}
        if options[2] == "saved_unreadable":
            from ouroboros.working_checkpoint import checkpoint_path

            checkpoint_path(host.root, "child1", task["_attempt"]).write_text("{unreadable", encoding="utf-8")
    assert workers.kill_workers(
        terminal_status="cancelled", result_reason="Planned self-restart", preserve_pending=True,
        preserve_running_task_ids=selected, reconcile_delegate_custody=False, archive_service_logs=False,
    )
    assert not process.is_alive() and not host.running
    cleanups = [json.loads(line) for line in (host.root / "logs/supervisor.jsonl").read_text().splitlines()
                if json.loads(line).get("type") == "zombie_prevention_cleanup"]
    assert cleanups[-1]["preserved_successors"] == ["child1"]
    assert host.pending[0]["_attempt"] == handoff["new_attempt"]
    if len(options) > 2 and options[2] == "resumed":
        assert host.pending[0]["_budget_pause_resume"]["grant_id"] == "spent-resume"
        assert workers.kill_workers(terminal_status="cancelled", result_reason="Second stop door",
                                    reconcile_delegate_custody=False, archive_service_logs=False)
        assert len(host.pending) == 1
    assert queue.persist_queue_snapshot()
    monkeypatch.setattr(recovery.os, "getpid", lambda: handoff["supervisor_pid"] + 100_000)
    monkeypatch.setattr(recovery, "IS_WINDOWS", True)
    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())
    monkeypatch.setenv(recovery.PLANNED_RESTART_TRANSACTION_ENV, handoff["restart_transaction_id"])
    windows_successor(monkeypatch, host.root, handoff["restart_transaction_id"])
    return SimpleNamespace(host=host, task=task, handoff=handoff, initial_authority=initial_authority)


def restore(case, *, adopt_before_restore=False):
    recovery.receive_restart_return(case.host.root)
    if adopt_before_restore:
        assert recovery.pre_adopt_planned_handoffs(case.host.root, case.host.pending) == {"child1"}
    case.host.pending.clear()
    assert queue.restore_pending_from_snapshot() == 1
    assert case.host.pending[0]["_project_admission_restore_hold"]


@pytest.mark.parametrize("prepared", [False, True, (False, False, "resumed"), (True, False, "resumed")],
                         indirect=True, ids=["unscoped", "project", "resumed-unscoped", "resumed-project"])
@pytest.mark.parametrize("adopt_before_restore", [False, True], ids=["startup-order", "pre-adopted-snapshot"])
def test_exact_planned_handoff_reaches_worker_once(prepared, monkeypatch, adopt_before_restore):
    import multiprocessing

    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.subagent_bootstrap import _adopt_recovery_handoff
    from ouroboros.tools.registry import ToolContext
    import ouroboros.tools.delegate as delegate

    case = prepared
    assert "_working_recovery" not in case.host.pending[0], "no saved cognition keeps the existing handoff path"
    restore(case, adopt_before_restore=adopt_before_restore)
    if not adopt_before_restore:
        assert recovery.pre_adopt_planned_handoffs(case.host.root, case.host.pending) == {"child1"}
    sent = worker(case.host, monkeypatch)
    workers.assign_tasks()
    assert len(sent) == 1, [row.get("_project_admission_restore_hold") for row in case.host.pending]
    workers.assign_tasks()
    assert len(sent) == 1 and not case.host.pending
    task = sent[0]
    assert task["_attempt"] == case.handoff["new_attempt"]
    assert task["configured_subagent"] == case.task["configured_subagent"]
    assert task["workspace_root"] == case.task["workspace_root"]
    # A separate server cannot adopt this run. A worker inherits its own server's generation and parent PID.
    receiver_pid = recovery.os.getpid()
    monkeypatch.setattr(recovery.os, "getpid", lambda: case.handoff["supervisor_pid"] + 200_000)
    assert not recovery.planned_handoff_resume_allowed(case.host.root, task)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: SimpleNamespace(pid=receiver_pid))
    monkeypatch.setattr(delegate, "exact_start", lambda *_a, **_k: pytest.fail("must adopt, never start another run"))
    ctx = ToolContext(repo_dir=case.host.root, drive_root=case.host.root, task_id="child1",
                      task_metadata={"drive_root": str(case.host.root)},
                      task_constraint=normalize_task_constraint(task.get("task_constraint")),
                      task_contract=task.get("task_contract"))
    result = json.loads(_adopt_recovery_handoff(ctx, task))
    assert result["status"] == "configured_session_started"
    assert result["recovery"]["status"] == "adopted" and result["run_id"] == "run-1"
    assert recovery._read(case.host.root, "child1")["status"] == "adopted"


@pytest.mark.parametrize("prepared", [True], indirect=True)
@pytest.mark.parametrize("fault", ["read", "false-miss", "write", "malformed"])
def test_boot_retries_the_selected_delegate_file_before_assignment(prepared, monkeypatch, fault):
    from pathlib import Path
    from unittest.mock import Mock

    from ouroboros.server_boot import restore_delegated_work

    case, root = prepared, prepared.host.root
    restore(case)
    path, old = (recovery._path(root, tid) for tid in ("child1", "unrelated-old"))
    old.write_text("{}")
    if fault == "malformed":
        path.write_text("{malformed")
    read, glob, publish = Path.read_text, Path.glob, recovery.atomic_write_json
    attempts, waits = [], []

    def read_record(p, *args, **kwargs):
        if p == old:
            raise PermissionError("old file remains unavailable")
        if p == path and fault in {"read", "false-miss"}:
            attempts.append("read")
            if len(attempts) == 1:
                if fault == "false-miss":
                    raise FileNotFoundError("the file is still there")
                raise PermissionError("the selected file is temporarily unavailable")
        return read(p, *args, **kwargs)

    def blocked_listing(p, *args, **kwargs):
        if p == path.parent and fault == "write":
            raise PermissionError("can open named files, but cannot list the directory")
        return glob(p, *args, **kwargs)

    def publish_record(p, *args, **kwargs):
        if p == path and fault == "write":
            attempts.append("write")
            if len(attempts) == 1:
                raise PermissionError("the selected file cannot be published yet")
        return publish(p, *args, **kwargs)

    def wait(code, detail):
        waits.append(code)
        assert attempts == ["write" if fault == "write" else "read"]
        assert not case.host.running
        return True

    with monkeypatch.context() as failure:
        failure.setattr(custody, "reconcile_task_runs", lambda *_a, **_kw: pytest.fail("boot retries no custody effects"))
        failure.setattr(Path, "read_text", read_record)
        failure.setattr(Path, "glob", blocked_listing)
        failure.setattr(recovery, "atomic_write_json", publish_record)
        restore_delegated_work(root, case.host.pending, Mock(side_effect=wait), lambda: False)
    sent = worker(case.host, monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    if fault == "malformed":
        assert not waits and not sent and path.read_text() == "{malformed"
    else:
        assert waits == ["restart_record"] and len(attempts) == 2
        assert [row["id"] for row in sent] == ["child1"]
        assert recovery._read(root, "child1")["status"] == "pre_adopted"


@pytest.mark.parametrize("prepared", [False, True], indirect=True)
@pytest.mark.parametrize("reason", ["stale_queue_row_grant_consumed", "stale_resume_grant_superseded"])
@pytest.mark.parametrize("basis", ["valid", "foreign", "unreadable"])
def test_legacy_spent_hold_is_redecided_on_first_restore(prepared, monkeypatch, reason, basis):
    from supervisor.events_budget import hold_budget_row
    from ouroboros.work_stop import continuation_refusal

    case = prepared
    task = case.host.pending[0]
    hold_budget_row(task, reason=reason, extra={"pause_id": "prior-pause", "grant_id": "spent-resume"})
    assert continuation_refusal(task)["grant_state"] in {"consumed", "superseded"}
    assert "_budget_pause_resume" not in task and "_budget_pause_consumed" not in task
    path = recovery._path(case.host.root, "child1")
    if basis == "foreign":
        row = recovery._read(case.host.root, "child1")
        row["new_attempt"] += 1
        atomic_write_json(path, row)
    elif basis == "unreadable":
        path.write_text("{torn", encoding="utf-8")
    assert queue.persist_queue_snapshot()
    recovery.receive_restart_return(case.host.root)
    case.host.pending.clear()
    count = queue.restore_pending_from_snapshot()
    if basis == "foreign":
        assert count == 0 and not case.host.pending
        from ouroboros.cancel_intents import has_active_intent
        assert has_active_intent(case.host.root, "child1")
        return
    assert count == 1
    if basis == "unreadable":
        assert continuation_refusal(case.host.pending[0])["reason"] == reason
        return
    assert not continuation_refusal(case.host.pending[0])
    assert recovery.pre_adopt_planned_handoffs(case.host.root, case.host.pending) == {"child1"}
    sent = worker(case.host, monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    assert len(sent) == 1 and sent[0]["_attempt"] == case.handoff["new_attempt"]
    assert custody.open_runs(case.host.root)[0].run_id == "run-1"


@pytest.mark.parametrize("prepared", [False, True], indirect=True, ids=["unscoped", "project"])
@pytest.mark.parametrize("fault", ["bad_proof", "ordinary_restart", "panic"])
def test_unproven_or_owner_stopped_restart_never_assigns(prepared, monkeypatch, fault):
    case = prepared
    if fault == "bad_proof":
        windows_successor(monkeypatch, case.host.root, case.handoff["restart_transaction_id"], binding={})
    elif fault == "ordinary_restart":
        # A new manual Restart supersedes the plan through its own transaction;
        # an unbound old flag cannot rename an already prepared update.
        recovery.prepare_owner_restart(case.host.root)
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "successor")
    else:
        (case.host.root / "state/panic_stop.flag").write_text("panic", encoding="utf-8")
    restore(case)
    if fault == "panic":
        from ouroboros.work_stop import current_stop
        assert current_stop(case.host.pending[0])["door"] == "panic"
        assert current_stop(case.host.pending[0])["cause"] == "panic"
        assert current_stop(case.host.pending[0])["release"] == "owner"
        # The installation input is no longer needed by the adoption decision.
        (case.host.root / "state/panic_stop.flag").unlink()
        assert queue.resume_budget_paused_task(case.host.pending[0]["id"])["error"] == "panic_requires_owner_resume"
        assert current_stop(case.host.pending[0])["release"] == "owner"
    assert recovery.pre_adopt_planned_handoffs(case.host.root, case.host.pending) == set()
    sent = worker(case.host, monkeypatch)
    workers.assign_tasks()
    assert not sent and not case.host.running


@pytest.mark.parametrize("prepared", [False, True], indirect=True, ids=["unscoped", "project"])
@pytest.mark.parametrize("fault", [
    "reserved", "adopted", "vetoed", "worker_crash", "wrong_task", "wrong_attempt", "authority",
    "actor", "config", "work_order", "tx_missing", "tx_unreadable", "tx_prepared", "tx_identity",
    "tx_parent", "tx_exit", "tx_membership", "owner_restart", "panic", "owner_hold", "budget", "acceptance",
])
def test_assignment_rechecks_exact_pre_adoption_and_independent_fences(prepared, monkeypatch, fault):
    case = prepared
    restore(case)
    assert recovery.pre_adopt_planned_handoffs(case.host.root, case.host.pending) == {"child1"}
    row = recovery._read(case.host.root, "child1")
    task = case.host.pending[0]
    transaction_id = row["restart_transaction_id"]
    if fault in {"reserved", "adopted", "vetoed"}:
        row["status"] = fault
    elif fault == "worker_crash":
        row["cause"] = recovery.CAUSE_WORKER_CRASH
    elif fault == "wrong_task":
        row["task_id"] = "another-task"
    elif fault == "wrong_attempt":
        row["new_attempt"] += 1
    elif fault in {"authority", "actor", "config", "work_order"}:
        key = {"authority": "authority_fingerprint", "actor": "selected_subagent_id",
               "config": "config_fingerprint", "work_order": "work_order_fingerprint"}[fault]
        row["holders"][0][key] = "changed"
    elif fault.startswith("tx_"):
        transaction = recovery._read_restart_transaction(case.host.root, transaction_id)
        path = recovery._restart_transaction_path(case.host.root, transaction_id)
        if fault == "tx_missing":
            path.unlink()
        elif fault == "tx_unreadable":
            path.write_text("{torn", encoding="utf-8")
        else:
            key, value = {"tx_prepared": ("status", "prepared"), "tx_identity": ("transaction_id", "another"),
                          "tx_parent": ("supervisor_pid", -1), "tx_exit": ("exit_code", 99),
                          "tx_membership": (
                              "applied_task_ids" if "applied_task_ids" in transaction else "task_ids", []
                          )}[fault]
            if fault == "tx_membership":
                assert "child1" in transaction[key]
            transaction[key] = value
            atomic_write_json(path, transaction)
    elif fault == "owner_restart":
        from tests._work_stop_helpers import live_restart
        live_restart(case.host.root, monkeypatch)
    elif fault == "panic":
        from ouroboros.work_stop import stop_record
        task["_budget_pause_hold"] = stop_record("panic_hold", held_at="test")
    elif fault == "owner_hold":
        task["_owner_hold"] = {"reason": "owner"}
    elif fault == "budget":
        task["_budget_pause"] = {"reason": "budget"}
    elif fault == "acceptance":
        queue.ACCEPTANCE_FENCES[str(task.get("root_task_id") or "")] = {"status": "active"}
    atomic_write_json(recovery._path(case.host.root, "child1"), row)
    if fault in {"owner_hold", "budget", "acceptance"}:
        assert recovery.planned_handoff_resume_allowed(case.host.root, task)
    sent = worker(case.host, monkeypatch)
    workers.assign_tasks()
    assert not sent and not case.host.running
    assert len(case.host.pending) == 1


# --- one planned restart transaction carrying every returning kind --------------------------


@pytest.mark.parametrize("prepared", [(False, True), (True, True)], indirect=True,
                         ids=["unscoped", "project"])
@pytest.mark.parametrize("entry", ["tick", "assignment"])
def test_held_planned_handoff_expires_without_dispatch(prepared, expiry, monkeypatch, entry):  # noqa: F811
    """The deadline is part of admission authority, not edited after the handoff was prepared."""
    case = prepared
    restore(case, adopt_before_restore=True)
    task = case.host.pending[0]
    assert task["admitted_dispatch"] == "possible" and recovery.planned_handoff_resume_allowed(case.host.root, task)
    now = queue._task_deadline_ts(task) + 1
    monkeypatch.setattr("time.time", lambda: now)
    sent = worker(case.host, monkeypatch)
    # Keep the real terminal event/outbox path visible after installing the worker double.
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=expiry.frames.append))
    queue.enforce_task_timeouts() if entry == "tick" else workers.assign_tasks()
    workers.assign_tasks()
    expiry.reap()
    assert not sent and not queue.PENDING and not queue.RUNNING and not case.host.attempts
    assert load_task_result(case.host.root, "child1")["reason_code"] == "deadline"
    assert [e["status"] for e in expiry.frames if e.get("type") == "task_done"] == ["failed"]


@pytest.mark.parametrize("prepared", [(True, True)], indirect=True, ids=["project"])
@pytest.mark.parametrize("fault", ["transaction", "handoff", "pause", "governing"])
def test_held_planned_expiry_keeps_unproven_authority(prepared, expiry, monkeypatch, fault):  # noqa: F811
    case = prepared
    restore(case, adopt_before_restore=True)
    task = case.host.pending[0]
    now = queue._task_deadline_ts(task) + 1
    monkeypatch.setattr("time.time", lambda: now)
    if fault == "transaction":
        recovery._restart_transaction_path(case.host.root, case.handoff["restart_transaction_id"]).write_text("{torn")
    elif fault == "handoff":
        recovery._path(case.host.root, "child1").write_text("{torn")
    elif fault == "pause":
        task["_owner_hold"] = {"reason": "owner"}
    else:
        task["_working_recovery"] = {"source_task_id": "child1", "from_attempt": 0, "cause": "restart"}
        assert recovery.planned_handoff_resume_allowed(case.host.root, task)
    sent = worker(case.host, monkeypatch)
    queue.enforce_task_timeouts()
    workers.assign_tasks()
    expiry.reap()
    assert not sent and not case.host.attempts and queue.PENDING == [task]
    assert load_task_result(case.host.root, "child1").get("reason_code") != "deadline"


def _expire_held(case, expiry, monkeypatch, entry="tick"):  # noqa: F811
    """Elapse the admitted deadline, run one entry, assignment and the reaper; return puts and task_done frames."""
    now = queue._task_deadline_ts(case.host.pending[0]) + 1
    monkeypatch.setattr("time.time", lambda: now)
    sent = worker(case.host, monkeypatch)
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=expiry.frames.append))
    queue.enforce_task_timeouts() if entry == "tick" else workers.assign_tasks()
    workers.assign_tasks()
    expiry.reap()
    assert load_task_result(case.host.root, "child1").get("reason_code") != "deadline"
    return sent, [(e.get("status"), e.get("reason_code")) for e in expiry.frames if e.get("type") == "task_done"]


@pytest.mark.parametrize("prepared", [(False, True), (True, True)], indirect=True, ids=["unscoped", "project"])
@pytest.mark.parametrize("entry", ["tick", "assignment"])
@pytest.mark.parametrize("producer", ["launch_claimed", "worker_started"])
def test_held_planned_expiry_needs_its_attempt_unclaimed(prepared, expiry, monkeypatch, entry,  # noqa: F811
                                                         producer):
    """The planned grant expires only its never-handed attempt: the launcher's pre-put stamp or
    the worker's own start record of that attempt keeps the existing custody."""
    from ouroboros.agent import OuroborosAgent
    from supervisor.task_admission import record_project_dispatch_possible

    case = prepared
    restore(case, adopt_before_restore=True)
    task = case.host.pending[0]
    if producer == "launch_claimed":
        assert record_project_dispatch_possible(task)
    else:
        OuroborosAgent._persist_running_record(SimpleNamespace(env=SimpleNamespace(drive_root=case.host.root)), task)
    assert recovery.planned_handoff_resume_allowed(case.host.root, task)
    sent, done = _expire_held(case, expiry, monkeypatch, entry)
    assert not sent and not done and not case.host.attempts and queue.PENDING == [task]
    assert task["_project_admission_restore_hold"]


@pytest.mark.parametrize("prepared", [(False, True), (True, True)], indirect=True, ids=["unscoped", "project"])
@pytest.mark.parametrize("entry", ["tick", "assignment"])
@pytest.mark.parametrize("carrier", ["working", "pause", "owner_wait"])
def test_expired_planned_grant_never_stands_in_for_a_carrier(prepared, expiry, monkeypatch, entry,  # noqa: F811
                                                              carrier):
    """Expiry judges the carrier the loop resumes, as dispatch does; an invalid one has no planned fallback."""
    case = prepared
    restore(case)
    assert recovery.pre_adopt_planned_handoffs(case.host.root, case.host.pending) == {"child1"}
    task = case.host.pending[0]
    task.update({
        "working": {"_working_recovery": {"source_task_id": "child1", "from_attempt": 0, "cause": "restart"}},
        "pause": {"_budget_pause_resume": {"pause_id": "p-old", "grant_id": "g-old"}},
        "owner_wait": {"_owner_wait_resume": {"wait_id": "w-old", "restart_transaction_id": "another"}},
    }[carrier])
    assert recovery.planned_handoff_resume_allowed(case.host.root, task)
    sent, done = _expire_held(case, expiry, monkeypatch, entry)
    assert not sent and not case.host.attempts and not queue.RUNNING
    if carrier != "owner_wait":
        assert not done and queue.PENDING == [task] and task["_project_admission_restore_hold"]
    else:  # a refused cold wait follows its own shutdown custody, never the deadline
        assert done in ([], [("cancelled", "cancelled")])


@pytest.mark.parametrize("prepared", [(False, True), (True, True)], indirect=True, ids=["unscoped", "project"])
@pytest.mark.parametrize("change", ["panic", "owner_restart", "stop", "vetoed"])
@pytest.mark.parametrize("during", [False, True], ids=["before-tick", "during-custody"])
def test_held_planned_expiry_rereads_controls_and_handoff(prepared, expiry, monkeypatch, change, during):  # noqa: F811
    """Panic, a no-resume restart, Stop or a vetoed handoff wins before marking or while custody runs off Q."""
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.work_stop import stop_record

    case = prepared
    root = case.host.root
    restore(case, adopt_before_restore=True)
    task = case.host.pending[0]

    def alter(*_a, **_k):
        if change == "panic":
            task["_budget_pause_hold"] = stop_record("panic_hold", held_at="test")
        elif change == "owner_restart":
            from tests._work_stop_helpers import live_restart
            live_restart(root, monkeypatch)
        elif change == "stop":
            request_cancel(root, "child1", source="test", reason="Stop the held planned task")
        else:
            recovery.veto_handoff(root, "child1", "test_veto")

    if during:
        monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", alter)
    else:
        alter()
    sent, done = _expire_held(case, expiry, monkeypatch)
    assert not sent and not done and not case.host.attempts and queue.PENDING == [task]
    assert bool(task.get("_terminalization_retry")) is (during or change == "stop")


@pytest.fixture
def composed(host, tmp_path, monkeypatch, request):  # noqa: F811
    """As server._perform_supervisor_restart: owner wait, planned delegate session, S1 saved work and queue.

    The Project-scoped configured session is held for Project verification at restore; the
    others ride the same transaction. The successor is a simulated Windows spawn.
    """
    import time

    import ouroboros.claudexor_daemon as daemon
    from ouroboros import owner_wait
    from ouroboros.agent import OuroborosAgent
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from supervisor import worker_pool_lifecycle
    from supervisor.restart_retention import prepare_restart_returns
    from tests.test_restart_retention import _queued
    from tests.test_restart_saved_work import _working_run

    task = accepted(host, tmp_path, tid="child1")
    task["configured_subagent"] = _snapshot(_settings(_session_row()), "session-builder")
    worker(host, monkeypatch)
    workers.assign_tasks()
    task = host.running["child1"]["task"]
    OuroborosAgent._persist_running_record(SimpleNamespace(env=SimpleNamespace(drive_root=host.root)), task)
    monkeypatch.setattr(custody, "_CUSTODY", {})
    snapshot = task["configured_subagent"]
    custody.record_started(host.root, custody.RunCustody(
        run_id="run-1", task_id="child1", route_id="codex", selected_subagent_id="session-builder",
        config_fingerprint=snapshot["config_fingerprint"],
        authority_fingerprint=recovery.authority_fingerprint_from_task(task),
        work_order_fingerprint=work_order_fingerprint(task),
    ))
    atomic_write_json(host.root / "state/delegate_supervision/child1.json", {
        "schema": 1, "run_id": "run-1", "status": "sleeping", "journal_cursor": 7,
    })
    # A native owner question parked mid-run.
    started = time.time() - 600
    asker = {"id": "asker", "type": "task", "chat_id": 1, "_attempt": 3, "text": "Ask, then continue.", "depth": 0}
    write_task_result(host.root, "asker", "running", total_rounds=7)
    ctx = SimpleNamespace(task_id="asker", task_attempt=3, drive_root=host.root, budget_drive_root=str(host.root),
                          task_started_at=started, _owner_wait_requested="quiz-a",
                          _owner_directives=[{"text": asker["text"]}], active_model="fixture-model",
                          active_effort="high", active_use_local=False, active_context_mode="max")
    wait = owner_wait.checkpoint_owner_wait(ctx, [{"role": "assistant", "content": "asked"}], {}, {}, 7, [], set())
    wait = owner_wait.set_owner_wait(host.root, "asker", {**wait, "state": "waiting"})
    host.running["asker"] = {"task": asker, "worker_id": 1, "attempt": 3, "started_at": started,
                             "last_heartbeat_at": time.time(), "owner_wait": wait}
    # S1 saved work and the formerly runnable queue.
    _working_run(host.root, workers, "saved-root")
    write_task_result(host.root, "queued", STATUS_SCHEDULED, chat_id=0)
    host.pending.append(_queued("queued", root_task_id="queued"))
    for module in (workers, worker_pool_lifecycle):  # an inert handle's fake PID reaches no OS process
        monkeypatch.setattr(module, "kill_worker_tree", kill_inert)
    monkeypatch.setattr(workers, "WORKERS", {
        wid: workers.Worker(wid, InertProcess(), SimpleNamespace(), busy_task_id=tid, active_capacity=False)
        for wid, tid in enumerate(("child1", "asker", "saved-root"))})
    transaction_id = "composed-restart"
    broken_wait = None
    if getattr(request, "param", None) == "unreadable-wait":
        from ouroboros.evidence_packs import handle_bytes

        child_ctx = SimpleNamespace(**{**vars(ctx), "task_id": "child1", "task_attempt": task["_attempt"]})
        broken_wait = owner_wait.checkpoint_owner_wait(child_ctx, [], {}, {}, 7, [], set())
        broken_wait = owner_wait.set_owner_wait(host.root, "child1", {**broken_wait, "state": "waiting"})
        assert owner_wait.read_actor_source_bytes(host.root, "child1", broken_wait["source_ref"])

        def unreadable(root, tid, rel_path, **kwargs):
            if (tid, rel_path) == ("child1", broken_wait["source_ref"]["path"]):
                raise OSError("the child's native checkpoint is temporarily unreadable")
            return handle_bytes(root, tid, rel_path, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr("ouroboros.evidence_packs.handle_bytes", unreadable)
            owner_waits = owner_wait.prepare_owner_wait_handoffs(host.root, host.running, transaction_id)
    else:
        owner_waits = owner_wait.prepare_owner_wait_handoffs(host.root, host.running, transaction_id)
    planned = recovery.prepare_planned_restart_handoffs(
        host.root, host.running, restart_transaction_id=transaction_id, additional_task_ids=owner_waits)
    assert owner_waits == {"asker"}
    assert planned == ({"asker"} if broken_wait else {"asker", "child1"})
    assert prepare_restart_returns(host.root, host.running, list(host.pending), transaction_id=transaction_id,
                                   owner_wait_ids=owner_waits) == {"saved-root"}
    assert workers.kill_workers(
        force=True, terminal_status="cancelled", result_reason="Planned self-restart", stop_source="server_shutdown",
        preserve_running_task_ids=planned, retain_saved_work=True, preserve_pending=True,
        reconcile_delegate_custody=False, archive_service_logs=False)
    assert queue.persist_queue_snapshot(reason="pre_restart_exit")
    parent_pid = recovery._read_restart_transaction(host.root, transaction_id)["supervisor_pid"]
    monkeypatch.setattr(recovery.os, "getpid", lambda: parent_pid + 100_000)  # the spawned successor
    monkeypatch.setattr(recovery, "IS_WINDOWS", True)
    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: Gateway())
    monkeypatch.setenv(recovery.PLANNED_RESTART_TRANSACTION_ENV, transaction_id)
    return SimpleNamespace(host=host, transaction_id=transaction_id, parent_pid=parent_pid, wait=wait,
                           broken_wait=broken_wait)


def _free_workers(host, monkeypatch, count=4):  # noqa: F811
    from supervisor import state

    sent = []
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=lambda _event: None))
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    monkeypatch.setattr(workers, "WORKERS", {wid: affirm_ready(SimpleNamespace(
        wid=wid, busy_task_id=None, reaping=False, in_q=SimpleNamespace(put=lambda row: sent.append(row) if row.get("type") != "worker_quiescence" else None))) for wid in range(count)})
    return sent


@pytest.mark.parametrize("composed", ["unreadable-wait"], indirect=True)
def test_an_unreadable_wait_neither_selects_a_fallback_nor_blocks_healthy_restart_returns(composed, monkeypatch):
    """A failed read of a real wait cannot turn into a rolling or delegated restart grant for that task."""
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact

    case, root = composed, composed.host.root
    windows_successor(monkeypatch, root, case.transaction_id)
    recovery.receive_restart_return(root)
    case.host.pending.clear()
    case.host.running.clear()
    queue.init(root, restore_owed=True)
    assert queue.restore_pending_from_snapshot() == 4
    [held] = [row for row in case.host.pending if row["id"] == "child1"]
    assert held["_working_recovery"]["source_ref"] == case.broken_wait["source_ref"]
    assert budget_hold_fact(held)["reason"] == HOLD_SAVED_WORK and not held.get("_owner_wait_resume")
    assert not recovery.pre_adopt_planned_handoffs(root, case.host.pending)
    sent = _free_workers(case.host, monkeypatch)
    for _ in range(3):
        workers.assign_tasks()
    assert sorted(row["id"] for row in sent) == ["asker", "queued", "saved-root"]


@pytest.mark.parametrize("last", ["planned", "manual", "unconfirmed"])
def test_reselects_original_wait_and_holder_after_an_incomplete_return_then_a_complete_cut(composed, monkeypatch, last):
    """T1 remains unspent after T2 applies its names; a proved full T3 reselects locators, not transaction history."""
    import os
    from pathlib import Path

    from ouroboros import owner_wait
    from ouroboros.delegate_restart_records import pending_name
    from supervisor import queue_snapshot, restart_returns
    from supervisor.restart_retention import name_late_returns, prepare_restart_returns

    case, root, first = composed, composed.host.root, composed.transaction_id
    for module, key, value in (
            (recovery, "_HELD_RESTRICTIONS", {}), (queue, "PRIOR_DIRECT_ROOTS", {}),
            (queue, "DURABLE_ADMISSIONS", {}), (queue, "RETURNS_NAMED", {}), (queue, "_SETTLE_UNTIL", [0.0]),
            (queue_snapshot, "_RESTORED", set()), (queue_snapshot, "_RESTORING", {}),
            (queue_snapshot, "_RESTORE_FAILED", {})):
        monkeypatch.setattr(module, key, value)
    monkeypatch.setenv(recovery._RECEIVER_ENV, "")
    monkeypatch.setattr(custody, "reconcile_task_runs", lambda *_a, **_kw: None)
    windows_successor(monkeypatch, root, first)
    case.host.running.clear()  # the previous process's memory does not survive its exit

    def boot(generation):
        case.host.pending.clear()
        queue.RETURNS_NAMED.clear()
        queue_snapshot._RESTORED.clear()
        queue_snapshot._RESTORE_FAILED.clear()
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", generation)
        recovery.receive_restart_return(root)
        queue.init(root, restore_owed=True)

    def acknowledge(exit_code=42):
        assert recovery.acknowledge_observed_restart_exit(
            root, supervisor_pid=os.getpid(), exit_code=exit_code) == (exit_code == 42)
        monkeypatch.delenv(recovery.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
        monkeypatch.delenv(recovery.PLANNED_RESTART_PARENT_ENV, raising=False)

    boot("before-queue-read")
    path, read = queue.QUEUE_SNAPSHOT_PATH, Path.read_bytes
    before = read(path)

    def unreadable(p):
        if p == path:
            raise PermissionError("temporary saved queue read failure")
        return read(p)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "read_bytes", unreadable)
        assert queue.restore_pending_from_snapshot(waiting=lambda *_: False) is None
        cut = queue.name_queue_returns(case.host.pending)
        assert cut.incomplete and not cut
        prepare_restart_returns(root, {}, cut, transaction_id="incomplete-cut")
        name_late_returns(root, "incomplete-cut")
        assert queue.publish_queue_snapshot(reason="pre_restart_exit") is not False
    assert path.read_bytes() == before
    assert recovery.active_restart_transaction(root)["carried_from"]["transaction_id"] == first
    acknowledge()
    boot("readable-queue")
    assert queue.restore_pending_from_snapshot() == 4
    assert queue.persist_queue_snapshot(reason="startup") is True
    assert recovery._read_restart_transaction(root, "incomplete-cut")["returns_restored_at"]
    origin = recovery._read_restart_transaction(root, first)
    assert not origin.get("returns_restored_at"), "consuming T2 must not rewrite its origin"
    assert recovery.pre_adopt_planned_handoffs(root, case.host.pending) == {"child1"}

    manual = last == "manual"
    final = restart_returns.prepare_forwarding_owner_restart(root)["transaction_id"] if manual else "complete-cut"
    cut = queue.name_queue_returns(None, "owner_restart") if manual else queue.name_queue_returns(case.host.pending)
    assert not cut.incomplete
    prepare_restart_returns(root, {}, cut, transaction_id=final)
    if not manual:
        name_late_returns(root, final)
    selection = recovery.active_restart_transaction(root)
    selected = ["asker"] if manual else ["asker", "child1"]
    assert set(selection["pending_handoffs"]) == {pending_name(first, task_id) for task_id in selected}
    assert "queue_return_seen" not in selection
    assert queue.publish_queue_snapshot(reason="pre_restart_exit") is True
    acknowledge(1 if last == "unconfirmed" else 42)
    boot("one-more-boot")
    assert queue.restore_pending_from_snapshot() == 4
    assert queue.persist_queue_snapshot(reason="startup") is True
    assert recovery._read_restart_transaction(root, first) == origin
    adopted = recovery.pre_adopt_planned_handoffs(root, case.host.pending)
    assert adopted == ({"child1"} if last == "planned" else set())
    if last != "unconfirmed":
        asker = next(row for row in case.host.pending if row["id"] == "asker")
        assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True)
        recovery._write_restart_transaction(root, {**origin, "transaction_id": "other"})
        assert not owner_wait.restore_owner_wait_allowed(root, {**asker, "_owner_wait_resume": {
            **asker["_owner_wait_resume"], "restart_transaction_id": "other"}}, strict=True)
        if manual:
            assert recovery.restart_handoff_source(root, origin)["door"] == "owner_restart"
    sent = _free_workers(case.host, monkeypatch)
    for _ in range(3):
        workers.assign_tasks()
    assert sorted(row["id"] for row in sent) == (selected + ["queued", "saved-root"] if last != "unconfirmed" else [])


@pytest.mark.parametrize("variant", ["later_process", "stale_preparation", "consumed"])
def test_one_restart_returns_saved_work_planned_session_owner_wait_and_project_hold(composed, monkeypatch,
                                                                                    variant):
    """S1 returns saved work/queue only to the exact successor; retained carriers use their own gates."""
    from ouroboros.work_stop import current_stop
    from supervisor.events_budget import HOLD_OWNER_RESTART, HOLD_SAVED_WORK, budget_hold_fact

    case = composed
    root = case.host.root
    parent, binding = {"pid": case.parent_pid, "birth": "win-filetime:1",
                       "exit_code": 99 if variant == "exit99" else 42}, None
    if variant == "intermediate_restart":
        # The bound successor restarted before acknowledging (a boot resuming a pending store
        # switch): the next generation observes ITS exit 42, never the prepared parent's.
        bound = case.parent_pid + 100_000
        parent = {"pid": bound, "birth": "win-filetime:2", "exit_code": 42}
        binding = {"supervisor_birth": "win-filetime:1", "successor_pid": bound, "successor_birth": "win-filetime:2"}
    windows_successor(monkeypatch, root, case.transaction_id, parent=parent, binding=binding)
    if variant == "intermediate_restart":
        monkeypatch.setattr(recovery.os, "getpid", lambda: case.parent_pid + 200_000)
    if variant in {"stale_preparation", "consumed"}:
        if variant == "consumed":
            row = recovery._read_restart_transaction(root, case.transaction_id)
            recovery._write_restart_transaction(root, {**row, "returns_restored_at": "an-earlier-boot"})
        else:
            active = active_path(root)
            atomic_write_json(active, {**json.loads(active.read_text()), "prepared_at": "a-later-preparation"})
    if variant == "later_process":
        # A legacy ACK predates receiver binding and retains the old exact owner-wait reader.
        assert recovery._ack_direct_exec_successor(root)
        assert recovery.restart_queue_source(root)["ack_source"] == recovery.WINDOWS_PARENT_ACK
        monkeypatch.setattr(recovery.os, "getpid", lambda: case.parent_pid + 200_000)
    else:
        recovery.receive_restart_return(root)
    case.host.pending.clear()
    queue.restore_pending_from_snapshot()
    pre_adopted = recovery.pre_adopt_planned_handoffs(root, case.host.pending)
    rows = {row["id"]: row for row in case.host.pending}
    assert set(rows) == {"child1", "asker", "saved-root", "queued"}
    assert rows["child1"]["_project_admission_restore_hold"]  # Project custody, never an unverified replay
    transaction = recovery._read_restart_transaction(root, case.transaction_id)
    sent = _free_workers(case.host, monkeypatch)
    for _ in range(3):
        workers.assign_tasks()
    dispatched = sorted(row["id"] for row in sent)
    if variant == "exit42":
        assert transaction["status"] == "normal_exit_acknowledged"
        assert transaction["ack_source"] == recovery.WINDOWS_PARENT_ACK and transaction["returns_restored_at"]
        assert pre_adopted == {"child1"}
        assert dispatched == ["asker", "child1", "queued", "saved-root"]  # each exactly once
        by_id = {row["id"]: row for row in sent}
        assert by_id["asker"]["_owner_wait_resume"]["wait_id"] == case.wait["wait_id"]
        assert by_id["saved-root"]["_working_recovery"]["cause"] == "restart"
        assert not by_id["child1"].get("_project_admission_restore_hold")
        assert recovery.planned_handoff_resume_allowed(root, by_id["child1"])
        assert recovery.restart_queue_source(root) == {}, "the returns are consumed by this one boot"
        return
    # S1's saved work and queue are never lent to an unproven, stale, consumed or later reader.
    for task_id in ("saved-root", "queued"):
        expected = HOLD_OWNER_RESTART if variant == "stale_preparation" and task_id == "queued" else HOLD_SAVED_WORK
        assert budget_hold_fact(rows[task_id])["reason"] == expected
        assert current_stop(rows[task_id])["release"] == "resume"
        assert task_id not in dispatched
    if variant == "stale_preparation":
        restriction = recovery.owner_restart_held(root)
        assert (restriction["door"], restriction["generation"]) == ("owner_restart", "legacy")
        assert recovery.restart_queue_source(root) == {}
        assert rows["saved-root"]["_working_recovery"]["cause"] == "owner_restart"
        assert rows["asker"]["_working_recovery"]["source_ref"] == case.wait["source_ref"]
    if variant == "later_process":
        assert transaction["status"] == "normal_exit_acknowledged" and not transaction.get("returns_restored_at")
        # The owner wait keeps its own gate; D1's holder needs the exact Windows successor.
        assert pre_adopted == set()
        assert dispatched == ["asker"]
        by_id = {row["id"]: row for row in sent}
        assert by_id["asker"]["_owner_wait_resume"]["wait_id"] == case.wait["wait_id"]
        assert rows["child1"]["_project_admission_restore_hold"]
        assert not recovery.planned_handoff_resume_allowed(root, rows["child1"])
        assert recovery._read(root, "child1")["veto_reason"] == "restart_successor_generation_mismatch"
        assert set(row["id"] for row in case.host.pending) == {"child1", "saved-root", "queued"}
        assert recovery.restart_queue_source(root) == {}
        return
    assert transaction["status"] == "prepared" and pre_adopted == set()
    assert recovery._read(root, "child1")["veto_reason"] == (
        "startup_work_stopped" if variant == "stale_preparation" else "restart_normal_exit_unproven")
    assert budget_hold_fact(rows["asker"])["reason"] == HOLD_SAVED_WORK and not rows["asker"].get("_owner_wait_resume")
    assert dispatched == []


@pytest.mark.parametrize("door", ["current", "planned", "unconfirmed", "crash", "restore", "inline-restore",
                                  "unapplied-restore", "carried-before-publication", "manual-third",
                                  "manual-third-unconfirmed", "pending-origin-retry"])
def test_published_named_returns_are_local_or_explicitly_renamed(composed, monkeypatch, door):
    """Real saved queue, worker puts and holder status; only the processes, exit proof and checkout are synthetic."""
    import os

    from ouroboros import delegate_restart_records as records, owner_wait
    from supervisor import queue_snapshot, restart_returns
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact
    from supervisor.restart_retention import prepare_restart_returns

    case = composed
    root, tx_id = case.host.root, case.transaction_id
    monkeypatch.setenv(recovery._RECEIVER_ENV, "")
    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "receiving")
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    windows_successor(monkeypatch, root, tx_id)
    recovery.receive_restart_return(root)
    case.host.pending.clear()
    if door == "carried-before-publication":
        # G2 received T1 but did not apply it. The proved successor G3 actually publishes those names.
        queue.init(root, restore_owed=True)
        prepare_restart_returns(root, {}, [], transaction_id="forward")
        assert recovery.active_restart_transaction(root)["carried_from"]["transaction_id"] == tx_id
        assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "applying")
        recovery.receive_restart_return(root)

    assert queue.restore_pending_from_snapshot() == 4
    assert queue.publish_queue_snapshot(reason="startup") is True
    receipt = recovery._read_restart_transaction(root, tx_id)
    assert receipt["status"] == "normal_exit_acknowledged" and receipt["returns_restored_at"]
    assert not receipt.get("task_ids"), "the pre-binding reader must not auto-return these names"
    assert {"asker", "child1"} <= set(receipt["applied_task_ids"])
    assert receipt["return_generation"] == ("applying" if door == "carried-before-publication" else "receiving")
    assert recovery.pre_adopt_planned_handoffs(root, case.host.pending) == {"child1"}
    asker = next(task for task in case.host.pending if task["id"] == "asker")
    assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True)

    third = door.startswith("manual-third")
    planned = door in {"planned", "pending-origin-retry"}
    if third or planned or door == "unconfirmed":
        prepare_restart_returns(root, {}, list(case.host.pending), transaction_id="second")
        assert {"asker", "child1"} <= set(recovery.active_restart_transaction(root)["queue_ids"])
        assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True)
        if third or planned:
            assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)
    if door in {"restore", "inline-restore", "unapplied-restore"}:
        from supervisor.restart_returns import interrupt_restart_return

        with interrupt_restart_return(root) as settle:
            settle(SimpleNamespace(before_tree_effects=door == "unapplied-restore"))
        assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True) == (door == "unapplied-restore")
    if third or planned or door in {"unconfirmed", "crash", "restore"}:
        case.host.pending.clear()
        queue_snapshot._RESTORED.clear()
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "subsequent")
        recovery.receive_restart_return(root)
        if door == "pending-origin-retry":
            reads, waits, read = [], [], records.read

            def origin(root, name, **kwargs):
                if name == tx_id:
                    reads.append(name)
                    if len(reads) == 1:
                        raise OSError("synthetic unavailable origin")
                return read(root, name, **kwargs)

            def retry(code, detail):
                waits.append((code, detail))
                assert not case.host.pending, "no half-applied queue may leak between looks"
                return True

            with monkeypatch.context() as fault:
                fault.setattr(records, "read", origin)
                assert queue.restore_pending_from_snapshot(waiting=retry) == 4
            assert [code for code, _ in waits] == ["restart_record", "read"]
            assert "synthetic unavailable origin" in waits[0][1]
            assert reads == [tx_id, tx_id], "one shared origin read per decision, not one per named row"
        else:
            assert queue.restore_pending_from_snapshot() == 4

    if third:
        # Manual Restart publishes an empty transaction before it takes its queue names. The pending
        # question still names T1, though it last returned under T2. No worker has taken it yet.
        assert queue.publish_queue_snapshot(reason="startup") is True
        assert recovery._read_restart_transaction(root, "second")["returns_restored_at"]
        waiting = next(task for task in case.host.pending if task["id"] == "asker")
        old = recovery._read_restart_transaction(root, tx_id)
        recovery._write_restart_transaction(root, {**old, "transaction_id": "unselected"})
        assert not owner_wait.restore_owner_wait_allowed(root, {**waiting, "_owner_wait_resume": {
            **waiting["_owner_wait_resume"], "restart_transaction_id": "unselected"}}, strict=True)
        manual = restart_returns.prepare_forwarding_owner_restart(root)["transaction_id"]
        prepare_restart_returns(root, {}, list(case.host.pending), transaction_id=manual)
        assert recovery._read_restart_transaction(root, manual)["pending_handoffs"] == [
            json.dumps([tx_id, "asker"], separators=(",", ":"))]  # manual Restart does not carry the external run
        exit_code = 42 if door == "manual-third" else 1
        assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(),
                                                         exit_code=exit_code) == (exit_code == 42)
        case.host.pending.clear()
        queue_snapshot._RESTORED.clear()
        queue.init(root, restore_owed=True)
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "third-receiver")
        recovery.receive_restart_return(root)
        assert queue.restore_pending_from_snapshot() == 4

    allow = planned or door in {"current", "unapplied-restore", "carried-before-publication"}
    assert recovery.pre_adopt_planned_handoffs(root, case.host.pending) == ({"child1"} if allow else set())
    asker = next(task for task in case.host.pending if task["id"] == "asker")
    if not allow and not third and door != "inline-restore":
        assert budget_hold_fact(asker)["reason"] == HOLD_SAVED_WORK
    sent = _free_workers(case.host, monkeypatch)
    for _ in range(3):
        workers.assign_tasks()
    named_puts = [row["id"] for row in sent if row["id"] in {"asker", "child1"}]
    assert sorted(named_puts) == (["asker", "child1"] if allow else ["asker"] if door == "manual-third" else [])


@pytest.mark.parametrize("gap", ["pause-index", "direct-result", "forward-after-failed-write",
                                "publish-during-forward", "publish-without-ack"])
def test_named_returns_with_a_gap_in_the_first_queue_handover(composed, monkeypatch, gap):
    """The next Restart reselects published locators, or carries the original proof if the queue never landed."""
    import os

    from ouroboros import task_results
    from supervisor import direct_roots, queue_snapshot
    from supervisor.restart_retention import name_late_returns, prepare_restart_returns

    root, first = composed.host.root, composed.transaction_id
    monkeypatch.setenv(recovery._RECEIVER_ENV, "")
    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "receiving")
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue, "PRIOR_DIRECT_ROOTS", {})
    windows_successor(monkeypatch, root, first)
    recovery.receive_restart_return(root)
    composed.host.pending.clear()
    fragment = root / direct_roots.FRAGMENT_NAME
    atomic_write_json(fragment, {"roots": [{"task_id": "caught-direct"}]})
    fragment_bytes = fragment.read_bytes()
    queue.PRIOR_DIRECT_ROOTS.update(direct_roots.take_direct_roots(root))
    snapshot_bytes = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    envelopes, load = queue_snapshot._saved_envelope_rows, task_results.load_task_result
    reads = []

    def read_envelopes(*args):
        reads.append(True)
        if len(reads) == 1 and gap != "direct-result":
            raise OSError("fixture: one unavailable read of the pause index")
        return envelopes(*args)

    def read_task(drive, task_id, **kwargs):
        if gap == "direct-result" and task_id == "caught-direct" and kwargs.get("strict"):
            raise OSError("fixture: the caught direct result is still unreadable")
        return load(drive, task_id, **kwargs)

    monkeypatch.setattr(queue_snapshot, "_saved_envelope_rows", read_envelopes)
    monkeypatch.setattr(task_results, "load_task_result", read_task)
    assert queue.restore_pending_from_snapshot(waiting=lambda code, detail: code == "read") == 4

    forward = gap not in {"pause-index", "direct-result"}
    if gap != "direct-result":
        assert queue.PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes")
        assert not recovery._read_restart_transaction(root, first).get("returns_restored_at")
        assert fragment.read_bytes() == fragment_bytes
    if forward:
        write = queue.atomic_write_text
        with monkeypatch.context() as blocked:
            blocked.setattr(queue, "atomic_write_text", lambda path, *a, **kw:
                            False if path == queue.QUEUE_SNAPSHOT_PATH else write(path, *a, **kw))
            assert queue.persist_queue_snapshot(reason="startup") is False
        assert not queue.PRIOR_DIRECT_ROOTS.get("retry_pausing_envelopes"), "the late read succeeded, the write did not"
        assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == snapshot_bytes and fragment.read_bytes() == fragment_bytes
        assert not recovery._read_restart_transaction(root, first).get("returns_restored_at")
    else:
        assert queue.persist_queue_snapshot(reason="startup") is True
        assert recovery._read_restart_transaction(root, first).get("returns_restored_at")
        assert (fragment.read_bytes() if fragment.exists() else None) == (
            fragment_bytes if gap == "direct-result" else None)

    prepare_restart_returns(root, {}, list(composed.host.pending), transaction_id="second")
    next_door = recovery.active_restart_transaction(root)
    if forward:
        assert next_door["carried_from"]["transaction_id"] == first
    else:
        assert not next_door.get("carried_from")
    if gap.startswith("publish-"):
        name_late_returns(root, "second")
        # The final stop publication (after naming but before the launcher observes the exit) spends T1,
        # even though the successor's own names were chosen while the first queue was still unsaved.
        assert queue.publish_queue_snapshot(reason="pre_restart_exit") is True
        assert recovery._read_restart_transaction(root, first)["returns_restored_at"]
        assert not recovery._read_restart_transaction(root, "second").get("returns_restored_at")
    proved = gap != "publish-without-ack"
    assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(),
                                                      exit_code=42 if proved else 1) == proved
    composed.host.pending.clear()
    queue_snapshot._RESTORED.clear()
    queue.init(root, restore_owed=True)
    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "subsequent")
    recovery.receive_restart_return(root)
    assert queue.restore_pending_from_snapshot() == 4
    assert recovery.pre_adopt_planned_handoffs(root, composed.host.pending) == ({"child1"} if proved else set())
    sent = _free_workers(composed.host, monkeypatch)
    for _ in range(3):
        workers.assign_tasks()
    assert sorted(r["id"] for r in sent) == (["asker", "child1", "queued", "saved-root"] if proved else [])


@pytest.mark.parametrize("proved", [True, False], ids=["acknowledged", "unconfirmed-exit"])
def test_renamed_returns_outlive_the_spend_of_a_receipt_a_door_carried_unapplied(composed, monkeypatch, proved):
    """#5136: G2 renames T0's question and session into its door T1. G3 stops before its owed restore, so its door
    carries T1 unapplied. G4 applies and spends T1: that spend, by this very receiver, still renews what T1 renewed
    unspent, and the next door names them again. A G3 exit nobody confirmed returns nothing."""
    import os

    from ouroboros import owner_wait
    from ouroboros.delegate_restart_records import pending_name
    from supervisor import queue_snapshot
    from supervisor.restart_retention import prepare_restart_returns

    root, first = composed.host.root, composed.transaction_id
    renamed = {pending_name(first, "asker"), pending_name(first, "child1")}
    monkeypatch.setenv(recovery._RECEIVER_ENV, "")
    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "receiving")
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    windows_successor(monkeypatch, root, first)
    recovery.receive_restart_return(root)
    composed.host.pending.clear()
    assert queue.restore_pending_from_snapshot() == 4
    assert queue.publish_queue_snapshot(reason="startup") is True
    assert recovery.pre_adopt_planned_handoffs(root, composed.host.pending) == {"child1"}
    prepare_restart_returns(root, {}, list(composed.host.pending), transaction_id="renaming")
    assert renamed <= set(recovery.active_restart_transaction(root)["pending_handoffs"])
    assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)

    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "carrying")
    recovery.receive_restart_return(root)
    composed.host.pending.clear()
    queue_snapshot._RESTORED.clear()
    queue.init(root, restore_owed=True)
    prepare_restart_returns(root, {}, [], transaction_id="forward")
    assert recovery.active_restart_transaction(root)["carried_from"]["transaction_id"] == "renaming"
    assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(),
                                                      exit_code=42 if proved else 1) == proved

    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "applying")
    recovery.receive_restart_return(root)
    assert queue.restore_pending_from_snapshot() == 4
    assert queue.publish_queue_snapshot(reason="startup") is True
    carried = recovery._read_restart_transaction(root, "renaming")
    assert bool(carried.get("returns_restored_at")) == proved and (carried["return_generation"] == "applying") == proved
    assert not recovery._read_restart_transaction(root, "forward").get("returns_restored_at")
    asker = next(task for task in composed.host.pending if task["id"] == "asker")
    assert recovery.pre_adopt_planned_handoffs(root, composed.host.pending) == ({"child1"} if proved else set())
    assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True) == proved
    if proved:
        prepare_restart_returns(root, {}, list(composed.host.pending), transaction_id="fourth")
        assert renamed <= set(recovery.active_restart_transaction(root)["pending_handoffs"])


@pytest.mark.parametrize("next_boot", ["manual", "apply-read-error", "apply-write-unknown", "apply-again",
                                      "apply-after-assignment", "apply-after-wait-gap",
                                      "apply-after-wait-gap-quit", "apply-after-wait-gap-quit-resume-quit",
                                      "apply-after-wait-gap-prepared-apply"])
def test_a_restart_that_begins_while_the_queue_applies_leaves_its_receipt_to_the_next_start(
        composed, monkeypatch, next_boot):
    """#5136: the owner's Restart begins after the read and names its list before the rows land. The restore still
    applies and decides the queue once, but leaves its receipt unspent: the Restart's door carries that receipt, and
    the next start returns the question under the owner's restriction, never the external session."""
    import os
    from pathlib import Path
    from unittest.mock import Mock

    from ouroboros import owner_wait, server_boot, server_maintenance
    from ouroboros.work_stop import continuation_refusal
    from supervisor import queue_snapshot, restart_returns
    from supervisor.restart_retention import prepare_restart_returns

    root, first = composed.host.root, composed.transaction_id
    wait_gap = next_boot.startswith("apply-after-wait-gap")
    quit_after_resume = next_boot == "apply-after-wait-gap-quit-resume-quit"
    quit_after_gap = next_boot == "apply-after-wait-gap-quit" or quit_after_resume
    prepared_after_gap = next_boot == "apply-after-wait-gap-prepared-apply"
    assigned = next_boot == "apply-after-assignment"
    second_apply = next_boot == "apply-again" or assigned or wait_gap
    read_source, gaps = owner_wait.read_actor_source_bytes, []
    original_ref = composed.wait["source_ref"]
    original_bytes = read_source(root, "asker", original_ref)

    def native_read_gap(drive, task_id, ref):
        if task_id == "asker" and ref == original_ref:
            gaps.append(task_id)
            raise PermissionError("the asker's own checkpoint cannot be read yet")
        return read_source(drive, task_id, ref)

    monkeypatch.setenv(recovery._RECEIVER_ENV, "")
    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "receiving")
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    windows_successor(monkeypatch, root, first)
    recovery.receive_restart_return(root)
    composed.host.pending.clear()
    assert set(composed.host.running) == {"saved-root"}
    composed.host.running.clear()  # Only the published queue crosses this process boundary.
    doors, restore_retained = [], queue_snapshot._restore_retained

    def restart_while_applying(*args, **kwargs):
        doors.append(restart_returns.prepare_forwarding_owner_restart(root)["transaction_id"])
        prepare_restart_returns(root, {}, queue.QueueReturnCut(composed.host.pending), transaction_id=doors[0])
        return restore_retained(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(queue_snapshot, "_restore_retained", restart_while_applying)
        assert queue.restore_pending_from_snapshot(stop_requested=lambda: bool(doors)) == 4
    applied = [task["id"] for task in composed.host.pending]
    assert queue.restore_pending_from_snapshot() == 0  # a revival in this process never applies it again
    assert [task["id"] for task in composed.host.pending] == applied
    assert queue.publish_queue_snapshot(reason="pre_restart_exit") is True
    assert not recovery._read_restart_transaction(root, first).get("returns_restored_at")
    assert recovery._read_restart_transaction(root, doors[0])["carried_from"]["transaction_id"] == first
    assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)

    composed.host.pending.clear()
    queue_snapshot._RESTORED.clear()
    queue_snapshot._RESTORE_FAILED.clear()
    queue.init(root, restore_owed=True)
    monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "third-receiver")
    recovery.receive_restart_return(root)
    if next_boot != "manual":
        # The launcher confirms a later Apply before the manual arrival took its queue or spent its restriction.
        prepare_restart_returns(root, {}, queue.QueueReturnCut([]), transaction_id="apply")
        assert recovery.active_restart_transaction(root)["carried_owner_restart"] == doors[0]
        assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "apply-receiver")
        recovery.receive_restart_return(root)
    with monkeypatch.context() as gap:
        if wait_gap:
            gap.setattr(owner_wait, "read_actor_source_bytes", native_read_gap)
        assert queue.restore_pending_from_snapshot() == 4
    asker = next(task for task in composed.host.pending if task["id"] == "asker")
    if wait_gap:
        assert gaps and continuation_refusal(asker)["reason"] == "restore_refused:owner_wait_source_unavailable"
    assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True)
    if next_boot == "manual":
        assert recovery.pre_adopt_planned_handoffs(root, composed.host.pending) == set()
        return

    applied = recovery._read_restart_transaction(root, "apply")
    assert applied["returns_restored_at"] and recovery.records.pending_name(first, "child1") in applied["pending_handoffs"]
    child = next(task for task in composed.host.pending if task["id"] == "child1")
    handoff = recovery._path(root, "child1")
    read, write, waits = Path.read_text, recovery.atomic_write_json, []

    def read_record(path, *args, **kwargs):
        if path == handoff and (next_boot == "apply-read-error" or second_apply) and not waits:
            raise PermissionError("the old named child handoff cannot be read yet")
        return read(path, *args, **kwargs)

    def write_record(path, *args, **kwargs):
        write(path, *args, **kwargs)
        if path == handoff and next_boot == "apply-write-unknown" and not waits:
            raise OSError("no acknowledgement after the veto was published")

    # Another ordinary run owned by the human wait has no planned handoff. Returning the question is not its grant.
    custody.record_started(root, custody.RunCustody(task_id="asker", run_id="old-asker-run", route_id="codex"))
    with monkeypatch.context() as failure:
        failure.setattr(Path, "read_text", read_record)
        failure.setattr(recovery, "atomic_write_json", write_record)
        failure.setattr(custody, "reconcile_task_runs", lambda *_a, **_kw: pytest.fail("the boot must not stop a run"))
        waiting = Mock(side_effect=lambda code, _: waits.append(code) or True)
        server_boot.restore_delegated_work(root, composed.host.pending, waiting, lambda: False)
    assert waits == ["restart_record"]
    record = recovery._read(root, "child1")
    assert record["status"] == "vetoed" and record["veto_reason"] == "startup_work_stopped"

    # The second, independent spend is the real reader edge that used to erase the restriction.
    restriction = recovery.owner_restart_held(root)
    assert restriction["transaction_id"] == doors[0]
    recovery.consume_owner_restart(root, restriction)
    assert not recovery.pending_owner_restart(root)
    assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True)
    origin = recovery._read_restart_transaction(root, first)
    source = recovery.restart_handoff_source(root, origin, task_id="child1")
    assert source["task_ids"] == ["child1"] and source["door"] == "owner_restart"
    assert not recovery.planned_handoff_resume_allowed(root, child)
    context = SimpleNamespace(task_id="child1", drive_root=root, budget_drive_root=root)
    assert recovery.adopt_handoff(context, child)["status"] == "none"
    # The two exact custody rows remain; returning the question excludes neither from observation.
    monkeypatch.setattr(server_maintenance, "DATA_DIR", root)
    assert not recovery.recoverable_handles(root)
    assert not owner_wait.restore_owner_wait_allowed(root, asker, protect_delegates=True)
    assert {run.run_id for run in custody.open_runs(root)} == {"old-asker-run", "run-1"}
    if second_apply:
        # The restriction is spent, but the question is still waiting during the next Apply.
        from ouroboros import claudexor_daemon
        from supervisor.restart_retention import name_late_returns

        nxt = "apply-after-spent-owner-restart"
        selected = set()
        if assigned:
            from supervisor import worker_pool_lifecycle

            # Assign the native wait via the real scheduler, before its worker publishes a new park.
            peers = [task for task in composed.host.pending if task is not asker]
            composed.host.pending[:] = [asker]
            sent_before = _free_workers(composed.host, monkeypatch, count=1)
            workers.assign_tasks()
            [issued] = sent_before
            assert issued["_owner_wait_resume"]["wait_id"] == composed.wait["wait_id"]
            assert "owner_wait" not in workers.RUNNING["asker"]
            composed.host.pending.extend(peers)
            workers.WORKERS[0] = workers.Worker(0, InertProcess(), SimpleNamespace(), busy_task_id="asker")
            for module in (workers, worker_pool_lifecycle):
                monkeypatch.setattr(module, "kill_worker_tree", kill_inert)
            selected = owner_wait.prepare_owner_wait_handoffs(root, workers.RUNNING, nxt, direct=())
            assert selected == {"asker"}
        with monkeypatch.context() as gap:
            if wait_gap:
                gap.setattr(owner_wait, "read_actor_source_bytes", native_read_gap)
            prepare_restart_returns(root, workers.RUNNING, queue.name_queue_returns(composed.host.pending),
                                    transaction_id=nxt, owner_wait_ids=selected)
        if assigned:
            assert workers.kill_workers(terminal_status="cancelled", result_reason="Planned restart",
                                        preserve_pending=True, preserve_running_task_ids=selected,
                                        reconcile_delegate_custody=False, archive_service_logs=False)
        with monkeypatch.context() as gap:
            if wait_gap:
                gap.setattr(owner_wait, "read_actor_source_bytes", native_read_gap)
            name_late_returns(root, nxt)
        outgoing = recovery.active_restart_transaction(root)
        assert not outgoing.get("carried_owner_restart")
        assert (recovery.records.pending_name(first, "asker") in outgoing.get("pending_handoffs", ())) is not (
            assigned or wait_gap)
        if wait_gap:
            assert "asker" not in set(outgoing["task_ids"]) | set(outgoing["queue_ids"])
        assert queue.publish_queue_snapshot(reason="pre_restart_exit") is True
        assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)

        composed.host.running.clear()
        composed.host.pending.clear()
        queue_snapshot._RESTORED.clear()
        queue_snapshot._RESTORE_FAILED.clear()
        monkeypatch.delenv(recovery.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
        monkeypatch.delenv(recovery.PLANNED_RESTART_PARENT_ENV, raising=False)
        monkeypatch.setattr(recovery, "_PROCESS_GENERATION", "after-second-apply")
        recovery.receive_restart_return(root)
        queue.init(root, restore_owed=True)
        assert queue.restore_pending_from_snapshot() == 4
        assert queue.publish_queue_snapshot(reason="startup") is True
        assert recovery._read_restart_transaction(root, nxt)["returns_restored_at"]
        asker = next(task for task in composed.host.pending if task["id"] == "asker")
        assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True) is not wait_gap
        assert recovery.pre_adopt_planned_handoffs(root, composed.host.pending) == set()
        assert recovery.adopt_handoff(
            SimpleNamespace(task_id="asker", drive_root=root, budget_drive_root=root), asker)["status"] == "none"

        get_run = Mock(side_effect=lambda rid: {"id": rid, "state": "running"})
        gateway = SimpleNamespace(get_run=get_run, handshake=lambda: None, close=lambda: None)
        with monkeypatch.context() as inert:
            inert.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_: gateway)
            inert.setattr(claudexor_daemon, "read_owned_gateway", lambda: gateway)
            inert.setattr(custody, "cancel_and_verify", lambda *_a, **_kw: pytest.fail("sweep must not cancel"))
            server_maintenance._reconcile_delegated_runs(server_maintenance._live_task_ids)
        assert [call.args[0] for call in get_run.call_args_list].count("old-asker-run") == 1

    if wait_gap:
        import time

        from ouroboros.delegate_state_sweep import sweep_settled_delegate_state
        from supervisor.events_budget import live_root_resume_grant

        assert continuation_refusal(asker)["reason"] == "restore_refused:owner_wait_source_unavailable"
        report = sweep_settled_delegate_state(root, retention_days=1, now=time.time() + 2 * 86400)
        assert f"delegate_recovery_transactions/{first}.json" in report["removed"], report
        assert "delegate_recovery_transactions/apply.json" in report["removed"], report

        def quit_before_dispatch():
            assert not composed.host.running and not workers.WORKERS
            assert workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                                        stop_source="server_shutdown", retain_saved_work=True,
                                        reconcile_delegate_custody=False, reconcile_review_custody=False,
                                        archive_service_logs=False)

        def boot_after_quit(generation):
            composed.host.pending.clear()
            queue_snapshot._RESTORED.clear()
            queue_snapshot._RESTORE_FAILED.clear()
            monkeypatch.setattr(recovery, "_PROCESS_GENERATION", generation)
            recovery.receive_restart_return(root)
            queue.init(root, restore_owed=True)
            assert queue.restore_pending_from_snapshot() > 0
            return next(row for row in composed.host.pending if row["id"] == "asker")

        if quit_after_gap:
            # Quit publishes the still-held row, but an ordinary launcher start receives no exit-42 proof.
            quit_before_dispatch()
            asker = boot_after_quit("after-quit")
        if prepared_after_gap:
            prepare_restart_returns(root, {}, composed.host.pending, transaction_id="new-apply")
            assert not recovery.active_restart_transaction(root).get("received_from")
        if quit_after_gap or prepared_after_gap:
            assert not recovery.received_restart_door(recovery.records.RestartLook(root))
            assert continuation_refusal(asker)["restart_choice"]["source_ref"] == original_ref

        def resume_asker():
            if quit_after_gap or prepared_after_gap:
                from tests._owner_pause_ended_helpers import _resume

                return _resume("owner", selected="asker")
            return queue.resume_budget_paused_task("asker")

        sent = _free_workers(composed.host, monkeypatch)
        workers.assign_tasks()
        assert not any(row["id"] == "asker" for row in sent)
        before = dict(asker)
        with monkeypatch.context() as gap:
            gap.setattr(owner_wait, "read_actor_source_bytes", native_read_gap)
            assert not resume_asker().get("ok")
        assert asker == before
        resumed = resume_asker()
        assert resumed["ok"] and resumed["same_generation"], resumed
        assert not asker.get("_resume_selection") and not asker.get("_budget_pause_resume")
        assert not live_root_resume_grant(queue, "asker", root)
        assert not any(row["id"] == "asker" for row in sent)
        assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True)
        assert not owner_wait.restore_owner_wait_allowed(root, asker, protect_delegates=True)
        if quit_after_resume:
            from tests._store_shared import unreadable_result

            selected = asker["_owner_wait_resume"]
            choice = selected["resume_only_from"]
            assert choice["source_ref"] == original_ref and not continuation_refusal(asker)
            assert not recovery._read_restart_transaction(root, selected["restart_transaction_id"])
            assert not sent and not composed.host.running
            monkeypatch.setattr(workers, "WORKERS", {})  # only inert slots were installed; none took work
            quit_before_dispatch()
            with monkeypatch.context() as gap:
                unreadable_result(gap, "asker", root=root)
                asker = boot_after_quit("after-resume-quit")
                assert continuation_refusal(asker)["reason"] == "restore_refused:owner_wait_source_unavailable"
                assert not asker.get("_terminalization_retry")
                in_gap = _free_workers(composed.host, gap)
                workers.assign_tasks()
                assert not in_gap and not resume_asker().get("ok")

            assert asker["_owner_wait_resume"]["resume_receiver"] == selected["resume_receiver"]
            assert selected["resume_receiver"] != list(recovery._receiver())
            assert not recovery.received_restart_door(recovery.records.RestartLook(root))
            sent = _free_workers(composed.host, monkeypatch)
            workers.assign_tasks()
            assert not sent and not owner_wait.restore_owner_wait_allowed(root, asker, strict=True)

            # Neither a different checkpoint nor an expired deadline can borrow the retained choice.
            held_wait = asker["_owner_wait_resume"]
            with monkeypatch.context() as changed:
                changed.setitem(asker, "_owner_wait_resume", {**held_wait,
                                "source_ref": {**original_ref, "sha256": "0" * 64}})
                assert not resume_asker().get("ok")
            with monkeypatch.context() as expired:
                expired.setitem(asker, "deadline_at", "2000-01-01T00:00:00+00:00")
                assert not resume_asker().get("ok")
            resumed = resume_asker()
            assert resumed["ok"] and resumed["same_generation"], resumed
            assert asker["_owner_wait_resume"]["resume_only_from"] == choice
            assert asker["_owner_wait_resume"]["resume_receiver"] == list(recovery._receiver())
            assert not sent and not asker.get("_resume_selection") and not asker.get("_budget_pause_resume")
            assert not live_root_resume_grant(queue, "asker", root)
            assert not owner_wait.restore_owner_wait_allowed(root, asker, protect_delegates=True)
        if prepared_after_gap:
            # A new Apply's naming pass cannot turn this live-only Resume into a fresh boot return.
            prepare_restart_returns(root, {}, composed.host.pending, transaction_id="still-unacknowledged-apply")
            transaction = recovery.active_restart_transaction(root)
            assert "asker" not in restart_returns.returned_ids(transaction)
            assert recovery.records.pending_name(first, "asker") not in transaction.get("pending_handoffs", ())
            assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True)
    else:
        sent = _free_workers(composed.host, monkeypatch)
    for _ in range(3):
        workers.assign_tasks()
    assert sorted(task["id"] for task in sent) == (["asker"] if quit_after_gap else ["asker", "queued", "saved-root"])
    [issued] = [task for task in sent if task["id"] == "asker"]
    carrier = issued["_owner_wait_resume"]
    assert carrier["wait_id"] == composed.wait["wait_id"] and carrier["source_ref"] == original_ref
    assert issued["_attempt"] == composed.wait["task_attempt"]
    ctx = SimpleNamespace(task_id="asker", task_attempt=issued["_attempt"], drive_root=root, budget_drive_root=root)
    assert owner_wait.load_owner_wait(ctx, carrier) == json.loads(original_bytes)
    if assigned:
        _sweep_issued_native_wait(root, monkeypatch, carrier)


def _sweep_issued_native_wait(root, monkeypatch, carrier):
    """The periodic consumer sees the returned worker as live, not as the owner of its old runs."""
    from unittest.mock import Mock

    from ouroboros import claudexor_daemon, server_maintenance
    from ouroboros.delegate_accepted import RUN_LOOKUP
    from supervisor import worker_owner_wait, workspace_preparation

    sweep = server_maintenance._reconcile_delegated_runs
    live = server_maintenance._live_task_ids
    assert {"asker", "queued"} <= live()
    meta = workers.RUNNING["asker"]
    assert meta["task"]["_owner_wait_resume"]["without_delegates"] is True
    assert "owner_wait" not in meta  # assigned, but not re-parked yet
    worker = workers.WORKERS[meta["worker_id"]]
    assert worker.busy_task_id == "asker"
    assert custody.record_started(root, custody.RunCustody(task_id="queued", run_id="run-neighbor", route_id="codex"))
    assert custody.record_start_requested(
        root, task_id="asker", invocation_id="pending-asker", idempotency_key="pending-asker",
        daemon_store_id="fixture-store", request={"prompt": "already recorded", "model": "m"},
    )
    resumed = []

    def observe(rid):
        if rid == "old-asker-run" and not resumed:
            # At the exact transport read, the worker parks, receives its real grant and can issue new work.
            event = {"task_id": "asker", "task_attempt": meta["attempt"], "worker_id": worker.wid,
                     "pid": worker.proc.pid, "wait_id": carrier["wait_id"], "checkpoint": carrier}
            worker_owner_wait.handle_owner_wait({**event, "phase": "park"}, workers)
            assert meta["owner_wait"]["state"] == "waiting"
            with monkeypatch.context() as inert:
                inert.setattr(workspace_preparation, "current_generation", lambda: None)
                assert worker_owner_wait._grant_resume("asker", meta, worker)
            assert "_owner_wait_resume" not in meta["task"]
            assert custody.record_started(root, custody.RunCustody(
                task_id="asker", run_id="new-asker-run", route_id="codex",
            ))
            resumed.append(rid)
        return {"id": rid, "state": "running"}

    method, path = RUN_LOOKUP
    get_run, lookup = Mock(side_effect=observe), Mock(return_value={"status": "not_found", "storeId": "fixture-store"})
    gateway = SimpleNamespace(get_run=get_run, lookup_run=lookup, store_identity="fixture-store",
                              operations=lambda: [{"method": method, "path": path}],
                              handshake=lambda: None, close=lambda: None,
                              start_run=lambda *_a, **_kw: pytest.fail("a pending start must not replay"))
    with monkeypatch.context() as inert:
        inert.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **_: gateway)
        inert.setattr(claudexor_daemon, "read_owned_gateway", lambda: gateway)
        inert.setattr(custody, "cancel_and_verify", lambda *_a, **_kw: pytest.fail("observation does not authorize Stop"))
        sweep(live)
        assert resumed == ["old-asker-run"]
        assert [call.args[0] for call in get_run.call_args_list].count("old-asker-run") == 1
        assert [call.kwargs["idempotency_key"] for call in lookup.call_args_list] == ["pending-asker"]
        assert {"asker", "queued"} <= live()
        sweep(live)  # Now the same live task has made a new run. It no longer carries the old wait.
    assert next(r for r in custody.open_runs(root) if r.run_id == "new-asker-run").task_id == "asker"
    assert {row["invocation_id"] for row in custody.pending_invocations(root)} == {"pending-asker"}
    assert {"new-asker-run", "run-neighbor"}.isdisjoint(call.args[0] for call in get_run.call_args_list)


@pytest.mark.parametrize("door", ["apply", "apply-late-publisher", "apply-stamp-first", "apply-aborted",
                                  "apply-aborted-read-gap", "apply-aborted-spent-read-gap", "apply-no-ack",
                                  "manual-before-wait"])
def test_return_cut_during_boot_keeps_inherited_and_fresh_choices(composed, monkeypatch, door):
    """The real cuts (both for Apply), same-process restore, durable publication and next boot's worker puts."""
    import os
    import threading
    from pathlib import Path
    from unittest.mock import Mock

    from ouroboros import owner_wait, process_custody, project_lease, server_boot, server_restart
    from ouroboros.gateway import control
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import services
    from supervisor import git_ops, queue_snapshot, restart_retention, restart_returns
    from tests.test_restart_retention import _queued

    case, m = composed, monkeypatch
    root, first = case.host.root, case.transaction_id
    stopped = threading.Event()
    for mod, attr, value in ((queue, "RETURNS_NAMED", {}), (queue, "PRIOR_DIRECT_ROOTS", {}),
                             (queue_snapshot, "_RESTORED", set()), (queue_snapshot, "_RESTORING", {}),
                             (queue_snapshot, "_RESTORE_FAILED", {}), (recovery, "_HELD_RESTRICTIONS", {}),
                             (server_restart, "_OWNER_STOP_BEGAN", stopped), (server_restart, "DATA_DIR", root),
                             (server_restart, "_LAST_RETURN_TX", {}), (git_ops, "DRIVE_ROOT", root),
                             (restart_retention, "_update_returns", {}), (workers, "_repo_writer_gate_reason", "")):
        m.setattr(mod, attr, value)
    m.setenv(recovery._RECEIVER_ENV, "")
    m.setattr(recovery, "_PROCESS_GENERATION", "loading")
    windows_successor(m, root, first)
    # Only the snapshot carries the retained row across the process boundary, not the old pool's RUNNING.
    assert set(case.host.running) == {"saved-root"}
    assert case.host.running["saved-root"][restart_retention.RETAINED_FOR_BOOT]
    case.host.pending.clear()
    case.host.running.clear()
    recovery.receive_restart_return(root)
    queue.init(root, restore_owed=True)
    m.setattr(workers, "drain_repo_writers", lambda: [])
    m.setattr(workers, "kill_workers_for_update", lambda **_: [])
    m.setattr(workers, "direct_chat_turns", lambda: [])
    m.setattr(services, "kill_all_services", lambda *_a, **_kw: [])
    m.setattr(process_custody, "quiesce_custodied_services", lambda _: (True, []))
    m.setattr(control.update_progress, "advance", lambda *_a, **_kw: None)
    m.setattr(custody, "reconcile_task_runs", lambda *_a, **_kw: None)

    manual = door == "manual-before-wait"
    cuts, outgoing = [], []

    def enqueue_fixture(task_id):
        write_task_result(root, task_id, "scheduled", chat_id=0)
        with queue._queue_lock:
            case.host.pending.append(_queued(task_id, root_task_id=task_id))

    def cut():
        assert not case.host.pending
        enqueue_fixture("fresh")
        if manual:
            row = restart_returns.prepare_forwarding_owner_restart(root)
            server_restart._LAST_RETURN_TX["id"] = row["transaction_id"]
            stopped.set()  # before reading the earlier question, unlike the spell_folders seam
            server_restart._prepare_owner_restart_returns(SimpleNamespace(RUNNING=case.host.running))
        elif door in {"apply-stamp-first", "apply-aborted-spent-read-gap"}:
            cuts.append(queue.name_queue_returns(workers.PENDING))
        else:
            assert control._stop_repo_writers("smart") == []  # before checking/applying the checkout
        if not cuts:
            outgoing.append(recovery.active_restart_transaction(root)["transaction_id"])
        enqueue_fixture("after-cut")

    if manual:
        retain = queue_snapshot._retain_snapshot_pending

        def retain_after_stop(*args, **kwargs):
            cut()
            return retain(*args, **kwargs)

        m.setattr(queue_snapshot, "_retain_snapshot_pending", retain_after_stop)
    else:
        spell = project_lease.spell_folders

        def spell_after_cut(rows):
            m.setattr(project_lease, "spell_folders", spell)  # one stop, in this restore: every later reading is real
            cut()
            return spell(rows)

        m.setattr(project_lease, "spell_folders", spell_after_cut)

    if door == "apply-late-publisher":
        read = queue_snapshot._saved_envelope_rows
        missed = []

        def temporarily_unreadable(*args):
            if not missed:
                missed.append(True)
                raise OSError("fixture: unreadable pause index")
            return read(*args)

        m.setattr(queue_snapshot, "_saved_envelope_rows", temporarily_unreadable)

    assert queue.restore_pending_from_snapshot(waiting=lambda *_: True, stop_requested=stopped.is_set) == 4
    if door == "apply-late-publisher":
        assert not recovery._read_restart_transaction(root, first).get("returns_restored_at")
    assert queue.publish_queue_snapshot(reason="pre_restart_exit") is True
    if not manual:
        assert recovery._read_restart_transaction(root, first)["returns_restored_at"]
    if cuts:
        outgoing.append("prepared-after-spend")
        restart_retention.prepare_restart_returns(root, {}, cuts[0], transaction_id=outgoing[0])
    receipt = recovery._read_restart_transaction(root, outgoing[0])
    assert receipt["queue_ids"] == ["fresh"] and receipt["queue_return_seen"] == ["fresh"]

    workers.open_repo_writer_admission()  # fresh writer gate (or the same generation when Apply aborts)
    aborted = door.startswith("apply-aborted")
    if not aborted:
        proved = door != "apply-no-ack"
        assert recovery.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(),
                                                          exit_code=42 if proved else 1) is proved
        m.setattr(recovery, "_PROCESS_GENERATION", "successor")
        stopped.clear()
        queue.RETURNS_NAMED.clear()
        case.host.pending.clear()
        queue_snapshot._RESTORED.clear()
        queue.init(root, restore_owed=True)
        recovery.receive_restart_return(root)
        if manual:  # the new generation must not retrigger the injected stop
            m.setattr(queue_snapshot, "_retain_snapshot_pending", retain)
        assert queue.restore_pending_from_snapshot() == 6
        assert queue.publish_queue_snapshot(reason="startup") is True

    expected = {"asker", "fresh", "queued", "saved-root"}
    if not manual:
        expected.add("child1")
    if aborted:
        expected.add("after-cut")  # never stopped; the new door's provisional selection has no effect here
    if door == "apply-no-ack":
        expected.clear()
    if door.endswith("read-gap"):
        # The first return is spent, but this generation still owes the exact child's handoff.
        # An unstarted Apply has not granted its own names and cannot make the incoming read best-effort.
        holder = recovery._path(root, "child1")
        read_text, reads, waits = Path.read_text, [], []

        def read(path, *args, **kwargs):
            if path == holder:
                reads.append(path)
                if len(reads) == 1:
                    raise PermissionError("the selected handoff temporarily cannot be read")
            return read_text(path, *args, **kwargs)

        def wait(code, _detail):
            assert not case.host.running and reads == [holder]
            waits.append(code)
            return True

        with m.context() as fault:
            fault.setattr(Path, "read_text", read)
            server_boot.restore_delegated_work(root, case.host.pending, Mock(side_effect=wait), lambda: False)
        assert waits == ["restart_record"] and reads == [holder, holder]
        assert recovery.active_restart_transaction(root)["status"] == "prepared"
        assert recovery._read(root, "child1")["status"] == "pre_adopted"
    else:
        assert recovery.pre_adopt_planned_handoffs(root, case.host.pending) == expected & {"child1"}
    asker = next(task for task in case.host.pending if task["id"] == "asker")
    assert owner_wait.restore_owner_wait_allowed(root, asker, strict=True) == ("asker" in expected)
    sent = _free_workers(case.host, m, count=6)
    for _ in range(3):
        workers.assign_tasks()
    assert sorted(row["id"] for row in sent) == sorted(expected)
    assert all(row["_owner_wait_resume"]["wait_id"] == case.wait["wait_id"] for row in sent if row["id"] == "asker")


@pytest.mark.parametrize("prepared", [True], indirect=True, ids=["project"])
@pytest.mark.parametrize("carrier", ["working", "pause", "owner_wait"])
def test_planned_authority_never_stands_in_for_the_loops_own_carrier(prepared, monkeypatch, carrier):
    """The loop resumes its first present carrier; an unprovable one keeps the Project hold.

    Producer trace: a preserved successor copies its dispatched row (workers.kill_workers
    ``dict(task)``), and dispatch pops neither an older saved-work locator nor a consumed
    pause grant; an owner wait is added by the same planned restart. Planned authority
    releases only a row that carries none of them (#1716 governing-carrier seam).
    """
    case = prepared
    restore(case)
    assert recovery.pre_adopt_planned_handoffs(case.host.root, case.host.pending) == {"child1"}
    task = case.host.pending[0]
    task.update({
        "working": {"_working_recovery": {"source_task_id": "child1", "from_attempt": 0, "cause": "restart"}},
        "pause": {"_budget_pause_resume": {"pause_id": "p-old", "grant_id": "g-old"}},
        "owner_wait": {"_owner_wait_resume": {"wait_id": "w-old", "restart_transaction_id": "another"}},
    }[carrier])
    assert recovery.planned_handoff_resume_allowed(case.host.root, task)  # the planned proof itself is valid
    sent = worker(case.host, monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    assert not sent and not case.host.running
    if carrier != "owner_wait":  # a refused cold wait follows its own shutdown custody
        [held] = case.host.pending
        assert held["_project_admission_restore_hold"]
