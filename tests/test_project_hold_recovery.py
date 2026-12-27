"""Accepted Project work: real promotion → restore → assignment and read models."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

from tests.worker_pool_support import affirm_ready, fixed_pool

import pytest

from ouroboros import projects_registry as registry
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import queue, state, workers
from tests.test_swarm_host_admission import host  # noqa: F401
from tests._bindings import load_bindings, save_bindings
from tests._store_shared import delete_result, unreadable_result
from tests.test_pending_deadline_continuations import expiry  # noqa: F401



def accepted(host, tmp_path, tid="held"):  # noqa: F811
    from supervisor.events_project_routing import _handle_promote_chat_to_task

    folder = tmp_path / "prepared"
    folder.mkdir(exist_ok=True)
    if not registry.get_project(host.root, "target"):
        registry.create_project(host.root, "target", name="Original Project", working_dir=str(folder))
    answer = _handle_promote_chat_to_task({"task_id": tid, "routing_token": tid + "-token",
        "objective": "Continue the original work", "project_id": "target", "chat_id": 1}, host.ctx)
    assert answer["status"] == "scheduled"
    return next(row for row in host.pending if row["id"] == tid)


def restore_unreadable(host):  # noqa: F811
    path = registry._registry_path(host.root)
    original = path.read_bytes()
    assert queue.persist_queue_snapshot()
    path.write_text("{torn", encoding="utf-8")
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    assert host.pending[0]["_project_admission_restore_hold"]
    assert queue.persist_queue_snapshot()
    return path, original


def resume_after_app_stop(host, *task_ids):  # noqa: F811
    """Owner-approved Quit/crash policy: verification healing alone cannot dispatch.

    Tests of subsequent admission explicitly Resume the named accepted tasks;
    the real selection still checks all independent no-dispatch/money guards.
    """
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact

    for task_id in task_ids:
        row = next(task for task in host.pending if task["id"] == task_id)
        assert budget_hold_fact(row)["reason"] == HOLD_SAVED_WORK
        answer = queue.resume_budget_paused_task(task_id)
        assert answer["ok"], answer


def worker(host, monkeypatch):  # noqa: F811
    sent = []
    # These consumers finish each task on slot 0 before assigning the next one.
    # Keep demand reconciliation inside this fake pool: no new process starts.
    fixed_pool(monkeypatch)
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=lambda _event: None))
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    workers.WORKERS[0] = affirm_ready(SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
        in_q=SimpleNamespace(put=lambda row: sent.append(copy.deepcopy(row))
                             if row.get("type") != "worker_quiescence" else None)))
    return sent


def test_same_id_recovers_once_with_original_resources_and_visible_wait(host, tmp_path, monkeypatch):  # noqa: F811
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.task_status import effective_task_result

    prepared = copy.deepcopy(accepted(host, tmp_path))
    path, original = restore_unreadable(host)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent and not host.attempts
    stored = load_task_result(host.root, "held")
    detail = effective_task_result(host.root, stored, materialize_artifacts=False)
    assert detail["status"] == "scheduled"
    assert detail["project_admission_hold"]["label"] == "Waiting for Project verification"
    availability = {}
    census = _chat_activities_snapshot_safe(host.root, availability=availability)
    assert next(row for row in census if row["activity_id"] == "held")["project_admission_hold"]
    for stamp in ("2000-01-01T00:00:00Z", "invalid", None):
        snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        snap["ts"] = stamp
        queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snap), encoding="utf-8")
        host.pending.clear()
        assert queue.restore_pending_from_snapshot() == 1
        assert host.pending[0]["_project_admission"] == prepared["_project_admission"]
    path.write_bytes(original)
    workers.assign_tasks()
    assert not sent
    resume_after_app_stop(host, "held")
    workers.assign_tasks()
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"]
    assert sent[0]["workspace_root"] == prepared["workspace_root"]
    assert sent[0]["drive_root"] == prepared["drive_root"]
    assert sent[0]["_project_admission"] == prepared["_project_admission"]
    assert not sent[0].get("_project_admission_restore_hold") and not host.attempts
    assert not effective_task_result(host.root, load_task_result(host.root, "held"),
                                     materialize_artifacts=False)["project_admission_hold"]
    # A Project task's completion without its artifact outcome is still finalizing, and
    # while the queue lists it the overlay is the explicit empty hold.
    write_task_result(host.root, "held", "completed", result="Done.")
    finalizing = effective_task_result(host.root, load_task_result(host.root, "held"), materialize_artifacts=False)
    assert (finalizing["status"], finalizing["artifact_status"], finalizing["child_status"]) == (
        "running", "finalizing", "completed")
    assert finalizing["project_admission_hold"] == {}
    # Terminal artifact evidence settles the result even while the queue still lists it.
    # This tests result finality, not the worker's separate queue-departure mechanism.
    write_task_result(host.root, "held", "completed", result="Done.", artifact_status="ready_no_changes")
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert "held" in {row.get("id") or row.get("task_id") for row in snap["running"]}
    settled = effective_task_result(host.root, load_task_result(host.root, "held"), materialize_artifacts=False)
    assert settled["status"] == "completed" and settled["artifact_status"] == "ready_no_changes"
    assert "project_admission_hold" not in settled


@pytest.mark.parametrize("guard", ["owner_hold", "reservation",
                                  "missing_result"])
def test_recovery_preserves_independent_guards(host, tmp_path, monkeypatch, guard):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    sent = worker(host, monkeypatch)
    path.write_bytes(original)
    [held] = host.pending
    basis = copy.deepcopy(held["_project_admission"])
    if guard == "owner_hold":
        held["_owner_hold"] = {"reason": "owner paused"}
    elif guard == "budget_pause":
        held["_budget_pause"] = {"status": "paused_before_dispatch", "auto_resume": False}
    elif guard == "budget_root":
        queue.BUDGET_ROOT_FENCES["held"] = {"status": "active"}
    elif guard == "acceptance":
        queue.ACCEPTANCE_FENCES["held"] = {"status": "sealed"}
    elif guard == "reservation":
        queue.ADMISSION_RESERVATIONS["held"] = "foreign"
    elif guard == "running":
        write_task_result(host.root, "held", "running")
    elif guard == "missing_result":
        delete_result(host.root, "held")
    elif guard == "unreadable_result":
        unreadable_result(monkeypatch, "held")
    elif guard == "started":
        write_task_result(host.root, "held", "scheduled", started_at="2026-01-01T00:00:00Z")
    elif guard == "deadline":
        held["deadline_at"] = "2000-01-01T00:00:00Z"
    elif guard in {"null", "malformed"}:
        held["_project_admission"] = None if guard == "null" else ["raw"]
        basis = copy.deepcopy(held["_project_admission"])
    elif guard in {"missing_workspace", "retargeted_workspace"}:
        folder = tmp_path / "prepared"
        folder.rmdir()
        if guard == "retargeted_workspace":
            elsewhere = tmp_path / "elsewhere"
            elsewhere.mkdir()
            folder.symlink_to(elsewhere, target_is_directory=True)
    elif guard == "missing_drive":
        held["drive_root"] = str(tmp_path / "gone")
    workers.assign_tasks()
    assert not sent and not host.attempts
    assert host.pending[0]["_project_admission"] == basis
    if guard in {"owner_hold", "budget_pause", "budget_root"}:
        assert not host.pending[0].get("_project_admission_restore_hold")
    else:
        assert host.pending[0]["_project_admission_restore_hold"]


@pytest.mark.parametrize("change", ["delete", "remove", "incarnation"])
def test_real_authority_loss_never_redirects_and_failed_terminal_write_retains(host, tmp_path, monkeypatch, change):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    if change == "delete":
        registry.begin_project_deletion(host.root, "target")
    else:
        path.write_text('{"projects": []}', encoding="utf-8")
        if change == "incarnation":
            registry.create_project(host.root, "target", working_dir=str(tmp_path / "prepared"))
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent and host.pending[0]["_terminalization_retry"]
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.task_results.write_task_result", lambda *_a, **_k: False)
        workers.assign_tasks()
    assert not sent and host.pending
    workers.assign_tasks()
    assert not sent and not host.pending
    result = load_task_result(host.root, "held")
    assert result["status"] == "failed" and result.get("admission_outcome") != "never_admitted"


def test_snapshot_clear_failure_retains_hold_then_revalidates(host, tmp_path, monkeypatch):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    sent = worker(host, monkeypatch)
    resume_after_app_stop(host, "held")
    hold = copy.deepcopy(host.pending[0]["_project_admission_restore_hold"])
    with monkeypatch.context() as patch:
        patch.setattr(queue, "publish_queue_snapshot", lambda **_k: False)
        workers.assign_tasks()
    assert not sent and host.pending[0]["_project_admission_restore_hold"] == hold
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"]


def test_batch_revalidation_reads_registry_once_and_healthy_sibling_progresses(host, tmp_path, monkeypatch):  # noqa: F811
    from ouroboros import project_admission

    accepted(host, tmp_path)
    accepted(host, tmp_path, "second")
    path, original = restore_unreadable(host)
    queue.enqueue_task({"id": "main", "type": "task", "chat_id": 1, "text": "Independent work"})
    sent = worker(host, monkeypatch)
    reads = []
    read = project_admission._strict_admission_snapshot
    def observed(*args, **kwargs):
        reads.append(queue._queue_lock._is_owned())
        return read(*args, **kwargs)
    monkeypatch.setattr(project_admission, "_strict_admission_snapshot", observed)
    workers.assign_tasks()
    assert reads == [True] and [row["id"] for row in sent] == ["main"]
    path.write_bytes(original)
    workers.WORKERS[0].busy_task_id = None
    resume_after_app_stop(host, "held", "second")
    workers.assign_tasks()
    assert reads == [True, True] and [row["id"] for row in sent] == ["main", "held"]


def test_held_row_recovers_beside_a_room_with_malformed_routing(host, tmp_path, monkeypatch):  # noqa: F811
    """R4: an unrelated room's malformed routing field does not block the held room's release."""
    prepared = copy.deepcopy(accepted(host, tmp_path))
    registry.create_project(host.root, "other", name="Other")
    path, original = restore_unreadable(host)
    data = json.loads(original)
    next(row for row in data["projects"] if row["id"] == "other")["routing_generation"] = "0"
    path.write_text(json.dumps(data), encoding="utf-8")
    sent = worker(host, monkeypatch)
    resume_after_app_stop(host, "held")
    workers.assign_tasks()
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"] and not host.pending
    assert sent[0]["_project_admission"] == prepared["_project_admission"]


def test_stop_during_project_hold_wins_recovery(host, tmp_path, monkeypatch):  # noqa: F811
    from ouroboros.cancel_intents import request_cancel

    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    sent = worker(host, monkeypatch)
    resume_after_app_stop(host, "held")
    request_cancel(host.root, "held", reason="owner stopped")
    for _pass in range(2):  # they start a resumed row (the test above); only its Stop keeps this one back
        workers.assign_tasks()
    assert not sent and [row["id"] for row in host.pending] == ["held"]
    queue.drive_cancel_intent_scope("held")
    assert not sent and not host.pending
    assert load_task_result(host.root, "held")["status"] == "cancelled"


@pytest.mark.parametrize("closed", [False, True])
def test_a_held_row_admitted_before_its_project_existed_is_released_unless_that_project_closed(
        host, monkeypatch, closed):  # noqa: F811
    registry.create_project(host.root, "unrelated")
    basis = registry.project_scope_admission(host.root, project_id="scope-only")
    assert not queue.enqueue_task({"id": "held", "type": "task", "text": "work", "chat_id": 1, "root_task_id": "held",
                                   "project_id": "scope-only"}, project_admission=basis).get("_admission_blocked")
    write_task_result(host.root, "held", "scheduled", project_id="scope-only", chat_id=1)
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    registry.create_project(host.root, "scope-only")
    if closed:
        registry.begin_project_deletion(host.root, "scope-only")
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    if closed:
        assert not sent and host.pending[0]["_terminalization_retry"]["trigger"] == "project_routing_fence"
        return
    resume_after_app_stop(host, "held")
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"] and sent[0]["_project_admission"]["project"] is None


@pytest.mark.parametrize("stamp", ["2000-01-01T00:00:00Z", "invalid", None])
def test_first_restore_of_old_project_row_keeps_original_custody(host, tmp_path, monkeypatch, stamp):  # noqa: F811
    accepted(host, tmp_path)
    assert queue.persist_queue_snapshot()
    alive = queue.QUEUE_SNAPSHOT_PATH.with_name("queue.alive")
    snap = json.loads(alive.read_text(encoding="utf-8"))
    snap["ts"] = stamp
    alive.write_text(json.dumps(snap), encoding="utf-8")
    host.pending.clear()
    assert queue.restore_pending_from_snapshot() == 1
    assert host.pending[0]["_project_admission_restore_hold"]
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent
    resume_after_app_stop(host, "held")
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["held"]


@pytest.mark.parametrize("dispatch", [None, "none", "possible"])
def test_schedule_requires_its_positive_original_no_dispatch_receipt(host, tmp_path, monkeypatch, dispatch):  # noqa: F811
    task = accepted(host, tmp_path)
    task["metadata"] = {"schedule_occurrence": {"schedule_id": "schedule", "token": "original"}}
    if dispatch is not None:
        write_task_result(host.root, "held", "scheduled", schedule_admission={
            "token": "original", "schedule_id": "schedule", "dispatch": dispatch, "task": copy.deepcopy(task),
        })
    path, original = restore_unreadable(host)
    sent = worker(host, monkeypatch)
    path.write_bytes(original)
    if dispatch == "none":
        resume_after_app_stop(host, "held")
    workers.assign_tasks()
    if dispatch == "none":
        assert [row["id"] for row in sent] == ["held"]
        assert load_task_result(host.root, "held")["schedule_admission"]["dispatch"] == "possible"
    else:
        assert not sent and host.pending[0]["_project_admission_restore_hold"]


@pytest.mark.parametrize("field", ["acceptance_fences", "budget_root_fences"])
def test_invalid_independent_snapshot_fence_cannot_be_cleared_by_project_recovery(host, tmp_path, monkeypatch, field):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    snap = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    snap[field] = ["invalid"]
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snap), encoding="utf-8")
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    path.write_bytes(original)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    from ouroboros.work_stop import continuation_refusal
    assert not sent and continuation_refusal(host.pending[0])
    assert not host.pending[0].get("_owner_hold")


@pytest.mark.parametrize(("back", "frozen"), [(True, True), (False, False)])
def test_room_rebind_and_back_cannot_redirect_original_preparation(host, tmp_path, monkeypatch, frozen, back):  # noqa: F811
    task = accepted(host, tmp_path)
    task["_project_admission"]["frozen"] = frozen
    prepared = copy.deepcopy(task)
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    registry.update_project(host.root, "target", working_dir=str(tmp_path / "elsewhere"))
    if back:
        registry.update_project(host.root, "target", working_dir=str(tmp_path / "prepared"))
    sent = worker(host, monkeypatch)
    if frozen:
        resume_after_app_stop(host, "held")
    workers.assign_tasks()
    workers.assign_tasks()
    if frozen:
        assert [row["id"] for row in sent] == [prepared["id"]]
        for key in ("_project_admission", "workspace_root", "drive_root", "text"):
            assert sent[0][key] == prepared[key]
    else:
        assert not sent and load_task_result(host.root, prepared["id"])["status"] == "failed"


@pytest.mark.parametrize(("readable", "dispatch"), [
    (False, "none"),
    (False, "stored_possible"),
    (False, "unreadable_receipt"),
    (False, "owner_pause"),
    (True, None),
    (True, "possible"),
    (True, "missing_receipt"),
    (True, "started"),
    (True, "panic"),
])
def test_held_deadline_keeps_custody_without_replay(host, tmp_path, monkeypatch, expiry, dispatch, readable):  # noqa: F811
    from supervisor.events_budget import HOLD_PANIC, HOLD_SAVED_WORK, budget_hold_fact, hold_budget_row

    task = accepted(host, tmp_path)
    if dispatch == "panic":
        hold_budget_row(task, reason=HOLD_PANIC, result_root=host.root)
    path, original = restore_unreadable(host)
    if readable:
        path.write_bytes(original)
    [held] = host.pending
    held["deadline_at"] = "2000-01-01T00:00:00Z"
    if dispatch is None:
        held.pop("admitted_dispatch", None)
    elif dispatch in {"none", "possible"}:
        held["admitted_dispatch"] = dispatch
    elif dispatch == "stored_possible":
        write_task_result(host.root, "held", "scheduled", admitted_dispatch="possible")
    elif dispatch == "missing_receipt":
        delete_result(host.root, "held")
    elif dispatch == "unreadable_receipt":
        unreadable_result(monkeypatch, "held")
    elif dispatch == "started":
        write_task_result(host.root, "held", "scheduled", started_at="2026-01-01T00:00:00Z")
    elif dispatch == "owner_pause":
        from supervisor.owner_pause_control import request_owner_pause

        assert request_owner_pause("held", request_id="held-pause")["ok"]
    sent = worker(host, monkeypatch)
    # Retention grants no execution; a positive never-started receipt still expires.
    if dispatch == "owner_pause":
        from ouroboros.work_stop import current_stop
        assert not budget_hold_fact(held)
        assert current_stop(held, {"budget": queue.BUDGET_ROOT_FENCES})["cause"] == "pause"
    else:
        assert budget_hold_fact(held)["reason"] == (HOLD_PANIC if dispatch == "panic" else HOLD_SAVED_WORK)
    for _ in range(2):
        queue.enforce_task_timeouts()
        workers.assign_tasks()
        expiry.reap()
    assert not sent and not host.attempts
    if dispatch == "none":
        assert not host.pending
        assert load_task_result(host.root, "held")["reason_code"] == "deadline"
    else:
        assert host.pending == [held]
        assert held.get("_terminalization_retry") is None
        if dispatch not in {"missing_receipt", "unreadable_receipt"}:
            stored = load_task_result(host.root, "held")
            assert stored["status"] == "scheduled" and stored.get("admission_outcome") != "never_admitted"


def test_unchanged_hold_does_not_rewrite_snapshot_but_changed_reason_does(host, tmp_path, monkeypatch):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()  # First failure projects its current cause.
    writes = []
    persist = queue.publish_queue_snapshot
    def observed(**kwargs):
        writes.append(kwargs)
        return persist(**kwargs)
    monkeypatch.setattr(queue, "publish_queue_snapshot", observed)
    workers.assign_tasks()
    workers.assign_tasks()
    assert not writes and not sent
    host.pending[0]["_project_admission"] = None
    workers.assign_tasks()
    # A carrier memory alone proves damaged is named so while the registry stays torn: its reason changed.
    assert len(writes) == 1
    assert host.pending[0]["_project_admission_restore_hold"]["reason"] == "project_assignment_unproven"
    assert "original" in host.pending[0]["_project_admission_restore_hold"]["detail"].lower()
    path.write_bytes(original)
    workers.assign_tasks()
    workers.assign_tasks()
    assert len(writes) == 1  # the readable registry reads the same refusal: nothing to rewrite


def test_replaced_binding_cannot_authorize_old_snapshot(host, tmp_path, monkeypatch):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    registry.create_project(host.root, "new-room")
    # Bindings are immutable through the production writer. Inject replacement
    # authority to prove an old snapshot cannot silently overrule it.
    bindings = load_bindings(host.root)
    bindings["bindings"]["held"]["project_id"] = "new-room"
    save_bindings(host.root, bindings)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent and host.pending[0]["_terminalization_retry"]
    assert host.pending[0]["project_id"] == "target"


def test_unwritten_acceptance_cancellation_keeps_project_custody(host, tmp_path, monkeypatch):  # noqa: F811
    accepted(host, tmp_path)
    queue.transition_acceptance_fence(action="begin", token="a" * 32, root_task_id="held", task_id="held")
    assert queue.persist_queue_snapshot()
    host.pending.clear()
    with monkeypatch.context() as patch:
        patch.setattr("ouroboros.task_results.write_task_result", lambda *_a, **_k: False)
        queue.restore_pending_from_snapshot()
    assert host.pending[0]["_terminalization_retry"]["status"] == "cancelled"
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent and not host.pending
    assert load_task_result(host.root, "held")["status"] == "cancelled"


def test_schedule_projection_cannot_clear_independent_owner_hold(host, tmp_path, monkeypatch):  # noqa: F811
    task = accepted(host, tmp_path)
    task["metadata"] = {"schedule_occurrence": {"schedule_id": "schedule", "token": "original"}}
    write_task_result(host.root, "held", "scheduled", schedule_admission={
        "token": "original", "schedule_id": "schedule", "dispatch": "none", "task": copy.deepcopy(task),
    })
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    host.pending[0]["_owner_hold"] = {"reason": "independent owner pause"}
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent and host.pending[0]["_owner_hold"] == {"reason": "independent owner pause"}
    assert not host.pending[0].get("_project_admission_restore_hold")


def test_a_named_schedule_born_project_continuation_returns_through_its_project_hold(host, tmp_path, monkeypatch):  # noqa: F811
    """#3192 on its Project shape: a scheduled Project work that ran and saved a step, named by an acknowledged
    restart, comes back with a Project verification hold but no "saved when the app stopped" hold; that hold is
    released by the same unlaunched-step proof, and the same task is sent again from its saved step."""
    from ouroboros import delegate_recovery, working_checkpoint as wc
    from supervisor.events_budget import budget_hold_fact
    from supervisor.restart_retention import prepare_restart_returns
    from tests._budget_pause_exact_helpers import _loop_ctx

    task = accepted(host, tmp_path)
    task["metadata"] = {"schedule_occurrence": {"schedule_id": "daily-review", "token": "occ-1"}}
    write_task_result(host.root, "held", "scheduled", schedule_admission={
        "token": "occ-1", "schedule_id": "daily-review", "dispatch": "none", "task": copy.deepcopy(task)})
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"]
    assert load_task_result(host.root, "held")["schedule_admission"]["dispatch"] == "possible"
    _ctx, limit = _loop_ctx(host.root, "held")
    wc.save_round(limit, "pre_effect")
    assert prepare_restart_returns(host.root, workers.RUNNING, workers.PENDING, transaction_id="tx-update") == {"held"}
    row = delegate_recovery._read_restart_transaction(host.root, "tx-update")
    delegate_recovery._write_restart_transaction(host.root, {**row, "status": "normal_exit_acknowledged", "exit_code": 42})

    monkeypatch.setattr(workers, "WORKERS", {})  # the fixture's slot is no process: nothing to tear down
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True)
    host.pending.clear()
    workers.RUNNING.clear()
    queue.restore_pending_from_snapshot()
    [returned] = host.pending
    assert budget_hold_fact(returned) is None, "no 'saved when the app stopped' hold on a named return"
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert [(row["id"], row["_attempt"]) for row in sent] == [("held", 2)]
    assert sent[0]["_working_recovery"]["cause"] == "restart" and not sent[0].get("_project_admission_restore_hold")
