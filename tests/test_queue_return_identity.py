"""A transfer keeps the admitted identity and source. Only ordinary Resume can authorize dispatch."""
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from ouroboros import projects_registry, working_checkpoint
from ouroboros.gateway.tasks import _create_task_from_body
from ouroboros.task_results import load_task_result
from ouroboros.work_stop import current_stop
from supervisor import queue, queue_return, queue_transfer as transfer, task_admission, workers
from tests._queue_transfer import INTENT, _land, _pending, _results, _save, _switch, _task, _verified_return, _write
from tests._queue_transfer import _second_attempt
from tests._queue_transfer import profile as profile
from tests._queue_transfer import root as root
from tests._store_shared import release_store_handles
from tests._swarm_host import host as host
from tests.worker_pool_support import worker


@pytest.mark.parametrize("check_only", [False, True])
def test_payer_alias_keeps_its_spelling(root, check_only):
    alias = str(root / "state" / "..")
    _save(root, _task("job", metadata={"budget_drive_root": alias}))
    _results(root, job={"budget_drive_root": alias})
    transfer.freeze(root, intent=INTENT, check_only=check_only)
    if not check_only:
        _land(root, transfer.isolate(root, intent=INTENT))
        _results(root, job={"task_attempt": 1, "execution_owner": {
            "task_id": "job", "task_attempt": 1, "data_root": alias}})
        queue_return.before_restore(root)
    assert _pending(root)["job"]["metadata"]["budget_drive_root"] == alias


@pytest.mark.parametrize("foreign", ["state", "unreadable\0root"])
def test_other_or_unverifiable_payer_refuses_transfer(root, foreign):
    address = str(root / foreign)
    _save(root, _task("job", budget_drive_root=address))
    with pytest.raises(ValueError, match="payer"):
        transfer.freeze(root, intent=INTENT)
    _switch(root, _task("job"))
    _results(root, job={"task_attempt": 1, "execution_owner": {
        "task_id": "job", "task_attempt": 1, "data_root": address}})
    with pytest.raises(ValueError, match="payer"):
        queue_return.before_restore(root)


@pytest.mark.parametrize("metadata", [{}, {"attempt": 2}, {"task_attempt": "user label"}],
                         ids=["ordinary", "caller-attempt", "caller-task-attempt"])
def test_api_folder_receipt_survives_return_and_one_mock_handoff(host, tmp_path, monkeypatch, metadata):
    drive, folder = host.root, tmp_path.resolve() / "garden"
    folder.mkdir()
    projects_registry.create_project(drive, "garden", working_dir=str(folder), settings={})
    request = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(
        drive_root=drive, repo_dir=workers.REPO_DIR))})
    response = _create_task_from_body(request, {"task_id": "job", "description": "Check seedlings",
                                               "workspace_root": str(folder), "memory_mode": "empty",
                                               "metadata": metadata})
    assert response.status_code == 200, response.body
    [row] = transfer.read_inputs(drive).snapshot["pending"]
    card = load_task_result(drive, "job", strict=True)
    basis = card["_project_admission"]
    assert basis["workspace_claims"]["owners"][0][0] == "garden"
    frozen = row["task"]["_project_admission"]
    assert frozen["frozen"] and "workspace_claims" not in frozen
    assert not queue_return.check_result(drive, "pending", row, card)
    assert row["task"]["_attempt"] == 1 and "admitted_dispatch_attempt" not in card
    for wrong in ({"task_attempt": 2}, {"_attempt": 2}, {"admitted_dispatch_attempt": 2},
                  {"execution_owner": {"task_id": "job", "task_attempt": 2}}):
        with pytest.raises(ValueError, match="attempt|dispatch|executor"):
            queue_return.check_result(drive, "pending", row, {**card, **wrong})
    for change in ({"routing_generation": basis["project"]["routing_generation"] + 1},
                   {"routing_incarnation": "replacement"}):
        wrong = {**basis, "project": {**basis["project"], **change}}
        with pytest.raises(ValueError, match="project_admission"):
            queue_return.check_result(drive, "pending", row, {**card, "_project_admission": wrong})
    with pytest.raises(ValueError, match="Project basis"):
        wrong = {**basis, "workspace_claims": {}}
        queue_return.check_result(drive, "pending", row, {**card, "_project_admission": wrong})
    with pytest.raises(ValueError, match="receipt"):
        queue_return.check_result(drive, "pending", row, {**card, "api_admission": {"token": "another"}})

    host.pending.clear()
    release_store_handles(drive)
    with monkeypatch.context() as cold:
        cold.setattr(queue, "INITIALIZED", False)
        cold.setattr(transfer, "_COLD", {})
        _write(drive / "state/switch_intent.json", INTENT)
        transfer.freeze(drive, intent=INTENT)
        step = transfer.isolate(drive, intent=INTENT)
        _land(drive, step)
        _verified_return(drive, step)
        held = _pending(drive)["job"]
        assert held["admitted_dispatch"] == "none" and current_stop(held)
        for key, value in metadata.items():
            assert held["metadata"][key] == card["metadata"][key] == value
    queue.init(drive)
    assert queue.restore_pending_from_snapshot() == 1
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent and current_stop(host.pending[0])
    assert queue.resume_budget_paused_task("job")["ok"]
    workers.assign_tasks()
    workers.assign_tasks()
    [issued] = sent
    assert issued["_project_admission"] == frozen and issued["workspace_root"] == str(folder)
    assert issued["_admission_owner_token"] == card["api_admission"]["token"]


def test_only_a_legacy_result_can_prove_its_attempt_from_metadata(root):
    task = _task("job")
    _switch(root, task)
    card = {"status": "completed", "chat_id": 1, "metadata": {"attempt": 1}}
    api = {"token": task["_admission_owner_token"], "status": "accepted"}
    for wrong in ({"api_admission": api}, {"metadata": {"attempt": 2}}):
        _results(root, job={**card, **wrong})
        with pytest.raises(ValueError, match="attempt"):
            queue_return.before_restore(root)
    _results(root, job=card)
    queue_return.before_restore(root)
    assert not _pending(root)


@pytest.mark.parametrize("kind", ["direct", "presence"])
def test_first_turn_zero_is_the_live_predecessor_only(root, kind):
    task = _second_attempt(root, "turn", kind)
    _switch(root, task)
    owner = {"kind": kind, "task_id": "turn", "task_attempt": 0}
    card = {"task_attempt": 0, "execution_owner": owner, "chat_id": 1}
    for change in ({"status": "failed"}, {"admitted_dispatch_attempt": 1},
                   {"execution_owner": {**owner, "kind": "pooled"}}, {"execution_owner": None}):
        _results(root, turn={**card, **change})
        with pytest.raises(ValueError, match="attempt"):
            queue_return.before_restore(root)
    _results(root, turn=card)
    queue_return.before_restore(root)
    held = _pending(root)["turn"]
    assert current_stop(held) and held["_working_recovery"] == task["_working_recovery"]
    assert not task_admission.working_resume_refusal(held, root)
    held["_working_recovery"]["source_ref"]["sha256"] = "0" * 64
    assert task_admission.working_resume_refusal(held, root) == "saved_work_unverified"


def test_relay_preserves_first_save_but_only_second_is_the_predecessor(root):
    second = _second_attempt(root, "job")
    card = {"task_attempt": 2, "admitted_dispatch_attempt": 2, "chat_id": 1}
    _results(root, job=card)
    third = {**second, "_attempt": 3}
    assert working_checkpoint.attach_recovery(root, third, source_task_id="job", from_attempt=2,
                                              cause="worker_crash", prior_task=second)
    relay = third["_working_recovery"]
    assert relay["from_attempt"] == 1 and relay["continued_from_attempt"] == 2
    for change in ({"continued_from_attempt": 1}, {"target_attempt": 4}, {"target_task_id": "other"},
                   {"continued_from_task_id": "other"}, {"source_task_id": "other"}, {"from_attempt": True}):
        _save(root, {**third, "_working_recovery": {**relay, **change}})
        with pytest.raises(ValueError, match="working source"):
            transfer.freeze(root, intent=INTENT)
    _switch(root, third)
    for change in ({"task_attempt": 1}, {"status": "completed"}):
        _results(root, job={**card, **change})
        with pytest.raises(ValueError, match="attempt"):
            queue_return.before_restore(root)
    _results(root, job=card)
    queue_return.before_restore(root)
    held = _pending(root)["job"]
    assert current_stop(held) and held["_working_recovery"] == relay
    assert not task_admission.working_resume_refusal(held, root)
