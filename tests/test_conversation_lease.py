"""Root intake lifecycle for hidden chat_id=0 roots moved into a Project room."""

from __future__ import annotations

import json
from types import SimpleNamespace

from ouroboros import conversation_lease, owner_mailbox, project_placement, projects_registry, task_results
from ouroboros.server_owner_routing import _route_project_chat_to_running_task


def test_moved_hidden_root_intake_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setattr("supervisor.queue.persist_queue_snapshot", lambda **_k: True)
    project = projects_registry.create_project(tmp_path, "harbor", name="Harbor", settings={})
    chat_id = int(project["chat_id"])

    tid = task_results.new_task_id()
    task = {
        "id": tid,
        "type": "task",
        "chat_id": 0,
        "delegation_role": "root",
        "root_task_id": tid,
        "_attempt": 1,
        "_phase_generation": "g1",
        "metadata": {"work_kind": "owner"},
    }
    running = {tid: {"task": task, "attempt": 1, "phase_generation": "g1"}}
    task_results.write_task_result(tmp_path, tid, "running", **task_results.initial_card(task))

    basis = project_placement.placement_basis(tmp_path, tid, "harbor")
    moved = project_placement.move_task_to_project(
        tmp_path, tid, "harbor", origin={"absent": "mid_task_no_origin"},
        basis=basis, running=running, pending=[], settings={},
    )
    assert moved["status"] == "delivered" and running[tid]["task"]["chat_id"] == 0

    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, PENDING=[])
    intake_path = conversation_lease._intake_path(tmp_path, tid)
    assert not intake_path.exists()
    assert _route_project_chat_to_running_task(ctx, chat_id, "while preparing", "m1") == tid

    loop_ctx = SimpleNamespace(drive_root=tmp_path, task_id=tid, task_attempt=1, task_metadata=task["metadata"])
    with conversation_lease.root_intake(tmp_path, task):
        fact = json.loads(intake_path.read_text(encoding="utf-8"))
        assert fact["accepting"] is True and fact["conversation_key"] == conversation_lease.LOCAL_RESULT_INTAKE
        assert _route_project_chat_to_running_task(ctx, chat_id, "while open", "m2") == tid
        conversation_lease.follow_loop_admission(loop_ctx, False)
        assert json.loads(intake_path.read_text(encoding="utf-8"))["accepting"] is False
        assert _route_project_chat_to_running_task(ctx, chat_id, "after final drain", "m3") == ""

    assert _route_project_chat_to_running_task(ctx, chat_id, "after loop close", "m4") == ""

    running[tid]["phase_generation"] = task["_phase_generation"] = "g2"
    assert _route_project_chat_to_running_task(ctx, chat_id, "fresh handoff", "m5") == tid
    assert conversation_lease.open_root_intake(tmp_path, task) is True
    monkeypatch.setattr(conversation_lease, "_writer_alive", lambda _pid: False)
    assert _route_project_chat_to_running_task(ctx, chat_id, "stale writer", "m6") == ""

    running[tid]["phase_generation"] = task["_phase_generation"] = "g3"
    assert _route_project_chat_to_running_task(ctx, chat_id, "after stale handoff", "m7") == tid

    landed = [
        row["text"]
        for row in owner_mailbox.mail_records(owner_mailbox._mailbox_path(tmp_path, tid))
        if row.get("kind") == owner_mailbox.KIND_OWNER_TEXT
    ]
    assert landed == ["while preparing", "while open", "fresh handoff", "after stale handoff"]
