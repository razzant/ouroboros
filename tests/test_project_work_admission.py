"""New committed work reopens its project once; running scheduled work needs no room binding."""
import dataclasses
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, memory_view, projects_registry, task_results
from tests.test_project_closure import CLOSED
from tests.test_schedule_occurrence import _project, _row, q as q


def snapshot(root):
    spec = dataclasses.replace(memory_view.ROLE_DEFAULTS["integrator"], room_id="1")
    result = memory_view.capture_memory_view(root, {"id": "main-turn", "chat_id": 1}, spec)
    assert result.active
    return result


def test_scheduled_work_reopens_and_holds_an_empty_room_in_my_other_conversations_without_binding_or_words(q, monkeypatch):
    work = []
    monkeypatch.setattr("ouroboros.project_placement.submit_project_write", lambda job: work.append(job) or True)
    project = _project(q)
    room = str(project["chat_id"])
    projects_registry.update_project(q.root, "proj", closed=CLOSED)
    _row(q, project_id="proj", chat_id=project["chat_id"], intent={"kind": "system_repo"})
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    [reopen] = work
    reopen()
    assert "closed" not in projects_registry.get_project(q.root, "proj")
    assert not projects_registry.project_binding_for_task(q.root, task["id"])
    rooms = lambda view: {item["room_id"]: (group, item) for group in view.conversations for item in group["rooms"]}  # noqa: E731
    assert room not in rooms(snapshot(q.root))  # admission is scheduled, not running yet

    # Replay the accepted scheduler receipt after the mind has closed the project again.
    projects_registry.update_project(q.root, "proj", closed=CLOSED)
    q.pending.clear()
    q.queue.check_scheduled_tasks()
    assert [row["id"] for row in q.pending] == [task["id"]]
    assert projects_registry.get_project(q.root, "proj")["closed"] == CLOSED
    task_results.write_task_result(q.root, task["id"], "running")
    group, live = rooms(snapshot(q.root))[room]
    assert group["running"] == [f"get_task_result(task_id='{task['id']}')"] and live["facts"]["rows"] == 0
    assert projects_registry.get_project(q.root, "proj")["closed"] == CLOSED

    task_results.write_task_result(q.root, task["id"], "completed", result="Finished")
    dialogue_store.append(q.root, "chat", {"chat_id": project["chat_id"], "direction": "system",
        "type": "task_summary", "task_id": task["id"], "text": "Completed", "ts": "2026-10-29T12:00:00Z"})
    done = snapshot(q.root)
    group, _item = rooms(done)[room]  # its open task fact holds the room; the work no longer runs
    assert not group["running"] and f"; host; task {task['id']}] " in memory_view.render_room(done)


@pytest.mark.parametrize("failure", ["admission", "receipt"])
def test_refused_scheduled_work_does_not_open_the_project(q, monkeypatch, failure):
    project = _project(q)
    projects_registry.update_project(q.root, "proj", closed=CLOSED)
    _row(q, project_id="proj", chat_id=project["chat_id"], intent={"kind": "system_repo"})
    if failure == "admission":
        monkeypatch.setattr(q.queue, "_consciousness_admission_block", lambda *a: ("test_refusal", "Not admitted"))
    else:
        monkeypatch.setattr(task_results, "patch_document", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    q.queue.check_scheduled_tasks()
    assert not q.pending
    assert projects_registry.get_project(q.root, "proj")["closed"] == CLOSED


@pytest.mark.parametrize("status", ["scheduled", "running"])
def test_only_the_first_committed_task_admission_reopens(tmp_path, status):
    projects_registry.create_project(tmp_path, "proj")
    projects_registry.update_project(tmp_path, "proj", closed=CLOSED)
    task_results.write_task_result(tmp_path, "new-task", "requested", project_id="proj")
    task_results.write_task_result(tmp_path, "new-task", status, _field_projector=lambda *_: None)
    assert projects_registry.get_project(tmp_path, "proj")["closed"] == CLOSED
    task_results.write_task_result(tmp_path, "new-task", status)
    assert "closed" not in projects_registry.get_project(tmp_path, "proj")
    projects_registry.update_project(tmp_path, "proj", closed=CLOSED)
    task_results.write_task_result(tmp_path, "new-task", status)
    task_results.write_task_result(tmp_path, "new-task", "completed")
    assert projects_registry.get_project(tmp_path, "proj")["closed"] == CLOSED


def test_first_running_record_cannot_reopen_a_later_close_after_direct_binding(tmp_path):
    from ouroboros.agent import OuroborosAgent
    from ouroboros.project_admission import direct_turn_basis

    room = projects_registry.create_project(tmp_path, "target")
    projects_registry.update_project(tmp_path, room["id"], closed=CLOSED)
    basis = direct_turn_basis(tmp_path, room["id"])
    projects_registry.bind_task_to_project(tmp_path, "one", room["id"], room["chat_id"],
                                           origin={"absent": "mid_task_no_origin"}, admission_basis=basis)
    assert "closed" not in projects_registry.get_project(tmp_path, room["id"])
    projects_registry.update_project(tmp_path, room["id"], closed=CLOSED)
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=tmp_path))
    assert OuroborosAgent._persist_running_record(actor, {"id": "one", "project_id": room["id"],
                                                           "chat_id": room["chat_id"], "_is_direct_chat": True,
                                                           "_project_admission": basis})
    latest = projects_registry.get_project(tmp_path, room["id"])
    assert latest["closed"] == CLOSED and latest["closures"] == 2


@pytest.mark.parametrize("winner", ["reopen", "later_close", "deletion"])
@pytest.mark.parametrize("status", ["scheduled", "running"])
def test_first_admission_reopens_only_its_observed_closure(tmp_path, monkeypatch, winner, status):
    from ouroboros import task_store
    from supervisor.queue import _queue_lock

    root = tmp_path
    room = projects_registry.create_project(root, "target")
    projects_registry.update_project(root, room["id"], closed=CLOSED)
    real_write, committed = task_store.prepared_write, []

    def write(write_once):
        stored = real_write(write_once)
        if stored.get("task_id") == "one" and stored.get("status") == status and not committed:
            assert not _queue_lock._is_owned()
            assert task_results.load_task_result(root, "one", strict=True)["status"] == status
            assert projects_registry.get_project(root, room["id"])["closed"] == CLOSED
            committed.append(stored["task_id"])
            # Race between the real task commit and the reopen; it cannot observe a new basis here.
            if winner == "later_close":
                projects_registry.update_project(root, room["id"], closed=None)
                projects_registry.update_project(root, room["id"], closed=CLOSED)
            elif winner == "deletion":
                projects_registry.begin_project_deletion(root, room["id"])
        return stored

    monkeypatch.setattr(task_store, "prepared_write", write)
    if status == "running":
        from ouroboros.agent import OuroborosAgent

        actor = SimpleNamespace(env=SimpleNamespace(drive_root=root))
        assert OuroborosAgent._persist_running_record(actor, {"id": "one", "project_id": room["id"],
                                                               "chat_id": room["chat_id"], "_is_direct_chat": True})
    else:
        assert task_results.write_task_result(root, "one", status, project_id=room["id"])["status"] == status
    assert committed == ["one"]
    latest = projects_registry.get_reserved_project(root, room["id"])
    assert latest.get("closed") == (None if winner == "reopen" else CLOSED)
    assert latest["closures"] == (2 if winner == "later_close" else 1)
    assert latest["lifecycle"] == ("deleting" if winner == "deletion" else "active")
