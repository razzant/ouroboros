"""A restore refusal's end (#6742): the Project's cause in the result and its axes,
the folder collected or its absence recorded off Q, and one task_done so the chat
the task came from is told — the same ending for both doors, the registry readable
at restore (the fence terminal) and unreadable (the held marker's settle).

Run through scripts/safe_test.py; every root and file below is synthetic.
"""

from __future__ import annotations

from ouroboros import projects_registry as registry
from ouroboros.headless_status import ARTIFACT_TERMINAL_STATUSES
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import load_effective_task_result
from tests.test_project_semantic_admission import room, task  # noqa: F401 -- fixture and row builder
from tests.test_schedule_occurrence import q  # noqa: F401 -- the room fixture's queue


def _folder(tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "answer.txt").write_text("synthetic work", encoding="utf-8")
    return folder


def test_restore_refusal_ends_with_its_cause_and_a_collected_folder(room, monkeypatch, tmp_path):
    from supervisor import workers

    folder = _folder(tmp_path, "refused-work")
    emitted = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal",
                        lambda *a, **k: emitted.append((a, k)) or True)

    room.queue.enqueue_task(task("refused", workspace_root=str(folder)))
    write_task_result(room.root, "refused", "scheduled")
    assert room.queue.persist_queue_snapshot(reason="synthetic restart")
    registry.begin_project_deletion(room.root, "target")
    room.queue.init_queue_refs([], {}, {"value": 0})
    room.queue.restore_pending_from_snapshot()

    # The refusal's terminal carries the Project's cause in the result and its axes.
    stored = load_task_result(room.root, "refused")
    assert stored["status"] == "failed" and stored["reason_code"] == "project_routing_fence"
    assert stored["outcome_axes"]["execution"]["reason_code"] == "project_routing_fence"
    # The restore sweep looked at the folder off Q: a terminal artifact verdict, never finalizing.
    assert str(stored.get("artifact_status") or "").strip().lower() in ARTIFACT_TERMINAL_STATUSES
    # The row reads as ended, not running forever behind a finalizing artifact.
    effective = load_effective_task_result(room.root, "refused")
    assert effective["status"] == "failed" and effective.get("child_status") != "running"
    # The chat gets its line: exactly one task_done, carrying the cause.
    assert len(emitted) == 1
    args, kwargs = emitted[0]
    assert args[1] == "refused" and args[2] == "failed" and kwargs.get("reason_code") == "project_routing_fence"
    # The refused row is not retained for dispatch.
    assert not any(row.get("id") == "refused" for row in room.queue.PENDING)


def test_marker_settle_keeps_the_project_cause_and_sweeps_the_folder(tmp_path, monkeypatch):
    from supervisor import state
    from supervisor import queue, restore_refusal, workers

    state.init(tmp_path)
    state.save_state({"owner_chat_id": 1})
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "_audit_delegate_terminal_custody", lambda *a, **k: None)
    folder = _folder(tmp_path, "held-work")
    emitted = []
    monkeypatch.setattr(workers, "_emit_task_done_terminal",
                        lambda *a, **k: emitted.append((a, k)) or True)
    pending = [{"id": "held", "chat_id": 1, "type": "task", "text": "Synthetic admission",
                "project_id": "target", "root_task_id": "held", "workspace_root": str(folder),
                "_terminalization_retry": {"status": "failed", "reason": "The Project changed while held.",
                                           "trigger": "project_routing_fence_changed",
                                           "reconcile_delegate_custody": False}}]
    monkeypatch.setattr(workers, "PENDING", pending)
    write_task_result(tmp_path, "held", "scheduled")

    assert workers._retry_terminalization_pending() == (["held"], [])
    # The settle kept the Project's cause instead of the generic worker failure.
    stored = load_task_result(tmp_path, "held")
    assert stored["status"] == "failed" and stored["reason_code"] == "project_routing_fence_changed"
    assert stored["outcome_axes"]["execution"]["reason_code"] == "project_routing_fence_changed"
    assert len(emitted) == 1 and emitted[0][1].get("reason_code") == "project_routing_fence_changed"
    # The folder look was owed off Q: the assignment pass sweeps the stowed row.
    owed = restore_refusal.take_owed_refusal_file_ends()
    assert [row.get("id") for row in owed] == ["held"]
    restore_refusal.settle_refusal_file_ends(owed)
    stored = load_task_result(tmp_path, "held")
    assert str(stored.get("artifact_status") or "").strip().lower() in ARTIFACT_TERMINAL_STATUSES
    assert load_effective_task_result(tmp_path, "held")["status"] == "failed"
