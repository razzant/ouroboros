"""Stored turns that a wake observes: a task result row as written, and my human's turn moved to a project."""
from __future__ import annotations

import hashlib

from ouroboros import consciousness_wake as wake
from tests._store_shared import read_result, result_exists, seed_result

T0 = 1_800_000_000.0


def _iso(ts):
    return wake._iso(ts)


def _write(root, task_id, **fields):
    """A task result row exactly as stored (``ts`` is the first write; nothing else is inferred)."""
    (root / "task_results").mkdir(exist_ok=True)
    row = read_result(root, task_id) if result_exists(root, task_id) else {
        "task_id": task_id, "_schema_version": 1, "metadata": {}, "description": f"do {task_id}"}
    row.update(fields)
    seed_result(root, task_id, row)
    return row


def _promoted_turn(root, task_id, *, placement=True, **fields):
    """My human's Main turn their move took to a project (the move's own binding, ``move_task_to_project``), ended as
    ``fields`` say. ``placement=False``: a turn typed in the project room, bound as its admission binds it
    (``worker_chat_lane``: no placement)."""
    from ouroboros.project_admission import direct_turn_basis
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(root, "fixture-project", name="Fixture project")
    text = "Please take this conversation work into a project."
    ref = {"chat_id": 1, "ts": _iso(T0 - 300), "client_message_id": "origin",
           "text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    birth = {"_is_direct_chat": True, "chat_id": project["chat_id"], "ts": _iso(T0 - 300),
             "updated_at": _iso(T0 - 30), "status": "failed", "description": "Fixture report",
             "reason_code": "provider_unavailable", "terminal_origin": "host_notice",
             "_execution_owner": {"kind": "direct", "lane": "project", "executor": "worker"}}
    if placement:
        move_task_to_project(root, task_id, project["id"], origin={"ref": ref, "text": text}, initiated_by="owner",
                             basis=placement_basis(root, task_id, project["id"]), running={}, pending=[])
    else:
        bind_task_to_project(root, task_id, project["id"], project["chat_id"],
                             origin={"ref": {**ref, "chat_id": project["chat_id"]}},
                             admission_basis=direct_turn_basis(root, project["id"]))
    return _write(root, task_id, **{**birth, **fields})
