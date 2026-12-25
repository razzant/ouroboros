"""Competing real placement doors and deletion, ordered at the commit boundary."""

import asyncio
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import pytest

from ouroboros import project_placement as placement, projects_registry as registry
from ouroboros.projects_registry import (
    begin_project_deletion, create_project, get_project, project_binding_for_task,
)
from tests import _dialogue as dialogue_test
from tests.test_swarm_host_admission import host, rows  # noqa: F401



def move(host, entrance, pid):  # noqa: F811
    if entrance == "owner":
        from ouroboros.gateway.projects import api_project_from_task

        async def body():
            return {"task_id": "one", "project_id": pid, "name": pid.title()}

        request = SimpleNamespace(json=body, app=SimpleNamespace(state=SimpleNamespace(drive_root=host.root)))
        response = asyncio.run(api_project_from_task(request))
        return response.status_code, json.loads(response.body)
    result = mind_move(host, project_name=pid.title(), project_id=pid)
    [receipt] = [row for row in rows(host.root / "logs/chat_annotations.jsonl")
                 if row.get("action") == "ensure_project_scope"]
    return result, receipt


def mind_move(host, work="one", **target):  # noqa: F811
    from ouroboros.tools.control_delegation import _move_to_project
    from supervisor.events_project_routing import _handle_ensure_project_scope

    ctx = SimpleNamespace(task_id=work, task_metadata={}, task_contract={}, project_id="",
                          drive_root=host.root, budget_drive_root=host.root, pending_events=[],
                          event_queue=SimpleNamespace(put_nowait=lambda event: _handle_ensure_project_scope(event, host.ctx)))
    result = _move_to_project(ctx, **target)
    assert ctx.project_id == "", "placement cannot relabel the running folder/lease"
    return result


@pytest.mark.parametrize("winner", ["owner", "mind"])
def test_button_and_mind_capture_unbound_then_commit_one_placement(host, monkeypatch, winner):  # noqa: F811
    task = {"id": "one", "root_task_id": "one", "chat_id": 1, "workspace_root": "unchanged"}
    host.running["one"] = {"task": task}
    before = copy.deepcopy(task)
    ready, committed = Barrier(2), Event()
    real_move = placement.move_task_to_project
    captured = []

    def interleave(root, tid, pid, **kwargs):
        captured.append(copy.deepcopy(kwargs["basis"]))
        ready.wait(timeout=10)
        if pid != winner:
            assert committed.wait(10), "winning placement never returned"
        try:
            return real_move(root, tid, pid, **kwargs)
        finally:
            if pid == winner:
                committed.set()

    monkeypatch.setattr(placement, "move_task_to_project", interleave)
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(move, host, "owner", "owner")
        mind = pool.submit(move, host, "mind", "mind")
        owner_status, owner_reply = owner.result(timeout=20)
        mind_status, mind_reply = mind.result(timeout=20)
    assert all(basis["project"] is None for basis in captured)
    assert owner_status == 200 and mind_status.startswith("OK:")
    assert owner_reply["project_id"] == mind_reply["target"] == winner
    loser_reply = mind_reply if winner == "owner" else owner_reply
    assert loser_reply["status"] == "delivered" and loser_reply["reason"] == "renamed"
    assert project_binding_for_task(host.root, "one")["project_id"] == winner
    assert get_project(host.root, "mind" if winner == "owner" else "owner") is None
    assert list(host.running) == ["one"] and not host.pending and task == before
    handoffs = [row for row in dialogue_test.log_rows(host.root / "logs/chat.jsonl") if row.get("type") == "project_handoff"]
    assert len(handoffs) <= 1 and all(row["task_id"] == "one" for row in handoffs)


@pytest.mark.parametrize("entrance", ["owner", "mind"])
@pytest.mark.parametrize("delete_first", [False, True])
def test_destination_deletion_fences_both_placement_doors(host, monkeypatch, entrance, delete_first):  # noqa: F811
    create_project(host.root, "room", name="Room")
    real_move = placement.move_task_to_project

    def interleave(root, tid, pid, **kwargs):
        if delete_first:
            begin_project_deletion(root, pid)
        result = real_move(root, tid, pid, **kwargs)
        if not delete_first:
            begin_project_deletion(root, pid)
        return result

    monkeypatch.setattr(placement, "move_task_to_project", interleave)
    status, result = move(host, entrance, "room")
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.contracts.chat_id_policy import project_chat_id

    assert reserved_project_for_chat(host.root, project_chat_id("room"))["lifecycle"] == "deleting"
    if delete_first:
        assert project_binding_for_task(host.root, "one") is None
        if entrance == "owner":
            assert status == 409, result
            assert result["reason_code"] == "project_routing_fence"
        else:
            assert "SCOPE_REJECTED" in status
            assert result["status"] == "rejected" and result["reason"] == "project_routing_fence"
    else:
        assert (status == 200 if entrance == "owner" else status.startswith("OK:"))
        assert project_binding_for_task(host.root, "one")["project_id"] == "room"
        pending = {"id": "one", "workspace_root": "original"}
        assert not placement.refresh_pending_placement(host.root, pending)
        assert pending == {"id": "one", "workspace_root": "original"}
    assert not host.pending and not host.running


@pytest.mark.parametrize("work, renamed_at", [
    ("by_name", ""), ("by_name", "move_task_to_project"), ("by_name", "bind_task_to_project"),
    ("by_id", "bind_task_to_project"), ("already_there", "bind_task_to_project"),
])
def test_only_a_move_by_name_needs_the_room_to_keep_that_name_until_it_binds(host, monkeypatch, work, renamed_at):  # noqa: F811
    """The name chose the room before transport; the owner may rename that room at any point until the binding."""
    create_project(host.root, "room", name="Room")
    if work == "already_there":
        assert mind_move(host, project_id="room").startswith("OK:")
    if renamed_at:
        owner = placement if renamed_at == "move_task_to_project" else registry
        effect = getattr(owner, renamed_at)

        def renamed_first(*args, **kwargs):
            monkeypatch.setattr(owner, renamed_at, effect)
            registry.update_project(host.root, "room", name="Studio")
            return effect(*args, **kwargs)

        monkeypatch.setattr(owner, renamed_at, renamed_first)
    answer = mind_move(host, project_name="Room", **({"project_id": "room"} if work == "by_id" else {}))
    binding = project_binding_for_task(host.root, "one")
    assert get_project(host.root, "room")["name"] == ("Studio" if renamed_at else "Room")
    if work != "by_name" or not renamed_at:
        assert answer.startswith("OK:") and binding["project_id"] == "room"
        return
    assert answer.startswith("⚠️ SCOPE_REJECTED (project_routing_fence_changed)") and "Try again by name" in answer
    assert binding is None
    assert mind_move(host, project_name="Room").startswith("OK:")
    chosen = project_binding_for_task(host.root, "one")["project_id"]
    assert chosen != "room" and get_project(host.root, chosen)["name"] == "Room"


@pytest.mark.parametrize("title", ["x" * 80 + " east", "Планы для сада и яблоневого участка " * 3])
def test_a_room_keeps_the_title_it_cannot_store_until_it_is_renamed(host, title, monkeypatch):  # noqa: F811
    """The same overlong name returns to its room from any work; a rename or an explicit id keeps what fits."""
    from ouroboros.project_admission import named_project_view
    from supervisor import terminal_delivery

    expected = title.strip()[:registry.PROJECT_NAME_MAX - 1].rstrip() + "…"
    starts = []
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery", lambda _, event: starts.append(event) or True)
    for work in ("one", "two", "one"):  # the last one is bound already, and its room has this title
        assert mind_move(host, work, project_name=title).startswith("OK:")
    pid = project_binding_for_task(host.root, "two")["project_id"]
    room = get_project(host.root, pid)
    assert room["name"] == expected and room["name_is_fallback"] is True and room["name_key"]
    [started] = [event for event in starts if event.get("system_type") == "project_started"]
    assert started["progress_meta"]["project_name"] == expected and started["text"].startswith(expected)
    assert named_project_view(host.root, title)["project"]["id"] == pid
    assert named_project_view(host.root, expected)["project"] is None

    assert mind_move(host, project_name=expected).startswith("OK:")
    room = get_project(host.root, pid)
    assert (room["name"], room["name_is_fallback"], room.get("name_key")) == (expected, False, None)
    assert named_project_view(host.root, title)["project"] is None

    assert mind_move(host, project_name=title).startswith("OK:")
    assert mind_move(host, "three", project_id="garden", project_name=title).startswith("OK:")
    for room in (get_project(host.root, pid), get_project(host.root, "garden")):
        assert room["id"] != room["name"] and len(room["name"]) <= registry.PROJECT_NAME_MAX and "name_key" not in room


@pytest.mark.parametrize("legacy_key", [False, True], ids=["readable-fallback", "id-fallback"])
def test_rollback_rename_cannot_bind_the_prior_name(host, monkeypatch, legacy_key):  # noqa: F811
    """The preceding version only wrote name: prove in-flight fencing and new name-only start and move selection."""
    from ouroboros.project_admission import named_project_view
    from ouroboros.project_facts import project_name_key
    from ouroboros.tools.control_routing import _start_rooms

    title = "Gardens and orchards along the northern bank of the winding river " * 2
    pid = named_project_view(host.root, title)["project_id"]
    create_project(host.root, pid, name=title, chosen_from=title, origin="promote_chat_to_task")
    path = host.root / "state/projects.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    [row] = state["projects"]
    if legacy_key:
        row.update(name=pid, name_key=project_name_key(title))
        path.write_text(json.dumps(state), encoding="utf-8")
    assert named_project_view(host.root, title)["project"]["id"] == pid
    bind = registry.bind_task_to_project

    def rename_then_bind(*args, **kwargs):
        monkeypatch.setattr(registry, "bind_task_to_project", bind)
        row["name"] = "Orchard"  # old writer leaves name_is_fallback/name_key behind
        path.write_text(json.dumps(state), encoding="utf-8")
        return bind(*args, **kwargs)

    monkeypatch.setattr(registry, "bind_task_to_project", rename_then_bind)
    assert "SCOPE_REJECTED (project_routing_fence_changed)" in mind_move(host, project_name=title)
    assert project_binding_for_task(host.root, "one") is None
    fresh = named_project_view(host.root, title)
    assert fresh["project"] is None and fresh["project_id"] != pid
    ctx = SimpleNamespace(drive_root=host.root)
    assert _start_rooms(ctx, "", title, "", private=False) == (fresh["project_id"],) * 2 + ("",)
    assert _start_rooms(ctx, pid, title, "", private=False) == (pid, pid, "")
    assert mind_move(host, project_name=title).startswith("OK:")
    assert project_binding_for_task(host.root, "one")["project_id"] == fresh["project_id"]
    assert get_project(host.root, pid)["name"] == "Orchard"
