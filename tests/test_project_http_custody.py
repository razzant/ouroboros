"""Project create, update, delete and folder changes keep a saved change and what must follow it in one custody.

The routes do their registry work off the event loop (``run_sync_to_completion``), and each runs the write together
with its follow-up -- the room broadcast, the deletion worker's start, the choice a create records -- in the same
worker. A request cancelled while that worker waits (asyncio or anyio, the way a server shutdown cancels it) returns
only after the worker settled, and the follow-up still happens.
"""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from ouroboros import projects_registry as registry
from ouroboros.gateway import projects as gateway
from tests.test_task_http_custody import _cancel_while_held


def _request(data, path_params, body):
    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode()}

    return Request({
        "type": "http", "method": "POST", "path": "/api/projects", "headers": [], "query_string": b"",
        "path_params": path_params, "app": SimpleNamespace(state=SimpleNamespace(drive_root=data, repo_dir=data)),
    }, receive)


@pytest.mark.parametrize("name", ["Garden Notes", "Київ", "x" * 80])
def test_new_project_can_reuse_a_deleted_name_but_not_its_identity(tmp_path, monkeypatch, name):
    from ouroboros.project_facts import explicit_project_id_ok, project_display_name, project_id_from_display_name

    broadcasts = []
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda pid, chat: broadcasts.append((pid, chat)))

    def post(**fields):
        return asyncio.run(gateway.api_projects_create(_request(tmp_path, {}, {"name": name, **fields})))

    ids, chats = set(), set()
    for _ in range(3):
        response = post(no_folder=True)
        assert response.status_code == 200, response.body
        project = json.loads(response.body)["project"]
        pid, chat = project["id"], project["chat_id"]
        if not ids:
            assert pid == project_id_from_display_name(name)
        assert explicit_project_id_ok(pid) and pid not in ids and chat not in chats
        if name == "Київ":
            assert not project_display_name(pid, pid)  # Keep the unnamed fallback when no title is stored.
        assert project["name"] == name and project["created"] and project["no_folder"]["by"] == "owner"
        assert broadcasts[-1] == (pid, chat)
        ids.add(pid)
        chats.add(chat)
        assert post(no_folder=True).status_code == 409
        replay = json.loads(post().body)["project"]
        assert replay["id"] == pid and not replay["created"]
        registry.begin_project_deletion(tmp_path, pid)
        assert post(no_folder=True).status_code == 409
        deleting = post()
        assert deleting.status_code == 409 and "being deleted" in json.loads(deleting.body)["error"]
        registry.complete_project_deletion(tmp_path, pid)
        assert post(id=pid, no_folder=True).status_code == 409
        reserved = post(project_id=pid)
        assert reserved.status_code == 409 and "ID is reserved" in json.loads(reserved.body)["error"]
    assert len(broadcasts) == len(ids)
    assert registry.reserved_project_chat_ids(tmp_path) == chats
    assert all(registry.get_reserved_project(tmp_path, pid)["lifecycle"] == "tombstoned" for pid in ids)


def test_name_creation_skips_a_chat_reserved_under_a_different_id(tmp_path, monkeypatch):
    from ouroboros.contracts.chat_id_policy import project_chat_id

    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    chat = project_chat_id("garden")
    registry._save(tmp_path, {"projects": [{
        "id": "legacy", "chat_id": chat, "lifecycle": "tombstoned", "cognition": {},
    }]})
    response = asyncio.run(gateway.api_projects_create(_request(tmp_path, {}, {"name": "Garden"})))
    assert response.status_code == 200, response.body
    new = json.loads(response.body)["project"]
    assert new["id"] not in {"garden", "legacy"} and new["chat_id"] != chat


def test_new_folder_after_deletion_leaves_old_files_alone(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)

    def create():
        request = _request(tmp_path, {}, {"name": "Fresh garden", "with_workspace": True})
        response = asyncio.run(gateway.api_projects_create(request))
        assert response.status_code == 200, response.body
        project = json.loads(response.body)["project"]
        assert project["provenance"] == "genesis" and project["working_dir"]
        return project["id"], Path(project["working_dir"])

    old, folder = create()
    (folder / "notes.txt").write_text("keep", encoding="utf-8")
    registry.begin_project_deletion(tmp_path, old)
    registry.complete_project_deletion(tmp_path, old)
    new, fresh = create()
    assert old != new and fresh.is_dir() and not (fresh / "notes.txt").exists()
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("mode", ["asyncio", "anyio"])
@pytest.mark.parametrize("route", ["create", "update", "delete", "folder"])
def test_a_cancelled_project_request_still_finishes_what_it_saved(tmp_path, monkeypatch, route, mode):
    import supervisor.task_lifecycle as lifecycle
    from ouroboros import project_folder
    from ouroboros.project_facts import project_id_from_display_name

    data = tmp_path / "data"
    data.mkdir()
    pid = project_id_from_display_name("Alpha")
    if route != "create":
        registry.create_project(data, pid, name="Alpha")
    broadcasts, starts = [], []
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda project_id, chat_id: broadcasts.append(project_id))
    monkeypatch.setattr(lifecycle, "start_project_deletion", lambda root, project_id, chat_id: starts.append(project_id))
    expected = project_folder.folder_view(data, pid, repo_dir=data)["expected"] if route == "folder" else ""
    held_name = {"create": "create_project", "delete": "begin_project_deletion"}.get(route, "update_project")
    entered, release = threading.Event(), threading.Event()
    original = getattr(registry, held_name)

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(registry, held_name, held)
    operation = {
        "create": lambda: gateway.api_projects_create(_request(data, {}, {"name": "Alpha", "no_folder": True})),
        "update": lambda: gateway.api_project_update(_request(data, {"project_id": pid}, {"pinned": True})),
        "delete": lambda: gateway.api_project_delete(_request(data, {"project_id": pid}, {})),
        "folder": lambda: gateway.api_project_folder(
            _request(data, {"project_id": pid}, {"action": "clear", "expected": expected})),
    }[route]

    def held_assertion():
        assert not broadcasts and not starts  # nothing follows a write that has not happened yet

    asyncio.run(_cancel_while_held(operation, entered, release, mode, held_assertion))
    row = registry.get_reserved_project(data, pid)
    assert broadcasts == [pid]
    if route in ("create", "folder"):
        assert row["no_folder"]["by"] == "owner"  # the choice landed with the change it belongs to
    elif route == "update":
        assert row["pinned"] is True
    else:
        assert row["lifecycle"] == "deleting" and starts == [pid]
