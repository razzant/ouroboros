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
