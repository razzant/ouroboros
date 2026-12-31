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
        # The next round asks for the name while this deletion runs, or after it failed; only this id stays refused.
        registry.begin_project_deletion(tmp_path, pid)
        if len(ids) == 2:
            registry.fail_project_deletion(tmp_path, pid, "held")
        for fields in ({"id": pid, "no_folder": True}, {"project_id": pid}, {"id": " ", "project_id": pid}):
            refused = post(**fields)
            assert refused.status_code == 409
            answer = json.loads(refused.body)
            assert answer["error_code"] == "project_exists"
            assert "a deleting or deleted project. Create the project by name, without an ID." in answer["error"]
    assert len(broadcasts) == len(ids)
    assert registry.reserved_project_chat_ids(tmp_path) == chats
    for pid in ids:
        assert registry.get_reserved_project(tmp_path, pid)["lifecycle"] == "deleting"
        registry.complete_project_deletion(tmp_path, pid)
        reserved = post(id=pid)
        assert reserved.status_code == 409 and "by name, without an ID" in json.loads(reserved.body)["error"]


def _named(data, name, **fields):
    response = asyncio.run(gateway.api_projects_create(_request(data, {}, {"name": name, **fields})))
    return response.status_code, json.loads(response.body)


def _made(data, name, **fields):
    status, answer = _named(data, name, **fields)
    assert status == 200, answer
    return answer["project"]["id"], answer["project"]["created"]


@pytest.mark.parametrize("renamed_back", [False, True])
def test_a_name_belongs_to_the_active_room_that_carries_it_now(tmp_path, monkeypatch, renamed_back):
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    base, _ = _made(tmp_path, "Garden")
    registry.begin_project_deletion(tmp_path, base)
    first, _ = _made(tmp_path, "Garden")
    registry.update_project(tmp_path, first, name="Orchard")
    second, created = _made(tmp_path, "Garden")  # the renamed room no longer answers to it
    assert created and second not in {base, first} and registry.get_project(tmp_path, first)["name"] == "Orchard"
    if renamed_back:
        registry.update_project(tmp_path, first, name="Garden")
    registry.begin_project_deletion(tmp_path, first)
    assert _made(tmp_path, "garden") == (second, False)
    status, answer = _named(tmp_path, "garden", no_folder=True)
    assert status == 409 and "'Garden'" in answer["error"] and second not in answer["error"]
    status, answer = _named(tmp_path, "Garden", id=second, no_folder=True)
    assert status == 409 and repr(second) in answer["error"]


def test_names_that_share_their_first_64_characters_stay_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    one, other = "x" * 64 + " one", "x" * 64 + " other"
    first, _ = _made(tmp_path, one)
    second, created = _made(tmp_path, other)
    assert created and second != first
    assert (_made(tmp_path, one), _made(tmp_path, other)) == ((first, False), (second, False))
    registry.begin_project_deletion(tmp_path, first)
    replacement, _ = _made(tmp_path, one)
    registry.begin_project_deletion(tmp_path, second)
    registry.update_project(tmp_path, replacement, name=other)
    third, created = _made(tmp_path, one)
    assert created and third not in {first, second, replacement}
    assert _made(tmp_path, other) == (replacement, False)


def test_a_recreated_clone_leaves_the_deleted_projects_folder_and_links_alone(tmp_path, monkeypatch):
    from pathlib import Path

    from ouroboros import project_sources
    from ouroboros.project_admission import reserved_project_for_chat
    from tests._workspace_git import git, git_repository

    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    data, places = tmp_path / "data", tmp_path / "projects"
    data.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(places))
    source, url = git_repository(tmp_path / "source"), "https://example.invalid/garden.git"
    real_run = project_sources.subprocess.run

    def local_clone(args, *a, **kw):
        return real_run([str(source) if part == url else part for part in args], *a, **kw)

    monkeypatch.setattr(project_sources, "subprocess", SimpleNamespace(
        **{**vars(project_sources.subprocess), "run": local_clone}))

    def clone():
        pid, created = _made(data, "Garden", git_url=url)
        assert created
        return pid, Path(registry.get_project(data, pid)["working_dir"])

    old, folder = clone()
    chat = registry.get_project(data, old)["chat_id"]
    registry.bind_task_to_project(data, "earlier", old, chat, origin={"absent": "system"})
    (folder / "draft.txt").write_text("keep", encoding="utf-8")
    head = git(folder, "rev-parse", "HEAD")
    registry.begin_project_deletion(data, old)
    row = registry.get_reserved_project(data, old)
    git(source, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "--allow-empty", "-m", "next")

    new, fresh = clone()
    assert new != old and fresh != folder and not (fresh / "draft.txt").exists()
    assert git(fresh, "rev-parse", "HEAD") == git(source, "rev-parse", "HEAD") != head
    assert (folder / "draft.txt").read_text(encoding="utf-8") == "keep"
    assert git(folder, "rev-parse", "HEAD") == head and git(folder, "status", "--porcelain") == b"?? draft.txt\n"
    assert registry.get_reserved_project(data, old) == row

    folders = sorted(places.iterdir())
    status, answer = _named(data, "Garden", git_url=url)
    assert status == 409 and "'Garden'" in answer["error"] and sorted(places.iterdir()) == folders
    assert registry.project_id_for_task(data, "earlier") == old
    assert registry.project_chat_for_task(data, "earlier") == chat != registry.get_project(data, new)["chat_id"]
    assert reserved_project_for_chat(data, chat)["id"] == old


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


def test_a_moved_away_folder_keeps_its_address_for_the_room_that_registers_it(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path / "projects"))
    data = tmp_path / "data"
    data.mkdir()

    def folder(pid):
        return Path(registry.get_project(data, pid)["working_dir"])

    old, _ = _made(data, "Garden", with_workspace=True)
    address = folder(old)
    registry.update_project(data, old, name="Orchard")
    address.rename(tmp_path / "moved")
    new, created = _made(data, "Garden", with_workspace=True)
    assert created and folder(new).is_dir() and folder(new) != address == folder(old) and not address.exists()


def _outrun(monkeypatch, act):
    """``act(project_id)`` lands after the request chose its id and before it registers."""
    create = registry.create_project

    def late(root, project_id, **kwargs):
        monkeypatch.setattr(registry, "create_project", create)
        act(project_id)
        return create(root, project_id, **kwargs)

    monkeypatch.setattr(registry, "create_project", late)


@pytest.mark.parametrize("source", [False, True], ids=["source-less", "prepared-clone"])
def test_late_project_conflict_survives_unavailable_followup_lookup(tmp_path, monkeypatch, source):
    from ouroboros import project_admission, project_sources

    data = tmp_path / "data"
    data.mkdir()
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    monkeypatch.setattr(project_sources, "clone_project_repo", lambda *_, **__: (str(prepared), "", ""))
    choose, names, followups = project_admission.named_project_view, [], []

    def name_lookup(root, name, **kwargs):
        names.append(name)
        if len(names) > 1:
            raise OSError("a later registry read is unavailable")
        return choose(root, name, **kwargs)

    def unavailable_destination(root, pid, **_):
        followups.append((root, pid))
        raise OSError("the current destination could not be read")

    monkeypatch.setattr(project_admission, "named_project_view", name_lookup)
    monkeypatch.setattr(registry, "project_admission_view", unavailable_destination)
    _outrun(monkeypatch, lambda pid: registry.create_project(data, pid, name="Other"))
    fields = {"git_url": "https://example.invalid/garden.git"} if source else {}
    status, answer = _named(data, "Garden", **fields)
    assert (status, answer.get("error_code")) == (409, "project_exists"), answer
    assert "Try again." in answer["error"] and "re-sourcing" not in answer["error"]
    assert (str(prepared) in answer["error"]) == source and prepared.is_dir()
    assert names == ["Garden"] and followups == ([(data, "garden")] if source else [])
    assert registry.get_project(data, "garden")["name"] == "Other"


@pytest.mark.parametrize("fields", [{}, {"no_folder": True}])
def test_a_room_registered_first_answers_only_to_its_own_name(tmp_path, monkeypatch, fields):
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    one, other = "x" * 64 + " one", "x" * 64 + " other"
    _outrun(monkeypatch, lambda pid: registry.create_project(tmp_path, pid, name=other))
    status, answer = _named(tmp_path, one, **fields)
    assert (status, answer["error_code"]) == (409, "project_exists") and "Try again." in answer["error"]
    first, created = _made(tmp_path, other)
    assert not created and _made(tmp_path, one, **fields)[1]
    assert {row["name"] for row in registry.list_projects(tmp_path)} == {one, other}

    _outrun(monkeypatch, lambda pid: registry.create_project(tmp_path, pid, name="Garden"))
    status, answer = _named(tmp_path, "garden", **fields)
    if fields:  # a source never lands in a room that is already there
        assert status == 409 and "'Garden' already exists" in answer["error"]
    else:
        assert status == 200 and not answer["project"]["created"] and answer["project"]["name"] == "Garden"


def test_a_duplicate_uses_the_rooms_name_unless_the_caller_gave_an_id(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    pid, _ = _made(tmp_path, "Garden Notes")
    for target, expected in (({}, "Garden Notes"), ({"id": pid}, pid)):
        status, answer = _named(tmp_path, "garden-notes", no_folder=True, **target)
        assert status == 409 and f"project {expected!r} already exists" in answer["error"]


@pytest.mark.parametrize("explicit", [False, True])
def test_a_room_whose_deletion_begins_under_the_request_answers_409(tmp_path, monkeypatch, explicit):
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    old, _ = _made(tmp_path, "Garden")
    _outrun(monkeypatch, lambda pid: registry.begin_project_deletion(tmp_path, pid))
    status, answer = _named(tmp_path, "Garden", **({"id": old} if explicit else {}))
    assert (status, answer["error_code"]) == (409, "project_exists")
    assert ("a deleting or deleted project" if explicit else "Try again.") in answer["error"]
    new, created = _made(tmp_path, "Garden")
    assert created and new != old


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
