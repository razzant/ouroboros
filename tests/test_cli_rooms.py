from __future__ import annotations

import asyncio
import pathlib
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import cli_local_http
from ouroboros import cli_rooms as rooms
from ouroboros.git_selection import SELECTED_GIT_ENV


class ProjectGateway:
    """Only JSON gateway shapes; no server, socket, launcher or installation data."""

    base_url = "http://127.0.0.1:8765"

    def __init__(self, rows=(), *, complete=True):
        self.rows = list(rows)
        self.complete = complete
        self.requests = []

    def request(self, method, path, data=None):
        self.requests.append((method, path, data))
        if method == "GET" and path == "/api/projects?all=1":
            return {"projects": self.rows, "complete": self.complete}
        if method == "POST" and path == "/api/projects":
            return {"project": row("new-room", data["path"], data["name"], chat=108)}
        pytest.fail(f"unexpected gateway request: {method} {path}")


def row(pid, root, name="Project name", *, chat=27, **extra):
    return {"id": pid, "name": name, "working_dir": str(root), "chat_id": chat, "lifecycle": "active", **extra}


def resolve(monkeypatch, gateway):
    """Separate the verified transport from the session HTTP client used for explicit remote rooms."""
    monkeypatch.setattr(rooms, "local_owner_client", lambda url: gateway if url == gateway.base_url else None)
    return SimpleNamespace(base_url=gateway.base_url, request=Mock(side_effect=AssertionError("unverified transport")))


def choose(client, placement, *answers):
    inputs = iter(answers)
    lines = []

    async def ask(_, *, context=()):
        lines.extend(text for text, _ in context)
        return next(inputs)

    result = asyncio.run(rooms.choose(client, placement, ask, lines.append))
    return result, lines


@pytest.mark.parametrize("subfolder", [False, True])
def test_exact_and_ordinary_descendant_open_real_project(tmp_path, monkeypatch, subfolder):
    root = tmp_path / "root"
    folder = root / "some" / "notes"
    folder.mkdir(parents=True)
    (root / ".git").mkdir()  # locating a room never launches git for a recognized project
    gateway = ProjectGateway([row("repo", root)])
    client = resolve(monkeypatch, gateway)
    assert rooms.place(client, str(folder if subfolder else root)).room == rooms.Room(27, "repo", "Project name", str(root))
    assert gateway.requests == [("GET", "/api/projects?all=1", None)]


@pytest.mark.parametrize("linked", [False, True])
def test_nested_checkout_requires_choice_and_attaches_its_own_root(tmp_path, monkeypatch, linked):
    root = tmp_path / "outer"
    nested = root / "inner"
    folder = nested / "notes"
    folder.mkdir(parents=True)
    git = nested / ".git"
    if linked:
        git.write_text("gitdir: /synthetic/parent/worktrees/inner\n", encoding="utf-8")
    else:
        git.mkdir()
    executable = str(tmp_path / "selected-git")
    monkeypatch.setenv(SELECTED_GIT_ENV, executable)
    probe = Mock(return_value=subprocess.CompletedProcess([], 128, b""))
    monkeypatch.setattr(rooms.subprocess, "run", probe)
    gateway = ProjectGateway([row("outer", root)])
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(folder))
    assert probe.call_count == 1 and probe.call_args.args[0] == [executable, "rev-parse", "--show-toplevel"]
    assert placement.room is None and "separate checkout" in placement.note
    assert [(option.attach, option.name_first) for option in placement.options if option.attach] == [
        (("inner", str(nested.resolve())), False), (("inner", str(nested.resolve())), True),
    ]
    parent, _ = choose(client, placement, "2")
    assert parent.project_id == "outer" and parent.root == str(root)
    created, lines = choose(client, placement, "1")
    assert created.chat_id == 108 and created.root == str(nested.resolve())
    assert gateway.requests[-1] == ("POST", "/api/projects", {"name": "inner", "path": str(nested.resolve())})
    assert any("read and change files" in line for line in lines)


def test_ambiguous_names_have_distinct_exact_ids_and_no_automatic_match(tmp_path, monkeypatch):
    gateway = ProjectGateway([row("one", tmp_path, "Same"), row("two", tmp_path, "Same", chat=91)])
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(tmp_path))
    assert placement.room is None
    assert [option.room.project_id for option in placement.options[:2]] == ["one", "two"]
    selected, lines = choose(client, placement, "²", "2")
    assert selected.chat_id == 91
    assert any("Same [one]" in s for s in lines) and any("Same [two]" in s for s in lines)


@pytest.mark.parametrize("answers, expected", [
    (("app", ">", "1"), "app"),
    ((">", ">", "1"), "1"),  # ID 1 also spells the first page's quick choice
    ((">", "<", "1"), "app-00"),
    (("app", ">", None), None),
])
def test_project_picker_reaches_late_matches_and_numeric_ids(answers, expected):
    gateway = ProjectGateway([row(f"app-{i:02}", "", f"App {i}", chat=20 + i) for i in range(rooms.PICK_LIMIT)]
                             + [row("app", "", "App", chat=51)]
                             + [row(f"other-{i:02}", "", chat=52 + i) for i in range(rooms.PICK_LIMIT - 1)]
                             + [row("1", "", "Numeric ID", chat=92)])
    placement = rooms.Placement(options=(rooms.PICK_OPTION,))
    result, _ = choose(gateway, placement, "1", *answers, None)
    assert (result.project_id if result else None) == expected
    assert gateway.requests == [("GET", "/api/projects?all=1", None)]


@pytest.mark.parametrize("reply", [
    {"projects": [], "complete": False}, {"projects": []},
    {"projects": [{"id": "missing-chat"}], "complete": True}, {"complete": True}, None,
])
def test_missing_or_partial_registry_cannot_offer_new_project(tmp_path, monkeypatch, reply):
    gateway = ProjectGateway()
    gateway.request = Mock(return_value=reply)
    client = resolve(monkeypatch, gateway)
    placement = rooms.place(client, str(tmp_path))
    assert placement.room is None and "unknown" in placement.note
    selected, _ = choose(client, placement, "1")
    assert selected == rooms.Room()
    gateway.request.assert_called_once_with("GET", "/api/projects?all=1")


def test_no_match_can_choose_main_another_room_or_create_once(tmp_path, monkeypatch):
    folder = tmp_path / "caller"
    folder.mkdir()
    gateway = ProjectGateway([row("closed", folder, "Previous work", closed={"at": "2026-12-14", "by": "owner", "note": "Closed by owner."}),
                              dict(row("deleting", folder), lifecycle="deleting"), row("elsewhere", tmp_path / "else")])
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    monkeypatch.setattr(rooms, "local_owner_client", lambda _: gateway)
    placement = rooms.place(gateway, str(folder))
    selected, lines = choose(gateway, placement, "1")
    assert selected == rooms.Room()
    assert '"Previous work" is closed' in lines[0] and "reopen" in lines[0] and "/room" in lines[0]
    other, _ = choose(gateway, placement, "2", "elsewhere", "1")
    assert other.project_id == "elsewhere"
    assert gateway.requests == [("GET", "/api/projects?all=1", None)] * 2
    created, _ = choose(gateway, placement, "3")
    assert created.chat_id == 108 and created.root == str(folder)
    assert [post for post in gateway.requests if post[0] == "POST"] == [
        ("POST", "/api/projects", {"name": "caller", "path": str(folder)})]


@pytest.mark.parametrize("status, code, initial", [
    (0, "", ("1",)), (409, "different_conflict", ("1",)), (503, "project_exists", ("4", "Custom name")),
])
def test_other_attach_outcomes_are_not_main_or_replayed(tmp_path, monkeypatch, status, code, initial):
    from ouroboros.cli import CLIError

    gateway = ProjectGateway()
    client = resolve(monkeypatch, gateway)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    placement = rooms.place(client, str(tmp_path))
    if status:
        error = CLIError("Project outcome is not a definite name conflict")
        error.status_code, error.payload = status, {"error_code": code}
        gateway.request = Mock(side_effect=error)
    else:
        gateway.request = Mock(return_value={})
    picked, lines = choose(client, placement, *initial, "4", None)
    assert picked is None and any("Check Projects" in line for line in lines)
    assert sum("with a different name" in line for line in lines) == 1
    gateway.request.assert_called_once()


def test_can_name_project_before_first_create_even_when_default_id_is_retired(tmp_path, monkeypatch):
    folder = tmp_path / "old"
    folder.mkdir()
    gateway = ProjectGateway([dict(row("old", folder), lifecycle="tombstoned")])
    client = resolve(monkeypatch, gateway)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    placement = rooms.place(client, str(folder))
    assert choose(client, placement, "4", None, "2")[0] == rooms.Room()
    assert gateway.requests == [("GET", "/api/projects?all=1", None)]
    created, _ = choose(client, placement, "4", "New home")
    assert created.chat_id == 108 and created.name == "New home"
    assert gateway.requests[1:] == [("POST", "/api/projects", {"name": "New home", "path": str(folder)})]


@pytest.mark.parametrize("taken", [False, True], ids=["free", "confirmed-conflict"])
def test_project_name_with_basename_id_is_only_rejected_after_conflict(tmp_path, monkeypatch, taken):
    from ouroboros.cli import CLIError

    folder = tmp_path / "b" / "my-app"
    folder.mkdir(parents=True)
    gateway = ProjectGateway([row("my-app", tmp_path / "a" / "my-app", "Old app")] if taken else [])
    client = resolve(monkeypatch, gateway)
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    place = rooms.place(client, str(folder))
    existing = gateway.request
    conflict = CLIError("project 'my-app' already exists")
    conflict.status_code, conflict.payload = 409, {"error_code": "project_exists"}

    def request(method, path, body):
        if taken and body["name"] == "My App":
            raise conflict
        return existing(method, path, body)

    gateway.request = Mock(side_effect=request)
    room, _ = choose(client, place, "4", "My App", "MY APP", "Other app")
    assert room == rooms.Room(108, "new-room", "Other app" if taken else "My App", str(folder))
    assert [c.args[2] for c in gateway.request.call_args_list] == [
        {"name": name, "path": str(folder)} for name in (["My App", "Other app"] if taken else ["My App"])]


@pytest.mark.parametrize("url", [
    "http://127.0.0.1", "http://127.0.0.1:9000", "http://localhost:8765", "https://127.0.0.1:8765",
    "http://127.0.0.1:8765/path", "http://remote.invalid:8765", "http://user@127.0.0.1:8765",
])
def test_unverified_origin_never_receives_caller_path(tmp_path, monkeypatch, url):
    monkeypatch.setattr(cli_local_http, "main_binding", lambda: {"port": 8765, "host": "127.0.0.1"})
    remote = ProjectGateway([row("remote", "/remote/repo", "A\x1b[2J\nB")])
    remote.base_url = url
    placement = rooms.place(remote, str(tmp_path))
    assert placement.room is None and all(option.attach is None for option in placement.options)
    assert remote.requests == []
    room, lines = choose(remote, placement, "2", "1")
    assert room.project_id == "remote" and room.root == "/remote/repo"
    assert all("\x1b" not in line and "\n" not in line and str(tmp_path) not in line for line in lines)
    assert remote.requests == [("GET", "/api/projects?all=1", None)]


def test_verified_binding_owner_is_rechecked_before_create(tmp_path, monkeypatch):
    gateway = ProjectGateway()
    monkeypatch.setattr(cli_local_http, "main_binding", Mock(side_effect=[
        {"port": 8765, "host": "0.0.0.0"}, {"port": 9901, "host": "127.0.0.1"}]))
    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request",
                        lambda _owner, method, path, body=None: gateway.request(method, path, body))
    monkeypatch.setattr(rooms, "attach_folder", lambda path: path)
    client = SimpleNamespace(base_url=gateway.base_url)
    placement = rooms.place(client, str(tmp_path))
    assert placement.options[0].attach == (tmp_path.name, str(tmp_path))
    result, lines = choose(client, placement, "1", None)
    assert result is None and any("No folder was sent" in line for line in lines)
    assert gateway.requests == [("GET", "/api/projects?all=1", None)]


def test_git_root_from_probe_preserves_path_bytes(tmp_path, monkeypatch):
    root = tmp_path / "check out"
    folder = root / "notes"
    folder.mkdir(parents=True)
    executable = str(tmp_path / "selected-git")
    monkeypatch.setenv(SELECTED_GIT_ENV, executable)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "wrong"))

    def git(cmd, **kw):
        assert cmd == [executable, "rev-parse", "--show-toplevel"] and kw["cwd"] == str(folder)
        assert "GIT_DIR" not in kw["env"]
        return subprocess.CompletedProcess(cmd, 0, (str(root) + "\n").encode())

    monkeypatch.setattr(rooms.subprocess, "run", git)
    assert rooms.attach_folder(str(folder)) == str(pathlib.Path(root).resolve())
