"""The shapes ``GET /api/contract`` binds to each route, checked against the real handlers.

Every request below goes through the real router (``collect_routes``) on a disposable data root.
Each answer must use a status its contract entry lists, and its body must match one of the
shapes bound to that status. A success body must also carry no key its shape does not declare,
so a shape can never claim to be complete while the producer says more. The wire fields are
declared once, in the gateway contracts.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import pathlib
import threading

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.schema import contract_typed_dict, validate_ingress
from tests._client_contract import BY_TOKEN, DOCUMENT, assert_bound
from tests._client_contract import declared as _declared

pytest_plugins = ("tests._remote_engine_stand",)  # ``host``: a stand-in OpenSSH and engine, no real host

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path, monkeypatch):
    import ouroboros.config as cfg
    from ouroboros.gateway import ui_i18n

    files = tmp_path / "files"
    files.mkdir()
    monkeypatch.setenv("OUROBOROS_FILE_BROWSER_DEFAULT", str(files))
    monkeypatch.setattr(cfg, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    app.state.repo_dir = REPO
    with TestClient(app) as test_client:
        test_client.files_root = files
        yield test_client


def test_the_file_browser_journey_answers_its_published_shapes(client):
    def collision(path, name, **body):
        response = client.post(path, **body)
        assert response.status_code == 409 and assert_bound(f"POST {path}", response) == "FilePathExistsResponse"
        assert response.json()["name"] == name

    (client.files_root / "notes.txt").write_text("hello", encoding="utf-8")
    assert assert_bound("GET /api/files/list", client.get("/api/files/list")) == "FileBrowserListResponse"
    assert assert_bound("GET /api/files/read", client.get("/api/files/read?path=notes.txt")) == "FileBrowserReadResponse"
    assert assert_bound("POST /api/files/mkdir", client.post("/api/files/mkdir", json={"name": "docs"})) == "FileChangeResponse"
    collision("/api/files/mkdir", "docs", json={"name": "docs"})
    written = client.post("/api/files/write", json={"path": "docs/a.txt", "content": "x", "create": True})
    assert assert_bound("POST /api/files/write", written) == "FileChangeResponse" and written.json()["created"] is True
    collision("/api/files/write", "a.txt", json={"path": "docs/a.txt", "content": "y", "expected": "not x"})
    uploaded = client.post("/api/files/upload", data={"path": "docs"}, files={"file": ("b.txt", b"bytes")})
    assert assert_bound("POST /api/files/upload", uploaded) == "FileChangeResponse"
    collision("/api/files/upload", "b.txt", data={"path": "docs"}, files={"file": ("b.txt", b"other")})
    copied = client.post("/api/files/transfer", json={"source_path": "notes.txt", "destination_dir": "docs"})
    assert assert_bound("POST /api/files/transfer", copied) == "FileChangeResponse" and copied.json()["mode"] == "copy"
    assert copied.json()["path"] == "docs/notes.txt"
    collision("/api/files/transfer", "notes.txt", json={"source_path": "notes.txt", "destination_dir": "docs"})
    deleted = client.post("/api/files/delete", json={"path": "docs/a.txt"})
    assert assert_bound("POST /api/files/delete", deleted) == "FileChangeResponse"
    again = client.post("/api/files/delete", json={"path": "docs/a.txt"})
    assert again.status_code == 404 and assert_bound("POST /api/files/delete", again) == "ErrorResponse"
    escape = client.get("/api/files/read?path=../outside")
    assert escape.status_code == 400 and assert_bound("GET /api/files/read", escape) == "ErrorResponse"


@pytest.mark.parametrize("with_incident", [False, True])
def test_task_detail_matches_its_published_shape_with_optional_completion_notice(client, with_incident):
    from tests._store_shared import seed_result

    task_id = "provider-stopped"
    detail = {"task_id": task_id, "status": "failed", "reason_code": "provider_unavailable",
              "terminal_origin": "host_notice", "result": "Saved output"}
    short = "The model provider reported a server timeout. Any files written so far are preserved."
    if with_incident:
        detail.update(terminal_provider_cause="server_timeout", terminal_provider_notice=f"⚠️ {short}\nDetails")
    seed_result(client.app.state.drive_root, task_id, detail)
    response = client.get(f"/api/tasks/{task_id}")
    # The route carries an open retained work record beside its typed fields.
    assert assert_bound("GET /api/tasks/{task_id}", response, closed=False) == "TaskDetailResponse"
    assert "completion_notice" in _declared("TaskDetailResponse")
    notice = response.json().get("completion_notice")
    if with_incident:
        assert notice["provider_incident"] == short
    else:
        assert notice is None


def test_the_project_journey_answers_its_published_shapes(client):
    created = client.post("/api/projects", json={"name": "Trip planning"})
    assert assert_bound("POST /api/projects", created) == "ProjectCreateResponse"
    project = created.json()["project"]
    assert project.get("created") is not False
    repeat = client.post("/api/projects", json={"id": project["id"]})
    assert assert_bound("POST /api/projects", repeat) == "ProjectCreateResponse" and repeat.json()["project"]["created"] is False
    listed = client.get("/api/projects")
    assert assert_bound("GET /api/projects", listed) == "ProjectListResponse"
    assert "processing_main_route" not in listed.json()["projects"][0]
    assert [row["id"] for row in listed.json()["projects"]] == [project["id"]]
    # The complete list and the exact id answer the same published rows.
    complete = client.get("/api/projects?all=1")
    assert assert_bound("GET /api/projects", complete) == "ProjectListResponse"
    assert complete.json() == {**listed.json(), "complete": True}  # its registry read covered every row
    exact = client.get(f"/api/projects?id={project['id']}")
    assert assert_bound("GET /api/projects", exact) == "ProjectListResponse"
    assert [row["chat_id"] for row in exact.json()["projects"]] == [project["chat_id"]]
    assert client.get("/api/projects?id=nope").json() == {"projects": []}
    renamed = client.post(f"/api/projects/{project['id']}/update", json={"name": "Trip"})
    assert assert_bound("POST /api/projects/{project_id}/update", renamed) == "ProjectUpdateResponse"
    missing = client.post("/api/projects/nope/update", json={"name": "x"})
    assert missing.status_code == 404 and assert_bound("POST /api/projects/{project_id}/update", missing)
    assert assert_bound("POST /api/projects/from-task", client.post("/api/projects/from-task", json={})) == "ErrorResponse"
    deleted = client.post(f"/api/projects/{project['id']}/delete", json={})
    assert assert_bound("POST /api/projects/{project_id}/delete", deleted) == "ProjectDeleteResponse"
    # The answer precedes the Project's cancellation worker; the journey that started it joins it.
    for worker in [thread for thread in threading.enumerate() if thread.name == f"project-delete-{project['id']}"]:
        worker.join(timeout=60)
        assert not worker.is_alive(), "the Project deletion worker never finished"


_RESOLVE = "/api/projects/resolve-folder"


def _folder_reply(client, status=200, **kwargs):
    response = client.post(_RESOLVE, **kwargs)
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    shape = "ProjectFolderResolveResponse" if status == 200 else "ErrorResponse"
    assert assert_bound("POST " + _RESOLVE, response) == shape
    return response.json()


@pytest.fixture
def folder_app(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros.server_auth import NetworkAuthGate, recall_serving_app

    root = tmp_path / "data"
    root.mkdir()
    app = Starlette(routes=collect_routes(data_dir=root))
    app.state.drive_root = root
    app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: "b" * 16)
    monkeypatch.setenv("OUROBOROS_NETWORK_PASSWORD", "test-only")
    return recall_serving_app(NetworkAuthGate(app))["app"]


def test_folder_lookup_publishes_open_status_and_a_required_nullable_closed_match(client):
    doc = client.get("/api/contract").json()
    [route] = [entry for entry in doc["http"] if entry["path"] == _RESOLVE]
    assert route["method"] == "POST" and route["auth"] == "gate" and "query" not in route
    assert route["headers"] == ["Content-Type!"]
    assert route["request"] == {"content_type": "application/json", "schemas": ["ProjectFolderResolveRequest"]}
    request = doc["schemas"]["ProjectFolderResolveRequest"]
    assert request["required"] == ["path"] and request["properties"] == {"path": {"type": "string"}}
    assert set(route["responses"]) == {"200", "400", "403", "503"}
    [name] = route["responses"]["200"]["schemas"]
    reply = doc["schemas"][name]
    assert reply["required"] == ["closed_match", "complete", "found"]
    fields = reply["properties"]
    assert fields["complete"] == {"enum": [True]} and fields["profile_scope"] == {"type": "string"}
    match = fields["found"]
    assert fields["closed_match"]["anyOf"] == [match, {"type": "null"}]
    assert match["required"] == ["candidates", "status"] and match["properties"]["status"] == {"type": "string"}
    candidate = match["properties"]["candidates"]["items"]
    assert candidate["required"] == ["chat_id", "id", "name", "routing_generation", "working_dir"]
    assert candidate["properties"] == {
        key: {"type": "integer" if key in {"chat_id", "routing_generation"} else "string"}
        for key in candidate["required"]
    }


def test_first_folder_lookup_can_prove_absence_without_creating_a_registry(client, tmp_path):
    from ouroboros.server_auth import recall_serving_app

    local = TestClient(recall_serving_app(client.app)["app"], client=("127.0.0.1", 50000))
    miss = {"status": "no_match", "candidates": []}
    assert _folder_reply(local, json={"path": str(tmp_path)}) == {"complete": True, "found": miss, "closed_match": miss}
    assert not (tmp_path / "state/projects.json").exists()


def test_local_folder_lookup_returns_only_the_matching_rooms_and_never_reopens_one(folder_app, tmp_path, monkeypatch):
    import asyncio

    from ouroboros import project_folders
    from ouroboros import projects_registry as registry

    root, work = tmp_path / "data", tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    registry.create_project(root, "garden", name="Garden")
    row = registry.update_project(root, "garden", working_dir=str(work))
    target = {key: row[key] for key in ("chat_id", "id", "name", "routing_generation", "working_dir")}
    lookup = project_folders.resolve_folder

    def observed(data, path):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return lookup(data, path)

    monkeypatch.setattr(project_folders, "resolve_folder", observed)
    with TestClient(folder_app, client=("127.0.0.1", 50000)) as local:
        profile = local.get("/api/projects?id=garden").json()["profile_scope"]
        assert profile == "b" * 16
        miss = {"status": "no_match", "candidates": []}

        def resolve(path):
            return _folder_reply(local, json={"path": str(path)})

        def expected(found, closed=None):
            return {"found": found, "closed_match": closed, "complete": True, "profile_scope": profile}

        exact = {"status": "exact", "candidates": [target]}
        assert resolve(work) == expected(exact)
        assert resolve(work / "sub") == expected({"status": "ancestor", "candidates": [target]})
        assert resolve(tmp_path) == expected(miss, miss)
        closure = {"at": "earlier", "by": "owner", "note": "private note"}
        registry.update_project(root, "garden", closed=closure)
        before = (root / "state/projects.json").read_bytes()
        assert resolve(work) == expected(miss, exact)
        assert (root / "state/projects.json").read_bytes() == before
        other = registry.create_project(root, "apple", name="Apple", working_dir=str(work))
        second = {key: other[key] for key in target}
        assert resolve(work) == expected({"status": "exact", "candidates": [second]})
        registry.update_project(root, "garden", closed=None)
        ambiguous = {"status": "ambiguous", "candidates": [target, second]}
        assert resolve(work) == expected(ambiguous)
        for project in (target, second):
            registry.update_project(root, project["id"], closed=closure)
        assert resolve(work) == expected(miss, ambiguous)
        (work / "sub").rmdir()
        work.rmdir()
        missing = resolve(work / "sub")
        assert missing["closed_match"]["status"] == "ambiguous"
        assert missing == expected(miss, ambiguous)


def test_folder_lookup_refuses_unproved_or_relayed_connections_before_the_body(client, folder_app):
    from ouroboros.server_auth import RECALL_PEER

    async def unread():
        pytest.fail("a refused connection reached the path")

    for changed in ({}, {RECALL_PEER: True, "client": ("192.0.2.1", 1)}, {RECALL_PEER: True, "ouroboros_caller": {}}):
        async def restamped(scope, receive, send, changed=changed):
            await client.app({**scope, **changed}, unread, send)

        local = TestClient(restamped, client=("127.0.0.1", 50000))
        _folder_reply(local, 403, json={"path": "invalid"})
    for peer, headers in (("192.0.2.1", {"X-Ouroboros-Password": "test-only"}),
                          ("127.0.0.1", {"Forwarded": "for=192.0.2.1"}), ("127.0.0.1", {"X-Real-IP": "127.0.0.1"}),
                          ("127.0.0.1", {"X-Forwarded-Proto": "https"}), ("127.0.0.1", {"Via": "test"}),
                          ("127.0.0.1", {"X-Ouroboros-Telegram-MiniApp": "1"})):
        _folder_reply(TestClient(folder_app, client=(peer, 50000)), 403, headers=headers, content=b"{")


def test_folder_lookup_requires_a_directory(folder_app, tmp_path):
    file = tmp_path / "plain-file"
    file.touch()
    with TestClient(folder_app, client=("127.0.0.1", 50000)) as local:
        _folder_reply(local, 400, json={"path": str(file)})


def test_local_folder_lookup_rejects_invalid_input(folder_app, tmp_path, monkeypatch):
    from ouroboros import project_folders

    monkeypatch.setattr(project_folders, "resolve_folder", lambda *_: pytest.fail("unexpected lookup"))
    with TestClient(folder_app, client=("127.0.0.1", 50000)) as local:
        valid = {"path": str(tmp_path)}
        for body in ({}, [], {"path": None}, {"path": 1}, {"path": ""}, {"path": "relative"},
                     {"path": str(tmp_path) + "\0"}):
            _folder_reply(local, 400, json=body)
        path = json.dumps(str(tmp_path)).encode()
        for content in (b"", b"{", b'{"path":"\xff"}', b"[" * 2000, b'{"path":0,"path":' + path + b"}",
                        b'{"other":NaN,"path":' + path + b"}", b'{"path":' + path[:-1] + b'\\ud800"}'):
            _folder_reply(local, 400, content=content, headers={"Content-Type": "application/json"})
        _folder_reply(local, 400, json=valid, params={"path": "other"})
        _folder_reply(local, 400, json=valid, headers={"Content-Type": "text/plain"})


def test_terminal_cannot_choose_or_create_when_the_server_cannot_see_a_tie(folder_app, tmp_path, monkeypatch):
    """The terminal sees Work. Only the serving process is denied the two spellings of that directory."""
    import os
    from types import SimpleNamespace

    from ouroboros import cli, cli_rooms
    from ouroboros.projects_registry import create_project

    work = tmp_path.resolve() / "Work"
    work.mkdir()
    other = work.with_name("work")
    for name, path in (("one", work), ("two", other)):
        create_project(tmp_path / "data", name, working_dir=str(path))
    stat = os.stat
    visible = stat(work)
    denied = False

    def server_stat(path, *args, **kwargs):
        if str(path) in (str(work), str(other)):
            if denied:
                raise PermissionError("the application cannot see this folder")
            return visible  # emulate a case-insensitive volume on Linux too
        return stat(path, *args, **kwargs)

    replies = []
    with TestClient(folder_app, client=("127.0.0.1", 50000)) as local:
        def request(method, url, body):
            assert (method, url) == ("POST", _RESOLVE)
            with monkeypatch.context() as server:
                server.setattr(os, "stat", server_stat)
                response = local.post(url, json=body)
            replies.append(response)
            if response.status_code != 200:
                error = cli.CLIError(response.text)
                error.status_code = response.status_code
                raise error
            return response.json()

        terminal = SimpleNamespace(base_url="http://127.0.0.1:8765", request=request, binding={"port": 8765})
        monkeypatch.setattr(cli_rooms, "local_owner_client", lambda _: terminal)
        request("POST", _RESOLVE, {"path": str(work)})
        assert replies.pop().json()["found"]["status"] == "ambiguous"
        denied = True
        placement = cli_rooms.place(terminal, str(work))
    [failure] = replies
    assert failure.status_code == 503 and failure.headers["cache-control"] == "no-store"
    assert failure.json()["reason_code"] == "projects_unreadable"
    assert not {"found", "closed_match", "complete"} & failure.json().keys()
    assert placement.room is None and placement.options == (cli_rooms.MAIN_OPTION, cli_rooms.PICK_OPTION)


def test_folder_lookup_cannot_prove_absence_from_a_partial_or_lost_registry(folder_app, tmp_path):
    from ouroboros.projects_registry import create_project

    root = tmp_path / "data"
    create_project(root, "garden", name="Garden")
    registry = root / "state/projects.json"
    document = json.loads(registry.read_text(encoding="utf-8"))
    document["projects"].append({"id": "broken", "working_dir": 3})
    registry.write_text(json.dumps(document), encoding="utf-8")
    with TestClient(folder_app, client=("127.0.0.1", 50000)) as local:
        for damage in ("partial", "lost"):
            if damage == "lost":
                registry.unlink()  # the committed witness still proves past use
            body = _folder_reply(local, 503, json={"path": str(tmp_path)})
            assert body["reason_code"] == "projects_unreadable"
            assert not {"found", "closed_match", "complete"} & body.keys()


@pytest.mark.parametrize("address, main", [
    ("id", ("claudexor::codex=blue", False)),
    ("chat_id", ("local-model", True)),
])
def test_addressed_project_pairs_its_processing_target_with_one_main_read(client, monkeypatch, address, main):
    from unittest.mock import Mock

    from ouroboros import projects_registry, room_choices, room_messages, route_choice
    from ouroboros.composer_cognition import update_project_model_choice

    root = client.app.state.drive_root
    projects_registry.create_project(root, "neighbor", origin="owner_ui")
    project = projects_registry.create_project(root, "garden", origin="owner_ui")
    choice = {"kind": "main"}
    update_project_model_choice(root, project["id"], choice)
    if address == "chat_id":
        update_project_model_choice(root, project["id"], {"kind": "rules"})
        choice = {"kind": "rules", "fallback": choice}
    expected = room_choices.processing_target(choice, main)
    follow = route_choice.following_route
    live_main = Mock(side_effect=[main, ("claudexor::claude=other", False)])

    def following_route(role, *args, **kwargs):
        # The factory resolves roles against its own document (read=settings.get).
        if role == "main" and not args and not kwargs:
            return live_main()
        return follow(role, *args, **kwargs)

    dates = Mock(wraps=room_messages.read)
    fields = Mock(wraps=projects_registry.project_processing_fields)
    with monkeypatch.context() as patch:
        patch.setattr(route_choice, "following_route", following_route)
        patch.setattr(room_messages, "read", dates)
        patch.setattr(projects_registry, "project_processing_fields", fields)
        response = client.get("/api/projects", params={address: project[address]})
    assert assert_bound("GET /api/projects", response) == "ProjectListResponse"
    live_main.assert_called_once_with()
    dates.assert_called_once_with(root, chat_id=project["chat_id"])
    fields.assert_called_once()
    assert fields.call_args.args[0]["id"] == project["id"]
    assert fields.call_args.kwargs["main"] == main
    body = response.json()
    assert "main_route" not in body and "processing_main_route" not in body
    [row] = body["projects"]
    assert set(row) <= _declared("ProjectEntry")
    assert (row["id"], row["chat_id"], row["model_choice"]) == (project["id"], project["chat_id"], choice)
    assert row["processing_main_route"] == {"model": main[0], "use_local": main[1]}
    assert expected.route == list(main) and expected.token
    assert row["processing_target"] == expected.token


def test_settings_language_and_desktop_routes_answer_their_published_shapes(client, monkeypatch):
    from ouroboros import i18n_memory as memory

    secret = client.post("/api/settings/secret", json={"key": "OPENROUTER_API_KEY"})
    assert assert_bound("POST /api/settings/secret", secret) == "SettingsSecretResponse"
    assert secret.headers["cache-control"] == "no-store"
    assert client.post("/api/settings/secret", json={"key": "A", "mcp_server_id": "b"}).status_code == 400
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    root = client.app.state.drive_root
    memory.update_memory(root, "ru", lambda doc: (memory.apply_generated(doc, {"Files": {"text": "Файлы"}}, model="m"), doc)[1],
                         create=True)
    imported = client.post("/api/ui/i18n/import", json={"schema": 1, "language": "ru", "entries": {"Skills": {"text": "Навыки"}}})
    assert assert_bound("POST /api/ui/i18n/import", imported) == "UiI18nImportResponse"
    refused = client.post("/api/ui/i18n/import", json={"language": "en", "entries": {}})
    assert refused.status_code == 400 and refused.json()["code"] == "memory_invalid"
    exported = client.get("/api/ui/i18n/export")
    assert exported.status_code == 200 and not validate_ingress(exported.json(), contract_typed_dict("UiI18nMemoryDocument"))
    assert assert_bound("GET /api/ui/i18n/export", client.get("/api/ui/i18n/export?language=en")) == "ErrorResponse"
    regenerated = client.post("/api/ui/i18n/regenerate", json={})
    assert assert_bound("POST /api/ui/i18n/regenerate", regenerated) == "UiI18nRegenerateResponse"
    assert assert_bound("GET /api/desktop/autostart", client.get("/api/desktop/autostart")) == "DesktopAutostartResponse"
    assert assert_bound("GET /api/desktop/background", client.get("/api/desktop/background")) == "DesktopAutostartResponse"
    bad = client.post("/api/desktop/autostart", json={"enabled": "yes"})
    assert bad.status_code == 400 and assert_bound("POST /api/desktop/autostart", bad)
    ack = client.post("/api/owner/capability-ack", json={"provider": "openrouter"})
    assert ack.status_code == 400 and assert_bound("POST /api/owner/capability-ack", ack)


def test_settings_ignored_keys_are_an_optional_writer_map(client):
    response = client.post('/api/settings', json={'OUROBOROS_UI_LANGUAGE': 'en'})
    assert assert_bound('POST /api/settings', response) == 'SettingsSaveResponse'
    ignored = response.json()['ignored_keys']
    assert set(ignored) == {'OUROBOROS_UI_LANGUAGE'}
    assert isinstance(ignored['OUROBOROS_UI_LANGUAGE'], str)
    assert ignored['OUROBOROS_UI_LANGUAGE']


def test_skill_and_marketplace_reads_answer_their_published_shapes(client):
    assert assert_bound("GET /api/extensions", client.get("/api/extensions")) == "ExtensionsIndexResponse"
    assert assert_bound("GET /api/skills/lifecycle-queue", client.get("/api/skills/lifecycle-queue")) == "SkillLifecycleQueueResponse"
    assert assert_bound("GET /api/skills/daemons", client.get("/api/skills/daemons")) == "SkillDaemonsResponse"
    section = client.get("/api/extensions/nothing/settings_section")
    assert assert_bound("GET /api/extensions/{skill}/settings_section", section) == "ExtensionSettingsSectionResponse"
    manifest = client.get("/api/extensions/nothing/manifest")
    assert manifest.status_code == 404 and assert_bound("GET /api/extensions/{skill}/manifest", manifest)
    toggle = client.post("/api/skills/nothing/toggle", json={"enabled": True})
    assert toggle.status_code == 404 and assert_bound("POST /api/skills/{skill}/toggle", toggle) == "SkillActionRefusal"
    bad_toggle = client.post("/api/skills/nothing/toggle", json={"enabled": "maybe"})
    assert bad_toggle.status_code == 400 and assert_bound("POST /api/skills/{skill}/toggle", bad_toggle)
    history = client.get("/api/skills/nothing/review-history/job-1")
    assert history.status_code == 404 and assert_bound("GET /api/skills/{skill}/review-history/{job_id}", history)
    token = "GET /api/marketplace/clawhub/installed"
    assert assert_bound(token, client.get("/api/marketplace/clawhub/installed")) == "MarketplaceInstalledResponse"
    missing = client.post("/api/marketplace/clawhub/install", json={})
    assert missing.status_code == 400 and assert_bound("POST /api/marketplace/clawhub/install", missing)


def test_account_routes_refuse_malformed_input_in_their_published_shapes(client):
    status = client.get("/api/claudexor/status")
    assert assert_bound("GET /api/claudexor/status", status) == "ClaudexorStatusResponse"
    assert set(status.json()["reads"]) == {"catalog", "accounts", "quota"}
    quota = client.get("/api/claudexor/status?view=quota")
    assert assert_bound("GET /api/claudexor/status", quota) == "ClaudexorQuotaResponse"
    preview = client.get("/api/claudexor/restart")
    assert assert_bound("GET /api/claudexor/restart", preview) == "ClaudexorRestartPreview"
    assert preview.json()["engine"]["state"] == "not_started" and preview.json()["runs"]["total"] == 0
    tokenless = client.post("/api/claudexor/restart", json={})
    assert tokenless.status_code == 400 and assert_bound("POST /api/claudexor/restart", tokenless) == "ErrorResponse"
    stale = client.post("/api/claudexor/restart", json={"token": "not this preview"})
    assert stale.status_code == 409 and assert_bound("POST /api/claudexor/restart", stale) == "ClaudexorRestartProblem"
    assert stale.json()["code"] == "restart_preview_stale" and stale.json()["preview"]["token"] == preview.json()["token"]
    refresh = client.post("/api/claudexor/quota/refresh", json={"target": {"harness": ""}})
    assert refresh.status_code == 400 and assert_bound("POST /api/claudexor/quota/refresh", refresh) == "ErrorResponse"
    keyless = client.post("/api/claudexor/account-resets",
                          json={"target": {"harness": "codex", "profile_id": "p"}, "offer_id": "o"})
    assert keyless.status_code == 400 and "Idempotency-Key" in keyless.json()["error"]
    maintenance = client.post("/api/claudexor/maintenance/operations", json={"harness": "codex"})
    assert maintenance.status_code == 400
    assert assert_bound("POST /api/claudexor/maintenance/operations", maintenance) == "ClaudexorMaintenanceProblem"
    login = client.post("/api/claudexor/login", json={})
    assert login.status_code == 400 and assert_bound("POST /api/claudexor/login", login)
    answer = client.post("/api/claudexor/login/job-1/input", json={"value": ""})
    assert answer.status_code == 400 and assert_bound("POST /api/claudexor/login/{job_id}/input", answer)
    enabled = client.patch("/api/claudexor/credential-profiles/codex/p", json={"enabled": "yes"})
    assert enabled.status_code == 400 and assert_bound("PATCH /api/claudexor/credential-profiles/{harness}/{profile_id}", enabled)


def test_model_mcp_and_control_routes_answer_their_published_shapes(client, monkeypatch):
    from ouroboros import local_model

    manager = local_model.get_manager()
    monkeypatch.setattr(manager, "check_runtime", lambda **kwargs: False)
    local = client.get("/api/local-model/status")
    assert assert_bound("GET /api/local-model/status", local) == "LocalModelStatusResponse"
    not_running = client.post("/api/local-model/test")
    assert not_running.status_code == 400 and assert_bound("POST /api/local-model/test", not_running)
    for bad_start in ({}, [], {"source": 7}, {"source": "example", "n_ctx": "many"}):
        assert client.post("/api/local-model/start", json=bad_start).status_code == 400
    # Stop answers 500 with the error while the server or its installer outlived its kill (docs/CLIENT_CONTRACT.md).
    outlived_kill = "The local runtime installer did not stop when it was killed"
    for outlived, status, shape in ((outlived_kill, 500, "ErrorResponse"), (None, 200, "StatusResponse")):
        monkeypatch.setattr(manager, "stop_server", lambda outlived=outlived: outlived)
        stopped = client.post("/api/local-model/stop")
        assert stopped.status_code == status and assert_bound("POST /api/local-model/stop", stopped) == shape
    assert assert_bound("GET /api/mcp/status", client.get("/api/mcp/status")) == "McpStatusResponse"
    assert assert_bound("POST /api/mcp/refresh", client.post("/api/mcp/refresh", json={})) == "McpRefreshResponse"
    models = client.post("/api/openai-compatible/models", json={})
    assert models.status_code == 400 and assert_bound("POST /api/openai-compatible/models", models)
    catalog = client.get("/api/model-catalog?credential_profile_id=p")
    assert catalog.status_code == 400 and assert_bound("GET /api/model-catalog", catalog)
    queued = client.post("/api/command", json={"cmd": ""})
    assert assert_bound("POST /api/command", queued) == "CommandResponse" and queued.json() == {"status": "ok"}
    # A refusal before enqueue says so on the shape its status is bound to (#1603); no queue exists here.
    monkeypatch.setattr("supervisor.message_bus._BRIDGE", None)
    for body, reason in (({"cmd": "/bg start", "if_boot": "an-earlier-boot"}, "boot_changed"), ({"cmd": "/bg start"}, None)):
        refused = client.post("/api/command", json=body)
        assert refused.status_code == 409 and assert_bound("POST /api/command", refused) == "CommandRefusal"
        assert refused.json()["accepted"] is False and refused.json().get("reason_code") == reason
    assert {"accepted", "reason_code"} <= _declared("CommandRefusal")
    resumed = client.post("/api/tasks/nothing-here/resume")
    assert resumed.status_code in {404, 409} and assert_bound("POST /api/tasks/{task_id}/resume", resumed)
    rollback = client.post("/api/git/rollback", json={})
    assert rollback.status_code == 400 and assert_bound("POST /api/git/rollback", rollback)
    preflight = client.post("/api/skills/nothing/publish-preflight", json={})
    assert assert_bound("POST /api/skills/{skill}/publish-preflight", preflight) == "SkillPublishPreflightResponse"
    assert preflight.json()["state"] == "hard_block" and preflight.json()["ok"] is False


def test_the_update_status_review_pool_and_spend_answer_their_published_shapes(client, monkeypatch, tmp_path):
    from supervisor import git_ops
    from tests._workspace_git import git_repository

    # A row's price is measured from the process data root's usage ledger, which this disposable
    # root does not own; the shape does not need it, so every row reads as unpriced.
    monkeypatch.setattr("ouroboros.review_price.review_price_table", lambda *_a, **_kw: {})
    # Passive status distinguishes an unverified directory from a checkout awaiting its first check.
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    refused = client.get("/api/update/status")
    assert assert_bound("GET /api/update/status", refused) == "UpdateStatusResponse"
    assert refused.json()["check_ok"] is False and refused.json()["available"] is False
    assert any(w.startswith("git_checkout_unverified:") for w in refused.json()["warnings"])

    monkeypatch.setattr(git_ops, "REPO_DIR", git_repository(tmp_path / "repo"))
    status = client.get("/api/update/status")
    assert assert_bound("GET /api/update/status", status) == "UpdateStatusResponse"
    assert status.json()["check_ok"] is None and status.json()["update_tx"]["active"] in {True, False}
    assert assert_bound("GET /api/review-pool", client.get("/api/review-pool")) == "ReviewPoolResponse"
    spend = client.get("/api/cost-breakdown")
    assert assert_bound("GET /api/cost-breakdown", spend) == "CostBreakdownResponse"
    assert spend.json()["accounting"]["authority"] == "physical_attempt_ledger"


def test_spend_project_days_keeps_early_ledger_refusal_bound_to_the_requested_selector(client, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLockUnavailable

    token, path = "GET /api/cost-breakdown", "/api/cost-breakdown"
    selected = client.get(path, params={"project_days": "unassigned"})
    assert assert_bound(token, selected) == "CostBreakdownResponse"
    assert selected.json()["project_days"]["total"]["settled_usd"] is None
    # The room card's read: the same view alone, its own published shape.
    alone = client.get(path, params={"view": "project_days", "project_days": "unassigned"})
    assert assert_bound(token, alone) == "CostProjectDaysResponse" and set(alone.json()) == {"project_days"}
    assert alone.json()["project_days"]["total"] == selected.json()["project_days"]["total"]

    def unavailable(*_args, **_kwargs):
        raise UsageLockUnavailable("synthetic contention at the ledger read")

    monkeypatch.setattr(usage_store, "read", unavailable)
    plain = client.get(path)
    assert plain.status_code == 503 and assert_bound(token, plain) == "CostBreakdownUnavailableResponse"
    # The 503's fields and values before the room view existed, unchanged.
    assert plain.json() == {"error": "Physical-attempt accounting unavailable", "accounting": {
        "available": False, "authority": "physical_attempt_ledger", "cost_final": False, "error_code": "ledger_unavailable"}}
    selected = client.get(path, params={"project_days": "project:fixture", "days": "30"})
    assert selected.status_code == 503 and assert_bound(token, selected) == "CostBreakdownUnavailableResponse"
    assert selected.json() == {**plain.json(), "project_days": {
        "available": False, "selector": "project:fixture", "error_code": "ledger_unavailable"}}
    # Alone, the view's own refusal answers 200: no totals were asked, so none failed.
    alone = client.get(path, params={"view": "project_days", "project_days": "main", "days": "30"})
    assert alone.status_code == 200 and assert_bound(token, alone) == "CostProjectDaysResponse"
    assert alone.json() == {"project_days": {"available": False, "selector": "main", "error_code": "ledger_unavailable"}}


def test_the_costs_calendar_answers_its_published_shapes_and_refusals(client, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLockUnavailable

    token, path = "GET /api/cost-breakdown", "/api/cost-breakdown"
    month = client.get(path, params={"view": "month"})
    assert assert_bound(token, month) == "CostMonthResponse" and month.json()["cost_month"]["available"] is True
    asked = {"month": month.json()["cost_month"]["month"], "day": month.json()["cost_month"]["today"]}
    day = client.get(path, params={"view": "day", "day": asked["day"]})
    assert assert_bound(token, day) == "CostDayResponse" and day.json()["cost_day"]["works"] == []

    def unavailable(*_args, **_kwargs):
        raise UsageLockUnavailable("synthetic contention at the ledger read")

    monkeypatch.setattr(usage_store, "read", unavailable)
    for view, shape in (("month", "CostMonthResponse"), ("day", "CostDayResponse")):
        refused = client.get(path, params={"view": view, view: asked[view]})
        assert refused.status_code == 200 and assert_bound(token, refused) == shape
        assert refused.json() == {f"cost_{view}": {"available": False, view: asked[view], "error_code": "ledger_unavailable"}}


@pytest.mark.parametrize("outcome", ["unlisted", "failed", "unpublished"])
def test_mcp_listing_evidence_matches_published_contracts(client, monkeypatch, tmp_path, outcome):
    from ouroboros import config, mcp_catalog, mcp_client
    from ouroboros.gateway import mcp as api

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    value = {"MCP_ENABLED": True, "MCP_SERVERS": [{"id": "demo", "enabled": True, "url": "https://example.test/mcp"}]}
    config.SETTINGS_PATH.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(api, "load_settings", lambda: value)
    manager = mcp_client.MCPManager()
    monkeypatch.setattr(mcp_client, "_manager", manager)
    async def listing(cfg, timeout):
        if outcome == "failed":
            raise TimeoutError("offline")
        return [{"name": "ping", "description": "Ping", "input_schema": {}}]
    manager._async_list_tools = listing
    if outcome == "unpublished":
        def cannot_publish(*args):
            raise PermissionError("catalog is locked")
        monkeypatch.setattr(mcp_catalog, "publish", cannot_publish)
    if outcome != "unlisted":
        response = client.post("/api/mcp/refresh", json={"server_id": "demo"})
        assert assert_bound("POST /api/mcp/refresh", response) == "McpRefreshResponse"
        assert response.json()["published"] is (outcome != "unpublished")
        assert bool(response.json()["publication_error"]) is (outcome == "unpublished")
    response = client.get("/api/mcp/status")
    assert assert_bound("GET /api/mcp/status", response) == "McpStatusResponse"
    row = response.json()["servers"][0]
    assert set(row) <= _declared("McpServerStatus")
    attempt = row["latest_attempt"]
    if outcome == "unlisted":
        assert attempt is None and row["listed_at"] is None and not row["complete"]
    else:
        assert set(attempt) == _declared("McpListingAttempt")
        assert attempt["ok"] is (outcome != "failed")
        invalid = {**row, "latest_attempt": {**attempt, "partial": "not a boolean"}}
        assert validate_ingress(invalid, contract_typed_dict("McpServerStatus"))


def test_mcp_status_token_matches_the_editor_with_one_saved_read(client, monkeypatch, tmp_path):
    from ouroboros import config, mcp_client
    from ouroboros.gateway import owner_settings

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mcp_client, "_manager", mcp_client.MCPManager())
    saved = {"MCP_ENABLED": True, "MCP_SERVERS": [{"id": "notes", "enabled": True, "url": "https://notes.example.test/mcp"}]}
    config.SETTINGS_PATH.write_text(json.dumps(saved), encoding="utf-8")
    editor = client.get("/api/settings").json()
    original = owner_settings.settings_read_view
    reads = []

    def read(**options):
        reads.append(options)
        return original(**options)

    monkeypatch.setattr(owner_settings, "settings_read_view", read)
    response = client.get("/api/mcp/status")
    assert assert_bound("GET /api/mcp/status", response) == "McpStatusResponse"
    body = response.json()
    assert reads == [{"strict": True}]
    assert body["server_list_token"] == editor["_meta"]["tokens"]["MCP_SERVERS"]
    assert [row["id"] for row in body["servers"]] == ["notes"]


def test_the_remote_engine_routes_answer_their_published_shapes(client, host, monkeypatch):
    """List, Check, catalog and Disconnect of a saved remote engine through the real router and attach path."""
    host.state["profiles"] = {"profiles": [{"profile": {"harness_id": "codex", "profile_id": "remote-main"},
                                            "status": {"verification": "passed"}}], "accountPools": []}
    assert assert_bound("GET /api/engine-connections", client.get("/api/engine-connections")) == "EngineConnectionsResponse"
    offline = client.get("/api/engine-connections/vps/catalog")
    assert assert_bound("GET /api/engine-connections/{name}/catalog", offline) == "EngineConnectionCatalogResponse"
    assert offline.json()["state"] == "offline"  # not connected is a state, never an empty catalog
    checked = client.post("/api/engine-connections/vps/check", json={})
    assert assert_bound("POST /api/engine-connections/{name}/check", checked) == "EngineConnectionCheckResponse"
    assert checked.json()["ok"] is True
    catalog = client.get("/api/engine-connections/vps/catalog")
    assert assert_bound("GET /api/engine-connections/{name}/catalog", catalog) == "EngineConnectionCatalogResponse"
    assert catalog.json()["state"] == "connected" and catalog.json()["accounts_state"] == "ok"
    listed = client.get("/api/engine-connections").json()["connections"][0]
    assert listed["observation"]["state"] == "connected" and listed["owed_stops"] == {"runs": 0, "starts": 0}
    gone = client.post("/api/engine-connections/missing/check", json={})
    assert assert_bound("POST /api/engine-connections/{name}/check", gone) == "ErrorResponse"
    closed = client.post("/api/engine-connections/vps/disconnect", json={})
    assert assert_bound("POST /api/engine-connections/{name}/disconnect", closed) == "EngineConnectionDisconnectResponse"
    assert closed.json() == {"name": "vps", "closed": True}
    # a removed row's name still closes its tunnel; a segment outside the name grammar never reaches the tunnel files
    removed = client.post("/api/engine-connections/gone-row/disconnect", json={})
    assert removed.status_code == 200 and removed.json() == {"name": "gone-row", "closed": False}
    outside = client.post("/api/engine-connections/Not%20A%20Name/disconnect", json={})
    assert assert_bound("POST /api/engine-connections/{name}/disconnect", outside) == "ErrorResponse"
    assert outside.status_code == 404
    import asyncio

    from starlette.requests import Request

    from ouroboros import remote_engines
    from ouroboros.gateway.engine_connections import api_engine_connection_disconnect

    asked = []
    monkeypatch.setattr(remote_engines, "retire", lambda name, **_kwargs: asked.append(name))
    dotted = asyncio.run(api_engine_connection_disconnect(Request(
        {"type": "http", "method": "POST", "path": "/", "headers": [], "path_params": {"name": ".."}})))
    assert dotted.status_code == 404 and asked == []


def test_window_preview_request_schemas_match_the_command_parser():
    from ouroboros.gateway.window_preview import _COMMAND_KEYS

    request = BY_TOKEN["POST /api/tasks/{task_id}/window-preview"]["request"]
    assert request["content_type"] == "application/json"
    published = {}
    for name in request["schemas"]:
        schema = DOCUMENT["schemas"][name]
        fields = schema["properties"]
        assert set(schema["required"]) == set(fields), name
        for key in fields.keys() - {"op"}:
            assert fields[key] == {"type": "integer"}, (name, key)
        for op in fields["op"]["enum"]:
            assert op not in published, op
            published[op] = set(fields)
    assert published == _COMMAND_KEYS


def test_every_request_and_header_fact_is_published_for_the_journeys():
    requests = {token: entry.get("request", {}).get("schemas") for token, entry in BY_TOKEN.items()}
    for token in ("POST /api/files/write", "POST /api/projects/from-task", "POST /api/skills/{skill}/toggle",
                  "POST /api/claudexor/login", "POST /api/skill-catalog/install", "POST /api/command",
                  "POST /api/schedules", "POST /api/owner/context-mode", "DELETE /api/chat/upload",
                  "POST /api/places", "POST /api/places/{place_id}"):
        assert requests[token] and requests[token] != [], token
    assert BY_TOKEN["POST /api/claudexor/maintenance/operations"]["headers"] == ["Idempotency-Key!"]
    assert BY_TOKEN["GET /api/tasks/{task_id}/artifacts/{name}"]["headers"] == ["Range"]
    plain = [token for token, entry in BY_TOKEN.items()
             if entry.get("request", {}).get("content_type") == "application/json" and not entry["request"]["schemas"]]
    # The only body still published as plain JSON is a document of setting keys; the generic save's document
    # is open too, and publishes the two control fields it never stores.
    assert sorted(plain) == ["POST /api/ui/preferences"], plain
    assert requests["POST /api/settings"] == ["SettingsSaveRequest"]


@pytest.mark.parametrize("with_summary", [False, True])
@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("cause,status,wait,phase", [
    ("own_clock", "completed", {}, "done"), ("own_clock", "running", {}, "running"),
    ("focus", "running", {"state": "waiting", "quiz_id": "q1"}, "waiting"),
    ("focus", "scheduled", {}, "queued"), ("focus", "paused", {}, "paused"),
    ("own_clock", "interrupted", {}, "unknown"),
])
def test_recent_wake_rows_match_the_typed_contract(client, monkeypatch, with_summary, live, cause, status, wait, phase):
    from ouroboros import usage_accounting
    from ouroboros.consciousness import BackgroundConsciousness
    from ouroboros.task_results import TASK_COST_META_FIELDS
    from tests._store_shared import seed_result

    root = client.app.state.drive_root
    document = json.loads((REPO / "tests/fixtures/wake_document_214a31b6.json").read_text(encoding="utf-8"))
    task_id = document["task_id"]
    document["metadata"]["wake_cause"] = cause
    if status != "completed":
        document.update(status=status, outcome_axes={}, owner_wait=wait)
        document.pop("terminal_time")
    if with_summary:
        document.update(wake_summary="Проверил состояние; нового решения не требуется.", owner_message_sent=True)
    seed_result(root, task_id, document)
    usage_accounting.record_unmetered_external_dispatch(
        task_id, drive_root=root, task_id=task_id, root_task_id=task_id, category="consciousness")
    clock = object.__new__(BackgroundConsciousness)
    clock._drive_root = root
    monkeypatch.setattr(clock, "status_snapshot", lambda: {"live_wake_task_id": task_id if live else ""})
    client.app.state.describe_consciousness = lambda: clock.details_snapshot(True)
    response = client.get("/api/consciousness")
    assert assert_bound("GET /api/consciousness", response) == "application/json"
    panel = response.json()
    row, = panel["recent_wakes"]
    assert "places" not in panel
    shape = contract_typed_dict("RecentWake")
    assert not validate_ingress(row, shape)
    assert set(row) <= _declared("RecentWake")
    assert set(TASK_COST_META_FIELDS) <= _declared("RecentWake")
    assert row["live"] is (live or status != "completed") and row["quiet"] is (not with_summary)
    assert row["phase"] == ("running" if status == "interrupted" and live else phase)
    assert row["cause"] == ("focus" if cause == "focus" else "own")
    assert ("first_reply_at" in row) is (cause == "focus")
    assert "place_id" not in row and "tool_calls" not in row
    assert row["cost_presentation"] == document["cost_presentation"]
    assert row["note"] == document["result"]
    assert ("summary" in row) is with_summary and ("said_owner" in row) is with_summary
    assert panel["recent_wakes_coverage"] == "Wakes that reached a model call in the last 48 h"
    history = {key: panel[key] for key in _declared("RecentWakesView")}
    assert not validate_ingress(history, contract_typed_dict("RecentWakesView"))
    assert not validate_ingress({**row, "place_id": "mail"}, shape), "a focus wake's place id is declared"
    for field, invalid in (("live", "false"), ("phase", "completed"), ("cause", "own_clock"), ("ended_at", 7),
                           ("place_id", 7), ("tool_calls", "16"), ("checks", [{"chip": "checked", "tool": 7}]),
                           ("cost_presentation", {"scope": "root_tree"})):
        assert validate_ingress({**row, field: invalid}, shape), field
    assert validate_ingress({key: value for key, value in row.items() if key != "task_id"}, shape)
    assert not validate_ingress({key: value for key, value in row.items()
                                 if key not in {"tool_calls", "rounds", "first_reply_at"}}, shape)


@pytest.mark.parametrize("source", ["usage", "tasks"])
@pytest.mark.parametrize("typed", [True, False])
def test_recent_wake_read_unavailability_keeps_the_panel(client, monkeypatch, source, typed):
    from ouroboros import consciousness_view, store, usage_store
    from ouroboros.consciousness import BackgroundConsciousness
    from tests._wake_summary_shared import seed_wake

    root = client.app.state.drive_root
    document = seed_wake(root)
    clock = object.__new__(BackgroundConsciousness)
    clock._drive_root = root
    next_wake = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    monkeypatch.setattr(clock, "status_snapshot", lambda: {
        "enabled": True, "next_wake_at": next_wake, "spent_24h_usd": 2.5, "places_brief": []})
    client.app.state.describe_consciousness = lambda: clock.details_snapshot(True)
    error = (usage_store.UsageLockUnavailable if source == "usage" else store.StoreBusy)("busy") if typed else ValueError("unexpected failure")
    calls = []

    def unavailable(root, **kwargs):
        calls.append(kwargs)
        raise error

    if source == "usage":
        monkeypatch.setattr(usage_store, "read", unavailable)
    else:
        monkeypatch.setattr(consciousness_view, "wake_ids", lambda *args: [document["task_id"]])
        monkeypatch.setattr(store, "open_store", unavailable)
    if not typed:
        with pytest.raises(ValueError, match="unexpected failure"):
            client.get("/api/consciousness")
    else:
        response = client.get("/api/consciousness")
        assert response.status_code == 200
        panel = response.json()
        reason = "usage ledger busy." if source == "usage" else "task store busy."
        assert panel["recent_wakes"] is None
        assert panel["recent_wakes_coverage"] == "Recent wakes could not be read: " + reason
        assert panel["status"] == "sleeping" and panel["spent_24h_usd"] == 2.5
        history = {key: panel[key] for key in _declared("RecentWakesView")}
        assert not validate_ingress(history, contract_typed_dict("RecentWakesView"))
    assert calls == ([{"allow_stale": True}] if source == "usage" else [{"write": False}])


def test_place_request_shapes_cover_the_owner_journey(client, monkeypatch):
    monkeypatch.setattr("ouroboros.place_projection.place_declarations", lambda _root: [{
        "skill": "bridge", "id": "chat", "destination": "vendor:chat", "label": "Test chat", "wakes": ["mention"],
    }])
    made = {"name": "Team", "text": "Help the team by the facts.", "model": "circle/model"}
    assert BY_TOKEN["POST /api/circles"]["request"]["schemas"] == ["CircleCreateRequest"]
    assert _declared("CircleCreateRequest") == set(made) and not validate_ingress(made, contract_typed_dict("CircleCreateRequest"))
    created = client.post("/api/circles", json=made)
    assert created.status_code == 200, created.text
    circle = created.json()["circle"]
    assert not validate_ingress(circle, contract_typed_dict("CircleSummary")) and set(circle) == _declared("CircleSummary")
    assert circle["text_author"] == "owner" and circle["name"] == "Team" and circle["model"] == "circle/model"
    connect = {"connector": "bridge", "contribution_id": "chat", "account_id": "account", "conversation_id": "room",
               "label": "Room", "note": "The team's room: answer when asked.", "description": "Where the team asks",
               "circle_id": circle["circle_id"]}
    assert BY_TOKEN["POST /api/places"]["request"]["schemas"] == ["PlaceConnectRequest"]
    assert _declared("PlaceConnectRequest") == set(connect)
    connect_type = contract_typed_dict("PlaceConnectRequest")
    assert not validate_ingress(connect, connect_type)
    assert not validate_ingress({"connector": "bridge"}, connect_type)
    assert validate_ingress({}, connect_type)  # connector is required
    connected = client.post("/api/places", json=connect)
    assert connected.status_code == 200, connected.text
    place = connected.json()["place"]
    assert place["label"] == "Test chat · Room" and place["state"] == "silent"
    assert not validate_ingress(place, contract_typed_dict("PlaceSummary"))
    assert place["model_route"] == {"value": "circle/model", "layer": "circle", "local": False}
    assert set(place["model_route"]) == _declared("PlaceModelRoute")
    assert validate_ingress({**place, "model_route": {"value": "x", "layer": "unknown"}}, contract_typed_dict("PlaceSummary"))
    assert set(place) <= _declared("PlaceSummary") and "connector_label" not in place
    # The derived quiet cause is an optional object of words: present, it validates; any other type does not.
    quiet = {"cause": "off", "word": "Hears only · consciousness off", "note": "…", "door": "consciousness"}
    assert not validate_ingress({**place, "quiet": quiet}, contract_typed_dict("PlaceSummary"))
    assert validate_ingress({**place, "quiet": "consciousness_off"}, contract_typed_dict("PlaceSummary"))
    assert "wake_review" in _declared("PlaceSummary") and "wake_review" not in place
    for state in ("pending", "ambiguous"):
        assert not validate_ingress({**place, "wake_review": state}, contract_typed_dict("PlaceSummary"))
    assert validate_ingress({**place, "wake_review": "completed"}, contract_typed_dict("PlaceSummary"))
    assert [(n["text"], n["author"]) for n in place["notes"]] == [(connect["note"], "owner")]
    assert place["circle"]["circle_id"] == circle["circle_id"] and place["circle"]["placed_by"] == "owner"
    assert not validate_ingress(place["circle"], contract_typed_dict("PlaceCircleChoice"))
    assert place["description"]["text"] == "Where the team asks" and place["description"]["author"] == "owner"
    again = client.post("/api/places", json=connect)  # a repeated Add writes nothing twice
    assert again.status_code == 409 and again.json()["code"] == "place_exists" and again.json()["place"] == place
    path = f"/api/places/{place['place_id']}"
    change = {
        "state": "silent", "wakes": ["direct_message"], "add_note": "Owner choice",
        "working_folder": str(client.files_root), "model": "test-model",
        "confirm_owner_account": {"platform_actor_id": "person", "label": "Me", "account_id": "account"},
        "expected_revision": place["revision"],
    }
    assert BY_TOKEN["POST /api/places/{place_id}"]["request"]["schemas"] == ["PlaceUpdateRequest"]
    update_type = contract_typed_dict("PlaceUpdateRequest")
    assert not validate_ingress(change, update_type)
    assert _declared("PlaceOwnerAccountRequest") == set(change["confirm_owner_account"])
    assert validate_ingress({"confirm_owner_account": {}}, update_type)
    changed = client.post(path, json=change)
    assert changed.status_code == 200, changed.text
    place = changed.json()["place"]
    assert place["state"] == "silent" and place["wakes"] == [{"fact": "direct_message", "author": "owner"}]
    assert place["notes"][1]["text"] == "Owner choice" and place["notes"][1]["author"] == "owner"
    assert place["working_folder"] == change["working_folder"] and place["model"] == change["model"]
    assert place["owner_accounts"][0]["platform_actor_id"] == "person"
    remove = {"remove_note": place["notes"][1]["note_id"], "revoke_owner_account": "person",
              "circle_id": "", "description": "", "expected_revision": place["revision"]}
    # ``peer`` belongs to a linked Ouroboros's place only: tests/test_peer_caller_gate.py writes it here.
    assert _declared("PlaceUpdateRequest") == set(change) | set(remove) | {"peer"}
    assert not validate_ingress(remove, update_type)
    listed = {key: place["owner_accounts"][0][key] for key in ("platform_actor_id", "account_id")}
    assert _declared("PlaceOwnerAccountRemoval") == set(listed)
    assert not validate_ingress({"revoke_owner_account": listed}, update_type)
    assert validate_ingress({"revoke_owner_account": {**listed, "account_id": None}}, update_type)
    removed = client.post(path, json=remove)
    assert removed.status_code == 200, removed.text
    assert [n["text"] for n in removed.json()["place"]["notes"]] == [connect["note"]]
    assert removed.json()["place"]["owner_accounts"] == [] and removed.json()["place"]["circle"] is None
    assert removed.json()["place"]["description"] is None
    conflict = client.post(path, json=change)
    assert conflict.status_code == 409 and conflict.json()["code"] == "place_revision_conflict"
    assert conflict.json()["place"] == removed.json()["place"]
    placed = client.post(path, json={"circle_id": circle["circle_id"], "expected_revision": removed.json()["place"]["revision"]})
    assert placed.status_code == 200 and placed.json()["place"]["circle"]["placed_by"] == "owner"
    reword = {"name": "Team room", "text": "New words", "model": "circle/next", "expected_revision": circle["revision"]}
    assert BY_TOKEN["POST /api/circles/{circle_id}"]["request"]["schemas"] == ["CircleUpdateRequest"]
    assert _declared("CircleUpdateRequest") == set(reword) and not validate_ingress(reword, contract_typed_dict("CircleUpdateRequest"))
    circle_path = f"/api/circles/{circle['circle_id']}"
    reworded = client.post(circle_path, json=reword)
    assert reworded.status_code == 200 and reworded.json()["circle"]["name"] == "Team room"
    assert reworded.json()["circle"]["model"] == "circle/next"
    stale = client.post(circle_path, json=reword)
    assert stale.status_code == 409 and stale.json()["code"] == "circle_revision_conflict"
    assert stale.json()["circle"] == reworded.json()["circle"]
    assert BY_TOKEN["DELETE /api/circles/{circle_id}"]["request"]["schemas"] == ["CircleDeleteRequest"]
    gone = {"expected_revision": reworded.json()["circle"]["revision"]}
    assert not validate_ingress(gone, contract_typed_dict("CircleDeleteRequest"))
    deleted = client.request("DELETE", circle_path, json=gone)
    assert deleted.status_code == 200 and deleted.json()["circle"]["text"] == "New words"
    assert deleted.json()["detached"] == [{"place_id": place["place_id"], "label": place["label"]}]
    listed = client.get("/api/places").json()
    assert listed["circles"] == [] and listed["places"][0]["circle"] is None
    assert [n["text"] for n in listed["places"][0]["notes"]] == [connect["note"]]  # the place keeps its own words
    assert BY_TOKEN["DELETE /api/places/{place_id}"]["request"]["schemas"] == ["PlaceDisconnectRequest"]
    disconnect = {"expected_revision": listed["places"][0]["revision"]}
    assert not validate_ingress(disconnect, contract_typed_dict("PlaceDisconnectRequest"))
    assert client.request("DELETE", path, json=disconnect).status_code == 200


def test_place_conflict_lookup_keeps_its_id_after_handler_cancellation(client, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from starlette.requests import Request
    from ouroboros.gateway import places_api

    monkeypatch.setattr("ouroboros.place_projection.place_declarations", lambda _root: [{
        "skill": "bridge", "id": "chat", "destination": "vendor:chat", "label": "Test chat", "wakes": ["mention"],
    }])
    connect = {"connector": "bridge", "account_id": "account", "conversation_id": "room", "note": "Help here."}
    created = client.post("/api/places", json=connect)
    assert created.status_code == 200, created.text
    place = created.json()["place"]

    async def exercise():
        queued = asyncio.Event()
        pending = []

        async def delayed_read(function):
            # A read worker can outlive its cancelled HTTP waiter.
            pending.append(function)
            queued.set()
            await asyncio.Event().wait()

        async def receive():
            return {"type": "http.request", "body": json.dumps(connect).encode(), "more_body": False}

        # Keep the mutation helper's real executor; control only this route's read dispatch.
        monkeypatch.setattr(places_api, "asyncio", SimpleNamespace(to_thread=delayed_read))
        request = Request({"type": "http", "method": "POST", "path": "/api/places",
                           "path_params": {}, "app": client.app}, receive=receive)
        handler = asyncio.create_task(places_api.api_places(request))
        try:
            await asyncio.wait_for(queued.wait(), timeout=10)
        finally:
            handler.cancel()
            with pytest.raises(asyncio.CancelledError):
                await handler
        current, = pending
        assert json.loads(json.dumps(current())) == place

    asyncio.run(exercise())


def test_the_windows_hosting_setup_request_is_what_the_card_sends():
    """Carbon RR1 N2, Neon RR1 N3: ``interfaces`` holds the connection-profile ids (strings) of the Public networks
    the owner ticked, as the Host computer card sends them; integers are not that contract."""
    shape = contract_typed_dict("WindowsHostingSetupRequest")
    card = {"key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl",
            "interfaces": ["{5C1A4B4E-0D35-4E8E-9A51-3F1C0A1D2B3C}"]}
    assert not validate_ingress(card, shape)
    assert validate_ingress({"interfaces": [7]}, shape)
    published = DOCUMENT["schemas"]["WindowsHostingSetupRequest"]["properties"]["interfaces"]
    assert published["items"] == {"type": "string"}
    assert BY_TOKEN["POST /api/windows-hosting/commands"]["request"]["schemas"] == ["WindowsHostingSetupRequest"]
    # Setup sends the same fields and the owner's approved preview of exactly them (an empty one is no approval).
    assert BY_TOKEN["POST /api/windows-hosting/setup"]["request"]["schemas"] == ["WindowsHostingSetupPressRequest"]
    press = contract_typed_dict("WindowsHostingSetupPressRequest")
    assert not validate_ingress({**card, "approval": "ab" * 16}, press)
    assert validate_ingress(card, press)
