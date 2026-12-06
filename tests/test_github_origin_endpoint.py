"""The owner HTTP flow against an isolated local Git, settings file and fake GitHub."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import threading

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from tests._workspace_git import git_repository

PATH = "/api/settings/github-origin"
PRIVATE = {"full_name": "fictional/new-copy", "visibility": "private", "id": 3, "fork": False}
PUBLIC = {"full_name": "other/selected", "visibility": "public", "id": 2, "fork": True}


@pytest.fixture
def code_copy(tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway import github_origin, settings as settings_gateway
    from ouroboros.repo_remotes import GitHubHTTPError, GitHubRemoteClient
    from supervisor import git_ops

    data = tmp_path / "data"
    data.mkdir()
    settings = data / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", settings)
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.delenv("GITHUB_REPO", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    settings.write_text(json.dumps({"GITHUB_TOKEN": "fictional-secret", "TOTAL_BUDGET": 200}), encoding="utf-8")
    repo = tmp_path / "repo"
    git_repository(repo, unborn=True)

    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("remote", "add", "origin", "git@github.com:fictional/old.git")
    git("remote", "add", "managed", "https://example.test/local-update-mirror")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", data)
    calls = []
    fake = {"login": "fictional", "readback": PRIVATE, "repos": {"other/selected": PUBLIC}}

    def request(_self, method, path, body=None):
        calls.append((method, path, body))
        if method == "POST" and path == "/user/repos":
            assert body == {"name": "new-copy", "private": True}
            if fake.get("reject_create"):
                raise GitHubHTTPError("POST", fake["reject_create"])
            fake["repos"][PRIVATE["full_name"]] = fake["readback"]
            if after_create := fake.get("after_create"):
                after_create()
            return PRIVATE
        assert method == "GET" and body is None
        if path == "/user":
            return {"login": fake["login"]}
        assert path.startswith("/repos/"), path
        if path.removeprefix("/repos/") not in fake["repos"]:
            raise GitHubHTTPError("GET", 404)
        if path == "/repos/fictional/new-copy" and fake.get("reject_readback"):
            raise GitHubHTTPError("GET", fake["reject_readback"])
        return fake["repos"][path.removeprefix("/repos/")]

    monkeypatch.setattr(GitHubRemoteClient, "_request_json", request)
    monkeypatch.setattr(git_ops, "_git_network_bounded", lambda *_a, **_k: pytest.fail("No Git network writes"))
    app = Starlette(routes=[Route(PATH, github_origin.api_github_origin, methods=["GET", "POST"]),
                            Route("/api/settings", settings_gateway.api_settings_post, methods=["POST"])])
    app.state.drive_root = data
    environment = dict(os.environ)
    with TestClient(app) as client:
        yield client, settings, git, calls, fake
    os.environ.clear()  # a saved choice projects the whole document, like every settings write
    os.environ.update(environment)


def preview(client, action="connect", target="other/selected"):
    body = {"action": action, "target": target}
    response = client.post(PATH, json=body)
    assert response.status_code == 200, response.text
    return body, response.json()


@pytest.mark.parametrize("path,body,stops", [
    (PATH, {"action": "local_only"}, True),
    ("/api/settings", {"GITHUB_REPO": ""}, True),
    ("/api/settings", {"unset": ["GITHUB_REPO"], "TOTAL_BUDGET": 215}, True),
    ("/api/settings", {"GITHUB_REPO": "", "TOTAL_BUDGET": 215}, False),
])
def test_explicit_clear_with_empty_setting_and_existing_git_copy(code_copy, path, body, stops):
    client, settings, git, calls, _ = code_copy
    from ouroboros import config

    # Older Colab wrote the shipped blank even when nobody had chosen where to keep code.
    settings.write_text(json.dumps({**json.loads(settings.read_bytes()), "GITHUB_REPO": ""}))
    os.environ["GITHUB_REPO"] = "fictional/from-environment"
    assert config.load_settings()["GITHUB_REPO"] == "fictional/from-environment"
    result = client.post(path, json=body)
    assert result.status_code == 200, result.text
    assert client.get(PATH).json()["local_only"] is stops
    assert git("remote", "get-url", "origin") == "git@github.com:fictional/old.git"
    assert json.loads(settings.read_text(encoding="utf-8"))["TOTAL_BUDGET"] == body.get("TOTAL_BUDGET", 200)
    assert calls == []
    os.environ["GITHUB_REPO"] = "fictional/another-launch"
    expected = "" if stops else "fictional/another-launch"
    assert config.load_settings()["GITHUB_REPO"] == expected
    assert client.post("/api/settings", json={"TOTAL_BUDGET": 225}).status_code == 200
    document = json.loads(settings.read_bytes())
    assert {k: v for k, v in document.items() if k == "GITHUB_REPO"} == ({"GITHUB_REPO": ""} if stops else {})
    assert config.load_settings()["GITHUB_REPO"] == expected


@pytest.mark.parametrize("body, stops", [
    ({"TOTAL_BUDGET": 210}, False),
    ({"GITHUB_REPO": "example/previous"}, False),
    ({"GITHUB_REPO": ""}, True),
    ({"GITHUB_REPO": None, "if_unchanged": {"GITHUB_REPO": "token"}}, True),
    ({"GITHUB_REPO": "  ", "unset": []}, True),
    ({"unset": ["GITHUB_REPO"], "TOTAL_BUDGET": 210}, True),
    ({"GITHUB_REPO": "", "TOTAL_BUDGET": 210}, False),
    ({"GITHUB_REPO": "", "unset": ["OUROBOROS_MAX_WORKERS"]}, False),
])
def test_code_copy_intent_depends_on_settings_fields_only(body, stops):
    from ouroboros.gateway.owner_settings import settings_writer_fields
    from ouroboros.remote_recipients import CONFIRMATION_FIELD
    from ouroboros.repo_remotes import settings_keep_code_local

    assert settings_keep_code_local(settings_writer_fields({**body, CONFIRMATION_FIELD: None})) is stops


def test_head_reads_code_copy_status_without_parsing_a_write(monkeypatch):
    from starlette.responses import JSONResponse

    from ouroboros.gateway import github_origin

    reads = []

    def status():
        reads.append(True)
        return JSONResponse({"token_saved": False, "saved_repo": "", "current": "", "local_only": False})

    async def no_write(*_args):
        pytest.fail("Reading code-copy status must not parse a write")

    monkeypatch.setattr(github_origin, "_local_copy_status", status)
    monkeypatch.setattr(github_origin, "request_json_or", no_write)
    app = Starlette(routes=[Route(PATH, github_origin.api_github_origin, methods=["GET", "HEAD", "POST"])])
    with TestClient(app) as client:
        get = client.get(PATH)
        head = client.head(PATH)
        assert head.status_code == get.status_code == 200
        assert head.content == b""
        assert head.headers["content-length"] == get.headers["content-length"]
        assert client.delete(PATH).status_code == 405
    assert len(reads) == 2


@pytest.mark.parametrize("choice", ["connect", "local_only"])
def test_other_settings_preserve_a_saved_code_copy_choice(code_copy, choice):
    from ouroboros.settings_defaults import GITHUB_LOCAL_REVISION

    client, settings, _git, calls, _fake = code_copy
    if choice == "connect":
        body, shown = preview(client)
        chosen = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    else:
        chosen = client.post(PATH, json={"action": "local_only"})
    assert chosen.status_code == 200, chosen.text
    status = client.get(PATH).json()
    assert status["local_only"] is (choice == "local_only")
    assert status["saved_repo"] == ("other/selected" if choice == "connect" else "")
    keys = {"GITHUB_REPO", GITHUB_LOCAL_REVISION}
    before = {k: v for k, v in json.loads(settings.read_bytes()).items() if k in keys}
    calls.clear()

    for fields in ({"TOTAL_BUDGET": 214}, {"TOTAL_BUDGET": 215, "GITHUB_REPO": ""}):
        saved = client.post("/api/settings", json=fields)
        assert saved.status_code == 200, saved.text
        stored = json.loads(settings.read_bytes())
        assert stored["TOTAL_BUDGET"] == fields["TOTAL_BUDGET"]
        assert {k: v for k, v in stored.items() if k in keys} == before
        assert client.get(PATH).json() == status
    assert calls == []


def test_refused_git_clear_never_saves_other_fields(code_copy):
    from ouroboros import config
    from supervisor import git_ops

    client, settings, _git, calls, _ = code_copy
    seeded = {**json.loads(settings.read_bytes()), "GITHUB_REPO": "fictional/old"}
    settings.write_bytes(config.serialize_settings(seeded).encode("utf-8"))
    config.load_settings(migrate=True, strict=True)  # settle the boot's own write before testing a refused save
    before = settings.read_bytes()
    assert json.loads(before) == {**seeded, "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "full"}
    assert seeded["TOTAL_BUDGET"] == 200

    git_config = git_ops.current_repo_dir() / ".git" / "config"
    git_before = git_config.read_bytes()
    lock = git_config.with_name("config.lock")
    lock.touch(exist_ok=False)
    try:
        result = client.post("/api/settings", json={"unset": ["GITHUB_REPO"], "TOTAL_BUDGET": 215})
    finally:
        lock.unlink()
    assert result.status_code == 502 and result.json()["code"] == "origin_unconfirmed"
    assert result.json()["saved"] is False and settings.read_bytes() == before and calls == []
    assert git_config.read_bytes() == git_before


def test_status_does_not_call_a_mixed_push_destination_a_personal_copy(code_copy):
    client, _settings, git, calls, _ = code_copy
    git("remote", "set-url", "--push", "origin", "git@github.com:fictional/old.git")
    git("remote", "set-url", "--add", "--push", "origin", "https://example.test/local-update-mirror")
    assert client.get(PATH).json() == {"token_saved": True, "saved_repo": "", "current": "", "local_only": False}
    assert calls == []


def test_preview_and_cancel_leave_local_choices_and_github_unchanged(code_copy):
    client, settings, git, calls, _ = code_copy
    digest = settings.read_bytes()
    response = client.get(PATH)
    assert response.json() == {"token_saved": True, "saved_repo": "", "current": "fictional/old",
                               "local_only": False}
    assert calls == []
    _, shown = preview(client)
    assert shown | {"confirmation": ""} == {"status": "preview", "account": "fictional", "repo": "other/selected",
                                             "visibility": "public", "current": "fictional/old", "confirmation": ""}
    assert [method for method, *_ in calls] == ["GET", "GET"]
    assert settings.read_bytes() == digest
    assert git("remote", "get-url", "origin") == "git@github.com:fictional/old.git"
    assert "fictional-secret" not in str(shown)


def test_accept_existing_repository_preserves_the_update_mirror_and_settings(code_copy):
    client, settings, git, calls, _ = code_copy
    assert client.post(PATH, json={"action": "local_only"}).status_code == 200
    body, shown = preview(client)
    assert client.post("/api/settings", json={"TOTAL_BUDGET": 214}).status_code == 200
    saved = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    assert saved.status_code == 200, saved.text
    assert saved.json()["status"] == "saved" and saved.json()["repo"] == "other/selected"
    assert git("remote", "get-url", "origin") == "https://github.com/other/selected.git"
    assert git("remote", "get-url", "managed") == "https://example.test/local-update-mirror"
    assert all(method == "GET" for method, *_ in calls)  # no creation or push
    document = json.loads(settings.read_text(encoding="utf-8"))
    assert document["GITHUB_REPO"] == "other/selected" and document["TOTAL_BUDGET"] == 214
    assert "fictional-secret" not in saved.text


def test_managed_login_can_preview_and_connect_another_owners_repository(code_copy):
    client, _settings, git, calls, fake = code_copy
    fake["login"] = "person_shortcode"
    fake["repos"]["org_shortcode/selected"] = {**PUBLIC, "full_name": "org_shortcode/selected"}
    body, shown = preview(client, target="org_shortcode/selected")
    assert (shown["account"], shown["repo"], shown["visibility"]) == ("person_shortcode", "org_shortcode/selected", "public")
    result = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    assert result.status_code == 200, result.text
    assert git("remote", "get-url", "origin") == "https://github.com/org_shortcode/selected.git"
    assert all(method == "GET" for method, *_ in calls)


def test_preview_names_a_password_conflict_without_touching_manual_git(code_copy):
    client, settings, git, calls, _ = code_copy
    manual = "https://reader:fixture-password@github.com/other/selected.git"
    git("remote", "set-url", "origin", manual)
    before = settings.read_bytes()
    result = client.post(PATH, json={"action": "connect", "target": "other/selected"})
    assert result.status_code == 400 and result.json()["code"] == "github_origin_refused"
    assert "contains a password" in result.json()["error"]
    assert "fixture-password" not in result.text and "confirmation" not in result.json()
    assert settings.read_bytes() == before and git("remote", "get-url", "origin") == manual
    assert all(method == "GET" for method, *_ in calls)


def test_explicit_remove_retries_app_credential_cleanup_when_effective_token_is_empty(code_copy):
    from supervisor import git_ops

    client, settings, _git, calls, _ = code_copy
    settings.write_text(json.dumps({**json.loads(settings.read_bytes()), "GITHUB_TOKEN": ""}))
    directory = git_ops.current_repo_dir() / ".git"
    app = directory / "ouroboros-code-copy.credentials"
    legacy = directory / "credentials"
    app.write_bytes(b"https://x-access-token:fixture-stale@github.com/other/selected\n")
    legacy.write_bytes(b"https://x-access-token:fixture-unrelated@github.com\n")
    assert client.post("/api/settings", json={"GITHUB_TOKEN": "", "TOTAL_BUDGET": 213}).status_code == 200
    assert app.read_bytes()  # a blank on an ordinary save is not a Remove action
    before = {path: path.read_bytes() for path in (settings, directory / "config", app, legacy)}
    refused = client.post("/api/settings", json={"unset": ["GITHUB_TOKEN"]})
    assert refused.status_code == 400 and refused.json()["saved"] is False
    assert "ordinary non-secret settings" in refused.json()["error"]
    assert all(path.read_bytes() == original for path, original in before.items())
    result = client.post("/api/settings", json={"GITHUB_TOKEN": ""})
    assert result.status_code == 200, result.text
    assert not app.read_bytes() and legacy.read_bytes() == before[legacy]
    assert calls == []


@pytest.mark.parametrize("changed", ["visibility", "id", "login", "git", "token", "action", "local_only"])
def test_confirmation_rejects_changed_choice(code_copy, changed):
    client, settings, git, calls, fake = code_copy
    if changed == "local_only":
        assert client.post(PATH, json={"action": "local_only"}).status_code == 200
    body, shown = preview(client)
    if changed == "git":
        git("remote", "set-url", "origin", "git@github.com:fictional/updated.git")
    elif changed == "local_only":
        assert client.post(PATH, json={"action": "local_only"}).status_code == 200
    elif changed == "login":
        fake["login"] = "someone-else"
    elif changed == "token":
        settings.write_text(json.dumps({"GITHUB_TOKEN": "new-fictional-secret"}), encoding="utf-8")
    elif changed == "action":
        body = {"action": "create_private", "target": "new-copy"}
    else:
        fake["repos"]["other/selected"] = {**PUBLIC, changed: "private" if changed == "visibility" else 22}
    original = settings.read_bytes()
    current = git("remote", "get-url", "origin")
    refused = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    assert refused.status_code == 409 and refused.json()["code"] == "preview_changed"
    assert all(method == "GET" for method, *_ in calls)
    assert settings.read_bytes() == original and git("remote", "get-url", "origin") == current


@pytest.mark.parametrize("verified", [True, False])
def test_create_only_after_confirmation_and_verify_exact_private_identity(code_copy, verified):
    client, settings, git, calls, fake = code_copy
    if not verified:
        fake["readback"] = {**PRIVATE, "visibility": "public"}
    body, shown = preview(client, "create_private", "new-copy")
    assert shown["visibility"] == "private" and shown["repo"] == PRIVATE["full_name"]
    assert all(method == "GET" for method, *_ in calls)
    response = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    assert calls[-2:] == [("POST", "/user/repos", {"name": "new-copy", "private": True}),
                          ("GET", "/repos/fictional/new-copy", None)]
    stored = json.loads(settings.read_text(encoding="utf-8"))
    if verified:
        assert response.status_code == 200, response.text
        assert stored["GITHUB_REPO"] == "fictional/new-copy"
        assert git("remote", "get-url", "origin") == "https://github.com/fictional/new-copy.git"
        repeat = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
        assert repeat.status_code == 400
        assert sum(method == "POST" for method, *_ in calls) == 1
    else:
        assert response.status_code == 502 and response.json()["code"] == "creation_unverified"
        assert "GITHUB_REPO" not in stored and git("remote", "get-url", "origin") == "git@github.com:fictional/old.git"


@pytest.mark.parametrize("stage,status,expected", [
    ("reject_create", 403, "creation_refused"), ("reject_create", 422, "creation_refused"),
    ("reject_readback", 403, "creation_unverified"),
])
def test_creation_refusal_depends_on_the_request_that_failed(code_copy, stage, status, expected):
    client, settings, git, calls, fake = code_copy
    body, shown = preview(client, "create_private", "new-copy")
    fake[stage] = status
    before = settings.read_bytes()
    result = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    assert (result.status_code, result.json()["code"]) == (409 if stage == "reject_create" else 502, expected)
    assert sum(method == "POST" for method, *_ in calls) == 1
    assert settings.read_bytes() == before and git("remote", "get-url", "origin") == "git@github.com:fictional/old.git"


def test_local_only_during_creation_preserves_the_newer_settings_choice(code_copy):
    client, settings, git, _calls, fake = code_copy
    assert client.post(PATH, json={"action": "local_only"}).status_code == 200
    body, shown = preview(client, "create_private", "new-copy")

    def keep_local():
        assert client.post("/api/settings", json={"GITHUB_REPO": ""}).status_code == 200

    fake["after_create"] = keep_local
    result = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    assert result.status_code == 409 and "was created" in result.json()["error"]
    assert client.get(PATH).json()["local_only"] and json.loads(settings.read_bytes())["GITHUB_REPO"] == ""
    assert git("remote", "get-url", "origin") == "git@github.com:fictional/old.git"


def test_the_choice_and_its_clear_are_projected_and_recorded_as_the_owners_own(code_copy, monkeypatch):
    from ouroboros import config, settings_integrity
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "send_with_budget", lambda *_a, **_k: pytest.fail("an app press is no Main row"))
    client, settings, git, calls, _ = code_copy
    settings.write_text(json.dumps({**json.loads(settings.read_bytes()), "OUROBOROS_RUNTIME_MODE": "pro"}))
    monkeypatch.setattr(config, "_BOOT_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    app = {"X-Ouroboros-Surface": "app", "X-Ouroboros-Actor": "owner"}
    body, shown = preview(client)
    assert client.post(PATH, json={**body, "confirmation": shown["confirmation"]}, headers=app).status_code == 200
    assert os.environ["GITHUB_REPO"] == "other/selected"
    assert os.environ["OUROBOROS_RUNTIME_MODE"] == "advanced"
    assert json.loads(settings.read_bytes())["OUROBOROS_RUNTIME_MODE"] == "pro"
    after_reset = dict(os.environ)
    settings_integrity.drop_projection(after_reset)
    assert "GITHUB_REPO" not in after_reset  # our mirror, never an independent operator input
    calls.clear()
    kept = client.post(PATH, json={"action": "local_only"}, headers=app)
    assert kept.status_code == 200 and kept.json()["status"] == "local_only", kept.text
    assert calls == [] and "GITHUB_REPO" not in os.environ
    assert json.loads(settings.read_text(encoding="utf-8"))["GITHUB_REPO"] == ""
    assert git("remote", "get-url", "origin") == "https://github.com/other/selected.git"
    assert client.get(PATH).json() == {"token_saved": True, "saved_repo": "", "current": "other/selected", "local_only": True}
    events = [json.loads(line) for line in (settings.parent / "logs" / "events.jsonl").read_bytes().splitlines()]
    assert [row["choice"] for row in events if row.get("action") == "github_origin"] == ["connect", "local_only"]
    body, shown = preview(client)  # and back
    assert client.post(PATH, json={**body, "confirmation": shown["confirmation"]}, headers=app).status_code == 200
    assert client.get(PATH).json()["local_only"] is False


def test_local_only_reports_a_durable_save_after_projection_failure(code_copy, monkeypatch):
    from ouroboros import config

    client, settings, *_ = code_copy
    def failed(_settings):
        raise RuntimeError("fixture projection unavailable")

    monkeypatch.setattr(config, "apply_settings_to_env", failed)
    response = client.post(PATH, json={"action": "local_only"})
    assert response.status_code == 500 and response.json()["saved"] is True
    assert json.loads(settings.read_bytes())["GITHUB_REPO"] == ""


def test_creation_timeout_leaves_its_outcome_unknown(code_copy, monkeypatch):
    from ouroboros import config

    client, _settings, _git, _calls, fake = code_copy
    body, shown = preview(client, "create_private", "new-copy")
    from ouroboros.gateway import github_origin

    release, done = threading.Event(), threading.Event()
    submit = github_origin._submit
    def observe(*args):
        try:
            return submit(*args)
        finally:
            done.set()

    monkeypatch.setattr(github_origin, "_submit", observe)
    fake["after_create"] = lambda: release.wait(5)
    monkeypatch.setattr(config, "get_settings_document_lock_timeout_sec", lambda: 0.05)
    try:
        response = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
        assert response.status_code == 503
        assert response.json()["code"] == "settings_save_timeout" and response.json()["saved"] is None
    finally:
        release.set()
        assert done.wait(10)


def test_a_refused_clear_still_leaves_automatic_pushes_off(code_copy, monkeypatch):
    from ouroboros.gateway import owner_settings
    from supervisor import git_ops_remotes

    client, settings, _git, _calls, _ = code_copy
    settings.write_text(json.dumps({**json.loads(settings.read_text(encoding="utf-8")), "GITHUB_REPO": "fictional/old"}), encoding="utf-8")
    monkeypatch.setattr(owner_settings, "write_text_atomic", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk")))
    refused = client.post(PATH, json={"action": "local_only"})
    assert refused.status_code == 409 and refused.json()["code"] == "local_only_not_saved" and refused.json()["saved"] is False
    assert "Automatic pushes are off" in git_ops_remotes.publication_refusal()


@pytest.mark.parametrize("refusal", ["reset", "policy", "update source"])
def test_what_this_computer_refuses_never_reaches_github(code_copy, monkeypatch, refusal):
    from ouroboros import server_liveness
    from ouroboros.gateway import github_origin

    client, settings, git, calls, _ = code_copy
    target = "other/selected"
    if refusal == "reset":
        monkeypatch.setattr(server_liveness, "reset_boot_failed", lambda _document: True)
        monkeypatch.setattr(server_liveness, "boot_document", lambda *_a, **_k: {"error": "Finish Reset first."})
    elif refusal == "policy":
        monkeypatch.setattr(github_origin, "choice_refusal", lambda _key, _value: "Managed by the organization.")
    else:
        target = "https://me@github.com/razzant/ouroboros.git"
    original = settings.read_bytes()
    for extra in ({}, {"confirmation": "anything"}):
        response = client.post(PATH, json={"action": "connect", "target": target, **extra})
        assert response.status_code == (403 if refusal == "policy" else 409), response.text
        assert response.json()["code"] == {"reset": "reset_interrupted", "policy": "managed_by_deployment",
                                          "update source": "managed_origin"}[refusal]
    assert calls == [] and settings.read_bytes() == original
    assert git("remote", "get-url", "origin") == "git@github.com:fictional/old.git"


@pytest.mark.parametrize("target", ["new-copy.git", "fictional/new-copy", "https://github.com/fictional/new-copy", "..", "two words"])
def test_a_private_copy_needs_a_name_github_keeps_as_typed(code_copy, target):
    client, _settings, _git, calls, _ = code_copy
    response = client.post(PATH, json={"action": "create_private", "target": target})
    assert response.status_code == 400 and "repository name" in response.json()["error"]
    assert [path for _method, path, _body in calls] == ["/user"]


def test_the_client_names_a_moved_repository_and_an_unread_answer(monkeypatch):
    import urllib.error

    from ouroboros import repo_remotes

    class Opener:
        def open(self, req, timeout):
            if req.get_method() == "POST":
                raise http.client.IncompleteRead(b"{")  # GitHub may have created it
            raise urllib.error.HTTPError(req.full_url, 301, "moved", {}, None)

    monkeypatch.setattr(repo_remotes.urllib.request, "build_opener", lambda *_a: Opener())
    client = repo_remotes.GitHubRemoteClient("fictional-secret")
    with pytest.raises(ValueError, match="GitHub moved this repository"):
        client.repo_info("example/renamed")
    with pytest.raises(RuntimeError, match="could not be read"):
        client.create_private_repo("new-copy")


def test_an_unread_creation_answer_is_uncertain_and_not_repeated(code_copy, monkeypatch):
    from ouroboros.repo_remotes import GitHubRemoteClient

    client, settings, git, calls, _ = code_copy
    body, shown = preview(client, "create_private", "new-copy")
    original = settings.read_bytes()
    attempts = []

    def unread(_self, name):
        attempts.append(name)
        raise RuntimeError("GitHub's answer could not be read.")

    monkeypatch.setattr(GitHubRemoteClient, "create_private_repo", unread)
    response = client.post(PATH, json={**body, "confirmation": shown["confirmation"]})
    assert response.status_code == 502 and response.json()["code"] == "creation_unverified"
    assert shown["repo"] in response.json()["error"]
    assert attempts == ["new-copy"] and settings.read_bytes() == original
    assert git("remote", "get-url", "origin") == "git@github.com:fictional/old.git"
