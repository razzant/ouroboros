"""One Settings journey for #1023, on the real page and owner HTTP handlers.

The loopback UI fixture serves the candidate's web assets. The two Settings
routes use an in-process ASGI client, disposable settings and Git, and a fake
GitHub transport. No account is contacted, no repository is created remotely,
and the public contribution link is observed, never opened.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlsplit

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from tests._workspace_git import git, git_repository
from tests.launcher_network_guard import deny_real_network
from tests.settings_browser_helpers import commit_row, open_settings, settings_page
from tests.test_subscription_setup_browser import (
    capture,
    subscription_ui as subscription_ui,
)

pytestmark = pytest.mark.ui_browser

ORIGIN = "/api/settings/github-origin"
TOKEN = "synthetic-demo-github-token"
ACCOUNT = "octo-fixture"
PUBLIC = "fixture-team/public-mirror"
PRIVATE_NAME = "ouroboros-private-fixture"
PRIVATE = f"{ACCOUNT}/{PRIVATE_NAME}"
MANAGED = "https://updates.example.invalid/fixture"


@pytest.fixture
def github_settings(subscription_ui, monkeypatch, tmp_path):
    from ouroboros import config
    from ouroboros.gateway import github_origin, settings
    from ouroboros.repo_remotes import GitHubHTTPError, GitHubRemoteClient
    from supervisor import git_ops

    profile = tmp_path / "profile"
    profile.mkdir()
    for key in ("HOME", "USERPROFILE", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(key, str(profile))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(profile / ".gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    repo = git_repository(tmp_path / "repo", unborn=True)
    git(repo, "remote", "add", "managed", MANAGED)
    data = tmp_path / "data"
    data.mkdir()
    document = data / "settings.json"
    document.write_text(json.dumps({"TOTAL_BUDGET": 200}), encoding="utf-8")
    for key, path in {"APP_ROOT": tmp_path, "SETTINGS_PATH": document, "DATA_DIR": data, "REPO_DIR": repo}.items():
        monkeypatch.setattr(config, key, path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", data)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    for key, path in {"APP_ROOT": tmp_path, "DATA_DIR": data, "SETTINGS_PATH": document, "REPO_DIR": repo}.items():
        monkeypatch.setenv(f"OUROBOROS_{key}", str(path))
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GITHUB_TOKEN", "")
    monkeypatch.setenv("GITHUB_REPO", "")
    # Leave validation, writing, readback and Git's local config change real.
    monkeypatch.setattr(settings, "_build_network_meta", lambda *_args: {})
    monkeypatch.setattr(settings, "_has_started_agent_tasks", lambda: False)
    for target in ("supervisor.state.refresh_budget_from_settings", "supervisor.queue.refresh_timeouts_from_settings",
                   "ouroboros.extension_loader.reload_all", "ouroboros.mcp_client.configuration_changed"):
        monkeypatch.setattr(target, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(settings, "_start_supervisor_if_needed_for_request", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(git_ops, "_git_network_bounded", lambda *_a, **_k: pytest.fail("Unexpected Git transfer"))

    from supervisor import git_ops_remotes

    follow = git_ops_remotes.follow_settings_save
    followed = []
    def observe_save(current, previous, changed):
        warnings = follow(current, previous, changed)
        followed.append((tuple(changed), warnings))
        return warnings

    monkeypatch.setattr(git_ops_remotes, "follow_settings_save", observe_save)
    calls, requests = [], []
    repos = {PUBLIC: {"full_name": PUBLIC, "id": 41, "visibility": "public", "fork": True}}

    def fake_github(client, method, path, body=None):
        assert client.token == TOKEN
        calls.append((method, path, body))
        if (method, path) == ("POST", "/user/repos"):
            assert body == {"name": PRIVATE_NAME, "private": True}
            assert PRIVATE not in repos
            repos[PRIVATE] = {"full_name": PRIVATE, "id": 42, "visibility": "private", "fork": False}
            return repos[PRIVATE]
        assert method == "GET" and body is None
        if path == "/user":
            return {"login": ACCOUNT}
        assert path in {f"/repos/{PUBLIC}", f"/repos/{PRIVATE}"}, path
        slug = path.removeprefix("/repos/")
        if slug not in repos:
            raise GitHubHTTPError("GET", 404)
        return repos[slug]

    monkeypatch.setattr(GitHubRemoteClient, "_request_json", fake_github)
    app = Starlette(routes=[
        Route("/api/settings", settings.api_settings_get, methods=["GET"]),
        Route("/api/settings", settings.api_settings_post, methods=["POST"]),
        Route(ORIGIN, github_origin.api_github_origin, methods=["GET", "POST"]),
    ])
    app.state.drive_root, app.state.repo_dir = data, repo
    environment = dict(os.environ)  # a saved choice projects the whole document into it
    ui, page = subscription_ui, subscription_ui["page"]
    host = urlsplit(ui["url"]).netloc
    page.route("**/*", lambda route: route.fallback() if urlsplit(route.request.url).netloc == host else route.abort())
    with TestClient(app) as client:
        def bridge(route):
            request = route.request
            path = urlsplit(request.url).path
            # Tripwire beneath the fake GitHub transport, scoped to these ASGI calls.
            with deny_real_network() as unexpected:
                if request.method == "POST":
                    body = request.post_data_json
                    requests.append((path, body))
                    origin_headers = {key: request.headers.get(key) for key in ("x-ouroboros-surface", "x-ouroboros-actor")}
                    assert origin_headers == {"x-ouroboros-surface": "app", "x-ouroboros-actor": "owner"}
                    response = client.post(path, json=body, headers=origin_headers)
                else:
                    assert request.method == "GET"
                    response = client.get(path)
            assert not unexpected, "Settings handlers must not open a network connection"
            route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

        for path in ("/api/settings", ORIGIN):
            page.route(ui["url"] + path, bridge)
        yield ui, repo, document, calls, requests, followed
    os.environ.clear()
    os.environ.update(environment)


def test_token_and_code_copy_are_separate_owner_choices(github_settings):
    from playwright.sync_api import expect

    ui, repo, document, calls, requests, followed = github_settings
    page = ui["page"]
    engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    assert page.context.browser.browser_type.name == engine
    page.set_viewport_size({"width": 1050, "height": 679})
    page.goto(ui["url"] + "/#settings")
    open_settings(page).locator('[data-settings-open="accounts"]').click()
    listing = settings_page(page, "accounts")
    token = listing.locator('[data-setting-row="GITHUB_TOKEN"]')
    git_config = (repo / ".git" / "config").read_bytes()
    token.get_by_role("button", name="Add", exact=True).click()
    assert commit_row(page, "GITHUB_TOKEN", TOKEN).startswith("Saved")
    expect(token.locator("[data-secret-state]")).to_have_text("Saved")
    assert requests == [("/api/settings", {"GITHUB_TOKEN": TOKEN})] and not calls
    assert len(followed) == 1 and "GITHUB_TOKEN" in followed[0][0] and followed[0][1] == []
    saved_token = document.read_bytes()
    stored = json.loads(saved_token)
    assert stored["GITHUB_TOKEN"] == TOKEN and not stored.get("GITHUB_REPO")
    assert git(repo, "remote").splitlines() == [b"managed"]
    assert (repo / ".git" / "config").read_bytes() == git_config
    assert not (repo / ".git" / "credentials").exists()
    assert not (repo / ".git" / "ouroboros-code-copy.credentials").exists()
    token.scroll_into_view_if_needed()
    capture(page, f"github-code-copy-{engine}-01-token-saved")

    copy_door = listing.locator('[data-setting-row="GITHUB_REPO"]')
    expect(copy_door).to_contain_text("GitHub code copy")
    expect(copy_door.locator("[data-code-copy]")).to_have_text("Not chosen")
    copy_door.click()
    copy = settings_page(page, "accounts/github-code")
    current = copy.locator("[data-github-copy-current]")
    connect_result = copy.locator("[data-github-copy-result]")
    local_result = copy.locator("[data-github-local-result]")
    target = copy.get_by_role("textbox", name="Repository", exact=True)
    public = copy.get_by_role("button", name="Preview connection", exact=True)
    private = copy.get_by_role("button", name="Preview new private repository", exact=True)
    keep_local = copy.get_by_role("button", name="Keep only on this computer", exact=True)
    expect(current).to_have_text("No code copy connected.")
    expect(private).to_be_enabled()
    expect(keep_local).to_be_disabled()  # nothing is kept elsewhere
    expect(copy.get_by_role("heading", name="Contribute to Ouroboros")).to_be_visible()
    expect(copy.get_by_text("A public branch or pull request is a separate action", exact=False)).to_be_visible()
    guide = copy.get_by_role("link", name="Contribution guide")
    expect(guide).to_be_visible()
    assert len(requests) == 1 and not calls  # opening the copy page only reads local state
    guide.scroll_into_view_if_needed()
    capture(page, f"github-code-copy-{engine}-02-local-and-contribution")

    def confirm_with_ack(dialog, label, result, text):
        # Observe from before the click: a slow test driver may return after
        # the acknowledgement has already left the live result line.
        result.evaluate("""(node, text) => {
            delete node.dataset.testAcknowledged;
            const observer = new MutationObserver(() => {
                if (node.dataset.tone !== 'ok' || node.textContent !== text) return;
                node.dataset.testAcknowledged = 'yes';
                observer.disconnect();
            });
            observer.observe(node, { childList: true, characterData: true, subtree: true });
        }""", text)
        dialog.get_by_role("button", name=label, exact=True).click()
        expect(result).to_have_attribute("data-test-acknowledged", "yes")

    def preview(button, value, name, slug, visibility, visibility_label="Visibility"):
        target.fill(value)
        button.focus()
        page.keyboard.press("Enter")
        dialog = page.get_by_role("dialog", name=name, exact=True)
        details = dialog.locator("details[open]")
        expect(details.locator("dt")).to_have_text(["GitHub account", "Repository", visibility_label])
        expect(details.locator("dd")).to_have_text([ACCOUNT, slug, visibility])
        expect(dialog.get_by_text("No code or data is uploaded now.", exact=False)).to_be_visible()
        assert all(method == "GET" for method, *_ in calls)
        assert document.read_bytes() == saved_token and git(repo, "remote").splitlines() == [b"managed"]
        return dialog

    dialog = preview(public, PUBLIC, "Connect this code copy?", PUBLIC, "Public")
    capture(page, f"github-code-copy-{engine}-03-public-preview")
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(dialog).to_have_count(0)
    expect(connect_result).to_have_text("Code copy unchanged.")
    expect(public).to_be_focused()
    expect(target).to_have_value(PUBLIC)
    expect(current).to_have_text("No code copy connected.")
    assert requests[1:] == [(ORIGIN, {"action": "connect", "target": PUBLIC})]
    assert document.read_bytes() == saved_token and git(repo, "remote").splitlines() == [b"managed"]
    capture(page, f"github-code-copy-{engine}-04-cancelled")

    dialog = preview(private, PRIVATE_NAME, "Create and connect a private code copy?", PRIVATE, "Private", "Expected visibility")
    capture(page, f"github-code-copy-{engine}-05-private-preview")
    confirm_with_ack(dialog, "Create and connect", connect_result, f"Connected {PRIVATE}.")
    expect(current).to_have_text(f"Current code copy: {PRIVATE}")
    capture(page, f"github-code-copy-{engine}-06-private-connected")
    requested = {"action": "create_private", "target": PRIVATE_NAME}
    assert len(requests) == 4 and requests[2] == (ORIGIN, requested)
    path, confirmed = requests[3]
    assert path == ORIGIN and confirmed == {**requested, "confirmation": confirmed["confirmation"]}
    assert isinstance(confirmed["confirmation"], str) and confirmed["confirmation"]
    assert [call for call in calls if call[0] != "GET"] == [("POST", "/user/repos", {"name": PRIVATE_NAME, "private": True})]
    assert git(repo, "remote", "get-url", "origin").decode().strip() == f"https://github.com/{PRIVATE}.git"
    assert git(repo, "remote", "get-url", "managed").decode().strip() == MANAGED
    assert json.loads(document.read_bytes()) == {**stored, "GITHUB_REPO": PRIVATE}

    # And back: the choice is cleared and pushes stop; Git's remote, the repository and the token stay.
    keep_local.focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog", name="Keep the code only on this computer?", exact=True)
    expect(dialog.get_by_text(PRIVATE, exact=False)).to_be_visible()
    capture(page, f"github-code-copy-{engine}-07-local-only-dialog")
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    expect(local_result).to_have_text("Code copy unchanged.")
    expect(current).to_have_text(f"Current code copy: {PRIVATE}")
    assert len(requests) == 4
    expect(keep_local).to_be_focused()
    keep_local.click()
    confirm_with_ack(dialog, "Keep only here", local_result, "Code changes stay on this computer.")
    expect(connect_result).to_have_text("")
    expect(current).to_contain_text("Only on this computer.")
    capture(page, f"github-code-copy-{engine}-08-local-only")
    expect(keep_local).to_be_disabled()
    expect(public).to_be_enabled()
    assert requests[4:] == [(ORIGIN, {"action": "local_only"})]
    local_document = json.loads(document.read_bytes())
    assert local_document.pop("_github_local_revision")
    assert local_document == {**stored, "GITHUB_REPO": ""}
    assert git(repo, "remote", "get-url", "origin").decode().strip() == f"https://github.com/{PRIVATE}.git"
    events_path = document.parent / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert [(row["surface"], row["actor"], row["changes"]["GITHUB_REPO"]["new"]) for row in rows
            if row.get("action") == "settings_changed" and "GITHUB_REPO" in row.get("changes", {})] == [
        ("app", "owner", PRIVATE), ("app", "owner", "")]

    target.fill(PRIVATE)
    local_ru = "Изменения кода остаются на этом компьютере."
    local_status = "Только на этом компьютере. Ouroboros не отправляет изменения в {repo}."
    page.evaluate("""async entries => {
        const { applyPayload } = await import('/static/modules/i18n.js');
        applyPayload({language: 'ru', entries});
    }""", {
        "Code changes stay on this computer.": {"text": local_ru},
        "Connected {repo}.": {"text": "Подключён {repo}."},
        "Only on this computer. Ouroboros does not push to {repo}; the repository and your Git setup stay.":
            {"text": local_status},
    })
    expect(current).to_have_text(local_status.format(repo=PRIVATE))
    expect(connect_result).to_have_text("")
    expect(target).to_be_focused()
    expect(target).to_have_value(PRIVATE)
    public.click()
    connect_dialog = page.get_by_role("dialog", name="Connect this code copy?", exact=True)
    confirm_with_ack(connect_dialog, "Connect", connect_result, f"Подключён {PRIVATE}.")
    expect(current).to_have_text(f"Current code copy: {PRIVATE}")
    expect(local_result).to_have_text("")

    # A failed repository preview keeps its error and draft when the owner turns off pushes.
    target.fill(PRIVATE_NAME)
    private.click()
    existing_repo_error = "That repository already exists."
    expect(connect_result).to_contain_text(existing_repo_error)
    keep_local.click()
    confirm_with_ack(dialog, "Keep only here", local_result, local_ru)
    expect(current).to_have_text(local_status.format(repo=PRIVATE))
    expect(connect_result).to_contain_text(existing_repo_error)
    expect(target).to_have_value(PRIVATE_NAME)
    open_settings(page, "accounts")
    expect(copy_door.locator("[data-code-copy]")).to_have_text("Not chosen")

    # Hold the next real preview's parsed response until the shell has returned to Main.
    open_settings(page, "accounts/github-code")
    expect(target).to_have_value(PRIVATE_NAME)  # leaving the Settings level retained its draft
    target.fill(PUBLIC)
    page.evaluate("""async () => {
        const { apiClient } = await import('/static/modules/api_client.js');
        const change = apiClient.githubOriginChange;
        apiClient.githubOriginChange = async (body) => {
            apiClient.githubOriginChange = change;
            const preview = await change(body);
            await new Promise(resolve => { window.releaseCopyPreview = resolve; });
            return preview;
        };
    }""")
    count = len(requests)
    before = document.read_bytes(), (repo / ".git" / "config").read_bytes()
    public.click()
    page.wait_for_function("() => Boolean(window.releaseCopyPreview)")
    page.locator('[data-nav-page="chat"]').first.click()
    expect(page.locator("#page-chat.active")).to_be_visible()
    page.evaluate("""async () => {
        window.releaseCopyPreview();
        delete window.releaseCopyPreview;
        await new Promise(resolve => setTimeout(resolve, 0)); // drain the preview's already-parsed response
    }""")
    expect(connect_dialog).to_have_count(0)
    assert requests[count:] == [(ORIGIN, {"action": "connect", "target": PUBLIC})]
    assert (document.read_bytes(), (repo / ".git" / "config").read_bytes()) == before
    open_settings(page, "accounts/github-code")
    expect(target).to_have_value(PUBLIC)
    expect(target).to_be_editable()
    expect(public).to_be_enabled()
    public.click()
    expect(connect_dialog).to_be_visible()  # only a fresh press may ask again
    connect_dialog.get_by_role("button", name="Cancel", exact=True).click()
    assert requests[count:] == [(ORIGIN, {"action": "connect", "target": PUBLIC})] * 2
