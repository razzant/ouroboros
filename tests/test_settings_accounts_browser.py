"""Accounts and keys pages: passive list, explicit provider activation, local key writes and phone layout."""
from __future__ import annotations

import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.test_harness_maintenance_browser import _inventory_row
from tests.test_onboarding_layout_browser import ASKED_FOR, OPEN_JOB, UNCONFIRMED, creates, serve_open_login
from tests.test_settings_partial_save import APP, _client, document as document, isolated_settings as isolated_settings
from tests.settings_browser_helpers import open_settings, settings_page, open_entry, go_back, commit_row, press_editor_save, search_settings

subscription_ui = setup_browser.subscription_ui

pytestmark = [pytest.mark.ui_browser]


@pytest.fixture
def accounts_ui(subscription_ui):
    ui, page = subscription_ui, subscription_ui["page"]
    profiles = ui["fixture"]["status"]["profiles"]["profiles"]
    seed = copy.deepcopy(profiles[0])
    profiles[:] = []
    for number in range(18):
        profile = copy.deepcopy(seed)
        profile["profile"].update(harness_id="codex", profile_id=f"studio-{number + 1:02}",
                                  display_name=f"studio-{number + 1:02}@example.com", enabled=number != 4)
        profile["identity"] = {"email": f"studio-{number + 1:02}@example.com", "plan": "Pro"}
        profile["status"].update(verification="failed" if number == 2 else "passed",
                                  verification_source="vendor", availability="unavailable" if number == 2 else "available")
        profiles.append(profile)
    ui["fixture"]["status"]["quota"] = [{"subject": {"harness": "codex", "subject_id": p["profile"]["profile_id"]},
        "freshness": "fresh", "constraints": [{"id": "window", "used_ratio": number / 20,
        "resets_at": "2027-01-01T12:00:00Z"}]} for number, p in enumerate(profiles)]
    ui["settings"].update(OPENROUTER_API_KEY="synthetic-mask...", GITHUB_TOKEN="synthetic-mask...", GITHUB_REPO="studio/home",
        TEAM_HOOK="synthetic-mask...", OUROBOROS_CONNECTIONS=[{"kind": "openrouter", "name": "research",
        "label": "Research", "api_key": "synthetic-mask..."}])
    ui["settings"]["_meta"].update(custom_secret_keys=["TEAM_HOOK"], effects={"OUROBOROS_CONNECTIONS": "next_call",
        "GITHUB_TOKEN": "now", "GITHUB_REPO": "now"}, tokens={"OUROBOROS_CONNECTIONS": "list-1", "GITHUB_REPO": "repo-1"})
    facts = {"stale": False, "revision": 1, "program_reads": [], "probes": [], "reveals": [], "actions": []}
    program = _inventory_row("codex")
    program.update(newest={"status": "available", "version": "3.0.0", "source": "https://vendor.invalid/latest"},
                   updateAvailable="yes", releaseNotesUrl="https://vendor.invalid/releases")

    def settings(route):
        ui["settings"]["_meta"]["connections"] = [{"kind": "openrouter", "id": "openrouter", "name": "", "builtin": True,
            "enabled": True, "configured": True, "source": "settings"}, *[{"kind": row["kind"], "id": f"{row['kind']}@{row['name']}",
            "name": row["name"], "label": row.get("label", ""), "builtin": False, "enabled": row.get("enabled", True),
            "configured": True, "source": "settings"} for row in ui["settings"]["OUROBOROS_CONNECTIONS"]]]
        if ui["settings"].get("OPENAI_API_KEY"):
            ui["settings"]["_meta"]["connections"].append({"kind": "openai", "id": "openai", "name": "", "builtin": True,
                "enabled": True, "configured": True, "source": "settings"})
        for item in ui["settings"]["_meta"]["connections"]:
            item["edit_revision"] = f"{item['id']}#{facts['revision']:024x}"
        if route.request.method == "GET":
            route.fulfill(json=ui["settings"])
            return
        body = route.request.post_data_json
        ui["posts"].append(("/api/settings", body))
        if facts["stale"]:
            facts["stale"] = False
            route.fulfill(status=409, json={"saved": False, "code": "settings_changed_elsewhere", "error": "Changed elsewhere"})
            return
        changes = {}
        for key, value in body.items():
            if key == "if_unchanged":
                continue
            old = ui["settings"].get(key)
            ui["settings"][key] = value
            changes[key] = {"withheld": "structure" if key == "OUROBOROS_CONNECTIONS" else "secret"} if key != "GITHUB_REPO" else {"old": old, "new": value, "token": "repo-2"}
        facts["revision"] += 1
        ui["settings"]["_meta"]["tokens"]["OUROBOROS_CONNECTIONS"] = f"list-{facts['revision']}"
        route.fulfill(json={"status": "saved", "saved": True, "changes": changes})

    def inventory(route):
        facts["program_reads"].append(route.request.url)
        route.fulfill(json={"harnesses": [program]})

    def test_key(route):
        facts["probes"].append(route.request.post_data_json)
        route.fulfill(json={"ok": False, "error": "No credits"})

    def account_action(route):
        facts["actions"].append((route.request.method, route.request.url, route.request.post_data_json))
        route.fulfill(json={"ok": True})

    page.route("**/api/settings", settings)
    page.route("**/api/claudexor/maintenance/harnesses*", inventory)
    page.route("**/api/providers/test", test_key)
    page.route("**/api/claudexor/credential-profiles/**", account_action)
    page.route("**/api/extensions", lambda route: route.fulfill(json={"skills": [
        {"name": "weather", "grants": {"requested_keys": ["WEATHER_TOKEN"]}}], "live": {"settings_sections": []}}))
    return {**ui, "facts": facts}


def no_overflow(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    assert page.locator("[data-settings-page]:visible").evaluate("e => e.scrollWidth <= e.clientWidth + 1")


def test_accounts_is_passive_and_provider_activation_is_explicit(accounts_ui):
    from playwright.sync_api import expect
    ui, page = accounts_ui, accounts_ui["page"]
    page.goto(ui["url"] + "/#settings")
    home = open_settings(page)
    home.locator('[data-settings-open="accounts"]').click()
    listing = settings_page(page, "accounts")
    expect(listing.locator('[data-entry-id="openrouter"]')).to_be_visible()
    # The section list reads the engine's saved quota/roster and its programs as they stand: no start, no catalogue.
    account_reads = [urlsplit(url) for url in ui["reads"] if "/claudexor/status" in url]
    assert account_reads and {(url.path, url.query) for url in account_reads} == {("/api/claudexor/status", "view=quota")}
    starts = [url for url in ui["reads"] if any(part in url for part in ("/model-catalog", "/review-pool"))]
    assert starts == [] and ui["posts"] == []
    assert ui["facts"]["program_reads"] and {urlsplit(url).query for url in ui["facts"]["program_reads"]} == {""}
    listed = len(ui["facts"]["program_reads"])
    provider = open_entry(page, "codex")
    expect(provider.locator(".harness-account-row")).to_have_count(18)
    expect(provider.locator(".harness-account-row").first).to_have_attribute("data-profile", "studio-03")
    expect(provider.locator("[data-family-maintenance]")).to_contain_text("3.0.0")
    assert ["checkLatest=true" in url for url in ui["facts"]["program_reads"][listed:]] == [True]
    # One full status read; the independent passive roster/quota reads (`?view=quota`) are separate.
    assert [urlsplit(url).query for url in ui["reads"] if "/claudexor/status" in url and urlsplit(url).query != "view=quota"] == [""]
    go_back(page)
    expect(listing.locator('[data-entry-id="codex"]')).to_have_count(1)
    expect(listing.locator('[data-entry-id="codex"]')).to_contain_text("18")
    expect(listing.locator(".harness-account-row")).to_have_count(0)
    open_settings(page)
    assert "accounts:key:openrouter" in search_settings(page, "OpenRouter key")
    page.locator('[data-settings-result="accounts:key:openrouter"]').click()
    expect(settings_page(page, "accounts/key/openrouter").locator("[data-editor-save]")).to_be_visible()


def test_a_missing_program_is_found_and_installed_from_its_head(accounts_ui):
    """Owner's choice A (26.11.2026): programs the engine lacks stand in the list with one press; fictitious engine."""
    from playwright.sync_api import expect
    ui, page = accounts_ui, accounts_ui["page"]
    absent = {"selection": {"path": None, "realPath": None, "version": None, "versionOutput": None, "overrideEnv": None,
              "overrideValue": None}, "updateAvailable": "cannot_tell", "newest": {"status": "not_read", "source": None}}
    rows = [_inventory_row("codex"), {**_inventory_row("agy"), **absent}, {**_inventory_row("opencode"), **absent}]
    page.route("**/api/claudexor/maintenance/harnesses*", lambda route: route.fulfill(json={"harnesses": rows}))
    logins = []

    def login(route):
        logins.append(route.request.post_data_json)
        route.fulfill(status=400, json={"error": "Antigravity keeps each account under its own name.",
                                        "code": "credential_profile_required", "required_actions": ["add_named_account"]})

    page.route("**/api/claudexor/login", login)
    for index, (width, height) in enumerate(((1100, 750), (390, 844))):
        page.set_viewport_size({"width": width, "height": height})
        page.goto(ui["url"] + "/#settings")
        listing = open_settings(page, "accounts")
        agy = listing.locator('[data-entry-id="agy"]')
        expect(agy).to_contain_text("Not installed where Claudexor runs")
        if not index:  # accounts unread may hold one a first sign-in would duplicate: Install alone until Check reads them
            expect(agy.get_by_role("button", name="Install Antigravity", exact=True)).to_be_visible()
            listing.locator("[data-accounts-check]").click()
        expect(agy.get_by_role("button", name="Install & connect Antigravity")).to_be_visible()
        expect(listing.locator('[data-entry-id="opencode"]').get_by_role("button", name="Install OpenCode")).to_be_visible()
        expect(listing.locator('[data-entry-id="codex"] [data-program-install]')).to_have_count(0)
        no_overflow(page)
        setup_browser.capture(page, f"settings-missing-programs-{width}")
    agy.get_by_role("button", name="Install & connect Antigravity").click()
    provider = settings_page(page, "accounts/agy")
    expect(provider.locator("[data-profile-name-entry]")).to_be_visible()
    assert logins == [{"harness": "agy", "login_flow": "device_auth"}] and ui["posts"] == []
    no_overflow(page)
    setup_browser.capture(page, "settings-missing-program-signin-390")


def test_a_running_sign_in_is_followed_from_its_account_row_on_a_phone(accounts_ui):
    """#5499 in Settings: Sign in beside another running Codex sign-in shows that one, its steps and Cancel in view; a
    second press creates nothing. Cancel ends just it, and Connect again signs in the account asked for. Fictitious."""
    from playwright.sync_api import expect
    ui, page = accounts_ui, accounts_ui["page"]
    ui["fixture"]["status"]["profiles"]["profiles"][:] = copy.deepcopy(UNCONFIRMED)
    ui["fixture"]["status"]["quota"] = []
    asked = serve_open_login(page)
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(ui["url"] + "/#settings")
    provider = open_settings(page, "accounts/codex")
    sign_in = provider.locator('.harness-account-row[data-profile="codex-default"] [data-harness-login]')
    sign_in.click()
    card = provider.locator('[data-family-login="codex"] [data-login-card]')
    expect(card.locator("[data-login-observed]")).to_be_visible()
    expect(card.locator("h4")).to_contain_text("default store")
    for control in ("[data-copy-device-code]", "[data-login-cancel]"):
        expect(card.locator(control)).to_be_in_viewport(ratio=1)
    setup_browser.capture(page, "settings-open-sign-in-390")
    sign_in.click()
    expect(card.locator("[data-login-cancel]")).to_be_in_viewport(ratio=1)
    assert creates(asked) == [ASKED_FOR], asked
    card.locator("[data-login-cancel]").click()
    expect(card.locator("[data-login-retry]")).to_have_text("Connect again")
    expect(card.locator("[data-login-retry]")).to_be_in_viewport(ratio=1)
    with page.expect_request(lambda r: r.method == "POST" and urlsplit(r.url).path == "/api/claudexor/login"):
        card.locator("[data-login-retry]").click()
    assert creates(asked) == [ASKED_FOR, ASKED_FOR], asked
    assert [path for method, path, _ in asked if method == "DELETE"] == [f"/api/claudexor/login/{OPEN_JOB['jobId']}"], asked
    no_overflow(page)


def test_openai_compatible_key_form_explains_opencode_go(subscription_ui):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui["page"]
    page.goto(ui["url"])
    open_settings(page, "accounts").locator('[data-open-path="accounts/key/new"]').click()
    editor = settings_page(page, "accounts/key/new")
    editor.get_by_label("Provider", exact=True).select_option("openai-compatible")
    expect(editor.get_by_role("textbox", name="OpenAI Compatible Base URL", exact=True)).to_be_editable()
    hint = editor.locator(".settings-card-note").filter(has_text="OpenCode Go")
    expect(hint).to_be_visible()
    expect(hint.locator("code").first).to_have_text("https://opencode.ai/inference/go/openai/v1")
    assert not ui["posts"]  # reading setup guidance needs neither a save nor a provider test
    setup_browser.capture(page, "settings-opencode-go-connection")


def test_key_switch_save_test_and_confirmed_removal(accounts_ui):
    from playwright.sync_api import expect
    ui, page = accounts_ui, accounts_ui["page"]
    page.goto(ui["url"] + "/#settings")
    listing = open_settings(page, "accounts")
    head = listing.locator('[data-entry-id="openrouter@research"]')
    expect(head.locator("[data-entry-switch]")).to_be_checked()
    waiting = []
    # The head's door as drawn: no read below takes it from the head (#3345).
    page.evaluate("window.keyDoor = document.querySelector('[data-entry-id=\"openrouter@research\"] [data-entry-open]')")
    same_door = "() => document.querySelector('[data-entry-id=\"openrouter@research\"] [data-entry-open]') === window.keyDoor"

    def hold_read(route):
        waiting.append(route)
        page.evaluate(f"window.keyReadsHeld = {len(waiting)}")

    page.route("**/api/settings", hold_read)
    head.locator(".ui-switch").click()
    page.wait_for_function("window.keyReadsHeld === 1")
    write_read = waiting[0]
    expect(head.locator("[data-entry-switch]")).not_to_be_checked()
    assert not ui["posts"], "the optimistic switch changes before the fresh read and write"
    # The list is shown again while the write waits, with another key changed meanwhile, and its read lands first: the
    # change is drawn, the head keeps its door and the switch stays as pressed and held (the shell's signal, section_levels.js).
    ui["settings"]["GITHUB_REPO"] = "studio/elsewhere"
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', {detail: {path: 'accounts', place: 'settings'}}))")
    page.wait_for_function("window.keyReadsHeld >= 2")
    released = waiting[1:]
    for route in released:
        route.fallback()
    expect(listing.locator('[data-setting-row="GITHUB_REPO"]')).to_contain_text("studio/elsewhere")
    expect(head.locator("[data-entry-switch]")).to_be_disabled()
    expect(head.locator("[data-entry-switch]")).not_to_be_checked()
    assert page.evaluate(same_door), "the head keeps its door through the read"
    page.unroute("**/api/settings", hold_read)
    for route in waiting[1 + len(released):]:  # a read made meanwhile is answered too; the write's read lands last
        route.fallback()
    write_read.fallback()
    expect(head.locator("[data-entry-switch]")).to_be_enabled()
    expect(head.locator("[data-entry-switch]")).not_to_be_checked()
    assert page.evaluate(same_door)
    body = ui["posts"][-1][1]
    assert set(body) == {"OUROBOROS_CONNECTIONS", "if_unchanged"}
    assert body["OUROBOROS_CONNECTIONS"][0]["enabled"] is False
    assert body["if_unchanged"] == {"OUROBOROS_CONNECTIONS": "list-1"}
    ui["facts"]["stale"] = True
    before = len(ui["posts"])
    head.locator(".ui-switch").click()
    expect(listing.locator("[data-entry-result]")).to_contain_text("Changed on another device")
    expect(head.locator("[data-entry-switch]")).not_to_be_checked()  # the refused press is turned back, pressable again
    expect(head.locator("[data-entry-switch]")).to_be_enabled()
    assert page.evaluate(same_door)
    assert len(ui["posts"]) == before + 1
    assert ui["posts"][-1][1]["if_unchanged"]["connection_edit"] == f"openrouter@research#{ui['facts']['revision']:024x}"
    key = open_entry(page, "openrouter@research")
    key.locator("[data-connection-label]").fill("Night research")
    assert "Saved" in press_editor_save(page)
    assert ui["posts"][-1][1]["OUROBOROS_CONNECTIONS"][0]["label"] == "Night research"
    key.locator("[data-connection-test]").click()
    expect(key.locator("[data-editor-result]")).to_contain_text("No credits")
    revision = f"openrouter@research#{ui['facts']['revision']:024x}"
    assert ui["facts"]["probes"] == [{"provider_id": "openrouter", "connection": "research", "overrides": {}, "connection_edit": revision}]
    toggle = key.locator("[data-key-toggle]")
    before = len(ui["posts"])
    toggle.focus()
    page.keyboard.press("Enter")
    expect(toggle).to_have_text("Turn off")
    expect(toggle).to_be_focused()
    assert len(ui["posts"]) == before + 1
    assert ui["posts"][-1][1]["if_unchanged"] == {"OUROBOROS_CONNECTIONS": f"list-{ui['facts']['revision'] - 1}", "connection_edit": revision}
    ui["facts"]["stale"] = True
    page.keyboard.press("Enter")
    expect(key.locator("[data-editor-result]")).to_have_text("The key was not switched. Its settings no longer matched the last read.")
    expect(toggle).to_have_text("Turn off")
    expect(toggle).to_be_focused()
    assert len(ui["posts"]) == before + 2 and ui["settings"]["OUROBOROS_CONNECTIONS"][0]["enabled"] is True
    before = len(ui["posts"])
    remove = key.locator("[data-editor-remove]")
    dialog = page.locator(".confirm-dialog-backdrop")
    remove.focus()
    page.keyboard.press("Enter")
    dialog.get_by_role("button", name="Cancel", exact=True).click()
    assert len(ui["posts"]) == before
    expect(remove).to_be_focused()
    page.keyboard.press("Enter")
    dialog.get_by_role("button", name="Remove", exact=True).click()
    expect(settings_page(page, "accounts")).to_be_visible()
    expect(head).to_have_count(0)
    assert len(ui["posts"]) == before + 1
    assert ui["posts"][-1][1]["OUROBOROS_CONNECTIONS"] == []
    token = listing.locator('[data-setting-row="GITHUB_TOKEN"]')
    token.locator("[data-secret-open]").click()
    result = commit_row(page, "GITHUB_TOKEN", "synthetic-new-token")
    assert "Saved" in result and "was" not in result and "Undo" not in result
    expect(token.locator("[data-setting-control]")).to_have_value("")
    expect(token.locator("[data-setting-undo]")).to_have_count(0)
    assert "synthetic-new-token" not in token.inner_text()


@pytest.mark.parametrize("width,height,theme", [(1000, 681, "light"), (390, 820, "dark")])
@pytest.mark.parametrize("move_focus", [False, True], ids=["save-focused", "owner-moved"])
def test_conflicted_key_save_preserves_draft_and_keyboard_recovery(accounts_ui, width, height, theme, move_focus):
    from playwright.sync_api import expect

    ui, page = accounts_ui, accounts_ui["page"]
    page.set_viewport_size({"width": width, "height": height})
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    page.goto(ui["url"] + "/#settings")
    open_settings(page, "accounts")
    key = open_entry(page, "openrouter@research")
    label = key.locator("[data-connection-label]")
    save = key.locator("[data-editor-save]")
    discard = key.locator("[data-editor-discard]")
    expect(label).to_have_value("Research")
    label.fill("Draft for analysis")
    label.evaluate("node => { window.draftLabel = node; }")
    held = []

    def hold_post(route):
        if route.request.method == "POST":
            held.append(route)
            page.evaluate("window.conflictingSaveHeld = true")
        else:
            route.fallback()

    page.route("**/api/settings", hold_post)
    save.focus()
    page.keyboard.press("Enter")
    page.wait_for_function("window.conflictingSaveHeld === true")
    expect(save).to_be_focused()
    expect(save).to_have_attribute("aria-busy", "true")
    expect(discard).to_be_disabled()
    page.keyboard.press("Enter")  # the busy Save keeps focus but cannot send a second write
    if move_focus:
        label.focus()
        label.evaluate("node => node.setSelectionRange(2, 5)")
    assert len(held) == 1 and not ui["posts"]
    ui["facts"]["stale"] = True
    page.unroute("**/api/settings", hold_post)
    held[0].fallback()

    expect(key.locator("[data-editor-result]")).to_contain_text("Discard changes")
    expect(save).to_be_disabled()
    expect(save).not_to_have_attribute("aria-busy", "true")
    expect(discard).to_be_visible()
    expect(discard).to_be_enabled()
    expect(label).to_have_value("Draft for analysis")
    assert label.evaluate("node => node === window.draftLabel")
    if move_focus:
        expect(label).to_be_focused()
        assert label.evaluate("node => [node.selectionStart, node.selectionEnd]") == [2, 5]
        discard.focus()
    expect(discard).to_be_focused()
    [(path, body)] = ui["posts"]
    assert path == "/api/settings" and body == {
        "OUROBOROS_CONNECTIONS": [{"kind": "openrouter", "name": "research", "label": "Draft for analysis", "api_key": "synthetic-mask..."}],
        "if_unchanged": {"OUROBOROS_CONNECTIONS": "list-1"},
    }
    assert ui["settings"]["OUROBOROS_CONNECTIONS"][0]["label"] == "Research"
    ui["settings"]["OUROBOROS_CONNECTIONS"][0]["label"] = "Current choice"
    page.keyboard.press("Enter")
    expect(label).to_have_value("Current choice")
    expect(discard).to_be_hidden()
    expect(save).to_be_enabled()
    expect(save).to_be_focused()
    assert len(ui["posts"]) == 1  # Discard rereads; it never stores the draft


@pytest.mark.parametrize("readback", ["matches", "unavailable", "newer"])
def test_existing_builtin_key_keeps_typing_and_rebases_only_on_its_receipt(subscription_ui, document, monkeypatch, readback):
    """K1: the real Settings editor and writer, with the first committed reply held at the browser boundary."""
    from playwright.sync_api import expect

    key = "ANTHROPIC_API_KEY"
    initial, first, later, other = (f"fixture-anthropic-{part}" for part in ("original", "first", "later", "other"))
    monkeypatch.delenv(key, raising=False)
    document.write_text(json.dumps({key: initial, "TOTAL_BUDGET": 145, "OUROBOROS_MODEL_SAFETY": "openai::fixture"}),
                        encoding="utf-8")
    ui, page = subscription_ui, subscription_ui["page"]
    page.set_viewport_size({"width": 1000, "height": 681})
    requests, replies, held = [], [], []
    read_revisions = []
    masked = "fixture-..."  # all four keys deliberately have the same visible prefix
    read_unavailable = False

    def stored_key():
        return json.loads(document.read_text(encoding="utf-8"))[key]

    def answer(route, response):
        route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

    with _client(monkeypatch, document, project=True) as http, ThreadPoolExecutor(max_workers=1) as worker:
        def settings(route):
            if route.request.method == "GET":
                if read_unavailable:
                    read_revisions.append(None)
                    route.fulfill(status=503, json={"error": "The saved settings could not be read."})
                    return
                response = worker.submit(http.get, "/api/settings").result(timeout=8)
                assert response.status_code == 200 and not any(value in response.text for value in (initial, first, later, other))
                current = response.json()
                assert current[key] == masked
                read_revisions.append(next(row["edit_revision"] for row in current["_meta"]["connections"] if row["id"] == "anthropic"))
            else:
                assert route.request.method == "POST"
                body = route.request.post_data_json
                requests.append(body)
                headers = {k: v for k, v in route.request.headers.items() if k.startswith("x-ouroboros-")}
                response = worker.submit(http.post, "/api/settings", json=body, headers=headers).result(timeout=8)
                replies.append(response)
                if len(requests) == 1:
                    held.append(route)
                    page.evaluate("window.builtinKeyReplyHeld = true")
                    return
            answer(route, response)

        page.route("**/api/settings", settings)
        page.goto(ui["url"] + "/#settings")
        editor = open_settings(page, "accounts/key/anthropic")
        field = editor.locator('[data-connection-field="api_key"]')
        save, line = editor.locator("[data-editor-save]"), editor.locator("[data-editor-result]")
        expect(field).to_have_value(masked)  # an already configured key, filled from the real masked GET
        shown_revision = read_revisions[-1]  # all reads before the first write name the initial binding
        field.fill(first)
        save.click()
        page.wait_for_function("window.builtinKeyReplyHeld === true")
        receipt = replies[0].json()
        assert replies[0].status_code == 200 and receipt["status"] == "saved" and stored_key() == first
        revision = receipt["connection_edit"]
        assert requests == [{key: first, "if_unchanged": {"connection_edit": shown_revision}}]
        assert shown_revision and revision and shown_revision != revision
        field.fill(later)
        field.evaluate("e => { window.builtinKeyField = e; e.setSelectionRange(2, 6, 'backward'); }")
        read_unavailable = readback == "unavailable"
        expected_read = None if read_unavailable else revision
        if readback == "newer":
            moved = worker.submit(http.post, "/api/settings", json={key: other, "if_unchanged": {"connection_edit": revision}},
                                  headers=APP).result(timeout=8)
            assert moved.status_code == 200 and moved.json()["status"] == "saved" and stored_key() == other
            expected_read = moved.json()["connection_edit"]
            assert expected_read and expected_read != revision
        read_revisions.clear()
        answer(held.pop(), replies[0])
        expect(line).to_contain_text("Changes made since are not saved yet" if readback == "matches"
                                     else "Discard changes to read it")
        assert field.evaluate("e => [e === window.builtinKeyField, e === document.activeElement, e.value,"
                              " e.selectionStart, e.selectionEnd, e.selectionDirection]") == [True, True, later, 2, 6, "backward"]
        assert len(requests) == 1 and stored_key() == (other if readback == "newer" else first)
        assert expected_read in read_revisions
        if readback == "matches":
            save.click()
            expect(line).to_contain_text("Saved")
            expect(editor.locator("[data-editor-discard]")).to_be_hidden()
            assert requests == [
                {key: first, "if_unchanged": {"connection_edit": shown_revision}},
                {key: later, "if_unchanged": {"connection_edit": revision}},
            ]
            assert replies[1].status_code == 200 and replies[1].json()["status"] == "saved" and stored_key() == later
            assert replies[1].json()["connection_edit"] != revision
        else:
            expect(save).to_be_disabled()
            expect(editor.locator("[data-editor-discard]")).to_be_visible()


def test_a_key_half_typed_stays_through_the_list_read_again(accounts_ui):
    """#3345. Accounts read again (shown anew, another key changed meanwhile) while half a key stands typed in a key's
    open field with the caret in it: the change is drawn, and the field is the node it was, open and focused, its typed
    value and selection as left. Nothing is written."""
    from playwright.sync_api import expect
    ui, page = accounts_ui, accounts_ui["page"]
    page.goto(ui["url"] + "/#settings")
    listing = open_settings(page, "accounts")
    token = listing.locator('[data-setting-row="GITHUB_TOKEN"]')
    token.locator("[data-secret-open]").click()
    field = token.locator("[data-setting-control]")
    field.fill("synthetic-half")
    field.evaluate("node => { node.setSelectionRange(3, 9); window.keyField = node; }")
    ui["settings"]["GITHUB_REPO"] = "studio/elsewhere"
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', {detail: {path: 'accounts', place: 'settings'}}))")
    expect(listing.locator('[data-setting-row="GITHUB_REPO"]')).to_contain_text("studio/elsewhere")
    kept = ("node => [node === window.keyField, document.activeElement === node, node.closest('[data-secret-field]').hidden,"
            " node.value, node.selectionStart, node.selectionEnd]")
    assert field.evaluate(kept) == [True, True, False, "synthetic-half", 3, 9]
    assert not ui["posts"]


@pytest.mark.parametrize("home_first", [False, True], ids=["editor-first", "home-first"])
def test_clean_key_editor_follows_the_accepted_home_read_on_reconnect(accounts_ui, home_first):
    from playwright.sync_api import expect

    ui, page = accounts_ui, accounts_ui["page"]
    page.set_viewport_size({"width": 1000, "height": 681})
    page.goto(ui["url"] + "/#settings")
    key = open_settings(page, "accounts/key/openrouter/research")
    field = key.locator('[data-connection-field="api_key"]')
    expect(field).to_have_value("synthetic-mask...")
    expect(page.locator('#page-settings [data-settings-home]')).to_be_visible()
    old = page.evaluate("async () => (await fetch('/api/settings')).json()")
    held = []

    def hold(route):
        if route.request.method == "GET":
            held.append(route)
            page.evaluate("n => window.keyReconnectReads = n", len(held))
        else:
            route.fallback()

    ui["settings"]["OUROBOROS_CONNECTIONS"][0]["api_key"] = "rotated-synthetic-mask..."
    ui["facts"]["revision"] += 1
    now = page.evaluate("async () => (await fetch('/api/settings')).json()")
    page.route("**/api/settings", hold)
    # Exercise the real shell's reconnect subscribers: the editor asks first, then the Home beside it.
    page.evaluate("window.__ouroWs.emit('open', {previouslyConnected: true})")
    page.wait_for_function("window.keyReconnectReads >= 2")
    order = [(1, now), (0, old)] if home_first else [(0, old), (1, now)]
    for index, response_body in order:
        with page.expect_response("**/api/settings"):
            held[index].fulfill(json=response_body)
    expect(field).to_have_value("rotated-synthetic-mask...")
    key.locator("[data-connection-test]").click()
    expect(key.locator("[data-editor-result]")).to_contain_text("No credits")
    assert ui["facts"]["probes"][-1]["connection_edit"] == f"openrouter@research#{ui['facts']['revision']:024x}"
    assert len(held) == 2 and not ui["posts"]


def test_accepted_key_revision_retires_show_and_test_even_with_the_same_mask(accounts_ui):
    from playwright.sync_api import expect

    ui, page = accounts_ui, accounts_ui["page"]
    page.goto(ui["url"] + "/#settings")
    key = open_settings(page, "accounts/key/openrouter/research")
    field = key.locator('[data-connection-field="api_key"]')
    preview = key.locator(".settings-secret-value")
    result = key.locator("[data-editor-result]")
    old_secret = "synthetic-mask-old-secret"
    page.route("**/api/settings/secret", lambda route: route.fulfill(json={"value": old_secret}))
    page.route("**/api/providers/test", lambda route: route.fulfill(json={"ok": True}))
    expect(field).to_have_value("synthetic-mask...")
    field.evaluate("e => { window.keyField = e; }")
    key.locator(".secret-toggle").click()
    expect(preview).to_have_text(old_secret)
    key.locator("[data-connection-test]").click()
    expect(result).to_contain_text("Works")

    def refresh(model, *, revision):
        ui["settings"]["OUROBOROS_MODEL"] = model
        ui["facts"]["revision"] = revision
        page.evaluate("window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', "
                      "{detail: {path: 'accounts/key/openrouter/research', place: 'settings'}}))")

    refresh("openrouter@research::fixture", revision=1)
    expect(key.locator("[data-key-lead]")).to_have_text("Main.")
    expect(preview).to_have_text(old_secret)
    expect(result).to_contain_text("Works")
    refresh("openrouter::fixture", revision=2)  # a different credential with the same masked value
    expect(key.locator("[data-key-lead]")).to_have_text("No role uses it.")
    expect(preview).to_be_hidden()
    expect(preview).to_have_text("")
    expect(result).to_have_text("")
    expect(field).to_have_value("synthetic-mask...")
    assert field.evaluate("node => node === window.keyField") and not ui["posts"]


@pytest.mark.parametrize("type_during_save", [False, True])
def test_add_key_retires_only_the_submitted_draft_on_the_settings_stack(accounts_ui, type_during_save):
    from playwright.sync_api import expect

    ui, page = accounts_ui, accounts_ui["page"]
    page.set_viewport_size({"width": 390, "height": 820})
    page.goto(ui["url"] + "/#settings")
    listing = open_settings(page, "accounts")
    add = listing.locator('[data-open-path="accounts/key/new"]')
    add.click()
    key = settings_page(page, "accounts/key/new")
    label = key.locator("[data-connection-label]")
    secret = key.locator('[data-connection-field="api_key"]')
    label.fill("Night batch")
    secret.fill("synthetic-submitted-once")
    key.locator(".secret-toggle").click()
    expect(key.locator(".settings-secret-value")).to_have_text("synthetic-submitted-once")
    held = []

    def hold_post(route):
        if route.request.method != "POST":
            route.fallback()
            return
        held.append(route)
        page.evaluate("window.addKeyHeld = true")

    page.route("**/api/settings", hold_post)
    key.locator("[data-editor-save]").click()
    page.wait_for_function("window.addKeyHeld === true")
    if type_during_save:
        label.fill("Morning batch")
    page.unroute("**/api/settings", hold_post)
    held.pop().fallback()
    if type_during_save:
        expect(key.locator("[data-editor-result]")).to_contain_text("The new draft is not saved")
        expect(label).to_have_value("Morning batch")
        expect(secret).to_have_value("")
        expect(key.locator(".settings-secret-value")).to_have_text("")
        go_back(page)
    expect(listing.locator('[data-entry-id="openrouter@night-batch"]')).to_be_visible()
    add.click()
    expect(label).to_have_value("Morning batch" if type_during_save else "")
    expect(secret).to_have_value("")
    expect(key.locator(".settings-secret-value")).to_have_text("")
    assert len(ui["posts"]) == 1
    assert ui["posts"][0][1]["OUROBOROS_CONNECTIONS"][-1]["label"] == "Night batch"


def test_legacy_base_address_keeps_its_more_selection_and_one_blur_commit(accounts_ui):
    from playwright.sync_api import expect

    ui, page = accounts_ui, accounts_ui["page"]
    ui["settings"].update(OPENAI_API_KEY="synthetic-mask...", OPENAI_BASE_URL="https://old.invalid/v1",
                          OUROBOROS_MODEL="openrouter::fictional")
    page.set_viewport_size({"width": 390, "height": 820})
    page.goto(ui["url"] + "/#settings")
    key = open_settings(page, "accounts/key/openai")
    row = key.locator('[data-setting-row="OPENAI_BASE_URL"]')
    more = key.locator("details[data-settings-fold]").filter(has=page.locator('[data-setting-row="OPENAI_BASE_URL"]'))
    more.locator(":scope > summary").click()
    address = row.locator("[data-setting-control]")
    expect(address).to_have_value("https://old.invalid/v1")
    address.fill("https://typed.invalid/v1")
    address.evaluate("e => { e.setSelectionRange(8, 13); window.legacyField = e; window.legacyMore = e.closest('details'); }")
    ui["settings"]["OUROBOROS_MODEL"] = "openai::fictional"
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', "
                  "{detail: {path: 'accounts/key/openai', place: 'settings'}}))")
    expect(key.locator("[data-key-lead]")).to_have_text("Main.")
    assert address.evaluate("e => [e === window.legacyField, e.closest('details') === window.legacyMore, window.legacyMore.open, "
                            "e === document.activeElement, e.value, e.selectionStart, e.selectionEnd]") == [
        True, True, True, True, "https://typed.invalid/v1", 8, 13]
    assert not ui["posts"]
    with page.expect_request(lambda request: request.method == "POST" and request.url.endswith("/api/settings")) as blurred:
        page.keyboard.press("Tab")
    assert blurred.value.post_data_json == {"OPENAI_BASE_URL": "https://typed.invalid/v1"}
    expect(address).not_to_be_focused()
    expect(row.locator("[data-setting-result]")).to_contain_text("Saved")
    assert ui["posts"] == [("/api/settings", {"OPENAI_BASE_URL": "https://typed.invalid/v1"})]
    assert ui["settings"]["OPENAI_BASE_URL"] == "https://typed.invalid/v1"


@pytest.mark.parametrize("width,height", [(1087, 740), (320, 640)])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_accounts_provider_and_key_layout_and_evidence(accounts_ui, width, height, theme):
    from playwright.sync_api import expect
    ui, page = accounts_ui, accounts_ui["page"]
    page.set_viewport_size({"width": width, "height": height})
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    page.goto(ui["url"] + "/#settings")
    open_settings(page, "accounts/codex")
    expect(page.locator(".harness-account-row")).to_have_count(18)
    expect(page.locator("[data-family-maintenance]")).to_contain_text("3.0.0")
    evidence = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")

    def shot(name):
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        no_overflow(page)
        if evidence:
            Path(evidence).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(evidence) / f"e3-{name}-{width}x{height}-{theme}.png"), animations="disabled")

    shot("provider-top")
    if width == 320:
        page.locator("[data-family-maintenance]").evaluate("e => { const page = e.closest('[data-settings-page]'); page.scrollTop += e.getBoundingClientRect().top - page.getBoundingClientRect().top - 42; }")
    shot("provider")
    listing = open_settings(page, "accounts")
    expect(listing.locator('[data-entry-id="codex"]')).to_have_count(1)
    expect(listing.locator('[data-entry-id="codex"]')).to_contain_text("18")
    expect(listing.locator('[data-setting-row="TEAM_HOOK"]')).to_be_visible()
    page.locator("[data-settings-page]:visible").evaluate("e => e.scrollTop = 0")
    shot("accounts-top")
    listing.locator('[data-setting-row="TEAM_HOOK"]').scroll_into_view_if_needed()
    shot("accounts-end")
    key = open_settings(page, "accounts/key/openrouter/research")
    expect(key.locator("[data-connection-label]")).to_have_value("Research")
    shot("key")
