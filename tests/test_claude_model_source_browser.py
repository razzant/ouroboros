"""Claude Code as a Main model source: the owner's path in the real frontend, on a synthetic loopback API.

Settings › Accounts and keys › Claude Code (off, a declined question, on and saved), Restart Claudexor with its
preview and the model requests it cuts off, Settings › Models › Main (source, account, catalogue and a typed model,
window, what Claude Code spends and its conditions, save, reload), the chat's model sheet, then off again. A second
test covers what the page says when it did not read: a failed sources read, an engine Ouroboros does not manage,
unreadable settings and a choice seeded by the launch environment. A third follows one Restart whose engine recovers
longer than the server waits, on the Claude Code page and beside the Main model.

The engine is simulated: what it was started with decides what its sources and catalogue answer. Every other answer is
the shared subscription fixture's. Shapes follow the gateway (gateway/models.py, gateway/settings.py,
claudexor_restart.py) and the Claude source the engine pins (Claudexor 2aecfedd, harness-claude model.ts: label
"Claude", no window, no processing tiers).
No engine, provider, key or account is touched.
"""
from __future__ import annotations

import copy
import os

import pytest

from ouroboros.model_slots import MODEL_ROLE_SETTINGS, ROLE_FOLLOWS
from tests._model_choice_browser import _SHEET, _capsule_ready, _close_sheet, _open_sheet
from tests._subscription_browser_shared import (
    capture,
    recovery_refusal,
    role_ui as role_ui,
    subscription_ui as subscription_ui,
)
from tests.test_onboarding_layout_browser import ABSENT_AGY, OLD_PROGRAM
from tests.settings_browser_helpers import open_entry, open_settings, press_editor_save, settings_page

pytestmark = [pytest.mark.ui_browser]

KEY = "OUROBOROS_CLAUDE_MODEL_SOURCE"
TYPED = "claude-opus-5-6[1m]"
CLAUDE_MAIN = f"claudexor::claude={TYPED}"
SIZES = [(1280, 850), (390, 844)]
TIERS_OVER_STANDARD = {"fast", "economy", "ultrafast"}
TOKEN = "fixture-restart-token"
# Two sign-ins Claudexor holds, one API key and one OAuth token: a model source serves only the first two.
ACCOUNTS = (("claude-home", "Home", "config_dir_login"), ("claude-work", "Work", "config_dir_login"),
            ("claude-key", "API key", "api_key"), ("claude-token", "CI token", "oauth_token"))
CLAUDE_SOURCE = {"id": "claude", "label": "Claude", "credentialHarness": "claude", "processingPreferences": []}
NAMED = "Claudexor offers Claude Code models now: in Models, set the Main model’s source to “Claude (model)”."
IN_PROGRESS = "Restarting stops active and queued model requests."
UNCOUNTED = "Restarting stops active and queued model requests. The total is unknown."
SWITCH_EFFECT = "applies when Ouroboros next starts Claudexor"
OWED = "The running Claudexor was started without it. Restart Claudexor above to apply it."
OWED_IN_MODELS = ("Claude Code is turned on. The running Claudexor was started without it. "
                  "Restart Claudexor in Settings › Accounts and keys › Claude Code to apply it.")
RECOVERING = "What Claudexor offers is read here once it is ready."
STARTING = "Claudexor is recovering after its start and takes no new work until it is ready. "
RECOVERING_LINE = STARTING + "This page updates by itself."
IMPORTING_LINE = ("Claudexor is moving its saved data to a new format after its start: 3 of 9 parts, 3.0 of 9.0 MiB. "
                  "It takes no new work until it is ready. No need to restart it; this page updates by itself.")
IMPORT_FAILED = ("Claudexor could not move its saved data to a new format and takes no new work. Restart Claudexor, on a "
                 "provider’s page under Subscriptions, tries again. If it fails again, look in "
                 "daemon/claudexord.log in its home folder.")
OWED_IN_RECOVERY = ("The running Claudexor was started without it. Restart Claudexor above to apply this choice; "
                    "that can wait until it has recovered.")
MODELS_WAIT = "Subscription models are read here once Claudexor is ready."
PROGRAMS_WAIT = "Programs to install are read here once Claudexor is ready."
FOREIGN = "ownership marker names a different data plane (/elsewhere/data); this home is not ours to manage"


def claude_models():
    """What `gateway/models.py` lists for the source, one account catalogue per sign-in (no window is reported)."""
    return [{"provider_id": "claudexor", "provider": "Claude", "source": "Claudexor", "id": model, "name": model,
             "label": f"Claudexor · {model}", "source_id": "claude", "value": f"claudexor::claude={model}",
             "credential_profile_id": account, "account_fingerprint": None, "context_window": None,
             "max_context_window": None, "max_output_tokens": None, "is_default": model == "default",
             "supported_options": ["toolChoice", "reasoningEffort", "parallelToolCalls"],
             "reasoning_efforts": ["low", "medium", "high"], "default_reasoning_effort": None,
             "input_modalities": [], "provenance": "claude_cli_initialize"}
            for account, _name, kind in ACCOUNTS if kind == "config_dir_login" for model in ("default", "sonnet")]


def unread_sources(code: str):
    """`gateway/models.py` answers an engine read that failed with 200, no sources and the engine's error."""
    return {"items": [], "model_sources": [], "errors": [
        {"provider_id": "claudexor", "source_id": "", "code": code, "error": "fixture read failure"}]}


class Engine:
    """The fixture's engine: what it was started with decides what it offers."""

    def __init__(self, ui, *, given: bool = False):
        self.ui, self.given = ui, given
        # A start can recover for longer than the server waits (claudexor_daemon.py): it answers, refusing every read.
        self.slow_start = self.recovering = False
        self.runs, self.requests = 1, (0, 0)  # live runs of other programs; model requests (active, queued) or unread
        fixture = ui["fixture"]
        self.status, self.catalog = fixture["status"], fixture["catalog"]
        self.base_sources = copy.deepcopy(self.catalog["model_sources"])
        self.base_items = copy.deepcopy(self.catalog["items"])
        self.status["profiles"]["profiles"] += [{
            "profile": {"profile_id": account, "harness_id": "claude", "credential_kind": kind, "enabled": True},
            "status": {"verification": "passed", "availability": "available"},
            "identity": {"label": name}} for account, name, kind in ACCOUNTS]
        self.publish()

    def publish(self, *, foreign: str = "", lists_claude: bool | None = None):
        lists_claude = self.given if lists_claude is None else lists_claude
        facets = ("catalog", "accounts", "quota")
        self.status["reads"] = dict.fromkeys(facets, "failed" if self.recovering else "ok")
        self.status["facets"] = {facet: {"error": "daemon_recovery_only"} for facet in facets if self.recovering}
        self.status["daemon"] = {
            "state": "running", "servingMode": "recovery_only" if self.recovering else "normal",
            "engine_version": "fixture", "engine_build_sha": "b" * 40,
            "self_started": not foreign, "claude_model_source": None if foreign else {"given": self.given},
            "ownership_problem": foreign or None, "admission": None if self.requests is None else {
                key: {"model": count, "non_model": 0} for key, count in zip(("active", "queued"), self.requests)}}
        self.catalog["model_sources"] = self.base_sources + ([CLAUDE_SOURCE] if lists_claude else [])
        self.catalog["items"] = self.base_items + (claude_models() if lists_claude else [])


def arrange(ui, *, saved: bool = False, given: bool = False):
    """Served settings with the switch, the simulated engine and the routes this flow adds."""
    settings, meta = ui["settings"], ui["settings"]["_meta"]
    settings[KEY] = saved
    meta["tokens"][KEY] = f"fixture-{KEY.lower()}"
    # Settings reads give route tokens for every role that a Main change can rebind, even when its value is blank.
    for role in ROLE_FOLLOWS:
        key = MODEL_ROLE_SETTINGS[role]
        settings.setdefault(key, "")
        meta["tokens"].setdefault(key, f"fixture-{key.lower()}")
    meta["effects"] = {KEY: "next_task_engine"}
    meta["from_environment"] = []
    engine = Engine(ui, given=given)
    page = ui["page"]

    def switch_save(route):
        payload = route.request.post_data_json if route.request.method == "POST" else {}
        if KEY not in (payload or {}):
            route.fallback()
            return
        ui["posts"].append(("/api/settings", payload))
        old, settings[KEY] = settings[KEY], payload[KEY]
        meta["tokens"][KEY] += "-next"
        route.fulfill(json={"status": "saved", "restart_state": {"restart_required": False, "restart_keys": []},
                            "changes": {KEY: {"old": old, "new": payload[KEY], "token": meta["tokens"][KEY]}}})

    def restart(route):
        if route.request.method == "GET":
            pin = {"version": "fixture", "build_sha": "b" * 40}
            active, queued = engine.requests or (None, None)
            run = {"run_id": "run-fixture", "state": "running", "owner": "other", "task_id": "", "kind": "",
                   "harness": "claude", "project": "example-project", "started_at": "2026-12-22T09:00:00Z"}
            route.fulfill(json={
                "engine": {"state": "serving", "serving": pin, "pin": pin, "direction": "unchanged"},
                "runs": {"status": "known", "total": engine.runs, "ouroboros": 0, "other": engine.runs, "error": None,
                         "items_omitted": 0, "items": [run] * engine.runs},
                "warnings": [], "token": TOKEN, "model_calls": {
                    "status": "unknown" if engine.requests is None else "known", "active": active, "queued": queued}})
            return
        ui["posts"].append(("/api/claudexor/restart", route.request.post_data_json))
        ended, engine.runs, engine.requests = engine.runs, 0, (0, 0)  # the new engine has neither yet
        engine.given, engine.recovering = str(settings[KEY]).lower() == "true", engine.slow_start
        engine.publish()
        route.fulfill(json={"status": engine.status, "restart": {
            "stop": "stopped", "serving": not engine.recovering,
            "error": "daemon_recovery_only: fixture still recovering" if engine.recovering else None,
            "runs": {"status": "known", "total": ended, "ouroboros": 0, "other": ended}}})

    def state(route):
        route.fulfill(json={"sha": "", "supervisor_ready": True, "active_chat_activities": [], "projects": [],
                            "main_route": {"model": settings["OUROBOROS_MODEL"], "use_local": False},
                            "main_chat": {"model_choice": {"kind": "main"}, "processing_choice": ""}})

    def claude_catalog(route):
        # gateway/models.py: a named source the engine does not list answers its whole source list and this error, with
        # the empty account catalogues of an engine that has that view.
        if engine.recovering:
            route.fulfill(json=unread_sources("daemon_recovery_only"))
            return
        listed = any(source["id"] == "claude" for source in engine.catalog["model_sources"])
        if listed or "source_id=claude" not in route.request.url:
            route.fallback()
            return
        route.fulfill(json={"items": [], "account_catalogs": [], "partial": False,
                            "model_sources": engine.catalog["model_sources"],
                            "errors": [{"provider_id": "claudexor", "source_id": "claude",
                                        "code": "model_source_unavailable",
                                        "error": "This engine does not provide the selected model transport."}]})

    def quota_refresh(route):
        # Refresh also re-reads the accounts' quota (claudexor_quota.py: the engine's snapshots and absences).
        ui["posts"].append(("/api/claudexor/quota/refresh", route.request.post_data_json))
        if engine.recovering:
            route.fulfill(status=503, json=recovery_refusal("/api/claudexor/quota/refresh"))
            return
        route.fulfill(json={"snapshots": engine.status.get("quota", []),
                            "absences": engine.status.get("quota_absences", [])})

    page.route("**/api/claudexor/quota/refresh", quota_refresh)
    page.route("**/api/model-catalog*", claude_catalog)
    page.route("**/api/settings", switch_save)
    page.route("**/api/claudexor/restart", restart)
    page.route("**/api/state", state)
    return engine


def shot(page, name: str, width: int, subject=None, *, themes=("light",)):
    """One frame per theme, named by step, window width, engine and theme."""
    if not os.environ.get("OUROBOROS_UI_EVIDENCE_DIR"):
        return
    from playwright.sync_api import expect

    engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    previous = page.evaluate("() => window.ouroTheme.choice")
    try:
        for theme in themes:
            page.evaluate("theme => window.ouroTheme.set(theme)", theme)
            expect(page.locator("html")).to_have_attribute("data-theme", theme)
            if subject is not None:
                subject.scroll_into_view_if_needed()
            capture(page, f"{name}-{width}-{engine}-{theme}")
    finally:
        page.evaluate("theme => window.ouroTheme.set(theme)", previous)


def fits(locator):
    """Nothing is cut off or scrolls sideways inside the element or the window."""
    assert locator.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    assert locator.page.evaluate("() => document.documentElement.scrollWidth <= innerWidth + 1")


def claude_page(ui):
    open_settings(ui["page"], "accounts/claude", KEY)
    card = ui["page"].locator("[data-claude-model-source]")
    row = card.locator(f'[data-setting-row="{KEY}"]')
    return card, row, row.locator("[data-setting-control]").first, card.locator("[data-claude-source-line]")


def flip(switch):
    switch.locator("xpath=..").click()


def restart_claudexor(ui, name: str, width: int, *, says: str, lists: str, outcome: str):
    from playwright.sync_api import expect

    page = ui["page"]
    page.locator("#btn-claudexor-restart").click()
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    expect(dialog).to_contain_text("Restart Claudexor?")
    expect(dialog).to_contain_text(says)
    dialog.locator("details > summary").click()
    expect(dialog).to_contain_text(lists)
    shot(page, name, width)
    before = len(ui["posts"])
    dialog.locator("[data-confirm-ok]").click()
    expect(page.locator("#harness-accounts-error")).to_have_text(outcome)
    assert ui["posts"][before:] == [("/api/claudexor/restart", {"token": TOKEN})]


@pytest.mark.parametrize("width,height", SIZES)
def test_claude_source_on_choose_for_main_and_off_again(role_ui, width, height):
    from playwright.sync_api import expect

    ui = role_ui
    page, settings = ui["page"], ui["settings"]
    page.set_viewport_size({"width": width, "height": height})
    engine = arrange(ui)
    engine.requests = (1, 0)
    engine.publish()
    page.goto(ui["url"] + "/#settings")
    card, row, switch, line = claude_page(ui)

    # Off: the row says its conditions; no line claims anything about an engine that does not offer it.
    expect(switch).not_to_be_checked()
    expect(row).to_contain_text("Claude Code as a Main model source")
    expect(row).to_contain_text("your own use on this computer")
    expect(row).to_contain_text("Anthropic's terms")
    expect(line).to_be_hidden()
    row.locator("details.settings-row-more > summary").click()
    conditions = row.locator("details.settings-row-more")
    expect(conditions).to_contain_text("Usage credits")
    expect(conditions).to_contain_text("charge for use beyond your plan")
    fits(card)
    shot(page, "claude-01-off", width, card)
    row.locator("details.settings-row-more > summary").click()

    # A declined question saves nothing.
    flip(switch)
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    expect(dialog).to_contain_text("Offer Claude Code as a model source?")
    expect(dialog).to_contain_text("Ouroboros has no confirmation that they do")
    expect(dialog).to_contain_text("Usage credits (formerly Extra usage)")
    for words in ("spending limits do not cover", "Settings › Usage", "roles without a model", "Main model"):
        expect(dialog).to_contain_text(words)
    expect(switch).not_to_be_checked()  # asked about: the box still shows the value in force
    shot(page, "claude-02-question", width, themes=("light", "dark"))
    dialog.locator("[data-confirm-cancel]").click()
    expect(dialog).to_have_count(0)
    expect(switch).not_to_be_checked()
    assert not ui["posts"]

    # Accepted: saved, and the engine that is running does not have it yet.
    flip(switch)
    page.locator('[role="dialog"]:not(#place-window):visible').locator("[data-confirm-ok]").click()
    result = row.locator("[data-setting-result]")
    expect(result).to_contain_text(SWITCH_EFFECT)
    expect(switch).to_be_checked()
    expect(line).to_contain_text("started without it")
    expect(line).to_contain_text("Restart Claudexor")
    expect(line).to_contain_text(IN_PROGRESS)
    assert [path for path, _ in ui["posts"]] == ["/api/settings"]
    assert str(ui["posts"][0][1][KEY]).lower() == "true"
    fits(card)
    shot(page, "claude-03-saved", width, card)

    restart_claudexor(ui, "claude-04-restart", width, lists="example-project",
                      says="Restarting Claudexor ends 1 run: 0 of Ouroboros, 1 of other programs. " + IN_PROGRESS,
                      outcome="Claudexor restarted. 1 run ended.")
    # The new start took the choice: the wait goes, the saved result and its Undo stay.
    expect(result).to_contain_text("Saved")
    expect(result).not_to_contain_text(SWITCH_EFFECT)
    expect(result.locator("[data-setting-undo]")).to_be_visible()
    expect(line).to_contain_text(NAMED)
    fits(card)
    shot(page, "claude-05-offered", width, card, themes=("light", "dark"))

    # Models › Main: the new source, only Claudexor sign-ins, its catalogue and a typed model.
    card.locator("[data-claude-source-models]").click()
    settings_page(page, "models").locator('[data-entry-id="main"]').wait_for(state="visible")
    editor = open_entry(page, "main")
    role = editor.locator('[data-model-role="main"]')
    source, account = role.locator("[data-model-role-source]"), role.locator("[data-model-role-account]")
    field = role.locator("[data-model-role-model]")
    source.select_option("subscription:claude")
    expect(source.locator("option:checked")).to_have_text("Claude (model)")  # the entry the card named
    assert account.evaluate("s => [...s.options].map(o => o.value)") == ["", "claude-home", "claude-work"]
    account.select_option("claude-work")
    field.click()
    field.press("ArrowDown")
    popup = page.locator(f'[id="{field.get_attribute("aria-controls")}"]')
    expect(popup.locator('[role="option"]')).to_have_count(2)
    expect(popup).to_contain_text("sonnet")
    shot(page, "claude-06-catalogue", width, field)
    field.fill(TYPED)
    field.press("Escape")
    role.locator(".model-role-details > summary").click()
    # An ID the engine does not publish: what the editor says about it reads whole inside the window, at 390 too.
    typed = role.locator("[data-model-custom]")
    expect(typed).to_contain_text("enter a model ID")
    unknown = role.locator("[data-model-context-note]")
    expect(unknown).to_contain_text("Context limit not known")
    expect(unknown).to_contain_text("this role sizes its requests")
    for said in (typed, unknown):
        expect(said).to_be_visible()
        box = said.bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= width, box
        assert said.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    shot(page, "claude-06b-unlisted-model", width, unknown)
    # Claude names no tier, and for a subscription an unset tier is not proof of Standard: the field stays, with these two.
    tiers = role.locator("[data-model-role-processing]").evaluate("s => [...s.options].map(o => o.value)")
    assert tiers == ["", "standard"], tiers
    window = role.locator("[data-model-role-context]")
    window.fill("200000")
    expect(role.locator("[data-model-context-note]")).to_contain_text("200k")
    fits(editor)
    shot(page, "claude-07-main-draft", width, field, themes=("light", "dark"))
    # Before Save, Main says whose limits Claude Code spends; its conditions open in place and keep the draft.
    note = role.locator("[data-model-claude-note]")
    visible_note = note.locator("span").first
    expect(visible_note).to_be_visible()
    for words in ("Claude Code", "agents and reviews", "share your plan limits", "can cost extra", "Settings › Usage"):
        expect(visible_note).to_contain_text(words)
    note.locator("summary").click()
    for words in ("Usage credits (formerly Extra usage)", "may charge", "beyond your plan"):
        expect(note).to_contain_text(words)
    expect(field).to_have_value(TYPED)
    expect(window).to_have_value("200000")
    fits(editor)
    shot(page, "claude-07b-main-conditions", width, note, themes=("light", "dark"))
    assert "Saved" in press_editor_save(page)
    assert settings["OUROBOROS_MODEL"] == CLAUDE_MAIN
    assert settings["OUROBOROS_MODEL_ACCOUNTS"]["main"] == "claude-work"
    assert int(settings["OUROBOROS_MODEL_CONTEXT_WINDOWS"]["main"]) == 200000
    assert not settings.get("OUROBOROS_MODEL_PROCESSING_PREFERENCES", {}).get("main")
    saved_posts = [(path, body) for path, body in ui["posts"] if path != "/api/claudexor/restart"]
    (main_save,) = [body for _, body in saved_posts if body.get("settings", {}).get("OUROBOROS_MODEL") == CLAUDE_MAIN]
    assert {key: main_save["if_unchanged"].get(key) for key in map(MODEL_ROLE_SETTINGS.__getitem__, ROLE_FOLLOWS)} == {
        key: settings["_meta"]["tokens"][key] for key in map(MODEL_ROLE_SETTINGS.__getitem__, ROLE_FOLLOWS)
    }
    assert not [key for _, body in saved_posts for key in body if "API_KEY" in key]

    # Back on the Claude Code page, without a reload, the line knows where Main now goes.
    card, row, switch, line = claude_page(ui)
    expect(line).to_contain_text("Claudexor offers Claude Code, and the Main model uses it.")
    fits(card)
    shot(page, "claude-08-card-in-use", width, card)

    # A reload reads the same choice back.
    ui["errors"].watch(page)
    page.reload()
    open_settings(page, "models/role/main")
    role = settings_page(page, "models/role/main").locator('[data-model-role="main"]')
    expect(role.locator("[data-model-role-source]")).to_have_value("subscription:claude")
    expect(role.locator("[data-model-role-model]")).to_have_value(TYPED)
    expect(role.locator("[data-model-role-account]")).to_have_value("claude-work")
    role.locator(".model-role-details > summary").click()
    expect(role.locator("[data-model-role-context]")).to_have_value("200000")

    # The chat's model sheet names Main's model and offers no faster or cheaper tier for it.
    ui["errors"].watch(page)
    page.goto(ui["url"] + "/")
    _capsule_ready(page, "#chat-model-mode")
    expect(page.locator("#chat-model-mode")).to_contain_text(TYPED)
    _open_sheet(page, "#chat-model-mode")
    sheet = page.evaluate(_SHEET)
    assert sheet["inside"], sheet
    assert not set(sheet["offered"]) & TIERS_OVER_STANDARD, sheet["offered"]
    rows = [entry for group in sheet["groups"] for entry in group["rows"]]
    assert any(TYPED in f'{entry["id"]} {entry["facts"]}' for entry in rows), rows
    shot(page, "claude-09-chat-sheet", width, themes=("light", "dark"))
    _close_sheet(page)

    # Off: the running engine keeps offering it until it starts again, and Main's saved choice is not replaced. Nothing
    # counts its model requests now, which is not the same as none.
    engine.requests = None
    engine.publish()
    ui["errors"].watch(page)
    page.goto(ui["url"] + "/#settings")
    card, row, switch, line = claude_page(ui)
    expect(switch).to_be_checked()
    flip(switch)
    expect(row.locator("[data-setting-result]")).to_contain_text("Saved")
    expect(page.locator('[role="dialog"]:not(#place-window):visible')).to_have_count(0)
    for words in ("still offers Claude Code", "The Main model", "another source", "Models", "restart Claudexor", UNCOUNTED):
        expect(line).to_contain_text(words)
    fits(card)
    shot(page, "claude-10-off-saved", width, card)
    restart_claudexor(ui, "claude-11-restart-off", width, lists="Engine this Ouroboros starts",
                      says="Claudexor has no runs right now, so restarting it ends none. " + UNCOUNTED,
                      outcome="Claudexor restarted.")
    off = row.locator("[data-setting-result]")
    expect(off).to_contain_text("Saved")
    expect(off).not_to_contain_text(SWITCH_EFFECT)
    expect(off.locator("[data-setting-undo]")).to_be_visible()
    for words in ("Main model still uses Claude Code", "does not offer", "another source", "Models"):
        expect(line).to_contain_text(words)
    fits(card)
    shot(page, "claude-12-card-dropped", width, card, themes=("light", "dark"))
    card.locator("[data-claude-source-models]").click()
    settings_page(page, "models").locator('[data-entry-id="main"]').wait_for(state="visible")
    shot(page, "claude-13-models-kept", width)
    editor = open_entry(page, "main")
    role = editor.locator('[data-model-role="main"]')
    expect(role.locator("[data-model-role-source]")).to_have_value("subscription:claude")
    # The engine no longer describes this source, so its saved entry carries the program's own name.
    expect(role.locator("[data-model-role-source] option:checked")).to_have_text(
        "Claude Code (model) · not offered by this engine")
    expect(role.locator("[data-model-role-model]")).to_have_value(TYPED)
    expect(role.locator("[data-model-role-account]")).to_have_value("claude-work")
    expect(role.locator("[data-model-claude-note]")).to_be_visible()  # refused here, still Claude Code's conditions
    fits(editor)
    shot(page, "claude-14-main-kept", width, role.locator("[data-model-role-model]"))
    assert settings["OUROBOROS_MODEL"] == CLAUDE_MAIN
    writes = [body for path, body in ui["posts"] if path in ("/api/settings", "/api/owner/safety-model")]
    assert [str(body[KEY]).lower() for body in writes if KEY in body] == ["true", "false"]
    assert len(writes) == 3, writes  # on, Main's one Save, off: nothing else wrote


@pytest.mark.parametrize("width,height", SIZES)
def test_claude_source_claims_nothing_it_did_not_read(role_ui, width, height):
    from playwright.sync_api import expect

    ui = role_ui
    page, settings, meta = ui["page"], ui["settings"], ui["settings"]["_meta"]
    page.set_viewport_size({"width": width, "height": height})
    engine = arrange(ui, saved=True)
    settings.update(OUROBOROS_MODEL=CLAUDE_MAIN, OUROBOROS_MODEL_ACCOUNTS={"main": "claude-work"})

    def unread(route):
        route.fulfill(json=unread_sources("catalog_unavailable"))

    page.route("**/api/model-catalog*", unread)
    page.goto(ui["url"] + "/#settings")
    card, row, switch, line = claude_page(ui)
    expect(switch).to_be_checked()
    # The engine's own start fact tells the owed Restart: a list that cannot be read hides it neither here nor in Models.
    expect(line).to_contain_text(OWED)
    fits(card)
    shot(page, "claude-s1-owed-while-unread", width, card)
    open_settings(page, "models/role/main")
    role = settings_page(page, "models/role/main").locator('[data-model-role="main"]')
    expect(role.locator("[data-model-role-source]")).to_have_value("subscription:claude")
    expect(role.locator("[data-model-role-model]")).to_have_value(TYPED)
    expect(role.locator("[data-model-role-account]")).to_have_value("claude-work")
    expect(role.locator("[data-model-claude-note]")).to_be_visible()  # an unread list keeps the way to its conditions
    expect(role.locator("[data-model-claude-step]")).to_have_text(OWED_IN_MODELS)
    fits(role)
    shot(page, "claude-s2-main-while-unread", width, role.locator("[data-model-role-model]"))

    # Started with it on, the unread list is all there is to say. Refresh reads the sources again although the engine
    # did not change: the page is on screen while the read still fails, so only the button can recover the line.
    card, row, switch, line = claude_page(ui)
    engine.given = True
    engine.publish()
    page.locator("#btn-harness-refresh").click()
    expect(line).to_contain_text("Could not read which model sources Claudexor offers. Refresh to read them again.")
    page.wait_for_timeout(300)  # every read that press started is answered before the failing route goes
    page.unroute("**/api/model-catalog*", unread)
    expect(line).to_contain_text("Could not read which model sources Claudexor offers.")
    page.locator("#btn-harness-refresh").click()
    expect(line).to_contain_text("Claudexor offers Claude Code, and the Main model uses it.")

    # Started with it on and listing none: the engine's version is where to look.
    engine.publish(lists_claude=False)
    page.locator("#btn-harness-refresh").click()
    expect(line).to_contain_text("Claudexor was started with Claude Code on but lists no Claude Code models.")
    shot(page, "claude-s3-none-listed", width, card)

    # An engine Ouroboros does not manage: the switch does not change it, and it cannot be restarted from here.
    engine.publish(foreign=FOREIGN, lists_claude=False)
    page.locator("#btn-harness-refresh").click()
    expect(line).to_contain_text("Ouroboros does not manage this Claudexor, so this switch does not change it.")
    expect(line).to_contain_text("It does not offer Claude Code.")
    expect(page.locator("#btn-claudexor-restart")).to_be_hidden()
    expect(switch).to_be_checked()
    shot(page, "claude-s4-external-engine", width, card)

    # Seeded by the launch environment and nothing saved: said as such, with the variable in the details.
    engine.publish()
    meta["from_environment"] = [KEY]
    ui["errors"].watch(page)
    page.reload()
    card, row, switch, line = claude_page(ui)
    expect(switch).to_be_checked()
    expect(line).to_contain_text("On from the launch environment until saved here.")
    expect(line).to_contain_text("Claudexor offers Claude Code, and the Main model uses it.")  # the saved route stays
    fits(card)
    shot(page, "claude-s5-from-environment", width, card)

    # Unreadable settings: nothing is said about a saved choice, and nothing can be changed.
    meta.update(from_environment=[], unreadable=True)
    ui["errors"].watch(page)
    page.reload()
    open_settings(page, "accounts/claude")
    card = page.locator("[data-claude-model-source]")
    row = card.locator(f'[data-setting-row="{KEY}"]')
    expect(row).to_contain_text("Could not be read")
    expect(row.locator("[data-setting-control]").first).to_be_disabled()
    expect(card.locator("[data-claude-source-line]")).to_be_hidden()
    shot(page, "claude-s6-settings-unread", width, card)
    # Refresh also asks for the accounts' quota again (a read by POST); nothing is saved.
    assert {path for path, _ in ui["posts"]} <= {"/api/claudexor/quota/refresh"}, ui["posts"]
    assert settings["OUROBOROS_MODEL"] == CLAUDE_MAIN and settings[KEY] is True


@pytest.mark.parametrize("width,height", SIZES)
def test_a_start_that_recovers_past_the_wait_is_followed_until_it_serves(role_ui, width, height):
    """One Restart, no second press: both pages say what the engine is doing until a status read says it serves."""
    from playwright.sync_api import expect

    ui = role_ui
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": height})
    engine = arrange(ui, saved=True)
    ui["settings"]["OUROBOROS_MODEL"] = "claudexor::codex=gpt-test"
    page.goto(ui["url"] + "/#settings")

    def main_role():
        open_settings(page, "models/role/main")
        role = settings_page(page, "models/role/main").locator('[data-model-role="main"]')
        return role, role.locator("[data-model-claude-step]"), role.locator(
            '[data-model-role-source] option[value="subscription:claude"]')

    # On is saved and the running engine does not have it: Main's list has no such source yet, and its page says why.
    role, step, listed = main_role()
    expect(step).to_have_text(OWED_IN_MODELS, timeout=20_000)
    expect(listed).to_have_count(0)
    fits(role)
    shot(page, "claude-r1-main-owed", width, step, themes=("light", "dark"))

    # Restart answers while the new engine still recovers: that is no failed start.
    card, _row, _switch, line = claude_page(ui)
    expect(line).to_contain_text(OWED)
    engine.slow_start = True
    restart_claudexor(ui, "claude-r2-restart", width, lists="example-project",
                      says="Restarting Claudexor ends 1 run: 0 of Ouroboros, 1 of other programs.",
                      outcome="Claudexor restarted. 1 run ended.")
    note = page.locator("#harness-accounts-error")
    expect(note).to_have_attribute("data-tone", "muted")
    expect(line).to_have_text(RECOVERING)
    header = page.locator("#agents-service-banner")
    expect(header).to_have_text(RECOVERING_LINE)
    expect(header).to_have_attribute("data-tone", "muted")
    fits(card)
    shot(page, "claude-r3-recovering", width, card, themes=("light", "dark"))

    # The open page's own status poll sees the recovery end. Nothing is pressed, and no API provider is asked.
    before = len(ui["reads"])
    engine.recovering = False
    engine.publish()
    expect(line).to_contain_text(NAMED, timeout=20_000)
    expect(note).to_have_text("Claudexor restarted. 1 run ended.")
    expect(note).to_have_attribute("data-tone", "ok")
    asked = [url.partition("?")[2] for url in ui["reads"][before:] if "/api/model-catalog" in url]
    assert asked and all(query.startswith(("view=sources", "source_id=")) for query in asked), asked
    shot(page, "claude-r4-ready", width, card, themes=("light", "dark"))

    # Main's page follows a start the same way, and the source joins its list.
    engine.recovering = True
    engine.publish()
    role, step, listed = main_role()
    expect(role.locator("[data-model-role-status]")).to_have_text(MODELS_WAIT, timeout=20_000)
    # What this engine refuses is read again by itself: opened afresh, the page calls it no failure and offers no press.
    ui["errors"].watch(page)
    page.reload()
    role, step, listed = main_role()
    expect(role.locator("[data-model-role-status]")).to_have_text(MODELS_WAIT, timeout=20_000)
    expect(step).to_be_hidden()  # one sentence says the wait
    expect(role.get_by_role("button", name="Read again")).to_be_hidden()
    expect(role).not_to_contain_text("could not be read")
    expect(role).not_to_contain_text("press Read again")
    fits(role)
    shot(page, "claude-r5-main-recovering", width, role.locator("[data-model-role-status]"), themes=("light", "dark"))
    engine.recovering = False
    engine.publish()
    expect(listed).to_have_count(1, timeout=20_000)
    expect(step).to_be_hidden()
    assert [path for path, _ in ui["posts"]].count("/api/claudexor/restart") == 1


@pytest.mark.parametrize("width,height", SIZES)
def test_a_recovery_is_said_once_and_a_real_fault_keeps_its_own_words(role_ui, width, height):
    """The engine refuses its program list and the account refresh while it recovers. Neither page shows that as a
    fault, a press of Refresh included; a failed store and a lost connection stay what they are. The header asks
    not to restart only while an import runs and nothing else is wrong, and names the restart only for a failed one."""
    from playwright.sync_api import expect

    ui = role_ui
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": height})
    engine = arrange(ui, saved=True, given=True)
    ui["backend"]["programs"] = [{**OLD_PROGRAM, "harness": "claude"}, ABSENT_AGY]
    engine.recovering = True
    engine.publish()
    asked = lambda: [url for url in ui["reads"] if "/maintenance/harnesses" in url]  # noqa: E731
    page.goto(ui["url"] + "/#settings")
    card, _row, _switch, line = claude_page(ui)
    header, note = page.locator("#agents-service-banner"), page.locator("#harness-accounts-error")
    groups = page.locator("#harness-accounts-groups")
    expect(header).to_have_text(RECOVERING_LINE)
    before = len(ui["reads"])
    refresh = page.locator("#btn-harness-refresh")
    refresh.click()
    expect(refresh).to_be_enabled()
    page.wait_for_timeout(300)  # an answer that would paint a failure has arrived by now
    expect(header).to_have_text(RECOVERING_LINE)
    expect(header).to_have_attribute("data-tone", "muted")
    expect(note).to_be_hidden()
    expect(line).to_have_text(RECOVERING)
    expect(groups).not_to_contain_text("Program inspection unavailable")
    assert [url for url in ui["reads"][before:] if "/api/claudexor/status" in url]
    assert not ui["posts"], ui["posts"]
    shot(page, "recovery-1-refreshed", width, header, themes=("light", "dark"))

    # The list of providers waits for its programs with one sentence, and reads them when the engine serves.
    open_settings(page, "accounts")
    programs, engine_line = page.locator("[data-programs-unknown]"), page.locator("[data-accounts-engine]")
    expect(programs).to_have_text(PROGRAMS_WAIT)
    expect(engine_line).to_have_text(RECOVERING_LINE)
    shot(page, "recovery-2-list", width, programs, themes=("light", "dark"))
    early = len(asked())
    engine.recovering = False
    engine.publish()
    expect(programs).to_be_hidden(timeout=20_000)
    expect(engine_line).to_have_text("Claudexor ready")
    providers = page.locator("[data-provider-rows]")
    expect(providers.locator('[data-entry-id="claude"]')).to_contain_text("program update: 0.60.0 available")
    expect(providers.locator('[data-entry-id="agy"] [data-program-install]')).to_have_text("Install & connect")
    assert ["fresh=true" in url for url in asked()[early:]] == [True]
    shot(page, "recovery-3-list-ready", width, engine_line, themes=("light", "dark"))

    # The program's own row, read once the engine serves.
    card, _row, _switch, line = claude_page(ui)
    expect(groups).to_contain_text("0.60.0 available")
    shot(page, "recovery-4-program-ready", width, groups.locator(".harness-maintenance-row").first, themes=("light", "dark"))

    # What the engine says of its store decides what the header says of a restart; the card agrees each time.
    engine.recovering = True
    parts = {"completedPartitions": 3, "totalPartitions": 9, "processedBytes": 3 * 2**20, "totalBytes": 9 * 2**20,
             "currentPartition": None}
    sound = {"integrity": "ok", "flusher": {"state": "up"}}
    moving = {"migration": {"phase": "importing", **parts}}
    for name, store, tone, words in (
            ("importing", {**sound, **moving}, "muted", IMPORTING_LINE),
            ("import-failed", {**sound, "migration": {"phase": "failed", **parts}}, "warn", IMPORT_FAILED),
            ("import-and-fault", {**sound, **moving, "flusher": {"state": "down"}}, "warn", "Store flusher down"),
            ("store-failed", {**sound, "integrity": "failed"}, "warn", "Store integrity failed")):
        engine.publish()
        engine.status["daemon"]["store"] = store
        refresh.click()
        expect(header).to_contain_text(words)
        expect(header).to_have_attribute("data-tone", tone)
        if tone == "warn":
            expect(header).not_to_contain_text("No need to restart")
        if name == "import-failed":
            expect(header).not_to_contain_text("until it is ready")
            expect(header).not_to_contain_text("updates by itself")
        expect(line).to_have_text(RECOVERING)
        fits(card)
        shot(page, f"recovery-5-{name}", width, header, themes=("light", "dark"))
    # A choice still owed names the restart without hurrying it.
    engine.given = False
    engine.publish()
    refresh.click()
    expect(header).to_have_text(RECOVERING_LINE)
    expect(line).to_contain_text(OWED_IN_RECOVERY)
    shot(page, "recovery-6-choice-owed", width, header, themes=("light", "dark"))
    page.route("**/api/claudexor/status*", lambda route: route.fulfill(status=503, json={"error": "Fixture engine unavailable"}))
    refresh.click()
    expect(header).to_contain_text("Could not read your agents, accounts and limits (Fixture engine unavailable)")
    expect(header).to_have_attribute("data-tone", "error")
    expect(header).not_to_contain_text("is recovering")
    shot(page, "recovery-7-lost", width, header, themes=("light", "dark"))


@pytest.mark.parametrize("width,height", SIZES)
def test_the_first_run_step_waits_for_a_recovering_engine(subscription_ui, width, height):
    """Setup opened during a recovery says so once, keeps the draft, and reads the accounts by itself afterwards."""
    from playwright.sync_api import expect

    ui = subscription_ui
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": height})
    engine = Engine(ui)
    profiles, ui["fixture"]["status"]["profiles"]["profiles"] = ui["fixture"]["status"]["profiles"]["profiles"], []
    engine.recovering = True
    engine.publish()
    page.goto(ui["url"] + "/onboarding")
    note, outcome = page.locator("#agents-status-note"), page.locator("#agents-outcome")
    expect(note).to_contain_text("Claudexor is recovering after its start")
    expect(note).to_have_attribute("data-tone", "muted")
    expect(outcome).to_have_text("Your draft is kept.")
    # Continue stays blocked until an access is confirmed, and says so in the words and the tone of the wait above it.
    reason, onward = page.locator(".wizard-error"), page.locator("#next-btn")
    expect(reason).to_have_text("Wait until Claudexor is ready, enter an API key, or choose a local model before continuing.")
    assert reason.evaluate("(el, other) => getComputedStyle(el).color === getComputedStyle(other).color", outcome.element_handle())
    expect(onward).to_be_disabled()
    expect(page.locator("#agents-accounts")).not_to_contain_text("could not be")
    expect(page.locator("#agents-family-list")).not_to_contain_text("once Claudexor is ready")  # said by the note
    shot(page, "first-run-recovering", width, note, themes=("light", "dark"))
    shot(page, "first-run-recovering-draft", width, outcome, themes=("light", "dark"))
    engine.recovering = False
    engine.status["profiles"]["profiles"] = profiles
    engine.publish()
    expect(outcome).to_contain_text("Signed in to", timeout=20_000)
    expect(note).not_to_contain_text("is recovering")
    expect(reason).to_have_text("")
    expect(onward).to_be_enabled()
    shot(page, "first-run-ready", width, outcome, themes=("light", "dark"))


def test_saved_off_is_not_a_report_from_the_running_engine(role_ui):
    """A client other than Main may still be using Claude Code while the status is lost."""
    from playwright.sync_api import expect

    ui, width = role_ui, 390
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": 844})
    arrange(ui, saved=True, given=True)
    ui["settings"]["OUROBOROS_MODEL"] = "claudexor::codex=gpt-test"
    page.goto(ui["url"] + "/#settings")
    card, row, switch, line = claude_page(ui)
    expect(line).to_contain_text(NAMED)
    flip(switch)
    expect(line).to_contain_text("still offers Claude Code")
    status = "**/api/claudexor/status*"

    def unavailable(route):
        route.fulfill(status=503, json={"error": "Fixture engine unavailable"})

    page.route(status, unavailable)
    page.locator("#btn-harness-refresh").click()
    expect(line).to_contain_text("Claude Code availability is unknown.")
    expect(line).not_to_contain_text("still offers Claude Code")
    expect(switch).not_to_be_checked()
    undo = row.locator("[data-setting-undo]")
    expect(undo).to_be_visible()
    fits(card)
    shot(page, "claude-off-unverified", width, card, themes=("light", "dark"))
    page.unroute(status, unavailable)
    page.locator("#btn-harness-refresh").click()
    expect(line).to_contain_text("still offers Claude Code")
    undo.click()
    expect(switch).to_be_checked()
    expect(line).to_contain_text(NAMED)
    assert ui["settings"][KEY] is True
    assert not any(path == "/api/claudexor/restart" for path, _ in ui["posts"])
