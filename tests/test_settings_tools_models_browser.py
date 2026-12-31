"""MCP servers and Models, two pages of Settings, in a browser (docs/DESIGN.md "Settings"; web/modules/mcp_settings.js,
settings_models.js, model_roles.js, settings_local_model.js).

Both lists and their editors are opened by path at the owner's window (1087 x 740) and at a phone's (320 x 640), dark
and light: nothing scrolls sideways. Then the pages are reached the way the owner reaches them (a home row, search)
and used: a server's switch writes its one entry, a stale list is refused and shown again, a server's own Save and
Remove, a role's Save through the checker's transaction or the generic save, the fallbacks' order, the Context door.

The settings server is this file's own fake, shaped like the server's answer: it keeps a document, checks
`if_unchanged` against the token of each key, answers a write with its receipt (`changes`) and a read with
`_meta.effects` and `_meta.tokens`."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from urllib.parse import urlparse, urlsplit

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import (
    HOME, HOLD_ROLE_SAVE, LANGUAGES, commit_row, go_back, install_language, open_entry, open_settings, press_editor_save,
    search_settings, setting_row, settings_page, top_path, wait_language)
from tests.settings_section_helpers import extensions_door, header_back, lead_name, show_card, show_page

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

SIZES = [(1087, 740), (320, 640)]
ROLE_MAPS = {"OUROBOROS_MODEL_ACCOUNTS", "OUROBOROS_MODEL_CONTEXT_WINDOWS", "OUROBOROS_MODEL_PROCESSING_PREFERENCES"}
CHECKER_KEYS = {*ROLE_MAPS, "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL", "USE_LOCAL_LIGHT",
                "USE_LOCAL_MAIN", "OUROBOROS_SUBAGENTS"}
SERVERS = [
    {"id": "journalbox", "name": "Journalbox", "enabled": True, "transport": "streamable_http", "url": "https://mcp.example.com/journalbox"},
    {"id": "github", "name": "GitHub", "enabled": True, "transport": "streamable_http", "url": "https://mcp.example.com/github",
     "headers": {"X-API-Key": "***set***"}},
    {"id": "browser", "name": "Browser (Playwright)", "enabled": False, "transport": "stdio", "command": "npx",
     "args": ["@playwright/mcp@latest", "--headless"], "task_session": True},
]


def _effect(key):
    if key.startswith("LOCAL_MODEL_"):
        return "local_model"
    if key.startswith("MCP_") or key in ("OUROBOROS_TOOL_TIMEOUT_SEC", "OUROBOROS_MODEL_MAX_CONCURRENCY"):
        return "now"
    if key == "OUROBOROS_MODEL_CONTEXT_WINDOWS":
        return "next_task"
    return "next_call" if ("MODEL" in key or "USE_LOCAL" in key or "WEBSEARCH" in key or "PROCESSING" in key) else "next_task"


class FakeSettings:
    """The settings document behind the pages: reads, both write endpoints with their receipt, the tool status."""

    def __init__(self, ui, *, fast_meta=None, **values):
        self.fast_meta = fast_meta or {}
        self.posts = []          # (path, settings, if_unchanged)
        self.stale_next = False  # the next write finds the list changed by another device
        self.versions = {}
        self.values = {
            **{key: value for key, value in ui["settings"].items() if key != "_meta"},
            "MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 60, "OUROBOROS_TOOL_TIMEOUT_SEC": 600, "MCP_SERVERS": json.loads(json.dumps(SERVERS)),
            "OUROBOROS_MODEL": "claudexor::codex=gpt-test", "OUROBOROS_MODEL_LIGHT": "openai::gpt-light", "OUROBOROS_MODEL_SAFETY": "",
            "OUROBOROS_MODEL_VISION": "", "OUROBOROS_MODEL_CONSCIOUSNESS": "",
            "OUROBOROS_MODEL_FALLBACKS": "anthropic::claude-opus-test, moonshotai/kimi-k3-pro, openai::gpt-sol",
            "USE_LOCAL_MAIN": False, "USE_LOCAL_LIGHT": False, "USE_LOCAL_CONSCIOUSNESS": False, "USE_LOCAL_FALLBACK": False,
            "OUROBOROS_MODEL_ACCOUNTS": {}, "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"fallback": [0, 128000, 0]},
            "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {}, "OUROBOROS_PROCESSING_PREFERENCE": "",
            "OUROBOROS_WEBSEARCH_BACKEND": "auto", "OUROBOROS_WEBSEARCH_MODEL": "", "OUROBOROS_CONTEXT_MODE": "max",
            "OUROBOROS_IMAGE_INPUT_MODE": "auto", "OUROBOROS_PROMPT_CACHE_TTL": "1h", "OUROBOROS_MODEL_MAX_CONCURRENCY": 3,
            "OPENAI_API_KEY": "***set***", "ANTHROPIC_API_KEY": "***set***", "OPENROUTER_API_KEY": "***set***",
            "LOCAL_MODEL_SOURCE": "bartowski/Llama-3.3-70B-Instruct-GGUF", "LOCAL_MODEL_FILENAME": "Llama-3.3-70B-Instruct-Q4_K_M.gguf",
            "LOCAL_MODEL_PORT": 8766, "LOCAL_MODEL_N_GPU_LAYERS": -1, "LOCAL_MODEL_CONTEXT_LENGTH": 16384, "LOCAL_MODEL_CHAT_FORMAT": "",
            **values,
        }
        self.setup_contract = ui["settings"]["_meta"]["setup_contract"]

    def _token(self, key):
        return f"{key}#{self.versions.get(key, 0)}"

    def document(self):
        return {**json.loads(json.dumps(self.values)), "_meta": {
            **self.fast_meta, "setup_contract": self.setup_contract, "effects": {key: _effect(key) for key in self.values},
            "role_options_saved": {key: list(value) for key, value in self.values.items() if key in ROLE_MAPS},
            "tokens": {key: self._token(key) for key in self.values if not key.endswith("_API_KEY")}}}

    def status(self):
        now = datetime.now(timezone.utc).isoformat()
        saved = {entry["id"]: entry for entry in self.values["MCP_SERVERS"]}
        # Journalbox signs in here (a remote server with no saved credential) and its sign-in expired: the row
        # ouroboros/mcp_catalog.py:status_row writes for it, its switch following the saved list.
        rows = {"journalbox": {"enabled": saved.get("journalbox", {}).get("enabled") is True, "transport": "streamable_http",
                          "auth_configured": False, "header_names": [], "sign_in_supported": True,
                          "tool_count": 38, "listed_at": now, "schema_tokens": 9200, "map_tokens": 310,
                          "sign_in": {"state": "sign_in_required", "reason": "expired", "since": now, "issuer": "https://auth.example.com"},
                          "tools": [{"name": "search_messages", "description": "Search messages in channels."},
                                    {"name": "post_message", "description": "Post a message."}]},
                "github": {"tool_count": 51, "listed_at": now, "schema_tokens": 14800, "map_tokens": 420, "tools": []},
                "browser": {"tool_count": 0, "listed_at": "", "schema_tokens": None,
                            "latest_attempt": {"ok": False, "at": now, "error": "npx: command not found"}, "last_error": "npx: command not found", "tools": []}}
        servers = [{"id": entry["id"], **rows.get(entry["id"], {"tool_count": 0, "listed_at": "", "tools": []})} for entry in self.values["MCP_SERVERS"]]
        return {"sdk_available": True, "enabled": bool(self.values["MCP_ENABLED"]), "servers": servers,
                "weights": {"map_tokens": 730, "schema_tokens_from_task_start": 0}}

    def answer(self, route):
        request = route.request
        path = urlparse(request.url).path
        if path == "/api/mcp/status":
            route.fulfill(content_type="application/json", body=json.dumps(self.status()))
            return
        if request.method != "POST":
            route.fulfill(content_type="application/json", body=json.dumps(self.document()))
            return
        body = request.post_data_json or {}
        role = body.pop("role_options", None)
        fast = body.pop("role_fast", None)
        settings = body.get("settings") if path == "/api/owner/safety-model" else {key: value for key, value in body.items() if key != "if_unchanged"}
        held = body.get("if_unchanged") or {}
        self.posts.append((path, settings, held))
        if self.stale_next:  # another device wrote the first server off between this page's read and its write
            self.stale_next = False
            self.values["MCP_SERVERS"][0]["enabled"] = not self.values["MCP_SERVERS"][0]["enabled"]
            self.versions["MCP_SERVERS"] = self.versions.get("MCP_SERVERS", 0) + 1
        revisions = {row["revision"] for row in self.fast_meta.get("connections", [])}
        stale = [key for key, token in held.items() if (token not in revisions if key == "connection" else token != self._token(key))]
        if stale:
            route.fulfill(status=409, content_type="application/json", body=json.dumps(
                {"saved": False, "code": "settings_changed_elsewhere", "error": f"{stale[0]} changed on another device."}))
            return
        if fast:
            assert role == fast and settings["OUROBOROS_MODEL_PROCESSING_PREFERENCES"][role] == "fast"
            assert held["connection"] in revisions
            self.fast_meta["role_fast_withheld"].remove(role)
        changes = {}
        for key, value in settings.items():
            old = self.values.get(key)
            self.values[key] = {**(old or {}), **value} if role and key in ROLE_MAPS else value
            self.versions[key] = self.versions.get(key, 0) + 1
            changes[key] = ({"withheld": "structure", "token": self._token(key)} if isinstance(value, (dict, list))
                            else {"old": old, "new": value, "token": self._token(key)})
        route.fulfill(content_type="application/json", body=json.dumps({"ok": True, "status": "saved", "changes": changes}))

    def writes(self, path="/api/settings"):
        return [settings for posted, settings, _held in self.posts if posted == path]


def _page(ui, width=1087, height=740, theme="dark", language=None, **values):
    """A Settings page over this file's fake. With `language` (an answer of GET /api/ui/i18n) the install is in that
    language throughout (settings_browser_helpers.install_language)."""
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 720)
    server = FakeSettings(ui, **values)
    # The page's own routes answer before the fixture's catch-all.
    if language:
        install_language(page, language)
    page.route(lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query, server.answer)
    page.route("**/api/owner/safety-model", server.answer)
    page.route("**/api/mcp/status", server.answer)
    page.route("**/api/local-model/status", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        {"status": "ready", "context_length": 16384, "runtime_status": "ok",
         "settings_application": {"status": "ready", "pending_keys": [], "unknown_keys": [], "summary": ""}})))
    page.route(lambda url: urlparse(url).path == "/api/settings" and "websearch_preview" in urlparse(url).query,
               lambda route: route.fulfill(content_type="application/json", body=json.dumps(
                   {"legs": [{"source": "openai", "model": "gpt-search", "model_source": "provider_default"}], "unavailable": []})))
    page.goto(ui["url"] + "/#settings")
    page.wait_for_function("() => Boolean(window.__ouroSettings && window.ouroTheme)")
    if language:
        wait_language(page, language)
    page.evaluate("theme => window.ouroTheme.set(theme)", theme)
    return page, server


def _settled(page, path):
    """The page at `path` has drawn its body and holds no write in flight."""
    level = settings_page(page, path)
    level.locator(".settings-page-body > *").first.wait_for(state="visible")
    page.wait_for_function("() => !document.querySelector('.page.active [aria-busy=\"true\"]')")
    return level


FITS = """level => {
    const wide = (el) => el.scrollWidth - el.clientWidth;
    const out = [...level.querySelectorAll('.ui-row-actions, .ui-action-row, .ui-segment-group, .model-role-controls, .mcp-server-form, .ui-control, .btn')]
        .filter((el) => el.getClientRects().length)
        .filter((el) => { const box = el.closest('.settings-card, .settings-page-body'); const a = el.getBoundingClientRect();
            const b = box.getBoundingClientRect(); return a.left < b.left - 0.5 || a.right > b.right + 0.5; })
        .map((el) => el.className || el.tagName);
    return { page: wide(level), doc: wide(document.documentElement), out };
}"""
# Each view with what it must show before it is measured.
VIEWS = [
    ("tools", '[data-entry-id="browser"]'), ("tools/github", "[data-mcp-card] [data-editor-save]"), ("tools/browser", "[data-mcp-card] [data-editor-save]"),
    ("tools/+new", "[data-mcp-card] [data-editor-save]"), ("models", '[data-entry-id="fallback/3"]'), ("models/role/main", "[data-editor-save]"),
    ("models/role/vision", "[data-editor-save]"), ("models/role/fallback/2", "[data-editor-save]"), ("models/role/websearch", "[data-editor-save]"),
    ("models/local", "#btn-local-start"),
]


@pytest.mark.parametrize("width,height", SIZES)
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_both_lists_and_their_editors_fit_the_window_without_sideways_scroll(subscription_ui, width, height, theme):
    page, _server = _page(subscription_ui, width, height, theme)
    for path, ready in VIEWS:
        open_settings(page, path)
        level = _settled(page, path)
        level.locator(ready).first.wait_for(state="visible")
        if path == "tools":
            page.wait_for_function("() => /the sign-in expired/.test(document.querySelector('.page.active [data-entry-id=journalbox]')?.textContent || '')")
        if path == "models":
            page.wait_for_function("() => document.querySelector('#page-settings [data-setting-row=\"models:light\"] [data-row-value]')?.textContent")
        fits = level.evaluate(FITS)
        assert fits == {"page": 0, "doc": 0, "out": []}, f"{path} at {width}x{height} {theme}: {fits}"
        setup_browser.capture(page, f"e2-{path.replace('/', '-')}-{width}x{height}-{theme}")
        fold = level.locator("details[data-settings-fold] > summary, details[data-mcp-more] > summary, details.model-role-details > summary")
        if fold.count():
            fold.first.click()
            level.evaluate("level => { level.scrollTop = level.scrollHeight; }")
            assert level.evaluate(FITS) == {"page": 0, "doc": 0, "out": []}, f"{path} with its fold open at {width}x{height} {theme}"
            setup_browser.capture(page, f"e2-{path.replace('/', '-')}-end-{width}x{height}-{theme}")
    page.close()


@pytest.fixture(params=["chromium", "webkit"])
def both_engines_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return request.getfixturevalue("subscription_ui")


# Where a server's controls stand on a phone: the row, its switch, Sign in (and whether a press at its middle reaches it),
# and the switch of an ordinary server for the column the switches make.
ENDS = """level => {
    const box = (node) => { const r = node.getBoundingClientRect(); return [r.left, r.right, r.top, r.bottom]; };
    const head = (id) => level.querySelector(`[data-entry-id="${id}"]`);
    const asking = head('journalbox'), plain = head('github'), signIn = asking.querySelector('[data-entry-sign-in]');
    const at = box(signIn);
    return {rtl: getComputedStyle(asking).direction === 'rtl', row: box(asking), switch: box(asking.querySelector('.ui-switch')),
        plain: box(plain.querySelector('.ui-switch')), signIn: at, title: box(asking.querySelector('.ui-row-title')),
        reach: signIn.contains(document.elementFromPoint((at[0] + at[1]) / 2, (at[2] + at[3]) / 2))};
}"""


@pytest.mark.parametrize("direction", ["ltr", "rtl"])
def test_on_a_phone_a_servers_switch_after_its_sign_in_ends_the_row(both_engines_ui, direction):
    """On a phone a server that asks to sign in puts Sign in and its switch on a line of their own under its name: the
    switch still ends the row, in the column the other servers' switches make, and Sign in stays within reach at the
    line's start (#4373 item 10: one control at the row's end), in either reading direction, as an install's language
    sets it."""
    page, _server = _page(both_engines_ui, 390, 844, language=LANGUAGES[direction])
    page.locator(f'{HOME} [data-settings-open="extensions"]').click()
    extensions_door(page, "tools").click()
    level = _settled(page, "tools")
    level.locator('[data-entry-id="journalbox"] [data-entry-sign-in]').wait_for(state="visible")
    # Playwright considers a level visible even at opacity zero, before its entrance starts moving it.
    level = page.locator('#page-settings [data-settings-page="tools"]:not([data-settings-arrive])')
    level.wait_for(state="visible")
    ends = level.evaluate(ENDS)
    end, start = (0, 1) if ends["rtl"] else (1, 0)  # a side's x: left is [0], right is [1]
    assert ends["rtl"] == (direction == "rtl") and ends["signIn"][2] >= ends["title"][3] - 1, ends  # its own line, under
    assert abs(ends["switch"][end] - ends["plain"][end]) <= 1, ends  # the switches' column at the row's end
    assert ends["reach"] and abs(ends["signIn"][start] - ends["title"][start]) <= 1, ends  # Sign in where the line starts
    setup_browser.capture(page, f"mcp-sign-in-phone-{direction}")
    page.close()


@pytest.mark.parametrize("width,height", SIZES)
def test_tools_from_the_home_a_switch_writes_one_entry_and_a_stale_list_is_refused(subscription_ui, width, height):
    page, server = _page(subscription_ui, width, height)
    # MCP servers lies over Extensions, a page of Settings: the list's row opens that, and its search finds this.
    page.locator(f'{HOME} [data-settings-open="extensions"]').click()
    extensions_door(page, "tools").click()
    level = _settled(page, "tools")
    journalbox = level.locator('[data-entry-id="journalbox"]')
    journalbox.wait_for(state="visible")
    page.wait_for_function("() => /Stopped · the sign-in expired/.test(document.querySelector('.page.active [data-entry-id=journalbox]')?.textContent || '')")
    # The head: the name, why it stopped, Sign in again because its sign-in ended, the switch. No refresh was started.
    assert "Journalbox" in journalbox.inner_text() and "HTTP" in journalbox.inner_text()
    assert journalbox.locator("[data-entry-sign-in]").inner_text() == "Sign in again"
    assert level.locator('[data-entry-id="github"] [data-entry-sign-in]').count() == 0
    assert "Listing failed" in level.locator('[data-entry-id="browser"]').inner_text()
    assert "Main Low/Max estimate (tokens): map ≈730; schemas ≈0 at start, others on demand." in level.locator("[data-mcp-global]").inner_text()
    assert not [url for url in subscription_ui["reads"] if "/api/mcp/refresh" in url or "/api/mcp/test" in url]

    # The switch of a saved head: one write of the list with one entry changed and the token of its read.
    level.locator('[data-entry-id="browser"] .ui-switch').click()
    page.wait_for_function("() => document.querySelector('.page.active [data-entry-id=browser] [data-entry-switch]')?.checked === true"
                           " && !document.querySelector('.page.active [aria-busy=\"true\"]')")
    [written] = server.writes()
    assert list(written) == ["MCP_SERVERS"]
    assert [(entry["id"], entry["enabled"]) for entry in written["MCP_SERVERS"]] == [("journalbox", True), ("github", True), ("browser", True)]
    assert server.posts[0][2] == {"MCP_SERVERS": "MCP_SERVERS#0"}
    assert level.locator("[data-entry-result]").first.inner_text().strip() == ""

    # Another device changed the list meanwhile: the write is refused, said, and the list shows what the server holds.
    server.stale_next = True
    level.locator('[data-entry-id="github"] .ui-switch').click()
    page.wait_for_function("() => /Changed on another device/.test(document.querySelector('#page-settings [data-entry-result]')?.textContent || '')")
    assert len(server.writes()) == 2, "one attempt, never a silent retry"
    assert level.locator('[data-entry-id="github"] [data-entry-switch]').is_checked(), "its own switch is back at the stored value"
    assert not level.locator('[data-entry-id="journalbox"] [data-entry-switch]').is_checked(), "the other device's change is shown"

    # The client's switch is a plain row that acts at once; the fold holds the two waits.
    assert commit_row_quiet(page, "MCP_ENABLED") == ""
    assert server.writes()[-1] == {"MCP_ENABLED": False}
    page.wait_for_function("() => /All MCP servers are off/.test(document.querySelector('#page-settings [data-mcp-global]')?.textContent || '')")
    level.locator("details[data-settings-fold] > summary").click()
    assert commit_row(page, "MCP_TOOL_TIMEOUT_SEC", 90).startswith("Saved · was 60")
    page.close()


def _type_model(editor, model):
    """Type a model id and leave the field, as the owner does before Save: leaving closes the chooser's list."""
    field = editor.locator("[data-model-role-model]")
    field.fill(model)
    field.evaluate("element => element.blur()")


def commit_row_quiet(page, row_id):
    """Press a switch row that acts now and return its result line once the write settled (nothing, when it landed)."""
    row = setting_row(page, row_id)
    row.locator(".ui-switch").click()
    page.wait_for_function("id => { const row = document.querySelector(`.page.active [data-setting-row=\"${id}\"]`);"
                           " return row && !row.querySelector('[aria-busy=\"true\"]'); }", arg=row_id)
    return row.locator("[data-setting-result]").inner_text().strip()


def _save_held(page, editor, pending):
    """Press the editor's Save and return once the route handler holds that very POST in `pending`, before anything is
    typed: `expect_request` returns on the request's own event, and sync Playwright runs a route handler only inside a
    later call (#4595)."""
    with page.expect_request(lambda req: req.method == "POST" and req.url.endswith("/api/settings")) as saving:
        editor.locator("[data-editor-save]").click()
    return setup_browser.held_route(page, lambda: pending, saving.value)


def _answer_save(pending, saving, answer):
    assert pending == [saving], "only this Save may be held"
    pending.remove(saving)
    answer(saving)


def test_a_tool_servers_page_saves_its_entry_keeps_typed_text_and_remove_asks_first(subscription_ui):
    page, server = _page(subscription_ui)
    open_settings(page, "tools")
    _settled(page, "tools").locator('[data-entry-id="github"]').wait_for(state="visible")
    editor = open_entry(page, "github")
    assert top_path(page) == "tools/github"
    # The header names the server's page, and its Back leads to the list it was opened from.
    assert lead_name(page) == "GitHub"
    back = header_back(page)
    assert back.is_visible() and back.get_attribute("aria-label") == back.get_attribute("title") == "Back to MCP servers"
    back.click()
    settings_page(page, "tools").wait_for(state="visible")
    assert top_path(page) == "tools", "Back opens the list it names"
    editor = open_entry(page, "github")
    name = editor.locator('[data-mcp-field="name"]')
    name.fill("GitHub (work)")
    # A status read lands while the form holds typed text: the text stays, and so does the caret.
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'tools/github' } }))")
    page.wait_for_function("() => document.querySelector('#page-settings [data-mcp-field=name]').value === 'GitHub (work)'")
    assert editor.locator("[data-editor-discard]").is_visible()
    assert press_editor_save(page) == "Saved"
    [written] = server.writes()
    assert [entry["name"] for entry in written["MCP_SERVERS"]] == ["Journalbox", "GitHub (work)", "Browser (Playwright)"]
    assert written["MCP_SERVERS"][1]["headers"] == {"X-API-Key": "***set***"}, "an untouched saved value is kept as its mask"
    assert written["MCP_SERVERS"][0] == SERVERS[0], "the other entries are the fresh read's"
    assert server.posts[0][2] == {"MCP_SERVERS": "MCP_SERVERS#0"}
    # A field its transport does not use is refused beside Save, before anything is sent.
    editor = settings_page(page, "tools/github")
    editor.locator('[data-mcp-field="transport"]').select_option("stdio")
    editor.locator("[data-editor-save]").click()
    page.wait_for_function("() => /not used by Local process/.test(document.querySelector('#page-settings [data-editor-result]')?.textContent || '')")
    assert len(server.writes()) == 1
    editor.locator("[data-editor-discard]").click()
    page.wait_for_function("() => document.querySelector('#page-settings [data-mcp-field=transport]').value === 'streamable_http'")
    # Remove asks first; declining keeps the server, accepting removes it and returns to the list.
    editor.locator("[data-editor-remove]").click()
    dialog = page.locator(".confirm-dialog-backdrop")
    dialog.wait_for(state="visible")
    assert "Remove GitHub (work)?" in dialog.inner_text()
    dialog.get_by_role("button", name="Cancel").click()
    dialog.wait_for(state="detached")
    assert len(server.writes()) == 1
    editor.locator("[data-editor-remove]").click()
    dialog.wait_for(state="visible")
    dialog.get_by_role("button", name="Remove").click()
    page.wait_for_function("() => /Removed GitHub/.test(document.querySelector('#page-settings [data-settings-page=tools] [data-entry-result]')?.textContent || '')")
    assert top_path(page) == "tools"
    assert [entry["id"] for entry in server.writes()[-1]["MCP_SERVERS"]] == ["journalbox", "browser"]
    # Add opens an unsaved server; its Save appends it, off, and the list says so.
    settings_page(page, "tools").locator("[data-tools-add]").click()
    new = settings_page(page, "tools/+new")
    new.locator('[data-mcp-field="name"]').fill("Docs")
    new.locator('[data-mcp-field="url"]').fill("https://docs.example.com/mcp")
    new.locator("[data-editor-save]").click()
    page.wait_for_function("() => /Added Docs/.test(document.querySelector('#page-settings [data-settings-page=tools] [data-entry-result]')?.textContent || '')")
    assert [(entry["id"], entry["enabled"]) for entry in server.writes()[-1]["MCP_SERVERS"]] == [("journalbox", True), ("browser", False), ("docs", False)]
    page.close()


@pytest.mark.parametrize("new", [False, True], ids=["existing", "new"])
@pytest.mark.parametrize("edit_header", [False, True], ids=["address", "header-name"])
def test_mcp_address_typed_after_save_belongs_to_the_next_save(subscription_ui, new, edit_header):
    from playwright.sync_api import expect

    first, second = "https://first.example.test/mcp", "https://second.example.test/mcp"
    existing = {"id": "notes", "name": "Notes", "url": "https://notes.example.test/mcp", "enabled": False}
    page, server = _page(subscription_ui, MCP_SERVERS=[] if new else [existing])
    editor = open_settings(page, "tools/+new" if new else "tools/notes")
    if new:
        editor.locator('[data-mcp-field="name"]').fill("Notes")
    address = '[data-mcp-field="url"]'
    editor.locator(address).fill(first)
    pending = []
    page.route("**/api/settings", lambda route: pending.append(route) if route.request.method == "POST" else route.fallback())
    saving = _save_held(page, editor, pending)
    editor.locator(address).fill(second)
    field, start = address, len("https://")
    if edit_header:
        editor.locator("[data-mcp-more] > summary").click()
        editor.locator("[data-mcp-header-add]").click()
        field, start = '[data-mcp-header-field="name"]', len("X-")
        editor.locator(field).fill("X-second")
    editor.locator(field).evaluate("(el, start) => el.setSelectionRange(start, start + 6, 'backward')", start)
    _answer_save(pending, saving, server.answer)

    saved_page = settings_page(page, "tools/notes")
    expect(saved_page.locator("[data-editor-result]")).to_contain_text("unsaved")
    expect(saved_page.locator(address)).to_have_value(second)
    expect(saved_page.locator("[data-editor-discard]")).to_be_visible()
    assert len(server.writes()) == 1 and server.values["MCP_SERVERS"][0]["url"] == first
    current = saved_page.locator(field)
    expect(current).to_be_focused()
    assert current.evaluate("el => [el.selectionStart, el.selectionEnd, el.selectionDirection]") == [start, start + 6, "backward"]
    page.keyboard.insert_text("final")
    final_url = second if edit_header else second.replace("second", "final")
    expect(current).to_have_value("X-final" if edit_header else final_url)
    assert not pending, "there was no second write before the next Save"
    page.unroute("**/api/settings")
    assert press_editor_save(page) == "Saved"
    assert [(row["id"], row["url"]) for row in server.values["MCP_SERVERS"]] == [("notes", final_url)]
    if edit_header:
        assert server.values["MCP_SERVERS"][0]["headers"] == {"X-final": ""}
    assert [held for _, _, held in server.posts] == [{"MCP_SERVERS": f"MCP_SERVERS#{i}"} for i in (0, 1)]
    page.close()


@pytest.mark.parametrize("external", ["neighbour", "same-entry", "masked-value", "overlapping-header", "removed"])
def test_mcp_draft_after_save_and_another_list_write(subscription_ui, external):
    from playwright.sync_api import expect
    from ouroboros.gateway.secret_rows import mask_mcp_servers, rehydrate_mcp_servers

    rows = [dict(id=key, name=key, url=f"https://{key}.example.test") for key in ("notes", "other")]
    page, server = _page(subscription_ui, MCP_SERVERS=rows)
    pending = []

    def settings(route):
        if route.request.method == "POST":
            if not server.posts:
                pending.append(route)
            else:
                previous = server.values["MCP_SERVERS"]
                server.answer(route)
                server.values["MCP_SERVERS"] = rehydrate_mcp_servers(server.values["MCP_SERVERS"], previous)
            return
        if server.versions.get("MCP_SERVERS") == 1:
            # Another writer commits after our receipt but before the first readback.
            saved = server.values["MCP_SERVERS"] = deepcopy(server.values["MCP_SERVERS"])
            saved[1]["name"] = "Other updated"
            if external == "same-entry":
                saved[0]["name"] = "Notes renamed elsewhere"
            elif external in ("masked-value", "overlapping-header"):
                saved[0]["headers"]["X-Mode"] = "external-fixture"
            elif external == "removed":
                saved.pop(0)
            server.versions["MCP_SERVERS"] = 2
        document = server.document()
        document["MCP_SERVERS"] = mask_mcp_servers(document["MCP_SERVERS"])
        route.fulfill(json=document)

    page.route("**/api/settings", settings)
    editor = open_settings(page, "tools/notes")
    page.wait_for_load_state("networkidle")
    editor.locator("[data-mcp-more] > summary").click()
    editor.locator("[data-mcp-header-add]").click()
    editor.locator('[data-mcp-header-field="name"]').fill("X-Mode")
    editor.locator('[data-mcp-header-field="value"]').fill("submitted-fixture")
    save = editor.locator("[data-editor-save]")
    saving = _save_held(page, editor, pending)
    address = editor.locator('[data-mcp-field="url"]')
    latest = "https://next.example.test"
    address.fill(latest)
    if external == "overlapping-header":
        editor.locator('[data-mcp-header-field="value"]').fill("next-fixture")
    _answer_save(pending, saving, server.answer)
    result = editor.locator("[data-editor-result]")
    expect(result).to_contain_text("latest edits are unsaved")
    expect(address).to_have_value(latest)
    expect(save).to_be_enabled()
    assert len(server.writes()) == 1 and not pending, "one write before the next Save"
    if external in ("same-entry", "overlapping-header", "removed"):
        expect(result).to_contain_text("could not be confirmed")
        if external == "overlapping-header":
            field = editor.locator('[data-mcp-header-field="value"]')
            show = editor.locator('[data-mcp-header-toggle]')
            expect(field).to_have_value("next-fixture")
            expect(field).to_have_attribute("type", "password")
            expect(show).to_be_disabled()
            expect(show).to_have_attribute("aria-expanded", "false")
        save.click()
        expect(result).to_contain_text("Discard changes")
        editor.locator("[data-editor-discard]").click()
        if external == "removed":
            expect(editor).to_contain_text("no longer on the list")
        elif external == "same-entry":
            expect(editor.locator('[data-mcp-field="name"]')).to_have_value("Notes renamed elsewhere")
        else:
            expect(address).to_have_value("https://notes.example.test")
            assert server.values["MCP_SERVERS"][0]["headers"] == {"X-Mode": "external-fixture"}
        assert len(server.writes()) == 1 and not pending
    else:
        expect(editor.locator('[data-mcp-header-field="value"]')).to_have_value("***set***")
        assert press_editor_save(page) == "Saved"
        notes, other = server.values["MCP_SERVERS"]
        assert notes["url"] == latest and other["name"] == "Other updated"
        assert notes["headers"] == {"X-Mode": "external-fixture" if external == "masked-value" else "submitted-fixture"}
        assert len(server.writes()) == 2 and not pending
        assert server.posts[-1][2] == {"MCP_SERVERS": "MCP_SERVERS#2"}
    page.close()


def test_mcp_header_stored_by_one_save_is_kept_by_the_next(subscription_ui):
    """One Save stores X-A while X-B is typed; another window then replaces X-A. The next Save keeps X-A's mask."""
    from playwright.sync_api import expect
    from ouroboros.gateway.secret_rows import mask_mcp_servers, rehydrate_mcp_servers

    notes = {"id": "notes", "name": "Notes", "url": "https://notes.example.test/mcp",
             "headers": {"X-A": "stored-a-fixture", "X-B": "stored-b-fixture"}}
    page, server = _page(subscription_ui, MCP_SERVERS=[notes])
    pending = []

    def commit(route):
        previous = server.values["MCP_SERVERS"]
        server.answer(route)
        server.values["MCP_SERVERS"] = rehydrate_mcp_servers(server.values["MCP_SERVERS"], previous)

    def settings(route):
        if route.request.method == "POST":
            if server.posts or pending:
                commit(route)
            else:
                pending.append(route)  # the first Save waits until the other row is typed
            return
        document = server.document()
        document["MCP_SERVERS"] = mask_mcp_servers(document["MCP_SERVERS"])
        route.fulfill(json=document)

    page.route("**/api/settings", settings)
    editor = open_settings(page, "tools/notes")
    page.wait_for_load_state("networkidle")
    editor.locator("[data-mcp-more] > summary").click()
    values = editor.locator('[data-mcp-header-field="value"]')
    values.nth(0).fill("submitted-a-fixture")
    saving = _save_held(page, editor, pending)
    values.nth(1).fill("next-b-fixture")
    _answer_save(pending, saving, commit)
    expect(editor.locator("[data-editor-result]")).to_contain_text("latest edits are unsaved")
    expect(values.nth(0)).to_have_value("***set***")
    expect(values.nth(1)).to_have_value("next-b-fixture")
    expect(values.nth(1)).to_be_focused()
    assert len(server.writes()) == 1 and not pending
    assert server.values["MCP_SERVERS"][0]["headers"] == {"X-A": "submitted-a-fixture", "X-B": "stored-b-fixture"}

    server.values["MCP_SERVERS"][0]["headers"]["X-A"] = "other-window-fixture"
    server.versions["MCP_SERVERS"] += 1
    save = editor.locator("[data-editor-save]")
    dialog = page.locator(".confirm-dialog-backdrop")
    save.click()
    expect(dialog).to_contain_text("A masked value you edited or removed may have changed elsewhere")
    dialog.get_by_role("button", name="Cancel").click()
    expect(values.nth(1)).to_have_value("next-b-fixture")
    assert len(server.writes()) == 1
    save.click()
    dialog.get_by_role("button", name="Save changes", exact=True).click()
    expect(editor.locator("[data-editor-result]")).to_have_text("Saved")
    assert len(server.writes()) == 2 and server.posts[-1][2] == {"MCP_SERVERS": "MCP_SERVERS#2"}
    assert server.writes()[-1]["MCP_SERVERS"][0]["headers"] == {"X-A": "***set***", "X-B": "next-b-fixture"}
    assert server.values["MCP_SERVERS"][0]["headers"] == {"X-A": "other-window-fixture", "X-B": "next-b-fixture"}
    page.close()


def test_mcp_header_a_save_stored_says_remove_while_its_value_is_typed_again(subscription_ui):
    """A header added and saved while its value is typed again: once read back it is stored, so its button says Remove
    (the next Save deletes it), never Discard row, whose words promise nothing saved is lost; the newer value stays."""
    from playwright.sync_api import expect
    from ouroboros.gateway.secret_rows import mask_mcp_servers

    page, server = _page(subscription_ui, MCP_SERVERS=[{"id": "notes", "name": "Notes", "url": "https://notes.example.test/mcp", "headers": {}}])
    pending = []

    def settings(route):
        if route.request.method == "POST" and not server.posts and not pending:
            pending.append(route)  # the first Save waits until the value is typed again
        elif route.request.method == "POST":
            server.answer(route)
        else:
            document = server.document()
            document["MCP_SERVERS"] = mask_mcp_servers(document["MCP_SERVERS"])
            route.fulfill(json=document)

    page.route("**/api/settings", settings)
    editor = open_settings(page, "tools/notes")
    page.wait_for_load_state("networkidle")
    editor.locator("[data-mcp-more] > summary").click()
    editor.locator("[data-mcp-header-add]").click()
    editor.locator('[data-mcp-header-field="name"]').fill("X-Example")
    value = editor.locator('[data-mcp-header-field="value"]')
    value.fill("first-fixture")
    remove = editor.locator("[data-mcp-header-remove]")
    expect(remove).to_have_text("Discard row")
    saving = _save_held(page, editor, pending)
    value.fill("second-fixture")
    _answer_save(pending, saving, server.answer)
    expect(editor.locator("[data-editor-result]")).to_contain_text("latest edits are unsaved")
    expect(value).to_have_value("second-fixture")
    assert len(server.writes()) == 1 and not pending
    assert server.values["MCP_SERVERS"][0]["headers"] == {"X-Example": "first-fixture"}
    expect(remove).to_have_text("Remove")
    expect(remove).to_have_attribute("aria-label", "Remove header 1")
    # The press does what its words say: the next Save deletes the stored header.
    remove.click()
    editor.locator("[data-editor-save]").click()
    expect(editor.locator("[data-editor-result]")).to_have_text("Saved")
    assert len(server.writes()) == 2 and not pending
    assert "X-Example" not in (server.values["MCP_SERVERS"][0].get("headers") or {})
    page.close()


def test_mcp_header_rows_keep_their_columns_whatever_their_action_says(subscription_ui):
    """A saved header says Remove, a row added below it the wider Discard row: the rows share their columns, so each
    field stands under the same field of the row above, as wide as it."""
    page, _server = _page(subscription_ui, MCP_SERVERS=[{"id": "notes", "name": "Notes", "url": "https://notes.example.test/mcp",
                                                          "headers": {"Authorization": "stored-fixture"}}])
    editor = open_settings(page, "tools/notes")
    editor.locator("[data-mcp-more] > summary").click()
    editor.locator("[data-mcp-header-add]").click()
    rows = editor.locator("[data-mcp-header-row]")
    assert [rows.nth(0).locator("[data-mcp-header-remove]").inner_text(), rows.nth(1).locator("[data-mcp-header-remove]").inner_text()] \
        == ["Remove", "Discard row"]
    fields = rows.evaluate_all("""rows => rows.map((row) => ['name', 'value'].map((field) => {
        const box = row.querySelector(`[data-mcp-header-field="${field}"]`).getBoundingClientRect();
        return [Math.round(box.left), Math.round(box.width)];
    }))""")
    assert fields[0] == fields[1], fields
    # A narrow pane stacks each row's fields inside the card, the shared columns included.
    page.set_viewport_size({"width": 320, "height": 640})
    narrow = rows.evaluate_all("""rows => rows.map((row) => {
        const card = row.closest('.settings-card, .settings-page-body').getBoundingClientRect();
        const [name, value, action] = ['[data-mcp-header-field="name"]', '[data-mcp-header-field="value"]', '[data-mcp-header-remove]']
            .map((selector) => row.querySelector(selector).getBoundingClientRect());
        return { stacked: value.top >= name.bottom && action.top >= value.bottom,
                 inside: [name, value, action].every((box) => box.left >= card.left - 0.5 && box.right <= card.right + 0.5) };
    })""")
    assert narrow == [{"stacked": True, "inside": True}] * 2, narrow
    page.close()


# Who asked for each catalogue read, recorded as it starts: its stack names the module that read (the home's own reads
# start in settings_home.js), since another page may read the catalogue for itself.
_RECORD_CATALOGUE_READERS = """() => {
    const fetch = window.fetch;
    window.__catalogueReaders = [];
    window.fetch = (url, init) => {
        if (String(url).split('?')[0].endsWith('/api/model-catalog')) window.__catalogueReaders.push(String(new Error().stack));
        return fetch(url, init);
    };
}"""


@pytest.mark.parametrize("width,height", SIZES)
def test_models_from_search_a_role_saves_through_its_writer_and_the_context_door_posts_nothing(subscription_ui, width, height):
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, width, height)
    # The list with Ouroboros's card (beside a page, the card is the pane its row opens). The list reads its answers when
    # it comes on screen (settings.js look): Settings shown again after another page reads every one of them, and none
    # of the home's reads is the catalogue.
    show_card(page)
    page.evaluate(_RECORD_CATALOGUE_READERS)
    show_page(page, "widgets")
    subscription_ui["reads"].clear()
    show_page(page, "settings")
    for _ in range(200):  # its storage read, one of the answers it reads each time, has reached the server
        if any(urlparse(url).path == "/api/storage" for url in subscription_ui["reads"]):
            break
        page.wait_for_timeout(50)
    else:
        raise AssertionError(("the home did not read its answers again", subscription_ui["reads"]))
    page.wait_for_function("() => document.querySelector('#page-settings [data-settings-open=rules] [data-settings-answer]')?.textContent")
    readers = page.evaluate("() => window.__catalogueReaders")
    assert not [stack for stack in readers if "settings_home.js" in stack], ("the home reads no catalogue", readers)
    subscription_ui["reads"].clear()  # from here a catalogue read is the one Models makes when it is shown
    assert "OUROBOROS_PROMPT_CACHE_TTL" in search_settings(page, "prompt cache")
    page.locator(f'{HOME} [data-settings-result="OUROBOROS_PROMPT_CACHE_TTL"]').click()
    level = _settled(page, "models")
    page.wait_for_function("() => document.querySelector('#page-settings [data-setting-row=\"OUROBOROS_PROMPT_CACHE_TTL\"]')?.closest('details')?.open")
    assert not [url for url in subscription_ui["reads"] if url.endswith("/api/model-catalog")], "navigating to Models does not read every provider"
    # The roles in the picture's order, each with its route.
    page.wait_for_function("() => document.querySelector('#page-settings [data-setting-row=\"models:light\"] [data-row-value]')?.textContent")
    assert level.locator("[data-entry-id]").evaluate_all("rows => rows.map((row) => row.dataset.entryId)") == [
        "main", "fallback/1", "fallback/2", "fallback/3", "light", "vision", "consciousness", "safety", "websearch"]
    assert "gpt-test" in level.locator('[data-entry-id="main"]').inner_text()
    values = level.locator("[data-row-value]").evaluate_all("spans => spans.map((span) => span.textContent)")
    # An empty Safety Supervisor names the route it checks with now (Light's model) and whose it is.
    assert values[:6] == ["gpt-light", "Main model", "Main model", "gpt-light · as Light", "Auto", "Max"]

    # The Context door shows the install's value, leads to Main and writes nothing.
    level.locator('[data-setting-row="models:context"]').click()
    page.wait_for_function("() => document.querySelector('#page-chat')?.classList.contains('active')")
    assert not server.posts and not [path for path, _body in subscription_ui["posts"] if "context-mode" in path]

    # Vision leaves inherited Main for OpenAI. Only Vision is written, but the source and all of its options
    # must stand together through that write: Main was the old source, and the three maps can carry Vision options.
    open_settings(page, "models/role/vision")
    editor = _settled(page, "models/role/vision")
    editor.locator("[data-editor-save]").wait_for(state="visible")
    source = editor.locator("[data-model-role-source]")
    expect(source).to_have_value("inherit")
    source.select_option("api:openai")
    _type_model(editor, "gpt-vision")
    assert press_editor_save(page).startswith("Saved · applies from the next model call")
    assert server.posts == [("/api/settings", {"OUROBOROS_MODEL_VISION": "openai::gpt-vision"}, {
        "OUROBOROS_MODEL_VISION": "OUROBOROS_MODEL_VISION#0",
        "OUROBOROS_MODEL": "OUROBOROS_MODEL#0",
        "USE_LOCAL_MAIN": "USE_LOCAL_MAIN#0",
        "OUROBOROS_MODEL_ACCOUNTS": "OUROBOROS_MODEL_ACCOUNTS#0",
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": "OUROBOROS_MODEL_CONTEXT_WINDOWS#0",
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": "OUROBOROS_MODEL_PROCESSING_PREFERENCES#0",
    })]
    assert server.values["OUROBOROS_MODEL_VISION"] == "openai::gpt-vision"

    # Light is the checker's: its route goes through the owner's checker transaction, never the generic save.
    open_settings(page, "models/role/light")
    editor = _settled(page, "models/role/light")
    _type_model(editor, "gpt-lighter")
    before = len(server.posts)
    assert press_editor_save(page).startswith("Saved")
    assert server.posts[before:] == [("/api/owner/safety-model", {"OUROBOROS_MODEL_LIGHT": "openai::gpt-lighter"}, {
        "OUROBOROS_MODEL_LIGHT": "OUROBOROS_MODEL_LIGHT#0", "USE_LOCAL_LIGHT": "USE_LOCAL_LIGHT#0",
    })]
    assert server.values["OUROBOROS_MODEL_LIGHT"] == "openai::gpt-lighter"
    assert not [key for path, settings, _held in server.posts if path == "/api/settings" for key in settings if key in CHECKER_KEYS]

    # The fallbacks' order and windows land in one generic save, and nothing lands while Remove asks.
    open_settings(page, "models")
    level = _settled(page, "models")
    before = len(server.posts)
    level.locator('[data-entry-id="fallback/2"] [data-fallback-move="-1"]').click()
    page.wait_for_function("() => /Order saved/.test(document.querySelector('#page-settings [data-settings-page=models] [data-entry-result]')?.textContent || '')")
    [(path, moved, held)] = server.posts[before:]
    assert (path, moved) == ("/api/settings", {
        "OUROBOROS_MODEL_FALLBACKS": "moonshotai/kimi-k3-pro, anthropic::claude-opus-test, openai::gpt-sol",
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"fallback": [128000, 0, 0]},
    })
    assert held == {
        "OUROBOROS_MODEL_FALLBACKS": "OUROBOROS_MODEL_FALLBACKS#0", "USE_LOCAL_FALLBACK": "USE_LOCAL_FALLBACK#0",
        "OUROBOROS_MODEL_ACCOUNTS": "OUROBOROS_MODEL_ACCOUNTS#0", "OUROBOROS_MODEL_CONTEXT_WINDOWS": "OUROBOROS_MODEL_CONTEXT_WINDOWS#0",
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": "OUROBOROS_MODEL_PROCESSING_PREFERENCES#0",
    }
    assert server.values["OUROBOROS_MODEL_FALLBACKS"] == "moonshotai/kimi-k3-pro, anthropic::claude-opus-test, openai::gpt-sol"
    assert server.values["OUROBOROS_MODEL_CONTEXT_WINDOWS"] == {"fallback": [128000, 0, 0]}
    # Remove asks first.
    level.locator('[data-entry-id="fallback/3"] [data-fallback-remove]').click()
    dialog = page.locator(".confirm-dialog-backdrop")
    dialog.wait_for(state="visible")
    assert len(server.posts) == before + 1
    dialog.get_by_role("button", name="Remove").click()
    page.wait_for_function("() => /^Removed/.test(document.querySelector('#page-settings [data-settings-page=models] [data-entry-result]')?.textContent || '')")
    assert len(server.posts) == before + 2 and server.posts[-1][0] == "/api/settings"
    assert server.posts[-1][1] == {"OUROBOROS_MODEL_FALLBACKS": "moonshotai/kimi-k3-pro, anthropic::claude-opus-test"}
    assert server.posts[-1][2] == {**held, "OUROBOROS_MODEL_FALLBACKS": "OUROBOROS_MODEL_FALLBACKS#1",
                                   "OUROBOROS_MODEL_CONTEXT_WINDOWS": "OUROBOROS_MODEL_CONTEXT_WINDOWS#1"}
    assert server.values["OUROBOROS_MODEL_FALLBACKS"] == "moonshotai/kimi-k3-pro, anthropic::claude-opus-test"
    assert server.values["OUROBOROS_MODEL_CONTEXT_WINDOWS"] == {"fallback": [128000, 0, 0]}
    page.close()


def _open_role(page, role):
    """A role's page as the owner opens it: from Models, so it lies over that page and its Back leads there (beside
    the list a first-level page has no Back: the list is its way back, docs/DESIGN.md "Settings")."""
    open_settings(page, "models")
    head = _settled(page, "models").locator(f'[data-entry-id="{role}"]')
    # A fallback head has separate Move and Remove controls beside its door.
    (head.locator("[data-entry-open]") if role.startswith("fallback/") else head).click()
    settings_page(page, f"models/role/{role}").wait_for(state="visible")
    back = header_back(page)
    assert back.is_visible() and back.get_attribute("aria-label") == "Back to Models"
    return _settled(page, f"models/role/{role}")


def test_a_role_left_with_unsaved_words_comes_back_as_it_was_left_and_a_saved_one_is_read_again(subscription_ui):
    """Back from an editor with unsaved words puts its page aside: its path opens it again as it was left (from
    outside Settings too, as a first-level page beside the list), its row in Models does too, and Save then writes
    those words. Around the typed role the page follows the read: a key saved in Accounts meanwhile is offered. With
    nothing unsaved the page is let go and shows what is stored the next time."""
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, 1087, 740, ANTHROPIC_API_KEY="")
    editor = _open_role(page, "vision")
    editor.locator("[data-editor-save]").wait_for(state="visible")
    assert editor.locator('[data-model-role-source] option[value="api:anthropic"]').count() == 0, "no Anthropic key yet"
    editor.locator("[data-model-role-source]").select_option("api:openai")
    _type_model(editor, "gpt-vision")
    go_back(page)
    assert not server.posts, "leaving wrote nothing"
    # Its path, asked from outside Settings (a deep link), brings the page back as it was left; another page opened
    # beside the list puts it aside again.
    open_settings(page, "models/role/vision")
    editor = _settled(page, "models/role/vision")
    assert editor.locator("[data-model-role-source]").input_value() == "api:openai"
    assert editor.locator("[data-model-role-model]").input_value() == "gpt-vision"
    assert editor.locator("[data-editor-discard]").is_visible()
    open_settings(page, "models")
    assert not server.posts, "leaving wrote nothing"
    server.values["ANTHROPIC_API_KEY"] = "***set***"  # saved in Accounts and keys while the role waited aside
    editor = _open_role(page, "vision")
    expect(editor.locator('[data-model-role-source] option[value="api:anthropic"]')).to_have_count(1)
    assert editor.locator("[data-model-role-source]").input_value() == "api:openai"
    assert editor.locator("[data-model-role-model]").input_value() == "gpt-vision"
    assert editor.locator("[data-editor-discard]").is_visible()
    assert press_editor_save(page).startswith("Saved")
    assert server.posts[-1][:2] == ("/api/settings", {"OUROBOROS_MODEL_VISION": "openai::gpt-vision"})
    # Saved, the page holds nothing of its own: left and opened again, it reads what is stored now.
    go_back(page)
    server.values["OUROBOROS_MODEL_VISION"] = "openai::gpt-other"
    editor = _open_role(page, "vision")
    page.wait_for_function("() => document.querySelector('#page-settings [data-settings-page=\"models/role/vision\"] "
                           "[data-model-role-model]')?.value === 'gpt-other'")
    assert not editor.locator("[data-editor-discard]").is_visible()
    page.close()


def test_a_kept_role_saves_only_what_was_changed_and_a_model_chosen_elsewhere_meanwhile_stays(subscription_ui):
    """A role's page kept with one changed field writes that field and nothing it left as read: a model saved
    elsewhere while the page waited (Main from the composer, another device) stays."""
    from playwright.sync_api import expect

    connection = {"id": "openai", "kind": "openai", "configured": True, "revision": "openai#" + "a" * 24}
    page, server = _page(subscription_ui, 1087, 740, OUROBOROS_MODEL_VISION="openai::gpt-vision-old",
                         OUROBOROS_MODEL_PROCESSING_PREFERENCES={"vision": "fast"},
                         fast_meta={"connections": [connection], "role_fast_withheld": ["vision"], "fast_bind_ids": {"roles": {}}})
    editor = _open_role(page, "vision")
    expect(editor.locator("[data-model-role-model]")).to_have_value("gpt-vision-old")
    editor.locator(".model-role-details > summary").click()  # processing and window wait behind More
    expect(editor.locator("[data-model-role-processing]")).to_have_value("withheld")
    expect(editor.locator("[data-fast-reset]")).to_contain_text("Fast is inactive")
    editor.locator("[data-model-role-processing]").select_option("fast")
    go_back(page)
    server.values["OUROBOROS_MODEL_VISION"] = "openai::gpt-vision-new"  # chosen elsewhere while the page waited aside
    editor = _open_role(page, "vision")
    editor.locator(".model-role-details").evaluate("node => { node.open = true; }")
    assert editor.locator("[data-model-role-processing]").input_value() == "fast", "the typed field stays"
    assert press_editor_save(page).startswith("Saved")
    expect(editor.locator("[data-fast-reset]")).to_be_hidden()
    expect(editor.locator("[data-editor-discard]")).to_be_hidden()
    path, written, held = server.posts[-1]
    assert held["connection"] == connection["revision"] and server.fast_meta["role_fast_withheld"] == []
    assert "OUROBOROS_MODEL_VISION" not in written, written
    assert written.get("OUROBOROS_MODEL_PROCESSING_PREFERENCES", {}).get("vision") == "fast", written
    assert server.values["OUROBOROS_MODEL_VISION"] == "openai::gpt-vision-new"
    page.close()


def test_a_fallbacks_save_and_move_stand_on_the_list_as_pressed_whatever_a_read_brings_meanwhile(subscription_ui):
    """#3345. A fallback's page read again unchanged keeps its row, source list, option and model field. A Save pressed
    on it stands on the list the page showed: a read that lands while the Save's own read is held, with the list
    reordered on another device, moves the clean page to the entry now there, and the Save sends nothing onto it. A Move
    on the list then writes the order and options together, guarded by every fallback key's token as read."""
    from playwright.sync_api import expect

    fallbacks, windows = "OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_CONTEXT_WINDOWS"
    fallback_keys = [fallbacks, "USE_LOCAL_FALLBACK", "OUROBOROS_MODEL_ACCOUNTS", windows, "OUROBOROS_MODEL_PROCESSING_PREFERENCES"]
    page, server = _page(subscription_ui)
    editor = _open_role(page, "fallback/1")
    model, save = editor.locator("[data-model-role-model]"), editor.locator("[data-editor-save]")
    expect(model).to_have_value("claude-opus-test")
    parts = """() => { const at = document.querySelector('#page-settings [data-settings-page="models/role/fallback/1"]');
        const parts = ['[data-model-role]', '[data-model-role-source]', '[data-model-role-model]'].map((s) => at.querySelector(s));
        return [...parts, parts[1].firstElementChild]; }"""
    page.evaluate(f"() => {{ window.roleParts = ({parts})(); }}")
    shown = "path => window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', {detail: {path, place: 'settings'}}))"
    page.evaluate(shown, "models/role/fallback/1")  # read again, unchanged
    save.click()  # untouched: nothing to save, and the page reads once more
    expect(editor.locator("[data-editor-result]")).to_contain_text("Nothing to save")
    assert page.evaluate(f"() => ({parts})().every((node, at) => node === window.roleParts[at])"), "the reads kept every node"
    assert not server.posts

    held = []

    def hold(route):
        if route.request.method != "GET":
            server.answer(route)
            return
        held.append(route)
        page.evaluate(f"window.modelReadsHeld = {len(held)}")

    reads = lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query  # noqa: E731
    page.route(reads, hold)
    save.click()
    page.wait_for_function("window.modelReadsHeld >= 1")
    save_read = held[0]
    # Another device moves kimi to the top; the page, shown again, reads that while the Save's read waits.
    server.values[fallbacks] = "moonshotai/kimi-k3-pro, anthropic::claude-opus-test, openai::gpt-sol"
    server.versions[fallbacks] = 1
    page.evaluate(shown, "models/role/fallback/1")
    page.wait_for_function("window.modelReadsHeld >= 2")
    released = held[1:]
    for route in released:
        server.answer(route)
    expect(model).to_have_value("moonshotai/kimi-k3-pro")
    expect(save).to_have_attribute("aria-busy", "true")  # this is the shown read, not the held Save completing
    page.unroute(reads, hold)
    for route in held[1 + len(released):]:
        server.answer(route)
    server.answer(save_read)
    expect(editor.locator("[data-editor-result]")).to_contain_text("Changed on another device")
    assert not server.posts, "nothing is sent onto the entry now in that place"
    assert server.values[fallbacks] == "moonshotai/kimi-k3-pro, anthropic::claude-opus-test, openai::gpt-sol"

    open_settings(page, "models")
    level = _settled(page, "models")
    level.locator('[data-entry-id="fallback/2"] [data-fallback-move="-1"]').click()
    expect(level.locator("[data-entry-result]")).to_contain_text("Order saved")
    [(path, moved, held)] = server.posts
    as_read = {key: f"{key}#{1 if key == fallbacks else 0}" for key in fallback_keys}
    assert (path, moved, held) == ("/api/settings", {
        fallbacks: "anthropic::claude-opus-test, moonshotai/kimi-k3-pro, openai::gpt-sol",
        windows: {"fallback": [128000, 0, 0]},
    }, as_read)
    assert server.values[fallbacks] == "anthropic::claude-opus-test, moonshotai/kimi-k3-pro, openai::gpt-sol"
    assert server.values[windows] == {"fallback": [128000, 0, 0]}
    page.close()


def test_a_roles_discard_shows_the_role_as_read_at_once_so_a_save_while_its_reread_waits_writes_nothing_discarded(subscription_ui):
    """#3345. Discard draws the role as last read at once. A Save pressed while Discard's own reread is held writes
    none of the discarded words, and the model typed after Discard is the only one a later Save writes. A reread that
    fails leaves the page clean and says it shows the role as last read: Save still has nothing to write."""
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, OUROBOROS_MODEL_VISION="openai::gpt-vision")
    editor = _open_role(page, "vision")
    model, discard, result = (editor.locator(s) for s in ("[data-model-role-model]", "[data-editor-discard]", "[data-editor-result]"))
    expect(model).to_have_value("gpt-vision")
    reads = lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query  # noqa: E731
    held = []

    def hold(route):
        if route.request.method != "GET":
            server.answer(route)
            return
        held.append(route)
        page.evaluate(f"window.discardReadsHeld = {len(held)}")

    def offline(route):
        if route.request.method != "GET":
            server.answer(route)
            return
        route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "offline"}))

    _type_model(editor, "gpt-discarded")
    page.route(reads, hold)
    discard.click()
    page.wait_for_function("window.discardReadsHeld >= 1")
    page.unroute(reads, hold)
    expect(model).to_have_value("gpt-vision")
    expect(discard).to_be_hidden()
    assert press_editor_save(page) == "Nothing to save."
    assert not server.posts, "nothing discarded is written"
    _type_model(editor, "gpt-after")
    for route in held:
        server.answer(route)
    expect(discard).to_be_visible()
    assert press_editor_save(page).startswith("Saved")
    # This edit stays on the same explicit OpenAI source, so it does not guard the old parent's route or maps.
    assert server.posts == [("/api/settings", {"OUROBOROS_MODEL_VISION": "openai::gpt-after"},
                             {"OUROBOROS_MODEL_VISION": "OUROBOROS_MODEL_VISION#0"})]
    _type_model(editor, "gpt-discarded-again")
    page.route(reads, offline)
    discard.click()
    expect(result).to_have_text("Discarded. Settings could not be read again: this shows them as last read.")
    page.unroute(reads, offline)
    expect(model).to_have_value("gpt-after")
    expect(discard).to_be_hidden()
    assert press_editor_save(page) == "Nothing to save."
    assert len(server.posts) == 1, "the failed reread left nothing to write"
    page.close()


def test_a_role_read_again_around_the_caret_keeps_it_in_the_same_model_field(subscription_ui):
    """#3345. A new key and context window appear without replacing the clean model field or its open disclosure."""
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, ANTHROPIC_API_KEY="", OUROBOROS_MODEL_VISION="openai::gpt-vision-old")
    editor = _open_role(page, "vision")
    model = editor.locator("[data-model-role-model]")
    expect(model).to_have_value("gpt-vision-old")
    details = editor.locator('.model-role-details')
    details.locator('summary').click()
    details.evaluate('node => { window.roleMore = node; }')
    model.focus()
    model.evaluate("node => { node.setSelectionRange(4, 10); window.roleModel = node; }")
    server.values["ANTHROPIC_API_KEY"] = "***set***"
    server.values['OUROBOROS_MODEL_CONTEXT_WINDOWS']['vision'] = 64000
    server.versions['OUROBOROS_MODEL_CONTEXT_WINDOWS'] = 1
    page.evaluate("path => window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', {detail: {path, place: 'settings'}}))",
                  "models/role/vision")
    expect(editor.locator('[data-model-role-source] option[value="api:anthropic"]')).to_have_count(1)
    expect(editor.locator('[data-model-role-context]')).to_have_value('64000')
    assert details.evaluate('node => node === window.roleMore && node.open')
    kept = "node => [node === window.roleModel, document.activeElement === node, node.value, node.selectionStart, node.selectionEnd]"
    assert model.evaluate(kept) == [True, True, "gpt-vision-old", 4, 10]
    assert not server.posts
    page.close()


@pytest.mark.parametrize('path,key,new,selector,kind,shown', [
    ('models', 'OUROBOROS_MODEL', 'openai::new-main', '.models-main-name', 'text', 'new-main'),
    ('models/role/vision', 'OUROBOROS_MODEL_VISION', 'openai::new-vision', '[data-model-role-model]', 'value', 'new-vision'),
    ('models/role/websearch', 'OUROBOROS_WEBSEARCH_MODEL', 'new-search', '#s-websearch-model', 'value', 'new-search'),
])
@pytest.mark.parametrize('newest_first', [True, False], ids=['newest-lands-first', 'older-lands-first'])
def test_models_pages_follow_the_accepted_home_read_on_reconnect(subscription_ui, path, key, new, selector, kind, shown,
                                                                newest_first):
    """Home and the open editor share one GET per reconnect. A second reconnect starts a fresh one;
    its answer wins in either order, including when the first request answers last."""
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, OUROBOROS_MODEL_VISION='openai::old-vision')
    level = open_settings(page, path)
    field = level.locator(selector)
    expect(field).to_be_visible()
    expect(page.locator(HOME)).to_be_visible()
    page.evaluate("async () => { const { settingsReadSnapshot } = await import('/static/modules/settings_controls.js'); "
                  "window.modelSettingsRead = settingsReadSnapshot; }")
    page.wait_for_function('Boolean(window.modelSettingsRead())')
    page.evaluate(_LANDED_SETTINGS_READS)
    old = server.document()
    held = []
    reads = lambda url: urlparse(url).path == '/api/settings' and not urlparse(url).query  # noqa: E731

    def hold(route):
        assert route.request.method == 'GET'
        held.append(route)
        page.evaluate('n => { window.modelReconnectReads = n; }', len(held))

    page.route(reads, hold)
    reconnect = "window.__ouroWs.emit('open', {previouslyConnected: true})"
    page.evaluate(reconnect)
    page.wait_for_function('window.modelReconnectReads >= 1')
    assert len(held) == 1
    server.values[key], server.versions[key] = new, 1
    page.evaluate(reconnect)
    page.wait_for_function('window.modelReconnectReads >= 2')
    assert len(held) == 2, "one GET of the settings document per return: the home joins the shell's"
    documents = [old, server.document()]  # as each read was asked: the older before the change, the newest after it
    order = (1, 0) if newest_first else (0, 1)
    for count, i in enumerate(order):
        with page.expect_response(lambda response: reads(response.url)):
            held[i].fulfill(json=documents[i])
        page.wait_for_function('n => window.settingsReadsLanded.length > n', arg=count)
    (expect(field).to_have_text if kind == 'text' else expect(field).to_have_value)(shown)
    assert page.evaluate('([key, value]) => window.modelSettingsRead()?.[key] === value', arg=[key, new]), "the newest read is the one in force"
    assert len(held) == 2 and page.evaluate('() => window.settingsReadsLanded') == [200, 200] and not server.posts
    page.close()


# Mark each read on the next task, after the client's JSON promise continuations (as in HOLD_ROLE_SAVE).
_LANDED_SETTINGS_READS = """() => {
    const fetch = window.fetch, landed = window.settingsReadsLanded = [];
    window.fetch = async (input, init) => {
        const response = await fetch(input, init);
        const url = new URL(input.url || input, location.href);
        if (url.origin === location.origin && url.pathname === '/api/settings' && !url.search) {
            const json = response.json.bind(response);
            response.json = async () => {
                const data = await json();
                const channel = new MessageChannel();
                channel.port1.onmessage = () => { channel.port1.close(); channel.port2.close(); landed.push(response.status); };
                channel.port2.postMessage(null);
                return data;
            };
        }
        return response;
    };
}"""


@pytest.mark.parametrize('leave', [False, True], ids=['typing-during-post', 'back-during-post'])
def test_a_role_saved_while_its_editor_changes_can_save_again(subscription_ui, leave):
    from playwright.sync_api import expect

    key = 'OUROBOROS_MODEL_VISION'
    page, server = _page(subscription_ui, **{key: 'openai::old-vision'})
    editor = _open_role(page, 'vision')
    model = editor.locator('[data-model-role-model]')
    expect(model).to_have_value('old-vision')
    post = []

    def hold(route):
        if route.request.method == 'POST':
            post.append(route)
            page.evaluate('window.rolePostHeld = true')
        else:
            route.fallback()

    page.route('**/api/settings', hold)
    page.evaluate("async key => { const { onSettingsRead } = await import('/static/modules/settings_controls.js'); "
                  "onSettingsRead(doc => { if (doc[key] === 'openai::first-vision') window.firstVisionRead = true; }); }", key)
    _type_model(editor, 'first-vision')
    editor.locator('[data-editor-save]').click()
    page.wait_for_function('window.rolePostHeld === true')
    if leave:
        assert go_back(page) == 'models'
    else:
        _type_model(editor, 'second-vision')
    page.unroute('**/api/settings', hold)
    server.answer(post[0])
    page.wait_for_function('window.firstVisionRead === true')
    if leave:
        editor = _open_role(page, 'vision')
        expect(model).to_have_value('first-vision')
        _type_model(editor, 'second-vision')
    else:
        expect(model).to_have_value('second-vision')
        expect(editor.locator('[data-editor-result]')).to_contain_text('Changes made since are not saved yet')
    assert press_editor_save(page).startswith('Saved')
    assert server.posts == [('/api/settings', {key: f'openai::{value}-vision'}, {key: f'{key}#{i}'})
                            for i, value in enumerate(('first', 'second'))]


# A model Save belongs to the press even after its editor is no longer shown.
CONSCIOUSNESS_KEY = "OUROBOROS_MODEL_CONSCIOUSNESS"
CONSCIOUSNESS_OLD = "openai::gpt-wake-old"
CONSCIOUSNESS_NEW = "openai::gpt-wake-new"
ROLE_SAVE_ERROR = "The settings file is read-only."
ROLE_SAVE = "[data-editor-save]"
CONSCIOUSNESS_ROLE = "models/role/consciousness"


def _draft(page):
    from playwright.sync_api import expect

    editor = _open_role(page, "consciousness")
    expect(editor.locator("[data-model-role-model]")).to_have_value("gpt-wake-old")
    _type_model(editor, "gpt-wake-new")
    expect(editor.locator("[data-editor-discard]")).to_be_visible()
    return editor


def test_consciousness_save_finishes_after_back_to_models(subscription_ui):
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, **{CONSCIOUSNESS_KEY: CONSCIOUSNESS_OLD})
    before = deepcopy(server.values)
    save = _draft(page).locator(ROLE_SAVE)
    save.evaluate("button => { window.parkedEditor = button.closest('.settings-page'); }")
    save.evaluate(HOLD_ROLE_SAVE, False)
    save.click()
    page.wait_for_function("() => ['GET', 'POST'].includes(window.roleSaveGate.first)")
    assert go_back(page) == "models"
    models = settings_page(page, "models")
    expect(models).to_be_visible()
    assert server.posts == [] and server.values == before

    page.evaluate("() => window.roleSaveGate.releaseFirst()")
    row = models.locator('[data-entry-id="consciousness"] [data-row-value]')
    expect(row).to_contain_text("gpt-wake-new")
    expect(models.locator('[data-entry-id="consciousness"] [data-model-save-state]')).to_be_hidden()
    row.click()
    editor = settings_page(page, CONSCIOUSNESS_ROLE)
    expect(editor.locator("[data-model-role-model]")).to_have_value("gpt-wake-new")
    assert editor.evaluate("page => !!window.parkedEditor && page !== window.parkedEditor"), "Back retained the clean editor after Save"
    expect(editor.locator("[data-editor-discard]")).to_be_hidden()
    expect(editor.locator(ROLE_SAVE)).to_be_enabled()
    assert [(path, body) for path, body, _tokens in server.posts] == [("/api/settings", {CONSCIOUSNESS_KEY: CONSCIOUSNESS_NEW})]
    assert server.values == {**before, CONSCIOUSNESS_KEY: CONSCIOUSNESS_NEW}
    page.close()


def test_consciousness_save_refusal_is_visible_in_chat(subscription_ui):
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, **{CONSCIOUSNESS_KEY: CONSCIOUSNESS_OLD})
    before = deepcopy(server.values)
    attempts = []

    def refuse(route):
        if route.request.method != "POST":
            route.fallback()
            return
        attempts.append({key: value for key, value in route.request.post_data_json.items() if key != "if_unchanged"})
        route.fulfill(status=400, json={"ok": False, "saved": False, "code": "invalid_settings", "error": ROLE_SAVE_ERROR})

    page.route(lambda url: urlsplit(url).path == "/api/settings" and not urlsplit(url).query, refuse)
    editor = _draft(page)
    save = editor.locator(ROLE_SAVE)
    save.evaluate(HOLD_ROLE_SAVE, True)
    save.click()
    page.wait_for_function("() => window.roleSaveGate.first === 'POST'")
    show_page(page, "chat")
    expect(editor).to_be_hidden()
    assert attempts == []

    page.evaluate("() => window.roleSaveGate.releaseFirst()")
    notice = page.locator('#toast-stack .toast').filter(has_text=ROLE_SAVE_ERROR)
    expect(notice).to_be_visible()
    expect(notice).to_contain_text("Not saved")
    expect(page.locator("#page-chat.active")).to_be_visible()
    assert attempts == [{CONSCIOUSNESS_KEY: CONSCIOUSNESS_NEW}]
    assert not server.posts and server.values == before
    page.close()


@pytest.mark.parametrize('retry', [True, False], ids=['explicit-retry', 'late-confirmation'])
def test_consciousness_save_notice_retires_when_its_result_changes(subscription_ui, retry):
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, **{CONSCIOUSNESS_KEY: CONSCIOUSNESS_OLD})
    dropped = []

    def lose_first_reply(route):
        if route.request.method != 'POST' or dropped:
            route.fallback()
            return
        dropped.append(route.request.post_data_json[CONSCIOUSNESS_KEY])
        route.fulfill(status=503, json={'error': 'Save reply unavailable'})

    page.route('**/api/settings', lose_first_reply)
    save = _draft(page).locator(ROLE_SAVE)
    save.evaluate(HOLD_ROLE_SAVE, True)
    save.click()
    page.wait_for_function("() => window.roleSaveGate.first === 'POST'")
    assert go_back(page) == 'models'
    page.evaluate('() => window.roleSaveGate.releaseFirst()')

    head = settings_page(page, 'models').locator('[data-entry-id="consciousness"]')
    expect(head.locator('[data-model-save-state]')).to_have_text('Save not confirmed')
    expect(head.locator('[data-row-value]')).to_have_text('gpt-wake-old')
    notice = page.locator('#toast-stack .toast').filter(has_text='Consciousness: Save not confirmed')
    expect(notice).to_be_visible()
    # Keep the warning alive so the old behavior cannot pass by waiting out the toast's timer.
    notice.dispatch_event('pointerenter')
    page.evaluate("async () => { const { showToast } = await import('/static/modules/toast.js'); "
                  "showToast('Unrelated notice', 'info', { ttl: 0 }); }")

    if retry:
        head.click()
        editor = settings_page(page, CONSCIOUSNESS_ROLE)
        expect(editor.locator('[data-editor-result]')).to_have_text('Save not confirmed')
        assert notice.count() == 0  # The inline answer takes over on return.
        assert press_editor_save(page).startswith('Saved')
        assert server.writes() == [{CONSCIOUSNESS_KEY: CONSCIOUSNESS_NEW}]
    else:
        # The delayed write becomes visible on a full settings read, without any second POST.
        server.values[CONSCIOUSNESS_KEY], server.versions[CONSCIOUSNESS_KEY] = CONSCIOUSNESS_NEW, 1
        page.evaluate("window.__ouroWs.emit('open', {previouslyConnected: true})")
        expect(head.locator('[data-row-value]')).to_have_text('gpt-wake-new')
        expect(head.locator('[data-model-save-state]')).to_be_empty()
        assert not server.posts

    assert notice.count() == 0
    assert page.locator('#toast-stack .toast').filter(has_text='Unrelated notice').count() == 1
    assert dropped == [CONSCIOUSNESS_NEW]
    assert server.values[CONSCIOUSNESS_KEY] == CONSCIOUSNESS_NEW
    page.close()


@pytest.mark.parametrize('origin', ['overview', 'editor'])
def test_a_models_notice_outlives_its_old_form_until_that_path_is_shown(both_engines_ui, origin):
    from playwright.sync_api import expect

    page, server = _page(both_engines_ui, 1360, 760, **{CONSCIOUSNESS_KEY: CONSCIOUSNESS_OLD})
    held = []

    def hold_post(route):
        if route.request.method == 'POST':
            held.append(route)
        else:
            route.fallback()

    page.route('**/api/settings', hold_post)
    path = 'models' if origin == 'overview' else CONSCIOUSNESS_ROLE
    level = open_settings(page, path) if origin == 'overview' else _draft(page)
    level.evaluate('node => { window.oldOrigin = node; }')
    press = level.locator('[data-fallback-move="1"]').first if origin == 'overview' else level.locator(ROLE_SAVE)
    press.click()
    assert _until(page, lambda: len(held) == 1)
    if origin == 'overview':
        open_settings(page, 'appearance')
        assert page.evaluate('!window.oldOrigin.isConnected')
        held[0].fulfill(status=400, json={'ok': False, 'saved': False, 'error': ROLE_SAVE_ERROR})
        notice_text = 'Fallback models: Not saved'
    else:
        assert go_back(page) == 'models'
        newer = 'openai::gpt-wake-elsewhere'
        server.values[CONSCIOUSNESS_KEY], server.versions[CONSCIOUSNESS_KEY] = newer, 2
        page.evaluate("window.__ouroWs.emit('open', {previouslyConnected: true})")
        expect(settings_page(page, 'models').locator('[data-entry-id="consciousness"] [data-row-value]')).to_have_text('gpt-wake-elsewhere')
        held[0].fulfill(json={'ok': True, 'status': 'saved', 'changes': {CONSCIOUSNESS_KEY: {
            'old': CONSCIOUSNESS_OLD, 'new': CONSCIOUSNESS_NEW, 'token': f'{CONSCIOUSNESS_KEY}#1'}}})
        notice_text = 'Consciousness: Saved. Settings now show a different choice.'
    notice = page.locator('#toast-stack .toast').filter(has_text=notice_text)
    expect(notice).to_be_visible()
    notice.dispatch_event('pointerenter')  # Expiry must not be what removes the warning.
    page.evaluate("async () => { const { showToast } = await import('/static/modules/toast.js'); "
                  "showToast('Unrelated notice', 'info', { ttl: 0 }); }")
    assert top_path(page) != path
    expect(notice).to_be_visible()
    if origin == 'overview':
        # A direct link mounts the overview below its destination without showing it to the owner.
        open_settings(page, CONSCIOUSNESS_ROLE)
        assert top_path(page) == CONSCIOUSNESS_ROLE
        expect(notice).to_be_visible()
    reopened = open_settings(page, path)
    assert reopened.evaluate('node => node !== window.oldOrigin && !window.oldOrigin.isConnected')
    expect(notice).to_have_count(0)
    expect(page.locator('#toast-stack .toast').filter(has_text='Unrelated notice')).to_be_visible()
    assert len(held) == 1
    page.close()


@pytest.mark.parametrize('backend,compatible', [('openrouter', True), ('anthropic', False)])
def test_web_search_merges_only_a_compatible_concurrent_source(subscription_ui, backend, compatible):
    from playwright.sync_api import expect

    source_key, model_key = 'OUROBOROS_WEBSEARCH_BACKEND', 'OUROBOROS_WEBSEARCH_MODEL'
    page, server = _page(subscription_ui)
    editor = open_settings(page, 'models/role/websearch')
    field = editor.locator('#s-websearch-model')
    expect(editor.locator('#s-websearch-source')).to_have_value('auto')
    field.fill('native-search')
    server.values[source_key], server.versions[source_key] = backend, 1
    words = press_editor_save(page)
    if compatible:
        assert words.startswith('Saved')
        assert server.posts == [('/api/settings', {model_key: 'native-search'},
                                {source_key: f'{source_key}#1', model_key: f'{model_key}#0'})]
        expect(editor.locator('#s-websearch-source')).to_have_value(backend)
    else:
        assert 'changed on another device' in words
        expect(field).to_have_value('native-search')
        expect(editor.locator('[data-editor-discard]')).to_be_visible()
        assert not server.posts and not server.values[model_key]


def test_the_local_model_page_saves_a_row_for_its_own_restart_and_never_offers_a_restart_of_ouroboros(subscription_ui):
    page, server = _page(subscription_ui)
    open_settings(page, "models")
    _settled(page, "models").locator('[data-setting-row="models:local"]').click()
    level = _settled(page, "models/local")
    back = header_back(page)
    assert back.is_visible() and back.get_attribute("aria-label") == back.get_attribute("title") == "Back to Models"
    page.wait_for_function("() => /Ready/.test(document.querySelector('#local-model-status')?.textContent || '')")
    assert commit_row(page, "LOCAL_MODEL_CONTEXT_LENGTH", 32768) == "Saved · applies when the local model is restarted · was 16384 · Undo"
    assert server.writes() == [{"LOCAL_MODEL_CONTEXT_LENGTH": 32768}]
    words = level.inner_text()
    assert "Restart" not in words and "restart of Ouroboros" not in words
    assert [button.strip() for button in level.locator(".ui-action-row .btn:visible").all_inner_texts()] == ["Start", "Stop", "Test tool calling"]
    assert go_back(page) == "models"
    page.close()


@pytest.mark.parametrize('width', [1087, 320])
def test_every_role_editor_keeps_vendor_program_inside_open_chooser(subscription_ui, width):
    from playwright.sync_api import expect
    from tests.test_model_chooser_browser import vendor_scene

    ui, page = subscription_ui, subscription_ui['page']
    world = vendor_scene(ui, 18)
    ui['settings']['OUROBOROS_MODEL_FALLBACKS'] = 'claudexor::opaque-source=choice-old'
    page.set_viewport_size({'width': width, 'height': 640})
    page.goto(ui['url'] + '/#settings')
    for slot in ['main', 'light', 'safety', 'vision', 'consciousness', 'fallback/1']:
        level = open_settings(page, 'models/role/' + slot)
        source = level.locator('[data-model-role-source]')
        expect(source.locator('option[value="subscription:opaque-source"]')).to_have_count(1)
        source.select_option('subscription:opaque-source')
        field = level.locator('[data-model-role-model]')
        field.fill('choice')
        popup = page.locator('[id="' + field.get_attribute('aria-controls') + '"]')
        popup = popup.locator('..')
        footer = popup.locator('[data-model-footer]')
        expect(footer).to_be_visible()
        expect(footer).to_contain_text('List from Codex 2.0.0')
        expect(footer.get_by_role('button', name='Update', exact=True)).to_be_enabled()
        assert footer.locator('[role="option"]').count() == 0
        assert popup.evaluate('e => e.lastElementChild.matches("[data-model-footer]")')
        field.press('Escape')
        expect(footer).to_be_hidden()
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not world['posts']


# A window a size refusal set, in context_view_facts.window_projection's shape: made up here, no provider was asked.
REFUSED_WINDOW = {"tokens": 883_899, "kind": "input", "reserve": 65_536, "source": "refusal",
                  "observed_at": "2026-11-15T12:00:00+00:00", "contradiction": None, "retired_ack": {},
                  "usable": 883_899, "admitted": 883_899}


@pytest.mark.parametrize("width,height", SIZES)
def test_a_window_a_refusal_set_says_how_its_number_was_known(subscription_ui, width, height):
    """A role's More: the window a size refusal set says whether the provider stated its number, a local instance
    counted it exactly before sending, Ouroboros derived it from a refusal that stated none, or an earlier refusal kept
    no basis; a projection naming none (a server from before bases were kept) claims none. Each opening of the fold
    reads the route again, the page fits in both themes and nothing is written."""
    from playwright.sync_api import expect

    shown = {}
    subscription_ui["backend"]["response_preview"] = lambda query: {
        "route": {"provider": "claudexor", "model": query["model"][0], "base_url": "", "use_local": False, "options": None},
        "response_limit": {"max_output_tokens": 0, "status": "unknown", "source": "none", "observed_at": "",
                           "stale": False, "route_fp": "fixture"},
        "window": {**REFUSED_WINDOW, **shown}, "window_route": {}, "window_ack": False}
    page, server = _page(subscription_ui, width, height)
    open_settings(page, "models/role/main")
    editor = _settled(page, "models/role/main")
    fold, note = editor.locator(".model-role-details"), editor.locator("[data-model-context-note]")
    for basis, words in [(None, "from a refusal, basis unknown"),
                         ("unrecorded", "from an earlier refusal, basis not recorded"),
                         ("provider_stated", "stated by the provider in a refusal"),
                         ("anchored_estimate", "derived from a refusal that stated no number"),
                         ("exact_local_count", "derived from an exact local count before sending")]:
        shown.clear()
        shown.update({"basis": basis} if basis else {})
        if fold.evaluate("node => node.open"):
            fold.locator(":scope > summary").click()
        fold.locator(":scope > summary").click()  # opening it reads the route's window again
        expect(note).to_have_text(f"Window 884k tokens ({words}) · 884k usable for input")
        note.scroll_into_view_if_needed()
        assert editor.evaluate(FITS) == {"page": 0, "doc": 0, "out": []}, (basis, width)
        setup_browser.capture(page, f"refusal-basis-{basis or 'none'}-{width}x{height}-dark")
    page.evaluate("theme => window.ouroTheme.set(theme)", "light")  # the longest words, in the other theme
    assert editor.evaluate(FITS) == {"page": 0, "doc": 0, "out": []}, ("light", width)
    setup_browser.capture(page, f"refusal-basis-{basis}-{width}x{height}-light")
    assert not server.posts
    page.close()


WEB_SEARCH_FORM = """() => {
    const level = document.querySelector('#page-settings [data-settings-page="models/role/websearch"]');
    const field = (selector) => { const node = level?.querySelector(selector); return node && [node.value, node.disabled]; };
    return { source: field('#s-websearch-source'), model: field('#s-websearch-model'), save: field('[data-editor-save]'),
             preview: level?.querySelector('[data-websearch-preview]')?.textContent.trim() ?? null };
}"""


@pytest.mark.parametrize('refused', [False, True], ids=['shared-read-lands', 'shared-read-refused'])
def test_web_search_opened_cold_joins_the_list_read_and_can_retry_in_place(both_engines_ui, refused):
    """#3469: the first successful read enables the form, including after a rejected shared read and Retry."""
    from playwright.sync_api import expect

    ui = both_engines_ui
    page = ui["new_page"](viewport={"width": 1360, "height": 900})
    server = FakeSettings(ui, OUROBOROS_WEBSEARCH_BACKEND="openai", OUROBOROS_WEBSEARCH_MODEL="gpt-5.2")
    answered = []
    held, answering = _hold_list_reads(page, server, answered)
    page.route(lambda url: urlparse(url).path == "/api/settings" and "websearch_preview" in urlparse(url).query,
               lambda route: route.fulfill(content_type="application/json", body=json.dumps({"legs": [], "unavailable": []})))
    page.goto(ui["url"] + "/")
    page.wait_for_function("() => Boolean(window.__ouroSettings)")

    open_settings(page, "models")  # the list's read is the neighbour: held, nothing is read yet
    assert _until(page, lambda: held), "the Models list read the settings"
    before = len(held)
    editor = open_settings(page, "models/role/websearch")
    reading, retry = editor.locator("[data-models-reading]"), editor.locator("[data-models-reading] button")
    source, model, save = (editor.locator(selector) for selector in ("#s-websearch-source", "#s-websearch-model", "[data-editor-save]"))
    preview = editor.locator("[data-websearch-preview]")

    expect(reading).to_be_visible()
    expect(reading.locator(".ui-result")).to_have_text("Reading…")
    expect(retry).to_be_hidden()
    for control in (source, model, save):
        expect(control).to_be_disabled()
    expect(preview).to_be_hidden()
    if refused:
        for route in list(held):
            route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "refused"}))
        expect(reading.locator(".ui-result")).to_have_text("Could not be read")
        expect(reading.locator(".ui-result")).to_have_attribute("data-tone", "danger")
        expect(retry).to_be_visible()
        for control in (source, model, save):
            expect(control).to_be_disabled()
        expect(preview).to_be_hidden()
        answering.append(True)
        retry.click()
        assert _until(page, lambda: len(answered) == 1), "Retry's read reached the server"
    else:
        answering.append(True)
        for route in list(held):
            server.answer(route)  # the list's read lands: the one read out
    assert _until(page, lambda: page.evaluate(WEB_SEARCH_FORM)["source"] == ["openai", False]), "the form shows what is stored"
    form = page.evaluate(WEB_SEARCH_FORM)
    assert (form["source"], form["model"], form["save"][1]) == (["openai", False], ["gpt-5.2", False], False), form
    expect(reading).to_be_hidden()
    expect(retry).to_be_hidden()
    expect(save).to_be_enabled()
    expect(preview).to_be_visible()
    assert len(held) == before, "opening Web search must join the list read"
    assert len(answered) == (1 if refused else 0), "no page reads again on its own: only Retry does, once"
    assert not server.posts
    page.close()


def _until(page, check, tries=100):
    """True once `check` holds within `tries` waits of 50 ms."""
    for _ in range(tries):
        if check():
            return True
        page.wait_for_timeout(50)
    return False


def _hold_list_reads(page, server, answered):
    """Hold every plain GET /api/settings in `held` until `answering` is set, as a list's first read stays out while a page
    over it opens cold; from then on reads pass and each is noted in `answered`. Writes reach the fake at once."""
    held, answering = [], []

    def hold(route):
        if route.request.method != "GET":
            server.answer(route)
        elif answering:
            answered.append(route)
            server.answer(route)
        else:
            held.append(route)

    page.route(lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query, hold)
    return held, answering


@pytest.mark.parametrize("width,height,theme", [(1536, 794, "light"), (390, 844, "dark")])
def test_return_after_overload_switch_saves_only_its_own_key(subscription_ui, width, height, theme):
    from playwright.sync_api import expect

    key = "OUROBOROS_RETURN_AFTER_OVERLOAD"
    page, server = _page(subscription_ui, width, height, theme, **{key: False})
    models = open_settings(page, "models")
    row = models.locator(f'[data-setting-row="models:fallbacks"] [data-setting-row="{key}"]')
    toggle = row.get_by_role("switch")
    expect(models.locator(f'[data-setting-row="{key}"]')).to_have_count(1)
    expect(toggle).not_to_be_checked()
    row.locator(".ui-switch").click()
    expect(row.locator("[data-setting-result]")).to_contain_text("Saved")
    expect(toggle).to_be_checked()
    assert server.writes() == [{key: True}]
    assert row.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
    row.get_by_text("Undo", exact=True).click()
    expect(toggle).not_to_be_checked()
    assert _until(page, lambda: server.writes() == [{key: True}, {key: False}])
    page.close()


def test_add_fallback_waits_for_the_cold_list_and_then_opens_the_place_after_it(subscription_ui):
    """Opening Add before the first read used to open the editor for fallback 1."""
    from playwright.sync_api import expect

    ui = subscription_ui
    page = ui["new_page"](viewport={"width": 320, "height": 640}, has_touch=True)
    server = FakeSettings(ui)
    held, answering = _hold_list_reads(page, server, [])
    page.goto(ui["url"] + "/")
    page.wait_for_function("() => Boolean(window.__ouroSettings)")
    level = open_settings(page, "models")
    add = level.locator("[data-fallback-add]")
    assert _until(page, lambda: held)
    expect(add).to_be_disabled()
    expect(level.locator("[data-models-fallbacks] [data-entry-id]")).to_have_count(0)
    answering.append(True)
    for route in list(held):
        server.answer(route)
    expect(level.locator('[data-entry-id="fallback/3"]')).to_be_visible()
    expect(add).to_be_enabled()
    add.click()
    opened = settings_page(page, "models/role/fallback/4")
    expect(opened.locator("[data-model-role-model]")).to_be_visible()
    assert top_path(page) == "models/role/fallback/4"
    assert server.posts == []
    page.close()


@pytest.mark.parametrize("entry,width,height,theme", [
    ("main", 320, 640, "light"), ("fallback/1", 320, 640, "light"),
    ("fallback/1", 1360, 760, "dark"), ("consciousness", 390, 640, "light"),
])
def test_a_draft_status_fits_with_its_model_and_controls_after_back(both_engines_ui, entry, width, height, theme):
    from playwright.sync_api import expect

    page, server = _page(both_engines_ui, width, height, theme, **{
        "OUROBOROS_MODEL": "openai::gpt-main", CONSCIOUSNESS_KEY: CONSCIOUSNESS_OLD})
    models = open_settings(page, "models")
    row = models.locator(f'[data-entry-id="{entry}"]')
    if entry == "main":
        row = row.locator(".models-main-row")
    fallback = entry.startswith("fallback/")
    opener = row.locator("[data-entry-open]") if fallback else row
    actions = row.locator(":scope > .ui-row-actions")
    note = actions.locator("[data-model-save-state]")
    expect(opener).to_be_visible()
    if fallback:
        expect(actions.locator(".models-fallback-controls")).to_have_css("flex-wrap", "nowrap")
        before_height = row.evaluate("row => row.getBoundingClientRect().height")
        source = row.locator(".ui-row-meta").inner_text()
    elif entry == "consciousness":
        expect(row.locator("[data-row-value]")).to_contain_text("gpt-wake-old")
    at_edge = entry == "consciousness"
    # The mask starts at the border box; scroll padding sits inside the clear part (scroll_fade.js).
    opener.evaluate("""(node, entry) => {
        const page = node.closest('.settings-page');
        const row = node.closest('.ui-row');
        const edges = () => {
            const bounds = page.getBoundingClientRect(), style = getComputedStyle(page);
            const px = value => parseFloat(value) || 0;
            const token = name => px(style.getPropertyValue(name));
            const above = page.scrollTop > 1, below = page.scrollHeight - page.clientHeight - page.scrollTop > 1;
            const inset = above ? Math.min(page.offsetHeight, token('--scroll-fade-top-clear')) : 0;
            const edge = token('--scroll-fade-edge'), limit = token('--scroll-fade-limit');
            const depth = limit ? Math.min(edge, (page.offsetHeight - inset) * limit) : edge;
            const portTop = bounds.top + page.clientTop, portBottom = portTop + page.clientHeight;
            const maskBottom = bounds.top + page.offsetHeight - depth, padding = px(style.scrollPaddingBottom);
            const fadingBottom = Math.min(portBottom, maskBottom) - padding;
            return {portTop, portBottom, depth, below, maskBottom, fadingBottom,
                top: Math.max(portTop, above ? bounds.top + inset + depth : portTop) + px(style.scrollPaddingTop),
                bottom: below ? fadingBottom : portBottom - padding};
        };
        const observe = () => {
            const {top, bottom, maskBottom, fadingBottom, below} = edges();
            const rect = row.getBoundingClientRect(), status = row.querySelector('[data-model-save-state]');
            return {scrollTop: page.scrollTop, below, rowClear: rect.top >= top - 1 && rect.bottom <= bottom + 1,
                bottomFade: page.hasAttribute('data-scroll-below'), rowPastMask: rect.bottom - maskBottom,
                rowPastFadingBottom: rect.bottom - fadingBottom,
                statusPastMask: status ? status.getBoundingClientRect().bottom - maskBottom : null,
                status: status?.textContent};
        };
        const probe = window.__modelsReturn = {edges, observe};
        // Back restores scroll, then focus. The scroller can already reveal keyboard focus before Models' shown event.
        const focus = (event) => {
            if (probe.opened && event.target === node && !page.hidden) {
                probe.atFocus = {scrollTop: page.scrollTop, focusVisible: node.matches(':focus-visible')};
            }
        };
        const capture = (event) => {
            if (event.detail.path === `models/role/${entry}`) probe.opened = true;
            if (!probe.opened || event.detail.path !== 'models' || page.hidden) return;
            probe.restored = {...observe(), atFocus: probe.atFocus};
            page.removeEventListener('focusin', focus, true);
            window.removeEventListener('ouro:settings-page-shown', capture, true);
        };
        page.addEventListener('focusin', focus, true);
        window.addEventListener('ouro:settings-page-shown', capture, true);
        const rect = row.getBoundingClientRect(), {portTop, portBottom, depth, maskBottom} = edges();
        // Main must be clear at a nonzero offset; Consciousness straddles the beginning of the lower mask.
        const delta = entry === 'main' ? rect.top - (portTop + 1.5 * depth)
            : entry === 'consciousness' ? rect.bottom - (maskBottom + depth * 0.75)
                : (rect.top + rect.bottom - portTop - portBottom) / 2;
        page.scrollTop += Math.round(delta);
    }""", entry)

    def press_opener():
        # Using a coordinate press preserves the position just measured; locator.click() may scroll even before pointerdown.
        point = opener.evaluate("""async node => {
            await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
            const probe = window.__modelsReturn, {top, bottom} = probe.edges();
            const rect = node.getBoundingClientRect(), x = Math.round((rect.left + rect.right) / 2);
            const y = Math.round((Math.max(rect.top, top) + Math.min(rect.bottom, bottom)) / 2);
            delete probe.pressed;
            node.addEventListener('pointerdown', (event) => {
                probe.pressed = {...probe.observe(), x: event.clientX, y: event.clientY, trusted: event.isTrusted};
            }, {once: true});
            return {x, y, hit: node.contains(document.elementFromPoint(x, y)), scrollTop: probe.observe().scrollTop};
        }""")
        assert point["hit"], point
        press = page.touchscreen.tap if width < 720 else page.mouse.click
        press(point["x"], point["y"])
        actual = page.evaluate("window.__modelsReturn.pressed")
        assert actual and actual["trusted"], (point, actual)
        assert (actual["x"], actual["y"]) == (point["x"], point["y"]), (point, actual)
        assert abs(actual["scrollTop"] - point["scrollTop"]) <= 1, (point, actual)
        return actual

    before = press_opener()
    if at_edge:
        assert before["below"] and before["bottomFade"] and before["rowPastMask"] > 1, before
    elif entry == "main":
        assert before["scrollTop"] > 1 and before["rowClear"], before
    editor = settings_page(page, "models/role/" + entry)
    field = editor.locator("[data-model-role-model]")
    expect(field).to_be_enabled()
    _type_model(editor, "model-with-a-long-name")
    expect(editor.locator("[data-editor-discard]")).to_be_visible()
    assert go_back(page) == "models"
    expect(note).to_have_text("Not saved yet")
    expect(actions).to_have_attribute("data-has-save-state", "")
    expect(opener).to_be_focused()
    restored = page.evaluate("window.__modelsReturn.restored")
    assert restored and restored["status"] == "Not saved yet", restored
    if not at_edge:
        assert abs(restored["scrollTop"] - before["scrollTop"]) <= 1, (before, restored)
    assert models.evaluate(FITS) == {"page": 0, "doc": 0, "out": []}
    geometry = note.evaluate("""async node => {
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        const box = node.getBoundingClientRect(), actions = node.parentElement;
        const row = actions.parentElement, rowBox = row.getBoundingClientRect(), rowStyle = getComputedStyle(row);
        const sign = actions.querySelector('.ui-door-sign').getBoundingClientRect();
        const controls = [...actions.children].filter(child => child !== node).map(child => child.getBoundingClientRect());
        const {top, bottom} = window.__modelsReturn.edges();
        const actionable = [...actions.querySelectorAll('button:enabled')];
        return {
            ...window.__modelsReturn.observe(),
            fits: box.width >= 64 && box.left >= rowBox.left - 1 && box.right <= rowBox.right + 1
                && node.scrollWidth <= node.clientWidth + 1 && box.top >= top - 1 && box.bottom <= bottom + 1,
            below: box.top >= Math.max(...controls.map(control => control.bottom)) - 1,
            end: sign.top >= top - 1 && sign.bottom <= bottom + 1
                && Math.abs(sign.right - (rowBox.right - parseFloat(rowStyle.paddingRight) - parseFloat(rowStyle.borderRightWidth))) <= 1,
            hit: actionable.map(button => {
                const rect = button.getBoundingClientRect();
                return rect.left >= rowBox.left - 1 && rect.right <= rowBox.right + 1
                    && rect.top >= top - 1 && rect.bottom <= bottom + 1
                    && button.contains(document.elementFromPoint((rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2));
            }),
            wide: row.clientWidth - parseFloat(rowStyle.paddingLeft) - parseFloat(rowStyle.paddingRight)
                > 28 * parseFloat(getComputedStyle(document.documentElement).fontSize),
        };
    }""")
    assert all(geometry[key] for key in ("fits", "below", "end", "rowClear")), geometry
    if at_edge:
        # Project the returned row and status back to the actual press position. Count both reveals together.
        shift = geometry["scrollTop"] - before["scrollTop"]
        needed = shift + geometry["rowPastFadingBottom"]
        assert geometry["statusPastMask"] + shift > 1, (before, restored, geometry)
        assert 1 < shift <= needed + 1, (before, restored, geometry)
    elif entry == "main":
        assert restored["rowClear"], restored
        assert abs(geometry["scrollTop"] - before["scrollTop"]) <= 1, (before, geometry)
    if fallback:
        assert geometry["wide"] == (width == 1360), geometry
        assert geometry["hit"] == [True, True], geometry  # Move down and Remove both take a press; Move up is disabled.
        assert abs(row.evaluate("row => row.getBoundingClientRect().height") - before_height) <= 1
        expect(row.locator(".ui-row-meta")).to_have_text(source)
        remove = row.locator("[data-fallback-remove]")
        expect(remove).to_be_visible()
        # In this English fixture even the narrowest row has room for the whole label.
        assert remove.evaluate("""button => {
            const label = document.createRange();
            label.selectNodeContents(button);
            return label.getClientRects().length === 1;
        }""")
        expect(row.locator('[data-fallback-move="1"]')).to_be_enabled()
        press_opener()
        editor.locator("[data-editor-discard]").click()
        expect(editor.locator("[data-editor-discard]")).to_be_hidden()
        assert go_back(page) == "models"
        expect(note).to_be_hidden()
        expect(actions).not_to_have_attribute("data-has-save-state", "")
        expect(actions.locator(".models-fallback-controls")).to_have_css("flex-wrap", "nowrap")
    assert server.posts == []
    page.close()


def test_a_lone_fallback_shows_the_whole_unconfirmed_status_without_moving_controls(both_engines_ui):
    from playwright.sync_api import expect

    page, server = _page(both_engines_ui, 1360, 760, **{
        'OUROBOROS_MODEL_FALLBACKS': 'openai::gpt-alone', 'OUROBOROS_MODEL_CONTEXT_WINDOWS': {}})
    models = open_settings(page, 'models')
    row = models.locator('[data-models-fallbacks] > [data-entry-id]')
    remove, note = row.locator('[data-fallback-remove]'), row.locator('[data-model-save-state]')
    expect(row).to_have_count(1)
    expect(remove).to_be_visible()
    expect(row.locator('[data-fallback-move]')).to_have_count(0)
    expect(note).to_be_hidden()
    geometry = """row => {
        const box = row.getBoundingClientRect(), note = row.querySelector('[data-model-save-state]');
        const rect = note.getBoundingClientRect(), range = document.createRange();
        range.selectNodeContents(note);
        const words = [...range.getClientRects()];
        const controls = ['[data-fallback-remove]', '.ui-door-sign'].map(selector => row.querySelector(selector).getBoundingClientRect());
        return { position: controls.flatMap(r => [r.left - box.left, r.top - box.top]), height: box.height,
            whole: words.length === 1 && words.every(r => r.left >= rect.left - 1 && r.right <= rect.right + 1
                && r.top >= rect.top - 1 && r.bottom <= rect.bottom + 1)
                && rect.right <= box.right + 1 && rect.top >= Math.max(...controls.map(r => r.bottom)) - 1 };
    }"""
    before = row.evaluate(geometry)

    def lose_reply(route):
        if route.request.method == 'POST':
            route.fulfill(status=503, json={'error': 'Save reply unavailable'})
        else:
            route.fallback()

    page.route('**/api/settings', lose_reply)
    row.locator('[data-entry-open]').click()
    editor = settings_page(page, 'models/role/fallback/1')
    _type_model(editor, 'gpt-wanted')
    save = editor.locator(ROLE_SAVE)
    save.evaluate(HOLD_ROLE_SAVE, True)
    save.click()
    page.wait_for_function("window.roleSaveGate.first === 'POST'")
    assert go_back(page) == 'models'
    expect(note).to_have_text('Saving…')
    page.evaluate('() => window.roleSaveGate.releaseFirst()')
    expect(note).to_have_text('Save not confirmed')
    after = row.evaluate(geometry)
    assert after['whole'] and abs(after['height'] - before['height']) <= 1, (before, after)
    assert all(abs(a - b) <= 1 for a, b in zip(before['position'], after['position'])), (before, after)
    assert server.posts == []
    page.close()


@pytest.mark.parametrize("width,height", [(320, 640), (1360, 760)])
def test_a_new_fallback_without_a_head_is_said_beside_add(both_engines_ui, width, height):
    """Add opens the place after the list. A new fallback's draft or unconfirmed Save has no head to stand on, so it is
    said beside Add until its head exists."""
    from playwright.sync_api import expect

    page, server = _page(both_engines_ui, width, height, "light", **{"OUROBOROS_MODEL": "openai::gpt-main"})
    models = open_settings(page, "models")
    add = models.locator("[data-fallback-add]")
    heads = models.locator("[data-models-fallbacks] [data-entry-id]")
    said = models.locator("[data-add-status]")
    expect(add).to_be_enabled()
    expect(said).to_be_hidden()
    count = heads.count()
    # The arrival transform can change offsetParent. Use the same content origin in both frames, including after scroll.
    geometry = """button => {
        const origin = button.closest('.settings-page-body').getBoundingClientRect();
        const add = button.getBoundingClientRect(), head = button.closest('.settings-card-head');
        const band = head.getBoundingClientRect(), title = head.querySelector('.settings-card-title').getBoundingClientRect();
        const label = head.querySelector('[data-add-status]'), status = label.getBoundingClientRect();
        return {position: [add.left - origin.left, add.top - origin.top],
            fitsStatus: status.width > 0 && status.height > 0 && label.scrollWidth <= label.clientWidth + 1
                && status.left >= band.left - 1 && status.right <= band.right + 1
                && status.top >= Math.max(title.bottom, add.bottom) - 1 && status.bottom <= band.bottom + 1,
            nearAdd: Math.abs(status.left - add.left) <= 1 && status.right <= add.right + 1};
    }"""
    before = add.evaluate(geometry)
    add.click()
    editor = settings_page(page, f"models/role/fallback/{count + 1}")
    _type_model(editor, "model-with-a-long-name")
    expect(editor.locator("[data-editor-discard]")).to_be_visible()
    assert go_back(page) == "models"
    expect(said).to_have_text("Not saved yet")
    expect(said).to_be_visible()
    expect(heads).to_have_count(count)
    expect(add).to_be_enabled()
    after = add.evaluate(geometry)
    assert all(abs(a - b) <= 1 for a, b in zip(after["position"], before["position"])), (before, after)
    assert after["fitsStatus"], after
    assert after["nearAdd"], after
    assert models.evaluate(FITS) == {"page": 0, "doc": 0, "out": []}
    # The same place opens as it was left; once clean it has nothing to say.
    add.click()
    editor = settings_page(page, f"models/role/fallback/{count + 1}")
    expect(editor.locator("[data-editor-discard]")).to_be_visible()
    editor.locator("[data-editor-discard]").click()
    assert go_back(page) == "models"
    expect(said).to_be_hidden()
    assert server.posts == []

    def lose_reply(route):
        if route.request.method == 'POST':
            route.fulfill(status=503, json={'error': 'Save reply unavailable'})
        else:
            route.fallback()

    add.click()
    editor.locator('[data-model-role-source]').select_option('api:openai')
    _type_model(editor, 'gpt-wanted')
    page.route('**/api/settings', lose_reply)
    editor.locator(ROLE_SAVE).click()
    expect(editor.locator('[data-editor-result]')).to_have_text('Save not confirmed')
    assert go_back(page) == 'models'
    expect(said).to_have_text('Save not confirmed')
    pending = add.evaluate(geometry)
    assert pending['fitsStatus'] and pending['nearAdd'], pending
    assert all(abs(a - b) <= 1 for a, b in zip(pending['position'], before['position'])), (before, pending)
    assert said.evaluate('''node => {
        const range = document.createRange(); range.selectNodeContents(node);
        return range.getClientRects().length === 1;
    }''')
    assert server.posts == []
    page.close()


@pytest.mark.parametrize("different", [False, True], ids=["same-move", "different-remove"])
def test_a_fallback_comparison_distinguishes_a_new_press_from_a_lost_reply(subscription_ui, different):
    from playwright.sync_api import expect

    key = "OUROBOROS_MODEL_FALLBACKS"
    start, moved = "openai::gpt-a, openai::gpt-b, openai::gpt-c", "openai::gpt-b, openai::gpt-a, openai::gpt-c"
    page, server = _page(subscription_ui, **{key: start, "OUROBOROS_MODEL_CONTEXT_WINDOWS": {}})
    stale = server.document()
    models = open_settings(page, "models")
    heads = models.locator("[data-models-fallbacks] [data-entry-id]")
    move = heads.first.locator('[data-fallback-move="1"]')
    expect(move).to_be_enabled()
    first_post, stale_reads = [], []
    keep_stale = True

    def answer(route):
        if route.request.method == "POST" and not first_post:
            first_post.append(route.request.post_data_json)
            server.values[key], server.versions[key] = moved, 1
            route.fulfill(status=503, json={"saved": None, "error": "Save reply unavailable"})
        elif route.request.method == "GET" and first_post and keep_stale:
            stale_reads.append(route)
            route.fulfill(json=stale)
        else:
            server.answer(route)

    page.route(lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query, answer)
    move.click()
    result = models.locator("[data-entry-result]")
    expect(result).to_contain_text("Save not confirmed")
    assert first_post[0][key] == moved and first_post[0]["if_unchanged"][key] == f"{key}#0"
    assert _until(page, lambda: len(stale_reads) >= 2), "writer recovery and overview saw the stale list"
    expect(heads.locator(".ui-row-title")).to_have_text(["gpt-a", "gpt-b", "gpt-c"])
    if different:
        heads.last.locator("[data-fallback-remove]").click()
        dialog = page.locator(".confirm-dialog-backdrop")
        expect(dialog).to_contain_text("gpt-c")
        keep_stale = False
        dialog.get_by_role("button", name="Remove").click()
        expect(result).to_have_text("Changed on another device. Check the fallback list and try again.")
        expect(heads.locator(".ui-row-title")).to_have_text(["gpt-b", "gpt-a", "gpt-c"])
        assert not server.posts
        heads.last.locator("[data-fallback-remove]").click()
        dialog.get_by_role("button", name="Remove").click()
        expect(result).to_contain_text("Removed")
        expect(heads.locator(".ui-row-title")).to_have_text(["gpt-b", "gpt-a"])
        assert [(fields[key], guards[key]) for _, fields, guards in server.posts] == [("openai::gpt-b, openai::gpt-a", f"{key}#1")]
    else:
        keep_stale = False
        move.click()
        expect(result).to_contain_text("Current choice confirmed")
        expect(heads.locator(".ui-row-title")).to_have_text(["gpt-b", "gpt-a", "gpt-c"])
        assert not server.posts
    page.close()


@pytest.mark.parametrize("shrink", [True, False], ids=["remove-first", "slot-occupied"])
def test_a_displaced_fallback_draft_reopens_without_labelling_a_different_model(both_engines_ui, shrink):
    from playwright.sync_api import expect

    page, server = _page(both_engines_ui, width=390)
    models = open_settings(page, "models")
    add = models.locator("[data-fallback-add]")
    status = models.locator("[data-add-status]")
    heads = models.locator("[data-models-fallbacks] [data-entry-id]")
    expect(heads).to_have_count(3)
    add.click()
    editor = settings_page(page, "models/role/fallback/4")
    _type_model(editor, "kept-fallback-draft")
    assert go_back(page) == "models"
    expect(status).to_have_text("Not saved yet")

    if shrink:
        heads.first.locator("[data-fallback-remove]").click()
        page.locator(".confirm-dialog-backdrop").get_by_role("button", name="Remove").click()
        expect(heads).to_have_count(2)
    else:
        key = "OUROBOROS_MODEL_FALLBACKS"
        server.values[key] += ", openai::gpt-from-other-device"
        server.versions[key] = 1
        page.evaluate("window.__ouroWs.emit('open', {previouslyConnected: true})")
        expect(heads).to_have_count(4)
        expect(heads.last.locator(".ui-row-title")).to_have_text("gpt-from-other-device")
        expect(heads.last.locator("[data-entry-open]")).to_have_attribute("aria-disabled", "true")
    assert heads.locator("[data-model-save-state]:visible").count() == 0
    expect(status).to_have_text("Not saved yet")
    expect(add).to_have_text("Open fallback draft")
    add.click()
    expect(editor.locator("[data-model-role-model]")).to_have_value("kept-fallback-draft")
    editor.locator("[data-editor-discard]").click()
    assert go_back(page) == "models"
    expect(status).to_be_hidden()
    expect(add).to_have_text("Add fallback")
    add.click()
    assert top_path(page) == ("models/role/fallback/3" if shrink else "models/role/fallback/5")
    assert len(server.posts) == int(shrink)
    page.close()
