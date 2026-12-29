"""The plain pages of Settings in a browser (docs/DESIGN.md "Settings"; web/modules/settings_ui.js): Permissions and
checks, Your rules, Appearance, Notifications, Voice and calls, Host computer with its Advanced and About.

Each page is opened by its path, at the owner's window (1087 x 740) and at a phone's (320 x 640), dark and light:
nothing scrolls sideways and every strip fits its row or wraps inside it. Then the rows that ask first and the ones
that say two values: raising Access asks and then says the level in force beside the saved one; lowering a Safety
level asks and raising one does not; Your rules keeps the text when the server refuses it; opening to the network
asks, and carries the typed password in the same write only while its open field holds it unsaved, and Undo of the
address never does (both engines); a stored password is shown, replaced and removed like any stored key.

The settings server is this file's own fake, shaped like the server's answer: it keeps a document, answers a write
with its receipt (`changes`: old, new and the installed value's token) and a read with what the server derives
(`_meta.effects`, `_meta.tokens`, `_meta.policy_state`, `_meta.restart_state.running`). The same rows against the real
server are in test_settings_policy_browser.py, test_deployment_policy_ui_browser.py and test_ui_selection_browser.py."""
from __future__ import annotations

import json
from urllib.parse import urlparse

import pytest

from tests import test_live_conversation_browser as calls
from tests import test_subscription_setup_browser as setup_browser
from tests import settings_browser_helpers as helpers
from tests.settings_browser_helpers import commit_row, go_back, open_settings, setting_row, settings_page

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

PAGES = ["permissions", "rules", "appearance", "notifications", "voice", "computer", "computer/advanced", "computer/about"]
SIZES = [(1087, 740), (320, 640)]
EFFECTS = {"OUROBOROS_RUNTIME_MODE": "restart", "OUROBOROS_SERVER_HOST": "restart", "OUROBOROS_MAX_WORKERS": "restart",
           "OUROBOROS_UI_DIR": "restart", "OUROBOROS_TASK_REVIEW_MODE": "next_task",
           "OUROBOROS_REVIEW_MAX_CYCLES": "next_task", "OUROBOROS_SAFETY_MODE": "next_task",
           "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "next_task", "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "now",
           "OUROBOROS_NETWORK_PASSWORD": "now", "OUROBOROS_EXTRA_CA_BUNDLE": "next_task_engine"}


class FakeSettings:
    """The settings document behind a page: reads, writes with their receipt, and the owner endpoints."""

    def __init__(self, ui, **values):
        self.posts = []
        self.refuse = {}  # path -> (status, body): the next write to it is refused
        self.effects = dict(EFFECTS)
        self.versions = {}  # key -> how many times it was written: the token of its installed value
        self.running = {"OUROBOROS_RUNTIME_MODE": "pro", "OUROBOROS_SERVER_HOST": "127.0.0.1"}
        self.values = {
            **{key: value for key, value in ui["settings"].items() if key != "_meta"},
            "OUROBOROS_RUNTIME_MODE": "pro", "OUROBOROS_SAFETY_MODE": "full", "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "light",
            "OUROBOROS_SAFETY_OWNER_RULES": "Never email my clients without asking me first.",
            "OUROBOROS_TASK_REVIEW_MODE": "auto", "OUROBOROS_REVIEW_MAX_CYCLES": "2",
            "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": "false", "OUROBOROS_SERVER_HOST": "127.0.0.1", "OUROBOROS_NETWORK_PASSWORD": "",
            "OUROBOROS_MAX_WORKERS": 10, "OUROBOROS_UI_DIR": "", "OUROBOROS_EXTRA_CA_BUNDLE": "", "OUROBOROS_MODEL_SAFETY": "",
            **values,
        }
        self.setup_contract = ui["settings"]["_meta"]["setup_contract"]

    def document(self):
        values = self.values
        pending = sorted(key for key, value in self.running.items() if str(values.get(key)) != str(value))
        lan = self.running["OUROBOROS_SERVER_HOST"] == "0.0.0.0"
        meta = {
            "setup_contract": self.setup_contract, "effects": self.effects,
            "tokens": {key: self._token(key) for key in values if key != "OUROBOROS_NETWORK_PASSWORD"},
            "bind_host": self.running["OUROBOROS_SERVER_HOST"], "bind_port": 8765,
            "reachability": "lan_reachable" if lan else "loopback_only",
            "recommended_url": "http://192.168.1.20:8765" if lan else "", "warning": "",
            "policy_state": {
                "access": {"configured": values["OUROBOROS_RUNTIME_MODE"], "effective": self.running["OUROBOROS_RUNTIME_MODE"],
                           "current_process": self.running["OUROBOROS_RUNTIME_MODE"],
                           "restart_required": values["OUROBOROS_RUNTIME_MODE"] != self.running["OUROBOROS_RUNTIME_MODE"]},
            },
            "restart_state": {"restart_required": bool(pending), "restart_keys": pending,
                              "running": {key: self.running[key] for key in pending}},
        }
        masked = {**values, "OUROBOROS_NETWORK_PASSWORD": "***set***" if values["OUROBOROS_NETWORK_PASSWORD"] else ""}
        return {**masked, "_meta": meta}

    def _token(self, key):
        return f"{key}#{self.versions.get(key, 0)}"

    def _write(self, changed):
        changes = {}
        for key, value in changed.items():
            if str(self.values.get(key)) == str(value):
                continue
            old, self.values[key] = self.values.get(key), value
            self.versions[key] = self.versions.get(key, 0) + 1
            changes[key] = ({"withheld": "secret"} if key == "OUROBOROS_NETWORK_PASSWORD"
                            else {"old": old, "new": value, "token": self._token(key)})
        return changes

    def answer(self, route):
        request = route.request
        path = urlparse(request.url).path
        if request.method != "POST":
            route.fulfill(content_type="application/json", body=json.dumps(self.document()))
            return
        body = request.post_data_json or {}
        self.posts.append((path, body))
        if path in self.refuse:
            status, refusal = self.refuse.pop(path)
            route.fulfill(status=status, content_type="application/json", body=json.dumps(refusal))
            return
        if path == "/api/settings":
            changes = self._write({key: value for key, value in body.items() if key not in ("if_unchanged", "unset")})
            answer = {"status": "saved", "changes": changes, **({} if changes else {"no_changes": True})}
        elif path == "/api/owner/runtime-mode":
            answer = {"ok": True, "runtime_mode": body["mode"], "changes": self._write({"OUROBOROS_RUNTIME_MODE": body["mode"]})}
        elif path == "/api/owner/safety-mode":
            key = "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE" if body.get("kind") == "consciousness" else "OUROBOROS_SAFETY_MODE"
            answer = {"ok": True, "safety_mode": body["mode"], "changes": self._write({key: body["mode"]})}
        elif path == "/api/owner/safety-rules":
            answer = {"ok": True, "rules": body["rules"], "changes": self._write({"OUROBOROS_SAFETY_OWNER_RULES": body["rules"]})}
        else:  # /api/owner/auto-grant
            value = "true" if body.get("enabled") else "false"
            answer = {"ok": True, "enabled": body.get("enabled"), "changes": self._write({"OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": value})}
        route.fulfill(content_type="application/json", body=json.dumps(answer))

    def writes(self, path):
        return [body for posted, body in self.posts if posted == path]


def _page(ui, width, height, theme="dark", **values):
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 720)
    server = FakeSettings(ui, **values)
    # The page's own routes answer before the fixture's catch-all.
    page.route(lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query, server.answer)
    page.route("**/api/owner/**", server.answer)
    page.route("**/api/desktop/autostart", lambda route: route.fulfill(content_type="application/json", body='{"state": "on"}'))
    page.route("**/api/desktop/background", lambda route: route.fulfill(content_type="application/json", body='{"state": "off"}'))
    page.route("**/api/logs/events**", lambda route: route.fulfill(content_type="application/json", body='{"entries": []}'))
    page.route("**/api/ui/i18n", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        {"language": "en", "english": True, "chosen": False, "languages": [], "revision": 1, "entries": {}})))
    page.goto(ui["url"] + "/#settings")
    page.wait_for_function("() => Boolean(window.__ouroSettings && window.ouroTheme)")
    page.evaluate("theme => window.ouroTheme.set(theme)", theme)
    return page, server


def _settled(page, path):
    """The page at `path` has drawn its body and holds no write in flight."""
    level = settings_page(page, path)
    level.locator(".settings-page-body > *").first.wait_for(state="visible")
    page.wait_for_function("() => !document.querySelector('#page-settings [aria-busy=\"true\"]')")
    return level


_FITS = """level => {
    const wide = (el) => el.scrollWidth - el.clientWidth;
    const out = [...level.querySelectorAll('.ui-segment-group, .settings-choices, .settings-slider, .ui-row-actions')]
        .filter((el) => el.getClientRects().length)
        .filter((el) => { const row = el.closest('.ui-row, .settings-card'); const a = el.getBoundingClientRect();
            const b = row.getBoundingClientRect(); return a.left < b.left - 0.5 || a.right > b.right + 0.5; })
        .map((el) => el.className);
    return { page: wide(level), doc: wide(document.documentElement), out };
}"""
_CAP = "OUROBOROS_REVIEW_MAX_CYCLES"


def _cap_options(page):
    return setting_row(page, _CAP).locator("[data-setting-value]").evaluate_all("nodes => nodes.map((node) => node.dataset.settingValue)")


@pytest.mark.parametrize("width,height", SIZES)
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_every_plain_page_fits_its_window_without_sideways_scroll(subscription_ui, width, height, theme):
    page, server = _page(subscription_ui, width, height, theme, OUROBOROS_RUNTIME_MODE="cyber_pro")
    for path in PAGES:
        open_settings(page, path)
        level = _settled(page, path)
        if path == "permissions":  # a restart waits: the Access row says both values
            page.wait_for_function("() => /Running: Pro/.test(document.querySelector("
                                   "'[data-setting-row=\"OUROBOROS_RUNTIME_MODE\"] [data-setting-meta]')?.textContent || '')")
        fits = level.evaluate(_FITS)
        assert fits == {"page": 0, "doc": 0, "out": []}, f"{path} at {width}x{height} {theme}: {fits}"
        setup_browser.capture(page, f"c2-{path.replace('/', '-')}-{width}x{height}-{theme}")
        if path == "permissions":
            # The review cap stands in the card of what it limits, in sight: this page folds nothing away.
            assert level.locator("details[data-settings-fold]").count() == 0
            assert setting_row(page, _CAP).evaluate(
                "row => [row.closest('.settings-card').querySelector('.settings-card-title').textContent,"
                " Boolean(row.closest('details'))]") == ["Who checks its results", False]
            assert _cap_options(page) == ["1", "2", "3", "5", "unlimited"]
            level.evaluate("level => { level.scrollTop = level.scrollHeight; }")
            setup_browser.capture(page, f"c2-permissions-end-{width}x{height}-{theme}")
            # A stored cap its strip does not offer is one more option, chosen: six options, the strip's widest form,
            # still fit the row when the page is opened again.
            server.values[_CAP] = "40"
            open_settings(page, "rules")
            open_settings(page, "permissions")
            level = _settled(page, "permissions")
            setting_row(page, _CAP).locator('[data-setting-value="40"][aria-pressed="true"]').wait_for(state="visible")
            assert _cap_options(page) == ["1", "2", "3", "5", "40", "unlimited"]
            fits = level.evaluate(_FITS)
            assert fits == {"page": 0, "doc": 0, "out": []}, f"permissions with a stored 40 at {width}x{height} {theme}: {fits}"
            level.evaluate("level => { level.scrollTop = level.scrollHeight; }")
            setup_browser.capture(page, f"c2-permissions-end-stored-40-{width}x{height}-{theme}")


@pytest.mark.parametrize("width,height,theme", [(1280, 800, "dark"), (390, 844, "light")])
def test_reset_request_and_successor_receipt_are_shown_separately(subscription_ui, width, height, theme):
    from playwright.sync_api import expect

    page, _ = _page(subscription_ui, width, height, theme)
    posts = []
    unexpected = []
    outcome = {"status": "none"}
    notes = "/Users/example/Ouroboros/data/projects/.before-reset-20261119-0123abcd"  # an invented data folder
    accepted_reset = "reset-4f2a1c"  # the durable write's own identity for the Reset this page asked for

    def receipt(route):  # display only; this test never resets even the disposable server
        request = route.request
        url = urlparse(request.url)
        address = (request.method, url.path)
        if address == ("GET", "/api/reset") and not url.query and request.post_data is None:
            route.fulfill(json=outcome)
        elif address == ("POST", "/api/reset/v1") and not url.query:
            posts.append((*address, request.post_data))
            # The acknowledgement names the Reset it accepted; a display fixture, not the held-boot integration.
            route.fulfill(json={"status": "requested", "restarting": True, "reset_id": accepted_reset})
        elif url.path.startswith("/api/reset") or request.method not in ("GET", "HEAD"):
            unexpected.append(address)
            route.abort()
        else:
            route.fallback()

    def announced():
        """The shell's own signal for the page on screen — the window seen again, a reconnect — and its read."""
        return page.expect_response(lambda response: urlparse(response.url).path == "/api/reset"
                                    and response.request.method == "GET")

    def reset_line():
        return setting_row(page, "computer:reset").locator("[data-setting-result]").text_content() or ""

    def fits(locator):  # inside the window, nothing cut or scrolled sideways
        box = locator.bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= width + 0.5, box
        assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")

    # Catch all writes and every reset path, including an unexpected version or method.
    page.route("**/*", receipt)
    open_settings(page, "computer/about")
    about = _settled(page, "computer/about")
    about.locator("[data-settings-fold] > summary").click()
    expect(setting_row(page, "computer:reset")).to_contain_text(
        "Earlier Project notes are set aside. Code and working folders stay.")
    reset = about.locator("[data-reset-all]")
    reset.click()
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    expect(dialog).to_contain_text("Some diagnostic logs may remain.")
    # What happens to earlier Project notes is said before anything is deleted, in plain words.
    expect(dialog).to_contain_text("Earlier Project notes (knowledge, workpads and journals) are set aside in a separate "
                                   "folder inside the data folder. New Projects start empty, even with the same name.")
    expect(dialog).to_contain_text("Your code repository, working folders and the files you opened from chat are not touched.")
    expect(dialog).to_contain_text("Ouroboros restarts first: nothing is cleared until its running work has stopped.")
    fits(dialog)
    setup_browser.capture(page, f"reset-confirmation-{width}x{height}-{theme}")
    dialog.get_by_role("button", name="Cancel").click()
    assert posts == []
    assert unexpected == []
    reset.click()
    dialog.get_by_role("button", name="Delete and restart").click()
    # The answer to the request is a restart request, never a deletion; the page names its confirmation.
    expect(dialog).to_contain_text("Reset requested")
    expect(dialog).to_contain_text("Nothing is cleared until its work has stopped")
    assert [(method, path, json.loads(body)) for method, path, body in posts] == [
        ("POST", "/api/reset/v1", {"confirm": "reset_all_data:v1"})]
    dialog.get_by_role("button", name="OK").click()
    expect(about).to_contain_text("Reset requested. Waiting for restart.")
    expect(about).not_to_contain_text("Reset complete.")
    # The page the owner asked from stays open: the shell announces it again when the window is seen again, and only
    # an answer naming the Reset this page accepted may fill its row.
    assert page.evaluate("() => !document.hidden"), "the announce needs the window on screen"
    outcome = {"status": "interrupted", "error": "processes_unconfirmed:1", "deleted": [], "reset_id": "another-reset"}
    with announced():
        page.evaluate("() => document.dispatchEvent(new Event('visibilitychange'))")
    landed = reset_line()
    assert "Reset requested. Waiting for restart." in landed, landed
    assert "interrupted" not in landed, landed
    # An answer naming this Reset fills its row: no second click, no navigation.
    outcome = {"status": "complete", "deleted": ["memory"], "retained_logs": ["agent_stdout.log"],
               "projects_set_aside": "projects/.before-reset-20261119-0123abcd", "projects_set_aside_path": notes,
               "reset_id": accepted_reset}
    with announced():
        page.evaluate("() => document.dispatchEvent(new Event('visibilitychange'))")
    expect(about).to_contain_text("Reset complete. Earlier Project notes are in this folder:")
    expect(setting_row(page, "computer:reset").locator("[data-setting-result] details")).to_contain_text("Removed: memory")
    # An ordinary open of the page reads that same receipt, bound to no acceptance of its own.
    open_settings(page, "computer")
    open_settings(page, "computer/about")
    about = _settled(page, "computer/about")
    about.locator("[data-settings-fold] > summary").click()
    # One short line; what was removed and kept waits behind Details.
    expect(about).to_contain_text("Reset complete. Earlier Project notes are in this folder:")
    behind = setting_row(page, "computer:reset").locator("[data-setting-result] details")
    expect(behind).to_contain_text("Removed: memory")
    expect(behind).to_contain_text("Kept for diagnostics: agent_stdout.log")
    # The folder is a dot folder, hidden in a file manager: its whole path is on the page as text to select and copy.
    shown = about.locator("[data-reset-notes-path]")
    expect(shown).to_have_text(notes)
    expect(shown).to_be_visible()
    fits(shown)
    setup_browser.capture(page, f"reset-result-{width}x{height}-{theme}")
    assert shown.evaluate("""node => {
        const selection = window.getSelection();
        selection.selectAllChildren(node);
        return [selection.toString(), getComputedStyle(node).userSelect, getComputedStyle(node).webkitUserSelect];
    }""")[0] == notes
    assert "none" not in shown.evaluate("node => [getComputedStyle(node).userSelect, getComputedStyle(node).webkitUserSelect]")
    assert shown.evaluate("node => node.scrollWidth <= node.clientWidth"), "a long path wraps inside its block"
    assert unexpected == []
    assert len(posts) == 1  # Reading the successor receipt did not resend the request.


def test_raising_access_asks_first_and_then_says_both_values(subscription_ui):
    page, server = _page(subscription_ui, 1087, 740)
    open_settings(page, "permissions")
    _settled(page, "permissions")
    row = setting_row(page, "OUROBOROS_RUNTIME_MODE")
    assert row.locator('[role="radio"][aria-checked="true"]').inner_text().startswith("Pro")
    assert row.locator("[data-setting-meta]").inner_text() == "How far it reaches into its own code and this computer."

    # Lowering Access asks nothing and writes at once; a restart row says no "was" (its meta says both values).
    assert commit_row(page, "OUROBOROS_RUNTIME_MODE", "advanced") == "Saved · applies after restart"
    page.wait_for_function("() => /Running: Pro · after restart: Advanced/.test(document.querySelector("
                           "'[data-setting-row=\"OUROBOROS_RUNTIME_MODE\"] [data-setting-meta]').textContent)")
    assert server.writes("/api/owner/runtime-mode") == [{"mode": "advanced"}]
    assert [mark for mark in row.locator("[data-setting-mark]").all_inner_texts() if mark] == ["After restart", "Now"]

    # Raising it asks first; declined, nothing is sent.
    row.locator('[data-setting-value="cyber_pro"]').click()
    dialog = page.locator("dialog[open], .confirm-dialog").last
    dialog.wait_for(state="visible")
    assert "Raise Access from Advanced to Cyber Pro" in dialog.inner_text()
    dialog.get_by_role("button", name="Cancel").click()
    dialog.wait_for(state="hidden")
    assert len(server.writes("/api/owner/runtime-mode")) == 1
    row.locator('[data-setting-value="cyber_pro"]').click()
    dialog = page.locator("dialog[open], .confirm-dialog").last
    dialog.get_by_role("button", name="Raise Access").click()
    page.wait_for_function("() => /Running: Pro · after restart: Cyber Pro/.test(document.querySelector("
                           "'[data-setting-row=\"OUROBOROS_RUNTIME_MODE\"] [data-setting-meta]').textContent)")
    assert server.writes("/api/owner/runtime-mode")[-1] == {"mode": "cyber_pro"}
    assert row.locator("[data-setting-result]").inner_text() == "Saved · applies after restart"
    assert row.locator("[data-setting-undo]").count() == 0, "Access is undone by choosing again, which may ask"
    setup_browser.capture(page, "c2-permissions-restart-waits-1087x740-dark")


def test_lowering_a_safety_level_asks_and_raising_does_not(subscription_ui):
    from playwright.sync_api import expect

    page, server = _page(subscription_ui, 1087, 740)
    open_settings(page, "permissions")
    _settled(page, "permissions")
    row = setting_row(page, "OUROBOROS_SAFETY_MODE")
    assert row.locator(".ui-segment").all_inner_texts() == ["Off", "Outgoing", "+ Commands"]
    assert row.locator("[data-setting-meta]").inner_text() == "Also checks selected commands and edits, including some hooks, skill files and agent instructions. Routine reads, test runs and ordinary edits in your workspace or home usually need no model check. It does not inspect files a command loads or restrict program access."
    waiting = []

    def hold_safety(route):
        waiting.append(route)
        page.evaluate("window.safetyWriteHeld = true")

    page.route("**/api/owner/safety-mode", hold_safety)
    row.locator('[data-setting-value="light"]').click()
    dialog = page.locator("dialog[open], .confirm-dialog").last
    dialog.wait_for(state="visible")
    assert "from + Commands to Outgoing" in dialog.inner_text()
    dialog.get_by_role("button", name="Lower the level").click()
    page.wait_for_function("() => document.querySelector('[data-setting-row=\"OUROBOROS_SAFETY_MODE\"] "
                           "[data-setting-value=\"light\"]').getAttribute('aria-pressed') === 'true'")
    page.wait_for_function("window.safetyWriteHeld === true")
    # The selected option is optimistic; a held answer has no saved result yet.
    expect(row.locator("[data-setting-result]")).to_have_text("")
    page.unroute("**/api/owner/safety-mode", hold_safety)
    server.answer(waiting.pop())
    expect(row.locator("[data-setting-result]")).to_have_text("Saved · applies to new tasks · was + Commands")
    assert server.writes("/api/owner/safety-mode") == [{"mode": "light"}]
    # Raising the other level asks nothing.
    assert commit_row(page, "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "full") == "Saved · applies to new tasks · was Outgoing"
    assert server.writes("/api/owner/safety-mode")[-1] == {"mode": "full", "kind": "consciousness"}
    assert not page.locator("dialog[open]").count()


def test_your_rules_saves_by_its_own_button_and_keeps_the_text_the_server_refused(subscription_ui):
    page, server = _page(subscription_ui, 1087, 740)
    level = open_settings(page, "rules")
    field = level.locator("#settings-rules")
    page.wait_for_function("() => document.querySelector('#settings-rules').value.startsWith('Never email')")
    typed = "Never email my clients.\nAlways ask before spending more than $20."
    server.refuse["/api/owner/safety-rules"] = (400, {"error": "Rules are limited to 64,000 bytes.", "saved": False})
    field.fill(typed)
    level.locator("[data-editor-save]").click()
    result = level.locator("[data-editor-result]")
    page.wait_for_function("() => /Not saved/.test(document.querySelector('[data-editor-result]').textContent)")
    assert result.inner_text() == "Not saved. Rules are limited to 64,000 bytes."
    assert field.input_value() == typed, "a refusal keeps the text in the field"
    level.locator("[data-editor-save]").click()
    page.wait_for_function("() => /^Saved/.test(document.querySelector('[data-editor-result]').textContent)")
    assert result.inner_text() == "Saved · applies from the next task or turn"
    assert server.writes("/api/owner/safety-rules")[-1] == {"rules": typed}
    assert "Running work keeps the text it started with." in level.inner_text()


_HOST, _PASSWORD = "OUROBOROS_SERVER_HOST", "OUROBOROS_NETWORK_PASSWORD"


@pytest.fixture(params=["chromium", "webkit"])
def engine_ui(request, monkeypatch):
    """The page in both engines: each has its own order of a press, the focus it takes and the field's `change`."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    return ui


def _type_password_then_press_my_network(page, text):
    """Type `text` on Add, press My network and answer the question that stands open then. The password saves by itself as
    its field is left, by that press or by the question taking the focus: a test waits for the answer to that save."""
    password = setting_row(page, _PASSWORD)
    password.locator("[data-secret-open]").click()
    password.locator("[data-setting-control]").type(text)
    setting_row(page, _HOST).locator('[data-setting-value="0.0.0.0"]').click()
    dialog = page.locator("dialog[open], .confirm-dialog").last
    dialog.wait_for(state="visible")
    return dialog


def test_opening_to_the_network_asks_and_does_not_send_a_saved_password_again(engine_ui):
    from playwright.sync_api import expect

    page, server = _page(engine_ui, 1087, 740)
    level = open_settings(page, "computer")
    _settled(page, "computer")
    row, password = setting_row(page, _HOST), setting_row(page, _PASSWORD)
    assert row.locator(".ui-segment").all_inner_texts() == ["Only here", "My network"]
    assert not level.locator('[data-setting-row="computer:address"]').is_visible(), "no address while only this computer reaches it"
    assert password.locator("[data-secret-open]").inner_text() == "Add", "no password is set: its field opens on Add"
    dialog = _type_password_then_press_my_network(page, "correct horse battery")
    assert "Other devices on your network will reach Ouroboros with the network password" in dialog.inner_text()
    # Saved while the question stands: the text has left its field.
    expect(password.locator("[data-setting-result]")).to_have_text("Saved")
    expect(password.locator("[data-secret-field]")).to_be_hidden()
    dialog.get_by_role("button", name="Open to the network").click()
    page.wait_for_function("() => /Running: Only here · after restart: My network/.test(document.querySelector("
                           "'[data-setting-row=\"OUROBOROS_SERVER_HOST\"] [data-setting-meta]').textContent)")
    assert server.writes("/api/settings") == [{_PASSWORD: "correct horse battery"}, {_HOST: "0.0.0.0"}], \
        "a saved password is not sent again with the address"
    assert server.values[_PASSWORD] == "correct horse battery"
    assert row.locator("[data-setting-result]").inner_text() == "Saved · applies after restart · Undo"
    # A secret says it is saved and nothing of its value; it offers no Undo.
    assert password.locator("[data-setting-result]").inner_text() == "Saved"
    assert password.locator("[data-secret-state]").inner_text() == "Saved"
    assert password.locator("[data-setting-undo]").count() == 0
    setup_browser.capture(page, f"c2-computer-restart-waits-1087x740-dark-{engine_ui['engine']}")
    # Undo puts the address back with the token of the value this write installed.
    row.locator("[data-setting-undo]").click()
    page.wait_for_function("() => document.querySelector('[data-setting-row=\"OUROBOROS_SERVER_HOST\"] "
                           "[data-setting-meta]').textContent === 'Only this computer.'")
    assert server.writes("/api/settings")[-1] == {_HOST: "127.0.0.1", "if_unchanged": {_HOST: "OUROBOROS_SERVER_HOST#1"}}


def test_opening_to_the_network_carries_a_password_only_while_its_open_field_holds_it_unsaved(engine_ui):
    from playwright.sync_api import expect

    page, server = _page(engine_ui, 1087, 740)
    open_settings(page, "computer")
    _settled(page, "computer")
    row, password = setting_row(page, _HOST), setting_row(page, _PASSWORD)
    field, said = password.locator("[data-setting-control]"), password.locator("[data-setting-result]")
    # Its own save is refused: the text stays in the open field, and the opening carries it.
    server.refuse["/api/settings"] = (400, {"error": "The file is locked.", "saved": False})
    dialog = _type_password_then_press_my_network(page, "correct horse battery")
    expect(said).to_have_text("Not saved. The file is locked.")
    expect(field).to_be_visible()
    expect(field).to_have_value("correct horse battery")
    dialog.get_by_role("button", name="Open to the network").click()
    expect(row.locator("[data-setting-result]")).to_have_text("Saved · applies after restart · Undo")
    # That one write saved the password too: its row says so, and the text leaves the field with no write more.
    expect(said).to_have_text("Saved")
    expect(field).to_be_hidden()
    expect(field).to_have_value("")
    expect(password.locator("[data-secret-state]")).to_have_text("Saved")
    assert password.locator("[data-setting-undo]").count() == 0
    typed = {_PASSWORD: "correct horse battery"}
    assert server.values[_PASSWORD] == typed[_PASSWORD]
    assert server.writes("/api/settings") == [typed, {_HOST: "0.0.0.0", **typed}]
    # Another device closes the network and removes the password while the page is away. Opened again, it holds nothing of
    # the old text, and the address goes alone: the server answers with its own condition.
    open_settings(page, "rules")
    server.values.update({_HOST: "127.0.0.1", _PASSWORD: ""})
    open_settings(page, "computer")
    _settled(page, "computer")
    expect(password.locator("[data-secret-open]")).to_have_text("Add")
    password.locator("[data-secret-open]").click()
    expect(field).to_be_visible()
    expect(field).to_have_value("")
    needs = "Setting a non-localhost Server Bind Host through the web UI requires a Network Password in the same save."
    server.refuse["/api/settings"] = (400, {"error": needs, "saved": False})
    row.locator('[data-setting-value="0.0.0.0"]').click()
    page.locator("dialog[open], .confirm-dialog").last.get_by_role("button", name="Open to the network").click()
    expect(row.locator("[data-setting-result]")).to_have_text(f"Not saved. {needs}")
    assert server.writes("/api/settings")[2:] == [{_HOST: "0.0.0.0"}]


def test_undo_of_the_address_leaves_a_refused_network_password_in_its_field(engine_ui):
    from playwright.sync_api import expect

    page, server = _page(engine_ui, 1087, 740, **{_HOST: "0.0.0.0", _PASSWORD: "correct horse battery"})
    server.running[_HOST] = "0.0.0.0"
    open_settings(page, "computer")
    _settled(page, "computer")
    row, password = setting_row(page, _HOST), setting_row(page, _PASSWORD)
    password.locator("[data-secret-open]").click()
    server.refuse["/api/settings"] = (400, {"error": "The file is locked.", "saved": False})
    assert commit_row(page, _PASSWORD, "battery staple") == "Not saved. The file is locked."
    assert commit_row(page, _HOST, "127.0.0.1").endswith("Undo"), "closing asks nothing"
    row.locator("[data-setting-undo]").click()
    expect(row.locator('[data-setting-value="0.0.0.0"]')).to_have_attribute("aria-pressed", "true")
    _settled(page, "computer")
    assert server.writes("/api/settings")[1:] == [
        {_HOST: "127.0.0.1"}, {_HOST: "0.0.0.0", "if_unchanged": {_HOST: "OUROBOROS_SERVER_HOST#1"}}], "the address alone"
    assert server.values[_PASSWORD] == "correct horse battery"
    expect(password.locator("[data-setting-control]")).to_be_visible()
    expect(password.locator("[data-setting-control]")).to_have_value("battery staple")
    expect(password.locator("[data-setting-result]")).to_have_text("Not saved. The file is locked.")


_AGAIN = "() => window.dispatchEvent(new CustomEvent('ouro:settings-page-shown', { detail: { path: 'computer' } }))"
_KEPT = "() => [window.__copy.isConnected, document.activeElement === window.__copy]"


def test_the_address_keeps_its_focused_copy_link_through_a_reread_that_changes_nothing(subscription_ui):
    """Host computer reached on the network, keyboard focus on Copy link: the page shown again rereads the settings.
    A reread that fails, or answers the same address, leaves the button where it is and focused; another address is
    drawn, and Copy link carries it."""
    page, server = _page(subscription_ui, 1087, 740)
    server.running["OUROBOROS_SERVER_HOST"] = "0.0.0.0"
    server.values["OUROBOROS_SERVER_HOST"] = "0.0.0.0"
    level = open_settings(page, "computer")
    _settled(page, "computer")
    copy = level.locator("[data-copy-lan-url]")
    copy.wait_for(state="visible")
    assert copy.get_attribute("data-copy-lan-url") == "http://192.168.1.20:8765"
    page.evaluate("() => { window.__copy = document.querySelector('#page-settings [data-copy-lan-url]'); window.__copy.focus(); }")
    assert page.evaluate(_KEPT) == [True, True], "the focus prerequisite"

    def reread(response):
        return urlparse(response.url).path == "/api/settings" and response.request.method == "GET"

    # (a) The page's reread fails: it keeps the document it shows, and the focused button with it.
    page.route(lambda url: urlparse(url).path == "/api/settings" and not urlparse(url).query,
               lambda route: route.fulfill(status=500, content_type="application/json", body='{"error": "offline"}'), times=1)
    with page.expect_response(lambda response: reread(response) and response.status == 500):
        page.evaluate(_AGAIN)
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    assert page.evaluate(_KEPT) == [True, True], "a failed reread keeps the focused Copy link"
    # (b) The reread answers the same address: nothing it shows changes, so nothing is drawn again.
    with page.expect_response(lambda response: reread(response) and response.status == 200):
        page.evaluate(_AGAIN)
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    assert page.evaluate(_KEPT) == [True, True], "a reread with the same address keeps the focused Copy link"
    # (c) Another address: the painter still paints, the link and Copy link carry it.
    document = server.document
    server.document = lambda: {**document(), "_meta": {**document()["_meta"], "recommended_url": "http://192.168.1.21:8765"}}
    with page.expect_response(lambda response: reread(response) and response.status == 200):
        page.evaluate(_AGAIN)
    page.wait_for_function("() => document.querySelector('#page-settings [data-copy-lan-url]')?.dataset.copyLanUrl === 'http://192.168.1.21:8765'")
    assert level.locator("[data-lan-address] a").get_attribute("href") == "http://192.168.1.21:8765"
    page.close()


def test_a_stored_network_password_is_shown_replaced_and_removed_like_a_stored_key(subscription_ui):
    page, server = _page(subscription_ui, 1087, 740, OUROBOROS_NETWORK_PASSWORD="old horse")
    revealed = []

    def reveal(route):
        body = route.request.post_data_json or {}
        revealed.append(body)
        route.fulfill(content_type="application/json", body=json.dumps({"value": server.values[body["key"]]}))

    page.route("**/api/settings/secret", reveal)
    open_settings(page, "computer")
    _settled(page, "computer")
    password = setting_row(page, "OUROBOROS_NETWORK_PASSWORD")
    opener, show, remove = (password.locator(hook) for hook in ("[data-secret-open]", "[data-secret-show]", "[data-secret-remove]"))
    page.wait_for_function("() => document.querySelector('[data-setting-row=\"OUROBOROS_NETWORK_PASSWORD\"] "
                           "[data-secret-state]')?.textContent === 'Saved'")
    assert opener.inner_text() == "Replace" and not show.is_visible(), "at rest the row says only that one is saved"
    # Replace opens its field: Show and Remove stand beside it; Show reads the stored value on the press.
    opener.click()
    assert show.is_visible() and remove.is_visible()
    show.click()
    shown = password.locator(".settings-secret-value")
    shown.wait_for(state="visible")
    assert shown.inner_text() == "old horse" and revealed == [{"key": "OUROBOROS_NETWORK_PASSWORD"}]
    setup_browser.capture(page, "c2-computer-password-shown-1087x740-dark")
    # A typed new one replaces it: Saved alone, no Undo, and the field is put away.
    show.click()
    assert commit_row(page, "OUROBOROS_NETWORK_PASSWORD", "new horse") == "Saved"
    assert server.values["OUROBOROS_NETWORK_PASSWORD"] == "new horse"
    assert password.locator("[data-setting-undo]").count() == 0
    password.locator("[data-secret-field]").wait_for(state="hidden")
    # Remove asks first. Still open to the network, the server refuses: its sentence is the row's line.
    refusal = "Cannot clear Network Password while the running server is still bound to a non-localhost interface."
    server.refuse["/api/settings"] = (400, {"error": refusal, "saved": False})
    opener.click()
    remove.click()
    dialog = page.locator("dialog[open], .confirm-dialog").last
    dialog.wait_for(state="visible")
    assert "Remove Password?" in dialog.inner_text()
    dialog.get_by_role("button", name="Remove").click()
    page.wait_for_function("() => /^Not saved/.test(document.querySelector('[data-setting-row=\"OUROBOROS_NETWORK_PASSWORD\"] "
                           "[data-setting-result]').textContent)")
    assert password.locator("[data-setting-result]").inner_text() == f"Not saved. {refusal}"
    assert server.values["OUROBOROS_NETWORK_PASSWORD"] == "new horse"
    # Accepted, it is cleared through the row's own write, and the row offers Add.
    remove.click()
    page.locator("dialog[open], .confirm-dialog").last.get_by_role("button", name="Remove").click()
    page.wait_for_function("() => document.querySelector('[data-setting-row=\"OUROBOROS_NETWORK_PASSWORD\"] "
                           "[data-secret-open]').textContent === 'Add'")
    assert server.writes("/api/settings")[-2:] == [{"OUROBOROS_NETWORK_PASSWORD": ""}] * 2
    assert server.values["OUROBOROS_NETWORK_PASSWORD"] == ""
    assert password.locator("[data-setting-result]").inner_text() == "Saved"
    assert not remove.is_visible()


def test_voice_and_calls_says_the_saved_choices_and_opens_the_form_of_the_skill_that_registered_a_call(subscription_ui, monkeypatch):
    """No setting lives on this page. The skill is the bundled Calls skill as its own tests stand it up: its real
    registration (the conversation it contributes, the settings section "Calls (beta)") and its real page module."""
    page, _posts = calls.open_call_ui(subscription_ui, monkeypatch, width=1087, scheme="dark")
    writes = []
    page.on("request", lambda request: request.method == "POST" and writes.append(request.url))
    level = open_settings(page, "voice")
    door = level.locator('[data-setting-row="voice:skill:live_conversation"]')
    door.wait_for(state="visible")  # drawn once the skills were read: a skill with a form gets a door
    assert level.locator("[data-setting-row]").evaluate_all("rows => rows.map((row) => row.dataset.settingRow)") == \
        ["voice:dictation", "voice:read-aloud", "voice:skill:live_conversation"]
    assert level.locator("input, select, textarea, [role='switch']").count() == 0
    dictation = setting_row(page, "voice:dictation")
    assert dictation.locator("[data-setting-meta]").inner_text() == "Chosen at the message field: +, then Add dictation."
    assert dictation.locator('[data-fact="voice:dictation"]').inner_text() == "Whisper", "the engine saved in the preferences"
    assert setting_row(page, "voice:read-aloud").locator("[data-setting-meta]").inner_text().startswith("Chosen in a reply")
    assert door.locator(".ui-row-title").inner_text() == "Calls (beta)", "the door is named by the form's own title"
    setup_browser.capture(page, "c2-voice-with-calls-1087x740-dark")
    door.click()
    # The skill's form is a page of Extensions (over Skills): the door leaves Settings, and its Back leads to Settings,
    # to the page the door stood on (DESIGN "Settings").
    opened = settings_page(page, "skill/live_conversation")
    opened.wait_for(state="visible")
    assert page.locator("#page-skills > .app-page-header [data-shell-back]").get_attribute("aria-label") == "Back to Settings › Voice and calls"
    assert page.locator("#page-skills [data-extensions-lead-name]").inner_text().strip() == "Calls (beta)"
    form = opened.locator('[data-extension-settings-form][data-skill="live_conversation"]')
    form.wait_for(state="visible")
    assert form.locator('[name="enabled"]').count() == 1 and form.locator('button[type="submit"]').count() == 1
    setup_browser.capture(page, "c2-voice-calls-form-1087x740-dark")
    assert go_back(page) == "voice"
    assert not [url for url in writes if "/api/settings" in url or "/api/owner/" in url or "/config" in url], writes


def test_the_shared_helper_settles_a_save_that_says_the_same_words_and_presses_a_switch_by_its_track(subscription_ui):
    """tests/settings_browser_helpers.py `commit_row`. Two Access saves both say "Saved · applies after restart": the
    second settles because the row was seen busy, not because its words changed; and an old line alone, with no write,
    is no sign. A switch is pressed on its track: its input lies under it."""
    page, server = _page(subscription_ui, 1087, 740, OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS="true")
    server.effects["OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"] = "next_task"  # a delayed switch says a line; one that acts now is quiet
    open_settings(page, "permissions")
    _settled(page, "permissions")
    assert commit_row(page, "OUROBOROS_RUNTIME_MODE", "advanced") == "Saved · applies after restart"
    assert commit_row(page, "OUROBOROS_RUNTIME_MODE", "light") == "Saved · applies after restart"
    assert server.writes("/api/owner/runtime-mode") == [{"mode": "advanced"}, {"mode": "light"}]
    # The watch alone, with nothing pressed: the old line is still there and is not taken for a new save.
    page.evaluate(helpers._WATCH_ROW, "OUROBOROS_RUNTIME_MODE")
    page.wait_for_timeout(300)
    assert setting_row(page, "OUROBOROS_RUNTIME_MODE").locator("[data-setting-result]").inner_text() == "Saved · applies after restart"
    assert page.evaluate("() => window.__ouroRowWatch.seen.moved") is False
    # The switch: Playwright cannot press the input (the track lies over it); the helper presses the track.
    box = setting_row(page, "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS").locator("[data-setting-control]")
    assert box.is_checked()
    with pytest.raises(Exception, match="intercepts pointer events"):
        box.click(timeout=1_500)
    assert commit_row(page, "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", False) == "Saved · applies to new tasks"
    assert not box.is_checked() and server.writes("/api/owner/auto-grant") == [{"enabled": False}]
