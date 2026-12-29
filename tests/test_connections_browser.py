"""What Ouroboros is connected to, on the real app in both engines (docs/DESIGN.md §10 "A section with pages";
web/modules/extensions_sheet.js, service_page.js): the sheet's columns beside Settings' list and its one column on a phone;
a server that stopped mended with the keyboard alone, from the gear and back to the chat; two broken servers of one service,
one mended; a whole service switched off with the window closed at once; a sign-in that was refused, in its row, with the
rest of the sheet in use; a chat switched off and put back; where the word of what can be undone stands. Which parts make one
service: web/tests/connections.test.js; what each press asks of the host: web/tests/extensions_sheet.test.js,
service_page.test.js and service_switch.test.js."""
from __future__ import annotations

import json
from copy import deepcopy
from urllib.parse import urlsplit

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._shell_navigation import close_place, rest
from tests._skills_page_harness import open_rows
from tests.settings_browser_helpers import HOME, SETTINGS, settings_page, top_path
from tests.settings_section_helpers import EXTENSIONS_ROW, header_back, press_nav

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

SIZES = [(1440, 900), (1100, 800), (390, 844), (320, 568)]
LINE = "[data-connection-line]"
STOPPED = {"ok": False, "error": "connect timed out after 30 s"}


@pytest.fixture(params=["chromium", "webkit"])
def both_engines_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return {"engine": request.param, **request.getfixturevalue("subscription_ui")}


def _skill(name, title, **more):
    return dict(name=name, title=title, description=f"{title}.", enabled=True, loaded=True, live_loaded=True, type="extension",
                review_status="clean", review_gate={"executable_review": True}, source="self_authored", **more)


def _server(key, name, **more):
    return dict(id=key, name=name, enabled=True, transport="streamable_http", url=f"https://{key}.example.test/mcp", **more)


def _connector(skill, label):
    return dict(connector=skill, contribution_id="place", label=label, destination=f"vendor:{label}", connect_mode="any",
                facts=["any_message", "direct_message"], readiness={"text": "Connector on", "tone": "ok"})


def _place(key, skill, label, circle=None, state="active"):
    return dict(place_id=key, connector=skill, contribution_id="place", provider=skill, label=label, state=state, revision=1,
                wakes=["mention"], notes=[], circle={"circle_id": circle} if circle else None)


class Host:
    """The invented host behind the page: its reads, and the writes the pages make, each kept in ``did``."""

    def __init__(self):
        self.did, self.held, self.revision = [], [], 1
        self.skills = [_skill("slack_bot", "Slack bot", connects=["Slack"]), _skill("telegram_bot", "Telegram bot", connects=["Telegram"]),
                       _skill("mail", "Mail tools", connects=["Mail"]), _skill("screen", "This computer", destination="host",
                                                                            catalog_pitch="Screen and keyboard"),
                       *[_skill(f"skill_{n}", f"Skill {n}") for n in range(4)], {**_skill("weather", "Weather"), "enabled": False, "source": "ouroboroshub",
                                                                                 "removal": "uninstall", "payload_root": "skills/ouroboroshub/weather",
                                                                                 "install": {"source": {"id": "hub", "name": "Hub", "kind": "hub"}}}]
        self.servers = [_server("slack", "Slack · the team's workspace", destination="vendor:Slack"), _server("jira", "Jira and Confluence"),
                        _server("datadog", "Datadog · demo team · read only"),
                        *[_server(f"server_{n}", f"Server {n}") for n in range(5)], {**_server("wiki", "Old wiki"), "enabled": False}]
        self.rows = {entry["id"]: dict(id=entry["id"], name=entry["name"], enabled=entry["enabled"], tool_count=11, tools=[],
                                       listed_at="2026-12-28T10:00:00Z", latest_attempt={"ok": True, "error": ""}) for entry in self.servers}
        self.rows["slack"]["latest_attempt"] = dict(STOPPED)
        self.connectors = [_connector("slack_bot", "Slack"), _connector("telegram_bot", "Telegram"), _connector("mail", "Mail")]
        self.circles = [{"circle_id": "home", "name": "Home"}, {"circle_id": "team", "name": "Team"}]
        self.places = [_place("s1", "slack_bot", "Releases", "team"), *[_place(f"t{n}", "telegram_bot", f"Chat number {n}", "home" if n < 4 else "team")
                                                                      for n in range(9)]]
        self.sign_in = {"ok": False, "reason": "access_denied"}

    def _token(self):
        return f"list@{self.revision}"

    def _write_servers(self, body):
        self.did.append(["servers", {entry["id"]: entry["enabled"] for entry in body["MCP_SERVERS"]}])
        assert body["if_unchanged"] == {"MCP_SERVERS": self._token()}, body["if_unchanged"]
        self.servers, self.revision = body["MCP_SERVERS"], self.revision + 1
        for entry in self.servers:
            self.rows[entry["id"]]["enabled"] = entry["enabled"]
        return {"ok": True, "status": "saved", "changes": {"MCP_SERVERS": {"withheld": "structure", "token": self._token()}}}

    def answer(self, route):
        request, path = route.request, urlsplit(route.request.url).path
        body = (request.post_data_json or {}) if request.method == "POST" else None
        parts = path.removeprefix("/api/").split("/")
        if path == "/api/settings":
            if body is not None and "MCP_SERVERS" not in body:
                return route.fallback()
            return self._say(route, self._write_servers(body) if body is not None else {
                "MCP_ENABLED": True, "MCP_SERVERS": self.servers, "_meta": {"tokens": {"MCP_SERVERS": self._token()}, "effects": {"MCP_SERVERS": "now"}}})
        if path == "/api/mcp/status":
            return self._say(route, {"enabled": True, "sdk_available": True, "server_list_token": self._token(), "servers": list(self.rows.values())})
        if path == "/api/mcp/refresh":
            self.did.append(["ask", body["server_id"]])
            self.rows[body["server_id"]].update(latest_attempt={"ok": True, "error": ""}, listed_at="2026-12-28T12:00:00Z")
            return self._say(route, {"ok": True, "complete": True, "published": True, "server_id": body["server_id"], "tool_count": 11})
        if path == "/api/extensions":
            return self._say(route, {"skills": self.skills, "live": {}})
        if parts[0] == "skills" and parts[-1] == "toggle":
            self.did.append(["skill", parts[1], body["enabled"]])
            for row in self.skills:
                row["enabled"] = body["enabled"] if row["name"] == parts[1] else row["enabled"]
            return self._say(route, {"ok": True, "enabled": body["enabled"], "extension_action": ""})
        if parts[0] == "skills" and parts[-1] == "uninstall":
            self.did.append(["uninstall", parts[1]])
            self.skills = [row for row in self.skills if row["name"] != parts[1]]
            return self._say(route, {"ok": True, "name": parts[1]})
        if path == "/api/places":
            return self._say(route, {"places": self.places, "connectors": self.connectors, "circles": self.circles})
        if parts[0] == "places" and body is not None:
            place = next(row for row in self.places if row["place_id"] == parts[1])
            self.did.append(["place", place["place_id"], body["state"], body["expected_revision"]])
            assert body["expected_revision"] == place["revision"], body
            place.update(state=body["state"], revision=place["revision"] + 1)
            return self._say(route, {"ok": True, "place": place})
        if path == "/api/sign-in/status":
            return self._say(route, {"ok": True, "return_address": "http://127.0.0.1/return", "services": [dict(
                skill="mail", service="google", label="Google", issuer="https://accounts.example.test", optional=True, admission="",
                accounts_mode="many", scopes=["openid"], scope_labels={}, clients=[], accounts=[], notes={})]})
        if path == "/api/sign-in":
            self.did.append(["sign-in", body["skill"], body["service"]])
            return self._say(route, self.sign_in)
        if path == "/api/skill-sources":
            return self._say(route, {"sources": [{"id": "hub", "name": "Hub", "kind": "git", "trust": "trusted", "confirmed": True}]})
        return self._say(route, {"events": [], "active": None} if parts[0] == "skills" else {"items": [], "sources": []})

    def _say(self, route, data):
        if self.held and urlsplit(route.request.url).path == self.held[0] and route.request.method == "POST":
            self.held.append((route, deepcopy(data)))
            return None
        return route.fulfill(content_type="application/json", body=json.dumps(data))

    def release(self):
        path, *waiting = self.held
        self.held = []
        for route, data in waiting:
            route.fulfill(content_type="application/json", body=json.dumps(data))
        return path


PATHS = ("/api/settings", "/api/mcp/status", "/api/mcp/refresh", "/api/extensions", "/api/places", "/api/sign-in/status", "/api/sign-in",
         "/api/skill-sources", "/api/skill-catalog", "/api/skills/lifecycle-queue")


def _app(ui, width, height, host, theme="light"):
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=width < 720, reduced_motion="reduce")
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    page.route(lambda url: urlsplit(url).path in PATHS or urlsplit(url).path.startswith("/api/places/")
               or urlsplit(url).path.endswith(("/toggle", "/uninstall")), host.answer)
    page.goto(ui["url"])
    page.wait_for_function("() => Boolean(window.__ouroSettings)")
    return page


def _sheet(page):
    assert page.evaluate("() => window.__ouroSettings.open('extensions', { map: true })") is not False
    sheet = settings_page(page, "extensions")
    sheet.locator(".connections-row").first.wait_for()
    page.wait_for_function("() => document.querySelectorAll('[data-connection-line]').length > 0")
    rest(page)
    return sheet


# Each group's box, each row's height and whether a press at the middle of every control reaches it, once scrolled to; the words
# a row must say whole (its name, the owner's move, the button) and how far the page runs past its box.
LAYOUT = """sheet => {
    const box = (el) => { const r = el.getBoundingClientRect(); return {x: Math.round(r.x), y: Math.round(r.y + sheet.scrollTop), w: Math.round(r.width), h: Math.round(r.height)}; };
    const shown = (el) => el.getClientRects().length > 0 && !el.closest('details:not([open]) > :not(summary)');  // a closed list keeps its boxes
    const controls = [...sheet.querySelectorAll('button, input, summary')].filter(shown);
    const missed = controls.filter((el) => { el.scrollIntoView({block: 'center'}); const r = el.getBoundingClientRect(), hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        const own = el.closest('.ui-switch') || el;  // a switch is pressed by its label
        return !(own.contains(hit) || hit?.contains(own)); }).map((el) => el.outerHTML.slice(0, 120));
    sheet.scrollTop = 0;
    return {groups: Object.fromEntries([...sheet.querySelectorAll('[data-group]')].map((el) => [el.dataset.group, box(el)])),
        rows: [...sheet.querySelectorAll('.connection-door')].filter(shown).map((el) => box(el).h), missed,
        cut: [...sheet.querySelectorAll('.connection-name, [data-owner], .connections-row > .btn, .connection-line-said, .section-group-title')].filter(shown)
            .filter((el) => el.scrollWidth > el.clientWidth + 1 || (el.matches('.connection-name') && el.scrollHeight > el.clientHeight + 1)).map((el) => el.textContent),
        wide: [sheet, ...sheet.querySelectorAll('.connections-row, .connection-line')].filter((el) => el.scrollWidth > el.clientWidth + 1).length};
}"""


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("width,height", SIZES)
def test_the_sheet_stands_in_two_columns_where_they_fit_and_in_one_where_they_do_not(both_engines_ui, width, height, theme):
    ui, host = both_engines_ui, Host()
    page = _app(ui, width, height, host, theme)
    sheet = _sheet(page)
    seen = sheet.evaluate(LAYOUT)
    setup_browser.capture(page, f"connections-sheet-{width}x{height}-{theme}-{ui['engine']}")
    assert (seen["cut"], seen["wide"], seen["missed"]) == ([], 0, []), seen
    groups = seen["groups"]
    assert page.locator(HOME).is_visible() == (width >= 1100), "Settings' list stands beside it where there is room for two"
    if width >= 1440:
        assert groups["work"]["x"] >= groups["talk"]["x"] + groups["talk"]["w"], groups
        assert groups["work"]["y"] == groups["talk"]["y"] < groups["host"]["y"] < groups["skills"]["y"], groups
        assert groups["host"]["x"] == groups["skills"]["x"] == groups["talk"]["x"], groups
        gap = groups["host"]["y"] - (groups["talk"]["y"] + groups["talk"]["h"])
        assert 0 < gap <= 24, ("the longer column does not push the groups of the other apart", groups)
    else:
        assert [name for name, _box in sorted(groups.items(), key=lambda item: item[1]["y"])] == ["talk", "work", "host", "skills"], groups
    assert min(seen["rows"]) >= 44, seen["rows"]
    # A service's page at the same width: nothing runs past it, and every chat has its switch in reach.
    sheet.locator('[data-extensions-open="extensions/skill/telegram_bot"]').click()
    service = settings_page(page, "extensions/skill/telegram_bot")
    service.locator("[data-chat-switch]").first.wait_for()
    rest(page)
    seen = service.evaluate(LAYOUT)
    setup_browser.capture(page, f"connections-service-{width}x{height}-{theme}-{ui['engine']}")
    assert (seen["cut"], seen["wide"], seen["missed"]) == ([], 0, []), seen
    assert service.locator("[data-chat-switch]:checked").count() == 9 and service.locator(".connection-lead-words").inner_text() == "Talks in 9 chats"
    assert host.did == [], "nothing was asked or changed because the pages opened"
    # The last row of the work leads to every server at once, whichever service each is of.
    page.evaluate("() => window.__ouroSettings.open('extensions', { map: true })")
    servers = settings_page(page, "extensions").locator('[data-group="work"] .connections-row').last
    assert servers.inner_text().split() == ["All", "MCP", "servers", str(len(host.servers))]
    servers.get_by_role("button").click()
    settings_page(page, "tools").locator('[data-setting-row="MCP_ENABLED"]').wait_for(state="visible")
    page.close()


ADDRESSES = {"page:skills": "extensions", "skills:": "extensions", "installed": "extensions/skills", "browse": "extensions/browse",
             "skills:sources": "extensions/sources", "tools": "tools", "skills:tools/+new": "tools/+new", "tools/jira": "tools/jira",
             "skill": "skill", "skill-sources": "skill-sources", "extensions/skill/slack_bot": "extensions/skill/slack_bot",
             "extensions/server/jira": "extensions/server/jira"}


def test_every_address_still_opens_its_page_from_a_room_and_from_the_dashboard(both_engines_ui):
    """The buttons of rooms, cards, skills and bookmarks still say the addresses Extensions had as a place of its own."""
    page = _app(both_engines_ui, 1100, 800, Host())
    for origin in ("chat", "dashboard"):
        for address, path in ADDRESSES.items():
            press_nav(page, origin)
            assert page.evaluate("(address) => window.__ouroSettings.open(address)", address) is not False, address
            settings_page(page, path).wait_for(state="visible")
            assert top_path(page) == path, (origin, address)
            back = header_back(page)
            if back.count():
                back.click()
                page.wait_for_function("(path) => ![...document.querySelectorAll('#page-settings.active [data-settings-page]')]"
                                       ".some((el) => !el.hidden && el.dataset.settingsPage === path)", arg=path)
    page.evaluate("() => { location.hash = '#skills'; }")
    page.reload()
    settings_page(page, "extensions").wait_for(state="visible")
    page.close()


def test_a_stopped_server_is_mended_by_the_keyboard_alone_from_the_gear_and_back_to_the_chat(both_engines_ui):
    host = Host()
    page = _app(both_engines_ui, 1440, 900, host)
    page.locator('#primary-sidebar [data-nav-page="settings"]').focus()
    page.keyboard.press("Enter")
    page.locator(EXTENSIONS_ROW).wait_for()
    page.locator(EXTENSIONS_ROW).focus()
    page.keyboard.press("Enter")
    page.wait_for_function("() => document.activeElement?.dataset.settingsPage === 'extensions'")
    page.wait_for_function("() => document.querySelectorAll('[data-connection-line]').length === 1")
    tab = "Alt+Tab" if both_engines_ui["engine"] == "webkit" else "Tab"  # Safari's own way through every control
    page.keyboard.press(tab)
    assert page.evaluate("() => document.activeElement.matches('[data-connections-search]')"), "the search is first"
    page.keyboard.press(tab)
    assert page.evaluate("() => document.activeElement.textContent") == "Reconnect"
    page.keyboard.press("Enter")
    page.wait_for_function("() => document.querySelector('[data-connection-line]')?.dataset.tone === 'ok'")
    assert page.evaluate("() => [document.activeElement.dataset.connectionLine, document.querySelector('.connection-line-said').textContent]") == [
        "server:slack", "Slack answers again"], "the focus stays with the line whose button has gone"
    assert host.did == [["ask", "slack"]]
    page.keyboard.press("Escape")
    page.wait_for_function("() => !document.documentElement.dataset.placeOpen")
    assert page.evaluate("() => document.querySelector('#page-chat').classList.contains('active')")
    press_nav(page, "settings")
    settings_page(page, "extensions").wait_for(state="visible")
    rest(page)
    assert page.locator(LINE).count() == 0, "what a press was told ends with the visit it was made in"
    page.close()


def test_two_broken_servers_of_one_service_are_two_lines_and_one_press_mends_one(both_engines_ui):
    host = Host()
    host.servers.insert(1, _server("slack_two", "Slack · the bot's own", destination="vendor:Slack"))
    host.rows["slack_two"] = {**host.rows["slack"], "id": "slack_two", "name": "Slack · the bot's own"}
    page = _app(both_engines_ui, 1100, 800, host)
    sheet = _sheet(page)
    lines = sheet.locator(LINE)
    assert lines.locator(".connection-line-said").all_inner_texts() == ["Slack · the team's workspace stopped", "Slack · the bot's own stopped"]
    row = sheet.locator('[data-extensions-open="extensions/skill/slack_bot"]')
    assert row.count() == 1 and "Stopped" in row.inner_text()
    lines.first.get_by_role("button").click()
    page.wait_for_function("() => document.querySelector('[data-connection-line]').dataset.tone === 'ok'")
    assert lines.locator(".connection-line-said").all_inner_texts() == ["Slack · the team's workspace answers again", "Slack · the bot's own stopped"]
    assert "Stopped" in row.inner_text() and lines.last.get_by_role("button").is_enabled(), "the service is mended when both are"
    assert host.did == [["ask", "slack"]]
    page.close()


def test_a_service_is_switched_off_though_the_window_is_closed_at_once(both_engines_ui):
    host = Host()
    page = _app(both_engines_ui, 1440, 900, host)
    _sheet(page).locator('[data-extensions-open="extensions/skill/slack_bot"]').click()
    service = settings_page(page, "extensions/skill/slack_bot")
    service.locator("[data-service-switch]").wait_for()
    host.held = ["/api/settings"]
    service.locator("[data-service-switch]").click()
    page.wait_for_function("() => document.querySelector('[data-service-switch]').getAttribute('aria-disabled') === 'true'")
    close_place(page)
    host.rows["slack"]["latest_attempt"] = {"ok": True, "error": ""}  # it answers by the time it is on again
    host.release()
    page.wait_for_timeout(300)
    press_nav(page, "settings")
    service.locator(".connection-lead-words", has_text="Switched off").wait_for()
    assert host.did[0][0] == "servers" and host.did[0][1]["slack"] is False and host.did[1:] == [["skill", "slack_bot", False]]
    assert [host.did[0][1][name] for name in ("jira", "wiki")] == [True, False], "its neighbours in the list are as they were"
    # Undo is the line's, while the page stands; later Switch on turns every part on.
    service.locator("[data-service-switch]").click()
    service.locator(".connection-lead-words", has_text="Talks in 1 chat").wait_for()
    assert host.did[2] == ["skill", "slack_bot", True] and host.did[3][1]["slack"] is True
    service.locator("[data-service-switch]").click()
    undo = service.locator("[data-service-undo]")
    undo.wait_for()
    assert "Slack is off." in service.locator("[data-service-head]").inner_text()
    undo.focus()  # WebKit gives a pressed button no focus
    page.keyboard.press("Enter")
    service.locator(".connection-lead-words", has_text="Talks in 1 chat").wait_for()
    assert undo.count() == 0 and page.evaluate("() => document.activeElement.matches('[data-service-switch]')")
    page.close()


@pytest.mark.parametrize("width,height", [(1440, 900), (390, 844)])
def test_a_refused_sign_in_stays_in_its_row_with_the_rest_of_the_sheet_in_use(both_engines_ui, width, height):
    host = Host()
    page = _app(both_engines_ui, width, height, host)
    sheet = _sheet(page)
    sheet.locator('[data-connect="extensions/skill/mail"]').click()
    step = sheet.locator("[data-connection-step]")
    step.locator('[data-sign-in-act="open"]').click()
    result = step.locator('[data-sign-in-result="editor"]')
    page.wait_for_function("() => document.querySelector('[data-connection-step] [data-sign-in-result=\"editor\"]')?.dataset.tone === 'danger'")
    assert result.inner_text().strip() and host.did == [["sign-in", "mail", "google"]]
    assert step.evaluate("el => el.previousElementSibling.querySelector('.connection-name').textContent") == "Mail"
    setup_browser.capture(page, f"connections-refused-{width}x{height}-{both_engines_ui['engine']}")
    # The rest is in use, and the sign-in stands as it was: pressed again, it asks again.
    sheet.locator(LINE).get_by_role("button").click()
    page.wait_for_function("() => document.querySelector('[data-connection-line]').dataset.tone === 'ok'")
    assert result.inner_text().strip()
    step.locator('[data-sign-in-act="open"]').click()
    page.wait_for_function("() => document.querySelector('[data-connection-step] [data-sign-in-result=\"editor\"]')?.dataset.tone === 'danger'")
    assert host.did == [["sign-in", "mail", "google"], ["ask", "slack"], ["sign-in", "mail", "google"]]
    # Its ×, its Cancel, Escape and the browser's Back close it alone: Settings and the sheet stay, no second head is left,
    # and the keyboard is back on what opened it.
    connect = sheet.locator('[data-connect="extensions/skill/mail"]')
    bars = page.locator("#page-settings [data-shell-back]").count()
    for close in (lambda: step.locator("[data-step-close]").click(), lambda: step.locator('[data-sign-in-act="close"]').click(),
                  lambda: page.keyboard.press("Escape"), lambda: page.evaluate("() => history.back()")):
        if not step.count():
            connect.click()
            step.locator('[data-sign-in-act="open"]').wait_for()
        assert page.locator("#page-settings [data-shell-back]").count() == bars, "no Back of its own in the band where the page has none"
        close()
        step.wait_for(state="detached")
        page.wait_for_function("() => document.activeElement?.dataset.connect === 'extensions/skill/mail'")
        assert top_path(page) == "extensions" and sheet.is_visible() and page.locator(SETTINGS).is_visible()
    page.close()


def test_a_chat_is_switched_off_in_one_press_and_put_back_as_it_was(both_engines_ui):
    host = Host()
    host.places[2]["state"] = "silent"
    page = _app(both_engines_ui, 390, 844, host)
    _sheet(page).locator('[data-extensions-open="extensions/skill/telegram_bot"]').click()
    service = settings_page(page, "extensions/skill/telegram_bot")
    switch, row = service.locator('[data-chat-switch="t1"]'), service.locator('[data-place="t1"]')
    service.locator('.ui-switch:has([data-chat-switch="t1"])').click()
    row.locator(".connection-fact", has_text="paused").wait_for()
    assert not switch.is_checked()
    switch.focus()
    page.keyboard.press("Space")
    row.locator(".connection-fact", has_text="silent").wait_for()
    assert switch.is_checked() and switch.evaluate("node => node === document.activeElement")
    assert host.did == [["place", "t1", "paused", 1], ["place", "t1", "silent", 2]]
    # Off by the keyboard, and the notice put away by it: the keyboard stands on the switch again, not nowhere.
    page.keyboard.press("Space")
    page.locator(".toast:not(.is-hiding) .toast-dismiss").focus()
    page.keyboard.press("Enter")
    page.wait_for_function("() => document.activeElement?.dataset.chatSwitch === 't1'")
    # The row beside the switch is the door to the chat's own sheet, where every choice of it stands.
    row.click()
    page.locator("dialog.place-sheet").wait_for()
    page.keyboard.press("Escape")
    page.locator("dialog.place-sheet").wait_for(state="detached")
    header_back(page).click()
    settings_page(page, "extensions").wait_for(state="visible")
    assert top_path(page) == "extensions" and page.locator(SETTINGS).is_visible()
    page.close()


# The notice that says `words`: its box, the middle of each thing in it, and the boxes of the page's column and of the window.
FOOT = """(words) => {
    const box = (el) => { const { left, right, top, bottom } = el.getBoundingClientRect(); return { left, right, top, bottom }; };
    const notice = [...document.querySelectorAll('.toast:not(.is-hiding)')].find((el) => el.textContent.includes(words));
    return { notice: box(notice), middles: [...notice.children].map((el) => { const { top, bottom } = box(el); return (top + bottom) / 2; }),
        page: box(document.querySelector('#page-settings .settings-levels')), window: box(document.getElementById('place-window')) };
}"""


@pytest.mark.parametrize("width,height", [(1440, 900), (390, 844)])
def test_what_can_be_undone_is_said_in_one_line_at_the_foot_of_the_page_and_covers_nothing(both_engines_ui, width, height):
    """The word of a chat switched off and of a skill removed stood at the top right over two lines, on the first switches
    of the page. The page ends above it now, so whatever it holds keeps its place and its press."""
    host = Host()
    page = _app(both_engines_ui, width, height, host)
    _sheet(page).locator('[data-extensions-open="extensions/skill/telegram_bot"]').click()
    service = settings_page(page, "extensions/skill/telegram_bot")

    def foot(words, name):
        page.locator(".toast", has_text=words).wait_for()
        rest(page)
        seen = page.evaluate(FOOT, words)
        setup_browser.capture(page, f"connections-{name}-{width}x{height}-{both_engines_ui['engine']}")
        notice, column, window = seen["notice"], seen["page"], seen["window"]
        assert max(seen["middles"]) - min(seen["middles"]) <= 1 and notice["bottom"] - notice["top"] < 60, ("one line", seen)
        assert abs(notice["left"] + notice["right"] - column["left"] - column["right"]) <= 2, ("the middle of the page", seen)
        assert column["bottom"] <= notice["top"] and 8 <= window["bottom"] - notice["bottom"] <= 28, ("the page ends above it", seen)
        page.locator(".toast", has_text=words).get_by_role("button", name="Undo").click()
        page.locator(".toast", has_text=words).wait_for(state="detached")
        assert page.evaluate("() => document.querySelector('#page-settings .settings-levels').getBoundingClientRect().bottom") == window["bottom"], "and has its room back"

    service.locator('.ui-switch:has([data-chat-switch="t1"])').click()
    foot("Chat number 1 is off", "chat-off")
    service.locator('[data-chat-switch="t1"]:checked').wait_for()
    assert host.did == [["place", "t1", "paused", 1], ["place", "t1", "active", 2]]

    page.evaluate("() => window.__ouroSettings.open('extensions/skills')")
    card = page.locator('.skills-installed-card[data-skill="weather"]')
    if width < 720:
        page.locator('[data-skills-side="off"]').click()

    def remove():
        open_rows(page, "weather")
        card.locator("[data-skill-menu-trigger]").click()
        page.locator("body > .skills-card-menu-dialog:not([data-leaving]) .skills-uninstall").click()
        card.wait_for(state="detached")

    remove()
    foot("Weather is removed", "removed")
    card.wait_for()
    if width >= 720:  # with the window closed over it the notice has its time all the same, and then the skill goes
        remove()
        close_place(page)
        assert host.did[2:] == [], "it can still be undone"
        for _ in range(90):
            if host.did[2:]:
                break
            page.wait_for_timeout(100)
        assert host.did[2:] == [["uninstall", "weather"]]
    page.close()
