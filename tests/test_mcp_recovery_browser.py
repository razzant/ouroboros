"""Main's saved MCP link opens the current connection without contacting it: a sign-in, a local program, a server
whose saved key is its sign-in, and an ID that two saved entries claim. And, in the real application, a real loopback
server that stops and comes back: what the card says of it, and what Reconnect does."""

from __future__ import annotations

import base64
import json
import re
from urllib.parse import urlsplit

import pytest

from tests._subscription_browser_shared import (
    PREVIEW_SCOPE,
    PROFILE_FRAME,
    capture,
    capture_window_themes,
    subscription_ui as subscription_ui,
)
from tests._shell_navigation import close_place
from tests.settings_browser_helpers import open_settings, settings_page
from tests.settings_section_helpers import header_back, show_card, show_page
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401

pytestmark = pytest.mark.ui_browser

REMOTE = dict(id="notes", name="Notes archive", enabled=True,
              transport="streamable_http", url="https://notes.example.test/mcp")
# "new" is a saved server ID, not the Add tools page.
LOCAL = dict(id="new", name="Local index", enabled=True,
             transport="stdio", command="synthetic-index")
AT = "2026-12-20T19:00:00Z"
LOCAL_ERROR = "Synthetic index did not answer the listing request."
# Its headers carry its key, so it never signs in here: the fix is the saved value, failure or not.
STATIC = dict(id="docs", name="Docs search", enabled=True, transport="streamable_http",
              url="https://docs.example.test/mcp", headers={"X-Api-Key": "***set***"})
REVISION = {"MCP_SERVERS": "fixture-saved-servers"}
PROVIDER_PAGE = 'https://auth.example.test/authorize?client_id=sample&scope=read'
# Two saved entries that claim one ID: neither runs, and their page tells them apart.
TWINS = [dict(id="atlas", name="Atlas (work)", enabled=True, transport="streamable_http",
              url="https://atlas.example.test/mcp", headers={"X-Api-Key": "***set***"}),
         dict(name="Atlas", enabled=False, transport="sse", url="https://mirror.example.test/atlas?team=fixture")]


def _history_link(offset, server_id, title):
    from ouroboros.gateway.history_deliveries import delivery_fields
    from ouroboros.link_actions import validate_link_actions

    label = "Sign in again" if server_id == "notes" else "Open settings"
    actions = validate_link_actions([{"label": label, "place": f"mcp-server/{server_id}"}])
    return {
        "history_id": f"chat:{offset}",
        "history_position": {"source": "chat", "offset": offset},
        "role": "assistant",
        "ts": f"2026-12-20T18:00:0{offset}Z",
        "task_id": "",
        "is_progress": False,
        "system_type": "",
        "text": title,
        **delivery_fields({"type": "links", "actions": actions, "title": title}),
    }


def _status(server, **facts):
    return {
        **{key: server[key] for key in ("id", "name", "enabled", "transport")},
        "tool_count": 0, "tools": [], "last_error": None, **facts,
    }


@pytest.fixture(params=[
    ("chromium", 1360, 900, False),
    ("webkit", 390, 844, True),
], ids=["chromium-desktop", "webkit-phone"])
def recovery_ui(request, monkeypatch):
    engine, width, height, phone = request.param
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    page = ui["new_page"](viewport={"width": width, "height": height},
                          has_touch=phone, is_mobile=phone, service_workers="block")
    return ui, page, engine, phone


def _remove_during_refresh(ui, page, engine, indexed, press, deferred, snapshot):
    """Stay on the same page while another window removes the server. Keep only the fact of the completed request."""
    from playwright.sync_api import expect

    settings = ui['settings']
    saved, rows = settings['MCP_SERVERS'], snapshot['servers']
    with page.expect_request(lambda request: urlsplit(request.url).path == '/api/mcp/refresh'):
        press(indexed.locator('[data-mcp-refresh]'))
    expect(indexed.locator('[data-mcp-refresh-result]')).to_contain_text('Listing its tools again')
    assert len(deferred) == 2 and deferred[1].request.post_data_json == {'server_id': 'new', 'if_unchanged': REVISION}
    settings['MCP_SERVERS'] = [row for row in saved if row.get('id') != 'new']
    settings['_meta']['tokens']['MCP_SERVERS'] = 'fixture-removed-local'
    snapshot['servers'] = [row for row in rows if row['id'] != 'new']
    deferred[1].fulfill(json={'ok': False, 'code': 'MCP_REFRESH_STALE'})
    previous = settings_page(page, 'tools/new')
    expect(indexed).to_have_count(0)
    line = previous.locator('[data-mcp-refresh-result]')
    expect(line).to_have_text('Earlier request: The connection or its access changed while it was listing, so that list was set aside.')
    expect(line).to_be_in_viewport(ratio=1)
    expect(previous.locator('[data-mcp-to-list]')).to_be_visible()
    capture(page, f'mcp-recovery-{engine}-earlier')
    settings['MCP_SERVERS'], snapshot['servers'] = saved, rows
    settings['_meta']['tokens'].update(REVISION)


def _return_to_pending(page, press, notes, back, enter, remote, waiting, popups):
    """Begin answers after Back. Only the owner's next click opens the page of the pending attempt."""
    from playwright.sync_api import expect

    with page.expect_request('**/api/mcp/sign-in'):
        press(notes.locator('[data-mcp-sign-in-action="begin"]'))
    back()
    assert len(waiting) == 1
    remote['sign_in'].update(pending=True, pending_id='fixture-second')
    with page.expect_response('**/api/mcp/status'):
        waiting.pop().fulfill(json={'ok': True, 'server': 'notes', 'pending_id': 'fixture-second',
                                    'url': PROVIDER_PAGE.replace('auth.example.test', 'Auth.EXAMPLE.test:443')})
    enter('notes')
    link = notes.locator('[data-mcp-sign-in-link]')
    expect(link).to_be_visible()
    expect(link).to_have_attribute('href', PROVIDER_PAGE)
    expect(link).to_be_in_viewport(ratio=1)
    if page.evaluate('matchMedia("(pointer: coarse)").matches'):
        assert link.bounding_box()['height'] >= 44
    capture_window_themes(page, 'mcp-recovery-link')
    assert not popups
    with page.expect_popup() as opened:
        press(link)
    expect(opened.value.get_by_text('Synthetic provider page')).to_be_visible()
    assert popups == [opened.value] and opened.value.url == PROVIDER_PAGE
    opened.value.close()


def test_main_opens_current_mcp_connection_without_starting_transport(recovery_ui):
    from playwright.sync_api import expect

    ui, page, engine, phone = recovery_ui
    ui["settings"].update(MCP_ENABLED=True, MCP_SERVERS=[REMOTE.copy(), LOCAL.copy(), STATIC.copy(), *map(dict, TWINS)])
    ui["settings"]["_meta"]["tokens"].update(REVISION)
    messages = [
        _history_link(1, "notes", "Your sign-in to Notes archive expired."),
        _history_link(2, "new", "Local index did not answer."),
        _history_link(3, "docs", "A Docs search tool returned an error."),
        _history_link(4, "atlas", "Atlas tools are unavailable."),
    ]
    remote = _status(REMOTE, sign_in_supported=True,
                     sign_in={"state": "sign_in_required", "reason": "expired",
                              "since": AT, "pending": False})
    local = _status(LOCAL, sign_in_supported=False, last_error=LOCAL_ERROR,
                    latest_attempt={"at": AT, "ok": False, "partial": False,
                                    "error": LOCAL_ERROR})
    # The tool's error was an answer (latest_call ok) after a complete listing: nothing failing explains the help.
    keyed = _status(STATIC, sign_in_supported=False, auth_configured=False, header_names=["X-Api-Key"],
                    listed_at=AT, tool_count=2, latest_call={"ok": True, "at": AT},
                    latest_attempt={"at": AT, "ok": True, "complete": True, "partial": False},
                    tools=[{"name": "search_pages", "description": "Search the fixture pages."},
                           {"name": "read_page", "description": "Read one fixture page."}])
    # The loader's one row for an ID several entries claim (ouroboros/mcp_client.py parse_servers).
    twice = {"id": "atlas", "enabled": True, "configured_count": 2, "tool_count": 0, "code": "MCP_ID_AMBIGUOUS",
             "last_error": "MCP_ID_AMBIGUOUS: 2 configured servers resolve to server id 'atlas'; "
                           "none of them is used until their ids are made distinct."}
    snapshot = {"servers": [remote, local, keyed, twice], "http": 200}
    unexpected = []
    completions = []
    renewals = []
    waiting, popups = [], []
    probes = []
    deferred = []
    origin = urlsplit(ui["url"]).netloc

    def isolate(route):
        if route.request.url == PROVIDER_PAGE:
            route.fulfill(content_type='text/html', body='<p>Synthetic provider page</p>')
        elif urlsplit(route.request.url).netloc != origin:
            unexpected.append(route.request.url)
            route.abort()
        else:
            route.fallback()

    def mcp(route):
        request = route.request
        path = urlsplit(request.url).path
        if (request.method, path) == ("POST", "/api/mcp/sign-in") and request.post_data_json.get("action") == "complete":
            completions.append(request.post_data_json)
            remote.update(sign_in={"state": "signed_in"}, listed_at=AT, tool_count=2,
                          latest_attempt={"ok": False, "at": AT, "error": "Fixture listing timed out."})
            route.fulfill(json={"ok": True, "server": "notes", "listing": {
                "ok": False, "complete": False, "published": True, "tool_count": 2,
                "retained_previous": True, "error": "Fixture listing timed out."}})
        elif (request.method, path) == ("POST", "/api/mcp/sign-in") and request.post_data_json.get("action") == "begin":
            renewals.append(request.post_data_json)
            if len(renewals) == 2:
                waiting.append(route)
                return
            route.fulfill(json={"ok": False, "reason": "no_self_registration", "error": "Fixture requires an app.",
                                "redirect_uri": callback})
        elif (request.method, path) == ("POST", "/api/mcp/test"):
            probes.append(request.post_data_json)
            route.fulfill(json={"ok": True, "tool_count": 1})
        elif (request.method, path) == ("POST", "/api/mcp/refresh"):
            deferred.append(route)
        elif (request.method, path) != ("GET", "/api/mcp/status"):
            unexpected.append((request.method, path))
            route.abort()
        elif snapshot["http"] == 503:
            route.fulfill(status=503, json={"error": "Synthetic status unavailable."})
        else:
            route.fulfill(json={"enabled": True, "sdk_available": True,
                                "server_list_token": ui["settings"]["_meta"]["tokens"]["MCP_SERVERS"],
                                "servers": snapshot["servers"], "weights": {}})

    def settings_write(request):  # a save, or a reveal of a saved value: none is the press's or the page's
        path = urlsplit(request.url).path
        if path.startswith("/api/settings") and request.method != "GET":
            unexpected.append((request.method, path))

    def socket(ws):
        ws.send(PROFILE_FRAME)
        ws.send(json.dumps({"type": "heartbeat"}))

    page.context.route("**/*", isolate)
    page.on("popup", lambda popup: popups.append(popup))
    page.on("request", settings_write)
    page.route("**/api/mcp/**", mcp)
    page.route("**/api/chat/history*", lambda route: route.fulfill(json={
        "profile_scope": PREVIEW_SCOPE, "messages": messages, "progress": [],
        "coverage": {"v": 1, "view": "recent", "upper": {"chat": len(messages) + 1}, "spans": {
            "chat": {"chain": "fixture", "from": 0, "to": len(messages) + 1, "gaps": []}, "progress": None}},
        "has_more": False, "page_cursor": "recent",
    }))
    page.route_web_socket("**/ws", socket)
    page.goto(ui["url"])

    main = page.locator("#page-chat")
    begin = '[data-mcp-sign-in-action="begin"]'
    page_title = "#page-settings.active [data-settings-lead-name]"
    editor = settings_page(page, "tools/notes")
    retry = editor.locator("[data-mcp-status-retry]")
    to_list = editor.locator("[data-mcp-to-list]")

    def press(control):
        if phone:
            control.tap()
        else:
            control.click()

    def door(server_id):
        return main.locator(f'.chat-link-button[data-mcp-server-place="{server_id}"]')

    def enter(server_id, http=200):
        with page.expect_response(
            lambda response: urlsplit(response.url).path == "/api/mcp/status"
            and response.request.method == "GET" and response.status == http
        ):
            press(door(server_id))

    def back(service=None):
        """To the message whose button led here, by the window's ×; ‹ leads one level up, to the server's service."""
        expect(header_back(page)).to_have_attribute("aria-label", f"Back to {service or page.locator(page_title).inner_text()}")
        close_place(page)
        expect(main.locator(".chat-links-title").last).to_be_visible()

    expect(main.locator(".chat-links-title")).to_have_text([row["title"] for row in messages])
    capture(page, f"mcp-recovery-{engine}-main")

    enter("notes")
    notes = editor.locator("[data-mcp-card]")
    expect(notes).to_be_visible()
    expect(page.locator(page_title)).to_have_text(REMOTE["name"])
    # The page leads with the cause and its one button; the sign-in row keeps the rest.
    expect(notes.locator("[data-mcp-lead] [data-mcp-state]")).to_have_text("Stopped · the sign-in expired")
    expect(notes.locator(begin)).to_have_text("Sign in again")
    expect(notes.locator(begin)).to_be_enabled()
    expect(notes.locator(begin)).to_be_in_viewport(ratio=1)
    capture(page, f"mcp-recovery-{engine}-remote")
    assert not completions and not unexpected
    state = base64.urlsafe_b64encode(b'{"v":1,"mcp":"notes","nonce":"fixture"}').decode()
    callback = f"{ui['url'].rstrip('/')}/onboarding/static/provider-return.html"
    if phone:
        returned = callback + f"?state={state}&code=manual"
        press(notes.get_by_text("Sign-in options", exact=True))
        notes.locator("[data-mcp-sign-in-returned]").fill(returned)
        press(notes.locator('[data-mcp-sign-in-action="complete"]'))
        receipt = notes.locator('[data-mcp-sign-in-result="complete"][data-tone="warn"]')
        expect(receipt).to_contain_text("Signed in. Listing failed. The previous tool list was kept. "
                                        "Press Refresh to list its tools again.")
        expect(notes.locator(begin)).to_have_text("Sign in again")
        # No scroll or click to help the receipt into view: it belongs beside the action just taken.
        expect(receipt).to_be_in_viewport(ratio=1)
        capture(page, f"mcp-recovery-{engine}-manual")
        assert completions == [{"action": "complete", "server_id": "notes", "returned_url": returned,
                                "if_unchanged": REVISION}]
        details = notes.locator('.mcp-sign-in-details')
        if details.evaluate('(element) => element.open'):
            press(details.locator(':scope > summary'))
        assert not renewals
        press(notes.locator(begin))
        expect(notes.locator('[data-mcp-sign-in-client-id]')).to_be_visible()
        registration = notes.locator('[data-mcp-sign-in-result="begin"]')
        expect(registration).to_contain_text(re.compile('client ID', re.I))
        expect(registration).to_contain_text('Sign-in options')
        expect(registration).to_be_in_viewport(ratio=1)
        expect(notes.locator('[data-mcp-sign-in-register] code')).to_have_text(callback)
        assert renewals == [{"action": "begin", "server_id": "notes", "if_unchanged": REVISION}]
        capture(page, f"mcp-recovery-{engine}-renewal")
    else:
        press(notes.locator(begin))
        refusal = notes.locator('[data-mcp-sign-in-result="begin"]')
        expect(refusal).to_contain_text('Sign-in options')
        expect(notes.locator('[data-mcp-sign-in-client-id]')).to_be_visible()
        press(refusal.get_by_text('Details', exact=True))
        expect(refusal.get_by_text('Fixture requires an app.', exact=True)).to_be_visible()
        expect(notes.locator('[data-mcp-sign-in-register] code')).to_have_text(callback)
        capture(page, f"mcp-recovery-{engine}-registration")
    _return_to_pending(page, press, notes, back, enter, remote, waiting, popups)
    assert len(renewals) == 2
    back()

    enter("new")
    indexed = settings_page(page, "tools/new").locator('[data-mcp-card][data-entry-id="new"]')
    expect(indexed).to_be_visible()
    expect(page.locator(page_title)).to_have_text(LOCAL["name"])
    says, mend = indexed.locator("[data-mcp-state]"), indexed.locator("[data-mcp-mend]")
    expect(says).to_have_text("Stopped · its tools could not be listed")
    expect(mend).to_have_text("Reconnect")
    expect(mend).to_be_in_viewport(ratio=1)
    expect(indexed.locator("[data-mcp-test]")).to_be_enabled()
    expect(indexed.locator(begin)).to_be_hidden()
    expect(indexed.locator('[data-mcp-fix]')).to_be_in_viewport(ratio=1)
    capture(page, f"mcp-recovery-{engine}-local")
    assert not probes
    with page.expect_response(lambda response: urlsplit(response.url).path == '/api/mcp/test'):
        press(indexed.locator('[data-mcp-test]'))
    assert probes == [{'server_id': 'new', 'if_unchanged': REVISION}]
    # Reconnect asks once, says so where the cause stood and keeps the keyboard; no help is said there with its raw words.
    mend.focus()
    with page.expect_request(lambda request: urlsplit(request.url).path == '/api/mcp/refresh'):
        page.keyboard.press('Enter')
    expect(says).to_have_text('Stopped · asking again...')
    page.keyboard.press('Enter')
    assert mend.evaluate('(button) => document.activeElement === button')
    assert len(deferred) == 1 and deferred[0].request.post_data_json == probes[0]
    deferred.pop().fulfill(json={'ok': False, 'published': True, 'error': LOCAL_ERROR})
    expect(says).to_have_text('Stopped · its tools still could not be listed')
    press(indexed.locator('[data-mcp-lead] summary'))
    expect(indexed.locator('[data-mcp-lead] .ui-result-details')).to_have_text(LOCAL_ERROR)
    expect(mend).to_be_visible()
    capture(page, f"mcp-recovery-{engine}-reconnect")
    # Leave in mid-request and return through the original message before the answer arrives.
    with page.expect_request(lambda request: urlsplit(request.url).path == '/api/mcp/refresh'):
        press(indexed.locator('[data-mcp-refresh]'))
    expect(indexed.locator('[data-mcp-refresh-result]')).to_contain_text('Listing its tools again')
    back()
    enter('new')
    expect(indexed).to_be_visible()
    assert len(deferred) == 1 and deferred[0].request.post_data_json == probes[0]
    with page.expect_response(lambda response: urlsplit(response.url).path == '/api/mcp/refresh'):
        deferred[0].fulfill(json={'ok': True, 'tool_count': 33, 'published': True, 'complete': True})
    expect(indexed.locator('[data-mcp-refresh]')).to_be_enabled()
    expect(indexed.locator('[data-mcp-refresh-result]')).to_have_text('')
    _remove_during_refresh(ui, page, engine, indexed, press, deferred, snapshot)
    back()

    enter("docs")
    keyed_card = settings_page(page, "tools/docs").locator('[data-mcp-card][data-entry-id="docs"]')
    expect(keyed_card).to_be_visible()
    expect(page.locator(page_title)).to_have_text(STATIC["name"])
    expect(keyed_card.locator("[data-mcp-state]")).to_have_text(re.compile(r"^2 tools · listed [^·]+$"))
    for word in ("address", "header", "Test"):
        expect(keyed_card.locator("[data-mcp-fix]")).to_contain_text(re.compile(word, re.I))
    expect(keyed_card.locator(begin)).to_have_count(0)
    expect(keyed_card.locator("[data-mcp-fix]")).to_be_in_viewport(ratio=1)
    capture(page, f"mcp-recovery-{engine}-static")
    back()

    # Its button opens neither entry's form: both entries, told apart, and where all of them are corrected together.
    enter("atlas")
    claimed = settings_page(page, "tools/atlas")
    twins = claimed.locator("[data-mcp-twins]")
    expect(twins).to_be_visible()
    expect(twins.locator(".settings-card-lead")).to_have_text("2 saved servers use the ID atlas, so none of them runs.")
    expect(twins.locator("[data-mcp-twin] .ui-row-title")).to_have_text(["Atlas (work)", "Atlas"])
    expect(twins.locator("[data-mcp-twin] .ui-row-meta")).to_have_text([
        'Entry 4 of the saved list · id "atlas" · HTTP · atlas.example.test/mcp · on · a saved key is hidden here',
        'Entry 5 of the saved list · name "Atlas" · SSE · mirror.example.test/atlas · off'])
    expect(twins).to_contain_text('give each of these entries its own "id" in MCP_SERVERS of settings.json')
    expect(twins.locator("button, input, .ui-switch")).to_have_count(0)
    expect(claimed.locator("[data-mcp-card]")).to_have_count(0)
    expect(claimed.locator("[data-mcp-to-list]")).to_be_visible()
    expect(twins.locator(".settings-card-lead")).to_be_in_viewport(ratio=1)
    capture(page, f"mcp-recovery-{engine}-twins")
    back(TWINS[0]["name"])

    # Same old notice after a successful opening: cached sign-in is not the answer to a 503.
    snapshot["http"] = 503
    enter("notes", http=503)
    expect(retry).to_be_visible()
    expect(retry).to_be_enabled()
    issue = notes.locator('[data-mcp-state]')
    expect(issue).to_have_text('MCP status unavailable')
    # Words written against an earlier status are taken back on the way back (on the phone, the manual finish's Refresh).
    expect(notes.locator("[data-mcp-message]")).to_have_text("")
    expect(notes.locator('[data-mcp-sign-in-result]:visible, [data-mcp-refresh-result]:visible')).to_have_count(0)
    # Check the landing before any further press can scroll for us, even if we left midway through a previous visit.
    expect(issue).to_be_in_viewport(ratio=1)
    expect(retry).to_be_in_viewport(ratio=1)
    expect(page.locator(f"#page-settings.active {begin}:visible")).to_have_count(0)
    capture(page, f"mcp-recovery-{engine}-status-unavailable")

    # It was removed after the message and while status could not be read. The new list includes
    # two claimants, a long ID to match against the text mirror and a paused sign-in.
    long_id = 'fictional_index_12345678'
    long_row = dict(REMOTE, id=long_id, name='Reference library', url='https://example.test/library')
    paused = dict(REMOTE, id='paused', name='Research', enabled=False, url='https://example.test/research')
    expired = {'state': 'sign_in_required', 'reason': 'expired', 'since': AT, 'pending': False}
    snapshot.update(http=200, servers=[_status(long_row, sign_in=expired, sign_in_supported=True), twice,
                                      _status(paused, sign_in=expired, sign_in_supported=True), local])
    ui['settings']['_meta']['tokens']['MCP_SERVERS'] = 'fixture-next-list'
    ui["settings"]["MCP_SERVERS"] = [long_row, *map(dict, TWINS), paused, LOCAL.copy()]
    press(retry)
    expect(to_list).to_be_visible()
    expect(retry).to_be_hidden()
    expect(notes).to_be_hidden()
    capture(page, f"mcp-recovery-{engine}-removed")
    press(to_list)
    servers = settings_page(page, "tools")
    expect(servers.locator('[data-entry-id="new"]')).to_be_visible()
    expect(servers.locator('[data-entry-id="notes"]')).to_have_count(0)
    heads = servers.locator('[data-entry-id="atlas"]')
    expect(heads).to_have_count(2)
    expect(heads.locator('[data-entry-switch], [data-entry-sign-in]')).to_have_count(0)
    long_head = servers.locator(f'[data-entry-id="{long_id}"]')
    expect(long_head.locator('[data-entry-server-id]')).to_have_text(long_id)
    expect(long_head.locator('[data-entry-sign-in]')).to_be_enabled()
    assert long_head.evaluate('(head) => head.scrollWidth <= head.clientWidth + 1')
    capture_window_themes(page, 'mcp-recovery-list')
    # On the list the same words and the button stand on the server's own line; a line drawn again keeps the keyboard on it.
    line = servers.locator('[data-entry-id="new"]')
    expect(line.locator('[data-mcp-state]')).to_have_text('Stopped · its tools could not be listed')
    line.locator('[data-entry-mend]').focus()
    with page.expect_request(lambda request: urlsplit(request.url).path == '/api/mcp/refresh'):
        page.keyboard.press('Enter')
    expect(line.locator('[data-mcp-state]')).to_have_text('Stopped · asking again...')
    assert line.locator('[data-entry-mend]').evaluate('(button) => document.activeElement === button')
    expect(servers).to_be_visible()  # the press on the line opens no page
    local.update(last_error='', tool_count=3, listed_at=AT, latest_attempt={'at': AT, 'ok': True, 'partial': False, 'error': ''})
    deferred.pop().fulfill(json={'ok': True, 'complete': True, 'published': True, 'tool_count': 3})
    expect(line.locator('[data-mcp-state]')).to_have_text('Answers again · 3 tools')
    expect(line.locator('[data-entry-mend]')).to_have_count(0)
    press(servers.locator('[data-entry-id="paused"] [data-entry-open]'))
    blocked = settings_page(page, 'tools/paused')
    why_off = blocked.locator('[data-mcp-sign-in-blocked]')
    expect(why_off).to_contain_text('off')
    expect(why_off).to_be_visible()
    expect(why_off).to_be_in_viewport(ratio=1)
    expect(blocked.locator(begin)).to_be_hidden()
    capture(page, f'mcp-recovery-{engine}-off')
    if not phone:
        assert not completions
        # A different visit: the remote connection is back and a fresh sign-in returns to the app.
        ui['settings']['MCP_SERVERS'].append(REMOTE.copy())
        ui['settings']['_meta']['tokens']['MCP_SERVERS'] = 'fixture-restored'
        snapshot['servers'].append(remote)
        page.goto(callback + f"?state={state}&code=automatic")
        expect(page.locator('[data-return-status][data-tone="warn"]')).to_have_text("Signed in · tool list not confirmed")
        expect(page.locator('[data-return-detail]')).to_contain_text("Listing failed. The previous tool list was kept.")
        expect(page.locator('[data-return-next]')).to_have_text("Return to Ouroboros and press Refresh on this server’s page "
                                                                "in Settings › Extensions to list its tools again.")
        expect(page.locator('[data-return-again]')).to_be_hidden()
        assert page.url == callback
        capture(page, f"mcp-recovery-{engine}-return")
        assert completions == [{"action": "complete", "state": state, "code": "automatic"}]
    assert len(probes) == len(popups) == 1 and not unexpected, (probes, popups, unexpected)


def test_a_real_server_that_stopped_and_came_back_is_mended_from_the_card_and_its_page(direct_server_with_data):  # noqa: F811
    """Only the server's own list makes a place say that it answers: asked while it is down, it is said to be stopped
    still; started again on the same address, one press brings the card's row, or the server's page, back to rest. The
    page's button comes and goes without moving what stands under it."""
    from playwright.sync_api import expect, sync_playwright

    from tests._mcp_loopback import _Synthetic, start_asgi

    running = []
    port = start_asgi(_Synthetic("http", {}), running)
    notes = {"id": "notes", "name": "Notes", "enabled": True, "transport": "streamable_http", "url": f"http://127.0.0.1:{port}/mcp"}
    post = """async ([url, body]) => (await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})).json()"""

    def stop():
        server, thread = running[-1]
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1087, "height": 740})
        try:
            page.goto(direct_server_with_data["url"], wait_until="domcontentloaded", timeout=30_000)
            page.evaluate(post, ["/api/settings", {"MCP_ENABLED": True, "MCP_SERVERS": [notes]}])
            assert page.evaluate(post, ["/api/mcp/refresh", {"server_id": "notes"}])["tool_count"] == 1
            stop()
            assert page.evaluate(post, ["/api/mcp/refresh", {"server_id": "notes"}])["ok"] is False
            card = show_card(page, timeout=30_000)
            row = card.locator('[data-need-id="notes"]')
            title, note, button = row.locator(".ui-row-title"), row.locator(".ui-row-meta"), row.locator("[data-need-action]")
            expect(title).to_have_text("Notes stopped", timeout=20_000)
            expect(note).to_have_text("Its tools could not be listed")
            button.click()
            expect(note).to_have_text("Its tools still could not be listed", timeout=30_000)
            expect(button).to_have_text("Reconnect")
            capture(page, "mcp-real-server-still-down")
            start_asgi(_Synthetic("http", {}), running, port=port)
            button.click()
            expect(title).to_have_text("Notes answers again", timeout=30_000)
            expect(note).to_have_text("1 tool")
            expect(button).to_have_count(0)
            capture(page, "mcp-real-server-again")
            show_page(page, "widgets")
            show_page(page, "settings")
            expect(row).to_have_count(0)

            own = open_settings(page, "tools/notes")
            state, mend = own.locator("[data-mcp-state]"), own.locator("[data-mcp-mend]")

            def under():  # how far the first card stands below the lead's top, wherever the page is scrolled
                return own.locator(".ui-card").first.bounding_box()["y"] - own.locator("[data-mcp-lead]").bounding_box()["y"]

            expect(state).to_contain_text("1 tool · listed")
            expect(mend).to_be_hidden()
            rest = under()
            stop()
            own.locator("[data-mcp-refresh]").click()
            expect(state).to_have_text("Stopped · its tools could not be listed", timeout=30_000)
            expect(mend).to_be_visible()
            assert under() == rest
            capture(page, "mcp-real-server-page-down")
            start_asgi(_Synthetic("http", {}), running, port=port)
            mend.click()
            expect(state).to_have_text("Answers again · 1 tool", timeout=30_000)
            expect(mend).to_be_hidden()
            assert under() == rest
        finally:
            browser.close()
            stop()
