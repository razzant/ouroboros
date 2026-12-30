"""Approved floating shell on the real SPA, with isolated HTTP/WS fixture data."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from ouroboros.consciousness_view import describe_consciousness_state
from tests._phone_room_shared import shot, telegram_sdk
from tests._shell_navigation import close_place
from tests.test_design_system_gate_browser import open_nav, rest
from tests.test_room_work_browser import OTHER_PROJECT, PROJECT, Transport, activity, progress, reading, settle_frames
from tests.test_subscription_setup_browser import PREVIEW_SCOPE, capture, subscription_ui as subscription_ui
from tests.test_window_chrome_browser import record

pytestmark = [pytest.mark.ui_browser]


@pytest.fixture(params=["chromium", "webkit"])
def shell_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    ui["engine_version"] = ui["page"].context.browser.version
    return ui


@pytest.fixture
def chromium_ui(request, monkeypatch):
    # Only Chromium's protocol drives a real file drag (WebKit has no such door), so those cases are collected there
    # alone: a case skipped in the other engine is a red one in the lane.
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = "chromium"
    ui["engine_version"] = ui["page"].context.browser.version
    return ui


def _gap_history(page, transport):
    reads = []

    def history(route):
        chat_id = int(parse_qs(urlparse(route.request.url).query).get("chat_id", ["1"])[0])
        reads.append(chat_id)
        route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": transport.history[chat_id], "progress": [],
                            "has_more": True, "page_cursor": "recent", "next_cursor": "older"})

    page.route("**/api/chat/history*", history)
    return reads


# A room tells its history gap at the head of its loaded window and raises no notice of it over its newest rows (#2886,
# U021). Every notice the page's stack ever holds is kept, so "none" covers the whole flow, not one instant; only notices
# about the gap count (this fixture's first Main read can also fail before its answer, which is a notice of its own).
_ROOM_NOTICES = """window.__roomNotices = [];
new MutationObserver(() => document.querySelectorAll('#toast-stack .toast').forEach(toast => {
    if (!window.__roomNotices.includes(toast)) window.__roomNotices.push(toast);
})).observe(document, {childList: true, subtree: true});"""


def _room_notices(page):
    page.wait_for_function("""() => [...document.getAnimations()].every(a =>
        a.effect?.getTiming().iterations === Infinity || a.playState !== 'running')""")
    page.wait_for_timeout(250)
    return page.evaluate("window.__roomNotices.map(toast => toast.textContent).filter(text => /gaps|not loaded/.test(text))")


def _gap_heads_history(page, host):
    return page.evaluate("""host => {
        const edge = document.querySelector(host + ' .chat-load-older');
        return {heads: Boolean(edge) && edge.parentElement.firstElementChild === edge,
                note: edge?.querySelector(':scope > .chat-load-older-note')?.textContent || ''};
    }""", host)


@pytest.mark.parametrize("sheet", [False, True], ids=["window", "sheet"])
def test_a_main_first_opened_under_a_place_reads_once_and_tells_its_gap_at_its_head(shell_ui, sheet):
    page = shell_ui["page"]
    if sheet:
        page.set_viewport_size({"width": 390, "height": 844})
    page.add_init_script(_ROOM_NOTICES)
    transport = Transport(page, history={1: reading(14)})
    reads = _gap_history(page, transport)
    page.goto(shell_ui["url"] + "/#settings")
    page.wait_for_selector("#page-settings.active")
    # Main goes on living under a window and reads as it would alone; under a phone's sheet it rests until it is shown.
    # Either way nothing of it is said over the place.
    page.wait_for_timeout(1500)
    hidden_notices = page.locator("#toast-stack .toast").count()
    hidden_reads = list(reads)
    close_place(page)
    page.wait_for_selector("#page-chat .chat-load-older-note")
    shown = _room_notices(page)
    edge = _gap_heads_history(page, "#page-chat")
    first_show = len(reads)
    capture(page, f"hidden-main-shown-{shell_ui['engine']}")
    record(f"hidden-main-{sheet}-{shell_ui['engine']}", {"hidden_notices": hidden_notices, "shown_notices": shown,
                                               "hidden_reads": hidden_reads, "reads_after": len(reads), **edge})
    assert hidden_notices == 0, "a covered room raises no notice"
    assert hidden_reads == ([] if sheet else [1]), "a room under a sheet reads no history, one under a window its own once"
    assert shown == [], "a shown room tells its gap at the head of its history, never as a notice over its newest rows"
    assert edge["heads"] and "gaps" in edge["note"], edge
    assert reads == [1], "showing the room reads its history once"
    open_nav(page, "settings")
    close_place(page)
    assert _room_notices(page) == []
    assert "gaps" in page.locator("#page-chat .chat-load-older-note").inner_text()
    assert _gap_heads_history(page, "#page-chat")["heads"], "the returned room keeps its gap at the head of its history"
    assert len(reads) - first_show <= (1 if sheet else 0), ("a room that rested catches up with at most one read, one that lived with none", reads)


@pytest.mark.parametrize("chat_id", [1, 42])
def test_delayed_gap_waits_for_drawer_close_without_another_history_read(shell_ui, chat_id):
    page = shell_ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    page.add_init_script(_ROOM_NOTICES)
    transport = Transport(page, projects=[PROJECT], history={1: reading(14), 42: reading(14, room="Project")})
    pending, reads = [], []

    def history(route):
        room = int(parse_qs(urlparse(route.request.url).query).get("chat_id", ["1"])[0])
        reads.append(room)
        if room == chat_id:
            pending.append(route)
        else:
            route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": transport.history[room], "progress": [], "has_more": False})

    page.route("**/api/chat/history*", history)
    page.goto(shell_ui["url"])
    page.wait_for_selector("#chat-input")
    host = "#page-chat" if chat_id == 1 else "#project-panel"
    if chat_id == 42:
        page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECT)
        page.wait_for_selector("#project-panel.open .chat-input")
    before_drawer = page.locator('#toast-stack .toast').all_text_contents()
    page.locator(f"{host} [data-mobile-nav-toggle]").click()
    page.wait_for_function("document.body.classList.contains('nav-drawer-open') && window.__ouroLayers.top() === 'drawer'")
    assert pending, "the response must still be held when the drawer opens"
    for route in pending:
        route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": transport.history[chat_id], "progress": [],
                            "has_more": True, "page_cursor": "recent", "next_cursor": "older"})
    page.wait_for_function("host => document.querySelector(host + ' .chat-load-older-note')?.textContent.includes('gaps')", arg=host)
    hidden = page.locator("#toast-stack .toast").count()
    facts = page.evaluate("""async host => ({bodyClass: document.body.className,
        inert: Boolean(document.querySelector(host).closest('[inert]')), top: window.__ouroLayers.top(),
        guardServed: (await (await fetch('/static/modules/chat.js')).text()).includes("!messagesDiv.closest('[inert]')")})""", host)
    record(f"drawer-gap-hidden-{chat_id}-{shell_ui['engine']}", {"notices": hidden, "reads": reads, "before_drawer": before_drawer,
        "after_text": page.locator('#toast-stack .toast').all_text_contents(), **facts})
    assert hidden == 0, "a drawer-covered room raises no notice"
    before = len(reads)
    page.keyboard.press("Escape")
    page.wait_for_function("!document.body.classList.contains('nav-drawer-open')")
    page.wait_for_selector(f"{host} .chat-load-older-note")
    exposed = _room_notices(page)
    edge = _gap_heads_history(page, host)
    capture(page, f"drawer-gap-shown-{chat_id}-{shell_ui['engine']}")
    assert exposed == [], "an exposed room tells its gap at the head of its history, never as a notice over its newest rows"
    assert edge["heads"] and "gaps" in edge["note"], edge
    assert len(reads) == before, "exposing the room must not fetch or move the history"
    page.locator(f"{host} [data-mobile-nav-toggle]").click()
    page.keyboard.press("Escape")
    page.wait_for_function("!document.body.classList.contains('nav-drawer-open')")
    assert _room_notices(page) == []
    assert len(reads) == before


def test_project_header_reserve_is_spent_once_in_each_flow_state(shell_ui):
    page = shell_ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    transport = Transport(page, projects=[PROJECT], history={1: reading(14), 42: reading(14, room="Project")})
    _gap_history(page, transport)
    page.goto(shell_ui["url"])
    page.wait_for_selector("#chat-input")
    page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECT)
    page.wait_for_selector("#project-panel.open .chat-messages .chat-bubble")
    page.wait_for_selector("#project-panel .rw-trigger")
    page.wait_for_timeout(400)
    # A room's history facts live at its feed's edge and its events in the page's notice: the Project's header keeps
    # one reserve, the bar's, in each state; with the keyboard up the feed still passes under the floating bar (owner
    # 27.11, the keyboard's variant A).
    states = page.evaluate("""() => {
        const panel = document.querySelector('#project-panel'), bar = panel.querySelector('.project-panel-bar');
        const feed = panel.querySelector('.chat-messages');
        const facts = () => ({barBottom: bar.getBoundingClientRect().bottom,
            feedTop: feed.getBoundingClientRect().top, feedPadding: parseFloat(getComputedStyle(feed).paddingTop)});
        const normal = facts();
        document.body.classList.add('keyboard-open'); const keyboard = facts(); document.body.classList.remove('keyboard-open');
        return {normal, keyboard};
    }""")
    record(f"project-flow-{shell_ui['engine']}", states)
    assert states["normal"]["feedPadding"] >= 50
    assert states["keyboard"]["feedPadding"] == states["normal"]["feedPadding"], states
    assert states["keyboard"]["feedTop"] < states["keyboard"]["barBottom"] - 40, ("the feed runs under the bar", states)


def test_hidden_main_does_not_take_visible_projects_notice(shell_ui):
    page = shell_ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    page.add_init_script(_ROOM_NOTICES)
    transport = Transport(page, projects=[PROJECT], history={1: reading(14), 42: reading(14, room="Project")})
    reads = _gap_history(page, transport)
    page.goto(shell_ui["url"] + "/#settings")
    page.wait_for_selector("#page-settings.active")
    page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECT)
    page.wait_for_selector("#project-panel.open .chat-load-older-note")
    edge = _gap_heads_history(page, "#project-panel")
    assert _room_notices(page) == [], "neither the hidden Main nor the shown Project raises a notice of its own"
    assert edge["heads"] and "gaps" in edge["note"], edge
    # On a phone the Project covers Main whole, so Main still reads nothing (5e72b85224) and has no gap to tell yet.
    assert 1 not in reads, reads
    # The reference was a jump from Settings (DESIGN "Layers and dismissal"): the room's × returns there; Main is
    # then chosen in the drawer.
    page.click("#project-panel-close")
    page.wait_for_function("!document.body.classList.contains('project-panel-open')")
    page.wait_for_selector("#page-settings.active")
    open_nav(page, "chat")
    page.wait_for_function("document.querySelector('#page-chat .chat-load-older-note')?.textContent.includes('gaps')")
    assert _room_notices(page) == [], "Main shown after the Project tells its gap at its head, never as a notice"
    assert _gap_heads_history(page, "#page-chat")["heads"]


def test_a_jumped_project_returns_to_its_reference_with_the_ring_of_the_close(shell_ui):
    """A reference opens its Project as a jump (DESIGN "Layers and dismissal"): Escape closes the room to the reference
    with the keyboard's ring, as a Settings return does; ×, a pointer's close, returns there with none."""
    page = shell_ui["new_page"](viewport={"width": 1087, "height": 744})
    Transport(page, projects=[PROJECT], history={1: reading(14), 42: reading(14, room="Project")})
    page.goto(shell_ui["url"])
    page.wait_for_selector("#chat-input")
    page.evaluate("""async (project) => {
        const { projectReference } = await import('/static/modules/project_reference.js');
        const button = projectReference(project);
        button.id = 'jump-reference';
        document.querySelector('#page-chat').append(button);
    }""", {"id": PROJECT["id"], "name": PROJECT["name"]})
    returned = """() => { const el = document.getElementById('jump-reference');
        return {focused: el === document.activeElement, input: el.dataset.returnFocus || '',
                ring: getComputedStyle(el).outlineStyle, layers: window.__ouroLayers.ids()}; }"""
    for close, expected in (("Escape", {"focused": True, "input": "keyboard", "ring": "solid", "layers": []}),
                            ("×", {"focused": True, "input": "pointer", "ring": "none", "layers": []})):
        page.locator("#jump-reference").focus()
        page.keyboard.press("Enter")
        page.wait_for_function("() => /^page-return-\\d+,project$/.test(window.__ouroLayers.ids().join())")
        page.wait_for_selector("#project-panel.open .chat-input")
        if close == "Escape":
            page.keyboard.press("Escape")
        else:
            page.locator("#project-panel-close").click()
        page.wait_for_function("() => !document.body.classList.contains('project-panel-open')")
        page.wait_for_function("() => document.activeElement?.id === 'jump-reference'")
        assert page.evaluate(returned) == expected, close


@pytest.mark.parametrize("chat_id,keyboard", [(1, False), (1, True), (42, False), (42, True)])
def test_work_navigation_clears_persistent_history_error(shell_ui, chat_id, keyboard):
    page = shell_ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    rows = [*reading(14), progress("gap-work", "Comparing sources.", 30, suggested_name="Compare sources"),
            *reading(14, minute=35)]
    Transport(page, projects=[PROJECT], history={1: rows, 42: rows},
              activities=[activity("gap-work", chat_id=chat_id, **({"project_id": PROJECT["id"]} if chat_id == 42 else {}))])

    def history(route):
        query = parse_qs(urlparse(route.request.url).query)
        if query.get("cursor"):
            route.fulfill(status=503, json={"error": "History read failed"})
        else:
            route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": rows, "progress": [], "has_more": True,
                                "page_cursor": "recent", "next_cursor": "older"})

    page.route("**/api/chat/history*", history)
    page.goto(shell_ui["url"])
    page.wait_for_selector("#chat-input")
    host = "#page-chat" if chat_id == 1 else "#project-panel"
    if chat_id == 42:
        page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECT)
        page.wait_for_selector("#project-panel.open .chat-input")
    if keyboard:
        page.evaluate("document.body.classList.add('keyboard-open')")
    page.locator(f"{host} .chat-load-older-btn").click()
    page.locator("#toast-stack .toast").wait_for(state="visible")  # the failed read is the page's notice
    told = page.evaluate("""host => { const toast = document.querySelector('#toast-stack .toast');
        return {classes: [...toast.classList], role: toast.getAttribute('role'), action: Boolean(toast.querySelector('.toast-action')),
                words: toast.querySelector('.toast-words').textContent,
                edge: document.querySelector(host + ' .chat-load-older-btn').textContent,
                note: document.querySelector(host + ' .chat-load-older-note').textContent}; }""", host)
    # Its kind's tone and role (a failure: the danger tone, an alert), no action of its own; Retry and the words at the edge.
    assert "toast-danger" in told["classes"] and told["role"] == "alert" and not told["action"], told
    assert told["edge"] == "Retry loading messages" and "could not be loaded" in told["note"], told
    page.locator(f"{host} .rw-trigger").click()
    # The room's work sheet covers it: the room's notice leaves rather than lie over the sheet's rows.
    page.wait_for_function("() => !document.querySelector('#toast-stack .toast:not(.is-hiding)')")
    page.locator(f'{host} .rw-row[data-id="gap-work"] .rw-main').click()
    page.wait_for_function("host => document.querySelector(host + ' .rw-shade:not(.cx-shade)').hidden", arg=host)
    facts = page.evaluate("""host => {
        const root = document.querySelector(host);
        const card = root.querySelector('.chat-live-card[data-task-id="gap-work"]');
        const box = card.getBoundingClientRect(), bar = root.querySelector('.chat-page-header, .project-panel-bar');
        const x = box.left + box.width / 2, y = Math.max(box.top, bar.getBoundingClientRect().bottom) + 12;
        return {card: box.top, bar: bar.getBoundingClientRect().bottom, hit: card.contains(document.elementFromPoint(x, y)),
                notices: document.querySelectorAll('#toast-stack .toast:not(.is-hiding)').length};
    }""", host)
    record(f"work-navigation-error-{chat_id}-{keyboard}-{shell_ui['engine']}", facts)
    capture(page, f"work-navigation-error-{chat_id}-{keyboard}-{shell_ui['engine']}")
    assert facts["card"] >= facts["bar"] - 1 and facts["hit"], facts  # the destination is reached, nothing covers it
    assert facts["notices"] == 0, facts


def test_gap_translation_reaches_both_in_feed_copies(shell_ui):
    page = shell_ui["page"]
    transport = Transport(page, history={1: reading(14)})
    _gap_history(page, transport)
    translated = "Часть сохранённой истории не загружена. В показанных сообщениях могут быть пропуски."
    failed = "Часть сохранённой истории загрузить не удалось."
    inexact = "Сохранённое место не удалось восстановить точно."
    payload = {"language": "ru", "english": False, "entries": {
        "code:history.gap": {"text": translated},
        "Some saved history could not be loaded.": {"text": failed},
        "Saved position could not be restored exactly.": {"text": inexact}}}
    page.route("**/api/ui/i18n*", lambda route: route.fulfill(json=payload))
    page.goto(shell_ui["url"])
    page.wait_for_selector("#page-chat .chat-load-older-note")
    page.wait_for_function("text => document.querySelector('#page-chat .chat-load-older-note').textContent === text",
                           arg=translated, timeout=3000)
    # The real producer, with a failed read and an inexact return at once: the separate gap copy, and both lasting event
    # sentences at the edge in the interface's language, before and after the notices have gone (they are made in that
    # language where they are made, as the notices' words are).
    result = page.evaluate("""async () => {
        const {createHistoryControls} = await import('/static/modules/chat_render_batch.js');
        const feed = document.createElement('div'); feed.className = 'chat-messages';
        document.body.append(feed);
        const told = [];
        const controls = createHistoryControls(feed, { isVisible: () => true,
            notify: (text) => { told.push(text); return { dispose() {} }; } });
        controls.render({initialized: true, error: new Error('read failed')}, {gaps: true}, true);
        const read = () => ({gap: feed.querySelector('.chat-history-gap').textContent,
                             edge: feed.querySelector('.chat-load-older-note').textContent});
        const before = read();
        controls.hideNotice();
        const after = read();
        controls.destroy(); feed.remove(); return {before, after, told};
    }""")
    assert result["before"]["gap"] == translated, result
    for state in ("before", "after"):
        assert result[state]["edge"] == f"{failed} {inexact}", result
    assert result["told"] == [failed, inexact], result


@pytest.mark.parametrize("width,theme", [(375, "dark"), (375, "light"), (1100, "dark"), (1100, "light"),
                                       (390, "dark"), (390, "light"), (1280, "dark"), (1280, "light")])
def test_floating_headers_gap_notice_and_immediate_selection(shell_ui, tmp_path, width, theme):
    ui = shell_ui
    page = ui["new_page"](viewport={"width": width, "height": 844}, has_touch=width < 720,
                          device_scale_factor=2 if width == 390 else 1)
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}');")
    project = {**PROJECT, "name": "Floating shell — a long project title that must yield to its status"}
    transport = Transport(page, projects=[project], activities=[
        activity("main-work", "thinking"),
        activity("project-work", "thinking", chat_id=42, project_id=project["id"]),
    ], history={1: reading(14), 42: reading(14, room="Project")})
    # Consciousness sleeps until its next wake: the bar's chip says it and opens its Shade.
    census = transport.body
    next_wake = datetime.now(timezone.utc) + timedelta(hours=1)
    transport.body = lambda **kwargs: {**census(**kwargs), "bg_consciousness_enabled": True,
                                       "bg_consciousness_state": describe_consciousness_state(
                                           {"next_wake_at": next_wake.isoformat(), "spent_24h_usd": 1.5, "daily_usd": 20}, True)}

    def history(route):
        chat_id = int(parse_qs(urlparse(route.request.url).query).get("chat_id", ["1"])[0])
        route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": transport.history[chat_id], "progress": [],
                            "has_more": True, "page_cursor": "recent", "next_cursor": "older"})

    page.route("**/api/chat/history*", history)
    page.route("**/api/consciousness", lambda route: route.fulfill(json={"enabled": True, "recent_wakes": []}))
    try:
        page.goto(ui["url"] + "/")
        page.wait_for_selector("#page-chat .rw-trigger")
        page.wait_for_function("document.querySelector('#page-chat .chat-load-older-note')?.textContent.includes('gaps')")
        assert page.locator(".toast").count() == 0, "Main tells its gap at the head of its history"
        facts = page.evaluate("""() => {
            const header = document.querySelector('#page-chat .chat-page-header');
            return {background: getComputedStyle(header).backgroundColor,
                edge: (t => t.maskImage || t.webkitMaskImage)(getComputedStyle(header.querySelector(':scope > .room-edge[data-edge="tint"]'))),
                edgeEvents: getComputedStyle(header.querySelector(':scope > .room-edge[data-edge="tint"]')).pointerEvents};
        }""")
        # The bar paints nothing of its own; under its capsules lies the room's edge (DESIGN "A room's edges"), no press.
        assert facts["background"] == "rgba(0, 0, 0, 0)"
        assert "linear-gradient" in facts["edge"] and facts["edgeEvents"] == "none", facts
        assert "Shown messages may have gaps" in page.locator("#page-chat .chat-load-older-note").inner_text()
        # The consciousness chip opens its list without activating a command.
        page.click("#page-chat .cx-chip:not([hidden])")
        page.locator('#page-chat .cx-shade .cx-toggle').click(trial=True)
        if theme == 'dark':
            # The chip's list is opaque like the work list: its base layer at full alpha (DESIGN principle 2).
            backing = page.locator('#page-chat .cx-shade').evaluate("el => getComputedStyle(el).backgroundColor")
            assert backing.startswith('rgb('), backing
        page.screenshot(path=str(tmp_path / f"main-shade-{width}-{theme}.png"))
        capture(page, f"main-shade-{width}-{theme}-{ui['engine']}")
        if width == 390:
            evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", tmp_path))
            page.locator('#page-chat .chat-page-header').screenshot(
                path=str(evidence / f"header-2x-{theme}-{ui['engine']}.png"))
            # Readable local backing must survive a browser that does not blur the transcript.
            no_blur = page.add_style_tag(content=".chat-page-header :is(.app-page-title-row, .ui-chrome-control) { backdrop-filter: none !important; -webkit-backdrop-filter: none !important; }")
            capture(page, f"main-no-blur-{width}-{theme}-{ui['engine']}")
            facts["capsuleBackingWithoutBlur"] = page.locator('#page-chat .app-page-title-row').evaluate(
                "el => ({color: getComputedStyle(el).backgroundColor, image: getComputedStyle(el).backgroundImage})")
            no_blur.evaluate("el => el.remove()")
        page.click("#page-chat .cx-chip")
        page.wait_for_selector("#page-chat .cx-shade", state="hidden")
        if width < 720:
            page.click('#page-chat [data-mobile-nav-toggle]')
            page.wait_for_function("window.__ouroLayers.top() === 'drawer'")
        page.locator(f'[data-project-id="{project["id"]}"]').first.click()
        page.wait_for_selector("#project-panel:not([hidden]) .rw-trigger")
        page.wait_for_function("!document.body.classList.contains('nav-drawer-open')")
        assert page.locator(".shell-pill").count() == 0
        page.wait_for_function("document.querySelector('#project-panel .chat-load-older-note')?.textContent.includes('gaps')")
        assert page.locator(".toast").count() == 0, "the arriving room raises no notice of its own"
        page.wait_for_function("""() => [...document.getAnimations()].every(a =>
            a.effect?.getTiming().iterations === Infinity || a.playState !== 'running')""")
        geometry = page.locator("#project-panel").evaluate("""panel => {
            const rect = s => panel.querySelector(s).getBoundingClientRect();
            return {capsule: rect('.app-page-title-row'), title: rect('.app-page-title'),
                mark: rect('.status-mark'), trigger: rect('.rw-trigger'), close: rect('#project-panel-close')};
        }""")
        # The mark ends the capsule as far in as the name starts it.
        lead = geometry["title"]["left"] - geometry["capsule"]["left"]
        assert abs(geometry["capsule"]["right"] - geometry["mark"]["right"] - lead) <= 2, geometry
        assert geometry["mark"]["left"] - geometry["title"]["right"] >= 4
        if width < 720:
            assert geometry["trigger"]["height"] >= 44
        title = page.locator('#project-panel .app-page-title')
        title.click()
        page.wait_for_selector('#project-panel .rw-shade:not(.cx-shade):not([hidden])')
        title.click()
        page.wait_for_selector('#project-panel .rw-shade:not(.cx-shade)', state='hidden', timeout=2000)
        page.locator("#project-panel .rw-trigger").focus()
        page.keyboard.press("Enter")
        page.wait_for_selector("#project-panel .rw-shade:not(.cx-shade):not([hidden])")
        page.screenshot(path=str(tmp_path / f"project-shade-{width}-{theme}.png"))
        capture(page, f"project-shade-{width}-{theme}-{ui['engine']}")
        record(f"floating-{width}-{theme}-{ui['engine']}", {"main": facts, "project": geometry,
                                                         "engine_version": ui["engine_version"]})
        page.keyboard.press("Escape")
        assert page.locator("#project-panel .rw-trigger").evaluate("el => el === document.activeElement")
    finally:
        page.close()


def _addressed(chat_id, room):
    """Rows with durable addresses, so each answer carries its action strip (Reply, Copy); answers of every length put
    their actions at many places across the room."""
    rows = []
    for index in range(32):
        for second, role in ((0, "user"), (30, "assistant")):
            ts = f"2026-10-14T09:{index:02d}:{second:02d}Z"
            text = (f"{room} question {index}?" if role == "user"
                    else f"{room} answer {index}. " + "n" * (2 * index))
            rows.append({"role": role, "text": text, "content": text, "ts": ts, "chat_id": chat_id,
                         "history_id": f"{room}-{index}-{second}", "row_address": f"row:{chat_id}@{ts}#{index:02d}{second:02d}aaaaaaaa"})
    return rows


# The room's bar and its feed; `lift` lifts the bar's strip (the case without it). The capsule row ends at the lower
# side of the bar's visible capsules, read from their own boxes (page_header.js names the same set).
ROOM_BAR = """([room, lift]) => {
    const scope = room === 'project' ? document.querySelector('#project-panel') : document.querySelector('#page-chat');
    const bar = scope.querySelector(room === 'project' ? '.project-panel-bar' : '.chat-page-header');
    let style = document.getElementById('lift-bar-strip');
    if (!style) { style = document.createElement('style'); style.id = 'lift-bar-strip'; document.head.append(style); }
    style.textContent = lift ? ':is(.chat-page-header, .project-panel-bar)::after { content: none !important; }' : '';
    const strip = getComputedStyle(bar, '::after');
    return { top: bar.getBoundingClientRect().top, bottom: bar.getBoundingClientRect().bottom,
        capsules: Math.max(...[...bar.querySelectorAll('.chat-header-btn, .cx-chip, .rw-trigger, .shell-icon-control, .chat-budget-pill')]
            .filter((c) => c.getClientRects().length && !c.closest('.rw-surface, .cx-shade')).map((c) => c.getBoundingClientRect().bottom)),
        strip: strip.content, strip_height: parseFloat(strip.height) };
}"""
# Scrolls the feed until a message's action (Reply, Copy and the like) has its middle `dy` px below the capsule row's
# lower side (negative: inside the row) and returns a point on it, between two of the bar's capsules (in a gap of the
# row, clear of both by a finger's reach where the pointer is coarse), where a press would reach the action: the gaps
# are read from the capsules' own boxes, so the point does not hang on where a caption happens to put one. Each `dys`
# offset is tried on the newest actions first; null when no action crosses a gap.
EXPOSE = """async ([room, dys, target]) => {
    const frames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const scope = room === 'project' ? document.querySelector('#project-panel') : document.querySelector('#page-chat');
    const feed = scope.querySelector('.chat-messages, #chat-messages');
    const bar = scope.querySelector(room === 'project' ? '.project-panel-bar' : '.chat-page-header');
    const edge = target ?? bar.querySelector(':scope > .room-edge[data-edge="tint"]').getBoundingClientRect().bottom;
    const capsules = [...bar.querySelectorAll('.chat-header-btn, .cx-chip, .rw-trigger, .shell-icon-control, .chat-budget-pill, .app-page-title-row')]
        .filter((c) => c.getClientRects().length).map((c) => c.getBoundingClientRect()).sort((a, b) => a.left - b.left);
    const reach = matchMedia('(pointer: coarse)').matches ? 8 : 0;
    const gaps = [];
    let end = bar.getBoundingClientRect().left;
    for (const c of capsules) { if (c.left - end > 2 * reach + 1) gaps.push([end + reach, c.left - reach]); end = Math.max(end, c.right); }
    if (bar.getBoundingClientRect().right - end > 2 * reach + 1) gaps.push([end + reach, bar.getBoundingClientRect().right - reach]);
    const actions = [...feed.querySelectorAll(':is(.chat-message-actions, .system-message-actions) button')].reverse();
    for (const dy of dys) for (const action of actions) {
        if (!action.getClientRects().length) continue;
        let r = action.getBoundingClientRect();
        const crossing = gaps.find(([a, b]) => r.left + 2 < b && a < r.right - 2);
        if (!crossing) continue;
        feed.scrollTop += r.top + r.height / 2 - (edge + dy);
        await frames();  // a row asleep off screen (chat_row_sleep.js) wakes for hit testing at the next frame
        r = action.getBoundingClientRect();
        const y = r.top + r.height / 2;
        if (Math.abs(y - (edge + dy)) > 1) continue;
        const x = (Math.max(r.left + 2, crossing[0]) + Math.min(r.right - 2, crossing[1])) / 2;
        if (action.contains(document.elementFromPoint(x, y))) return { x, y, name: action.className };
    }
    return null;
}"""
# Every press a feed control receives is recorded and stopped there (a probe of what a real press reaches).
PRESSES = """() => { window.__feedPresses = []; document.addEventListener('click', (event) => {
    const control = event.target instanceof Element ? event.target.closest('button, a[href], [role="button"]') : null;
    if (!control || !control.closest('.chat-messages, #chat-messages')) return;
    window.__feedPresses.push(control.className); event.preventDefault(); event.stopPropagation(); }, true); }"""
TAKEN = "() => window.__feedPresses.splice(0).length"
AT = """([x, y]) => { const at = document.elementFromPoint(x, y);
    return { feed: Boolean(at?.closest('.chat-messages, #chat-messages')), bar: Boolean(at?.closest('.chat-page-header, .project-panel-bar')) }; }"""
# Every focus the keyboard lands on inside the feed, and how far it stands below the bar.
FOCUS = """(room) => { const scope = room === 'project' ? document.querySelector('#project-panel') : document.querySelector('#page-chat');
    const el = document.activeElement, feed = scope.querySelector('.chat-messages, #chat-messages');
    if (!feed.contains(el)) return null;
    const bar = scope.querySelector(room === 'project' ? '.project-panel-bar' : '.chat-page-header').getBoundingClientRect();
    return { name: el.className || el.localName, below: el.getBoundingClientRect().top - bar.bottom }; }"""


def _fixed_wake(page, transport):
    # The server checks the deadline against its real clock. Give the browser a
    # fixed midday tomorrow so the wake is still ahead and on the same displayed day.
    noon = (datetime.now(timezone.utc) + timedelta(days=1)).replace(hour=12, minute=15, second=0, microsecond=0)
    page.clock.set_fixed_time(noon)
    census = transport.body
    transport.body = lambda **kwargs: {**census(**kwargs), "bg_consciousness_state": describe_consciousness_state(
        {"next_wake_at": (noon + timedelta(hours=1)).isoformat()}, True)}


# A phone's Project bar leaves 8 px between its capsules, where a finger's press snaps onto a capsule anyway: its narrow
# room is pressed with a mouse (a narrow browser window), whose press lands where it is aimed.
@pytest.mark.parametrize("width,room,host,touch", [(1100, "main", "", False), (1440, "project", "", False),
                                                  (390, "main", "", True), (390, "project", "", False),
                                                  (390, "main", "typing", True), (390, "main", "telegram", True)])
def test_the_room_bar_takes_presses_across_its_capsule_row(shell_ui, width, room, host, touch):
    """A message's actions scrolled behind the room's bar show between its capsules but do not act there: the bar's
    strip takes a real press (a mouse on a desk, a finger on a phone) across the capsule row on every surface, down to
    the capsules' lower side and no further, so a control just below it keeps its press and a capsule its own. The
    keyboard never leaves a focused feed control behind the bar, and a wheel over the feed scrolls it (DESIGN "A room's
    edges")."""
    page = shell_ui["new_page"](viewport={"width": width, "height": 844}, has_touch=touch, timezone_id="UTC")
    transport = Transport(page, projects=[PROJECT], history={1: _addressed(1, "Main"), 42: _addressed(42, "Project")})
    census = transport.body
    _fixed_wake(page, transport)
    if room == "main" and width < 720:
        # A phone's Main bar holds its title, the consciousness chip and Panic nearly edge to edge: the fonts alone decide
        # whether a gap is left between them (a Linux runner's leave none). Its case is a host whose answers carry no
        # consciousness facts (an older one): the chip stays hidden, as before its first facts, and the gap between the
        # title and Panic stands, with a message's action in it, whatever the fonts.
        transport.body = lambda **kwargs: {key: value for key, value in census(**kwargs).items()
                                           if not key.startswith("bg_consciousness")}
    page.add_init_script(f"({PRESSES})()")
    if host == "telegram":
        # Move the capsule edge by 12px without resizing the bar. The tap halfway across the newly protected
        # band is then 6px from either edge, the same reach inside the strip as on the other phones.
        page.add_init_script(telegram_sdk(insets={"top": 23}, content={"top": 70}))
    facts = {"engine": shell_ui["engine"], "width": width, "room": room, "host": host, "touch": touch}
    feed = "#project-panel .chat-messages" if room == "project" else "#chat-messages"
    press = page.touchscreen.tap if touch else page.mouse.click
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-input")
        if room == "project" and width >= 720:
            # A docked Project as wide as the owner drags it, so its bar has room between its capsules.
            page.evaluate("() => document.documentElement.style.setProperty('--project-panel-width', '900px')")
        if room == "project":
            page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECT)
            page.wait_for_selector("#project-panel.open .rw-trigger")
        page.wait_for_selector(f"{feed} .chat-message-reply")
        if host == "typing":
            page.evaluate("() => document.body.classList.add('keyboard-open')")
        probe = [room, [-6, -12, -18, -3]]
        if host == "telegram":
            page.wait_for_function("document.documentElement.dataset.telegramFullscreen === 'active'")
            rest(page)
            before = facts["bar_before_insets"] = page.evaluate(ROOM_BAR, [room, False])
            page.evaluate('window.__tg.insets({top: 47}, {top: 46})')
            rest(page)
            after = page.evaluate(ROOM_BAR, [room, False])
            assert after["bottom"] - after["top"] == pytest.approx(before["bottom"] - before["top"], abs=0.5), (before, after)
            assert after["capsules"] - before["capsules"] == pytest.approx(12, abs=0.5), (before, after)
            # A press in the newly occupied band should be blocked even though the bar's total height did not change.
            probe = [room, [0], (before["capsules"] + after["capsules"]) / 2]
        else:
            page.wait_for_timeout(500)
        if room == "project":
            _wait_for_project_motion(page)
        facts["bar"] = page.evaluate(ROOM_BAR, [room, False])
        # A Reply between the capsules, where a press would reach it were the strip lifted.
        page.evaluate(ROOM_BAR, [room, True])
        point = page.evaluate(EXPOSE, probe)
        page.evaluate(ROOM_BAR, [room, False])
        facts["point"] = point
        if host == "telegram":
            shot(page, f'room-bar-after-equal-height-insets-{shell_ui["engine"]}')
            assert point and before["capsules"] < point["y"] < after["capsules"], (before, after, point)
        assert point, ("the case: a message's action between the capsules", facts)
        # With the strip the press is the bar's.
        facts["at"] = page.evaluate(AT, [point["x"], point["y"]])
        press(point["x"], point["y"])
        page.wait_for_timeout(250)
        facts["held"] = page.evaluate(TAKEN)
        # The case: the same press with the strip lifted reaches the message's action.
        page.evaluate(ROOM_BAR, [room, True])
        press(point["x"], point["y"])
        page.wait_for_timeout(250)
        facts["lifted"] = page.evaluate(TAKEN)
        page.evaluate(ROOM_BAR, [room, False])
        # Just below the capsule row the feed is the feed's.
        below = page.evaluate(EXPOSE, [room, [3]])
        facts["below"] = below
        if below:
            press(below["x"], below["y"])
            page.wait_for_timeout(250)
            facts["below_taken"] = page.evaluate(TAKEN)
        # The keyboard: back through the feed's controls from the newest, then forward again.
        page.evaluate(f"() => {{ const f = document.querySelector('{feed}'); f.scrollTop = f.scrollHeight; }}")
        page.locator(f"{feed} .chat-message-reply").last.focus()
        landings = []
        # WebKit's Tab reaches buttons with Option held, as Safari's does.
        step = "Alt+Tab" if shell_ui["engine"] == "webkit" else "Tab"
        for key in [f"Shift+{step}"] * 14 + [step] * 6:
            page.keyboard.press(key)
            landing = page.evaluate(FOCUS, room)
            if landing:
                landings.append(landing)
        facts["focus"] = landings
        if width >= 720:
            top = page.evaluate(f"() => {{ const f = document.querySelector('{feed}'); f.scrollTop = f.scrollHeight; return f.scrollTop; }}")
            box = page.locator(feed).bounding_box()
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.mouse.wheel(0, -300)
            page.wait_for_timeout(300)
            facts["wheel"] = top - page.evaluate(f"() => document.querySelector('{feed}').scrollTop")
        # A capsule still takes its own press: the status capsule opens the room's list, and Escape closes it.
        scope = "#project-panel" if room == "project" else "#page-chat"
        trigger = page.locator(f"{scope} .rw-trigger").bounding_box()
        press(trigger["x"] + trigger["width"] / 2, trigger["y"] + trigger["height"] / 2)
        page.wait_for_selector(f"{scope} .rw-shade:not(.cx-shade):not([hidden])")
        facts["capsule_opened"] = True
        page.keyboard.press("Escape")
        page.wait_for_selector(f"{scope} .rw-shade:not(.cx-shade)", state="hidden")
        facts["capsule_closed"] = True
    finally:
        record(f"room-bar-row-{room}-{host or 'plain'}-{width}-{shell_ui['engine']}", facts)
        page.close()
    bar = facts["bar"]
    assert bar["strip"] not in ("none", "normal"), facts
    assert abs(bar["top"] + bar["strip_height"] - bar["capsules"]) <= 0.5, ("down to the capsules' lower side", facts)
    assert facts["lifted"] == 1, ("the case: without the strip the press acts on the feed", facts)
    assert facts["at"] == {"feed": False, "bar": True}, ("the point is on the bar", facts)
    assert facts["held"] == 0, ("the bar takes the press", facts)
    if bar["bottom"] - bar["capsules"] >= 3:
        assert facts["below"] and facts["below_taken"] == 1, ("a control just below the capsules keeps its press", facts)
    assert len(facts["focus"]) >= 6, ("the case: the keyboard walks the feed", facts)
    assert all(landing["below"] >= -0.5 for landing in facts["focus"]), ("no focus behind the bar", facts)
    if width >= 720:
        assert facts["wheel"] > 50, ("a wheel over the feed scrolls it", facts)
    assert facts["capsule_opened"] and facts["capsule_closed"], ("a capsule opens its list and it closes", facts)


# Where the keyboard's focus lands in Main's feed: whether the focused control is the topmost thing at its own middle
# (what covers it otherwise: the bar, the composer, the floating Scroll to latest), the feed's scroll and the button.
LANDED = """() => { const el = document.activeElement, feed = document.getElementById('chat-messages');
    if (!feed.contains(el)) return null;
    const r = el.getBoundingClientRect(), at = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    const cover = at?.closest('.chat-scroll-bottom-btn') ? 'scroll to latest' : at?.closest('#chat-input-area') ? 'composer'
        : at?.closest('.chat-page-header') ? 'bar' : at?.outerHTML?.slice(0, 80) || null;
    return { name: el.className, top: r.top, bottom: r.bottom, own: el.contains(at), cover: el.contains(at) ? null : cover,
        scroll: feed.scrollTop, latest: Boolean(document.querySelector('#page-chat .chat-scroll-bottom-btn.visible')) }; }"""


@pytest.mark.parametrize("width,height,touch", [(844, 300, False), (390, 844, True)], ids=["short-desk", "phone-touch"])
def test_keyboard_focus_lands_clear_of_the_bar_and_the_composer_in_a_short_room(shell_ui, width, height, touch):
    """In a short room (a small window, or the room magnification leaves) the keyboard walks a message's actions back
    and forth: the feed scrolls each focused control clear of what floats over both ends of the reading area (its bar
    above; the composer and the Scroll to latest button below), so the control the keyboard reached is the one at its
    own middle (DESIGN "A room's edges"). On a phone by touch ↓ is the finger's 44 px and floats above the composer's
    capsule row: it stays clear too (a keyboard on a phone: an external one, Switch Control)."""
    page = shell_ui["new_page"](viewport={"width": width, "height": height}, has_touch=touch)
    Transport(page, projects=[PROJECT], history={1: _addressed(1, "Main")})
    facts = {"engine": shell_ui["engine"], "landings": []}
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-messages .chat-message-reply")
        page.wait_for_timeout(500)
        # The reader has scrolled back by a wheel, so Scroll to latest stands over the feed's lower end.
        box = page.locator("#chat-messages").bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.mouse.wheel(0, -400)
        page.wait_for_selector("#page-chat .chat-scroll-bottom-btn.visible")
        # Where the feed's end reserve begins for focus, against the top of the composer and of ↓ over it.
        facts["reserve"] = page.evaluate("""() => { const feed = document.getElementById('chat-messages');
            const line = feed.getBoundingClientRect().bottom - parseFloat(getComputedStyle(feed).scrollPaddingBottom);
            const top = (sel) => document.querySelector(sel).getBoundingClientRect().top;
            return { line, button: top('#page-chat .chat-scroll-bottom-btn'), composer: top('#chat-input-area') }; }""")
        page.locator("#chat-messages .chat-message-reply").nth(14).focus()
        # WebKit's Tab reaches buttons with Option held, as Safari's does.
        step = "Alt+Tab" if shell_ui["engine"] == "webkit" else "Tab"
        for key in [f"Shift+{step}"] * 15 + [step] * 31:
            page.keyboard.press(key)
            landing = page.evaluate(LANDED)
            if landing:
                facts["landings"].append({**landing, "key": key})
    finally:
        record(f"room-focus-short-{width}-{shell_ui['engine']}", facts)
        page.close()
    landings = facts["landings"]
    back = [each["scroll"] for each in landings if each["key"].startswith("Shift")]
    forth = [each["scroll"] for each in landings if not each["key"].startswith("Shift")]
    assert len(landings) >= 30 and any(each["latest"] for each in landings), ("the case: a walk with the button shown", facts)
    assert min(back) < back[0] and max(forth) > min(back), ("the case: the walk scrolls to both ends", facts)
    assert [each for each in landings if not each["own"]] == [], ("every focused control is the one at its middle", facts)
    reserve = facts["reserve"]
    assert reserve["line"] <= min(reserve["button"], reserve["composer"]) + 0.5, ("the end reserve clears ↓ and the composer", facts)


# A file dragged over a gap of a room's bar, where its strip takes the pointer: aimed at the middle of the widest gap
# between two capsules, clear of both and of the bar's own ends. `at` names what is met there and `row` everything met
# along the capsules' line, as [what, from, to] (null is past the window's edge); they come back whatever is met, with
# the boxes and each room's staged files. With `release`, and only on the bar itself, the file is let go there: each
# drag event (whether the page cancelled it) and the rooms whose input area shows the drop state.
BAR_DROP = """([scope, barSel, release]) => {
    const host = document.querySelector(scope), bar = host.querySelector(barSel);
    const box = (el) => { const r = el.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; };
    const name = (el) => (!el ? null : el === bar ? 'bar' : el.closest('.chat-messages, #chat-messages') ? 'feed'
        : el.id || el.getAttribute('class') || el.localName);
    const caps = [...bar.querySelectorAll('.chat-header-btn, .cx-chip, .rw-trigger, .shell-icon-control, .chat-budget-pill, .app-page-title-row')]
        .filter((c) => c.getClientRects().length).map(box).sort((a, b) => a[0] - b[0]);
    const line = caps.length ? caps : [box(bar)], [left, , right] = box(bar);
    const y = (Math.min(...line.map((c) => c[1])) + Math.max(...line.map((c) => c[3]))) / 2;
    const row = [];
    for (let px = left + 4; px < right - 4; px += 4) {
        const met = name(document.elementFromPoint(px, y)), run = row.at(-1);
        if (run && run[0] === met) run[2] = px; else row.push([met, px, px]);
    }
    let gap = null, end = line[0][2];
    for (const c of line) { if (c[0] - end > (gap ? gap[1] - gap[0] : 0)) gap = [end, c[0]]; end = Math.max(end, c[2]); }
    const x = gap && (gap[0] + gap[1]) / 2, at = gap && document.elementFromPoint(x, y);
    const rooms = () => [...document.querySelectorAll('#page-chat, .chat-instance-panel')];
    const seen = () => ({ at: name(at), x, y, gap, row, bar: box(bar),
        host: { class: host.className, box: box(host), moving: host.getAnimations().map((motion) => motion.playState) },
        rooms: Object.fromEntries(rooms().map((r) => [r.id, { hidden: r.hidden, staged: r.querySelectorAll('.attach-badge').length }])) });
    if (!release || at !== bar) return seen();
    const transfer = new DataTransfer();
    transfer.items.add(new File(['dropped'], 'dropped.txt', { type: 'text/plain' }));
    const fire = (type) => { const event = new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer,
        clientX: x, clientY: y }); at.dispatchEvent(event); return event.defaultPrevented; };
    const enter = fire('dragenter'), over = fire('dragover');
    const active = rooms().filter((r) => r.querySelector('.drag-active')).map((r) => r.id);
    const drop = fire('drop');
    return { enter, over, drop, active, ...seen() };
}"""


def test_a_file_dropped_on_a_rooms_bar_is_staged_in_the_room_shown(shell_ui):
    """The bar's strip takes the pointer across its capsule row, so a file dragged over a gap of the bar reaches the
    room it stands for: the drop state shows, the drop is the page's own (never the browser's, which would open the
    file), and the file is staged in the room shown. A Project's bar stands beside its page in the panel, which keeps
    other Project rooms hidden there: only the room shown takes it; Main's bar stands in Main's page, as before."""
    page = shell_ui["new_page"](viewport={"width": 1440, "height": 844}, has_touch=False)
    Transport(page, projects=[PROJECT, OTHER_PROJECT], history={1: _addressed(1, "Main"), 42: _addressed(42, "Project"),
                                                              43: _addressed(43, "Other")})
    facts = {"engine": shell_ui["engine"]}
    open_project = "p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))"
    shown_room = "#project-panel.open #panel-pchat-{}:not([hidden])"  # known by its own room: the panel and its bar serve every Project
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-input")
        page.wait_for_selector("#chat-messages .chat-message-reply")
        facts["main"] = page.evaluate(BAR_DROP, ["#page-chat", ".chat-page-header", True])  # before a Project docks beside it
        page.evaluate("() => document.documentElement.style.setProperty('--project-panel-width', '900px')")
        page.evaluate(open_project, PROJECT)
        page.wait_for_selector(shown_room.format(PROJECT["id"]))
        page.evaluate(open_project, OTHER_PROJECT)
        # Evidence alone (#6022): where a slow machine has the panel, its rooms and its bar half a second into the second open.
        page.wait_for_timeout(500)
        facts["early"] = page.evaluate(BAR_DROP, ["#project-panel", ".project-panel-bar", False])
        page.wait_for_selector(shown_room.format(OTHER_PROJECT["id"]) + " .chat-message-reply")
        _wait_for_project_motion(page)
        facts["project"] = page.evaluate(BAR_DROP, ["#project-panel", ".project-panel-bar", True])
        # A status line in the Project room moves the feed's first row up under it; focus follows the same top.
        facts["top"] = page.evaluate("""() => { const room = document.querySelector('#project-panel .chat-instance-panel:not([hidden])');
            const feed = room.querySelector('.chat-messages'), read = () => { const s = getComputedStyle(feed);
                return [s.paddingTop, s.scrollPaddingTop]; };
            const plain = read(); room.querySelector('.chat-panel-statusbar').textContent = 'Remote session is reconnecting.';
            return { plain, status: read() }; }""")
    finally:
        record(f"room-bar-drop-{shell_ui['engine']}", facts)
        page.close()
    project, main = facts["project"], facts["main"]
    assert main["at"] == project["at"] == "bar", ("the case: a gap of each bar where its strip takes the pointer", facts)
    panels = {room: each for room, each in project["rooms"].items() if room != "page-chat"}
    shown = [room for room, each in panels.items() if not each["hidden"]]
    assert shown == [f"panel-pchat-{OTHER_PROJECT['id']}"] and panels[f"panel-pchat-{PROJECT['id']}"]["hidden"], facts
    assert project["enter"] and project["over"] and project["drop"], ("the drop is the page's own", facts)
    assert project["active"] == shown, ("the drop state shows in the room shown, only there", facts)
    assert {room: each["staged"] for room, each in panels.items()} == {room: int(room in shown) for room in panels}, (
        "the file is staged in the room shown, never in a hidden one", facts)
    assert project["rooms"]["page-chat"]["staged"] == 1, ("Main keeps only its own drop", facts)
    assert main["enter"] and main["over"] and main["drop"] and main["active"] == ["page-chat"], ("Main as before", facts)
    assert main["rooms"]["page-chat"]["staged"] == 1, ("Main stages its own drop", facts)
    top = facts["top"]
    assert top["plain"][0] == top["plain"][1] and top["status"][0] == top["status"][1], ("focus clears the feed's own top", facts)
    assert top["status"][0] != top["plain"][0], ("the case: a status line moves the feed's top", facts)


EXIT_MS = 3200  # The lengthened exit shared with the Project press and scrim tests.


# Sample the bar while the old room is inert (closing) or hidden (replaced). A gap on the settled bar
# can already be over Main's scrim after a frame. A drop there belongs to Main and has its own test.
EXIT_DROP = """async ([leave, follow, exitMs]) => {
    const panel = document.querySelector('#project-panel'), bar = panel.querySelector('.project-panel-bar');
    const caps = bar.querySelector('.rw-trigger:not([hidden])').getBoundingClientRect();
    const y = caps.top + caps.height / 2;
    const gap = () => {
        const now = bar.getBoundingClientRect();
        for (let px = Math.max(0, now.left + 4); px < Math.min(innerWidth, now.right - 4); px += 4) {
            if (document.elementFromPoint(px, y) === bar) return px;
        }
        return null;
    };
    if (gap() === null) return null;
    const outgoing = panel.querySelector('.chat-instance-panel:not([hidden])');
    const away = () => (follow ? outgoing.hidden : outgoing.inert && !outgoing.hidden);
    const exiting = new Promise((resolve) => { const start = performance.now(); const look = () => (away() ? resolve(true)
        : performance.now() - start > 3000 ? resolve(false) : requestAnimationFrame(look)); requestAnimationFrame(look); });
    if (follow) window.dispatchEvent(new CustomEvent('ouro:open-project', { detail: { project: follow } }));
    else {
        panel.style.setProperty('--motion-close', exitMs + 'ms');
        document.querySelector(leave).click();
    }
    if (!await exiting) return { during: { inert: outgoing.inert, hidden: outgoing.hidden } };
    const x = gap();
    if (x === null) throw new Error('No visible drop target on the Project bar during exit');
    const at = document.elementFromPoint(x, y), transfer = new DataTransfer();
    if (at !== bar) throw new Error('The drop no longer reaches the Project bar');
    transfer.items.add(new File(['dropped'], 'during-exit.txt', { type: 'text/plain' }));
    const fire = (type) => { const event = new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer,
        clientX: x, clientY: y }); at.dispatchEvent(event); return event.defaultPrevented; };
    const cancelled = ['dragenter', 'dragover', 'drop'].map(fire);
    const rooms = [...document.querySelectorAll('#page-chat, .chat-instance-panel')];
    return { during: { inert: outgoing.inert, hidden: outgoing.hidden }, outgoing: outgoing.id,
        reached: at.closest('#page-chat, .chat-instance-panel, .project-panel-bar')?.id || at.className, cancelled,
        rooms: Object.fromEntries(rooms.map((r) => [r.id, { staged: r.querySelectorAll('.attach-badge').length,
            armed: Boolean(r.querySelector('.drag-active')) }])) };
}"""


@pytest.mark.parametrize("follow", [False, True], ids=["to-main", "to-another-project"])
def test_a_file_dropped_on_the_bar_while_a_project_leaves_goes_to_the_room_shown(shell_ui, follow):
    """While a Project room leaves for Main (Close), it is inert but not yet hidden as the panel slides away, and its bar
    still takes the pointer (its drop strip alone: a leaving bar's controls take no press): a file released over the bar then is
    refused, the drop cancelled so the browser never opens it, and nobody stages it, so no draft is left where nobody can
    reach it. A Project that replaces it in the panel takes the file (the room it replaces is hidden at once). A settled
    Project takes its drop (the case above)."""
    page = shell_ui["new_page"](viewport={"width": 1440, "height": 844}, has_touch=False)
    Transport(page, projects=[PROJECT, OTHER_PROJECT], history={1: _addressed(1, "Main"), 42: _addressed(42, "Project"),
                                                              43: _addressed(43, "Other")})
    facts = {"engine": shell_ui["engine"], "follow": follow}
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-messages .chat-message-reply")
        _dock_project(page, "900px")
        facts["drop"] = page.evaluate(EXIT_DROP, ["#project-panel-close", OTHER_PROJECT if follow else None, EXIT_MS])
    finally:
        record(f"room-bar-exit-drop-{'project' if follow else 'main'}-{shell_ui['engine']}", facts)
        page.close()
    drop = facts["drop"]
    leaving = {"inert": False, "hidden": True} if follow else {"inert": True, "hidden": False}
    assert drop and drop["during"] == leaving and "cancelled" in drop, ("the case: a drop as the room leaves", facts)
    taker = [f"panel-pchat-{OTHER_PROJECT['id']}"] if follow else []
    assert drop["cancelled"] == [True, True, True], ("the drop is the page's own, never the browser's", facts)
    assert drop["rooms"][drop["outgoing"]] == {"staged": 0, "armed": False}, ("the leaving room takes nothing", facts)
    assert [room for room, each in drop["rooms"].items() if each["staged"]] == taker, (
        "a Project that follows takes it; to Main nobody does", facts)
    assert not any(each["armed"] for each in drop["rooms"].values()) or follow, ("no room shows a drop state", facts)


# A file (or, with "words", plain words) dragged to a point of the window and held there, dispatched at what lies under
# the point as a desktop's drag reaches it, then let go (or, with "leave", taken out of the window). While it is held and
# after: the rooms whose field is lit and what the field says, which room the root names, how much of itself each part
# shows (its own opacity times every box it lies in: 1 is untouched), the field's colour beside the soft crimson, the
# ring round the composer, the Project's scrim, where the words stand against the field, the draft's visible box and its
# column, a staged reply, Send and the top of what the controls draw, the composer's own box and where the feed is
# scrolled to, whether the words are said small and stand whole in their box, and, with `name`, where those words of
# theirs are drawn (the room's name: an ellipsis or a clamp leaves them outside the words' box).
WINDOW_DRAG = """async ([x, y, how, name]) => {
    const at = document.elementFromPoint(x, y), transfer = new DataTransfer();
    if (how === 'words') transfer.setData('text/plain', 'notes');
    else transfer.items.add(new File(['dropped'], 'dropped.txt', { type: 'text/plain' }));
    const fire = (type) => { const event = new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer,
        clientX: x, clientY: y }); at.dispatchEvent(event); return event.defaultPrevented; };
    const rooms = () => [...document.querySelectorAll('#page-chat, .chat-instance-panel')];
    const shows = (el) => { let seen = 1; for (let n = el; n instanceof Element; n = n.parentElement) seen *= Number(getComputedStyle(n).opacity);
        return Math.round(seen * 100) / 100; };
    const probe = document.body.appendChild(document.createElement('i'));
    probe.style.background = 'var(--tone-crimson-soft)';
    const soft = getComputedStyle(probe).backgroundColor;
    probe.remove();
    const box = (el) => { const b = el.getBoundingClientRect(); return { left: b.left, top: b.top, bottom: b.bottom, right: b.right, height: b.height }; };
    const drawn = (hint, words) => { const text = hint.firstChild, from = words ? hint.textContent.indexOf(words) : -1;
        if (!text || from < 0) return null;
        const range = document.createRange();
        range.setStart(text, from);
        range.setEnd(text, from + words.length);
        return box(range); };
    const picture = () => { const lit = rooms().filter((r) => r.querySelector('.drag-active'));
        const room = lit[0] || rooms().find((r) => r.getClientRects().length && !r.closest('[inert]'));
        const field = room?.querySelector('.chat-field'), input = room?.querySelector('textarea'), hint = lit[0]?.querySelector('.chat-drop-hint');
        const words = input && getComputedStyle(input), quote = room?.querySelector('.chat-quote--composer');
        const background = field && getComputedStyle(field).backgroundColor;
        return { lit: lit.map((r) => r.id), receives: document.documentElement.dataset.fileDrop || null,
            words: hint && getComputedStyle(hint).visibility === 'visible' ? hint.textContent : '', hint: hint ? box(hint) : null,
            named: hint ? drawn(hint, name) : null,
            fit: hint ? { small: hint.hasAttribute('data-wraps'), whole: hint.scrollWidth <= hint.clientWidth && hint.scrollHeight <= hint.clientHeight } : null,
            field: field ? { shows: shows(field), lit: background === soft, background, soft, ...box(field) } : null,
            draft: input ? { value: input.value, shows: shows(input), scrolled: input.scrollTop,
                top: input.getBoundingClientRect().top + (input.scrollTop ? 0 : parseFloat(words.paddingTop)),
                line: input.getBoundingClientRect().top + parseFloat(words.paddingTop) + parseFloat(words.lineHeight) / 2 } : null,
            quote: quote ? quote.getBoundingClientRect().bottom : null,
            column: room ? box(room.querySelector('.chat-text-box')) : null,
            controls: room ? Math.min(...[...room.querySelectorAll('.chat-text-row :is(.chat-send-group, svg, .voice-status)')]
                .filter((el) => !el.closest('.chat-text-box') && el.getClientRects().length).map((el) => el.getBoundingClientRect().top)) : null,
            send: room ? room.querySelector('.chat-send-group').getBoundingClientRect().left : null,
            sendEnd: room ? room.querySelector('.chat-send-group').getBoundingClientRect().right : null,
            composer: room ? room.querySelector('#chat-input-area, .chat-input-area').getBoundingClientRect().height : null,
            scrolled: room ? room.querySelector('#chat-messages, .chat-messages').scrollTop : null,
            ring: room ? getComputedStyle(room.querySelector('.chat-input-wrap')).boxShadow : null,
            sidebar: shows(document.querySelector('#primary-sidebar')),
            feed: room ? shows(room.querySelector('#chat-messages, .chat-messages')) : null,
            scrim: getComputedStyle(document.querySelector('#project-panel-backdrop')).opacity }; };
    // The fade and the field's colour have run: 400 ms on a machine that draws on time. A slow one draws them late, so
    // the transitions themselves are waited for (a few seconds at most), and the picture is of where they end.
    const settled = async () => {
        await new Promise((resolve) => setTimeout(resolve, 400));
        for (const until = performance.now() + 5000; performance.now() < until;) {
            // A delayed frame can still show the old fill before WebKit lists the transitions.
            await new Promise(requestAnimationFrame);
            const field = document.querySelector('.drag-active .chat-field');
            if (field && getComputedStyle(field).backgroundColor !== soft) continue;
            if (!document.getAnimations().some(m => m instanceof CSSTransition && m.playState !== 'finished')) break;
        }
    };
    const taken = [fire('dragenter'), fire('dragover')];
    await settled();
    const held = picture();
    if (how === 'leave') fire('dragleave'); else taken.push(fire('drop'));
    await settled();
    return { at: at.id || String(at.className), taken, held, after: picture(),
        staged: Object.fromEntries(rooms().map((r) => [r.id, r.querySelectorAll('.attach-badge').length])) };
}"""
# The middle of what a selector shows.
MIDDLE = """(selector) => { const b = [...document.querySelectorAll(selector)].find((el) => el.getClientRects().length).getBoundingClientRect();
    return [b.left + b.width / 2, b.top + b.height / 2]; }"""
# Main's strip beside a docked Project: its middle, where the room starts, and the panel's edge.
STRIP = """() => { const room = document.querySelector('#content').getBoundingClientRect();
    const panel = document.querySelector('#project-panel').getBoundingClientRect();
    return { at: [(room.left + panel.left) / 2, room.top + room.height / 2], left: room.left, edge: panel.left }; }"""
SOFTENED, ANYWHERE = 0.55, "Drop files anywhere to attach to "


def _window_drag(page, selector, how="drop", name=None):
    return page.evaluate(WINDOW_DRAG, [*(selector if isinstance(selector, list) else page.evaluate(MIDDLE, selector)), how, name])


def _desk(shell_ui, *, width=1440, height=844, touch=False, sidebar=None, dictionary=None, **transport):
    """Main on screen in a window of this size; `sidebar` is a sidebar width the owner saved (a wide one leaves a
    narrow room). `dictionary` is another interface language as the gateway answers it: the page reads it at boot and
    again at every socket open (app.js), so words laid over the page afterwards would be taken back by a later read."""
    page = shell_ui["new_page"](viewport={"width": width, "height": height}, has_touch=touch)
    Transport(page, history={1: _addressed(1, "Main"), 42: _addressed(42, "Project")}, **transport)
    if dictionary:
        page.route(lambda url: urlparse(url).path == "/api/ui/i18n", lambda route: route.fulfill(json=dictionary))
    page.goto(shell_ui["url"])
    page.wait_for_selector("#chat-messages .chat-message-reply")
    if dictionary:
        page.wait_for_function("language => document.documentElement.lang === language", arg=dictionary["language"])
    if sidebar:
        page.evaluate("width => document.documentElement.style.setProperty('--sidebar-width', width)", sidebar)
    return page


def _wait_for_project_motion(page):
    # A slow machine draws the panel's slide and its scrim's fade late: both are measured where they end.
    page.wait_for_function("""() => ['#project-panel', '#project-panel-backdrop'].every((selector) =>
        !document.querySelector(selector).getAnimations().some((motion) => motion.playState !== 'finished'))""")


def _dock_project(page, width):
    page.evaluate("width => document.documentElement.style.setProperty('--project-panel-width', width)", width)
    page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECT)
    page.wait_for_selector("#project-panel.open .chat-message-reply")
    page.wait_for_timeout(600)
    _wait_for_project_motion(page)
    return page.evaluate("() => document.querySelector('#project-panel .chat-instance-panel:not([hidden])').id")


def test_a_file_dragged_over_the_window_lights_only_the_one_rooms_field(shell_ui):
    """While one room is on screen a file can be let go anywhere in the window. Held over the sidebar, the room's bar or
    its feed, Main's field alone lights (nothing it lies in is softened) and says where the file goes, with "anywhere";
    the sidebar and the feed soften, no ring stands round the composer, and the words end before Send. Taken out of the
    window, the light and the softening leave; let go over the sidebar, the file is staged in Main. Words dragged over
    the same place stay the browser's: nothing is taken, lit or softened."""
    page = _desk(shell_ui)
    facts = {"engine": shell_ui["engine"]}
    try:
        facts["words"] = _window_drag(page, "#primary-sidebar", "words")
        for place in ("#page-chat .chat-page-header", "#chat-messages"):
            facts[place] = _window_drag(page, place, "leave")
        facts["sidebar"] = _window_drag(page, "#primary-sidebar")
    finally:
        record(f"window-drop-one-room-{shell_ui['engine']}", facts)
        page.close()
    rest = {"lit": [], "receives": None, "sidebar": 1, "feed": 1}
    words = facts.pop("words")
    assert words["taken"] == [False, False, False] and words["staged"] == {"page-chat": 0}, ("words stay the browser's", words)
    assert {key: words["held"][key] for key in rest} == rest, ("nothing lights or softens for words", words)
    for place in ("#page-chat .chat-page-header", "#chat-messages", "sidebar"):
        seen, held = facts[place], facts[place]["held"]
        assert all(seen["taken"]), ("the drag is the page's own, never the browser's", place, seen)
        assert held["lit"] == ["page-chat"] and held["receives"] == "main" and held["words"] == ANYWHERE + "Main", (place, held)
        assert held["field"]["lit"] and held["field"]["shows"] == 1, ("only the field lights, in no softened box", place, held)
        assert held["sidebar"] == SOFTENED and held["feed"] == SOFTENED and held["ring"] == "none", (place, held)
        assert held["hint"]["right"] <= held["send"] + 0.5, ("the words end before Send", place, held)
        assert {key: seen["after"][key] for key in rest} == rest, ("the end of the drag returns everything", place, seen)
    assert facts["#chat-messages"]["staged"] == {"page-chat": 0}, ("a drag that left the window stages nothing", facts)
    assert facts["sidebar"]["staged"] == {"page-chat": 1}, ("let go over the sidebar, the file is Main's", facts)


def test_with_two_rooms_on_screen_the_file_goes_to_the_room_under_the_pointer(shell_ui):
    """Main with a Project docked beside it: the room under the pointer receives and its field alone lights, without
    "anywhere" in its words. Main's dimmed strip is the Project's scrim: there Main receives and the scrim lifts, so its
    field lies under no veil. Over the sidebar the Project receives, the room whose row the sidebar shows as chosen."""
    page = _desk(shell_ui, projects=[PROJECT])
    facts = {"engine": shell_ui["engine"]}
    try:
        project = facts["project"] = _dock_project(page, "600px")
        facts["chosen"] = page.evaluate("() => [...document.querySelectorAll('#primary-sidebar [aria-current]')].map((row) => row.dataset.projectId || row.dataset.navPage)")
        strip = page.evaluate(STRIP)["at"]
        facts["panel"] = _window_drag(page, "#project-panel .chat-messages", "leave")
        facts["strip"] = _window_drag(page, strip)
        facts["sidebar"] = _window_drag(page, "#primary-sidebar")
    finally:
        record(f"window-drop-two-rooms-{shell_ui['engine']}", facts)
        page.close()
    assert facts["chosen"] == [PROJECT["id"]], ("the case: the sidebar shows the open Project as chosen", facts)
    panel, strip, sidebar = (facts[key] for key in ("panel", "strip", "sidebar"))
    assert strip["at"] == "project-panel-backdrop", ("the case: Main's strip is the Project's scrim", strip)
    for seen, room, receives, name in ((panel, project, "project", "this project"), (strip, "page-chat", "main", "Main"),
                                       (sidebar, project, "project", "this project")):
        held = seen["held"]
        assert all(seen["taken"]) and held["lit"] == [room] and held["receives"] == receives, (seen["at"], seen)
        assert held["words"] == f"Drop files to attach to {name}", ("with two rooms the words say no anywhere", seen)
        assert held["field"]["lit"] and held["field"]["shows"] == 1, (
            "the receiving field lights without dimming", seen["at"], held["field"], seen)
        assert seen["after"]["lit"] == [] and seen["after"]["scrim"] == "1", ("the end of the drag returns everything", seen)
    assert strip["held"]["scrim"] == "0" and panel["held"]["scrim"] == "1", ("the scrim lifts only while Main receives", facts)
    assert sidebar["staged"] == {"page-chat": 1, project: 1}, ("each drop is staged in the room that was lit", facts)


@pytest.mark.parametrize("panel,small", [("600px", False), ("900px", True)], ids=["wide-strip", "narrow-strip"])
def test_mains_words_stand_whole_in_the_part_of_its_field_a_docked_project_leaves(shell_ui, panel, small):
    """Main's field runs under a docked Project's panel. While Main receives, its words keep to the part of the field
    that shows and are read whole there: on one line at the placeholder's size where that fits (a wide strip), and in
    small lines where it does not (a narrow strip), or in the compact words where the fonts leave no room for those
    either; never cut by the panel or by an ellipsis."""
    page = _desk(shell_ui, projects=[PROJECT])
    facts = {"engine": shell_ui["engine"], "panel": panel}
    try:
        _dock_project(page, panel)
        strip = page.evaluate(STRIP)
        facts["edge"] = strip["edge"]
        facts["strip"] = _window_drag(page, strip["at"], "leave", "Main")
    finally:
        record(f"window-drop-shown-part-{panel}-{shell_ui['engine']}", facts)
        page.close()
    held = facts["strip"]["held"]
    # In the narrow strip the fonts decide whether the sentence still fits in small lines; where it does not (the Linux
    # runner's faces are wider), the field says its compact words there, as it does beside a draft. Either way whole.
    sentence, compact = "Drop files to attach to Main", "Attach to Main"
    assert held["lit"] == ["page-chat"] and held["words"] in ((sentence, compact) if small else (sentence,)), ("the case: Main receives", facts)
    assert held["field"]["right"] > facts["edge"], ("the case: the field runs under the panel", facts)
    assert held["hint"]["right"] <= facts["edge"] + 0.5, ("the words keep to the part that shows", facts)
    assert held["fit"]["whole"] and (held["fit"]["small"] == small or held["words"] == compact), (
        "whole: one line where it fits, small lines where not, compact words where even those do not", facts)
    assert _names(held, facts["edge"]), ("the room's name is drawn in the part that shows", facts)
    assert held["field"]["height"] == facts["strip"]["after"]["field"]["height"], ("no height moves", facts)


def _names(held, edge=None):
    """Whether the room's name is drawn whole inside the words' box (and left of `edge`, a docked panel's): an
    ellipsis or a clamped line leaves it outside."""
    named, hint = held["named"], held["hint"]
    return bool(named) and hint["left"] - 0.5 <= named["left"] and named["right"] <= min(hint["right"], edge or hint["right"]) + 0.5 \
        and hint["top"] - 0.5 <= named["top"] and named["bottom"] <= hint["bottom"] + 0.5


# Another interface language, as the gateway's dictionary brings it (the real i18n module takes the payload): a
# sentence much longer than the English one, and compact words that name Main.
GERMAN = {"sentence": "Dateien an einer beliebigen Stelle im Fenster ablegen, um sie dem Hauptchat anzuhängen",
          "compact": "An Hauptchat anhängen", "name": "Hauptchat"}
GERMAN_DICTIONARY = {"language": "de", "english": False, "entries": {
    "code:chat.file_drop_main_anywhere": {"text": GERMAN["sentence"]}, "code:chat.file_drop_main_compact": {"text": GERMAN["compact"]}}}
SNAPSHOT_SIDEBAR, SNAPSHOT_PANEL = "426px", "559px"  # widths an owner saved: a wide sidebar, a Project wider than Main's strip


@pytest.mark.parametrize("scene", ["two-rooms-draft", "two-rooms-draft-rtl", "translated"])
def test_the_field_names_its_room_where_the_sentence_does_not_fit(shell_ui, scene):
    """Where the sentence does not fit what shows of the field, the field says compact words that still name the
    room, drawn whole: in Main's strip beside a docked Project, 140 px of its field showing, with a draft in Main, in
    either writing direction (the panel covers the same side of Main's field in both; the words' line beside a draft
    runs past the draft's column, above the controls); and in an empty narrow field in a language whose sentence is
    long. Where the sentence fits (a wide room, the same draft, the same language) the field says the sentence."""
    facts = {"engine": shell_ui["engine"], "scene": scene}
    translated, docked = scene == "translated", scene.startswith("two-rooms-draft")
    says, name = (GERMAN["compact"], GERMAN["name"]) if translated else ("Attach to Main", "Main")
    sentence = GERMAN["sentence"] if translated else "Drop files to attach to Main"
    narrow = dict(width=1230, height=838, sidebar=SNAPSHOT_SIDEBAR) if docked else dict(width=820, height=1180, touch=True,
                                                                                    sidebar=SNAPSHOT_SIDEBAR)
    pages = []
    try:
        for room, window, panel in (("narrow", narrow, SNAPSHOT_PANEL), ("wide", {}, "600px")):
            page = _desk(shell_ui, projects=[PROJECT] if docked else (), dictionary=GERMAN_DICTIONARY if translated else None, **window)
            pages.append(page)
            if scene.endswith("-rtl"):
                page.evaluate("() => { document.documentElement.dir = 'rtl'; }")
            if not translated:
                page.fill("#chat-input", "A draft")
            place = "#chat-messages"
            if docked:
                # In RTL the content track ends before the window's right edge.
                left, right = page.evaluate("""() => [
                    document.querySelector('#page-chat .chat-field').getBoundingClientRect().left,
                    document.querySelector('#content').getBoundingClientRect().right]""")
                if room == "narrow":
                    panel = f"{right - left - 140}px"
                _dock_project(page, panel)
                strip = page.evaluate(STRIP)
                place, facts[f"{room}-edge"] = strip["at"], strip["edge"]
                facts[f"{room}-field-left"] = left
            text = (says if room == "narrow" else sentence) if docked else name
            facts[room] = _window_drag(page, place, "leave", text)
    finally:
        record(f"window-drop-names-room-{scene}-{shell_ui['engine']}", facts)
        for page in pages:
            page.close()
    narrow, wide = facts["narrow"]["held"], facts["wide"]["held"]
    assert narrow["lit"] == ["page-chat"] and wide["lit"] == ["page-chat"], ("the case: Main receives", facts)
    if docked:
        for key, held in (("narrow", narrow), ("wide", wide)):
            edge, left = facts[f"{key}-edge"], facts[f"{key}-field-left"]
            assert left < edge < held["field"]["right"] and left == pytest.approx(held["field"]["left"], abs=0.5), (
                "the Project covers the right of Main's field", facts)
            drag = facts[key]
            assert drag["at"] == "project-panel-backdrop" and all(drag["taken"]) and held["receives"] == "main", (
                "the drag hits Main's strip and Main receives", facts)
        assert facts["narrow-edge"] - facts["narrow-field-left"] == pytest.approx(140, abs=0.5), (
            "the case: exactly 140 px of Main's field shows", facts)
    assert wide["words"] == sentence and wide["fit"]["whole"] and _names(wide, facts.get("wide-edge")), (
        "where the sentence fits, the field says it", facts)
    assert narrow["hint"]["right"] - narrow["hint"]["left"] < wide["hint"]["right"] - wide["hint"]["left"], (
        "the case: less of the field shows", facts)
    assert narrow["words"] == says and narrow["fit"]["whole"], ("compact words where the sentence does not fit", facts)
    assert _names(narrow, facts.get("narrow-edge")), ("the room's name is drawn whole in what shows of the field", facts)
    if docked:
        assert narrow["hint"]["left"] < narrow["column"]["left"] - 0.5 and narrow["hint"]["bottom"] <= narrow["controls"] + 0.5, (
            "beside a draft the words' line runs past the draft's column, above the controls", facts)
    else:
        assert narrow["hint"]["right"] <= narrow["send"] + 0.5 or narrow["hint"]["left"] >= narrow["sendEnd"] - 0.5, (
            "in an empty field the words keep clear of Send, on whichever side it stands", facts)


def test_a_main_whose_field_cannot_show_its_words_gives_the_file_to_the_docked_project(shell_ui):
    """Main beside a docked Project, at the widths an owner saved, in a window that is then made narrower. While what
    the panel leaves of Main's field still shows words that name Main, Main takes a file over its strip. Narrower, the
    panel covers those words: the strip's file goes to the Project, whose lit field says so with "anywhere", and is
    staged there. Narrower still, the panel covers Main whole: over the sidebar the Project says "anywhere" too."""
    page = _desk(shell_ui, width=1230, height=838, sidebar=SNAPSHOT_SIDEBAR, projects=[PROJECT])
    facts = {"engine": shell_ui["engine"]}
    try:
        project = facts["project"] = _dock_project(page, SNAPSHOT_PANEL)
        for width in (1230, 1070, 1010):
            page.set_viewport_size({"width": width, "height": 838})
            page.wait_for_timeout(400)
            strip = page.evaluate(STRIP)
            strip["words"] = page.evaluate("() => document.querySelector('#page-chat .chat-text-box').getBoundingClientRect().left")
            place = strip["at"] if strip["edge"] - strip["left"] > 1 else "#primary-sidebar"
            facts[str(width)] = {**strip, "over": place, **_window_drag(page, place, "drop", "Main")}
    finally:
        record(f"window-drop-covered-main-{shell_ui['engine']}", facts)
        page.close()
    shown, covered, gone = (facts[width] for width in ("1230", "1070", "1010"))
    assert shown["left"] < shown["words"] < shown["edge"], ("the case: part of Main's words' box shows", facts)
    held = shown["held"]
    assert shown["at"] == "project-panel-backdrop" and held["lit"] == ["page-chat"] and held["receives"] == "main", facts
    assert _names(held, shown["edge"]), ("a Main whose field shows its words takes the strip's file", facts)
    assert shown["staged"] == {"page-chat": 1, project: 0}, facts
    assert covered["left"] < covered["edge"] <= covered["words"] and covered["at"] == "project-panel-backdrop", (
        "the case: a strip of Main still shows, its words' box under the panel", facts)
    assert gone["edge"] <= gone["left"] + 1 and gone["over"] == "#primary-sidebar", ("the case: nothing of Main shows", facts)
    for seen in (covered, gone):
        held = seen["held"]
        assert all(seen["taken"]) and held["lit"] == [project] and held["receives"] == "project", ("the Project takes it", seen)
        assert held["words"] == ANYWHERE + "this project" and held["fit"]["whole"], ("and says so, from anywhere", seen)
    assert gone["staged"] == {"page-chat": 1, project: 2}, ("each file is staged in the room that was lit", facts)


def test_where_nobody_receives_a_file_the_window_still_keeps_it_from_the_browser(shell_ui):
    """With a place open over the rooms (Settings) or a dialog over the room, a file dragged anywhere in the window, the sidebar
    included, lights and softens nothing and is staged nowhere, and every event is still the page's own, so the browser
    never opens the file. The dialog gone, the room receives again; a room's own work list, which is no dialog, leaves
    its room receiving while it is open, as before."""
    page = _desk(shell_ui, projects=[PROJECT])
    facts = {"engine": shell_ui["engine"]}
    try:
        open_nav(page, "settings")
        facts["settings"] = [_window_drag(page, place) for place in ("#page-settings", "#primary-sidebar")]
        close_place(page)
        page.evaluate("""() => import('/static/modules/confirm_dialog.js').then((dialogs) => {
            dialogs.openConfirmDialog({ title: 'A question', body: 'Over the room.' }); })""")
        page.wait_for_selector('[role="dialog"][aria-modal="true"]')
        facts["dialog"] = [_window_drag(page, place) for place in ('[role="dialog"][aria-modal="true"]', "#primary-sidebar")]
        page.keyboard.press("Escape")
        page.wait_for_selector('[role="dialog"][aria-modal="true"]', state="detached")
        facts["closed"] = _window_drag(page, "#chat-messages", "leave")
        project = facts["project"] = _dock_project(page, "600px")
        page.locator("#project-panel .rw-trigger:not([hidden])").click()
        page.wait_for_selector("[data-rw-open]")
        facts["list"] = page.evaluate("""() => { const host = document.querySelector('[data-rw-open]');
            const list = document.getElementById(host.getAttribute('data-rw-open')), b = list.getBoundingClientRect();
            return { modal: document.querySelectorAll('dialog[open], [aria-modal="true"]').length,
                at: [b.left + b.width / 2, b.top + b.height / 2] }; }""")
        facts["sheet"] = _window_drag(page, facts["list"]["at"])
    finally:
        record(f"window-drop-nobody-{shell_ui['engine']}", facts)
        page.close()
    for seen in facts["settings"] + facts["dialog"]:
        held = seen["held"]
        assert seen["taken"] == [True, True, True], ("the browser is never left the file", seen)
        assert held["lit"] == [] and held["receives"] is None and held["sidebar"] == 1, ("nothing lights or softens", seen)
        assert not any(seen["staged"].values()), ("nobody stages it", seen)
    assert facts["closed"]["held"]["lit"] == ["page-chat"], ("the dialog gone, the room receives again", facts["closed"])
    assert facts["list"]["modal"] == 0, ("the case: an open work list is no dialog", facts["list"])
    assert facts["sheet"]["held"]["lit"] == [project] and facts["sheet"]["staged"][project] == 1, (
        "a room under its own open work list still receives", facts["sheet"])


def test_a_typed_draft_stays_whole_under_the_words_of_a_file_drag(shell_ui):
    """In an empty field the words stand where the placeholder stands, on its line, and no height moves. Beside a typed
    draft they have a line of their own inside the field, above the top of the draft's visible box: one line of tall
    letters and marks, a draft that scrolls at the field's cap (its box starts at its edge), and under a staged reply's
    quote. The draft stays whole, shown and scrolled as it was, and it, Send and the field's lower edge keep their
    places while the drag runs. The field grows upward by that line into the air above the capsule row: the composer's
    own box keeps its height, so the transcript is not moved."""
    page = _desk(shell_ui)
    facts = {"engine": shell_ui["engine"]}
    try:
        facts["empty"] = _window_drag(page, "#chat-messages", "leave")
        page.fill("#chat-input", "ЙЁÉÅ tall letters and marks")
        facts["line"] = _window_drag(page, "#chat-messages", "leave")
        page.fill("#chat-input", "\n".join(f"Line {row} of a draft that scrolls at the cap" for row in range(1, 13)))
        page.evaluate("() => { const input = document.querySelector('#chat-input'); input.scrollTop = input.scrollHeight; }")
        facts["scrolled"] = _window_drag(page, "#chat-messages", "leave")
        page.fill("#chat-input", "A draft under a reply")
        page.locator("#chat-messages .chat-message-reply").last.click()
        # The strip opens by its fold (chat_reply.js marks the motion): measure where it rests.
        page.wait_for_function("""() => { const strip = document.querySelector('#page-chat .chat-quote--composer');
            return strip && !strip.hasAttribute('data-motion') && !strip.hasAttribute('data-hold'); }""")
        page.wait_for_timeout(300)
        facts["reply"] = _window_drag(page, "#chat-messages", "leave")
    finally:
        record(f"window-drop-draft-{shell_ui['engine']}", facts)
        page.close()
    empty = facts["empty"]
    words = empty["held"]["hint"]
    assert empty["held"]["words"] == ANYWHERE + "Main", empty
    assert abs((words["top"] + words["bottom"]) / 2 - empty["held"]["draft"]["line"]) <= 1.5, ("on the placeholder's line", empty)
    assert empty["held"]["field"]["height"] == empty["after"]["field"]["height"], ("an empty field moves nothing", empty)
    for case in ("line", "scrolled", "reply"):
        seen = facts[case]
        held, rest = seen["held"], seen["after"]
        assert held["words"] == ANYWHERE + "Main", (case, seen)
        assert held["field"]["top"] < rest["field"]["top"], ("the case: the words' line is the field's own room", case, seen)
        assert held["composer"] == rest["composer"] and held["scrolled"] == rest["scrolled"], (
            "the composer's box and the transcript keep their places", case, seen)
        assert held["hint"]["top"] >= held["field"]["top"] and held["hint"]["bottom"] <= held["field"]["bottom"], (
            "the words stand inside the field", case, seen)
        assert held["hint"]["bottom"] <= held["draft"]["top"] + 0.5, ("above the top of the draft's visible box", case, seen)
        assert held["draft"] == {**rest["draft"], "shows": 1} and held["draft"]["value"], (
            "the draft stays whole, in its place, scrolled as it was", case, seen)
        assert abs(held["field"]["bottom"] - rest["field"]["bottom"]) <= 0.5 and held["send"] == rest["send"], (
            "the field's lower edge and Send keep their places", case, seen)
    assert facts["scrolled"]["held"]["draft"]["scrolled"] > 0, ("the case: a draft scrolled at the cap", facts["scrolled"])
    reply = facts["reply"]["held"]
    assert reply["quote"] and facts["line"]["held"]["quote"] is None, ("the case: a staged reply", facts)
    assert reply["hint"]["top"] >= reply["quote"] - 0.5, ("with a staged reply the words are below its quote", reply)


# The dictation control as voice_controls.js draws it in a room's slot, by its classes, with an icon's box (these rooms
# choose no engine, so the module leaves the slot empty): the mic and its engine chevron, or "Transcribing…" and Cancel.
VOICE_FACE = """([room, face]) => { const slot = document.querySelector(`${room} .chat-voice-slot`);
    const icon = '<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="6"></circle></svg>';
    const button = (kind, label) => `<button type="button" class="voice-btn ${kind}" aria-label="${label}">${icon}</button>`;
    slot.hidden = false;
    slot.dataset.voiceState = face;
    slot.innerHTML = face === 'idle' ? button('voice-mic ui-hit-area', 'Dictate') + button('voice-chevron', 'Dictation engine')
        : '<span class="voice-status" role="status">Transcribing…</span>' + button('voice-cancel', 'Cancel dictation'); }"""


@pytest.mark.parametrize("scene", ["project-mic", "main-transcribing", "main-transcribing-rtl", "main-zoomed"])
def test_beside_a_draft_the_words_line_runs_the_fields_inner_width(shell_ui, scene):
    """Beside a typed draft the words of a file drag have a line of their own across the field's whole inner width,
    above "+" and the controls at its end, so the draft's column does not decide how much of them shows (#5035): a
    Project docked in a 760 px window beside the 426 px sidebar an owner saved, the dictation mic in its field, and Main
    on a tablet beside that sidebar while its field says "Transcribing…", in either writing direction and at 150 % (the
    same room in a window that much wider). The words name the room and are read whole, inside the field, above the
    controls and the draft."""
    facts = {"engine": shell_ui["engine"], "scene": scene}
    project, zoomed = scene == "project-mic", scene == "main-zoomed"
    window = dict(width=760, height=838) if project else dict(width=1230, height=1180) if zoomed else dict(
        width=820, height=1180, touch=True)
    page = _desk(shell_ui, sidebar=SNAPSHOT_SIDEBAR, projects=[PROJECT] if project else (), **window)
    room = "page-chat"
    try:
        if scene.endswith("-rtl"):
            page.evaluate("() => { document.documentElement.dir = 'rtl'; }")
        if zoomed:
            page.evaluate("() => { document.documentElement.style.zoom = '1.5'; }")
        if project:
            room = _dock_project(page, SNAPSHOT_PANEL)
        page.fill(f"#{room} textarea", "A draft")
        page.evaluate(VOICE_FACE, [f"#{room}", "idle" if project else "transcribing"])
        place = "#project-panel .chat-messages" if project else "#chat-messages"
        facts["drag"] = _window_drag(page, place, "leave", "this project" if project else "Main")
    finally:
        record(f"window-drop-inner-width-{scene}-{shell_ui['engine']}", facts)
        page.close()
    held = facts["drag"]["held"]
    said = [ANYWHERE + "this project", "Drop files to attach to this project", "Attach to this project"] if project else [
        ANYWHERE + "Main"]
    assert held["lit"] == [room] and held["words"] in said and held["fit"]["whole"], ("the room's words, whole", facts)
    # A Range's box under CSS zoom is not compared: the words standing whole in their box say the name is drawn.
    assert zoomed or _names(held), ("the room's name is drawn whole", facts)
    hint, column = held["hint"], held["column"]
    assert hint["left"] < column["left"] - 0.5 and hint["right"] > column["right"] + 0.5, (
        "the line runs past the draft's column on both sides: over \"+\" and the controls", facts)
    assert held["field"]["left"] <= hint["left"] and hint["right"] <= held["field"]["right"], ("inside the field", facts)
    assert hint["bottom"] <= held["controls"] + 0.5 and hint["bottom"] <= held["draft"]["top"] + 0.5, (
        "above what the controls draw and above the draft", facts)


@pytest.mark.parametrize("direction", ["ltr", "rtl"])
def test_an_empty_field_whose_column_holds_no_words_says_them_across_its_row(shell_ui, direction):
    """A Project docked in a 760 px window beside the 426 px sidebar an owner saved, its field empty while it says
    "Transcribing…" with Cancel (a dictation still running): the placeholder's column is too narrow for even the compact
    words, so a file held over the Project gives them the small line a typed draft gives them, across the text row above
    "+" and the controls (#5035), in either writing direction. The words name the room and are read whole inside the
    field; the composer's box and the transcript keep their places; let go, the file is staged in the Project alone."""
    page = _desk(shell_ui, width=760, height=838, sidebar=SNAPSHOT_SIDEBAR, projects=[PROJECT])
    facts = {"engine": shell_ui["engine"], "direction": direction}
    try:
        if direction == "rtl":
            page.evaluate("() => { document.documentElement.dir = 'rtl'; }")
        room = facts["room"] = _dock_project(page, SNAPSHOT_PANEL)
        layout = """room => { const pane = document.getElementById(room);
            const area = pane.querySelector('.chat-input-area'), input = pane.querySelector('textarea');
            const box = input.getBoundingClientRect();
            return { composer: area.getBoundingClientRect().height, scrolled: pane.querySelector('.chat-messages').scrollTop,
                input: {width: box.width, height: box.height, sizing: input.dataset.sizing},
                reserve: pane.style.getPropertyValue('--chat-composer-height'),
                voice: pane.querySelector('.chat-voice-slot').dataset.voiceState,
                receives: document.documentElement.dataset.fileDrop || null }; }"""
        facts["before_voice"] = page.evaluate(layout, room)
        page.evaluate(VOICE_FACE, [f"#{room}", "transcribing"])
        facts["after_voice_dom"] = page.evaluate(layout, room)
        # Let the width observer, textarea sizing and feed reflow run before the no-drag snapshot.
        page.evaluate("""async () => {
            for (let frame = 0; frame < 4; frame++) await new Promise(requestAnimationFrame); }""")
        page.wait_for_function("""room => { const pane = document.getElementById(room);
            return pane.style.getPropertyValue('--chat-composer-height') ===
                `${pane.querySelector('.chat-input-area').offsetHeight}px`; }""", arg=room)
        facts["rest"] = page.evaluate(layout, room)
        facts["held"] = _window_drag(page, "#project-panel .chat-messages", "leave", "this project")
        facts["drop"] = _window_drag(page, "#project-panel .chat-messages", "drop", "this project")
    finally:
        record(f"window-drop-empty-row-{direction}-{shell_ui['engine']}", facts)
        page.close()
    seen, rest = facts["held"], facts["rest"]
    assert rest["voice"] == "transcribing" and rest["receives"] is None, ("the no-drag control", facts)
    held = seen["held"]
    assert all(seen["taken"]) and held["lit"] == [room] and held["receives"] == "project", ("the Project receives", facts)
    assert held["draft"]["value"] == "", ("the case: an empty field", facts)
    said = [ANYWHERE + "this project", "Drop files to attach to this project", "Attach to this project"]
    assert held["words"] in said and held["fit"]["whole"] and _names(held), ("the room's words, whole", facts)
    hint, column = held["hint"], held["column"]
    assert hint["left"] < column["left"] - 0.5 and hint["right"] > column["right"] + 0.5, (
        "the placeholder's column holds none of them: they run across the text row, over \"+\" and the controls", facts)
    assert held["field"]["left"] <= hint["left"] and hint["right"] <= held["field"]["right"], ("inside the field", facts)
    assert hint["bottom"] <= held["controls"] + 0.5, ("above what the controls draw", facts)
    assert held["composer"] == rest["composer"] and held["scrolled"] == rest["scrolled"], (
        "the composer's box and the transcript keep their places", facts)
    assert facts["drop"]["held"]["lit"] == [room] and facts["drop"]["staged"] == {"page-chat": 0, room: 1}, (
        "let go, the file is the Project's alone", facts)


def test_a_real_file_drag_ends_at_a_frame_and_at_the_windows_edge(chromium_ui, tmp_path):
    """The synthetic drags above send the events the tests choose; this one lets the engine send its own for a file its
    protocol drags (Chromium only: WebKit has no such door). Held over the sidebar, Main's field lights. A skill's frame
    is another document the page cannot see into: at its boundary the light leaves, and comes back when the file returns
    over the page; past the window's edge it leaves again. Let go over the sidebar, the file is staged in Main; let go
    over Settings, nobody takes it and the page stays where it was."""
    dropped = tmp_path / "dropped.txt"
    dropped.write_text("a real file", encoding="utf-8")
    page = _desk(chromium_ui)
    facts = {"engine": chromium_ui["engine"]}
    drag = page.context.new_cdp_session(page)

    def send(kind, point):
        drag.send("Input.dispatchDragEvent", {"type": kind, "x": point[0], "y": point[1],
                                              "data": {"items": [], "files": [str(dropped)], "dragOperationsMask": 1}})

    def receives(expected):
        page.wait_for_function("room => (document.documentElement.dataset.fileDrop || null) === room", arg=expected, timeout=5_000)
        return page.evaluate("() => [...document.querySelectorAll('.drag-active')].map((area) => area.id)")

    try:
        sidebar = page.evaluate(MIDDLE, "#primary-sidebar")
        # A framed document over the middle of the feed, as a skill's card stands in a room: its own middle.
        feed = page.evaluate(MIDDLE, "#chat-messages")
        frame = page.evaluate("""([x, y]) => { const frame = document.createElement('iframe');
            frame.setAttribute('sandbox', 'allow-scripts'); frame.srcdoc = '<p>a framed card</p>';
            frame.style.cssText = `position: fixed; left: ${x - 150}px; top: ${y - 100}px; width: 300px; height: 200px; z-index: 1;`;
            document.querySelector('#page-chat').append(frame);
            return document.elementFromPoint(x, y) === frame && [x, y]; }""", feed)
        assert frame, ("the case: the frame is what lies at the point", feed)
        for kind in ("dragEnter", "dragOver"):
            send(kind, sidebar)
        facts["sidebar"] = receives("main")
        send("dragOver", frame)
        facts["frame"] = receives(None)
        send("dragOver", sidebar)
        facts["back"] = receives("main")
        send("dragOver", [page.viewport_size["width"] + 400, sidebar[1]])
        facts["edge"] = receives(None)
        for kind in ("dragEnter", "dragOver", "drop"):
            send(kind, sidebar)
        page.wait_for_selector("#page-chat .attach-badge")
        facts["dropped"] = receives(None)
        page.locator('[data-nav-page="settings"]').first.click()
        page.wait_for_selector("#page-settings.active")
        url, settings = page.url, page.evaluate(MIDDLE, "#page-settings")
        for kind in ("dragEnter", "dragOver", "drop"):
            send(kind, settings)
        page.wait_for_timeout(500)  # a drop taken somewhere, or a file opened in the tab, would show by now
        facts["settings"] = {"lit": receives(None), "stayed": page.url == url and page.locator("#page-settings.active").count() == 1,
                             "staged": page.locator(".attach-badge").count()}
    finally:
        record(f"window-drop-real-{chromium_ui['engine']}", facts)
        page.close()
    assert facts["sidebar"] == ["chat-input-area"] and facts["back"] == ["chat-input-area"], ("over the page Main's field lights", facts)
    assert facts["frame"] == [] and facts["edge"] == [] and facts["dropped"] == [], ("a frame, the edge and the drop end it", facts)
    assert facts["settings"] == {"lit": [], "stayed": True, "staged": 1}, ("over Settings nobody takes it, the page stays", facts)


def test_a_real_file_drag_that_ends_without_a_word_leaves_nothing_softened(chromium_ui, tmp_path):
    """What the engine itself sends for a file its protocol drags (Chromium only). Held over a row of the feed that is
    then taken out of the document (a row redrawn, a notice gone) and carried past the window's edge: the leave no
    longer reaches the window, and the light and the softening still leave with it. A drag cancelled without a word to
    the page (Escape, the file let go elsewhere): the pointer coming back with no button down ends what it left, and
    so does a key, so the keyboard's way to Settings finds nothing softened."""
    dropped = tmp_path / "dropped.txt"
    dropped.write_text("a real file", encoding="utf-8")
    page = _desk(chromium_ui)
    facts = {"engine": chromium_ui["engine"]}
    drag = page.context.new_cdp_session(page)

    def send(kind, point):
        drag.send("Input.dispatchDragEvent", {"type": kind, "x": point[0], "y": point[1],
                                              "data": {"items": [], "files": [str(dropped)], "dragOperationsMask": 1}})

    def state(expected):
        """What is lit and how much of itself the sidebar shows, once the root names `expected` as the receiver (or,
        where it never does, as it stands after a wait) and the fade has run."""
        return page.evaluate("""async (room) => { const until = performance.now() + 3000;
            while ((document.documentElement.dataset.fileDrop || null) !== room && performance.now() < until) await new Promise((next) => setTimeout(next, 50));
            await new Promise((next) => setTimeout(next, 400));
            return { lit: [...document.querySelectorAll('.drag-active')].map((area) => area.id),
                sidebar: getComputedStyle(document.querySelector('#primary-sidebar')).opacity }; }""", expected)

    lit, rest = {"lit": ["chat-input-area"], "sidebar": str(SOFTENED)}, {"lit": [], "sidebar": "1"}
    try:
        sidebar, feed = page.evaluate(MIDDLE, "#primary-sidebar"), page.evaluate(MIDDLE, "#chat-messages")
        outside = [page.viewport_size["width"] + 400, feed[1]]
        # A row of the feed under the file, as a streamed answer's row stands there until it is redrawn.
        assert page.evaluate("""([x, y]) => { const row = document.createElement('div');
            row.id = 'redrawn-row';
            row.style.cssText = `position: fixed; left: ${x - 120}px; top: ${y - 60}px; width: 240px; height: 120px; z-index: 1;`;
            document.querySelector('#chat-messages').append(row);
            return document.elementFromPoint(x, y) === row; }""", feed), ("the case: the row is what lies at the point", feed)
        for kind in ("dragEnter", "dragOver", "dragOver"):
            send(kind, feed)
        facts["held"] = state("main")
        page.evaluate("() => document.querySelector('#redrawn-row').remove()")
        send("dragOver", outside)
        facts["row gone, then past the edge"] = state(None)
        for kind in ("dragEnter", "dragOver"):
            send(kind, sidebar)
        facts["again"] = state("main")
        send("dragCancel", sidebar)
        page.mouse.move(feed[0], feed[1], steps=4)  # a pointer travelling: it is seen at more than one place
        facts["cancelled, the pointer back with no press"] = state(None)
        for kind in ("dragEnter", "dragOver"):
            send(kind, sidebar)
        state("main")
        send("dragCancel", sidebar)
        settings = page.locator('[data-nav-page="settings"]').first
        settings.focus()
        settings.press("Enter")
        page.wait_for_selector("#page-settings.active")
        facts["cancelled, the keyboard to Settings"] = state(None)
    finally:
        record(f"window-drop-silent-end-{chromium_ui['engine']}", facts)
        page.close()
    assert facts["held"] == lit and facts["again"] == lit, ("the case: the drag lights Main's field and softens the window", facts)
    for end in ("row gone, then past the edge", "cancelled, the pointer back with no press", "cancelled, the keyboard to Settings"):
        assert facts[end] == rest, (end, facts)


# A room's open sheet during a file drag: how much of itself the sheet's surface shows and how much each thing it holds
# shows (its own opacity times every box it lies in), and whether it is still there.
SHEET = """(selector) => { const sheet = document.querySelector(selector);
    const shows = (el) => { let seen = 1; for (let n = el; n instanceof Element; n = n.parentElement) seen *= Number(getComputedStyle(n).opacity);
        return Math.round(seen * 100) / 100; };
    return sheet && { surface: shows(sheet), holds: [...new Set([...sheet.children].filter((part) => part.getClientRects().length).map(shows))] }; }"""


def test_a_rooms_open_sheets_soften_with_the_rest_and_the_room_still_takes_the_file(shell_ui):
    """A room's own sheets are no dialogs: with the desktop Model sheet or the "+" menu open, a file dragged over the
    window still lights the room's field, and what the sheet holds softens with the rest of the window; its surface
    stays whole, so the rows under it do not show through. Let go, the file is staged in the room. At rest the sheet
    is at full strength."""
    page = _desk(shell_ui)
    facts = {"engine": shell_ui["engine"]}
    held = """async ([x, y, sheet, softened]) => { const at = document.elementFromPoint(x, y), transfer = new DataTransfer();
        transfer.items.add(new File(['dropped'], 'dropped.txt', { type: 'text/plain' }));
        const fire = (type) => at.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer, clientX: x, clientY: y }));
        const read = () => (%s)(sheet), rest = read();
        fire('dragenter'); fire('dragover');
        await new Promise((resolve) => setTimeout(resolve, 400));
        // The sheet stays opaque. Its contents can still be fading on a slow frame.
        let during = read();
        for (const until = performance.now() + 5000; performance.now() < until && during?.holds.some(v => v !== softened);) {
            await new Promise(requestAnimationFrame);
            during = read();
        }
        const lit = [...document.querySelectorAll('.drag-active')].map((area) => area.id);
        fire('drop');
        return { rest, during, lit, receives_after: document.documentElement.dataset.fileDrop || null,
            staged: document.querySelectorAll('#page-chat .attach-badge').length }; }""" % SHEET
    try:
        sidebar = page.evaluate(MIDDLE, "#primary-sidebar")
        # Open, its fade run.
        opened = "selector => { const sheet = document.querySelector(selector); return Boolean(sheet) && getComputedStyle(sheet).opacity === '1'; }"
        page.click("#chat-model-mode .chat-model-head")
        page.wait_for_function(opened, arg=".ui-popup.model-sheet")
        facts["modal"] = page.evaluate("() => document.querySelectorAll('dialog[open], [aria-modal=\"true\"]').length")
        facts["model"] = page.evaluate(held, [*sidebar, ".ui-popup.model-sheet", SOFTENED])
        page.keyboard.press("Escape")
        page.wait_for_selector(".ui-popup.model-sheet", state="detached")
        page.click("#page-chat #chat-plus")
        page.wait_for_function(opened, arg=".chat-plus-menu")
        facts["plus"] = page.evaluate(held, [*sidebar, ".chat-plus-menu", SOFTENED])
    finally:
        record(f"window-drop-open-sheets-{shell_ui['engine']}", facts)
        page.close()
    assert facts["modal"] == 0, ("the case: the desktop Model sheet is no dialog", facts)
    for name, staged in (("model", 1), ("plus", 2)):
        seen = facts[name]
        assert seen["rest"] == {"surface": 1, "holds": [1]}, ("the case: the sheet is open, at full strength", name, seen)
        assert seen["lit"] == ["chat-input-area"], ("the room under its own sheet still takes the file", name, seen)
        assert seen["during"] == {"surface": 1, "holds": [SOFTENED]}, ("what it holds softens, its surface stays whole", name, seen)
        assert seen["receives_after"] is None and seen["staged"] == staged, ("let go, the file is the room's", name, seen)


# An open "+" menu while a file is held at a point of the window and then taken out of it: at rest, held, held while
# words arrive in the draft (dictated or pasted: two more lines) and after, the fields that are lit, Main's words and
# their box, its field's box, the menu's box and how much of itself it shows.
PLUS_DRAG = """async ([x, y]) => { const at = document.elementFromPoint(x, y), transfer = new DataTransfer();
    transfer.items.add(new File(['dropped'], 'dropped.txt', { type: 'text/plain' }));
    const fire = (type) => at.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer, clientX: x, clientY: y }));
    const box = (el) => { const b = el?.getBoundingClientRect(); return b ? { left: b.left, top: b.top, bottom: b.bottom, right: b.right } : null; };
    const settled = async () => { await new Promise((resolve) => setTimeout(resolve, 400));
        for (const until = performance.now() + 5000; performance.now() < until && document.getAnimations().some(
            (motion) => motion instanceof CSSTransition && motion.playState !== 'finished');) await new Promise(requestAnimationFrame); };
    const picture = () => { const hint = document.querySelector('#page-chat .chat-drop-hint');
        return { lit: [...document.querySelectorAll('.drag-active')].map((area) => area.id),
            words: getComputedStyle(hint).visibility === 'visible' ? hint.textContent : '', hint: box(hint),
            field: box(document.querySelector('#page-chat .chat-field')), menu: box(document.querySelector('.chat-plus-menu')),
            sheet: (%s)('.chat-plus-menu') }; };
    await settled();
    const rest = picture();
    fire('dragenter'); fire('dragover');
    await settled();
    const held = picture();
    const input = document.querySelector('#page-chat textarea');
    input.value += '\\nwith a second line\\nand a third';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    fire('dragover');
    await settled();
    const grown = picture();
    fire('dragleave');
    await settled();
    return { rest, held, grown, after: picture() }; }""" % SHEET


@pytest.mark.parametrize("window", [dict(width=820, height=1180, touch=True, sidebar=SNAPSHOT_SIDEBAR),
                                    dict(width=1230, height=575)], ids=["tablet", "low-desk"])
def test_an_open_plus_menu_stands_clear_of_the_words_a_file_drag_puts_above_a_draft(shell_ui, window):
    """With a typed draft and the "+" menu open, a file held over the window lights the field, which rises by the
    words' line above the draft (#5035). The menu stays open, softened as under any drag, and stands above that line
    and the risen field, where "+" alone would leave it over them (a tablet beside the 426 px sidebar an owner saved,
    a low desk window), also as words arriving meanwhile grow the draft under that line (a late dictation, a paste).
    Taken out of the window, the light leaves and the menu is where "+" put it."""
    page = _desk(shell_ui, **window)
    facts = {"engine": shell_ui["engine"], "window": window}
    try:
        page.fill("#chat-input", "A draft")
        page.click("#page-chat #chat-plus")
        page.wait_for_function("""selector => { const sheet = document.querySelector(selector);
            return Boolean(sheet) && getComputedStyle(sheet).opacity === '1'; }""", arg=".chat-plus-menu")
        facts["drag"] = page.evaluate(PLUS_DRAG, page.evaluate(MIDDLE, "#primary-sidebar"))
    finally:
        record(f"window-drop-plus-menu-{window['width']}-{shell_ui['engine']}", facts)
        page.close()
    rest, held, grown, after = (facts["drag"][key] for key in ("rest", "held", "grown", "after"))
    assert held["lit"] == ["chat-input-area"] and held["words"], ("the case: Main's field lights and says its words", facts)
    assert rest["menu"]["bottom"] > held["hint"]["top"], ("the case: where \"+\" put it, the menu would cover the words", facts)
    assert grown["lit"] == held["lit"] and grown["field"]["top"] < held["field"]["top"] - 0.5, (
        "the case: the draft grew under the words while the file was held", facts)
    for seen in (held, grown):
        assert seen["menu"]["bottom"] <= seen["hint"]["top"] + 0.5 and seen["menu"]["bottom"] <= seen["field"]["top"] + 1, (
            "held, the menu stands above the words and the risen field (a rounding pixel at most)", seen, facts)
    assert held["sheet"] == {"surface": 1, "holds": [SOFTENED]}, ("it stays open, softened with the rest of the window", facts)
    assert after["lit"] == [] and after["menu"] == rest["menu"], ("the drag over, the menu is where \"+\" put it", facts)


# Presses that land in Main while a Project leaves it: the room and the control each click reached, and the socket's
# command frames.
CLICKS = """() => { window.__clicks = []; addEventListener('click', (event) => { const button = event.target.closest?.('button');
    window.__clicks.push({ room: event.target.closest?.('#page-chat, #project-panel')?.id || null,
        control: button?.id || button?.dataset?.chatCommand || button?.className || null }); }, true); }"""


@pytest.mark.parametrize("how", ["second-tap", "registry-removal"])
@pytest.mark.parametrize("width,height,touch", [(390, 844, True), (844, 722, False)], ids=["phone", "docked-844"])
def test_a_press_at_a_leaving_projects_close_never_reaches_mains_panic(shell_ui, how, width, height, touch):
    """Main's Panic (or another control of its bar) stands under a Project's × once the Project is gone. While the room
    leaves its place takes no press, so a second press at × as the Project fades, or one press there right after the
    Project was removed elsewhere, reaches nothing: no command is sent and nothing of Main is pressed. Main's
    settled Panic still sends its command, once (the fixture's socket)."""
    page = shell_ui["new_page"](viewport={"width": width, "height": height}, has_touch=touch)
    transport = Transport(page, projects=[PROJECT, OTHER_PROJECT], history={1: _addressed(1, "Main"),
                                                                         42: _addressed(42, "Project")})
    facts = {"engine": shell_ui["engine"], "how": how, "width": width}
    sent = []
    press = page.touchscreen.tap if touch else page.mouse.click
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-messages .chat-message-reply")
        page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECT)
        page.wait_for_selector("#project-panel.open .chat-message-reply")
        page.wait_for_timeout(600)
        page.evaluate(CLICKS)
        transport.sockets[-1].on_message(lambda raw: sent.append(json.loads(raw)))
        box = page.locator("#project-panel-close").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        if how == "second-tap":  # a finger's second tap 60 ms later; a mouse's double click
            if touch:
                press(x, y)
                page.wait_for_timeout(60)
            else:
                page.mouse.dblclick(x, y, delay=30)
        else:
            transport.projects = [{**PROJECT, "lifecycle": "deleting"}, OTHER_PROJECT]
            transport.send({"type": "projects_changed"})
            page.wait_for_function("""() => { const panel = document.querySelector('#project-panel');
                return !panel.hidden && !panel.classList.contains('open') && panel.querySelector('.chat-instance-panel')?.inert; }""",
                                   polling="raf")
        if how == "registry-removal" or touch:
            press(x, y)
        page.wait_for_timeout(400)
        facts["leaving"] = {"clicks": page.evaluate("window.__clicks.splice(0)"), "panic": [f for f in sent if f.get("cmd") == "/panic"]}
        page.wait_for_function("() => document.querySelector('#project-panel').hidden")
        panic = page.locator('#page-chat [data-chat-command="panic"]:visible').first.bounding_box()
        press(panic["x"] + panic["width"] / 2, panic["y"] + panic["height"] / 2)
        page.wait_for_timeout(400)
        facts["settled"] = {"panic": [f for f in sent if f.get("cmd") == "/panic"]}
    finally:
        record(f"room-bar-leaving-close-{how}-{width}-{shell_ui['engine']}", facts)
        page.close()
    leaving = facts["leaving"]
    assert leaving["panic"] == [], ("no command from a press at a leaving Project's ×", facts)
    assert [c for c in leaving["clicks"] if c["room"] == "page-chat"] == [], ("nothing of Main is pressed", facts)
    assert len(facts["settled"]["panic"]) == 1, ("Main's settled Panic sends its command once", facts)


WIDE_LANE = """async (dir) => { const root = document.documentElement, feed = document.getElementById('chat-messages');
    const frames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    root.dir = dir;
    const wide = document.createElement('style');
    wide.textContent = '#chat-messages::-webkit-scrollbar { width: 18px; }';
    document.head.append(wide);
    feed.style.overflowY = 'hidden'; void feed.offsetWidth; feed.style.overflowY = '';  // the engine redraws its lane
    window.dispatchEvent(new Event('resize'));
    for (let i = 0; i < 20 && getComputedStyle(feed).getPropertyValue('--chat-feed-lane').trim() !== '18px'; i += 1) await frames();
    feed.scrollTop = 0;
    await frames();
    const r = feed.getBoundingClientRect(), bar = document.querySelector('#page-chat .chat-page-header');
    const strip = bar.getBoundingClientRect().top + parseFloat(getComputedStyle(bar, '::after').height);
    const x = dir === 'rtl' ? r.left + 9 : r.right - 9, y = r.top + 12;
    return { x, y, strip, lane: getComputedStyle(feed).getPropertyValue('--chat-feed-lane').trim(),
        drawn: feed.offsetWidth - feed.clientWidth, feed: document.elementFromPoint(x, y) === feed }; }"""


# WebKit only: headless Chromium hides its scrollbars (Playwright's --hide-scrollbars) and draws no lane to grab.
@pytest.mark.parametrize("shell_ui", ["webkit"], indirect=True)
@pytest.mark.parametrize("direction", ["ltr", "rtl"])
def test_a_widened_scrollbar_beside_the_bar_keeps_its_drag(shell_ui, direction):
    """A reader with a wider scrollbar (an accessibility setting) grabs its thumb beside the room's bar: the bar's strip
    leaves the lane the room measures, so a real drag there moves the feed, in either direction."""
    page = shell_ui["new_page"](viewport={"width": 1100, "height": 838}, has_touch=False)
    Transport(page, projects=[PROJECT], history={1: _addressed(1, "Main")})
    facts = {"engine": shell_ui["engine"], "direction": direction}
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-messages .chat-message-reply")
        page.wait_for_timeout(500)
        facts.update(page.evaluate(WIDE_LANE, direction))
        page.mouse.move(facts["x"], facts["y"])
        page.mouse.down()
        page.mouse.move(facts["x"], facts["y"] + 160, steps=20)
        page.mouse.up()
        page.wait_for_timeout(200)
        facts["scrolled"] = page.evaluate("() => document.getElementById('chat-messages').scrollTop")
    finally:
        record(f"room-wide-lane-{direction}-{shell_ui['engine']}", facts)
        page.close()
    assert facts["drawn"] == 18 and facts["lane"] == "18px" and facts["y"] < facts["strip"], ("the case: a wide lane by the strip", facts)
    assert facts["feed"] and facts["scrolled"] > 100, ("the drag moves the feed", facts)


def test_toast_focus_timeout_and_disposal(shell_ui):
    page = shell_ui["page"]
    Transport(page)
    page.goto(shell_ui["url"] + "/")
    page.wait_for_selector("#chat-input")
    page.evaluate("""async () => {
        const {showToast} = await import('/static/modules/toast.js');
        window.testNotice = showToast('Focused notice', 'info', {ttl: 100, dismissLabel: 'Close test notice'});
        window.testNotice.querySelector('button').focus();
    }""")
    page.wait_for_timeout(250)
    assert page.get_by_label("Close test notice").count() == 1
    page.locator("#chat-input").focus()
    page.wait_for_selector("[aria-label='Close test notice']", state="detached")
    page.evaluate("""async () => {
        const {showToast} = await import('/static/modules/toast.js');
        const notice = showToast('Dispose without animation', 'info', {ttl: 6000});
        notice.dispose();
        if (notice.isConnected) throw new Error('dispose left the toast mounted');
    }""")


def _settled(page):
    """Paint what was asked for, let a real frame report the sizes, and paint what those reports ask for."""
    settle_frames(page)
    # A fixed page clock makes animation frames of timers. Sizes are still reported in a real frame, to the app's observers
    # before one made later.
    page.wait_for_function("""() => new Promise(done => {
        const seen = new ResizeObserver(() => { seen.disconnect(); done(true); });
        seen.observe(document.body);
    })""")
    settle_frames(page)


@pytest.mark.parametrize("touch", [False, True], ids=["mouse", "finger"])
def test_status_fitting_skips_unchanged_paints_and_tracks_capsule_width(shell_ui, touch):
    # A mouse's narrow window and any docked bar fit the word to the room the capsule leaves; a phone (the stack layout
    # under a finger) shows the mark alone and fits nothing.
    page = shell_ui["new_page"](viewport={"width": 900 if touch else 390, "height": 844}, timezone_id="UTC", has_touch=touch)
    transport = Transport(page, activities=[activity("main-work", "thinking")], history={1: reading(14)})
    _fixed_wake(page, transport)
    census = transport.body
    probe = 0
    transport.body = lambda **kwargs: {**census(**kwargs), "task_bindings": {"statusFitProbe": probe}}
    page.add_init_script("""(() => {
        // The test drives three forced reads. Leave animation frames and observers live, but not the room poll.
        const interval = window.setInterval.bind(window);
        window.setInterval = (fn, ms, ...args) => interval(
            fn.name === 'pollShownRoomState' ? () => {} : fn, ms, ...args);
        let bindings, applying = 0;
        Object.defineProperty(window, '__ouroTaskBindings', {
            get: () => bindings,
            set(value) {
                bindings = value;
                applying = value.statusFitProbe || 0;
                // Opening the socket retires pre-open reads. Observe the untagged census as the app applies it.
                if (!applying && window.__ouroWs?.isConnected()) window.__statusFitOpenStateApplied = true;
                queueMicrotask(() => { applying = 0; });
            },
        });
        // Carry the response tag only into frames enqueued by its synchronous application.
        const frame = window.requestAnimationFrame.bind(window);
        window.__statusFitFrame = 0;
        window.requestAnimationFrame = fn => {
            const probe = applying;
            if (!probe) return frame(fn);
            return frame(time => {
                window.__statusFitFrame = probe;
                try { fn(time); } finally { window.__statusFitFrame = 0; }
            });
        };
    })();""")
    page.goto(shell_ui["url"])
    page.wait_for_selector("#page-chat .rw-trigger:not(:disabled)")
    page.wait_for_function("document.querySelector('#page-chat .rw-trigger').title === 'Thinking'")
    # A start measures the word for its own reasons, however late they come: the dictionary, which the app reads again once
    # connected (this read waits its turn behind that one), the fonts and the first size report. Only then count.
    page.evaluate("""async () => {
        const words = await import('/static/modules/i18n.js');
        await words.pendingBootRead();
        await words.refreshDictionary();
        await document.fonts.ready;
    }""")
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for(state="visible")
    page.wait_for_function("scope => window.__statusFitOpenStateApplied && window.__ouroWs.isConnected()"
                           " && window.__ouroWs.servingProfileScope() === scope", arg=PREVIEW_SCOPE)
    _settled(page)
    page.evaluate("""() => {
        const trigger = document.querySelector('#page-chat .rw-trigger');
        const badge = trigger.querySelector('.status-badge');
        const width = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollWidth').get;
        const title = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'title');
        window.__wordReads = 0;
        window.__statusFitPaints = [];
        Object.defineProperty(badge, 'scrollWidth', {get() { window.__wordReads++; return width.call(this); }});
        // paintTrigger reconciles this tooltip after its fit decision, even when the word has not changed.
        Object.defineProperty(trigger, 'title', {
            get() {
                const probe = window.__statusFitFrame;
                if (probe) window.__statusFitPaints.push(probe);
                return title.get.call(this);
            },
            set(value) { title.set.call(this, value); },
        });
    }""")
    for probe in range(1, 4):
        before = transport.state_reads
        transport.send({"type": "projects_changed"})
        page.wait_for_function("probe => window.__statusFitPaints.includes(probe)", arg=probe)
        _settled(page)
        assert transport.state_reads == before + 1, "each command must drive one isolated census read"
        assert page.evaluate("window.__statusFitPaints") == list(range(1, probe + 1))
    unchanged = page.evaluate("window.__wordReads")
    assert unchanged == 0, "unchanged census paints must not measure and rewrite the status word"
    word_off = "document.querySelector('#page-chat .rw-trigger').dataset.word === 'off'"
    title = page.locator("#page-chat .app-page-title")
    if touch:
        # Docked under a finger the word is fitted; the turn to a phone's stack leaves the mark alone, whatever room the
        # capsule has, with no word measured for it, and the turn back brings the word.
        assert not page.evaluate(word_off), "the case: a word to take away"
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function(word_off)
        page.wait_for_timeout(250)
        narrow = page.evaluate("window.__wordReads")
        assert narrow == 0, "a phone fits no word beside a mark"
        page.set_viewport_size({"width": 900, "height": 844})
        page.wait_for_function(f"!({word_off})")
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function(word_off)
    else:
        # Beside "Main Chat" the word may have no room here. Bring it back first, so the long title has a word to take away.
        title.evaluate("el => { el.textContent = 'Main'; }")
        page.wait_for_function(f"!({word_off})")
        title.evaluate("el => { el.textContent = 'A long title that leaves room only for the mark'; }")
        page.wait_for_function(word_off)
        page.wait_for_timeout(250)
        narrow = page.evaluate("window.__wordReads")
        page.wait_for_timeout(250)
        assert page.evaluate("window.__wordReads") == narrow > 0, "observing the fitted capsule must settle"
        title.evaluate("el => { el.textContent = 'Main'; }")
        page.wait_for_function(f"!({word_off})")
    capsule = page.locator("#page-chat .app-page-title-row")
    paint = "el => { const s = getComputedStyle(el); return s.backgroundImage + ' ' + s.backgroundColor; }"
    rest = capsule.evaluate(paint)
    title.hover()
    page.wait_for_timeout(160)
    hover = capsule.evaluate(paint)
    assert touch or hover != rest, "hovering the title answers across the whole capsule (a finger has no hover)"
    title.click()
    page.wait_for_selector("#page-chat .rw-shade:not([hidden])")
    title.click()
    page.wait_for_selector("#page-chat .rw-shade", state="hidden", timeout=2000)
    title.click()
    page.wait_for_selector("#page-chat .rw-shade:not([hidden])")
    record(f"status-fit-{'finger' if touch else 'mouse'}-{shell_ui['engine']}", {"unchangedReads": unchanged, "narrowReads": narrow,
                                               "rest": rest, "hover": hover})
    page.keyboard.press("Escape")
    assert page.locator("#page-chat .rw-trigger").evaluate("el => el === document.activeElement")


def test_separate_ui_history_oracle_sees_in_feed_gaps(shell_ui):
    from tests.test_separate_ui_browser import _history_notice

    page = shell_ui["page"]
    page.set_content('''<div id="toast-stack"><div class="toast" hidden><span class="toast-words">Some saved history could not
        be loaded.</span></div><div class="toast"><span class="toast-words">Saved.</span></div></div>
        <div id="page-chat">
        <div class="chat-load-older has-gaps"><span class="chat-load-older-note">History has gaps</span>
        <span class="chat-history-gap" hidden>Separate gap</span></div></div>''')
    assert _history_notice(page) == "History has gaps", "a hidden notice, or one not about history, is not seen"
    page.locator('.chat-load-older-note').evaluate("el => { el.hidden = true; }")
    page.locator('.chat-history-gap').evaluate("el => { el.hidden = false; }")
    assert _history_notice(page) == "Separate gap"
    page.locator('.chat-load-older').evaluate("el => { el.classList.remove('has-gaps'); }")
    assert _history_notice(page) == ""
    page.locator('#toast-stack .toast[hidden]').evaluate("el => { el.hidden = false; }")
    assert " ".join(_history_notice(page).split()) == "Some saved history could not be loaded."
