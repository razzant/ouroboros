"""A closing Project's place takes no press until it has gone (#4814; owner 2026-12-08, 1A and 2A).

The real SPA over the mock transport of tests/test_floating_shell_browser.py. The exit is lengthened by a style override
of the motion tokens, so every press lands well inside it under any load; each press proves it did (the panel is not
yet hidden when it lands)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tests._phone_room_shared import telegram_sdk
from tests.test_window_chrome_browser import DOCUMENT_SCRIPT, PORT, apply
from tests.test_floating_shell_browser import (OTHER_PROJECT, PROJECT, Transport, _addressed, record,
                                               shell_ui as shell_ui, subscription_ui as subscription_ui)

pytestmark = [pytest.mark.ui_browser]

EXIT_MS = 3200      # the lengthened exit: presses at a quarter, a half and three quarters of it
ARRIVAL_MS = 6000   # the lengthened arrival of the close-during-arrival case (a reversed transition runs shorter)
LAYOUTS = {"phone": (390, 844, True), "finger-side": (844, 390, True), "finger-tablet": (820, 1180, True),
           "desk-window": (844, 722, False), "desk-wide": (1440, 900, False)}
# Right to left for the docked kinds (a finger's column, a desk's panel); the phone's card fills the screen either way.
CASES = [("phone", "ltr")] + [(layout, direction) for layout in list(LAYOUTS)[1:] for direction in ("ltr", "rtl")]

# The tokens the panel's exit runs on: docked it slides on --motion-close; the phone's card moves on it and fades on
# --motion-fade; --motion-open is the docked arrival (web/style.css ".project-panel").
SLOW = """(ms) => { for (const token of ['--motion-close', '--motion-fade', '--motion-open'])
    document.documentElement.style.setProperty(token, ms + 'ms'); }"""
# What each press reached (the room and the control, as CLICKS of tests/test_floating_shell_browser.py reads them) and
# whether the panel was already hidden as it landed; and each commit of the shell's layer stack (one per navigation sync).
PROBE = """() => { const panel = document.querySelector('#project-panel'); window.__presses = []; window.__commits = 0;
    addEventListener('click', (event) => { const button = event.target.closest?.('button');
        window.__presses.push({ room: event.target.closest?.('#page-chat, #project-panel')?.id || null,
            control: button?.id || button?.dataset?.chatCommand || button?.className || null, hidden: panel.hidden }); }, true);
    window.__ouroLayers.onChange(() => { window.__commits += 1; }); }"""
PANEL = """() => { const panel = document.querySelector('#project-panel'), main = document.querySelector('#page-chat');
    return { hidden: panel.hidden, open: panel.classList.contains('open'), mainInert: Boolean(main.closest('[inert]')) }; }"""
LEAVING = "() => { const p = document.querySelector('#project-panel'); return !p.hidden && !p.classList.contains('open'); }"
OPEN_PROJECT = "p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))"


def _room(shell_ui, layout, direction="ltr"):
    """A page of that layout with Main and one Project open and settled; the socket's command frames; ×'s centre."""
    width, height, touch = LAYOUTS[layout]
    page = shell_ui["new_page"](viewport={"width": width, "height": height}, has_touch=touch)
    transport = Transport(page, projects=[PROJECT, OTHER_PROJECT], history={1: _addressed(1, "Main"),
                                                                         42: _addressed(42, "Project")})
    sent = []
    page.goto(shell_ui["url"])
    page.wait_for_selector("#chat-messages .chat-message-reply")
    page.evaluate(OPEN_PROJECT, PROJECT)
    page.wait_for_selector("#project-panel.open .chat-message-reply")
    page.wait_for_timeout(600)
    # Set on the settled page: the English paint removes `dir` once the language answers (web/modules/i18n.js).
    page.evaluate("d => { document.documentElement.dir = d; }", direction)
    page.wait_for_timeout(100)
    page.evaluate(PROBE)
    transport.sockets[-1].on_message(lambda raw: sent.append(json.loads(raw)))
    box = page.locator("#project-panel-close").bounding_box()
    point = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    shape = page.evaluate("() => ({ shell: document.documentElement.dataset.layout, pointer: document.documentElement.dataset.pointer || '',"
                          " written: getComputedStyle(document.documentElement).direction })")
    return page, transport, sent, point, shape


def _panics(sent):
    return [frame for frame in sent if frame.get("cmd") == "/panic"]


def _press_through(page, press, point, since, span, parts=(0.25, 0.5, 0.75)):
    """Press ×'s point at each part of the exit that began at `since`; what the panel was after each press."""
    after = []
    for part in parts:
        page.wait_for_timeout(max(0, since + span * part / 1000 - time.monotonic()) * 1000)
        press(*point)
        after.append(page.evaluate(PANEL))
    return after


def _settled_panic(page, press, sent):
    """After the panel is hidden, one press on Main's visible Panic: the frames it sent."""
    page.wait_for_function("() => document.querySelector('#project-panel').hidden", timeout=15000)
    page.wait_for_timeout(100)
    before = len(_panics(sent))
    panic = page.locator('#page-chat [data-chat-command="panic"]:visible').first.bounding_box()
    press(panic["x"] + panic["width"] / 2, panic["y"] + panic["height"] / 2)
    page.wait_for_timeout(400)
    return len(_panics(sent)) - before


@pytest.mark.parametrize("how", ["close", "registry-removal", "sync-mid-exit", "close-during-arrival"])
@pytest.mark.parametrize("layout,direction", CASES, ids=[f"{layout}-{direction}" for layout, direction in CASES])
def test_a_press_where_a_leaving_projects_close_stood_reaches_nothing(shell_ui, layout, direction, how):
    """While a closed Project is on its way out (closed by ×, removed in another window, with a navigation sync landing
    in the middle of the exit, or closed while it was still arriving), a press where its × stood, at a quarter, a half
    and three quarters of the exit, sends no command and presses nothing of Main: the leaving bar's controls are dead,
    the Main it covered stays inert and a desk's scrim keeps the press until the panel is hidden. Once it is hidden,
    Main's visible Panic sends its command, once (no confirmation, no delay)."""
    page, transport, sent, point, shape = _room(shell_ui, layout, direction)
    touch = LAYOUTS[layout][2]
    press = page.touchscreen.tap if touch else page.mouse.click
    facts = {"engine": shell_ui["engine"], "layout": layout, "direction": direction, "how": how, **shape}
    span = EXIT_MS
    try:
        if how == "close-during-arrival":
            # The settled ×'s point is known; the Project is closed, opened again slowly and closed by Escape while its
            # panel is still coming in (a finger's docked column makes Main inert only when the panel has arrived).
            page.keyboard.press("Escape")
            page.wait_for_function("() => document.querySelector('#project-panel').hidden")
            page.evaluate(SLOW, ARRIVAL_MS)
            page.evaluate(OPEN_PROJECT, PROJECT)
            page.wait_for_function("() => document.querySelector('#project-panel').classList.contains('open')", polling="raf")
            page.wait_for_timeout(ARRIVAL_MS / 3)
            facts["arriving"] = page.evaluate(PANEL)
            page.keyboard.press("Escape")
            since, span = time.monotonic(), 2000  # the reversed exit runs a part of its token: three early presses
        else:
            span = EXIT_MS * 2 if how == "sync-mid-exit" else EXIT_MS  # room for the pushed read before the first press
            page.evaluate(SLOW, span)
            if how == "registry-removal":
                transport.projects = [{**PROJECT, "lifecycle": "deleting"}, OTHER_PROJECT]
                transport.send({"type": "projects_changed"})
                page.wait_for_function(LEAVING, polling="raf")
            else:
                press(*point)
            since = time.monotonic()
        facts["closed"] = page.evaluate(PANEL)
        page.evaluate("window.__presses.splice(0)")  # the close's own press is not one of the presses that follow
        if how == "sync-mid-exit":
            # Another Project's row changes: the state read that follows the push repaints the list and syncs the shell.
            commits = page.evaluate("window.__commits")
            transport.projects = [PROJECT, {**OTHER_PROJECT, "name": "Release notes, renamed"}]
            transport.send({"type": "projects_changed"})
            page.wait_for_function("n => window.__commits > n", arg=commits, timeout=span / 2)
            facts["synced"] = page.evaluate(PANEL)
        facts["after_press"] = _press_through(page, press, point, since, span)
        facts["written_at_press"] = page.evaluate("() => getComputedStyle(document.documentElement).direction")
        page.wait_for_timeout(300)
        facts["leaving"] = {"clicks": page.evaluate("window.__presses.splice(0)"), "panic": _panics(sent)}
        facts["settled_panics"] = _settled_panic(page, press, sent)
    finally:
        record(f"project-exit-press-{how}-{layout}-{direction}-{shell_ui['engine']}", facts)
        page.close()
    assert facts["shell"] == ("stack" if layout == "phone" else "docked"), ("the case: the layout", facts)
    assert facts["written"] == facts["written_at_press"] == direction, ("the case: the writing direction", facts)
    assert (facts["pointer"] == "coarse") == touch, ("the case: the primary input", facts)
    assert facts["closed"] == {**facts["closed"], "hidden": False, "open": False}, ("the case: the Project is leaving", facts)
    if how == "close-during-arrival":
        assert facts["arriving"]["open"] and not facts["arriving"]["hidden"], ("the case: closed while arriving", facts)
    if how == "sync-mid-exit":
        assert not facts["synced"]["hidden"], ("the case: a sync while the Project is leaving", facts)
    # The panel is not yet hidden after each press returned, so each landed inside the exit (a touch on an inert room
    # makes no click in WebKit, so the clicks alone cannot say it).
    assert [each["hidden"] for each in facts["after_press"]] == [False] * 3, ("the case: every press lands inside the exit", facts)
    if touch and how != "close-during-arrival":  # a room that covered Main: Main waits for the exit, whichever sync ran
        assert all(each["mainInert"] for each in facts["after_press"]), ("the Main a leaving Project covered stays inert", facts)
    leaving = facts["leaving"]
    assert not any(c["hidden"] for c in leaving["clicks"]), ("the case: no press after the panel was hidden", facts)
    assert leaving["panic"] == [], ("no command from a press where a leaving Project's × stood", facts)
    assert [c for c in leaving["clicks"] if c["room"] == "page-chat"] == [], ("nothing of Main is pressed", facts)
    assert [c for c in leaving["clicks"] if c["control"] == "panic"] == [], ("no Panic is pressed, the leaving bar's included", facts)
    assert facts["settled_panics"] == 1, ("Main's settled Panic sends its command once", facts)


# The centre of a control that shows, or null.
CENTRE = """(sel) => { const el = [...document.querySelectorAll(sel)].find((c) => c.getClientRects().length);
    if (!el) return null; const r = el.getBoundingClientRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2, name: el.id || el.dataset.chatCommand || el.className }; }"""
# The Project bar's controls that show, from its trailing end: each one's centre and the control of Main that lies under
# that point with the Project's panel taken out of the hit test (what a press there would reach if nothing held it).
BAR_OVER_MAIN = """() => { const panel = document.querySelector('#project-panel');
    const controls = [...panel.querySelectorAll('.project-panel-bar :is(button, .cx-chip)')]
        .filter((c) => c.getClientRects().length)
        .sort((a, b) => b.getBoundingClientRect().right - a.getBoundingClientRect().right)
        .map((c) => { const r = c.getBoundingClientRect();
            return { x: r.left + r.width / 2, y: r.top + r.height / 2, name: c.id || c.dataset.chatCommand || c.className }; });
    const was = panel.style.visibility; panel.style.visibility = 'hidden';
    const held = [...document.querySelectorAll('[inert]')]; held.forEach((el) => { el.inert = false; });
    for (const control of controls) { const b = document.elementFromPoint(control.x, control.y)?.closest('#page-chat button');
        control.over = b ? (b.id || b.dataset.chatCommand || b.className) : null; }
    held.forEach((el) => { el.inert = true; }); panel.style.visibility = was;
    return controls; }"""


def test_in_telegrams_fullscreen_row_a_press_while_a_project_leaves_reaches_nothing(shell_ui):
    """Telegram's fullscreen on a phone: a room's bar is Telegram's shared row, the Project's own × gives way to Telegram's
    Back, and Main's Panic stands in the same row once the Project is gone. The Project is closed by Telegram's Back; while
    it leaves, presses at the point where Main's Panic will stand and at the Project bar's own trailing control send no
    command and press nothing of Main, which stays inert until the panel is hidden. Then Main's Panic sends once. In this
    row the two points are one: the bar's trailing control is the Project's own Panic, and it stands exactly over Main's
    (the card fades where it stands), so one press there has two Panics to reach."""
    page = shell_ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    page.add_init_script(telegram_sdk(fullscreen='grant', insets={'top': 47, 'bottom': 34}, content={'top': 46}))
    html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")
    html = html.replace('<html', '<html data-ouroboros-host="telegram"', 1)
    page.route(shell_ui["url"] + "/", lambda route: route.fulfill(content_type="text/html", body=html))
    transport = Transport(page, projects=[PROJECT, OTHER_PROJECT], history={1: _addressed(1, "Main"),
                                                                         42: _addressed(42, "Project")})
    sent = []
    press = page.touchscreen.tap
    facts = {"engine": shell_ui["engine"]}
    try:
        page.goto(shell_ui["url"] + "/")
        page.wait_for_selector("#chat-messages .chat-message-reply")
        page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
        page.wait_for_timeout(400)
        facts["shell"] = page.evaluate("() => document.documentElement.dataset.layout")
        facts["main_panic"] = page.evaluate(CENTRE, '#page-chat [data-chat-command="panic"]')
        page.evaluate(OPEN_PROJECT, PROJECT)
        page.wait_for_selector("#project-panel.open .chat-message-reply")
        page.wait_for_timeout(600)
        page.evaluate(PROBE)
        transport.sockets[-1].on_message(lambda raw: sent.append(json.loads(raw)))
        facts["close_shown"] = page.evaluate(CENTRE, "#project-panel-close") is not None
        facts["bar"] = page.evaluate(BAR_OVER_MAIN)
        facts["back"] = page.evaluate("() => ({ visible: window.__tg.app.BackButton.isVisible,"
                                      " bound: typeof window.__tg.app.BackButton.callback })")
        page.evaluate(SLOW, EXIT_MS)
        page.evaluate("() => window.__tg.app.BackButton.callback()")
        since = time.monotonic()
        facts["closed"] = page.evaluate(PANEL)
        points = [facts["main_panic"], facts["bar"][0], facts["main_panic"], facts["bar"][0]]
        facts["after_press"] = [_press_through(page, press, (point["x"], point["y"]), since, EXIT_MS, parts=(part,))[0]
                                for part, point in zip((0.2, 0.4, 0.6, 0.8), points)]
        page.wait_for_timeout(300)
        facts["leaving"] = {"clicks": page.evaluate("window.__presses.splice(0)"), "panic": _panics(sent)}
        facts["settled_panics"] = _settled_panic(page, press, sent)
    finally:
        record(f"project-exit-press-telegram-fullscreen-{shell_ui['engine']}", facts)
        page.close()
    assert facts["shell"] == "stack" and facts["main_panic"] and facts["back"] == {"visible": True, "bound": "function"}, (
        "the case: a phone in Telegram's fullscreen, Main's Panic in the row, Telegram's Back shown for the Project", facts)
    assert not facts["close_shown"], ("the case: the Project's own × gives way to Telegram's Back", facts)
    assert (facts["bar"][0]["name"], facts["bar"][0]["over"]) == ("panic", "panic"), (
        "the case: the Project bar ends with its own Panic, over Main's", facts)
    assert facts["closed"] == {"hidden": False, "open": False, "mainInert": True}, ("the case: the Project is leaving", facts)
    assert [each["hidden"] for each in facts["after_press"]] == [False] * 4, ("the case: every press lands inside the exit", facts)
    assert all(each["mainInert"] for each in facts["after_press"]), ("Main stays inert while the Project leaves", facts)
    leaving = facts["leaving"]
    assert leaving["panic"] == [], ("no command from a press while the Project leaves", facts)
    assert [c for c in leaving["clicks"] if c["room"] == "page-chat"] == [], ("nothing of Main is pressed", facts)
    assert [c for c in leaving["clicks"] if c["control"] == "panic"] == [], ("no Panic is pressed", facts)
    assert facts["settled_panics"] == 1, ("Main's settled Panic sends its command once", facts)


@pytest.mark.parametrize("layout", ["phone", "finger-side", "desk-window"])
def test_with_reduced_motion_a_closed_project_is_put_away_at_once(shell_ui, layout):
    """Reduced motion: the phone's card has no transition and is hidden on the next frames; docked, the panel fades on
    --motion-fade and is hidden then. Nothing throws (the fixture fails on any page error), Main is released, and its
    Panic then sends once (a press after the exit meets what is there: owner 2026-12-08, 2A)."""
    width, height, touch = LAYOUTS[layout]
    page = shell_ui["new_page"](viewport={"width": width, "height": height}, has_touch=touch, reduced_motion="reduce")
    transport = Transport(page, projects=[PROJECT, OTHER_PROJECT], history={1: _addressed(1, "Main"),
                                                                         42: _addressed(42, "Project")})
    sent = []
    press = page.touchscreen.tap if touch else page.mouse.click
    facts = {"engine": shell_ui["engine"], "layout": layout}
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-messages .chat-message-reply")
        page.evaluate(OPEN_PROJECT, PROJECT)
        page.wait_for_selector("#project-panel.open .chat-message-reply")
        page.wait_for_timeout(600)
        transport.sockets[-1].on_message(lambda raw: sent.append(json.loads(raw)))
        facts["reduced"] = page.evaluate("() => matchMedia('(prefers-reduced-motion: reduce)').matches")
        facts["fade_ms"] = page.evaluate("() => parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--motion-fade'))")
        # The frames and the time from the close to the hidden panel, counted in the page.
        facts["exit"] = page.evaluate("""() => new Promise((resolve) => { const panel = document.querySelector('#project-panel');
            const start = performance.now(); let frames = 0;
            const look = () => { if (panel.hidden) resolve({ frames, ms: performance.now() - start, hidden: true });
                else if (performance.now() - start > 3000) resolve({ frames, ms: performance.now() - start, hidden: false });
                else { frames += 1; requestAnimationFrame(look); } };
            document.querySelector('#project-panel-close').click(); look(); })""")
        facts["after"] = page.evaluate(PANEL)
        facts["settled_panics"] = _settled_panic(page, press, sent)
    finally:
        record(f"project-exit-reduced-motion-{layout}-{shell_ui['engine']}", facts)
        page.close()
    assert facts["reduced"], ("the case: reduced motion", facts)
    assert facts["exit"]["hidden"], ("the closed panel is hidden", facts)
    if layout == "phone":
        assert facts["exit"]["frames"] <= 4, ("no transition: hidden on the next frames", facts)
    else:
        assert facts["exit"]["ms"] <= facts["fade_ms"] + 600, ("hidden when its short fade has run", facts)
    assert not facts["after"]["mainInert"], ("Main is released with the exit", facts)
    assert facts["settled_panics"] == 1, ("Main's Panic sends once after the exit", facts)


# A file (or a link) released over the desk's scrim: the element reached at a point of Main the scrim covers, whether
# each drag event was cancelled, and what every room staged or armed.
SCRIM_DROP = """(kind) => { const main = document.querySelector('#page-chat').getBoundingClientRect();
    const field = document.querySelector('#chat-input').getBoundingClientRect();
    const rtl = document.documentElement.dir === 'rtl';
    const x = rtl ? main.right - 48 : main.left + 48, y = field.top + field.height / 2;
    const at = document.elementFromPoint(x, y), transfer = new DataTransfer();
    if (kind === 'file') transfer.items.add(new File(['dropped'], 'during-exit.txt', { type: 'text/plain' }));
    else transfer.setData('text/uri-list', 'https://example.com/dropped');
    const fire = (type) => { const event = new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer,
        clientX: x, clientY: y }); at.dispatchEvent(event); return event.defaultPrevented; };
    const cancelled = Object.fromEntries(['dragenter', 'dragover', 'drop'].map((type) => [type, fire(type)]));
    const rooms = [...document.querySelectorAll('#page-chat, .chat-instance-panel')];
    return { reached: at.id || at.className, cancelled, panel: { hidden: document.querySelector('#project-panel').hidden },
        rooms: Object.fromEntries(rooms.map((r) => [r.id, { staged: r.querySelectorAll('.attach-badge').length,
            armed: Boolean(r.querySelector('.drag-active')) }])) }; }"""


@pytest.mark.parametrize("layout,kind", [("desk-window", "file"), ("desk-wide", "file"), ("phone", "file"),
                                         ("desk-window", "link")])
def test_a_file_dropped_while_a_project_leaves_never_reaches_it_or_the_browser(shell_ui, layout, kind):
    """The desk's scrim takes the pointer until the leaving Project is hidden, so a file released over the Main it still
    covers reaches the scrim. The window's file drags have one owner (web/modules/window_file_drop.js): the drop is the
    page's own (the browser never opens the file) and the leaving Project, inert, takes nothing. Over a desk's scrim
    the file is Main's, as over an open Project's (Main beside a docked panel stays live); under a phone's card nobody
    takes it while the covered Main waits for the exit. A link dropped there keeps the browser's own drop."""
    page, _transport, _sent, point, shape = _room(shell_ui, layout)
    facts = {"engine": shell_ui["engine"], "layout": layout, "kind": kind, **shape}
    try:
        page.evaluate(SLOW, EXIT_MS)
        (page.touchscreen.tap if LAYOUTS[layout][2] else page.mouse.click)(*point)
        page.wait_for_timeout(EXIT_MS / 3)
        facts["drop"] = page.evaluate(SCRIM_DROP, kind)
    finally:
        record(f"project-exit-scrim-drop-{layout}-{kind}-{shell_ui['engine']}", facts)
        page.close()
    drop = facts["drop"]
    assert drop["panel"]["hidden"] is False, ("the case: the Project still shows", facts)
    if layout != "phone":  # a phone has no scrim: the card lets the point through to the Main that waits for the exit
        assert drop["reached"] == "project-panel-backdrop", ("the scrim takes the pointer over the Main it covers", facts)
    page_own = kind == "file"
    assert drop["cancelled"]["dragover"] == page_own and drop["cancelled"]["drop"] == page_own, (
        "a file is the page's own drop, never the browser's; a link stays the browser's", facts)
    taker = "page-chat" if page_own and layout != "phone" else None
    assert {room: each["staged"] for room, each in drop["rooms"].items()} == {room: int(room == taker) for room in drop["rooms"]}, (
        "the leaving Project takes nothing: a desk's Main takes the file, a phone's waits for the exit", facts)
    assert not any(each["armed"] for each in drop["rooms"].values()), ("no field stays lit after the drop", facts)


# What the page posted to the Mac window's title bar (tests/test_window_chrome_browser.py PORT).
TITLE_BAR = "() => (window.__shellMessages || []).filter((m) => ['drag', 'double-click'].includes(m.type)).map((m) => m.type)"
# A point of the open Project's bar inside the window's title band that no control holds (the bar's own surface).
BAR_SURFACE = """(band) => { const bar = document.querySelector('#project-panel .project-panel-bar').getBoundingClientRect();
    const controls = 'a[href], button, input, select, textarea, summary, label, [tabindex]:not([tabindex="-1"]), [role]';
    for (let x = bar.left + 4; x < bar.right - 4; x += 4) { const at = document.elementFromPoint(x, band / 2);
        if (at?.closest('#project-panel') && !at.closest(controls) && ['auto', 'default'].includes(getComputedStyle(at).cursor))
            return { x, y: band / 2 }; }
    return null; }"""


@pytest.mark.parametrize("width", [844, 600], ids=["docked", "stack"])
def test_in_the_mac_window_a_double_press_at_a_leaving_projects_close_never_reaches_the_title_bar(shell_ui, width):
    """In the Mac window a room's bar is the window's title bar too: the launcher's script hands the window an unclaimed
    plain press in that band, a second one as the title bar's double-click (zoom or minimize). A double press at a
    Project's × closes it with the first press; the second, and any press while the Project leaves (on its scrim, or
    on the top of ×'s place the card has moved off in a narrow window, as an enlarged interface makes it), is kept by
    the page, so nothing reaches the window. An open Project's bar is still the title bar: a press on its surface drags."""
    page = shell_ui["new_page"](viewport={"width": width, "height": 722}, has_touch=False)
    page.add_init_script(PORT + "\n" + DOCUMENT_SCRIPT)
    Transport(page, projects=[PROJECT, OTHER_PROJECT], history={1: _addressed(1, "Main"), 42: _addressed(42, "Project")})
    facts = {"engine": shell_ui["engine"]}
    try:
        page.goto(shell_ui["url"])
        page.wait_for_selector("#chat-messages .chat-message-reply")
        apply(page, top=52, start=73, mid=26)
        page.evaluate(OPEN_PROJECT, PROJECT)
        page.wait_for_selector("#project-panel.open .chat-message-reply")
        page.wait_for_timeout(600)
        facts["surface"] = page.evaluate(BAR_SURFACE, 52)
        if facts["surface"]:
            page.mouse.click(facts["surface"]["x"], facts["surface"]["y"])
        facts["open"] = page.evaluate(TITLE_BAR)
        page.evaluate(SLOW, EXIT_MS)
        box = page.locator("#project-panel-close").bounding_box()
        page.mouse.dblclick(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, delay=33)
        facts["after"] = page.evaluate(PANEL)
        facts["leaving"] = page.evaluate(TITLE_BAR)[len(facts["open"]):]
        if width >= 720:  # docked: the old ×'s point becomes the scrim's
            point = [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2]
            page.wait_for_function("([x, y]) => document.elementFromPoint(x, y)?.id === 'project-panel-backdrop'",
                                   arg=point, polling="raf", timeout=EXIT_MS)
        else:  # stack: the card moves down, and the top of ×'s place is the page's own background
            point = [box["x"] + box["width"] / 2, box["y"] + 2]
            page.wait_for_function("([x, y]) => !document.elementFromPoint(x, y)?.closest('#project-panel')",
                                   arg=point, polling="raf", timeout=EXIT_MS)
        facts["second_place"] = page.evaluate("([x, y]) => document.elementFromPoint(x, y)?.id || document.elementFromPoint(x, y)?.className",
                                              point)
        page.mouse.click(*point)
        facts["scrim"] = {**page.evaluate(PANEL), "posted": page.evaluate(TITLE_BAR)[len(facts["open"]):]}
    finally:
        record(f"project-exit-mac-title-bar-{width}-{shell_ui['engine']}", facts)
        page.close()
    assert facts["surface"] and facts["open"] == ["drag"], ("an open Project's bar is the window's title bar", facts)
    assert facts["after"]["hidden"] is False and facts["after"]["open"] is False, ("the case: the Project is leaving", facts)
    assert facts["leaving"] == [], ("the second press stays the page's: the window neither zooms nor minimizes", facts)
    assert facts["scrim"]["hidden"] is False, ("the case: a later press inside the exit", facts)
    assert facts["scrim"]["posted"] == [], ("no press while the Project leaves is the title bar's", facts)


def test_a_sync_after_the_fade_has_ended_releases_main_when_the_move_ends(shell_ui):
    """On a phone a closed card fades on --motion-fade and moves on the longer --motion-close. A navigation sync that
    lands after the fade has ended waits for the same exit, not for a new wait on the ended fade (which would run out
    its whole duration again): the panel is hidden and Main released when the move ends, and its Panic sends at once."""
    page, transport, sent, point, shape = _room(shell_ui, "phone")
    close_ms, fade_ms = 6720, 4320
    facts = {"engine": shell_ui["engine"], **shape}
    try:
        page.evaluate("""([close, fade]) => { const root = document.documentElement, panel = document.querySelector('#project-panel');
            root.style.setProperty('--motion-close', close + 'ms'); root.style.setProperty('--motion-fade', fade + 'ms');
            const t = window.__times = { closed: null, faded: null, synced: null, hidden: null };
            new MutationObserver(() => { if (!panel.classList.contains('open') && t.closed === null) t.closed = performance.now();
                if (panel.hidden && t.hidden === null) t.hidden = performance.now(); }).observe(panel, { attributes: true });
            panel.addEventListener('transitionend', (e) => { if (e.target === panel && e.propertyName === 'opacity') t.faded = performance.now(); });
            window.__ouroLayers.onChange(() => { if (t.faded !== null && t.synced === null) { t.synced = performance.now();
                t.syncedHidden = panel.hidden; } }); }""",
                      [close_ms, fade_ms])
        page.touchscreen.tap(*point)
        page.wait_for_function("() => window.__times.faded !== null", timeout=20000)
        transport.projects = [PROJECT, {**OTHER_PROJECT, "name": "Renamed after the fade ended"}]
        transport.send({"type": "projects_changed"})
        page.wait_for_function("() => window.__times.synced !== null", timeout=20000)
        page.wait_for_function("() => window.__times.hidden !== null", timeout=20000)
        page.wait_for_timeout(150)
        facts["times"] = page.evaluate("window.__times")
        facts["moved"] = page.evaluate(PANEL)
        before = len(_panics(sent))
        panic = page.locator('#page-chat [data-chat-command="panic"]:visible').first.bounding_box()
        page.touchscreen.tap(panic["x"] + panic["width"] / 2, panic["y"] + panic["height"] / 2)
        page.wait_for_timeout(400)
        facts["panics"] = len(_panics(sent)) - before
    finally:
        record(f"project-exit-late-sync-{shell_ui['engine']}", facts)
        page.close()
    t = facts["times"]
    assert t["syncedHidden"] is False and t["closed"] < t["faded"] < t["synced"] < t["hidden"], (
        "the case: a sync after the fade has ended, while the card still moves", facts)
    # The move's own end hides it (its transitionend, or the same motion's bound a frame later); a fresh wait on the
    # ended fade would have held it until a whole fade after the sync.
    assert t["closed"] + close_ms - 100 <= t["hidden"] <= t["closed"] + close_ms + 800, ("hidden when the move ends", facts)
    assert not facts["moved"]["mainInert"], ("Main is released with the exit", facts)
    assert facts["panics"] == 1, ("Main's Panic sends once the exit has ended", facts)


def test_a_close_in_the_frame_after_a_sync_keeps_a_fingers_scrim_clear(shell_ui):
    """A navigation sync while a Project is open shows its scrim a frame later. Closed before that frame (here in the
    microtask after the sync's commit), the Project's scrim stays clear: in a finger's column it stands transparent over
    the column while the panel leaves, never dimmed."""
    page, transport, _sent, _point, shape = _room(shell_ui, "finger-side")
    facts = {"engine": shell_ui["engine"], **shape}
    try:
        page.evaluate(SLOW, EXIT_MS)
        page.evaluate("""() => { const off = window.__ouroLayers.onChange(() => { off();
            queueMicrotask(() => document.querySelector('#project-panel-close').click()); }); }""")
        transport.projects = [PROJECT, {**OTHER_PROJECT, "name": "A revised row"}]
        transport.send({"type": "projects_changed"})
        page.wait_for_function(LEAVING, polling="raf")
        page.wait_for_timeout(300)
        facts["scrim"] = page.evaluate("""() => { const s = document.querySelector('#project-panel-backdrop'), c = getComputedStyle(s);
            return { open: s.classList.contains('open'), display: c.display, opacity: Number(c.opacity), hidden: s.hidden,
                leaving: !document.querySelector('#project-panel').hidden }; }""")
    finally:
        record(f"project-exit-finger-scrim-{shell_ui['engine']}", facts)
        page.close()
    scrim = facts["scrim"]
    assert scrim["leaving"] and not scrim["hidden"] and scrim["display"] != "none", (
        "the case: the closed Project leaves and its scrim holds the column", facts)
    assert not scrim["open"] and scrim["opacity"] == 0, ("the closed Project's scrim stays clear", facts)


def test_a_press_on_a_leaving_projects_scrim_leaves_the_other_layers_alone(shell_ui):
    """A Project opened from a reference keeps the page's return layer under it; removed in another window, the Project
    leaves and that layer stays. A press where its × stood lands on the scrim during the exit and dismisses only the
    Project's own layer, already gone: the return layer stays and nothing is sent."""
    page, transport, sent, point, shape = _room(shell_ui, "desk-window")
    facts = {"engine": shell_ui["engine"], **shape}
    try:
        page.evaluate(SLOW, EXIT_MS)
        facts["open"] = page.evaluate("window.__ouroLayers.ids()")
        transport.projects = [{**PROJECT, "lifecycle": "deleting"}, OTHER_PROJECT]
        transport.send({"type": "projects_changed"})
        page.wait_for_function("""([x, y]) => !document.querySelector('#project-panel').hidden
            && document.elementFromPoint(x, y)?.id === 'project-panel-backdrop'""", arg=list(point), polling="raf")
        facts["leaving"] = page.evaluate("window.__ouroLayers.ids()")
        page.mouse.click(*point)
        page.wait_for_timeout(150)
        facts["pressed"] = {**page.evaluate(PANEL), "layers": page.evaluate("window.__ouroLayers.ids()"),
                            "panic": _panics(sent)}
    finally:
        record(f"project-exit-scrim-layers-{shell_ui['engine']}", facts)
        page.close()
    returns = [layer for layer in facts["leaving"] if layer.startswith("page-return")]
    assert "project" in facts["open"] and returns and "project" not in facts["leaving"], (
        "the case: a return layer under a Project that is leaving", facts)
    assert facts["pressed"]["hidden"] is False, ("the case: the press lands inside the exit", facts)
    assert facts["pressed"]["layers"] == facts["leaving"], ("the press dismisses no other layer", facts)
    assert facts["pressed"]["panic"] == [], ("nothing is sent", facts)


def test_a_project_opened_again_while_it_leaves_and_closed_again_runs_its_own_exit(shell_ui):
    """Opened again while its panel leaves, the Project voids that exit; closed again, it runs an exit of its own: the
    panel is hidden when that one ends, Main is released and its Panic sends once."""
    page, transport, sent, point, shape = _room(shell_ui, "phone")
    facts = {"engine": shell_ui["engine"], **shape}
    try:
        page.evaluate(SLOW, EXIT_MS)
        page.touchscreen.tap(*point)
        page.wait_for_timeout(EXIT_MS / 4)
        facts["first"] = page.evaluate(PANEL)
        page.evaluate(OPEN_PROJECT, PROJECT)
        page.wait_for_function("() => document.querySelector('#project-panel').classList.contains('open')", polling="raf")
        page.wait_for_timeout(EXIT_MS)
        facts["again"] = page.evaluate(PANEL)
        closed = time.monotonic()
        page.touchscreen.tap(*point)
        page.wait_for_function("() => document.querySelector('#project-panel').hidden", timeout=EXIT_MS * 3)
        facts["exit_s"] = time.monotonic() - closed
        facts["settled_panics"] = _settled_panic(page, page.touchscreen.tap, sent)
        facts["after"] = page.evaluate(PANEL)
    finally:
        record(f"project-exit-reopen-{shell_ui['engine']}", facts)
        page.close()
    assert facts["first"]["hidden"] is False and facts["first"]["open"] is False, ("the case: a first exit runs", facts)
    assert facts["again"]["open"] and not facts["again"]["hidden"], ("the case: opened again during it", facts)
    assert facts["exit_s"] < EXIT_MS * 2 / 1000, ("the second close is hidden by its own exit", facts)
    assert not facts["after"]["mainInert"] and facts["settled_panics"] == 1, ("Main is released; its Panic sends", facts)


def test_a_new_layout_during_the_exit_puts_the_panel_away_after_its_own_motion(shell_ui):
    """A window narrowed across the docked width while a closed Project leaves: the panel now runs the stack layout's
    motion, and the exit waits for that one, not for the bound of the motion it replaced."""
    page, transport, sent, point, shape = _room(shell_ui, "desk-window")
    facts = {"engine": shell_ui["engine"], **shape}
    try:
        page.evaluate(SLOW, EXIT_MS)
        page.evaluate("""() => { const panel = document.querySelector('#project-panel'); const t = window.__times = { hidden: null };
            new MutationObserver(() => { if (panel.hidden && t.hidden === null) t.hidden = performance.now(); })
                .observe(panel, { attributes: true, attributeFilter: ['hidden'] }); }""")
        page.mouse.click(*point)
        page.wait_for_timeout(EXIT_MS / 2)
        page.set_viewport_size({"width": 600, "height": 722})
        page.wait_for_function("() => document.documentElement.dataset.layout === 'stack'", polling="raf")
        facts["switched"] = {**page.evaluate(PANEL), "at": page.evaluate("performance.now()")}
        page.wait_for_function("() => window.__times.hidden !== null", timeout=EXIT_MS * 3)
        facts["hidden_at"] = page.evaluate("window.__times.hidden")
    finally:
        record(f"project-exit-new-layout-{shell_ui['engine']}", facts)
        page.close()
    assert facts["switched"]["hidden"] is False and facts["switched"]["open"] is False, (
        "the case: the layout changes while the Project leaves", facts)
    # The replaced motion's bound would have hidden it about half an exit after the switch.
    assert facts["hidden_at"] - facts["switched"]["at"] >= EXIT_MS * 0.8, ("put away after the new motion", facts)
