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
    page.evaluate("d => { document.documentElement.dir = d; }", direction)
    page.evaluate(OPEN_PROJECT, PROJECT)
    page.wait_for_selector("#project-panel.open .chat-message-reply")
    page.wait_for_timeout(600)
    page.evaluate(PROBE)
    transport.sockets[-1].on_message(lambda raw: sent.append(json.loads(raw)))
    box = page.locator("#project-panel-close").bounding_box()
    point = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    shape = page.evaluate("() => ({ shell: document.documentElement.dataset.layout, pointer: document.documentElement.dataset.pointer || '' })")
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
            page.wait_for_function("n => window.__commits > n", arg=commits, timeout=span / 5)
            facts["synced"] = page.evaluate(PANEL)
        facts["after_press"] = _press_through(page, press, point, since, span)
        page.wait_for_timeout(300)
        facts["leaving"] = {"clicks": page.evaluate("window.__presses.splice(0)"), "panic": _panics(sent)}
        facts["settled_panics"] = _settled_panic(page, press, sent)
    finally:
        record(f"project-exit-press-{how}-{layout}-{direction}-{shell_ui['engine']}", facts)
        page.close()
    assert facts["shell"] == ("stack" if layout == "phone" else "docked"), ("the case: the layout", facts)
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


# A file released over the desk's scrim while the Project leaves: the element reached at a point of Main the scrim
# covers, whether each drag event was cancelled, and what every room staged or armed.
SCRIM_DROP = """() => { const main = document.querySelector('#page-chat').getBoundingClientRect();
    const field = document.querySelector('#chat-input').getBoundingClientRect();
    const rtl = document.documentElement.dir === 'rtl';
    const x = rtl ? main.right - 48 : main.left + 48, y = field.top + field.height / 2;
    const at = document.elementFromPoint(x, y), transfer = new DataTransfer();
    transfer.items.add(new File(['dropped'], 'during-exit.txt', { type: 'text/plain' }));
    const fire = (type) => { const event = new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: transfer,
        clientX: x, clientY: y }); at.dispatchEvent(event); return event.defaultPrevented; };
    const cancelled = Object.fromEntries(['dragenter', 'dragover', 'drop'].map((type) => [type, fire(type)]));
    const rooms = [...document.querySelectorAll('#page-chat, .chat-instance-panel')];
    return { reached: at.id || at.className, cancelled, panel: { hidden: document.querySelector('#project-panel').hidden },
        rooms: Object.fromEntries(rooms.map((r) => [r.id, { staged: r.querySelectorAll('.attach-badge').length,
            armed: Boolean(r.querySelector('.drag-active')) }])) }; }"""


@pytest.mark.parametrize("layout", ["desk-window", "desk-wide"])
def test_a_file_dropped_on_the_scrim_while_a_project_leaves_is_refused(shell_ui, layout):
    """The desk's scrim takes the pointer until the leaving Project is hidden, so a file released over the Main it still
    covers reaches the scrim: the drop is cancelled (the browser never opens the file) and no room stages it or shows a
    drop state."""
    page, _transport, _sent, point, shape = _room(shell_ui, layout)
    facts = {"engine": shell_ui["engine"], "layout": layout, **shape}
    try:
        page.evaluate(SLOW, EXIT_MS)
        page.mouse.click(*point)
        page.wait_for_timeout(EXIT_MS / 3)
        facts["drop"] = page.evaluate(SCRIM_DROP)
    finally:
        record(f"project-exit-scrim-drop-{layout}-{shell_ui['engine']}", facts)
        page.close()
    drop = facts["drop"]
    assert not drop["panel"]["hidden"], ("the case: a drop while the Project leaves", facts)
    assert drop["reached"] == "project-panel-backdrop", ("the scrim takes the pointer over the Main it covers", facts)
    assert drop["cancelled"]["dragover"] and drop["cancelled"]["drop"], ("the drop is the page's own, never the browser's", facts)
    assert not any(each["staged"] or each["armed"] for each in drop["rooms"].values()), ("nobody stages it", facts)
