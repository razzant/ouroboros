"""Focused shell integration against real documents/modules and synthetic API data.

These tests cover geometry and interactions, not native host bridges or backend work.
The existing subscription fixture owns the static server, browser and cleanup.
"""
from __future__ import annotations

from io import BytesIO
import json
from urllib.parse import urlparse

import pytest
from PIL import Image

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import open_settings
from tests._shared import answer_projects

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]


def open_app(ui, path="/"):
    page = ui["page"]
    origin = urlparse(ui["url"]).netloc
    page.route("**/*", lambda route: route.fallback()
               if urlparse(route.request.url).netloc == origin else route.abort())
    page.goto(ui["url"] + path)
    page.wait_for_selector("#chat-input", state="attached")
    return page


def hit_box(locator):
    return locator.evaluate("""el => {
        const r = el.getBoundingClientRect();
        const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        return {x:r.x,y:r.y,width:r.width,height:r.height,right:r.right,bottom:r.bottom,
            reachable: !!hit && (hit === el || el.contains(hit)), hit:hit?.id || hit?.className};
    }""")


def history_page(messages):
    """A complete recent history page with nothing older (web/modules/chat_history.js `land`)."""
    end = len(messages)
    return {
        "profile_scope": setup_browser.PREVIEW_SCOPE,
        "messages": messages,
        "progress": [],
        "has_more": False,
        "next_cursor": None,
        "page_cursor": "recent",
        "window": {"complete": True, "truncated_by": []},
        "coverage": {"v": 1, "view": "recent", "upper": {"chat": end, "progress": 0},
                     "spans": {"chat": {"from": 0, "to": end, "chain": "recent", "gaps": []}, "progress": None}},
    }


@pytest.mark.parametrize("width", [390, 1440])
def test_chat_header_decoration_does_not_clip_its_shade_and_system_actions_keep_gap(subscription_ui, width):
    ui = subscription_ui
    page = ui["page"]
    page.set_viewport_size({"width": width, "height": 600})
    page.add_init_script("Date.now = () => Date.parse('2026-10-25T12:00:00Z')")
    # Consciousness sleeps until its next wake: the bar's chip says it and opens its Shade.
    page.route("**/api/state", lambda route: route.fulfill(json={
        "supervisor_ready": True, "active_chat_activities": [], "projects": [], "bg_consciousness_enabled": True,
        "bg_consciousness_state": {"status": "sleeping", "detail": "Sleeping until 14:20.", "next_wake_at": "2026-10-25T14:20:00+00:00",
                                   "spent_24h_usd": 1.5, "daily_usd": 20}}))
    page.route("**/api/consciousness", lambda route: route.fulfill(json={"enabled": True, "recent_wakes": []}))
    rows = [{"role": "system", "text": text, "markdown": markdown,
             "system_type": "project_completion_summary", "project_id": "fixture-project",
             "project_name": "Fixture project", "ts": f"2026-09-09T00:00:0{i}Z"}
            for i, (text, markdown) in enumerate([
                ("Plain completion text\nSecond line.", False),
                ("**Markdown completion**\n\nA second paragraph.", True)])]
    rows.extend({"role": "assistant", "text": f"Reading line {i}. " + "Useful content continues below the header. " * 6,
                 "ts": f"2026-09-09T00:01:{i:02}Z"} for i in range(12))
    page.route("**/api/chat/history*", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps(history_page(rows))))
    open_app(ui)
    page.wait_for_selector(".system-message-actions")
    actions = page.locator("#chat-messages .system-message-actions")
    assert actions.count() == 2
    for action in actions.all():
        # The actions follow the prose: a completion row's one time line is its own time below them (owner 17.10, Q7 A).
        metrics = action.evaluate("""el => {
            const prose = el.previousElementSibling, time = el.parentElement.querySelector(':scope > .msg-time');
            return {prose:prose.classList.contains('message'), nested:!!el.closest('.message'),
                time:!!time && Boolean(el.compareDocumentPosition(time) & Node.DOCUMENT_POSITION_FOLLOWING),
                gap:el.querySelector('button').getBoundingClientRect().top - prose.getBoundingClientRect().bottom,
                below:el.getBoundingClientRect().bottom - el.querySelector('button').getBoundingClientRect().bottom};
        }""")
        assert metrics["prose"] and not metrics["nested"] and metrics["time"], metrics
        assert metrics["gap"] == pytest.approx(12, abs=0.5), metrics
        assert metrics["below"] == pytest.approx(12, abs=0.5), metrics
    header = page.locator(".chat-page-header")
    # A room's edge (style.css "A room's edges", DESIGN "One edge"): three nodes in the bar and in the composer's area,
    # the soft and the deep blur step and the tint over them, each masked on the shared edge curve.
    edge = """el => { const s = getComputedStyle(el), a = getComputedStyle(el, '::after');
        const pieces = Object.fromEntries([...el.querySelectorAll(':scope > .room-edge')].map(n => { const c = getComputedStyle(n);
            return [n.dataset.edge, {blur: c.backdropFilter || c.webkitBackdropFilter || 'none', mask: c.maskImage || c.webkitMaskImage,
                tint: c.backgroundColor, height: n.getBoundingClientRect().height, events: c.pointerEvents, shown: c.display !== 'none'}]; }));
        return {mask: s.maskImage, overflow: s.overflow, background: s.backgroundColor, bar: el.getBoundingClientRect().height,
            own: getComputedStyle(el, '::before').content, pieces, strip: a.pointerEvents, stripHeight: parseFloat(a.height),
            dark: document.documentElement.dataset.theme !== 'light'}; }"""
    paint = header.evaluate(edge)
    assert paint["mask"] == "none" and paint["overflow"] == "visible", paint
    # Mask the decorative layers, never the bar or its menu. These reads check CSS, not rendered pixels.
    assert paint["background"] == "rgba(0, 0, 0, 0)" and paint["own"] == "none", paint

    def two_steps_under_a_tint(found):
        pieces = found["pieces"]
        assert list(pieces) == ["soft", "deep", "tint"], found
        assert pieces["soft"]["blur"] == "blur(4px)" and pieces["deep"]["blur"] == "blur(11.3px)", found
        assert pieces["tint"]["blur"] == "none" and "0.72" in pieces["tint"]["tint"], found
        for piece in pieces.values():
            assert piece["events"] == "none" and piece["mask"].count("linear-gradient") == 2, found
            assert "rgba(0, 0, 0, 0.5) 50%" in piece["mask"], found  # the curve's middle: the shared --edge-curve
        return pieces

    pieces = two_steps_under_a_tint(paint)
    # The edge ends at the capsules' lower side, inside the bar, on every layout, the desk included; it is full above
    # them and clears through their band, the deep step over its upper half. Nothing hangs under the bar.
    top, capsules = header.evaluate("""el => { const b = [...el.querySelectorAll('.app-page-actions button')]
        .filter(n => n.getClientRects().length).map(n => n.getBoundingClientRect());
        return [Math.min(...b.map(r => r.top)), Math.max(...b.map(r => r.bottom))]; }""")
    assert pieces["tint"]["height"] == pytest.approx(capsules, abs=1) and pieces["tint"]["height"] <= paint["bar"], (capsules, paint)
    assert pieces["soft"]["height"] == pytest.approx(capsules, abs=1), paint
    assert pieces["deep"]["height"] == pytest.approx(capsules - (capsules - top) / 2, abs=1), (top, capsules, paint)
    # The transcript's first row clears the bar (style.css --chat-top-reserve), the edge taking no more of it.
    feed_top = page.locator("#chat-messages").evaluate("el => parseFloat(getComputedStyle(el).paddingTop)")
    assert feed_top >= paint["bar"] - 1, (feed_top, paint)
    assert page.locator("#page-chat > .chat-page-note").count() == 0
    # The desktop window's title-band strip keeps the bar's ::after (style.css :root[data-window-chrome]): the edge
    # never takes its box, and the strip still takes presses for the title bar.
    page.evaluate("document.documentElement.dataset.windowChrome = 'integrated'")
    # The room re-measures where its capsules stand once the bar is laid out again (chat.js, a frame later).
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 50))))")
    chrome = header.evaluate(edge)
    chrome_capsules = header.evaluate("el => Math.max(...[...el.querySelectorAll('.app-page-actions button')].filter(n => n.getClientRects().length).map(n => n.getBoundingClientRect().bottom))")
    page.evaluate("delete document.documentElement.dataset.windowChrome")
    assert two_steps_under_a_tint(chrome)["tint"]["height"] == pytest.approx(chrome_capsules, abs=1), (chrome_capsules, chrome)
    assert chrome["strip"] == "auto", chrome
    # The composer's edge mirrors the bar's inside its area: the same nodes, the same steps, no press taken.
    area = page.locator("#chat-input-area")
    composer = area.evaluate(edge)
    assert composer["own"] == "none" and composer["background"] == "rgba(0, 0, 0, 0)", composer
    assert all(piece["shown"] for piece in two_steps_under_a_tint(composer).values()), composer
    assert composer["pieces"]["tint"]["height"] == pytest.approx(composer["bar"] - 24, abs=1), ('from the capsule row down', composer)
    # With the keyboard up the room keeps both edges (owner 27.11, the keyboard's variant A): the top one still ends with
    # the bar, and the composer's stays drawn over the feed that passes under it. Only a phone has a keyboard room (a desk
    # window never takes one, keyboard_viewport.js), so the desk keeps its resting edges alone.
    if width == 390:
        page.evaluate("document.body.classList.add('keyboard-open')")
        keyboard = header.evaluate(edge)
        composer_typing = area.evaluate(edge)
        page.evaluate("document.body.classList.remove('keyboard-open')")
        assert keyboard["pieces"]["tint"]["height"] <= keyboard["bar"], keyboard
        assert all(piece["shown"] for piece in two_steps_under_a_tint(composer_typing).values()), composer_typing
    backing = header.locator('.app-page-title-row').evaluate("""el => {
        const s = getComputedStyle(el), channels = s.backgroundColor.match(/[0-9.]+/g).map(Number);
        return {alpha: channels[3] ?? 1, blur: s.backdropFilter, shadow: s.boxShadow};
    }""")
    # On a dark room the capsules are the composer chips' glass, a light veil over a blur (owner 15.11, 17.11 3A);
    # light keeps them white as the composer's.
    assert "blur" in backing["blur"] and backing["shadow"] != "none", backing
    assert (backing["alpha"] < 0.2) if paint["dark"] else (backing["alpha"] >= 0.98), backing
    page.locator("#chat-messages").evaluate("el=>el.scrollTop=0")
    setup_browser.capture(page, f"shell-chat-actions-{width}")
    page.locator("#chat-messages").evaluate("el=>el.scrollTop=160")
    page.locator("#page-chat .cx-chip:not([hidden])").click()
    controls = page.locator("#page-chat .cx-shade button:visible").all()
    assert len(controls) >= 2, "Start or Stop, and Dashboard ›"
    for item in controls:
        box = hit_box(item)
        assert box["reachable"] and box["bottom"] <= 600 and box["right"] <= width, box
    setup_browser.capture(page, f"shell-chat-shade-{width}")
    page.locator("#page-chat .cx-chip").click()


# DESIGN "A wide room reads in one column": the rows and composer share the column's edges;
# the bar's first capsule and last control keep the room's ordinary inset.
COLUMN_ROWS = [row for i in range(8) for row in (
    {"role": "user", "text": f"Question {i}: " + "an owner's line long enough to fill its bubble to the cap " * 4,
     "ts": f"2026-11-29T10:{i:02}:00Z"},
    {"role": "assistant", "text": f"Answer {i}. " + "A passage of reading that runs on past a single line. " * 9,
     "ts": f"2026-11-29T10:{i:02}:30Z"})]
ROOM_COLUMN = """(project) => {
    const box = (n) => n.getBoundingClientRect(), shown = (n) => n.getClientRects().length > 0;
    const owner = project ? document.querySelector('#project-panel .chat-instance-panel:not([hidden])')
        : document.getElementById('page-chat');
    const bar = project ? document.querySelector('#project-panel .project-panel-bar') : owner.querySelector('.chat-page-header');
    const feed = owner.querySelector('#chat-messages, .chat-messages'), area = owner.querySelector('#chat-input-area, .chat-input-area');
    const title = bar.querySelector('.app-page-title-row'), room = box(owner), view = box(feed);
    // The bar's capsules: its title and its controls (a Project reached by a jump leads with its named return).
    const controls = [...bar.querySelectorAll('button, summary')].filter((n) => shown(n) && !n.closest('.rw-shade-anchor'));
    const ends = controls.filter((n) => !title.contains(n)).map((n) => box(n).right);
    // Every row of a voice the feed shows, each read on its own: one aligned row must not hide the others.
    const rows = (voice) => [...feed.querySelectorAll(`:scope > .chat-bubble.${voice}`)].filter(shown).map(box)
        .filter((b) => b.bottom > view.top && b.top < view.bottom);
    const edges = (node) => [...node.querySelectorAll(':scope > .room-edge')].filter(shown).map((n) => [box(n).left, box(n).right]);
    const field = box(area.querySelector('.chat-field')), sheet = owner.querySelector('.chat-find:not([hidden])');
    const s = getComputedStyle(bar);
    return {left: room.left, right: room.right, feed: [view.left, view.right],
        start: Math.min(box(title).left, ...controls.map((n) => box(n).left)), end: Math.max(...ends),
        ouroboros: rows('assistant').map((b) => b.left), owner: rows('user').map((b) => b.right),
        field: [field.left, field.right], lane: feed.offsetWidth - feed.clientWidth, pad: [s.paddingLeft, s.paddingRight],
        air: parseFloat(getComputedStyle(feed).paddingInlineEnd), sheet: sheet && [box(sheet).left, box(sheet).right],
        edges: {bar: edges(bar), composer: edges(area)}};
}"""


def settle_room(page, project=False):
    """The room's geometry pass (chat.js) runs a frame after a resize; its scrollbar lane is then on the room."""
    page.wait_for_timeout(250)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 50))))")
    return page.evaluate(ROOM_COLUMN, project)


def assert_one_column(m, inset, side=None):
    """The column's edges are the field's; every row in view keeps to them, the bar's ends to the room's ordinary inset
    (``side``; the column's ``inset`` where the room is not wider), the feed and both of the room's edges (the bar's and
    the composer's) to the room. ``inset`` None: wide, both voices in view."""
    start, end = m["field"]
    assert m["ouroboros"] or m["owner"], ("rows in view", m)
    assert inset is not None or (m["ouroboros"] and m["owner"]), ("both voices in view", m)
    for x in m["ouroboros"]:
        assert abs(x - start) <= 1, ("an Ouroboros row starts at the column's start", m)
    for x in m["owner"]:
        assert abs(x - end) <= 1, ("an owner's row ends at the column's end", m)
    if inset is None:  # wide: one column of --room-reading-width, centred in the room
        assert abs(end - start - 960) <= 1 and abs((start - m["left"]) - (m["right"] - end)) <= 1, ("centred", m)
    else:  # not wider than the column: the ordinary inset, the scrollbar inside it
        assert abs(start - m["left"] - inset) <= 1 and abs(m["right"] - end - inset) <= 1, ("the ordinary inset", m)
    side = inset if side is None else side
    assert abs(m["start"] - m["left"] - side) <= 1 and abs(m["right"] - m["end"] - side) <= 1, ("the bar's ends", m)
    assert abs(m["feed"][0] - m["left"]) <= 1 and abs(m["feed"][1] - m["right"]) <= 1, ("the feed spans the room", m)
    assert m["edges"]["bar"] and m["edges"]["composer"], ("both of the room's edges are drawn", m)
    assert all(abs(a - m["left"]) <= 1 and abs(b - m["right"]) <= 1 for a, b in m["edges"]["bar"] + m["edges"]["composer"]), m


@pytest.mark.parametrize("engine", ["chromium", "webkit"])  # headless Chromium hides scrollbars; WebKit draws 6px
def test_a_wide_room_reads_in_one_column_and_a_narrow_one_keeps_its_inset(request, monkeypatch, engine):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    page = ui["page"]
    page.set_viewport_size({"width": 1800, "height": 900})
    page.route("**/api/chat/history*", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        history_page(COLUMN_ROWS))))
    # A host still starting: the room's status capsule opens its list (the sentence of what runs) on a wide bar too.
    page.route("**/api/state", lambda route: route.fulfill(json={
        "supervisor_ready": False, "active_chat_activities": [], "projects": []}))
    open_app(ui)
    page.wait_for_selector("#chat-messages .chat-bubble.assistant")
    wide = settle_room(page)
    assert_one_column(wide, None, max(16, 4 + wide["lane"]))
    assert wide["field"][0] - wide["left"] > 200, ("the margins are the room's, not a narrow inset", wide)
    # The margins are the feed's: a wheel over one scrolls the conversation.
    feed = page.locator("#chat-messages")
    top = feed.evaluate("el => { el.scrollTop = el.scrollHeight; return el.scrollTop; }")
    page.mouse.move((wide["left"] + wide["field"][0]) / 2, 450)
    page.mouse.wheel(0, -400)
    page.wait_for_function("(top) => document.getElementById('chat-messages').scrollTop < top", arg=top)
    # Under the bar the search sheet ends at the column's end; the work list hangs from the status capsule, at most a
    # reading column wide (room_work.css).
    page.keyboard.press("ControlOrMeta+f")
    page.wait_for_selector("#page-chat .chat-find:not([hidden])")
    sheet = page.locator("#page-chat .chat-find").bounding_box()
    column_start, column_end = wide["field"]
    assert abs(sheet["x"] + sheet["width"] - column_end) <= 1 and sheet["x"] >= column_start - 1, (sheet, wide)
    page.keyboard.press("Escape")
    page.locator("#page-chat .rw-trigger").click()
    page.wait_for_function("""() => { const s = document.querySelector('#page-chat .rw-shade:not(.cx-shade)');
        return Boolean(s) && !s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""")
    shade = page.locator("#page-chat .rw-shade:not(.cx-shade)").bounding_box()
    assert abs(shade["x"] - wide["start"]) <= 1.5 and abs(shade["width"] - 960) <= 1.5, (shade, wide)
    setup_browser.capture(page, f"room-column-wide-{engine}")
    page.keyboard.press("Escape")
    # Back at the latest row, so a phone's composer is at rest: reading back folds its row and moves its field aside
    # (composer_fold.js), which hosted Linux WebKit did after the resizes below.
    page.locator("#page-chat .chat-scroll-bottom-btn").click()
    page.wait_for_function("() => !document.querySelector('#page-chat .chat-scroll-bottom-btn').classList.contains('visible')")
    # Not wider than the column: the shared ordinary inset, 16px on a desk with the scrollbar inside it, 12px on a phone.
    page.set_viewport_size({"width": 900, "height": 700})
    assert_one_column(settle_room(page), 16)
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_function("document.documentElement.dataset.layout === 'stack'")
    narrow = settle_room(page)
    assert not page.locator("#page-chat .chat-input-wrap[data-folded]").count(), ("the composer at rest", narrow)
    assert_one_column(narrow, 12)
    # Telegram's shared row keeps its reserves for Telegram's own controls.
    page.evaluate("document.documentElement.dataset.telegramFullscreen = 'active'")
    assert settle_room(page)["pad"] == ["104px", "102px"]
    page.evaluate("delete document.documentElement.dataset.telegramFullscreen")
    # A classic scrollbar wider than that inset (Firefox, a system bar shown always): the inset makes room for it with
    # some air beside it, and the rows still end at the field's edge; a wide room's bar keeps that inset beside it.
    # WebKit draws the widened lane; headless Chromium hides scrollbars, so its lane stays none.
    page.add_style_tag(content="::-webkit-scrollbar { width: 17px !important; }")
    sizes = ((390, 844, "stack", 12), (900, 700, "docked", 16), (1800, 900, "docked", None))
    for width, height, layout, inset in sizes:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function("(layout) => document.documentElement.dataset.layout === layout", arg=layout)
        classic = settle_room(page)
        assert classic["lane"] == (17 if engine == "webkit" else 0), classic
        side = max(inset or 16, 4 + classic["lane"])  # the ordinary inset; a wide room centres its column past it
        assert_one_column(classic, side if inset else None, side)
        assert classic["air"] >= 3.5, ("the rows keep air beside the scrollbar", classic)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_project_room_reads_in_its_own_column_and_its_search_keeps_to_it(request, monkeypatch, engine):
    """A Project dragged wider than the column gathers its rows, composer and search into its own column, its bar's
    capsules at its edges and its work list a reading column wide; on a phone its search spans its bar at a Project's
    phone inset, which keeps every bar control at the touch minimum."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    page = ui["page"]
    page.set_viewport_size({"width": 1800, "height": 900})
    page.route("**/api/chat/history*", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        history_page(COLUMN_ROWS))))
    page.route("**/api/projects?id=*", lambda route: answer_projects(
        route, [{"id": "column", "name": "A project", "chat_id": 101, "lifecycle": "active"}]))
    open_app(ui)
    page.evaluate("document.documentElement.style.setProperty('--project-panel-width', '1100px')")
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: {id: 'column', name: 'A project'}}}))")
    page.wait_for_function("""() => { const p = document.getElementById('project-panel'), t = getComputedStyle(p).transform;
        return p.classList.contains('open') && !p.hidden && (t === 'none' || t === 'matrix(1, 0, 0, 1, 0, 0)'); }""")
    page.wait_for_selector("#project-panel .chat-messages .chat-bubble.assistant")
    wide = settle_room(page, True)
    assert wide["right"] - wide["left"] > 960 + 2 * (16 + wide["lane"]), ("a Project wider than its column", wide)
    assert_one_column(wide, None, 16 + wide["lane"])
    page.keyboard.press("ControlOrMeta+f")
    page.wait_for_selector("#project-panel .chat-find:not([hidden])")
    sheet = settle_room(page, True)["sheet"]
    assert abs(sheet[1] - wide["field"][1]) <= 1 and sheet[0] >= wide["field"][0] - 1, ("the sheet ends at the column", sheet, wide)
    page.keyboard.press("Escape")
    page.locator("#project-panel .rw-trigger").click()
    page.wait_for_function("""() => { const s = document.querySelector('#project-panel .rw-shade:not(.cx-shade)');
        return Boolean(s) && !s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""")
    shade = page.locator("#project-panel .rw-shade:not(.cx-shade)").bounding_box()
    # A jump's Back leads the bar (wide["start"]); the list hangs from the status capsule itself (room_work.js).
    status = page.locator("#project-panel .project-panel-bar .app-page-title-row").first.bounding_box()
    assert abs(shade["x"] - status["x"]) <= 1.5 and abs(shade["width"] - 960) <= 1.5, ("the work list", shade, status)
    page.keyboard.press("Escape")
    # On a phone the Project covers Main at its phone inset (14px: its focus corners keep 3px from the screen's edge; or the
    # scrollbar its feed draws plus 4px where that is wider), so its bar keeps every control at the touch minimum at 320px;
    # its search spans its bar.
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_function("document.documentElement.dataset.layout === 'stack'")
    phone = settle_room(page, True)
    assert_one_column(phone, max(14, 4 + phone["lane"]))
    page.keyboard.press("ControlOrMeta+f")
    page.wait_for_selector("#project-panel .chat-find:not([hidden])")
    sheet = settle_room(page, True)["sheet"]
    assert abs(sheet[0] - phone["field"][0]) <= 1 and abs(sheet[1] - phone["field"][1]) <= 1, ("the bar's width", sheet, phone)
    page.keyboard.press("Escape")
    # Under 360px the touch minimum wins over the corners' clearance: the Project takes Main's 12px (owner, 30.11).
    page.set_viewport_size({"width": 320, "height": 700})
    small = settle_room(page, True)
    assert_one_column(small, max(12, 4 + small["lane"]))


def test_scroll_fade_tracks_edges_late_content_and_stops_after_disposal(subscription_ui):
    page = open_app(subscription_ui)
    # A flat, high-contrast strip makes the mask's painted alpha measurable. This uses the shipped CSS and binder,
    # not CSS.supports or computed values alone: some WebKit compositing errors parse but hide the whole box.
    page.evaluate("""async () => {
        const {bindScrollFade} = await import('/static/modules/scroll_fade.js');
        const host = document.createElement('div'), el = document.createElement('div');
        host.id='shell-fade-probe'; host.style.cssText='position:fixed;z-index:100;left:20px;top:160px;width:100px;height:72px;background:white';
        el.className='scroll-fade-y scroll-fade-x';
        el.style.cssText='width:100%;height:100%;overflow:auto;scrollbar-width:none';
        const child=document.createElement('div'); child.style.background='black';
        el.append(child); host.append(el); document.body.append(host);
        window.shellFade={host,el,child,dispose:bindScrollFade(el, {axis:'both',region:'Scroll proof'})};
    }""")
    box = page.locator('#shell-fade-probe')
    edges = """() => ['above', 'below', 'start', 'end'].map(key => shellFade.el.hasAttribute('data-scroll-' + key))"""

    def wait_edges(values):
        page.wait_for_function(f"values => JSON.stringify(({edges})()) === JSON.stringify(values)", arg=values)

    def ink():
        image = Image.open(BytesIO(box.screenshot(scale='css'))).convert('L')
        # Middle, the four edge midpoints, and where the bottom and right masks intersect.
        return [image.getpixel(point) for point in ((50, 36), (50, 2), (50, 69), (2, 36), (97, 36), (97, 69))]

    wait_edges([False, False, False, False])
    assert page.evaluate("getComputedStyle(shellFade.el).maskImage") == 'none'
    assert not page.evaluate("shellFade.el.hasAttribute('tabindex')")
    page.evaluate("Object.assign(shellFade.child.style,{height:'500px',width:'500px'})")
    wait_edges([False, True, False, True])
    center, top, bottom, left, right, corner = ink()
    assert max(center, top, left) < 15 and min(bottom, right) > 175 and corner > max(bottom, right)
    assert page.evaluate("shellFade.el.tabIndex === 0 && shellFade.el.getAttribute('aria-label') === 'Scroll proof'")
    page.evaluate("() => shellFade.el.scrollTo(200, 200)")
    wait_edges([True, True, True, True])
    center, top, bottom, left, right, corner = ink()
    assert center < 15 and min(top, bottom, left, right) > 175 and corner > max(bottom, right)
    setup_browser.capture(page, "shell-scroll-middle")
    page.evaluate("() => shellFade.el.scrollTo(900, 900)")
    wait_edges([True, False, True, False])
    center, top, bottom, left, right, corner = ink()
    assert max(center, bottom, right, corner) < 15 and min(left, top) > 175
    page.evaluate("""() => {shellFade.el.style.direction='rtl'; shellFade.el.scrollTo(0, 0);
        shellFade.el.dispatchEvent(new Event('scroll'));}""")
    wait_edges([False, True, False, True])
    center, top, bottom, left, right, _ = ink()
    assert max(center, top, right) < 15 and min(bottom, left) > 175, 'logical RTL end fades on the physical left'
    page.evaluate("shellFade.el.replaceChildren(document.createTextNode('New short content'))")
    wait_edges([False, False, False, False])
    assert not page.evaluate("shellFade.el.hasAttribute('tabindex')")
    # The box stays the same size and a naked text node isn't an observed size. An in-place code rewrite can
    # create and remove true horizontal overflow while leaving the viewport and its child list unchanged.
    page.evaluate("shellFade.el.style.whiteSpace='pre'; shellFade.el.firstChild.data='literal code '.repeat(80)")
    wait_edges([False, False, False, True])
    page.evaluate("shellFade.el.firstChild.data='Short again'")
    wait_edges([False, False, False, False])
    page.evaluate("""() => {shellFade.dispose();shellFade.el.append(shellFade.child);
        shellFade.child.style.height='1000px';shellFade.el.scrollTop=100;
        shellFade.el.dispatchEvent(new Event('scroll'));}""")
    page.wait_for_timeout(100)  # beyond the observer/rAF turns that would repaint without disposal
    assert page.evaluate(edges) == [False, False, False, False]

    page.evaluate("""() => {const {el,child} = shellFade; el.className=''; el.style.overflow='clip';
        el.replaceChildren(child); el.setAttribute('data-fold-clipped','');}""")
    center, top, bottom, left, right, corner = ink()
    assert max(center, top, left, right) < 15 and min(bottom, corner) > 175, 'a stationary fold fades only at its foot'
    page.evaluate("shellFade.el.removeAttribute('data-fold-clipped')")
    assert max(ink()) < 15, 'opening the fold leaves crisp text again, without JS scroll state'
    page.evaluate("shellFade.host.remove()")


@pytest.mark.parametrize("height", [260, 600])
def test_photo_menu_escapes_gallery_crop_downloads_and_cleans_up(subscription_ui, height):
    page = subscription_ui["page"]
    page.set_viewport_size({"width": 390, "height": height})
    page.route("**/api/chat/history*", lambda route: route.fulfill(content_type="application/json", body=json.dumps(
        history_page([{"role": "assistant", "text": "Photo fixture is ready", "ts": "2026-09-09T00:00:00Z"}]))))
    open_app(subscription_ui)
    page.get_by_text("Photo fixture is ready", exact=True).wait_for()
    # Actual media renderer, gallery grouping, menu and CSS. Callbacks only bind it
    # to this document's real message region; no copied photo/menu markup.
    page.evaluate("""async () => {
        const {createChatMedia}=await import('/static/modules/chat_media.js');
        const feed=document.querySelector('#chat-messages');
        const canvas=document.createElement('canvas');canvas.width=32;canvas.height=12;
        const c=canvas.getContext('2d');c.fillStyle='#7ba1c4';c.fillRect(0,0,32,12);
        const image=canvas.toDataURL('image/png').split(',')[1];
        const media=createChatMedia({chatSessionId:'shell-proof',durableChatMediaUrl:()=>'',
            formatMsgTime:()=>null,senderLabel:()=> 'Fixture',stampNodeTimestamp:()=>{},
            insertMessageNode:node=>feed.append(node)});
        window.shellPhoto={media,add:()=>{for(let i=0;i<2;i++){
            const msg={type:'photo',task_id:'shell-gallery',role:'assistant',image_base64:image,mime:'image/png'};
            media.buildGallery('photos',msg,media.buildMediaBubble(msg));
        }}};
        shellPhoto.add();
    }""")
    trigger = page.locator(".chat-photo-actions summary").first
    trigger.scroll_into_view_if_needed()
    page.evaluate("() => new Promise(r => requestAnimationFrame(()=>requestAnimationFrame(r)))")
    page.evaluate("""() => {
        window.shellPhotoEvents=[];
        for (const type of ['scroll','focusin','click']) window.addEventListener(type,e=>
            shellPhotoEvents.push({type,target:e.target?.id||e.target?.className||e.target?.tagName,
                scroll:document.querySelector('#chat-messages').scrollTop,
                active:document.activeElement?.outerHTML.slice(0,100),time:performance.now()}),true);
    }""")
    notices = page.locator(".toast-stack .toast").all_inner_texts()
    assert not notices, ("unexpected notices before opening the photo menu", notices)
    assert not page.locator("#chat-messages .chat-load-older.has-gaps").count()
    trigger.click()
    menu = page.locator('body > .chat-photo-menu[role="menu"]:not([inert])')
    setup_browser.capture(page, f"shell-photo-open-{height}")
    assert menu.is_visible(), json.dumps(page.evaluate("shellPhotoEvents"))
    assert menu.evaluate("el=>el.closest('.chat-gallery-item')===null")
    assert page.locator(".chat-gallery-item").first.evaluate("el=>getComputedStyle(el).overflow") == "hidden"
    for item in menu.locator('[role="menuitem"]').all():
        item.scroll_into_view_if_needed()
        box = hit_box(item)
        assert box["reachable"] and box["x"] >= 0 and box["right"] <= 390 and box["bottom"] <= height, box
    page.keyboard.press("End")
    assert menu.locator('[data-photo-action="copy"]').evaluate("el=>document.activeElement===el")
    setup_browser.capture(page, f"shell-photo-menu-{height}")
    page.keyboard.press("Escape")
    assert not menu.count()
    assert trigger.evaluate("el=>document.activeElement===el")
    trigger.click()
    with page.expect_download() as download:
        menu.locator('[data-photo-action="download"]').click()
    assert download.value.suggested_filename == "image.png"
    assert download.value.failure() is None
    assert not menu.count()
    trigger.click()
    assert menu.is_visible()
    page.evaluate("shellPhoto.media.reset()")
    assert not menu.count() and page.locator(".chat-gallery-item").count() == 0
    page.evaluate("shellPhoto.add()")
    page.locator(".chat-photo-actions summary").first.click()
    assert menu.is_visible()
    page.evaluate("shellPhoto.media.destroy()")
    assert not menu.count() and page.locator(".chat-gallery-item").count() == 0
    # A leaving menu's inert picture must also leave the DOM once its fade ends.
    page.wait_for_function("!document.querySelector('body > .chat-photo-menu')", timeout=5_000)


def test_settings_card_actions_are_reachable_at_content_breakpoints(subscription_ui):
    # What the footer's Restart was is a line of Ouroboros's card on the Settings home, with its one action.
    subscription_ui["settings"]["_meta"]["restart_state"] = {
        "restart_required": True, "restart_keys": ["OUROBOROS_SKILLS_REPO_PATH"], "restart_source_unknown_keys": [],
        "local_model": {"pending_keys": ["LOCAL_MODEL_PORT"]}}
    page = open_app(subscription_ui, "/#settings")
    card = page.locator("#page-settings [data-settings-card]")

    def show_card():
        # Two panes hold the card in the pane of the list's Ouroboros row, one press away; one column keeps it atop
        # the list (settings.js placeOverview, DESIGN "Settings"), and no page is opened over it here. Which of the two
        # stands is set by Settings' resize observer once the new width is laid out, so the row is read a frame later.
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
        overview = page.locator("#page-settings [data-settings-overview-row]")
        if overview.is_visible() and overview.get_attribute("aria-current") != "page":
            overview.click()
        card.locator('[data-needs="restart"]').wait_for(state="visible")

    show_card()
    for width in [640, 641, 760, 768, 980, 981]:
        page.set_viewport_size({"width": width, "height": 600})
        if width <= 640:
            setup_browser.wait_drawer_closed(page)
        for sidebar in [220, 280]:
            page.evaluate("value => document.documentElement.style.setProperty('--sidebar-width',value+'px')", sidebar)
            show_card()
            # Every line the card lists is on screen with its action: the restart and the local model.
            actions = card.locator("[data-needs]:visible [data-need-action]")
            assert actions.count() >= 2, [width, sidebar, actions.count()]
            for index in range(actions.count()):
                box = hit_box(actions.nth(index))
                valid = box["reachable"] and box["x"] >= 0 and box["right"] <= width + 1 and box["bottom"] <= 600
                if not valid:
                    setup_browser.capture(page, f"shell-card-failure-{width}-{sidebar}-{index}")
                assert valid, json.dumps([width, sidebar, index, box])
            if sidebar == 280:
                setup_browser.capture(page, f"shell-card-{width}")


def test_short_sidebar_bounds_projects_list_and_cost_cards_keep_their_tables_inside(subscription_ui):
    ui = subscription_ui
    page = ui["page"]
    projects = [{"id": f"project-{i}", "name": f"Project {i} with a descriptive title", "chat_id": 100+i,
                 "lifecycle": "active", "visible_revision": 0} for i in range(12)]
    page.route("**/api/projects", lambda route: route.fulfill(content_type="application/json", body=json.dumps({"projects": projects})))
    page.route("**/api/state", lambda route: route.fulfill(content_type="application/json", body=json.dumps({
        "supervisor_ready": True, "active_chat_activities": [], "projects": projects,
        "project_chat_ids": [p["chat_id"] for p in projects]})))
    data = {"total_cost": 27.4, "total_calls": 42, "accounting": {"available": True,
            "accounted_usd": 27.4, "settled_usd": 25, "confirmed_usd": 25,
            "estimated_usd": 0, "reserved_usd": 2,
            "unresolved_upper_bound_usd": 0.4, "unknown_unmetered": 1,
            "limit_usd": 200, "cost_final": False},
            # The preferences card is only drawn for a saved route. Measure it with the other cards.
            "route_preferences": [{"route": "openrouter::qwen/qwen3", "options": {"only": ["wafer/us"]},
                                   "by": "owner_words", "updated_at": "2026-12-05T21:00:00Z"}],
            "by_model": {"provider/a-long-model-name-for-real-table-overflow": {"calls": 42, "cost": 27.4}}}
    page.route("**/api/cost-breakdown", lambda route: route.fulfill(content_type="application/json", body=json.dumps(data)))
    page.set_viewport_size({"width": 844, "height": 320})
    open_app(ui)
    page.wait_for_selector(".nav-project-row")
    sidebar = page.locator("#primary-sidebar")
    scrollers = """el => [...el.querySelectorAll('*')].filter(e =>
        ['auto','scroll'].includes(getComputedStyle(e).overflowY) && e.scrollHeight>e.clientHeight+1).map(e=>e.id || e.className)"""
    main_top = lambda: page.locator(".nav-row-main").evaluate("el => el.getBoundingClientRect().top")
    scroll_to = lambda at: sidebar.evaluate("(el, at) => { el.scrollTop = at; return el.scrollTop; }", at)
    # The zones (DESIGN "Shell", "Navigation"): a window this short cannot hold them, so the column itself is the ONE
    # scroller and the Projects list shows every row in flow (no inner scroller). Main is pinned at the top while the
    # card and one Project row fit (style.css `data-bars-crowd`, PRs #3393 and #3489), and the rail beside the list
    # stays in view with its places (owner 24.11, «Рельс снаружи»): the sections no longer pin a second bar over the
    # rows, so both heights here keep the head pinned. Each step waits for the window to have its size and for two
    # frames, in which the head's observer (layout.js) has measured it; a page that draws no frame for 5 s fails there,
    # by a timer.
    frames = lambda: page.evaluate("""() => new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('no two frames within 5 s')), 5000);
        requestAnimationFrame(() => requestAnimationFrame(() => { clearTimeout(timer); resolve(); }));
    })""")
    settings_reachable = lambda: hit_box(page.locator('[data-nav-page="settings"]'))["reachable"]
    for height in (320, 400):
        page.set_viewport_size({"width": 844, "height": height})
        page.wait_for_function("h => window.innerHeight === h", arg=height)
        frames()
        assert set(sidebar.evaluate(scrollers)) == set(), (height, sidebar.evaluate(scrollers))
        assert sidebar.evaluate("el => el.scrollHeight > el.clientHeight + 1"), ("the column is the fallback scroller", height)
        scroll_to(0)
        frames()
        crowd = sidebar.evaluate("el => el.hasAttribute('data-bars-crowd')")
        rail = sidebar.evaluate("el => getComputedStyle(el.querySelector('.nav-rail')).position")
        assert crowd is False, ("the head is pinned where a Project row fits under it", height)
        assert rail == "sticky" and settings_reachable(), ("the rail stands in view at the top of the column", height)
        top_before = main_top()
        scrolled = scroll_to(10 ** 6)
        frames()
        moved = top_before - main_top()
        assert scrolled > 1, ("the column scrolled", height, scrolled)
        assert abs(moved) <= 1, ("Main stays pinned while the column scrolls", height, moved)
        assert settings_reachable(), ("the rail stays in view at its bottom", height)
        setup_browser.capture(page, f"shell-sidebar-short-bottom-{height}")
        scroll_to(0)
        frames()
        assert abs(main_top() - top_before) <= 1, ("Main is back at the top", height)
    # A window tall enough for the zones: the Projects list is the ONE scroller and the column does not scroll.
    page.set_viewport_size({"width": 1280, "height": 720})
    page.wait_for_function("h => window.innerHeight === h", arg=720)
    frames()
    assert set(sidebar.evaluate(scrollers)) == {"nav-projects-list"}, sidebar.evaluate(scrollers)
    assert not sidebar.evaluate("el => el.scrollHeight > el.clientHeight + 1")
    top_before = main_top()
    page.locator("#nav-projects-list").evaluate("el => { el.scrollTop = el.scrollHeight; }")
    frames()
    assert abs(main_top() - top_before) <= 1, "Main never scrolls away"
    assert hit_box(page.locator('[data-nav-page="settings"]'))["reachable"]
    page.set_viewport_size({"width": 844, "height": 320})
    page.locator('[data-nav-page="dashboard"]').click()
    page.locator('[data-dashboard-tab="costs"]').click()
    page.wait_for_function(  # a whole-dollar limit reads in whole dollars (DESIGN "A limit's card")
        "document.querySelector('#cost-spent').textContent==='$25' && document.querySelector('#cost-of').textContent==='of $200'")
    # Ouroboros's saved provider preferences (the breakdown's `route_preferences`, costs.js `renderRoutePreferences`) have
    # their card only while the answer holds one: drawn, it is measured with the other cards; the longest saved route
    # is said whole and wraps inside it with its Clear whole on screen; and an answer that holds none hides it again.
    prefs = page.locator("#costs-route-prefs")
    route = "openrouter@work-account::provider/a-long-model-name-for-real-table-overflow:floor"
    order = ["a-provider-with-a-rather-long-name", "another-provider-with-a-long-name"]
    why = "The first provider answered this model's long calls fastest last week; the second keeps the same price."
    tables = ["cost-by-model", "cost-by-key", "cost-by-model-cat", "cost-by-task-cat"]  # costs.js TABLES, drawn even empty
    # The cards this page always draws, each by the heading that names it: the two meters, the limits, the subscriptions,
    # the room-by-day and period cards (cost_project_days.js, cost_period.js, mounted into `#costs-rooms` and
    # `#costs-period`) and one card per table. A skill's optional widget card is measured where drawn, never required.
    cards = ["costs-meter-total", "costs-meter-consciousness", "costs-budget-title", "costs-subscriptions-title",
             "costs-rooms-title", "costs-period-title", *(f"{table}-title" for table in tables)]

    def show_costs(width, shot):
        saved = [each["route"] for each in data.get("route_preferences") or []]  # what the breakdown answers now
        page.set_viewport_size({"width": width, "height": 600})
        if width <= 640:
            setup_browser.wait_drawer_closed(page)
        # The page has drawn that answer: its rows alone, each shown, and the card shown only while it holds one
        # (shown as Playwright's visible: a box with a size, not visibility: hidden).
        page.wait_for_function("""saved => { const card = document.querySelector('#costs-route-prefs');
            const shown = node => { const r = node?.getBoundingClientRect();
                return Boolean(r?.width && r.height) && getComputedStyle(node).visibility !== 'hidden'; };
            const rows = [...card?.querySelectorAll('[data-pref-route]') || []];
            return shown(card) === (saved.length > 0) && rows.every(shown)
                && JSON.stringify(rows.map(row => row.dataset.prefRoute)) === JSON.stringify(saved); }""", arg=saved)
        drawn = []
        for card in page.locator("#page-costs .ui-card").all():
            if card.is_hidden():
                continue
            label = card.get_attribute("aria-labelledby")
            card.scroll_into_view_if_needed()
            box = hit_box(card)
            valid = box["reachable"] and box["x"] >= 0 and box["right"] <= width + 1
            if not valid:
                setup_browser.capture(page, f"shell-cost-failure-{width}")
            assert valid, json.dumps([width, label, box])
            drawn.append(label)
        expected = cards + (["costs-route-prefs-title"] if saved else [])
        assert [label for label in expected if drawn.count(label) != 1] == [], (width, drawn)
        for table in tables:  # each named table sits in its own card
            held = page.locator(f'.costs-table-card[aria-labelledby="{table}-title"] table#{table}')
            assert held.count() == 1, (width, table)
        for table in page.locator(".costs-table-card").all():
            # The cell is the amount; a long name ends in an ellipsis inside its card, so nothing scrolls sideways.
            assert table.evaluate("el=>el.scrollWidth<=el.clientWidth+1"), width
            assert table.evaluate("el=>el.getBoundingClientRect().right<=innerWidth+1")
        name = page.locator("#cost-by-model .cost-cell-name").first
        assert name.evaluate("el=>getComputedStyle(el).textOverflow") == "ellipsis"
        assert name.get_attribute("title") == "provider/a-long-model-name-for-real-table-overflow"
        if saved:  # nothing in the preferences card scrolls sideways
            assert prefs.evaluate("el=>el.scrollWidth<=el.clientWidth+1"), width
        if route in saved:
            row = prefs.locator(f'[data-pref-route="{route}"]')
            # Each part of the long row is drawn inside the card (costs.js `routePreferenceRowHtml`), and the route's
            # own span says it whole: every line of its text inside the span's box, nothing scrolled or cut away,
            # on more than one line in the narrowest window.
            facts = row.evaluate("""el => {
                const card = el.closest('.ui-card').getBoundingClientRect();
                const span = el.querySelector('.costs-pref-route');
                const own = span.getBoundingClientRect();
                const text = document.createRange();
                text.selectNodeContents(span);
                const lines = [...text.getClientRects()].filter(line => line.width && line.height);
                return {
                    outside: ['route', 'summary', 'meta', 'clear'].filter(part => {
                        const r = el.querySelector('.costs-pref-' + part)?.getBoundingClientRect();
                        return !r || !r.width || !r.height || r.left < card.left - 1 || r.right > card.right + 1
                            || r.top < card.top - 1 || r.bottom > card.bottom + 1; }),
                    text: span.innerText,
                    lines: new Set(lines.map(line => Math.round(line.top))).size,
                    cut: span.scrollWidth > span.clientWidth + 1 || span.scrollHeight > span.clientHeight + 1
                        || lines.some(line => line.left < own.left - 1 || line.right > own.right + 1),
                }; }""")
            assert facts["outside"] == [] and facts["text"] == route and not facts["cut"], (width, facts)
            assert width > 390 or facts["lines"] > 1, ("the long route wraps at 390", facts)
            clear = row.locator(".costs-pref-clear")
            clear.scroll_into_view_if_needed()
            box = hit_box(clear)  # whole in the window, its middle under no other layer
            valid = (box["reachable"] and box["x"] >= 0 and box["y"] >= 0
                     and box["right"] <= width + 1 and box["bottom"] <= 600)
            if not valid:
                setup_browser.capture(page, f"shell-cost-clear-failure-{width}")
            assert valid, json.dumps([width, box])
            if width <= 640:  # the narrow window's own frame of the long row in its card, before the page goes back up
                row.scroll_into_view_if_needed()
                setup_browser.capture(page, f"shell-costs-{shot}row-{width}")
        page.locator("#page-costs .ui-card").first.scroll_into_view_if_needed()
        setup_browser.capture(page, f"shell-costs-{shot}{width}")

    widths = [390, 641, 768, 981]
    for width in widths:  # the answer as first drawn, with any preference it already holds
        show_costs(width, shot="")
    data["route_preferences"] = [{
        "route": route, "by": "mind", "updated_at": "2026-12-05T10:42:00+00:00",
        "options": {"order": order, "allow_fallbacks": False}, "why": why}]
    page.locator("#btn-refresh-costs").click()  # the page's own Refresh reads the breakdown again
    for width in widths:
        show_costs(width, shot="prefs-")
    data["route_preferences"] = []  # the last one cleared: the breakdown then answers an empty list
    page.locator("#btn-refresh-costs").click()
    for width in widths:  # every width again without the card, whatever the first answer held
        show_costs(width, shot="prefs-none-")


def test_mcp_transport_fields_use_named_shared_controls_without_changing_drafts(subscription_ui):
    """A tool server's page (Settings › Extensions › MCP servers › a server, opened by its address): every field is
    the shared control under its own label, an edit changes that field alone, and the environment's JSON is judged by
    the form before any Save. A second server's page replaces the first; it never lies over it."""
    servers = [dict(id='web', name='HTTP server', transport='streamable_http', url='https://example.test/mcp',
                    auth_token='***', auth_header='Authorization', custom_option='retained'),
               dict(id='local', name='Local server', transport='stdio', command='npx', args=['-y','server'],
                    env={'PORT':'8080'}, env_from_settings={'TOKEN':'TOKEN_KEY'})]
    subscription_ui['settings']['MCP_SERVERS'] = servers
    page = open_app(subscription_ui, '/#settings')
    module = "(await import('/static/modules/mcp_settings.js'))"

    def server_page(entry):
        level = open_settings(page, f'tools/{entry}')
        card = level.locator('[data-mcp-card]')
        card.locator('[data-editor-save]').wait_for(state='visible')
        card.locator('[data-mcp-more] > summary').click()
        controls = card.locator('[data-mcp-field]:not([type="checkbox"])').all()
        assert len(controls) >= 5, entry
        for control in controls:
            assert 'ui-control' in control.get_attribute('class')
            assert control.evaluate('el=>Array.from(el.labels||[]).length') == 1
        return level

    level = server_page('web')
    level.get_by_label('Address', exact=True).fill('https://edited.test/mcp')
    draft=page.evaluate(f'async () => {module}.collectMcpSettings()')
    assert draft['MCP_SERVERS'][0]['url']=='https://edited.test/mcp'
    assert draft['MCP_SERVERS'][0]['auth_token']=='***'
    assert draft['MCP_SERVERS'][0]['custom_option']=='retained'
    assert draft['MCP_SERVERS'][1]['args']==['-y','server']
    assert draft['MCP_SERVERS'][1]['env_from_settings']=={'TOKEN':'TOKEN_KEY'}
    refused = f'async () => {module}.validateMcpSettings().map(e=>e.input.dataset.mcpField)'
    assert page.evaluate(refused) == []
    level = server_page('local')
    assert page.locator('#page-settings [data-settings-page^="tools/"]').count() == 1, 'one server page at a time'
    cards = level.locator('[data-mcp-card]')
    field = level.get_by_label('Environment (JSON)', exact=True)
    for invalid in ['{unfinished', '[]', '5', '{"PORT":8080}', '{"":"value"}']:
        field.fill(invalid)
        assert page.evaluate(refused) == ['env']
        assert field.input_value() == invalid
    field.fill('null')
    assert page.evaluate(refused) == []  # backend accepts omitted maps
    field.fill('{"PORT":"8080"}')
    assert page.evaluate(refused) == []
    assert not [path for path, _body in subscription_ui['posts'] if path == '/api/settings'], 'no edit saves by itself'
    capture = setup_browser.capture
    cards.first.scroll_into_view_if_needed()
    capture(page,'shell-mcp-shared-fields')


# One structural reading of a quiz card for the "same form" comparison: every element's class,
# its own text and its disabled state, in document order; the Main-only Project chip is skipped.
CARD_FORM_JS = """card => { const out = []; const walk = (el) => {
    if (el.classList.contains('chat-quiz-project')) return;
    out.push([[...el.classList].filter(name => name !== 'project-question-card').join(' '),
        el.children.length ? '' : el.textContent.trim(), el.disabled ?? null, el.getAttribute('placeholder')]);
    [...el.children].forEach(walk); }; walk(card); return out; }"""


# Where Main's waiting pill landed a card: its bubble's top under the floating chat header (by the
# pill's 12px margin unless the feed cannot scroll that far), inside the reading area above the
# composer row, and whether the question text took focus. Read once the scroll is quiet for two frames.
PILL_LANDING_JS = """async qid => {
    const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
    const feed = document.querySelector('#chat-messages');
    let last = null;
    for (let quiet = 0; quiet < 2;) { await frame(); quiet = feed.scrollTop === last ? quiet + 1 : 0; last = feed.scrollTop; }
    const page = document.querySelector('#page-chat');
    const bar = page.querySelector('.chat-page-header'), header = bar.getBoundingClientRect();
    const toolbar = page.querySelector('.chat-toolbar-row').getBoundingClientRect();
    const card = feed.querySelector(`.chat-quiz-card[data-quiz-id="${qid}"]`);
    const box = card.closest('.chat-bubble').getBoundingClientRect();
    // Below the header and its frosted edge (style.css "A room's edges"), where every landing in the room clears.
    const edge = parseFloat(getComputedStyle(bar).getPropertyValue('--edge-reach')) || 0;
    const top = Math.max(feed.getBoundingClientRect().top, header.bottom + edge);
    return {below_header: Math.round(box.top - top), above_composer: Math.round(toolbar.top - box.top),
            scroll_top: feed.scrollTop, focused: document.activeElement === card.querySelector('.chat-quiz-question')};
}"""


def pill_landing(page, quiz_id):
    return page.evaluate(PILL_LANDING_JS, quiz_id)

@pytest.mark.parametrize('width,height', [(1100, 722), (390, 844)])
def test_question_mirrors_full_form_settle_and_reload(subscription_ui, width, height):
    """Real SPA readers and WebSocket handlers; disposable source data, no owner writes.

    A realistic burst of one task's Project questions in Main: every unanswered, passed, finished
    or replaced question is the Project's own form plus one Project chip; an answered one never
    enters Main. The first confirmed answer from any source — a press in Main, the Project form
    over quiz_state, a keyboard press — keeps the result readable and retires only the off-screen
    Main copy, no earlier than five seconds. A copy that learns its form together with its answer
    gets the same grace; stale snapshots and a reconnect never bring a removed copy back,
    also after Main's bounded question memory forgot it (one canonical task-detail read decides)."""
    import copy
    from urllib.parse import parse_qs

    from tests.test_quiz_reading_position_browser import SCROLL_QUIZ_OUT_OF_VIEW

    ui = subscription_ui
    page = ui['page']
    page.set_viewport_size({'width': width, 'height': height})
    project = {'id': 'question-proof', 'name': 'Evidence project with a deliberately long descriptive name',
               'chat_id': 42, 'lifecycle': 'active', 'visible_revision': 0}
    details = ['Preserve the full original measurements.', 'Compare the independent run.']
    blocks = {
        'exact-question': {'state': 'answered', 'question': 'Which evidence should we retain?', 'answered_index': 0,
            'options': ['Keep the primary source', 'Use the replication'], 'option_details': details,
            'wait_for_answer': True, 'comment': 'Retain the provenance.', 'asked_at': '2026-09-16T00:00:00Z'},
        'second': {'state': 'open', 'question': 'Second of three: publish the interim table as well?',
            'options': ['Publish it now', 'Hold it until the replication lands'], 'option_details': ['', ''],
            'wait_for_answer': True, 'asked_at': '2026-09-16T00:01:00Z'},
        'passed': {'state': 'open', 'question': 'Which figure format keeps the appendix small?', 'options': ['PNG', 'WebP'],
            'option_details': ['Lossless, larger', 'Smaller at quality 82'], 'assumption': 'WebP at quality 82',
            'recommended_index': 1, 'asked_at': '2026-09-16T00:02:00Z'},
        'finished': {'state': 'expired_terminal', 'question': 'Should the archive keep the raw instrument logs?',
            'options': ['Keep them', 'Drop them'], 'option_details': ['', ''], 'wait_for_answer': True,
            'asked_at': '2026-09-16T00:02:30Z'},
        'replaced': {'state': 'superseded', 'question': 'Which appendix order reads best?', 'options': ['By date', 'By topic'],
            'option_details': ['', ''], 'assumption': 'By date', 'asked_at': '2026-09-16T00:02:45Z'},
        'waiting': {'state': 'open', 'wait_for_answer': True, 'recommended_index': 0, 'asked_at': '2026-09-16T00:03:00Z',
            'question': 'Third of three. The **licence** of the external dataset forbids redistribution, so the archive '
                        'can either ship without it and link to the source, or wait for written permission, which the '
                        'maintainers usually grant within a week. Which way do we go?\n\n'
                        'What belongs in the evidence packet:\n'
                        '- The primary route and its readable explanation.\n'
                        '- The secondary route and its caveat.\n'
                        '  - Keep the nested evidence attached to its route.\n\n'
                        '1. Read the source.\n2. Compare the alternatives.\n\n'
                        '- [x] The source was checked\n'
                        '- [ ] The owner still needs to decide\n\n'
                        '### Evidence shape\n\n'
                        '```text\n'
                        'a_very_long_evidence_token_abcdefghijklmnopqrstuvwxyz_0123456789_'
                        'abcdefghijklmnopqrstuvwxyz_0123456789\n'
                        '```',
            'options': ['Ship without it and link the source', 'Wait for written permission'],
            'option_details': ['Readers follow one extra link.', 'Publication slips by about a week.'],
            'stake': 'Whether `sources.json` ships this week.'},
    }
    asked = copy.deepcopy(blocks)
    wait = {'quiz_id': 'waiting', 'state': 'waiting'}
    decisions, activities, history_reads, sockets, detail_reads = [], [], [], [], []
    mode = {'stale': False}
    owner_comment = 'Keep each source.\nPreserve its original date.'
    # A second task of the same Project whose form reaches Main only after its wait did.
    late = {'state': 'open', 'question': 'Which licence notice goes on the cover?', 'options': ['Short notice', 'Full notice'],
            'option_details': ['One line with a link.', 'The whole licence text.'], 'stake': 'The cover layout.',
            'wait_for_answer': True, 'asked_at': '2026-09-16T00:06:00Z'}

    def connect(ws):
        sockets.append(ws)
        ws.send(setup_browser.PROFILE_FRAME)  # the serving socket proves the document's profile first (gateway/ws.py)
        ws.send(json.dumps({'type': 'heartbeat'}))
    page.route_web_socket('**/ws', connect)
    page.route('**/api/projects', lambda r: r.fulfill(json={'projects': [project]}))
    page.route('**/api/projects?id=*', lambda r: answer_projects(r, [project]))
    # A stable served SHA: a reconnect re-reads history in place instead of reloading the window.
    page.route('**/api/state', lambda r: r.fulfill(json={'sha': 'browser-fixture', 'supervisor_ready': True,
        'active_chat_activities': activities, 'projects': [project], 'project_chat_ids': [42],
        # These deliberately synthetic canonical fields exercise the real SPA
        # projection. The stale-reconnect branch withholds settled sources so
        # the existing canonical task-detail recovery assertions still apply.
        'current_questions': [pointer(qid, block) for qid, block in blocks.items()
                           if not mode['stale'] or qid in ('second', 'replaced')]
                          + ([a['required_question'] for a in activities
                              if a['activity_id'] == 'late-task'] if not mode['stale'] else []),
        'current_questions_complete': not mode['stale'], 'main_attention': [], 'main_attention_complete': True}))

    def detail(route):
        # The canonical record (GET /api/tasks/{id}) the Project form and a revalidating Main read.
        task_id = urlparse(route.request.url).path.rsplit('/', 1)[-1]
        detail_reads.append(task_id)
        quizzes = blocks if task_id == 'proof-task' else {'late-form': late}
        route.fulfill(json={'task_id': task_id, 'project_id': project['id'],
            # Exact-quiz room proof, as returned by the real detail consumer tests.
            'question_rooms': {qid: {'state': 'known', 'chat_id': 42, 'project_id': project['id']}
                               for qid in quizzes},
            'owner_quiz': {qid: {'quiz_id': qid, **block} for qid, block in quizzes.items()},
            'owner_wait': wait if task_id == 'proof-task' else {'quiz_id': 'late-form', 'state': 'resumed'}})
    page.route('**/api/tasks/proof-task*', detail)
    page.route('**/api/tasks/late-task*', detail)

    def pointer(qid, block):
        # The row the Python producer emits (project_question_pointer): complete for the form.
        return {'role': 'system', 'system_type': 'project_question_pointer', 'task_id': 'proof-task', 'quiz_id': qid,
            'quiz_state': block['state'], 'project_id': project['id'], 'project_name': project['name'],
            'project_chat_id': 42, 'chat_id': 1, 'ts': block['asked_at'],
            **({'owner_wait_state': wait['state']} if qid == wait['quiz_id'] else
               {'owner_wait_state': 'resumed'} if activities and block.get('wait_for_answer') else {}),
            **{key: block[key] for key in ('question', 'options', 'option_details', 'stake', 'assumption',
                                           'recommended_index', 'wait_for_answer', 'answered_index', 'comment') if key in block}}

    def decide(route):
        sent = route.request.post_data_json
        decisions.append(sent)
        qid = sent['decision_id'].split(':')[2]
        blocks[qid].update(state='answered', answered_index=sent['option_index'], comment=sent.get('comment', ''))
        if qid == wait['quiz_id']:
            wait['state'] = 'resumed'
            activities[0]['required_question'].update(quiz_state='answered', answered_index=sent['option_index'],
                                                      owner_wait_state='resumed')
        route.fulfill(json={'ok': True, 'state': 'answered', 'answered_index': sent['option_index'],
                            'comment': sent.get('comment', ''),
                            **({'answered_after_terminal': True, 'forwarded': True} if qid == 'finished' else {})})
    page.route('**/api/decisions', decide)

    def history(route):
        history_reads.append(route.request.url)
        chat_id = parse_qs(urlparse(route.request.url).query).get('chat_id', ['1'])[0]
        if chat_id == '42':
            # Source questions are outside this window: exact navigation must read detail.
            rows = [{'role': 'assistant', 'text': 'Later retained project message.', 'ts': '2026-09-16T01:00:00Z'}]
        else:
            source = asked if mode['stale'] else blocks
            rows = [pointer(qid, block) for qid, block in source.items()]
            # Later Main reading below the questions, so a removal can happen above the reader.
            rows += [{'role': 'assistant', 'text': f'Later Main note {i}. ' + 'Reading continues below the questions. ' * 4,
                      'ts': f'2026-09-16T00:1{i}:00Z'} for i in range(8)]
        route.fulfill(json=history_page(rows))
    page.route('**/api/chat/history*', history)
    open_app(ui)
    mirrors = page.locator('#chat-messages .chat-bubble.project-question')
    card = lambda qid: page.locator(f'#chat-messages .project-question-card[data-quiz-id="{qid}"]')
    # A copy names its Project in its bubble's voice line, beside `Ouroboros` (owner 19.10, A).
    reference = lambda qid: page.locator('#chat-messages .chat-bubble.project-question').filter(
        has=page.locator(f'.project-question-card[data-quiz-id="{qid}"]')).locator('.chat-bubble-voice > .chat-quiz-project')
    ids = lambda: mirrors.evaluate_all("els => els.map(el => el.querySelector('.chat-quiz-card').dataset.quizId)")
    card('waiting').wait_for()
    assert ids() == ['second', 'passed', 'finished', 'replaced', 'waiting'], 'an answered question never enters Main'
    forms = page.evaluate("""() => [...document.querySelectorAll('#chat-messages .project-question-card')].map(el => ({
        id: el.dataset.quizId, status: el.querySelector('.chat-quiz-status-text').textContent,
        chip: el.closest('.chat-bubble').querySelector('.chat-bubble-voice > .chat-quiz-project .chat-live-project-name')?.textContent,
        question: el.querySelector('.chat-quiz-question').textContent.trim().slice(0, 24),
        details: [...el.querySelectorAll('.chat-quiz-option-detail')].map(n => n.textContent),
        stake: el.querySelector('.chat-quiz-stake')?.textContent.trim() || '',
        own: !!el.querySelector('.chat-quiz-comment'), disabled: [...el.querySelectorAll('.chat-quiz-option')].every(b => b.disabled),
        recommended: [...el.querySelectorAll('.chat-quiz-option')].findIndex(b => b.querySelector('.chat-quiz-option-recommended'))}))""")
    by_id = {form['id']: form for form in forms}
    assert {form['chip'] for form in forms} == {project['name']}
    assert by_id['waiting']['status'] == 'Waiting for your answer' and by_id['waiting']['own']
    assert by_id['waiting']['stake'] == 'At stake: Whether sources.json ships this week.'
    assert card('waiting').locator('.chat-quiz-stake .inline-code').evaluate(
        'el => getComputedStyle(el).fontSize') == '12px'
    assert by_id['waiting']['details'] == ['Readers follow one extra link.', 'Publication slips by about a week.']
    assert by_id['waiting']['recommended'] == 0 and by_id['passed']['recommended'] == 1
    assert by_id['passed']['details'] == ['Lossless, larger', 'Smaller at quality 82'] and by_id['passed']['own']
    assert by_id['finished']['status'] == 'Unanswered · task finished' and by_id['finished']['own']
    assert by_id['replaced']['status'] == 'Replaced by a newer question'
    assert by_id['replaced']['disabled'] and not by_id['replaced']['own'], 'a replaced question is a read-only record'
    assert card('waiting').locator('.chat-quiz-question strong').inner_text() == 'licence'
    weights = card('waiting').locator('.chat-quiz-question').evaluate(
        "el => [getComputedStyle(el).fontWeight, getComputedStyle(el.querySelector('strong')).fontWeight]")
    assert weights == ['400', '600'], 'the question reads as text; only its own emphasis is semibold'
    geometry = page.evaluate("""() => {
        const scroller = document.querySelector('#chat-messages');
        const cards = [...document.querySelectorAll('#chat-messages .project-question-card')];
        const box = el => el.getBoundingClientRect();
        const question = document.querySelector('[data-quiz-id="waiting"] .chat-quiz-question');
        const list = question.querySelector('ul');
        const taskList = [...question.querySelectorAll('ul, ol')].find(el => el.querySelector('.md-checkbox'));
        const code = question.querySelector('.md-code-block pre');
        return {overflow: scroller.scrollWidth - scroller.clientWidth, page: document.documentElement.scrollWidth - innerWidth,
            right: Math.max(...cards.map(el => box(el).right)), viewport: innerWidth,
            chipInside: cards.every(el => box(el.closest('.chat-bubble').querySelector('.chat-quiz-project')).right <= box(el).right + 0.5),
            chipCut: (() => { const n = cards[0].closest('.chat-bubble').querySelector('.chat-quiz-project .chat-live-project-name'); return n.scrollWidth > n.clientWidth; })(),
            richHost: question.classList.contains('ui-rich-content'),
            listPadding: getComputedStyle(list).paddingInlineStart,
            nestedOffset: box(list.querySelector('ul').querySelector('li')).left - box(list.querySelector('li')).left,
            orderedPadding: getComputedStyle(question.querySelector('ol')).paddingInlineStart,
            heading: [getComputedStyle(question.querySelector('h3')).fontSize, getComputedStyle(question.querySelector('h3')).fontWeight],
            proseWeight: getComputedStyle(question.querySelector('p')).fontWeight,
            emphasisWeight: getComputedStyle(question.querySelector('strong')).fontWeight,
            codeHasOverflow: code.scrollWidth > code.clientWidth,
            listTextOffset: box(list.querySelector('li')).left - box(question).left,
            taskListStyle: getComputedStyle(taskList).listStyleType,
            codeOverflow: getComputedStyle(code).overflowX,
            codeReachable: code.scrollWidth <= code.clientWidth || getComputedStyle(code).overflowX === 'auto',
            sizes: [...new Set(cards.map(el => getComputedStyle(el.querySelector('.chat-quiz-status')).fontSize))],
            capsule: [...new Set(cards.map(el => el.closest('.chat-bubble').querySelector('.chat-bubble-voice > .chat-quiz-project')).map(el => JSON.stringify([
                getComputedStyle(el).fontSize, getComputedStyle(el).borderTopWidth, getComputedStyle(el).borderRadius,
                Math.round(box(el).height), el.classList.contains('ui-hit-area')])))]};
    }""")
    print(json.dumps({'question_mirror_geometry': geometry, 'viewport': [width, height]}))
    assert geometry['overflow'] <= 1 and geometry['page'] <= 0 and geometry['right'] <= width, geometry
    # The head's status is meta; the Project reference is the ONE inline capsule (owner 17.10, Q2 C) beside
    # `Ouroboros` in the voice line (owner 19.10, A): no outline, a capsule's radius, the line's 28px row and meta size,
    # a finger's target through `.ui-hit-area`; it never passes the card's edge.
    assert geometry['chipInside'] and geometry['sizes'] == ['12px'], geometry
    assert [json.loads(shape) for shape in geometry['capsule']] == [['12px', '0px', '999px', 28, True]], geometry
    assert geometry['richHost'] and geometry['listPadding'] == '24px', geometry
    assert geometry['listTextOffset'] >= 20 and geometry['taskListStyle'] == 'none', geometry
    assert geometry['codeHasOverflow'] and geometry['codeReachable'] and geometry['codeOverflow'] == 'auto', geometry
    assert geometry['nestedOffset'] >= 20 and geometry['orderedPadding'] == '24px', geometry
    assert geometry['heading'] == ['14px', '600'] and geometry['proseWeight'] == '400', geometry
    assert geometry['emphasisWeight'] == '600', geometry
    assert card('waiting').locator('.md-code-block pre').evaluate(
        'el => { el.scrollLeft = el.scrollWidth; return el.scrollLeft > 0; }'), 'the clipped tail is reachable by scrolling'
    card('second').scroll_into_view_if_needed()
    setup_browser.capture(page, f'question-mirrors-burst-{width}')

    # Both asks arrived before the single wait was published. Its next ordinary census names
    # only the last quiz: the older wait ends in place, the question stays answerable.
    read_count = len(history_reads)
    activities.append({'activity_id': 'proof-task', 'chat_id': 42, 'project_id': project['id'],
        'kind': 'direct_chat', 'phase': 'working', 'required_question': pointer('waiting', blocks['waiting'])})
    page.wait_for_function("() => document.querySelector('[data-quiz-id=\"second\"] .chat-quiz-status-text')"
                           "?.textContent.includes('task continued')", timeout=15000)
    assert len(history_reads) == read_count, 'census freshness must not require history refetch'
    assert card('second').locator('.chat-quiz-comment').count() == 1
    assert card('second').locator('.chat-quiz-wait-ended').count() == 1

    # The chip opens the exact question in its Project: the same form, node for node.
    reference('waiting').click()
    own = page.locator('.chat-quiz-card[data-task-id="proof-task"][data-quiz-id="waiting"]:not(.project-question-card)')
    own.get_by_text('Publication slips by about a week.', exact=True).wait_for()
    assert own.evaluate(CARD_FORM_JS) == card('waiting').evaluate(CARD_FORM_JS)
    setup_browser.capture(page, f'question-mirror-same-form-{width}')
    page.locator('#project-panel-close').click()
    # A closed Project keeps its place until it has gone: until its panel is hidden, the room it covered on a phone
    # stays inert and a desk's scrim takes the press (DESIGN "Moving between places", #4814).
    page.wait_for_function("() => document.querySelector('#project-panel').hidden")
    assert card('waiting').locator('.chat-quiz-comment').evaluate("el => !el.closest('[inert]')"), 'Main takes input'

    # One touch answers from Main: the result remains readable past the earliest
    # retirement time. Once the owner scrolls away, only the Main copy goes.
    card('waiting').locator('.chat-quiz-comment').fill(owner_comment)
    card('waiting').locator('.chat-quiz-option').nth(1).click()
    page.locator('#chat-messages .project-question-card[data-quiz-id="waiting"][data-state="answered"]').wait_for()
    assert card('waiting').locator('.chat-quiz-option.chosen').inner_text().startswith('Wait for written permission')
    assert card('waiting').locator('.chat-quiz-status-text').inner_text() == 'You answered'
    assert card('waiting').locator('.chat-quiz-comment').count() == 0
    assert [(sent['decision_id'], sent['option_index'], 'comment' in sent) for sent in decisions] == [
        ('quiz:proof-task:waiting', 1, True)]
    assert decisions[0]['comment'] == owner_comment
    assert card('waiting').locator('.chat-quiz-answer').inner_text() == "Owner's answer: " + owner_comment
    card('waiting').evaluate("el => el.scrollIntoView({block: 'center'})")
    setup_browser.capture(page, f'question-mirror-answered-{width}')
    page.wait_for_timeout(3000)
    sockets[-1].send(json.dumps({'type': 'quiz_state', 'task_id': 'proof-task', 'quiz_id': 'waiting', 'state': 'answered',
                                 'answered_index': 1, 'ts': '2026-09-16T00:04:00Z'}))
    page.wait_for_timeout(2500)
    assert card('waiting').locator('.chat-quiz-status-text').inner_text(timeout=1000) == 'You answered'
    assert card('waiting').evaluate(SCROLL_QUIZ_OUT_OF_VIEW)
    card('waiting').wait_for(state='detached', timeout=2000)
    setup_browser.capture(page, f'question-mirror-removed-{width}')
    # Only the Main copy went: the Project keeps its answered card.
    page.evaluate("""p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p,
        task_id: 'proof-task', quiz_id: 'waiting'}}))""", project)
    own.locator('.chat-quiz-option.chosen').filter(has_text='Wait for written permission').wait_for()
    page.locator('#project-panel-close').click()
    page.wait_for_function("() => document.querySelector('#project-panel').hidden")

    # The Project form answers another question while the owner reads further down: the copy
    # above the reader settles and leaves without moving the reading position. Main comes back as
    # it was left (app.js closeProjectPanel, DESIGN "History edges"): left following, it lands on its
    # newest message a frame or more later, and the reader's own scroll supersedes that landing
    # (chat_reading_position.js). So, once the closed Project has gone, the owner turns back with
    # the wheel, over Main, before reading further down.
    page.evaluate("""() => document.querySelector('#chat-messages').addEventListener(
        'wheel', () => { window.__turnedBack = true; }, {once: true, passive: true})""")
    feed = page.locator('#chat-messages').bounding_box()
    point = [feed['x'] + feed['width'] / 2, feed['y'] + min(feed['height'], height) / 2]
    assert page.evaluate("""([x, y]) => { const at = document.elementFromPoint(x, y);
        return Boolean(at?.closest('#chat-messages')) && !at.closest('[inert]'); }""", point), 'the wheel meets Main'
    page.mouse.move(*point)
    page.mouse.wheel(0, -120)
    page.wait_for_function('() => window.__turnedBack')
    page.evaluate("() => new Promise(r => requestAnimationFrame(()=>requestAnimationFrame(r)))")
    card('finished').evaluate("el => el.scrollIntoView({block: 'start'})")
    anchor = card('finished').evaluate('el => el.getBoundingClientRect().top')
    frame = {'type': 'quiz_state', 'task_id': 'proof-task', 'quiz_id': 'passed', 'state': 'answered', 'answered_index': 0,
             'comment': 'PNG for the print edition.', 'ts': '2026-09-16T00:05:00Z'}
    blocks['passed'].update(state='answered', answered_index=0, comment=frame['comment'])
    sockets[-1].send(json.dumps(frame))
    card('passed').locator('.chat-quiz-answer').get_by_text("Owner's answer: PNG for the print edition.", exact=True).wait_for()
    started = page.evaluate('performance.now()')
    page.wait_for_timeout(2500)
    sockets[-1].send(json.dumps(frame))
    page.wait_for_function("() => !document.querySelector('#chat-messages [data-quiz-id=\"passed\"]')", timeout=10000)
    elapsed = page.evaluate('performance.now()') - started
    assert 4500 <= elapsed <= 6500, elapsed
    assert abs(card('finished').evaluate('el => el.getBoundingClientRect().top') - anchor) <= 2

    # A keyboard answer: focus stays in the settled copy, then moves on to the next question.
    card('finished').locator('.chat-quiz-question').focus()
    page.keyboard.press('Tab')
    assert page.evaluate("document.activeElement.classList.contains('chat-quiz-option')"), \
        page.evaluate('document.activeElement.outerHTML')
    page.keyboard.press('Enter')
    page.locator('#chat-messages .project-question-card[data-quiz-id="finished"][data-state="answered"]').wait_for()
    assert page.evaluate("document.activeElement.closest('.chat-quiz-card')?.dataset.quizId") == 'finished'
    assert card('finished').evaluate(SCROLL_QUIZ_OUT_OF_VIEW)
    page.wait_for_function("() => !document.querySelector('#chat-messages [data-quiz-id=\"finished\"]')", timeout=10000)
    assert page.evaluate("document.activeElement.closest('.chat-quiz-card')?.dataset.quizId") == 'replaced'
    assert ids() == ['second', 'replaced']

    # The census names another task's wait before any row carries its form: a partial copy with
    # its way to the Project. The complete row then arrives already answered (the Project form
    # answered meanwhile): the whole form shows the recorded result before it can retire.
    base = {'role': 'system', 'system_type': 'project_question_pointer', 'task_id': 'late-task', 'quiz_id': 'late-form',
            'project_id': project['id'], 'project_name': project['name'], 'project_chat_id': 42, 'chat_id': 1,
            'ts': late['asked_at'], 'wait_for_answer': True}
    activities.append({'activity_id': 'late-task', 'chat_id': 42, 'project_id': project['id'], 'kind': 'direct_chat',
        'phase': 'working', 'required_question': {**base, 'quiz_state': 'open', 'owner_wait_state': 'waiting'}})
    card('late-form').wait_for(timeout=15000)
    assert card('late-form').locator('.chat-quiz-option').count() == 0
    assert card('late-form').locator('.chat-quiz-question').inner_text() == 'Open the original question for its text.'
    assert reference('late-form').count() == 1
    setup_browser.capture(page, f'question-mirror-partial-{width}')
    late.update(state='answered', answered_index=1)
    sockets[-1].send(json.dumps({'type': 'chat', 'content': f"You answered in {project['name']}", 'is_progress': False,
        'markdown': False, **base, **{key: late[key] for key in ('question', 'options', 'option_details', 'stake',
                                                                    'answered_index')},
        'quiz_state': 'answered', 'owner_wait_state': 'resumed'}))
    page.locator('#chat-messages .project-question-card[data-quiz-id="late-form"][data-state="answered"]'
                 ' .chat-quiz-option.chosen').wait_for()
    started = page.evaluate('performance.now()')
    assert card('late-form').locator('.chat-quiz-option').count() == 2
    assert card('late-form').locator('.chat-quiz-option.chosen').inner_text().startswith('Full notice')
    assert card('late-form').locator('.chat-quiz-status-text').inner_text() == 'You answered'
    assert card('late-form').locator('.chat-quiz-stake').inner_text() == 'At stake: The cover layout.'
    card('late-form').evaluate("el => el.scrollIntoView({block: 'center'})")
    setup_browser.capture(page, f'question-mirror-late-form-answered-{width}')
    assert card('late-form').evaluate(SCROLL_QUIZ_OUT_OF_VIEW)
    page.wait_for_function("() => !document.querySelector('#chat-messages [data-quiz-id=\"late-form\"]')", timeout=10000)
    elapsed = page.evaluate('performance.now()') - started
    assert 4500 <= elapsed <= 6500, elapsed
    assert ids() == ['second', 'replaced']
    assert 'late-task' not in detail_reads, 'a question this tab remembers is never re-read'

    # Stale snapshots — the census and a reconnect's history re-read taken before the answers —
    # never bring a removed copy back, also after Main's bounded question memory (2000) let the
    # answers go: every quiz_state frame is one more remembered question.  The browser-side
    # acknowledgement is the barrier here: a fixed delay only made this assertion race the
    # client's event queue and the periodic state census on slower runners.
    detail_count = len(detail_reads)
    assert 'late-task' not in detail_reads[:detail_count]
    mode['stale'] = True
    page.evaluate("""() => {
        window.__questionMirrorNoiseBarrier = false;
        window.__questionMirrorNoiseDispose = window.__ouroWs.on('quiz_state', frame => {
            if (frame?.task_id === 'noise-task' && frame?.quiz_id === 'noise-final')
                window.__questionMirrorNoiseBarrier = true;
        });
    }""")
    for index in range(2001):
        page_quiz_id = 'noise-final' if index == 2000 else f'noise-{index}'
        sockets[-1].send(json.dumps({'type': 'quiz_state', 'task_id': 'noise-task', 'quiz_id': page_quiz_id,
                                     'state': 'open'}))
    page.wait_for_function("() => window.__questionMirrorNoiseBarrier === true", timeout=15000)
    page.evaluate("""() => {
        window.__questionMirrorNoiseDispose?.();
        delete window.__questionMirrorNoiseDispose;
    }""")
    activities[0]['required_question'] = pointer('waiting', asked['waiting'])
    read_count = len(history_reads)
    page.evaluate('window.sameDocument = true')
    sockets[-1].close()
    deadline = page.evaluate('performance.now()') + 15000
    while len(history_reads) == read_count and page.evaluate('performance.now()') < deadline:
        page.wait_for_timeout(200)
    assert len(history_reads) > read_count and len(sockets) == 2, 'the reconnect re-read history'
    page.wait_for_timeout(3500)
    assert page.evaluate('window.sameDocument === true'), 'the reconnect re-read history in place'
    card('second').scroll_into_view_if_needed()
    setup_browser.capture(page, f'question-mirrors-after-stale-reconnect-{width}')
    assert ids() == ['second', 'replaced']
    # The forgotten questions were settled by their canonical record, one read per task.
    assert {'proof-task', 'late-task'} <= set(detail_reads[detail_count:]), detail_reads[detail_count:]
    assert len(decisions) == 2, 'observing answers never sends one'

    # A reload paints durable history: answered questions stay out, the rest keep their form.
    mode['stale'] = False
    activities[0]['required_question'] = pointer('waiting', blocks['waiting'])
    activities[1]['required_question'].update(quiz_state='answered', answered_index=1, owner_wait_state='resumed')
    ui['errors'].watch(page)  # the reload may cut off the page's own reads; the reconnect above stays strict
    page.reload()
    page.wait_for_selector('#chat-input', state='attached')
    card('replaced').wait_for()
    assert ids() == ['second', 'replaced']
    card('second').scroll_into_view_if_needed()
    setup_browser.capture(page, f'question-mirrors-reloaded-{width}')
    assert len(decisions) == 2, 'a reload and a navigation never answer anything'


@pytest.mark.parametrize('width,height', [(1100, 722), (390, 844)])
def test_main_waiting_pill_reaches_each_target_and_one_tap_close(subscription_ui, width, height):
    """Real SPA readers, WebSocket and decision handlers; synthetic API data, no owner writes.

    Main keeps no section of its own for what waits on the owner: a Project question scrolled out
    of the reading area and a task that needs the owner (one System message at the live edge). The
    amber pill among the composer's pills counts both, points at the oldest one off screen and opens
    their list: a sheet over the pill on a desk, from below on a phone, a row for each; a question's
    row lands its card just under the chat header with its question text focused. The card's quiet
    Close waits while an answer is typed and closes in one tap; the copy reads its closure for five
    seconds, then only the Main copy goes. The one action left is gone to straight, with no list."""
    from urllib.parse import parse_qs
    from playwright.sync_api import expect

    ui = subscription_ui
    page = ui['page']
    page.set_viewport_size({'width': width, 'height': height})
    project = {'id': 'pill-proof', 'name': 'Chart review', 'chat_id': 42, 'lifecycle': 'active', 'visible_revision': 0}
    question = {'role': 'system', 'system_type': 'project_question_pointer', 'task_id': 'pill-task', 'quiz_id': 'scale',
                'quiz_state': 'open', 'project_id': project['id'], 'project_name': project['name'],
                'project_chat_id': 42, 'chat_id': 1, 'ts': '2026-09-16T00:30:00Z',
                'question': 'Which scale should the appendix chart use?', 'options': ['Linear', 'Logarithmic'],
                'option_details': ['Readers compare sizes directly.', 'The small series stays visible.']}
    action = {'task_id': 'paused-task', 'task_name': 'Paused build', 'project_id': project['id'],
              'project_name': project['name'], 'phase': 'budget_paused', 'can_resume': True,
              'attention_reason': 'budget', 'pause_cause': 'budget'}
    canonical, decisions = {'questions': [question]}, []
    page.route('**/api/projects', lambda r: r.fulfill(json={'projects': [project]}))
    page.route('**/api/projects?id=*', lambda r: answer_projects(r, [project]))
    page.route('**/api/state', lambda r: r.fulfill(json={'sha': 'browser-fixture', 'supervisor_ready': True,
        'active_chat_activities': [], 'projects': [project], 'project_chat_ids': [42],
        'current_questions': canonical['questions'], 'current_questions_complete': True,
        'main_attention': [action], 'main_attention_complete': True}))

    def history(route):
        main = parse_qs(urlparse(route.request.url).query).get('chat_id', ['1'])[0] == '1'
        rows = [{'role': 'assistant', 'text': f'Earlier Main note {i}.', 'ts': f'2026-09-16T00:{i:02d}:00Z'}
                for i in range(8)] + [question] + [
                {'role': 'assistant', 'text': f'Later Main note {i}. ' + 'Reading continues below the question. ' * 6,
                 'ts': f'2026-09-16T01:{i:02d}:00Z'} for i in range(14)]
        route.fulfill(json=history_page(rows if main else []))
    page.route('**/api/chat/history*', history)

    def decide(route):
        sent = route.request.post_data_json
        decisions.append(sent)
        canonical['questions'] = []
        route.fulfill(json={'ok': True, 'decision_id': sent['decision_id'], 'state': 'closed', 'duplicate': False,
            'closed_reason': 'Closed by the owner without an answer.', 'closed_actor': 'owner',
            'closed_at': '2026-09-16T02:00:00Z', 'closed_request_id': sent['request_id'],
            'question_delivery': {'kind': 'closure', 'state': 'delivered'}})
    page.route('**/api/decisions', decide)
    open_app(ui)
    pill = page.locator('#page-chat .chat-toolbar-row > button.chat-question-nav')
    card = page.locator('#chat-messages .project-question-card[data-quiz-id="scale"]')
    message = page.locator('#chat-messages .chat-bubble.owner-action[data-owner-action="paused-task"]')
    arrow_down = "document.querySelector('#page-chat .chat-question-nav-arrow').classList.contains('down')"
    # The System message's top stands in the reading area, between the chat header and the composer row.
    action_on_screen = """() => {
        const page = document.querySelector('#page-chat');
        const top = page.querySelector('.chat-bubble.owner-action').getBoundingClientRect().top;
        return top >= page.querySelector('.chat-page-header').getBoundingClientRect().bottom - 1
            && top < page.querySelector('.chat-toolbar-row').getBoundingClientRect().top;
    }"""
    message.get_by_role('button', name='Resume', exact=True).wait_for()
    card.wait_for(state='attached')
    expect(message.locator('.sender')).to_have_text('System')
    expect(message.locator('.owner-action-reason')).to_have_text(
        'Paused at the spending limit. Change the limit if needed, then Resume.')
    # Main opens at its newest message: the action stands at the live edge, the question above it.
    expect(pill).to_be_visible()
    expect(pill).to_have_text('2 waiting')
    expect(pill).to_have_attribute('aria-label', '2 waiting for you: show the list')
    assert not page.evaluate(f'() => {arrow_down}'), 'the oldest one, the question, is above the reading area'
    word = pill.locator('.chat-question-nav-word')
    if width > 460:
        expect(word).to_be_visible()
    else:
        expect(word).to_be_hidden()  # a narrow composer row keeps the glyph and the number
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    setup_browser.capture(page, f'main-waiting-pill-{width}')

    # The list a press opens: both of them, oldest first, whole on screen and over the pill (from below on a phone).
    sheet, rows = page.locator('.waiting-sheet'), page.locator('.waiting-sheet .waiting-row')
    feed_top = "() => document.querySelector('#chat-messages').scrollTop"
    composer = """() => ['#chat-input', '#page-chat .chat-toolbar-row', '#page-chat .chat-question-nav']
        .map(one => document.querySelector(one).getBoundingClientRect().top)"""
    start, stands = page.evaluate(feed_top), page.evaluate(composer)
    pill.click()
    expect(rows).to_have_text(['Which scale should the appendix chart use?',
                               'Paused buildPaused at the spending limit. Change the limit if needed, then Resume.'])
    expect(sheet.locator('.chat-model-section')).to_have_count(2)  # the question's day and today
    expect(pill).to_have_attribute('aria-expanded', 'true')
    page.wait_for_function("() => document.querySelector('.waiting-sheet').getAnimations().length === 0")
    box, at, view = sheet.bounding_box(), pill.bounding_box(), page.viewport_size
    assert box['x'] >= 0 and box['x'] + box['width'] <= view['width'] and box['y'] >= 0, box
    phone = width < 720
    assert (sheet.get_attribute('data-sheet') == 'bottom') is phone and page.locator('.model-sheet-scrim').count() == phone
    assert box['y'] + box['height'] <= (view['height'] if phone else at['y']), (box, at)
    assert page.evaluate(feed_top) == start, 'opening it leaves the feed where it was'
    assert page.evaluate(composer) == stands, 'and moves nothing of the composer (DESIGN "Hints")'
    setup_browser.capture(page, f'main-waiting-list-{width}')
    # Escape and a second press on the pill close it and give the focus back; a press elsewhere only closes it.
    page.keyboard.press('Escape')
    expect(sheet).to_have_count(0)
    expect(pill).to_be_focused()
    expect(pill).to_have_attribute('aria-expanded', 'false')
    for close in ([] if phone else [pill.click]) + [lambda: page.mouse.click(view['width'] / 2, view['height'] / 4)]:
        pill.click()
        expect(sheet).to_be_visible()
        close()
        expect(sheet).to_have_count(0)
    assert page.evaluate(feed_top) == start, 'and none of it goes anywhere'

    def choose(name):
        pill.click()
        rows.filter(has_text=name).click()
        expect(sheet).to_have_count(0)

    def land_on_question():
        choose('Which scale should the appendix chart use?')
        landed = pill_landing(page, 'scale')
        assert landed['focused'] and abs(landed['below_header'] - 12) <= 3 and landed['above_composer'] > 0, landed

    land_on_question()
    page.wait_for_function(f'() => {arrow_down}')
    expect(pill).to_have_text('2 waiting')
    setup_browser.capture(page, f'main-waiting-pill-landed-{width}')
    choose('Paused build')
    page.wait_for_function(action_on_screen)
    page.wait_for_function(f'() => !{arrow_down}')
    expect(message.get_by_role('button', name='Resume', exact=True)).to_be_focused()
    land_on_question()

    # One quiet x closes the question; it waits while an answer is typed.
    close = card.locator('.chat-quiz-head .chat-quiz-head-end').get_by_role(
        'button', name='Close question without answering', exact=True)
    expect(close).to_be_enabled()
    card.locator('.chat-quiz-comment').fill('Logarithmic, with a note on the axis')
    expect(close).to_be_disabled()
    card.locator('.chat-quiz-comment').fill('   ')
    expect(close).to_be_enabled()
    card.locator('.chat-quiz-comment').fill('')
    close.click()
    expect(card).to_have_attribute('data-state', 'closed')
    shown = page.evaluate('performance.now()')
    expect(card.locator('.chat-quiz-status-text')).to_have_text('Question closed')
    expect(card.locator('.chat-quiz-closed-reason')).to_have_text('Closed by the owner without an answer.')
    expect(card.locator('.chat-quiz-close, .chat-quiz-comment, .chat-quiz-option:enabled')).to_have_count(0)
    assert decisions == [{'request_id': decisions[0]['request_id'], 'decision_id': 'quiz:pill-task:scale',
                          'action': 'close', 'reason': ''}], decisions
    setup_browser.capture(page, f'main-waiting-closed-{width}')
    from tests.test_quiz_reading_position_browser import SCROLL_QUIZ_OUT_OF_VIEW

    assert card.evaluate(SCROLL_QUIZ_OUT_OF_VIEW)
    page.wait_for_function("() => !document.querySelector('#chat-messages [data-quiz-id=\"scale\"]')", timeout=10000)
    elapsed = page.evaluate('performance.now()') - shown
    assert 4500 <= elapsed <= 6500, elapsed
    # What is left waiting is the owner action below the reader.
    expect(pill).to_have_text('1 action', timeout=10000)
    expect(pill).to_have_attribute('aria-label', '1 waiting for you: show the next one')
    pill.click()
    expect(pill).to_be_hidden()
    assert page.evaluate(action_on_screen)
    assert len(decisions) == 1, 'navigation never answers or closes anything'


@pytest.mark.parametrize('width', [1100, 375])
def test_short_question_and_routing_cards_keep_their_width_floor(subscription_ui, width):
    """The shared card floor survives shrink-to-fit but yields to a narrow column."""
    page = subscription_ui['page']
    page.set_viewport_size({'width': width, 'height': 844})
    open_app(subscription_ui)
    page.evaluate("""async () => {
        const { createChatDecision } = await import('/static/modules/chat_decision.js');
        const { createChatMedia } = await import('/static/modules/chat_media.js');
        const { mountChatMarkdown } = await import('/static/modules/chat_markdown.js');
        const media = createChatMedia({ chatSessionId: 'geometry', formatMsgTime: () => null,
            stampNodeTimestamp: () => {}, senderLabel: () => 'You' });
        const decision = createChatDecision({ apiFetch: () => {}, showToast: () => {},
            frameNode: media.bubbleFrameNode, mountMarkdown: mountChatMarkdown });
        const column = document.querySelector('#chat-messages');
        column.append(decision.buildQuizCard({ type: 'quiz', task_id: 'width-proof', quiz_id: 'short',
            state: 'answered', answered_index: 0, question: 'Ок?', options: ['Да', 'Нет'] }));
        column.append(decision.buildQuizCard({ type: 'quiz', task_id: 'width-proof', quiz_id: 'open',
            state: 'open', question: 'What matters most here?', options: [], wait_for_answer: true }));
        const owner = media.bubbleFrameNode({ role: 'user' }, document.createElement('span'));
        owner.dataset.clientMessageId = 'width-route';
        decision.renderRoutingDecision(owner, { status: 'needs_manual_target', routing_token: 'width-token',
            options: [{ label: 'A' }, { label: 'B' }] });
        column.append(owner);
    }""")
    metrics = page.evaluate("""() => {
        const column = document.querySelector('#chat-messages');
        const cs = getComputedStyle(column), rect = column.getBoundingClientRect();
        const contentWidth = column.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        const cards = [...column.querySelectorAll('.chat-quiz-card')];
        return {overflow: column.scrollWidth - column.clientWidth, cards: cards.map(card => {
            const bubble = card.parentElement, style = getComputedStyle(bubble), box = card.getBoundingClientRect();
            const chrome = ['paddingLeft', 'paddingRight', 'borderLeftWidth', 'borderRightWidth']
                .reduce((n, key) => n + parseFloat(style[key]), 0);
            return {width: box.width, minimum: Math.min(260, contentWidth - chrome),
                inside: box.right <= rect.right - parseFloat(cs.paddingRight) + 1};
        })};
    }""")
    assert len(metrics['cards']) == 3, metrics
    assert page.locator('.chat-quiz-card[data-quiz-id="open"] .chat-quiz-option').count() == 0
    assert page.locator('.chat-quiz-card[data-quiz-id="open"] .chat-quiz-comment').count() == 1
    assert metrics['overflow'] <= 1, metrics
    assert all(card['width'] >= card['minimum'] - 1 and card['inside'] for card in metrics['cards']), metrics
    setup_browser.capture(page, f'question-routing-width-{width}')


@pytest.mark.parametrize('width', [1440, 390])
def test_shared_dialog_head_wraps_a_long_title_and_keeps_close_inside(subscription_ui, width):
    """A long unbroken skill name wraps in the shared modal head; the confirmation's one way out is its foot's Cancel,
    and the dialog stands in the middle of the window (U024)."""
    page = subscription_ui['page']
    page.set_viewport_size({'width': width, 'height': 844})
    open_app(subscription_ui)
    for title in ('Grant access to weather', 'Grant access to publication_grant_access_with_a_very_long_skill_name'):
        page.evaluate("""async title => { (await import('/static/modules/confirm_dialog.js'))
            .openConfirmDialog({ title, body: 'Grant access?', confirmLabel: 'Grant access' }); }""", title)
        box = page.locator('.confirm-dialog').evaluate("""dialog => {
            const d = dialog.getBoundingClientRect(), h = dialog.querySelector('h3').getBoundingClientRect();
            const c = dialog.querySelector('.ui-modal-actions [data-confirm-cancel]').getBoundingClientRect();
            return {inside: h.left >= d.left && h.right <= d.right + 0.5 && c.right <= d.right + 0.5,
                headClose: dialog.querySelectorAll('.ui-modal-head button').length,
                centred: Math.abs((d.top + d.bottom) / 2 - innerHeight / 2) <= 1,
                cancel: c.width, overflow: document.documentElement.scrollWidth - innerWidth};
        }""")
        assert box['inside'] and box['headClose'] == 0 and box['centred'] and box['cancel'] > 50, (title, box)
        assert box['overflow'] <= 0, (title, box)
        setup_browser.capture(page, f'dialog-head-{width}-{len(title)}')
        page.keyboard.press('Escape')
        page.wait_for_selector('.confirm-dialog', state='detached')


def test_quiz_dot_and_evolution_facts_keep_their_shape_in_narrow_columns(subscription_ui):
    """The quiz status dot stays round in a 320px column; long Evolution campaign facts wrap inside their card."""
    page = subscription_ui['page']
    page.set_viewport_size({'width': 390, 'height': 844})
    objective = 'Keep the Evolution history fast: ' + 'measure-every-tagged-commit-once-' * 6
    page.route('**/api/state', lambda route: route.fulfill(json={
        'supervisor_ready': True, 'active_chat_activities': [], 'projects': [], 'runtime_mode': 'advanced',
        'evolution_enabled': True, 'evolution_state': {'status': 'running', 'enabled': True, 'cycle': 12,
                                                       'detail': 'Evolution task is running now.',
                                                       'campaign': {'objective': objective, 'cycles_done': 3}},
        'bg_consciousness_enabled': True, 'bg_consciousness_state': {
            'status': 'wake_paused', 'spent_24h_usd': 1.25, 'daily_usd': 10, 'unknown_unmetered': 1, 'integrity_degraded': True,
            'detail': 'The last wake-up returned while paused; its task card shows the current state. Next wake check at 18:00.'}}))
    open_app(subscription_ui)
    page.evaluate("""async () => {
        const { createChatDecision } = await import('/static/modules/chat_decision.js');
        const { createChatMedia } = await import('/static/modules/chat_media.js');
        const { mountChatMarkdown } = await import('/static/modules/chat_markdown.js');
        const media = createChatMedia({ chatSessionId: 'dot', formatMsgTime: () => null,
            stampNodeTimestamp: () => {}, senderLabel: () => 'You' });
        const decision = createChatDecision({ apiFetch: () => {}, showToast: () => {},
            frameNode: media.bubbleFrameNode, mountMarkdown: mountChatMarkdown });
        const column = document.querySelector('#chat-messages');
        column.style.maxWidth = '320px';
        column.append(decision.buildQuizCard({ type: 'quiz', task_id: 'dot', quiz_id: 'expired', state: 'expired_terminal',
            question: 'How broadly should the next step change the interface?', options: ['Keep scope', 'Broaden scope'] }));
    }""")
    dot = page.locator('.chat-quiz-mark').bounding_box()  # the shared status mark's 7px fact dot
    assert dot['width'] == pytest.approx(7, abs=0.5) and dot['height'] == pytest.approx(7, abs=0.5), dot
    page.locator('#page-chat [data-mobile-nav-toggle]').click()  # a phone keeps navigation behind its menu
    page.click('[data-nav-page="dashboard"]')
    page.locator('[data-dashboard-tab="evolution"]').click()
    fact = page.locator('.evo-campaign-lines p', has_text='measure-every-tagged-commit-once')
    fact.wait_for()
    metrics = page.locator('#page-evolution').evaluate("""box => {
        const card = box.querySelector('.evo-campaign').getBoundingClientRect();
        return {scroll: box.scrollWidth - box.clientWidth,
            outside: [...box.querySelectorAll('.evo-campaign p, .evo-campaign .btn')]
                .filter(c => c.getBoundingClientRect().right > card.right + 0.5).length};
    }""")
    assert metrics == {'scroll': 0, 'outside': 0}, metrics
    # The card redraws on every state answer, so a held element handle can detach between Playwright's stability wait and
    # its scroll (Linux CI, both attempts); the capture's scroll finds the current node in one step.
    page.evaluate("""text => [...document.querySelectorAll('.evo-campaign-lines p')]
        .find(p => p.textContent.includes(text)).scrollIntoView({block: 'nearest'})""", 'measure-every-tagged-commit-once')
    setup_browser.capture(page, 'evolution-facts-390')


def test_evolution_start_says_a_refused_send_and_returns_focus(subscription_ui):
    """Start campaign through its objective dialog: a gateway refusal is a visible error, the
    button waits for the answer and keyboard focus comes back to it."""
    page, held = subscription_ui['page'], []
    page.route('**/api/command', lambda route: held.append(route))
    open_app(subscription_ui, '/#dashboard')
    page.locator('[data-dashboard-tab="evolution"]').click()
    page.wait_for_function('() => !document.getElementById("evo-start").disabled')  # Start waits for a current state
    page.locator('#evo-start').focus()
    page.keyboard.press('Enter')
    page.locator('.confirm-dialog [data-confirm-ok]').click()
    page.wait_for_function('() => document.getElementById("evo-start").disabled')
    assert page.evaluate('() => document.getElementById("evo-stop").disabled') and len(held) == 1
    held[0].fulfill(status=409, json={'error': 'Complete provider setup before sending this command.'})
    toast = page.locator('.toast', has_text='Could not send /evolve on: Complete provider setup')
    toast.wait_for()
    page.wait_for_function('() => document.activeElement === document.getElementById("evo-start")')
    assert held[0].request.post_data_json == {'cmd': '/evolve on', 'ui_control': {'name': 'evolution_start'}}
    setup_browser.capture(page, 'evolution-start-refused')


# ---- The fade's shape: chrome stays whole, only text disappears (owner 22.11, the Read all lane) --------------------

from ouroboros.test_evidence import diagnostic_directory

@pytest.fixture(params=["chromium", "webkit"])
def fade_shape_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return request.getfixturevalue("subscription_ui")


def _fade_mask(locator):
    return locator.evaluate("el => getComputedStyle(el).maskImage")


FADE_WORDS = "dictated word " * 120


def test_dictation_offer_transcript_is_a_keyboard_stop_only_while_overflowed(fade_shape_ui, tmp_path):
    page = open_app(fade_shape_ui)
    page.set_default_timeout(10_000)
    page.evaluate("""async () => {
        const src = [...document.scripts].find(s => s.type === 'module').src;
        const mod = await import(new URL('modules/voice_controls.js', src).href);
        const input = document.querySelector('#chat-input');
        const slot = document.querySelector('[data-composer-voice]');
        let capture = null;
        const speech = {selected: () => ({available: true, key: 'fixture:stt', destinationLabel: 'On this computer'}),
                        list: () => [], onChange: () => () => {}};
        window.__voiceDispose = mod.bindVoiceControls({
            composer: {voiceSlot: slot, input, insertAtCursor: value => { input.value = value; }},
            speech,
            makeDictation: callbacks => { capture = callbacks;
                return {start: async () => {}, stop: async () => {}, cancel: () => {}, suspend: () => {}, destroy: () => {}}; },
        });
        window.__offer = text => capture.onTranscript({kind: 'offer', text});
    }""")
    page.evaluate("text => window.__offer(text)", FADE_WORDS)
    words = page.locator(".voice-offer-text")
    words.wait_for()
    page.wait_for_function("el => el.hasAttribute('data-scroll-below')", arg=words.element_handle())
    assert words.get_attribute("tabindex") == "0" and words.get_attribute("role") == "region"
    assert words.get_attribute("aria-label") == "Dictated words"
    assert "linear-gradient" in _fade_mask(words)
    page.keyboard.press("Tab")
    page.evaluate("() => document.activeElement.blur()")
    box = words.bounding_box()
    clip = {"x": box["x"] + 12, "y": box["y"] - 5, "width": box["width"] - 24, "height": 5}
    before = page.screenshot(clip=clip, animations="disabled")
    words.evaluate("el => el.focus({preventScroll: true})")
    assert words.evaluate("el => el.matches(':focus-visible') && el.hasAttribute('data-scroll-below')")
    after = page.screenshot(clip=clip, animations="disabled")
    engine = page.context.browser.browser_type.name
    frames = diagnostic_directory(tmp_path / "frames", "fade-shape", publish=True)
    page.screenshot(path=str(frames / f"voice-focus-{engine}.png"), animations="disabled")
    ink = words.evaluate("el => { const probe = document.createElement('span'); probe.style.color = 'var(--focus-accent-border)'; "
                         "el.parentNode.append(probe); const color = getComputedStyle(probe).color; probe.remove(); return color; }")
    rgb = tuple(int(part) for part in ink.removeprefix("rgb(").removesuffix(")").split(", "))
    def ring_pixels(png):
        return sum(count for count, color in Image.open(BytesIO(png)).convert("RGB").getcolors() if color == rgb)
    assert ring_pixels(after) - ring_pixels(before) > 32, "the focus ring does not paint outside the dictated words"
    assert "linear-gradient" in _fade_mask(words)
    page.keyboard.press("PageDown")
    page.wait_for_function("el => el.scrollTop > 0", arg=words.element_handle())
    pre_tab = page.evaluate("""el => ({tab: el.getAttribute('tabindex'), role: el.getAttribute('role'),
        focused: document.activeElement === el, over: el.scrollHeight - el.clientHeight})""", words.element_handle())
    assert page.evaluate("""() => { const w = document.querySelector('.voice-offer-text');
        const b = document.querySelector('.voice-offer-actions button');
        return !!(w.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING); }"""), \
        "the transcript stop must precede Insert/Copy/Discard in tab order"
    chain = []
    for _ in range(4):
        page.keyboard.press("Tab")
        chain.append(page.evaluate("""() => { const a = document.activeElement;
            return {inWords: a === document.querySelector('.voice-offer-text'),
                    inActions: !!a?.closest?.('.voice-offer-actions'),
                    text: (a?.textContent || '').trim().slice(0, 24)}; }"""))
    if engine == "chromium":
        assert chain[0]["inActions"] and chain[0]["text"] == "Insert", (pre_tab, chain)
    # The stop is reached by a real key on every engine: Shift+Tab from Insert, the first action after the words,
    # lands on the overflowing transcript. (Where Tab goes forward from the words differs by engine, and a WebKit
    # build whose chain started after the stop never "entered" it; the way back from a known button does not.)
    page.locator(".voice-offer-actions button").first.focus()
    assert page.evaluate("() => document.activeElement?.closest?.('.voice-offer-actions') !== null")
    page.keyboard.press("Shift+Tab")
    assert page.evaluate("() => document.activeElement === document.querySelector('.voice-offer-text')"), (pre_tab, chain)
    page.screenshot(path=str(frames / f"voice-offer-{engine}.png"))
    page.evaluate("text => window.__offer(text)", "ok")
    fitted = page.locator(".voice-offer-text")
    fitted.wait_for()
    page.wait_for_function(
        "el => !el.hasAttribute('tabindex') && !el.hasAttribute('role') && !el.hasAttribute('data-scroll-below')",
        arg=fitted.element_handle())
    assert _fade_mask(fitted) == "none"
    page.locator("#chat-input").focus()
    short_walk = []
    for _ in range(8):
        page.keyboard.press("Tab")
        short_walk.append(page.evaluate("() => !!document.activeElement?.closest?.('.voice-offer-actions')"))
    print(f"FADE_SHORT_OFFER_TAB_HITS {engine} {short_walk}")
    page.locator(".voice-offer-actions button").first.focus()
    page.keyboard.press("Escape")
    page.wait_for_selector(".voice-offer", state="detached")
    page.evaluate("window.__voiceDispose()")


# A page the app focuses so its keys scroll it (tabindex="-1") is a landing point, not a keyboard stop: its keys never
# take its fade away (ui.css). Settings' page takes the focus of a click in it, and PageDown then scrolls it.
_LANDING = """el => { const s = getComputedStyle(el);
    return {focused: document.activeElement === el, keyboard: el.matches(':focus-visible'), top: el.scrollTop,
            tabindex: el.getAttribute('tabindex'), above: el.hasAttribute('data-scroll-above'),
            below: el.hasAttribute('data-scroll-below'), mask: s.maskImage !== 'none' ? s.maskImage : s.webkitMaskImage,
            outline: s.outlineStyle}; }"""


def test_settings_page_keeps_its_fade_when_a_click_then_page_down_scroll_it(fade_shape_ui, tmp_path):
    page = open_app(fade_shape_ui, "/#settings")
    page.set_viewport_size({"width": 1100, "height": 420})
    level = open_settings(page, "permissions")
    page.wait_for_function("el => el.hasAttribute('data-scroll-below')", arg=level.element_handle())
    # The page starts with its first card (owner 27.11.2026): a click on that card's heading, plain text, lands in the page.
    heading = level.locator(".settings-card-title").first
    heading.click()
    page.keyboard.press("PageDown")
    page.wait_for_function("el => el.scrollTop > 0 && el.hasAttribute('data-scroll-above')", arg=level.element_handle())
    seen = level.evaluate(_LANDING)
    engine = page.context.browser.browser_type.name
    frames = diagnostic_directory(tmp_path / "frames", "fade-shape", publish=True)
    page.screenshot(path=str(frames / f"settings-page-down-{engine}.png"), animations="disabled")
    (frames / f"settings-page-down-{engine}.json").write_text(json.dumps(seen, indent=1), encoding="utf-8")
    assert seen["focused"] and seen["tabindex"] == "-1", seen
    assert "linear-gradient" in seen["mask"], ("the page's keys keep its fade", seen)
    assert seen["outline"] == "none", seen
