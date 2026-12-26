"""The integrated macOS title bar through the real SPA on the selected Playwright engine.

The launcher's document script (``launcher_window_chrome.DOCUMENT_SCRIPT``) runs here beside a
stand-in message port, and the test plays the shell's measured state into it, so what is checked is
the real page's side of the contract: it declares once with its painted palette, reserves nothing
until the state arrives (and nothing without a shell), keeps its controls clear of the traffic-light
area from the drawer layout through the 800-981 px window widths (the desktop window's minimum is 800)
and in the full-width project layout, turns empty band presses into drags while
its header buttons keep theirs and the document reader's name stays selectable text, gives no band
press to a transcript row scrolled under either room's header, and lets go
when the state goes. The numbers are a sample of a measured state; AppKit's real geometry and
gestures are the native qualification's.
"""
import json
import os
from pathlib import Path

import pytest

from ouroboros import dialogue_store
from ouroboros.launcher_window_chrome import DOCUMENT_SCRIPT, HANDLER, INTEGRATED
from tests._dialogue import confirm_first_use
from tests._phone_room_shared import history
from tests._room_browser_shared import serve_chat_history
from tests._shared import answer_projects
from tests.test_subscription_setup_browser import PREVIEW_SCOPE, capture
from tests.test_subscription_setup_browser import subscription_ui as _subscription_ui

subscription_ui = _subscription_ui  # re-exported pytest fixture (requested by name below)

pytestmark = [pytest.mark.ui_browser]

TOP, START = 52, 73  # a unified bar and its traffic lights, as one native run measured them
LIGHTS = {"left": 19, "right": START, "top": 18, "bottom": 34}
PORT = """Object.defineProperty(window, 'webkit', {configurable: true, value: {messageHandlers: {%s: {
    postMessage: (message) => (window.__shellMessages = window.__shellMessages || []).push(message)}}}});""" % HANDLER


def shell_page(ui, width, height=722, history=None):
    page = ui["new_page"](viewport={"width": width, "height": height})
    serve_room(page)
    if history:  # Main's saved messages, as the history read answers them
        page.route("**/api/chat/history*", lambda route: route.fulfill(json=history))
    page.add_init_script(PORT)
    page.add_init_script(DOCUMENT_SCRIPT)
    page.goto(ui["url"])
    page.wait_for_selector("#chat-input")
    return page


def apply(page, top=TOP, start=START, mid=None):
    # Like the native shell, answer the document's latest declaration (including page-cache returns); an older shell
    # reports no centre.
    page.evaluate("""([top, start, mid]) => {
        const doc = window.__shellMessages.filter(message => message.type === 'declare').at(-1).doc;
        window.__ouroWindowChrome(mid === null ? {doc, top, start} : {doc, top, start, mid});
    }""", [top, start, mid])


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_shell_fixture_replies_to_the_restored_document(request, monkeypatch, engine):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    page = shell_page(ui, 1100)
    page.evaluate("window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}))")
    assert page.evaluate("window.__shellMessages.filter(m => m.type === 'declare').at(-1).doc !== performance.timeOrigin")
    apply(page)
    assert page.evaluate("document.documentElement.dataset.windowChrome") == INTEGRATED
    apply(page, top=0, start=0)
    assert page.evaluate("document.documentElement.dataset.windowChrome || null") is None


def box(page, selector):
    return page.locator(selector).first.bounding_box()


def clear_of_lights(rect):
    return (rect["x"] >= LIGHTS["right"] or rect["x"] + rect["width"] <= LIGHTS["left"]
            or rect["y"] >= LIGHTS["bottom"] or rect["y"] + rect["height"] <= LIGHTS["top"])


# Every visible control the owner can press, with where it is; hidden and zero-size nodes are not on screen.
CONTROLS = """() => [...document.querySelectorAll('a[href], button, input, select, textarea, summary, [role="button"], '
    + '[role="tab"], [tabindex]:not([tabindex="-1"])')].map((el) => [el, el.getBoundingClientRect()])
    .filter(([el, r]) => r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden')
    .map(([el, r]) => ({ name: el.id || el.getAttribute('aria-label') || el.textContent.trim().slice(0, 24) || el.tagName,
                         x: r.x, y: r.y, width: r.width, height: r.height }))"""
LAYOUT = """() => {
    const sidebar = document.getElementById('primary-sidebar');
    const first = document.querySelector('#primary-sidebar .nav-projects-find').getBoundingClientRect();  // the column's first row
    const card = document.querySelector('[data-nav-page="chat"]').getBoundingClientRect();
    const toggle = document.querySelector('#page-chat [data-mobile-nav-toggle]');  // a room's ☰: its composer's first control
    const handle = document.querySelector('.resize-handle');
    // The sidebar's top inset lives on its pinned head (#1998: three zones), the band adds to it.
    return { sidebar_position: getComputedStyle(sidebar).position,
             sidebar_padding_top: getComputedStyle(sidebar.querySelector('.sidebar-head')).paddingTop,
             sidebar_width: sidebar.getBoundingClientRect().width, first_row: { x: first.x, y: first.y, width: first.width, height: first.height },
             card_top: card.y,
             drawer_toggle: toggle ? getComputedStyle(toggle).display : 'absent',
             resize_handle: handle ? getComputedStyle(handle).display : 'absent' };
}"""
# The app's own way into a Project room (a Project reference raises it, and its room is read by its id).
OPEN_PANEL = """() => window.dispatchEvent(new CustomEvent('ouro:open-project', {
    detail: { project: { id: 'window-chrome', name: 'A project' } } }))"""


def serve_room(page, room=None):
    answer = room or {"id": "window-chrome", "name": "A project", "chat_id": 101, "lifecycle": "active"}
    page.route("**/api/projects?id=*", lambda route: answer_projects(route, [answer]))


# The real document reader on a delivered copy held inline, as a live chat file card hands it over.
OPEN_READER = """async (name) => {
    const { createDocumentReader } = await import('/static/modules/document_reader.js');
    const text = 'Delivered notes\\n';
    window.__reader = createDocumentReader({ actions: { open() {}, download() {} } });
    window.__reader.open({ filename: name, meta: `TXT · ${text.length} B`, kind: 'text', size: text.length,
                           canOpen: true, reader: { base64: btoa(text) } });
}"""


def record(name, facts):
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / f"{name}.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")


def drags(page):
    return [m["type"] for m in page.evaluate("window.__shellMessages || []") if m["type"] in ("drag", "double-click")]


def seed_history(root, rows=40, *, project_id="", project_name="A project"):
    """Ouroboros rows in the SQLite dialogue store over a confirmed registry, each carrying a link (and reply button).

    Main confirms first use (empty ``projects.json``) and writes to chat 1; a Project registers its room via
    ``projects_registry.create_project`` so Main and the Project keep distinct lenses on the real history endpoint.
    """
    if project_id:
        from ouroboros.projects_registry import create_project

        project = create_project(root, project_id, name=project_name)
        chat_id = project["chat_id"]
    else:
        confirm_first_use(root)
        project = None
        chat_id = 1
    for index in range(rows):
        dialogue_store.append(root, "chat", {
            "ts": f"2026-10-17T09:00:{index:02d}Z", "chat_id": chat_id, "direction": "out",
            "text": f"Note {index}: [the delivered report {index}](https://example.com/report-{index}) and a few words after it.",
        })
    return project


GUTTER = 6  # the global ::-webkit-scrollbar width: the band leaves the feed its scrollbar
# Every click a transcript control receives; a link's navigation is held back, so the page stays.
TRANSCRIPT_CLICKS = """() => { window.__transcriptClicks = []; document.addEventListener('click', (event) => {
    const control = event.target instanceof Element ? event.target.closest('a[href], button, summary, [role="button"]') : null;
    if (!control || !control.closest('#chat-messages')) return;
    window.__transcriptClicks.push(control.getAttribute('href') || control.className);
    if (control.matches('a[href]')) event.preventDefault();
}, true); }"""
# Band points over Main's column, short of the scrollbar's lane (the one the room measures, at least the gutter), where
# a press would reach the transcript.
BAND_REACH = """([top, gutter]) => {
    const feed = document.getElementById('chat-messages');
    const r = feed.getBoundingClientRect(), lane = Math.max(gutter, feed.offsetWidth - feed.clientWidth);
    const reached = [];
    for (let y = 0.5; y < top; y += 1)
        for (let x = r.left + 0.5; x < r.right - lane; x += 4)
            if (feed.contains(document.elementFromPoint(x, y))) reached.push([x, y]);
    return reached;
}"""
# The last link above ``y``, scrolled back until its middle lies there, under the header.
UNDER_BAND = """(y) => {
    const feed = document.getElementById('chat-messages');
    const middle = (a) => { const r = a.getClientRects()[0]; return r.top + r.height / 2; };
    const link = [...feed.querySelectorAll('a[href^="https://example.com/"]')].filter((a) => middle(a) < y).pop();
    feed.scrollTop += middle(link) - y;
    return link.getAttribute('href');
}"""
# A link wholly below the header and its fade and above the composer: the transcript's own, below the band.
BELOW_BAND = """() => {
    const below = document.querySelector('.chat-page-header').getBoundingClientRect().bottom + 16;
    const above = document.getElementById('chat-input-area').getBoundingClientRect().top;
    const link = [...document.querySelectorAll('#chat-messages a[href^="https://example.com/"]')]
        .find((a) => { const r = a.getBoundingClientRect(); return r.top >= below && r.bottom <= above; });
    return link.getAttribute('href');
}"""
POINT = """(href) => { const r = document.querySelector(`#chat-messages a[href="${href}"]`).getClientRects()[0];
    return { x: r.left + Math.min(r.width / 2, 40), y: r.top + r.height / 2 }; }"""
# Each visible control of Main's header (a closed menu's items keep boxes, off screen), and whether a press at its
# middle is its own.
HEADER_CONTROLS = """() => [...document.querySelectorAll('.chat-page-header :is(a[href], button, summary, [role="button"])')]
    .filter((el) => !el.closest('details:not([open]) > :not(summary)'))
    .map((el) => [el, el.getBoundingClientRect()]).filter(([, r]) => r.width > 0 && r.height > 0)
    .map(([el, r]) => { const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return { name: el.dataset.chatCommand || el.id || el.className, y: r.top, own: Boolean(hit && el.contains(hit)) }; })"""
# The feed's measured scrollbar lane in the band: at the lane the engine draws every pixel is the feed's (its
# scrollbar's); at a widened one (an accessibility scrollbar), which the room measures as its lane, no pixel is the
# bar's strip (the bar's own box: its ::after). A capsule group the bar lays out by the lane is the group's own matter.
GUTTER_FACTS = """async (top) => { const feed = document.getElementById('chat-messages');
    const bar = feed.closest('#page-chat, .project-panel').querySelector('.chat-page-header');
    const frames = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const lane = () => { const r = feed.getBoundingClientRect(), width = feed.offsetWidth - feed.clientWidth, xs = [];
        for (let i = 1; i <= width; i += 1) xs.push(r.right - i + 0.5);  // each pixel of the lane at its middle
        if (!width) xs.push(r.right - 1);  // an overlay scrollbar: the feed's own edge
        const hits = xs.map((x) => document.elementFromPoint(x, top / 2));
        return { scrollbar: width, lane: getComputedStyle(feed).getPropertyValue('--chat-feed-lane').trim(),
            edge: hits.every((hit) => hit === feed), strip: hits.some((hit) => hit === bar),
            covered: hits.map((hit, i) => [xs[i], hit?.className]).filter((_, i) => hits[i] !== feed) }; };
    const drawn = lane();
    const wide = document.createElement('style');
    wide.textContent = ':is(#chat-messages, .chat-messages)::-webkit-scrollbar { width: 18px; }';
    document.head.append(wide);
    feed.style.overflowY = 'hidden'; void feed.offsetWidth; feed.style.overflowY = '';  // the engine redraws its lane
    window.dispatchEvent(new Event('resize'));
    for (let i = 0; i < 20 && getComputedStyle(feed).getPropertyValue('--chat-feed-lane').trim() !== `${feed.offsetWidth - feed.clientWidth}px`; i += 1) await frames();
    const widened = lane();
    wide.remove(); feed.style.overflowY = 'hidden'; void feed.offsetWidth; feed.style.overflowY = '';
    window.dispatchEvent(new Event('resize'));
    await frames();
    return { ...drawn, widened }; }"""
CATCHER = "getComputedStyle(document.querySelector('.chat-page-header'), '::after').content"


def test_the_spa_declares_and_reserves_only_the_measured_band(subscription_ui):
    ui = subscription_ui
    page = shell_page(ui, 1100)
    declared = page.evaluate("window.__shellMessages")
    assert [m["type"] for m in declared] == ["declare"]
    assert declared[0]["chrome"] == INTEGRATED
    assert (declared[0]["choice"], declared[0]["theme"]) == (
        page.locator("html").get_attribute("data-theme-choice"), page.locator("html").get_attribute("data-theme"))
    sidebar_top = page.evaluate("getComputedStyle(document.querySelector('#primary-sidebar .sidebar-head')).paddingTop")
    assert sidebar_top == "16px" and page.locator("html").get_attribute("data-window-chrome") is None

    apply(page)
    assert page.locator("html").get_attribute("data-window-chrome") == INTEGRATED
    assert box(page, '[data-nav-page="chat"]')["y"] >= TOP, "the first sidebar row starts below the band"
    restart = box(page, '[data-chat-command="restart"]')
    assert restart["y"] < TOP and clear_of_lights(restart), "the header stays level with the lights, beside them"
    capture(page, "window-chrome-integrated-wide")

    page.mouse.click(150, 3)  # the band above Find a project, the sidebar's first row
    page.mouse.click(restart["x"] + restart["width"] / 2, restart["y"] + restart["height"] / 2)
    page.mouse.click(150, TOP + 200)  # below the band: the page's own press
    page.mouse.dblclick(150, 3)
    assert drags(page) == ["drag", "drag", "double-click"]

    apply(page, top=0, start=0)  # full screen or the ordinary bar
    assert page.locator("html").get_attribute("data-window-chrome") is None
    assert page.evaluate("getComputedStyle(document.querySelector('#primary-sidebar .sidebar-head')).paddingTop") == "16px"
    page.mouse.click(150, 3)
    assert drags(page) == ["drag", "drag", "double-click"]


MID = 20  # the lights' centre one native run would report beside TOP (LIGHTS spans 18..34 in a sample; any inside the band)
LINE = """() => { const mid = (s) => { const r = document.querySelector(s).getBoundingClientRect(); return (r.top + r.bottom) / 2; };
    const top = (s) => document.querySelector(s).getBoundingClientRect().top;
    return { restart: mid('[data-chat-command="restart"]'), find: mid('#primary-sidebar .nav-projects-find'),
             add: mid('#nav-projects-add'), findLeft: document.querySelector('#primary-sidebar .nav-projects-find').getBoundingClientRect().left,
             card: top('.sidebar-head [data-nav-page="chat"]'), rail: top('.nav-rail .nav-row'),
             header: document.querySelector('.chat-page-header').getBoundingClientRect().height }; }"""


def test_the_header_line_stands_on_the_lights_centre_and_an_older_shell_keeps_the_band(subscription_ui):
    page = shell_page(subscription_ui, 1100)
    apply(page, mid=MID)
    page.wait_for_timeout(150)  # the head's measured card line (layout.js) follows the band a frame later
    line = page.evaluate(LINE)
    for name in ("restart", "find", "add"):
        assert line[name] == pytest.approx(MID, abs=0.6), (name, line)  # one line: the lights', the header's, the column's
    assert line["findLeft"] >= START, line  # the field starts past the lights
    assert line["header"] == pytest.approx(2 * MID, abs=0.6), line  # as much air under the line as above it
    assert line["card"] == pytest.approx(line["rail"], abs=0.6) and line["card"] >= 2 * MID, line
    page.mouse.click(150, 3)  # the empty band above Find a project: the window's handle
    card = box(page, '.sidebar-head [data-nav-page="chat"]')
    assert 2 * MID < card["y"] < TOP, card  # the page's column now starts inside the native bar
    below = (2 * MID + card["y"]) / 2  # the column's plain air between the find row and the card, under the row
    page.mouse.click(150, below)
    page.mouse.dblclick(150, below)
    assert drags(page) == ["drag"], "a press on the page under its row never drags or zooms the window"
    capture(page, "window-chrome-lights-line")
    apply(page, mid=MID - 4)  # the same band, the lights 4 px higher: the line follows them
    assert page.evaluate(LINE)["restart"] == pytest.approx(MID - 4, abs=0.6)
    apply(page, mid=10)  # a large Interface size: twice the centre is under a control, the row keeps a control's height
    line = page.evaluate(LINE)
    assert line["header"] == pytest.approx(30, abs=0.6) and line["restart"] == pytest.approx(15, abs=0.6), line
    between = page.evaluate("""() => { const h = document.querySelector('.chat-page-header');
        const a = h.querySelector('.app-page-title-block').getBoundingClientRect(), b = h.querySelector('.app-page-actions').getBoundingClientRect();
        return (a.right + b.left) / 2; }""")
    page.mouse.click(between, 25)  # the row's floor strip, between the header's groups, inside the native bar
    assert drags(page) == ["drag", "drag"], "the handle is the band the page renders, its floor included"

    apply(page)  # an older shell: no centre, the whole band is the row (today's line)
    line = page.evaluate(LINE)
    assert line["restart"] == pytest.approx(TOP / 2, abs=0.6) and line["find"] == pytest.approx(TOP / 2, abs=0.6), line
    assert line["header"] == pytest.approx(TOP, abs=0.6) and line["card"] >= TOP, line


def test_a_page_notice_follows_the_bar_the_lights_shrink_and_leaves_the_drawers_row_free(subscription_ui):
    """A kept notice stands --space-2 under the bar as the Mac window's lights size it, goes with its end when they
    leave, and in a narrow window's drawer stands under the first row, whose + takes a plain click."""
    page = shell_page(subscription_ui, 1100, history=history(["A saved reply in a room."]))
    apply(page, mid=MID)
    page.evaluate("""async () => { const { showToast } = await import('/static/modules/toast.js');
        showToast('A kept notice over the window, long enough to reach the end of the row under it', 'info', { ttl: 0 }); }""")
    page.locator("#toast-stack .toast").wait_for()
    seen = {}

    def under(name, bar):
        page.evaluate("""() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => {
            Promise.all(document.getAnimations().filter((a) => a.effect.getTiming().iterations !== Infinity)
                .map((a) => a.finished.catch(() => {}))).then(() => requestAnimationFrame(() => requestAnimationFrame(done))); })))""")
        rect = box(page, bar)
        seen[name] = {"end": rect["y"] + rect["height"], "notice": box(page, "#toast-stack .toast")["y"]}
        capture(page, f"window-chrome-notice-{name}")
        assert abs(seen[name]["notice"] - seen[name]["end"] - 8) <= 1, (name, seen)

    under("wide", ".chat-page-header")
    apply(page, top=0, start=0)
    under("no-lights", ".chat-page-header")
    assert seen["no-lights"]["end"] > seen["wide"]["end"] + 5, ("the case: the bar grew", seen)
    page.set_viewport_size({"width": 700, "height": 722})
    apply(page, mid=MID + 6)
    page.locator("#page-chat [data-mobile-nav-toggle]").click()
    under("drawer", "#primary-sidebar .nav-projects-header")
    page.locator("#nav-projects-add").click()
    page.locator("[data-np-name]").wait_for()
    assert page.locator("#toast-stack .toast").count() == 1
    record("window-chrome-notice", seen)


def test_a_narrow_window_stands_its_header_on_the_lights_line(subscription_ui):
    """The stack layout (a narrow window, or 800 pt at a larger Interface size) centres its 44px controls on the lights
    too; without a centre it keeps its 56px row centred at 28."""
    page = shell_page(subscription_ui, 700)
    apply(page, mid=MID + 6)
    mid = """() => { const r = document.querySelector('[data-chat-command="panic"]').getBoundingClientRect();
        return { panic: (r.top + r.bottom) / 2, header: document.querySelector('.chat-page-header').getBoundingClientRect().height }; }"""
    state = page.evaluate(mid)
    assert state["panic"] == pytest.approx(MID + 6, abs=0.6) and state["header"] == pytest.approx(2 * (MID + 6), abs=0.6), state
    apply(page, top=42, start=58, mid=16)  # 800 pt at 125 %: twice the centre is under the 44px controls
    assert page.evaluate(mid)["header"] == pytest.approx(44, abs=0.6)
    gap = page.evaluate("""() => { const h = document.querySelector('.chat-page-header');
        const a = h.querySelector('.app-page-title-block').getBoundingClientRect(), b = h.querySelector('.app-page-actions').getBoundingClientRect();
        return (a.right + b.left) / 2; }""")
    assert page.evaluate("([x, y]) => Boolean(document.elementFromPoint(x, y)?.closest('.chat-page-header'))", [gap, 36])
    page.mouse.click(gap, 36)  # inside the native bar and the header's row: the window's handle, not the transcript
    assert drags(page) == ["drag"]
    apply(page)
    assert page.evaluate(mid) == pytest.approx({"panic": 28, "header": 56}, abs=0.6)


def project_inset(page):
    """An open Project room's ordinary inset: 16px from its feed's scrollport, so the scrollbar lane the feed draws is
    added (none where scrollbars overlay; style.css "A wide room reads in one column")."""
    return 16 + page.evaluate("""() => { const feed = document.querySelector('#project-panel .chat-messages');
        return feed.offsetWidth - feed.clientWidth; }""")


@pytest.mark.parametrize("width,panel_width,sidebar_width",
                         [(1230, None, None), (1024, "650px", None), (800, None, "426px"), (1500, "1100px", "320px")],
                         ids=["clear", "partly-under", "fills-the-column", "sidebar-drag"])
def test_an_rtl_project_panel_clears_the_lights_only_where_it_reaches_them(subscription_ui, width, panel_width, sidebar_width):
    """In an RTL page the docked Project panel stands beside Main: at a wide window it keeps its own inset (no gap
    beside the lights it is far from); where it reaches the window's left edge its Close and Panic start past them."""
    page = shell_page(subscription_ui, width, 838)
    page.evaluate("document.documentElement.dir = 'rtl'")
    if width == 1500:
        page.locator("#primary-sidebar .resize-handle-right").wait_for()
    # With a mouse: a stored panel width that reaches part way under the lights, or a stored sidebar that leaves a
    # content column narrower than the panel, which then fills it to the window's edge.
    for name, value in (("--project-panel-width", panel_width), ("--sidebar-width", sidebar_width)):
        if value:
            page.evaluate("([n, v]) => document.documentElement.style.setProperty(n, v)", [name, value])
    apply(page)
    page.evaluate(OPEN_PANEL)
    page.wait_for_selector("#project-panel.open:not([hidden])")  # its status bar is empty, so not drawn (room_work.css)
    page.wait_for_function("""() => { const t = getComputedStyle(document.getElementById('project-panel')).transform;
        return t === 'none' || t === 'matrix(1, 0, 0, 1, 0, 0)'; }""")  # the panel's open transition has ended
    page.evaluate("document.documentElement.dir = 'rtl'")  # again: the app may have re-applied its language's direction
    page.wait_for_timeout(150)
    assert page.evaluate("document.documentElement.dir") == "rtl"
    panel = box(page, "#project-panel")
    close, panic = box(page, "#project-panel-close"), box(page, "#project-panel .project-panel-bar [data-chat-command='panic']")
    facts = page.evaluate("""() => ({ dir: document.documentElement.dir, layout: document.documentElement.dataset.layout,
        side: document.getElementById('primary-sidebar').getBoundingClientRect().toJSON(),
        pad: getComputedStyle(document.querySelector('.project-panel-bar')).paddingLeft,
        border: parseFloat(getComputedStyle(document.getElementById('project-panel')).borderLeftWidth),
        bardir: getComputedStyle(document.querySelector('.project-panel-bar')).direction })""")
    assert clear_of_lights(close) and clear_of_lights(panic), (panel, close, panic, facts)
    if panel["x"] >= START + 12:  # the panel's own edge already clears the lights: the room's ordinary 16px inset
        inner = close["x"] - panel["x"] - facts["border"]  # from the panel's inner edge, where its bar's padding starts
        assert inner == pytest.approx(project_inset(page), abs=0.5), (panel, close, facts)
    else:
        assert close["x"] >= START, (panel, close)
    assert (width == 1230) == (panel["x"] >= START + 12), (panel, box(page, "#primary-sidebar"))
    if width == 1024:
        assert 0 < panel["x"] < START + 12, panel  # partly under the lights
    if width == 800:
        assert panel["x"] <= 1, panel  # at the window's edge
    if width == 1500:
        # During capture the panel moves with the sidebar, but the preference still has its old value.
        assert 0 < panel["x"] < START + 12, panel
        handle = page.locator("#primary-sidebar .resize-handle-right")

        def pointer(kind, delta=0):
            handle.dispatch_event(f"pointer{kind}", {
                "pointerId": 1, "pointerType": "mouse", "clientX": 500 + delta,
            })

        stored = "document.documentElement.style.getPropertyValue('--sidebar-width')"
        pointer("down")
        try:
            for delta in (20, 65):  # first partway under the lights, then all the way to the edge
                pointer("move", delta)
                page.wait_for_function("""w => Math.abs(
                    document.getElementById('primary-sidebar').getBoundingClientRect().width - w
                ) < 0.5""", arg=facts["side"]["width"] + delta)
                assert page.evaluate(stored) == sidebar_width
                held = box(page, "#project-panel")
                assert held["x"] == pytest.approx(max(0, panel["x"] - delta), abs=0.5), held
                assert box(page, "#project-panel-close")["x"] == pytest.approx(close["x"], abs=0.5)
                assert clear_of_lights(box(page, "#project-panel .project-panel-bar [data-chat-command='panic']"))
        finally:
            pointer("up", 65)
        assert page.evaluate(stored) == "385px"
        assert box(page, "#project-panel-close")["x"] == pytest.approx(close["x"], abs=0.5)
        bar = page.locator("#project-panel .project-panel-bar")
        assert not bar.evaluate("el => el.style.getPropertyValue('--sidebar-drag-width')")


# A wide room's column with the lights on its left (DESIGN "A wide room reads in one column"; owner 27.11: "one width
# for the conversation", variant A; 29.11: margins at the sides, the dialogue in the centre): both voices, each long
# enough to reach its edge.
COLUMN_HISTORY = {"profile_scope": PREVIEW_SCOPE, "progress": [], "messages": [row for i in range(6) for row in (
    {"role": "user", "text": f"Question {i}: " + "an owner's line long enough to fill its bubble to the cap " * 4,
     "ts": f"2026-11-29T10:{i:02}:00Z"},
    {"role": "assistant", "text": f"Answer {i}. " + "A passage of reading that runs on past a single line. " * 9,
     "ts": f"2026-11-29T10:{i:02}:30Z"})]}
COLUMN_FACTS = """() => { const b = (s) => document.querySelector(s).getBoundingClientRect();
    const bar = getComputedStyle(document.querySelector('.chat-page-header'));
    const rows = (v) => [...document.querySelectorAll(`#chat-messages .chat-bubble.${v}`)].map((n) => n.getBoundingClientRect());
    return { pad: [parseFloat(bar.paddingLeft), parseFloat(bar.paddingRight)], dir: bar.direction,
             field: [b('#chat-input-area .chat-field').left, b('#chat-input-area .chat-field').right],
             owner: Math.min(...rows('user').map((r) => r.left)), ouroboros: Math.max(...rows('assistant').map((r) => r.right)),
             layout: document.documentElement.dataset.layout }; }"""


def test_a_wide_rtl_room_keeps_one_column_past_the_lights_and_a_narrow_one_its_clearance(subscription_ui):
    """Mirrored, a wide room's capsules stand at its edges, the left ones just past the lights, while the
    owner's message ends at the column's left edge and Ouroboros starts at its right; the work list hangs from the
    status capsule on the right, a reading column wide. A narrow window still starts the bar past the lights, the
    room's inset on its other side."""
    page = shell_page(subscription_ui, 1800, 900, history=COLUMN_HISTORY)
    page.wait_for_selector("#chat-messages .chat-bubble.assistant")
    page.evaluate("document.documentElement.dir = 'rtl'")
    apply(page)
    page.wait_for_timeout(300)
    page.evaluate("document.documentElement.dir = 'rtl'")  # again: the app may have re-applied its language's direction
    page.wait_for_timeout(150)
    wide = page.evaluate(COLUMN_FACTS)
    assert wide["dir"] == "rtl" and wide["layout"] == "docked", wide
    assert wide["pad"] == pytest.approx([START + 12, 16], abs=0.5), ("the lights' clearance, the room's inset", wide)
    assert wide["owner"] == pytest.approx(wide["field"][0], abs=1), ("the owner's message ends at the column's edge", wide)
    assert wide["ouroboros"] == pytest.approx(wide["field"][1], abs=1), ("Ouroboros starts at the column's start", wide)
    # The search sheet stands at the column's trailing edge, its left one right to left, as the page's notices stand
    # at the inline end: they stand below it while they would cross it (toast.js), so neither covers the other.
    page.evaluate("async () => { const {showToast} = await import('/static/modules/toast.js'); showToast('A notice', 'info', {ttl: 0}); }")
    page.keyboard.press("ControlOrMeta+f")
    page.wait_for_selector("#page-chat .chat-find:not([hidden])")
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")  # the stack's place
    sheet, notice = box(page, "#page-chat .chat-find"), box(page, "#toast-stack")  # the whole stack takes presses
    assert sheet["x"] == pytest.approx(wide["field"][0], abs=1), ("the sheet ends at the column's trailing edge", sheet, wide)
    assert (sheet["x"] >= notice["x"] + notice["width"] or notice["x"] >= sheet["x"] + sheet["width"]
            or sheet["y"] >= notice["y"] + notice["height"] or notice["y"] >= sheet["y"] + sheet["height"]), (sheet, notice)
    page.keyboard.press("Escape")
    capture(page, "window-chrome-rtl-column")
    page.locator("#page-chat .rw-trigger").click()
    page.wait_for_function("""() => { const s = document.querySelector('#page-chat .rw-shade:not(.cx-shade)');
        return Boolean(s) && !s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""")
    shade = box(page, "#page-chat .rw-shade:not(.cx-shade)")
    status = box(page, "#page-chat .chat-page-header .app-page-title-row")
    assert shade["x"] + shade["width"] == pytest.approx(status["x"] + status["width"], abs=1.5), (shade, status)
    assert shade["width"] == pytest.approx(960, abs=1.5), ("a reading column wide", shade)
    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 600, "height": 722})
    page.wait_for_function("document.documentElement.dataset.layout === 'stack'")
    page.wait_for_timeout(300)
    narrow = page.evaluate(COLUMN_FACTS)
    assert narrow["pad"][0] >= START + 12 and narrow["pad"][1] == pytest.approx(12, abs=0.5), ("past the lights", narrow)


ROW = """() => { const b = (s) => document.querySelector(s).getBoundingClientRect();
    const f = b('#primary-sidebar .nav-projects-find'), a = b('#nav-projects-add'), m = b('.sidebar-head [data-nav-page="chat"]');
    const rail = b('.nav-rail .nav-rail-sections .nav-row');
    return { findTop: f.top, findLeft: f.left, findWidth: f.width, addTop: a.top, addRight: a.right, cardLeft: m.left,
             cardTop: m.top, cardRight: m.right, railTop: rail.top }; }"""


def test_the_search_wraps_under_the_lights_when_its_row_cannot_hold_a_usable_field(subscription_ui):
    """At a small Interface size a minimum-width column cannot hold a usable field beside the lights: the field and +
    wrap together under the lights' row at the column's full width; a roomy row keeps them on the lights' line."""
    page = shell_page(subscription_ui, 1100)
    page.evaluate("document.getElementById('primary-sidebar').style.setProperty('--drag-width', '270px')")
    apply(page, top=104, start=126, mid=40)  # 50 %: the native numbers in CSS px are large
    page.wait_for_timeout(150)  # the head's measured card line (layout.js) after the band arrived
    row = page.evaluate(ROW)
    assert row["findTop"] >= 80 and row["addTop"] == pytest.approx(row["findTop"], abs=0.5), row  # under the 80 px row
    assert row["findLeft"] == pytest.approx(row["cardLeft"], abs=0.5) and row["cardTop"] > row["findTop"], row
    # The field and + take the column's whole width there, and the rail's first place stands beside Main, not the field.
    assert row["addRight"] == pytest.approx(row["cardRight"], abs=0.5) and row["findWidth"] >= row["cardRight"] - row["cardLeft"] - 48, row
    assert row["railTop"] == pytest.approx(row["cardTop"], abs=0.5), row
    apply(page, mid=MID)  # 100 %: room beside the lights
    page.wait_for_timeout(150)
    row = page.evaluate(ROW)
    assert row["findTop"] < 2 * MID and row["findLeft"] >= START and row["findWidth"] >= 160, row
    assert row["railTop"] == pytest.approx(row["cardTop"], abs=0.5), row


def test_the_search_capsule_is_a_text_target_and_the_band_beside_it_drags(subscription_ui):
    """Find a project stands in the title band: its glyph, its padding and its words are the field's (a press focuses
    the words, a double press never zooms the window); the empty band beside the lights stays the window's handle."""
    page = shell_page(subscription_ui, 1100)
    apply(page, mid=MID)
    capsule = box(page, "#primary-sidebar .nav-projects-find")
    glyph = box(page, "#primary-sidebar .nav-find-glyph")
    words = box(page, "#primary-sidebar .nav-find-input")
    middle = capsule["y"] + capsule["height"] / 2
    for x in (glyph["x"] + glyph["width"] / 2, capsule["x"] + 2, words["x"] + 20):
        page.evaluate("document.activeElement?.blur()")
        page.mouse.click(x, middle)
        assert page.evaluate("document.activeElement?.classList.contains('nav-find-input')"), x
        page.mouse.dblclick(x, middle)
    assert drags(page) == [], "no part of the capsule is the window's handle"
    page.mouse.click(150, 3)  # the empty band above it
    page.mouse.dblclick(150, 3)
    assert drags(page) == ["drag", "drag", "double-click"]


def test_narrow_layouts_start_past_the_traffic_lights(subscription_ui):
    ui = subscription_ui
    page = shell_page(ui, 600)  # the drawer layout
    apply(page)
    # A room's ☰ is its composer's first control, far below the band; the header's first item, the title, starts
    # past the lights.
    toggle = box(page, "#page-chat .chat-toolbar-row .mobile-nav-toggle")
    assert toggle and toggle["y"] >= TOP
    title = box(page, ".chat-page-header .app-page-title")
    assert title and clear_of_lights(title) and title["x"] >= START
    capture(page, "window-chrome-integrated-drawer")
    # Read on an open room: a hidden panel's inset is still the room's formula, not a length (its width is unknown).
    page.evaluate(OPEN_PANEL)
    page.wait_for_selector("#project-panel.open:not([hidden])")
    bar = page.evaluate("getComputedStyle(document.querySelector('.project-panel-bar')).paddingLeft")
    assert float(bar.removesuffix("px")) >= START, "a full-width project panel starts past the lights too"

    wide = shell_page(ui, 1360)
    apply(wide)
    wide.evaluate(OPEN_PANEL)
    wide.wait_for_function("""() => { const p = document.getElementById('project-panel'), t = getComputedStyle(p).transform;
        return p.classList.contains('open') && !p.hidden && (t === 'none' || t === 'matrix(1, 0, 0, 1, 0, 0)'); }""")
    bar = wide.evaluate("getComputedStyle(document.querySelector('.project-panel-bar')).paddingLeft")
    assert float(bar.removesuffix("px")) == pytest.approx(project_inset(wide), abs=0.5), \
        "a panel docked right keeps the room's ordinary inset"


def test_a_browser_without_the_shell_reserves_nothing(subscription_ui):
    page = subscription_ui["new_page"](viewport={"width": 1100, "height": 722})
    page.goto(subscription_ui["url"])
    page.wait_for_selector("#chat-input")
    assert page.locator("html").get_attribute("data-window-chrome") is None
    assert page.evaluate("getComputedStyle(document.querySelector('#primary-sidebar .sidebar-head')).paddingTop") == "16px"
    assert page.evaluate("window.__shellMessages") is None


def test_onboarding_keeps_a_draggable_band_and_the_frame_inside_the_window(subscription_ui):
    """The real overlay owns its frame geometry; the frame's content need not know the native shell."""
    page = shell_page(subscription_ui, 900, 600)
    page.route("**/api/onboarding", lambda route: route.fulfill(status=200, body="setup required"))
    page.route("**/onboarding", lambda route: route.fulfill(
        status=200, content_type="text/html", body='<button id="first">Appearance</button>'))
    page.evaluate("async () => { const m = await import('/static/modules/onboarding_overlay.js'); "
                  "window.__disposeSetup = await m.initOnboardingOverlay(); }")
    page.wait_for_selector(".onboarding-frame")
    apply(page)
    frame = box(page, ".onboarding-frame")
    assert frame["y"] == TOP
    assert frame["y"] + frame["height"] <= 600
    assert box(page, ".onboarding-overlay")["y"] == 0, "setup still blocks the entire underlying UI"
    page.mouse.click(150, TOP / 2)
    assert drags(page) == ["drag"], "the reserved strip is the main document, not the iframe"
    page.frame_locator(".onboarding-frame").locator("#first").focus()
    assert page.frame_locator(".onboarding-frame").locator("#first").evaluate("el => el === document.activeElement")
    apply(page, top=0, start=0)
    assert box(page, ".onboarding-frame")["y"] == 0, "full screen and ordinary chrome need no reserve"
    page.evaluate("window.__disposeSetup()")


def test_the_document_readers_name_in_the_band_stays_selectable_text(subscription_ui):
    """In the smallest window the reader's name lies in the band. It is the document's text, selectable
    as everywhere in the reader (DESIGN "Document reading"), so a press on it selects; the head's empty
    padding beside it is still the title bar's."""
    page = shell_page(subscription_ui, 800, 500)
    apply(page)
    name = "delivery-notes-for-the-owner.txt"
    page.evaluate(OPEN_READER, name)
    page.wait_for_selector("dialog.document-reader[open] .document-reader-source")
    title, head = box(page, ".document-reader-title"), box(page, ".document-reader-head")
    y = title["y"] + title["height"] / 2
    assert y < TOP and head["y"] + 4 < TOP, "the name and the head's top edge lie in the band at this window size"
    assert page.locator("html").get_attribute("data-window-chrome") == INTEGRATED

    page.mouse.click(head["x"] + 8, head["y"] + 4)  # the head's own padding, an empty part of the band
    assert drags(page) == ["drag"], "the band is the title bar over the reader too"
    page.mouse.move(title["x"] + 1, y)
    page.mouse.down()
    page.mouse.move(title["x"] + 90, y, steps=5)
    page.mouse.up()
    selected = page.evaluate("String(getSelection())")
    assert selected and selected in name, f"pressing the name selects it, as without the shell; posted {drags(page)}"
    page.mouse.dblclick(title["x"] + 20, y)
    selected_word = page.evaluate("String(getSelection())")
    assert selected_word and selected_word in name
    assert drags(page) == ["drag"], "the name is neither a window drag nor the title-bar double-click"
    assert page.locator(".document-reader-title").evaluate("el => getComputedStyle(el).cursor") == "text"
    capture(page, "window-chrome-800x500-document-reader")
    record("window-chrome-800x500-document-reader", {"title": title, "head": head, "selected": selected})
    page.evaluate("window.__reader.destroy()")


@pytest.mark.parametrize("width", [800, 900, 980, 981])
def test_from_the_minimum_window_width_every_top_control_clears_the_lights(subscription_ui, width):
    """The window is never narrower than 800 pt: up to 980 px the sidebar stays a column (the drawer is a
    640 px layout; 980 px only hides its resize handle), and at 900 px and below a project panel covers the
    whole window. In each, nothing the owner can press sits under the traffic lights, and the baseline
    without a shell shows why the sidebar reserve exists."""
    ui = subscription_ui
    plain = ui["new_page"](viewport={"width": width, "height": 600})
    plain.goto(ui["url"])
    plain.wait_for_selector("#chat-input")
    baseline = plain.evaluate(LAYOUT)
    assert baseline["sidebar_position"] != "fixed" and baseline["drawer_toggle"] == "none", "no drawer at this width"
    assert baseline["sidebar_padding_top"] == "16px"
    assert not clear_of_lights(baseline["first_row"]), "without the allowance the first row would sit under the lights"

    page = shell_page(ui, width, 600)
    apply(page)
    integrated = page.evaluate(LAYOUT)
    assert integrated["sidebar_position"] == baseline["sidebar_position"] and integrated["drawer_toggle"] == "none"
    # Find a project stands in the band past the lights (owner 27.11); the card starts under the band (no centre here).
    assert integrated["card_top"] >= TOP and integrated["first_row"]["y"] < TOP
    assert clear_of_lights(integrated["first_row"])
    blocked = [c for c in page.evaluate(CONTROLS) if not clear_of_lights(c)]
    assert blocked == []
    page.evaluate(OPEN_PANEL)
    page.wait_for_selector("#project-panel.open:not([hidden])")  # its status bar is empty, so not drawn (room_work.css)
    page.wait_for_timeout(400)  # the panel's open transition
    panel = page.evaluate("() => ({ left: document.getElementById('project-panel').getBoundingClientRect().x })")
    with_panel = [c for c in page.evaluate(CONTROLS) if not clear_of_lights(c)]
    assert with_panel == []
    assert clear_of_lights(box(page, "#project-panel-title")), "the panel's title starts past the lights too"
    capture(page, f"window-chrome-{width}-project-panel")
    record(f"window-chrome-width-{width}", {"baseline": baseline, "integrated": integrated, "panel_left": panel["left"],
                                             "controls_in_band": [c for c in page.evaluate(CONTROLS) if c["y"] < TOP]})


@pytest.mark.parametrize("width", [800, 1100, 1440])
@pytest.mark.parametrize("room", ["main", "project"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_band_presses_over_a_scrolled_transcript_are_the_title_bars(request, monkeypatch, tmp_path, width, room, engine):
    """A room opens at its newest message, so older rows lie under its header, which paints over them; its strip takes
    a press between its groups. In the band such a press must still be the title bar's: it drags and a
    double-click is the window's, and the link or button hidden under the header gets neither. The header's
    controls, the transcript below the band and the feed's scrollbar keep their presses; without the band
    (full screen, the ordinary bar) the header is as in a browser again."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    ui = request.getfixturevalue("subscription_ui")
    project = seed_history(tmp_path, project_id="window-chrome" if room == "project" else "")
    feed = "#project-panel .chat-messages" if room == "project" else "#chat-messages"
    header = ".project-panel-bar" if room == "project" else ".chat-page-header"

    def script(source):
        if room == "main":
            return source
        return (source.replace("document.getElementById('chat-messages')", "document.querySelector('#project-panel .chat-messages')")
                .replace("document.getElementById('chat-input-area')", "document.querySelector('#project-panel .chat-input-area')")
                .replace("#chat-messages", "#project-panel .chat-messages").replace(".chat-page-header", ".project-panel-bar"))

    name = f"window-chrome-{width}-{room}-{engine}"
    page = ui["new_page"](viewport={"width": width, "height": 722})
    serve_chat_history(page, tmp_path, scope=PREVIEW_SCOPE)
    serve_room(page, project)
    page.add_init_script(PORT)
    page.add_init_script(DOCUMENT_SCRIPT)
    page.goto(ui["url"])
    if room == "project":
        page.wait_for_selector("#chat-input")
        page.evaluate(OPEN_PANEL)
        page.wait_for_selector("#project-panel.open .rw-trigger")
        page.wait_for_timeout(400)
    page.wait_for_selector(f'{feed} a[href="https://example.com/report-39"]')
    page.wait_for_function(script("() => { const f = document.getElementById('chat-messages');"
                                  " return f.scrollTop > 0 && f.scrollHeight - f.clientHeight - f.scrollTop < 2; }"))
    page.evaluate(script(TRANSCRIPT_CLICKS))
    apply(page)
    facts = {"reached": page.evaluate(script(BAND_REACH), [TOP, GUTTER]), "catcher": page.evaluate(script(CATCHER))}
    hidden = page.evaluate(script(UNDER_BAND), 2)  # the band's top strip, above every header group
    capture(page, f"{name}-row-under-the-band")
    point = page.evaluate(script(POINT), hidden)
    page.mouse.click(point["x"], point["y"])
    facts["press"] = {"drags": drags(page), "clicks": page.evaluate("window.__transcriptClicks")}
    page.mouse.dblclick(point["x"], point["y"])
    facts["double"] = {"drags": drags(page), "clicks": page.evaluate("window.__transcriptClicks")}
    facts["header"] = page.evaluate(script(HEADER_CONTROLS))
    # Panic stands in every room's bar and takes a press there (a trial: nothing is stopped).
    page.locator(f'{header} [data-chat-command="panic"]').click(trial=True)
    if room == "project":
        page.locator("#project-panel-close").click(trial=True)
    facts["gutter"] = page.evaluate(script(GUTTER_FACTS), TOP)
    below = page.evaluate(script(BELOW_BAND))
    target = page.evaluate(script(POINT), below)
    page.mouse.click(target["x"], target["y"])
    facts["below"] = {"drags": drags(page), "clicks": page.evaluate("window.__transcriptClicks")}
    if room == "project":
        # Falsifier: removing only the new hit shield must expose a transcript target in the band.
        unshield = page.add_style_tag(content='.project-panel-bar::after { content: none !important; }')
        facts["unshielded"] = page.evaluate(script(BAND_REACH), [TOP, GUTTER])
        unshield.evaluate("el => el.remove()")
        assert facts["unshielded"], "the regression scene must contain transcript targets under the Project band"
    apply(page, top=0, start=0)
    facts["released"] = page.evaluate(script(CATCHER))
    record(f"{name}-band-over-transcript", {"hidden": hidden, "point": point, "below": below, **facts})

    reached = facts["reached"]
    assert not reached, f"{len(reached)} band points reach the transcript under the header, e.g. {reached[:4]}"
    assert facts["press"] == {"drags": ["drag"], "clicks": []}, f"a band press over the hidden {hidden}"
    assert facts["double"] == {"drags": ["drag", "drag", "double-click"], "clicks": []}
    assert all(control["own"] for control in facts["header"]), facts["header"]
    assert facts["gutter"]["edge"] and not facts["gutter"]["widened"]["strip"], facts["gutter"]
    assert facts["below"] == {"drags": ["drag", "drag", "double-click"], "clicks": [below]}
    # Without the band the bar keeps its strip across its capsule row, as in a browser (DESIGN "A room's edges").
    assert facts["catcher"] not in ("none", "normal") and facts["released"] not in ("none", "normal")
