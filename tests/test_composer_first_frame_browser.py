"""Before-paint fitting in the real SPA, including the first mount without state.

A read-only row observer is installed by a DOM observer after the actual controls mount.
Its initial/resize deliveries occur after the product's docking-box callback in the same
render update. This is deliberately not a read in the resize event or its first rAF:
those precede ResizeObserver and would reject a fit that is ready before paint.
For a text change inside rAF, the following frame samples the preceding painted state.
The ordinary capsule suite independently covers opening/closing, gestures and RTL.
Main pressed again after the window narrowed behind Settings is judged on its first delivery too: through the phone
drawer, and as one press at a docked 320 px (a wide saved sidebar), where a capsule closed in the hidden Main and a
long start status are judged as well.
"""
from __future__ import annotations

import json
import re

import pytest

from tests._shell_navigation import open_nav, rest
from tests.test_composer_capsules_browser import LONG_VALUES, _observe_context, _record, _sent
from tests.test_effort_range_browser import _launch, _open_chat, _shot
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401

pytestmark = [pytest.mark.ui_browser]

PROBE = """() => {
    const seen = new WeakSet(), rows = [], observers = [];
    window.__composerPaint = { samples: [], errors: [], phase: 'mount' };
    const probe = window.__composerPaint;
    window.addEventListener('error', e => probe.errors.push(String(e.message)));
    // `source`: 'ro', a delivery of the row's own observer, before paint; 'final', a read after the phase's frames.
    probe.sample = (row, source) => {
        const r = row.getBoundingClientRect();
        if (!(r.width > 0 && r.height > 0)) return;
        // Latest stands outside the flow, in the reserved end pad or above the phone's line.
        const kids = [...row.children].filter(n => n.getBoundingClientRect().width > 0 && getComputedStyle(n).display !== 'none'
            && !n.matches('.chat-scroll-bottom-btn'));
        if (!kids.length) return;
        const boxes = kids.map(n => n.getBoundingClientRect()), css = getComputedStyle(row);
        const line = Math.max(...boxes.map(b => b.height)) +
            ['paddingTop', 'paddingBottom', 'borderTopWidth', 'borderBottomWidth'].reduce((sum, key) => sum + parseFloat(css[key]), 0);
        probe.samples.push({
            phase: probe.phase, source, room: row.closest('#page-chat, .chat-instance-panel')?.id,
            width: r.width, height: r.height, line,
            oneLine: Math.max(...boxes.map(b => b.top)) - Math.min(...boxes.map(b => b.top)) < 2,
            contained: boxes.every(b => b.left >= r.left + parseFloat(css.paddingLeft) - 1 && b.right <= r.right - parseFloat(css.paddingRight) + 1),
            compact: row.dataset.ownerCompact || '', solo: row.dataset.ownerSolo || '',
            // The feed's lane the row inherits (chat.js updateMessagesPadding) and the cap its values were given.
            lane: css.getPropertyValue('--chat-feed-lane').trim(), cap: row.style.getPropertyValue('--capsule-value-cap'),
            known: row.querySelector('.chat-effort-range')?.dataset.known,
            names: [...row.querySelectorAll('.chat-capsule-name')].map(n => n.getBoundingClientRect().width > 0),
        });
    };
    probe.sampleAll = () => rows.filter(r => r.isConnected).forEach(row => probe.sample(row, 'final'));
    const mount = new MutationObserver(() => {
        for (const row of document.querySelectorAll('.chat-toolbar-row')) {
            if (seen.has(row) || row.querySelectorAll('.chat-capsule').length !== 4) continue;  // Model, Subagents, Context, Effort
            seen.add(row); rows.push(row);
            const observer = new ResizeObserver(() => probe.sample(row, 'ro'));
            observer.observe(row); observers.push(observer);
        }
    });
    mount.observe(document, { childList: true, subtree: true });
    probe.stop = () => { mount.disconnect(); observers.forEach(o => o.disconnect()); };
}"""


def _frames(page, count=4):
    page.evaluate("""count => new Promise(resolve => {
        const step = () => { if (--count <= 0) resolve(); else requestAnimationFrame(step); };
        requestAnimationFrame(step);
    })""", count)


def _phase(page, name):
    _frames(page)
    page.evaluate("name => { __composerPaint.phase = name; __composerPaint.samples = []; }", name)


def _problems(page, room, *, names=None, observed=False, record=None):
    """The phase just run, judged on every delivery of ``room``'s row observer and on its final read: what is wrong with
    it, and its rows. Its samples go into ``record`` (keyed by phase) before anything is judged, so a failure keeps
    them. ``observed``: a phase whose row certainly changes must be reported by that observer, not by the final read."""
    _frames(page)
    page.evaluate("__composerPaint.sampleAll()")
    phase, facts, errors = page.evaluate("[__composerPaint.phase, __composerPaint.samples, __composerPaint.errors]")
    rows = [row for row in facts if row["room"] == room]
    if record is not None:
        record[phase] = {"rows": rows, "errors": errors}
    if not rows:
        return [{"phase": phase, "problem": f"no sample of {room}'s row", "rooms": sorted({row["room"] or "" for row in facts})}], rows
    problems = []
    if observed and not any(row["source"] == "ro" for row in rows):
        problems.append({"phase": phase, "problem": "no observer delivery, only the final read", "final": rows[-1]})
    bad = [row for row in rows if not (row["oneLine"] and row["contained"] and row["height"] <= row["line"] + 1)]
    if bad:
        problems.append({"phase": phase, "problem": "a row that does not fit", "first": bad[0], "count": len(bad), "of": len(rows)})
    if names is not None and any(row["names"] != [names] * 4 for row in rows):
        problems.append({"phase": phase, "problem": f"names other than {names}", "rows": rows})
    if errors:
        problems.append({"phase": phase, "problem": "window errors", "errors": errors})
    return problems, rows


def _assert_phase(page, room, *, names=None, observed=False, record=None):
    """The phase's problems (``_problems``) as one readable message, a string pytest never shortens."""
    problems, rows = _problems(page, room, names=names, observed=observed, record=record)
    assert not problems, json.dumps(problems)
    return rows


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("width", [340, 360])
def test_initial_visible_mount_fits_before_state(direct_server_with_data, engine, width, tmp_path):  # noqa: F811
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": width, "height": 900}, reduced_motion="reduce")
        try:
            page.add_init_script(f"({PROBE})()")
            # An unavailable state is supported: layout must not depend on the polling answer.
            page.route("**/api/state", lambda route: route.fulfill(status=503, json={"error": "test state unavailable"}))
            page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
            page.wait_for_function("__composerPaint.samples.some(s => s.room === 'page-chat')")
            samples = _assert_phase(page, "page-chat")
            _record(tmp_path, f"first-mount-{engine}-{width}", samples)
            _shot(page, tmp_path, f"first-mount-{engine}-{width}")
            assert samples[0]["known"] == "false", "the control must be observed before state arrives"
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("motion", ["reduce", "no-preference"])
def test_width_show_and_translation_do_not_wait_a_painted_frame(direct_server_with_data, engine, motion, tmp_path):  # noqa: F811
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1440, "height": 900}, reduced_motion=motion)
        facts = {}
        try:
            page.add_init_script(f"({PROBE})()")
            # The chosen dictionary is also the gateway's answer: a reconnect must not restore
            # the fixture's English default over a manually applied translated snapshot.
            language = {"payload": {"language": "en", "english": True, "entries": {}, "revision": 0}}
            page.route("**/api/ui/i18n", lambda route: route.fulfill(json=language["payload"]))
            page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))
            _observe_context(page, [_sent("max")])  # Context's closed word is an observed mode; this one agrees with Max
            _open_chat(page, direct_server_with_data["url"], width=1440)
            for width in (360, 600, 340, 1440):
                _phase(page, f"viewport-{width}")
                page.set_viewport_size({"width": width, "height": 900})
                facts[f"viewport-{width}"] = _assert_phase(page, "page-chat")
            # Main's real docking page is hidden on navigation. Change its allocated width while hidden,
            # then show it within rAF: the next frame must already show the fitted closed controls.
            page.evaluate("document.querySelector('#page-chat').classList.remove('active')")
            _frames(page)
            page.set_viewport_size({"width": 340, "height": 900})
            _phase(page, "show-narrow")
            page.evaluate("""() => new Promise(resolve => requestAnimationFrame(() => {
                document.querySelector('#page-chat').classList.add('active'); requestAnimationFrame(resolve);
            }))""")
            facts["show-narrow"] = _assert_phase(page, "page-chat")
            _phase(page, "translated")
            language["payload"] = LONG_VALUES["ltr"][0]
            page.evaluate("""async payload => {
                const {setLanguage} = await import('/static/modules/i18n.js');
                await new Promise(resolve => requestAnimationFrame(async () => {
                    await setLanguage(payload.language, payload);
                    requestAnimationFrame(() => { __composerPaint.sampleAll(); resolve(); });
                }));
            }""", LONG_VALUES["ltr"][0])
            facts["translated"] = _assert_phase(page, "page-chat")
            _shot(page, tmp_path, f"first-frame-translated-{engine}-{motion}")
            assert page.locator('#page-chat .chat-context-mode .chat-capsule-value').inner_text() == LONG_VALUES["ltr"][1]
        finally:
            _record(tmp_path, f"first-frame-paths-{engine}-{motion}", facts)
            browser.close()


# A long step of the real `Starting…` badge (host_starting_status.js START_STEPS).
STARTING_STEP = "releasing finished work folders"
CONTEXT = "#page-chat .chat-context-mode"

# Main's bar as the observer of its size sees it. `status` is the status control's real badge in that same delivery: its
# word, the `data-step` its ::after paints, its scroll overflow, and where its text stands against its own box (a Range
# is not clipped by the badge's overflow). Only the first nonzero delivery and the last read are kept.
HEADER_WATCH = """root => {
    const bar = root.querySelector('.chat-page-header');
    const moves = [bar.querySelector('[data-chat-command="restart"]'), bar.querySelector('.chat-budget-pill')];
    const panic = bar.querySelector('[data-chat-command="panic"]');
    const heights = [];
    let first = null;
    const status = () => {
        const trigger = root.querySelector('.rw-trigger'), badge = trigger?.querySelector('.status-badge');
        if (!badge) return null;
        const box = badge.getBoundingClientRect(), range = document.createRange();
        const shown = getComputedStyle(badge).display !== 'none' && box.width > 0;
        range.selectNodeContents(badge);
        const text = range.getBoundingClientRect();
        return { text: badge.textContent, step: badge.dataset.step || '', stepOff: trigger.dataset.step === 'off',
            wordOff: trigger.dataset.word === 'off', after: getComputedStyle(badge, '::after').content, shown,
            width: box.width, spill: shown ? badge.scrollWidth - badge.clientWidth : 0,
            overshoot: shown && text.width ? text.right - box.right : 0,
            title: trigger.getAttribute('title') || '', control: trigger.getBoundingClientRect().width,
            bar: bar.getBoundingClientRect().width };
    };
    const watch = new ResizeObserver(([entry]) => {
        if (!entry.contentRect.height) return;
        heights.push(entry.contentRect.height);
        if (heights.length === 1) first = status();
    });
    window.__watchHeader = () => watch.observe(bar);
    window.__readStatus = status;
    window.__readHeader = () => {
        watch.disconnect();
        return { heights, moved: moves.every(n => n?.closest('.rw-extras')),
            panic: bar.contains(panic) && panic.getBoundingClientRect().width > 0,
            status: { first, last: status() } };
    };
}"""


def _status_problems(phase, status, step):
    """Drop the step or word whole rather than clipping it, retaining the title at both reads."""
    if not (status["first"] and status["last"]):
        return [{"phase": phase, "problem": "no status badge in the header", "status": status}]
    problems = []
    for read in ("first", "last"):
        seen = status[read]
        if seen["control"] <= 0 or seen["step"] != step or seen["shown"] == seen["wordOff"]:
            problems.append({"phase": phase, "problem": f"missing status at the {read} read", "status": seen})
        if seen["shown"] and (seen["spill"] > 1 or seen["overshoot"] > 1):
            problems.append({"phase": phase, "problem": f"status text outside its box at the {read} read", "status": seen})
        if "Starting…" not in seen["title"] or step not in seen["title"]:
            problems.append({"phase": phase, "problem": f"status title shortened at the {read} read", "status": seen})
    return problems


def _settings_narrow_main(page, phase, facts, *, known, width=340, layout="stack", leave=None, ready=None, step=None):
    """Narrow the window behind Settings and return to Main. Sample both bars before paint.

    By default Settings is pressed and Main returned to through the real nav row (the phone drawer at 340 px). ``leave``
    leaves Main another way, ``ready`` runs once Main is hidden and narrow, ``step`` also judges the status badge that
    names that long start step, and ``known=None`` leaves what the room has read unjudged."""
    from playwright.sync_api import expect

    main = page.locator("#page-chat")
    expect(main).to_be_visible()
    # Keep the actual nodes: it is their placement that changes, not which buttons are mounted.
    main.evaluate(HEADER_WATCH)
    if leave:
        leave()
    else:
        open_nav(page, "settings")
    expect(main).to_be_hidden()
    page.set_viewport_size({"width": width, "height": 900})
    expect(page.locator("html")).to_have_attribute("data-layout", layout)
    expect(main).to_be_hidden()
    if ready:
        ready()
    _phase(page, phase)
    page.evaluate("__watchHeader()")
    open_nav(page, "chat")
    problems, rows = _problems(page, "page-chat", observed=True, record=facts)
    header = facts[phase]["header"] = page.evaluate("__readHeader()")
    heights = header["heights"]
    if not (header["moved"] and header["panic"] and heights and heights[0] == heights[-1]):
        problems.append({"phase": phase, "problem": "header not fitted on return", "header": header})
    if step:
        problems += _status_problems(phase, header["status"], step)
    if rows:
        first = rows[0]
        if first["source"] != "ro" or (known is not None and first["known"] != known) or first["width"] > 341:
            problems.append({"phase": phase, "problem": f"wrong first row (expected narrow, known={known})", "first": first})
    return problems


# When a capsule closes in the hidden Main and Main is shown: its `data-open` turning false (the press that closes it)
# and `#page-chat` turning `.active` (the press that shows it), each with the time and whether Main was shown by then.
RETURN_TIMELINE = """() => {
    const main = document.querySelector('#page-chat'), capsule = main.querySelector('.chat-context-mode');
    const timeline = window.__capsuleReturn = { closed: null, shown: null };
    const note = () => ({ at: performance.now(), active: main.classList.contains('active') });
    new MutationObserver(() => { if (!timeline.closed && capsule.dataset.open === 'false') timeline.closed = note(); })
        .observe(capsule, { attributes: true, attributeFilter: ['data-open'] });
    new MutationObserver(() => { if (!timeline.shown && main.classList.contains('active')) timeline.shown = note(); })
        .observe(main, { attributes: true, attributeFilter: ['class'] });
}"""


def _docked_capsule_return(page, facts, tmp_path, engine):
    """The return press closes Context on pointerdown in the hidden room. Its click shows Main before the 450 ms
    fallback for a transition the hidden strip never plays. The very first visible row must fit."""
    from playwright.sync_api import expect

    phase = "settings-narrow-main-docked-capsule"
    capsule, head = page.locator(CONTEXT), page.locator(f"{CONTEXT} .chat-capsule-head")
    head.focus()
    page.keyboard.press("Enter")
    expect(capsule).to_have_attribute("data-open", "true")
    expect(capsule).to_have_attribute("data-fit", "inline")
    expect(head).to_have_attribute("aria-expanded", "true")
    page.wait_for_function("sel => !document.querySelector(sel).dataset.morph", arg=CONTEXT)

    def leave():
        page.locator('[data-nav-page="settings"]').focus()
        page.keyboard.press("Enter")
        page.locator("#page-settings").wait_for(state="visible")
        rest(page)

    def ready():
        # Hidden and narrow, it is still open and inline: leaving does not close it, and with no width to measure the
        # resize has nothing to refit. Were that to change, this precondition names it rather than passing without the race.
        expect(capsule).to_have_attribute("data-open", "true")
        expect(capsule).to_have_attribute("data-fit", "inline")
        page.evaluate(RETURN_TIMELINE)

    problems = _settings_narrow_main(page, phase, facts, known="true", width=800, layout="docked", leave=leave, ready=ready)
    timeline = facts[phase]["timeline"] = page.evaluate("__capsuleReturn")
    closed, shown = timeline["closed"], timeline["shown"]
    main_width = facts[phase]["main"] = page.locator("#page-chat").bounding_box()["width"]
    if not (closed and shown and not closed["active"] and 0 <= shown["at"] - closed["at"] < 450):
        problems.append({"phase": phase, "problem": "the capsule did not close in the hidden Main just before it was shown",
                         "timeline": timeline})
    if abs(main_width - 320) > 1:
        problems.append({"phase": phase, "problem": "Main is not the 320 px the phase is about", "width": main_width})
    if capsule.get_attribute("data-open") != "false":
        problems.append({"phase": phase, "problem": "the capsule is still open", "open": capsule.get_attribute("data-open")})
    _shot(page, tmp_path, f"settings-narrow-main-docked-capsule-{engine}")
    return problems


def _docked_status_return(page, facts, tmp_path, engine):
    """A start that goes on keeps its long status (`Starting…` and its step) unchanged while Main is hidden and narrowed to
    a docked 320 px. On return the badge's text stands inside its own box in the bar's first delivery: the step is given up
    for the word, the word for the mark, or all of it fits. The state is the real body with the host's start stated."""
    from playwright.sync_api import expect

    phase = "settings-narrow-main-docked-status"
    boot = {"phase": "starting", "dialogue_ready": False, "tasks_ready": False, "jobs": {}, "error": None,
            "steps": [{"name": "startup:prune", "state": "running"}]}

    def starting(route):
        response = route.fetch()
        body = response.json()
        body.update(supervisor_ready=False, boot=boot)
        _served(facts, route, supervisor_ready=False, step=STARTING_STEP)
        route.fulfill(response=response, json=body)

    page.set_viewport_size({"width": 1800, "height": 900})
    page.wait_for_function("document.querySelector('#page-chat').getBoundingClientRect().width > 1000")
    page.route(STATE_READS, starting)
    expect(page.locator("#page-chat .rw-trigger .status-badge")).to_have_attribute("data-step", STARTING_STEP, timeout=15_000)

    def leave():
        # Wide, the long status is what Main is left with: the step beside the word, whole, inside its box.
        page.wait_for_function("""step => { const s = __readStatus();
            return s && s.shown && s.step === step && !s.stepOff && !s.wordOff && s.spill <= 1 && s.overshoot <= 1
                && s.title.includes(step); }""", arg=STARTING_STEP, timeout=15_000)
        facts[f"{phase}-wide"] = page.evaluate("__readStatus()")
        open_nav(page, "settings")

    problems = _settings_narrow_main(page, phase, facts, known=None, width=800, layout="docked", leave=leave, step=STARTING_STEP)
    main_width = facts[phase]["main"] = page.locator("#page-chat").bounding_box()["width"]
    if abs(main_width - 320) > 1:
        problems.append({"phase": phase, "problem": "Main is not the 320 px the phase is about", "width": main_width})
    _shot(page, tmp_path, f"settings-narrow-main-docked-status-{engine}")
    return problems


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_main_pressed_after_settings_narrowed_behind_it_fits_before_paint(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """A state refresh can mask late fitting. Exercise both paths and keep all window errors, including observer loops.

    Then the same return at a docked 320 px, where no drawer slows the press: with a capsule open when Main was left,
    and with the long status of a start that goes on."""
    from playwright.sync_api import sync_playwright

    url, facts, problems = direct_server_with_data["url"], {}, []

    def unavailable(route):
        route.fulfill(status=503, json={"error": "test state unavailable"})
        _served(facts, route, status=503)

    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        try:
            page.add_init_script(f"({PROBE})()")
            page.route(STATE_READS, unavailable)
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_function("__composerPaint.samples.some(s => s.room === 'page-chat')")
            problems += _settings_narrow_main(page, "settings-narrow-main-no-state", facts, known="false")
            assert facts.get("state_reads"), "no state read was served a 503"

            page.set_viewport_size({"width": 1440, "height": 900})
            page.unroute(STATE_READS, unavailable)
            # The ordinary poll reaches the fixture server. Keep the mounted Main and the same error listener.
            page.locator('#page-chat .chat-effort-range[data-known="true"]').wait_for(state="attached")
            problems += _settings_narrow_main(page, "settings-narrow-main-state", facts, known="true")

            # A saved sidebar of 440 leaves Main exactly 320 px at 800 px, docked, so there is no drawer to wait for: boot
            # wide with it (the width is read once, at boot), then narrow behind Settings and return with one press.
            assert page.request.post(url + "/api/ui/preferences", data={"sidebar_width": 440}).ok
            page.set_viewport_size({"width": 1800, "height": 900})
            page.reload(wait_until="domcontentloaded")
            page.wait_for_function("__composerPaint.samples.some(s => s.room === 'page-chat')")
            page.locator('#page-chat .chat-effort-range[data-known="true"]').wait_for(state="attached")
            problems += _docked_capsule_return(page, facts, tmp_path, engine)
            problems += _docked_status_return(page, facts, tmp_path, engine)
            assert not problems, json.dumps({"first": problems[0], "phases": [problem["phase"] for problem in problems]})
        finally:
            facts["problems"] = problems
            _record(tmp_path, f"settings-narrow-main-{engine}", facts)
            browser.close()


# A Project normally reserves its scrollbar from the first layout (style.css). Change only the feed's overflow to
# isolate a lane write at a fixed panel width: 'hidden' removes the bar, 'scroll' shows it, '' restores the rule.
# The capsule row narrows or widens by twice the lane (#5159). Resolve a frame later with the lane the feed draws.
LANE = """([room, overflow]) => new Promise(resolve => requestAnimationFrame(() => {
    const feed = document.querySelector(`#${room} .chat-messages`);
    feed.style.overflowY = overflow;
    requestAnimationFrame(() => resolve(feed.offsetWidth - feed.clientWidth));
}))"""
# The lane the room wrote, as its capsule row inherits it.
LANE_WRITTEN = """([room, lane]) => getComputedStyle(document.querySelector(`#${room} .chat-toolbar-row`))
    .getPropertyValue('--chat-feed-lane').trim() === `${lane}px`"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_restored_project_width_and_real_splitter_fit_before_paint(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """The capsule row of a project restored at 340px fits at every delivery of its observer: on the cold open, when only
    the feed's lane changes at that width (#5159), and along the real splitter both ways. Every phase runs and keeps its
    samples, and the first problem found is the one reported."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright
    from ouroboros.projects_registry import create_project

    create_project(direct_server_with_data["data_dir"], "first-frame", name="First frame")
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, layout_scrollbars=True, viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        facts, problems = {}, []
        room = "panel-pchat-first-frame"

        def judge(observed=True):
            found, rows = _problems(page, room, observed=observed, record=facts)
            problems.extend(found)
            return rows

        def panel():
            return page.locator('#project-panel').bounding_box()["width"]

        try:
            response = page.request.post(direct_server_with_data["url"] + "/api/ui/preferences", data={"project_panel_width": 340})
            assert response.status == 200
            page.add_init_script(f"({PROBE})()")
            _open_chat(page, direct_server_with_data["url"], width=1440)
            _phase(page, "restored-project")
            page.click('.nav-project-row[data-project-id="first-frame"]')
            try:
                page.locator(f'#{room} .chat-effort-range[data-known="true"]').wait_for()
            finally:
                # The observer was installed before navigation. Keep the first cold sample and every delivery while
                # the Project's settings are still arriving; the separate lane change must use its actual controls.
                judge()
            assert abs(panel() - 340) < 1, json.dumps({"panel": panel(), "problems": problems})
            lanes = facts["lanes"] = [page.evaluate("room => { const f = document.querySelector(`#${room} .chat-messages`); return f.offsetWidth - f.clientWidth; }", room)]
            widths = facts["lane_row_widths"] = {}
            # No bar, then its bar (the narrowing #5159 met on the cold open, made alone), then the Project rule.
            for overflow in ("hidden", "scroll", ""):
                phase = f"lane-{overflow or 'auto'}"
                _phase(page, phase)
                lanes.append(page.evaluate(LANE, [room, overflow]))
                try:
                    page.wait_for_function(LANE_WRITTEN, arg=[room, lanes[-1]], timeout=5_000)
                except PlaywrightTimeout:
                    problems.append({"phase": phase, "problem": f"the room never wrote the lane its feed draws ({lanes[-1]}px)"})
                rows = judge(observed=lanes[-1] != lanes[-2])  # an unchanged lane needs no delivery
                if rows:
                    widths[overflow] = rows[-1]["width"]
                if abs(panel() - 340) >= 1:
                    problems.append({"phase": phase, "problem": "the panel width changed during the lane-only probe", "panel": panel()})
            # Chromium with --hide-scrollbars removed must draw the app's styled scrollbar. WebKit may still overlay it.
            # The row must actually get narrower, not just read a new CSS variable or have an unrelated RO delivery.
            hidden, shown = widths.get("hidden"), widths.get("scroll")
            if lanes[2] > lanes[1]:
                active = facts["lane-scroll"]["rows"]
                if hidden is None or shown is None or hidden - shown <= 1 or not any(
                    row["source"] == "ro" and row["lane"] == f"{lanes[2]}px" and hidden - row["width"] > 1 for row in active
                ):
                    problems.append({"phase": "lane-scroll", "problem": "the drawn lane did not witness a narrower composer row",
                                     "lanes": lanes, "row_widths": widths})
            elif engine == "chromium":
                problems.append({"phase": "lane-scroll", "problem": "expected a layout scrollbar, but no lane was drawn", "lanes": lanes})
            else:
                facts["lane_gap"] = "overlay scrollbar: the lane-only narrowing was not exercised"
            for target in (760, 340):
                _phase(page, f"splitter-{target}")
                handle = page.locator('#project-panel > .resize-handle-left').bounding_box()
                current = panel()
                x, y = handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2
                page.mouse.move(x, y)
                page.mouse.down()
                page.mouse.move(x + current - target, y)
                page.mouse.up()
                judge()
                assert abs(panel() - current) >= 1, json.dumps({"splitter": target, "panel": [current, panel()], "problems": problems})
            _shot(page, tmp_path, f"first-frame-project-{engine}")
            assert not problems, json.dumps({"first": problems[0], "phases": [problem["phase"] for problem in problems]})
        finally:
            facts["problems"] = problems
            _record(tmp_path, f"first-frame-project-{engine}", facts)
            browser.close()


# Read at the tail of the real key event, after capsule.js's document listener but before any paint or corrective RO.
# Then follow the actual closing glass to completion. No product probe and no wait for the measured reserve to agree.
CLOSE_FIT = """el => {
    const row = el.closest('.chat-toolbar-row'), room = row.closest('.chat-instance-panel');
    const area = room.querySelector('.chat-input-area'), feed = room.querySelector('.chat-messages');
    const head = el.querySelector('.chat-capsule-head'), panel = room.closest('.project-panel');
    const choices = [...el.querySelectorAll('[role="slider"], [role="radio"]')];
    const sample = () => {
        const tops = [...row.querySelectorAll('.chat-capsule')].filter(cap => cap.offsetWidth > 0)
            .map(cap => cap.getBoundingClientRect().top);
        return {panel: panel.getBoundingClientRect().width, width: row.offsetWidth, line: row.offsetHeight,
            lane: feed.offsetWidth - feed.clientWidth, shown: tops.length, spread: Math.max(...tops) - Math.min(...tops),
            height: area.offsetHeight, reserve: parseFloat(getComputedStyle(feed).getPropertyValue('--chat-composer-height')),
            spacer: parseFloat(getComputedStyle(feed, '::after').flexBasis), solo: row.dataset.ownerSolo || '',
            expanded: head.getAttribute('aria-expanded'), headFocus: document.activeElement === head,
            stripFocus: choices.includes(document.activeElement), tabs: choices.filter(choice => choice.tabIndex >= 0).length,
            choice: choices.map(choice => choice.getAttribute('aria-valuenow') ?? choice.getAttribute('aria-checked'))};
    };
    const facts = window.__closeFit = {before: sample(), frames: [], motion: 'pending', done: false};
    const take = event => {
        if (event.key !== 'Escape') return;
        document.removeEventListener('keydown', take);
        facts.frames.push(sample());
        const glass = el.querySelector('.chat-capsule-surface')?.getAnimations()[0];
        if (glass) glass.finished.then(() => { facts.motion = 'finished'; }, () => { facts.motion = 'cancelled'; });
        else facts.motion = 'missing';
        const step = () => {
            facts.frames.push(sample());
            if (facts.motion === 'pending') requestAnimationFrame(step);
            else requestAnimationFrame(() => { facts.frames.push(sample()); facts.done = true; });
        };
        requestAnimationFrame(step);
    };
    document.addEventListener('keydown', take);
}"""


@pytest.mark.parametrize("kind", ["effort", "context"])
def test_project_escape_reserves_the_fitted_row_after_lane_change(direct_server_with_data, kind, tmp_path):  # noqa: F811
    from playwright.sync_api import sync_playwright
    from ouroboros.projects_registry import create_project
    from tests._model_choice_browser import _post

    data, project = direct_server_with_data, "close-fit"
    room = f"panel-pchat-{project}"
    selector = f"#{room} .chat-{'context-mode' if kind == 'context' else 'effort-range'}"
    create_project(data["data_dir"], project, name="Close fit")
    with sync_playwright() as pw:
        browser, page = _launch(pw, "webkit", viewport={"width": 1440, "height": 900}, reduced_motion="no-preference")
        facts = {}
        try:
            assert page.request.post(data["url"] + "/api/ui/preferences", data={"project_panel_width": 340}).ok
            if kind == "context":
                # A translation can give Context the line alone too; keep Effort's reported case in English.
                dictionary = {"language": "ru", "english": False, "revision": 1, "entries": {
                    key: {"text": text, "provenance": "imported"} for key, text in (
                        ("Nano", "Компактное окно для коротких задач"), ("Low", "Сокращённое окно для обычных задач"),
                        ("Max", "Максимальное окно для больших задач"))}}
                page.route("**/api/ui/i18n", lambda route: route.fulfill(json=dictionary))
                page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))
            _open_chat(page, data["url"], width=1440)
            if kind == "context":
                assert _post(page, "/api/owner/context-mode", {"project_id": project, "mode": "low"})["project_id"] == project
                page.wait_for_function("document.documentElement.lang === 'ru'")
            else:
                body = {"project_id": project, "min": "low", "recommended": "high", "max": "max"}
                assert _post(page, "/api/owner/effort-range", body)["project_id"] == project
            page.click(f'.nav-project-row[data-project-id="{project}"]')
            page.locator(f'#{room} .chat-effort-range[data-known="true"]').wait_for()
            cap = page.locator(selector)
            chosen = cap.locator('.chat-seg[data-mode="low"][aria-checked="true"]' if kind == "context"
                                 else '.chat-effort-rec[aria-valuetext="High"]')
            chosen.wait_for(state="attached")
            hidden = page.evaluate(LANE, [room, "hidden"])
            page.wait_for_function(LANE_WRITTEN, arg=[room, hidden])
            cap.locator('.chat-capsule-head').focus()
            page.keyboard.press("Enter")
            page.wait_for_function("""sel => {
                const el = document.querySelector(sel);
                return el?.dataset.open === 'true' && !el.dataset.morph && !el.parentElement.hasAttribute('data-owner-leaving');
            }""", arg=selector)
            row = page.locator(f"#{room} .chat-toolbar-row")
            wide = row.bounding_box()["width"]
            shown = page.evaluate(LANE, [room, "scroll"])
            facts["lanes"] = [hidden, shown]
            if shown == hidden:
                pytest.skip("WebKit draws overlay scrollbars; this test needs a physical lane change")
            page.wait_for_function(LANE_WRITTEN, arg=[room, shown])
            _frames(page, 2)
            assert shown > hidden and wide - row.bounding_box()["width"] > 1, facts
            assert chosen.evaluate("node => document.activeElement === node")
            cap.evaluate(CLOSE_FIT)
            page.keyboard.press("Escape")
            page.wait_for_function("window.__closeFit?.done")
            facts.update(page.evaluate("window.__closeFit"))
            _shot(page, tmp_path, f"close-fit-webkit-{kind}-escape")
            before = facts["before"]
            assert before["solo"] == kind and before["stripFocus"] and before["expanded"] == "true", facts
            assert abs(before["panel"] - 340) < 1 and before["height"] == before["reserve"] and before["spacer"] > 0, facts
            assert facts["motion"] == "finished" and len(facts["frames"]) >= 3, facts
            for frame in facts["frames"]:
                assert (frame["panel"], frame["width"], frame["lane"]) == (before["panel"], before["width"], shown), facts
                assert frame["shown"] == 4 and frame["spread"] < 2 and abs(frame["line"] - before["line"]) <= 1, facts
                assert frame["height"] == frame["reserve"] and frame["spacer"] == before["spacer"], facts
                assert frame["expanded"] == "false" and frame["headFocus"] and frame["tabs"] == 0, facts
                assert frame["choice"] == before["choice"], facts
        finally:
            _record(tmp_path, f"close-fit-webkit-{kind}", facts)
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_translated_tier_fits_beside_model(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """The real room's long paid label, not its route id, used to force a second line and erase the model."""
    from playwright.sync_api import sync_playwright
    from ouroboros.projects_registry import create_project
    from tests._model_choice_browser import _post

    data = direct_server_with_data
    project, model, tier = "tier-fit", "gpt-6.3-astra", "Приоритетная обработка запросов"
    room = f"panel-pchat-{project}"
    create_project(data["data_dir"], project, name="Tier fit")
    dictionary = {"language": "ru", "english": False, "revision": 1, "entries": {
        "code:processing.tier.fast": {"text": tier, "provenance": "imported"}}}
    facts = {}
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, layout_scrollbars=True, viewport={"width": 1440, "height": 900},
                                reduced_motion="reduce")
        try:
            assert page.request.post(data["url"] + "/api/ui/preferences", data={"project_panel_width": 340}).ok
            page.route("**/api/ui/i18n", lambda route: route.fulfill(json=dictionary))
            page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))
            page.add_init_script(f"({PROBE})()")
            _open_chat(page, data["url"], width=1440)
            choice = {"kind": "model", "model": f"claudexor::codex={model}", "use_local": False}
            assert _post(page, "/api/owner/chat-model", {"project_id": project, **choice})["model_choice"] == choice
            assert _post(page, "/api/owner/chat-processing", {"project_id": project, "processing": "fast"})["processing_choice"] == "fast"
            page.wait_for_function("document.documentElement.lang === 'ru'")
            _phase(page, "narrow")
            page.click(f'.nav-project-row[data-project-id="{project}"]')
            head = page.locator(f"#{room} .chat-model-head")
            page.wait_for_function("([room, word]) => document.querySelector(`#${room} .chat-capsule-tier`)?.textContent === word",
                                   arg=[room, tier])
            for phase, wide in (("narrow", False), ("wide", True)):
                found, _ = _problems(page, room, record=facts)
                measured = facts[phase]["labels"] = head.evaluate("""node => {
                    const capsule = node.closest('.chat-model-mode').getBoundingClientRect();
                    const head = node.getBoundingClientRect(), range = document.createRange();
                    const words = ['.chat-capsule-value', '.chat-capsule-tier'].map(selector => {
                        const el = node.querySelector(selector);
                        range.selectNodeContents(el);
                        const box = el.getBoundingClientRect(), full = range.getBoundingClientRect().width;
                        return {left: box.left, right: box.right, width: box.width, full,
                            font: parseFloat(getComputedStyle(el).fontSize)};
                    });
                    const [a, b] = words;
                    return {words, inside: head.left >= capsule.left - 1 && head.right <= capsule.right + 1,
                        apart: a.right <= b.left + 1 || b.right <= a.left + 1};
                }""")
                _shot(page, tmp_path, f"tier-fit-{engine}-{phase}")
                assert not found, found
                assert measured["inside"] and measured["apart"] and f"{model}, {tier}" in head.get_attribute("aria-label"), measured
                assert all(word["full"] > 0 and word["width"] >= min(word["full"], 2 * word["font"]) - 1
                           for word in measured["words"]), measured
                if wide:
                    assert all(word["width"] >= word["full"] - 1 for word in measured["words"]), measured
                else:
                    panel = page.locator("#project-panel")
                    assert abs(panel.bounding_box()["width"] - 340) < 1
                    assert any(word["width"] < word["full"] - 1 for word in measured["words"]), measured
                    _phase(page, "wide")
                    handle = panel.locator(":scope > .resize-handle-left").bounding_box()
                    x, y = handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2
                    page.mouse.move(x, y)
                    page.mouse.down()
                    page.mouse.move(x - 420, y)
                    page.mouse.up()
                    assert panel.bounding_box()["width"] >= 700
        finally:
            _record(tmp_path, f"tier-fit-{engine}", facts)
            browser.close()


MODEL_WORDS = """head => {
    const capsule = head.parentElement.getBoundingClientRect();
    const range = document.createRange(), ctx = document.createElement('canvas').getContext('2d');
    const ink = ['.chat-capsule-value', '.chat-capsule-tier', '.computer-mark-name'].flatMap(selector => {
        const word = head.querySelector(selector);
        if (!word || word.hidden) return [];
        range.selectNodeContents(word);
        const box = word.getBoundingClientRect(), style = getComputedStyle(word);
        ctx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        return [{text: word.textContent, full: range.getBoundingClientRect().width, width: box.width,
            left: box.left, right: box.right, prefix: ctx.measureText(Array.from(word.textContent)[0] + '…').width,
            ellipsis: style.textOverflow === 'ellipsis' && style.overflowX === 'hidden',
            painted: style.visibility === 'visible' && Number(style.opacity) === 1}];
    });
    const glyph = head.querySelector('.computer-mark-glyph > svg')?.getBoundingClientRect();
    const source = head.querySelector('.chat-capsule-glyph svg')?.getBoundingClientRect();
    const gap = (a, b) => a && b ? Math.max(a.left - b.right, b.left - a.right) : null;
    const inside = b => b.left >= capsule.left - 1 && b.right <= capsule.right + 1;
    return {words: ink, glyph: !!glyph && glyph.width > 0 && inside(glyph),
        tierCap: head.closest('.chat-toolbar-row').style.getPropertyValue('--capsule-tier-cap'),
        sourceGap: gap(source, ink[0]), destinationGap: glyph ? gap(glyph, ink.at(-1)) : null,
        inside: inside(head.getBoundingClientRect()) && ink.every(inside),
        apart: ink.every((a, i) => ink.slice(i + 1).every(b => a.right <= b.left + 1 || b.right <= a.left + 1))};
}"""


def _closed_words(head, words, *, remote=False, record=None):
    facts = head.evaluate(MODEL_WORDS)
    if record is not None:
        record["model"] = facts
    assert facts["inside"] and facts["apart"] and facts["glyph"] == remote, facts
    assert [word["text"] for word in facts["words"]] == words, facts
    assert all(w["full"] > 0 for w in facts["words"]), facts
    label = head.get_attribute("aria-label")
    assert label and all(word in label for word in words), label
    return facts


def _short_prefixes(words, slack):
    return [w for w in words if w["width"] < min(w["prefix"], w["full"]) - slack]


# The tests below change the real state body on every read. After a body that names its bindings map, the page
# asks `/api/state?bindings_since=<revision>` (its 3 s poll too), which the glob "**/api/state" does not match: those
# reads would bring back the server's own Main model, tier and room row.
STATE_READS = re.compile(r"/api/state(\?.*)?$")


def _served(facts, route, **served):
    """Note one state read answered: whether it named the bindings map the page holds (`since`, a later read) and what
    it served. `_record` keeps the list even when the test stops before its first phase."""
    facts.setdefault("state_reads", []).append({"since": "bindings_since=" in route.request.url, **served})


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_remote_model_tier_and_destination_fit_together(direct_server_with_data, engine, tmp_path):  # noqa: F811
    from playwright.sync_api import expect, sync_playwright
    from ouroboros.projects_registry import create_project

    data, project, model = direct_server_with_data, "remote-fit", "gpt-6.3-astra"
    room, tier = f"panel-pchat-{project}", "Приоритетная обработка запросов"
    label = "Northern GPU room for long-running builds"
    create_project(data["data_dir"], project, name="Remote model fit")
    processing, facts = {"choice": "fast"}, {}

    def state(route):
        response = route.fetch()
        body = response.json()
        body["main_route"] = {"model": f"claudexor@vps::codex={model}", "use_local": False}
        body["processing_tiers"] = {"main": processing["choice"], "default": "standard"}
        body["computers"] = {"engines": [{"name": "vps", "label": label, "enabled": True, "trusted": True}]}
        rows = [item for item in body.get("projects", []) if item["id"] == project]
        for item in rows:
            item.update(model_choice={"kind": "main"}, processing_choice=processing["choice"])
        _served(facts, route, tier=processing["choice"], row=bool(rows))
        route.fulfill(response=response, json=body)

    dictionary = {"language": "ru", "english": False, "revision": 1, "entries": {
        "code:processing.tier.fast": {"text": tier, "provenance": "imported"}}}
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, layout_scrollbars=True, reduced_motion="reduce")
        try:
            assert page.request.post(data["url"] + "/api/ui/preferences", data={"project_panel_width": 340}).ok
            page.route(STATE_READS, state)
            page.route("**/api/ui/i18n", lambda route: route.fulfill(json=dictionary))
            page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))
            page.add_init_script(f"({PROBE})()")
            _open_chat(page, data["url"], width=1440)
            page.click(f'.nav-project-row[data-project-id="{project}"]')
            panel = page.locator("#project-panel")
            head = page.locator(f"#{room} .chat-model-head")
            expect(head.locator(".chat-capsule-tier")).to_have_text(tier)
            assert abs(panel.bounding_box()["width"] - 340) < 1

            def inspect(phase, words, theme):
                _assert_phase(page, room, record=facts)
                _shot(page, tmp_path, f"remote-fit-{engine}-{phase}")
                expect(page.locator("html")).to_have_attribute("data-theme", theme)
                facts[phase]["labels"] = _closed_words(head, words, remote=True)
                shown = facts[phase]["labels"]["words"]
                assert not _short_prefixes(shown, 1), shown
                return shown

            _phase(page, "fast-dark")
            fast = inspect("fast-dark", [model, tier, label], "dark")
            assert fast[-1]["width"] < fast[-1]["full"] - 1, fast
            _phase(page, "standard-light")
            processing["choice"] = "standard"  # real polling/readback, no DOM edits or remote inference
            page.evaluate("window.ouroTheme.set('light')")
            expect(head.locator(".chat-capsule-tier")).to_be_hidden(timeout=15_000)
            expect(head.locator(".chat-capsule-tier-sep")).to_have_text("")
            standard = inspect("standard-light", [model, label], "light")
            assert standard[-1]["width"] > fast[-1]["width"] + 1, (fast, standard)
            _phase(page, "wide-light")
            handle = panel.locator(":scope > .resize-handle-left").bounding_box()
            x, y = handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x - 420, y)
            page.mouse.up()
            assert panel.bounding_box()["width"] >= 700
            wide = inspect("wide-light", [model, label], "light")
            assert all(w["width"] >= w["full"] - 1 for w in wide), wide
        finally:
            _record(tmp_path, f"remote-fit-{engine}", facts)
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_docked_touch_main_keeps_waiting_pill_and_fast_on_one_line(direct_server_with_data, engine, tmp_path):  # noqa: F811
    _main_with_question(direct_server_with_data, engine, tmp_path, remote=False)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_docked_touch_main_keeps_waiting_pill_and_remote_fast_on_one_line(direct_server_with_data, engine, tmp_path):  # noqa: F811
    _main_with_question(direct_server_with_data, engine, tmp_path, remote=True)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_stack_touch_main_keeps_navigation_and_remote_fast_question_on_one_line(direct_server_with_data, engine, tmp_path):  # noqa: F811
    _main_with_question(direct_server_with_data, engine, tmp_path, remote=True, stack=True)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_stack_mouse_main_keeps_navigation_and_remote_fast_question_on_one_line(direct_server_with_data, engine, tmp_path):  # noqa: F811
    _main_with_question(direct_server_with_data, engine, tmp_path, remote=True, stack=True, touch=False)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_stack_touch_main_keeps_remote_translated_words_with_one_question(direct_server_with_data, engine, tmp_path):  # noqa: F811
    _main_with_question(direct_server_with_data, engine, tmp_path, remote=True, stack=True, translated=True)


def test_stack_touch_main_keeps_remote_words_with_ten_questions(direct_server_with_data, tmp_path):  # noqa: F811
    _main_with_question(direct_server_with_data, "webkit", tmp_path, remote=True, stack=True, count=10)


STACK_REACH = """(row, touch) => {
    const box = el => el.getBoundingClientRect(), size = parseFloat(getComputedStyle(row).getPropertyValue('--touch-target-min'));
    const dpr = devicePixelRatio;
    // Test the nearest device pixel whose entire cell lies strictly inside each edge. At DPR 1,
    // 147 is still ambiguous at a 147.125 seam; it is not the last unequivocal pixel on its left.
    const first = edge => (Math.floor(edge * dpr + 0.5) + 1) / dpr;
    const last = edge => (Math.ceil(edge * dpr - 0.5) - 1) / dpr;
    const nearest = point => Math.round(point * dpr) / dpr;
    const at = (x, y) => document.elementFromPoint(x, y);
    const describe = hit => {
        const node = hit?.closest('button') || hit;
        return {target: node?.tagName ?? null, classes: node?.getAttribute('class') ?? null};
    };
    // Independent of composer CSS: the same samples at an aligned seam and one inside a pixel.
    const fixture = document.createElement('div');
    fixture.style.cssText = 'position:fixed;left:0;top:0;z-index:2147483647;display:flex';
    const before = document.createElement('button'), after = document.createElement('button');
    for (const button of [before, after]) {
        button.style.cssText = 'flex:none;appearance:none;border:0;border-radius:0;margin:0;padding:0;width:32px;height:32px';
        fixture.append(button);
    }
    document.body.append(fixture);
    let calibration;
    try {
        calibration = [0, 1 / 8].map(offset => {
            before.style.width = `${(Math.round(32 * dpr) + offset) / dpr}px`;
            const edge = box(after).left, y = nearest(box(after).top + box(after).height / 2), half = edge - 0.5 / dpr;
            const side = x => { const hit = at(x, y); return hit === before ? 'before' : hit === after ? 'after' : null; };
            return {edge, half, rounded: nearest(half), controlLeft: side(last(edge)), controlRight: side(first(edge)),
                controlHalf: side(half), controlRounded: side(nearest(half))};
        });
    } finally { fixture.remove(); }
    const buttons = [...row.querySelectorAll(':scope > .composer-menu, :scope > .chat-capsule > .chat-capsule-head, :scope > .chat-question-nav')];
    const targets = buttons.map(el => {
        const b = box(el), outer = box(el.closest('.chat-capsule') || el);
        const x = (b.left + b.right) / 2, y = (b.top + b.bottom) / 2;
        const dx = touch ? Math.max(0, size - b.width) / 2 : 0;
        const dy = touch ? Math.max(0, size - b.height) / 2 : 0;
        return {el, width: b.width, height: b.height, x, y, left: b.left - dx, right: b.right + dx,
            top: b.top - dy, bottom: b.bottom + dy, outerLeft: outer.left, outerRight: outer.right,
            label: el.getAttribute('aria-label') || el.textContent.trim(),
            expanded: el.getAttribute('aria-expanded'), visible: getComputedStyle(el).visibility === 'visible',
            glyph: el.querySelector('.places-face, .chat-capsule-glyph svg, .chat-question-nav-glyph')?.getBoundingClientRect().width > 0};
    }).sort((a, b) => a.x - b.x);
    // A neighbour's frame is occupied even where its inner button does not receive the press.
    const start = b => Math.min(b.left, b.outerLeft), end = b => Math.max(b.right, b.outerRight);
    const overlap = targets.slice(1).map((b, i) => Math.max(0, end(targets[i]) - start(b)));
    const reaches = targets.map(({el, ...b}, i) => {
        const prev = targets[i - 1], next = targets[i + 1];
        const left = Math.max(b.left, prev ? end(prev) : b.left);
        const right = Math.min(b.right, next ? start(next) : b.right);
        const probes = [
            ['center', b.x, b.y], ['top', nearest(b.x), first(b.top)], ['bottom', nearest(b.x), last(b.bottom)],
            ['left', first(left), nearest(b.y)], ['right', last(right), nearest(b.y)],
        ].map(([point, x, y]) => {
            const hit = at(x, y);
            return {point, x, y, ...describe(hit), own: el.contains(hit)};
        });
        const fractional = [
            ['top', b.x, b.top + 0.5], ['bottom', b.x, b.bottom - 0.5],
            ['left', left + 0.5, b.y], ['right', right - 0.5, b.y],
        ].map(([point, x, y]) => {
            const hit = at(x, y), px = nearest(x), py = nearest(y), rounded = at(px, py);
            return {point, x, y, ...describe(hit), own: el.contains(hit), rounded: {x: px, y: py, ...describe(rounded)},
                sameHit: hit === rounded};
        });
        return {...b, unique: [left, right], probes, fractional,
            fits: right - left > 1 && first(left) <= last(right) && first(b.top) <= last(b.bottom) && probes.every(p => p.own)};
    });
    const reachesWork = reaches.every(b => b.fits);
    const css = getComputedStyle(row);
    const question = row.querySelector('.chat-question-nav');
    return {pointer: document.documentElement.dataset.pointer, size, dpr, calibration, reaches, overlap, reachesWork,
        row: box(row).width, folded: row.closest('.chat-input-wrap').hasAttribute('data-folded'),
        glyphs: row.dataset.ownerGlyphs, tightWords: row.dataset.ownerTightWords === 'true',
        question: question.querySelector('.chat-question-nav-count').textContent, questionWidth: box(question).width,
        trailingRoom: box(row).right - parseFloat(css.paddingRight) - Math.max(...targets.map(b => b.outerRight)),
        measured: {gap: css.columnGap, inset: css.paddingInlineStart,
            lane: css.getPropertyValue('--chat-feed-lane').trim()}};
}"""


def _main_with_question(data, engine, tmp_path, *, remote, stack=False, touch=True, count=1, translated=False):
    from playwright.sync_api import expect, sync_playwright

    # Same external-question contract as test_main_waiting_pill_reaches_each_target_and_one_tap_close.
    model, url = "gpt-6.3-astra", data["url"]
    computer = "Northern GPU room for long-running builds" if remote else ""
    route_model = f"claudexor{'@vps' if remote else ''}::codex={model}"
    tier = "Приоритетная обработка запросов" if translated else "Fast"
    words = [model, tier] + ([computer] if remote else [])
    pointer = "coarse" if touch else "fine"
    evidence = f"stack-{'touch' if touch else 'mouse'}-remote-{engine}" if stack else (
        f"docked-touch-remote-{engine}" if remote else f"docked-touch-{engine}")
    if count != 1:
        evidence += f"-{count}"
    if translated:
        evidence += "-ru"
    question = {"role": "system", "system_type": "project_question_pointer", "task_id": "d21-wait",
                "quiz_id": "scale", "quiz_state": "open", "project_id": "d21-review", "project_name": "Chart review",
                "project_chat_id": 42, "chat_id": 1, "ts": "2026-09-16T00:00:00Z",
                "question": "Which scale should the appendix chart use?", "options": ["Linear", "Logarithmic"]}
    questions = [question] + [dict(question, task_id=f"d21-wait-{i}", quiz_id=f"scale-{i}",
                                   ts=f"2026-09-16T00:{i:02}:00Z") for i in range(1, count)]
    history = questions + [{"role": "assistant", "text": f"Another page of the chart review ({i}). " * 8,
                             "ts": f"2026-09-16T01:{i:02}:00Z"} for i in range(16)]

    def state(route):
        response = route.fetch()
        body = response.json()
        body.update(main_route={"model": route_model, "use_local": False},
                    main_chat={"model_choice": {"kind": "main"}, "processing_choice": "fast"},
                    current_questions=questions, current_questions_complete=True)
        if remote:
            body["computers"] = {"engines": [{"name": "vps", "label": computer, "enabled": True, "trusted": True}]}
        _served(facts, route, model=route_model, tier="fast", computer=computer)
        route.fulfill(response=response, json=body)

    def read_history(route):
        response = route.fetch()
        route.fulfill(response=response, json={**response.json(), "messages": history, "progress": []})

    def activate(control):
        if touch:
            control.tap()
        else:
            control.click()

    facts, problems = {}, []
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, has_touch=touch, reduced_motion="reduce")
        try:
            if not stack:
                assert page.request.post(url + "/api/ui/preferences", data={"sidebar_width": 440}).ok
            page.route(STATE_READS, state)
            page.route("**/api/chat/history*", read_history)
            if translated:
                dictionary = {"language": "ru", "english": False, "revision": 1, "entries": {
                    "code:processing.tier.fast": {"text": tier, "provenance": "imported"}}}
                page.route("**/api/ui/i18n", lambda route: route.fulfill(json=dictionary))
                page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))
            page.add_init_script(f"({PROBE})()")
            _open_chat(page, url, width=320 if stack else 800, theme="light")
            expect(page.locator("html")).to_have_attribute("data-layout", "stack" if stack else "docked")
            expect(page.locator("html")).to_have_attribute("data-pointer", pointer)
            main = page.locator("#page-chat")
            page.wait_for_function("Math.abs(document.querySelector('#page-chat').getBoundingClientRect().width - 320) < 1")
            pill, head = main.locator(".chat-question-nav"), main.locator(".chat-model-head")
            expect(pill).to_be_visible()
            expect(pill.locator(".chat-question-nav-count")).to_have_text(str(count))
            if translated:
                expect(page.locator("html")).to_have_attribute("lang", "ru")
            expect(head.locator(".chat-capsule-tier")).to_have_text(tier)
            expect(main.locator('#chat-messages [data-quiz-id="scale"]')).to_be_attached()

            def inspect(phase):
                _phase(page, phase)
                found, _ = _problems(page, "page-chat", record=facts)
                problems.extend(found)
                _shot(page, tmp_path, f"{evidence}-{phase}")
                # Judge both attachment states, even when the first lacks room for a word's measured prefix.
                try:
                    model_facts = _closed_words(head, words, remote=remote, record=facts[phase])
                    if remote:
                        for w in model_facts["words"]:
                            assert w["painted"] and (w["width"] >= w["full"] - 0.05 or w["ellipsis"]), w
                        assert model_facts["sourceGap"] >= 0.95 and model_facts["destinationGap"] >= 0.95, model_facts
                    if missing := _short_prefixes(model_facts["words"], 0.05 if remote else 1):
                        problems.append({"phase": phase, "problem": "closed model prefix", "words": missing})
                except AssertionError as error:
                    problems.append({"phase": phase, "problem": "closed model words", "detail": str(error)})
                if stack:
                    hit = main.locator(".chat-toolbar-row").evaluate(STACK_REACH, touch)
                    facts[phase]["hit"] = hit
                    try:
                        assert not hit["folded"] and hit["pointer"] == pointer and hit["glyphs"] == "true", hit
                        assert not touch or (hit["size"] == 44 and hit["questionWidth"] >= hit["size"]), hit
                        assert hit["question"] == str(count) and len(hit["reaches"]) == 6, hit
                        assert all((c["controlLeft"], c["controlRight"]) == ("before", "after") for c in hit["calibration"]), hit
                        assert hit["reachesWork"] and all(n <= (6.05 if touch else 0.05) for n in hit["overlap"]), hit
                        assert all(x["glyph"] and x["visible"] and x["label"] and x["expanded"] != "true"
                                   for x in hit["reaches"]), hit
                    except AssertionError as error:
                        problems.append({"phase": phase, "problem": "stack pointer reach", "detail": str(error)})
                    return
                hit = pill.evaluate("""el => {
                    const box = n => n.getBoundingClientRect(), hits = (n, dy) => {
                        const b = box(n);
                        return n.contains(document.elementFromPoint((b.left + b.right) / 2, (b.top + b.bottom) / 2 + dy));
                    };
                    const row = el.parentElement, down = row.querySelector('.chat-scroll-bottom-btn');
                    const main = row.closest('#page-chat'), question = box(el), latest = box(down);
                    const room = box(main), css = getComputedStyle(row);
                    return {column: room.width, left: room.left, end: css.paddingInlineEnd, start: css.paddingInlineStart,
                        question: hits(el, -20) && hits(el, 20), questionWidth: question.width,
                        latestAbove: latest.bottom <= box(row).top - 7 && latest.bottom < question.top - 6,
                        latestHit: hits(down, 0), plus: hits(main.querySelector('[data-composer-plus]'), 0),
                        send: hits(main.querySelector('.chat-send-inline'), 0)};
                }""")
                facts[phase]["hit"] = hit
                try:
                    assert abs(hit["column"] - 320) < 1 and abs(hit["left"] - 480) < 1, hit
                    assert hit["end"] == hit["start"] and hit["latestAbove"] and hit["latestHit"], hit
                    assert hit["question"] and hit["questionWidth"] >= 44 and hit["plus"] and hit["send"], hit
                except AssertionError as error:
                    problems.append({"phase": phase, "problem": "docked room or hit area", "detail": str(error)})

            if stack:
                # At the live edge an older question is out of view without a read-back gesture folding the row.
                page.wait_for_function("""() => {
                    const feed = document.querySelector('#chat-messages'), card = feed.querySelector('[data-quiz-id="scale"]');
                    return feed.scrollHeight - feed.clientHeight - feed.scrollTop < 24
                        && card && card.getBoundingClientRect().bottom < feed.getBoundingClientRect().top;
                }""")
            else:
                main.locator("#chat-messages").hover()
                page.mouse.wheel(0, -165)
                expect(main.locator(".chat-scroll-bottom-btn.visible")).to_be_visible()
            inspect("waiting")
            main.locator("#chat-file-input").set_input_files({"name": "notes.txt", "mimeType": "text/plain", "buffer": b"Chart notes"})
            expect(main.locator(".chat-attachment-preview.visible .attach-name")).to_have_text("notes.txt")
            if not stack:
                expect(main.locator(".chat-scroll-bottom-btn.visible")).to_be_visible()
            inspect("staged")
            if stack:
                nav, sidebar = main.locator(".chat-toolbar-row > .composer-menu"), page.locator("#primary-sidebar")
                expect(nav).to_have_attribute("aria-controls", "primary-sidebar")
                activate(nav)
                expect(sidebar).to_have_class(re.compile(r"\bopen\b"))
                expect(nav).to_have_attribute("aria-expanded", "true")
                activate(sidebar.locator("#nav-drawer-close"))
                expect(nav).to_have_attribute("aria-expanded", "false")
                page.wait_for_function("!document.querySelector('#page-chat .composer-menu').closest('[inert]')")
                nav.press("Enter")  # a known keyboard opener, including when WebKit doesn't focus on a tap
                expect(sidebar).to_be_focused()
                page.keyboard.press("Escape")
                expect(nav).to_be_focused()
                expect(nav).to_have_attribute("aria-expanded", "false")
                facts["drawer_round_trip"] = True
            activate(pill)
            expect(main.locator('[data-quiz-id="scale"] .chat-quiz-question')).to_be_focused()
            if stack:
                expect(main.locator(".chat-attachment-preview.visible .attach-name")).to_have_text("notes.txt")
                assert not page.locator("body").evaluate("el => el.classList.contains('keyboard-open')")
                facts["question_focused"] = True
                _shot(page, tmp_path, f"{evidence}-landed")
            if translated:
                page.set_viewport_size({"width": 1800, "height": 900})
                expect(page.locator("html")).to_have_attribute("data-layout", "docked")
                _frames(page)
                wide = facts["wide"] = _closed_words(head, words, remote=True)
                assert not wide["tierCap"] and all(w["width"] >= w["full"] - 0.05 for w in wide["words"]), wide
                facts["wide_fit"] = True
            assert not problems, json.dumps(problems, ensure_ascii=False)
        finally:
            facts["problems"] = problems
            _record(tmp_path, evidence, facts)
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("kind", ["context", "effort"])
def test_value_refresh_preserves_owner_selection_motion(direct_server_with_data, engine, kind, tmp_path):  # noqa: F811
    """A final position alone passes when the text observer cancels the owner's transition."""
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1440, "height": 900}, reduced_motion="no-preference")
        facts = {}
        try:
            assert page.request.post(url + "/api/owner/context-mode", data={"mode": "max"}).status == 200
            assert page.request.post(url + "/api/owner/effort-range", data={"min": "low", "recommended": "high", "max": "max"}).status == 200
            _open_chat(page, url, width=1440)
            selector = f"#page-chat .chat-{'context-mode' if kind == 'context' else 'effort-range'}"
            page.locator(selector + " .chat-capsule-head").click()
            page.wait_for_function("sel => { const el = document.querySelector(sel); return el.dataset.open === 'true' && !el.getAnimations({subtree: true}).length; }", arg=selector)
            _frames(page)
            page.evaluate("""({selector, kind}) => {
                const el = document.querySelector(selector), value = el.querySelector('.chat-capsule-value');
                const mark = el.querySelector(kind === 'context' ? '.chat-context-thumb' : '.chat-effort-rec');
                const sample = () => ({left: parseFloat(getComputedStyle(mark).left), animations: mark.getAnimations().length});
                const probe = window.__selectionMotion = {start: sample(), samples: [], done: false};
                let started = false;
                const observer = new MutationObserver(() => {
                    if (started) return;
                    started = true;
                    // Context keeps the observed word when its saved choice moves. Refresh that same
                    // word during the move: its text observer must still leave the transition alone.
                    if (kind === 'context') value.replaceChildren(document.createTextNode(value.textContent));
                    // Registered after the product observer; sample after its whole microtask turn.
                    queueMicrotask(() => {
                        probe.samples.push(sample());
                        const tick = () => {
                            probe.samples.push(sample());
                            if (probe.samples.length < 24) requestAnimationFrame(tick);
                            else { probe.done = true; observer.disconnect(); }
                        };
                        requestAnimationFrame(tick);
                    });
                });
                if (kind === 'context') observer.observe(mark, {attributes: true, attributeFilter: ['style']});
                else observer.observe(value, {childList: true, characterData: true, subtree: true});
            }""", {"selector": selector, "kind": kind})
            if kind == "context":
                page.locator(selector + ' .chat-seg[data-mode="nano"]').click()
            else:
                page.locator(selector + " .chat-effort-rec").focus()
                page.keyboard.press("ArrowLeft")
            page.wait_for_function("window.__selectionMotion?.done")
            facts = page.evaluate("__selectionMotion")
            if kind == "context":
                assert page.locator(selector + ' .chat-seg[aria-checked="true"]').get_attribute("data-mode") == "nano"
                assert page.locator(selector + " .chat-capsule-value").text_content() == "—"
            assert facts["start"]["animations"] == 0, facts
            assert abs(facts["start"]["left"] - facts["samples"][-1]["left"]) > 1, facts
            assert any(s["animations"] > 0 and abs(s["left"] - facts["samples"][-1]["left"]) > 0.5 for s in facts["samples"]), facts
        finally:
            _record(tmp_path, f"owner-selection-motion-{kind}-{engine}", facts)
            browser.close()
