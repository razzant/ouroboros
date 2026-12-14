"""Before-paint fitting in the real SPA, including the first mount without state.

A read-only row observer is installed by a DOM observer after the actual controls mount.
Its initial/resize deliveries occur after the product's docking-box callback in the same
render update. This is deliberately not a read in the resize event or its first rAF:
those precede ResizeObserver and would reject a fit that is ready before paint.
For a text change inside rAF, the following frame samples the preceding painted state.
The ordinary capsule suite independently covers opening/closing, gestures and RTL.
"""
from __future__ import annotations

import json

import pytest

from tests.test_composer_capsules_browser import LONG_VALUES, _observe_context, _record, _sent
from tests.test_effort_range_browser import _launch, _open_chat, _shot
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401

pytestmark = [pytest.mark.ui_browser]

PROBE = """(inFlowOnly = false) => {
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
            && !n.matches('.chat-scroll-bottom-btn')
            && (!inFlowOnly || !['absolute', 'fixed'].includes(getComputedStyle(n).position)));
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
            problems.extend(_problems(page, room, observed=observed, record=facts)[0])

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
            # No bar, then its bar (the narrowing #5159 met on the cold open, made alone), then the Project rule.
            for overflow in ("hidden", "scroll", ""):
                phase = f"lane-{overflow or 'auto'}"
                _phase(page, phase)
                lanes.append(page.evaluate(LANE, [room, overflow]))
                try:
                    page.wait_for_function(LANE_WRITTEN, arg=[room, lanes[-1]], timeout=5_000)
                except PlaywrightTimeout:
                    problems.append({"phase": phase, "problem": f"the room never wrote the lane its feed draws ({lanes[-1]}px)"})
                judge(observed=lanes[-1] != lanes[-2])  # an unchanged lane leaves the row as it was: nothing to deliver
            # Where scrollbars overlay the page the feed draws no lane and nothing narrows: a gap kept in the facts.
            if not lanes[2] > lanes[1]:
                facts["lane_gap"] = "the feed drew no lane of its own: no narrowing was made"
            assert abs(panel() - 340) < 1, json.dumps({"panel": panel(), "lanes": lanes, "problems": problems})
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
