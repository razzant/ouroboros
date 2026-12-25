"""The effort range control in the real composer (DECISIONS v3 §6; DESIGN "Composer owner controls").

On a real server in Chromium and WebKit: the capsule `Effort <recommended level>` after Subagents and Context
and the context capsule (closed, no range in words) opens inline into the strip — by hover (an
accelerator) and by press (which pins) on a desktop with a mouse, by press alone on a phone; the
mouse may drift a few px and the strip closes ~300 ms after it leaves that zone; Esc closes
and returns focus, an outside press closes. The open strip never takes a second line and stays
inside its row: beside the others on a wide screen, alone while they step aside on a 390 px phone
and in a ~440 px Project pane, scrolling inside itself on a 320 px phone; the pill covers its word
and the band meets the brackets. A drag and the keyboard save the full triple through
the owner endpoint, with primary independent from helper bounds. Each composer
reads only its room; a change made just before Send lands before the
message; Settings → Behavior has no effort section and ends with Startup & background, whose
host fact reads as one plain note; Settings → Agents says Auto or the level in the model name.
"""
from __future__ import annotations

import json
import os
import pathlib
import time

import pytest

from tests import test_subscription_role_routes_browser as roles
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import

pytestmark = [pytest.mark.ui_browser]
subscription_ui = roles.subscription_ui
role_ui = roles.role_ui

CONTROL = "#page-chat .chat-effort-range"
HEAD = f"{CONTROL} .chat-effort-head"
HOVER_MEDIA = "(hover: hover) and (pointer: fine)"
# A strip's morph (capsule_morph.js) has ended: its glass is gone and no control on its line is still leaving.
MORPH_ENDED = ("!el.dataset.morph && !('ownerLeaving' in el.parentElement.dataset)"
               " && !el.parentElement.querySelector('[data-capsule-leaving]')")
# What the morph still holds, for a wait that never saw it end: a product morph that never ends differs from one a
# slow runner ended late only here.
MORPH_STATE = """sel => { const el = document.querySelector(sel), row = el.parentElement;
    return { morph: el.dataset.morph || '', leaving: 'ownerLeaving' in row.dataset, solo: row.dataset.ownerSolo || '',
        marked: [...row.querySelectorAll('[data-capsule-leaving]')].map((n) => n.className),
        animations: row.getAnimations({ subtree: true }).map((a) => ({ on: a.effect?.target?.className || '',
            state: a.playState, time: a.currentTime, progress: a.effect?.getComputedTiming?.().progress ?? null })),
        now: document.timeline.currentTime }; }"""
FACTS = """sel => {
    const el = document.querySelector(sel);
    const rect = (node) => node.getBoundingClientRect();
    const r = rect(el);
    const head = el.querySelector('.chat-effort-head');
    const row = el.parentElement;
    const sub = row.querySelector('.chat-subagents-mode');
    const page = el.closest('#page-chat, .chat-instance-panel');
    const area = page.querySelector('#chat-input-area, .chat-input-area');
    const wrap = area.querySelector('.chat-input-wrap');
    const input = page.querySelector('#chat-input, .chat-input');
    const text = (which) => el.querySelector('.chat-effort-' + which).getAttribute('aria-valuetext');
    const box = (node) => { const b = node ? rect(node) : null; return b && { left: b.left, right: b.right, top: b.top, bottom: b.bottom }; };
    const recSeg = el.querySelector('.chat-effort-seg[data-rec="true"]');
    const strip = el.querySelector('.chat-effort-strip');
    const shown = (node) => Boolean(node) && getComputedStyle(node).display !== 'none';
    return {
        open: el.dataset.open, known: el.dataset.known, saving: el.dataset.saving || 'false',
        expanded: head.getAttribute('aria-expanded'), title: head.title, ariaLabel: head.getAttribute('aria-label') || '',
        top: r.top, left: r.left, right: r.right, width: r.width, height: r.height,
        headWidth: rect(head).width, headHeight: rect(head).height,
        subTop: rect(sub).top, subBottom: rect(sub).bottom, rowRight: rect(row).right,
        subHeight: rect(row.querySelector('.chat-subagents-mode')).height,
        sendHeight: rect(page.querySelector('.chat-send-inline')).height,
        inputTop: rect(input).top,
        docScroll: document.documentElement.scrollWidth > window.innerWidth + 1,
        areaScroll: area.scrollWidth > area.clientWidth + 1 || wrap.scrollWidth > wrap.clientWidth + 1,
        areaHeight: area.offsetHeight,
        reserve: parseFloat(getComputedStyle(page).getPropertyValue('--chat-input-reserve')) || 0,
        headFocused: document.activeElement === head,
        recFocused: document.activeElement === el.querySelector('.chat-effort-rec'),
        recTabIndex: el.querySelector('.chat-effort-rec').tabIndex,
        min: text('min'), rec: text('rec'), max: text('max'),
        hoverMedia: matchMedia('%s').matches,
        fit: el.dataset.fit || '', solo: row.dataset.ownerSolo || '', subShown: shown(sub),
        contextShown: shown(row.querySelector('.chat-context-mode')), label: el.dataset.label || '',
        name: el.querySelector('.chat-capsule-name').textContent, nameShown: shown(el.querySelector('.chat-capsule-name')),
        value: el.querySelector('.chat-capsule-value').textContent, headText: head.textContent,
        rowHeight: rect(row).height, rowTop: rect(row).top,
        extras: el.querySelectorAll('.chat-effort-label, .chat-effort-sep, .chat-effort-reset').length,
        pill: box(el.querySelector('.chat-effort-rec')), seg: box(recSeg), word: box(recSeg?.querySelector('.chat-effort-seg-text')),
        band: box(el.querySelector('.chat-effort-band')), minCap: box(el.querySelector('.chat-effort-min')),
        maxCap: box(el.querySelector('.chat-effort-max')),
        strip: box(strip), body: box(el.querySelector('.chat-capsule-body')),
        stripScrolls: strip.scrollWidth > strip.clientWidth + 1, stripScroll: strip.dataset.scroll || '',
    };
}""" % HOVER_MEDIA


def _evidence_dir(tmp_path: pathlib.Path) -> pathlib.Path:
    target = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    target.mkdir(parents=True, exist_ok=True)
    return target


def _shot(page, tmp_path, name: str) -> None:
    page.screenshot(path=str(_evidence_dir(tmp_path) / f"{name}.png"), animations="disabled")


def _open_chat(page, url: str, *, width: int, height: int = 900, theme: str = "dark") -> None:
    page.add_init_script(f"try {{ localStorage.setItem('ouroboros.theme', '{theme}'); }} catch (e) {{}}")
    page.set_viewport_size({"width": width, "height": height})
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_selector("#chat-input", timeout=30_000)
    # The control paints the one global value once /api/state answered.
    page.wait_for_function(f"() => document.querySelector('{CONTROL}')?.dataset.known === 'true'", timeout=30_000)


def _painted(page) -> list:
    """The page's theme choice and painted palette. A case changes the theme with `window.ouroTheme.set`, as the
    control does: a page the core serves keeps the choice in its installation's cookie from its first load on, so
    a re-seeded `ouroboros.theme` no longer moves it (web/theme.js)."""
    return page.evaluate("() => [window.ouroTheme.choice, document.documentElement.dataset.theme]")


def _facts(page, selector: str = CONTROL) -> dict:
    return page.evaluate(FACTS, selector)


def _wait(page, predicate: str, selector: str = CONTROL, timeout: int = 5_000) -> None:
    page.wait_for_function(f"sel => {{ const el = document.querySelector(sel); return el && ({predicate}); }}",
                           arg=selector, timeout=timeout)


def _segment_center(page, level: str, selector: str = CONTROL) -> tuple[float, float]:
    box = page.locator(f'{selector} [data-effort-seg="{level}"]').bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _assert_strip_geometry(facts: dict) -> None:
    """The pill covers its whole segment and its word with air on both sides; the band, the
    pill and the brackets share one vertical box, and the band's ends are the brackets."""
    pill, seg, word, band = facts["pill"], facts["seg"], facts["word"], facts["band"]
    assert abs(pill["left"] - seg["left"]) <= 0.6 and abs(pill["right"] - seg["right"]) <= 0.6, facts
    assert pill["left"] <= word["left"] - 1.5 and pill["right"] >= word["right"] + 1.5, facts
    for cap in (facts["minCap"], facts["maxCap"], pill):
        assert abs(cap["top"] - band["top"]) <= 0.6 and abs(cap["bottom"] - band["bottom"]) <= 0.6, facts
    assert abs(facts["minCap"]["left"] - band["left"]) <= 0.6 and abs(facts["maxCap"]["right"] - band["right"]) <= 0.6, facts


def _launch(pw, engine: str, *, layout_scrollbars: bool = False, **context):
    from playwright.sync_api import Error as PlaywrightError

    options = {"headless": True}
    if layout_scrollbars and engine == "chromium":
        options["ignore_default_args"] = ["--hide-scrollbars"]
    try:
        browser = getattr(pw, engine).launch(**options)
    except PlaywrightError as exc:
        pytest.skip(f"{engine} is not installed: {exc}")
    return browser, browser.new_page(**context)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_desktop_hover_opens_press_pins_escape_and_outside_close(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1440, "height": 900})
        try:
            _open_chat(page, url, width=1440)
            closed = _facts(page)
            assert closed["hoverMedia"] is True, closed
            assert closed["open"] == "false" and closed["expanded"] == "false", closed
            # A labelled capsule of the other capsules' height on their row: ring, Effort and the recommended
            # level, and no range in words (the ring and the button's name carry it).
            assert abs(closed["height"] - 32) <= 1 and closed["headHeight"] >= 29, closed
            assert (closed["name"], closed["value"], closed["headText"]) == ("Effort", "Medium", "EffortMedium"), closed
            assert abs(closed["top"] - closed["subTop"]) <= 2, closed
            assert closed["recTabIndex"] == -1, "closed handles are out of the tab order"
            assert closed["ariaLabel"] == "Primary effort: Medium; subagents Low–High." and not closed["title"], \
                ("the button's name says the range; no hover-only title (the hint says it, DESIGN Hints)", closed)
            assert closed["extras"] == 0, "no title word of the strip's own, no separator element, no reset"
            _shot(page, tmp_path, f"composer-closed-{engine}-dark")
            # Hover opens after ~160 ms; at this width the strip stays beside the other capsules.
            page.hover(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            page.wait_for_timeout(500)  # the open animation
            opened = _facts(page)
            assert opened["fit"] == "inline" and opened["solo"] == "" and opened["subShown"] and opened["contextShown"], opened
            assert opened["label"] == "true" and opened["nameShown"], "a wide row keeps the name beside the strip"
            assert abs(opened["top"] - opened["subTop"]) <= 2, opened
            # Contained: inside its row, on the row's one line, nothing scrolls the page.
            assert opened["right"] <= opened["rowRight"] + 1 and not opened["docScroll"] and not opened["areaScroll"], opened
            assert abs(opened["rowHeight"] - closed["rowHeight"]) <= 1, (opened, closed)
            assert opened["recTabIndex"] == 0, opened
            _assert_strip_geometry(opened)
            _shot(page, tmp_path, f"composer-open-{engine}-dark")
            # The mouse may drift a few px off the capsule: the strip stays open.
            page.mouse.move(opened["right"] + 4, opened["top"] + opened["height"] / 2)
            page.wait_for_timeout(700)
            assert _facts(page)["open"] == "true", "the zone keeps the strip open"
            # Leaving the zone closes it ~300 ms later, not at once: measured in the page, so a slow runner cannot
            # read it early or late.
            page.evaluate("""sel => {
                const el = document.querySelector(sel);
                addEventListener('pointermove', () => { window.__left = performance.now(); }, { once: true, capture: true });
                new MutationObserver((_records, watcher) => {
                    if (el.dataset.open === 'false') { window.__closed = performance.now(); watcher.disconnect(); }
                }).observe(el, { attributes: true, attributeFilter: ['data-open'] });
            }""", CONTROL)
            page.mouse.move(20, 200)
            _wait(page, "el.dataset.open === 'false'", timeout=3_000)
            page.wait_for_function("() => window.__closed !== undefined && window.__left !== undefined")
            delay = page.evaluate("() => window.__closed - window.__left")
            assert 250 <= delay <= 1_000, ("closes about 300 ms after leaving the zone", delay)
            # A mouse press on a level of a hover-opened strip does not hold it open afterwards.
            page.hover(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            page.wait_for_timeout(450)
            x, y = _segment_center(page, "medium")
            page.mouse.click(x, y)
            page.mouse.move(20, 200)
            _wait(page, "el.dataset.open === 'false'", timeout=3_000)
            # Hover again, then a press pins it: leaving no longer closes.
            page.hover(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            page.click(HEAD)
            page.mouse.move(20, 200)
            page.wait_for_timeout(1300)  # far longer than the close an unpinned strip would get
            assert _facts(page)["open"] == "true", "pinned: leaving does not close"
            # Esc closes and returns focus to the button.
            page.keyboard.press("Escape")
            _wait(page, "el.dataset.open === 'false'")
            assert _facts(page)["headFocused"] is True
            # Enter opens and focuses the recommended handle; an outside press closes.
            page.keyboard.press("Enter")
            _wait(page, "el.dataset.open === 'true'")
            assert _facts(page)["recFocused"] is True
            page.mouse.click(400, 300)
            _wait(page, "el.dataset.open === 'false'")
            # Light theme, for the eye: chosen as Settings → Appearance does, then a fresh page.
            page.evaluate("() => window.ouroTheme.set('light')")
            page.reload(wait_until="domcontentloaded")
            page.wait_for_function(f"() => document.querySelector('{CONTROL}')?.dataset.known === 'true'", timeout=30_000)
            assert _painted(page) == ["light", "light"], "the light shots show the light theme"
            _shot(page, tmp_path, f"composer-closed-{engine}-light")
            page.click(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            page.wait_for_timeout(450)
            _shot(page, tmp_path, f"composer-open-{engine}-light")
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_tight_row_keeps_one_line_while_the_strip_closes(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """A row just wide enough for the strip beside the other capsules at a tighter padding (a narrow
    window, a Project pane): closing animates the strip away without ever wrapping the row."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1440, "height": 900})
        try:
            _open_chat(page, url, width=1440)
            # Narrow the composer row until the strip only fits beside the other capsules below full padding. Where that
            # happens depends on what the row holds (since the room's Model capsule leads it, 7d65f99394, a docked
            # window of about 1180-1220 px), so the sweep covers every docked desktop width rather than one band: 1440 down to
            # 720, the narrowest docked window (docs/DESIGN.md "One layout switch"; narrower is the stack layout).
            for width in range(1440, 719, -8):
                page.set_viewport_size({"width": width, "height": 900})
                page.click(HEAD)
                _wait(page, "el.dataset.open === 'true'")
                pad = page.evaluate(f"() => parseFloat(document.querySelector('{CONTROL}').style.getPropertyValue('--capsule-seg-pad'))")
                fit = _facts(page)["fit"]
                if fit == "inline" and pad < 8:
                    break
                page.keyboard.press("Escape")
                _wait(page, "el.dataset.open === 'false'")
            else:
                pytest.fail("no docked viewport between 1440 and 720 px gave an inline strip below full padding")
            closed_height = page.evaluate(f"() => document.querySelector('{CONTROL}').parentElement.getBoundingClientRect().height")
            heights = page.evaluate(f"""() => new Promise((resolve) => {{
                const row = document.querySelector('{CONTROL}').parentElement;
                const seen = [];
                const sample = () => {{ seen.push(row.getBoundingClientRect().height); if (seen.length < 40) requestAnimationFrame(sample); else resolve(seen); }};
                document.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Escape' }}));
                requestAnimationFrame(sample);
            }})""")
            assert max(heights) <= closed_height + 1, (closed_height, heights)
        finally:
            browser.close()


@pytest.mark.parametrize("engine,width", [("chromium", 390), ("webkit", 390), ("chromium", 360)])
def test_phone_press_opens_alone_on_the_line_while_the_others_step_aside(direct_server_with_data, engine, width, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": width, "height": 800}, is_mobile=True, has_touch=True)
        try:
            _open_chat(page, url, width=width, height=800)
            closed = _facts(page)
            assert closed["hoverMedia"] is False, closed
            assert abs(closed["subHeight"] - closed["sendHeight"]) <= 1, closed
            assert abs(closed["height"] - closed["sendHeight"]) <= 1, "the round button keeps the capsules' height"
            assert closed["top"] < closed["inputTop"] and not closed["docScroll"] and not closed["areaScroll"], closed
            _shot(page, tmp_path, f"composer-phone-{width}-closed-{engine}")
            page.tap(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            # The opening frame already has every mark on its word: nothing slides into place.
            _assert_strip_geometry(_facts(page))
            # While the strip grows (capsule_morph.js) the controls that step aside still stand where they were,
            # fading out of the line's flow (`data-capsule-leaving`), and they leave only when their fade has
            # finished; on a slow runner that comes later than any fixed wait. Measure once the morph has ended.
            try:
                _wait(page, MORPH_ENDED)
            except PlaywrightTimeout:
                pytest.fail(f"the strip's morph never ended: {page.evaluate(MORPH_STATE, CONTROL)}")
            opened = _facts(page)
            # Alone on one line; wider platform fonts may require internal scrolling even at
            # 360 px. DESIGN's fit is measured, never a viewport breakpoint.
            assert opened["fit"] in ("solo", "overflow") and opened["solo"] == "effort", opened
            assert not opened["subShown"] and not opened["contextShown"], (
                {k: opened[k] for k in ("fit", "solo", "subShown", "contextShown")}, opened)
            assert abs(opened["rowHeight"] - closed["rowHeight"]) <= 1, (opened, closed)
            assert abs(opened["areaHeight"] - closed["areaHeight"]) <= 1, (opened, closed)
            assert opened["right"] <= opened["rowRight"] + 1, opened
            assert not opened["docScroll"] and not opened["areaScroll"], opened
            assert opened["stripScrolls"] is (opened["fit"] == "overflow"), opened
            assert opened["word"]["left"] >= max(opened["strip"]["left"], opened["body"]["left"]) - 0.5, opened
            assert opened["word"]["right"] <= min(opened["strip"]["right"], opened["body"]["right"]) + 0.5, opened
            assert opened["top"] < opened["inputTop"], opened
            _assert_strip_geometry(opened)
            _shot(page, tmp_path, f"composer-phone-{width}-open-{engine}")
            # A tap outside closes and brings the others back at once.
            page.tap("#chat-messages")
            _wait(page, "el.dataset.open === 'false'")
            back = _facts(page)
            assert back["subShown"] and back["contextShown"] and back["solo"] == "" and back["fit"] == "", back
            assert abs(back["rowHeight"] - closed["rowHeight"]) <= 1, (back, closed)
            page.tap(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            page.tap(HEAD)
            _wait(page, "el.dataset.open === 'false'")
        finally:
            browser.close()


def test_project_pane_strip_stands_alone_and_keeps_its_own_value(direct_server_with_data, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    from ouroboros.projects_registry import create_project

    url = direct_server_with_data["url"]
    create_project(direct_server_with_data["data_dir"], "pane", name="Pane")
    panel = "#panel-pchat-pane .chat-effort-range"
    with sync_playwright() as pw:
        browser, page = _launch(pw, "chromium", viewport={"width": 1440, "height": 900})
        try:
            _open_chat(page, url, width=1440)
            page.click('.nav-project-row[data-project-id="pane"]')
            page.wait_for_selector("#project-panel:not([hidden])", timeout=30_000)
            page.wait_for_function(f"() => document.querySelector('{panel}')?.dataset.known === 'true'", timeout=30_000)
            main, pane = _facts(page), _facts(page, panel)
            assert (main["min"], main["rec"], main["max"]) == (pane["min"], pane["rec"], pane["max"]), (main, pane)
            width = page.locator("#project-panel").bounding_box()["width"]
            assert 340 <= width <= 440.5, width
            closed = _facts(page, panel)
            # The strip would stand alone here, so hovering does not open it under a still mouse:
            # the press opens it (pinned), and that press saves nothing.
            saves = []
            page.on("request", lambda r: saves.append(r.url) if r.url.endswith("/api/owner/effort-range") else None)
            page.hover(f"{panel} .chat-effort-head")
            page.wait_for_timeout(450)
            assert _facts(page, panel)["open"] == "false", "no hover-open where the others would step aside"
            page.mouse.down()
            page.mouse.up()
            _wait(page, "el.dataset.open === 'true'", panel)
            page.wait_for_timeout(300)
            assert saves == [], saves
            page.wait_for_timeout(300)
            opened = _facts(page, panel)
            assert opened["fit"] == "solo" and not opened["subShown"] and not opened["contextShown"], opened
            assert abs(opened["rowHeight"] - closed["rowHeight"]) <= 1, (opened, closed)
            assert opened["right"] <= opened["rowRight"] + 1 and not opened["areaScroll"] and not opened["docScroll"], opened
            assert opened["top"] < opened["inputTop"], opened
            _assert_strip_geometry(opened)
            _shot(page, tmp_path, "composer-project-pane-open-chromium")
            # A change in the pane remains there after authoritative readback.
            page.focus(f"{panel} .chat-effort-max")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range") and r.status == 200, timeout=30_000):
                page.keyboard.press("ArrowRight")
            _wait(page, "el.getAttribute('aria-valuetext') !== 'High'", f"{panel} .chat-effort-max")
            page.reload(wait_until="domcontentloaded")
            page.wait_for_function(f"() => document.querySelector('{CONTROL}')?.dataset.known === 'true'")
            assert _facts(page)["max"] == "High"
            page.click('.nav-project-row[data-project-id="pane"]')
            page.wait_for_function(f"() => document.querySelector('{panel}')?.dataset.known === 'true'")
            assert _facts(page, panel)["max"] == "X-High"
        finally:
            browser.close()


def test_drag_and_keyboard_save_the_full_triple_and_reload_reads_it_back(direct_server_with_data, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, "chromium", viewport={"width": 1440, "height": 900})
        try:
            _open_chat(page, url, width=1440)
            page.click(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            page.wait_for_timeout(450)
            before = _facts(page)
            assert (before["min"], before["rec"], before["max"]) == ("Low", "Medium", "High"), before
            # Drag the max bracket up to Ultra: the full triple is posted once the pointer lifts.
            cap = page.locator(f"{CONTROL} .chat-effort-max").bounding_box()
            x, y = _segment_center(page, "ultra")
            page.mouse.move(cap["x"] + cap["width"] / 2, cap["y"] + cap["height"] / 2)
            page.mouse.down()
            page.mouse.move(x, y, steps=8)
            saved = []
            page.on("response", lambda r: saved.append(r) if r.url.endswith("/api/owner/effort-range") else None)
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range"), timeout=30_000) as waited:
                page.mouse.up()
            assert waited.value.status == 200, waited.value.text()
            assert json.loads(waited.value.request.post_data) == {"min": "low", "recommended": "medium", "max": "ultra"}
            _wait(page, "(el.dataset.saving || 'false') === 'false'")
            after = _facts(page)
            assert (after["min"], after["rec"], after["max"]) == ("Low", "Medium", "Ultra"), after
            # A level tap sets primary both inside and outside the helper range.
            x, y = _segment_center(page, "xhigh")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range"), timeout=30_000) as waited:
                page.mouse.click(x, y)
            assert json.loads(waited.value.request.post_data) == {"min": "low", "recommended": "xhigh", "max": "ultra"}
            x, y = _segment_center(page, "none")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range"), timeout=30_000) as waited:
                page.mouse.click(x, y)
            assert json.loads(waited.value.request.post_data) == {"min": "low", "recommended": "none", "max": "ultra"}
            # Keyboard: primary and helper bounds move independently.
            page.focus(f"{CONTROL} .chat-effort-rec")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range"), timeout=30_000) as waited:
                page.keyboard.press("ArrowRight")
            assert json.loads(waited.value.request.post_data) == {"min": "low", "recommended": "low", "max": "ultra"}
            page.focus(f"{CONTROL} .chat-effort-min")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range"), timeout=30_000) as waited:
                page.keyboard.press("End")
            assert json.loads(waited.value.request.post_data) == {"min": "ultra", "recommended": "low", "max": "ultra"}
            _shot(page, tmp_path, "composer-open-changed-chromium")
            # Moving primary below the helper interval leaves both brackets at Ultra.
            pill = page.locator(f"{CONTROL} .chat-effort-rec").bounding_box()
            page.mouse.move(pill["x"] + pill["width"] / 2, pill["y"] + pill["height"] / 2)
            page.mouse.down()
            x, y = _segment_center(page, "none")
            page.mouse.move(x, y, steps=10)
            _wait(page, "el.querySelector('.chat-effort-min').getAttribute('aria-valuetext') === 'Ultra'")
            x, y = _segment_center(page, "medium")
            page.mouse.move(x, y, steps=6)
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range"), timeout=30_000) as waited:
                page.mouse.up()
            assert json.loads(waited.value.request.post_data) == {"min": "ultra", "recommended": "medium", "max": "ultra"}
            _wait(page, "(el.dataset.saving || 'false') === 'false'")
            _assert_strip_geometry(_facts(page))
            # A reload reads the saved value back from /api/state.
            page.reload(wait_until="domcontentloaded")
            page.wait_for_function(f"() => document.querySelector('{CONTROL}')?.dataset.known === 'true'", timeout=30_000)
            reloaded = _facts(page)
            assert (reloaded["min"], reloaded["rec"], reloaded["max"]) == ("Ultra", "Medium", "Ultra"), reloaded
            page.click(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            # A refused save: the server's sentence, the control back at the server's value.
            page.route("**/api/owner/effort-range", lambda route: route.fulfill(
                status=400, content_type="application/json",
                body=json.dumps({"error": "Effort range refused by the test.", "saved": False, "code": "effort_range_invalid"})))
            page.focus(f"{CONTROL} .chat-effort-min")
            page.keyboard.press("ArrowLeft")
            page.wait_for_selector(".toast", timeout=10_000)
            assert "Effort range refused by the test." in page.locator(".toast").first.inner_text()
            _wait(page, "el.querySelector('.chat-effort-max').getAttribute('aria-valuetext') === 'Ultra'")
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_320_px_phone_scrolls_the_strip_inside_the_control(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 320, "height": 640}, is_mobile=True, has_touch=True)
        try:
            _open_chat(page, url, width=320, height=640)
            closed = _facts(page)
            page.tap(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            _assert_strip_geometry(_facts(page))
            # The siblings fade out during the morph. Its completion, not 300 ms on the test runner,
            # decides when their resting display/overflow can be measured (especially in WebKit).
            _wait(page, "!el.hasAttribute('data-morph')")
            opened = _facts(page)
            assert opened["fit"] == "overflow" and not opened["subShown"], opened
            assert opened["stripScrolls"] and opened["stripScroll"] in ("start", "middle"), opened
            assert not opened["docScroll"] and not opened["areaScroll"], opened
            assert abs(opened["rowHeight"] - closed["rowHeight"]) <= 1, (opened, closed)
            assert opened["headWidth"] > 20, "the ring stays"
            _assert_strip_geometry(opened)
            read_fade = f"""() => {{
                const s = document.querySelector('{CONTROL} .chat-effort-strip');
                const cs = getComputedStyle(s);
                return {{
                    shared: s.classList.contains('scroll-fade-x'),
                    edge: cs.getPropertyValue('--scroll-fade-inline-edge').trim(),
                    space3: cs.getPropertyValue('--space-3').trim(),
                    mask: cs.maskImage !== 'none' ? cs.maskImage : cs.webkitMaskImage,
                }};
            }}"""
            fade = page.evaluate(read_fade)
            assert fade["shared"] and fade["space3"] == "12px" and fade["edge"] in ("12px", "var(--space-3)"), fade
            assert "linear-gradient" in fade["mask"], fade
            _shot(page, tmp_path, f"composer-phone-320-open-{engine}")
            # The hidden end is reached by scrolling; a tap sets primary without moving bounds.
            page.evaluate(f"() => {{ const s = document.querySelector('{CONTROL} .chat-effort-strip'); s.scrollLeft = s.scrollWidth; }}")
            _wait(page, "el.querySelector('.chat-effort-strip').dataset.scroll === 'end'")
            end_fade = page.evaluate(read_fade)
            assert "linear-gradient" in end_fade["mask"], end_fade
            if opened["stripScroll"] == "start":
                assert end_fade["mask"] != fade["mask"], (fade, end_fade)
            x, y = _segment_center(page, "ultra")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range"), timeout=30_000) as waited:
                page.touchscreen.tap(x, y)
            assert json.loads(waited.value.request.post_data)["recommended"] == "ultra"
            assert json.loads(waited.value.request.post_data)["max"] == "high"
        finally:
            browser.close()


def test_a_change_made_before_send_lands_before_the_message(direct_server_with_data):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, "chromium", viewport={"width": 1440, "height": 900})
        try:
            page.add_init_script("""(() => {
                window.__sends = [];
                const send = WebSocket.prototype.send;
                WebSocket.prototype.send = function (data) {
                    try { const frame = JSON.parse(data); if (frame.type === 'chat') window.__sends.push({ at: Date.now(), content: frame.content }); } catch (e) {}
                    return send.call(this, data);
                };
                const fetch_ = window.fetch;
                window.fetch = async (...args) => {
                    const response = await fetch_(...args);
                    if (String(args[0]).endsWith('/api/owner/effort-range')) window.__effortSaved = Date.now();
                    return response;
                };
            })();""")
            _open_chat(page, url, width=1440)

            # The save is held open by the test until Send has been asked to wait for it.
            held = []
            page.route("**/api/owner/effort-range", lambda route: held.append(route))
            page.click(HEAD)
            _wait(page, "el.dataset.open === 'true'")
            page.focus(f"{CONTROL} .chat-effort-rec")
            page.keyboard.press("ArrowRight")
            page.wait_for_function("() => true")  # let the request reach the route
            deadline = time.time() + 10
            while not held and time.time() < deadline:
                page.wait_for_timeout(50)
            assert held, "the gesture end posted the triple"
            page.fill("#chat-input", "use the new level")
            page.keyboard.press("Enter")
            # Send waits for the save: the button says so, the field keeps the draft meanwhile.
            page.wait_for_function("() => document.querySelector('#chat-send').textContent === 'Saving'", timeout=5_000)
            assert page.locator("#chat-input").input_value() == "use the new level"
            assert page.evaluate("() => window.__sends.length") == 0
            held[0].continue_()
            page.wait_for_function("() => window.__sends.length === 1", timeout=10_000)
            order = page.evaluate("() => ({ sent: window.__sends[0].at, saved: window.__effortSaved })")
            assert order["saved"] and order["sent"] >= order["saved"], order
            assert page.locator("#chat-input").input_value() == ""
        finally:
            browser.close()


def test_settings_has_no_effort_row_and_this_computer_says_one_plain_startup_note(direct_server_with_data, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    from tests.settings_browser_helpers import open_settings

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, "chromium", viewport={"width": 1440, "height": 900})
        try:
            _open_chat(page, url, width=1440)
            # The range lives in the composer alone: no row of Settings names it, and Permissions and checks draws none.
            keys = page.evaluate("async () => (await import('/static/modules/settings_rows.js')).ROWS.flatMap((row) => row.keys)")
            assert keys and not [key for key in keys if key.startswith("OUROBOROS_EFFORT_")], keys
            level = open_settings(page, "permissions")
            level.locator('[data-setting-row="OUROBOROS_RUNTIME_MODE"]').wait_for(state="visible")
            assert level.locator(".settings-card-title", has_text="Reasoning Effort").count() == 0
            assert page.locator("[data-effort-range-summary]").count() == 0
            # This test host is not the packaged desktop app: both switches are off and disabled, and the one reason
            # is said once, as a plain note under the two rows it speaks for.
            open_settings(page, "computer")
            page.wait_for_selector("[data-autostart-settings]:not([hidden])", timeout=20_000)
            page.wait_for_selector("[data-autostart-shared-note]:not([hidden])", timeout=20_000)
            facts = page.evaluate("""() => {
                const card = document.querySelector('#page-settings [data-autostart-settings]');
                const note = card.querySelector('[data-autostart-shared-note]');
                const boxes = [...card.querySelectorAll('input[role="switch"]')];
                return {
                    first: card.parentElement.querySelector('.settings-card') === card,
                    rows: [...card.querySelectorAll('[data-setting-row]')].map((row) => row.dataset.settingRow),
                    note: note.textContent,
                    noteTone: note.dataset.tone || '',
                    noteDot: getComputedStyle(note, '::before').content,
                    noteColor: getComputedStyle(note).color,
                    metaColor: getComputedStyle(card.querySelector('[data-setting-meta]').parentElement).color,
                    rowsHidden: [...card.querySelectorAll('[data-autostart-status], [data-background-status]')].every((el) => el.hidden),
                    describedBy: boxes.map((box) => box.getAttribute('aria-describedby')),
                    disabled: boxes.map((box) => box.disabled),
                    checked: boxes.map((box) => box.checked),
                };
            }""")
            assert facts["first"], "Start and background is the first card of Host computer"
            assert facts["rows"] == ["computer:autostart", "OUROBOROS_DESKTOP_KEEP_RUNNING"], facts
            assert facts["note"] == "Available only when the host runs the packaged desktop app.", facts
            assert facts["noteTone"] == "" and facts["noteDot"] in ("none", "normal", ""), facts
            assert facts["noteColor"] == facts["metaColor"], "a fact in meta ink, not a warning colour"
            assert facts["rowsHidden"] and facts["describedBy"] == ["settings-autostart-note"] * 2, facts
            assert facts["disabled"] == [True, True] and facts["checked"] == [False, False], facts
            page.locator("[data-autostart-settings]").scroll_into_view_if_needed()
            _shot(page, tmp_path, "settings-computer-startup-chromium")
        finally:
            browser.close()


@pytest.mark.parametrize("width", [1360, 390])
def test_agents_rows_say_auto_or_the_level_in_the_model_name(role_ui, tmp_path, width):
    from playwright.sync_api import expect

    ui = role_ui
    roles.configure_mixed(ui)
    items = ui["settings"]["OUROBOROS_SUBAGENTS"]["items"]
    items[1]["route"] = {"kind": "api_model", "target_id": "claudexor::agy=gemini-3.7-flash-xhigh"}
    items[2]["route"] = {"kind": "agent_session", "target_id": "cursor=gpt-5.6-sol-high-fast", "credential_profile_id": "personal"}
    ui["page"].set_viewport_size({"width": width, "height": 900})
    page = roles.open_agents(ui)
    plain = roles.open_agent(ui, "native", fresh=False)
    expect(plain.locator('[data-subagent-field="effort"] option[value=""]')).to_have_text("Auto (reviews at the top of the chat range)")
    reviewer = plain.locator('[data-subagent-field="review_eligible"]')
    expect(reviewer).to_be_checked()
    reviewer.press("Space")
    expect(reviewer).not_to_be_checked()
    expect(plain.locator('[data-subagent-field="effort"] option[value=""]')).to_have_text("Auto (work’s effort)")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    _shot(page, tmp_path, f"settings-agents-effort-auto-{width}")
    for agent_id, expected in (("direct", "X-High · in the model name"), ("agent", "High · in the model name")):
        row = roles.open_agent(ui, agent_id, fresh=False)
        expect(row.locator("[data-subagent-effort-named]")).to_have_text(expected)
        assert row.locator('[data-subagent-field="effort"]').count() == 0, "a named row offers no select"
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        _shot(page, tmp_path, f"settings-agents-effort-{agent_id}-{width}")


@pytest.mark.parametrize("engine,touch", [("chromium", False), ("webkit", True)])
def test_room_cognition_is_independent_and_survives_project_switch(direct_server_with_data, tmp_path, engine, touch):  # noqa: F811 - fixture import
    """Main and two Projects keep their own values; primary can sit below both helper bounds."""
    import urllib.request
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]

    def request(path, body=None):
        req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read())

    original = {"min": "high", "recommended": "max", "max": "ultra"}
    request("/api/owner/effort-range", original)
    alpha = request("/api/projects", {"id": "cognition-alpha", "name": "Cognition Alpha"})["project"]
    beta = request("/api/projects", {"id": "cognition-beta", "name": "Cognition Beta"})["project"]
    request("/api/owner/effort-range", {"min": "low", "recommended": "medium", "max": "high"})
    # Hide these rooms from the bounded state projection: the addressed read remains authoritative.
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1440, "height": 900}, has_touch=touch)
        try:
            page.route("**/api/state", lambda route: route.fulfill(json={
                **route.fetch().json(), "projects": [],
            }))
            _open_chat(page, url, width=1440)

            def open_room(project):
                page.evaluate("project => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project}}))", project)
                selector = f"#panel-pchat-{project['id']}"
                page.wait_for_function("sel => document.querySelector(sel + ' .chat-effort-range')?.dataset.known === 'true'", arg=selector)
                return selector

            panel = open_room(alpha)
            if touch:
                page.set_viewport_size({"width": 390, "height": 844})
            context = f"{panel} .chat-context-mode"
            page.locator(f"{context} .chat-capsule-head").tap() if touch else page.click(f"{context} .chat-capsule-head")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/context-mode")) as changed:
                page.locator(f'{context} [data-mode="low"]').tap() if touch else page.click(f'{context} [data-mode="low"]')
            assert changed.value.status == 200, changed.value.text()
            assert json.loads(changed.value.request.post_data) == {"mode": "low", "project_id": alpha["id"]}
            page.keyboard.press("Escape")
            effort = f"{panel} .chat-effort-range"
            page.focus(f"{effort} .chat-effort-head")
            page.keyboard.press("Enter")
            page.focus(f"{effort} .chat-effort-rec")
            with page.expect_response(lambda r: r.url.endswith("/api/owner/effort-range")) as changed:
                page.keyboard.press("Home")
            assert changed.value.status == 200, changed.value.text()
            body = json.loads(changed.value.request.post_data)
            assert body == {**original, "recommended": "none", "project_id": alpha["id"]}
            _wait(page, "el.dataset.saving === 'false'", effort)
            assert (_facts(page, effort)["min"], _facts(page, effort)["rec"], _facts(page, effort)["max"]) == ("High", "None", "Ultra")
            _shot(page, tmp_path, f"cognition-primary-outside-range-{engine}")
            second = open_room(beta)
            assert _facts(page, f"{second} .chat-effort-range")["rec"] == "Max"
            assert page.locator(f"{second} .chat-context-mode").get_attribute("data-context-mode") == "max"
            panel = open_room(alpha)
            assert _facts(page, f"{panel} .chat-effort-range")["rec"] == "None"
            assert page.locator(f"{panel} .chat-context-mode").get_attribute("data-context-mode") == "low"
            main = request("/api/state")
            assert main["context_mode"] == "max" and main["effort_range"]["recommended"] == "medium"
            assert request(f"/api/projects?chat_id={beta['chat_id']}")["projects"][0]["cognition"]["effort_range"] == original
        finally:
            browser.close()
