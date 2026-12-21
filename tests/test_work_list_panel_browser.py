"""The room's work list is one floating sheet of its own material (DESIGN "Room work status", principle 2).

The real SPA (room_work.js, room_work.css, ui.css) in Chromium and WebKit over the controlled transport of
``tests/test_room_work_browser.py``: Main and a Project, light and dark, at a window and at a phone's width, with the
awkward names and actions the product really shows. Four oracles; the geometry and material ones are falsified in-test
(a translucent sheet and a wrong edge must fail them) and the rest by the recorded source mutations:

* geometry: the sheet hangs under the capsules, from the status capsule to the bar's last control (at most a reading
  column wide), a gap below the capsule, and follows the bar when it resizes;
* material: its own opaque sheet, float shadow and sheet radius, the same whatever its ARIA role, and no pixel of what
  lies under it shows through (a differential screenshot over deliberately loud content), nor through a row's menu;
* containment: names clamp, targets stay inside the sheet and reachable, nothing overflows sideways;
* behaviour: Escape, an outside press and leaving close it and return focus; reduced motion draws no entrance or fold.

Screenshots and the facts read in the page go to ``OUROBOROS_UI_EVIDENCE_DIR`` when it is set.
"""
from __future__ import annotations

import io
import json
import time
from urllib.parse import urlparse

import pytest
from PIL import Image, ImageChops

from tests._phone_room_shared import VIEWPORT, boot, offer_update, telegram_page, telegram_sdk
from tests.test_design_system_gate_browser import seed_page
from tests.test_room_work_browser import (
    LONGER_NAME, LONG_NAME, PROJECT, Transport, activity, capture, evidence, facts, open_project, progress, quiz_detail,
    reading, room_ui, row as work_row, settle_frames, settle_unfold, subscription_ui, trigger, wait_facts, waited,
)

pytestmark = [pytest.mark.ui_browser]
__all__ = ["room_ui", "subscription_ui"]

# One read of the open sheet, its bar and the capsules it hangs from, in CSS pixels.
_SHEET = """(scope) => {
    const root = scope === 'main' ? document.querySelector('#page-chat') : document.querySelector('#project-panel');
    const bar = scope === 'main' ? root.querySelector('.chat-page-header') : root.querySelector('.project-panel-bar');
    const sheet = root.querySelector('.rw-shade:not(.cx-shade)');  // the list, not the consciousness chip's Shade
    const capsule = bar.querySelector('.app-page-title-row');
    const box = (el) => { const r = el.getBoundingClientRect(); return { x: r.x, y: r.y, r: r.right, b: r.bottom, w: r.width, h: r.height }; };
    const shown = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
    const controls = [...bar.querySelectorAll('button, summary')].filter((el) => shown(el) && !capsule.contains(el)
        && !el.closest('.rw-shade-anchor'));
    const style = getComputedStyle(sheet);
    const probe = (css) => { const el = document.body.appendChild(document.createElement('i'));
        el.style.cssText = css; const s = getComputedStyle(el);
        const out = { color: s.backgroundColor, image: s.backgroundImage, shadow: s.boxShadow, radius: s.borderTopLeftRadius };
        el.remove(); return out; };
    const rows = [...sheet.querySelectorAll('.rw-row')].map((row) => ({ id: row.dataset.id, ...box(row),
        name: (() => { const n = row.querySelector('.rw-name'); return { ...box(n), clipped: n.scrollHeight > n.clientHeight + 1,
            wide: n.scrollWidth > n.clientWidth + 1 }; })(),
        controls: [...row.querySelectorAll('.rw-pill, .rw-more')].filter(shown).map((el) => ({ cls: el.className, ...box(el) })) }));
    const alpha = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); const p = m ? m[1].split(/[ ,/]+/).filter(Boolean) : [];
        return p.length > 3 ? parseFloat(p[3]) : 1; };
    return {
        bar: box(bar), capsule: box(capsule), sheet: box(sheet), end: Math.max(...controls.map((el) => el.getBoundingClientRect().right)),
        rows, viewport: { w: innerWidth, h: innerHeight },
        overflowX: sheet.scrollWidth - sheet.clientWidth, pageOverflow: document.documentElement.scrollWidth - innerWidth,
        material: { color: style.backgroundColor, image: style.backgroundImage, shadow: style.boxShadow,
            radii: [style.borderTopLeftRadius, style.borderTopRightRadius, style.borderBottomRightRadius, style.borderBottomLeftRadius],
            alpha: alpha(style.backgroundColor), backdrop: style.backdropFilter || style.webkitBackdropFilter || 'none' },
        expected: { sheet: probe('background: var(--sheet-float); box-shadow: var(--elev-float); border-radius: var(--radius-sheet)') },
        reachable: [...sheet.querySelectorAll('.rw-main, .rw-more, .rw-pill')].filter(shown).every((el) => {
            const r = el.getBoundingClientRect(); const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
            return Boolean(hit) && (hit === el || el.contains(hit)); }),
    };
}"""

# Loud content under the sheet: the whole feed (Main's by its id, a Project's by its class) and everything in it, its
# bubbles, cards and the gaps between them, in colours no neutral sheet can be mistaken for, so the strip read under the
# sheet changes wherever the sheet's length puts it.
_LOUD = """() => {
    const style = document.createElement('style'); style.id = 'loud-under-the-list';
    style.textContent = `:is(#chat-messages, .chat-messages) * { background: #ff00ff !important; color: #00ff00 !important; }
        :is(#chat-messages, .chat-messages) { background: #ffff00 !important; }`;
    document.head.appendChild(style);
}"""
_CALM = "() => document.getElementById('loud-under-the-list')?.remove()"


def _transport(page):
    history = {1: [*reading(14), progress("rw-live", "Comparing the cited pages.", 30, suggested_name=LONGER_NAME),
                   progress("rw-pausing", "Collecting appendix evidence.", 31, suggested_name="Collect appendix evidence"),
                   *reading(6, 32, "Later")],
               42: [*reading(12, 0, "Project"), progress("p-live", "Reading the archive.", 30,
                                                          suggested_name=LONG_NAME)]}
    return Transport(page, history=history, projects=[PROJECT], details={
        "rw-far": {"task_id": "rw-far", "status": "running", "suggested_name": "Index the archived notes"}},
        activities=[activity("rw-live"), activity("rw-pausing", "budget_paused", pause_cause="owner"),
                    activity("rw-far", "queued"),
                    activity("p-live", chat_id=42, project_id=PROJECT["id"]),
                    activity("p-hold", "queued", chat_id=42, project_id=PROJECT["id"],
                             project_admission_hold={"label": "Waiting for Project access"})])


def _open(ui, *, width, height, theme, room, history_fails=False, panic_unread=False, question=False, scripts=(),
          **page_options):
    """The app in its own page (its window, theme and motion preference are the test's), the room's list still closed;
    `scripts` run in the page before its own."""
    page = ui["new_page"](viewport={"width": width, "height": height}, color_scheme=theme, **page_options)
    for script in scripts:
        page.add_init_script(script)
    transport = _transport(page)
    if question:  # each room has a question waiting on the owner: its row's View question is the action under test
        transport.activities += [activity("rw-ask", **waited("q-main")),
                                 activity("p-ask", chat_id=42, project_id=PROJECT["id"], **waited("q-proj"))]
        transport.details.update({"rw-ask": quiz_detail("rw-ask", "q-main", "Which source goes first?", chat_id=1),
                                  "p-ask": quiz_detail("p-ask", "q-proj", "Which archive goes first?",
                                                       project_id=PROJECT["id"], chat_id=42)})
    if history_fails:  # registered last, so it answers first: the room's saved history cannot be read
        page.route("**/api/chat/history*", lambda route: route.fulfill(status=503, json={"error": "History unavailable"}))
    if panic_unread:  # a ready host whose list of work Panic stopped is not whole and names none: Main's notice
        def unread_state(route):
            transport.state_reads += 1
            route.fulfill(json={**transport.body(), "panic_recovery": [], "panic_recovery_complete": False,
                                "boot": {"tasks_ready": True}})
        page.route("**/api/state*", unread_state)
    origin = urlparse(ui["url"]).netloc
    page.route("**/*", lambda route: route.fallback() if urlparse(route.request.url).netloc == origin else route.abort())
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat .rw-trigger", state="attached")
    deadline = time.monotonic() + 15
    while not transport.sockets and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert transport.sockets, "the page never opened its socket"
    transport.refresh()
    if room == "project":
        open_project(page, PROJECT)
        page.wait_for_function("getComputedStyle(document.querySelector('#project-panel')).opacity === '1'")
    else:
        page.locator("#chat-messages").evaluate("el => { el.scrollTop = Math.round(el.scrollHeight * 0.5); }")
    wait_facts(page, room, lambda f: f["tone"] == "live", f"the {room} live control")
    page.wait_for_timeout(250)
    return page, transport


def _open_list(page, room):
    trigger(page, room).click()
    wait_facts(page, room, lambda f: len(f["rows"]) == (3 if room == "main" else 2), f"the {room} rows")
    settle_unfold(page, room)
    return page.evaluate(_SHEET, room)


def assert_hangs_under_the_capsules(facts, *, tag):
    sheet, capsule = facts["sheet"], facts["capsule"]
    assert abs(sheet["x"] - capsule["x"]) <= 1, ("the sheet starts at the status capsule's left edge", tag, sheet, capsule)
    assert abs(sheet["r"] - facts["end"]) <= 1, ("the sheet ends at the bar's last control", tag, sheet, facts["end"])
    assert abs((sheet["y"] - capsule["b"]) - 8) <= 1, ("a gap below the capsule", tag, sheet, capsule)
    bar = facts["bar"]
    assert sheet["x"] >= bar["x"] - 0.5 and sheet["r"] <= bar["x"] + bar["w"] + 0.5, ("inside the bar's span", tag)
    assert sheet["x"] >= 0 and sheet["r"] <= facts["viewport"]["w"] and sheet["b"] <= facts["viewport"]["h"], tag
    assert facts["overflowX"] <= 0 and facts["pageOverflow"] <= 0, ("nothing overflows sideways", tag, facts)


def assert_own_material(facts, *, tag):
    material, expected = facts["material"], facts["expected"]["sheet"]
    assert material["alpha"] == 1, ("an opaque colour layer: no bubble shows through", tag, material)
    assert material["image"] == expected["image"] and material["color"] == expected["color"], (tag, material, expected)
    assert material["shadow"] == expected["shadow"] != "none", ("the float shadow", tag, material)
    assert set(material["radii"]) == {expected["radius"]} and expected["radius"] == "24px", ("the sheet radius", tag, material)


def _pixels(page, clip):
    return Image.open(io.BytesIO(page.screenshot(clip=clip, animations="disabled"))).convert("RGB")


def _band(facts):
    """A strip of the sheet's own bottom padding: no word, mark or control is ever drawn there."""
    sheet = facts["sheet"]
    return {"x": sheet["x"] + 40, "y": sheet["b"] - 9, "width": max(8, sheet["w"] - 80), "height": 5}


def assert_nothing_shows_through(page, facts):
    """The strip looks the same over calm content and over loud content: the sheet is opaque in pixels, not by a flag."""
    page.evaluate(_CALM)
    settle_frames(page)
    calm = _pixels(page, _band(facts))
    page.evaluate(_LOUD)
    settle_frames(page)
    try:
        loud = _pixels(page, _band(facts))
    finally:
        page.evaluate(_CALM)
    difference = max(high for _, high in ImageChops.difference(calm, loud).getextrema())
    assert difference <= 1, ("content under the list shows through it", difference)


@pytest.mark.parametrize("shade", ["work", "consciousness"])
def test_overflowing_shade_fades_contents_without_revealing_backdrop(room_ui, shade):
    page, transport = _open(room_ui, width=390, height=600, theme="light", room="main", reduced_motion="reduce")
    if shade == "work":
        transport.activities.extend(activity(f"queued-{n}", "queued") for n in range(24))
        transport.refresh()
        wait_facts(page, "main", lambda f: f["tone"] == "live", "the Main trigger")
        trigger(page).click()
        sheet = page.locator("#page-chat .rw-shade:not(.cx-shade)")
        assert sheet.locator(".rw-row").count() >= 20
    else:
        page.route("**/api/consciousness*", lambda route: route.fulfill(json={
            "enabled": True, "recent_wakes": [
                {"task_id": f"wake-{n}", "cause": "own" if n < 3 else "focus", "phase": "done",
                 "summary": f"Wake {n}: " + "Read the report and kept the relevant notes. " * 8,
                 "started_at": "2026-11-22T12:30:00Z"} for n in range(6)]}))
        page.locator("#page-chat .cx-chip").click()
        sheet = page.locator("#page-chat .cx-shade")
        # The wakes are drawn when the consciousness read lands: wait for them, never count at the click.
        page.wait_for_function("el => el.querySelectorAll('.cx-wakes li').length === 6", arg=sheet.element_handle())
    port = sheet.locator("xpath=descendant-or-self::*[contains(concat(' ', normalize-space(@class), ' '), ' scroll-fade-y ')]")
    page.wait_for_function("el => el.hasAttribute('data-scroll-below')", arg=port.element_handle())
    assert port.evaluate("el => el.scrollHeight > el.clientHeight && getComputedStyle(el).maskImage.includes('linear-gradient')")

    # Change only the pixels below the shell, in its own stacking context. The center of its rounded
    # bottom edge would show the new backing if the sheet's material were part of the mask.
    sheet.evaluate("""el => {
        const backdrop = document.createElement('div');
        backdrop.id = 'shade-test-backdrop';
        Object.assign(backdrop.style, {position: 'absolute', pointerEvents: 'none', background: '#ff00ff',
            left: `${el.offsetLeft}px`, top: `${el.offsetTop}px`, width: `${el.offsetWidth}px`, height: `${el.offsetHeight}px`});
        el.before(backdrop);
    }""")
    box = sheet.bounding_box()
    clip = {"x": box["x"] + box["width"] / 2 - 24, "y": box["y"] + box["height"] - 6, "width": 48, "height": 3}
    pink = _pixels(page, clip)
    page.locator("#shade-test-backdrop").evaluate("el => el.style.background = '#00ff00'")
    green = _pixels(page, clip)
    capture(page, f"overflowing-material-{shade}-{room_ui['engine']}")
    assert max(high for _, high in ImageChops.difference(pink, green).getextrema()) <= 1, "the backdrop shows through the sheet"
    assert sheet.evaluate("el => getComputedStyle(el).maskImage") == "none"
    port.evaluate("el => el.scrollTop = el.scrollHeight")
    page.wait_for_function("el => el.hasAttribute('data-scroll-above') && !el.hasAttribute('data-scroll-below')",
                           arg=port.element_handle())


@pytest.mark.parametrize("shade", ["work", "consciousness"])
def test_overflowing_shade_pointer_pagedown_keyboard_open_and_escape(room_ui, shade):
    """Pointer-opening either overflowing Shade focuses its inner scrollport quietly (no ring) so a real PageDown
    scrolls it at once; Escape closes and returns focus to the opener; keyboard opening lands on the first enabled
    control."""
    page, transport = _open(room_ui, width=390, height=600, theme="light", room="main", reduced_motion="reduce")
    if shade == "work":
        transport.activities.extend(activity(f"queued-{n}", "queued") for n in range(24))
        transport.refresh()
        wait_facts(page, "main", lambda f: f["tone"] == "live", "the Main trigger")
        opener = trigger(page)
        sheet = page.locator("#page-chat .rw-shade:not(.cx-shade)")
        wait_ready = lambda: page.wait_for_function("el => el.querySelectorAll('.rw-row').length >= 20",
                                                    arg=sheet.element_handle())
        first_control = "el => el.querySelector('.rw-list .rw-main[tabindex=\"0\"]')"
    else:
        page.route("**/api/consciousness*", lambda route: route.fulfill(json={
            "enabled": True, "recent_wakes": [
                {"task_id": f"wake-{n}", "cause": "own" if n < 3 else "focus", "phase": "done",
                 "summary": f"Wake {n}: " + "Read the report and kept the relevant notes. " * 8,
                 "started_at": "2026-11-22T12:30:00Z"} for n in range(6)]}))
        opener = page.locator("#page-chat .cx-chip")
        opener.wait_for(state="visible")
        sheet = page.locator("#page-chat .cx-shade")
        wait_ready = lambda: page.wait_for_function("el => el.querySelectorAll('.cx-wakes li').length === 6",
                                                    arg=sheet.element_handle())
        first_control = ("el => [el.querySelector('.cx-toggle'), el.querySelector('.cx-door[data-tab=\"consciousness\"]')]"
                         ".find(n => n && !n.hidden && !n.disabled)")

    port = sheet.locator(".rw-shade-body.scroll-fade-y")
    # 1. Pointer click focuses the inner scrollport quietly (no ring), so a real PageDown scrolls immediately.
    opener.click()
    wait_ready()
    page.wait_for_function("el => el.scrollHeight > el.clientHeight && el.hasAttribute('data-scroll-below')",
                           arg=port.element_handle())
    opened = port.evaluate("""(el) => ({
        isActive: document.activeElement === el,
        tabIndex: el.tabIndex,
        portOutline: getComputedStyle(el).outlineStyle,
        sheetOutline: getComputedStyle(el.closest('.rw-shade')).outlineStyle,
        scrollTop: el.scrollTop,
    })""")
    assert opened["isActive"] and opened["tabIndex"] == -1, opened
    assert opened["portOutline"] == "none" and opened["sheetOutline"] == "none", opened
    assert opened["scrollTop"] == 0, opened

    page.keyboard.press("PageDown")
    page.wait_for_function("el => el.scrollTop > 0 && el.hasAttribute('data-scroll-above')", arg=port.element_handle())
    scrolled = port.evaluate("""(el) => ({
        isActive: document.activeElement === el,
        portOutline: getComputedStyle(el).outlineStyle,
        scrollTop: el.scrollTop,
    })""")
    assert scrolled["isActive"] and scrolled["scrollTop"] > 0 and scrolled["portOutline"] == "none", scrolled
    capture(page, f"shade-pointer-pagedown-{shade}-{room_ui['engine']}")

    # 2. Escape closes from the inner scrollport and restores focus to the opener.
    page.keyboard.press("Escape")
    page.wait_for_function("el => el.hidden", arg=sheet.element_handle())
    assert opener.evaluate("el => document.activeElement === el"), "Escape returns focus to the opener"

    # 3. Keyboard opening (Enter and ArrowDown on the focused opener) lands on the first enabled control.
    for key in ("Enter", "ArrowDown"):
        page.keyboard.press(key)
        page.wait_for_function("el => !el.hidden", arg=sheet.element_handle())
        wait_ready()
        landed = sheet.evaluate(f"""(el) => {{
            const expected = ({first_control})(el);
            return {{
                matched: Boolean(expected) && document.activeElement === expected,
                disabled: Boolean(document.activeElement?.disabled),
                activeClass: document.activeElement?.className || '',
                expectedClass: expected?.className || '',
            }};
        }}""")
        assert landed["matched"] and not landed["disabled"], (key, shade, landed)
        page.keyboard.press("Escape")
        page.wait_for_function("el => el.hidden", arg=sheet.element_handle())
        assert opener.evaluate("el => document.activeElement === el"), (key, "Escape returns focus to opener")


@pytest.mark.parametrize("room", ["main", "project"])
@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("width,height", [(1100, 722), (390, 844)])
def test_the_list_is_its_own_opaque_sheet_under_the_capsules(room_ui, width, height, theme, room):
    page, _transport = _open(room_ui, width=width, height=height, theme=theme, room=room)
    tag = f"{room}-{width}x{height}-{theme}-{room_ui['engine']}"
    facts = _open_list(page, room)
    capture(page, f"sheet-{tag}")
    evidence(f"sheet-{tag}", facts)
    assert_hangs_under_the_capsules(facts, tag=tag)
    assert_own_material(facts, tag=tag)
    assert facts["reachable"], ("every row target is the element hit at its centre", tag)
    assert_nothing_shows_through(page, facts)
    # The material is the surface's own, never its role's: the same sheet whatever ARIA role it declares.
    sheet = page.locator(f"{'#page-chat' if room == 'main' else '#project-panel'} .rw-shade:not(.cx-shade)")
    for role in ("menu", "listbox", "group"):
        sheet.evaluate("(el, role) => el.setAttribute('role', role)", role)
        assert page.evaluate(_SHEET, room)["material"] == facts["material"], ("role chooses no paint", role, tag)
    sheet.evaluate("el => el.setAttribute('role', 'dialog')")
    # Falsify the oracles on this very consumer: a translucent float sheet and a wrong edge must both fail them.
    page.add_style_tag(content=".rw-shade { background: rgba(32, 32, 34, 0.92) !important; }")
    settle_frames(page)
    translucent = page.evaluate(_SHEET, room)
    with pytest.raises(AssertionError, match="opaque colour layer"):
        assert_own_material(translucent, tag=tag)
    with pytest.raises(AssertionError, match="shows through"):
        assert_nothing_shows_through(page, translucent)
    page.add_style_tag(content=".rw-shade-anchor { --rw-left: 0px !important; }")
    settle_frames(page)
    with pytest.raises(AssertionError, match="left edge"):
        assert_hangs_under_the_capsules(page.evaluate(_SHEET, room), tag=tag)


# Under a menu lies the list itself as well as the room: both turn loud, so only the menu's own backing is read.
_LOUD_UNDER_MENU = """() => {
    const style = document.createElement('style'); style.id = 'loud-under-the-list';
    style.textContent = `.chat-bubble, .chat-bubble *, .rw-shade, .rw-shade * { background: #ff00ff !important; color: #00ff00 !important; }
        .chat-messages, .chat-messages * { color: #00ff00 !important; }
        .chat-messages { background: #ffff00 !important; }`;
    document.head.appendChild(style);
}"""


def assert_menu_holds_its_words(page, clip):
    """The menu's inside, its words included, reads the same over calm and over loud content."""
    page.evaluate(_CALM)
    settle_frames(page)
    calm = _pixels(page, clip)
    page.evaluate(_LOUD_UNDER_MENU)
    settle_frames(page)
    try:
        loud = _pixels(page, clip)
    finally:
        page.evaluate(_CALM)
    difference = max(high for _, high in ImageChops.difference(calm, loud).getextrema())
    assert difference <= 1, ("content under the menu shows through it", difference)
    return difference


@pytest.mark.parametrize("room", ["main", "project"])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_a_rows_menu_is_backed_like_every_popup(room_ui, theme, room):
    """A row's own menu (task_control_menu.js, no ``.ui-popup``) floats over the list and the room; its words keep the
    popups' opaque backing, and the oracle fails on the translucent float paint the menu wore before."""
    page, _transport = _open(room_ui, width=1100, height=722, theme=theme, room=room)
    tag = f"{room}-{theme}-{room_ui['engine']}"
    _open_list(page, room)
    root = "#page-chat" if room == "main" else "#project-panel"
    page.locator(f"{root} .rw-row[data-id='{'rw-live' if room == 'main' else 'p-live'}'] .rw-more").click()
    menu = page.locator("body > .task-control-menu")
    menu.wait_for(state="visible")
    page.mouse.move(0, 0)
    page.wait_for_function("() => !document.querySelector('body > .task-control-menu').getAnimations()"
                           ".some((a) => a.playState === 'running')")
    settle_frames(page)
    box = menu.bounding_box()
    clip = {"x": box["x"] + 8, "y": box["y"] + 8, "width": box["width"] - 16, "height": box["height"] - 16}
    page.evaluate(_LOUD_UNDER_MENU)
    settle_frames(page)
    capture(page, f"row-menu-loud-{tag}")
    page.evaluate(_CALM)
    measured = {"clip": clip, "difference": assert_menu_holds_its_words(page, clip),
                "paint": menu.evaluate("el => { const s = getComputedStyle(el); return [s.backgroundColor, s.backgroundImage]; }")}
    evidence(f"row-menu-{tag}", measured)
    page.add_style_tag(content=".task-control-menu { background: rgba(32, 32, 34, 0.92) !important; }")
    settle_frames(page)
    with pytest.raises(AssertionError, match="shows through"):
        assert_menu_holds_its_words(page, clip)


@pytest.mark.parametrize("room", ["main", "project"])
@pytest.mark.parametrize("width,height", [(1100, 722), (390, 844)])
def test_awkward_names_and_actions_stay_inside_the_sheet(room_ui, width, height, room):
    page, _transport = _open(room_ui, width=width, height=height, theme="dark", room=room)
    facts = _open_list(page, room)
    sheet = facts["sheet"]
    assert facts["rows"], facts
    for row in facts["rows"]:
        assert row["x"] >= sheet["x"] - 0.5 and row["r"] <= sheet["r"] + 0.5, ("a row stays in the sheet", row, sheet)
        # The name wraps in the language the product is used in (Cyrillic, German compounds) and clamps at two lines.
        assert not row["name"]["wide"], ("a long name wraps, it never widens its row", row)
        for control in row["controls"]:
            assert control["x"] >= row["x"] - 0.5 and control["r"] <= row["r"] + 0.5, ("an action stays in its row", control, row)
            assert control["r"] <= sheet["r"] + 0.5 and control["x"] >= sheet["x"] - 0.5, (control, sheet)
    if room == "project" or width == 390:
        assert any(row["name"]["clipped"] for row in facts["rows"]), "the longest real name is clamped, not shown whole"
    assert facts["reachable"] and facts["overflowX"] <= 0 and facts["pageOverflow"] <= 0, facts


@pytest.mark.parametrize("room", ["main", "project"])
def test_the_open_list_follows_its_capsules_when_the_bar_resizes(room_ui, room):
    page, _transport = _open(room_ui, width=1100, height=722, theme="light", room=room)
    wide = _open_list(page, room)
    assert_hangs_under_the_capsules(wide, tag=f"{room}-wide")
    page.set_viewport_size({"width": 820, "height": 722})
    settle_frames(page)
    page.wait_for_timeout(200)
    narrow = page.evaluate(_SHEET, room)
    assert_hangs_under_the_capsules(narrow, tag=f"{room}-narrow")
    assert narrow["sheet"]["w"] < wide["sheet"]["w"], ("the sheet narrowed with its bar", wide["sheet"], narrow["sheet"])
    page.set_viewport_size({"width": 1100, "height": 722})
    settle_frames(page)
    page.wait_for_timeout(200)
    assert_hangs_under_the_capsules(page.evaluate(_SHEET, room), tag=f"{room}-wide-again")


# Main's bar and both sheets under it: where the status capsule starts and the bar's last control ends in the bar's
# writing direction (the span both sheets take), the open sheets and the page's notices.
_BOTH_SHEETS = """() => {
    const bar = document.querySelector('#page-chat .chat-page-header'), title = bar.querySelector('.app-page-title-row');
    const shown = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
    const controls = [...bar.querySelectorAll('button, summary')].filter((el) => shown(el) && !title.contains(el)
        && !el.closest('.rw-shade-anchor')).map((el) => el.getBoundingClientRect());
    const capsule = title.getBoundingClientRect(), rtl = getComputedStyle(bar).direction === 'rtl';
    const box = (el) => (el && !el.hidden && shown(el) ? el.getBoundingClientRect().toJSON() : null);
    const stack = document.getElementById('toast-stack');
    return { start: rtl ? Math.min(...controls.map((b) => b.left)) : capsule.left,
        end: rtl ? capsule.right : Math.max(...controls.map((b) => b.right)), dir: rtl ? 'rtl' : 'ltr',
        list: box(document.querySelector('#page-chat .rw-shade:not(.cx-shade)')),
        shade: box(document.querySelector('#page-chat .rw-shade.cx-shade')), stack: box(stack?.firstElementChild ? stack : null) };
}"""


def _crosses(a, b):
    return a["left"] < b["right"] and b["left"] < a["right"] and a["top"] < b["bottom"] and b["top"] < a["bottom"]


def test_telegram_late_insets_keep_update_below_the_work_list_with_a_row_menu(room_ui):
    """A row's portal can sit over the list's placement probe as Telegram's status inset arrives without a resize."""
    page = telegram_page(seed_page, room_ui, 390, 844, telegram_sdk(insets={"bottom": 34}, content={"top": 46}))
    page.emulate_media(reduced_motion="reduce")  # no dismissal animation to incidentally correct the placement
    transport = _transport(page)
    notice = offer_update(page)
    boot(page, room_ui)
    page.wait_for_function("document.documentElement.dataset.telegramFullscreen === 'active' && window.__ouroWs.isConnected()")
    wait_facts(page, "main", lambda f: f["tone"] == "live", "the Main trigger")
    notice.wait_for()
    settle_frames(page)
    natural = page.evaluate(_BOTH_SHEETS)["stack"]
    assert natural["top"] == pytest.approx(46 + 8, abs=1), natural

    _open_list(page, "main")
    more = page.locator("#page-chat .rw-shade .rw-row[data-id='rw-live'] .rw-more")
    menu = page.locator("body > .task-control-menu[role='menu']")
    more.click()
    menu.wait_for()
    page.evaluate("window.__tg.insets({top: 47}, {})")
    settle_frames(page)
    frame = f"telegram-late-insets-work-menu-{room_ui['engine']}"
    capture(page, frame)
    measured = page.evaluate("""natural => {
        const sheet = document.querySelector('#page-chat .rw-shade:not(.cx-shade)');
        const menu = document.querySelector('body > .task-control-menu');
        const stack = document.getElementById('toast-stack');
        const s = sheet.getBoundingClientRect(), t = stack.getBoundingClientRect();
        const x = (Math.max(s.left, natural.left) + Math.min(s.right, natural.right)) / 2;
        const y = (Math.max(s.top, natural.top + 47) + Math.min(s.bottom, natural.bottom + 47)) / 2;
        const hits = document.elementsFromPoint(x, y).filter(el => !stack.contains(el));
        return {sheet: s.toJSON(), stack: t.toJSON(), menu: menu?.getBoundingClientRect().toJSON(), point: [x, y],
                menuCoversProbe: menu?.contains(hits[0]) && hits.some(el => sheet.contains(el))};
    }""", natural)
    evidence(frame, measured)
    assert measured["sheet"]["top"] == pytest.approx(47 + 46 + 4, abs=1), measured
    assert measured["menuCoversProbe"], ("the actual portal covers the probe over the actual list", measured)
    assert notice.is_visible() and measured["stack"]["top"] >= measured["sheet"]["bottom"] + 7, measured

    page.keyboard.press("Escape")
    menu.wait_for(state="detached")
    assert notice.is_visible() and page.evaluate(_BOTH_SHEETS)["list"], "Escape closed only the menu"
    more.click()  # the first row's control remains reachable without dismissing Update
    menu.wait_for()
    page.keyboard.press("Escape")
    menu.wait_for(state="detached")
    page.keyboard.press("Escape")
    page.wait_for_function("""() => document.querySelector('#page-chat .rw-shade:not(.cx-shade)').hidden &&
        Math.abs(document.getElementById('toast-stack').getBoundingClientRect().top - (47 + 46 + 8)) < 1""")
    assert notice.is_visible() and transport.posts == []


@pytest.mark.parametrize("direction", ["ltr", "rtl"])
def test_both_sheets_hang_under_the_capsules_either_way_and_page_notices_stand_below(room_ui, direction):
    """Main's two sheets, the work list and the consciousness chip's Shade, hang from one measure in either writing
    direction, from the status capsule's start to the bar's last control (owner 27.11, right-to-left variant A; right to
    left both were a 2 px strip): the list spans it, the Shade ends under the last control (the left one right to left).
    A page notice that would cross an open sheet stands below it and returns to its place once the sheet closes."""
    page, _transport = _open(room_ui, width=1230, height=838, theme="dark", room="main")
    for _ in range(2):  # twice: the app may re-apply its language's direction once
        page.evaluate("dir => { document.documentElement.dir = dir; }", direction)
        settle_frames(page)
    page.evaluate("""async () => { const { showToast } = await import('/static/modules/toast.js');
        showToast('A page notice.', 'info', { ttl: 0, haptic: false }); }""")
    settle_frames(page)
    own = page.evaluate(_BOTH_SHEETS)
    assert own["dir"] == direction and own["stack"], own
    _open_list(page, "main")
    sheet = page.evaluate(_BOTH_SHEETS)["list"]
    assert abs(sheet["left"] - own["start"]) <= 1 and abs(sheet["right"] - own["end"]) <= 1, ("the span", own, sheet)
    assert sheet["width"] > 600, ("a sheet, never a strip", sheet)
    assert _crosses(own["stack"], sheet), ("the notice at its own place would cross the open list", own, sheet)
    page.wait_for_function("""() => { const s = document.querySelector('#page-chat .rw-shade:not(.cx-shade)');
        const t = document.getElementById('toast-stack'); return t.getBoundingClientRect().top >= s.getBoundingClientRect().bottom; }""")
    listed = page.evaluate(_BOTH_SHEETS)
    capture(page, f"both-sheets-list-{direction}-{room_ui['engine']}")
    assert listed["stack"]["top"] >= listed["list"]["bottom"], ("the notice stands below the list", listed)
    page.keyboard.press("Escape")
    page.wait_for_function("(top) => Math.abs(document.getElementById('toast-stack').getBoundingClientRect().top - top) < 1",
                           arg=own["stack"]["top"])
    page.locator("#page-chat .cx-chip:not([hidden])").click()
    page.wait_for_function("""() => { const s = document.querySelector('#page-chat .cx-shade');
        return Boolean(s) && !s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""")
    shade = page.evaluate(_BOTH_SHEETS)["shade"]
    if direction == "ltr":
        assert abs(shade["right"] - own["end"]) <= 1, ("under the bar's last control, on the right", own, shade)
    else:
        assert abs(shade["left"] - own["start"]) <= 1, ("under the bar's last control, on the left", own, shade)
    assert abs(shade["width"] - min(640, own["end"] - own["start"])) <= 1, ("at most 40rem of the span", own, shade)
    page.wait_for_function("""() => { const s = document.querySelector('#page-chat .cx-shade');
        const t = document.getElementById('toast-stack'); return t.getBoundingClientRect().top >= s.getBoundingClientRect().bottom; }""")
    opened = page.evaluate(_BOTH_SHEETS)
    capture(page, f"both-sheets-shade-{direction}-{room_ui['engine']}")
    assert opened["stack"]["top"] >= opened["shade"]["bottom"], ("the notice stands below the Shade", opened)
    page.keyboard.press("Escape")
    page.wait_for_function("(top) => Math.abs(document.getElementById('toast-stack').getBoundingClientRect().top - top) < 1",
                           arg=own["stack"]["top"])


# The page's stack and its notices, whether it waits (held as under a modal), and every control of the open Shade whose
# centre lies on the screen the room reads, with whether a press there reaches it.
_SHADE_SCREEN = """() => { const stack = document.getElementById('toast-stack'), toast = stack.querySelector('.toast');
    const shade = document.querySelector('#page-chat .cx-shade:not([hidden])'), box = (el) => el?.getBoundingClientRect().toJSON() || null;
    const controls = [...(shade?.querySelectorAll('button, textarea, input, summary, [tabindex="0"]') || [])].filter((el) => el.getClientRects().length)
        .map((el) => { const r = el.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2, at = document.elementFromPoint(x, y);
            return { name: el.className, y, reached: Boolean(at) && el.contains(at) }; })
        .filter((control) => control.y > 0 && control.y < visualViewport.height);
    return { screen: visualViewport.height, waits: stack.hasAttribute('data-held'), stack: box(stack), toast: box(toast),
        shade: box(shade), controls }; }"""


def _screen(page, height):
    """A phone's keyboard comes up or goes down: the room reads `height` px of the screen (keyboard_viewport.js)."""
    page.evaluate(f"window.__viewport({height})")
    page.wait_for_function("(h) => getComputedStyle(document.documentElement).getPropertyValue('--vvh').trim() === `${h}px`",
                           arg=height)
    settle_frames(page)


def test_a_notice_waits_while_the_shade_owns_a_short_screen(room_ui):
    """A page notice never stands on the open consciousness sheet (owner 30.11.2026: a sheet may cover what lies under
    it while it owns the interaction; a notice leaves other available controls reachable): on a phone whose keyboard
    leaves no whole place below the Shade the notice waits, held as under a modal, and every control of the Shade on
    the screen takes its own press; with the keyboard down it stands whole below the Shade (toast.js)."""
    page, _transport = _open(room_ui, width=390, height=844, theme="dark", room="main", has_touch=True, scripts=(VIEWPORT,))
    page.locator("#page-chat .cx-chip:not([hidden])").click()
    page.wait_for_function("""() => { const s = document.querySelector('#page-chat .cx-shade');
        return Boolean(s) && !s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""")
    page.evaluate("""async () => { const { showToast } = await import('/static/modules/toast.js');
        showToast('Saved history could not be read for one Project.', 'danger', { ttl: 0, haptic: false,
            action: { label: 'Open', run() { window.__acted = (window.__acted || 0) + 1; } } }); }""")
    settle_frames(page)
    room = page.evaluate(_SHADE_SCREEN)
    # The keyboard up, leaving less than the notice's own height below the Shade (the Shade reaching 506 px against a
    # 450 px screen is the reviewed phone; a shorter fixture Shade gets the screen that leaves it the same lack of room).
    height = min(450, int(room["shade"]["bottom"] + 8 + room["toast"]["height"] + 18) - 12)
    _screen(page, height)
    held = page.evaluate(_SHADE_SCREEN)
    capture(page, f"shade-short-screen-{room_ui['engine']}")
    _screen(page, 844)
    back = page.evaluate(_SHADE_SCREEN)
    evidence(f"shade-short-screen-{room_ui['engine']}", {"room": room, "held": held, "back": back, "height": height})
    assert not room["waits"] and room["stack"]["top"] >= room["shade"]["bottom"], ("the case: with room, below the Shade", room)
    assert held["waits"], ("no whole place below the Shade: the notice waits", held)
    assert held["controls"] and all(control["reached"] for control in held["controls"]), ("the Shade's controls answer", held)
    assert not back["waits"] and back["stack"]["top"] >= back["shade"]["bottom"], ("whole below the Shade again", back)
    assert back["toast"]["bottom"] <= back["screen"], back


# The open sheet, the room's shown composer with its field and Send (what a press at the centre of each reaches), and
# the page's stack with its notices, whether it waits (held as under a modal).
_BELOW_THE_SHEET = """([scope, selector]) => {
    const root = document.querySelector(scope === 'main' ? '#page-chat' : '#project-panel');
    const shown = (el) => Boolean(el) && el.getClientRects().length > 0 && el.getBoundingClientRect().height > 0;
    const box = (el) => (shown(el) ? el.getBoundingClientRect().toJSON() : null);
    const area = [...root.querySelectorAll('#chat-input-area, .chat-input-area')].find(shown);
    const parts = [...(area?.querySelectorAll('.chat-field textarea, .chat-send-inline') || [])].filter(shown).map((el) => {
        const r = el.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2, at = document.elementFromPoint(x, y);
        return { name: el.localName, y, reached: Boolean(at) && el.contains(at), notice: Boolean(at?.closest('.toast')) }; });
    const stack = document.getElementById('toast-stack');
    return { sheet: box(document.querySelector(selector)), composer: box(area), parts, waits: stack.hasAttribute('data-held'),
        stack: box(stack), notices: [...stack.querySelectorAll('.toast:not(.is-hiding)')].map(box) }; }"""


@pytest.mark.parametrize("room,sheet", [("main", "list"), ("main", "shade"), ("project", "list")])
def test_a_page_notice_below_a_rooms_sheet_never_stands_on_its_composer(room_ui, room, sheet):
    """A phone held sideways leaves a room little height: its open work list or consciousness sheet reaches down to the
    composer, where a page notice lowered below the sheet would stand on the field and Send. It waits there instead,
    held as under a modal (or stands whole above the composer where there is room), and the field and Send take their
    presses (owner 30.11.2026: a notice leaves other available controls reachable). Both sheets hang in their bar's
    anchor, away from the composer: toast.js finds the room around them, Main's page or the Project panel."""
    page, _transport = _open(room_ui, width=844, height=390, theme="dark", room=room, has_touch=True, scripts=(VIEWPORT,))
    if sheet == "list":
        _open_list(page, room)
        selector = f"{'#page-chat' if room == 'main' else '#project-panel'} .rw-shade:not(.cx-shade)"
    else:
        page.locator("#page-chat .cx-chip:not([hidden])").click()
        page.wait_for_function("""() => { const s = document.querySelector('#page-chat .cx-shade');
            return Boolean(s) && !s.hidden && !(s.getAnimations?.() || []).some((a) => a.playState === 'running'); }""")
        selector = "#page-chat .cx-shade"
    page.evaluate("""async () => { const { showToast } = await import('/static/modules/toast.js');
        showToast('History could not be saved while offline.', 'info', { ttl: 0, haptic: false }); }""")
    settle_frames(page)
    seen = page.evaluate(_BELOW_THE_SHEET, [room, selector])
    name = f"notice-below-{room}-{sheet}-{room_ui['engine']}"
    capture(page, name)
    evidence(name, seen)
    assert seen["sheet"] and any(part["name"] == "textarea" for part in seen["parts"]), ("the case: sheet and field", seen)
    assert seen["waits"] or seen["stack"]["top"] >= seen["sheet"]["bottom"] - 0.5, ("never on the sheet", seen)
    assert all(part["reached"] for part in seen["parts"]), ("the field and Send take their presses", seen)
    if not seen["waits"]:
        assert all(notice["bottom"] <= seen["composer"]["top"] + 0.5 for notice in seen["notices"]), (
            "whole above the composer", seen)

# The list's return after a jump (Back to reading) beside ↓ Scroll to latest above a narrow room's composer, both shown
# as their owners show them (room_work.js showBack unhides it, chat.js marks ↓ visible): their places are under test,
# not the jump or the reading position that calls them.
_RETURNS = """() => {
    const back = document.querySelector('#page-chat .rw-back'), latest = document.querySelector('#page-chat .chat-scroll-bottom-btn');
    const was = latest.classList.contains('visible');
    back.hidden = false;
    latest.classList.add('visible');
    const out = { back: back.getBoundingClientRect().toJSON(), latest: latest.getBoundingClientRect().toJSON() };
    back.hidden = true;
    latest.classList.toggle('visible', was);
    return out;
}"""
# A Project list's title and its first row's name, their words' boxes: both start on one text edge.
_TEXT_EDGE = """() => {
    const sheet = document.querySelector('#project-panel .rw-shade:not(.cx-shade)');
    const words = (el) => { const range = document.createRange(); range.selectNodeContents(el); return range.getBoundingClientRect().toJSON(); };
    const rtl = getComputedStyle(sheet).direction === 'rtl';
    const title = words(sheet.querySelector('.rw-title')), name = words(sheet.querySelector('.rw-row .rw-name'));
    return { rtl, title, name, start: rtl ? [title.right, name.right] : [title.left, name.left] };
}"""


@pytest.mark.parametrize("direction", ["ltr", "rtl"])
def test_the_lists_own_parts_keep_their_sides_either_way_in_a_narrow_room(room_ui, direction):
    """In a narrow room, in either writing direction (owner 27.11, right-to-left variant A): Back to reading stands at
    the composer's start and ↓ Scroll to latest at its end, so neither covers the other; a Project list's rows start on
    its title's text edge (room_work.css)."""
    page, _transport = _open(room_ui, width=390, height=844, theme="dark", room="main", has_touch=True)
    for _ in range(2):  # twice: the app may re-apply its language's direction once
        page.evaluate("dir => { document.documentElement.dir = dir; }", direction)
        settle_frames(page)
    returns = page.evaluate(_RETURNS)
    open_project(page, PROJECT)
    _open_list(page, "project")
    edge = page.evaluate(_TEXT_EDGE)
    capture(page, f"list-parts-{direction}-{room_ui['engine']}")
    evidence(f"list-parts-{direction}-{room_ui['engine']}", {"returns": returns, "edge": edge})
    assert all(returns[part]["width"] > 0 for part in ("back", "latest")), ("the case: both laid out", returns)
    assert not _crosses(returns["back"], returns["latest"]), ("Back to reading and ↓ stand apart", direction, returns)
    assert edge["rtl"] == (direction == "rtl"), edge
    assert abs(edge["start"][0] - edge["start"][1]) <= 1, ("the rows start on the title's text edge", direction, edge)


@pytest.mark.parametrize("room", ["main", "project"])
@pytest.mark.parametrize("reduced", [True, False])
def test_escape_outside_press_and_reduced_motion(room_ui, room, reduced):
    page, transport = _open(room_ui, width=1100, height=722, theme="dark", room=room,
                            reduced_motion="reduce" if reduced else "no-preference")
    root = "#page-chat" if room == "main" else "#project-panel"
    trigger(page, room).click()
    wait_facts(page, room, lambda f: not f["surfaceHidden"], "open")
    entrance = page.locator(f"{root} .rw-shade:not(.cx-shade)").evaluate("el => getComputedStyle(el).animationName")
    assert entrance == ("none" if reduced else "rw-unfold"), ("the entrance follows the motion preference", entrance)
    settle_unfold(page, room)
    page.keyboard.press("Escape")
    wait_facts(page, room, lambda f: f["surfaceHidden"], "closed", timeout=2 if reduced else 20)
    assert facts(page, room)["active"]["isTrigger"], "Escape returns focus to the control that opened the list"
    # An outside press closes it too, and the press is not swallowed by anything it lands on.
    trigger(page, room).click()
    wait_facts(page, room, lambda f: not f["surfaceHidden"], "reopened")
    settle_unfold(page, room)
    page.mouse.click(700 if room == "main" else 900, 520)
    wait_facts(page, room, lambda f: f["surfaceHidden"], "an outside press closed it")
    assert transport.posts == [], "closing a list posts nothing: no decision, no task control"


@pytest.mark.parametrize("room,notice", [("main", "history"), ("project", "history"), ("main", "panic")])
def test_a_rooms_notice_leaves_its_open_work_list_reachable(room_ui, room, notice):
    """A room's own notice (its failed history read; Main's unreadable Panic list) waits while its own work list covers
    the room: the notice leaves as soon as the list opens, even one a pointer holds, and the waiting question's own View
    question takes the press (a phone's tap once landed on the notice)."""
    words = {"history": "Some saved history could not be loaded.",
             "panic": "Saved work could not be checked for anything waiting to resume."}[notice]
    page, _transport = _open(room_ui, width=390, height=844, theme="dark", room=room, has_touch=True, question=True,
                             history_fails=notice == "history", panic_unread=notice == "panic")
    held = page.locator("#toast-stack .toast").filter(has_text=words)
    held.wait_for()
    # Held against its ordinary expiry, as a pointer resting on it holds it: only the cover may take it away.
    held.evaluate("toast => toast.dispatchEvent(new PointerEvent('pointerenter'))")
    ask = "rw-ask" if room == "main" else "p-ask"
    trigger(page, room).click()
    wait_facts(page, room, lambda f: work_row(f, ask) and work_row(f, ask)["question"], "the waiting question's row")
    page.wait_for_function("() => !document.querySelector('#toast-stack .toast:not(.is-hiding)')", timeout=1500)
    settle_unfold(page, room)
    hit = page.evaluate("""ask => {
        const button = document.querySelector(`.rw-row[data-id="${ask}"] .rw-pill-question`);
        const b = button.getBoundingClientRect();
        return {hit: button.contains(document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2)),
                box: [b.left, b.top, b.width, b.height]};
    }""", ask)
    assert hit["hit"], hit
    page.keyboard.press("Escape")
    wait_facts(page, room, lambda f: f["surfaceHidden"], "closed")
    if notice == "history":
        assert page.locator("#toast-stack .toast:not(.is-hiding)").count() == 0, "told once: closing the list says it no more"
