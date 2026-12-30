"""The line check's browser side (devtools/ui_physical_checks.py BAND_JS; #4383, owner decision 27.11.2026) in real
engines, on a page written for the case: a band's controls are its header's by structure, so one that left the row is
measured and warns, whether it moved a little or a whole row down, in the macOS window and in a browser; the sidebar's
first row is Find a project and +, never Main's card under it. In Telegram's fullscreen a section's row holds what the
layout keeps on it (the drawer picture, and the action where the row has room), so the action a narrow row puts under
it is said and not compared, and either one moved off the row warns. The cover check's browser side (COVER_JS; DESIGN
§10 "Layers and dismissal", owner decision 30.11.2026) reads what a press meets: a notice or a floating command on a
control a press reaches at none of the nine points read warns (also a stack that takes the pointer itself, a switch
pressed on its label, the strip a scrolling feed, scaled or not, leaves of a row), while one over part of a control a
press still reaches (a ••• lifted in its own box over its photo's opener, ↓ over a corner of a row's control) is said
with that reach, and a held notice, a floating command on its own bar's pad and a menu or a sheet over what lies under
it (a dialog its backdrop carries among them) warn of nothing; a disabled, inert or transparent-boxed control is not
available, and a cover read that fails on a page leaves that page's line measured and the cover not_run with the error.
WebKit is the engine of the desktop app's window, Chromium the bundled one; a missing engine skips unless
OUROBOROS_EXPECT_BROWSER_ENGINES is set."""
from __future__ import annotations

import os
from contextlib import contextmanager

import pytest

import devtools.ui_physical_checks as checks

pytestmark = [pytest.mark.browser]
ENGINES = ["chromium", "webkit"]

# A header and the sidebar's head as the product draws them on a desk: one row of 30px controls (the head's 32px),
# the macOS window's row (51px, the lights' centre 25.5) when the shell's attributes are on, else 18px down.
PAGE = """<!doctype html><html><head><style>
  body { margin: 0; font: 14px sans-serif; }
  #primary-sidebar { position: absolute; left: 0; top: 0; width: 300px; }
  .nav-projects-header { display: flex; align-items: center; gap: 8px; height: 51px; padding-left: 100px; }
  .nav-projects-header > * { height: 32px; }
  .nav-projects-find { width: 120px; } .nav-projects-find > input { box-sizing: border-box; width: 100%; height: 32px; }
  .nav-row-main { display: block; height: 56px; }
  #content { position: absolute; left: 300px; top: 0; right: 0; }
  .page-header { display: flex; align-items: center; gap: 8px; height: 66px; }
  html[data-window-chrome="integrated"] .page-header { height: 51px; }
  .page-header button { height: 30px; }
  %s
</style></head><body>
  <nav id="primary-sidebar"><div class="sidebar-head"><div class="nav-projects-header">
    <div class="nav-projects-find" role="search"><input type="search" aria-label="Find a project"></div>
    <button class="nav-projects-add" aria-label="New project">+</button>
  </div><button class="nav-row nav-row-main" data-nav-page="chat">Main</button></div></nav>
  <main id="content"><section class="page active" id="page-files"><div class="page-header app-page-header">
    <button>Location</button><button>Create file</button><button id="refresh">Refresh</button>
  </div></section></main>
</body></html>"""
MAC = """<script>const r = document.documentElement; r.dataset.windowChrome = 'integrated';
  r.style.setProperty('--window-chrome-mid', '25.5px'); r.style.setProperty('--window-chrome-start', '79px');
  r.style.setProperty('--window-chrome-row', '51px');</script>"""
# A section's header in Telegram's fullscreen as style.css lays it out (DESIGN "Telegram"): the drawer picture and the
# one action pinned to Telegram's row under the status bar (24px); a row too narrow for the name beside the action puts
# the action on the line under it.
TELEGRAM = """<!doctype html><html data-telegram-fullscreen="active"><head><style>
  body { margin: 0; font: 14px sans-serif; }
  .app-page-header { position: relative; container: tgrow / inline-size; --telegram-row-top: 24px; padding: 76px 12px 8px; }
  .app-page-leading { position: absolute; top: var(--telegram-row-top); left: 108px; }
  .app-page-header button { height: 44px; }
  .app-page-title { position: absolute; top: var(--telegram-row-top); left: 160px; margin: 0; line-height: 44px; }
  .app-page-toolbar > button:last-child { position: absolute; top: var(--telegram-row-top); right: 100px; }
  @container tgrow (max-width: calc(328px + 4rem - 0.02px)) { .app-page-toolbar > button:last-child { position: relative; inset: auto; } }
  %s
</style></head><body><main id="content"><section class="page active" id="page-circles"><div class="page-header app-page-header">
  <div class="app-page-leading"><button aria-label="Open navigation">=</button></div>
  <div class="app-page-title-block"><h2 class="app-page-title">Circles</h2></div>
  <div class="app-page-toolbar"><button id="action">New circle</button></div>
</div></section></main></body></html>"""
# A room as the product layers it: the page's notice at the top corner (a stack that lets presses through, its notice
# taking them), ↓ latest on the composer's bar over a row the bar hides, a photo whose ••• floats in its own positioned
# box over the photo's opener, a sheet with its own close and a menu that opens over Copy; the cases move or show the
# pieces. Every button has the product's own body, as a capsule has (WebKit draws no author shadow on a native button).
COVER = """<!doctype html><html><head><style>
  :root { --elev-float: 0 2px 8px rgba(0, 0, 0, 0.45), 0 18px 44px rgba(0, 0, 0, 0.5); }
  body { margin: 0; font: 14px sans-serif; }
  button { position: absolute; width: 120px; height: 30px; border: 1px solid transparent; background: #ddd; }
  #find { left: 20px; top: 20px; } #copy { left: 320px; top: 320px; }
  #reply { right: 4px; bottom: 10px; width: 60px; height: 40px; }
  .toast-stack { position: fixed; right: 18px; top: 76px; z-index: 120; display: flex; flex-direction: column;
    pointer-events: none; }
  .toast { position: relative; width: 300px; height: 48px; background: #fff; box-shadow: var(--elev-float); pointer-events: auto; }
  .toast > button { right: 8px; top: 9px; width: 30px; }
  .bar { position: absolute; left: 0; right: 0; bottom: 0; height: 60px; background: #eee; z-index: 5; }
  .float { right: 8px; top: 15px; width: 30px; box-shadow: var(--elev-float); }
  .tile { display: none; position: absolute; left: 20px; top: 300px; width: 200px; height: 150px; }
  .tile > button { left: 0; top: 0; width: 200px; height: 150px; }
  .tile > details { position: absolute; top: 7px; right: 7px; }
  .tile summary { display: block; width: 30px; height: 30px; list-style: none; box-shadow: var(--elev-float); }
  .sheet { display: none; position: absolute; left: 300px; top: 300px; width: 300px; height: 120px; background: #fff;
    box-shadow: var(--elev-float); }
  .sheet > button { right: 8px; top: 8px; width: 30px; }
  .menu { display: none; position: absolute; left: 300px; top: 300px; width: 180px; height: 80px; background: #fff;
    box-shadow: var(--elev-float); }
  .menu > button { position: static; display: block; width: 100%; }
  %s
</style></head><body><main id="content">
  <button id="find">Find</button><button id="copy">Copy</button><button id="reply">Reply</button>
  <div class="tile"><button aria-label="Open photo"></button><details><summary aria-label="Photo actions">•••</summary>
    <div role="menu" hidden><button>View</button></div></details></div>
  <div class="sheet" role="dialog" aria-label="Search this chat"><button aria-label="Close search"></button></div>
  <div class="menu" role="menu" aria-label="Message actions"><button>Quote</button><button>Delete</button></div>
  <div class="bar"><button class="float" aria-label="Scroll to latest message">↓</button></div>
</main><div id="toast-stack" class="toast-stack"><div class="toast" role="status"><span>Search failed</span>
  <button aria-label="Dismiss notice"></button></div></div></body></html>"""


@contextmanager
def browser(engine):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import Error, sync_playwright

    from ouroboros.tools.browser import _set_playwright_browsers_path_if_bundled

    _set_playwright_browsers_path_if_bundled()
    with sync_playwright() as pw:
        try:
            instance = getattr(pw, engine).launch(headless=True)
        except Error as exc:
            if os.environ.get("OUROBOROS_EXPECT_BROWSER_ENGINES"):
                pytest.fail(f"{engine}: {exc}")
            pytest.skip(f"{engine} is not installed: {str(exc).splitlines()[0]}")
        try:
            yield instance
        finally:
            instance.close()


def measure(instance, css="", mac=False, page_html=PAGE, width=1000):
    page = instance.new_page(viewport={"width": width, "height": 600}, device_scale_factor=2)
    page.set_content(page_html.replace("%s", css) + (MAC if mac else ""))
    view = {"page": "files", "viewport": "fixture", **page.evaluate(checks.BAND_JS)}
    page.close()
    return checks.judge_band([view])


def off(found):
    return sorted((row["band"], row["control"]) for row in found["observations"] if row.get("off"))


@pytest.mark.parametrize("engine", ENGINES)
def test_a_control_that_left_the_row_is_measured_and_warns(engine):
    with browser(engine) as instance:
        for mac in (True, False):
            aligned = measure(instance, mac=mac)
            assert aligned["status"] == "clean", (engine, mac, aligned)
            for moved in ("margin-top: 8px", "transform: translateY(60px)", "transform: translateY(400px)"):
                found = measure(instance, f"#refresh {{ {moved}; }}", mac=mac)
                assert found["status"] == "warn" and off(found) == [("page header", "Refresh")], (engine, mac, moved, found)
        # The macOS window: the head's row is Find a project and +, on the lights' line; Main's card under it is not.
        head = [row for row in measure(instance, mac=True)["observations"] if row.get("band") == "sidebar head"]
        assert [(row["line"], row["controls"]) for row in head] == [(25.5, 2)], head
        lower = measure(instance, ".sidebar-head { padding-top: 40px; }", mac=True)
        assert off(lower) == [("sidebar head", "Find a project"), ("sidebar head", "New project")], lower


@pytest.mark.parametrize("engine", ENGINES)
def test_a_telegram_sections_row_holds_what_the_layout_keeps_on_it(engine):
    with browser(engine) as instance:
        for width in (390, 500):
            found = measure(instance, page_html=TELEGRAM, width=width)
            assert found["status"] == "clean", (engine, width, found)
            band = [row for row in found["observations"] if "controls" in row]
            # At 390 the action stands under the row by design and is said, not compared; at 500 it is on the row.
            assert [(row["line"], row["controls"], row.get("below", 0)) for row in band] == [
                (46.0, 1, 1) if width == 390 else (46.0, 2, 0)], (engine, width, band)
            picture = measure(instance, ".app-page-leading { transform: translateY(8px); }", page_html=TELEGRAM, width=width)
            assert off(picture) == [("page header", "Open navigation")], (engine, width, picture)
        action = measure(instance, "#action { transform: translateY(8px); }", page_html=TELEGRAM, width=500)
        assert off(action) == [("page header", "New circle")], (engine, action)


def reading(instance, page_html=COVER, css="", script=""):
    """COVER_JS's reading of a page written for the case (``script`` run once it is drawn) and the check's judgment."""
    page = instance.new_page(viewport={"width": 1000, "height": 600}, device_scale_factor=2)
    page.set_content(page_html.replace("%s", css))
    if script:
        page.evaluate(script)
    view = {"page": "chat", "viewport": "fixture", **page.evaluate(checks.COVER_JS)}
    page.close()
    return view, checks.judge_cover([view])


def cover(instance, css=""):
    return reading(instance, css=css)[1]


def lying(found):
    return sorted((row["kind"], row["cover"], row["control"], row["reachable"]) for row in found["observations"]
                  if row.get("lies_on"))


def layers(found):
    return [(row["kind"], row["cover"], row["over"]) for row in found["observations"] if "over" in row]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_control_left_unreachable_under_a_notice_or_a_floating_command_warns_and_a_sheet_may_cover_what_lies_under_it(engine):
    notice, latest = ("notice", "Search failed"), ("floating command", "Scroll to latest message")
    with browser(engine) as instance:
        # Clear of every control, and ↓ on its own bar over a row the bar already hides: both measured, neither warns.
        calm = cover(instance)
        assert calm["status"] == "clean" and layers(calm) == [(*notice, 0), (*latest, 0)], (engine, calm)
        # A control wholly under the notice: reached at none of its points, warned with both boxes.
        under = cover(instance, "#find { left: 760px; top: 85px; }")
        assert under["status"] == "warn" and lying(under) == [(*notice, "Find", 0)], (engine, under)
        row = next(row for row in under["observations"] if row.get("lies_on"))
        assert (row["box"], row["cover_box"]) == ([760.0, 85.0, 120.0, 30.0], [682.0, 76.0, 300.0, 48.0]), (engine, row)
        # Held out of sight (a modal above it) the notice covers nothing; cut to scroll, its stack takes the press itself.
        held = cover(instance, "#find { left: 760px; top: 85px; } .toast-stack { visibility: hidden; }")
        assert held["status"] == "clean" and layers(held) == [(*latest, 0)], (engine, held)
        cut = cover(instance, "#find { left: 700px; top: 140px; } .toast-stack { pointer-events: auto; padding: 0 0 62px 44px; }")
        assert lying(cut) == [(*notice, "Find", 0)], (engine, cut)
        # ••• floats in its own positioned box over a corner of the photo's opener, which a press still reaches elsewhere:
        # said with that reach, and the opener stays reachable.
        photo = cover(instance, ".tile { display: block; }")
        assert photo["status"] == "clean" and lying(photo) == [("floating command", "Photo actions", "Open photo", 8)], (
            engine, photo)
        # ↓ off its bar, over a row: it lies on a corner of the row's control, which a press still reaches at 3 points.
        off_bar = cover(instance, ".float { top: -45px; } #reply { bottom: 70px; }")
        assert off_bar["status"] == "clean" and lying(off_bar) == [(*latest, "Reply", 3)], (engine, off_bar)
        # A sheet over what lies under it is said, never warned; its own close is its own. What lies under it may lie
        # covered, so where a press still reaches it is not read (it is for the notice's Find above).
        view, sheet = reading(instance, css=".sheet { display: block; }")
        assert sheet["status"] == "clean" and layers(sheet) == [(*notice, 0), (*latest, 0), ("sheet", "Search this chat", 1)], (
            engine, sheet)
        assert [sorted(row) for layer in view["layers"] if layer["kind"] == "sheet" for row in layer["over"]] == [
            ["box", "control", "overlap", "taken"]], (engine, view)
        # An open menu over Copy, beside what opened it, is counted the same way, never warned; its items are its own,
        # and where a press still reaches Copy under it is not read either.
        view, menu = reading(instance, css=".menu { display: block; }")
        assert menu["status"] == "clean" and layers(menu) == [(*notice, 0), (*latest, 0), ("menu", "Message actions", 1)], (
            engine, menu)
        rows = [row for layer in view["layers"] if layer["kind"] == "menu" for row in layer["over"]]
        assert [row["control"] for row in rows] == ["Copy"] and "reachable" not in rows[0], (engine, rows)


# The product's switch as Settings draws it (settings_controls.js: a label holding a transparent checkbox over its track,
# named by its row) on the product's own sheet (web/ui.css, laid in before the case's CSS), and a page notice over it.
SWITCH = """<!doctype html><html><head><style>%s</style></head><body><main id="content">
  <span id="row-name">Background thinking</span>
  <div class="place"><label class="ui-switch"><input type="checkbox" role="switch" id="row" aria-checked="false"
    aria-labelledby="row-name"><span class="ui-switch-track" aria-hidden="true"><span class="ui-switch-thumb"></span></span>
  </label></div></main><div class="toast-stack"><div class="toast" role="status">Saved</div></div></body></html>"""
SWITCH_CSS = """body { margin: 0; font: 14px sans-serif; } .place { position: absolute; left: 80px; top: 80px; }
  .toast-stack { position: fixed; left: 60px; top: 60px; z-index: 120; pointer-events: none; }
  .toast { width: 160px; height: 100px; background: #fff; pointer-events: auto; }"""


@pytest.mark.parametrize("engine", ENGINES)
def test_a_switch_is_pressed_on_its_label_and_counts_only_while_it_is_available(engine):
    sheet = (checks.WEB / "ui.css").read_text(encoding="utf-8")
    with browser(engine) as instance:
        def read(css="", script=""):
            view, found = reading(instance, SWITCH, f"{sheet}\n{SWITCH_CSS}\n{css}", script)
            return view["available"], found
        # Its checkbox is transparent over the track, so the label is the box a press meets: the notice lies on it.
        available, under = read()
        assert available == 1 and lying(under) == [("notice", "Saved", "Background thinking", 0)], (engine, under)
        assert under["status"] == "warn", (engine, under)
        # Beside the notice it is just as available, and nothing lies on it.
        available, beside = read(".place { left: 400px; }")
        assert available == 1 and beside["status"] == "clean" and lying(beside) == [], (engine, beside)
        # Disabled, in an inert box or in a transparent one, the same switch is not available: nothing lies on it.
        for css, script in (("", "document.getElementById('row').disabled = true"),
                            ("", "document.querySelector('.place').inert = true"), (".place { opacity: 0; }", "")):
            available, gone = read(css, script)
            assert available == 0 and gone["status"] == "clean" and lying(gone) == [], (engine, css, script, gone)

# The product's dialog as New project opens it (project_create.js on web/ui.css): a fixed backdrop, its scrim, carrying a
# dialog that stays in flow. Under it a page with one control under the dialog's box and one under the scrim alone, and a
# positioned panel holding a dialog in flow beside its words, so carried by nothing.
MODAL = """<!doctype html><html><head><style>%s</style></head><body><main id="content">
  <button id="under">Open</button><button id="aside">Files</button>
  <div class="panel"><p>Words beside it</p><div class="inline" role="dialog" aria-label="Inline">Inline</div></div></main>
  <div class="ui-modal-backdrop new-project-backdrop"><div class="ui-modal new-project-dialog" role="dialog" aria-modal="true"
    aria-labelledby="new-project-title"><div class="ui-modal-head"><h3 id="new-project-title">New project</h3></div>
    <div class="ui-modal-actions"><button type="button" class="btn btn-default">Cancel</button></div></div></div>
</body></html>"""
MODAL_CSS = """body { margin: 0; font: 14px sans-serif; } #content > button { position: absolute; width: 120px; height: 30px; }
  #content > #under { left: 100px; top: 200px; width: 800px; height: 200px; } #aside { left: 20px; top: 550px; }
  .panel { position: absolute; left: 600px; top: 20px; width: 200px; }"""


@pytest.mark.parametrize("engine", ENGINES)
def test_a_dialog_its_backdrop_carries_is_a_sheet_over_what_lies_under_its_box(engine):
    sheet = (checks.WEB / "ui.css").read_text(encoding="utf-8")
    with browser(engine) as instance:
        def read(script=""):
            return reading(instance, MODAL, f"{sheet}\n{MODAL_CSS}", script)
        # The walk meets a sheet: the page's control under its box lies under it, the one under the scrim alone does
        # not (the scrim takes its own presses), and Cancel is its own.
        view, found = read()
        assert found["status"] == "clean" and layers(found) == [("sheet", "New project", 1)], (engine, found)
        assert [row["control"] for row in view["layers"][0]["over"]] == ["Open"], (engine, view)
        # Carried alone by its backdrop it is a sheet without saying it is modal; a dialog in flow beside other content
        # is one only while it says it is modal.
        carried = read("document.querySelector('.new-project-dialog').removeAttribute('aria-modal')")[1]
        assert layers(carried) == [("sheet", "New project", 1)], (engine, carried)
        inline = read("document.querySelector('.inline').setAttribute('aria-modal', 'true')")[1]
        assert layers(inline) == [("sheet", "Inline", 0), ("sheet", "New project", 1)], (engine, inline)

# A feed's last row as the review's probe drew it: its control 40px tall with only its top 5px inside the scrolling feed,
# a notice over that strip; another row's control scrolled wholly out of the feed; and a control an absolute box carries
# out of a static clipping box, which only its containing block could cut.
CLIP = """<!doctype html><html><head><style>
  body { margin: 0; font: 14px sans-serif; }
  .feed { position: absolute; top: 100px; left: 100px; width: 130px; height: 50px; overflow: hidden; }
  .feed > button { position: absolute; left: 0; width: 100px; height: 40px; }
  #reply { bottom: -35px; } #gone { bottom: -80px; }
  .cut { overflow: hidden; height: 10px; } .cut > button { position: absolute; left: 400px; top: 300px; height: 30px; }
  .toast-stack { position: absolute; top: 145px; left: 100px; pointer-events: none; }
  .toast { width: 100px; height: 40px; background: #fff; pointer-events: auto; }
  %s
</style></head><body><div class="feed"><button id="reply">Reply</button><button id="gone">Copy</button></div>
  <div class="cut"><button>Carried out</button></div>
  <div class="toast-stack"><div class="toast" role="status">Saved</div></div></body></html>"""


@pytest.mark.parametrize("engine", ENGINES)
def test_a_control_counts_by_the_part_of_it_that_shows(engine):
    with browser(engine) as instance:
        # Reply's strip under the notice: a press there meets the notice, so it lies on Reply, reached at none of its
        # points; Copy, scrolled out, is not available; the control carried out of the static box is.
        view, found = reading(instance, CLIP)
        assert lying(found) == [("notice", "Saved", "Reply", 0)] and view["available"] == 2, (engine, view, found)
        row = next(row for row in found["observations"] if row.get("lies_on"))
        assert (row["box"], found["status"]) == ([100.0, 145.0, 100.0, 5.0], "warn"), (engine, row, found)
        # The notice beside the feed: the strip is Reply's own again, and nothing lies on it.
        view, found = reading(instance, CLIP, ".toast-stack { left: 600px; }")
        assert view["available"] == 2 and found["status"] == "clean" and lying(found) == [], (engine, found)

# A clipping box drawn with a scale, as the product lifts a pressed live card that clips what it holds
# (web/style.css .chat-live-card, [data-row-press="lift"]: scale(1.012)); its client box is in its own layout units. At
# twice the size a control in its right half shows whole; at the card's 1.012 a control at its edge shows a 5 px strip.
# The review's probe: a notice over what shows takes the press, and moved aside it gives the press back.
SCALED = """<!doctype html><html><head><style>
  body { margin: 0; font: 14px sans-serif; }
  .feed { position: absolute; left: 100px; top: 100px; height: 50px; overflow: hidden; transform-origin: top left; }
  .feed > button { position: absolute; top: 5px; width: 30px; height: 25px; }
  .toast-stack { position: absolute; pointer-events: none; } .toast { background: #fff; pointer-events: auto; }
  %s
</style></head><body><div class="feed"><button onclick="this.dataset.pressed = 1">Go</button></div>
  <div class="toast-stack"><div class="toast" role="status">Saved</div></div></body></html>"""
SCALES = [  # the feed and its control, the notice over what shows of it, where a press lands there, what shows
    (".feed { width: 100px; transform: scale(2); } .feed > button { left: 65px; }"
     " .toast-stack { left: 230px; top: 110px; } .toast { width: 60px; height: 50px; }", (260, 135), [230.0, 110.0, 60.0, 50.0]),
    (".feed { width: 600px; transform: scale(1.012); } .feed > button { left: 595px; }"
     " .toast-stack { left: 701px; top: 104px; } .toast { width: 8px; height: 32px; }", (704, 118), [702.14, 105.06, 5.06, 25.3]),
]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_clipping_box_drawn_with_a_scale_cuts_at_its_drawn_edges(engine):
    with browser(engine) as instance:
        for css, at, shows in SCALES:
            for aside in ("", ".toast-stack { left: 800px; }"):
                page = instance.new_page(viewport={"width": 1000, "height": 600})
                page.set_content(SCALED.replace("%s", css + aside))
                view = {"page": "chat", "viewport": "fixture", **page.evaluate(checks.COVER_JS)}
                page.mouse.click(*at)
                pressed = page.locator("button").get_attribute("data-pressed") == "1"
                page.close()
                found = checks.judge_cover([view])
                if aside:  # the press reaches what shows of the control, and nothing lies on it
                    assert pressed and view["available"] == 1 and found["status"] == "clean", (engine, css, view, found)
                    continue
                # The notice takes the press there: it lies on the control, reached at none of its points.
                assert not pressed and lying(found) == [("notice", "Saved", "Go", 0)], (engine, css, view, found)
                row = next(row for row in found["observations"] if row.get("lies_on"))
                assert (row["box"], found["status"]) == (shows, "warn"), (engine, css, row, found)

# A page as the walk meets it (measure_pages): a sidebar row that opens it, its header's two controls on one line, and
# a notice over the row's control; a script on the page may break the cover read, never the line's.
WALK = """<!doctype html><html><head><style>
  body { margin: 0; font: 14px sans-serif; }
  .page-header { display: flex; align-items: center; height: 60px; } .page-header button { height: 30px; }
  .toast-stack { position: fixed; left: 0; top: 0; pointer-events: none; }
  .toast { width: 160px; height: 60px; background: #fff; pointer-events: auto; }
</style></head><body><nav><button data-nav-page="files">Files</button></nav>
  <main id="content"><section class="page active" id="page-files"><div class="page-header app-page-header">
    <button>Open</button><button>New</button></div></section></main>
  <div class="toast-stack"><div class="toast" role="status">Saved</div></div>%s</body></html>"""
BROKEN_READ = "<script>document.elementsFromPoint = () => { throw new Error('injected cover read failure'); };</script>"


@pytest.mark.parametrize("engine", ENGINES)
def test_a_place_no_sidebar_row_opens_is_said_to_be_not_walked(engine):
    """Places stand in the window over the rooms (web/modules/place_window.js); one behind another's door has no row."""
    place = '<section id="place-window"><section class="page" id="page-skills"></section></section>'
    with browser(engine) as instance:
        page = instance.new_page(viewport={"width": 800, "height": 600})
        page.set_content(WALK.replace("%s", place))
        views = checks.measure_pages(page, "fixture")
    assert [(view["page"], view.get("not_walked")) for view in views] == [
        ("files", None), ("skills", "no sidebar row opens it")], (engine, views)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_cover_read_that_fails_leaves_the_line_measured_and_names_the_error(engine):
    with browser(engine) as instance:
        readings = []
        for script in ("", BROKEN_READ):
            page = instance.new_page(viewport={"width": 800, "height": 600})
            page.set_content(WALK.replace("%s", script))
            measured = checks.measure_pages(page, "fixture")
            page.close()
            readings.append((checks.judge_band(measured), checks.judge_cover(measured)))
        (line, covered), (kept, unread) = readings
        assert line["status"] == kept["status"] == "clean" and line["observations"] == kept["observations"], (engine, readings)
        assert covered["status"] == "warn", (engine, covered)
        assert unread["status"] == "not_run" and "injected cover read failure" in unread["reason"], (engine, unread)
