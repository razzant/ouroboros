"""The line check's browser side (devtools/ui_physical_checks.py BAND_JS; #4383, owner decision 27.11.2026) in real
engines, on a page written for the case: a band's controls are its header's by structure, so one that left the row is
measured and warns, whether it moved a little or a whole row down, in the macOS window and in a browser; the sidebar's
first row is Find a project and +, never Main's card under it. In Telegram's fullscreen a section's row holds what the
layout keeps on it (the drawer picture, and the action where the row has room), so the action a narrow row puts under
it is said and not compared, and either one moved off the row warns. WebKit is the engine of the desktop app's window,
Chromium the bundled one; a missing engine skips unless OUROBOROS_EXPECT_BROWSER_ENGINES is set."""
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
