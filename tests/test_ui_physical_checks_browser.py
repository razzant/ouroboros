"""The line check's browser side (devtools/ui_physical_checks.py BAND_JS; #4383, owner decision 27.11.2026) in real
engines, on a page written for the case: a band's controls are its header's by structure, so one that left the row is
measured and warns, whether it moved a little or a whole row down, in the macOS window and in a browser; the sidebar's
first row is Find a project and +, never Main's card under it. WebKit is the engine of the desktop app's window,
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


def measure(instance, css="", mac=False):
    page = instance.new_page(viewport={"width": 1000, "height": 600}, device_scale_factor=2)
    page.set_content(PAGE.replace("%s", css) + (MAC if mac else ""))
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
