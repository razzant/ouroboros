"""A locked Publish in real engines, with no running backend (owner decision of 27.11.2026).

A locked Publish says why inside its open menu, with Open Settings only for the key the host names.
"""

from __future__ import annotations

import pytest

from tests._skills_page_harness import (
    capture,
    open_skills,
    skills_browser as _skills_browser,
    URL,
)

pytestmark = [pytest.mark.ui_browser]
skills_browser = _skills_browser
ENGINES = [("chromium", 1280), ("webkit", 390)]


def _row(name: str, description: str, **extra):
    return {"name": name, "source": "external", "description": description, "version": "1.0", "enabled": True,
            "review_status": "clean", "review_stale": False, "payload_root": f"skills/external/{name}",
            "content_hash": "a" * 64, "grants": {"all_granted": True}, "permissions": [], "removal": "delete",
            "review_gate": {"executable_review": True}, **extra}


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_a_locked_publish_says_why_in_its_open_menu_and_opens_settings_for_the_named_key(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        reason = "Configure GITHUB_TOKEN in Settings → Accounts and keys"
        locked = {"visible": True, "publication_ready": False, "task_start_allowed": False, "disabled": True,
                  "state": "hard_block", "reason": reason, "needs_key": "GITHUB_TOKEN"}
        skills = open_skills(page, extensions=[_row("weather", "Local forecast", submit_hub=locked)])
        page.goto(URL, wait_until="domcontentloaded")
        trigger = page.locator('.skills-card[data-skill="weather"] [data-skill-menu-trigger]')
        trigger.click()
        menu = page.locator("body > .skills-card-menu-dialog:not([data-leaving])")
        publish = menu.locator(".skills-submit-hub")
        note = menu.locator("[data-submit-note]")
        assert publish.get_attribute("aria-disabled") == "true" and note.inner_text() == reason
        assert publish.get_attribute("aria-describedby") == note.get_attribute("id")
        remedy = menu.get_by_role("menuitem", name="Open Settings")
        assert remedy.get_attribute("aria-describedby") == note.get_attribute("id")
        items = menu.locator("[role=menuitem], [data-submit-note]").evaluate_all("nodes => nodes.map(node => node.textContent.trim())")
        assert items[items.index("Publish…") + 1: items.index("Publish…") + 3] == [reason, "Open Settings"], items
        box, view = menu.bounding_box(), page.viewport_size
        assert box["x"] >= 0 and box["x"] + box["width"] <= view["width"], ("the taller menu stays in the window", box)
        capture(page, browser_name, width, "publish-locked")
        # A press on the locked row reads it: the menu stays, and no notice repeats what it already says.
        publish.click(force=True)
        assert menu.is_visible() and page.locator(".toast").count() == 0
        # The keyboard passes over the locked row to Open Settings, which says the same reason.
        page.keyboard.press("Home")
        walked = []
        for _ in range(4):
            walked.append(page.evaluate("document.activeElement.textContent.trim()"))
            page.keyboard.press("ArrowDown")
        assert "Publish…" not in walked and "Open Settings" in walked, walked
        remedy.click()
        page.wait_for_function("Array.isArray(window.settingsOpened)")
        path, options = page.evaluate("window.settingsOpened")
        assert path == "accounts" and options.get("row") == "GITHUB_TOKEN", options
        assert menu.count() == 0
        assert page.evaluate("window.settingsOpened[1].opener === document.querySelector('.skills-card[data-skill=weather] [data-skill-menu-trigger]')"), \
            "Back from Accounts returns to the skill's ⋮, whichever engine focused what"
    finally:
        if skills:
            skills.close(browser)
