"""A locked Publish and the Sources counts in real engines, with no running backend (owner decision of 27.11.2026).

A locked Publish says why inside its open menu, with Open Settings only for the key the host names.
A Sources count is a fact of a list read for that source: never 0 from an unread one; Built in counts what is installed.
"""

from __future__ import annotations

import pytest

from tests._skills_page_harness import (
    capture,
    fixture,
    open_skills,
    open_view,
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


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_sources_counts_are_facts_of_a_read_list_and_built_in_counts_what_is_installed(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        sources = fixture("skill_sources.json")
        for row in sources["sources"]:
            row["confirmed"] = True  # the one-time hub question is its own test
        installed = [_row("telegram", "Telegram", source="native", payload_root="skills/native/telegram"),
                     _row("weather", "Local forecast")]
        skills = open_skills(page, extensions=installed, sources=sources)
        skills.fail("/api/skill-catalog", "catalog service unavailable")
        page.goto(URL, wait_until="domcontentloaded")
        page.locator('.skills-card[data-skill="telegram"]').wait_for()
        open_view(page, "sources")
        rows = page.locator(".skills-source-row")
        rows.first.wait_for()
        facts = lambda source_id: page.locator(f'[data-source-row="{source_id}"] .skills-source-facts').inner_text()
        page.wait_for_function("document.querySelector('[data-source-row=builtin] .skills-source-facts')?.textContent.includes('installed')")
        assert facts("builtin") == "1 installed"
        for source_id in ("ouroboros", "ouroboros-community", "my-folder"):
            assert "0 skills" not in facts(source_id) and facts(source_id).count("not read") + facts(source_id).count("couldn’t be read") == 1, \
                (source_id, facts(source_id))
        capture(page, browser_name, width, "sources-unread")
        # The catalogue answers: each row counts its own list; Built in still counts what is installed.
        skills.answers["/api/skill-catalog"] = fixture("skill_catalog.json")
        page.locator('[data-source-menu="ouroboros"]').click()
        page.locator("body > .skills-card-menu-dialog:not([data-leaving]) [data-menu-action=refresh]").click()
        page.wait_for_function("document.querySelector('[data-source-row=ouroboros] .skills-source-facts')?.textContent.includes('4 skills')")
        assert "4 skills by 4 authors" in facts("ouroboros-community") and facts("builtin") == "1 installed"
    finally:
        if skills:
            skills.close(browser)


@pytest.mark.parametrize("browser_name,width", ENGINES)
def test_the_first_start_question_names_no_count_its_sources_have_not_given(skills_browser, browser_name, width):
    browser = getattr(skills_browser, browser_name).launch(headless=True)
    skills = None
    try:
        page = browser.new_page(viewport={"width": width, "height": 900})
        skills = open_skills(page, extensions=[_row("weather", "Local forecast")], sources=fixture("skill_sources.json"))
        skills.fail("/api/skill-catalog", "catalog service unavailable")
        page.goto(URL, wait_until="domcontentloaded")
        page.locator('.skills-card[data-skill="weather"]').wait_for()
        open_view(page, "sources")
        dialog = page.locator(".skills-dialog")
        dialog.wait_for()
        words = dialog.inner_text()
        assert "Skills marked Official by the maintainer" in words and "Skills shared by other people" in words, words
        assert "0 skills" not in words
    finally:
        if skills:
            skills.close(browser)
