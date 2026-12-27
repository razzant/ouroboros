"""The setup sheet (docs/DESIGN.md §7) in real engines: the box, the rail, the one scroller and the footer that never
moves, at every size setup is opened at. The page opens on an install that already has a key, so the walk needs nothing
of the sign-in step's own face, and the steps it scrolls are filled to a known height.
"""
from __future__ import annotations

import pathlib

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests._wizard_walk import at_step, press_step, rail_shows_its_steps, skip_to_review, walk
from tests._subscription_browser_shared import subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]

STARTER = (pathlib.Path(__file__).resolve().parents[1] / "web/tests/fixtures/skills_v4/onboarding_starter_skills.json").read_text(
    encoding="utf-8")
# A desk, the desktop app's window, its smallest, an older app's setup window, and the phones.
SIZES = [(1440, 900), (1100, 750), (980, 780), (800, 500), (390, 844), (320, 640)]

FACTS = r"""() => {
  const box = (el) => { const b = el.getBoundingClientRect(); return {x: b.left, y: b.top, w: b.width, h: b.height, right: b.right, bottom: b.bottom}; };
  const shell = document.querySelector('.wizard-shell'), at = box(shell), rail = box(document.querySelector('.sheet-rail'));
  const shown = [...document.querySelectorAll('.wizard-footer button, .wizard-step, #setup-language')].filter((el) => el.getClientRects().length);
  const free = (el) => { const b = el.getBoundingClientRect(), hit = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2); return Boolean(hit && (el === hit || el.contains(hit))); };
  const heading = document.querySelector('.step-title').getBoundingClientRect(), chip = document.querySelector('#setup-language').getBoundingClientRect();
  return {shell: at, page: [document.documentElement.scrollWidth - innerWidth, document.documentElement.scrollHeight - innerHeight], columns: getComputedStyle(shell).gridTemplateColumns.split(' ').length,
    covered: shown.filter((el) => !free(el)).map((el) => el.id || el.dataset.step),
    outside: shown.filter((el) => { const b = el.getBoundingClientRect(); return b.left < at.x - 0.5 || b.right > at.right + 0.5 || b.top < at.y - 0.5 || b.bottom > at.bottom + 0.5; }).map((el) => el.id || el.dataset.step),
    clipped: [...document.querySelectorAll('.wizard-step-title')].filter((el) => el.scrollWidth > el.clientWidth + 1).map((el) => el.textContent), rail,
    chipOverTitle: chip.top < heading.bottom && chip.bottom > heading.top && chip.left < heading.right - 170 && innerWidth >= 720,
    next: box(document.querySelector('#next-btn'))}; }"""


@pytest.fixture(params=["chromium", "webkit"])
def setup(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["bootstrap"]["freshInstall"] = False
    ui["bootstrap"]["initialState"].update(openrouterKey="***set***", mainModel="z-ai/glm-5.3", automaticModels=[])
    ui["page"].route("**/api/onboarding/starter-skills", lambda route: route.fulfill(content_type="application/json", body=STARTER))
    return ui


def _open(ui, size, theme="light"):
    page = ui["page"]
    page.set_viewport_size(dict(zip(("width", "height"), size)))
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector("#next-btn:not([disabled])")
    page.wait_for_function("() => document.querySelector('.wizard-step[data-step=\"summary\"]').disabled === false")
    return page


def _fill(page, height):
    """One tall block in the current step, whatever the step draws: the sheet's scroller is what is looked at."""
    page.evaluate("""(height) => { const tall = document.createElement('div'); tall.id = 'tall'; tall.style.cssText = `height:${height}px;flex:none`;
        tall.innerHTML = '<button type="button" id="far" style="margin-top:' + (height - 40) + 'px">far</button>'; document.querySelector('.sheet-body').append(tall); }""", height)


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", SIZES, ids=lambda size: "x".join(map(str, size)))
def test_the_sheet_keeps_its_box_and_its_way_forward_on_every_step(setup, size, theme, tmp_path):
    evidence = diagnostic_directory(tmp_path / "frames", "sheet", publish=True)
    setup["page"].emulate_media(reduced_motion="reduce")  # the places are looked at, not the travel between them
    page = _open(setup, size, theme)
    assert rail_shows_its_steps(page)
    width, height = size
    seen = []
    for step in ["accounts", "skills", "budget", "summary"]:
        if step != "accounts":
            page.click("#next-btn")
            at_step(page, step)
        facts = page.evaluate(FACTS)
        page.screenshot(path=str(evidence / f"{width}x{height}-{theme}-{step}.png"))
        assert max(facts["page"]) <= 0, facts["page"]
        assert not facts["covered"] and not facts["outside"] and not facts["clipped"], facts
        assert not facts["chipOverTitle"], step
        seen.append((facts["shell"]["w"], facts["shell"]["h"], round(facts["next"]["right"]), round(facts["next"]["bottom"])))
        assert facts["columns"] == (2 if width >= 720 else 3)
    assert len(set(seen)) == 1, "the sheet and its button stand still from step to step"
    assert seen[0][:2] == ((width, height) if width < 720 else (min(880, width - 40), min(560, height - (24 if height <= 640 else 40))))


@pytest.mark.parametrize("size", [(1100, 750), (390, 640)], ids=["app", "phone"])
def test_a_tall_step_scrolls_inside_and_back_returns_to_its_place(setup, size):
    many = {"groups": [{"category": "x", "label": "Many", "items": [{"id": f"h/{n}", "name": f"skill {n}"} for n in range(90)]}]}
    setup["page"].route("**/api/onboarding/starter-skills", lambda route: route.fulfill(json=many))
    page = _open(setup, size)
    press_step(page, "skills")
    page.wait_for_selector("[data-starter-item]")
    body = page.locator(".sheet-body")
    foot = page.locator("#next-btn").bounding_box()
    box = body.bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, 150)
    page.wait_for_function("() => document.querySelector('.sheet-body').scrollTop >= 100")
    left = body.evaluate("el => el.scrollTop")
    assert page.evaluate("document.scrollingElement.scrollTop") == 0 and page.locator("#next-btn").bounding_box() == foot
    walk(page, "skills", "budget")
    assert body.evaluate("el => el.scrollTop") == 0
    assert page.evaluate("document.activeElement.matches('.step-title')")
    if size[0] >= 720:  # the title stays, so nothing goes under the language chip
        _fill(page, 1200)
        body.evaluate("el => { el.scrollTop = 300; }")
        assert abs(page.locator(".sheet-body > .step-title").bounding_box()["y"] - page.locator(".wizard-shell").bounding_box()["y"]) <= 1
    walk(page, "budget", "skills")
    page.wait_for_function("(top) => Math.abs(document.querySelector('.sheet-body').scrollTop - top) <= 1", arg=left)
    # What the keyboard reaches comes into the scroller's view, clear of the footer.
    _fill(page, 1200)
    page.evaluate("document.querySelector('#far').focus()")
    page.wait_for_function("""() => { const far = document.querySelector('#far').getBoundingClientRect(), body = document.querySelector('.sheet-body').getBoundingClientRect();
        return far.top >= body.top && far.bottom <= body.bottom + 1; }""")


def test_a_long_refusal_stands_over_the_buttons_and_moves_none_off_the_sheet(setup):
    page = _open(setup, (320, 640))
    skip_to_review(page)
    page.route("**/api/onboarding/complete", lambda route: route.fulfill(status=400, json={
        "saved": False, "error": "The engine refused this setup because one of the accounts it names is signed out. " * 5}))
    page.click("#next-btn")
    page.wait_for_selector(".wizard-error:not([hidden])")
    facts = page.evaluate(FACTS)
    assert not facts["covered"] and not facts["outside"] and max(facts["page"]) <= 0, facts
    said, body = page.locator(".wizard-error").bounding_box(), page.locator(".sheet-body").bounding_box()
    assert said["height"] < 120 and body["height"] > 150, (said, body)


@pytest.mark.parametrize("size", [(1100, 750), (390, 844)], ids=["app", "phone"])
def test_the_language_menu_stages_a_choice_and_says_when_it_comes(setup, size):
    from playwright.sync_api import expect

    page = _open(setup, size)
    saved = []
    page.route("**/api/ui/i18n/language", lambda route: (saved.append(route.request.post_data_json), route.fulfill(json={"language": "en", "english": True, "entries": {}})))
    chip = page.locator("#setup-language")
    chip.click()
    menu = page.locator(".sheet-language-menu")
    expect(menu).to_contain_text("I’ll switch once I’m awake.")
    box = menu.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= size[0] and box["y"] + box["height"] <= size[1]
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)
    assert page.evaluate("document.activeElement.id") == "setup-language"
    chip.click()
    menu.get_by_role("menuitem", name="Other").click()
    page.locator("#setup-language-other").fill("Quenya")
    page.keyboard.press("Enter")
    expect(page.locator(".sheet-language-field")).to_have_count(0)
    expect(chip).to_contain_text("Quenya")
    assert saved == [], "a choice made before Start is written after it"
