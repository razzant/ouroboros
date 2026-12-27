"""Walks of the setup sheet that follow its own rail (the browser tests' shared helper).

The rail is the one list of steps the page draws: Sign in, Skills, Limits, Review, without Skills where this data root's
starter list is not offered. A walk reads it instead of counting, so the same test is right on both shapes.
"""
from __future__ import annotations

FIRST_RUN = ["accounts", "skills", "budget", "summary"]
SHAPES = [FIRST_RUN, [step for step in FIRST_RUN if step != "skills"]]

_RAIL = "() => [...document.querySelectorAll('.wizard-step')].map((step) => step.dataset.step)"
_CURRENT = "(id) => document.querySelector('.wizard-step[aria-current=\"step\"]')?.dataset.step === id"


def step_order(page) -> list:
    """The step ids this page draws, in order."""
    page.wait_for_selector(".wizard-step")
    return list(page.evaluate(_RAIL))


def at_step(page, step: str) -> None:
    """Wait until ``step`` is the current one: a way forward may wait for a key's answer first."""
    page.wait_for_function(_CURRENT, arg=step)


def walk(page, start: str, end: str) -> None:
    """Continue (or Back, when ``end`` comes first) from step ``start`` to step ``end``, one click per step between."""
    order = step_order(page)
    here, there = order.index(start), order.index(end)
    for index in range(here, there, 1 if there > here else -1):
        page.click("#next-btn" if there > here else "#back-btn")
        at_step(page, order[index + (1 if there > here else -1)])


def press_step(page, step: str) -> None:
    """Go to ``step`` by its own row in the rail."""
    page.click(f'.wizard-step[data-step="{step}"]')
    at_step(page, step)


def skip_to_review(page) -> None:
    """The short way: from a finished sign-in to Review in one press."""
    page.click("#skip-btn")
    at_step(page, "summary")


def untick_starter_skills(page) -> None:
    """From Review: back to Skills, Untick all, and to Review again, so an isolated root installs nothing from the
    public hub. Where the step is not offered nothing would install, and nothing is done."""
    if "skills" in step_order(page):
        press_step(page, "skills")
        page.locator('[data-starter-all="0"]').click()
        skip_to_review(page)


def rail_shows_its_steps(page) -> bool:
    """The rail draws one of the sheet's two shapes, every step the page was served among them."""
    served = page.evaluate("() => (window.__OURO_ONBOARDING_BOOTSTRAP__ || {}).stepOrder || []")
    return step_order(page) == [step for step in FIRST_RUN if step in served]
