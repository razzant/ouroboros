"""A Project work cut off before its result, on its own System row in Main (docs/DESIGN.md "Project completion mirror"),
in the real page: what the web tests of ``work_portal.test.js`` cannot see is the row's geometry and colour. The word and
its cause share one line, calm; Continue stands at the end of that row and turns into what became of the work, in place."""
from __future__ import annotations

import pytest

from tests import test_main_quiet_work_browser as quiet
from tests import test_room_work_browser as room_work
from tests.test_room_work_browser import activity
from tests.test_room_work_browser import room_ui as room_ui, subscription_ui as subscription_ui  # fixtures

pytestmark = [pytest.mark.ui_browser]

AUDIT = {**room_work.PROJECT, "id": "audit", "name": "Archive audit"}
CAUSE = "The task could not get a usable model answer, so it could not finish."
OFFER = {"eligible": True, "cause": "provider_unavailable", "refusal": ""}
WENT_ON = {"eligible": False, "refusal": "already_continued", "successor_task_id": "next", "state": "admitted"}


def _ending(task_id: str, minute: int, offer: dict | None = None, phase: str = "cancelled", cause: str = CAUSE) -> dict:
    """Main's row of a work that ended with no authored answer, as history and the live frame carry it."""
    word = {"cancelled": "Stopped", "error": "Failed"}[phase]
    return quiet._row(minute, 8, task_id=task_id, role="system", system_type="project_completion_summary",
                      project_id=AUDIT["id"], project_name=AUDIT["name"], task_name="Compare the notes", status="failed",
                      delivery_id=f"project-completion:{task_id}", text=f"{AUDIT['name']} › Compare the notes · {word}\n{cause}",
                      completion_notice={"neutral": False, "detail": cause, "phase": phase, "cause": cause,
                                         "undescribed": [], "salvage": ""},
                      **({"continuation_offer": offer} if offer else {}))


# The row as the reader sees it: its words, whether the word and the start of its cause share a line, the word's own
# colour against the row's text, and where its last control stands in the row of actions.
_LOOK = """(row) => {
    const at = (n) => n.getClientRects()[0], end = row.querySelector('.project-ending-next'), box = end?.getBoundingClientRect();
    const word = row.querySelector('.project-ending-head .ui-status'), cause = row.querySelector('.project-ending-cause');
    const actions = row.querySelector('.system-message-actions').getBoundingClientRect(), feed = row.closest('#chat-messages');
    return { head: row.querySelector('.project-ending-head').innerText.replace(/\\s+/g, ' ').trim(), tone: word.dataset.tone,
        oneLine: Math.abs(at(word).top - at(cause).top) < 4, end: end ? [...end.children].map((n) => n.innerText.trim()) : [],
        atEnd: box ? Math.round(actions.right - box.right) : null, inside: !box || box.right <= row.getBoundingClientRect().right,
        height: end?.querySelector('button')?.getBoundingClientRect().height || 0, overflow: feed.scrollWidth > feed.clientWidth + 1 };
}"""


@pytest.mark.parametrize("width, theme", [(1280, "light"), (390, "dark")])
def test_a_cut_off_work_goes_on_from_its_own_row(room_ui, width, theme):
    rejected = _ending("rejected", 206, phase="error", cause="The result did not meet the criteria.")
    history = [*quiet._page(200, 6), rejected, _ending("broke", 209, OFFER)]
    page, transport = quiet._open(room_ui, [history], viewport={"width": width, "height": 800}, theme=theme)
    transport.projects = [AUDIT]
    transport.refresh()
    asked = []
    page.route("**/api/tasks/broke/continue", lambda route: (asked.append(1), route.fulfill(
        json={"ok": True, "task_id": "broke", "successor_task_id": "next", "state": "admitted"})))
    row, name = page.locator('[data-delivery-id="project-completion:broke"]'), f"{width}-{theme}"
    look = lambda: row.evaluate(_LOOK)
    shot = lambda step: (quiet._rest(page), quiet._shot(page, room_ui["engine"], f"cut-off-{name}-{step}"))

    row.locator("[data-continue-task]").wait_for()
    seen = look()
    assert seen["head"] == f"Compare the notes Stopped · {CAUSE}" and seen["tone"] == "neutral" and seen["oneLine"], seen
    assert seen["end"] == ["Continue"] and seen["inside"] and not seen["overflow"], seen
    assert seen["atEnd"] <= 1 if width > 560 else seen["height"] >= 40, seen  # the row's end; on a phone a finger's target
    red = page.locator('[data-delivery-id="project-completion:rejected"]').evaluate(_LOOK)
    assert (red["tone"], red["end"]) == ("error", []), red
    shot("1-offer")

    top = row.bounding_box()["y"]
    row.locator("[data-continue-task]").click()
    row.locator(".project-ending-continued").wait_for()
    assert asked == [1] and look()["end"] == ["Continued"], "an admission alone claims no start"
    transport.activities = [activity("next", chat_id=AUDIT["chat_id"], project_id=AUDIT["id"])]
    transport.refresh()
    row.locator(".project-ending-next .chat-live-phase").wait_for()
    assert look()["end"] == ["Continued", "Working"] and abs(row.bounding_box()["y"] - top) <= 1, (look(), top)
    shot("2-continued")

    # The page again, from what the server says of the same row then, and the continuation's own ending below.
    transport.activities, transport.pages = [], [[*history[:-1], _ending("broke", 209, WENT_ON), _ending("next", 210, OFFER)]]
    page.reload()
    row.locator(".project-ending-next .chat-live-phase").wait_for()
    after = look()
    assert (after["head"], after["end"]) == (seen["head"], ["Continued", "Stopped"]) and not after["overflow"], after
    assert page.locator("[data-continue-task]").count() == 1, "only the last attempt offers Continue"
    shot("3-reloaded")
