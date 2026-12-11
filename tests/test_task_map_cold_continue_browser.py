"""Back from a hidden Main with an evicted helper's page, using the real room socket hold/release."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests.test_room_return_browser import _SET_HIDDEN
from tests.test_task_card_b_browser import _at, _done, _evidence, card_room
from tests.test_task_map_browser import (
    BAND_GAP,
    FEED_TOP,
    INSIDE,
    TEAM_GONE,
    WENT_ON_ENDED,
    _live,
    _reads_a_line,
    _refused_after_move,
    _set_state,
    _settle,
    _skip_without_smoke,
    _team_rows,
    _to_work,
    _work_rows,
)

pytestmark = pytest.mark.ui_browser

# Neither moved work ever appears in this tab's active census or projected works.
COLD = {
    **_live("r-near", "r-far"),
    "task_bindings": {"r-next": {"project_id": "alpha", "chat_id": 7}, "r-other": {"project_id": "beta", "chat_id": 8}},
    "projects": [{"id": "alpha", "name": "Project Alpha", "chat_id": 7}, {"id": "beta", "name": "Project Beta", "chat_id": 8}],
}
PORTALS = '.chat-live-card[data-task-id^="r-"][data-portal="1"]'
BACK = '#page-chat .rw-back'


def _admitted(predecessor, successor):
    return {"data": {"type": "owner_continue_admitted", "predecessor_task_id": predecessor, "task_id": successor,
                     "ts": _at("23:19"), "owner_visible": True}}


def _handoff(task, project, clock):
    return ("chat", {"chat_id": 1, "role": "system", "system_type": "project_handoff", "task_id": task,
                     "project_id": project, "project_name": f"Project {project.capitalize()}", "ts": _at(clock),
                     "task_name": "Reading the updated list", "text": "Reading the updated list"})


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("delivered", [True, False], ids=["delivered", "no-edge"])
def test_hidden_main_back_uses_only_a_delivered_continue_edge(engine, delivered):
    playwright = _skip_without_smoke()
    width, height = (1100, 750) if engine == "chromium" else (390, 844)
    with playwright.sync_playwright() as pw, card_room(
        pw, engine, "light", width, height, coarse=width < 500, rows=_work_rows("r-near", 0), held_socket=True,
    ) as room:
        page, reads = room["page"], []
        page.on("request", lambda request: reads.append(request.url))
        page.locator('#chat-messages > .chat-live-card[data-task-id="r-near"]').wait_for()
        _set_state(page, room, _live("r-root", "r-near", "r-far"))
        _settle(page)
        _to_work(page, room, "r-root", _team_rows())
        assert any(line.startswith("Row block 3") for line in _reads_a_line(page))
        room["emit"]([_done("r-root", _at("23:16"))])
        page.locator('#chat-messages > .chat-live-card[data-task-id="r-root"][data-finished="1"]').wait_for()
        _set_state(page, room, _live("r-near", "r-far"))
        _to_work(page, room, "r-far", _work_rows("r-far", 30))
        # Move the feed itself, not a card's inner scrollbox. Retry the scroll observation if layout was still settling.
        page.locator(BACK).evaluate("button => button.focus({preventScroll: true})")
        page.wait_for_function(f"""() => {{
            if (({TEAM_GONE})()) return true;
            const feed = document.querySelector('#chat-messages');
            feed.scrollTop = feed.scrollHeight - feed.clientHeight;
            feed.dispatchEvent(new Event('scroll'));
            return false;
        }}""", polling=100, timeout=6000)

        # Model the document's visibility, not OS-level tab hiding; leave Main mounted with its Back bookmark.
        refused = _refused_after_move(page)
        page.evaluate(_SET_HIDDEN, True)
        assert page.evaluate("() => document.hidden && chat.ws.holding")
        reads.clear()
        if delivered:
            room["emit"]([("log", _admitted("r-root", "r-next"))])
        # Foreign admissions exceed the real hold's frame bound. If the hold takes them, it drops its own frames too.
        foreign = [_admitted(f"foreign-{i}", f"foreign-next-{i}") for i in range(520)]
        page.evaluate("frames => frames.forEach(row => emit('log', row))", foreign)
        room["emit"]([("chat", {"chat_id": 7, "role": "assistant", "content": "Other room only", "ts": _at("23:20")}),
                      _handoff("r-next", "alpha", "23:21"), _handoff("r-other", "beta", "23:22")])
        room["details"]["r-next"] = WENT_ON_ENDED
        room["details"]["r-other"] = {**WENT_ON_ENDED, "task_id": "r-other", "chat_id": 8, "project_id": "beta"}
        room["state"].clear()
        room["state"].update(COLD)
        assert page.locator(PORTALS).count() == 0
        assert not any("/api/tasks/r-next" in url for url in reads)
        released = page.evaluate(f"""selector => {{
            ({_SET_HIDDEN})(false);
            return {{holding: chat.ws.holding, ids: [...document.querySelectorAll(selector)].map(card => card.dataset.taskId)}};
        }}""", PORTALS)
        assert not released["holding"] and set(released["ids"]) == {"r-next", "r-other"}, released
        _set_state(page, room, COLD)
        next_card = page.locator(f'{PORTALS}[data-task-id="r-next"]')
        page.locator(f'{PORTALS}[data-task-id="r-next"][data-finished="1"]').wait_for(state="attached")
        page.locator(f'{PORTALS}[data-task-id="r-other"][data-finished="1"]').wait_for(state="attached")
        _settle(page)
        assert page.evaluate(TEAM_GONE)
        assert page.get_by_text("Other room only", exact=True).count() == 0
        assert page.locator(BACK).is_visible()
        page.evaluate(INSIDE, "r-next")
        page.evaluate(INSIDE, "r-other")
        top = page.evaluate(FEED_TOP)
        assert abs(page.evaluate(BAND_GAP, "r-next")) > 2, "the link must not already be at the reading band"
        reads.clear()
        refused.clear()
        page.locator(BACK).click()
        said = '.rw-sr[role="status"]'
        page.wait_for_function("""selector => /^(Returned to |The earlier reading place is no longer loaded)/.test(
            document.querySelector(selector)?.textContent || '')""", arg=f"#page-chat {said}")
        _settle(page)
        seen = {
            "released": released,
            "said": page.locator(f"#page-chat {said}").text_content(),
            "openings": page.evaluate("() => openings"),
            "closed": next_card.get_attribute("data-expanded") != "1" and not next_card.locator("details[open]").count(),
            "details": [urlparse(url).path for url in reads if "/api/tasks/" in url],
            "history_reads": [urlparse(url).query for url in reads if urlparse(url).path == "/api/chat/history"],
            "refused": [f"{r['status']} {r['body']['reason_code']}" for r in refused],
            "gaps": {task: page.evaluate(BAND_GAP, task) for task in ("r-next", "r-other")},
            "scroll_delta": page.evaluate(FEED_TOP) - top,
        }
        evidence = f"task-map/hidden-main-cold-continue-{engine}-{'delivered' if delivered else 'no-edge'}"
        if log := _evidence(f"{evidence}.json"):
            Path(log).write_text(json.dumps(seen, indent=2), encoding="utf-8")
        if shot := _evidence(f"{evidence}.png"):
            page.screenshot(path=shot)
        assert seen["closed"] and seen["openings"] == [] and seen["details"] == [], seen
        assert abs(seen["gaps"]["r-other"]) > 2, seen
        back_reads = [query for query in seen["history_reads"] if "reason=navigate" in query]
        if delivered:
            assert seen["said"] == "Returned to the nearest loaded place.", seen
            assert abs(seen["gaps"]["r-next"]) <= 2 and back_reads == [] and seen["refused"] == [], seen
        else:
            assert seen["said"] == "The earlier reading place is no longer loaded.", seen
            assert abs(seen["scroll_delta"]) <= 1 and len(back_reads) == 1, seen
            assert seen["refused"] == ["409 history_view_changed"], seen
