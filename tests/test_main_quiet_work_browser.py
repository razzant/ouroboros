"""Main keeps no card of silent work no conversation began (docs/DESIGN.md "Conversation activity block"), in the real
page. The feed's geometry decides here what the web tests can only name, over the controlled transport of
``test_room_work_browser`` in Chromium and WebKit: a card leaves unseen, at rest, and the line read stands still; every
door lands on it at its place, loaded or not; a return never shows it. One case reads the server's own history: which
works those are, and which cards offer a Project, are the facts it projects from the stored results."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from ouroboros import dialogue_store as ds
from ouroboros.chat_references import reference_from_row
from tests import test_room_work_browser as room_work
from tests._shell_navigation import close_place, open_nav, rest
from tests._store_shared import seed_result
from tests._task_map_shared import pick_on_map
from tests.test_room_work_browser import Transport, activity, open_app, quiz_detail, settle_frames, trigger, waited
from tests.test_room_work_browser import room_ui as room_ui, subscription_ui as subscription_ui  # fixtures
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

FEED = "#chat-messages"
PROFILE = room_work.setup_browser.PREVIEW_SCOPE
APPROXIMATE = "Saved position could not be restored exactly."


def _ts(minute: int, second: int = 0) -> str:
    return f"2026-12-22T{8 + minute // 60:02d}:{minute % 60:02d}:{second:02d}Z"


def _row(minute: int, part: int, **fields) -> dict:
    offset = minute * 10 + part
    return {"ts": _ts(minute, part * 5), "chat_id": 1, "history_id": f"chat:{offset}",
            "history_position": {"source": "chat:main", "offset": offset}, **fields}


def _talk(minute: int) -> list[dict]:
    """One question and its answer, tall enough that a screen holds a few of them."""
    asked, answer = f"Question {minute}: what changed there?", f"Answer {minute}. " + "The notes go on with ordinary context. " * 9
    return [_row(minute, 0, role="user", text=asked, client_message_id=f"ask-{minute}", row_address=f"row:chat:{minute}0"),
            _row(minute, 5, role="assistant", text=answer, row_address=f"row:chat:{minute}5")]


WAKE = {"initiator": "consciousness", "suggested_name": "Looked through the rooms; nothing needs you."}


def _work(task_id: str, minute: int, facts: dict = WAKE, ending: dict | None = None) -> list[dict]:
    """A root work as history keeps it: what it said while it ran, and its silent ending unless ``ending`` says more."""
    named = {**facts, "suggested_name": f"{facts['suggested_name']} ({task_id})"}
    return [
        _row(minute, 7, task_id=task_id, role="assistant", is_progress=True, narration=True, text=f"Reading for {task_id}",
             row_address=f"row:chat:{minute}7", **named),
        _row(minute, 8, **{"task_id": task_id, "role": "system", "system_type": "task_summary", "summary_kind": "terminal_root_projection",
                           "text": "Done · no message", "status": "completed", "outcome_phase": "done", "outcome_final": True,
                           "wake_silent": True, "quiet_effective": True, **named, **(ending or {})}),
    ]


def _helpers(parent: str, minute: int, count: int = 3) -> list[dict]:
    return [_row(minute, 7, history_id=f"chat:{minute}7{index}", task_id=f"{parent}-h{index}", subagent_task_id=f"{parent}-h{index}",
                 parent_task_id=parent, root_task_id=parent, delegation_role="subagent", subagent_event="completed",
                 subagent_role=f"Reader {index}", status="completed", role="assistant", is_progress=True, narration=True,
                 text=f"Read room {index}.") for index in range(1, count + 1)]


def _live(row: dict) -> dict:
    """The live frame of a stored row: no history identity yet."""
    return {"type": "chat", "content": row["text"], **{key: value for key, value in row.items() if not key.startswith("history_")}}


class Paged(Transport):
    """The same page's transport with a history of several pages: ``pages`` from the oldest to the newest."""

    def __init__(self, page, pages, wakes=()):
        self.pages, self.reads = [list(rows) for rows in pages], []
        super().__init__(page)
        page.route("**/api/consciousness*", lambda route: route.fulfill(json={
            "enabled": True, "status": "sleeping", "detail": "Sleeping until 23:20.", "next_wake_at": "2027-01-01T20:20:00Z",
            "recent_wakes_coverage": "wakes that reached a model call in the last 48 h",
            "recent_wakes": [{"task_id": task_id, "chat_id": 1, "cause": "own", "summary": f"What {task_id} did", "phase": "done",
                              "started_at": _ts(minute)} for task_id, minute in wakes]}))

    def _history(self, route):
        query = parse_qs(urlparse(route.request.url).query)
        cursor, around = query.get("cursor", [""])[0], query.get("around", [""])[0]
        index, anchor = len(self.pages) - 1, {}
        if around:
            task_id = around.partition(":")[2]
            found = [(at, row) for at, rows in enumerate(self.pages) for row in rows if row.get("task_id") == task_id]
            assert found, around
            index, anchor = found[-1][0], {"anchor": {"state": "found", "task_id": task_id, "history_id": found[-1][1]["history_id"]}}
        elif cursor:
            index = int(cursor.partition(":")[2])
        self.reads.append(around or cursor or "newest")
        rows, older = self.pages[index], f"page:{index - 1}" if index else None
        route.fulfill(json={"profile_scope": PROFILE, "messages": rows, "progress": [], "has_more": bool(index),
                            "next_cursor": older, "page_cursor": f"page:{index}",
                            "window": {"complete": not index, "truncated_by": ["page"] if index else []}, **anchor})


# The feed as the reader has it: its rows in order, where its cards are and whether he sees them, who has the keyboard.
_SEEN = """() => {
    const feed = document.querySelector('#chat-messages'), box = feed.getBoundingClientRect();
    const bottom = Math.min(box.bottom, document.querySelector('#chat-input-area').getBoundingClientRect().top);
    const name = (n) => (n?.matches?.('.chat-live-card') ? n.dataset.taskId : n?.dataset?.rowAddress || n?.id || '');
    const rows = [...feed.children].filter((n) => !n.hidden && n.getClientRects().length && (n.matches('.chat-live-card') || n.dataset.rowAddress));
    const middle = (box.top + bottom) / 2;
    return { rows: rows.map(name), read: name(rows.find((n) => n.getBoundingClientRect().bottom > middle)),
        shown: rows.filter((n) => { const r = n.getBoundingClientRect(); return r.bottom > box.top && r.top < bottom; }).map(name),
        focus: name(document.activeElement), overflow: feed.scrollWidth > feed.clientWidth + 1,
        notices: [...document.querySelectorAll('.toast')].map((n) => n.textContent) };
}"""
# Every painted frame from now on: whether the card stands, whether any of it shows, and where each message in sight is.
_WATCH = """(task) => {
    const feed = document.querySelector('#chat-messages'), frames = window.__quiet = [];
    const frame = () => {
        if (window.__quiet !== frames) return;
        const box = feed.getBoundingClientRect(), bottom = Math.min(box.bottom, document.querySelector('#chat-input-area').getBoundingClientRect().top);
        const inSight = (r) => r.bottom > box.top && r.top < bottom;
        const card = feed.querySelector(`:scope > .chat-live-card[data-task-id="${task}"]`)?.getBoundingClientRect(), lines = {};
        for (const row of feed.children) {
            const r = row.dataset.rowAddress && row.dataset.taskId !== task && row.getBoundingClientRect();
            if (r && r.height && inSight(r)) lines[row.dataset.rowAddress] = r.top;
        }
        frames.push({ card: Boolean(card), seen: Boolean(card) && inSight(card), lines });
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
}"""


def _rest(page) -> None:
    """The feed at rest: its wheel's glide over and the frames a rest waits for painted."""
    page.evaluate("""async () => {
        const feed = document.querySelector('#chat-messages');
        for (let still = 0, at = NaN; still < 12;) {
            await new Promise(requestAnimationFrame);
            still = feed.scrollTop === at ? still + 1 : 0;
            at = feed.scrollTop;
        }
    }""")


def _wheel(page, dy: int) -> None:
    box = page.locator(FEED).bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + 200)
    page.mouse.wheel(0, dy)
    _rest(page)


def _left_unseen(page, task_id: str, dy: int) -> dict:
    """The reader moves on by ``dy``: the card stands while any of it shows, goes once it is out of sight and the feed
    rests, and on the frame it goes no line in sight has moved. Returns what he has then."""
    page.evaluate(_WATCH, task_id)
    _wheel(page, dy)
    page.wait_for_function("id => !document.querySelector(`#chat-messages > [data-task-id='${id}']`)", arg=task_id)
    settle_frames(page)
    frames = page.evaluate("() => { const frames = window.__quiet; window.__quiet = null; return frames; }")
    gone = next(i for i, frame in enumerate(frames) if not frame["card"])
    before, after = frames[gone - 1], frames[gone]
    assert gone and before["card"] and not before["seen"], ("it went while it showed", frames[max(0, gone - 3):gone + 1])
    kept = before["lines"].keys() & after["lines"].keys()
    assert kept and all(abs(before["lines"][line] - after["lines"][line]) <= 1 for line in kept), (before, after)
    return page.evaluate(_SEEN)


def _shot(page, engine: str, name: str) -> None:
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or os.environ.get("OUROBOROS_BROWSER_EVIDENCE_OUT")
    if root:
        folder = Path(root) / "main-quiet-work"
        folder.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(folder / f"{engine}-{name}.png"), animations="disabled")


def _open(ui, pages, *, wakes=(), viewport=None, theme="dark"):
    transport = Paged(ui["page"], pages, wakes)
    page = open_app(ui, transport, viewport=viewport or {"width": 1280, "height": 800}, theme=theme)
    page.locator(f'{FEED}[data-history-hydrated="true"]').wait_for()
    _rest(page)
    return page, transport


def _nav(page, name: str) -> None:
    if name == "chat":  # Main lies under the open place: its own × is the way back
        close_place(page)
    else:
        open_nav(page, name)


def _page(first: int, count: int, works: dict[int, list[dict]] | None = None) -> list[dict]:
    """``count`` minutes of talk from ``first``; ``works`` stand after the answer of their minute."""
    return [row for minute in range(first, first + count) for row in [*_talk(minute), *(works or {}).get(minute, [])]]


BROKE = {"quiet_effective": False, "wake_silent": False, "text": "Stopped", "status": "failed", "outcome_phase": "cancelled",
         "reason_code": "provider_unavailable", "continued_by": {"state": "admitted", "successor_task_id": "next"},
         "outcome_axes": {"lifecycle": {"status": "failed"}, "execution": {"status": "failed", "reason_code": "provider_unavailable"}}}
NEWEST = _page(200, 12, {203: [*_work("wake", 203), *_helpers("wake", 203)], 209: _work("spoke", 209, ending={
    "quiet_effective": False, "wake_silent": False, "text": "Done"})})
OLDER = _page(100, 6, {101: _work("early", 101)})


def test_a_silent_wake_has_no_card_after_a_reload_and_its_diary_door_stands_it_at_its_place(room_ui):
    page, transport = _open(room_ui, [OLDER, NEWEST], wakes=(("wake", 203), ("early", 101)))
    rows = page.evaluate(_SEEN)["rows"]
    assert rows[rows.index("row:chat:2035") + 1] == "row:chat:2040" and "wake" not in rows, rows
    assert "spoke" in rows, "a wake that told something keeps its card"
    _shot(page, room_ui["engine"], "01-reloaded")
    for task_id, before, after in (("wake", "row:chat:2035", "row:chat:2040"), ("early", "row:chat:1015", "row:chat:1020")):
        _nav(page, "dashboard")
        page.locator('#page-dashboard [role="tab"]', has_text="Consciousness").click()
        page.locator(f'[data-cx-wakes] [data-wake="{task_id}"] summary').click()
        page.locator(f'[data-cx-wakes] [data-open-task="{task_id}"]').click()
        card = page.locator(f'{FEED} > .chat-live-card[data-task-id="{task_id}"]')
        card.wait_for(state="visible")
        rest(page)  # the Dashboard's window has gone, and the focus is free to come to the card
        _rest(page)
        seen = page.evaluate(_SEEN)
        at = seen["rows"].index(task_id)
        assert seen["rows"][at - 1:at + 2] == [before, task_id, after], seen["rows"]
        assert task_id in seen["shown"] and seen["focus"] == task_id, seen
        assert card.locator(":scope > .chat-live-summary-button [data-live-phase]").inner_text() == "Done · no message"
        _shot(page, room_ui["engine"], f"02-door-{task_id}")
        if task_id == "wake":  # put back whole: its team opens as in any card, and what it left focused holds nothing
            pick_on_map(page, "wake-h1", FEED)
            card.locator(".task-map-hub").click()   # the wake's own words again
            card.locator(":scope > .chat-live-summary-button [data-live-disclosure]").click()
            _shot(page, room_ui["engine"], "02-door-wake-open")
        now = _left_unseen(page, task_id, 1600)
        assert now["rows"][now["rows"].index(before) + 1] == after, now["rows"]
        assert now["focus"] == "chat-messages", "the keyboard goes on from the feed"
    assert [read for read in transport.reads if read.startswith("task:")] == ["task:early"], "only the one not loaded is read"


def test_a_quote_of_a_line_inside_a_silent_card_lands_on_that_line(room_ui):
    asked = _row(212, 0, role="user", text="What did you read there?", client_message_id="ask-212", row_address="row:chat:2120",
                 reply_to={"address": "row:chat:2037", "chat_id": 1, "role": "assistant", "snippet": "Reading for wake", "task_id": "wake"})
    page, _ = _open(room_ui, [[*NEWEST, asked]])
    page.locator(f'{FEED} > [data-row-address="row:chat:2120"] .chat-quote').click()
    line = page.locator(f'{FEED} > .chat-live-card[data-task-id="wake"] .chat-live-line[data-row-address="row:chat:2037"]')
    line.wait_for(state="visible")
    _rest(page)
    assert "wake" in page.evaluate(_SEEN)["shown"] and line.bounding_box()["y"] > 40, line.bounding_box()
    _shot(page, room_ui["engine"], "02-quoted-line")
    rows = _left_unseen(page, "wake", 1600)["rows"]
    assert rows[rows.index("row:chat:2035") + 1] == "row:chat:2040", rows


def test_a_break_continued_stands_with_its_silent_outcome_where_it_broke(room_ui):
    page, _ = _open(room_ui, [_page(200, 12, {202: _work("broke", 202, ending=BROKE), 204: [*_work("next", 204), *_work("lone", 204)]})])
    for dy in (0, -6000, 6000):
        _wheel(page, dy)
        rows = page.evaluate(_SEEN)["rows"]
        assert rows[rows.index("row:chat:2025") + 1:][:2] == ["next", "row:chat:2030"] and not {"broke", "lone"} & set(rows), rows
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-task', { detail: { task_id: 'broke', chat_id: 1 } }))")
    page.wait_for_function("() => document.activeElement?.dataset.taskId === 'next'")  # either attempt's door leads to the one card
    lines = page.locator(f'{FEED} > .chat-live-card[data-task-id="next"] [data-live-episodes]').inner_text()
    assert "Episode 1" in lines and "Stopped" in lines and "Episode 2" in lines, lines
    _shot(page, room_ui["engine"], "08-continued")


# He came by a door: the message above still shows a line of itself, or he moved the card to the very top.
@pytest.mark.parametrize("lift", [0, 30])
def test_back_from_a_question_finds_the_silent_card_where_he_left_it_and_reads_nothing(room_ui, lift):
    page, transport = _open(room_ui, [NEWEST])
    transport.details["asks"] = quiz_detail("asks", "q-1", "Which archive goes first?", chat_id=1)
    transport.activities.append(activity("asks", **waited("q-1")))
    transport.refresh()
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-task', { detail: { task_id: 'wake', chat_id: 1 } }))")
    card = page.locator(f'{FEED} > .chat-live-card[data-task-id="wake"]')
    card.wait_for(state="visible")
    _wheel(page, lift)
    top, reads = card.bounding_box()["y"], list(transport.reads)
    trigger(page).click()
    page.locator("#page-chat .rw-row[data-id='asks'] .rw-pill-question").click()
    page.wait_for_function("() => document.activeElement?.classList.contains('chat-quiz-question')")
    card.wait_for(state="detached")  # out of sight and at rest it leaves
    page.locator("#page-chat .rw-back").click()
    card.wait_for(state="visible")
    _rest(page)
    assert abs(card.bounding_box()["y"] - top) <= 2, (card.bounding_box(), top)
    assert transport.reads == reads, transport.reads
    _shot(page, room_ui["engine"], f"09-back-{lift}")


def test_a_silent_wake_that_ends_on_the_screen_stays_until_it_is_out_of_sight_and_a_late_warning_brings_it_back(room_ui):
    page, transport = _open(room_ui, [NEWEST])
    start, end = _work("live", 215)
    feed = page.locator(FEED)
    card = page.locator(f'{FEED} > .chat-live-card[data-task-id="live"]')
    transport.send(_live(start))
    card.wait_for(state="visible")
    _rest(page)
    before = card.bounding_box()
    transport.send(_live(end))
    page.wait_for_function("() => document.querySelector('#chat-messages > [data-task-id=live]')?.dataset.finished === '1'")
    page.wait_for_timeout(600)
    after = card.bounding_box()
    assert after and abs(after["y"] - before["y"]) <= 40, "ended before his eyes, it stays where it was"
    _shot(page, room_ui["engine"], "03-ended-in-sight")
    seen = _left_unseen(page, "live", -1600)
    line = seen["read"]
    top = feed.evaluate("(f, line) => [...f.children].find((n) => n.dataset.rowAddress === line).getBoundingClientRect().top", line)
    # What comes late is told by the card itself, at its place; the reader's line stays.
    transport.send({"type": "log", "data": {
        "type": "task_done", "task_id": "live", "chat_id": 1, "status": "completed", "outcome_final": True, "ts": _ts(216), **WAKE,
        "quiet_effective": True, "wake_silent": True, "reason_code": "tool_failure",
        "outcome_axes": {"lifecycle": {"status": "completed"}, "execution": {"status": "degraded", "reason_code": "tool_failure"}}}})
    card.wait_for(state="attached")
    settle_frames(page)
    now = page.evaluate(_SEEN)
    assert now["rows"][-2:] == ["row:chat:2115", "live"], now["rows"][-3:]
    assert abs(feed.evaluate("(f, line) => [...f.children].find((n) => n.dataset.rowAddress === line).getBoundingClientRect().top", line)
               - top) <= 1, "his line did not move"
    assert card.locator("[data-live-phase]").text_content() == "Done with warnings"


@pytest.mark.parametrize("sheet", [False, True], ids=["window", "sheet"])
def test_a_return_to_main_shows_no_silent_card_and_puts_the_reader_back_without_a_notice(room_ui, sheet):
    """Main rests under a phone's sheet, and its return shows no card of a wake that ended silently. Under a window it lived
    on: closed, it stands as it was, the card he was reading too, until that is out of his sight."""
    page, transport = _open(room_ui, [NEWEST], viewport={"width": 390, "height": 844} if sheet else None)
    start, end = _work("away", 215)
    transport.send(_live(start))
    page.locator(f'{FEED} > .chat-live-card[data-task-id="away"]').wait_for(state="visible")
    for row in [row for minute in (216, 217, 218) for row in _talk(minute)]:
        transport.send(_live(row))
    page.wait_for_function("() => [...document.querySelectorAll('#chat-messages > *')].some((n) => n.textContent.includes('Answer 218.'))")
    _rest(page)
    # The wake is what he reads as he leaves: the first row in the band, the messages after it below.
    page.locator(FEED).evaluate("""feed => {
        const header = document.querySelector('#page-chat .chat-page-header').getBoundingClientRect().bottom;
        feed.scrollTop += feed.querySelector(':scope > [data-task-id=away]').getBoundingClientRect().top - header + 8;
        feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
    }""")
    _rest(page)
    words = "() => { const n = [...document.querySelectorAll('#chat-messages > *')].find((n) => n.textContent.includes('Question 216')); return n.getBoundingClientRect().top; }"
    top = page.evaluate(words)
    assert "away" in page.evaluate(_SEEN)["shown"]
    _nav(page, "settings")
    transport.send(_live(end))
    page.wait_for_timeout(300)
    page.evaluate("""() => { const main = document.querySelector('#page-chat'), shown = window.__back = [];
        const frame = () => { if (main.classList.contains('active')) shown.push(Boolean(main.querySelector('[data-task-id=away]')));
            if (window.__back === shown) requestAnimationFrame(frame); };
        requestAnimationFrame(frame); }""")
    _nav(page, "chat")
    _rest(page)
    page.wait_for_timeout(300)
    frames = page.evaluate("() => { const shown = window.__back; window.__back = null; return shown; }")
    assert frames and (not any(frames) if sheet else all(frames)), "every frame of Main on his return is of one kind"
    seen = page.evaluate(_SEEN)
    assert not [notice for notice in seen["notices"] if APPROXIMATE in notice], seen["notices"]
    assert page.get_by_text(APPROXIMATE).count() == 0
    assert abs(page.evaluate(words) - top) <= 1.5, "what followed it stands where he read it"
    _shot(page, room_ui["engine"], f"04-returned-{'sheet' if sheet else 'window'}")
    if not sheet:
        _wheel(page, 4000)
        page.locator(f'{FEED} > .chat-live-card[data-task-id="away"]').wait_for(state="detached")


def test_older_history_full_of_silent_wakes_leads_on_to_the_next_messages(room_ui):
    silent = [row for minute in range(150, 170) for row in _work(f"night-{minute}", minute)]
    page, transport = _open(room_ui, [OLDER, silent, NEWEST])
    transport.reads.clear()
    for _ in range(12):
        _wheel(page, -4000)
        if any("row:chat:1050" in row for row in page.evaluate(_SEEN)["rows"]):
            break
    seen = page.evaluate(_SEEN)
    assert transport.reads == ["page:1", "page:0"], transport.reads
    rows = seen["rows"]
    assert rows[rows.index("row:chat:1055") + 1] == "row:chat:2000" and not [row for row in rows if row.startswith("night")], rows
    assert "row:chat:2000" in seen["shown"] or "row:chat:1055" in seen["shown"], "he is where the older page joined"


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_a_phone_lands_on_a_silent_card_whole_and_without_a_sideways_scroll(room_ui, theme):
    page, _ = _open(room_ui, [NEWEST], wakes=(("wake", 203),), viewport={"width": 390, "height": 844}, theme=theme)
    assert "wake" not in page.evaluate(_SEEN)["rows"]
    _shot(page, room_ui["engine"], f"05-phone-{theme}-reloaded")
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-task', { detail: { task_id: 'wake', chat_id: 1 } }))")
    page.locator(f'{FEED} > .chat-live-card[data-task-id="wake"]').wait_for(state="visible")
    _rest(page)
    seen = page.evaluate(_SEEN)
    assert "wake" in seen["shown"] and not seen["overflow"], seen
    _shot(page, room_ui["engine"], f"06-phone-{theme}-door")


def _seed_real_history(root: Path) -> None:
    """Main as the server keeps it: the owner's own task, three silent works no conversation began (a turn a place called,
    a wake, a schedule's run), a wake that spoke, a silent one under a review override, and a place's turn still open."""
    start = datetime(2026, 10, 22, 10, 0, tzinfo=timezone.utc)
    asked = {"chat_id": 1, "ts": start.isoformat(), "direction": "in", "client_message_id": "owner-msg-1",
             "text": "Check the release pipeline and report back."}
    ds.append(root, "chat", asked, feed=True)
    place = {"work_kind": "presence", "focus": {"place_id": "tg:abstract-chat", "actor": {"display_name": "Wernisag"},
                                                "matched_wakes": ["reply"], "matched_labels": {"reply": "reply to it"}},
             "presence": {"place": {"label": "Abstract Ouroboros Chat"}, "event": {"provider": "Telegram"}}}
    wake = {"initiator": "consciousness", "wake_cause": "own_clock", "work_kind": "consciousness"}
    silent, spoke = {"wake_silent": True, "quiet_effective": True}, {"wake_silent": False, "quiet_effective": False}

    def ended(task_id: str, minute: int, title: str, metadata: dict, **result) -> None:
        ts, quiet = (start + timedelta(minutes=minute)).isoformat(), {key: result[key] for key in silent if key in result}
        seed_result(root, task_id, {"task_id": task_id, "status": "completed", "chat_id": 1, "outcome_phase": "done",
                                    "title": title, "result": f"{title}: done.", "metadata": metadata, **result})
        row = {"chat_id": 1, "ts": ts, "task_id": task_id, "text": f"{title}: done."}
        ds.append(root, "progress", {**row, "direction": "out", "is_progress": True}, feed=True)
        ds.append(root, "chat", {**row, "direction": "system", "type": "task_summary", "status": "completed", **quiet}, feed=True)

    ended("owner-task", 1, "Release pipeline check", {"work_kind": "owner"}, text=asked["text"],
          origin_message_ref=reference_from_row(asked))
    ended("silent-place", 5, "Read a thread in Abstract Ouroboros Chat", place, **silent)
    ended("silent-wake", 14, "Checked repo drift and nightly logs", wake, **silent)
    ended("silent-schedule", 19, "Hourly health sweep", {"schedule_occurrence": "occ-1", "schedule_name": "Hourly health sweep",
                                                         "work_kind": "owner"}, schedule_name="Hourly health sweep", **silent)
    ended("speaking-wake", 21, "Morning check-in note", wake, owner_message_sent=True, main_message_sent=True, **spoke)
    ds.append(root, "chat", {"chat_id": 1, "ts": (start + timedelta(minutes=21, seconds=30)).isoformat(), "direction": "out",
                             "type": "proactive_message", "task_id": "speaking-wake",
                             "text": "Good morning — the nightly checks finished cleanly."}, feed=True)
    warned_at = (start + timedelta(minutes=23)).isoformat()
    ended("warned-wake", 23, "Nightly audit with review override", wake, **silent, review_overrides={
        "count": 1, "latest": {"at": warned_at, "reason": "fail", "task_id": "warned-wake", "text": "Checklist item failed"}})
    # A place's turn still open, known by its result, one message and one tool call: history itself makes its evidence row.
    open_at = (start + timedelta(minutes=25)).isoformat()
    seed_result(root, "open-place", {"task_id": "open-place", "status": "scheduled", "chat_id": 1,
                                     "title": "Checking reply in Abstract Ouroboros Chat", "metadata": place})
    ds.append(root, "chat", {"chat_id": 1, "ts": open_at, "direction": "out", "type": "proactive_message",
                             "task_id": "open-place", "text": "Checking the group thread now."}, feed=True)
    (root / "logs").mkdir(exist_ok=True)
    with (root / "logs" / "tools.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"task_id": "open-place", "ts": open_at, "type": "tool_call", "tool": "read_file",
                              "invocation_id": "open-place-tool", "is_error": False}) + "\n")


def test_the_servers_history_says_which_works_leave_no_card_and_which_offer_a_project(direct_server_with_data):
    from playwright.sync_api import expect, sync_playwright

    _seed_real_history(Path(direct_server_with_data["data_dir"]))
    errors: list = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 1400})
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        payloads: list[dict] = []
        page.on("response", lambda response: urlparse(response.url).path == "/api/chat/history" and response.status == 200
                and payloads.append(response.json()))
        try:
            page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
            card = lambda task_id: page.locator(f'{FEED} > .chat-live-card[data-task-id="{task_id}"]')  # noqa: E731
            expect(card("speaking-wake")).to_be_visible(timeout=20_000)
            settle_frames(page)
            stands = page.locator(f"{FEED} > .chat-live-card").evaluate_all("cards => cards.map((n) => n.dataset.taskId)")
            assert stands == ["owner-task", "speaking-wake", "warned-wake", "open-place"], stands
            evidence = [row for payload in payloads for row in payload.get("messages") or []
                        if row.get("task_id") == "open-place" and row.get("system_type") == "task_evidence"]
            assert evidence and evidence[-1]["task_phase"] == "unfinished", evidence
            assert evidence[-1]["convertible_to_project"] is False, evidence[-1]
            assert (evidence[-1].get("place_origin") or {}).get("place_id") == "tg:abstract-chat", evidence[-1]
            assert card("open-place").get_attribute("data-finished") == "0"
            for task_id, offered in (("owner-task", True), ("speaking-wake", False), ("warned-wake", False), ("open-place", False)):
                assert card(task_id).locator("button").filter(has_text="Turn into project").count() == int(offered), task_id
                card(task_id).click(button="right")
                menu = page.locator(".chat-row-menu")
                expect(menu).to_be_visible()
                assert (menu.get_by_text("Turn into project").count() > 0) is offered, task_id
                page.keyboard.press("Escape")
                expect(menu).to_have_count(0)
            _shot(page, "chromium", "07-servers-history")
            assert not errors, errors
        finally:
            browser.close()
