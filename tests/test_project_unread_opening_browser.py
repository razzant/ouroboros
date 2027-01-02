"""Opening an unread Project room shows the message that arrived last however far below the
first history page it lies (owner decision 2026-10-11; DESIGN "Unread").

Real server, real producer seam (``message_bus.send_with_budget``), real history endpoint and
read cursor. A reply is buried by its children's words — card content, so the reply stays the
room's newest message — deeper than the recent read and than the pages the pager keeps loaded,
or past the recent read's bounded search. The opening reads the older pages itself and lands on
the reply once; the reader's own move, a box scrolled, a question opened from Main, a closed or
hidden room or a failed page ends that reach, and a later read never resumes it.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from ouroboros.gateway.history_paging import _ARRIVAL_SEARCH_ROWS, _RECENT_WINDOW_ROWS, _unpack_cursor
from tests._shell_navigation import HOLD_CLOSING, LET_CLOSE, close_place, open_nav, rest
from tests.test_project_unread_read_band_browser import PANEL, _client, _unread, _wait_for
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data
from tests.ui_chat_viewport_smoke import _SETTLE_RESTORE_FRAMES, _emit_ws_frame

pytestmark = [pytest.mark.ui_browser]
REPLY = "STANDALONE REPLY: show this on opening"
_OLDER = "/api/chat/history"
# The reply's box against the band the reader sees: the feed less the composer drawn over it.
_SHOWN = """(messages, text) => {
    const node = [...messages.querySelectorAll('[data-history-id]')].find(n => n.textContent.includes(text));
    if (!node) return null;
    const r = node.getBoundingClientRect(), feed = messages.getBoundingClientRect();
    const composer = messages.parentElement.querySelector('.chat-input-area').getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, feedTop: feed.top, bandBottom: Math.min(feed.bottom, composer.top),
            nodes: messages.querySelectorAll('[data-history-id]').length};
}"""


def _buried_room(data, monkeypatch, project_id, children, chat_id=None):
    """A reply, then ``children`` words of 40 child tasks through the real producer, in a new room or
    after what ``chat_id`` holds."""
    from ouroboros.projects_registry import create_project, get_project
    from supervisor import message_bus

    chat_id = chat_id or create_project(data, project_id, name=project_id.replace("-", " ").title())["chat_id"]
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = lambda _frame: None
    monkeypatch.setattr(message_bus, "DATA_DIR", data)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7, "session_id": project_id})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    message_bus.send_with_budget(chat_id, REPLY)
    revision = get_project(data, project_id)["visible_revision"]
    for index in range(children):
        child = f"child-{index % 40}"
        message_bus.send_with_budget(chat_id, f"Child word {index}", task_id=child, progress_meta={
            "delegation_role": "subagent", "subagent_task_id": child, "parent_task_id": "root-1", "root_task_id": "root-1"})
    assert get_project(data, project_id)["visible_revision"] == revision, "a child's words are card content"
    return chat_id, revision


def _cursor(url):
    """A history request's cursor as the server reads it back (``history_paging._unpack_cursor``: plain, or
    deflated for an ``after`` cursor naming a window's held rows); None for a request without one."""
    cursor = parse_qs(urlparse(url).query).get("cursor")
    return _unpack_cursor(cursor[0]) if cursor else None


def _cursor_kind(url):
    """The read a history request's cursor names: ``older`` walks a chain's pages, ``page`` reads one
    again, ``after`` takes what arrived since the window's newest read; None reads the newest page."""
    cursor = _cursor(url)
    return cursor["kind"] if cursor else None


class _Room:
    """One client opening the unread room; selected older requests may be held, or one failed.
    Every other history read with a cursor (an ``after`` read of new arrivals) is recorded in ``reads``."""

    def __init__(self, browser, url, project_id, hold=None, fail=None, init=()):
        self.acks, self.older, self.held, self.reads = [], [], [], []
        self.page, self.row = _client(browser, url, project_id, self.acks, init)
        self.project_id = project_id
        holds = hold if isinstance(hold, tuple) else (hold,)

        def route(route):
            self.older.append(route.request.url)
            if len(self.older) in holds:
                self.held.append(route)
            elif len(self.older) == fail:
                route.fulfill(status=503, content_type="application/json", body='{"error": "unavailable"}')
            else:
                route.continue_()
        self.page.route(lambda url: _OLDER in url and _cursor_kind(url) == "older", route)
        self.page.on("request", lambda request: self.reads.append((_cursor_kind(request.url), request.url))
                     if _OLDER in request.url and _cursor_kind(request.url) not in (None, "older") else None)
        self.messages = self.page.locator(PANEL)

    def open(self):
        self.row.evaluate("el => el.click()")
        self.messages.locator(".chat-bubble").first.wait_for(state="attached")

    def seen(self):
        return [ack["project_seen_revision"][self.project_id] for ack in self.acks
                if self.project_id in (ack.get("project_seen_revision") or {})]

    def release(self):
        for route in self.held:
            try:
                route.continue_()
            except Exception:  # noqa: BLE001 - a closed room aborted the request it was waiting for
                pass
        self.held.clear()

    def settled(self, wait=1500):
        self.page.evaluate(_SETTLE_RESTORE_FRAMES)
        self.page.wait_for_timeout(wait)

    def shown(self):
        return self.messages.evaluate(_SHOWN, REPLY)


def _texts(response):
    """The texts of the rows a history read answered with (none for a read that failed)."""
    try:
        return [row.get("text") for row in response.json().get("messages", [])]
    except Exception:  # noqa: BLE001 - a failed or non-JSON answer brought no rows
        return []


def _evidence(data, name, **facts):
    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", data.parent))
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / f"{name}.json").write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")
    return evidence


def _on_screen(box):
    return box is not None and box["top"] >= box["feedTop"] - 1 and box["top"] < box["bandBottom"]


def _in_band(box):
    """Some of the reply inside the band: what a read needs; a landing (`_on_screen`) puts its top there."""
    return box is not None and box["bottom"] > box["feedTop"] and box["top"] < box["bandBottom"]


@pytest.mark.parametrize("children", [160, 900, 1310], ids=["buried", "past-kept-pages", "past-bounded-search"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_an_unread_room_opens_on_its_reply_however_deep_its_childrens_words_bury_it(
        direct_server_with_data, monkeypatch, engine, children):
    """160 child words fill the recent read (the retained regression); 900 put the reply past the
    three pages the pager keeps; 1310 outrun the recent read's bounded search (its window of the room's
    newest rows and the rows it searches past it), so its quiet chain carries the search on, eight pages
    down. The opening reads the older pages itself, lands on the reply and reads it; a later read never
    pages again, and the room reopened once read is found as it was left, on its reply."""
    from playwright.sync_api import sync_playwright

    data = direct_server_with_data["data_dir"]
    project_id = f"buried-{children}"
    searched = children > _RECENT_WINDOW_ROWS + _ARRIVAL_SEARCH_ROWS
    chat_id, revision = _buried_room(data, monkeypatch, project_id, children)
    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            room = _Room(browser, url, project_id)
            recent = room.page.request.get(f"{url}/api/chat/history?chat_id={chat_id}").json()
            window = recent.get("window") or {}
            assert REPLY not in [row.get("text") for row in recent.get("messages") or []], "below the recent read"
            assert (window.get("latest_message") is None and isinstance(window.get("latest_before"), int)
                    if searched else window["latest_message"]["history_id"]), ("searched, or named", window)
            started = time.monotonic()
            room.open()
            read = _wait_for(room.page, lambda: room.seen() == [revision], attempts=200)
            seconds = round(time.monotonic() - started, 2)  # opening to acknowledgement, every page included
            room.settled(300)
            landed, pages = room.shown(), len(room.older)
            below = room.messages.evaluate("n => n.scrollHeight - n.scrollTop - n.clientHeight")
            name = f"unread-opening-{engine}-{project_id}"
            evidence = _evidence(data, name, landed=landed, older=room.older, acks=room.acks, window=window,
                                 seconds=seconds)
            room.page.screenshot(path=str(evidence / f"{name}.png"))
            assert read and _on_screen(landed), ("the opening lands on the reply and reads it", landed, room.acks)
            assert pages >= {160: 1, 900: 5, 1310: 8}[children], ("it read the older pages itself", room.older)
            assert below > 1, ("its children's cards, later than the reply, stand below it (#4666)", below)
            _unread(room.row).wait_for(state="detached")

            _emit_ws_frame(room.page, {"type": "projects_changed"})
            room.settled(800)
            assert len(room.older) == pages, "a later read finds no opening owed: it never pages"
            room.page.locator("#project-panel-close").evaluate("el => el.click()")
            room.open()
            room.settled()
            # Reopened in the same page session once read, it is found as it was left (owner 2026-11-03, DESIGN
            # "History edges"; the read-band test's tail room): on the reply where the opening landed, the rows below it
            # (its children's cards, #4666) still below, at the bottom only when nothing follows the reply.
            gap = room.messages.evaluate("n => n.scrollHeight - n.scrollTop - n.clientHeight")
            back = room.shown()
            assert len(room.older) == pages and _on_screen(back) and abs(back["top"] - landed["top"]) <= 2 \
                and abs(gap - below) <= 2, ("a read room reopens as it was left, on its reply", landed, back, below, gap)
        finally:
            browser.close()


_BOX = """messages => {
    const box = document.createElement('div');
    box.style.cssText = 'height: 120px; overflow-y: auto';
    box.innerHTML = '<div style="height: 1200px">A bounded box</div>';
    messages.insertBefore(box, messages.lastElementChild);
    box.scrollIntoView({block: 'center'});
    const r = box.getBoundingClientRect();
    return {x: r.left + r.width / 2, y: r.top + r.height / 2};
}"""


def _wheel(room, box):
    feed = room.messages.bounding_box()
    point = room.messages.evaluate(_BOX) if box else {"x": feed["x"] + feed["width"] / 2, "y": feed["y"] + 80}
    room.page.mouse.move(point["x"], point["y"])
    room.page.mouse.wheel(0, 120 if box else -400)


# Another tab shown: the document reports itself hidden and says so; shown again, the same in reverse.
_WINDOW = """hidden => {
    if (hidden) for (const [key, value] of [['hidden', true], ['visibilityState', 'hidden']]) {
        Object.defineProperty(document, key, {configurable: true, get: () => value});
    } else { delete document.hidden; delete document.visibilityState; }
    document.dispatchEvent(new Event('visibilitychange'));
}"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_place_over_the_room_moves_no_reader_and_earns_no_read(direct_server_with_data, monkeypatch, engine):
    """Settings opened while the second older page is in flight: the Project goes on living under the window and may finish
    its reach, but nothing under it is read. The window closed, the same Project stands there on the reply, and reads it."""
    from playwright.sync_api import sync_playwright

    data = direct_server_with_data["data_dir"]
    _buried_room(data, monkeypatch, "covered-room", 480)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            room = _Room(browser, direct_server_with_data["url"], "covered-room", hold=2)
            room.open()
            assert _wait_for(room.page, lambda: len(room.held) == 1, attempts=200), room.older
            open_nav(room.page, "settings")
            room.release()
            room.settled(1200)
            assert room.seen() == [] and _unread(room.row).count() == 1, ("no credit under the window", room.acks)
            close_place(room.page)
            assert room.page.locator("#project-panel.open").count() == 1
            assert _wait_for(room.page, lambda: _on_screen(room.shown()), attempts=200), room.shown()
            assert _wait_for(room.page, lambda: room.seen() != [], attempts=200), room.acks
        finally:
            browser.close()


@pytest.mark.parametrize("move", ["wheel", "box", "close", "window"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_the_readers_own_move_ends_the_reach(direct_server_with_data, monkeypatch, engine, move):
    """While the second older page is in flight the reader wheels the feed, scrolls a bounded box,
    closes the room or switches to another tab: that page may still be drawn, but
    nothing more is asked or landed, even once the tab is shown again and read, and the dot
    stays until the reply is shown."""
    from playwright.sync_api import sync_playwright

    data = direct_server_with_data["data_dir"]
    _buried_room(data, monkeypatch, "moved-room", 480)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            room = _Room(browser, direct_server_with_data["url"], "moved-room", hold=2)
            room.open()
            assert _wait_for(room.page, lambda: len(room.held) == 1, attempts=200), room.older
            room.settled(200)
            if move == "close":
                room.page.locator("#project-panel-close").evaluate("el => el.click()")
            elif move == "window":
                room.page.evaluate(_WINDOW, True)
            else:
                _wheel(room, move == "box")
                room.page.evaluate(_SETTLE_RESTORE_FRAMES)
            before = None if move == "close" else room.messages.evaluate("n => n.scrollTop")
            room.release()
            room.settled()
            if move == "window":
                room.page.evaluate(_WINDOW, False)
                _emit_ws_frame(room.page, {"type": "projects_changed"})
                room.settled(800)
            landed = None if move == "close" else room.shown()
            name = f"unread-opening-{engine}-moved-{move}"
            evidence = _evidence(data, name, landed=landed, older=room.older, acks=room.acks, before=before)
            room.page.screenshot(path=str(evidence / f"{name}.png"))
            assert len(room.older) == 2, ("nothing more is asked once the reader moved", room.older)
            assert room.seen() == [] and _unread(room.row).count() == 1, room.acks
            assert not _on_screen(landed), ("nothing lands over the reader's move", landed)
        finally:
            browser.close()


_ON_FEED = """n => {
    const r = n.getBoundingClientRect(), feed = n.closest('.chat-messages').getBoundingClientRect();
    return {top: r.top, bottom: r.bottom, feedTop: feed.top, feedBottom: feed.bottom,
            focused: n.contains(document.activeElement)};
}"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_question_opened_from_main_during_the_reach_owns_the_room(direct_server_with_data, monkeypatch, engine):
    """While the second older page is in flight, Main's mirror opens a question of this room: the question
    has priority. That page may still be drawn, but nothing more is asked, the reply is not landed on, and
    showing the question reads nothing newer: the dot stays, and a later read does not resume the reach."""
    from playwright.sync_api import sync_playwright

    from ouroboros.projects_registry import bind_task_to_project, get_project
    from ouroboros.task_results import write_task_result

    data = direct_server_with_data["data_dir"]
    chat_id, _revision = _buried_room(data, monkeypatch, "asked-room", 480)
    project = get_project(data, "asked-room")
    quiz = {"quiz_id": "q-reach", "question": "Merge the deep-room fix now?", "options": ["Yes", "No"],
            "state": "open", "asked_at": "2026-09-28T10:05:00Z"}
    bind_task_to_project(data, "reach-task", project["id"], chat_id, origin={"absent": "system"})
    write_task_result(data, "reach-task", "running", project_id=project["id"], chat_id=chat_id,
                      owner_quiz={"q-reach": quiz})
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            room = _Room(browser, direct_server_with_data["url"], "asked-room", hold=2)
            room.open()
            assert _wait_for(room.page, lambda: len(room.held) == 1, attempts=200), room.older
            room.page.evaluate("""project => window.dispatchEvent(new CustomEvent('ouro:open-project', {
                detail: {project, task_id: 'reach-task', quiz_id: 'q-reach'}}))""", project)
            card = room.messages.locator('.chat-quiz-card[data-quiz-id="q-reach"]')
            card.wait_for(state="visible")
            room.release()
            room.settled()
            _emit_ws_frame(room.page, {"type": "projects_changed"})
            room.settled(800)
            landed, asked = room.shown(), card.evaluate(_ON_FEED)
            name = f"unread-opening-{engine}-question-mid-reach"
            evidence = _evidence(data, name, landed=landed, asked=asked, older=room.older, acks=room.acks)
            room.page.screenshot(path=str(evidence / f"{name}.png"))
            assert len(room.older) == 2, ("nothing more is asked once the question owns the room", room.older)
            assert asked["focused"] and asked["feedTop"] <= asked["top"] < asked["feedBottom"], asked
            assert not _on_screen(landed), ("the reply is not landed on", landed)
            assert room.seen() == [] and _unread(room.row).count() == 1, room.acks
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_room_kept_hidden_during_the_reach_asks_for_nothing_until_it_is_opened_again(
        direct_server_with_data, monkeypatch, engine):
    """A staged file keeps the room when it is closed mid-reach: hidden, not destroyed. The page in flight
    may be drawn, but the hidden room asks for nothing more and lands nowhere; opened again, it reads on
    to the reply, lands there once and reads it."""
    from playwright.sync_api import sync_playwright

    from tests.test_history_bookmark_browser import _stage_file

    data = direct_server_with_data["data_dir"]
    _chat_id, revision = _buried_room(data, monkeypatch, "kept-room", 480)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            room = _Room(browser, direct_server_with_data["url"], "kept-room", hold=2)
            room.open()
            assert _wait_for(room.page, lambda: len(room.held) == 1, attempts=200), room.older
            _stage_file(room.page)
            room.page.locator("#project-panel-close").evaluate("el => el.click()")
            room.page.locator('.chat-instance-panel[data-pending-work="1"]').wait_for(state='attached')
            assert room.page.locator('.chat-instance-panel[data-pending-work="1"]').count() == 1
            room.release()
            room.settled()
            hidden = list(room.older)
            assert len(hidden) == 2 and room.seen() == [], ("a hidden room asks for nothing more", hidden, room.acks)
            assert _unread(room.row).count() == 1
            room.open()
            read = _wait_for(room.page, lambda: room.seen() == [revision], attempts=200)
            room.settled(300)
            landed = room.shown()
            name = f"unread-opening-{engine}-hidden-reopened"
            evidence = _evidence(data, name, landed=landed, older=room.older, hidden=hidden, acks=room.acks)
            room.page.screenshot(path=str(evidence / f"{name}.png"))
            assert read and _on_screen(landed) and len(room.older) > len(hidden), (landed, room.older, room.acks)
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_reopened_room_lands_once_after_its_superseded_reach(direct_server_with_data, monkeypatch, engine):
    """Closed and opened again while its reach awaits a page: the old request spends nothing, and the
    new opening reads on to the reply, lands there once and reads it."""
    from playwright.sync_api import sync_playwright

    data = direct_server_with_data["data_dir"]
    _chat_id, revision = _buried_room(data, monkeypatch, "reopened-room", 480)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            room = _Room(browser, direct_server_with_data["url"], "reopened-room", hold=2)
            room.open()
            assert _wait_for(room.page, lambda: len(room.held) == 1, attempts=200), room.older
            room.page.locator("#project-panel-close").evaluate("el => el.click()")
            # After the exit the room is kept away (room_retire.js), and its return reads independently of the held
            # page its left opening was waiting for.
            room.messages.wait_for(state='hidden')
            room.open()
            read = _wait_for(room.page, lambda: room.seen() == [revision], attempts=200)
            room.release()
            room.settled()
            landed = room.shown()
            name = f"unread-opening-{engine}-reopened"
            evidence = _evidence(data, name, landed=landed, older=room.older, acks=room.acks)
            room.page.screenshot(path=str(evidence / f"{name}.png"))
            assert read and _on_screen(landed) and room.seen() == [revision], (landed, room.acks)
        finally:
            browser.close()


# Each read receipt as it is posted, with the reply's box at that moment.
def _read_receipts(text):
    return f"""() => {{
    const shown = {_SHOWN}, post = window.fetch;
    window.__receipts = [];
    window.fetch = function (url, init) {{
        if (init?.method === 'POST' && String(url).endsWith('/api/ui/preferences')) {{
            const messages = document.querySelector({json.dumps(PANEL)});
            window.__receipts.push({{seen: JSON.parse(init.body).project_seen_revision,
                                     box: messages && shown(messages, {json.dumps(text)})}});
        }}
        return post.apply(this, arguments);
    }};
}}"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_reply_arriving_while_the_opening_proves_a_quiet_start_is_reached_after_its_return(
        direct_server_with_data, monkeypatch, engine):
    """The read-band quiet room past the pages kept: only the owner's own notes, more than the recent
    read's bounded search covers, the start eight older pages down. While its opening walks there, a reply
    arrives and 160 child words bury it below the next recent read. The clean start proven, the opening returns to the newest page once, reads on to the reply that
    fresh read names, lands there and reads it; a state refresh that reads the arrivals first brings the reply
    itself, and the opening lands on it with no return. Its receipt names the revision the client's state then
    holds: the opened one, or the reply's if a state refresh came first; the next refresh reads the reply's
    where the reader already is. Every receipt is posted with the reply shown, and the cursor ends at its revision."""
    from playwright.sync_api import sync_playwright

    from tests._room_browser_shared import _seed_room

    data = direct_server_with_data["data_dir"]
    note = lambda index: {"ts": f"2026-09-28T10:{(10 + index) // 60:02d}:{(10 + index) % 60:02d}Z",  # noqa: E731
                          "direction": "in", "text": f"Owner note {index}: " + "a long thought " * 270}
    early = [{"ts": f"2026-09-28T09:{i // 60:02d}:{i % 60:02d}Z", "direction": "in", "text": f"Early note {i}"}
             for i in range(1000)]
    assert len(early) + 330 > _RECENT_WINDOW_ROWS + _ARRIVAL_SEARCH_ROWS, "the notes outrun the recent read's search"
    chat_id, revision = _seed_room(data, "late-room", "Late room", [note(i) for i in range(170, 330)], archives=[
        ("chat_20260928T095900.jsonl", early), ("chat_20260928T101000.jsonl", [note(i) for i in range(170)])])
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            url = direct_server_with_data["url"]
            room = _Room(browser, url, "late-room", hold=3, init=(_read_receipts(REPLY),))
            # How far the walk had asked when a refresh's read of what arrived brought the reply (#1954).
            opening, brought, returned = [], [], []

            def arrival(response):
                url = urlparse(response.url)
                if url.path != _OLDER:
                    return
                query = parse_qs(url.query)
                if query.get("chat_id") != [str(chat_id)]:
                    return
                token = _cursor(response.url)
                if token is None and not opening and "around" not in query:
                    opening.append(response)  # inspect the browser's own read after releasing the walk
                elif token and token["kind"] == "after" and REPLY in _texts(response):
                    brought.append(len(room.older))
                elif token and token["kind"] == "older" and not token["quiet"] and REPLY in _texts(response):
                    returned.append(response.url)

            room.page.on("response", arrival)
            room.open()
            assert _wait_for(room.page, lambda: len(room.held) == 1, attempts=200), (
                room.older, opening[0].json().get("window") if opening and opening[0].ok else "no successful opening")
            _chat_id, newer = _buried_room(data, monkeypatch, "late-room", 160, chat_id=chat_id)
            room.release()
            read = _wait_for(room.page, lambda: room.seen() and _on_screen(room.shown()), attempts=200)
            room.settled(300)
            landed = room.shown()
            _emit_ws_frame(room.page, {"type": "projects_changed"})
            newest = _wait_for(room.page, lambda: room.seen()[-1:] == [newer], attempts=100)
            receipts = [(posted["seen"]["late-room"], posted["box"]) for posted in
                        room.page.evaluate("() => window.__receipts") if "late-room" in (posted.get("seen") or {})]
            cursor = room.page.request.get(f"{url}/api/ui/preferences").json()["project_seen_revision"]
            name = f"unread-opening-{engine}-reply-after-return"
            assert opening and opening[0].status == 200, "missing initial room history"
            recent = opening[0].json()
            window = recent["window"]
            before = window.get("latest_before")
            assert "latest_message" in window and window["latest_message"] is None, window
            assert type(before) is int and 0 < before < recent["coverage"]["upper"]["chat"], window
            assert recent["has_more"] and _unpack_cursor(recent["next_cursor"])["quiet"]
            evidence = _evidence(data, name, landed=landed, older=room.older, reads=room.reads, acks=room.acks,
                                 receipts=receipts, cursor=cursor, revisions=[revision, newer],
                                 opening=window, brought=brought, returned=returned)
            room.page.screenshot(path=str(evidence / f"{name}.png"))
            assert read and _on_screen(landed), ("the opening reaches the reply the return named", landed, room.acks)
            # A byte cut can split one logical page into several requests. Only the first starts a new batch.
            if returned or not brought:
                walk = [_cursor(url) for url in room.older[:-1]]
                assert sum("pending" not in c for c in walk) == 8, walk
                assert all(c["quiet"] and c["upper"]["chat"] == walk[0]["upper"]["chat"] and
                           ("pending" not in c or "chat" in c["pending"]) for c in walk), walk
                assert all(a["before"]["chat"] > b["before"]["chat"] for a, b in zip(walk, walk[1:])), walk
                tail = _cursor(room.older[-1])
                assert tail["upper"]["chat"] > walk[0]["upper"]["chat"] and not tail["quiet"] and "pending" not in tail
                assert returned == room.older[-1:], ("stop on the page holding the reply", room.older, returned)
            else:
                # A refresh brought the reply first: no return, and no walk beyond the outstanding read.
                assert len(room.older) <= brought[0] + 1, (room.older, brought)
            assert receipts and all(_in_band(box) for _seen, box in receipts), ("read only while shown", receipts)
            assert newest and room.seen() == sorted(room.seen()) and set(room.seen()) <= {revision, newer}, \
                ("the newer revision is read where the reader already is", room.acks)
            assert cursor.get("late-room") == newer, ("the shared cursor covers the reply's revision", cursor)
            _unread(room.row).wait_for(state="detached")
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_failed_page_ends_the_reach_and_its_repair_moves_no_one(direct_server_with_data, monkeypatch, engine):
    """The second older page fails: the opening stays at the bottom with the dot, the Retry control is
    the reader's; the next state refresh reads nothing older and moves no one."""
    from playwright.sync_api import sync_playwright

    data = direct_server_with_data["data_dir"]
    _buried_room(data, monkeypatch, "failed-room", 480)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            room = _Room(browser, direct_server_with_data["url"], "failed-room", fail=2)
            room.open()
            assert _wait_for(room.page, lambda: len(room.older) == 2, attempts=200), room.older
            room.settled()
            top = room.messages.evaluate("n => n.scrollTop")
            _emit_ws_frame(room.page, {"type": "projects_changed"})
            room.settled()
            name = f"unread-opening-{engine}-failed"
            evidence = _evidence(data, name, older=room.older, acks=room.acks, top=top)
            room.page.screenshot(path=str(evidence / f"{name}.png"))
            assert len(room.older) == 2, ("no automatic retry and no later reach", room.older)
            assert room.messages.evaluate("n => n.scrollTop") == top, "the repair moves no one"
            assert room.seen() == [] and _unread(room.row).count() == 1, room.acks
            assert room.page.locator(f"{PANEL} .chat-load-older button").count() == 1, "Retry stays the reader's"
        finally:
            browser.close()


# Main opens the same way (owner 06.11): the server names Main's newest arrival too, so an unread Main lands on a reply
# its later card rows buried, and is read there, however it opens -- the app's start, Main's row pressed from another
# page (a desk's sidebar, a phone's ☰ drawer) or a Project closed over it. Before, it went to its bottom and read the
# reply there unseen. Real server, real producer seam, real history endpoint and read cursor.
MAIN_REPLY = "MAIN REPLY: show this when Main opens"
_MAIN_SHOWN = """(messages, text) => {
    const header = document.querySelector('#page-chat .chat-page-header');
    const composer = document.getElementById('chat-input-area');
    const feed = messages.getBoundingClientRect();
    let top = feed.top, bottom = feed.bottom;
    if (header && header.getClientRects().length) top = Math.max(top, header.getBoundingClientRect().bottom);
    if (composer && composer.getClientRects().length) bottom = Math.min(bottom, composer.getBoundingClientRect().top);
    const gap = Math.round(messages.scrollHeight - messages.scrollTop - messages.clientHeight);
    const node = [...messages.querySelectorAll('[data-history-id]')].find(n => n.textContent.includes(text));
    const r = node?.getBoundingClientRect();
    return {gap, onScreen: Boolean(r) && r.top >= top - 1 && r.top < bottom};
}"""


def _main_bus(data, monkeypatch):
    from supervisor import message_bus

    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = lambda _frame: None
    monkeypatch.setattr(message_bus, "DATA_DIR", data)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7, "session_id": "main-opening"})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    return message_bus


def _bury_main(bus, children=160, cards=40):
    bus.send_with_budget(1, MAIN_REPLY)
    for index in range(children):
        child = f"child-{index % cards}"
        bus.send_with_budget(1, f"Child word {index}", task_id=child, progress_meta={
            "delegation_role": "subagent", "subagent_task_id": child, "parent_task_id": "root-1", "root_task_id": "root-1"})


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_docked_project_credits_a_shared_notice_only_after_arrival(direct_server_with_data, monkeypatch, engine):
    """The newest message is on a laid-out feed, but off the right edge until the docked touch panel arrives.

    Keep the real CSS transition at its first frame so the browser cannot accidentally make the assertion after
    the transition. Neither the Project cursor nor the shared row (which clears Main) may be posted then.
    """
    from playwright.sync_api import sync_playwright

    from ouroboros.projects_registry import bind_task_to_project, create_project, get_project
    from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET

    data, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    pid, notice = "joining-room", "One notice shared by Main and the joining Project."
    chat_id = create_project(data, pid, name="Joining room")["chat_id"]
    # A Main notice shows in the Project of the work that sent it (room_membership): its lineage, not a forced key.
    bind_task_to_project(data, "joining-root", pid, chat_id, origin={"absent": "system"})
    bus = _main_bus(data, monkeypatch)
    bus.send_with_budget(1, "Initial message in Main")
    writes, reads = [], []
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            page = browser.new_page(viewport={"width": 1187, "height": 734}, has_touch=True)
            page.emulate_media(reduced_motion="no-preference")
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
            page.on("request", lambda r: writes.append(r.post_data_json)
                    if r.method == "POST" and r.url.endswith("/api/ui/preferences") else None)
            page.on("request", lambda r: reads.append(r.url) if _OLDER in r.url
                    and parse_qs(urlparse(r.url).query).get("chat_id") == [str(chat_id)] else None)
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
            assert _wait_for(page, lambda: any("main_seen_revision" in r for r in writes))
            page.locator('#primary-sidebar [data-nav-page="files"]').evaluate("el => el.click()")
            page.locator("#page-files.active").wait_for(state="attached")
            page.add_style_tag(content='html[data-layout="docked"] .project-panel.open { transition-duration: 30s; }')
            bus.send_with_budget(1, notice, task_id="joining-root", system_type="main_notice")
            revision = get_project(data, pid)["visible_revision"]
            _emit_ws_frame(page, {"type": "projects_changed"})
            row = page.locator(f'.nav-project-row[data-project-id="{pid}"]')
            _unread(row).wait_for(state="attached")
            assert page.evaluate("() => document.documentElement.dataset.layout === 'docked' && matchMedia('(pointer: coarse)').matches")
            row.evaluate("el => el.click()")
            message = page.locator(f"{PANEL} [data-room-revisions][data-row-address]", has_text=notice)
            message.wait_for(state="attached")
            address = message.get_attribute("data-row-address")
            revisions = json.loads(message.get_attribute("data-room-revisions"))
            assert address and revisions[str(chat_id)] == revision and revisions["1"] > 0
            page.wait_for_function("""() => {
                const panel = document.getElementById('project-panel');
                const slide = panel.getAnimations().find(a => a.transitionProperty === 'transform');
                if (!panel.classList.contains('open') || !slide) return false;
                slide.pause(); slide.currentTime = 0; window.__heldProjectSlide = slide;
                return true;
            }""")
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            box = page.locator(PANEL).evaluate(_SHOWN, notice)
            assert _on_screen(box), ("the vertical reading band has the message", box)
            assert page.locator("#project-panel").evaluate("el => el.getBoundingClientRect().left >= innerWidth - 1")

            def credits():
                return (any(pid in (r.get("project_seen_revision") or {}) for r in writes),
                        any(address in r.get("shared_read", []) for r in writes))

            assert credits() == (False, False), ("still out of view", writes)
            before = list(reads)
            assert before, "the Project has its covering history read"
            page.evaluate("() => window.__heldProjectSlide.finish()")
            assert _wait_for(page, lambda: credits() == (True, True)), ("arrival reoffers both credits", writes)

            def saved():
                prefs = page.request.get(f"{url}/api/ui/preferences").json()
                return (prefs["project_seen_revision"].get(pid) == revision and prefs["main_seen_revision"] < revisions["1"]
                        and prefs["read_ahead_revisions"].get("1") == [[revisions["1"], revisions["1"]]])

            assert _wait_for(page, saved), "the shared credit is durable without advancing Main's cursor"
            assert reads == before, ("neither credit repeats the already-covered history read", reads)
        finally:
            browser.close()


@pytest.mark.parametrize("opening, engine", [("start", "chromium"), ("files", "chromium"), ("files-phone", "webkit"),
                                             ("late-cursor", "chromium"), ("cursor-under-files", "chromium"),
                                             ("project-closed", "webkit"), ("pressed-again", "chromium")])
def test_an_unread_main_opens_on_the_reply_its_cards_buried(direct_server_with_data, monkeypatch, opening, engine):
    from ouroboros.projects_registry import create_project
    from playwright.sync_api import sync_playwright

    from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET

    data, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    bus = _main_bus(data, monkeypatch)
    bus.send_with_budget(1, "An earlier reply, read when Main opened")
    if opening == "project-closed":
        create_project(data, "side-room", name="Side Room")
    phone = opening == "files-phone"
    writes, facts = [], {}
    badge = '[data-nav-page="chat"] .unread-badge'

    def go(name):
        if phone:
            page.locator("[data-mobile-nav-toggle]:visible").first.click()
            page.wait_for_function("() => document.body.classList.contains('nav-drawer-open')")
            page.evaluate(_SETTLE_RESTORE_FRAMES)
        page.locator(f'#primary-sidebar [data-nav-page="{name}"]').click()
        page.locator(f"#page-{name}.active").wait_for(state="attached")
        page.evaluate(_SETTLE_RESTORE_FRAMES)

    def revision():
        return page.request.get(f"{url}/api/state").json().get("main_visible_revision")

    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844} if phone else {"width": 1187, "height": 734})
            page.on("request", lambda r: writes.append(json.loads(r.post_data or "{}").get("main_seen_revision"))
                    if r.method == "POST" and r.url.endswith("/api/ui/preferences") else None)
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")

            def load(navigate, drawn="#chat-messages [data-history-id]"):
                navigate()
                page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
                page.locator(drawn).first.wait_for(state="attached", timeout=30_000)

            load(lambda: page.goto(url, wait_until="domcontentloaded"))
            news = revision()
            assert _wait_for(page, lambda: news in writes, attempts=200), "Main opened read"
            if opening in ("late-cursor", "cursor-under-files"):
                # The first preferences read outlasts a round-trip through Files, or comes while Files still lies over
                # Main: the start's own landing waits until Main can be seen.
                _bury_main(bus, cards=160)
                news = revision()
                held = []
                holding = True

                def hold_cursor(route):
                    if holding and route.request.method == "GET":
                        held.append(route)
                    else:
                        route.continue_()

                page.route("**/api/ui/preferences", hold_cursor)
                load(lambda: page.reload(wait_until="domcontentloaded"), '#chat-messages[data-history-hydrated="true"]')
                go("files")
                if opening == "late-cursor":
                    close_place(page)
                assert held and news not in writes
                holding = False
                for route in held:
                    route.continue_()
                page.unroute("**/api/ui/preferences", hold_cursor)
                if opening == "cursor-under-files":
                    page.wait_for_timeout(1500)
                    assert news not in writes, ("nothing is read under the window", writes)
                    close_place(page)
            elif opening == "start":
                _bury_main(bus, cards=160)  # came while the app was closed: drawn folded, so a card per word
                news = revision()
                load(lambda: page.reload(wait_until="domcontentloaded"), "#chat-messages > *")  # its cards, at least
            else:
                if opening == "project-closed":
                    page.locator('.nav-project-row[data-project-id="side-room"]').evaluate("el => el.click()")
                    page.wait_for_function("() => document.getElementById('project-panel')?.classList.contains('open')")
                elif opening == "files" or phone:
                    go("files")
                # Main under a phone's sheet is away (room_retire.js) and draws what came from saved history on its
                # return, folded as at the start, so a card per word; under a window, beside a Project or shown, it hears it live.
                _bury_main(bus, cards=160 if opening == "files" or phone else 40)
                news = revision()
                _emit_ws_frame(page, {"type": "projects_changed"})
                if opening == "pressed-again":  # news while the owner is on Main: drawn, no count, nothing moves
                    page.locator("#chat-messages [data-history-id]", has_text=MAIN_REPLY).wait_for(
                        state="attached", timeout=15_000)
                elif opening == "project-closed":
                    page.locator(badge).wait_for(state="attached", timeout=15_000)
                page.wait_for_timeout(1500)
                facts["read_while_away"] = news in writes
                if opening == "project-closed":
                    page.locator("#project-panel-close").evaluate("el => el.click()")
                elif opening == "pressed-again":
                    go("chat")
                else:  # its × alone; while the window is on its way out Main is still behind it
                    assert page.locator(badge).count() == 0, "a place over Main counts nothing on its row"
                    assert page.evaluate(HOLD_CLOSING)
                    page.wait_for_timeout(500)
                    assert news not in writes, ("the feed is still behind the window", writes)
                    page.evaluate(LET_CLOSE)
                    rest(page)
            facts["read"] = _wait_for(page, lambda: news in writes, attempts=200)
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            facts["shown"] = page.locator("#chat-messages").evaluate(_MAIN_SHOWN, MAIN_REPLY)
            go("files")
            page.wait_for_timeout(800)
            facts["badge_after_leaving"] = page.locator(badge).count()
        finally:
            browser.close()
    assert not facts.get("read_while_away"), facts
    assert facts["read"] and facts["shown"]["onScreen"] and facts["shown"]["gap"] > 1, facts
    assert facts["badge_after_leaving"] == 0, facts


# The composition of the opening above with the return rule (owner 2026-11-03): a return to Main left reading older
# history keeps that passage, ↓ marked, and Main stays unread until the reply is shown; ↓ then shows it (here the
# newest row, nothing buried under it) and reads it. A return to Main left following its end is the opening case above
# ("files", "project-closed"). Real server as above.
_MAIN_TOP_ROW = """() => {
    const feed = document.getElementById('chat-messages');
    const top = feed.getBoundingClientRect().top;
    const node = [...feed.querySelectorAll('[data-history-id]')].find(n => n.getBoundingClientRect().bottom > top + 1);
    return node && {id: node.dataset.historyId, offset: Math.round(node.getBoundingClientRect().top - top)};
}"""


@pytest.mark.parametrize("left, engine", [("files", "chromium"), ("files", "webkit"), ("project-closed", "chromium")])
def test_a_main_left_reading_older_history_returns_there_unread_until_its_reply_is_shown(
        direct_server_with_data, monkeypatch, left, engine):
    from ouroboros.projects_registry import create_project
    from playwright.sync_api import sync_playwright

    from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET

    data, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    bus = _main_bus(data, monkeypatch)
    for index in range(40):
        bus.send_with_budget(1, f"Earlier Main reply {index:02d} " + "words " * 30)
    if left == "project-closed":
        create_project(data, "side-room", name="Side Room")
    writes, facts = [], {}
    badge = '[data-nav-page="chat"] .unread-badge'

    def revision():
        return page.request.get(f"{url}/api/state").json().get("main_visible_revision")

    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            page = browser.new_page(viewport={"width": 1187, "height": 734})
            page.on("request", lambda r: writes.append(json.loads(r.post_data or "{}").get("main_seen_revision"))
                    if r.method == "POST" and r.url.endswith("/api/ui/preferences") else None)
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
            page.locator("#chat-messages [data-history-id]").first.wait_for(state="attached", timeout=30_000)
            first = revision()
            assert _wait_for(page, lambda: first in writes, attempts=200), "Main opened read"
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            box = page.locator("#chat-messages").bounding_box()
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            for _ in range(4):  # the owner's own wheel turns Main back into older history
                page.mouse.wheel(0, -500)
                page.wait_for_timeout(120)
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            page.wait_for_timeout(300)
            place = page.evaluate(_MAIN_TOP_ROW)
            if left == "project-closed":
                page.locator('.nav-project-row[data-project-id="side-room"]').evaluate("el => el.click()")
                page.wait_for_function("() => document.getElementById('project-panel')?.classList.contains('open')")
            else:
                open_nav(page, "files")
            bus.send_with_budget(1, MAIN_REPLY)
            news = revision()
            _emit_ws_frame(page, {"type": "projects_changed"})
            if left == "project-closed":
                page.locator(badge).wait_for(state="attached", timeout=15_000)
            else:
                page.wait_for_timeout(1500)
            if left == "project-closed":
                page.locator("#project-panel-close").evaluate("el => el.click()")
            else:
                close_place(page)
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            page.wait_for_timeout(1200)
            facts["back"] = page.evaluate(_MAIN_TOP_ROW)
            facts["shown"] = page.locator("#chat-messages").evaluate(_MAIN_SHOWN, MAIN_REPLY)
            arrow = page.locator("#chat-scroll-bottom")
            facts["arrow"] = "visible" in (arrow.get_attribute("class") or "")
            facts["dot"] = page.locator("#chat-scroll-bottom .chat-scroll-activity-dot").is_hidden() is False
            facts["read_on_return"] = news in writes
            name = f"main-left-older-{left}-{engine}"
            evidence = _evidence(data, name, place=place, facts=facts, writes=writes)
            page.screenshot(path=str(evidence / f"{name}.png"))
            arrow.click()
            facts["read_after_arrow"] = _wait_for(page, lambda: news in writes, attempts=200)
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            facts["shown_after_arrow"] = page.locator("#chat-messages").evaluate(_MAIN_SHOWN, MAIN_REPLY)
        finally:
            browser.close()
    back = facts["back"]
    assert back["id"] == place["id"] and abs(back["offset"] - place["offset"]) <= 2, (place, facts)
    assert not facts["shown"]["onScreen"] and facts["arrow"] and facts["dot"], facts
    assert not facts["read_on_return"], ("the reply was not shown: Main stays unread", facts)
    assert facts["read_after_arrow"] and facts["shown_after_arrow"]["onScreen"], facts


# What covers a room withholds its read until it has gone, then the room reads once, from the history read made under it
# (DESIGN "Unread"; ARCH 03: read credit requires focused paint clear of the shell cover). Real server, producer seam,
# history endpoint and read cursor, as above.
PROJECT_REPLY = "PROJECT REPLY: read once the cover has gone"
_COVER = """() => {
    const panel = document.getElementById('project-panel');
    return {dragging: document.getElementById('primary-sidebar').classList.contains('dragging'),
            drawer: document.body.classList.contains('nav-drawer-open'),
            modal: Boolean(document.querySelector('dialog.test-modal')?.matches(':modal')),
            leaving: !panel.hidden && !panel.classList.contains('open')
                && panel.getBoundingClientRect().left < innerWidth - 1};
}"""
# A modal dialog that does not call itself aria-modal, as the chat's file dialog (chat_media.js); it closes in place.
_OPEN_MODAL = """() => {
    const dialog = Object.assign(document.createElement('dialog'), {className: 'test-modal', textContent: 'Over Main'});
    document.body.append(dialog);
    dialog.showModal();
    return dialog.matches(':modal') && !dialog.hasAttribute('aria-modal');
}"""
# A desk Project's exit held at its first frame: the panel still lies where it stood, over Main.
_HOLD_EXIT = """() => {
    const panel = document.getElementById('project-panel');
    const slide = panel.getAnimations().find(a => a.transitionProperty === 'transform');
    if (panel.classList.contains('open') || panel.hidden || !slide) return false;
    slide.pause(); slide.currentTime = 0; window.__heldProjectExit = slide;
    return true;
}"""


def _receipts(acks, room, revision):
    """How many read receipts named ``revision`` for ``room``: "main", or a Project's id."""
    return sum(1 for ack in acks if (ack.get("main_seen_revision") if room == "main"
                                     else (ack.get("project_seen_revision") or {}).get(room)) == revision)


def _covered_room_page(browser, viewport, acks, chat_id, **options):
    """A client whose read receipts go to ``acks``; returns it and room ``chat_id``'s history requests as they go."""
    from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET

    page = browser.new_page(viewport=viewport, **options)
    page.emulate_media(reduced_motion="no-preference")
    page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
    page.on("request", lambda r: acks.append(json.loads(r.post_data or "{}"))
            if r.method == "POST" and r.url.endswith("/api/ui/preferences") else None)
    reads = []
    page.on("request", lambda r: reads.append(r.url) if _OLDER in r.url
            and parse_qs(urlparse(r.url).query).get("chat_id", ["1"]) == [str(chat_id)] else None)
    return page, reads


def _open_main(page, url, acks):
    """The app opened on Main, read; returns Main's revision reader."""
    revision = lambda: page.request.get(f"{url}/api/state").json().get("main_visible_revision")  # noqa: E731
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
    page.locator("#chat-messages [data-history-id]").first.wait_for(state="attached", timeout=30_000)
    opened = revision()
    assert _wait_for(page, lambda: _receipts(acks, "main", opened) > 0, attempts=200), ("Main opened read", acks)
    return revision


@pytest.mark.parametrize("cover, room, engine, ending", [
    ("finger", "main", "chromium", "touchEnd"), ("finger", "main", "chromium", "touchCancel"),
    ("finger", "project", "chromium", "touchEnd"), ("dialog", "main", "chromium", None),
    ("dialog", "main", "webkit", None), ("exit", "main", "chromium", None), ("exit", "main", "webkit", None)])
def test_a_reply_under_a_cover_is_read_once_the_cover_has_gone(
        direct_server_with_data, monkeypatch, cover, room, engine, ending):
    """A reply that comes while something lies over the room is drawn there by a history read, not read; once the cover
    has gone the room reads it once, from that read. Before, each cover left the room counted as on screen: a sideways
    finger pushing the phone's room aside as a card before the drawer commits (drawer_drag.js; Chromium's CDP touch
    input, a real finger through the page's touch events), let go where it started or taken by the system; a modal
    dialog, inert without an `inert` attribute (ui_helpers `modalSurfaces`); a desk Project sliding out over Main."""
    from playwright.sync_api import sync_playwright

    from ouroboros.projects_registry import create_project, get_project

    data, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    bus = _main_bus(data, monkeypatch)
    bus.send_with_budget(1, "An earlier reply, read when Main opened")
    phone, pid = cover == "finger", "other-room"
    key, chat_id, feed, reply = "main", 1, "#chat-messages", MAIN_REPLY
    if room == "project" or cover == "exit":
        project_chat = create_project(data, pid, name="Other Room")["chat_id"]
    if room == "project":
        key, chat_id, feed, reply = pid, project_chat, PANEL, PROJECT_REPLY
        bus.send_with_budget(chat_id, "An earlier Project reply, read when it opened")
    acks, facts, cdp = [], {}, None
    name = f"covered-{cover}-{room}-{ending or engine}"
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            viewport = {"width": 390, "height": 844} if phone else {"width": 1187, "height": 734}
            page, reads = _covered_room_page(browser, viewport, acks, chat_id, has_touch=phone)
            revision = _open_main(page, url, acks)
            layout = page.evaluate("() => [document.documentElement.dataset.layout,"
                                   " matchMedia('(pointer: coarse)').matches]")
            assert layout == (["stack", True] if phone else ["docked", False]), layout
            if room == "project" or cover == "exit":  # a phone opens it from its drawer
                if phone:
                    page.locator("[data-mobile-nav-toggle]:visible").first.click()
                    page.wait_for_function("() => document.body.classList.contains('nav-drawer-open')")
                    page.evaluate(_SETTLE_RESTORE_FRAMES)
                row = page.locator(f'.nav-project-row[data-project-id="{pid}"]')
                row.click() if phone else row.evaluate("el => el.click()")
                page.wait_for_function("() => document.getElementById('project-panel')?.classList.contains('open')")
            if room == "project":
                revision = lambda: get_project(data, pid)["visible_revision"]  # noqa: E731
                opened = revision()
                assert _wait_for(page, lambda: _receipts(acks, pid, opened) > 0, attempts=200), ("opened read", acks)
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            page.wait_for_timeout(500)

            def send():
                bus.send_with_budget(chat_id, reply)
                _emit_ws_frame(page, {"type": "projects_changed"})

            if cover == "finger":
                box = page.locator(feed).bounding_box()
                x, y = 3, box["y"] + box["height"] / 2
                cdp = page.context.new_cdp_session(page)
                cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y, "id": 1}]})
                for step in range(1, 6):  # a third of the drawer's width, every move past the slop; then it rests
                    cdp.send("Input.dispatchTouchEvent", {"type": "touchMove",
                                                          "touchPoints": [{"x": x + 24 * step, "y": y, "id": 1}]})
                    page.wait_for_timeout(16)
            elif cover == "dialog":
                assert page.evaluate(_OPEN_MODAL), "a native modal dialog, without aria-modal"
            else:
                send()
                page.locator('[data-nav-page="chat"] .unread-badge').wait_for(state="attached", timeout=15_000)
                # Long enough to hold; short enough that motion.js's own fallback would still end the exit in the wait.
                page.add_style_tag(content='html[data-layout="docked"] .project-panel:not(.open) '
                                           '{ transition-duration: 12s; }')
            asked = len(reads)
            if cover == "exit":
                page.locator("#project-panel-close").evaluate("el => el.click()")
                page.wait_for_function(_HOLD_EXIT)
            else:
                send()
            news = revision()
            page.locator(f"{feed} [data-history-id]", has_text=reply).wait_for(state="attached", timeout=15_000)
            page.wait_for_timeout(1000)
            facts.update(read_under_cover=_receipts(acks, key, news), covered=page.evaluate(_COVER),
                         covering_reads=reads[asked:])
            page.screenshot(path=str(_evidence(data, name, **facts) / f"{name}.png"))
            before = len(reads)
            if cdp:
                cdp.send("Input.dispatchTouchEvent", {"type": ending, "touchPoints": []})
                cdp.detach()
            else:  # the dialog closes in place; the held exit runs to its end
                page.evaluate("dialog => dialog ? document.querySelector('dialog.test-modal').close()"
                              " : window.__heldProjectExit.finish()", cover == "dialog")
            facts["read"] = _wait_for(page, lambda: _receipts(acks, key, news) > 0, attempts=200)
            page.wait_for_timeout(800)  # room for a second receipt or another read
            facts.update(receipts=_receipts(acks, key, news), reads_after=reads[before:], after=page.evaluate(_COVER))
            _evidence(data, name, **facts)
        finally:
            browser.close()
    held = {"dragging": phone, "drawer": False, "modal": cover == "dialog", "leaving": cover == "exit"}
    assert facts["covered"] == held, ("the cover lay over the room, the drawer uncommitted", facts)
    assert facts["covering_reads"], ("the reply came by a history read under the cover", facts)
    assert facts["read_under_cover"] == 0, ("a room under a cover is not on screen", facts)
    assert facts["read"] and facts["receipts"] == 1, ("once it has gone, the room reads the reply once", facts)
    assert facts["reads_after"] == [], ("from the read made under the cover", facts)
    assert facts["after"] == dict.fromkeys(held, False), ("the cover has gone; the drawer sprang back", facts)
