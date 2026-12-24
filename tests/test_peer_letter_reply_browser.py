"""A reply in the sender's Project quotes one letter part and stays in this chat.

The production SPA runs over the shared loopback browser fixture with a synthetic socket and history. A letter's rows
are the host's: the work's System progress line carrying `peer_letter_card`, replayed with its history identity; an
accepted Reply names that row by its address and full digest.
"""
from __future__ import annotations

import json
import re
from hashlib import sha256
from itertools import count

import pytest

from ouroboros.chat_references import _snippet
from ouroboros.peer_letter_reply import preview as letter_preview
from tests._phone_touch import touch
from tests._room_work_browser import Transport, open_app, open_project, settle_frames
from tests._subscription_browser_shared import capture
from tests._subscription_browser_shared import subscription_ui as subscription_ui

pytestmark = pytest.mark.ui_browser
MENU = 'body > .chat-row-menu[role="menu"]:not([data-leaving])'
REPLY = f'{MENU} [data-row-action="reply"]'


@pytest.fixture(params=["chromium", "webkit"])
def shell_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return {**request.getfixturevalue("subscription_ui"), "engine": request.param}


PROJECT = {"id": "optics-notes", "chat_id": 42, "name": "Optics notes", "lifecycle": "active", "visible_revision": 0}
PANEL = "#panel-pchat-optics-notes"
TASK = "optics-letter-work"
PEER, HERE = "Velm", "Ouroboros"
LETTER, HELD = "optics-letter", "held-letter"
QUESTION, HELD_QUESTION = "optics-question", "held-question"
SAME = "Which prism belongs on the shelf?"
RELEASED = "Is the copper prism the one on the left?"
ANSWERED = "The copper prism."
LONG = ("The long inspection report follows.\n" + "Found a clean spectrum in the optics cabinet.\n" * 220
        + "End of report.")
DRAFT = "Please add that to our local notes."


def _sha(row):
    """A row's content digest: its address keeps 12 hex of it, an accepted Reply's reference all 64."""
    return sha256(f"{row['history_id']}\n{row['text']}".encode()).hexdigest()


def _row(n, words, stream="chat", **fields):
    """One saved row of this Project, as its history replays it."""
    ts = f"2024-04-02T12:00:{n:02d}Z"
    row = {"chat_id": PROJECT["chat_id"], "project_thread": True, "role": "assistant", "text": words, "ts": ts,
           "history_id": f"{stream}:{n}", **fields}
    return {**row, "row_address": f"row:42@{ts}#{_sha(row)[:12]}"}


def _letter(n, letter_id, *, state="needs_input", **fact):
    """The work's progress line with one card fact (ouroboros/place_projection.publish_letter_card)."""
    words = {"needs_input": "asked about it", "done": "finished"}[state]
    return _row(n, f"💬 Letter to {PEER}: {words}", stream="progress", role="system", system_type="host_progress",
                is_progress=True, markdown=True, task_id=TASK, reply_author_label="System", reply_author_default=True,
                peer_letter_card={"letter_id": letter_id, "place_id": "velm-place", "to": PEER, "to_seed": "install-b",
                                  "text": SAME, "title": "Shelf check", "ceiling_usd": 2.0, "spent_usd": None,
                                  "spent_final": False, "state": state, **fact})


def _live(row, pending=""):
    """The socket frame of a row: saved, it names its identity; while its write waits, only its pending key."""
    dropped = {"text", "history_id", "row_address"}
    if pending:  # an unwritten row has no projected author yet
        dropped |= {"reply_author_label", "reply_author_default"}
    identity = {"pending_row": pending} if pending else {"row_address": row["row_address"],
                                                        "stored_history_id": row["history_id"]}
    return {**{key: value for key, value in row.items() if key not in dropped},
            "type": "chat", "content": row["text"], **identity}


class _Wire(Transport):
    """The shared transport, keeping every frame the page sends, also on the socket a reload opens."""

    def __init__(self, page, **fields):
        self.frames = []
        super().__init__(page, **fields)

    def _connect(self, ws):
        super()._connect(ws)
        ws.on_message(lambda raw: self.frames.append(json.loads(raw)))

    def chats(self):
        return [frame for frame in self.frames if frame.get("type") == "chat"]


def _press(page, note, phone):
    """The row menu's gesture on a note's address line: a long press on touch, the right button elsewhere."""
    head = note.locator(".chat-relay-card-head")
    head.evaluate("el => el.scrollIntoView({block: 'center'})")
    settle_frames(page)
    if phone:
        box = head.bounding_box()
        assert box is not None
        touch(page, box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, 500)
    else:
        head.click(button="right")
    settle_frames(page)


def _open_menu(page, note, phone):
    _press(page, note, phone)
    page.locator(MENU).wait_for()


def _close_menu(page):
    from playwright.sync_api import expect

    if page.locator(MENU).count():  # with no menu open, Escape belongs to the room
        page.keyboard.press("Escape")
    expect(page.locator(MENU)).to_have_count(0)


def test_each_open_letter_part_can_be_quoted_in_its_project(shell_ui):
    from playwright.sync_api import expect

    engine = shell_ui["engine"]
    phone = engine == "chromium"  # CDP touch; WebKit takes the desktop row-menu path.
    width = 390 if phone else 1440
    page = shell_ui["new_page"](viewport={"width": width, "height": 844}, has_touch=phone,
                                color_scheme="dark" if phone else "light")
    clock = count(1)  # rows in the order they are written
    held = _letter(next(clock), HELD, question={"question_id": HELD_QUESTION, "text": None, "held": "peer_silent"})
    rows = [held]
    transport = _Wire(page, projects=[PROJECT], history={42: rows})
    artifact = f"/api/tasks/{TASK}/artifacts/{LETTER}.answer.txt"
    page.route(f"**{artifact}?*", lambda route: route.fulfill(
        status=200, content_type="text/plain; charset=utf-8", body=LONG))
    open_app({**shell_ui, "page": page}, transport, theme="dark" if phone else "light")
    open_project(page, PROJECT)
    panel = page.locator(PANEL)
    field, strip = page.locator("#pchat-optics-notes-input"), panel.locator(".chat-quote--composer")
    reply = page.locator(REPLY)
    evidence = f"peer-letter-reply-{engine}-{width}"
    sent = []  # (draft, quoted note, author, first words) of every Reply sent

    def part(letter_id, name):
        return panel.locator(f'.peer-letter-card[data-letter-id="{letter_id}"][data-letter-part="{name}"]')

    def tap(control):
        (control.tap if phone else control.click)()

    def jump(draft, target):
        button = panel.locator(".chat-bubble.user", has_text=draft).locator(".chat-quote-main")
        writer = target.locator(".chat-relay-from").text_content()
        expect(button).to_have_accessible_name(re.compile(r"^Open quote from " + re.escape(writer) + r"[:,]"))
        button.click()
        expect(target).to_have_class(re.compile(r"\bis-quote-target\b"))
        expect(panel.locator(".is-quote-target")).to_have_count(1)

    def send(letter_id, name, source, author, words, *, question_id=None, cancel_first=False):
        """Reply to one part from its row menu and Send: the frame quotes `source`, the row holding those words."""
        target = part(letter_id, f"{name}:{question_id}" if question_id else name)
        first = words.splitlines()[0][:24]
        draft = f"{DRAFT} [{len(sent) + 1}]"
        before = len(transport.chats())
        if not page.locator(MENU).count():
            _open_menu(page, target, phone)
        expect(reply).to_be_enabled()
        expect(reply).to_have_count(1)
        expect(page.locator(f'{MENU} [data-row-action="copy"]')).to_have_count(1)
        expect(page.locator(MENU)).not_to_contain_text(PEER)  # one addressee: the menu offers no second one
        tap(reply)
        expect(page.locator(MENU)).to_have_count(0)
        expect(strip).to_contain_text("Reply here · Quoting")
        expect(strip.locator(".chat-quote-author")).to_have_text(author)
        assert strip.locator(".chat-quote-author").evaluate("el => el.clientWidth >= el.scrollWidth")
        expect(strip.locator(".chat-quote-text")).to_contain_text(first)
        field.fill(draft)
        if cancel_first:
            field.press("Escape")
            expect(strip).to_have_count(0)
            expect(field).to_have_value(draft)
            _open_menu(page, target, phone)
            tap(reply)
            expect(strip.locator(".chat-quote-author")).to_have_text(author)
            expect(field).to_have_value(draft)
        settle_frames(page)
        assert len(transport.chats()) == before, transport.frames  # choosing Reply sends nothing
        capture(page, f"{evidence}-{len(sent) + 1}-{name}-composer")
        tap(panel.locator(".chat-send-inline"))
        expect(strip).to_have_count(0)
        echo = panel.locator(".chat-bubble.user", has_text=draft)
        expect(echo).to_have_count(1)
        settle_frames(page)
        frames = transport.chats()[before:]
        assert [frame["content"] for frame in frames] == [draft], transport.frames
        frame = frames[0]
        assert (frame["chat_id"], frame["project_id"]) == (42, PROJECT["id"]), frame
        assert frame["reply_to"] == {"row_address": source["row_address"], "letter_part": name}, frame
        assert "reply_excerpt" not in frame, frame
        # The host's accepted reference: the same row by its full digest, and the part that was quoted.
        digest = _sha(source)
        preview = letter_preview(words, _snippet)  # the host's own rule shapes the saved quote
        reference = {"address": f"letter:{name}:{source['row_address'].split('#')[0]}#{digest}", "row_sha256": digest,
                     "row_address": source["row_address"], "chat_id": 42, "role": "assistant", "kind": "peer_letter",
                     "letter_id": letter_id, "letter_part": name, "author_label": author, **preview,
                     "task_id": TASK, "ts": source["ts"], "target_home": "work", "work_task_id": TASK,
                     **({"question_id": question_id} if question_id else {})}
        saved = _row(next(clock), draft, role="user", source="web", client_message_id=frame["client_message_id"],
                     sender_session_id=frame.get("sender_session_id", ""), reply_to=reference)
        rows.append(saved)
        transport.send({**_live(saved), "ingress_accepted": True})
        expect(echo).to_have_attribute("data-row-address", saved["row_address"])
        quote = echo.locator(".chat-quote")
        expect(quote.locator(".chat-quote-author")).to_have_text(author)
        expect(quote.locator(".chat-quote-text")).to_contain_text(first)
        # The quote's name carries the saved preview whole, while its drawn line may be cut to fit: nothing follows it.
        expect(quote.locator(".chat-quote-main")).to_have_accessible_name(
            re.compile(re.escape(f": {preview['snippet']}") + "$"))
        sent.append((draft, target, author, first))
        jump(draft, target)

    # A held question has no words to quote; the words of the letter itself do.
    held_question = part(HELD, f"question:{HELD_QUESTION}")
    expect(held_question).to_contain_text("has not released these words")
    _open_menu(page, part(HELD, "letter"), phone)
    capture(page, f"{evidence}-letter-menu")
    expect(reply).to_be_enabled()
    _close_menu(page)
    _press(page, held_question, phone)
    expect(reply).to_have_count(0)
    _close_menu(page)

    # One row mounts the letter and its question with the same words, shown before its write.
    source = _letter(next(clock), LETTER, question={"question_id": QUESTION, "text": SAME})
    pending = f"pending:progress:42@{source['ts']}#{sha256(source['history_id'].encode()).hexdigest()}"
    transport.send(_live(source, pending))
    question = part(LETTER, f"question:{QUESTION}")
    for note, author in ((part(LETTER, "letter"), HERE), (question, PEER)):
        expect(note.locator(".peer-letter-text")).to_have_text(SAME)
        expect(note.locator(".chat-relay-from")).to_have_text(author)
    # A row between a note and its reply keeps the sent quote visible.
    separator = _row(next(clock), "The local inventory is in the project.")
    transport.send(_live(separator))
    expect(panel.get_by_text(separator["text"], exact=True)).to_be_visible()
    _open_menu(page, question, phone)
    expect(reply).to_be_disabled()
    original = question.element_handle()
    capture(page, f"{evidence}-pending")
    rows.extend((source, separator))
    transport.send({"type": "chat_row_saved", "pending_row": pending, "chat_id": 42, "project_thread": True,
                    "ts": source["ts"], "task_id": TASK, "row_address": source["row_address"],
                    "stored_history_id": source["history_id"], "reply_author_label": "System",
                    "reply_author_default": True})
    expect(reply).to_be_enabled()  # the receipt enables the open menu in place
    assert question.evaluate("(node, old) => node === old", original)
    expect(question).to_have_count(1)
    send(LETTER, "question", source, PEER, SAME, question_id=QUESTION, cancel_first=True)
    send(LETTER, "letter", source, HERE, SAME)

    # The receiver releases the held words later: the note keeps its node and Reply names the row that carries them.
    released = _letter(next(clock), HELD, question={"question_id": HELD_QUESTION, "text": RELEASED})
    original = held_question.element_handle()
    rows.append(released)
    transport.send(_live(released))
    expect(held_question.locator(".peer-letter-text")).to_have_text(RELEASED)
    assert held_question.evaluate("(node, old) => node === old", original)
    send(HELD, "question", released, PEER, RELEASED, question_id=HELD_QUESTION)

    answered = _letter(next(clock), LETTER, answered={"question_id": QUESTION, "text": ANSWERED})
    done = _letter(next(clock), LETTER, state="done", reply="given", answer=None, answer_chars=len(LONG),
                   spent_usd=0.4, spent_final=True)
    for saved in (answered, done):
        rows.append(saved)
        transport.send(_live(saved))
    send(LETTER, "answered", answered, HERE, ANSWERED, question_id=QUESTION)

    answer = part(LETTER, "answer")
    with page.expect_response(lambda r: r.url.endswith(f"{artifact}?letter={LETTER}")) as loaded:
        tap(answer.get_by_role("button", name="Read full reply"))
    assert loaded.value.ok
    expect(answer.locator(".peer-letter-text")).to_contain_text("End of report.")
    assert answer.locator(".peer-letter-text").text_content() == LONG
    send(LETTER, "answer", done, PEER, LONG)

    # After a reload every saved quote leads to its part, and the released question still names its new row.
    shell_ui["errors"].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    sockets, before = len(transport.sockets), len(transport.chats())
    page.reload()
    page.wait_for_selector("#page-chat .rw-trigger", state="attached")
    transport.await_reconnect(sockets)
    transport.refresh()
    open_project(page, PROJECT)
    expect(held_question.locator(".peer-letter-text")).to_have_text(RELEASED)
    for draft, target, author, first in sent:
        quote = panel.locator(".chat-bubble.user", has_text=draft).locator(".chat-quote")
        expect(quote.locator(".chat-quote-author")).to_have_text(author)
        expect(quote.locator(".chat-quote-text")).to_contain_text(first)
        jump(draft, target)
    expect(strip).to_have_count(0)
    expect(answer.locator('.peer-letter-text')).to_contain_text('End of report.')
    capture(page, f"{evidence}-long-jump")
    corner = answer.locator('.chat-message-actions')
    corner.evaluate("el => el.scrollIntoView({block: 'center'})")
    settle_frames(page)
    for action in ("reply", "copy"):
        button = corner.locator(f".chat-message-{action}")
        expect(button).to_be_in_viewport(ratio=1)
        button.click(trial=True)
    capture(page, f"{evidence}-long-corner")
    assert len(transport.chats()) == before, transport.frames  # neither the reload nor a jump sends
    send(HELD, "question", released, PEER, RELEASED, question_id=HELD_QUESTION)
    capture(page, f"{evidence}-after-reload")

    assert [frame["content"] for frame in transport.chats()] == [draft for draft, *_ in sent], transport.frames
    other = ("command", "peer", "letter")
    assert not [frame for frame in transport.frames if str(frame.get("type", "")).startswith(other)], transport.frames
    assert not [(method, path) for method, path in transport.requests if method not in {"GET", "HEAD"}
                and path.startswith(("/api/letters", "/api/peer-links", "/api/decisions"))], transport.requests
