"""A work's earlier message stands as one line (docs/DESIGN.md "A work's earlier message in Main"), in the real page:
which messages, how the line looks at a desk and on a phone, and that nothing moves under the reader's eyes when one
becomes a line, opens or closes. Over the controlled transport of ``test_room_work_browser``, in Chromium and WebKit;
the finger's own gestures are Chromium's."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.test_chat_row_gestures_browser import Finger
from tests.test_main_quiet_work_browser import FEED, _live, _nav, _open, _page, _rest, _row, _ts, _wheel
from tests.test_room_work_browser import activity, open_project, quiz_detail, settle_frames, trigger, waited
from tests.test_room_work_browser import room_ui as room_ui, subscription_ui as subscription_ui  # fixtures
from tests.test_shell_interactions_browser import chromium_ui as chromium_ui
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

DESK, PHONE = {"width": 1440, "height": 900}, {"width": 390, "height": 844}
PAGE = {"project_id": "page", "project_name": "Film page"}
CLOUD = {"project_id": "cloud", "project_name": "Backups and restores in the cloud account"}


def _word(minute: int, part: int, task_id: str, text: str, **fields) -> dict:
    """A work's message to the owner in Main."""
    return _row(minute, part, role="assistant", system_type="main_notice", markdown=True, task_id=task_id, text=text,
                row_address=f"row:chat:{minute}{part}", **fields)


def _ending(minute: int, part: int, task_id: str, text: str, **fields) -> dict:
    return _row(minute, part, role="system", system_type="project_completion_summary", markdown=True, task_id=task_id,
                text=text, status="completed", outcome_phase="done", outcome_final=True, completion_answer=text,
                row_address=f"row:chat:{minute}{part}", **fields)


def _said(minute: int, text: str, **fields) -> dict:
    """The owner's own message in Main."""
    return _row(minute, 0, role="user", text=text, client_message_id=f"ask-{minute}", row_address=f"row:chat:{minute}0", **fields)


FIRST = ("**The page** opens in 0.9 s instead of 3.4 s.\n\nThe pictures now load as they come into view, and the list keeps "
         "its place when you come back to it.\n\n- the catalogue: 1.1 s\n- a film: 0.7 s\n- search: 0.4 s")
LONG = "\n\n".join(f"Part {n}. The restore reads one volume after another and says what it found in each." for n in range(1, 30))
TALL = "\n\n".join(LONG.split("\n\n")[:14])
WORKS = {
    203: [_word(203, 6, "page", FIRST, **PAGE),
          _word(203, 7, "cloud", "The nightly copy ran at 03:10 and finished in eleven minutes; the restore test comes next.", **CLOUD),
          _word(203, 8, "tidy", "I am sorting the download folder: 214 files, nothing deleted yet."),
          _word(203, 9, "once", "The trailer is cut to forty seconds.", **PAGE)],
    205: [_word(205, 7, "page", "The film page is on the stand; the old address redirects to it.", **PAGE)],
    206: [_word(206, 7, "tidy", "The download folder is sorted; 31 duplicates wait for your word."), _word(206, 8, "cloud", LONG, **CLOUD)],
    207: [_ending(207, 7, "cloud", "**Restores work.** Yesterday's copy came back whole in six minutes.", **CLOUD)],
    210: [_word(210, 7, "page", "Search on the film page answers from the cache now.", **PAGE)],
}
A, B, C, D, E = LINES = ["row:chat:2036", "row:chat:2037", "row:chat:2038", "row:chat:2057", "row:chat:2068"]
ONCE, LAST = "row:chat:2039", "row:chat:2107"
WHOLE = [ONCE, "row:chat:2067", "row:chat:2077", LAST]  # a work's one word, a newest word, an ending, a newest word again
NEWEST = _page(200, 12, WORKS)

# Each message of a work as it stands: a line or whole, its box, what its line says and how it is drawn.
_WORDS = """() => Object.fromEntries([...document.querySelectorAll('#chat-messages > .chat-bubble[data-system-type]')].map((row) => {
    const line = row.querySelector(':scope > .chat-earlier-line'), box = row.getBoundingClientRect(), style = getComputedStyle(row);
    const part = (name) => { const n = line?.querySelector(name), r = n?.getBoundingClientRect(), s = n && getComputedStyle(n);
        return n && { text: n.textContent, left: r.left, right: r.right, top: r.top, bottom: r.bottom, color: s.color, paint: s.backgroundColor }; };
    const button = line?.getBoundingClientRect();
    return [row.dataset.rowAddress, { line: Boolean(line) && row.classList.contains('is-folded'), top: box.top, height: box.height,
        paper: style.backgroundColor, shadow: style.boxShadow, words: row.querySelector(':scope > .message').getClientRects().length > 0,
        expanded: line?.getAttribute('aria-expanded'), label: line?.getAttribute('aria-label'),
        button: button && { width: button.width, height: button.height, right: button.right },
        said: row.querySelector('.msg-time')?.textContent, time: part('.chat-earlier-time'), dot: part('.chat-earlier-dot'),
        name: part('.chat-earlier-name'), text: part('.chat-earlier-words'), caret: part('.ui-caret') }];
}))"""
# What the room itself draws a Project, a name and quiet words with.
_INK = """() => ['--project', '--text-meta', '--text-secondary'].map((name) => {
    const probe = document.querySelector('#chat-messages').appendChild(document.createElement('i'));
    probe.style.color = `var(${name})`;
    const { color } = getComputedStyle(probe);
    probe.remove();
    return color;
})"""
# Every painted frame from now on: where each row in sight is drawn, how tall, and whether it is a line; and every line and
# every message of a work that stands whole, in sight or not.
_FRAMES = """() => {
    const feed = document.querySelector('#chat-messages'), frames = window.__earlier = [];
    const frame = () => {
        if (window.__earlier !== frames) return;
        const box = feed.getBoundingClientRect(), bottom = Math.min(box.bottom, document.querySelector('#chat-input-area').getBoundingClientRect().top);
        const rows = {};
        for (const row of feed.children) {
            const r = row.dataset.rowAddress && row.getBoundingClientRect();
            if (r && r.height && r.bottom > box.top && r.top < bottom) rows[row.dataset.rowAddress] = [r.top, r.height, row.classList.contains('is-folded')];
        }
        const said = [...feed.querySelectorAll(':scope > [data-system-type="main_notice"]')], folded = (n) => n.classList.contains('is-folded');
        frames.push({ rows, lines: said.filter(folded).map((n) => n.dataset.rowAddress), whole: said.filter((n) => !folded(n)).map((n) => n.dataset.rowAddress) });
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
}"""


def _frames(page) -> list[dict]:
    return page.evaluate("() => { const frames = window.__earlier; window.__earlier = null; return frames; }")


def _still(frames: list[dict], within: float = 1) -> None:
    """No row in sight moved from one painted frame to the next."""
    assert len(frames) > 3, len(frames)
    for before, after in zip(frames, frames[1:]):
        for address in before["rows"].keys() & after["rows"].keys():
            assert abs(before["rows"][address][0] - after["rows"][address][0]) <= within, (address, before["rows"], after["rows"])


def _folds_unseen(frames: list[dict], address: str) -> None:
    """The message became a line between two frames, in neither of which it showed, and no line in sight moved."""
    at = next(i for i, frame in enumerate(frames) if address in frame["lines"])
    assert at, "it was a line from the start"
    before, after = frames[at - 1], frames[at]
    assert address not in before["rows"] and address not in after["rows"], (before["rows"], after["rows"])
    kept = before["rows"].keys() & after["rows"].keys()
    assert kept and all(abs(before["rows"][row][0] - after["rows"][row][0]) <= 1 for row in kept), (before["rows"], after["rows"])


def _shot(page, engine: str, name: str) -> None:
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or os.environ.get("OUROBOROS_BROWSER_EVIDENCE_OUT")
    if root:
        folder = Path(root) / "main-earlier-words"
        folder.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(folder / f"{engine}-{name}.png"), animations="disabled")


def _at(page, address: str):
    return page.locator(f'{FEED} > [data-row-address="{address}"]')


def _line(page, address: str):
    return _at(page, address).locator(":scope > .chat-earlier-line")


def _settled(page) -> None:
    """The feed at rest and its rows where they ride to."""
    _rest(page)
    page.wait_for_function("() => !document.querySelector('#chat-messages').getAnimations({ subtree: true }).some((a) => a.playState === 'running')")


def _to(page, address: str, at: int = 160) -> None:
    """The reader brings a row to ``at`` px under the feed's top."""
    page.locator(FEED).evaluate("""(feed, [address, at]) => {
        const row = [...feed.children].find((n) => n.dataset.rowAddress === address);
        feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
        feed.scrollTop += row.getBoundingClientRect().top - feed.getBoundingClientRect().top - at;
    }""", [address, at])
    _rest(page)


def _lines(page) -> list[str]:
    return [address for address, row in page.evaluate(_WORDS).items() if row["line"]]


def _paper(page, address: str) -> str:
    """The colour a shared page of this message is written on, as an engine reads it."""
    return page.evaluate("""async (address) => {
        const { answerPage } = await import('/static/modules/message_share_file.js');
        const { html } = answerPage(document.querySelector(`#chat-messages > [data-row-address="${address}"] > .message`));
        const probe = document.body.appendChild(document.createElement('i'));
        probe.style.color = html.match(/--share-paper:\s*([^;}]+)/)[1];
        const { color } = getComputedStyle(probe);
        probe.remove();
        return color;
    }""", address)


def _outside(page, address: str) -> None:
    """A plain press on the words of another message, in sight; the row pressed holds its place."""
    box = _at(page, address).locator(":scope > .message").bounding_box()
    top = _at(page, address).bounding_box()["y"]
    x, y = box["x"] + 30, box["y"] + 10
    assert page.evaluate("([x, y]) => document.elementFromPoint(x, y)?.closest('.chat-bubble')?.dataset.rowAddress", [x, y]) == address
    page.mouse.click(x, y)
    _settled(page)
    assert abs(_at(page, address).bounding_box()["y"] - top) <= 1, "the row pressed holds its place"


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("size", ["desk", "phone"])
def test_what_a_work_said_before_is_a_line_and_opens_where_it_stands(room_ui, size, theme):
    page, _ = _open(room_ui, [NEWEST], viewport=DESK if size == "desk" else PHONE, theme=theme)
    _to(page, A)
    seen = page.evaluate(_WORDS)
    _shot(page, room_ui["engine"], f"{size}-{theme}-1-lines")
    assert [address for address, row in seen.items() if row["line"]] == LINES, seen
    assert [address for address, row in seen.items() if not row["line"]] == WHOLE and all(seen[address]["words"] for address in WHOLE), seen
    first, second = seen[A], seen[B]
    for row in (seen[address] for address in LINES):
        assert row["paper"] == "rgba(0, 0, 0, 0)" and row["shadow"] == "none" and not row["words"], row
        assert row["time"]["text"] == row["said"] and row["expanded"] == "false", row
        assert row["label"] == f'{row["time"]["text"]}, {row["name"]["text"]}. {row["text"]["text"]}', row
        assert row["text"]["right"] <= (row["caret"]["left"] if size == "desk" else row["button"]["right"]), row
    assert [seen[address]["name"]["text"] for address in LINES] == ["Film page", CLOUD["project_name"], "Ouroboros", "Film page", CLOUD["project_name"]]
    assert first["text"]["text"].startswith("The page opens in 0.9 s instead of 3.4 s. The pictures now load"), first["text"]
    assert first["dot"]["paint"] == second["dot"]["paint"] != seen[C]["dot"]["paint"], "a Project's dot, and Ouroboros's own"
    room = page.evaluate(_INK)
    assert [first["dot"]["paint"], first["name"]["color"], first["text"]["color"]] == room, "the room's own inks, not the voice's"
    assert abs(second["top"] - first["top"] - first["height"]) <= 0.5, "neighbouring lines stand close"
    if size == "desk":
        assert first["height"] == 30 and first["name"]["left"] == second["name"]["left"] and first["text"]["left"] == second["text"]["left"], seen
    else:
        assert first["button"]["height"] >= 44 and first["text"]["top"] >= first["name"]["bottom"] - 1, "the words take a row of their own"
    paper = _paper(page, A)
    _line(page, A).click()
    _settled(page)
    now = page.evaluate(_WORDS)
    _shot(page, room_ui["engine"], f"{size}-{theme}-2-open")
    assert now[A]["words"] and now[A]["expanded"] == "true" and now[A]["paper"] != "rgba(0, 0, 0, 0)", now[A]
    assert paper == _paper(page, A) == now[A]["paper"], "a page shared from its line's menu wears the message's colour"
    assert abs(now[A]["top"] - first["top"]) <= 1, "it opens where its line stood"
    assert [address for address in LINES if now[address]["line"]] == LINES[1:]
    assert _at(page, A).locator(".chat-message-reply").is_visible() and _at(page, A).locator(".chat-live-project-name").is_visible()
    assert page.evaluate("() => { const f = document.querySelector('#chat-messages'); return f.scrollWidth <= f.clientWidth + 1; }")


def test_one_stands_open_until_a_press_outside_escape_or_its_own_line(room_ui):
    page, _ = _open(room_ui, [NEWEST], viewport=DESK)
    _to(page, A, 220)
    _line(page, A).click()
    _settled(page)
    top = _at(page, B).bounding_box()["y"]
    _line(page, B).click()  # another line: the open one folds, and the one pressed holds its place under the pointer
    _settled(page)
    seen = page.evaluate(_WORDS)
    assert [address for address in LINES if not seen[address]["line"]] == [B] and abs(seen[B]["top"] - top) <= 1, seen
    _outside(page, ONCE)
    assert _lines(page) == LINES
    _line(page, C).click()
    page.keyboard.press("Escape")
    _settled(page)
    assert _lines(page) == LINES and _line(page, C).evaluate("n => n === document.activeElement || document.activeElement === document.body")
    _line(page, C).click()
    _line(page, C).click()
    _settled(page)
    assert _lines(page) == LINES
    # Answering it keeps it: the composer is where his answer goes on.
    _to(page, A, 100)
    _line(page, A).click()
    _settled(page)
    _at(page, A).locator(".chat-message-reply").click()
    page.locator("#chat-input").click()
    _settled(page)
    assert _lines(page) == LINES[1:], "a message he answers stays open"
    page.locator(".chat-quote--composer .chat-quote-cancel").click()
    _outside(page, ONCE)
    assert _lines(page) == LINES


def test_a_message_read_where_it_opened_is_read_in_its_project_too(room_ui):
    """A line earns no read; its message, opened and whole in sight, does, though nothing scrolled."""
    works = {**WORKS, 203: [_word(203, 6, "page", FIRST, room_revisions={"9001": 5}, **PAGE), *WORKS[203][1:]]}
    page, _ = _open(room_ui, [_page(200, 12, works)], viewport=DESK)
    said = []
    page.on("request", lambda request: said.append(request.post_data) if "shared_read" in (request.post_data or "") else None)
    _to(page, A)
    page.wait_for_timeout(300)
    assert said == [], "the line itself"
    with page.expect_request(lambda request: "shared_read" in (request.post_data or ""), timeout=5000) as read:
        _line(page, A).click()
    assert read.value.post_data_json["shared_read"] == [A]


@pytest.mark.parametrize("way", ["escape", "escape as the feed glides", "a press on the empty feed"])
def test_a_long_message_shut_from_its_middle_leaves_its_line_in_view(room_ui, way):
    page, _ = _open(room_ui, [NEWEST], viewport=DESK)
    _to(page, E)
    _line(page, E).click()
    _wheel(page, 900)
    assert _at(page, E).bounding_box()["y"] < 0
    if way == "escape":
        page.keyboard.press("Escape")
    elif way == "escape as the feed glides":
        # The key goes down with the glide's last scroll: what is still to come of a glide would carry the line on.
        page.evaluate("""() => {
            const feed = document.querySelector('#chat-messages'), end = feed.scrollTop + 60;
            feed.addEventListener('scroll', function last() {
                if (feed.scrollTop < end - 1) return;
                feed.removeEventListener('scroll', last);
                window.__escaped = document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
            });
        }""")
        page.mouse.wheel(0, 60)
        page.wait_for_function("() => window.__escaped === false")  # the feed took the key
    else:
        feed = page.locator(FEED).bounding_box()
        x, y = feed["x"] + 24, feed["y"] + feed["height"] / 2
        assert page.evaluate("([x, y]) => document.elementFromPoint(x, y)?.id", [x, y]) == "chat-messages"
        page.mouse.click(x, y)
    _settled(page)
    line, bar = _line(page, E).bounding_box(), page.locator("#page-chat .chat-page-header").bounding_box()
    assert _lines(page) == LINES and 0 <= line["y"] - (bar["y"] + bar["height"]) <= 40, (line, bar)


def test_a_newer_word_folds_the_one_before_it_only_out_of_sight(room_ui):
    page, transport = _open(room_ui, [NEWEST], viewport=DESK)
    _to(page, LAST)
    page.evaluate(_FRAMES)
    transport.send(_live(_word(213, 7, "page", "The film page is live on the main address.", **PAGE)))
    page.wait_for_function("() => document.querySelector('#chat-messages > [data-row-address=\"row:chat:2137\"]')")
    page.wait_for_timeout(500)
    frames = _frames(page)
    _still(frames)
    assert LAST not in _lines(page) and frames[-1]["rows"][LAST][1] > 60, "he is reading it"
    page.evaluate(_FRAMES)
    _wheel(page, -1500)
    page.wait_for_function("address => document.querySelector(`#chat-messages > .is-folded[data-row-address='${address}']`)", arg=LAST)
    settle_frames(page)
    _folds_unseen(_frames(page), LAST)
    assert "row:chat:2137" not in _lines(page)


def test_only_his_own_message_leaves_the_earlier_ones_behind(room_ui):
    under = [_word(212, 6, "page", "The page keeps your place in the list.", **PAGE), _word(212, 7, "page", "Everything on the page is done.", **PAGE)]
    page, transport = _open(room_ui, [[*NEWEST, *under]], viewport=DESK)
    assert _lines(page) == [*LINES, LAST], "what came after his last message is new to him"
    program = {"kind": "agent", "label": "Night report", "basis": "self_declared"}
    transport.send(_live(_said(213, "The report for Tuesday is ready.", declared_author=program)))
    _at(page, "row:chat:2130").wait_for()
    _wheel(page, -3000)
    page.wait_for_timeout(400)
    assert _lines(page) == [*LINES, LAST], "a program's letter is no word of his"
    _wheel(page, 6000)
    page.evaluate(_FRAMES)
    transport.send(_live(_said(214, "Good. Close it then.")))
    _at(page, "row:chat:2140").wait_for()
    page.wait_for_timeout(400)
    assert "row:chat:2126" not in _lines(page) and "row:chat:2126" in _frames(page)[-1]["rows"], "in sight it stands as it was"
    page.evaluate(_FRAMES)
    _wheel(page, -2500)
    page.wait_for_function("() => document.querySelector('#chat-messages > .is-folded[data-row-address=\"row:chat:2126\"]')")
    settle_frames(page)
    _folds_unseen(_frames(page), "row:chat:2126")
    assert "row:chat:2127" not in _lines(page)


def test_older_history_lands_with_its_lines_and_moves_nothing(room_ui):
    older = _page(100, 8, {102: [_word(102, 7, "page", FIRST, **PAGE)], 104: [_word(104, 7, "tidy", LONG)],
                           105: [_word(105, 7, "other", "The last word of a work that ended long ago.")]})
    page, transport = _open(room_ui, [older, NEWEST], viewport=DESK)
    page.evaluate(_FRAMES)
    for _ in range(12):
        _wheel(page, -2500)
        if transport.reads[-1] == "page:0" and _at(page, "row:chat:1000").count():
            break
    settle_frames(page)
    frames = _frames(page)
    assert _lines(page) == ["row:chat:1027", "row:chat:1047", *LINES], transport.reads
    assert not [frame for frame in frames if {"row:chat:1027", "row:chat:1047"} & set(frame["whole"])], "no frame has them whole"


def test_a_quote_and_the_search_open_the_message_they_land_on(room_ui):
    asked = _said(212, "Is the catalogue still that fast?", reply_to={
        "address": A, "chat_id": 1, "role": "assistant", "snippet": "The page opens in 0.9 s", "task_id": "page"})
    page, _ = _open(room_ui, [[*NEWEST, asked]], viewport=DESK)
    found = {"history_id": "chat:2037", "row_address": B, "role": "assistant", "ts": _ts(203, 35), "system_type": "main_notice",
             "markdown": True, "task_id": "cloud", "text": WORKS[203][1]["text"]}
    page.route("**/api/chat/search*", lambda route: route.fulfill(json={
        "candidates": [found], "searched": {"rows": 40, "reached_ts": _ts(200), "beginning": True}, "has_more": False}))
    _at(page, "row:chat:2120").locator(".chat-quote").click()
    page.wait_for_function("address => document.activeElement?.dataset.rowAddress === address", arg=A)
    _rest(page)
    box = _at(page, A).bounding_box()
    assert _lines(page) == LINES[1:] and 40 < box["y"] < 160 and box["height"] > 200, (box, _lines(page))
    _shot(page, room_ui["engine"], "3-quoted")
    page.keyboard.press("ControlOrMeta+f")
    page.locator(".chat-find input").fill("eleven minutes")
    page.locator(".chat-find .chat-find-result").first.wait_for()
    page.keyboard.press("Enter")
    page.wait_for_function("address => !document.querySelector(`#chat-messages > [data-row-address='${address}']`).classList.contains('is-folded')", arg=B)
    _rest(page)
    assert _lines(page) == [A, *LINES[2:]], "one stands open"
    assert _at(page, B).evaluate("n => { const r = n.getBoundingClientRect(); return r.top > 40 && r.bottom < innerHeight; }")
    _shot(page, room_ui["engine"], "4-found")
    page.keyboard.press("Escape")
    _outside(page, ONCE)
    assert _lines(page) == LINES, "an ordinary press outside folds it"


def test_back_opens_the_message_he_was_reading(room_ui):
    page, transport = _open(room_ui, [NEWEST], viewport=DESK)
    transport.details["asks"] = quiz_detail("asks", "q-1", "Which archive goes first?", chat_id=1)
    transport.activities.append(activity("asks", **waited("q-1")))
    transport.refresh()
    _to(page, E)
    _line(page, E).click()
    _wheel(page, 300)
    top = _at(page, E).bounding_box()["y"]
    assert top < 0, "he reads its middle"
    for door in (trigger(page), page.locator("#page-chat .rw-row[data-id='asks'] .rw-pill-question")):
        door.focus()  # by the keyboard: no press outside folds what he reads as he leaves it
        page.keyboard.press("Enter")
        settle_frames(page)
    question = page.locator(f"{FEED} .chat-quiz-question").last
    question.wait_for()
    _rest(page)
    question.click()
    _settled(page)
    assert _lines(page) == LINES, "a press at the question folds it"
    page.locator("#page-chat .rw-back").click()
    _rest(page)
    now = page.evaluate(_WORDS)[E]
    assert not now["line"] and abs(now["top"] - top) <= 2, (now, top)


@pytest.mark.parametrize("door", [A, ONCE])
def test_the_way_back_from_a_project_finds_the_row_he_pressed_where_it_was(room_ui, door):
    page, transport = _open(room_ui, [NEWEST], viewport=PHONE)
    transport.projects = [{"id": "page", "name": PAGE["project_name"], "chat_id": 9001, "lifecycle": "active"}]
    transport.refresh()
    _to(page, A, 120)
    _line(page, A).click()
    _wheel(page, 120)
    _settled(page)
    top = _at(page, door).bounding_box()["y"]
    _at(page, door).locator("[data-intent='open-project']").click()  # its own reference, or another message's: a press outside
    page.wait_for_selector("#project-panel.open")
    page.locator("[data-shell-back]:visible").first.click()
    page.wait_for_function("() => !document.querySelector('#project-panel').classList.contains('open')")
    _settled(page)
    assert abs(_at(page, door).bounding_box()["y"] - top) <= 2, page.evaluate(_WORDS)
    assert door != A or A not in _lines(page), "the message he read stands open as he left it"


@pytest.mark.parametrize("viewport", [DESK, PHONE], ids=["window", "sheet"])
def test_on_his_return_to_main_what_grew_old_meanwhile_is_a_line_at_once(room_ui, viewport):
    """Main rests under a phone's sheet, and its return shows what grew old meanwhile as a line. Under a window it lived on:
    closed, it stands as it was, and the message folds once it is out of his sight, as in a Main he never left."""
    page, transport = _open(room_ui, [NEWEST], viewport=viewport)
    _to(page, LAST)
    _nav(page, "settings")
    transport.send(_live(_word(213, 7, "page", "The film page is live on the main address.", **PAGE)))
    page.wait_for_timeout(400)
    page.evaluate("""() => { const main = document.querySelector('#page-chat'), shown = window.__back = [];
        const frame = () => { if (main.classList.contains('active')) shown.push(
                main.querySelector('[data-row-address="row:chat:2107"]').classList.contains('is-folded'));
            if (window.__back === shown) requestAnimationFrame(frame); };
        requestAnimationFrame(frame); }""")
    _nav(page, "chat")
    _rest(page)
    frames = page.evaluate("() => { const shown = window.__back; window.__back = null; return shown; }")
    assert frames and (all(frames) if viewport == PHONE else not any(frames)), "every frame of Main on his return is of one kind"
    # The one he was reading as he left stands open where he read it, until an ordinary press outside.
    _to(page, E)
    _line(page, E).click()
    _wheel(page, 300)
    _settled(page)
    top = _at(page, E).bounding_box()["y"]
    _nav(page, "settings")
    _nav(page, "chat")
    _settled(page)
    assert _lines(page) == [*LINES[:-1], LAST] and abs(_at(page, E).bounding_box()["y"] - top) <= 1, (page.evaluate(_WORDS), top)
    _to(page, "row:chat:2077", 400)
    _outside(page, "row:chat:2077")
    assert _lines(page) == [*LINES, LAST]


def test_the_words_he_left_selected_keep_their_message_whole_on_his_return(room_ui):
    """WebKit drops the selection of a room another one covers; what is kept for his return holds its message."""
    page, transport = _open(room_ui, [NEWEST], viewport=PHONE)
    project = {"id": "page", "name": PAGE["project_name"], "chat_id": 9001, "lifecycle": "active"}
    transport.projects = [project]
    transport.refresh()
    _to(page, LAST, 210)
    _at(page, LAST).locator(":scope > .message").evaluate("(n) => getSelection().selectAllChildren(n)")
    said = page.evaluate("() => String(getSelection())")
    assert "answers from the cache" in said
    open_project(page, project)
    transport.send(_live(_word(213, 7, "page", "The film page is live on the main address.", **PAGE)))
    page.wait_for_timeout(300)
    page.keyboard.press("Escape")
    page.wait_for_function("() => !document.querySelector('#project-panel.open')")
    _at(page, "row:chat:2137").wait_for(state="attached")
    page.wait_for_function("(said) => String(getSelection()).trim() === said.trim()", arg=said)
    _settled(page)
    assert _lines(page) == LINES
    page.evaluate("() => getSelection().removeAllRanges()")
    _to(page, A)
    assert _lines(page) == [*LINES, LAST], "let go and out of his sight, it is a line"


def _late(text: str) -> list[dict]:
    """The newest page, ending with an earlier message of ``text`` by the composer."""
    return [*NEWEST, _said(212, "And the copy?"), _word(212, 6, "copy", text, **CLOUD), _said(213, "Go on."),
            _word(213, 6, "copy", "The copy is whole.", **CLOUD)]


@pytest.mark.parametrize("text", [FIRST, TALL], ids=["fits", "tall"])
def test_a_line_by_the_composer_opens_in_place_or_rises_and_gives_the_newest_message_back(room_ui, text):
    page, transport = _open(room_ui, [_late(text)], viewport=DESK)
    line = _line(page, "row:chat:2126")
    composer = page.locator("#chat-input-area").bounding_box()["y"]
    before = line.bounding_box()["y"]
    line.click()
    _settled(page)
    box = _at(page, "row:chat:2126").bounding_box()
    if text == FIRST:
        assert abs(box["y"] - before) <= 1 and box["y"] + box["height"] <= composer, "he follows the newest, yet the row pressed stays"
    else:
        assert box["y"] < before - 20 and abs(box["y"] + box["height"] - composer) <= 1, (box, before, composer)
    line.click()
    _settled(page)
    transport.send(_live(_word(214, 6, "copy", LONG, **CLOUD)))
    _at(page, "row:chat:2146").wait_for()
    _rest(page)
    assert page.locator(FEED).evaluate("f => f.scrollHeight - f.scrollTop - f.clientHeight") <= 2, "he follows the newest again"


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_the_rows_around_ride_to_their_places_unless_motion_is_reduced(room_ui, motion):
    page, _ = _open(room_ui, [NEWEST], viewport=DESK)
    page.emulate_media(reduced_motion=motion)
    _to(page, A)
    played = """(address) => { const feed = document.querySelector('#chat-messages');
        feed.querySelector(`:scope > [data-row-address="${address}"] > .chat-earlier-line`).click();
        return Object.fromEntries(feed.getAnimations({ subtree: true }).filter((a) => a.effect.target.dataset.rowAddress).map((a) => [
            a.effect.target.dataset.rowAddress, a.effect.getKeyframes().some((frame) => /[1-9]/.test(frame.transform || ''))])); }"""
    for _ in ("opens", "folds"):
        rows = page.evaluate(played, A)
        assert A in rows and not rows[A], "it fades in where it stands"
        assert (B in rows and rows[B]) == (motion != "reduce"), rows
        _settled(page)


def test_a_project_room_keeps_every_message_whole(room_ui):
    page, transport = _open(room_ui, [NEWEST], viewport=DESK)
    project = {"id": "page", "name": PAGE["project_name"], "chat_id": 9001, "lifecycle": "active"}
    transport.projects = [project]
    transport.refresh()
    open_project(page, project)
    feed = page.locator("#panel-pchat-page [id$='messages'], #project-panel .chat-messages").first
    feed.locator(f'[data-row-address="{A}"]').wait_for()
    assert feed.locator('[data-system-type="main_notice"]').count() == 8 and feed.locator(".chat-earlier-line").count() == 0
    assert page.locator(f"{FEED} .chat-earlier-line").count() == len(LINES)


def test_a_finger_on_a_line_replies_and_opens_the_rows_menu(chromium_ui):
    page = chromium_ui["new_page"](viewport=PHONE, has_touch=True)
    ui = {**chromium_ui, "page": page}
    page, _ = _open(ui, [NEWEST], viewport=PHONE)
    finger = Finger(page)
    try:
        assert page.evaluate("matchMedia('(pointer: coarse)').matches")
        _to(page, A, 200)
        box = _line(page, B).bounding_box()
        at = (box["x"] + box["width"] - 60, box["y"] + box["height"] / 2)
        assert box["height"] >= 44, box
        finger.send("touchStart", *at)
        page.wait_for_timeout(750)
        finger.send("touchEnd")
        page.wait_for_timeout(300)
        _shot(page, "chromium", "phone-5-menu")
        items = page.evaluate("() => [...document.querySelectorAll('.chat-row-menu:not([data-leaving]) [data-row-action]')].map((n) => n.dataset.rowAction)")
        assert {"reply", "copy", "select-text"} <= set(items) and _lines(page) == LINES, items
        page.keyboard.press("Escape")
        page.wait_for_timeout(400)
        finger.send("touchStart", *at)
        finger.path(at, (at[0] - 140, at[1] + 2), steps=10)
        finger.send("touchEnd")
        page.wait_for_timeout(500)
        assert "The nightly copy ran" in page.locator("#chat-input-reply").inner_text() and _lines(page) == LINES
        finger.send("touchStart", *at)
        finger.send("touchEnd")
        _settled(page)
        assert _lines(page) == [A, *LINES[2:]], "a tap opens it"
        box = _line(page, C).bounding_box()
        finger.send("touchStart", box["x"] + 40, box["y"] + box["height"] / 2)
        page.wait_for_timeout(750)
        finger.send("touchEnd")
        page.locator('.chat-row-menu [data-row-action="select-text"]').tap()
        _settled(page)
        assert _lines(page) == [A, B, *LINES[3:]] and page.evaluate("() => String(getSelection())"), "words are selected where they show"
        page.set_viewport_size({"width": 1024, "height": 768})  # a wide touch screen: one row, still a finger's target
        _rest(page)
        assert _line(page, A).bounding_box()["height"] >= 44
    finally:
        finger.close()


def test_select_text_on_a_line_shows_the_words_it_selects(chromium_ui):
    """He follows the newest, and the message is taller than his phone: it opens where its line stands, from its start."""
    page = chromium_ui["new_page"](viewport=PHONE, has_touch=True)
    page, _ = _open({**chromium_ui, "page": page}, [_late(LONG)], viewport=PHONE)
    finger = Finger(page)
    try:
        box = _line(page, "row:chat:2126").bounding_box()
        finger.send("touchStart", box["x"] + 60, box["y"] + box["height"] / 2)
        page.wait_for_timeout(750)
        finger.send("touchEnd")
        page.locator('.chat-row-menu [data-row-action="select-text"]').tap()
        _settled(page)
        words = page.evaluate("""() => { const range = getSelection().getRangeAt(0), { top, bottom } = range.getBoundingClientRect();
            return { said: String(range), top, bottom, composer: document.querySelector('#chat-input-area').getBoundingClientRect().top }; }""")
        assert words["said"] and 0 < words["top"] < words["bottom"] < words["composer"], words
        assert "row:chat:2126" not in _lines(page)
    finally:
        finger.close()
