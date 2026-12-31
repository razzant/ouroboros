"""Status marks in a room (docs/DESIGN.md "Room work status") in the real SPA, in Chromium and WebKit, over the
controlled transport of ``tests/test_room_work_browser.py``.

A room's status control draws one shared mark after its word (web/modules/status_mark.js, drawn by the recipe at the
end of web/ui.css): the room's shape in the word's ink (three moving dots, the same dots still, the pause's two bars,
a ring), in the owner's hue while something waits for the owner (moving dots stay moving, anything else is the amber
dot), the green dot of ``Online`` at rest, a ring while the page reconnects and nothing while the host starts. A Shade
row's known outcome is a dot in the outcome's hue beside its word. The transcript's typing bubble draws the same dots:
moving in a live chip's ink while the room's work moves, still and grey under the owner's message whose work waits;
reduced motion stops every bounce. Colours are compared with the tokens they resolve to, never with RGB literals.
"""
from __future__ import annotations

import json
import time

import pytest

from tests import test_room_work_browser as rw

room_ui = rw.room_ui
subscription_ui = rw.subscription_ui
pytestmark = [pytest.mark.ui_browser]

# One mark as painted: its shape and hue, the size of each part it shows, their motion, its colour beside its word's,
# and the colours the tokens it may take resolve to on this page.
MARK = """(selector) => {
    const mark = document.querySelector(selector);
    const place = mark?.closest('.rw-trigger, .rw-row, .typing-bubble');
    const word = place?.querySelector('.rw-word, .status-badge') || place;
    const color = (el) => getComputedStyle(el).color;
    const resolve = (token) => { const probe = document.body.appendChild(document.createElement('i'));
        probe.style.color = `var(${token})`; const value = color(probe); probe.remove(); return value; };
    const parts = [...(mark?.children || [])].filter((part) => getComputedStyle(part).display !== 'none');
    return {
        shown: Boolean(mark) && !mark.hidden && getComputedStyle(mark).display !== 'none',
        shape: mark?.dataset.shape || '', hue: mark?.dataset.hue || '', count: place?.querySelectorAll('.status-mark').length || 0,
        // The laid-out size: a moving dot's wave scales it for a moment, which is not its size.
        sizes: parts.map((part) => `${part.offsetWidth}x${part.offsetHeight}`),
        width: mark ? mark.getBoundingClientRect().width : 0,
        motion: parts.map((part) => getComputedStyle(part).animationName),
        color: mark ? color(mark) : '', ink: word ? color(word) : '', word: (word?.textContent || '').trim(),
        tokens: Object.fromEntries(['--mark-owner', '--green', '--red', '--text-meta', '--text-secondary', '--accent-light', '--status-live-fg',
            '--status-ok-fg', '--status-warn-fg', '--status-error-fg', '--status-neutral-fg'].map((token) => [token, resolve(token)])),
    };
}"""

BAR = {"main": "#page-chat .rw-trigger .status-mark", "project": "#project-panel .project-panel-bar .rw-trigger .status-mark"}
DOTS, BARS, ONE = ["4x4"] * 3, ["2x8"] * 2, ["7x7"]


class Transport(rw.Transport):
    """The room transport with a host that may not be ready yet."""

    ready = True

    def _state(self, route):
        self.state_reads += 1
        route.fulfill(json=self.body(ready=self.ready))


def mark(page, selector):
    return page.evaluate(MARK, selector)


def wait_mark(page, selector, predicate, what, timeout=20):
    deadline, current = time.monotonic() + timeout, None
    while time.monotonic() < deadline:
        current = mark(page, selector)
        if predicate(current):
            rw.settle_frames(page)
            return mark(page, selector)
        page.wait_for_timeout(100)
    raise AssertionError(f"timed out waiting for {what}: {json.dumps(current, ensure_ascii=False, indent=1)}")


def bar_state(page, transport, activities, word, room="main"):
    transport.activities = activities
    transport.refresh()
    return wait_mark(page, BAR[room], lambda m: m["word"] == word, f"the {room} bar saying {word}")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_room_bar_draws_one_mark_for_every_state(room_ui, theme):
    transport = Transport(room_ui["page"], history={1: rw.reading(4), 42: rw.reading(4, 0, "Project")}, projects=[rw.PROJECT])
    page = rw.open_app(room_ui, transport, theme=theme, viewport={"width": 1280, "height": 800})
    states = dict(rw.header_states("main"))
    seen = {}
    for name in ("idle", "live", "queued", "access", "paused", "pausing", "unknown", "answer", "live+answer"):
        seen[name] = bar_state(page, transport, states[name], rw.HEADER_WORDS[name])
        assert seen[name]["count"] == 1 and seen[name]["shown"], (name, seen[name])
    rw.evidence(f"status-marks-bar-{theme}", seen)
    rw.capture(page, f"status-marks-bar-{theme}")
    tokens = seen["idle"]["tokens"]
    # The room's shape in its word's ink: live work moves in the crimson word's ink; a queue and a wait that ends by
    # itself hold the same dots still; a Pause stands on two bars until Resume; unconfirmed state is a faint ring.
    for name, shape, sizes in (("live", "moving", DOTS), ("pausing", "moving", DOTS), ("queued", "still", DOTS),
                               ("access", "still", DOTS), ("paused", "pause", BARS), ("unknown", "ring", ONE)):
        state = seen[name]
        assert (state["shape"], state["hue"], state["sizes"]) == (shape, "ink", sizes), (name, state)
        assert state["color"] == state["ink"], ("a work's mark takes its word's ink", name, state)
    assert seen["live"]["ink"] == tokens["--accent-light"], seen["live"]
    assert seen["paused"]["ink"] == seen["queued"]["ink"] == tokens["--text-meta"], (seen["paused"], seen["queued"])
    assert seen["live"]["motion"] == ["status-mark-bounce"] * 3 and seen["queued"]["motion"] == ["none"] * 3, seen
    # Whatever waits for the owner takes the owner's hue: the amber dot in the mark's place beside the owner's own
    # amber word, and Working's moving dots in amber; Working keeps its crimson word.
    for name, shape, sizes in (("answer", "dot", ONE), ("live+answer", "moving", DOTS)):
        state = seen[name]
        assert (state["shape"], state["hue"], state["sizes"], state["color"]) == (shape, "owner", sizes, tokens["--mark-owner"]), state
    assert seen["answer"]["ink"] == tokens["--status-warn-fg"], seen["answer"]
    assert seen["live+answer"]["ink"] == tokens["--accent-light"] != tokens["--mark-owner"], seen["live+answer"]
    # The bar's mark keeps the moving dots' width in every shape it draws, so the caret beside it never moves when
    # the room starts or stops working.
    widths = {name: seen[name]["width"] for name in ("idle", "live", "queued", "paused", "unknown", "answer")}
    assert set(widths.values()) == {18}, widths
    # At rest the room is a status sentence: Online beside its own green dot.
    assert (seen["idle"]["shape"], seen["idle"]["hue"], seen["idle"]["sizes"]) == ("dot", "ok", ONE), seen["idle"]
    assert (seen["idle"]["color"], seen["idle"]["ink"]) == (tokens["--green"], tokens["--status-ok-fg"]), seen["idle"]

    # The host not ready yet: Starting… draws no mark. (Only a complete ready body proves the room idle first; an
    # unready one keeps what it omitted, unconfirmed.)
    bar_state(page, transport, [], "Online")
    transport.ready = False
    starting = bar_state(page, transport, [], "Starting…")
    assert not starting["shown"] and starting["shape"] == "none", starting
    transport.ready = True
    bar_state(page, transport, states["live"], "Working")
    # The socket closed: Reconnecting… is a ring in its word's ink, whatever the room did.
    count = transport.disconnect()
    offline = wait_mark(page, BAR["main"], lambda m: m["word"] == "Reconnecting…", "the reconnecting bar")
    assert (offline["shape"], offline["hue"], offline["sizes"]) == ("ring", "ink", ONE), offline
    assert offline["color"] == offline["ink"] == tokens["--text-secondary"], offline
    transport.await_reconnect(count)
    transport.refresh()
    wait_mark(page, BAR["main"], lambda m: m["word"] == "Working", "the bar back to work")

    # A Project's bar draws the same mark: its Pause stands on two bars.
    where = {"chat_id": rw.PROJECT["chat_id"], "project_id": rw.PROJECT["id"]}
    transport.activities = [rw.activity("p-paused", "budget_paused", pause_cause="owner", **where)]
    transport.refresh()
    rw.open_project(page, rw.PROJECT)
    paused = wait_mark(page, BAR["project"], lambda m: m["word"] == "Paused", "the Project bar paused")
    assert (paused["shape"], paused["hue"], paused["sizes"], paused["count"]) == ("pause", "ink", BARS, 1), paused
    rw.capture(page, f"status-marks-project-bar-{theme}")
    assert transport.posts == [] and transport.decision_posts() == []


def test_shade_outcomes_are_dots_in_their_own_hue_beside_their_words(room_ui):
    names = {"o-warn": "Check the cited pages", "o-stop": "Rebuild the index", "o-fail": "Translate the appendix"}
    history = {1: [*rw.reading(6), *(rw.progress(task_id, f"{name}.", 30 + index, suggested_name=name)
                                     for index, (task_id, name) in enumerate(names.items()))]}
    transport = Transport(room_ui["page"], history=history, activities=[rw.activity(task_id) for task_id in names])
    page = rw.open_app(room_ui, transport, theme="light", viewport={"width": 1280, "height": 800})
    rw.wait_facts(page, "main", lambda f: f["tone"] == "live" and not f["disabled"], "a live control")
    rw.trigger(page).click()
    live = rw.wait_facts(page, "main", lambda f: len(f["rows"]) == 3, "three live rows")
    assert [item["mark"] for item in live["rows"]] == ["moving ink"] * 3, live
    # The three works finish while the list is open: each row settles with its card's own outcome.
    transport.details.update({
        "o-warn": {"task_id": "o-warn", "status": "completed", "outcome_axes": {"execution": {"status": "degraded"}},
                   "suggested_name": names["o-warn"]},
        "o-stop": {"task_id": "o-stop", "status": "cancelled", "suggested_name": names["o-stop"]},
        "o-fail": {"task_id": "o-fail", "status": "completed", "outcome_axes": {"review": {"status": "fail"}},
                   "suggested_name": names["o-fail"]},
    })
    transport.activities = []
    transport.refresh()
    words = {"o-warn": "Done with warnings", "o-stop": "Stopped", "o-fail": "Failed"}
    rw.wait_facts(page, "main", lambda f: all((rw.row(f, key) or {}).get("word") == word for key, word in words.items()),
                  "three settled outcomes", timeout=30)
    rows = {key: mark(page, f"#page-chat .rw-row[data-id='{key}'] .status-mark") for key in words}
    rw.evidence("status-marks-shade-outcomes", rows)
    rw.capture(page, "status-marks-shade-outcomes")
    tokens = rows["o-warn"]["tokens"]
    # Done with warnings succeeded (its word says the warnings); Stopped ended before a result; Failed was rejected.
    for key, hue, dot, word in (("o-warn", "ok", "--green", "--status-ok-fg"), ("o-stop", "neutral", "--text-meta", "--status-neutral-fg"),
                                ("o-fail", "failed", "--red", "--status-error-fg")):
        row = rows[key]
        assert (row["word"], row["shape"], row["hue"], row["sizes"], row["count"]) == (words[key], "dot", hue, ONE, 1), (key, row)
        assert (row["color"], row["ink"]) == (tokens[dot], tokens[word]), (key, row)
    assert tokens["--status-warn-fg"] not in {row["ink"] for row in rows.values()}, "no outcome is amber"


def test_typing_bubble_moves_only_while_the_room_works_and_reduced_motion_stops_every_bounce(room_ui):
    history = {1: [*rw.reading(4), rw.owner("And the appendix?", "cm-last", 1)]}
    transport = Transport(room_ui["page"], history=history, activities=[rw.activity("t-queued", "queued")])
    page = rw.open_app(room_ui, transport, theme="light", viewport={"width": 1280, "height": 800})
    typing = page.locator("#typing-indicator")
    # A queued room holds still dots in its bar and, while its work names no message here, no typing bubble in its transcript.
    queued = wait_mark(page, BAR["main"], lambda m: m["word"] == "Queued", "the queued bar")
    assert queued["shape"] == "still" and not typing.is_visible(), queued
    page.wait_for_timeout(300)
    assert not typing.is_visible(), "a queued room never bounces"
    # The queued work that answers the owner's last message: the bubble stands under it, with the same still dots in grey.
    transport.activities = [rw.activity("t-asked", "queued", client_message_id="cm-last")]
    transport.refresh()
    typing.wait_for(state="visible", timeout=10_000)
    waits = mark(page, "#typing-indicator .status-mark")
    assert (waits["shape"], waits["hue"], waits["sizes"], waits["motion"]) == ("still", "ink", DOTS, ["none"] * 3), waits
    assert waits["color"] == waits["tokens"]["--text-meta"] != waits["tokens"]["--status-live-fg"], waits
    # That work moves: the bubble shows the same moving mark, in a live chip's ink and at its full strength.
    transport.set("t-asked", phase="working")
    transport.refresh()
    bubble = wait_mark(page, "#typing-indicator .status-mark", lambda m: m["shape"] == "moving", "the moving bubble")
    assert typing.is_visible() and typing.evaluate("(el) => getComputedStyle(el).opacity") == "1", bubble
    assert (bubble["shape"], bubble["hue"], bubble["sizes"], bubble["count"]) == ("moving", "ink", DOTS, 1), bubble
    assert bubble["color"] == bubble["tokens"]["--status-live-fg"] and bubble["motion"] == ["status-mark-bounce"] * 3, bubble
    assert page.locator("#typing-indicator .typing-dots").count() == 0
    rw.capture(page, "status-marks-typing-moving")
    # The owner's question elsewhere tints the bar's moving mark amber; the work still moves, and so does the bubble.
    transport.activities = [rw.activity("t-live"), rw.activity("t-ask", kind="direct_chat", client_message_id="cm-ask",
                                                                 **rw.waited("q-typing"))]
    transport.refresh()
    owner = wait_mark(page, BAR["main"], lambda m: m["hue"] == "owner", "the owner's hue in the bar")
    assert owner["word"] == "Working" and typing.is_visible(), owner
    # Reduced motion: every moving mark keeps its three dots and stops bouncing.
    trigger = rw.trigger(page)
    transport.activities = [rw.activity("t-live")]
    transport.refresh()
    wait_mark(page, BAR["main"], lambda m: m["shape"] == "moving", "the bar moving again")
    trigger.click()
    rw.wait_facts(page, "main", lambda f: [item["mark"] for item in f["rows"]] == ["moving ink"], "the moving row")
    page.emulate_media(reduced_motion="reduce")
    rw.settle_frames(page)
    for selector in (BAR["main"], "#page-chat .rw-row .status-mark", "#typing-indicator .status-mark"):
        still = mark(page, selector)
        assert still["shape"] == "moving" and still["sizes"] == DOTS and still["motion"] == ["none"] * 3, (selector, still)
    page.emulate_media(reduced_motion="no-preference")
    rw.settle_frames(page)
    assert mark(page, BAR["main"])["motion"] == ["status-mark-bounce"] * 3
    assert transport.posts == [] and transport.decision_posts() == []


# Every row that opens out of the dots, its motion held as it begins; and what stands where in the feed.
HOLD = """() => { const own = Element.prototype.animate; window.__opened = []; window.__held = [];
    Element.prototype.animate = function (frames, timing) { const track = own.call(this, frames, timing);
        if (!this.closest('#chat-messages')) return track;
        if (frames?.[0]?.clipPath) window.__opened.push(this);
        track.pause(); window.__held.push(track); return track; }; }"""
SEEN = """() => { const feed = document.getElementById('chat-messages'), box = (node) => { const b = node.getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom].map(Math.round); };
    const typing = document.getElementById('typing-indicator'), rows = [...feed.children].filter((row) => row !== typing && row.getClientRects().length);
    return {top: Math.round(feed.scrollTop), range: feed.scrollHeight, dots: typing.getClientRects().length ? box(typing) : null, asked: box(rows.filter((row) => row.classList.contains('user')).at(-1))}; }"""
ALONG = """() => { const row = window.__opened.at(-1), feed = row.parentElement, words = row.querySelector('.message'), seen = (""" + SEEN + """);
    const at = (share) => { window.__held.forEach((track) => { track.currentTime = Math.min(share * 280, track.effect.getTiming().duration - 0.01); });
        const [top, right = top, bottom = top, left = right] = getComputedStyle(row).clipPath.split('round')[0].match(/-?[\\d.]+px/g).map(parseFloat);
        const b = row.getBoundingClientRect(), w = words.getBoundingClientRect();
        return {...seen(), open: [b.left + left, b.top + top, b.right - right, b.bottom - bottom].map(Math.round), words: [Math.round(w.width), Math.round(w.height), Math.round(w.top - b.top - top)]}; };
    return {start: at(0), middle: at(0.3), end: at(1), box: (({left, top, right, bottom}) => [left, top, right, bottom].map(Math.round))(row.getBoundingClientRect())}; }"""


def test_the_first_answer_grows_out_of_the_dots_and_no_other_row_does(room_ui):
    """His words' first answer opens from the dots' own box, its words whole in it from the first frame, while his message
    rides up with it. Another work's answer that comes first, the same row delivered again, and an answer a reconnect finds
    in history stand at once, as ever."""
    history = {1: [*rw.reading(6), rw.owner("And the appendix?", "cm-last", 1)]}
    working = [rw.activity("t-other", kind="direct_chat", client_message_id="cm-other"), rw.activity("t-asked", kind="direct_chat", client_message_id="cm-last")]
    transport = Transport(room_ui["page"], history=history, activities=working)
    page = rw.open_app(room_ui, transport, theme="light", viewport={"width": 1280, "height": 800})
    typing = page.locator("#typing-indicator")
    typing.wait_for(state="visible", timeout=10_000)
    page.evaluate(HOLD)

    def answer(task, text, minute=5, **extra):
        transport.send({"type": "chat", "chat_id": 1, "task_id": task, "markdown": True, "row_address": f"row:1@{minute}#{task}", **rw.assistant(text, minute), **extra})
        page.get_by_text(text.split(".")[0]).last.wait_for()
        rw.settle_frames(page)
        return page.evaluate("window.__opened.length")

    opened = {"another work first": answer("t-other", "The other one is ready.", 4)}
    transport.drop("t-other")
    transport.refresh()
    assert typing.is_visible(), "the dots go on under his words"
    before = page.evaluate(SEEN)
    long = "The appendix holds. " + "It names every table and each of them is read. " * 12
    opened["his own"] = answer("t-asked", long)
    along = page.evaluate(ALONG)
    page.evaluate("() => { window.__held.splice(0).forEach((track) => track.play()); }")
    page.wait_for_function("() => !document.querySelector('.typing-picture') && ![...document.querySelectorAll('#chat-messages > *')].some((row) => row.style.overflow || row.getAnimations().length)")
    after = page.evaluate(SEEN)
    answer("t-asked", long)
    opened["delivered again"] = page.evaluate("window.__opened.length")
    # He asks again, the connection goes, and the answer is found in history.
    transport.activities = [rw.activity("t-next", kind="direct_chat", client_message_id="cm-next")]
    transport.send({"type": "chat", "chat_id": 1, "row_address": "row:1@6#next", **rw.owner("Is that all?", "cm-next", 6)})
    transport.refresh()
    typing.wait_for(state="visible")
    transport.history = {1: [*history[1], {**rw.assistant(long, 5), "task_id": "t-asked"}, rw.owner("Is that all?", "cm-next", 6),
                             {**rw.assistant("That is all there is.", 7), "task_id": "t-next"}]}
    transport.await_reconnect(transport.disconnect())
    page.get_by_text("That is all there is").last.wait_for()
    transport.refresh()
    opened["found by a reconnect"] = page.evaluate("window.__opened.length")
    # Once more, and a wheel takes the feed as it comes: everything stands where it is, at once.
    transport.activities = [rw.activity("t-more", kind="direct_chat", client_message_id="cm-more")]
    transport.send({"type": "chat", "chat_id": 1, "row_address": "row:1@8#more", **rw.owner("And the index?", "cm-more", 8)})
    transport.refresh()
    typing.wait_for(state="visible")
    page.evaluate("window.__held.splice(0)")
    opened["and one more"] = answer("t-more", "The index " + "is read as well " * 40, 9)
    riding = """() => ({growing: document.querySelectorAll('[data-growing]').length, pictures: document.querySelectorAll('.typing-picture').length,
        tracks: window.__held.filter((track) => track.playState !== 'idle').length})"""
    held = page.evaluate(riding)
    page.mouse.move(700, 300)
    page.mouse.wheel(0, -30)
    page.wait_for_function("() => !document.querySelector('[data-growing]')")
    hand = page.evaluate(riding)
    seen = {"opened": opened, "before": before, "along": along, "after": after, "held": held, "a hand": hand}
    rw.evidence("status-marks-answer-grows", seen)
    assert opened == {"another work first": 0, "his own": 1, "delivered again": 1, "found by a reconnect": 1, "and one more": 2}, seen
    assert held["growing"] == 1 and held["tracks"] > 2 and hand == {"growing": 0, "pictures": 0, "tracks": 0}, ("a hand on the feed ends it", seen)
    start, middle, end = along["start"], along["middle"], along["end"]
    near = lambda one, other, by=1: all(abs(a - b) <= by for a, b in zip(one, other))  # noqa: E731
    assert near(start["open"], before["dots"]) and near(start["asked"], before["asked"]), ("the first frame is the last one before it", seen)
    assert start["dots"] is None and start["open"] != middle["open"] != along["box"], seen
    assert near(middle["asked"][1::2], [y + middle["open"][1] - start["open"][1] for y in start["asked"][1::2]], 3), ("his message rides with its edge", seen)
    assert near(end["asked"], after["asked"]) and end["words"][:2] == start["words"][:2] == middle["words"][:2], ("its words never wrap anew", seen)
    # At its end the box is open past the row's own edge, by what the shadow takes there.
    assert abs(end["words"][2] - middle["words"][2] - 32) <= 3 and abs(start["words"][2] - middle["words"][2]) <= 3, ("they stand in their places in it", seen)
    assert len({(frame["top"], frame["range"]) for frame in (start, middle, end, after)}) == 1, ("the feed stands still under it", seen)
