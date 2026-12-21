"""A work's proven repeat on Standard, on a card of the real page: the walk and its data, not a test.

The one collected test that runs it, ``test_a_proven_repeat_on_standard_is_one_short_mark_at_the_work_and_a_routine_receipt_is_not``,
lives in ``tests/test_card_model_browser.py``, which owns the shared stand and the real-server fixture; this module is a fixture
module in the same sense as ``tests/_card_model_stand.py`` (docs/development/02-naming-and-boundaries.md).

A routine tier substitution is the sheet's receipt and Details' `Processing` row, never a word on the card. Only a repeat
the server proved (a strict `standard_retry: true`) says itself on the face, as one flat status word in the card's facts
row, live, after the work and after a reload; Details' `Retry` row says what it means; a direct reply that leaves no card
carries it as a quiet note by the reply, whether its own row stated it or the host said it later, of that reply's exact
task and attempt, by its Done or by a late outcome (never of a neighbouring attempt, never guessed for a reply that names
none). Nothing about the phase, the offers or the card's place changes.

The real page with ``/api/state``, the chat history, the catalog and the writes answered by the card tests' shared stand
(``tests/_card_model_stand.py``: the published shapes, CLIENT_CONTRACT §5 and §9); the websocket frames a live page
would receive are emitted into the page's own socket object (the host-generated wire: the real provider-timed replay is
``test_chat_model_wire_browser.py``'s). Both widths of the owner's panes and a phone, both themes; nothing wider than
the screen; no uncaught error.
"""
from __future__ import annotations

import pathlib
import re

from tests._card_model_stand import Stand, _open, _serve, _show
from tests._work_projection_shared import work_fields

WORDS = "Retried on Standard"
FAST = {"requested": "fast", "submitted": "standard", "observed": "standard"}
CALL = "asked Fast · sent Standard · served Standard"
CLEAN = {"requested": "fast", "submitted": "fast", "observed": "fast"}  # a call that went out and came back as asked
SOLVED = {"source": "usable_solve_response", "used_model": "z-ai/glm-5.3", "used_local": False}
STANDARD = {"requested": "standard", "submitted": "standard", "observed": "standard"}


def _says_the_repeat(rows: list) -> bool:
    """Details' one `Retry` row, read by what it says (a call of the work ran again on Standard) and never by its words; it
    does not speak of the last call's receipt, whose own row is `Processing`."""
    return len(rows) == 1 and bool(re.search(r"\bcall\b", rows[0])) and "Standard" in rows[0] and not re.search(r"\b(?:asked|sent|served)\b", rows[0])


# A row far from the view sleeps (chat_row_sleep.js: content-visibility: auto): the browser renders no text of it, so its
# `innerText` is empty while its DOM is whole. What a card or a reply says is read from the DOM, never from what is rendered.
_PROBE = """() => {
    const flat = (words) => words.replace(/\\s+/g, ' ').trim();
    const text = (node) => (node ? flat(node.innerText) || flat(node.textContent) : null);
    // An ink as it is where the word stands: a card is in Ouroboros's voice, whose secondary ink is not the room's (style.css).
    const inkIn = (host, token) => {
        const probe = document.createElement('span');
        host.append(probe);
        probe.style.color = `var(${token})`;
        const color = getComputedStyle(probe).color;
        probe.remove();
        return color;
    };
    const cards = {};
    for (const card of document.querySelectorAll('.chat-live-card[data-task-id]')) {
        const box = card.getBoundingClientRect();
        const marks = [...card.querySelectorAll('.chat-live-meta-retried')];
        const mark = marks[0] || null;
        const where = mark ? mark.getBoundingClientRect() : null;
        const facts = card.querySelector('[data-live-facts]');
        const style = mark ? getComputedStyle(mark) : null;
        cards[card.dataset.taskId] = {
            marks: marks.length, mark: text(mark),
            ink: mark ? { color: style.color, secondary: inkIn(mark.parentElement, '--text-secondary'), warn: inkIn(mark.parentElement, '--status-warn-fg'),
                weight: style.fontWeight, tag: mark.tagName,
                pressable: Boolean(mark.closest('button, a, [role="button"]')) } : null,
            inside: !mark || (where.left >= box.left - 0.5 && where.right <= box.right + 0.5),
            meta: text(card.querySelector('[data-live-meta]')), model: text(card.querySelector('[data-live-model]')),
            finished: card.dataset.finished || '', phase: (card.querySelector('[data-live-phase]')?.textContent || '').trim(),
            facts: facts ? facts.textContent.replace(/\\s+/g, ' ').trim() : '',
            factRows: [...card.querySelectorAll('[data-live-facts] .chat-live-fact')]
                .map((row) => [row.querySelector('dt')?.textContent.trim(), row.querySelector('dd')?.textContent.replace(/\\s+/g, ' ').trim()]),
            retryRows: [...card.querySelectorAll('[data-live-facts] .chat-live-fact')]
                .filter((row) => row.querySelector('dt')?.textContent.trim() === 'Retry')
                .map((row) => row.querySelector('dd').textContent.trim()),
            stop: Boolean(card.querySelector('[data-cancel-run]')), resume: Boolean(card.querySelector('[data-resume-run]')),
            secondary: text(card.querySelector('[data-live-phase-secondary]')), cardModel: Boolean(card.querySelector('.card-model')),
            over: [...card.querySelectorAll('[data-live-meta], [data-live-meta] *')]
                .filter((node) => node.getClientRects().length && node.getBoundingClientRect().right > box.right + 0.5).map((node) => node.className),
        };
    }
    return { cards, wide: document.documentElement.scrollWidth - innerWidth,
        notes: [...document.querySelectorAll('.msg-retried')].map((node) => ({ text: node.textContent.trim(),
            reply: flat(node.closest('.chat-bubble')?.textContent || '').slice(0, 48),
            inside: node.getBoundingClientRect().right <= innerWidth + 0.5 })),
        replies: [...document.querySelectorAll('.chat-bubble.assistant:not(.progress)')].map((bubble) => ({
            words: flat(bubble.querySelector('.message')?.textContent || '').slice(0, 80),
            task: bubble.dataset.taskId || '', attempt: bubble.dataset.taskAttempt ?? null,
            notes: [...bubble.querySelectorAll('.msg-retried')].map((note) => note.textContent.trim()) })) };
}"""

_EMIT = "(frames) => { for (const [type, body] of frames) window.__ouroWs.emit(type, body); }"
# A reply is on the page; a reply carries a note of its own (found by the words it starts with, never by any note on the page).
_REPLY_IN = """(words) => [...document.querySelectorAll('.chat-bubble.assistant:not(.progress)')]
    .some((bubble) => bubble.textContent.includes(words))"""
_NOTE_ON = """(words) => [...document.querySelectorAll('.chat-bubble.assistant:not(.progress)')]
    .some((bubble) => bubble.textContent.includes(words) && bubble.querySelector('.msg-retried'))"""
# A cold open draws its rows as the history arrives. It is settled once the finished cards hold their endings, the live card has
# the proof the server's body gives it, and the replies the assertions name are drawn: read then, never after a fixed wait.
_COLD = """(words) => ['t-hist-retry', 't-hist-plain'].every((id) => document.querySelector(`.chat-live-card[data-task-id="${id}"]`)?.dataset.finished === '1')
    && Boolean(document.querySelector('.chat-live-card[data-task-id="t-follow"] .chat-live-meta-retried'))
    && words.every((text) => [...document.querySelectorAll('.chat-bubble.assistant:not(.progress)')].some((bubble) => bubble.textContent.includes(text)))"""
_COLD_REPLIES = ["Here is the answer.", "Own proof, numbered.", "Quick question: the finished answer.", "Twin of a late outcome."]
# The card of a task is on the page and shows the mark (`on`) or is drawn without it.
_MARK_OF = """([task, on]) => {
    const card = document.querySelector(`.chat-live-card[data-task-id="${task}"]`);
    return Boolean(card) && Boolean(card.querySelector('.chat-live-meta-retried')) === on;
}"""


def _reply(task: str, words: str, attempt: int | None, at: str, execution: dict | None = None) -> list:
    """A direct reply as the host sends it once it names its attempt (an ordinal of 0 included); `None`: today's wire, which
    names none. Its end is a typed terminal fact, so the page re-reads the history that holds the row the host stored."""
    frame = {"type": "chat", "chat_id": 1, "task_id": task, "role": "assistant", "content": words, "ts": at,
             "task_terminal_status": "completed", "model_execution": dict(execution or SOLVED)}
    if attempt is not None:
        frame["task_attempt"] = attempt
    return ["chat", frame]


def _stored(frame: dict) -> dict:
    """The row the host keeps of a reply when it sends it: what the frame said then (a repeat heard later is not in it)."""
    return {**{key: frame[key] for key in ("task_id", "chat_id", "role", "ts", "task_terminal_status", "model_execution", "task_attempt")
               if key in frame}, "text": frame["content"], "content": frame["content"]}


def _done(task: str, attempt: int, retried: bool, at: str) -> list:
    """The Done of an attempt: the host names its physical owner, and folds in a repeat it heard while the attempt ran."""
    return ["log", {"type": "log", "chat_id": 1, "data": {"type": "task_done", "task_id": task, "status": "completed", "ts": at,
                                                           "execution_owner": {"task_id": task, "task_attempt": attempt},
                                                           "model_execution": {**SOLVED, "processing": dict(FAST), **({"standard_retry": True} if retried else {})}}}]


def _late(task: str, attempt: int, at: str, *, fact=True) -> list:
    """What a repeat heard after the attempt ended pushes: the task's current outcome, adding only the repeat."""
    return ["log", {"type": "log", "chat_id": 1, "data": {"type": "task_outcome_updated", "ts": at, "chat_id": 1, "task_id": task,
                                                           "task_attempt": attempt,
                                                           "current_outcome": {"task_id": task, "status": "completed", "task_attempt": attempt,
                                                                               "revision": at, "model_execution": {"standard_retry": fact}}}}]


def _notes_of(seen: dict, words: str) -> list:
    """The notes of the one reply that starts with `words`."""
    found = [reply for reply in seen["replies"] if reply["words"].startswith(words)]
    assert len(found) == 1, (words, [reply["words"] for reply in seen["replies"]])
    return found[0]["notes"]


def _processing(**extra) -> dict:
    """A running work's published tier fact. It names the physical attempt it is of (0 is one) whether or not it proves a repeat."""
    return {"choice": "fast", "source": "owner", "last": dict(FAST), "task_attempt": 0, **extra}


def _ended(task: str, name: str, execution: dict, *, card: bool = True, at: str = "2026-12-10T09:00:00Z") -> list:
    """What a reload reads of a finished turn: its progress and answer rows, each carrying the retained ending."""
    terminal = {"status": "completed", "phase": "done", "ts": at, "provenance": "canonical_task_result_after_finalization",
                "task_attempt": 1, "model_execution": execution}
    answer = {"task_id": task, "chat_id": 1, "role": "assistant", "text": f"{name}: the finished answer.",
              "content": f"{name}: the finished answer.", "ts": at, "model_execution": execution, "historical_terminal": terminal}
    work = {"task_id": task, "chat_id": 1, "role": "assistant", "is_progress": True, "narration": True,
            "text": f"{name}: reading what is there.", "content": f"{name}: reading what is there.",
            "suggested_name": name, "ts": at, "historical_terminal": terminal}
    return [work, answer] if card else [answer]


# A paused root as the server publishes it when only its own member state speaks (works[].members.states[task]): no lead, no
# processing fact, no `model` control, and the offers a paused work has (Resume, Stop). The projection of a paused row reads its
# pause fence from the drive, which this stand has not, so the work is stated here whole, in the published shape.
PAUSED = "t-paused"
PAUSED_MEMBER = {"activity": "paused", "transition": "none", "call": "", "release": "self", "live": False, "confirmed": True, "turn": [],
                 "because": [], "tails": [], "mark": "pause", "task_attempt": 1, "standard_retry": True}


def _paused_root(stand: Stand) -> None:
    stand.census["active_chat_activities"].append({"activity_id": PAUSED, "kind": "managed_task", "chat_id": 1, "phase": "budget_paused",
                                                   "pause_cause": "owner", "can_resume": True, "cancelable": True, "task_name": "Rebuild the index"})
    stand.census["works"].append({
        "work_id": PAUSED, "room": 1, "name": "Rebuild the index", "kind": "task", "project_id": "", "episode": {"task_id": PAUSED, "live": False},
        "activity": "paused", "transition": "none", "call": "", "because": [], "tails": [], "turn": [], "release": "self",
        "members": {"ids": [PAUSED], "states": {PAUSED: dict(PAUSED_MEMBER)}}, "since": 0, "confirmed": True, "mark": "pause", "live": False,
        "controls": [{"action": "resume", "target": PAUSED}, {"action": "stop", "target": PAUSED, "scope": "cascade"}]})
    for key, room in stand.census.get("rooms", {}).items():
        if str(key) == "1" and isinstance(room.get("works"), list):
            room["works"].append(PAUSED)
    stand.history.append({"task_id": PAUSED, "chat_id": 1, "role": "assistant", "is_progress": True, "narration": True,
                          "content": "Rebuild the index: reading what is there.", "text": "Rebuild the index: reading what is there.",
                          "suggested_name": "Rebuild the index", "ts": "2026-11-11T02:01:00Z"})


def _stand() -> Stand:
    stand = Stand()
    _paused_root(stand)
    stand.processing = {
        # a proven repeat: the provider refused the asked tier, the call went again on Standard; the fact names its own
        # executor attempt (0 is one), as the queue's ordinal of the census row never does
        "t-follow": _processing(standard_retry=True),
        # routine substitutions and receipts: the sheet's and Details' business, never a word on the card
        "t-own": _processing(),
        "t-queued": {"choice": "", "source": "", "last": {"requested": "ultrafast", "submitted": "ultrafast", "observed": "fast",
                                                          "reason": "provider_mode_changed"}},  # not started: no attempt to name
        "t-fallback": _processing(choice="", source="", last={"requested": "fast", "submitted": None, "observed": "unknown",
                                                              "reason": "processing_not_submitted"}),
        "t-plain": _processing(standard_retry="true"),  # not strict true
    }
    ended = [("t-hist-retry", "Weekly numbers", {**SOLVED, "standard_retry": True, "processing": dict(FAST)}, True),
             ("t-hist-plain", "Vendor list", {**SOLVED, "processing": dict(FAST)}, True),
             ("t-bare-retry", "Quick question", {**SOLVED, "standard_retry": True}, False),
             ("t-bare-plain", "Another question", dict(SOLVED), False)]
    for n, (task, name, execution, card) in enumerate(ended):
        stand.history.extend(_ended(task, name, execution, card=card, at=f"2026-12-10T09:{10 + n}:00Z"))
    return stand


def _paused_fact(seen: dict) -> dict:
    """The paused root's card, read for what its own member state says and the offers it has; nothing of a model."""
    card = seen["cards"][PAUSED]
    assert (card["marks"], card["mark"]) == (1, WORDS) and card["meta"].count(WORDS) == 1, card
    assert not card["cardModel"] and not re.search(r"asked|sent|served", card["model"] or ""), ("no model control or receipt from a member", card)
    assert card["resume"] and card["stop"] and card["finished"] != "1", ("a paused work keeps its Resume and its Stop", card)
    return card


def _theme(page, theme: str) -> None:
    page.evaluate("(t) => window.ouroTheme.set(t)", theme)
    page.wait_for_function("(t) => document.documentElement.dataset.theme === t", arg=theme)
    page.wait_for_timeout(180)


def _details(page, task: str) -> None:
    card = f'.chat-live-card[data-task-id="{task}"]'
    if page.evaluate("(sel) => document.querySelector(sel)?.dataset.expanded === '1'", card):
        return
    page.locator(f"{card} > .chat-live-summary-button [data-live-disclosure]").click()
    page.wait_for_selector(f'{card}[data-expanded="1"] .chat-live-facts')


def _walk(page, url: str, shots: pathlib.Path, tag: str, transcript: int | None) -> None:
    stand = _stand()
    page.unroute_all()
    _serve(page, stand)
    _open(page, url, tag, transcript)
    assert page.evaluate("() => import('/static/modules/standard_retry.js').then((m) => typeof m.saysStandardRetry)") == "function", \
        "the page under test is this change's"

    def read() -> dict:
        return page.evaluate(_PROBE)

    def held(seen: dict, *, what: str = "") -> None:
        assert seen["wide"] <= 0, (tag, what, seen["wide"])
        assert not any(card["over"] for card in seen["cards"].values()), (tag, what, {k: v["over"] for k, v in seen["cards"].items() if v["over"]})
        assert all(card["inside"] for card in seen["cards"].values()), (tag, what, seen["cards"])
        assert all(note["inside"] for note in seen["notes"]), (tag, what, seen["notes"])

    def shoot(name: str) -> None:
        for theme in ("dark", "light"):
            _theme(page, theme)
            page.screenshot(path=str(shots / f"{tag}-{name}-{theme}.png"), animations="disabled")
        _theme(page, "dark")

    # 1. Live: the one proven repeat says itself in the facts row, beside the model; every routine receipt stays quiet,
    #    and a `standard_retry` that is not strict `true` is no proof.
    seen = read()
    cards = seen["cards"]
    held(seen, what="live")
    assert (cards["t-follow"]["marks"], cards["t-follow"]["mark"]) == (1, WORDS), cards["t-follow"]
    assert _says_the_repeat(cards["t-follow"]["retryRows"]), cards["t-follow"]
    assert "gpt-6-astra" in cards["t-follow"]["model"] and not re.search(r"asked|sent|served|Retried", cards["t-follow"]["model"]), \
        ("the model slot carries neither the receipt nor the mark", cards["t-follow"])
    assert cards["t-follow"]["meta"].count(WORDS) == 1, cards["t-follow"]
    ink = cards["t-follow"]["ink"]
    assert ink["color"] == ink["secondary"] != ink["warn"] and ink["weight"] == "500", ink  # a flat status word, not amber
    assert ink["tag"] == "SPAN" and ink["pressable"] is False, ink
    for task in ("t-own", "t-queued", "t-fallback", "t-plain", "t-old"):
        assert cards[task]["marks"] == 0 and not cards[task]["retryRows"] and WORDS not in (cards[task]["meta"] or ""), (task, cards[task])
        assert not re.search(r"asked|sent as|served", cards[task]["model"] or ""), (task, cards[task])
    assert "Retry" not in cards["t-plain"]["facts"], cards["t-plain"]
    for task in ("t-own", "t-fallback"):  # the routine receipts are Details' `Processing` row
        assert "last call" in cards[task]["facts"], (task, cards[task]["facts"])
    assert f"last call: {CALL}" in cards["t-own"]["facts"] and f"last call: {CALL}" in cards["t-follow"]["facts"], cards["t-own"]
    # No retry effect on the phase, the offers or the card's place: the repeat reads as the same work without it.
    assert (cards["t-follow"]["phase"], cards["t-follow"]["stop"], cards["t-follow"]["finished"]) == \
        (cards["t-own"]["phase"], cards["t-own"]["stop"], cards["t-own"]["finished"]), (cards["t-follow"], cards["t-own"])
    _show(page, "t-follow")
    shoot("1-live")

    # 1b. A paused root told by its own member state alone (cold: nothing was heard for it): the same short word, no lead,
    #     processing or model control behind it, and the offers a paused work has, Resume and Stop, where they were.
    _paused_fact(seen)
    _show(page, PAUSED)
    shoot("1b-paused-root")

    # 2. Details: what the word means, and the whole receipt of the last call (kept whether or not it was a repeat).
    _details(page, "t-follow")
    _details(page, "t-own")
    seen = read()
    assert _says_the_repeat(seen["cards"]["t-follow"]["retryRows"]) and not seen["cards"]["t-own"]["retryRows"], seen["cards"]
    held(seen, what="details")
    _show(page, "t-follow")
    shoot("2-details")

    # 3. A later body of the same attempt that does not repeat it takes nothing back, and Details tell the repeat apart from
    #    the last call: this body's newest call went out and came back as asked, and one call of the work still ran again.
    stand.processing["t-follow"] = _processing(last=CLEAN)
    page.wait_for_function("""() => document.querySelector('.chat-live-card[data-task-id="t-follow"] [data-live-facts]')
        ?.textContent.includes('served Fast')""", timeout=30_000)
    seen = read()
    follow = seen["cards"]["t-follow"]
    assert follow["marks"] == 1 and _says_the_repeat(follow["retryRows"]), follow
    assert "last call: asked Fast · sent Fast · served Fast" in follow["facts"], "the newest receipt is the one Details hold"
    stand.processing["t-follow"] = _processing(standard_retry=True)  # as the server's next bodies say it while the work runs

    # 3b. One ordinary send on Standard (asked, sent and served Standard) is no repeat: no receipt on the face, no Retry
    #     row, and the whole last receipt in Details.
    stand.processing["t-own"] = _processing(choice="", source="", last=STANDARD)
    page.wait_for_function("""() => document.querySelector('.chat-live-card[data-task-id="t-own"] [data-live-facts]')
        ?.textContent.includes('asked Standard')""", timeout=30_000)
    seen = read()
    own = seen["cards"]["t-own"]
    held(seen, what="ordinary standard")
    assert "last call: asked Standard · sent Standard · served Standard" in own["facts"], own["facts"]
    assert (own["marks"], own["retryRows"]) == (0, []) and WORDS not in (own["meta"] or ""), own
    assert not re.search(r"asked|sent|served|Retried", f"{own['meta']} {own['model']}"), ("no receipt on the face", own)

    # 3c. A work's next attempt is a new fact: a repeat proven for attempt 0 stands on attempt 0 only. The body that names
    #     attempt 1 without it retires the mark and its Retry row, though no start frame was heard, and moves nothing else.
    stand.processing["t-own"] = _processing(standard_retry=True)
    page.wait_for_function(_MARK_OF, arg=["t-own", True], timeout=30_000)
    held(read(), what="a repeat of attempt 0")
    stand.processing["t-own"] = _processing(task_attempt=1)
    page.wait_for_function(_MARK_OF, arg=["t-own", False], timeout=30_000)
    seen = read()
    own = seen["cards"]["t-own"]
    held(seen, what="attempt 1")
    assert (own["marks"], own["retryRows"]) == (0, []) and WORDS not in (own["meta"] or ""), own
    assert f"last call: {CALL}" in own["facts"], ("the receipt is Details' own, mark or none", own)
    stand.processing["t-own"] = _processing()

    # 4. The turn's end as a live page receives it: a fast Done that says the repeat, a routine one, and a late outcome that
    #    adds only the repeat (never replacing the model or the receipt). Direct replies that leave no card are 4b's.
    page.evaluate(_EMIT, [
        ["chat", {"type": "chat", "chat_id": 1, "task_id": "f-retry", "role": "assistant", "is_progress": True, "content": "Working on it"}],
        ["log", {"type": "log", "chat_id": 1, "data": {"type": "task_done", "task_id": "f-retry", "status": "completed", "task_attempt": 1,
                                                       "ts": "2026-12-11T10:00:00Z", "model_execution": {**SOLVED, "standard_retry": True, "processing": FAST}}}],
        ["chat", {"type": "chat", "chat_id": 1, "task_id": "f-plain", "role": "assistant", "is_progress": True, "content": "Working on it"}],
        ["log", {"type": "log", "chat_id": 1, "data": {"type": "task_done", "task_id": "f-plain", "status": "completed", "task_attempt": 1,
                                                       "ts": "2026-12-11T10:00:00Z", "model_execution": {**SOLVED, "processing": FAST}}}],
    ])
    page.wait_for_function("""() => document.querySelector('.chat-live-card[data-task-id="f-retry"]')?.dataset.finished === '1'
        && document.querySelector('.chat-live-card[data-task-id="f-plain"]')?.dataset.finished === '1'""", timeout=15_000)
    seen = read()
    cards = seen["cards"]
    held(seen, what="fast done")
    assert (cards["f-retry"]["marks"], cards["f-retry"]["phase"]) == (1, "Done") and _says_the_repeat(cards["f-retry"]["retryRows"]), cards["f-retry"]
    assert f"Last call: {CALL}" in cards["f-retry"]["facts"], "a repeat keeps its whole receipt"
    assert cards["f-plain"]["marks"] == 0 and f"Last call: {CALL}" in cards["f-plain"]["facts"] and not cards["f-plain"]["retryRows"], cards["f-plain"]
    assert _notes_of(seen, "Quick question") == [WORDS] and _notes_of(seen, "Another question") == [], "the history's replies keep theirs"
    apart = lambda rows: [row for row in rows if row[0] != "Retry"]  # noqa: E731 - every fact but the one the repeat adds
    before = apart(cards["f-plain"]["factRows"]), cards["f-plain"]["model"] or ""
    page.evaluate(_EMIT, [["log", {"type": "log", "chat_id": 1, "data": {"type": "task_outcome_updated", "task_id": "f-plain", "task_attempt": 1,
        "current_outcome": {"task_id": "f-plain", "status": "completed", "task_attempt": 1, "outcome_attempt": 1,
                            "revision": "2026-12-11T10:00:30Z", "model_execution": {"standard_retry": True}}}}]])
    page.wait_for_function("""() => document.querySelector('.chat-live-card[data-task-id="f-plain"] .chat-live-meta-retried')""", timeout=15_000)
    seen = read()
    late = seen["cards"]["f-plain"]
    held(seen, what="late outcome")
    assert late["marks"] == 1 and _says_the_repeat(late["retryRows"]), late
    assert (apart(late["factRows"]), late["model"] or "") == before, \
        ("a sparse late update changes neither the model nor the receipt, nor any other fact", before, late)
    assert seen["cards"]["f-retry"]["marks"] == 1 and all(len(reply["notes"]) <= 1 for reply in seen["replies"]), \
        "one mark per attempt and no doubled note"
    _show(page, "f-retry")
    shoot("3-ended")

    # 4a. The answer is delivered while the work's post-task synthesis still runs: the card is Done · Finalizing… and keeps
    #     its Stop. A repeat the host proves later for the same attempt adds the word and nothing else: the card is not ended,
    #     the phase, the secondary word and the Stop stay.
    open_end = {"status": "completed", "root_phase_checkpoint": {"post_task_synthesis": "running"}}
    # task_done triggers a fresh census. Omitting this open task there and returning a 404 for its detail would
    # correctly withdraw Stop, independently of the late frame. Only that frame supplies the proof under test.
    activity = {"activity_id": "f-final", "kind": "managed_task", "chat_id": 1, "phase": "finalizing",
                "cancelable": True, **open_end}
    stand.census["active_chat_activities"].append(activity)
    stand.census["works"].extend(work_fields([activity], {"f-final": {"task_attempt": 1}})["works"])
    stand.census["rooms"]["1"]["works"].append("f-final")
    page.route("**/api/tasks/f-final", lambda route: route.fulfill(json={"task_id": "f-final", "task_attempt": 1, **open_end}))
    page.evaluate(_EMIT, [
        ["chat", {"type": "chat", "chat_id": 1, "task_id": "f-final", "role": "assistant", "is_progress": True, "content": "Working on it",
                  "cancelable": True}],
        ["log", {"type": "log", "chat_id": 1, "data": {"type": "task_started", "task_id": "f-final", "task_attempt": 1}}],
        ["log", {"type": "log", "chat_id": 1, "data": {"type": "task_done", "task_id": "f-final", "task_attempt": 1,
                                                       "ts": "2026-12-11T10:00:00Z", **open_end}}],
        ["chat", {"type": "chat", "chat_id": 1, "task_id": "f-final", "role": "assistant", "content": "The answer, still being finalized.",
                  "task_attempt": 1, "ts": "2026-12-11T10:00:01Z", "task_phase": "finalizing"}],
    ])
    page.wait_for_function("""() => document.querySelector('.chat-live-card[data-task-id="f-final"] [data-live-phase-secondary]')
        ?.textContent.includes('Finalizing')""", timeout=15_000)
    seen = read()
    held(seen, what="finalizing")
    final = seen["cards"]["f-final"]
    shape = lambda card: (card["finished"], card["phase"], card["secondary"], card["stop"])  # noqa: E731
    assert shape(final) == ("0", "Done", "Finalizing…", True) and final["marks"] == 0, ("the answer is in, the work is open", final)
    page.evaluate(_EMIT, [["log", {"type": "log", "chat_id": 1, "data": {"type": "task_outcome_updated", "task_id": "f-final", "task_attempt": 1,
        "current_outcome": {**open_end, "task_id": "f-final", "task_attempt": 1, "revision": "2026-12-11T10:00:30Z",
                            "model_execution": {"standard_retry": True}}}}]])
    page.wait_for_function(_MARK_OF, arg=["f-final", True], timeout=15_000)
    page.wait_for_timeout(300)
    seen = read()
    held(seen, what="finalizing, proven")
    final = seen["cards"]["f-final"]
    assert (final["marks"], final["mark"]) == (1, WORDS) and final["meta"].count(WORDS) == 1, final
    assert shape(final) == ("0", "Done", "Finalizing…", True), ("a late proof ends nothing and takes no offer away", final)
    _show(page, "f-final")
    shoot("3d-finalizing")
    final = read()["cards"]["f-final"]
    assert shape(final) == ("0", "Done", "Finalizing…", True) and final["marks"] == 1, final

    # 4b. A bare reply (no card) takes a repeat the host says after it, by the reply's own attempt: by the Done that folded
    #     what the attempt heard while it ran, and by a late outcome of an attempt that had ended; an ordinal of 0 is one.
    #     Each reply's row was stored when it was sent (the stand's history holds it for the re-read the end brings). A reply
    #     whose own row says the repeat and names no attempt (the wire as it is today) says it by itself, and a row that
    #     does not say it strictly (`false`) says nothing.
    def send(task: str, words: str, attempt: int | None, at: str, execution: dict | None = None) -> list:
        frame = _reply(task, words, attempt, at, execution)
        stand.history.append(_stored(frame[1]))
        return frame

    page.evaluate(_EMIT, [
        send("b-own", "Own proof, numbered.", 0, "2026-12-11T10:01:00Z", {**SOLVED, "standard_retry": True}),
        send("b-done", "Answer before its Done.", 0, "2026-12-11T10:01:01Z"),
        send("b-late", "Answer before a late outcome.", 0, "2026-12-11T10:01:02Z"),
        send("b-two", "First attempt reply.", 0, "2026-12-11T10:01:04Z"),
        send("b-two", "Second attempt reply.", 1, "2026-12-11T10:01:05Z"),
        send("b-nameless", "Answer that names no attempt.", None, "2026-12-11T10:01:06Z"),
        send("r-retry", "Here is the answer.", None, "2026-12-11T10:01:07Z", {**SOLVED, "standard_retry": True}),
        send("r-plain", "And an ordinary one.", None, "2026-12-11T10:01:08Z", {**SOLVED, "standard_retry": False}),
    ])
    page.wait_for_function(_REPLY_IN, arg="And an ordinary one.", timeout=15_000)
    page.wait_for_function(_NOTE_ON, arg="Own proof, numbered.", timeout=15_000)
    page.wait_for_function(_NOTE_ON, arg="Here is the answer.", timeout=15_000)
    seen = read()
    held(seen, what="bare replies")
    assert _notes_of(seen, "Own proof, numbered.") == [WORDS], "a reply's own row says it at once"
    assert _notes_of(seen, "Here is the answer.") == [WORDS], "and so does a row that names no attempt"
    for words in ("Answer before its Done.", "Answer before a late outcome.", "First attempt reply.", "Second attempt reply.",
                  "Answer that names no attempt.", "And an ordinary one."):
        assert _notes_of(seen, words) == [], (words, seen["replies"])
    attempts = {reply["words"].rstrip("."): reply["attempt"] for reply in seen["replies"] if reply["task"].startswith(("b-", "r-"))}
    assert attempts == {"Own proof, numbered": "0", "Answer before its Done": "0", "Answer before a late outcome": "0",
                        "First attempt reply": "0", "Second attempt reply": "1",
                        "Answer that names no attempt": None, "Here is the answer": None, "And an ordinary one": None}, \
        ("the first attempt's ordinal 0 is kept, and none is made up for a reply that names none", attempts)
    assert not [task for task in seen["cards"] if task.startswith(("b-", "r-"))], "a bare turn shows no card, for the fact or otherwise"

    page.evaluate(_EMIT, [  # the first carrier: each Done names its owner, and one folds in the repeat it heard while it ran
        _done("b-done", 0, True, "2026-12-11T10:02:00Z"), _done("b-late", 0, False, "2026-12-11T10:02:01Z"),
        _done("b-two", 0, False, "2026-12-11T10:02:03Z"), _done("b-two", 1, False, "2026-12-11T10:02:04Z"),
        _done("b-nameless", 0, True, "2026-12-11T10:02:05Z"), _done("r-retry", 0, True, "2026-12-11T10:02:06Z"),
    ])
    page.wait_for_function(_NOTE_ON, arg="Answer before its Done.", timeout=15_000)
    page.wait_for_timeout(300)
    seen = read()
    held(seen, what="bare done")
    assert _notes_of(seen, "Answer before its Done.") == [WORDS], seen["replies"]
    for words in ("Answer before a late outcome.", "First attempt reply.", "Second attempt reply."):
        assert _notes_of(seen, words) == [], (words, seen["replies"])
    assert _notes_of(seen, "Answer that names no attempt.") == [], "no ordinal on the reply: the proof is nobody's, nothing is guessed"
    assert _notes_of(seen, "Here is the answer.") == [WORDS], "its own row and the host's word say it as one note"

    page.evaluate(_EMIT, [  # the second: a repeat heard after the end, by exact task and attempt, strict true; one heard
        _late("b-nameless", 0, "2026-12-11T10:03:03Z"),  # for a reply that names no attempt is nobody's
        _late("b-two", 0, "2026-12-11T10:03:04Z"),       # attempt 0 of a task that ran twice
        _late("b-late", 0, "2026-12-11T10:03:05Z"),
        _late("b-done", 0, "2026-12-11T10:03:06Z"),      # and what a Done already said, said again, is still one note
    ])
    page.wait_for_function(_NOTE_ON, arg="Answer before a late outcome.", timeout=15_000)
    page.wait_for_function(_NOTE_ON, arg="First attempt reply.", timeout=15_000)
    page.wait_for_timeout(300)
    seen = read()
    held(seen, what="bare late")
    assert _notes_of(seen, "Answer before a late outcome.") == [WORDS], seen["replies"]
    assert _notes_of(seen, "First attempt reply.") == [WORDS], "attempt 0 says it of its own reply"
    assert _notes_of(seen, "Second attempt reply.") == [], "and of no neighbour's"
    assert _notes_of(seen, "Answer that names no attempt.") == [] and _notes_of(seen, "And an ordinary one.") == [], seen["replies"]
    assert [_notes_of(seen, words) for words in ("Own proof, numbered.", "Here is the answer.", "Answer before its Done.")] == [[WORDS]] * 3, \
        "the replies that said it before still say it once"
    assert not [task for task in seen["cards"] if task.startswith(("b-", "r-"))], "no card was made for the fact"
    assert all(len(reply["notes"]) <= 1 for reply in seen["replies"]), "one note at most"

    page.evaluate("""() => [...document.querySelectorAll('.chat-bubble.assistant')].find((bubble) => bubble.textContent.includes('First attempt reply.'))
        ?.scrollIntoView({ block: 'center' })""")
    page.wait_for_timeout(250)
    shoot("3b-bare-late")

    # 5. A reload reads the same from the retained endings: the card of a finished turn says it once, a bare reply says
    #    it by itself, a routine ending says nothing, and the live card's proof comes with the server's next body. A
    #    stored row that joins the current outcome of its own attempt (the shape a late repeat has on a reload) says it too.
    stand.history.append({**_stored(_reply("b-twin", "Twin of a late outcome.", 0, "2026-12-11T10:05:00Z")[1]),
                          "current_outcome": {"task_id": "b-twin", "status": "completed", "task_attempt": 0, "revision": "2026-12-11T10:05:30Z",
                                              "model_execution": {"standard_retry": True}}})
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#chat-input", timeout=30_000)
    try:
        page.wait_for_function(_COLD, arg=_COLD_REPLIES, timeout=60_000)
    except Exception as exc:  # a cold open that never settles is the finding: say what each card and reply held
        seen = read()
        raise AssertionError(("the cold open did not settle", {task: (card["finished"], card["phase"], card["marks"]) for task, card in seen["cards"].items()},
                              [(reply["words"], reply["notes"]) for reply in seen["replies"]])) from exc
    page.wait_for_timeout(500)
    seen = read()
    cards = seen["cards"]
    held(seen, what="cold")
    assert cards["t-hist-retry"]["marks"] == 1 and _says_the_repeat(cards["t-hist-retry"]["retryRows"]), cards["t-hist-retry"]
    assert f"Last call: {CALL}" in cards["t-hist-retry"]["facts"], "a cold open reads the receipt from the ending"
    assert cards["t-hist-retry"]["finished"] == "1" and cards["t-hist-plain"]["marks"] == 0 and not cards["t-hist-plain"]["retryRows"], cards
    assert f"Last call: {CALL}" in cards["t-hist-plain"]["facts"], cards["t-hist-plain"]
    assert cards["t-follow"]["marks"] == 1 and cards["t-own"]["marks"] == 0, "the live card says it from the server's body, its neighbour does not"
    _paused_fact(seen)  # and the paused root says it again from its own member state alone
    assert sorted(reply["words"] for reply in seen["replies"] if reply["notes"]) == [
        "Here is the answer.", "Own proof, numbered.", "Quick question: the finished answer.", "Twin of a late outcome."], seen["replies"]
    assert all(reply["notes"] in ([], [WORDS]) for reply in seen["replies"]), "one note at most, and only these words"
    assert not [task for task in cards if task.startswith(("b-", "r-", "t-bare"))], "a bare turn shows no card"
    _show(page, "t-hist-retry")
    shoot("4-cold")
