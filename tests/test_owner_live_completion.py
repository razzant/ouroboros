"""What a live frame of my human's row owes beyond its first placement: one complete quote of an answer's words, and the
typed fact of the source its words reply to (a selected passage's, or the whole message an ordinary Reply answers), read
only where that source has one, with the one completion that follows it. Invented rows through the real producers
(``_quote_body``, ``placement_text``, ``completing``); the flows that start a real run live beside their fixtures in
``tests/test_start_owner_evidence.py``."""
from __future__ import annotations

import json

import pytest

from ouroboros import chat_references, delegate_message_store, dialogue_provenance, owner_quiz, owner_words
from ouroboros.delegate_message_store import placement_text
from ouroboros.owner_relay import SOURCE_AVAILABLE, _quote_body, reply_source_available, with_reply_source
from tests._delegated_transport_shared import _owned_gateway_uses_each_test_transport  # noqa: F401  (autouse)
from tests._helper_owner_words_shared import _one_api_actor  # noqa: F401  (autouse: the helper's actor)

COMMENT = "Lines, but only\nfor the south"
ADDRESS = "row:7@2026-10-04T06:30:00+00:00#0123456789ab"
ROUTE = {"starter_task_id": "nanny", "run_id": "run-asks", "interaction_id": "i-7"}


def _block(**more):
    """An answered card as its asker records it, its file as a recorded answer keeps one (``answer_files``)."""
    return {"quiz_id": "q7", "question": "Which chart?", "options": ["Bars", "Lines"], "state": "answered",
            "asked_at": "2026-10-04T06:30:00+00:00", "answered_at": "2026-10-04T07:00:00+00:00", "reply_to": ROUTE,
            "attachments": [{"name": "south.png", "kind": "image", "mime": "image/png", "size": 3, "sha256": "a" * 64}],
            **more}


# R5-2: an answer's words stand once in a live frame, and its card's frame keeps everything else.

@pytest.mark.parametrize("index", [None, 1])
def test_a_live_frame_quotes_an_answer_once_and_its_card_frame_points_at_it(tmp_path, index):
    block = _block(comment=COMMENT, answered_index=index, option_details=["Print run only", "Digital edition only"])
    row = {"direction": "system", "source": "owner_quiz_answer", "chat_id": 1, "type": "quiz_answer", "quiz": block,
           "task_id": "asker", "client_message_id": "quiz_answer:asker:q7", "ts": block["answered_at"]}
    line = "[Owner words quoted verbatim; 2026-10-04T07:00:00+00:00; Main; handle row:1@x]"
    body = _quote_body(row, line, root=tmp_path)
    assert body.count(COMMENT) == 1 and body.startswith(f"{line}\n{COMMENT}\n"), body
    assert owner_quiz.ANSWER_WORDS_ABOVE in body and "(the words quoted above)" not in body and "Verbatim:" not in body
    act = "pressed option 2 («Lines»" if index == 1 else "without choosing an offered option"
    for part in ("Question was: Which chart?", act, "asked 2026-10-04T06:30:00+00:00", "answered 2026-10-04T07:00:00+00:00",
                 *ROUTE.values()):
        assert part in body, (part, body)
    # Read anywhere else (a frame not under those words), the card's frame quotes them whole, once; the pointer frame
    # differs from it in the words alone: the same lines before them, the same files and facts after them.
    whole = owner_quiz.recorded_answer_frame(block, asker="asker", model_input=True)
    pointed = owner_quiz.recorded_answer_frame(block, asker="asker", words_above=True, model_input=True)
    assert whole.count(COMMENT) == 1 and owner_quiz.ANSWER_WORDS_ABOVE not in whole and pointed in body
    assert ("Digital edition only" in whole) is (index == 1)
    assert ("Digital edition only" in body) is (index == 1)
    assert "Print run only" not in whole + body
    lines = pointed.split("\n")
    at = next(i for i, part in enumerate(lines) if owner_quiz.ANSWER_WORDS_ABOVE in part)
    assert whole.split("\n")[:at] == lines[:at] and pointed.endswith(whole.split(COMMENT, 1)[1])
    assert "south.png" in whole.split(COMMENT, 1)[1]  # the files' note follows the words in both


def test_an_older_bubble_does_not_replace_the_accepted_comment(tmp_path):
    comment = "  Keep the alignment\nas shown.  "
    card = _block(comment=comment, answered_index=1, answered_after_terminal=True,
                  option_details=["Print run only", "Digital edition only"])
    row = {"text": comment.strip(), "late_answer": {"task_id": "asker", "quiz_id": card["quiz_id"],
            "answer_snapshot": {"task_id": "asker", "quiz": card}}}
    body = _quote_body(row, "[Owner words quoted verbatim; handle row:1@x]", root=tmp_path)
    assert body.count(comment) == 1 and body.count(comment.strip()) == 1
    assert owner_quiz.ANSWER_WORDS_ABOVE in body and "Digital edition only" in body and "Print run only" not in body


def test_the_card_frame_keeps_its_assumption_and_names_no_words_it_was_not_shown(tmp_path):
    block = _block(comment="", answered_index=0, assumption="Use bars meanwhile")
    framed = owner_quiz.recorded_answer_frame(block, asker="asker", words_above=True)  # a press without words: nothing above
    assert owner_quiz.ANSWER_WORDS_ABOVE not in framed and "wrote no words" in framed
    assert "You continued under the assumption: Use bars meanwhile" in framed


# R5-5: the source a row's words reply to is a typed fact of its read, never its text.

def _reading(monkeypatch, found):
    calls = []

    def read(root, reference, with_source=False, visible=False):
        calls.append((dict(reference), with_source))
        return dict(found)
    monkeypatch.setattr(dialogue_provenance, "excerpt_citation", lambda reply: "> north" if reply.get("excerpt") else "")
    monkeypatch.setattr(owner_words, "reply_target", read)
    monkeypatch.setattr(chat_references, "reply_target", read)
    return calls


def _shown(text):
    """The host reference a frame prints beside the words, as JSON."""
    return json.loads(text.split("context, not the owner's words]\n", 1)[1].split("\n", 1)[0])


@pytest.mark.parametrize("found, held, unread", [
    ({"text": "The north leads.", SOURCE_AVAILABLE: True}, {}, False),
    ({"text": "", SOURCE_AVAILABLE: True}, {}, False),  # read, and empty: no unread fact, no placeholder
    ({"text": "(source unavailable)", SOURCE_AVAILABLE: True}, {}, False),  # the source's own words, read
    ({"text": "", SOURCE_AVAILABLE: False}, {}, True),
    ({"text": "", SOURCE_AVAILABLE: False}, {"text": "(source unavailable)"}, True),  # an older copy's text proves nothing
    ({"text": "", SOURCE_AVAILABLE: False}, {"text": ""}, True),  # nor does an empty one
])
def test_a_frame_marks_its_source_unread_by_the_typed_fact_of_its_read(monkeypatch, tmp_path, found, held, unread):
    calls = _reading(monkeypatch, found)
    reply = {"address": ADDRESS, "excerpt": {"text": "north", "start_utf16": 0}, **held}
    quote = {"attachments": [], "source": {"chat_id": 1, "ts": "2026-10-04T08:00:00+00:00"},
             "owner_row": {"text": "Change that line", "reply_to": reply, "_owner_source_root": str(tmp_path)}}
    text, marker = placement_text(quote, "row:1@later", "")
    assert bool(marker.get("unread")) is unread and len(calls) == 1 and calls[0][1] is True
    shown = _shown(text)
    assert shown[SOURCE_AVAILABLE] is (not unread)
    assert ("text" in shown) is (not unread) and (shown.get("text") == found["text"] if not unread else True)


WHOLE = {"address": ADDRESS, "chat_id": 1, "role": "assistant", "author_label": "Ouroboros", "snippet": "The draft: no"}


@pytest.mark.parametrize("found, held, fact", [
    ({"text": "The draft: north, then south", SOURCE_AVAILABLE: True}, {}, True),
    ({"text": "(source unavailable)", SOURCE_AVAILABLE: True}, {}, True),  # the message's own words, read
    ({"text": "", SOURCE_AVAILABLE: False}, {}, False),  # unreadable now: the preview stays a preview, no words claimed
    ({}, {"address": "task:older", "kind": "work_card"}, None),  # a work card: its locator alone
    ({"address": ADDRESS, "text": "", "program_source": "late_result"}, {}, None),  # a late result's locator
], ids=["read", "read_placeholder_words", "unreadable", "work_card", "late_result"])
def test_an_ordinary_reply_frame_reads_the_message_it_answers_by_the_typed_fact(monkeypatch, tmp_path, found, held, fact):
    """A live frame reads the whole message an ordinary Reply answers once (``with_reply_source(whole=True)``) and marks
    it unread only by the typed fact of that read; a locator alone stays as it was. Any other reader of the row
    (``_quote_body`` alone) reads nothing for it, as before."""
    calls = _reading(monkeypatch, found)
    row = {"text": "Change that line", "reply_to": {**WHOLE, **held}, "_owner_source_root": str(tmp_path)}
    assert SOURCE_AVAILABLE not in _quote_body(dict(row), "[Owner words quoted verbatim; handle row:1@later]") and not calls
    text, marker = placement_text({"attachments": [], "source": {"chat_id": 1, "ts": "2026-10-04T08:00:00+00:00"},
                                    "owner_row": row}, "row:1@later", "")
    assert [with_source for _reference, with_source in calls] == ([] if fact is None and "kind" in held else [True])
    assert bool(marker.get("unread")) is (fact is False)
    expected = dict(row["reply_to"])
    if fact is False:
        expected.pop("author_label")
    elif fact is True:
        expected["text"] = found["text"]
    if fact is not None:
        expected[SOURCE_AVAILABLE] = fact
    assert _shown(text) == expected


def test_an_ordinary_reply_holding_proved_authored_bytes_is_not_read_again(monkeypatch, tmp_path):
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE

    source = dialogue_store.append(tmp_path, "chat", {"chat_id": 7, "direction": "out", "text": "The north leads.",
                                                       "ts": "2026-10-04T06:30:00+00:00"}).row
    proof = chat_references.reply_target(tmp_path, {"address": format_address(row_address(source))}, with_source=True)
    assert proof.get(AUTHORED_SOURCE)
    calls = _reading(monkeypatch, {"text": "", SOURCE_AVAILABLE: False})
    row = {"text": "Change that line", "reply_to": proof, "_owner_source_root": str(tmp_path)}
    assert with_reply_source(row, whole=True) is row and not calls  # the body rides by value: nothing to read
    text, marker = placement_text({"attachments": [], "source": {"chat_id": 1, "ts": "2026-10-04T08:00:00+00:00"},
                                    "owner_row": row}, "row:1@later", "")
    assert _shown(text) == {k: v for k, v in proof.items() if k != AUTHORED_SOURCE} and "unread" not in marker and not calls


@pytest.mark.parametrize("replied", ["project-card", "ordinary-row"])
def test_an_ordinary_reply_to_a_project_card_frames_the_answer_my_human_saw_and_keeps_the_stored_notice(tmp_path, replied):
    """A live frame of an ordinary Reply to a Project lifecycle card shows what my human saw on it: its authored answer
    under Ouroboros (``reply_source.shown_target``), context beside their words. The held row is not changed, and the
    target the Safety check reads (``owner_words.reply_target``) keeps the stored notice. A Reply to any other row is
    framed as read."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_references import resolve_reply

    answer = "The East Gallery tour stays on Thursday; the printed programme is updated."
    stored = ({"direction": "system", "type": "project_completion_summary", "text": "Project completed",
               "completion_answer": answer} if replied == "project-card" else {"direction": "out", "text": answer})
    address = format_address(row_address(dialogue_store.append(tmp_path, "chat", {
        **stored, "chat_id": 1, "ts": "2026-10-04T07:30:00+00:00", "client_message_id": "replied"}).row))
    # The reference the Reply's acceptance stored on my human's row (``resolve_reply``), its source not yet read.
    row = {"text": "Print it.", "reply_to": resolve_reply(tmp_path, address), "_owner_source_root": str(tmp_path)}
    held = json.loads(json.dumps(row))
    text, marker = placement_text({"attachments": [], "source": {"chat_id": 1, "ts": "2026-10-04T08:00:00+00:00"},
                                   "owner_row": row}, "row:1@later", "")
    shown, checked = _shown(text), owner_words.reply_target(tmp_path, {"address": address})
    assert (shown["address"], shown["text"], shown[SOURCE_AVAILABLE]) == (address, answer, True)
    assert shown.get("author") == "Ouroboros"
    assert "Project completed" not in text and "unread" not in marker and row == held
    assert checked["text"] == stored["text"]  # the check reads the stored row: a Project card's notice stays its own


def test_a_source_proved_available_is_not_read_again_and_a_locator_alone_stays_as_it_was(monkeypatch, tmp_path):
    calls = _reading(monkeypatch, {"address": ADDRESS, "text": "", "program_source": "late_result"})  # no fact: a locator
    row = {"text": "Change that line", "reply_to": {"address": ADDRESS, "excerpt": {"text": "north"}}}
    assert with_reply_source(row, tmp_path) == row and reply_source_available(row) is None
    held = {**row, "_owner_reply_target": {"address": ADDRESS, "excerpt": {"text": "north"}, "text": "",
                                           SOURCE_AVAILABLE: True}}
    assert with_reply_source(held, tmp_path) is held and len(calls) == 1


def _sent(outcome, message_id, **marker):
    return {"outcome": outcome, "frame": {"message_id": message_id, "owner_words": {"address": ADDRESS, **marker}}}


def test_a_pending_completion_stays_owed_whatever_a_read_finds_now(monkeypatch, tmp_path):
    _reading(monkeypatch, {"text": "", SOURCE_AVAILABLE: False})
    quote = {"attachments": [], "owner_row": {"text": "Change that line", "reply_to": {"address": ADDRESS, "excerpt": {"text": "n"}}}}
    for outcome in sorted(delegate_message_store.PLACEMENT_REPLAYS):
        assert delegate_message_store.completing(_sent(outcome, "m-2", completes="m-1"), quote, tmp_path)["completes"] == "m-1"
    assert delegate_message_store.completing(_sent("delivered", "m-1", unread=True), quote, tmp_path) is None


def test_a_finished_runs_receipt_names_words_whose_source_never_followed(monkeypatch):
    """A row's last frame decides: words taken without their source say so until the completion is that last frame, and
    a completion only accepted is taken, not read."""
    from types import SimpleNamespace

    from ouroboros import helper_receipt

    frames = [_sent("delivered", "m-a", address="a", unread=True),  # its source never followed
              _sent("delivered", "m-b", address="b", unread=True), _sent("accepted", "m-b2", address="b", completes="m-b"),
              _sent("accepted", "m-c", address="c", unread=True), _sent("delivered", "m-c2", address="c", completes="m-c"),
              _sent("delivered", "m-d", address="d")]
    monkeypatch.setattr(delegate_message_store, "placed_words", lambda _ctx, _run_id: frames)
    entry = SimpleNamespace(run_id="run-1", request_event={"request": {"access": "readonly"}}, access="readonly")
    assert helper_receipt.run_result_line(SimpleNamespace(), entry, {"effective": "readonly"}) == (
        "my human's later words: 1 accepted (taken by the engine, not read), "
        "1 delivered without the message it replies to [observed]")


def test_a_carried_answers_withdrawal_rides_in_the_shared_quote_and_the_session_frame(tmp_path):
    """The restriction on an answer is rendered by the one internal quote every catch-up path uses (``_quote_body``
    for a carried helper frame, ``placement_text`` for a running session), once; a row without one gains no marker.
    The visible relay envelope is built from the quotes' source/text, never from this body, so it stays off the card."""
    from ouroboros.answer_facts import AFTER_ANSWER

    block = _block(comment="", answered_index=0)
    reply = {"address": "quiz q7 of task asker", "author": "Ouroboros, task asker", "text": "Which chart?"}
    restriction = {"source": AFTER_ANSWER, "content": "Don't send the draft.", "ts": "2026-10-04T07:05:00+00:00",
                   "msg_id": "row:1@2026-10-04T07:05:00+00:00#abcdefabcdef", "after_quiz": "q7",
                   "source_task_id": "asker", "row_sha256": "b" * 64}
    row = {"direction": "system", "source": "owner_quiz_answer", "chat_id": 1, "type": "quiz_answer", "quiz": block,
           "task_id": "asker", "client_message_id": "quiz_answer:asker:q7", "ts": block["answered_at"],
           "reply_to": dict(reply), "_owner_source_root": str(tmp_path), AFTER_ANSWER: [restriction]}
    line = "[Owner words quoted verbatim; handle row:1@x]"
    body = _quote_body(dict(row), line, root=tmp_path)
    assert body.count("Don't send the draft.") == 1 and "not a new permission" in body
    quote = {"attachments": [], "source": {"chat_id": 1, "ts": block["answered_at"]}, "owner_row": dict(row)}
    text, _marker = placement_text(quote, "row:1@later", "", root=tmp_path)
    assert text.count("Don't send the draft.") == 1
    plain = {key: value for key, value in row.items() if key != AFTER_ANSWER}
    assert "not a new permission" not in _quote_body(dict(plain), line, root=tmp_path)
