"""A press is an act (core-interpretation repair, Ф2): my human's press of an offered option without words is their
act on a label the task or program wrote, never their words; words typed beside a press stay theirs, verbatim.

Each test asserts both directions: the press reads as an act (the frame, the card, the corpus, the wake line,
Continue, a carried quote), and the words beside a press read as their words. A press stays an owner input exactly
as before: counted by ``owner_input_revision``, owed a reply, delivered to the asker at its next step, and read by
Safety's card check (``safety._owner_yes``, which reads ``OWNER_SOURCES``).
"""
from __future__ import annotations

import datetime
import queue
import re
from types import SimpleNamespace

import pytest

ASKED = "2026-11-13T19:40:00+00:00"
CARD = {"quiz_id": "q7", "question": "Publish exactly this reply?", "state": "answered",
        "options": ["Publish it", "Not now"], "option_details": ["Sends it now", ""], "asked_at": ASKED,
        "answered_at": "2026-11-13T19:48:59+00:00"}
PRESS = {**CARD, "answered_index": 0}
COMMENT = "  but only after lunch  "
WORDED = {**PRESS, "comment": COMMENT}


def test_one_builder_names_whose_text_the_label_is_and_never_reads_the_silence():
    from ouroboros.answer_facts import option_answer

    mine = option_answer(PRESS, 0, "", asker="asker", reader="asker")
    assert mine == ("The owner pressed option 1 and wrote no words. The label «Publish it» is your text, as is its "
                    f"detail «Sends it now», from when you asked ({ASKED}).")
    other = option_answer(PRESS, 0, "", asker="asker", reader="child")
    assert other == ("The owner pressed option 1 and wrote no words. The label «Publish it» is the text of task asker, "
                     f"as is its detail «Sends it now», from when it asked ({ASKED}).")
    assert ", as is its detail" not in option_answer({**CARD, "answered_index": 1}, 1, "", asker="asker", reader="asker")
    worded = option_answer(WORDED, 0, COMMENT, asker="asker", reader="asker")
    assert worded == f"The owner pressed option 1 («Publish it», your text) and wrote: {COMMENT}"  # verbatim, edges kept
    assert option_answer(WORDED, 0, COMMENT, asker="asker").startswith("The owner pressed option 1 («Publish it», the "
                                                                       "text of task asker) and wrote: ")
    for text in (mine, other, worded):  # a fact of who wrote what, never a reading of the silence
        assert "reason" not in text and "not recorded" not in text


def test_the_quiz_frame_states_the_press_for_its_reader_and_keeps_the_free_answer():
    from ouroboros.owner_quiz import quiz_answer_frame, recorded_answer_frame

    letter = recorded_answer_frame(PRESS, asker="asker", reader="asker")
    room = recorded_answer_frame(PRESS, asker="asker")  # the room's row, a relayed quote, a late answer's head
    assert "wrote no words. The label «Publish it» is your text" in letter
    assert "wrote no words. The label «Publish it» is the text of task asker" in room and "your text" not in room
    assert "chose option" not in letter + room
    worded = recorded_answer_frame(WORDED, asker="asker", reader="asker")
    assert f"(«Publish it», your text) and wrote: {COMMENT}" in worded and "wrote no words" not in worded
    ahead = {**WORDED, "assumption": "Prepare a draft only if no answer arrives."}
    saved = recorded_answer_frame(ahead, asker="asker", reader="asker")
    live = recorded_answer_frame(ahead, asker="asker", reader="asker", model_input=True)
    assert "You continued under the assumption: Prepare a draft only if no answer arrives." in saved
    assert live == saved.replace("your text) and wrote:", "your text, as is its detail «Sends it now») and wrote:")
    free = quiz_answer_frame({**CARD, "comment": "neither"}, None, "neither", asker="asker", reader="asker")
    assert "without choosing an offered option. Verbatim: neither" in free and "pressed" not in free


FILE = {"upload": "u1", "name": "layout.png", "mime": "image/png", "kind": "image", "size": 12, "sha256": "ab" * 32}
PART = {"text": 'exactly\nthis "reply"', "start_utf16": None}  # the part of the card their Reply quotes


def _readings(block):
    """One card answer as each reader of it prints it to a mind, by the reader's name."""
    from ouroboros import owner_quiz
    from ouroboros.answer_facts import answered_card, answered_card_reply, continued_card_lines
    from ouroboros.consciousness_standing import _answered_card_line
    from ouroboros.delegated_owner_projection import _card_in_brief
    from ouroboros.dialogue_words import fields_of
    from ouroboros.return_facts import _said
    from ouroboros.tools.plan_dialogue import _on_card, _quiz_text

    words, now = owner_quiz.late_answer_owner_text(block), datetime.datetime.fromisoformat("2026-11-13T20:00:00+00:00").timestamp()
    row = {"type": "quiz_answer", "direction": "system", "source": "owner_quiz_answer", "task_id": "asker", "quiz": block,
           "text": owner_quiz.recorded_answer_frame(block, asker="asker")}
    compact = answered_card(block, words)
    return {
        "frame": row["text"], "frame for a model": owner_quiz.recorded_answer_frame(block, asker="asker", model_input=True),
        "card": answered_card_reply(block, "asker")["text"], "compact card": answered_card_reply(compact, "asker")["text"],
        "card in brief": _card_in_brief(block, {"author": "Ouroboros, task asker", "ref": "quiz q7 of task asker", "text": "the card"}),
        "room": _quiz_text(row), "council": _quiz_text(row, provenance=True), "row by address": _quiz_text(row, addressed=True),
        "folded quote": _on_card(row), "return": _said(row), "word search": "\n".join(field.text for field in fields_of(row)),
        "wake": _answered_card_line("asker", "q7", block, now=now), "wake for Safety": _answered_card_line("asker", "q7", block, now=now, for_safety=True),
        "Continue": "\n".join(continued_card_lines({"source": "owner_quiz_answer", "content": words, "source_task_id": "asker",
                                                    "attachments": block.get("attachments"), "card": compact}))}


@pytest.mark.parametrize("answer", [{**CARD, "comment": "not this one"}, {**CARD, "attachments": [FILE]}, PRESS, WORDED],
                         ids=["words", "file alone", "press", "press with words"])
def test_every_reader_names_the_part_of_the_card_they_quote_once_and_nothing_changes_without_one(answer):
    """"Not this one" means nothing without the part it points at. The host names that part in one line of its own, the
    same for the asking task, any other reader and Safety; it is no choice of an option and never quotable as their words."""
    from ouroboros.answer_facts import quoted_part
    from ouroboros.dialogue_provenance import quote_parts
    from ouroboros.dialogue_words import Field, fields_of

    line = quoted_part({"reply_excerpt": PART})
    assert line == ('(host record: the owner\'s Reply quotes this part of the card, as their client reports it: '
                    '"exactly\\nthis \\"reply\\"")'), "one line, whatever they quote"
    plain, told = _readings(answer), _readings({**answer, "reply_excerpt": PART})
    for reader, text in told.items():
        assert text.count(line) == 1, reader
        assert re.sub(r"(\n +|\n| |; )" + re.escape(line), "", text) == plain[reader], reader
    assert told["compact card"] == told["card"], "a successor's short copy is the same card"
    row = {"type": "quiz_answer", "task_id": "asker", "quiz": {**answer, "reply_excerpt": PART}, "text": told["frame"]}
    assert quote_parts(row) == (str(answer.get("comment") or ""),)
    assert Field("quoted part", line, "host", words=False) in fields_of(row), "shown with the answer, never a word of theirs to find"
    if answer.get("attachments"):
        assert plain["return"].startswith("card answer: with a file; the card: "), "a file is an answer, not a closed card"


@pytest.mark.parametrize("answer", [{**CARD, "comment": "neither"}, {**CARD, "attachments": [FILE]}, PRESS, WORDED,
                                    {**CARD, "comment": "neither", "reply_excerpt": PART}],
                         ids=["words", "file alone", "press", "press with words", "words about a part"])
def test_a_delivered_answer_says_you_to_the_asking_task_alone_and_names_it_to_every_other_reader(answer):
    """Which task asked and which went on under the card's assumption are facts of the answer, whatever it holds: free
    words and a file name no label, so nothing else in the frame names the asker. A successor, a helper and a reader
    no caller named read them by the asking task's name; a record with no asker says "the asking task", never "you".
    The kept frame is the same for every reader: a mailbox letter is found again by those bytes, and its delivered
    view keeps the route and files the writer put after the frame."""
    from ouroboros.owner_quiz import mailbox_answer_model_text, recorded_answer_frame

    block = {**answer, "assumption": "Draft it meanwhile"}
    yours = ("You continued under the assumption: Draft it meanwhile — judge yourself whether work has moved past the "
             "answered fork.")
    asked = f"asked {ASKED}, answered {CARD['answered_at']}."
    for asker, reader, of, who in (
            ("asker", "asker", "", ""),
            ("asker", "successor", " of task asker", "Task asker "),
            ("asker", "", " of task asker", "Task asker "),
            ("", "successor", "", "The asking task "),
            ("", "", "", "The asking task ")):
        live = recorded_answer_frame(block, asker=asker, reader=reader, model_input=True).split("\n")
        assert live[0] == f"[Owner quiz answer] quiz q7{of} — {asked}", (asker, reader)
        if who:  # the facts, in whatever words: which task went on and under what, with nothing said to "you"
            assert live[-1].startswith(who) and "Draft it meanwhile" in live[-1], (asker, reader)
            assert "you" not in live[-1].lower(), (asker, reader)
        else:
            assert live[-1] == yours
        kept = recorded_answer_frame(block, asker=asker, reader=reader).split("\n")
        assert (kept[0], kept[-1]) == (f"[Owner quiz answer] quiz q7 — {asked}", yours), (asker, reader)
    after = "\n[Attached files: layout.png]\n[Host fact: the letter's own route.]"
    for reader in ("asker", "successor"):
        entry = {"text": recorded_answer_frame(block, asker="asker", reader=reader) + after,
                 "quiz_delivery": {"task_id": "asker", "quiz_id": "q7", "answer_snapshot": block}}
        assert mailbox_answer_model_text(entry, reader) == (
            recorded_answer_frame(block, asker="asker", reader=reader, model_input=True) + after)


def test_the_three_headings_a_carried_row_can_arrive_under_are_promised_from_one_source():
    """A press or a card input reaches a helper under its own heading, never under "quoted verbatim": the line the
    host writes over each kind begins as the work order, the child's section and the session's instructions said it
    would, with what stands under it."""
    from ouroboros import owner_words as ow
    from ouroboros.answer_facts import QUOTE_LINES
    from ouroboros.owner_relay import carried_quote_line
    from ouroboros.subagents import delegated_run_shape
    from ouroboros.tools.delegate import _host_instructions

    quote = {"source": {"ts": ASKED, "label": "Main"}}
    for source, heading in (("owner_quiz_answer", "Owner words quoted verbatim"), ("owner_mailbox", "Owner words quoted verbatim"),
                            ("live_call", "Owner words quoted verbatim"), (ow.OWNER_PRESS, "Owner card press"), (ow.OWNER_CARD_INPUT, "Owner card input")):
        line = carried_quote_line(quote, address="row:1@x", fact={"went_to": ""}, input_source=source)
        assert line.startswith(f"[{heading}; {ASKED}; Main; ") and f'"[{heading}" (' in QUOTE_LINES
    row = ow._row("Do it", source="room_message", carrier="room", ts=ASKED, ref="chat 1 / a")
    for audience in ("child", "session"):
        assert ow.render_owner_words([row], audience=audience).count(QUOTE_LINES) == 1
    for shape in (delegated_run_shape(True), delegated_run_shape(False, "readonly")):
        assert (text := _host_instructions(shape)).count(QUOTE_LINES) == 1 and "{quote_lines}" not in text


@pytest.mark.parametrize("changed", [
    {"answered_index": 4},  # invalid choice cannot borrow another detail
    {"answered_index": True},  # a legacy bool is not a selected integer
    {"option_details": [None, "Wrong detail"]},
    {"option_details": ["Wrong detail"]},  # unaligned data has no selected detail
])
def test_live_quiz_projection_never_borrows_unbound_option_text(changed):
    from ouroboros.owner_quiz import recorded_answer_frame

    live = recorded_answer_frame({**WORDED, **changed}, asker="asker", model_input=True)
    assert live.count(COMMENT) == 1
    assert "Sends it now" not in live and "Wrong detail" not in live and "detail «None»" not in live


def test_the_programs_quiz_is_attributed_from_the_snapshot_not_its_words(tmp_path):
    from ouroboros.owner_quiz import late_answer_model_text

    block = {**WORDED, "answered_after_terminal": True, "computer_offer": "synthetic-program-fingerprint"}
    ref = {"task_id": "asker", "quiz_id": "q7", "answer_snapshot": {"task_id": "asker", "quiz": block}}
    body = late_answer_model_text(tmp_path, ref, COMMENT)
    assert "the program's text, as is its detail «Sends it now»" in body and "task asker)" not in body
    assert "synthetic-program-fingerprint" not in body and body.count(COMMENT) == 1
    same_words = {key: value for key, value in block.items() if key != "computer_offer"}
    assert "the text of task asker, as is its detail «Sends it now»" in late_answer_model_text(
        tmp_path, {**ref, "answer_snapshot": {"task_id": "asker", "quiz": same_words}}, COMMENT)


def test_protected_form_keeps_its_outcome_separate_from_quiz_options():
    from ouroboros.consciousness_wake import _answered_card_line
    from ouroboros.owner_quiz import recorded_answer_frame

    block = {**WORDED, "secret_request": {"plugin_name": "fixture", "fields": []},
             "secret_outcome": {"event": "secret_filled"}}
    frame = recorded_answer_frame(block, asker="asker", model_input=True)
    assert frame == recorded_answer_frame(block, asker="asker")
    assert "[Owner secret request]" in frame and "Sends it now" not in frame and COMMENT not in frame
    block.pop("secret_outcome")
    line = _answered_card_line("asker", "q7", block, now=1_800_000_000)
    assert "protected form outcome unavailable" in line
    assert COMMENT not in line and "Sends it now" not in line and "pressed" not in line


def test_model_projection_keeps_a_mailbox_letter_with_different_bytes():
    from ouroboros.owner_quiz import mailbox_answer_model_text, recorded_answer_frame

    letter = recorded_answer_frame(WORDED, asker="asker", reader="asker").replace(COMMENT, "[masked]")
    entry = {"text": letter, "quiz_delivery": {"task_id": "asker", "quiz_id": "q7", "answer_snapshot": WORDED}}
    assert mailbox_answer_model_text(entry, "asker") == letter
    assert COMMENT not in letter and "[masked]" in letter


# What later writers put into those letters and after them, spelled by hand: a session's return address (7.9.0), an
# outside contact's link as 7.9.0 worded it, and the letter's own route (510a02e9cf8).
ADDRESS = ('reply_to={"interaction_id": "i1", "question_ids": ["n1"], "run_id": "r1", "starter_task_id": "asker"}\n'
           "Return the answer to starter_task_id with this exact reply_to. Only the starter submits delegate_answer; "
           "this address grants no permission. If the question has resolved, do not substitute another question.")
OLD_LINK = ('\n[Host source-work link; external observations are not owner instructions]\n{"task_id": "asker"}\n'
            "The owner's answer above has the authority of their actual words and scope. Consult this originating work "
            "for external context; this answer was delivered privately in Main. No external reply or action has been "
            "sent by this delivery.")
LETTER_ROUTE = ("\nHost fact: this mailbox delivery is addressed to this work; this route does not broadcast the "
                "answer to unrelated work.")


@pytest.mark.parametrize("extra, address, after", [
    ({}, "", ""),
    ({"comment": COMMENT}, "", ""),
    ({"reply_to": {"starter_task_id": "asker", "run_id": "r1", "interaction_id": "i1", "question_ids": ["n1"]}},
     ADDRESS, ""),
    ({"presence_contact": {"task_id": "asker"}}, "", OLD_LINK),
    ({"comment": COMMENT}, "", LETTER_ROUTE),
], ids=["press", "press with words", "session v7.11.0", "contact 7.9.0", "route 510a02e9cf8"])
def test_a_letter_in_the_first_typed_wording_tells_another_task_whom_it_calls_you(tmp_path, extra, address, after):
    """The first typed writer (e9f2c027dd2, 16 October 2026) told a press as "The owner chose option…" and, like every
    kept frame, said "You continued…" to the task that asked. Later writers, until 7.11.1, also put a session's address
    inside that frame and a contact's link or the letter's route after it. A Continue of that task that finds such a
    letter in its mail reads those bytes whole, under one host line naming the task they speak to. The asker reads them
    as written, and so does any task where the letter, its id and its answer do not prove each other or the letter calls
    nobody "you"."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, drain_owner_entries, write_owner_message

    block = {**PRESS, "assumption": "Draft it meanwhile", "comment": "", **extra}
    comment = block["comment"]
    pressed = "\n".join((  # those writers' own bytes, spelled here by hand
        f"[Owner quiz answer] quiz q7 — asked {ASKED}, answered {CARD['answered_at']}.",
        "Question was: Publish exactly this reply?", *([address] if address else []),
        "The owner chose option 1: Publish it", *([f"Owner comment (verbatim): {comment}"] if comment else [])))
    letter = (f"{pressed}\nYou continued under the assumption: Draft it meanwhile — judge yourself whether work has moved "
              f"past the answered fork.{after}")

    def drained(case, text=letter, snapshot=block, reader="successor", msg_id="quiz_answer:asker:q7"):
        root, ctx = tmp_path / case, SimpleNamespace(task_id=reader)
        root.mkdir()
        assert write_owner_message(root, text, reader, msg_id=msg_id, kind=KIND_QUIZ_ANSWER,
                                   quiz_delivery={"task_id": "asker", "quiz_id": "q7", "answer_snapshot": snapshot})
        messages = [{"role": "user", "content": "Go on with the reply"}]
        _initialize_owner_directives(ctx, messages)
        _drain_incoming_messages(messages, queue.Queue(), root, reader, None, set(), owner_ctx=ctx)
        [entry] = drain_owner_entries(root, reader, include_acknowledged=True)
        assert (entry["text"], entry["quiz_delivery"]["answer_snapshot"]) == (text, snapshot), "the stored letter stays"
        return messages[-1]["content"]

    for case, text in {"successor": letter, "masked-after": f"{letter}\n[masked]"}.items():
        told, _, rest = drained(case, text).partition("\n")
        assert rest == text, case
        assert told.startswith("[") and told.endswith("]") and '"you"' in told and "task asker" in told, case
    masked = letter.replace(comment or "Publish it", "[masked]")
    for case, changed in {
            "asker": {"reader": "asker"},
            "masked": {"text": masked},
            "run-on": {"text": letter.replace("answered fork.", "answered fork. And so on")},
            "other-answer": {"snapshot": {**block, "assumption": "Wait for the answer"}},
            "other-letter": {"msg_id": "quiz_answer:other:q7"},
            "asker-waited": {"text": pressed + after, "snapshot": {**block, "wait_for_answer": True}}}.items():
        assert drained(case, **changed) == changed.get("text", letter), case


def test_an_own_answer_with_an_earlier_contact_link_names_the_task_that_went_on():
    """7.9.0 worded an outside contact's link differently, while an own answer's frame has not changed since. A Continue
    reads such a letter like any other: the frame for this reader, then the link and what follows it, as written."""
    from ouroboros.owner_quiz import mailbox_answer_model_text, recorded_answer_frame

    own = {**CARD, "comment": "neither", "assumption": "Draft it meanwhile"}
    frame = "\n".join((  # 7.9.0's own bytes, spelled here by hand
        f"[Owner quiz answer] quiz q7 — asked {ASKED}, answered {CARD['answered_at']}.",
        "Question was: Publish exactly this reply?",
        "The owner answered in their own words without choosing an offered option. Verbatim: neither",
        "You continued under the assumption: Draft it meanwhile — judge yourself whether work has moved past the "
        "answered fork."))
    after = f"{OLD_LINK}\n[masked]"

    def read(text, reader="successor"):
        return mailbox_answer_model_text({"text": text, "msg_id": "quiz_answer:asker:q7", "quiz_delivery": {
            "task_id": "asker", "quiz_id": "q7",
            "answer_snapshot": {**own, "presence_contact": {"task_id": "asker"}}}}, reader)

    told = read(frame + after)
    assert told == recorded_answer_frame(own, asker="asker", reader="successor", model_input=True) + after
    assert "of task asker" in told and "You continued" not in told
    assert read(frame + after, "asker") == frame + after
    masked = frame.replace("neither", "[masked]") + after
    assert read(masked) == masked


def test_a_card_press_without_values_says_whose_text_its_label_is():
    from ouroboros.gateway.card_decision import card_input_frame

    record = {"card_id": "c1", "title": "Flights"}
    assert card_input_frame(record, "Book it", None) == (
        "[Card input] The owner pressed «Book it» on your card «Flights» (card c1). The label is your text; no words "
        "of their own.")
    assert card_input_frame(record, "Book it", None, author="t1").endswith(
        "that task t1 showed (card c1). The label is the text of task t1; no words of their own.")
    valued = card_input_frame(record, "Dates", {"from": "May 3"})  # typed values are their words: no such sentence
    assert "no words of their own" not in valued and '"from": "May 3"' in valued


def _drain_answer(tmp_path, block, ctx):
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message
    from ouroboros.owner_quiz import recorded_answer_frame

    letter = recorded_answer_frame(block, asker="asker", reader="asker")
    assert write_owner_message(tmp_path, letter, "asker", msg_id="quiz_answer:asker:q7", kind=KIND_QUIZ_ANSWER,
                               quiz_delivery={"task_id": "asker", "quiz_id": "q7", "answer_snapshot": block})
    messages = [{"role": "user", "content": "Draft the reply"}]
    from ouroboros.loop_messages import _initialize_owner_directives

    _initialize_owner_directives(ctx, messages)
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, "asker", None, set(), owner_ctx=ctx)
    return letter, messages


@pytest.mark.parametrize("block", [PRESS, WORDED], ids=["press", "press_with_words"])
def test_a_live_answer_stays_an_owner_input_and_only_words_are_their_words(tmp_path, block):
    from ouroboros import owner_words as ow
    from ouroboros.loop_messages import owner_input_revision, owner_reply_owed

    ctx = SimpleNamespace(task_id="asker")
    letter, messages = _drain_answer(tmp_path, block, ctx)
    [row] = [item for item in ctx._owner_directives if item.get("quiz_id") == "q7"]
    accepted_at = block["answered_at"]
    assert row["answer_accepted_at"] == accepted_at
    # Unchanged: counted, owed a reply, delivered to the asker at its next step as a typed row of my human's.
    assert owner_input_revision(ctx) == 1 and owner_reply_owed(ctx)
    frame = messages[-1]["content"]
    assert messages[-1]["_host_context_kind"] == "owner_words"
    rendered = ow.render_owner_words(ow.directive_owner_rows(ctx), audience="child")
    if block is WORDED:
        assert frame.count(COMMENT) == 1 and "as is its detail «Sends it now»" in frame and "Sends it now" not in letter
        assert (row["source"], row["content"]) == ("owner_quiz_answer", COMMENT)
        assert f"\n{COMMENT}\n" in rendered and ow.owner_words_contain(ctx, "but only after lunch")
        assert ow.cited_owner_basis(ctx, "but only after lunch")[0]["content"] == COMMENT
    else:
        assert frame == letter  # the older frame already puts the detail beside an uncommented press
        assert (row["source"], row["content"]) == ("owner_press", "1. Publish it")
        assert row["source"] in ow.OWNER_SOURCES and row["source"] not in ow.OWNER_WORD_SOURCES
        assert (f" · owner · owner_press of task asker · answer accepted {accepted_at} · msg quiz_answer:asker:q7]\n"
                "(host record: my human pressed "
                "«1. Publish it» and wrote no words; the label is the text of task asker)\n") in rendered
        assert not ow.owner_words_contain(ctx, "Publish it")  # the label is never cited or attested as their words
        basis, error = ow.cited_owner_basis(ctx, "Publish it")
        assert not error and basis["source"] == "owner_press" and basis["basis"] == "cited"
        assert basis["cited"] == "Publish it" and basis["msg_id"] == row["msg_id"] and basis["reply_to"] == row["reply_to"]
        assert ow.cited_owner_basis(ctx, "1. Publish it") == (basis, "")  # the label as its bubble shows it, with its number
        for other in ("Publish", "Not now", "Sends it now", "2. Publish it"):
            assert ow.cited_owner_basis(ctx, other)[0] is None
        assert not ow.owner_words_contain(SimpleNamespace(_owner_directives=[basis]), "Publish it")


def test_safety_reads_which_part_of_the_card_their_yes_is_about(tmp_path):
    """"This one you may do" beside a card of three acts permits none of them by name: Safety reads the part it quotes, as
    the host's line in the card, never as words of theirs."""
    from ouroboros import owner_words as ow

    block = {**CARD, "question": "Delete folder A, rename folder B, publish folder C?", "comment": "This one you may do.",
             "reply_excerpt": {"text": "rename folder B", "start_utf16": None}}
    ctx = SimpleNamespace(task_id="asker")
    _drain_answer(tmp_path, block, ctx)
    [row] = [item for item in ow.safety_sources(ctx) if item.get("quiz_id") == "q7"]
    assert (row["source"], row["content"]) == ("owner_quiz_answer", "This one you may do.") and "reply_citation" not in row
    assert row["reply_to"]["text"].endswith(
        "(host record: the owner's Reply quotes this part of the card, as their client reports it: \"rename folder B\")")
    assert ow.owner_words_contain(ctx, "This one you may do.") and not ow.owner_words_contain(ctx, "rename folder B")
    assert ow.cited_owner_basis(ctx, "rename folder B")[0] is None


def test_safety_still_reads_a_press_as_my_humans_answer_to_the_card():
    """Capability kept: the card check (protected ``safety._owner_yes``) releases a call whose words the answered card
    holds once and whose addressee it names on a typed line of its own, outside them (``card_recipient``); a press
    without words is still such an answer, a non-owner row carrying the same card is not, and a card that only names
    the person in its sentence answers nothing."""
    from ouroboros import safety
    from ouroboros.safety_evidence import locate_safety_quote, with_author
    from ouroboros.owner_words import answered_card_reply
    from ouroboros.safety_records import card_recipient

    alice = card_recipient("@alice")  # the host's line for an addressee outside every place (``_exit_subject``)
    card = {"quiz_id": "q9", "question": f"Send this?\n{alice}\nThanks, taking it up.", "state": "answered",
            "options": ["Send it", "Hold"], "answered_index": 0}
    row = {"source": "owner_press", "content": "1. Send it", "quiz_id": "q9", "reply_to": answered_card_reply(card, "a")}
    subject = lambda: ("Thanks, taking it up.", [alice], False, [alice])  # noqa: E731 - the host's resolved subject
    assert safety._owner_yes(SimpleNamespace(_owner_directives=[row]), subject) == "q9"
    peer = {**row, "source": "principal_task_message"}
    assert safety._owner_yes(SimpleNamespace(_owner_directives=[peer]), subject) == ""
    # the former card: the person named in a sentence, with no typed line for the addressee
    said = {**card, "question": "Send to @alice:\nThanks, taking it up."}
    sentence = {**row, "reply_to": answered_card_reply(said, "a")}
    assert safety._owner_yes(SimpleNamespace(_owner_directives=[sentence]), subject) == ""
    # They quote those very words, the addressee's line with them, and answer: the card still holds them once, as lines.
    marked = {**{key: card[key] for key in ("quiz_id", "question", "state", "options")}, "comment": "Yes, this",
              "reply_excerpt": {"text": card["question"], "start_utf16": None}}
    typed = {"source": "owner_quiz_answer", "content": "Yes, this", "quiz_id": "q9", "reply_to": answered_card_reply(marked, "a")}
    assert "quotes this part" in typed["reply_to"]["text"]
    assert safety._owner_yes(SimpleNamespace(_owner_directives=[typed]), subject) == "q9"
    # Pressed or typed, the same answer has two authors for the Supervisor, and only the typed one is quoted as their words.
    press, typed = (with_author({**row, "source": source}, {}) for source in ("owner_press", "owner_quiz_answer"))
    assert press["author"] != typed["author"]
    found = [locate_safety_quote(row["content"], {"occasion": {"retained_host_sources": True, "sources": [shown]}})
             for shown in (press, typed)]
    assert ["owner" in (hit["kind"], *hit.get("sources", ())) for hit in found] == [False, True]


@pytest.mark.parametrize("block", [PRESS, WORDED], ids=["press", "press_with_words"])
def test_program_choice_reaches_safety_and_an_inherited_corpus(tmp_path, block):
    from ouroboros import owner_words as ow
    from ouroboros.answer_facts import continued_card_lines
    from ouroboros.owner_relay import _pristine_form, _quote_body
    from ouroboros.safety_evidence import held_owner_source

    marker = "synthetic-program-fingerprint"
    ctx = SimpleNamespace(task_id="asker", current_chat_id=1)
    stored, messages = _drain_answer(tmp_path, {**block, "computer_offer": marker}, ctx)
    assert "your text" in stored and "the program's text" in messages[-1]["content"]

    rows = ow.directive_owner_rows(ctx)
    [answer] = [row for row in rows if (row.get("answer_input") or {}).get("quiz_id") == "q7"]
    address, inherited = _pristine_form(ctx, answer, ow._reply_bodies(rows))
    inherited["_owner_corpus_rebuilt"] = True
    safety = held_owner_source(address, inherited, tmp_path, {}, carried={"carried": True})
    assert safety["reply_to"]["author"] == "Host program"
    assert safety["reply_to"]["address"] == "quiz q7 of task asker"
    assert "1. Publish it (Sends it now)" in safety["reply_to"]["text"]
    child = ow.render_owner_words(rows, audience="child")
    assert "[Host program: the message my human replied to" in child
    late = _quote_body(inherited, "[Inherited owner input]")
    if block is WORDED:
        assert safety["content"] == COMMENT and late.count(COMMENT) == 1
    else:
        assert "the label is the program's text" in child and "the label is the program's text" in late
    assert marker not in child + late + str(safety)
    # Recovery can get back the accepted block from a mailbox even if it did not yet have a projected Reply.
    from ouroboros.owner_source import carded
    recovered = carded({"content": safety["content"], "source": safety["source"]},
                      {"quiz_delivery": {"task_id": "asker", "answer_snapshot": {**block, "computer_offer": marker}}})
    assert recovered["reply_to"]["author"] == "Host program"
    assert "the program's text" in continued_card_lines(recovered)[2] and marker not in str(recovered)


@pytest.mark.parametrize("changed", [False, True])
def test_a_held_program_choice_can_correct_only_its_own_legacy_signature(tmp_path, changed):
    from copy import deepcopy

    from ouroboros.owner_relay import owner_row_address
    from ouroboros.owner_words import answered_card_reply, directive_owner_rows, render_owner_words, safety_sources

    held = {"direction": "system", "type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "asker",
            "chat_id": 1, "ts": PRESS["answered_at"], "carried": {}, "text": "1. Publish it",
            "quiz": {**PRESS, "computer_offer": "synthetic-marker"}}
    key = owner_row_address(held)
    prior = answered_card_reply(PRESS, "asker")
    if changed:
        prior["text"] += "\nA different qualification."
    recorded = {"source": "owner_press", "source_task_id": "asker", "msg_id": key, "quiz_id": "q7",
                "content": held["text"], "reply_to": prior, "carried": True}
    ctx = SimpleNamespace(task_id="reader", drive_root=tmp_path, current_chat_id=7,
                          _held_owner_messages={key: held}, _owner_directives=[deepcopy(recorded)])
    child = render_owner_words(directive_owner_rows(ctx), audience="child")
    assert ("the label is the program's text" in child) is not changed
    [seen] = safety_sources(ctx)
    assert seen["reply_to"] == (prior if changed else {**prior, "author": "Host program"})
    assert ctx._owner_directives == [recorded]


@pytest.mark.parametrize("block", [PRESS, WORDED], ids=["press", "with-comment"])
@pytest.mark.parametrize("change", ["none", "body", "identity", "words"])
def test_live_program_answer_refreshes_only_its_exact_legacy_reply(tmp_path, block, change):
    from copy import deepcopy

    from ouroboros.owner_words import answered_card_reply, directive_owner_rows, render_owner_words, safety_sources

    program = {**block, "computer_offer": "synthetic-marker"}
    held = {"direction": "system", "type": "quiz_answer", "source": "owner_quiz_answer", "task_id": "asker",
            "chat_id": 1, "ts": block["answered_at"], "client_message_id": "accepted-quiz",
            "text": block.get("comment", "1. Publish it"), "quiz": program}
    ctx = SimpleNamespace(task_id="asker", drive_root=tmp_path, current_chat_id=1)
    _drain_answer(tmp_path, {**program, "delivery": {"answer_row": held}}, ctx)
    [live] = [row for row in ctx._owner_directives if row.get("quiz_id") == "q7"]
    assert live.get("row_sha256") and not live.get("carried") and live["msg_id"] == "quiz_answer:asker:q7"
    live["reply_to"] = answered_card_reply(block, "asker")
    if change == "body":
        live["reply_to"]["text"] += "\nDifferent condition."
    elif change == "identity":
        live["row_sha256"] = "a" * 64
    elif change == "words":
        live["content"] += " changed answer"
    historical = deepcopy(ctx._owner_directives)
    expected = (answered_card_reply(program, "asker") if change == "none" else live["reply_to"])
    [item] = [row for row in safety_sources(ctx) if row.get("quiz_id") == "q7"]
    assert item["reply_to"] == expected and item["content"] == live["content"]
    shown = render_owner_words(directive_owner_rows(ctx), audience="child")
    assert ("[Host program: the message my human replied to" in shown) is (change == "none")
    assert ctx._owner_directives == historical


def test_the_wake_line_reads_a_press_as_an_act_and_words_as_words():
    from ouroboros import consciousness_wake as wake

    now = datetime.datetime.fromisoformat("2026-11-13T20:00:00+00:00").timestamp()
    pressed = wake._answered_card_line("asker", "q7", PRESS, now=now)
    assert ("The owner pressed option 1 and wrote no words. The label «Publish it» is the text of task asker, as is "
            f"its detail «Sends it now», from when it asked ({ASKED}).") in pressed
    worded = wake._answered_card_line("asker", "q7", WORDED, now=now)
    assert (f"(«Publish it», the text of task asker, as is its detail «Sends it now») and wrote: {COMMENT}; "
            "question: ") in worded
    assert worded.count(COMMENT) == worded.count("Sends it now") == 1
    assert "wrote no words" not in worded and "chose option" not in pressed + worded


def test_continue_reads_a_press_as_an_act_with_its_card_and_without_one():
    from ouroboros.answer_facts import answered_card, answered_card_reply, continued_card_lines as _card_lines
    from ouroboros.owner_continue import owner_corpus_rows, work_order_text
    from ouroboros.owner_words import FIELD, governing_words_for_schedule, render_owner_words

    # An earlier Continue could keep the selected label and detail without retaining the quiz's type.
    saved = answered_card({**PRESS, "computer_offer": "synthetic-program-fingerprint"}, "1. Publish it")
    assert saved and "computer_offer" not in saved
    flat = {"source": "owner_press", "content": "1. Publish it", "source_task_id": "asker", "quiz_id": "q7",
            "pressed": "1. Publish it", "answer_accepted_at": PRESS["answered_at"]}
    compact = {**flat, "card": saved}
    with_card = _card_lines(compact)
    assert with_card[0].startswith("- Card q7 of task asker")
    assert "The label «Publish it» is text from the recorded card, as is its detail «Sends it now»" in with_card[2]
    for row, author, label_author in (
        (compact, "an unrecorded author", "text from the recorded card"),
        ({**compact, "reply_to": answered_card_reply(PRESS, "asker")}, "Ouroboros, task asker", "the text of task asker"),
        ({**compact, "reply_to": answered_card_reply({**PRESS, "computer_offer": True}, "asker")},
         "Host program", "the program's text"),
        (flat, None, "text from the recorded card"),
    ):
        corpus = owner_corpus_rows({"later": [row]})
        [reading] = corpus
        assert (reading["source"], reading["content"], reading["answer_accepted_at"]) == (
            "owner_press", "1. Publish it", PRESS["answered_at"])
        ctx = SimpleNamespace(task_id="successor", _owner_directives=corpus)
        child = render_owner_words(governing_words_for_schedule(ctx)[FIELD], audience="child")
        assert f"(host record: my human pressed «1. Publish it» and wrote no words; the label is {label_author})" in child
        if author is None:
            assert "reply_to" not in reading and "Sends it now" not in child
        else:
            assert reading["reply_to"] == {**answered_card_reply(PRESS, "asker"), "author": author}
            assert f"[{author}: the message my human replied to" in child
            assert "1. Publish it (Sends it now)" in child
    worded = _card_lines({"source": "owner_quiz_answer", "content": COMMENT, "source_task_id": "asker",
                          "card": answered_card(WORDED, COMMENT)})
    assert f"(«Publish it», text from the recorded card, as is its detail «Sends it now») and wrote: {COMMENT} (answered " in worded[2]
    # The mail row carries the kind its writer recorded (``owner_text``): that makes it my human's words here, and the
    # same row without one reads neutrally (``tests/test_owner_continue.py``).
    text = work_order_text("pred", "round_limit", {"later": [
        {"source": "owner_press", "content": "1. Publish it", "ts": "T1"},
        {"source": "owner_mailbox", "content": "Ship it on Friday", "ts": "T2", "mail_kind": "owner_text"}]})
    assert ("- T1 (host record: the owner pressed «1. Publish it» and wrote no words; the label is the asking task's "
            "text)") in text
    assert "- T2 Ship it on Friday" in text and "- T1 1. Publish it" not in text


@pytest.mark.parametrize("block", [PRESS, WORDED], ids=["press", "press_with_words"])
@pytest.mark.parametrize("by_program", [False, True], ids=["task-authored", "program-authored"])
def test_a_carried_answer_reaches_a_member_as_an_act_or_as_their_words(block, by_program):
    from ouroboros.owner_relay import _quote_body

    fingerprint = "synthetic-program-fingerprint"
    quiz = {**block, "computer_offer": fingerprint} if by_program else block
    row = {"type": "quiz_answer", "task_id": "asker", "quiz": quiz, "direction": "system", "chat_id": 1,
           "client_message_id": "quiz_answer:asker:q7", "ts": block["answered_at"]}
    body = _quote_body(row, "[Owner words quoted verbatim; handle h]")
    words = body.split("\n[Host question frame]\n")[0].partition("\n")[2]
    if block is WORDED:
        assert words == COMMENT and body.count(COMMENT) == 1
    elif by_program:
        assert words == ""  # the exact press is in the host frame, outside the owner's words
    else:
        assert words == ("(host record: my human pressed «1. Publish it» and wrote no words; the label is the text of "
                         "task asker)")
    author = "the program's text" if by_program else "the text of task asker"
    assert f"{author}, as is its detail «Sends it now»" in body and fingerprint not in body


@pytest.mark.parametrize("door, reference", [
    ("late quiz answer", {"late_answer": {"task_id": "elm-desk", "quiz_id": "elm-map"}}),
    ("living submission", {"card_press": {"task_id": "elm-desk", "card_id": "card_0123456789abcdef", "request_id": "elm-press"}}),
])
def test_first_turn_guide_names_the_source_of_each_unavailable_input(tmp_path, door, reference):
    from ouroboros.loop_messages import _initialize_owner_directives

    origin = {"origin_message_ref": {"chat_id": 3, "client_message_id": "elm-opening"}}
    ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={**origin, **reference})
    _initialize_owner_directives(ctx, [{"role": "user", "content": "Elm map"}])
    [unavailable] = ctx._owner_directives
    assert unavailable["source"] == "owner_card_input"
    typed = SimpleNamespace(drive_root=tmp_path, task_metadata=origin)
    _initialize_owner_directives(typed, [{"role": "user", "content": unavailable["content"]}])
    assert typed._owner_directives[0]["source"] == "initial_user"
    sentences = " ".join(_initialize_owner_directives.__doc__.split()).lower().split(". ")
    assert any(door in sentence and f"``{unavailable['source']}``" in sentence for sentence in sentences)


# --- a form saved without its typed fields (#3769): its values are data, its authorship not recorded ---------------

LEGACY_FORM = {"card_id": "card_5a5b5c5d5e5f6061", "submitted_values": {"tea": "Молочный улун", "note": "без льда"}}


def test_a_form_recorded_without_its_typed_fields_offers_no_span_to_a_quote():
    from ouroboros.answer_facts import word_spans

    flattened = "Молочный улун\nбез льда"
    assert word_spans(flattened, LEGACY_FORM) == ()
    assert word_spans(flattened, {"card_id": LEGACY_FORM["card_id"]}) == (), "an older record that flattened its values"
    assert word_spans("no ice", {}) == ("no ice",), "an ordinary message stays whole"


def test_historical_work_order_keeps_the_old_tea_field_line_exactly():
    """Check historical rendering of the fixed pre-#3769 field line, not authority or a historical dispatch."""
    from ouroboros.owner_words import words_block
    from ouroboros.subagent_work_order import _old_form_text

    # Use the existing legacy tea data without asserting how any of it was entered. The old field line
    # is a literal from the old format: non-ASCII JSON, no current provenance suffix.
    row = {"source": "owner_card_input", "text": "Tea order recorded.",
           "answer_input": {"submitted_values": LEGACY_FORM["submitted_values"]}}
    old_line = '[Host record: submitted fields (JSON): {"tea": "Молочный улун", "note": "без льда"}]'
    historical = words_block(row, typed_stamps=False, form_text=_old_form_text)
    assert historical == "[owner · owner_card_input]\nTea order recorded.\n" + old_line
    assert words_block(row).splitlines()[-1] == old_line[:-1] + "; independently entered fields: not recorded]"


def test_a_project_opening_saved_from_such_a_form_shows_its_values_as_data_and_claims_no_authorship():
    from ouroboros.answer_facts import OWNER_CARD_INPUT
    from ouroboros.project_dialogue import opening_input, opening_view, opening_words

    saved = {"source": "owner_mailbox", "content": "Молочный улун\nбез льда", "source_task_id": "tea-desk",
             "pressed": "Order", **LEGACY_FORM}
    typed = opening_input(None, None, retained=saved)
    assert typed["source"] == OWNER_CARD_INPUT and typed["submitted_values"] == LEGACY_FORM["submitted_values"]
    assert "not recorded" in typed["content"] and "без льда" not in typed["content"]
    origin = {"ref": {"ts": "2026-11-29T09:00:00+00:00"}, "text": "Order", "source_input": saved}
    item = opening_words(origin)
    assert item["source"] == OWNER_CARD_INPUT and item["reply_to"]["submitted_values"] == LEGACY_FORM["submitted_values"]
    view = opening_view(origin)
    assert view["text"].startswith("(host record: Card input received: «Order» pressed")
    assert "wrote no words" not in view["text"] and "без льда" not in view["text"]
    assert any(line.startswith("[Host record: submitted fields (JSON): ") and "без льда" in line for line in view["host_lines"])


@pytest.mark.parametrize("claim_first", [False, True])
def test_a_carried_account_of_such_a_form_never_stands_for_the_hosts_reading_of_it(claim_first):
    from ouroboros.answer_facts import unrecorded_entry_text
    from ouroboros.owner_words import _deduped, _words_rows, words_block

    card = {"address": f"card {LEGACY_FORM['card_id']} of task tea-desk", "author": "Ouroboros, task tea-desk",
            "text": "Tea\nOrder", "pressed_label": "Order", **LEGACY_FORM}
    digest = "ab" * 32
    reading = {"source": "owner_card_input", "content": unrecorded_entry_text("Order"), "reply_to": card,
               "row_sha256": digest, "ts": "2026-11-29T09:00:00+00:00", "msg_id": "tea-1"}
    claim = {**reading, "source": "owner_mailbox", "content": "Молочный улун\nбез льда"}  # carried before #3769
    rows = [*_words_rows(claim, carrier="ctx", task_id="t"), *_words_rows(reading, carrier="binding", task_id="t")] \
        if claim_first else [*_words_rows(reading, carrier="ctx", task_id="t"), *_words_rows(claim, carrier="owner_corpus", task_id="t")]
    [words] = [row for row in _deduped(rows) if row["source"] != "reply_target"]
    if not claim_first:  # the carried account never replaces the host's reading
        assert (words["source"], words["text"]) == ("owner_card_input", unrecorded_entry_text("Order"))
    # Whichever stands, it prints its values as data and claims no authorship.
    words_part, data = words_block(words).split("[Host record: submitted fields (JSON): ", 1)
    assert "whether any of them was typed is not recorded" in words_part and "без льда" not in words_part
    assert "без льда" in data and "wrote no words" not in words_part


def test_the_same_saved_tea_order_keeps_a_known_empty_entry_over_legacy_data():
    from ouroboros.answer_facts import retained_reads_more
    from ouroboros.project_dialogue import opening_view

    values = {"tea": "Молочный улун", "note": "без льда"}
    legacy = {"source": "owner_card_input", "content": "Recorded tea order", "source_task_id": "tea-desk",
              "card_id": LEGACY_FORM["card_id"], "pressed": "Order", "submitted_values": values}
    accepted = {**legacy, "source": "owner_press", "content": "Order", "entered_fields": []}
    assert retained_reads_more(legacy, accepted)
    assert not retained_reads_more(accepted, legacy)
    assert not retained_reads_more(legacy, {"source": "owner_card_input", "content": "Unavailable"})
    view = opening_view({"text": "Order", "source_input": accepted})
    assert view["source"] == "owner_press"
    assert any("independently entered fields: []" in line for line in view["host_lines"])
    assert "no quotable form text was recorded" in view["text"] and "wrote no words" not in view["text"]
    assert retained_reads_more({k: v for k, v in accepted.items() if k != "content"}, accepted)
    empty_old, empty_new = {**legacy, "submitted_values": {}}, {**accepted, "submitted_values": {}}
    assert retained_reads_more(empty_old, empty_new)
    unknown = opening_view({"text": "Order", "source_input": empty_old})
    assert "wrote no words" not in unknown["text"]
    assert any("fields (JSON): {}; independently entered fields: not recorded" in line for line in unknown["host_lines"])
    assert not retained_reads_more(legacy, {**accepted, "card_id": "card_different"})
    assert not retained_reads_more(legacy, {**accepted, "submitted_values": {"tea": "зелёный"}})


def test_memory_shows_my_humans_part_of_an_answer_and_keeps_the_card_behind_its_address(tmp_path):
    """A stored answer row repeats the whole card in the host's frame. My memory shows what they pressed and typed, or
    which files they sent instead of words, and an address names the length of their own words, never the card's."""
    from ouroboros import memory_view as mv
    from ouroboros.owner_quiz import recorded_answer_frame
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared
    from tests.test_memory_view_room import MAIN_TASK, _addr, _install, _ts, _view

    _install(tmp_path)
    files = [{"name": "plan.pdf", "upload": "u1", "mime": "application/pdf", "size": 10}]
    question = "How should the archive hall be counted? " * 80
    said = {"pressed": {"answered_index": 0}, "worded": {"answered_index": 0, "comment": COMMENT},
            "free": {"comment": "Neither, ask Mira."}, "files": {"attachments": files}}
    rows = {}
    for minute, (name, part) in enumerate(said.items(), 41):
        block = {**CARD, "quiz_id": name, "question": question, **part}
        rows[name] = shared.msg(_ts(minute), recorded_answer_frame(block, asker="root4"), direction="system",
                                type="quiz_answer", source="owner_quiz_answer", task_id="root4", quiz=block,
                                client_message_id=f"quiz_answer:root4:{name}")
        assert question.strip() in rows[name]["text"]  # the store keeps the card whole
    shared.append(tmp_path / "logs" / "chat.jsonl", *rows.values())
    snapshot, text = _view(tmp_path, MAIN_TASK)
    drawn = {item["address"]: item for item in snapshot.room["lane1"]}
    shown = {name: drawn[_addr(row)] for name, row in rows.items()}
    asked = "my question «How should the archive hall be counted? …»"
    assert {name: item["line"].removeprefix(item["head"] + " ") for name, item in shown.items()} == {
        "pressed": f"[answer to {asked}] chose (1) Publish it",
        "worded": f'[answer to {asked}] chose (1) Publish it — "{COMMENT}"',
        "free": f'[answer to {asked}] own answer: "Neither, ask Mira."',
        "files": f"[answer to {asked}] answered with files only, no words and no offered option: plan.pdf"}
    assert all(item["owner_side"] for item in shown.values())
    sizes = {name: mv._row_pointer(item, "words").removeprefix(item["head"]) for name, item in shown.items()}
    assert sizes["worded"] == f" (words, {len(COMMENT)} chars — read by address)"
    assert sizes["free"] == " (words, 18 chars — read by address)"
    assert sizes["pressed"] == sizes["files"] == " (a card, no words — read by address)"  # a label is not their words
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader01", current_chat_id=1)
    address = _addr(rows["files"])
    assert question.strip() in _memory_read(ctx, room_id="1", rows=True, **{"from": address, "to": address})
