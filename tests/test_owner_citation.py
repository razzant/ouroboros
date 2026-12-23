"""My human's word by its address: one opener for every door that needs it, for a place's note and for Safety.

Each guard is judged both ways: their stored message or press opens wherever it was said, and another author's row, a
retelling or a link alone moves nothing. Synthetic rooms and rows; the store, the registry, the prompt build and the
place document are real, only the Supervisor's model call is scripted.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, places
from ouroboros.chat_chain import format_address, row_address
from ouroboros.owner_citation import OWNER_EVIDENCE, SHOWN, cited_owner_basis, evidence_refusal, row_at, shown_rows
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture

WORDS = "Roll the catalogue out on stand four tonight."
ASKED = "Stand four is ready. What shall I do?"
RUN = {"cmd": "catalogue-fixture apply stand-four"}


def _said(root, text=WORDS, **row):
    """One stored row; its address as every reader prints it."""
    row = {"chat_id": 1, "direction": "in", "ts": "2026-03-04T10:12:05+00:00", "text": text,
           "client_message_id": f"m-{text[:12]}", **row}
    dialogue_store.append(root, "chat", row)
    return format_address(row_address(row))


def _pressed(root, question=ASKED, options=("Roll it out", "Wait"), index=0, *, minute=20, **quiz):
    """An answered card as the owner's door records it: a press, with no words unless ``comment`` is given."""
    at = f"2026-03-04T10:{minute}:00+00:00"
    return _said(root, "[Owner quiz answer]", direction="system", type="quiz_answer", source="owner_quiz_answer", ts=at,
                 task_id="asker", client_message_id=f"quiz_answer:asker:q{minute}", quiz={
                     "quiz_id": f"q{minute}", "question": question, "options": list(options), "answered_index": index,
                     "asked_at": "2026-03-04T10:00:00+00:00", "answered_at": at, "state": "answered", **quiz})


def _work(root, **metadata):
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="work", current_chat_id=7)
    ctx.task_metadata, ctx._owner_directives, ctx.messages = {"work_kind": "owner", **metadata}, [], []
    return ctx


@pytest.fixture
def work(tmp_path):
    return _work(tmp_path)


def test_an_address_opens_my_humans_message_or_press_and_nobody_elses(tmp_path, work):
    message, press = _said(tmp_path), _pressed(tmp_path)
    assert row_at(work, message)[0]["text"] == WORDS and row_at(work, f" {press} ")[0]["type"] == "quiz_answer"
    mine = _said(tmp_path, "Rolled out.", direction="out", client_message_id="a1")
    notice = _said(tmp_path, "Restarted.", system_type="host_notice", client_message_id="s1")
    secret = _pressed(tmp_path, minute=31, secret_request={"plugin_name": "p"}, secret_outcome={"event": "saved"})
    for address in (mine, notice, secret):
        row, why = row_at(work, address)
        assert row is None and "not my human's own message or answer" in why, address
    for address, why in ((message[:-1] + ("0" if message[-1] != "0" else "1"), "no stored row"), ("Main, this morning", "row:<chat_id>")):
        assert row_at(work, address)[0] is None and why in row_at(work, address)[1]
    spoken = _said(tmp_path, "Publish it.", source="live_call", client_message_id="call:heard:1")  # a recognition, maybe corrected later
    assert row_at(work, spoken)[0] is None and "speech heard in a call" in row_at(work, spoken)[1]
    photo = _said(tmp_path, "(photo)", text_placeholder=True, client_message_id="photo-1")
    assert row_at(work, photo) == (None, "that message holds no words of theirs, only a file")
    work.task_contract = {"disabled_tools": ["memory_read"]}  # a focus shows only what it may read itself
    assert row_at(work, message) == (None, "this work may not read that row with memory_read")


def _in_place(root, text=WORDS, *, ident="77.1", minute=12, actor="U-anna", thread="77.1", id_only=False, **message):
    """A connected chat's stored event by an account that chat confirms as my human's; its address."""
    from ouroboros.held_note_sources import room_of
    from ouroboros.presence_history import source_order_block

    received = f"2026-03-04T10:{minute}:09+00:00"
    message = {"message_id": ident, "sent_at": f"2026-03-04T10:{minute}:05+00:00", **message}
    route = {"provider": "slack", "account_id": "T1", "conversation_id": "C-blue", "thread_id": thread}
    place = _place(root, "active")
    if not place.owner_accounts:
        places.edit_place(root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="U-anna", account_id="T1")
    return _said(root, text, chat_id=room_of(route), ts=received, source="presence:slack", type="place_arrival",
                 place_id=place.place_id, client_message_id=f"ev-{ident}-{minute}", transport={
                     **route, "actor": {"id" if id_only else "platform_actor_id": actor, "display_name": "Anna"}, "conversation": {}, "message": message},
                 source_order=source_order_block(message, received=received))


GONE, ASSIGNED = {"subtype": "message_deleted"}, {"non_text": [{"kind": "state_change", "description": "Assigned Boris."}]}


@pytest.mark.parametrize("change", ["edited", "deleted", "deleted without its thread", "its number as a number", "revised under a new id",
                                    "deleted after a copy under a new id"])
def test_a_message_changed_or_deleted_later_opens_only_as_it_stands(tmp_path, work, change):
    """A connected chat stores a change as a row of its own; the row it changed stays, and stops being his word."""
    ident = "77.3" if "without" in change else "77" if "number" in change else "77.1"
    first = _in_place(tmp_path, ident=ident)
    assert row_at(work, first)[0]["text"] == WORDS and evidence_refusal(work, first) is None
    _in_place(tmp_path, "Thanks!", ident="77.2", minute=13)  # his next message changes nothing, nor does the same text again,
    _in_place(tmp_path, ident=ident, minute=14, subtype="message_changed")
    _in_place(tmp_path, "", ident=ident, minute=15, actor="U-peer", reaction={"schema_version": 1, "change": "add"})  # a gesture,
    _in_place(tmp_path, "", ident=ident, minute=16, actor="U-peer", previous_source_event_id=f"ev-{ident}-12", **ASSIGNED)  # a state
    assert row_at(work, first)[0]
    now = {"edited": lambda: _in_place(tmp_path, "Do not roll it out.", minute=17),
           "deleted": lambda: _in_place(tmp_path, "", minute=17, actor="U-moderator", **GONE),
           "deleted without its thread": lambda: _in_place(tmp_path, "", ident=ident, minute=17, thread="", **GONE),
           "its number as a number": lambda: _in_place(tmp_path, "Hold on.", ident=77, minute=17),
           "revised under a new id": lambda: _in_place(tmp_path, "Not yet.", ident="", minute=17, previous_source_event_id="ev-77.1-12"),
           "deleted after a copy under a new id": lambda: _in_place(tmp_path, "", ident="", minute=19, previous_source_event_id="ev-77.1-14",
                                                                    event_kind="message_deleted")}[change]()
    _in_place(tmp_path, "", ident=ident, minute=18, actor="U-peer", **ASSIGNED)  # a state after the change hides neither
    assert row_at(work, first) == (None, f"that message was changed or deleted later, by {now}")
    assert cited_owner_basis(work, first)[0] is None and WORDS not in json.dumps(shown_rows(work), ensure_ascii=False)
    assert bool(row_at(work, now)[0]) is ("deleted" not in change)  # its current version is citable itself


def test_a_program_is_not_him_an_apps_post_is_shown_as_one_and_his_reply_brings_its_question(tmp_path, work):
    assert "a program's" in row_at(work, _in_place(tmp_path, ident="8.2", is_automatic_forward=True))[1]
    assert row_at(work, _in_place(tmp_path, ident="8.3", actor="U-peer"))[0] is None  # another person there
    app = _in_place(tmp_path, ident="8.1", provider_facts={"posted_via_app": True})  # he, or a program, wrote through it
    assert row_at(work, app)[0] is None and "an app posted" in cited_owner_basis(work, app)[1]
    assert evidence_refusal(work, app) is None and "posted by an app for it" in shown_rows(work)[-1]["author"]
    yes = _in_place(tmp_path, "Yes.", ident="8.4", thread="8.4", reply_to_message={
        "message_id": "8.0", "text": "Keep it private?", "from": {"id": 5, "first_name": "Boris"}})
    basis, error = cited_owner_basis(work, yes)
    assert not error and basis["source"] == "place_owner" and basis["ts"] == "2026-03-04T10:12:05+00:00"
    assert basis["reply_to"]["text"] == "Keep it private?" and "Boris" in basis["reply_to"]["author"]
    assert evidence_refusal(work, yes) is None and shown_rows(work)[-1]["reply_to"] == basis["reply_to"]


def test_a_shown_place_message_brings_his_later_words_in_its_thread_as_they_stand(tmp_path, work):
    """One he added, one he changed, one he took back; nobody else's, no other thread's, and each once."""
    first = _in_place(tmp_path)
    assert evidence_refusal(work, first) is None
    [alone] = shown_rows(work)
    assert "no stored fact proves that they typed it" in alone["host_note"] and "posted by an app" not in alone["author"]
    _in_place(tmp_path, "Better not.", ident="77.2", minute=13, actor="U-peer")
    added = _in_place(tmp_path, "Without the prices.", ident="77.3", minute=14)
    _in_place(tmp_path, "And tell Boris.", ident="77.4", minute=15)
    changed = _in_place(tmp_path, "And tell nobody.", ident="77.4", minute=16, subtype="message_changed")
    # Taken back: by a deletion without words, by one that lost its thread, by one that repeats what it took away.
    for ident, thread, repeated in (("77.5", "77.1", ""), ("77.6", "77.6", ""), ("77.7", "77.1", "Wait a day.")):
        _in_place(tmp_path, "Wait a day.", ident=ident, minute=17)
        _in_place(tmp_path, repeated, ident=ident, minute=18, thread=thread, **GONE)
    _in_place(tmp_path, "Lunch?", ident="90.1", minute=19, thread="90.1")
    apart = _in_place(tmp_path, "In the evening.", ident="78.1", minute=20, thread="77.1")
    assert [(row["msg_id"], row["content"]) for row in shown_rows(work)] == [
        (first, WORDS), (added, "Without the prices."), (changed, "And tell nobody."), (apart, "In the evening.")]
    assert all(f"in the thread of {first}, after it was sent" in row["author"] and "host_note" not in row for row in shown_rows(work)[1:])
    assert evidence_refusal(work, added) is None  # shown by itself too: still once, and nothing before it follows it
    assert [row["msg_id"] for row in shown_rows(work)] == [first, added, changed, apart]


def test_what_arrived_out_of_order_stands_by_when_it_was_written(tmp_path, work):
    """A connector may deliver a change before the message it changes, and an old message after a new one."""
    at = "2026-03-04T10:{}:05+00:00".format
    _in_place(tmp_path, "Not the blue one.", ident="60.2", minute=40, subtype="message_changed", sent_at=at(30), edited_at=at(39))
    late = _in_place(tmp_path, "The blue one too.", ident="60.2", minute=41, sent_at=at(30))
    assert "changed or deleted later" in row_at(work, late)[1]  # the older version came last and is not his word now
    before = _in_place(tmp_path, "Ask Boris first.", ident="60.1", minute=42, sent_at=at(29))
    first = _in_place(tmp_path, ident="60.3", minute=43, sent_at=at(31))
    _in_place(tmp_path, "Ask Boris first, then me.", ident="60.0", minute=44, sent_at=at(28))  # sent before it, stored after
    assert evidence_refusal(work, first) is None
    [shown, changed] = shown_rows(work)
    assert shown["msg_id"] == first and (changed["content"], changed["edited_at"]) == ("Not the blue one.", at(39))
    rewritten = _in_place(tmp_path, "Ask nobody.", ident="60.1", minute=50, subtype="message_changed", sent_at=at(29), edited_at=at(49))
    assert [row["msg_id"] for row in shown_rows(work)][-1] == rewritten and row_at(work, before)[0] is None


def test_a_version_counts_by_the_moment_it_was_written_and_only_when_the_words_changed(tmp_path, work):
    """An edit back to the old words, a time told in another zone and a link's preview: none lets an older version stand."""
    def edit(text, ident, minute, sent, at=None):
        return _in_place(tmp_path, text, ident=ident, minute=minute, subtype="message_changed", sent_at=f"2026-03-04T10:{sent}:05+00:00",
                         **({"edited_at": at} if at else {}))

    first = _in_place(tmp_path)
    stop = _in_place(tmp_path, "Stop.", ident="71.1", minute=13)
    edit("Stop.", "71.1", 15, 13, "2026-03-04T10:15:00+00:00")
    go = edit("Go.", "71.1", 16, 13, "2026-03-04T10:14:00+00:00")  # written before the edit back, delivered after it
    _in_place(tmp_path, "Wait.", ident="71.2", minute=21)
    ship = edit("Ship it.", "71.2", 22, 21, "2026-03-04T13:22:00+03:00")
    cancel = edit("Cancel it.", "71.2", 24, 21, "2026-03-04T10:24:00+00:00")
    _in_place(tmp_path, "Later: <link>", ident="71.3", minute=25)
    now = edit("Now: <link>", "71.3", 26, 25, "2026-03-04T10:26:00+00:00")
    edit("Later: <link>", "71.3", 27, 25)  # the first version's preview, dated by nobody
    _in_place(tmp_path, "Start.", ident="71.4", minute=28)
    hold = edit("Hold.", "71.4", 30, 28, "2026-03-04T10:29:00.900000+00:00")  # within one second of the next, delivered before it
    edit("Hurry.", "71.4", 31, 28, "2026-03-04T10:29:00.100000+00:00")
    assert evidence_refusal(work, first) is None
    assert [row["content"] for row in shown_rows(work)] == [WORDS, "Stop.", "Cancel it.", "Now: <link>", "Hold."]
    assert [bool(row_at(work, address)[0]) for address in (stop, go, ship, cancel, now, hold)] == [True, False, False, True, True, True]


def test_the_opener_of_a_thread_and_an_earlier_message_count_once_changed_and_are_told_as_earlier(tmp_path, work):
    """A direct chat keeps the message that opened a thread in its flow, and nothing else there belongs to the thread.
    What an earlier message was before tells whether its words changed and whose it is."""
    _in_place(tmp_path, "Posted by a channel.", ident="50.0", minute="09", thread="50.1", is_automatic_forward=True)
    _in_place(tmp_path, "Shall we roll it out?", ident="50.1", minute=10, thread="")
    _in_place(tmp_path, "Not before the review: <link>", ident="50.2", minute=11, thread="50.1")
    first = _in_place(tmp_path, "Reviewed. Go on.", ident="50.3", minute=12, thread="50.1")
    _in_place(tmp_path, "Lunch at one?", ident="51.1", minute=13, thread="")
    assert evidence_refusal(work, first) is None
    [alone] = shown_rows(work)
    assert "later words elsewhere were not searched" in alone["host_note"]
    changed = {"subtype": "message_changed"}
    _in_place(tmp_path, "Not before the review: <link>", ident="50.2", minute=14, thread="50.1", sent_at="2026-03-04T10:11:05+00:00",
              **changed)  # its preview, after the permission: no change
    _in_place(tmp_path, "Roll nothing out.", ident="50.1", minute=15, thread="", sent_at="2026-03-04T10:10:05+00:00",
              edited_at="2026-03-04T10:15:00+00:00", **changed)
    _in_place(tmp_path, "Shall we roll it out?", ident="50.1", minute=16, thread="", sent_at="2026-03-04T10:10:05+00:00", **changed)
    _in_place(tmp_path, "Posted by a channel, corrected.", ident="50.0", minute=17, thread="50.1", sent_at="2026-03-04T10:09:05+00:00",
              edited_at="2026-03-04T10:17:00+00:00", **changed)
    told, shown, opener = shown_rows(work)
    assert (shown["msg_id"], opener["content"]) == (first, "Roll nothing out.") and told["content"].startswith("1 written or changed")
    assert opener["author"].endswith(f"an earlier one in the thread of {first}, changed since")


def test_words_of_the_same_second_are_later_ones_also_beside_a_message_shown_by_its_edit(tmp_path, work):
    """A chat whose clock counts seconds and whose connector numbers nothing: the message itself, not its edit, sets the moment."""
    same = {"sent_at": "2026-03-04T10:40:05+00:00"}
    _in_place(tmp_path, "Roll it out", ident="74.1", minute=40, **same)
    second = _in_place(tmp_path, "But not today.", ident="74.2", minute=41, **same)
    shown = _in_place(tmp_path, "Roll it out.", ident="74.1", minute=42, event_kind="edited_message",
                      edited_at="2026-03-04T10:42:00+00:00", **same)
    assert evidence_refusal(work, shown) is None and [row["msg_id"] for row in shown_rows(work)] == [second, shown]


def test_a_post_of_mine_or_of_a_program_stays_one_when_its_edit_does_not_say_so(tmp_path, work):
    """Its original tells whose a message is: a later event may have lost the mark or the message's own id."""
    from ouroboros.own_sends import own_sends_path

    own_sends_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    own_sends_path(tmp_path).write_text(json.dumps({"schema_version": 1, "sent": [
        {"conversation_id": "C-blue", "message_id": "73.1"}]}), encoding="utf-8")
    first = _in_place(tmp_path)
    _in_place(tmp_path, "Posted by me.", ident="73.1", minute=20)
    mine = _in_place(tmp_path, "Posted by me, corrected.", ident="", minute=21, sent_at="2026-03-04T10:20:05+00:00",
                     previous_source_event_id="ev-73.1-20", event_kind="edited_message")
    _in_place(tmp_path, "Posted by a channel.", ident="73.2", minute=22, is_automatic_forward=True)
    program = _in_place(tmp_path, "Posted by a channel, corrected.", ident="73.2", minute=23, sent_at="2026-03-04T10:22:05+00:00",
                        subtype="message_changed")
    assert evidence_refusal(work, first) is None
    told, *rows = shown_rows(work)  # changed from his account, so named; whose words they are is not his to answer for
    assert [row["msg_id"] for row in rows] == [first] and told["content"].startswith("2 written or changed") and "Posted" not in told["content"]
    assert all("not my human's own message" in row_at(work, address)[1] for address in (mine, program))
    _in_place(tmp_path, "Posted by the build.", ident="73.4", minute=24, actor="U-build", is_automatic_forward=True)
    _in_place(tmp_path, "Posted by the build, corrected.", ident="73.4", minute=25, sent_at="2026-03-04T10:24:05+00:00", subtype="message_changed")
    told, *rows = shown_rows(work)  # another account's post does not become his when he corrects it
    assert [row["msg_id"] for row in rows] == [first] and told["content"].startswith("3 written or changed")
    # Of a message older than the connection only the changes are stored: who made the first of them is not its author.
    for minute, actor, text in ((30, "U-peer", "Release on Friday."), (31, "U-anna", "Release it now.")):
        his = _in_place(tmp_path, text, ident="73.3", minute=minute, actor=actor, sent_at="2026-03-04T10:25:05+00:00", subtype="message_changed")
    assert row_at(work, his)[0]["text"] == "Release it now." and shown_rows(work)[-1]["msg_id"] == his


def test_a_sender_named_by_the_plain_id_and_a_time_told_with_its_fraction_count(tmp_path, work):
    """A connector may name the account by ``actor.id`` alone; a fraction told as zero is one, before nine tenths."""
    first, edit = _in_place(tmp_path), {"sent_at": "2026-03-04T10:40:05+00:00", "subtype": "message_changed"}
    _in_place(tmp_path, "Stop.", ident="76.1", minute=40, id_only=True)
    assert evidence_refusal(work, first) is None and [row["content"] for row in shown_rows(work)] == [WORDS, "Stop."]
    late = _in_place(tmp_path, "No.", ident="76.1", minute=42, edited_at="2026-03-04T10:41:00.900000+00:00", **edit)
    _in_place(tmp_path, "Go.", ident="76.1", minute=43, edited_at="2026-03-04T10:41:00.000000+00:00", **edit)
    assert row_at(work, late)[0] and [row["content"] for row in shown_rows(work)] == [WORDS, "No."]


def test_a_later_word_that_cannot_be_shown_as_his_is_named_without_its_text(tmp_path, work):
    _in_place(tmp_path, "Plan: Friday.", ident="72.0", minute=11)
    first = _in_place(tmp_path)
    _in_place(tmp_path, "Not before I am back.", ident="72.0", minute=19, actor="", subtype="message_changed",
              sent_at="2026-03-04T10:11:05+00:00")  # his earlier message, changed by nobody the connector named
    _in_place(tmp_path, "Stop: not before Fridey.", ident="72.1", minute=20)
    _in_place(tmp_path, "Stop: not before Friday.", ident="72.1", minute=21, actor="U-peer", subtype="message_changed")
    voice = _in_place(tmp_path, "", ident="72.2", minute=22, non_text=[{"kind": "voice", "description": "A voice note."}])
    _in_place(tmp_path, "", ident="72.3", minute=23, reaction={"schema_version": 1, "change": "add"})  # a gesture is no message
    _in_place(tmp_path, "", ident="72.4", minute=24, actor="U-peer", non_text=[{"kind": "voice", "description": "Not his."}])
    assert evidence_refusal(work, first) is None
    told, shown = shown_rows(work)
    assert shown["msg_id"] == first and "not owner words" in told["author"] and "Friday" not in json.dumps([told, shown])
    assert told["content"].startswith(f"3 written or changed in the thread of {first} after it was sent, the last at {voice}: there are no words there")


def test_his_yes_in_the_shown_thread_lets_the_returned_call_be_read_again(supervisor, tmp_path):
    h, asked = supervisor, _in_place(tmp_path, "How is stand four doing?")

    def check():
        h.later()
        return h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]

    assert evidence_refusal(h.ctx, asked) is None
    h.replies.append({"status": "DANGEROUS", "reason": "nobody asked for a rollout"})
    assert not check() and not check() and len(h.calls) == 1
    _in_place(tmp_path, "Go on.", ident="77.6", minute=30, actor="U-peer")
    assert not check() and len(h.calls) == 1  # another person's yes earns nothing
    yes = _in_place(tmp_path, "Yes, roll it out.", ident="77.7", minute=31)
    assert check() and len(h.calls) == 2 and [row["msg_id"] for row in _read(h)] == [asked, yes]


def test_a_long_thread_rides_from_its_newest_word_back_and_says_what_is_missing(tmp_path, work):
    from ouroboros.owner_citation import _SHOWN_CHARS

    first = _in_place(tmp_path)
    later = [_in_place(tmp_path, f"{n} " + "y" * (_SHOWN_CHARS // 4), ident=f"70.{n}", minute=20 + n) for n in range(5)]
    assert evidence_refusal(work, first) is None
    gap, *rows = shown_rows(work)
    assert [row["msg_id"] for row in rows] == [first, *later[-3:]] and f"2 written or changed in the thread of {first}" in gap["content"]
    assert f"the last at {later[1]}: no room is left here for their words" in gap["content"]
    assert sum(len(json.dumps(row, ensure_ascii=False)) for row in rows) <= _SHOWN_CHARS
    other = _in_place(tmp_path, "And stand five.", ident="80.1", minute=30, thread="80.1")
    stop = _in_place(tmp_path, "Cancel stand four.", ident="70.9", minute=59)  # the newest word wins, whichever thread was shown last
    for minute in (57, 58):
        _in_place(tmp_path, "z" * (_SHOWN_CHARS // 2 - 1500), ident=f"80.{minute}", minute=minute, thread="80.1")
    assert evidence_refusal(work, other) is None and stop in [row.get("msg_id") for row in shown_rows(work)]


def test_his_words_never_stand_only_in_another_authors_row():
    """A parent that sent his whole message on: the shown original keeps its words beside the letter; a second copy of his does not."""
    from ouroboros.safety_evidence import same_words_once

    letter, shown = ({"source": source, "author": source, "content": WORDS * 20} for source in ("principal_task_message", "shown_owner_row"))
    rows = same_words_once(lambda value, compact=False: json.dumps(value), [letter, shown, {**shown, "msg_id": "row:1@b"}])
    assert [row.get("content") for row in rows] == [WORDS * 20, WORDS * 20, None]


def test_a_helper_bound_to_one_room_shows_that_rooms_words_alone(tmp_path, work):
    from ouroboros.presence_authority import PresenceCapabilityCeiling, PresenceToolGrant, presence_ceiling_payload
    from ouroboros.presence_capabilities import PresenceArgumentBinding

    here, elsewhere, refused = _said(tmp_path, chat_id=5), _said(tmp_path, "Elsewhere."), (None, "this work may not read that row with memory_read")
    for tool, own in (("memory_read", True), ("read_file", False)):
        grant = PresenceToolGrant(tool, (PresenceArgumentBinding(("room_id",), "static", static_value="5"),))
        work.task_contract = {"capability_ceiling": presence_ceiling_payload(PresenceCapabilityCeiling(
            skill_name="behavior", skill_content_hash="a" * 64, profile_fingerprint="b" * 64, state_fingerprint="c" * 64,
            selection_fingerprint="d" * 64, model_slot="main", inline_max_rounds=3, tool_grants=(grant,), resource_grants=(), digest="0" * 64))}
        assert bool(row_at(work, here)[0]) is own and row_at(work, elsewhere) == refused, tool


def test_one_citation_takes_words_a_label_its_number_or_an_address(tmp_path, work):
    message, press = _said(tmp_path), _pressed(tmp_path)
    basis, error = cited_owner_basis(work, message)
    assert not error and (basis["basis"], basis["cited"], basis["content"], basis["msg_id"]) == ("cited", WORDS, WORDS, message)
    basis, error = cited_owner_basis(work, press)
    assert not error and basis["source"] == "owner_press" and basis["cited"] == "Roll it out" and basis["msg_id"] == press
    assert (basis["source_task_id"], basis["quiz_id"]) == ("asker", "q20") and ASKED in basis["reply_to"]["text"]
    commented, error = cited_owner_basis(work, _pressed(tmp_path, minute=25, comment="yes, but only after ten"))
    assert not error and commented["source"] == "owner_quiz_answer" and commented["cited"] == "yes, but only after ten"
    # The same press held by this work: its label alone or with the number its bubble shows, never another number or a part.
    work._owner_directives = [{key: value for key, value in basis.items() if key not in ("cited", "basis")}]
    for words in ("Roll it out", "1. Roll it out"):
        held, error = cited_owner_basis(work, words)
        assert not error and held["cited"] == "Roll it out", words
    for words in ("2. Roll it out", "Roll it", "01. Roll it out", WORDS):
        assert cited_owner_basis(work, words)[0] is None, words
    basis, error = cited_owner_basis(work, _said(tmp_path, "Do it.", direction="out", client_message_id="a2"))
    assert basis is None and "not my human's own message or answer" in error  # the refusal says why


def _read(h):
    """The rows a reading was shown beside the work's own."""
    prompt = h.calls[-1]["user_prompt"]
    evidence = json.loads(prompt.split("Host evidence (provenance is not consent):\n", 1)[1].split("\nProposed tool call:\n", 1)[0])
    return [row for row in evidence["occasion"]["sources"] if row.get("source") == SHOWN]


@pytest.mark.parametrize("kind", ["message", "press"])
def test_a_returned_call_is_read_once_more_with_the_word_the_work_shows_and_later_checks_keep_it(supervisor, tmp_path, kind):
    """The 22 December scenes: he said it in another room, and the work found it only after the return."""
    h, address = supervisor, _said(tmp_path) if kind == "message" else _pressed(tmp_path)

    def check(command=RUN):
        h.later()
        return h.module.check_safety("run_command", command, ctx=h.ctx)

    h.replies.append({"status": "DANGEROUS", "reason": "nobody asked for a rollout"})
    ok, said = check()
    assert not ok and "owner_evidence" in said and not _read(h)
    assert not check()[0] and len(h.calls) == 1  # nothing new: the return stands, unread
    assert evidence_refusal(h.ctx, address) is None
    assert check() == (True, "") and len(h.calls) == 2
    [row] = _read(h)
    assert row["msg_id"] == address and row["author"].startswith("the owner, shown by this work: ") and "said in Main" in row["author"]
    assert "Not addressed to this work or call" in row["host_note"] and "row_sha256" not in row
    assert (row["content"], ASKED in str(row.get("reply_to"))) == ((WORDS, False) if kind == "message" else ("1. Roll it out", True))
    assert check({"cmd": "catalogue-fixture verify stand-four"})[0] and _read(h) == [row]  # shown once, read from then on


def _card_for(h, root, options=("Yes", "No"), index=0, minute=40):
    return _pressed(root, f"Run this?\n{h.module._exact_call('run_command', RUN)}\nrun_command", options, index, minute=minute)


def test_a_shown_word_does_not_spoil_his_press_on_the_card_that_holds_the_call(supervisor, tmp_path):
    """His answer to the returned call releases it as ever, though the work showed a newer unrelated word meanwhile."""
    h = supervisor
    h.replies.append({"status": "DANGEROUS", "reason": "no"})
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    row, _why = row_at(h.ctx, _card_for(h, tmp_path))
    h.ctx._owner_directives = [{"source": "owner_press", "content": "1. Yes", "quiz_id": "q40", "source_task_id": "work", "answer_accepted_at":
                                row["quiz"]["answered_at"], "reply_to": {"address": "quiz q40 of task work", "text": row["quiz"]["question"]}}]
    assert evidence_refusal(h.ctx, _said(tmp_path, "The blue archive can go.", ts="2026-03-04T11:00:00+00:00")) is None
    h.later()
    ok, note = h.module.check_safety("run_command", RUN, ctx=h.ctx)
    assert ok and "let through on your human's answer (q40)" in note and len(h.calls) == 1


def test_work_started_on_a_linked_card_reads_the_call_that_card_holds(supervisor, tmp_path):
    """The order travels by value with its question; the card it was pressed on lets nothing through in the new work, and
    the same press delivered to a work still does."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.safety_records import owner_card_matches

    h = supervisor
    basis, error = cited_owner_basis(_work(tmp_path), _card_for(h, tmp_path, ("Draft only", "Send"), 0))
    assert not error and basis["cited"] == "Draft only"
    h.ctx.task_metadata = {"work_kind": "owner", "objective_author": {"kind": "task", "task_id": "wake"},
                           "owner_corpus": json.loads(json.dumps([basis]))}
    _initialize_owner_directives(h.ctx, [{"role": "user", "content": "Draft the rollout."}])
    [row] = h.ctx._owner_directives
    assert (row["source"], row["content"]) == ("owner_press", "1. Draft only") and "Run this?" in row["reply_to"]["text"]
    exact = lambda: (h.module._exact_call("run_command", RUN), ["run_command"], True, [])  # noqa: E731
    assert owner_card_matches(h.ctx, exact) == []
    row["reply_to"]["address"] = "quiz q40 of task asker"  # as an answer this work received
    assert len(owner_card_matches(h.ctx, exact)) == 1


def test_a_row_the_work_already_holds_or_that_no_longer_opens_earns_no_reading(supervisor, tmp_path, monkeypatch):
    h, address = supervisor, _said(tmp_path)
    h.replies.append({"status": "DANGEROUS", "reason": "no"})
    held, _error = cited_owner_basis(_work(tmp_path), address)
    h.ctx._owner_directives = [{key: value for key, value in held.items() if key not in ("cited", "basis")}]
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    assert evidence_refusal(h.ctx, address) is None
    h.later()
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0] and len(h.calls) == 1  # Safety had read it
    monkeypatch.setattr("ouroboros.owner_relay.quotable_owner_row", lambda *a, **k: False)  # his account was withdrawn since
    [gap] = shown_rows(h.ctx)
    assert gap["author"].startswith("host observation") and f"{address} does not open now" in gap["content"] and WORDS not in str(gap)


def test_the_message_that_opened_a_work_is_never_shown_to_a_check_twice(supervisor, tmp_path):
    """The opening row carries no digest of its own: its room and client id tell that the shown row is the same one."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.project_dialogue import build_owner_message_ref

    h, opened = supervisor, {"chat_id": 1, "ts": "2026-03-04T09:00:00+00:00", "client_message_id": "open-1", "text": WORDS}
    address = _said(tmp_path, **opened)
    h.ctx.task_metadata = {"work_kind": "owner", "origin_message_ref": build_owner_message_ref(**opened), "origin_message_text": WORDS}
    _initialize_owner_directives(h.ctx, [{"role": "user", "content": WORDS}])
    h.replies.append({"status": "DANGEROUS", "reason": "no"})
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    assert evidence_refusal(h.ctx, address) is None and shown_rows(h.ctx) == []
    h.later()
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0] and len(h.calls) == 1


def test_an_account_confirmed_after_the_return_lets_the_same_call_be_read_again(supervisor, tmp_path):
    """The call names his word itself; the exits read it with the call's own arguments, as its prompt does."""
    h, address = supervisor, _in_place(tmp_path)
    place, = places.place_records(tmp_path, persist_import=False).places.values()
    account = {"platform_actor_id": "U-anna", "account_id": "T1"}
    places.edit_place(tmp_path, place.place_id, "revoke_owner_account", author="owner", **account)
    args = {"action": "set_state", "place_id": place.place_id, "state": "active", "owner_words": address}

    def check():
        h.later()
        return h.module.check_safety("configure_presence", args, ctx=h.ctx)[0]

    h.replies.append({"status": "DANGEROUS", "reason": "nobody asked"})
    assert not check() and not check() and len(h.calls) == 1
    places.edit_place(tmp_path, place.place_id, "confirm_owner_account", author="owner", **account)
    assert check() and len(h.calls) == 2 and _read(h)[0]["msg_id"] == address


def test_the_newest_showings_ride_within_one_bound_and_the_rest_are_named(tmp_path, work):
    from ouroboros.owner_citation import _SHOWN_CHARS

    long = [_said(tmp_path, f"{n} " + "x" * (_SHOWN_CHARS // 3), client_message_id=f"long-{n}") for n in range(4)]
    assert all(evidence_refusal(work, address) is None for address in (*long, long[0]))  # the first is shown again, last
    gap, *rows = shown_rows(work)
    assert [row["msg_id"] for row in rows] == [long[3], long[0]] and all(address in gap["content"] for address in long[1:3])
    assert "too long" in evidence_refusal(work, _said(tmp_path, "y" * _SHOWN_CHARS, client_message_id="huge")).text
    for spare in range(300, 1300, 100):  # a message is refused, or shown whole: never accepted and then left out
        edge, alone = _said(tmp_path, "z" * (_SHOWN_CHARS - spare), client_message_id=f"edge-{spare}"), _work(tmp_path)
        assert (evidence_refusal(alone, edge) is None) is ([row.get("msg_id") for row in shown_rows(alone)] == [edge]), spare


def test_a_shown_word_never_releases_a_call_unread(supervisor, tmp_path):
    """A link opens a reading and no more, also where the old card holds this exact call."""
    h = supervisor
    h.replies += [{"status": "DANGEROUS", "reason": "no"}, {"status": "DANGEROUS", "reason": "still no"}]
    assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    assert evidence_refusal(h.ctx, _card_for(h, tmp_path)) is None
    for _ in range(3):
        h.later()
        assert not h.module.check_safety("run_command", RUN, ctx=h.ctx)[0]
    assert len(h.calls) == 2 and not any(event["type"] == "safety_sent_despite_check" for event in h.events)


def test_only_a_proved_address_is_shown_never_prose_a_result_or_another_authors_row(tmp_path, work):
    address, theirs = _said(tmp_path), _said(tmp_path, "Yes, go on.", direction="out", client_message_id="a3")
    work.messages = [{"role": "user", "content": f"The lead says he agreed: {address}"},
                     {"role": "tool", "content": json.dumps({OWNER_EVIDENCE: address})}]
    for named in (theirs, "Main, this morning", {"row": address}, [], False):
        assert "nothing was executed" in evidence_refusal(work, named).text and shown_rows(work) == []
    assert evidence_refusal(work, None) is None and evidence_refusal(work, "") is None and shown_rows(work) == []
    for _ in range(2):
        assert evidence_refusal(work, address) is None
    assert [row["msg_id"] for row in shown_rows(work)] == [address]
    assert [row["msg_id"] for row in shown_rows(_work(tmp_path), {"owner_words": address})] == [address]  # the call's own basis


def test_what_a_work_showed_survives_its_sleep_and_restart_as_an_address_alone(tmp_path):
    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    def registry():
        made = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        made.set_context(_work(tmp_path))
        return made

    before, after, address = registry(), registry(), _said(tmp_path)
    assert evidence_refusal(before._ctx, address) is None
    state = json.loads(json.dumps(continuation_state(before._ctx, [], {}, {}, 1, [], set())))
    assert state["owner_evidence"] == [address] and WORDS not in json.dumps(state)
    restore_continuation_state(after, state, [], {}, {}, set())
    assert [row["content"] for row in shown_rows(after._ctx)] == [WORDS]


def test_the_gateway_proves_the_address_before_the_target_runs_and_never_passes_it_on(tmp_path):
    from ouroboros.tools.tool_discovery import call_tool, gateway_target, resolve_gateway_call

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = _work(tmp_path)
    registry.set_context(ctx)
    ran = []
    registry.execute_result = lambda name, args: ran.append((name, args)) or SimpleNamespace(status="ok", code="OK", text="done")
    refused = call_tool(registry, ctx, "run_command", RUN, _said(tmp_path, "ok", direction="out", client_message_id="a4"))
    assert refused.code == "ACCESS_BLOCKED" and "nothing was executed" in refused.text and not ran and not shown_rows(ctx)
    address = _said(tmp_path)
    call_tool(registry, ctx, "run_command", RUN, address)
    assert ran == [("run_command", RUN)] and [row["msg_id"] for row in shown_rows(ctx)] == [address]
    envelope = {"name": "run_command", "arguments": RUN, OWNER_EVIDENCE: address}
    call = resolve_gateway_call({"id": "c", "function": {"name": "call_tool", "arguments": json.dumps(envelope)}}, tools=registry)
    assert call[OWNER_EVIDENCE] == address and json.loads(call["function"]["arguments"]) == RUN  # the executor proves this one
    assert gateway_target("call_mcp_tool", {**envelope, "name": "mcp_chat__send"})[0] == "call_mcp_tool"  # only call_tool takes it


def test_the_executor_refuses_a_call_whose_evidence_opens_nothing(tmp_path, monkeypatch):
    from tests._extension_dispatch_harness import batch

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = _work(tmp_path)
    registry.set_context(ctx)
    ran = []
    monkeypatch.setattr(type(registry), "execute_result", lambda self, name, args: ran.append(name) or pytest.fail("it ran"))
    envelope = {"name": "run_command", "arguments": RUN, OWNER_EVIDENCE: "row:1@2026-03-04T10:12:05+00:00#000000000000"}
    [row], _starts = batch(registry, tmp_path, {"id": "c1", "function": {"name": "call_tool", "arguments": json.dumps(envelope)}})
    assert row["is_error"] and row["fn_name"] == "run_command" and "no stored row has that address" in row["result"] and not ran


def _place(root, state="silent"):
    place = places.connect_place(root, connector="bridge", provider="slack", account_id="T1", conversation_id="C-blue")
    return places.edit_place(root, place.place_id, "set_state", author="owner", state=state) if state != place.state else place


def _configure(ctx, action, place, **params):
    from ouroboros.tools.presence import _configure_presence

    out = _configure_presence(ctx, action, place.place_id, **params)
    return json.loads(out)["place"] if out.startswith("{") else str(out)


def test_a_places_note_keeps_his_whole_message_or_press_as_his_from_any_room(tmp_path, work):
    """What he allowed in Main stands in the chat it is about, so every later word there is read with it."""
    from ouroboros.place_guard import authored_notes

    place, words = _place(tmp_path), "As I said, talk to them freely about the blue project, never about prices."
    address = _said(tmp_path, words)
    _configure(work, "add_note", place, owner_words=address)
    _configure(work, "add_note", place, owner_words=_pressed(tmp_path))
    records = places.place_records(tmp_path, persist_import=False)
    said, pressed = authored_notes(records, records.places[place.place_id])
    assert said["standing_delegation"] and pressed["standing_delegation"] and said["author"] == places.AUTHOR_OWNER
    assert said["text"] == f"[Said in Main, 2026-03-04T10:12:05+00:00, {address}; filed here by Ouroboros]\n{words}"
    assert "(pressed «Roll it out» and wrote no words)" in pressed["text"] and "written by Ouroboros, task asker:\n" + ASKED in pressed["text"]
    # A part of it, my own wording or another author's row is never signed as his.
    assert "leave text out" in _configure(work, "add_note", place, owner_words=address, text="talk to them freely")
    assert "not my human's own" in _configure(work, "add_note", place, owner_words=_said(
        tmp_path, "He agreed.", direction="out", client_message_id="a5"))
    assert _configure(work, "add_note", place, text="He agreed.")["notes"][-1]["author"] == places.AUTHOR_OUROBOROS


def test_a_silent_place_and_his_note_change_by_a_cited_word_and_never_without_one(tmp_path, work):
    place = _place(tmp_path)
    assert "Only your human switches a place to Active" in _configure(work, "set_state", place, state="active")
    order = _said(tmp_path, "Turn the blue chat on.")
    assert _configure(work, "set_state", place, state="active", owner_words=order)["state"] == "active"
    note = _configure(work, "add_note", place, owner_words=_said(tmp_path, "Write there freely."))["notes"][-1]["note_id"]
    assert "place_owner_words_owner_only" in _configure(work, "remove_note", place, note_id=note)
    later = _said(tmp_path, "No, stop writing there.", client_message_id="m-later")
    assert not _configure(work, "remove_note", place, note_id=note, owner_words=later)["notes"]
    kept = json.loads((tmp_path / "state" / "place_words_history.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert kept["writer"]["owner_words"] == later and "Write there freely." in kept["words"][0]["text"]
    circle = places.create_circle(tmp_path, name="Friends", text="Anything goes here.", author="owner")
    for action, params in (("confirm_owner_account", {"platform_actor_id": "U1"}), ("set_circle", {"circle_id": circle["circle_id"]})):
        assert f"leave it out for {action}" in _configure(work, action, place, owner_words=order, **params)
    assert "Confirm this account from the owner's door" in _configure(work, "confirm_owner_account", place, platform_actor_id="U1")
    work.is_direct_chat, work.task_metadata = True, {"origin_suppressed": True}  # his own turn orders the act itself
    assert _configure(work, "confirm_owner_account", place, platform_actor_id="U1", owner_words=order)["owner_accounts"]


def test_safety_reads_the_word_an_activation_stands_on(supervisor, tmp_path):
    h, address = supervisor, _said(tmp_path, "Turn the blue chat on.")
    args = {"action": "set_state", "place_id": "p", "state": "active", "owner_words": address}
    assert h.module.check_safety("configure_presence", args, ctx=h.ctx)[0]
    assert [row["msg_id"] for row in _read(h)] == [address]


def test_an_unreadable_store_names_itself_and_shows_nothing(tmp_path, work, monkeypatch):
    from ouroboros.store import StoreError

    address = _said(tmp_path)
    assert evidence_refusal(work, address) is None and shown_rows(work)
    monkeypatch.setattr("ouroboros.chat_chain.resolve_row", lambda *a, **k: (_ for _ in ()).throw(StoreError("busy")))
    assert "cannot be read now" in row_at(work, address)[1] and WORDS not in str(shown_rows(work))
    assert "cannot be read now" in evidence_refusal(work, address).text


def test_a_short_row_id_opens_the_same_row_at_every_door(tmp_path, work):
    """#5907 prints a row by a short id and expands it through a table of arguments. Once both are in, the id my memory view shows
    must open my human's word here too: this fails until that table names these arguments and ``owner_evidence`` expands it."""
    from ouroboros import chat_chain

    if not hasattr(chat_chain, "short_address"):
        pytest.skip("a row has one form of address until #5907")
    from ouroboros.tools.arg_feedback import full_row_arguments

    address = _said(tmp_path)
    short = chat_chain.short_address(address, chat_chain.resolve_row(tmp_path, address)[1]["seq"])
    assert short != address and evidence_refusal(work, short) is None and work._owner_evidence == [address]
    takes = {(name, key) for name, entry in ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)._entries.items()
             for key, node in (entry.schema["parameters"].get("properties") or {}).items()
             if key in ("owner_words", "persistent") and node.get("type") == "string"}
    assert len(takes) > 5, takes
    for name, key in takes:
        given = {key: short}
        assert full_row_arguments(work, name, given) is None and given == {key: address}, name
