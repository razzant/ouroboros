"""My human's word by its address: one opener for every door that needs it, for a place's note and for Safety.

Each guard is judged both ways: their stored message or press opens wherever it was said, and another author's row, a
retelling or a link alone moves nothing. Synthetic rooms and rows; the store, the registry, the prompt build and the
place document are real, only the Supervisor's model call is scripted.
"""
from __future__ import annotations

import json
from datetime import datetime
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


def _in_place(root, text=WORDS, *, ident="77.1", minute=12, actor="U-anna", thread="77.1", id_only=False, chat="C-blue", place="C-blue", row=None, **message):
    """A connected chat's stored event by an account that chat confirms as my human's; its address. ``place``: the
    conversation its place is connected for ("" for every chat of the account); ``row``: more of the stored row."""
    from ouroboros.held_note_sources import room_of
    from ouroboros.presence_history import source_order_block

    received = f"2026-03-04T10:{minute}:09+00:00"
    message = {"message_id": ident, "sent_at": f"2026-03-04T10:{minute}:05+00:00", **message}
    route = {"provider": "slack", "account_id": "T1", "conversation_id": chat, "thread_id": thread}
    place = _place(root, "active", place)
    if not place.owner_accounts:
        places.edit_place(root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="U-anna", account_id="T1")
    return _said(root, text, chat_id=room_of(route), ts=received, source="presence:slack", type="place_arrival",
                 place_id=place.place_id, client_message_id=f"ev-{ident}-{minute}", transport={
                     **route, "actor": {"id" if id_only else "platform_actor_id": actor, "display_name": "Anna"}, "conversation": {}, "message": message},
                 source_order=source_order_block(message, received=received), **(row or {}))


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


def _post(root, text, ident, minute, *, thread=None, sent=None, edited=None, **fields):
    """A post in a channel's flow: the connector gives each a thread, so a room, of its own. ``sent``: the minute of the
    message a change is of."""
    return _in_place(root, text, ident=ident, thread=thread or ident, minute=minute, **fields,
                     **({"sent_at": f"2026-03-04T10:{sent}:05+00:00"} if sent else {}), **({"edited_at": f"2026-03-04T10:{edited}:00+00:00"} if edited else {}))


def test_what_he_wrote_in_that_chat_afterwards_is_shown_as_it_was_written_and_never_settled(tmp_path, work):
    """After a shown message Safety reads the next ones of his in that chat's flow and in the message's own thread, each change
    beside the row it changes, a deletion as one, and a dated edit of what he had written earlier. Nothing else is his later
    word: another person's, his in another thread (its deletion too), a gesture, a forward, a program's post, a link's preview."""
    _post(tmp_path, "Do not touch stand five: <link>", "70.1", 10)
    shown = _post(tmp_path, WORDS, "70.2", 12)
    assert evidence_refusal(work, shown) is None
    [alone] = shown_rows(work)
    assert alone["host_note"].endswith("Nothing that account wrote in this thread and the chat's flow since that message was sent was reported; other threads and rooms were not searched.")
    assert "no stored fact proves that they typed it" in alone["host_note"] and "posted by an app" not in alone["author"]
    stop = _post(tmp_path, "Stop, wait for me.", "70.3", 13)
    _post(tmp_path, "He is on holiday.", "70.4", 14, actor="U-peer")
    _post(tmp_path, "Stop.", "60.9", 15, thread="60.1")  # about something else, in its own thread
    _post(tmp_path, "", "70.1", 15, sent=10, actor="U-peer", reaction={"schema_version": 1, "values": []})
    _post(tmp_path, "Touch stand five.", "70.1", 16, sent=10, edited=16, actor="U-peer", subtype="message_changed")  # not his: no word of his later than the shown one
    _post(tmp_path, "Never.", "70.6", 16, forward_origin={"sender_user": {"id": "U-peer"}})
    _post(tmp_path, "Never.", "70.6", 17, sent=16, subtype="message_changed", attachments=[{"title": "Rules"}])  # its preview forgot whose words they are
    _post(tmp_path, "Halt.", "70.7", 16, is_automatic_forward=True)
    again = _post(tmp_path, "Go on then.", "70.3", 17, sent=13, edited=17, subtype="message_changed")
    _post(tmp_path, "Go on then.", "70.3", 18, sent=13, subtype="message_changed")  # a preview of the same words
    _post(tmp_path, "Go on then.", "70.3", 19, sent=13, edited=17, subtype="message_changed")  # and one that repeats the edit's time
    _post(tmp_path, "Do not touch stand five: <link>", "70.1", 18, sent=10, subtype="message_changed")  # of what he wrote before: no later word
    older = _post(tmp_path, "Do not touch stand six.", "70.1", 19, sent=10, edited=19, subtype="message_changed")
    reply = _post(tmp_path, "And only that one.", "70.5", 19, thread="70.2")
    gone = _post(tmp_path, "", "70.5", 20, thread="70.2", sent=19, **GONE)
    _post(tmp_path, "", "60.9", 21, sent=15, **GONE)  # of the message in that other thread, filed under its own id
    lifted = _post(tmp_path, "", "70.1", 22, sent=10, **GONE)
    row, *followed = shown_rows(work)
    assert row["msg_id"] == shown and "and what became of it, follows as rows of their own" in row["host_note"]
    assert "relative order" in row["host_note"] and "other threads and rooms were not searched" in row["host_note"]
    assert [(item["msg_id"], item.get("content"), item.get("changes")) for item in followed] == [
        (stop, "Stop, wait for me.", None), (again, "Go on then.", stop), (older, "Do not touch stand six.", None),
        (reply, "And only that one.", None), (gone, None, reply), (lifted, None, older)]
    flow, thread, deleted = "the owner, after that message, in that chat's flow", "the owner, after that message, in that thread", "about a message of the owner's; not the owner's words"
    assert [item["author"] for item in followed] == [flow, f"{flow}: their message changed", f"{flow}: their message changed", thread,
                                                     f"that chat, in that thread, {deleted}", f"that chat, in that chat's flow, {deleted}"]
    assert all(item["source"] == SHOWN and item["row_sha256"] and item["follows"] == shown and ("said_as" in item) is ("told" not in item) for item in followed)
    assert followed[4]["ts"] < followed[4]["reported_at"] and "reported_at" not in {**followed[1], **followed[3]} and followed[4]["told"] == ""
    assert "host_note" not in followed[0] and followed[1]["host_note"] == ('A later version of the message sent "2026-03-04T10:13:05+00:00", '
                                                                          'edited "2026-03-04T10:17:00+00:00".')
    assert '10:19:05+00:00" deleted; who deleted it is not told' in followed[4]["host_note"]
    assert "changed or deleted later" in evidence_refusal(work, stop).text and evidence_refusal(work, again) is None
    rows = shown_rows(work)  # shown by name, it stands once, and still names the row it changes
    assert [item["msg_id"] for item in rows] == [shown, again, stop, older, reply, gone, lifted] and rows[1]["changes"] == stop
    assert [item["follows"] for item in rows[2:]] == [shown, again, shown, shown, again]  # of two shown the newest it follows; a reply, the one it is under


def test_later_words_stand_in_the_order_they_were_written_whatever_came_first(tmp_path, work):
    """An edit back to the old words delivered before the edit it takes back, a deletion before its message, and two messages of
    one second delivered the other way round."""
    shown = _post(tmp_path, WORDS, "70.2", 12, source_order=80)
    _post(tmp_path, "Said just before.", "70.1", 12, source_order=79)
    _post(tmp_path, "Said a minute before, delivered a minute after.", "70.0", 13, sent=11)
    after = _post(tmp_path, "And then this.", "70.4", 12, source_order=82)
    first = _post(tmp_path, "First this.", "70.3", 12, source_order=81)
    stop = _post(tmp_path, "Stop.", "70.5", 14)
    back = _post(tmp_path, "Stop.", "70.5", 16, sent=14, edited=16, subtype="message_changed")
    go = _post(tmp_path, "Go.", "70.5", 17, sent=14, edited=15, subtype="message_changed")
    undone = _post(tmp_path, "Stop.", "70.5", 18, sent=14, previous_source_event_id="ev-70.5-17", subtype="message_changed")  # it names what it revises, and no time
    gone = _post(tmp_path, "", "70.8", 19, sent=18, **GONE)
    proceed = _post(tmp_path, "Proceed.", "70.8", 20, sent=18)
    voice = _post(tmp_path, "", "70.9", 21, non_text=[{"kind": "voice", "description": "0:07"}])
    last = _post(tmp_path, "Go now.", "71.1", 22)
    _post(tmp_path, "Go now.", "71.1", 23, sent=22, subtype="message_changed")  # its preview, which the deletion names instead of the message
    taken = _post(tmp_path, "", "", 24, thread="71.1", sent=22, previous_source_event_id="ev-71.1-23", **GONE)
    _post(tmp_path, "Never.", "71.2", 25, forward_origin={"sender_user": {"id": "U-peer"}})
    _post(tmp_path, "Never.", "", 26, sent=25, edited=26, previous_source_event_id="ev-71.2-25", subtype="message_changed")  # a forward's later edit, which lost its mark
    _post(tmp_path, "Never.", "71.2", 27, sent=25, subtype="message_changed")
    _post(tmp_path, "Never ever.", "", 28, sent=25, edited=28, previous_source_event_id="ev-71.2-27", subtype="message_changed")  # and one that names only its preview
    assert evidence_refusal(work, shown) is None
    _row, *followed = shown_rows(work)
    assert [(item["msg_id"], item.get("changes")) for item in followed] == [
        (first, None), (after, None), (stop, None), (go, stop), (back, go), (proceed, None), (undone, back), (gone, proceed), (voice, None), (last, None), (taken, last)]
    assert "voice" in followed[8]["chat_facts"] and "changed" not in followed[8]["author"]


def _connected(root, provider="telegram"):
    """A connected chat whose events the production writer stores. ``say``: one event received at ``minute``; its address."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import PresenceTurnEvent, _log_dialogue

    place = places.connect_place(root, connector="bridge", provider=provider, account_id="9")
    places.edit_place(root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="55", account_id="9")
    key, held = conversation_key(provider, "9", "-100", ""), {"place_id": place.place_id}

    def say(text, ident, minute, *, actor="55", **message):
        event = PresenceTurnEvent(f"ev-{ident}-{minute}", provider, "9", "-100", "", key, {"platform_actor_id": actor}, {},
                                  {"message_id": ident, **message}, text)
        _log_dialogue(root, direction="in", chat_id=places.conversation_chat_id(key), user_id=7, text=text, event=event,
                      task={"id": "turn", "metadata": {"focus": held, "presence": {"binding_id": "b", **held}}}, task_id="turn",
                      ts=f"2026-03-04T10:{minute}:09+00:00")
        return format_address(row_address(list(dialogue_store.iter_rows(root, "chat"))[-1].row))

    return say


def _epoch(minute):
    """A send time as older Telegram connectors told it, alone."""
    return {"sent_at_epoch": int(datetime.fromisoformat(f"2026-03-04T10:{minute}:00+00:00").timestamp())}


def test_late_rows_that_kept_no_order_are_told_as_they_were_written(tmp_path, work, monkeypatch):
    """Rows of an older connector (an epoch alone) and of an older body (no ``source_order`` kept), delivered late: what follows
    a shown message and the time each is told with agree, and neither the rows nor their room's order change."""
    from ouroboros.place_arrivals import reading_key

    say = _connected(tmp_path)
    edit = say("Leave stand five alone.", 78, 13, event_kind="edited_message", **_epoch(10))  # delivered before its message
    closed = say("Stand five too.", 78, 20, **_epoch(10))
    stop = say("Only stand four.", 81, 21, **_epoch(20))
    shown = say(WORDS, 80, 30, **_epoch(12))
    say("An older question.", 79, 40, **_epoch(11))
    with monkeypatch.context() as older:
        older.setattr("ouroboros.presence_history.source_order_block", lambda *_a, **_k: None)
        say("An older answer.", 77, 41, sent_at="2026-03-04T10:09:00+00:00")
    ahead = say("Without the prices.", 82, 42, **_epoch(59))  # a send time after its receipt is none: the receipt stands
    again = say("Only stand four, tonight.", 81, 43, event_kind="edited_message", **_epoch(20))
    assert row_at(work, closed) == (None, f"that message was changed or deleted later, by {edit}")
    assert evidence_refusal(work, shown) is None and cited_owner_basis(work, shown)[0]["ts"] == "2026-03-04T10:12:00+00:00"
    rows = shown_rows(work)
    assert [(row["msg_id"], row.get("ts", "")[14:19]) for row in rows] == [
        (shown, "12:00"), (stop, "20:00"), (ahead, ""), (again, "20:00")]
    assert rows[2]["received_at"] == "2026-03-04T10:42:09+00:00"
    assert all("source_order" not in entry.row and reading_key(entry.row, 0) == (entry.row["ts"], -1, 0)
               for entry in dialogue_store.iter_rows(tmp_path, "chat"))


@pytest.mark.parametrize("received_minute", [21, 31])
def test_telegram_message_numbers_settle_missing_clocks_even_when_the_followup_arrived_first(tmp_path, work, received_minute):
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_continue import owner_corpus_rows
    from ouroboros.owner_words import _item_time
    from ouroboros.tools.control_routing import _attach_drafted_objective

    say = _connected(tmp_path)
    stop = say("Only stand four.", 81, received_minute, **_epoch(20))
    say("Original earlier by message number.", 79, 31, **_epoch(19))
    shown = say(WORDS, 80, 30)
    edit = say("Stand five is closed.", 79, 34, event_kind="edit", edited_at="2026-03-04T10:33:00+00:00", **_epoch(19))
    assert evidence_refusal(work, shown) is None
    original, later, revision = shown_rows(work)
    received = "2026-03-04T10:30:09+00:00"
    assert original["received_at"] == received and "ts" not in original
    assert (later["msg_id"], revision["msg_id"]) == (stop, edit)
    assert revision["ts"] == "2026-03-04T10:19:00+00:00" and revision["edited_at"] == "2026-03-04T10:33:00+00:00"
    basis, why = cited_owner_basis(work, shown)
    assert not why and basis["received"] == received and "ts" not in basis
    draft = {}
    _attach_drafted_objective(work, draft, owner_basis=basis)
    continuation = owner_corpus_rows({"later": draft["owner_corpus"]})
    for metadata in (draft, {"owner_corpus": continuation, "objective_author": {"kind": "continuation"}}):
        child = _work(tmp_path, **metadata)
        _initialize_owner_directives(child, [{"role": "user", "content": "Draft in private."}])
        source, = child._owner_directives
        assert _item_time(source) == f"received {received}" and source["row_sha256"] == basis["row_sha256"]
    note = _configure(work, "add_note", _place(tmp_path), owner_words=shown)["notes"][-1]["text"]
    assert f"received {received}, {shown}" in note


@pytest.mark.parametrize(("provider", "follows"), [("telegram", (78,)), ("slack", (76, 78))])
def test_within_a_second_the_given_order_stands_then_a_telegram_id_and_no_other_number(tmp_path, work, provider, follows):
    say = _connected(tmp_path, provider)
    at = {ident: say(f"Word {ident}.", ident, minute, sent_at="2026-03-04T10:12:05+00:00") for minute, ident in ((12, 77), (13, 76), (14, 78))}
    assert evidence_refusal(work, at[77]) is None
    assert [row["msg_id"] for row in shown_rows(work)] == [at[77], *(at[ident] for ident in follows)]
    other = _work(tmp_path)  # here the ids run against the order the connector gave
    given = {order: say(f"Order {order}.", 90 - order, 20 + order, sent_at="2026-03-04T10:19:05+00:00", source_order=order) for order in (2, 1, 3)}
    assert evidence_refusal(other, given[2]) is None and [row["msg_id"] for row in shown_rows(other)] == [given[2], given[3]]


def test_missing_send_clocks_do_not_reverse_later_words_or_an_explicit_order(tmp_path, work):
    say = _connected(tmp_path)
    # Both undated follow-ups arrived backwards, with ids opposite the connector's explicit order.
    stop = say("Wait.", 76, 12, source_order=103)
    first = say("Go ahead.", 77, 13, source_order=102)
    shown = say(WORDS, 78, 14, source_order=101)
    say("Earlier.", 79, 15, source_order=100)
    assert evidence_refusal(work, shown) is None
    assert [entry['msg_id'] for entry in shown_rows(work)] == [shown, first, stop]


def test_an_undated_typed_edit_of_an_earlier_message_keeps_its_uncertainty(tmp_path, work):
    say = _connected(tmp_path)
    say("Blue only.", 75, 11, **_epoch(10))
    shown = say(WORDS, 76, 12, **_epoch(12))
    changed = say("Wait for my reply.", 75, 14, event_kind="edit", **_epoch(10))
    assert evidence_refusal(work, shown) is None
    selected, edit = shown_rows(work)
    assert edit['msg_id'] == changed and 'unverified' in edit['host_note'] and 'relative order' in selected['host_note']


@pytest.mark.parametrize("reverse", [False, True], ids=["original-first", "edit-first"])
@pytest.mark.parametrize("ident", [81, ""], ids=["by-number", "by-previous-event"])
@pytest.mark.parametrize("actor", ["55", "56"], ids=["theirs", "another-hand"])
def test_later_edit_follows_its_original_when_only_the_edit_has_a_clock(tmp_path, work, reverse, ident, actor):
    from ouroboros.chat_chain import resolve_row, source_row_id

    say = _connected(tmp_path)
    anchor = say(WORDS, 80, 25)
    first, second = (31, 30) if reverse else (30, 31)
    edited = "2026-03-04T10:20:00+00:00"
    previous = {} if ident else {"previous_source_event_id": f"ev-{ident}-{first}"}
    events = [("Proceed.", first, {}), ("Stop.", second, dict(actor=actor, event_kind="edit", edited_at=edited, **previous))]
    ids = {text: say(text, ident, minute, **fields) for text, minute, fields in (reversed(events) if reverse else events)}
    post_id, edit_id = ids["Proceed."], ids["Stop."]
    assert evidence_refusal(work, anchor) is None
    rows = shown_rows(work)
    assert [row["msg_id"] for row in rows] == [anchor, post_id, edit_id]
    _, original, edit = rows
    assert original["content"] == "Proceed." and original["received_at"] == f"2026-03-04T10:{first}:09+00:00"
    assert edit["changes"] == post_id
    if actor == "55":
        assert edit["content"] == "Stop." and edit["said_as"] == "place_owner"
    else:
        assert edit["told"] == "Stop." and "said_as" not in edit
    assert "ts" not in original and "ts" not in edit and edit["edited_at"] == edited
    for entry in (original, edit):
        assert entry["row_sha256"] == source_row_id(resolve_row(tmp_path, entry["msg_id"])[0])


@pytest.mark.parametrize("ident", [81, ""], ids=["by-number", "by-previous-event"])
def test_later_edit_uses_the_loaded_original_after_the_link_lookup_budget(tmp_path, work, ident):
    say = _connected(tmp_path)
    anchor = say(WORDS, 80, 25)
    previous = {} if ident else {"previous_source_event_id": "ev--31"}
    edit = say("Another hand's change.", ident, 30, actor="56", event_kind="edit", **previous,
               edited_at="2026-03-04T10:20:00+00:00")
    original = say("Proceed.", ident, 31)
    unknown = say("A revision without its original.", 82, 32, event_kind="edit")
    for number in range(100, 228):
        say("Unrelated change.", number, 33, actor="56", event_kind="edit")

    assert evidence_refusal(work, anchor) is None
    selected, post, changed, missing = shown_rows(work)
    assert [row["msg_id"] for row in (selected, post, changed, missing)] == [anchor, original, edit, unknown]
    assert post["content"] == "Proceed." and post["received_at"] == "2026-03-04T10:31:09+00:00" and "ts" not in post
    assert changed["changes"] == original and changed["told"] == "Another hand's change." and "said_as" not in changed
    assert "not the owner's words" in changed["author"]
    assert missing["told"] == "A revision without its original." and "said_as" not in missing
    assert "linked revisions could not all be read" in missing["host_note"]


def test_only_a_telegram_timestamp_and_number_supply_missing_facts():
    from ouroboros.place_arrivals import writing_key

    def moment(ident, epoch, provider="Telegram"):
        return writing_key({"ts": "2026-03-04T10:13:09+00:00", "transport": {"provider": provider, "message": {
            "message_id": ident, "sent_at_epoch": epoch}}})

    at = _epoch(12)["sent_at_epoch"]
    assert moment("81", at) == ("2026-03-04T10:12:00+00:00", 81)
    assert moment(81, at, "slack") == (None, -1)
    for number in (True, 0, -1, 1.5, "not a date", "7" * 5000, 2 ** 64):
        assert moment(number, number) == (None, -1)


def test_what_became_of_his_later_message_is_told_as_what_it_is_and_never_as_his_word(tmp_path, work):
    """Another hand's change, also one marked as nobody's words, and a message the chat's history was imported with."""
    shown = _post(tmp_path, WORDS, "70.2", 12)
    _post(tmp_path, "Stop.", "70.3", 13)
    _post(tmp_path, "Do not stop.", "70.3", 14, sent=13, edited=14, actor="U-peer", subtype="message_changed")
    _post(tmp_path, "Go.", "70.3", 15, sent=13, subtype="message_changed", forward_origin={"sender_user": {}, "hidden": True})
    _post(tmp_path, "Do not stop.", "70.7", 15, actor="U-peer")
    _post(tmp_path, "Stop at once.", "70.7", 16, sent=15, edited=16, actor="U-peer", subtype="message_changed")  # his own message, his own change
    _post(tmp_path, "Not the blue one.", "70.9", 19, row={"historical_import": {"authorship": "participant", "import_id": "i1"}})
    assert evidence_refusal(work, shown) is None
    _row, stop, *rest, imported = shown_rows(work)
    assert [item["told"] for item in rest] == ["Do not stop.", "Go."] and stop["content"] == "Stop." and imported["told"] == "Not the blue one."
    assert all("not the owner's words" in item["author"] for item in rest) and "imported history; context" in imported["author"]
    assert not any({"content", "said_as"} & set(item) for item in (*rest, imported))


def test_a_busy_account_or_a_later_connection_hides_no_later_word_and_a_limit_is_said(tmp_path, work, monkeypatch):
    from ouroboros import place_arrivals

    shown = _post(tmp_path, WORDS, "70.2", 12, place="")  # heard through a place for every chat of the account
    stop = _post(tmp_path, "Stop.", "70.13", 13, place="")
    for minute in range(14, 18):
        _post(tmp_path, f"Elsewhere {minute}.", f"80.{minute}", minute, chat="C-green", place="")
    cancel = _post(tmp_path, "Cancel it.", "70.18", 18)  # and this one after the chat got a place of its own
    assert evidence_refusal(work, shown) is None and [item["msg_id"] for item in shown_rows(work)] == [shown, stop, cancel]
    green, both = _post(tmp_path, "Green too.", "80.18", 18, chat="C-green", place=""), _work(tmp_path)  # two chats shown: each row names what it follows
    _post(tmp_path, "Not green.", "80.19", 19, chat="C-green", place="")
    assert all(evidence_refusal(both, address) is None for address in (green, shown))
    assert [item.get("follows") for item in shown_rows(both)] == [None, None, shown, shown, green]
    monkeypatch.setattr(place_arrivals, "CHAT_ROW_CAP", 1)
    row, *followed = shown_rows(work)
    assert [item["msg_id"] for item in followed] == [stop, cancel] and "; the oldest of it was too far back to read; other threads" in row["host_note"]
    monkeypatch.undo()
    monkeypatch.setattr(place_arrivals, "CHAT_SCAN_CAP", 1)  # the busiest account: the walk ends before it reaches the stop, and says so
    row, *followed = shown_rows(work)
    assert [item["msg_id"] for item in followed] == [cancel] and "too far back to read" in row["host_note"]


def test_what_follows_two_shown_messages_names_the_newest_and_keeps_what_it_changes(tmp_path, work):
    first, stop, second = _post(tmp_path, WORDS, "70.2", 12), _post(tmp_path, "Stop.", "70.3", 13), _post(tmp_path, "Stand five too.", "70.4", 15)
    go = _post(tmp_path, "Go on then.", "70.3", 17, sent=13, edited=17, subtype="message_changed")
    assert all(evidence_refusal(work, address) is None for address in (first, second))
    rows = {row["msg_id"]: row for row in shown_rows(work)}
    assert (rows[stop]["follows"], rows[go]["follows"], rows[go]["changes"]) == (first, second, stop) and set(rows) == {first, second, stop, go}


def test_later_words_in_main_are_not_looked_for(tmp_path, work):
    main = _said(tmp_path)
    _said(tmp_path, "Not tonight after all.", ts="2026-03-04T10:14:05+00:00")
    assert evidence_refusal(work, main) is None
    [alone] = shown_rows(work)
    assert alone["msg_id"] == main and "Later words of theirs in that room were not searched." in alone["host_note"]


def test_a_version_counts_by_the_moment_it_was_written_and_only_when_the_words_changed(tmp_path, work):
    """No older version of a message stands again: not by an edit back to the old words, a time told in another zone or with
    a fraction, a link's preview, a change that arrived before its message or one of several within a second."""
    def edit(text, ident, minute, sent, at=None, **message):
        return _in_place(tmp_path, text, ident=ident, minute=minute, subtype="message_changed", sent_at=f"2026-03-04T10:{sent}:05+00:00",
                         **({"edited_at": at} if at else {}), **message)

    stands, fell = [], []
    stands.append(_in_place(tmp_path, "Stop.", ident="71.1", minute=13))
    edit("Stop.", "71.1", 15, 13, "2026-03-04T10:15:00+00:00")
    fell.append(edit("Go.", "71.1", 16, 13, "2026-03-04T10:14:00+00:00"))  # written before the edit back, delivered after it
    _in_place(tmp_path, "Wait.", ident="71.2", minute=21)
    fell.append(edit("Ship it.", "71.2", 22, 21, "2026-03-04T13:22:00+03:00"))
    stands.append(edit("Cancel it.", "71.2", 24, 21, "2026-03-04T10:24:00+00:00"))
    fell.append(_in_place(tmp_path, "Later: <link>", ident="71.3", minute=25))
    stands.append(edit("Now: <link>", "71.3", 26, 25, "2026-03-04T10:26:00+00:00"))
    fell.append(edit("Later: <link>", "71.3", 27, 25))  # the first version's preview, dated by nobody
    _in_place(tmp_path, "Start.", ident="71.4", minute=28)
    stands.append(edit("Hold.", "71.4", 30, 28, "2026-03-04T10:29:00.900000+00:00"))
    fell.append(edit("Hurry.", "71.4", 31, 28, "2026-03-04T10:29:00.000000+00:00"))  # a second told with its fraction, delivered last
    stands.append(edit("Not the blue one.", "71.5", 40, 33, "2026-03-04T10:39:00+00:00"))
    fell.append(_in_place(tmp_path, "The blue one too.", ident="71.5", minute=41, sent_at="2026-03-04T10:33:05+00:00"))  # its original, last
    _in_place(tmp_path, "Release nothing.", ident="71.6", minute=42)
    fell.append(edit("Release it.", "71.6", 43, 42, "2026-03-04T10:43:00+00:00"))
    stands.append(edit("Release nothing.", "71.6", 44, 42, previous_source_event_id="ev-71.6-43"))  # put back, by nobody named and at no time
    fell.append(_in_place(tmp_path, "Ship.", ident="71.7", minute=45))
    edit("Hold it.", "71.7", 46, 45, "2026-03-04T10:46:00+00:00")
    edit("Ship.", "71.7", 47, 45, "2026-03-04T10:47:00+00:00", actor="U-peer")  # another hand put the old words back: not his word again
    _in_place(tmp_path, "Reply.", ident="71.8", minute=48)
    fell.append(edit("Go on.", "", 49, 48, previous_source_event_id="ev-71.8-48"))  # an edit that lost the message's id
    _in_place(tmp_path, "", ident="71.8", minute=50, thread="71.8", **GONE)  # and its deletion, filed under that id
    assert [row_at(work, address)[1] for address in stands] == [""] * len(stands)
    assert all("changed or deleted later" in row_at(work, address)[1] for address in fell)


def test_a_post_of_mine_or_of_a_program_stays_one_when_its_edit_does_not_say_so(tmp_path, work):
    """Its original tells whose a message is: a later event may have lost the mark or the message's own id."""
    from ouroboros.own_sends import own_sends_path

    own_sends_path(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    own_sends_path(tmp_path).write_text(json.dumps({"schema_version": 1, "sent": [
        {"conversation_id": "C-blue", "message_id": "73.1"}]}), encoding="utf-8")

    def edit(text, ident, minute, **message):
        return _in_place(tmp_path, text, ident=ident, minute=minute, sent_at=f"2026-03-04T10:{minute - 1}:05+00:00",
                         subtype="message_changed", **message)

    _in_place(tmp_path, "Posted by me.", ident="73.1", minute=20)
    mine = edit("Posted by me, corrected.", "", 21, previous_source_event_id="ev-73.1-20")
    _in_place(tmp_path, "Posted by a channel.", ident="73.2", minute=22, is_automatic_forward=True)
    program = edit("Posted by a channel, corrected.", "73.2", 23)
    _in_place(tmp_path, "Plan: Friday.", ident="73.4", minute=24, actor="U-peer")  # another person's, corrected from his account
    theirs = edit("Plan: today.", "73.4", 25)
    _in_place(tmp_path, "Look at this rule.", ident="73.5", minute=26, forward_origin={"sender_user": {"id": "U-peer"}})
    passed_on = edit("Look at this rule.", "73.5", 27)  # its link's preview, which lost whose words they are
    assert all("not my human's own message" in row_at(work, address)[1] for address in (mine, program, theirs, passed_on))
    # Of a message older than the connection only the changes are stored: who made the first of them is not its author.
    for minute, actor, text in ((30, "U-peer", "Release on Friday."), (31, "U-anna", "Release it now.")):
        his = _in_place(tmp_path, text, ident="73.3", minute=minute, actor=actor, sent_at="2026-03-04T10:25:05+00:00", subtype="message_changed")
    assert row_at(work, his)[0]["text"] == "Release it now."
    assert row_at(work, _in_place(tmp_path, "Stop.", ident="76.1", minute=40, id_only=True))[0]  # an account named by ``actor.id`` alone


def test_his_words_never_stand_only_in_another_authors_row():
    """A parent that sent his whole message on: the shown original keeps its words beside the letter; a second copy of his does not."""
    from ouroboros.safety_evidence import same_words_once

    letter, shown = ({"source": source, "author": source, "content": WORDS * 20} for source in ("principal_task_message", "shown_owner_row"))
    rows = same_words_once(lambda value, compact=False: json.dumps(value), [letter, shown, {**shown, "msg_id": "row:1@b"}])
    assert [row.get("content") for row in rows] == [WORDS * 20, WORDS * 20, None]


def test_a_helper_bound_to_one_room_shows_that_rooms_words_alone(tmp_path, work):
    from ouroboros.presence_authority import PresenceCapabilityCeiling, PresenceToolGrant, presence_ceiling_payload
    from ouroboros.presence_capabilities import PresenceArgumentBinding

    def bound(room, tool="memory_read"):
        grant = PresenceToolGrant(tool, (PresenceArgumentBinding(("room_id",), "static", static_value=str(room)),))
        work.task_contract = {"capability_ceiling": presence_ceiling_payload(PresenceCapabilityCeiling(
            skill_name="behavior", skill_content_hash="a" * 64, profile_fingerprint="b" * 64, state_fingerprint="c" * 64,
            selection_fingerprint="d" * 64, model_slot="main", inline_max_rounds=3, tool_grants=(grant,), resource_grants=(), digest="0" * 64))}

    here, elsewhere, refused = _said(tmp_path, chat_id=5), _said(tmp_path, "Elsewhere."), (None, "this work may not read that row with memory_read")
    for tool, own in (("memory_read", True), ("read_file", False)):
        bound(5, tool)
        assert bool(row_at(work, here)[0]) is own and row_at(work, elsewhere) == refused, tool
    shown = _post(tmp_path, WORDS, "70.2", 12)
    _post(tmp_path, "And only that one.", "70.5", 13, thread="70.2")
    _post(tmp_path, "Stop, wait for me.", "70.3", 14)
    bound(shown.split("@")[0].removeprefix("row:"))
    assert evidence_refusal(work, shown) is None
    row, reply = shown_rows(work)  # and what followed there, from its own room alone: the check is told of the rest
    assert reply["content"] == "And only that one." and "; threads closed to this work were left out;" in row["host_note"]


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


def test_showing_a_reply_counts_and_shows_its_letter_once_but_keeps_the_original(tmp_path, work, monkeypatch):
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.peer_letter_reply import CAPTURE
    from tests._peer_letter_reply import _row, _selection

    text = "Long reply.\n" + "z" * 40000
    card = _row(tmp_path, state="done", reply="given", answer=None, answer_chars=len(text), to="Velm")
    monkeypatch.setattr("ouroboros.place_projection.letter_words", lambda *_: text)
    ref = ingress_reply(tmp_path, _selection(card, "answer"), web_chat_id=1, route_work=True)
    address = _said(tmp_path, "Discuss that here.", ts="2026-12-21T10:11:15+00:00", reply_to=stored_reply(ref))
    assert evidence_refusal(work, address) is None
    [shown] = shown_rows(work)
    quote = shown["reply_to"]
    assert shown["content"] == "Discuss that here." and shown["source"] == SHOWN
    assert (quote["text"], quote["author"], quote["address"]) == (text, "Velm", ref["address"])
    assert CAPTURE not in quote and json.dumps(shown).count("z" * 40000) == 1
    basis, error = cited_owner_basis(work, address)
    assert not error and basis["reply_to"][CAPTURE] == ref[CAPTURE]


def test_the_newest_showings_ride_within_one_bound_and_the_rest_are_named(tmp_path, work):
    from ouroboros.owner_citation import _SHOWN_CHARS

    long = [_said(tmp_path, f"{n} " + "x" * (_SHOWN_CHARS // 3), client_message_id=f"long-{n}") for n in range(4)]
    assert all(evidence_refusal(work, address) is None for address in (*long, long[0]))  # the first is shown again, last
    gap, *rows = shown_rows(work)
    assert [row["msg_id"] for row in rows] == [long[3], long[0]] and all(address in gap["content"] for address in long[1:3])
    assert "too long" in evidence_refusal(work, _said(tmp_path, "y" * _SHOWN_CHARS, client_message_id="huge")).text
    after, place = _work(tmp_path), _post(tmp_path, WORDS, "70.2", 12)
    later = [_post(tmp_path, f"{n} " + "w" * (_SHOWN_CHARS // 3), f"71.{n}", 13 + n) for n in range(4)]
    assert evidence_refusal(after, place) is None
    gap, *rows = shown_rows(after)  # what followed takes the room the shown rows leave, the newest first
    assert [row["msg_id"] for row in rows] == [place, *later[2:]] and f"2 of the rows that followed are not repeated, for want of room; they lie from {later[0]} to {later[1]}" in gap["content"]
    tight, green = _work(tmp_path), {"chat": "C-green", "place": "C-green"}
    wide = _post(tmp_path, "v" * (_SHOWN_CHARS // 2), "95.1", 40, **green)  # what is left out for room brings nothing after it
    _post(tmp_path, "Not that one.", "95.2", 41, **green)
    assert all(evidence_refusal(tight, address) is None for address in (wide, long[0], long[1]))
    assert [row.get("msg_id") for row in shown_rows(tight)[1:]] == long[:2] and wide in shown_rows(tight)[0]["content"]
    for spare in range(300, 1300, 100):  # a message is refused, or shown whole: never accepted and then left out
        for edge in (_said(tmp_path, "z" * (_SHOWN_CHARS - spare), client_message_id=f"edge-{spare}"),
                     _in_place(tmp_path, "z" * (_SHOWN_CHARS - spare), ident=f"90.{spare}", thread=f"91.{spare}", minute=30)):
            alone = _work(tmp_path)
            assert (evidence_refusal(alone, edge) is None) is (shown_rows(alone)[-1].get("msg_id") == edge if shown_rows(alone) else False), spare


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


def _place(root, state="silent", chat="C-blue"):
    place = places.connect_place(root, connector="bridge", provider="slack", account_id="T1", conversation_id=chat)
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


def test_a_word_that_carried_a_call_in_a_places_own_turn_is_told_where_it_can_stay(tmp_path, work):
    """Shown, his word serves this work alone; in the place's notes it serves the next ones. Said once the call ran, in that
    place's own turn, until a note there holds the row."""
    from ouroboros.place_words import with_destination_facts
    from ouroboros.tools.tool_result import ToolResult

    place, address, ran = _place(tmp_path, "active"), _said(tmp_path, "Write there freely."), ToolResult(status="ok", code="OK", text="Sent.")
    turn = _work(tmp_path, presence_event_identity="ev-1", focus={"place_id": place.place_id})

    def after(ctx, result=ran, shown=address):
        return with_destination_facts(ctx, "run_command", RUN, result, shown=shown)

    told = after(turn)
    filing = {"action": "add_note", "place_id": place.place_id, "owner_words": address}
    assert json.dumps(filing) in told.text and told.producer_text == "Sent." and told.host_annotations
    for unrun in (ToolResult(status="blocked", code="SAFETY_RETURNED", text="Not run."), ToolResult(
            status="unavailable", code="SAFETY_UNAVAILABLE", text="Not read.")):
        assert after(turn, unrun) is unrun
    assert after(turn, shown="") is ran and after(work) is ran
    assert after(turn, shown=_in_place(tmp_path, ident="78.1", minute=14, provider_facts={"posted_via_app": True})) is ran  # no note may stand on it
    assert after(_work(tmp_path, focus={"place_id": place.place_id})) is ran  # work it handed off answers nobody there
    assert _configure(turn, "add_note", place, owner_words=address)["notes"] and after(turn) is ran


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
    monkeypatch.undo()
    placed = _in_place(tmp_path)
    monkeypatch.setattr("ouroboros.place_arrivals.later_in_chat", lambda *a: (_ for _ in ()).throw(StoreError("busy")))
    assert evidence_refusal(work, placed) is None and "What they wrote in that chat since then cannot be read now" in shown_rows(work)[-1]["host_note"]


def test_what_followed_and_reached_the_work_itself_is_not_repeated(tmp_path, work, monkeypatch):
    shown, stop = _post(tmp_path, WORDS, "70.2", 12), _post(tmp_path, "Stop, wait for me.", "70.3", 13)
    assert evidence_refusal(work, shown) is None
    [_row, followed] = shown_rows(work)
    monkeypatch.setattr("ouroboros.owner_words.safety_owner_ids", lambda ctx, **_: [{f"row-sha256:{followed['row_sha256']}"}])
    [alone] = shown_rows(work)
    assert followed["msg_id"] == stop and alone["msg_id"] == shown and "since that message was sent stands among this work's own rows; other threads" in alone["host_note"]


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
