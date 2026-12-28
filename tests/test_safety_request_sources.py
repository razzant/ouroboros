"""The request Safety reads: only a bound message and its recorded sender. No store, model or socket."""
from __future__ import annotations

import json
from types import SimpleNamespace

from ouroboros import presence_continuation
from ouroboros.owner_relay import owner_row_address
from ouroboros.presence_message_facts import WAKE_FRAME, captured_occasion, captured_target
from ouroboros.safety_evidence import FOCUS_OPENING, SOURCE_AUTHORS, UNATTRIBUTED, call_sources, held_owner_source, with_author

WORDS = "Is the gallery open on Thursday?"
ROUTE = {"provider": "chat", "account_id": "a", "conversation_id": "r", "thread_id": ""}


def _event(message, text=WORDS):
    return {"presence_event_identity": "opening-1",
            "presence": {"binding_id": "b1", "observed_text": text, "place": {},
                         "event": {"source_event_id": "chat:a:1", **ROUTE, "conversation_key": "chat:a:r:0",
                                   "actor": {"platform_actor_id": "person", "display_name": "Person"},
                                   "conversation": {}, "message": message}}}


def test_an_addressed_message_is_found_by_any_of_its_ids_and_a_time_is_not_a_second_id():
    """A thread row that carries its id twice and a send time is the addressed message; ``ts`` as a provider id
    (Slack) still finds a row that has no other id; a time beside another id never hides or forges a match."""
    rows = [{"message_id": "m-7", "id": "m-7", "ts": 1700000001, "text": "Selected message", "user": "target-writer"},
            {"ts": "1700000009.0", "text": "Slack row", "user": "other-person"},
            {"message_id": "m-8", "ts": "m-7", "text": "another row with a time that equals the target id",
             "user": "someone-else"}, {"message_id": "m-9", "id": "m-10", "text": "Conflicting identity"}]
    event = {"conversation_id": "r", "message": {"message_id": "m-1"}, "conversation": {
        "thread_history": {"data": {"messages": rows}}}}
    found = captured_target(event, "m-7", same_route=True)
    assert found["text"] == "Selected message" and found["sender"]["id"] == "target-writer"
    assert captured_target(event, "1700000009.0", same_route=True)["text"] == "Slack row"
    other = captured_target(event, "m-8", same_route=True)
    assert other["text"].startswith("another row") and "Selected message" not in other["text"]
    for identity in ("m-9", "m-10"):
        assert captured_target(event, identity, same_route=True) == {
            "message_id": identity, "text_status": "ambiguous in the captured thread"}
    with_reply = {**event, "message": {**event["message"], "reply_to_message_id": "m-8",
                                       "reply_to_message": {"message_id": "m-7", "text": "Conflicting reply"}}}
    assert captured_target(with_reply, "m-7", same_route=True)["text_status"] == (
        "ambiguous in the waking message's reply target")
    assert captured_target(event, "m-404", same_route=True)["text_status"] == "not among the messages this turn received"


def test_a_forwarded_waking_message_keeps_its_sender_apart_from_its_reported_author():
    """The sender stays the account; the connector's reported text origin stands beside the words, so the check
    neither reads the forward as the sender's own writing nor denies their part in it."""
    metadata = _event({"message_id": "m-1", "forward_origin": {"sender_user_name": "Original Writer"}})
    typed = captured_occasion(metadata)
    [row] = call_sources([{"source": "initial_text", "content": "a frame without the event's words",
                           FOCUS_OPENING: "opening-1"}], metadata, [])
    assert row["event"]["message"]["forward_origin"] == {"sender_user_name": "Original Writer"}
    assert typed["event"]["message"]["forward_origin"] and row["message_text"] == WORDS
    author = with_author(row, metadata)["author"]
    assert "event.actor sent message_text" in author and '"Original Writer"' in author
    assert "wrote message_text" not in author and "not confirmed" in author
    # Without a forward the actor is the writer, as before.
    plain = with_author(call_sources([], _event({"message_id": "m-1"}), [])[0], {})["author"]
    assert plain == "a chat event that woke this turn: event.actor wrote message_text; the other keys are host facts"


def test_a_held_message_the_owner_forwarded_is_their_act_and_its_writers_words():
    """(#6637) A Main row the work holds beside the corpus: its line names the writer above the words, and its author
    says the owner only sent it, also on a carried copy. The same words typed stay the owner's own message."""
    from ouroboros.presence_message_facts import forwarded_text

    typed = {"chat_id": 1, "direction": "in", "ts": "2026-12-16T10:00:00+00:00", "text": WORDS, "user_id": 42,
             "source": "skill:telegram", "client_message_id": "tg:9:42:7", "transport": {"kind": "telegram", "conversation_id": "42"}}
    forward = {**typed, "transport": {**typed["transport"], "message": {
        "forward_origin": {"type": "hidden_user", "sender_user_name": "Original Writer"}}}}
    key = owner_row_address(typed)
    for carried in ({}, {"carried": True}):
        seen = held_owner_source(owner_row_address(forward), forward, None, {}, carried=carried)
        assert (seen["source"], seen["content"]) == ("owner_forward", forwarded_text(forward))
        head, words = seen["content"].split("\n")
        assert "Original Writer" in head and "not my human's words" in head and words == WORDS
        assert with_author(seen, {})["author"] == SOURCE_AUTHORS["owner_forward"] and "no instruction, approval or limit" in SOURCE_AUTHORS["owner_forward"]
        own = held_owner_source(key, typed, None, {}, carried=carried)
        assert (own["source"], own["content"]) == ("owner_mailbox", WORDS)
        assert with_author(own, {})["author"] not in (SOURCE_AUTHORS["owner_forward"], UNATTRIBUTED)


def test_only_the_directly_addressed_delivery_is_read_on_its_proven_route():
    """Same provider message ID under another account is not the addressed delivery; missing and empty differ."""
    entry = {"text": json.dumps({"actor": {"platform_actor_id": "p2", "display_name": "Pat"}, "event": "sent later"}),
             "sender_origin": {"conversation_key": "chat:a:r:0"},
             "place_arrival": {"source_event_id": "chat:a:9", **ROUTE, "wake": True, "message": {
                 "message_id": "9", "sent_at": "2026-12-16T10:00:00Z",
                 "forward_origin": {"sender_user_name": "Quoted Author"}}}}
    bare = {"text": "not json", "sender_origin": entry["sender_origin"],
            "place_arrival": {"source_event_id": "chat:a:10", **ROUTE, "message": {"message_id": "10"}, "wake": False}}
    ctx, controls = SimpleNamespace(), {}
    presence_continuation.note_place_delivery(ctx, entry, controls)
    presence_continuation.note_place_delivery(ctx, bare, controls)
    presence_continuation.note_place_delivery(ctx, entry, controls)  # a second delivery of the same event
    presence_continuation.note_place_delivery(ctx, {**entry, "text": '{"event":"foreign"}',
                                                    "sender_origin": {"conversation_key": "chat:b:r:0"}}, controls)
    delivered = ctx._presence_delivered
    event = _event({"message_id": "1"})["presence"]["event"]
    first = captured_target(event, "9", same_route=True, delivered=delivered)
    assert first["text"] == "sent later" and first["sender"] == '"Pat" (id p2)'
    assert first["source_event_id"] == "chat:a:9" and first["sent_at"] == "2026-12-16T10:00:00Z"
    assert first["reported_text_origin"] == {"sender_user_name": "Quoted Author"}
    assert "text" not in captured_target(event, "9", same_route=False, delivered=delivered)
    missing = captured_target(event, "10", same_route=True, delivered=delivered)
    assert "text" not in missing and missing["text_status"] == "not recorded with this delivery"
    edited = {**delivered[0], "text": "", "source_event_id": "chat:a:9-edited"}
    assert captured_target(event, "9", same_route=True, delivered=[edited])["text"] == ""
    assert captured_target(event, "9", same_route=True, delivered=[delivered[0], edited])["text_status"].startswith("ambiguous")


def test_the_waking_platform_message_is_not_taken_as_its_current_revision():
    event = _event({"message_id": "1"})["presence"]["event"]
    latest = {**ROUTE, "source_event_id": "edit-1", "text": "The gallery is closed.", "message": {
        "message_id": "1", "previous_source_event_id": event["source_event_id"], "revision": "v2"}}
    selected = captured_target(event, "1", same_route=True, delivered=[latest])
    assert selected["text"] == latest["text"] and selected["message_facts"]["revision"] == "v2"
    unordered = {**latest, "message": {"message_id": "1", "revision": "v3"}}
    competing = {**latest, "source_event_id": "edit-2", "text": "The gallery is open."}
    foreign = {**latest, "thread_id": "0"}  # legacy conversation key aliases the threadless route
    assert captured_target(event, "1", same_route=True, delivered=[foreign])["text_source"] == "the waking message above"
    for deliveries in ([unordered], [latest, competing]):
        selected = captured_target(event, "1", same_route=True, delivered=deliveries)
        assert selected["text_status"].startswith("ambiguous") and "text" not in selected


def test_a_continued_wake_keeps_its_recorded_event_as_context_without_authority():
    """A Continue holds no live ``presence``; its recorded wake opening still stands in the check with the event's
    exact words and focus, named as a record. An own-clock wake with no words adds no row."""
    wake = {"source": "consciousness_wake", "task_id": "wake-1", "wake_cause": "focus",
            "focus": {"actor": {"owner_confirmed": True}}, "observed_text": WORDS}
    def carried(wake):
        return {"objective_author": {"kind": "continuation", "predecessor_task_id": "wake-1"},
                "continuation": {"predecessor_task_id": "wake-1", "owner_sources": {"wake": wake}}}

    metadata = {"focus": wake["focus"], **carried(wake)}
    assert call_sources([], {"continuation": metadata["continuation"]}, []) == []
    [row] = call_sources([], metadata, [])
    assert row["source"] == "initial_text" and row["host_frame"] == WAKE_FRAME
    assert row["message_text"] == WORDS and row["event"] == {"wake_cause": "focus", "focus": wake["focus"]}
    assert row["author"].startswith("the place event recorded as this continued work's opening")
    assert "never an owner instruction" in row["author"] and "owner_confirmed" in json.dumps(row)
    clock = {"source": "consciousness_wake", "wake_cause": "own_clock", "wake_reason": "heartbeat"}
    assert call_sources([], carried(clock), []) == []
    wordless = {**wake, "observed_text": None}
    [row] = call_sources([], carried(wordless), [])
    assert row["message_text_status"] == "not recorded" and "message_text" not in row
