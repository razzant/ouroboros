"""The own clock's Safety capture reads the producer's facts before any display rendering."""

import asyncio
import json
from dataclasses import asdict, replace

import pytest

from ouroboros import card_store, chat_chain, consciousness_wake, dialogue_store, places, safety_wake
from ouroboros.consciousness_observation_views import safety_event
from ouroboros.dialogue_provenance import recorded_author
from ouroboros.presence_runner import PresenceTurnEvent, _log_dialogue
from supervisor.message_ingress import _chat_record
from tests._live_world import host_world as host_world
from tests._safety_fixtures import supervisor as supervisor
from tests._safety_wake_shared import _bundle, _view, wake as wake


STAMP = "2030-03-17T17:45:00+00:00"
NOW = 1_900_000_000
ACCOUNTS = places.OwnerAccounts({"office": (places.OwnerAccount("person", account_id="team"),)})


def _capture(row, result=None):
    kind = consciousness_wake._row_kind(row, ACCOUNTS)
    assert kind
    return safety_event(kind, row, result or {}, fact=None, now=NOW, accounts=ACCOUNTS)


def _inbound(root, words, *, room=1, source="web", meta=None, **extra):
    return _chat_record("in", room, 1, words, ts=STAMP, source=source, message_meta=meta,
                        drive_root=root, require_write=True, **extra)[1]


def _place(root, key, message, *, facts=(), actor=None, text="Text", **extra):
    event = PresenceTurnEvent(key, "slack", "team", "room", "", "slack:team:room",
                              {"platform_actor_id": "person", **(actor or {})}, {}, message, text, facts=facts)
    presence = {"event": asdict(event), "place_id": "office", "binding_id": "link"}
    task = {"metadata": {"presence": presence, "focus": {"place_id": "office"}}, **extra}
    return _log_dialogue(root, direction="in", chat_id=222, user_id=8, text=event.text,
                         event=event, task=task, task_id=key, ts=STAMP).row


def test_program_receipts_and_restricted_letters_in_the_same_observation(tmp_path):
    author = {"declared_author": recorded_author("Night shift")}
    words = "  Program data.\nSecond line.  "
    note = _inbound(tmp_path, words, meta=author, client_message_id="note")
    late = _inbound(tmp_path, "Restricted result.", meta={**author, "late_report_sha256": "a" * 64},
                    client_message_id="letter")
    notice = {"chat_id": 200, "ts": STAMP, "direction": "system", "role": "system", "source": "inbox",
              "client_message_id": "project-notice:" + "b" * 64, "type": "project_notice",
              "text": "Notice · inbox", "agent_note_text": "A delivery is waiting."}
    for row in (note, late, notice):
        dialogue_store.append(tmp_path, "chat", row)
    normal = consciousness_wake.observe_wake(tmp_path, boundary=None, since=0, now=NOW)
    captured = consciousness_wake.observe_wake(tmp_path, boundary=None, since=0, now=NOW, safety_mask=str)
    assert normal.events == captured.events and normal.boundary == captured.boundary
    notes = [r for kind, r in captured.safety_rows if kind == "agent_note"]
    assert [r["text"] for r in notes] == [words, "", notice["agent_note_text"]]
    assert all(r["facts"]["program"] and not r["owner"] for r in notes)
    assert "Night shift" in str(notes[0]["author"]) and "inbox" in str(notes[2]["author"])
    assert notes[1]["facts"]["late_result"]["address"] == chat_chain.format_address(chat_chain.row_address(late))
    assert "Restricted result" not in str(notes) and note["text"] not in str(notes)


def test_call_recognition_and_its_correction_remain_distinct(host_world):
    host = host_world.host
    original = "Yes, send it." + " x" * 900
    correction = "No, wait." + " y" * 900

    async def captions():
        await host.caption("owner", original, "first")
        await host.caption("owner", "Another utterance.", "second")
        await host.caption("owner", correction, "first", replace=True)

    asyncio.run(captions())
    rows = [entry.row for entry in dialogue_store.iter_rows(host.ctx.drive_root, "chat")
            if entry.row.get("source") == "live_call" and entry.row["direction"] == "in"]
    first, middle, later = map(_capture, rows)
    assert first["text"] == original and first["owner"] and not later["owner"] and later["text"] == correction
    initial, changed = (r["facts"]["live_call"] for r in (first, later))
    assert initial["source"] == "live_call" and changed["source"] == "call_transcript_revision"
    assert changed["version_of"] == {"address": initial["address"], "version": 2}
    assert changed["address"] != initial["address"] != middle["facts"]["live_call"]["address"]
    assert len(host.ctx._owner_directives) == 2


def test_a_meeting_participant_does_not_inherit_the_openings_files_or_author(tmp_path):
    from ouroboros.presence_call import record_call_utterance

    opening = PresenceTurnEvent("meet", "meeting", "team", "room", "", "meeting:team:room",
                                {"platform_actor_id": "person"}, {}, {"message_id": "start"}, "Join")
    task = {"id": "meeting", "chat_id": 222, "attachment_manifest": [{"label": "entry.txt"}],
            "metadata": {"presence": {"binding_id": "meet", "place_id": "office", "event": asdict(opening)}}}
    key = record_call_utterance(tmp_path, task, direction="in", text="Heard here.", speaker_label="Sam", utterance_id="1")
    row = dialogue_store.rows_by_client_id(tmp_path, key, chat_id=222)[0].row
    event = _capture(row)
    assert event["facts"]["live_call"]["source"] == "call_participant"
    assert not event["owner"] and event["author"]["display_name"] == "Sam"
    assert not event["id"] and "entry.txt" not in str(event)


def test_owner_telegram_transport_is_not_a_providerless_place(tmp_path):
    transport = {"kind": "telegram", "conversation_id": "42", "bot_id": "777", "sender_label": "Telegram (Sam)"}
    row = _inbound(tmp_path, "Hold the delivery.", room=42, source="skill:telegram", transport=transport,
                   sender_label=transport["sender_label"], client_message_id="tg:777:42:9")
    owner = _capture(row)
    assert owner["owner"] and not owner["place"] and not owner["route"][0]
    assert owner["text"] == row["text"] and not owner["facts"]
    # With a Place stamp even a confirmed account needs a provider for the second check.
    place = _place(tmp_path, "arrival", {"message_id": "42"})
    place["transport"].pop("provider")
    assert not _capture(place)["owner"]


def test_only_place_owners_need_a_second_account_confirmation(wake):
    from ouroboros.own_sends import record_result

    root = wake.root
    places.connect_place(root, connector="listener", provider="slack", account_id="team", place_id="office")
    places.edit_place(root, "office", "confirm_owner_account", author="owner", platform_actor_id="person")
    bridge = _inbound(root, "Do not send.", source="skill:bridge",
                      transport={"provider": "slack", "account_id": "team", "conversation_id": "elsewhere"})
    dialogue_store.append(root, "chat", bridge)
    _place(root, "original", {"message_id": "one"}, text="Use the office.")
    _place(root, "echo", {"message_id": "two"}, text="Own post.")
    wake.prepare()
    assert record_result(root, {"annotations": {"readOnlyHint": False}},
                         '{"conversation_id":"room","message_id":"two"}', via="fixture")
    assert wake.check()[0]
    occasion = _bundle(wake.calls[-1]["user_prompt"])["occasion"]
    assert [row[4] for _, row in occasion["wake_observation"]["passive_owner"]] == [
        "Do not send.", "Use the office."]
    assert "Do not send." not in str(occasion["sources"])
    places.edit_place(root, "office", "revoke_owner_account", author="owner", platform_actor_id="person")
    assert wake.check({"channel": "C", "text": "Another call."})[0]
    assert [row[4] for _, row in _view(wake.calls[-1]["user_prompt"])["passive_owner"]] == ["Do not send."]


@pytest.mark.parametrize("app, bot, program", [(None, False, True), ("posted_via_app", False, False),
                                                 ("actor_is_bot", False, False), ("posted_via_app", True, True)])
def test_a_connector_bot_fact_and_an_apps_qualification(tmp_path, app, bot, program):
    provider = {"private": "raw envelope", **({app: True} if app else {})}
    row = _place(tmp_path, "app", {"provider_facts": provider}, facts=("from_bot",), actor={"is_bot": bot})
    event = _capture(row)
    assert bool(event["facts"].get("program")) is program
    assert bool(event["facts"].get("posted_via_app")) is bool(app)
    assert event["owner"] is not program and "raw envelope" not in str(event)
    retained = _capture({"type": "task_summary", "summary_kind": "host_task_facts", "presence_recovery": {},
                         "source_event": row["transport"], "source_text": row["text"]})
    assert not retained["owner"] and bool(retained["facts"].get("program")) is program


def test_structured_actor_kinds_do_not_cost_the_wake_its_check(wake):
    for key, kind in (("one", {"kind": "bot"}), ("two", ["agent"])):
        _place(wake.root, key, {"message_id": key}, actor={"kind": kind})
    dialogue_store.append(wake.root, "chat", _inbound(wake.root, "Wait until tomorrow."))
    wake.prepare()
    assert wake.check()[0]
    view = _view(wake.calls[0]["user_prompt"])
    assert [row[1] for thread in view["threads"] for row in thread[-1]] == ["one", "two"]
    assert all("kind" not in actor for actor in view["actors"])
    assert [row[4] for _, row in view["passive_owner"]] == ["Wait until tomorrow."]


def test_replayed_bot_fact_stays_with_its_event(wake, monkeypatch):
    from ouroboros import place_arrivals, presence_runner
    from ouroboros.presence_admission import admit_presence_turn
    from tests._store_shared import seed_result

    root, place = wake.root, wake.connect("team")
    places.edit_place(root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="person")
    admission = admit_presence_turn(drive_root=root, authenticated_transport_skill="fixture",
                                    provider="slack", account_id="team", conversation_id="room")
    monkeypatch.setattr(presence_runner, "utc_now_iso", lambda: STAMP)
    for key in ("heard", "turn", "retry", "app", "mismatch", "original"):
        message = {"message_id": key, "provider_facts": {"posted_via_app": key == "app"}}
        event = PresenceTurnEvent(key, "slack", "team", "room", "", "slack:team:room",
                                  {"platform_actor_id": "person"}, {}, message, "Do not send.",
                                  facts=None if key == "heard" else ("any_message",))
        presence_runner.capture_presence_event(admission, event, drive_root=root)
        if key == "original":
            continue
        replay = replace(event, facts=("any_message", "from_bot"))
        task = presence_runner.capture_presence_event(admission, replay, drive_root=root)
        if key in ("heard", "app"):
            place_arrivals.record_heard(root, task, replay, "no_wake_match")
        else:
            if key == "mismatch":
                task["metadata"]["presence_event_identity"] = "0" * 64
            turn = presence_runner._successor_id(task["id"]) if key == "retry" else task["id"]
            seed_result(root, turn, {"status": "completed", "metadata": task["metadata"]})
    monkeypatch.setattr(place_arrivals, "another_hand", lambda *a: pytest.fail("reopened history"))
    monkeypatch.setattr(place_arrivals, "admitted_facts", lambda *a: pytest.fail("reopened settlement"))
    plain = consciousness_wake.observe_wake(root, boundary=None, since=0, now=NOW)
    captured = consciousness_wake.observe_wake(root, boundary=None, since=0, now=NOW, safety_mask=str)
    assert plain.source_bytes() == captured.source_bytes() and plain.boundary == captured.boundary
    wake.prepare()
    assert wake.check()[0]
    view = _view(wake.calls[0]["user_prompt"])
    owner = {row[1]: row for _, row in view["passive_owner"]}
    assert set(owner) == {"app", "mismatch", "original"} and owner["app"][6]["posted_via_app"]
    assert all(row[4] == "Do not send." for row in owner.values())
    programs = {row[1]: row[6] for thread in view["threads"] for row in thread[-1]}
    assert set(programs) == {"heard", "turn", "retry"} and all(f["program"] for f in programs.values())


@pytest.mark.parametrize("position, kept", [(2, True), (0, True), ("2", False), (True, False), (2.0, False), (None, False)])
def test_an_albums_item_keeps_its_position(tmp_path, position, kept):
    item = {"media_group_id": "album", "media_group_position": position}
    facts = _capture(_place(tmp_path, "second", {**item, "reply_to_message": {"message_id": "first", **item}}))["facts"]
    for shown in (facts, facts["reply"]):
        assert shown["media_group_id"] == "album" and shown.get("media_group_position") == (position if kept else None)
    alone = _capture(_place(tmp_path, "alone", {"media_group_position": 2}))["facts"]
    assert "media_group_position" not in alone


def test_an_unknown_presence_outcome_keeps_its_producers_facts_under_the_mask(tmp_path):
    from ouroboros.presence_recovery import retained_turn_facts
    from ouroboros.presence_runner import presence_unknown_outcome

    secret = "private-operation"
    unknown = presence_unknown_outcome({"_last_llm_error_kind": "provider_outcome_unknown",
                                        "_pending_transport_outcome": {"operation_id": "op-" + secret}})
    assert set(unknown) == {"source", "error_kind", "operation_id"} and all(unknown.values())
    event = _place(tmp_path, "asked", {"message_id": "one"})["transport"]
    result = {"task_id": "turn", "status": "failed", "metadata": {
        "presence": {"event": event, "place_id": "office", "observed_text": "Text"}, "presence_unknown_outcome": unknown}}
    row = {"type": "task_summary", "task_id": "turn"}
    retained = {**row, "summary_kind": "host_task_facts", "presence_recovery": retained_turn_facts(result, "turn"),
                "source_event": event, "source_text": "Text"}
    for captured in (_capture(row, result), _capture(retained)):
        assert captured["facts"]["uncertainty"] == unknown
        masked = safety_wake.masked(captured, lambda text: text.replace(secret, "***"))
        assert masked["facts"]["uncertainty"] == {**unknown, "operation_id": "op-***"}


def test_a_first_sighting_after_edit_is_not_a_change_or_deletion(tmp_path):
    first = _capture(_place(tmp_path, "original", {"edited_at": STAMP}))
    assert first["owner"] and first["facts"]["edited_at"] == STAMP and "revision" not in first["facts"]
    changed = _capture(_place(tmp_path, "changed", {"previous_source_event_id": "original"}))
    assert changed["facts"]["previous_source_event_id"] == first["facts"]["source_event_id"]
    for key, message in (("edit", {"event_kind": "edit"}), ("telegram", {"event_kind": "edited_message"}),
                         ("change", {"non_text": [{"kind": "state_change", "description": "Changed"}]}),
                         ("slack", {"subtype": "message_changed"}), ("gone", {"subtype": "message_deleted"}),
                         ("gone2", {"event_kind": "message_deleted"})):
        event = _capture(_place(tmp_path, key, message))
        assert event["owner"] is (key not in {"gone", "gone2"}) and event["facts"]["revision"]
        assert bool(event["facts"].get("deleted")) is (key in {"gone", "gone2"})
    assert changed["facts"]["revision"] and changed["owner"]


@pytest.mark.parametrize("extra", [
    {"forward_origin": {"sender_user": {"id": "someone-else"}}},
    {"forward_origin": {"sender_user": {"attribution": "unknown"}}},
    {"original_author": {"platform_actor_id": "someone-else"}}, {"original_author": {}},
])
def test_editing_someone_elses_words_does_not_make_them_the_owners(tmp_path, extra):
    changed = _capture(_place(tmp_path, "changed", {"event_kind": "edit", **extra}))
    assert changed["facts"]["revision"] and not changed["owner"]
    assert not _capture(_place(tmp_path, "bot", {"event_kind": "edit"}, facts=("from_bot",)))["owner"]
    assert not _capture(_place(tmp_path, "state", {"previous_source_event_id": "before"}, text=""))["owner"]


@pytest.mark.parametrize("provider,room,sender,message,state,own", [
    ("slack", "C17", "other", {"provider_message_id": " 501 "}, "delivered", True),
    ("slack", "D17", "other", {"message_id": 501}, "delivered", False),
    ("slack", "D17", "team", {"message_id": 501}, "delivered", True),
    ("telegram", "-1001234567890", "other", {"message_id": 501}, "accepted", True),
    ("telegram", "-620", "other", {"message_id": 501}, "delivered", False),
    ("telegram", "721", "other", {"message_id": 501}, "delivered", False),
    ("telegram", "-1001234567890", "other", {"message_id": 501, "kind": "operation"}, "delivered", False),
    ("telegram", "-1001234567890", "other", {"message_id": 501, "reaction": {}}, "delivered", False),
    ("telegram", "-1001234567890", "other", {"message_id": 501}, "uncertain", False),
])
def test_wake_receipts_need_a_matching_post_in_this_chat(tmp_path, monkeypatch, provider, room, sender, message, state, own):
    from ouroboros.presence_delivery import PresenceDeliveryRecorder

    place = places.connect_place(tmp_path, connector="listener", provider=provider, account_id="team")
    places.edit_place(tmp_path, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="person")
    receipt = PresenceDeliveryRecorder(tmp_path)
    report = {"schema_version": 1, "delivery_id": "send", "part_id": "0", "state": state, "provider": provider.upper(),
              "account_id": sender, "conversation_id": room, "thread_id": "9", "text": "Formatted differently",
              "format": "text", "message": message, "origin": {"kind": "tool"}}
    receipt.record("writer", report)
    for key, ident in (("post", 501), ("other", 502)):
        event = PresenceTurnEvent(key, provider, "team", room, "", f"{provider}:team:{room}:0",
                                  {"platform_actor_id": "person"}, {}, {"message_id": ident}, "Same words")
        task = {"metadata": {"presence": {"place_id": place.place_id, "binding_id": "listener", "event": asdict(event)}}}
        _log_dialogue(tmp_path, direction="in", chat_id=222, user_id=1, text=event.text, event=event,
                      task=task, task_id=key, ts=STAMP)
    rows = [(r.seq, r.row) for r in dialogue_store.iter_rows(tmp_path, "chat")]
    for ordered in (rows, list(reversed(rows))):
        monkeypatch.setattr(consciousness_wake, "_chat_window", lambda *_: (ordered, {"lower": 0, "upper": 3}))
        observation = consciousness_wake.observe_wake(tmp_path, boundary=None, since=0, now=NOW, safety_mask=str)
        copies = {row["id"]: row for _, row in observation.safety_rows if row.get("id")}
        assert copies["502"]["owner"] and copies["501"]["owner"] is not own
        assert bool(copies["501"]["facts"].get("own_delivery")) is own


@pytest.mark.parametrize("timed", (True, False))
def test_replacement_receipt_belongs_only_to_the_linked_edit(tmp_path, timed):
    from ouroboros.presence_delivery import PresenceDeliveryRecorder

    places.connect_place(tmp_path, connector="listener", provider="slack", account_id="team", place_id="office")
    places.edit_place(tmp_path, "office", "confirm_owner_account", author="owner", platform_actor_id="person")
    _place(tmp_path, "last", {"previous_source_event_id": "edit", "event_kind": "edit"}, text="My correction.")
    _place(tmp_path, "edit", {"message_id": "new", "previous_source_event_id": "original", "event_kind": "edit",
                              **({"edited_at": STAMP} if timed else {})}, text="An automatic change.")
    _place(tmp_path, "original", {"message_id": "post"}, text="My first message.")
    PresenceDeliveryRecorder(tmp_path).record("another-connector", {
        "schema_version": 1, "delivery_id": "replacement", "part_id": "0", "state": "delivered", "provider": "slack",
        "account_id": "team", "conversation_id": "room", "thread_id": "", "text": "", "format": "text",
        "message": {"kind": "operation", "target_message_id": "post", "replacement_text": "An automatic change.",
                    "edited_at": STAMP}, "origin": {"kind": "tool"}})
    observation = consciousness_wake.observe_wake(tmp_path, boundary=None, since=0, now=NOW, safety_mask=str)
    evidence = {row["text"]: row for _, row in observation.safety_rows if row.get("route")}
    assert {words for words, row in evidence.items() if row["owner"]} == {"My first message.", "My correction."}
    edit = evidence["An automatic change."]["facts"]
    assert ("own_delivery" in edit) is timed and ("authorship_gap" in edit) is not timed


def test_report_keeps_transport_identity_only():
    row = {"type": "task_summary", "task_id": "writer"}
    route = {"provider": "slack", "account_id": "team", "conversation_id": "room", "thread_id": "topic"}
    focus = {"place_id": "office", "conversation_key": "opaque", "actor": {"display_name": "private"}}
    event = {**route, "source_event_id": "opening", "message": {"raw": "private"}}
    for metadata in ({"presence": {"event": event}, "focus": focus}, {"focus": focus, "focus_transport": route},
                     {"focus": {**focus, "transport": route}}):
        result = {"metadata": metadata, "task_id": "writer", "status": "completed", "wake_summary": "Done"}
        origin = _capture(row, result)["origin"]
        assert origin == {**route, "place_id": "office", **({"source_event_id": "opening"} if "presence" in metadata else {})}


def test_anonymous_reactions_keep_each_reported_count(tmp_path):
    counts = [{"type": "emoji", "value": "heart", "count": 0}, {"type": "emoji", "value": "eyes", "count": 9}]
    message = {"reaction": {"schema_version": 1, "change": "count", "counts": counts,
                            "target": {"message_id": "original", "resolution": "resolved"}}}
    event = _capture(_place(tmp_path, "count", message, actor={"kind": "anonymous", "platform_actor_id": ""}, text=""))
    assert not event["owner"] and event["facts"]["reaction"]["counts"] == counts


def test_a_living_card_records_typed_words_separately_from_card_data(tmp_path, monkeypatch):
    card = card_store.write_card(tmp_path, chat_id=1, task_id="maker", title="Routes",
                                 fallback_text="Choose", kind="components", body={"components": []})
    card_id = card["card_id"]
    values = {"quote": "Proposed", "comment": "  Wait until Friday.  ", "private-field": 7}

    def forward(key, form, entered):
        saved = card_store.record_submission(tmp_path, card_id, request_id=key, revision=1, action_id="go",
                                             label="Start", values=form, once=False, entered=entered)["submission"]
        press = {"task_id": "maker", "card_id": card_id, "request_id": key,
                 "submission": card_store.press_snapshot(saved)}
        return _inbound(tmp_path, card_store.owner_press_text("Start", form), meta={"card_press": press},
                        client_message_id=f"card_input:{card_id}:{key}")

    typed, button, old = forward("one", values, ["comment"]), forward("two", None, None), forward("old", values, None)
    monkeypatch.setattr(card_store, "load_card", lambda *_: pytest.fail("the wake reopened the card"))
    arrival = safety_wake.masked(_capture(typed), lambda v: v.replace("private-field", "masked"))
    evidence = arrival["facts"]["card_press"]
    assert arrival["owner"] and arrival["text"] == values["comment"]
    assert evidence["entered_fields"] == ["comment"] and evidence["pressed_label"] == "Start"
    assert dict(evidence["submitted_values"]) == {"quote": "Proposed", "comment": values["comment"], "masked": 7}
    assert evidence["author"] == "Ouroboros, task maker" and "Routes" in evidence["text"]
    act = _capture(button)
    assert act["text"] == "" and act["facts"]["card_press"]["source"] == "owner_press"
    for row in (old, {**old, "card_press": {"card_id": card_id, "task_id": "maker", "request_id": "old"}},
                {k: v for k, v in old.items() if k != "card_press"}):
        legacy = _capture(row)
        assert not legacy["owner"] and not legacy["text"]
        assert legacy["facts"]["card_press"]["source"] == "owner_card_input"
        assert "Proposed" in str(legacy["facts"]["card_press"])


def test_passive_answers_keep_the_offered_terms_under_the_card_authors(wake, monkeypatch):
    from ouroboros import owner_quiz
    from ouroboros.artifacts import read_actor_source_bytes
    from tests._store_shared import seed_result

    old, new = "old-private-value", "new-private-value"
    words = "  Never use option one.  "
    card = {"state": "answered", "answered_at": STAMP, "question": "Choose an audience.",
            "options": ["Group", "Private"], "option_details": ["All readers " + old, "One reader " + new]}
    # The announcement has its own snapshot. The program's card arrives as a task transition alone.
    row = {"type": "quiz_answer", "task_id": "writer", "direction": "system", "chat_id": 1, "ts": STAMP}
    dialogue_store.append(wake.root, "chat", {**row, "quiz": {**card, "quiz_id": "ask", "comment": words}})
    seed_result(wake.root, "program", {"status": "running", "owner_quiz": {
        "host": {**card, "quiz_id": "host", "computer_offer": "hidden-fingerprint", "answered_index": 1}}})
    protected = {**card, "quiz_id": "protected", "secret_request": {"plugin_name": "fixture"},
                 "secret_outcome": {"event": "secret_filled", "pluginName": "fixture", "fields": ["field"]},
                 "options": ["protected-label"], "comment": "protected-value"}
    dialogue_store.append(wake.root, "chat", {**row, "quiz": protected})
    monkeypatch.setattr(owner_quiz, "quiz_states", lambda *a, **kw: pytest.fail("reopened the quiz"))
    monkeypatch.setattr(wake.module, "configured_secret_values", lambda **kw: (old,))
    bound = wake.prepare()
    kept = read_actor_source_bytes(wake.root, "work", bound["safety_source"])
    assert old.encode() not in kept and b"protected-value" not in kept and b"hidden-fingerprint" not in kept
    monkeypatch.setattr(wake.module, "configured_secret_values", lambda **kw: (new,))
    assert wake.check()[0]
    bundle = _bundle(wake.calls[-1]["user_prompt"])
    view = bundle["occasion"]["wake_observation"]
    answer, press = [text for _, text, _ in view["passive_owner"]]
    assert words in answer and "pressed" not in answer and "card by Ouroboros, task writer" in answer
    assert "card by Host program" in press and "pressed option 2" in press
    for text in (answer, press):
        assert "1. Group (All readers ***)\n2. Private (One reader ***)" in text
    assert "protected-label" not in str(view) and "secret_filled" in str(view["other"])
    assert words not in str(bundle["occasion"]["sources"]) + str(bundle["standing_delegation"])


def test_reply_reference_and_file_facts_never_import_a_preview_or_path(tmp_path):
    from ouroboros.chat_references import reference_from_row

    parent = {"chat_id": 1, "ts": STAMP, "direction": "out", "text": "Private preview", "task_id": "prior"}
    reference = reference_from_row(parent)
    for room, target in [(1, reference), (202, {"address": "task:prior", "kind": "work_card", "snippet": "Private"}),
                         (202, {"address": reference["address"], "unresolved": True})]:
        upload = {"name": "map.txt", "size": 11, "kind": "file", "sha256": "e" * 64, "upload": "Private"}
        event = _capture(_inbound(tmp_path, "Wait.\n\n[Attached file: map.txt]", room=room,
                                  meta={"reply_to": {**target, "excerpt": {"text": "Private"}}, "attachments": [upload]}))
        reply = event["facts"]["reply_to"]
        assert reply["address"] == target["address"] and reply.get("kind") == target.get("kind")
        assert reply["status"] == ("unresolved" if target.get("unresolved") else "reference only")
        assert event["facts"]["attachments"][0]["sha256"] == upload["sha256"]
        assert event["text"] == "Wait." and "Private" not in str(event)


def test_file_only_messages_distinguish_staging_from_the_parents_file(tmp_path):
    manifest = [{"ordinal": 0, "label": "scan.png", "status": "staged", "sha256": "c" * 64,
                 "mime": "image/png", "size": 2, "abs_path": "Private", "relpath": "Private"}]
    message = {"attachments": [{"file_name": "scan.png", "file_id": "Private", "status": "staged"},
                               {"file_name": "large.zip", "status": "too_large"}],
               "reply_to_message": {"message_id": "prev", "attachments": [
                   {"file_name": "prior.pdf", "file_size": 391, "file_id": "Private"}]}, "raw": {"x": "Private"}}
    row = _place(tmp_path, "scan", message, text="", attachment_manifest=manifest,
                 attachment_manifest_ref={"count": 2, "path": "Private"})
    event = _capture(row)
    facts = event["facts"]
    assert facts["unreceived"][0]["status"] == "too_large" and facts["attachments"][0]["name"] == "scan.png"
    assert facts["staged_attachments"]["items"][0]["sha256"] == "c" * 64
    assert facts["staged_attachments"]["total_declarations"] == 2
    assert event["reply_id"] == "prev" and facts["reply"]["attachments"][0]["name"] == "prior.pdf"
    assert "Private" not in str(event)


def test_a_display_name_cannot_leak_the_prefix_of_a_secret_before_masking():
    from ouroboros.project_naming import admission_names

    secret = "private-start-" + "t" * 400
    description = "Study " + secret
    title, preview = admission_names({}, description)
    assert "private-start" in preview and secret not in preview
    report = {"task_id": "r", "status": "completed", "title": title, "suggested_name": preview,
              "description": description, "text": "Raw opening", "wake_summary": "Report " + secret}
    for row in (report, {**report, "description": ""}, {**report, "title": preview}):
        data = _capture({"type": "task_summary", "task_id": "r"}, row)
        masked = safety_wake.masked(data, lambda v: v.replace(secret, "masked"))
        assert "private-start" not in json.dumps(masked) and "Raw opening" not in str(masked)
        assert masked["title"] == "" and masked["text"] == "Report masked" and masked["task"] == "r"


def test_continue_title_stays_in_the_minds_view_only(wake, monkeypatch):
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.project_facts import project_id_from_display_name
    from ouroboros.project_naming import CONTINUE_TITLE_PREFIX, admission_names
    from ouroboros.projects_registry import create_project
    from tests._store_shared import seed_result

    secret = "private-start-" + "x" * 120
    title = CONTINUE_TITLE_PREFIX + ("Review " + secret)[:80]
    name, _ = admission_names({"title": "Review " + secret}, "")
    project = create_project(wake.root, project_id_from_display_name(name), name=name)
    seed_result(wake.root, "successor", {"title": title, "suggested_name": title, "status": "failed",
        "reason_code": "provider_unavailable", "project_id": project["id"], "ts": STAMP, "updated_at": STAMP,
        "metadata": {"continuation": {"predecessor_task_id": "first", "work_id": "first"}},
        "objective": "Raw work order", "wake_summary": "Report from the author."})
    monkeypatch.setattr(wake.module, "configured_secret_values", lambda **kw: (secret,))
    bound = wake.prepare()
    assert title in wake.ctx.messages[1]["content"]
    assert b"private-start" not in read_actor_source_bytes(wake.root, "work", bound["safety_source"])
    assert wake.check()[0]
    view = _view(wake.calls[-1]["user_prompt"])
    assert "private-start" not in str(view) and "Raw work order" not in str(view)
    assert view["works"][0][1:5] == ["successor", "failed", "", "Report from the author."]
    [line] = [event[2] for event in view["other"] if event[1] == "fallen_work"]
    assert "task successor" in line and "continuation of first" in line
    assert view["works"][0][-1]["project"] == f"room {project['chat_id']}" in line


def test_a_knowledge_change_is_a_count_because_a_projects_id_can_hold_a_part_of_a_secret(wake, monkeypatch):
    from ouroboros import knowledge, knowledge_versions
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.project_facts import project_id_from_display_name
    from ouroboros.project_naming import admission_names
    from ouroboros.projects_registry import create_project

    secret, observe = "private-start-" + "x" * 120, consciousness_wake.observe_wake
    name, _ = admission_names({"title": "Review " + secret}, "")
    project = create_project(wake.root, project_id_from_display_name(name), name=name)["id"]
    assert "private-start" in project and secret not in project
    for topic in ("river", "bridge"):
        page = knowledge.resolve_knowledge_address(wake.root, topic, f"project:{project}")
        assert knowledge.write_knowledge_note(page, "Words of another focus.").ok
    with knowledge_versions.journal_path(page).open("a", encoding="utf-8") as journal:
        journal.write("[]\nunfinished")  # a skipped row, then one still being written
    monkeypatch.setattr(wake.module, "configured_secret_values", lambda **kw: (secret,))
    seen = []

    def since_an_empty_shelf(*args, **kw):
        kw["boundary"] = {"knowledge": {}}
        seen.extend((observe(*args, **{**kw, "safety_mask": None}), observe(*args, **kw)))
        return seen[1]

    monkeypatch.setattr(consciousness_wake, "observe_wake", since_an_empty_shelf)
    bound = wake.prepare()
    plain, captured = seen
    assert plain == captured and plain.full_text() == captured.full_text() and plain.source_bytes() == captured.source_bytes()
    opening = wake.ctx.messages[1]["content"]
    assert opening.count(f"- knowledge project:{project}/") == 2 and len(bound["gaps"]) == 2
    assert all(project in gap and gap in opening for gap in bound["gaps"])
    assert b"private-start" not in read_actor_source_bytes(wake.root, "work", bound["safety_source"])
    assert wake.check()[0]
    view = _view(wake.calls[-1]["user_prompt"])
    assert "private-start" not in str(view) and view["counts"]["knowledge_change"] == 2
    assert view["counted_only"] == {"knowledge_change": 2} and view["gaps"] == 2
    assert view["coverage"].count("knowledge changes not read in full") == 2


def test_a_refused_start_is_reported_without_the_title_cut_from_its_request(monkeypatch):
    from types import SimpleNamespace
    from supervisor import events_project_routing as routing, message_bus

    secret, sent = "private-start-" + "x" * 120, []
    monkeypatch.setattr(message_bus, "notification_chat_route", lambda chat: chat)
    monkeypatch.setattr(routing, "_promotion_notice_transport", lambda *a: None)
    monkeypatch.setattr(routing, "_routing_notice_reply", lambda *a: None)
    ctx = SimpleNamespace(send_with_budget=lambda chat, text, **kw: sent.append((text, kw)))
    routing._notify_host_initiated_refusal(ctx, {"host_initiated": True, "chat_id": 1, "objective": secret},
                                           {"status": "needs_manual_target", "reason": "fixture_reason", "task_id": "t"})
    [(text, kw)] = sent
    assert text.startswith("private-start") and secret not in text
    row = {"direction": "system", "role": "system", "type": kw["system_type"], "task_id": kw["task_id"], "chat_id": 1,
           "ts": STAMP, "text": text, "notice": kw["progress_meta"]["notice"]}
    assert consciousness_wake._row_kind(row, ACCOUNTS) == "host_notice"
    event = _capture(row)
    assert event["text"] == "Task · " + text.split(" · ", 1)[1] and "fixture_reason" in event["text"]
    assert "private-start" not in str(event) and event["task"] == "t"
    del row["notice"]  # a notice of plain text keeps it whole
    assert _capture(row)["text"] == text


def test_live_links_follow_event_text_and_embedded_links_their_own_fields(wake, monkeypatch):
    old, new = "old-private-value", "new-private-value"
    link = {"type": "text_link", "url": "https://example.org", "offset": 2, "length": 4}
    message = {"text": "😀link", "entities": [link], "caption": old + " words", "caption_entities": [link],
               "reply_to_message": {"message_id": "parent", "text": new, "entities": [link],
                                    "caption": "😀site", "caption_entities": [link]}}
    for key, text in (("live", "😀live"), ("short", "X"), ("before", old), ("after", new)):
        _place(wake.root, key, {**message, "message_id": key}, text=text)
    monkeypatch.setattr(wake.module, "configured_secret_values", lambda **kw: (old,))
    wake.prepare()
    monkeypatch.setattr(wake.module, "configured_secret_values", lambda **kw: (new,))
    assert wake.check()[0]
    view = _view(wake.calls[-1]["user_prompt"])
    rows = {row[1]: row[6] for row in view["threads"][0][-1]}
    facts = rows["live"]
    assert facts["text"] == "😀link" and facts["caption"] == "*** words"
    assert len(facts["links"]) == 2 and all(item["source"] == "event.text" and item["offset"] == 2
                                            for item in facts["links"])
    hidden_text, caption = facts["reply"]["links"]
    assert hidden_text["source"] == "reply.text" and caption["source"] == "reply.caption" and caption["offset"] == 2
    invalid = [item for key in ("short", "before", "after") for item in rows[key]["links"]]
    assert len(invalid) == 6 and all(item["source"] == "event.text" for item in invalid)
    for bad in (*invalid, hidden_text):
        assert bad["gap"] and "offset" not in bad and "length" not in bad and bad["url"] == link["url"]
    assert old not in str(view) and new not in str(view)


def test_a_link_cannot_borrow_a_sibling_field_or_split_a_surrogate_pair(tmp_path):
    url = "https://example.org"
    links = [{"offset": at, "length": n, "url": url} for at, n in (
        (0, 2), (1, 1), (0, 1), (-1, 1), (True, 1), (2, 0), (2, 3), (2, 1.0))]
    message = {"caption_entities": links, "reply_to_message": {"text": "long enough", "caption_entities": links[:1]}}
    row = _place(tmp_path, "caption", message, text="😀ok")
    facts = safety_wake.masked(_capture(row), str)["facts"]
    first, *invalid = facts["links"]
    assert first == {"source": "event.text", **links[0]}
    for bad in (*invalid, *facts["reply"]["links"]):
        assert bad["gap"] and "offset" not in bad and "length" not in bad


def test_a_wake_keeps_the_original_word_and_only_verifiable_utf16_spans(wake):
    words = "😀\udce9OK"
    link = {"type": "text_link", "url": "https://example.org", "offset": 3, "length": 2}
    message = {"message_id": "good", "text": words, "entities": [link, {**link, "offset": 2}],
               "reply_to_message": {"message_id": "parent", "text": words, "entities": [link, {**link, "offset": 2}]},
               "quote": {"position": 3, "text": "OK"}}
    # The event's separate identity is minted over the live text. Its recorded reply and
    # connector fields can independently contain a raw byte.
    _place(wake.root, "good", message, text="abcOK")
    _place(wake.root, "bad", {**message, "message_id": "bad", "quote": {"position": 2, "text": "\udce9"}}, text="😀OK")
    _place(wake.root, "question", {"message_id": "question", "text": "😀?OK"})
    _place(wake.root, "literal", {"message_id": "literal", "text": "😀\\udce9OK"})
    wake.prepare()
    assert wake.check()[0]
    rows = {row[1]: row[6] for row in _view(wake.calls[-1]["user_prompt"])["threads"][0][-1]}
    assert rows["good"]["text"] == words and rows["good"]["quote"] == message["quote"]
    assert rows["question"]["text"] == "😀?OK" and rows["literal"]["text"] == "😀\\udce9OK"
    assert rows["good"]["links"][0]["offset"] == 3 and rows["bad"]["links"][0]["gap"]
    good, invalid = rows["good"]["reply"]["links"]
    assert good["offset"] == 3 and invalid["gap"] and rows["bad"]["quote"]["gap"]


def test_the_masked_host_prompt_distinguishes_escaped_owner_words_in_both_forms(supervisor):
    from ouroboros.safety_evidence import check_prompt
    from tests._safety_wake_shared import SECRET

    texts = ["caf\udce9", "caf?", r"caf\udce9", "東京"]
    ctx = supervisor.ctx
    ctx._owner_directives = [{"source": "initial_user", "content": text, "msg_id": str(i)}
                             for i, text in enumerate([*texts, SECRET + " caf\udce9"])]
    evidence = {}
    prompt = supervisor.module._build_check_prompt("send_user_message", {"text": "Hi"}, ctx=ctx,
                                                   configured_secrets=(SECRET,), evidence=evidence)
    for shown in (prompt, check_prompt(evidence["render"], evidence["capture"], compact=True)):
        shown.encode()
        sent = [row["content"] for row in _bundle(shown)["occasion"]["sources"]]
        assert sent[:-1] == texts and "東京" in shown
        assert not any(part in shown for part in SECRET.splitlines()) and sent[-1].endswith(texts[0])
