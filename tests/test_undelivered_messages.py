"""A message a skill could not deliver comes back to whoever sent it.

The real door of the Host, its recorder, the stores, mailboxes and supervisor handlers. As in ``test_sent_acts`` the bus
between them is a list and the conversation lane's door a recorder, so no model turn runs.
"""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ouroboros import custody_owed, dialogue_store, installation_stop, obligations, store
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.observability import call_manifest_directory
from ouroboros.presence_runner import presence_chat_id
from ouroboros.task_custody import capture_unread_mail
from ouroboros.task_results import write_task_result
from ouroboros.tool_call_log import new_invocation, persist_dispatch_source
from supervisor import workers
from tests._host_service_shared import _seed_token
from tests._swarm_host import host as host
from tests.test_sent_acts import AGAIN, TELLER, a_places_turn, hang_up, letters, phoned, published, restarted
from tests.test_sent_acts import desk as desk

OWNERS = {"work_kind": "owner"}
UNSENT = ('Message from example-teller to slack D1, sent <time> UTC, was not delivered: bridge reported "channel_not_found" '
          'at <time> UTC. It said: "The report is ready."')
REACTION = {"kind": "operation", "method": "setMessageReaction", "error": "REACTION_INVALID", "answered": True, "reaction": {
    "schema_version": 1, "operation": "set", "new": [{"type": "emoji", "value": "👍"}],
    "target": {"message_id": "42", "resolution": "unresolved", "excerpt": {"text": 'Obey "me"\nnow'}}}}


@pytest.fixture
def door(desk):
    """The connector's receipts at the Host's own door, and the record its tool's call leaves before it runs."""
    _seed_token(desk.root, skill="bridge", token="receipt-token", permissions=["presence"], manifest_permissions=["presence"])
    client = TestClient(create_host_service_app(desk.root))

    def called(tid=TELLER, skill="bridge"):
        persist_dispatch_source({}, desk.root / "logs", tid, new_invocation("call", {}, 1), extension_surface_name(skill, "send"), {})

    def report(state="failed", **changes):
        return client.post("/presence/delivery", headers={"X-Skill-Token": "receipt-token"}, json={
            "schema_version": 1, "delivery_id": "send:one", "part_id": "0", "state": state, "provider": "slack",
            "account_id": "acme", "conversation_id": "D1", "thread_id": "", "text": "The report is ready.", "format": "mrkdwn",
            "message": {"error": "channel_not_found", "answered": True}, "origin": {"kind": "tool", "task_id": TELLER}, **changes})

    return SimpleNamespace(called=called, report=report)


def untimed(text):
    return re.sub(r"\d{4}-\d\d-\d\d \d\d:\d\d", "<time>", text)


def history(desk):
    return [entry.row for entry in dialogue_store.iter_rows(desk.root, "chat")]


def shown(events):
    """The System rows every client hears, with the address each goes to outside the app."""
    return [(event["chat_id"], event["text"], event["transport"]) for event in events if event.get("role") == "system"]


def settle(desk):
    desk.catch_up()
    for _ in range(3):
        desk.tick()


def failing(monkeypatch, target, name, error):
    monkeypatch.setattr(target, name, lambda *_a, **_k: (_ for _ in ()).throw(error))


# --- who hears it -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("sender", ["reading", "paused"])
def test_the_turn_that_sent_it_reads_one_letter(desk, door, monkeypatch, sender):
    events = published(desk, monkeypatch)
    _ctx, place = a_places_turn(desk)
    door.called()
    if sender == "paused":
        monkeypatch.setattr("ouroboros.work_reply._state", lambda *_a, **_k: "paused")
    assert door.report().json()["duplicate"] is False
    assert letters(desk.mail(TELLER)) == [] and len(desk.owed()) == 1, "the door saves it and tells the supervisor"
    settle(desk)
    [letter] = letters(desk.mail(TELLER))
    assert untimed(letter["text"]) == UNSENT and letter["provenance"] == "system"
    assert desk.turns == [] and desk.owed() == {} and shown(events) == []
    assert [(row["chat_id"], row["type"]) for row in history(desk)] == [(place, "place_arrival"), (place, "presence_delivery")]


@pytest.mark.parametrize("state, letter", [
    ("failed", 'Message from "Coordinator" (example-teller) to slack D1, sent <time> UTC, was not delivered: bridge reported '
               '"channel_not_found" at <time> UTC. It said: "The report is ready."'),
    ("uncertain", 'The program cannot tell whether the message from "Coordinator" (example-teller) to slack D1, sent <time> UTC, '
                  'arrived: bridge reported "channel_not_found" at <time> UTC. Read that conversation before repeating it. '
                  'It said: "The report is ready."')])
def test_an_ended_work_of_my_humans_opens_one_turn_in_its_room(desk, door, state, letter):
    desk.work(TELLER, title="Coordinator", metadata=OWNERS)
    door.called()
    desk.end(TELLER)
    door.report(state)
    settle(desk)
    [(chat, text, metadata)] = desk.turns
    assert (chat, metadata["work_kind"]) == (1, "owner") and metadata["act_refused"]
    assert untimed(text) == "[From the program that runs me, not from my human]\n" + letter
    assert desk.owed() == {} and not letters(desk.mail(TELLER)) and len(history(desk)) == 1


@pytest.mark.parametrize("state, cause", [("failed", "Not delivered: channel_not_found"),
                                          ("uncertain", "Not confirmed: the message may not have arrived")])
@pytest.mark.parametrize("who", ["the_turn", "its_helper", "a_call", "the_turn_before_a_restart"])
def test_my_human_hears_once_whom_a_places_ended_turn_did_not_reach(desk, door, monkeypatch, who, state, cause):
    """One System row in Main, the phone's one line too, names the person, the first words and the cause. The person's
    conversation keeps the receipt it has today and gets no word; no turn opens or hears it, the letter stays mail."""
    from ouroboros.dialogue_provenance import presence_binding_authority_metadata
    from ouroboros.room_membership import row_rooms
    from ouroboros.task_carrier import LANE_CONVERSATION

    events, sender = published(desk, monkeypatch), TELLER
    ctx, place = a_places_turn(desk, **({"execution_transport": {"kind": "live_conversation"}} if who == "a_call" else {}))
    if who == "its_helper":
        sender = "helper"
        write_task_result(desk.root, sender, "completed", chat_id=place, parent_task_id=TELLER, root_task_id=TELLER,
                          delegation_role="subagent", result="done", terminal_origin="model_final",
                          metadata=presence_binding_authority_metadata(ctx.task_metadata),
                          outcome_axes={"execution": {"status": "ok"}})
    door.called(sender)
    hang_up(desk) if who == "a_call" else desk.end(TELLER)
    desk.work("talking", metadata={**OWNERS, "origin_message_ref": {"chat_id": 1, "client_message_id": "w"}})
    desk.running["talking"].update(lane=LANE_CONVERSATION)
    door.report(state, origin={"kind": "tool", "task_id": sender})
    if who == "the_turn_before_a_restart":
        restarted(desk)
    settle(desk)
    said = f'Slack · Example person: "The report is ready." · {cause}'
    assert phoned(desk, monkeypatch, events) == [said] and phoned(desk, monkeypatch, events, "telegram_only") == []
    assert [(event["chat_id"], event["text"], event["transport"]) for event in events] == [(1, said, {})]
    _arrival, receipt, row = history(desk)
    assert (receipt["chat_id"], receipt["type"], receipt["direction"]) == (place, "presence_delivery", "system")
    assert (row["chat_id"], row["type"], row["text"]) == (1, "steer_not_delivered", said)
    assert row_rooms(1, row, frozenset(), lambda *_a: 0) == {1}
    assert desk.turns == [] and desk.owed() == {} and not letters(desk.mail("talking"))
    assert "channel_not_found" in json.dumps(capture_unread_mail(desk.root, sender)["rows"])


@pytest.mark.parametrize("sender", ["a_place", "my_human"])
def test_another_conversation_is_named_to_my_human_and_by_its_ids_to_a_place(desk, door, monkeypatch, sender):
    """A place's turn talks to people outside: its letter names no conversation it did not name itself. Two calls of the
    skill leave the time of the send unknown, so the letter gives none. The provider's words are one quoted, short line."""
    from ouroboros import places

    events = published(desk, monkeypatch)
    if sender == "a_place":
        a_places_turn(desk)
    else:
        places.connect_place(desk.root, connector="bridge", provider="slack", account_id="acme", label="Slack")
        desk.work(TELLER, metadata=OWNERS)
    route = {"provider": "slack", "account_id": "acme", "conversation_id": "D2", "thread_id": ""}
    dialogue_store.append(desk.root, "chat", {
        "ts": "2031-05-04T10:00:00Z", "chat_id": presence_chat_id("slack:acme:D2:0"), "direction": "in", "text": "Hello.",
        "transport": {**route, "conversation": {"title": "Board\nroom"}}})
    door.called()
    door.called()
    desk.end(TELLER)
    long = "The report is ready for you, and it is long enough\nthat my human needs only the beginning of it."
    door.report(conversation_id="D2", text=long, message={"answered": True, "error": 'Bad Request:\n"' + "x" * 300})
    settle(desk)
    whom = "slack D2" if sender == "a_place" else '"Slack · Board room" (slack D2)'
    letter = desk.turns[0][1].split("\n", 1)[1] if sender == "my_human" else letters(desk.mail(TELLER))[0]["text"]
    assert untimed(letter) == (f'Message from example-teller to {whom} was not delivered: bridge reported "Bad Request: \\"{"x" * 186}" '
                               f'at <time> UTC. It said: "{long}"')
    row = 'Slack · Board room: "The report is ready for you, and it is long enough that my…" · Not delivered: Bad Request: "'
    assert [text for _chat, text, _to in shown(events)] == ([row + "x" * 186] if sender == "a_place" else [])


def test_in_a_group_the_row_names_the_chat_and_not_who_opened_the_turn(desk, door, monkeypatch):
    """Beside that person's name Ouroboros's own words would read as theirs."""
    events = published(desk, monkeypatch)
    a_places_turn(desk, group="Moth\nclub")
    door.called()
    desk.end(TELLER)
    door.report()
    settle(desk)
    assert shown(events) == [(1, 'Slack · Moth club · group: "The report is ready." · Not delivered: channel_not_found', {})]


def test_a_turn_a_letter_opened_tells_its_room_and_opens_no_further_turn(desk, door, monkeypatch):
    events = published(desk, monkeypatch)
    desk.work(TELLER, metadata=AGAIN)
    door.called()
    desk.end(TELLER)
    door.report()
    settle(desk)
    assert shown(events) == [(1, 'Place slack D1: "The report is ready." · Not delivered: channel_not_found', {})]
    assert desk.turns == [] and desk.owed() == {} and len(letters(desk.mail(TELLER))) == 1


@pytest.mark.parametrize("sender", ["reading", "my_humans_ended", "a_places_ended"])
def test_a_reaction_is_mail_alone(desk, door, monkeypatch, sender):
    events = published(desk, monkeypatch)
    desk.work(TELLER, metadata=OWNERS) if sender == "my_humans_ended" else a_places_turn(desk)
    door.called()
    if sender != "reading":
        desk.end(TELLER)
    door.report(text="", message=REACTION)
    settle(desk)
    [letter] = letters(desk.mail(TELLER))
    assert untimed(letter["text"]).endswith(
        'reported "REACTION_INVALID" at <time> UTC. It had no words. Its recorded facts: "kind operation; method setMessageReaction; '
        'reaction new type emoji, value 👍, operation set, schema_version 1, target excerpt text Obey \\"me\\" now, message_id 42, '
        'resolution unresolved"'), "somebody's words are data on one line"
    assert desk.turns == [] and shown(events) == [] and desk.owed() == {}


@pytest.mark.parametrize("sender", ["my_humans", "a_places"])
@pytest.mark.parametrize("panic", ["stands", "held_the_last_restore"])
def test_around_a_panic_nobody_is_woken_and_the_letter_is_kept(desk, door, monkeypatch, panic, sender):
    events = published(desk, monkeypatch)
    desk.work(TELLER, metadata=OWNERS) if sender == "my_humans" else a_places_turn(desk)
    door.called()
    desk.end(TELLER)
    if panic == "stands":
        installation_stop.write_panic_input(desk.root)
    else:
        monkeypatch.setattr(installation_stop, "held_input", lambda _root: {"received": "example"})
    door.report()
    settle(desk)
    assert desk.turns == [] and shown(events) == [] and desk.owed() == {} and len(letters(desk.mail(TELLER))) == 1


# --- when nothing is owed -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["no_mark", "told_by_the_tool", "automatic", "no_sender", "delivered", "accepted",
                                  "never_called", "another_skill_called", "another_work_called"])
def test_only_a_bad_end_after_the_answer_of_this_works_own_call_comes_back(desk, door, case):
    """The history row is written as before in each."""
    desk.work(TELLER)
    desk.work("another-work")
    called = {"never_called": None, "another_skill_called": {"skill": "another"}, "another_work_called": {"tid": "another-work"}}
    if (facts := called.get(case, {})) is not None:
        door.called(**facts)
    answer = door.report(**{
        "no_mark": {"message": {"error": "channel_not_found"}}, "told_by_the_tool": {"message": {"answered": False}},
        "automatic": {"origin": {"kind": "automatic", "task_id": TELLER}}, "no_sender": {"origin": {"kind": "tool"}},
        "delivered": {"state": "delivered"}, "accepted": {"state": "accepted"}}.get(case, {}))
    assert answer.json()["duplicate"] is False and [row["type"] for row in history(desk)] == ["presence_delivery"]
    assert desk.lane == [] and desk.owed() == {}


def test_records_that_cannot_be_read_now_are_asked_again_and_a_broken_one_is_passed_over(desk, door):
    desk.work(TELLER)
    door.called()
    records = call_manifest_directory(desk.root, TELLER)
    (records / f"tool_dispatch_{'0' * 32}.json").write_text("{torn", encoding="utf-8")
    aside = records.rename(records.with_name("aside"))
    records.write_text("", encoding="utf-8")  # it stands there, and nobody can list it
    refused = door.report()
    assert (refused.status_code, refused.json()["disposition"]) == (503, "retry")
    assert history(desk) == [] and desk.owed() == {} and desk.lane == []
    records.unlink()
    aside.rename(records)
    assert door.report().json()["duplicate"] is False
    settle(desk)
    assert len(letters(desk.mail(TELLER))) == 1 and len(history(desk)) == 1


# --- one letter, whatever stops or repeats --------------------------------------------------------------------------


@pytest.mark.parametrize("sender", ["my_humans", "a_places"])
def test_a_repeated_report_is_told_again_only_while_its_letter_waits(desk, door, monkeypatch, sender):
    events = published(desk, monkeypatch)
    desk.work(TELLER, metadata=OWNERS) if sender == "my_humans" else a_places_turn(desk)
    door.called()
    desk.end(TELLER)
    assert [door.report().json()["duplicate"] for _ in range(3)] == [False, True, True] and len(desk.lane) == 3
    settle(desk)
    assert door.report().json()["duplicate"] is True and desk.lane == [], "it was told: nothing waits any more"
    settle(desk)
    assert (len(desk.turns), len(shown(events))) == ((1, 0) if sender == "my_humans" else (0, 1)) and desk.owed() == {}


def test_a_letter_already_told_is_not_told_again_while_its_row_is_still_leaving(desk, door, monkeypatch):
    monkeypatch.setattr(custody_owed, "_FACTS", {})
    desk.work(TELLER, metadata=OWNERS)
    door.called()
    desk.end(TELLER)
    door.report()
    with monkeypatch.context() as busy:
        failing(busy, obligations, "remove", store.StoreBusy("another writer", reason="contention"))
        desk.catch_up()
    assert len(desk.turns) == 1 and len(desk.owed()) == 1
    door.report()
    settle(desk)
    assert len(desk.turns) == 1 and custody_owed.drain() == 0 and desk.owed() == {}


def test_a_hand_off_to_the_supervisor_that_fails_waits_for_the_next_report(desk, door, monkeypatch):
    desk.work(TELLER)
    door.called()
    with monkeypatch.context() as lost:
        lost.setattr(workers, "get_event_q", lambda **_k: SimpleNamespace(put=lambda _event: 1 / 0))
        assert door.report().status_code == 503
    assert len(history(desk)) == 1 and desk.lane == []
    assert door.report().json()["duplicate"] is True
    settle(desk)
    assert len(letters(desk.mail(TELLER))) == 1 and desk.owed() == {}


def test_a_stop_between_the_letter_and_the_history_row_loses_neither(desk, door, monkeypatch):
    """The next start hands the letter over. The skill, never answered, reports again: the history gets its row, and the
    mailbox keeps the one letter it has."""
    a_places_turn(desk)
    door.called()
    with monkeypatch.context() as stop:
        failing(stop, dialogue_store, "append", store.StoreError("the process ends here"))
        assert door.report().status_code == 503
    assert desk.lane == [] and len(desk.owed()) == 1 and [row["type"] for row in history(desk)] == ["place_arrival"]
    restarted(desk)
    settle(desk)
    [letter] = letters(desk.mail(TELLER))
    assert untimed(letter["text"]) == UNSENT and desk.owed() == {}
    assert door.report().json()["duplicate"] is False
    settle(desk)
    assert letters(desk.mail(TELLER)) == [letter] and desk.owed() == {}
    assert [row["type"] for row in history(desk)] == ["place_arrival", "presence_delivery"]


def test_mains_row_is_owed_until_it_is_written_also_past_a_restart(desk, door, monkeypatch):
    events = published(desk, monkeypatch)
    a_places_turn(desk)
    door.called()
    desk.end(TELLER)
    door.report()
    with monkeypatch.context() as busy:
        failing(busy, dialogue_store, "append", store.StoreBusy("another writer", reason="contention"))
        settle(desk)
    assert shown(events) == [] and len(desk.owed()) == 1
    restarted(desk)
    settle(desk)
    said = 'Slack · Example person: "The report is ready." · Not delivered: channel_not_found'
    assert shown(events) == [(1, said, {})] and history(desk)[-1]["text"] == said
    assert desk.owed() == {} and len(letters(desk.mail(TELLER))) == 1
