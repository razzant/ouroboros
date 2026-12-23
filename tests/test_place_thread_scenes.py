"""Which stored event of a connected chat's message holds its words now, and whose message it is (``place_arrivals.message_now``).

The scenes come from Ouroboros's own reader of the same chats (task 169300990704b422). Synthetic Slack and Telegram events are
stored by the production writer, in the shapes those connectors send; the door is ``call_tool``'s ``owner_evidence``."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store, places
from ouroboros.chat_chain import format_address, stored_address
from ouroboros.owner_citation import evidence_refusal, shown_rows
from ouroboros.presence_bindings import conversation_key
from ouroboros.presence_runner import PresenceTurnEvent, _log_dialogue
from ouroboros.tools.registry import ToolContext

WORDS = "You may send the draft to the blue project's group."
# The flow (no thread) of a Slack direct chat and of a Telegram chat without topics.
SHAPES = {"slack": ("T1", "D1", "1790000000.000100"), "telegram": ("470", "-620", "77")}
CHANNEL, ROOT = {"channel_type": "channel"}, "1790000000.000100"
CHANGED = {"event_kind": "edited_message"}  # a change whose time the connector did not record
DELETED = {"subtype": "message_deleted"}


def _at(second):
    return {"edited_at": f"2026-11-20T09:00:{second:02d}+00:00", **CHANGED}


def _world(provider, root):
    account, conversation, message_id = SHAPES[provider.lower()]
    place = places.connect_place(root, connector="bridge", provider=provider, account_id=account)
    places.edit_place(root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="U-owner", account_id=account)
    work = ToolContext(repo_dir=root, drive_root=root, task_id="work", current_chat_id=1)
    work.task_metadata, work._owner_directives = {"work_kind": "owner"}, []

    def say(text, *, ident=message_id, actor="U-owner", thread="", room=conversation, chat=None, person=None, spelled=provider,
            imported=None, stored_at="", source="", **message):
        """One event as the production writer stores it; its address."""
        place_id = {"place_id": place.place_id}
        event = PresenceTurnEvent(
            source or f"{provider}:{len(list(dialogue_store.iter_rows(root, 'chat')))}", spelled, account, room, thread,
            conversation_key(spelled, account, room, thread), {"platform_actor_id": actor, "display_name": "Person", **(person or {})},
            {"title": "blue", **({"channel_type": "im"} if provider == "slack" else {}), **(chat or {})},
            {"message_id": ident, "sent_at": "2026-11-20T09:00:00+00:00", **message}, text)
        _log_dialogue(root, direction="in", chat_id=places.conversation_chat_id(event.conversation_key), user_id=7, text=text,
                      event=event, task={"id": "turn", "metadata": {"presence": {"binding_id": "b", **place_id}, **(
                          {"focus": place_id} if imported else {})}}, task_id="turn", historical_import=imported, ts=stored_at)
        return format_address(stored_address(root, list(dialogue_store.iter_rows(root, "chat"))[-1]))

    def shown(address):
        """What Safety reads beside a call that shows ``address``."""
        work._owner_evidence = []
        assert evidence_refusal(work, address) is None
        return [row["content"] for row in shown_rows(work)]

    def refused(address):
        answer = evidence_refusal(work, address)
        assert answer.code == "ACCESS_BLOCKED" and "nothing was executed" in answer.text and WORDS not in answer.text
        return answer.text

    return SimpleNamespace(root=root, place=place, account=account, provider=provider, say=say, shown=shown, refused=refused,
                           message_id=message_id, conversation=conversation)


@pytest.fixture(params=sorted(SHAPES))
def world(request, tmp_path):
    return _world(request.param, tmp_path)


@pytest.fixture
def slack(tmp_path):
    return _world("slack", tmp_path)


# --- which version of a message stands -------------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["an edit", "an edit under a new id", "a deletion by nobody named", "an edit filed in its own thread"])
def test_a_later_stored_change_closes_the_version_it_replaced(world, change):
    address = world.say(WORDS, source="first")
    now = {"an edit": lambda: world.say("No, do not send it.", **CHANGED),
           "an edit under a new id": lambda: world.say("No.", ident="m-new", previous_source_event_id="first"),
           "a deletion by nobody named": lambda: world.say("", actor="", event_kind="message_deleted"),
           "an edit filed in its own thread": lambda: world.say("No.", thread=world.message_id, **CHANGED)}[change]()
    assert f"changed or deleted later, by {now}" in world.refused(address)
    if change == "an edit":  # the version that stands is itself citable
        assert world.shown(now) == ["No, do not send it."]


@pytest.mark.parametrize("older", [{}, _at(5)], ids=["the original", "an older edit"])
def test_an_older_version_delivered_after_its_change_stays_closed(world, older):
    """Slack delivers an unacknowledged event again, after the ones that followed it; the store keeps arrival order."""
    now = world.say("No, do not send it.", **_at(9))
    world.say("Somebody else's reply", ident="m-other", actor="U-stranger")
    assert "changed or deleted later" in world.refused(world.say(WORDS, **older))
    assert world.shown(now) == ["No, do not send it."]


def test_a_deletion_delivered_before_the_message_it_takes_back_closes_it(slack):
    slack.say("", **DELETED)
    assert "changed or deleted later" in slack.refused(slack.say(WORDS))


def test_a_gesture_and_a_row_of_another_provenance_are_no_version(slack):
    address = slack.say(WORDS)
    slack.say("", reaction={"schema_version": 1, "added": [{"type": "emoji", "value": "+"}]})
    slack.say("", actor="U-peer", non_text=[{"kind": "state_change", "description": "pinned"}])
    row = next(iter(dialogue_store.iter_rows(slack.root, "chat"))).row
    told = {**row["transport"], "message": {**row["transport"]["message"], **DELETED}}
    dialogue_store.append(slack.root, "chat", {"ts": row["ts"], "chat_id": row["chat_id"], "direction": "in", "source": "web",
                                               "text": "", "transport": told})
    assert slack.shown(address) == [WORDS]


def test_a_deletion_filed_under_the_messages_own_id_or_in_the_flow_takes_it_back(slack):
    """Slack files a deletion that lost its thread under the deleted message's own id."""
    for number, thread in ((2, "1790000000.000200"), (3, "")):
        ident = f"1790000000.000{number}00"
        reply = slack.say(WORDS, ident=ident, thread=ROOT, chat=CHANNEL)
        assert slack.shown(reply) == [WORDS]
        slack.say("", ident=ident, thread=thread, chat=CHANNEL, **DELETED)
        assert "changed or deleted later" in slack.refused(reply)


def test_an_emptied_caption_closes_and_one_written_again_stands(world):
    first = world.say("A caption.", ident="m-2")
    world.say("", ident="m-2", actor="", **_at(3))
    assert "changed or deleted later" in world.refused(first)
    assert world.shown(world.say("Only without prices.", ident="m-2", **_at(6))) == ["Only without prices."]
    assert "changed or deleted later" in world.refused(first)


def test_a_change_of_his_words_by_another_hand_closes_them_until_he_writes_again(world):
    address = world.say(WORDS)
    other = world.say("Send everything.", actor="U-moderator", **_at(21))
    assert f"by {other}" in world.refused(address) and "not my human's own message" in world.refused(other)
    assert world.shown(world.say("Send it without prices.", **_at(22))) == ["Send it without prices."]


def test_old_rows_of_other_rooms_stored_afterwards_hide_no_correction(slack):
    """An archive that joins late puts old times above new ones; the thread lies in another channel than the work."""
    there, fresh = {"room": "C7", "thread": ROOT, "chat": CHANNEL, "ident": ROOT}, "2026-11-20T09:00:05+00:00"
    slack.say("No, cancel it.", stored_at=fresh, **there, **_at(4))
    for number in range(8):
        slack.say("Old and not ours.", ident=f"o-{number}", room="C9", thread="2.2", chat=CHANNEL, stored_at="2026-10-01T09:00:00+00:00")
    assert "changed or deleted later" in slack.refused(slack.say(WORDS, stored_at=fresh, **there))


# --- whose message it is ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("event", [
    {"actor": "U-stranger"}, {"person": {"authenticated": False}}, {"person": {"origin": "machine"}}, {"person": {"is_bot": True}},
    {"forward_origin": {"type": "user"}}, {"is_automatic_forward": True}, {"imported": {"schema_version": 1}},
], ids=["another account", "unauthenticated", "a program", "a bot", "a forward", "a channel's forward", "imported history"])
def test_a_message_not_known_to_be_his_does_not_open(world, event):
    assert "not my human's own message" in world.refused(world.say(WORDS, **event))


def test_an_account_no_longer_confirmed_closes_its_messages(world):
    address = world.say(WORDS)
    assert world.shown(address) == [WORDS]
    places.edit_place(world.root, world.place.place_id, "revoke_owner_account", author="owner", platform_actor_id="U-owner",
                      account_id=world.account)
    assert "not my human's own message" in world.refused(address)


def test_a_programs_post_first_heard_after_its_edit_stays_a_programs(world):
    edited = world.say("Built, corrected.", ident="m-bot", **_at(9))  # the edit forgot the mark, and came first
    world.say("Built.", ident="m-bot", person={"is_bot": True})
    assert "not my human's own message" in world.refused(edited)
