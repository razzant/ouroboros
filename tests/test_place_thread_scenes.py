"""What a connected chat stored of a thread, and what of it my human's shown message brings along (``place_arrivals.thread_since``).

The scenes come from Ouroboros's own reader of the same threads (task 169300990704b422). Synthetic Slack and Telegram events are
stored by the production writer, in the shapes those connectors send; the door is ``call_tool``'s ``owner_evidence``."""
from __future__ import annotations

from functools import partial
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
CHANNEL = {"channel_type": "channel"}
EARLIER, ROOT = "2026-11-20T08:55:00+00:00", "1790000000.000100"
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
        """What Safety reads beside a call that shows ``address``: the words in their order, then the host's own line."""
        work._owner_evidence = []
        assert evidence_refusal(work, address) is None
        rows = shown_rows(work)
        return [row["content"] for row in rows if row.get("msg_id")], "".join(row["content"] for row in rows if not row.get("msg_id"))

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
        assert world.shown(now) == (["No, do not send it."], "")


@pytest.mark.parametrize("older", [{}, _at(5)], ids=["the original", "an older edit"])
def test_an_older_version_delivered_after_its_change_stays_closed(world, older):
    """Slack delivers an unacknowledged event again, after the ones that followed it; the store keeps arrival order."""
    now = world.say("No, do not send it.", **_at(9))
    world.say("Somebody else's reply", ident="m-other", actor="U-stranger")
    assert "changed or deleted later" in world.refused(world.say(WORDS, **older))
    assert world.shown(now) == (["No, do not send it."], "")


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
    assert slack.shown(address) == ([WORDS], "")


# --- what he wrote or changed there afterwards ------------------------------------------------------------------------


def test_his_later_words_come_as_they_stand_and_a_strangers_do_not(world):
    address = world.say(WORDS)
    world.say("Somebody else's reply", ident="m-other", actor="U-stranger")
    world.say("Without names and prices.", ident="m-2", **_at(9))
    world.say("Without prices.", ident="m-2")  # its original, delivered last
    world.say("Wait.", ident="m-3")
    world.say("All right, go.", ident="m-3", **_at(20))
    world.say("Never mind.", ident="m-4")
    world.say("", ident="m-4", actor="", event_kind="message_deleted")
    assert world.shown(address) == ([WORDS, "Without names and prices.", "All right, go."], "")


def test_a_clarification_stored_first_still_follows_and_an_earlier_request_does_not(world):
    world.say("An old request.", ident="m-0", sent_at=EARLIER)
    world.say("But without names.", ident="m-2", sent_at="2026-11-20T09:03:00+00:00")
    assert world.shown(world.say(WORDS)) == ([WORDS, "But without names."], "")


def test_within_one_second_the_providers_numbers_order_the_messages(world):
    world.say("Without prices.", ident="m-12", source_order=12)
    address = world.say(WORDS, source_order=11)
    world.say("Forget the past.", ident="m-10", source_order=10)
    assert world.shown(address) == ([WORDS, "Without prices."], "")


def test_an_emptied_caption_can_be_written_again(world):
    address = world.say(WORDS)
    for text, change in (("A caption.", {}), ("", _at(3)), ("Only without prices.", _at(6))):
        world.say(text, ident="m-2", **change)
    assert world.shown(address) == ([WORDS, "Only without prices."], "")


@pytest.mark.parametrize("hand", [{"actor": ""}, {"actor": "U-moderator"}, {"imported": {"schema_version": 1}}],
                         ids=["nobody named", "another account", "imported history"])
def test_a_change_not_known_to_be_his_is_named_without_its_words_until_he_writes_again(world, hand):
    address = world.say(WORDS)
    world.say("Without prices.", ident="m-2")
    changed = world.say("Cancel everything.", ident="m-2", **_at(21), **hand)
    said, line = world.shown(address)
    assert said == [WORDS] and f"the last at {changed}: there are no words there" in line and "Cancel" not in line
    world.say("Without prices and names.", ident="m-2", **_at(22))
    assert world.shown(address) == ([WORDS, "Without prices and names."], "")


def test_his_change_of_a_colleagues_comment_is_named_and_its_words_are_not_his(world):
    world.say("Plan: Friday.", ident="m-0", actor="U-stranger", sent_at=EARLIER)
    address = world.say(WORDS)
    changed = world.say("Not before I am back.", ident="m-0", sent_at=EARLIER, forward_origin={"type": "user"}, **_at(9))
    said, line = world.shown(address)
    assert said == [WORDS] and f"the last at {changed}" in line and "back" not in line


def test_a_voice_note_and_a_caption_emptied_by_nobody_named_are_counted(world):
    address = world.say(WORDS)
    world.say("", ident="m-voice", non_text=[{"kind": "voice", "description": "voice note"}])
    world.say("A caption.", ident="m-2")
    world.say("", ident="m-2", actor="", **_at(3))
    said, line = world.shown(address)
    assert said == [WORDS] and line.startswith("2 written or changed in the thread")


# --- where a thread begins and ends -----------------------------------------------------------------------------------


def test_neighbouring_channel_threads_stay_apart(slack):
    """A channel root's thread is its own number: its replies follow; a root posted moments later and its replies do not."""
    two, post = "1790000000.000200", partial(slack.say, chat=CHANNEL)
    first = post(WORDS, ident=ROOT, thread=ROOT)
    other = post("A neighbouring root.", ident=two, thread=two)
    post("Only without prices.", ident="1790000000.000300", thread=ROOT)
    post("A reply to the neighbour.", ident="1790000000.000400", thread=two)
    assert slack.shown(first) == ([WORDS, "Only without prices."], "")
    assert slack.shown(other) == (["A neighbouring root.", "A reply to the neighbour."], "")


def test_neighbouring_telegram_topics_stay_apart(tmp_path):
    telegram = _world("telegram", tmp_path)
    first = telegram.say(WORDS, thread="5")
    telegram.say("Another topic.", ident="78", thread="6")
    telegram.say("The general topic.", ident="79")
    telegram.say("Only without prices.", ident="80", thread="5")
    assert telegram.shown(first) == ([WORDS, "Only without prices."], "")


def test_a_deletion_that_lost_its_thread_takes_the_reply_with_it(slack):
    first, reply = slack.say(WORDS, ident=ROOT, thread=ROOT, chat=CHANNEL), partial(slack.say, ident="1790000000.000200", chat=CHANNEL)
    reply("Only without prices.", thread=ROOT)
    reply("", thread="1790000000.000200", **DELETED)
    assert slack.shown(first) == ([WORDS], "")


def test_a_place_connected_under_another_spelling_keeps_to_its_own_route(tmp_path):
    w = _world("Slack", tmp_path)
    address = w.say(WORDS)
    w.say("And without names.", ident="m-2", thread=w.message_id)
    w.say("Another route.", ident="m-4", thread=w.message_id, spelled="slack")
    assert w.shown(address) == ([WORDS, "And without names."], "")


@pytest.mark.parametrize("saved", ["an edit", "a later word"])
def test_other_rooms_old_rows_stored_afterwards_hide_no_correction(slack, saved):
    """An archive that joins late puts old times above new ones; the thread lies in another channel than the work."""
    fresh, post = "2026-11-20T09:00:05+00:00", partial(slack.say, room="C7", thread=ROOT, chat=CHANNEL)
    if saved == "an edit":
        post("No, cancel it.", ident=ROOT, stored_at=fresh, **_at(4))
    else:
        post("Only without prices.", ident="1790000060.000200", stored_at=fresh, sent_at="2026-11-20T09:01:00+00:00")
    for number in range(8):
        slack.say("Old and not ours.", ident=f"o-{number}", room="C9", thread="2.2", chat=CHANNEL, stored_at="2026-10-01T09:00:00+00:00")
    address = post(WORDS, ident=ROOT, stored_at=fresh)
    if saved == "an edit":
        assert "changed or deleted later" in slack.refused(address)
    else:
        assert slack.shown(address) == ([WORDS, "Only without prices."], "")


# --- whose message it is ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("event", [
    {"actor": "U-stranger"}, {"person": {"authenticated": False}}, {"person": {"origin": "machine"}}, {"person": {"is_bot": True}},
    {"forward_origin": {"type": "user"}}, {"is_automatic_forward": True}, {"imported": {"schema_version": 1}},
], ids=["another account", "unauthenticated", "a program", "a bot", "a forward", "a channel's forward", "imported history"])
def test_a_message_not_known_to_be_his_does_not_open(world, event):
    assert "not my human's own message" in world.refused(world.say(WORDS, **event))


def test_an_account_no_longer_confirmed_closes_its_messages(world):
    address = world.say(WORDS)
    assert world.shown(address)[0] == [WORDS]
    places.edit_place(world.root, world.place.place_id, "revoke_owner_account", author="owner", platform_actor_id="U-owner",
                      account_id=world.account)
    assert "not my human's own message" in world.refused(address)


def test_a_programs_post_first_heard_after_its_edit_stays_a_programs(world):
    address = world.say(WORDS)
    edited = world.say("Built, corrected.", ident="m-bot", **_at(9))  # the edit forgot the mark, and came first
    world.say("Built.", ident="m-bot", person={"is_bot": True})
    said, line = world.shown(address)
    assert "not my human's own message" in world.refused(edited) and said == [WORDS] and f"the last at {edited}" in line
