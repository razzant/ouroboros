"""Which stored event of a connected chat's message holds its words now, and whose message it is (``place_arrivals.message_now``).

The scenes come from Ouroboros's own reader of the same chats (task 169300990704b422). Synthetic Slack and Telegram events are
stored by the production writer, in the shapes those connectors send; the door is ``call_tool``'s ``owner_evidence``."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ouroboros import dialogue_store, place_arrivals, place_message_recent, places
from ouroboros.chat_chain import format_address, resolve_row, row_address, stored_address
from ouroboros.owner_citation import cited_owner_basis, evidence_refusal, shown_rows
from ouroboros.presence_bindings import conversation_key
from ouroboros.presence_delivery import PresenceDeliveryRecorder
from ouroboros.presence_runner import PresenceTurnEvent, _log_dialogue
from ouroboros.tools.registry import ToolContext
from tests._store_shared import seed_result

WORDS = "You may send the draft to the blue project's group."
# The flow (no thread) of a Slack direct chat and of a Telegram chat without topics.
SHAPES = {"slack": ("T1", "D1", "1790000000.000100"), "telegram": ("470", "-620", "77")}
CHANNEL, ROOT = {"channel_type": "channel"}, "1790000000.000100"
CHANGED = {"event_kind": "edited_message"}  # a change whose time the connector did not record
DELETED = {"subtype": "message_deleted"}
BOT = ("any_message", "from_bot")  # what a connector says of a bot's message beside its author
APP = {"provider_facts": {"posted_via_app": True}}
GROUP = "-1001234567890"  # a Telegram supergroup: one numbering of its messages for every account


def _at(second):
    return {"edited_at": f"2026-11-20T09:00:{second:02d}+00:00", **CHANGED}


def _same_from_the_chat(root):
    """Each stored arrival its chat can be read back to answers from that chat what it answers from the store's index of
    messages (``place_message_recent``): the events of its message, whose it is, and whether it was my own post. False when
    none of the messages that tell their time was compared."""
    def told(answer):
        return answer and (stored(answer[0]), answer[1], answer[2] and stored(answer[2]), sorted(answer[3]))

    def stored(row):
        return format_address(row_address(row))

    compared = timed = 0
    for entry in list(dialogue_store.iter_rows(root, "chat")):
        row, found = resolve_row(root, format_address(stored_address(root, entry)))
        timed += row["direction"] == "in" and bool(place_arrivals.writing_key(row)[0])
        with patch.object(place_message_recent, "_indexed", return_value=False):  # as a store that has not built it
            recent = place_message_recent.since_it_was_sent(root, row, found["seq"])
        if recent is None:
            continue
        compared += 1
        linked, posts = recent
        indexed = place_arrivals.message_now(root, row, found["seq"])
        assert told(place_arrivals.message_now(root, row, found["seq"], linked=linked)) == told(indexed)
        if indexed:
            now, _words, original, names = indexed
            events = [(row, names), (original or now, names), (now, names)]
            assert place_arrivals.another_hand(root, events, posts) == place_arrivals.another_hand(root, events)
    return bool(compared or not timed)


def _world(provider, root, captured=True):
    """``captured``: its events are stored as a connected place's arrivals, the rows among which later words are looked for
    and from which a message's own versions are read; else the store's index of messages alone answers."""
    account, conversation, message_id = SHAPES.get(provider.lower(), ("account-a", "room", "77"))
    place = places.connect_place(root, connector="bridge", provider=provider, account_id=account)
    places.edit_place(root, place.place_id, "confirm_owner_account", author="owner", platform_actor_id="U-owner", account_id=account)
    work = ToolContext(repo_dir=root, drive_root=root, task_id="work", current_chat_id=1)
    work.task_metadata, work._owner_directives = {"work_kind": "owner"}, []
    events = []

    def say(text, *, ident=message_id, actor="U-owner", thread="", room=conversation, chat=None, person=None, spelled=provider,
            imported=None, stored_at="", source="", facts=None, **message):
        """One event as the production writer stores it; its address."""
        place_id = {"place_id": place.place_id}
        event = PresenceTurnEvent(
            source or f"{provider}:{len(list(dialogue_store.iter_rows(root, 'chat')))}", spelled, account, room, thread,
            conversation_key(spelled, account, room, thread), {"platform_actor_id": actor, "display_name": "Person", **(person or {})},
            {"title": "blue", **({"channel_type": "im"} if provider == "slack" else {}), **(chat or {})},
            {"message_id": ident, "sent_at": "2026-11-20T09:00:00+00:00", **message}, text, facts=facts)
        events.append(event)
        _log_dialogue(root, direction="in", chat_id=places.conversation_chat_id(event.conversation_key), user_id=7, text=text,
                      event=event, task={"id": "turn", "metadata": {"presence": {"binding_id": "b", **place_id}, **(
                          {"focus": place_id} if imported or captured else {})}}, task_id="turn", historical_import=imported, ts=stored_at)
        return format_address(stored_address(root, list(dialogue_store.iter_rows(root, "chat"))[-1]))

    def shown(address):
        """What Safety reads beside a call that shows ``address``."""
        work._owner_evidence = []
        assert evidence_refusal(work, address) is None
        assert _same_from_the_chat(root) or not captured
        return [row["content"] for row in shown_rows(work)]

    def refused(address):
        answer = evidence_refusal(work, address)
        assert answer.code == "ACCESS_BLOCKED" and "nothing was executed" in answer.text and WORDS not in answer.text
        _same_from_the_chat(root)
        return answer.text

    def sent(**reported):
        """My post as the connector that sent it reports it: another account of the same provider, other words, a topic."""
        PresenceDeliveryRecorder(root).record("user-session", {
            "schema_version": 1, "delivery_id": "send-1", "part_id": "0", "state": "delivered", "provider": provider, "account_id": "111",
            "conversation_id": GROUP, "thread_id": "9", "text": "Other words", "format": "text", "message": {"message_id": 501},
            "origin": {"kind": "tool"}, **reported})

    return SimpleNamespace(root=root, place=place, account=account, provider=provider, say=say, shown=shown, refused=refused,
                           message_id=message_id, conversation=conversation, work=work, events=events, sent=sent)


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


def test_known_edit_clocks_outrank_receipt_even_if_the_send_time_is_missing(tmp_path):
    w = _world("telegram", tmp_path)
    w.say(WORDS, sent_at=None)
    latest = w.say("Do not send it.", sent_at=None, **_at(22))
    old = w.say("Send it now.", sent_at=None, **_at(21))
    assert w.shown(latest) == ["Do not send it."] and f"by {latest}" in w.refused(old)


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


def test_a_deletion_filed_under_the_messages_own_id_or_in_the_flow_takes_it_back(tmp_path):
    """Slack files a deletion that lost its thread under the deleted message's own id."""
    slack = _world("slack", tmp_path, captured=False)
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


def test_a_bot_named_only_by_the_facts_of_its_event_is_not_them_before_any_decision(tmp_path):
    slack = _world("slack", tmp_path)
    theirs = slack.say(WORDS, ident="m-theirs", facts=("any_message",))
    bot = slack.say(WORDS, ident="m-bot", facts=BOT)
    assert "a program's" in slack.refused(bot) and "a program's" in cited_owner_basis(slack.work, bot)[1]
    slack.say("Without prices.", ident="m-next", facts=("any_message",))
    assert slack.shown(theirs) == [WORDS, "Without prices."]  # their next words follow, the bot's do not


def test_a_bot_heard_first_with_an_edit_time_remains_the_author(tmp_path):
    slack = _world("slack", tmp_path)
    selected = slack.say(WORDS, ident="m-start", facts=("any_message",))
    slack.say("Automatic.", ident="m-bot", facts=BOT, edited_at="2026-11-20T09:00:01+00:00")
    latest = slack.say("Corrected.", ident="m-bot", **_at(9))
    assert slack.shown(selected) == [WORDS]
    assert "a program's" in slack.refused(latest)


@pytest.mark.parametrize("marker", ["posted_via_app", "actor_is_bot"])
def test_an_apps_post_by_an_account_of_unknown_kind_stays_shown_as_an_apps(slack, marker):
    """A connector that cannot say whose account it is calls such a post a bot's; its row names the app."""
    via = {"provider_facts": {marker: True}}
    bot = slack.say(WORDS, ident="other", facts=BOT, person={"is_bot": True}, **via)
    assert "a program's" in slack.refused(bot)
    app = slack.say(WORDS, facts=BOT, **via)
    assert "an app posted that message" in cited_owner_basis(slack.work, app)[1]
    assert slack.shown(app) == [WORDS] and "posted by an app for it" in shown_rows(slack.work)[0]["author"]


@pytest.mark.parametrize("marker", ["posted_via_app", "actor_is_bot"])
def test_a_preview_carries_the_original_app_qualification_without_changing_the_source(slack, marker):
    from ouroboros.chat_chain import resolve_row, source_row_id

    now = slack.say(WORDS, subtype="message_changed")  # its preview arrived first
    slack.say(WORDS, facts=BOT, provider_facts={marker: True})
    assert "an app posted" in cited_owner_basis(slack.work, now)[1]
    assert slack.shown(now) == [WORDS]
    view, = shown_rows(slack.work)
    assert "posted by an app" in view["author"]
    assert view["row_sha256"] == source_row_id(resolve_row(slack.root, now)[0])
    from tests.test_owner_citation import _configure
    assert "an app posted" in _configure(slack.work, "add_note", slack.place, owner_words=now)


@pytest.mark.parametrize("kept, program", [("its heard decision", True), ("its turn's record", True), ("another event's record", False),
                                           ("its heard decision, of an app's post", False)])
def test_a_row_older_than_its_facts_takes_the_bots_mark_from_the_settlement_that_names_it(tmp_path, kept, program):
    slack = _world("slack", tmp_path, captured=False)
    first = slack.say(WORDS, ident="m-1", **(APP if "app" in kept else {}))
    task, identity = (next(iter(dialogue_store.iter_rows(slack.root, "chat"))).row[key] for key in ("task_id", "presence_event_identity"))
    if "heard" in kept:
        place_arrivals.record_heard(slack.root, {"id": task, "metadata": {"presence_event_identity": identity}},
                                    replace(slack.events[0], facts=BOT), "no_wake_match")
    else:
        seed_result(slack.root, task, {"status": "completed", "metadata": {
            "presence_event_identity": identity if kept.startswith("its") else "0" * 64, "presence": {"event": {"facts": list(BOT)}}}})
    if program:
        assert "a program's" in slack.refused(first)
    else:
        assert slack.shown(first) == [WORDS]
    assert slack.shown(slack.say(WORDS, ident="m-2")) == [WORDS]  # another message of the same task id


@pytest.mark.parametrize("provider, heard, reported, mine", [
    pytest.param("telegram", {}, {}, True, id="the same post"),
    pytest.param("telegram", {"ident": 501}, {"provider": "Telegram", "state": "accepted", "message": {
        "kind": "forward", "message_id": "501"}}, True, id="a forward of mine, accepted"),
    pytest.param("slack", {"room": "C7", "ident": "1790000000.000200"}, {"message": {"provider_message_id": "1790000000.000200"}}, True,
                 id="a channel of two workspaces"),
    pytest.param("chat", {}, {}, False, id="an unfamiliar provider uses account-local numbering"),
    pytest.param("chat", {}, {"account_id": "account-a"}, True, id="an unfamiliar provider on the same account"),
    pytest.param("telegram", {"room": "-620"}, {"account_id": "470"}, True, id="a basic group, the same account"),
    pytest.param("telegram", {"room": "-620"}, {}, False, id="a basic group counts by account"),
    pytest.param("telegram", {"room": "77001"}, {}, False, id="and so does a private chat"),
    pytest.param("telegram", {}, {"message": {"message_id": 502}}, False, id="another message"),
    pytest.param("telegram", {"ident": ""}, {"message": {"message_id": ""}}, False, id="neither names a message"),
    pytest.param("telegram", {}, {"conversation_id": "-1009876543210"}, False, id="another chat"),
    pytest.param("telegram", {}, {"provider": "slack"}, False, id="another provider"),
    pytest.param("telegram", {}, {"state": "uncertain"}, False, id="a send nobody confirmed"),
    pytest.param("telegram", {}, {"state": "failed"}, False, id="a failed send"),
    pytest.param("telegram", {}, {"message": {"message_id": 501, "reaction": {"schema_version": 1, "change": "add"}}}, False,
                 id="my reaction to their message"),
    pytest.param("telegram", {}, {"message": {"message_id": 501, "kind": "operation"}}, False, id="my operation on their message"),
    pytest.param("telegram", {}, {"message": {"message_id": " \t", "provider_message_id": " 501 "}}, True, id="blank id falls back"),
    pytest.param("telegram", {}, {"message": {"kind": "operation", "target_message_id": 501,
                                             "replacement_text": WORDS}, "text": ""}, False, id="an edit cannot claim the original"),
])
def test_a_post_of_mine_that_another_connector_heard_is_not_theirs(tmp_path, provider, heard, reported, mine):
    world, heard = _world(provider, tmp_path), {"ident": "501", "room": GROUP, **heard}
    address = world.say(WORDS, **heard)
    assert world.shown(address) == [WORDS]  # until its receipt lands nothing tells it from theirs
    world.sent(**{"conversation_id": heard["room"], **reported})
    if mine:
        assert "a post of my own" in world.refused(address) and "a post of my own" in cited_owner_basis(world.work, address)[1]
    else:
        assert world.shown(address) == [WORDS]


def test_my_post_is_known_however_many_receipts_lie_around_it(tmp_path, monkeypatch):
    """My receipts are read a window at a time, newest first, back to the moment the message was sent. Past the last window
    the store's index of messages answers."""
    monkeypatch.setattr(place_message_recent, "_WINDOWS", (1, 2))
    w = _world("telegram", tmp_path)
    for when, ident in (("2026-11-20T08:00:00+00:00", 400), ("2026-11-20T08:59:58+00:00", 501)):  # its receipt can precede the echo
        monkeypatch.setattr("ouroboros.presence_runner.utc_now_iso", lambda when=when: when)
        w.sent(delivery_id=f"send-{ident}", message={"message_id": ident})
    monkeypatch.undo()
    monkeypatch.setattr(place_message_recent, "_WINDOWS", (1, 2))
    echo = w.say(WORDS, ident="501", room=GROUP)
    row, found = resolve_row(tmp_path, echo)
    _versions, posts = place_message_recent.since_it_was_sent(tmp_path, row, found["seq"])
    assert [post[0] for post in posts] == ["501"] and "a post of my own" in w.refused(echo)
    for ident in (601, 602, 603):
        w.sent(delivery_id=f"send-{ident}", message={"message_id": ident})
    with patch.object(place_message_recent, "_indexed", return_value=False):
        assert place_message_recent.since_it_was_sent(tmp_path, row, found["seq"]) is None
    assert "a post of my own" in w.refused(echo)


def test_my_post_and_its_edit_are_not_told_as_their_next_words(tmp_path):
    world = _world("telegram", tmp_path)
    theirs = world.say(WORDS, ident="500", room=GROUP)
    posted = world.say("Send it now.", ident="501", room=GROUP)
    place_arrivals.holds_history_import(tmp_path, int(theirs.split('@')[0][4:]))
    with dialogue_store.transaction(tmp_path, write=False) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE name GLOB 'dialogue_place_mess*'").fetchall() == []
    assert world.shown(theirs) == [WORDS, "Send it now."]  # until its receipt lands
    world.sent()
    with dialogue_store.transaction(tmp_path, write=True) as conn:  # a store from before that index: the others, and the receipt
        conn.execute("DROP INDEX dialogue_place_message")
    edited = world.say("Send it today.", ident="501", room=GROUP, **_at(5))
    assert world.shown(theirs) == [WORDS]
    assert "a post of my own" in world.refused(posted) and "a post of my own" in world.refused(edited)
    world.say("Send it now.", ident="502", room=GROUP)  # their own message, in the words of mine
    assert world.shown(theirs) == [WORDS, "Send it now."]
    with dialogue_store.transaction(tmp_path, write=False) as conn:  # a seek for each message, however much I have posted
        plan = " ".join(row["detail"] for row in conn.execute("EXPLAIN QUERY PLAN " + place_arrivals._MY_POSTS,
                                                            ("telegram", GROUP, '["501"]', 20)))
    assert "SEARCH dialogue USING INDEX dialogue_place_message" in plan


@pytest.mark.parametrize("field,dated", [("replacement_text", True), ("replacement_caption", False)])
def test_a_replacement_receipt_changes_attribution_of_only_the_affected_revision(tmp_path, field, dated):
    w = _world("telegram", tmp_path)
    anchor = w.say(WORDS, ident=500, room=GROUP)
    original = w.say("Do not send it.", ident=501, room=GROUP)
    final = w.say("Send it without prices.", ident=501, room=GROUP, **_at(22))  # delivered before the earlier revision
    w.say("Send everything.", ident=501, room=GROUP, event_kind="edit", edited_at=_at(21)["edited_at"])
    w.sent(text="", message={"kind": "operation", "message_id": " ", "target_message_id": " 501 ", field: "Send everything.",
                             **({"edited_at": _at(21)["edited_at"]} if dated else {})})
    assert w.shown(final) == ["Send it without prices."]
    assert "changed or deleted later" in w.refused(original)
    w.work._owner_evidence = []
    assert evidence_refusal(w.work, anchor) is None
    rows = shown_rows(w.work)
    assert [r.get("content") for r in rows] == [WORDS, "Do not send it.", None, "Send it without prices."]
    replacement = next(r for r in rows if r.get("told") == "Send everything.")
    assert ("authorship unverified" in replacement["author"]) is not dated and "said_as" not in replacement


@pytest.mark.parametrize("dated", [True, False], ids=["confirmed-revision", "unconfirmed-revision"])
@pytest.mark.parametrize("alias", [None, "m-new"], ids=["no-id", "new-id"])
@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reverse"])
def test_a_replacement_receipt_follows_the_link_to_the_original_message(tmp_path, dated, alias, reverse):
    w = _world("telegram", tmp_path)
    anchor = w.say(WORDS, ident=500, room=GROUP, stored_at="2026-11-20T09:00:09+00:00")
    words = "Move it tomorrow."
    revisions = [
        ("Leave it there.", dict(ident=501, source="first", stored_at="2026-11-20T09:00:10+00:00")),
        (words, dict(ident=alias, source="replacement", previous_source_event_id="first", event_kind="edit",
                     stored_at="2026-11-20T09:00:23+00:00", **({"edited_at": _at(21)["edited_at"]} if dated else {}))),
    ]

    def correct():
        return w.say("Move it without the labels.", ident=None, room=GROUP, previous_source_event_id="replacement",
                     event_kind="edit", edited_at=_at(22)["edited_at"], stored_at="2026-11-20T09:00:22.500000+00:00")

    correction = correct() if reverse else None
    addresses = {text: w.say(text, room=GROUP, **fields) for text, fields in (reversed(revisions) if reverse else revisions)}
    original, edit = (addresses[text] for text, _ in revisions)
    w.sent(text="", message={"kind": "operation", "target_message_id": 501, "replacement_text": words,
                             "edited_at": _at(21)["edited_at"]})
    if not reverse:
        assert ("a post of my own" if dated else "authorship cannot be verified") in w.refused(edit)
        correction = correct()
    assert ("a post of my own" if dated else f"changed or deleted later, by {correction}") in w.refused(edit)
    basis, why = cited_owner_basis(w.work, correction)
    assert not why and basis["content"] == "Move it without the labels."
    # An older message sent in the same second does not follow a correction linked to 501.
    assert w.shown(correction) == ["Move it without the labels."]
    w.work._owner_evidence = []
    assert evidence_refusal(w.work, anchor) is None
    rows = shown_rows(w.work)
    assert [(r["msg_id"], r.get("content"), r.get("changes")) for r in rows] == [
        (anchor, WORDS, None), (original, "Leave it there.", None), (edit, None, original),
        (correction, "Move it without the labels.", edit)]
    assert rows[2]["told"] == words and "said_as" not in rows[2]
    assert ("authorship unverified" in rows[2]["author"]) is not dated
    if not dated:
        assert rows[2]["reported_at"] == "2026-11-20T09:00:23+00:00" and "edited_at" not in rows[2]
    assert rows[3]["edited_at"] == _at(22)["edited_at"]


def test_a_mixed_delivery_identifies_only_the_new_speech(tmp_path):
    w = _world("telegram", tmp_path)
    touched = w.say(WORDS, ident=77, room=GROUP)
    posted = w.say("My own speech.", ident=501, room=GROUP)
    w.sent(message={"kind": "operation", "message_id": "77", "provider_message_id": " 501 ",
                    "reaction": {"schema_version": 1, "target": {"message_id": "77"}}})
    assert w.shown(touched) == [WORDS] and "a post of my own" in w.refused(posted)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_bot_original_before_the_anchor_is_not_lost_when_its_typed_edit_follows(tmp_path, reverse):
    w = _world("telegram", tmp_path)

    def original():
        return w.say("Automatic.", ident=76, facts=BOT, stored_at="2026-11-20T09:00:04+00:00")

    if not reverse:
        original()
    anchor = w.say(WORDS, stored_at="2026-11-20T09:00:06+00:00")
    edited = w.say("Corrected.", ident=76, event_kind="edit", edited_at=_at(9)["edited_at"], stored_at="2026-11-20T09:00:11+00:00")
    if reverse:
        original()
    assert w.shown(anchor) == [WORDS] and "a program's" in w.refused(edited)


def test_a_late_imported_receipt_never_temporarily_turns_the_echo_into_owner_words(tmp_path):
    from ouroboros import dialogue_import
    from ouroboros.chat_chain import row_address
    from tests._dialogue import seed

    source = _world("telegram", tmp_path / "source")
    source.sent()
    source.say(WORDS, ident="501", room=GROUP)
    receipt, echo = [entry.row for entry in dialogue_store.iter_rows(source.root, "chat")]
    w = _world("telegram", tmp_path / "restored")
    echo = {**echo, "place_id": w.place.place_id}
    seed(w.root, archives={"chat_20261120T000000.jsonl": [receipt]}, live={"chat": [echo]})
    dialogue_store.ensure(w.root)
    [pending] = dialogue_import.pending_segments(w.root)
    address = format_address(row_address(echo))
    assert "history is incomplete; absence of a send receipt is unverified" in w.refused(address)
    assert "authorship cannot be verified" in cited_owner_basis(w.work, address)[1]
    dialogue_import.import_segment(w.root, "chat", pending["name"])
    assert "a post of my own" in w.refused(address)


def test_an_old_delayed_address_seeks_its_revisions_instead_of_decoding_the_room_history(tmp_path, monkeypatch):
    from ouroboros.chat_chain import resolve_row

    w = _world("telegram", tmp_path)
    anchor = w.say(WORDS, stored_at="2026-11-20T09:00:06+00:00", sent_at="2020-01-01T08:00:00+00:00")
    for number in range(100, 136):
        w.say("Unrelated.", ident=number, stored_at="2026-11-20T09:00:06+00:00")
    revision = w.say("Not the blue project.", event_kind="edit", edited_at=_at(9)["edited_at"], stored_at="2026-11-20T09:00:11+00:00")
    row, facts = resolve_row(tmp_path, anchor)
    observed, version = [], place_arrivals._version
    monkeypatch.setattr(place_arrivals, "_version", lambda event, *args: observed.append(event["text"]) or version(event, *args))
    for _ in range(2):
        assert format_address(row_address(place_arrivals.message_now(tmp_path, row, facts["seq"])[0])) == revision
    assert sorted(observed) == sorted([WORDS, "Not the blue project."] * 2)


def test_a_line_a_finished_import_skipped_does_not_close_new_words(tmp_path):
    from tests._dialogue import import_all, write_segment

    write_segment(tmp_path / "logs/chat.jsonl", ['{"ts": "2026-01-01T00:00:01Z", "dire'])
    import_all(tmp_path)
    coverage = dialogue_store.range_coverage(tmp_path, "chat")
    assert coverage["imported"] and coverage["gaps"] == 1
    w = _world("slack", tmp_path)
    address = w.say(WORDS)
    assert w.shown(address) == [WORDS]
    basis, why = cited_owner_basis(w.work, address)
    assert not why and basis["content"] == WORDS and basis["msg_id"] == address


def test_other_words_at_my_replacements_edit_time_leave_the_revision_unattributed(tmp_path):
    w = _world("telegram", tmp_path)
    anchor = w.say(WORDS, ident=500, room=GROUP)
    w.say("Leave it.", ident=501, room=GROUP)
    echo = w.say("Send everything.", ident=501, room=GROUP, **_at(21))  # heard without the format it was sent in
    w.sent(text="", message={"kind": "operation", "target_message_id": 501, "replacement_text": "*Send everything.*",
                             "edited_at": _at(21)["edited_at"]})
    assert "authorship cannot be verified" in w.refused(echo)
    assert "authorship cannot be verified" in cited_owner_basis(w.work, echo)[1]
    assert evidence_refusal(w.work, anchor) is None
    view = shown_rows(w.work)[-1]
    assert view["msg_id"] == echo and view["told"] == "Send everything." and "said_as" not in view
    assert "authorship unverified" in view["author"]
    later = w.say("Send it without prices.", ident=501, room=GROUP, **_at(22))
    assert w.shown(later) == ["Send it without prices."]


def test_the_first_citation_of_a_large_store_holds_no_write_lock_across_the_build(tmp_path, monkeypatch):
    """#6221: a large store's first citation answers from its chat read, and a message its chat cannot answer for is
    refused "not ready": CREATE INDEX's whole-table read belongs to maintenance, so no chat row waits behind it while
    the citation runs. The citation opens no write transaction at all; on a store that builds inside its citation the
    first read would hold the lock across the build."""
    w = _world("telegram", tmp_path)
    address = w.say(WORDS)
    # another conversation, so it stays out of the shown row's later words; the chat cannot place my receipts for it
    silent = w.say("An older word without a clock.", ident="78", room="-621", sent_at=None)
    place_arrivals._dialogue_indexes(tmp_path)  # the room readers' indexes: what every store already has
    monkeypatch.setattr(place_arrivals, "SMALL_STORE_BYTES", 0, raising=False)  # every store counts as large
    opened = []
    real_transaction = dialogue_store.transaction

    def transaction(root, *, write, **kwargs):
        if write:
            opened.append(root)
        return real_transaction(root, write=write, **kwargs)

    monkeypatch.setattr(dialogue_store, "transaction", transaction)
    assert w.shown(address) == [WORDS]  # Safety's own reading of the row the work showed it
    assert opened == [], "the citation opened a write transaction: an index build held the store's write lock"
    basis, why = cited_owner_basis(w.work, silent)
    assert basis is None and "index of messages" in why  # refused "not ready", never built under the lock
    assert opened == []
    with dialogue_store.transaction(tmp_path, write=False) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name IN "
                            "('dialogue_place_message','dialogue_place_previous')").fetchone()[0] == 0
    # The maintenance build answers the rest: from there the indexed read takes over, as before.
    place_arrivals.build_address_indexes(tmp_path)
    with dialogue_store.transaction(tmp_path, write=False) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='index' AND name IN "
                            "('dialogue_place_message','dialogue_place_previous')").fetchone()[0] == 2
    opened.clear()
    assert w.shown(address) == [WORDS]
