"""My human's own words, said in a place, reach a work of another room exactly and as theirs (``tell_task``'s quote by
address, ``owner_citation.quotable_at``). Nothing is passed on by itself: a turn names one work and the messages.

Every writer and message comes through its own real door (``tests/_note_writers.py``)."""
from __future__ import annotations

import json
import queue as stdqueue
from pathlib import Path

import pytest

from ouroboros import places
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_citation import event_address, heard_address, opening_address
from ouroboros.presence_bindings import conversation_key
from ouroboros.tools.control_relay import _tell_task
from ouroboros.utils import utc_now_iso
from tests import _note_writers as door
from tests._note_writers import KATE, MINE
from tests._swarm_host import host  # noqa: F401 -- the real queue, pool and admission of one supervisor
from tests.test_owner_citation import _pressed, _said
from tests.test_sent_acts import desk  # noqa: F401 -- one supervisor, its late bus and its mailboxes

GROUP = conversation_key("telegram", "bot-1", "-100", "")


@pytest.fixture(autouse=True)
def _doors(monkeypatch):
    door.quiet(monkeypatch)


def _address(root, sid="e-1"):
    return event_address(root, {"conversation_key": GROUP, "source_event_id": sid})


def _heard(desk, ctx):  # noqa: F811
    """What the work reads at its next checkpoint, once the supervisor delivered."""
    desk.catch_up()
    messages = []
    _drain_incoming_messages(messages, stdqueue.Queue(), desk.root, ctx.task_id, None, set(), owner_ctx=ctx)
    return "\n".join(str(row["content"]) for row in messages)


def _orders(ctx):
    return [row["content"] for row in getattr(ctx, "_owner_directives", None) or [] if row.get("source") == "owner_mailbox"]


def test_a_place_turn_passes_my_humans_message_to_a_work_of_another_room_as_their_order(desk, monkeypatch):  # noqa: F811
    """Its account, its later changes and my own posts are read from its chat since it was sent: no writer waits for an index."""
    from supervisor import queue

    monkeypatch.setattr("ouroboros.place_arrivals._address_indexes", lambda _root: pytest.fail("no index for a message just heard"))
    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    fence = {"root_task_id": site.task_id, "status": "active", "owner_message_generation": 3}
    monkeypatch.setitem(queue.ACCEPTANCE_FENCES, site.task_id, fence)
    turn = door.place_turn(desk, MINE)
    [address] = opening_address(turn)
    assert desk.mail(site.task_id) == [], "nothing is passed on by itself"

    assert "Queued for" in _tell_task(turn, site.task_id, "He writes this in the group.", quote=[address])
    text = _heard(desk, site)
    assert "[Owner words quoted verbatim; " in text and f"; Admin · group; handle {address}]\nhello" in text
    assert _orders(site) == ["hello"] and fence["owner_message_generation"] == 4
    assert "opened by my human's confirmed account" in text, "the note beside it stays a note"
    assert site._open_relays == {}, "an answer filed in the group's record would reach nobody there"


def test_the_turn_sees_the_address_of_the_message_that_opened_it_and_nobody_elses(desk, monkeypatch):  # noqa: F811
    """Shown with the turn's facts, without the opener's own checks: its first reading of a store builds indexes, and no
    context waits for that. They run when an act names the address."""
    from types import SimpleNamespace

    from ouroboros.context import build_runtime_section

    door.place(desk.root)
    monkeypatch.setattr("ouroboros.place_arrivals._address_indexes", lambda _root: pytest.fail("a context builds no index"))
    env = SimpleNamespace(drive_root=desk.root, repo_dir=desk.root, budget_drive_root=None)
    for actor, sid in ((MINE, "e-1"), (KATE, "e-2")):
        turn = door.place_turn(desk, actor, sid=sid)
        facts = json.loads(build_runtime_section(env, desk.running[turn.task_id]["task"], ctx=turn).split("\n\n", 1)[1])
        assert facts["owner_quote_handles"] == ([_address(desk.root, sid)] if actor is MINE else [])
        assert getattr(turn, "_held_owner_messages", {}) == {}, "shown is not held: it carries nothing by itself"


@pytest.mark.parametrize("said, why", [
    ({"actor": KATE}, "not my human's own message"),
    ({"actor": MINE, "forward_origin": {"sender_user_name": "Andrew"}}, "not my human's own message"),
    ({"actor": MINE, "text": ""}, "holds no words, only a file"),
])
def test_what_is_not_my_humans_own_words_is_refused_with_the_reason(desk, said, why):  # noqa: F811
    door.place(desk.root)
    site, turn = door.started(desk, door.owner_turn(desk), "Site"), door.place_turn(desk, said.pop("actor"), **said)
    assert opening_address(turn) == []
    refused = _tell_task(turn, site.task_id, "Please wait.", quote=[_address(desk.root)])
    assert refused.startswith("QUOTE_NOT_HELD: row:") and why in refused, refused
    assert "neither one of owner_quote_handles" in _tell_task(turn, site.task_id, "", quote=["what he said"])
    shown = door.place_turn(desk, MINE, sid="e-3")
    assert _address(desk.root, "e-3") in _tell_task(shown, site.task_id, "", quote=["e-3"]), "the refusal names what was listed"
    desk.catch_up()
    assert desk.mail(site.task_id) == [] and _orders(site) == []


def test_words_changed_while_the_turn_was_thinking_are_refused_and_so_is_a_withdrawn_account(desk):  # noqa: F811
    """"Deploy it", and a minute later "Do not deploy": the turn the first one opened names the words that stand no more."""
    made = door.place(desk.root)
    site, turn = door.started(desk, door.owner_turn(desk), "Site"), door.place_turn(desk, MINE, text="Deploy it")
    door.heard(desk.root, MINE, sid="e-1b", text="Do not deploy", message_id="e-1", edited_at=utc_now_iso())
    standing = _address(desk.root, "e-1b")
    assert heard_address(turn, "e-1b") == standing, "a later message is named by its own event"
    refused = _tell_task(turn, site.task_id, "Go.", quote=opening_address(turn))
    assert f"changed or deleted later, by {standing}" in refused, refused

    assert "Queued for" in _tell_task(turn, site.task_id, "He changed his mind.", quote=[standing])
    desk.catch_up()
    places.edit_place(desk.root, made.place_id, "revoke_owner_account", author="owner", platform_actor_id="11", account_id="bot-1")
    text = _heard(desk, site)
    assert "Owner words quoted verbatim" not in text and _orders(site) == [] and "He changed his mind." in text


@pytest.mark.parametrize("carried", [False, True], ids=["root", "helper"])
@pytest.mark.parametrize("confirmed", [True, False], ids=["confirmed", "withdrawn"])
def test_a_letter_waits_whole_while_nobody_can_read_whose_accounts_are_my_humans(desk, monkeypatch, confirmed, carried):  # noqa: F811
    """My human corrects a work from the group, and just as it takes its mail the place record cannot be read. That is no
    refusal: the letter stays unread, wakes one more wait and no third, and the first drain that can read the record, also
    after a restart, takes it whole: my human's order, or, from an account withdrawn meanwhile, the note alone."""
    from types import SimpleNamespace

    from ouroboros import owner_relay
    from ouroboros.loop_transport import _owner_signal_pending
    from ouroboros.owner_mailbox import OwnerMailboxPeek, acknowledged_task_message_ids

    made = door.place(desk.root)
    ctx, turn = door.started(desk, door.owner_turn(desk), "Site"), door.place_turn(desk, MINE, text="Leave the prices out")
    assert "Queued for" in _tell_task(turn, ctx.task_id, "He writes this in the group.", quote=opening_address(turn))
    desk.catch_up()
    if carried:  # the same row, mailed on by the host to a helper of that work
        [letter] = desk.mail(ctx.task_id)
        ctx = SimpleNamespace(task_id="helper", task_attempt=1, drive_root=desk.root, budget_drive_root=desk.root, current_chat_id=1,
                              task_metadata={"delegation_role": "subagent"}, pending_events=[], event_queue=None)
        owner_relay.write_relay(desk.root, "helper", relay_id="turn-1", note="", chat_id=1, teller_task_id="lead",
                                quotes=[owner_relay.owner_quote(desk.root, letter["owner_rows"][0])],
                                canonical_root=desk.root, host_carried={"went_to": ""})
    seen, real = set(), places.place_owner_accounts

    def unreadable(_root):
        raise places.PlaceError("places_unreadable")

    def drain():
        messages = []
        controls = _drain_incoming_messages(messages, stdqueue.Queue(), desk.root, ctx.task_id, None, seen, owner_ctx=ctx)
        return controls, "\n".join(str(row["content"]) for row in messages)

    def taken():
        return bool(acknowledged_task_message_ids(desk.root, ctx.task_id, attempt_key=1))

    monkeypatch.setattr(places, "place_owner_accounts", unreadable)
    for wakes_a_wait in (True, False, False):
        controls, text = drain()
        assert not taken() and text == "" and controls["mailbox_read_failed"] is True
        assert _owner_signal_pending(None, desk.root, ctx.task_id, seen, 1, OwnerMailboxPeek()) is wakes_a_wait

    monkeypatch.setattr(places, "place_owner_accounts", real)
    if not confirmed:
        places.edit_place(desk.root, made.place_id, "revoke_owner_account", author="owner", platform_actor_id="11", account_id="bot-1")
    seen = set(json.loads(json.dumps(sorted(seen))))  # as a checkpoint keeps it
    controls, text = drain()
    assert taken() and "mailbox_read_failed" not in controls and ("He writes this" in text) is not carried
    assert ("]\nLeave the prices out" in text) is confirmed is ("prices" in text)
    assert bool(controls.get("owner_carried_addressed")) is (carried and confirmed)
    assert _orders(ctx) == (["Leave the prices out"] if confirmed and not carried else [])
    assert "prices" not in drain()[1], "it is shown once"


def test_what_the_message_answers_and_its_files_go_with_it_and_are_kept_for_a_continue(desk, tmp_path):  # noqa: F811
    """"Take this one" is nothing without the message it answers, the passage selected in it and the picture under it. The
    answered words stay their author's, the room is named, and one copy of the file serves every quote."""
    from ouroboros.chat_uploads import uploads_dir
    from ouroboros.owner_continue import declared_inputs, owner_sources
    from ouroboros.owner_words import safety_sources

    door.place(desk.root)
    photo = tmp_path / "logo.txt"
    photo.write_text("the new logo", encoding="utf-8")
    first, second = (door.started(desk, door.owner_turn(desk), name) for name in ("Site", "Shop"))
    turn = door.place_turn(desk, MINE, text="Take this one", files=[photo], attachments=[
        {"name": "logo.txt"}, {"name": "clip.mov", "status": "too_large"}],
        reply_to_message={"message_id": 7, "from": {"first_name": "Kate"}, "text": "Which logo?"}, quote={"text": "logo?"})
    [address] = opening_address(turn)
    for work in (first, second):
        assert "Queued for" in _tell_task(turn, work.task_id, "", quote=[address])
        text = _heard(desk, work)
        room = address.partition("@")[0].removeprefix("row:")
        assert f"handle {address}]\nTake this one" in text and _orders(work) == ["Take this one"]
        assert "Which logo?" in text and "Kate" in text and f"platform message 7 in room {room}" in text, text
        [word] = [row for row in safety_sources(work) if row.get("content") == "Take this one"]
        assert text.count('citation only] "logo?"') == 1 and word["reply_citation"] in text, "the passage they selected"
        assert "logo.txt" in text and "clip.mov" in text and "too large" in text, "a file that never came is named with its reason"
        [row] = work._held_owner_messages.values()
        copy = desk.root / "task_results/artifacts" / work.task_id / "attachments" / row["attachments"][0]["upload"]
        assert copy.read_text(encoding="utf-8") == "the new logo"
    assert len([path for path in uploads_dir(desk.root).iterdir() if path.name.endswith("logo.txt")]) == 1

    record = {"origin_message_text": "Do it", "origin_message_ref": {}, "owner_mailbox": {"rows": [], "read_complete": True}}
    kept = owner_sources(desk.root, record, first.task_id)
    [later] = kept["later"]
    assert later["msg_id"] == address and later["content"] == "Take this one" and later["reply_to"]["text"] == "Which logo?" and "Kate" in later["reply_to"]["author"]
    staged = [item for item in declared_inputs(first.task_id, record, kept) if item["status"] == "staged"]
    assert [Path(item["abs_path"]).read_text(encoding="utf-8") for item in staged] == ["the new logo"]


def test_two_answers_to_one_message_keep_the_passage_each_was_given_to(desk):  # noqa: F811
    """Kate asks two things in one message. "No" to the first and "Yes" to the second stay so for a helper started later."""
    from ouroboros.owner_words import safety_sources

    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    asked = {"message_id": 7, "from": {"first_name": "Kate"}, "text": "Release the draft? Send a preview?"}
    turn = door.place_turn(desk, MINE, text="No", reply_to_message=asked, quote={"text": "Release the draft?"})
    door.heard(desk.root, MINE, sid="e-2", text="Yes", reply_to_message=asked, quote={"text": "Send a preview?"})
    assert "Queued for" in _tell_task(turn, site.task_id, "", quote=[_address(desk.root), _address(desk.root, "e-2")])
    _heard(desk, site)

    def given(ctx):
        return {row["content"]: row["reply_citation"].partition("citation only] ")[2] for row in safety_sources(ctx)
                if row.get("content") in ("No", "Yes")}
    assert given(site) == given(door.helper(desk, site)) == {"No": '"Release the draft?"', "Yes": '"Send a preview?"'}


def test_where_a_passage_stands_is_told_or_unknown_never_guessed(desk):  # noqa: F811
    """The same words can stand twice in a message. The chat's own account of the place is kept where the words do stand
    there; else the place is unknown."""
    from ouroboros.owner_words import safety_sources

    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    twice = {"message_id": 7, "from": {"first_name": "Kate"}, "text": "\U0001f4dd Draft: send? Preview: send?"}
    turn = door.place_turn(desk, MINE, text="Yes", reply_to_message=twice, quote={"text": "send?", "position": 25})
    said = {"e-2": ("Sure", {"text": "send?"}), "e-3": ("Fine", {"text": "send?", "position": 4}), "e-4": ("Good", {"text": "Preview"})}
    for sid, (text, quote) in said.items():
        door.heard(desk.root, MINE, sid=sid, text=text, reply_to_message=twice, quote=quote)
    picked = [_address(desk.root), *(_address(desk.root, sid) for sid in said)]
    assert "Queued for" in _tell_task(turn, site.task_id, "", quote=picked)
    _heard(desk, site)
    words = {row["content"]: row for row in safety_sources(site)}
    stands = {text: words[text]["reply_citation"].partition("UTF-16 offset ")[2] for text in ("Yes", "Sure", "Fine", "Good")}
    assert stands == {"Yes": '25, citation only] "send?"', "Sure": 'unknown, citation only] "send?"',
                      "Fine": 'unknown, citation only] "send?"', "Good": '16, citation only] "Preview"'}
    assert words["Yes"]["reply_to"]["text"] == twice["text"]


def test_each_answer_stays_with_the_words_it_was_given_to(desk):  # noqa: F811
    """Kate edits her message between two answers to it, her chat gives no ids, or a passage without its message: one
    number, several questions. The work, a helper that reads its words later and a reviewer of either find each answer
    beside its own; one question answered twice is carried once."""
    from ouroboros.owner_words import safety_sources, work_words_text

    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    kate, tonight, blue = {"first_name": "Kate"}, {"message_id": 7, "text": "Deploy tonight?"}, {"text": "the blue logo"}
    said = {"No": {"reply_to_message": {"from": kate, **tonight}}, "Not now": {"reply_to_message": {"from": kate, **tonight}},
            "Yes": {"reply_to_message": {"from": kate, "message_id": 7, "text": "Deploy tomorrow?"}},
            "Fine": {"reply_to_message": {"from": kate, "text": "Draft: send?"}, "quote": {"text": "send?"}},
            "Sure": {"reply_to_message": {"from": kate, "text": "Preview: **send**?"}, "quote": {"text": "send?"}},
            "This one": {"reply_to_message_id": 8, "quote": blue}, "That one": {"reply_to_message_id": 8, "quote": {"text": "the red one"}}}
    turn = door.place_turn(desk, MINE, text="No", **said["No"])
    for n, text in enumerate([*said][1:], 2):
        door.heard(desk.root, MINE, sid=f"e-{n}", text=text, **said[text])
    named = [_address(desk.root, f"e-{n}") for n in range(1, len(said) + 1)]
    assert "Queued for" in _tell_task(turn, site.task_id, "", quote=named)
    _heard(desk, site)
    asked = {text: facts.get("reply_to_message", facts.get("quote"))["text"] for text, facts in said.items()}
    for reader in (site, door.helper(desk, site)):
        given = {row["content"]: row["reply_to"] for row in safety_sources(reader) if row.get("content") in said}
        assert {text: target["text"] for text, target in given.items()} == asked
        assert given["This one"]["author"] == "author not recorded (quoted excerpt)", "a passage is not passed off as the whole message"
        assert [work_words_text(reader).count(question) for question in dict.fromkeys(asked.values())] == [1] * 6


def test_equal_words_of_two_people_and_a_passage_are_not_one_question(desk):  # noqa: F811
    """Kate and Max ask the same where their chat gives no ids; a passage of a longer message reads as a whole one did; the
    message a passage is from came with no words. Each answer keeps its author, its "excerpt" and its passage."""
    from ouroboros.owner_words import safety_sources

    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    kate, max_ = {"first_name": "Kate"}, {"first_name": "Max"}
    said = {"Monday": {"reply_to_message": {"from": kate, "text": "When?"}}, "Tuesday": {"reply_to_message": {"from": max_, "text": "When?"}},
            "Sure": {"reply_to_message": {"from": kate, "message_id": 8, "text": "Ready?"}},
            "In part": {"reply_to_message": {"from": kate, "message_id": 8}, "quote": {"text": "Ready?"}},
            "Green": {"reply_to_message": {"from": kate, "text": ""}, "quote": {"text": "Which colour?"}}}
    turn = door.place_turn(desk, MINE, text="Monday", **said["Monday"])
    for n, text in enumerate([*said][1:], 2):
        door.heard(desk.root, MINE, sid=f"e-{n}", text=text, **said[text])
    named = [_address(desk.root, f"e-{n}") for n in range(1, len(said) + 1)]
    assert "Queued for" in _tell_task(turn, site.task_id, "", quote=named)
    _heard(desk, site)
    for reader in (site, door.helper(desk, site)):
        given = {row["content"]: row for row in safety_sources(reader) if row.get("content") in said}
        assert {text: (row["reply_to"]["author"], row["reply_to"]["text"]) for text, row in given.items()} == {
            "Monday": ('"Kate"', "When?"), "Tuesday": ('"Max"', "When?"), "Sure": ('"Kate"', "Ready?"),
            "In part": ('"Kate" (quoted excerpt)', "Ready?"), "Green": ('"Kate"', "")}
        assert given["Green"]["reply_citation"].endswith('UTF-16 offset unknown, citation only] "Which colour?"')


def test_a_long_description_is_cut_with_a_reader_that_opens_it(desk):  # noqa: F811
    from ouroboros.chat_chain import resolve_row

    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    turn = door.place_turn(desk, MINE, text="Check these", files=(), non_text=[{"kind": "checklist", "description": "An item. " * 900}])
    assert "Queued for" in _tell_task(turn, site.task_id, "", quote=opening_address(turn))
    shown = _heard(desk, site).partition("memory_read(source_ref=")[2]
    address = json.JSONDecoder().raw_decode(shown)[0]
    assert resolve_row(desk.root, address)[0] is not None, address


def test_a_message_quoted_on_goes_as_whole_as_it_came(desk, tmp_path):  # noqa: F811
    """A work opened from the quoted message passes it to a third one, after somebody edited the saved copy of its file."""
    from ouroboros.chat_uploads import uploads_dir

    door.place(desk.root)
    logo = tmp_path / "logo.txt"
    logo.write_text("the new logo", encoding="utf-8")
    main = door.owner_turn(desk)
    turn = door.place_turn(desk, MINE, text="Take this one", files=[logo],
                           reply_to_message={"message_id": 7, "from": {"first_name": "Kate"}, "text": "Which logo?"})
    [address] = opening_address(turn)
    assert "Queued for" in _tell_task(turn, main.task_id, "", quote=[address])
    _heard(desk, main)
    [saved] = [path for path in uploads_dir(desk.root).iterdir() if path.name.endswith("logo.txt")]
    build, shop = door.started(desk, main, "Build", owner_source=address), door.started(desk, main, "Shop")
    saved.write_text("something else", encoding="utf-8")
    assert "Queued for" in _tell_task(build, shop.task_id, "", quote=[address])
    text = _heard(desk, shop)
    assert _orders(shop) == ["Take this one"] and "Which logo?" in text and f"handle {address}]" in text
    [row] = shop._held_owner_messages.values()
    copy = desk.root / "task_results/artifacts" / shop.task_id / "attachments" / row["attachments"][0]["upload"]
    assert copy.read_text(encoding="utf-8") == "the new logo" and saved.read_text(encoding="utf-8") == "something else"


def test_an_answer_goes_back_only_to_a_room_my_human_reads(desk):  # noqa: F811
    """One note may quote the group and Main. The words from Main keep their way back; the group has none."""
    door.place(desk.root)
    main = _said(desk.root, "Start with the header", client_message_id="m-9")
    site, turn = door.started(desk, door.owner_turn(desk), "Site"), door.place_turn(desk, MINE)
    assert "Queued for" in _tell_task(turn, site.task_id, "", quote=[*opening_address(turn), main])
    text = _heard(desk, site)
    assert _orders(site) == ["hello", "Start with the header"] and "hello" in text
    [back] = site._open_relays.values()
    assert back["source"]["chat_id"] == 1 and [quote["source"]["address"] for quote in back["quotes"]] == [main]


def test_an_answer_to_a_question_card_stays_with_the_work_that_received_it(desk):  # noqa: F811
    """A held answer may let a returned call through without a new reading (``safety_records.owner_card_matches``); a link
    to somebody else's card must not."""
    site, turn = door.started(desk, door.owner_turn(desk), "Site"), door.owner_turn(desk)
    refused = _tell_task(turn, site.task_id, "He agreed.", quote=[_pressed(desk.root)])
    assert "answers a question card" in refused, refused
    desk.catch_up()
    assert desk.mail(site.task_id) == []


def test_handing_my_humans_message_to_a_work_of_another_room_quotes_it(desk):  # noqa: F811
    """``arrival`` hands any message to a work of its conversation. The mind that names a work elsewhere means the same act:
    my human's words go there as theirs, and nobody else's go."""
    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    refused = _tell_task(door.place_turn(desk, KATE, sid="e-2"), site.task_id, arrival=True)
    assert "arrival_target_not_listed" in refused and "not my human's own message" in refused, refused
    desk.catch_up()
    assert desk.mail(site.task_id) == []
    told = _tell_task(door.place_turn(desk, MINE), site.task_id, "Said in the group.", arrival=True)
    assert "quoted, as your human's own words" in told and "Queued for" in told, told
    text = _heard(desk, site)
    assert _orders(site) == ["hello"] and f"handle {_address(desk.root)}]\nhello" in text and "Said in the group." in text


def test_a_post_of_mine_from_their_account_is_no_word_of_theirs(desk):  # noqa: F811
    """I may post as them through one connector, and another one hears that post as theirs. Its receipt tells it from a word."""
    from ouroboros.presence_delivery import PresenceDeliveryRecorder

    door.place(desk.root)
    site, turn = door.started(desk, door.owner_turn(desk), "Site"), door.place_turn(desk, MINE, text="Go on")
    PresenceDeliveryRecorder(desk.root).record("user-session", {
        "schema_version": 1, "delivery_id": "send-1", "part_id": "0", "state": "delivered", "provider": "telegram", "account_id": "11",
        "conversation_id": "-100", "thread_id": "", "text": "Go on", "format": "text", "message": {"message_id": "e-1"},
        "origin": {"kind": "tool"}})
    refused = _tell_task(turn, site.task_id, "", quote=[_address(desk.root)])
    assert "a post of my own" in refused, refused


def test_a_work_opened_from_a_late_message_says_both_times_too(desk):  # noqa: F811
    """Main got the message quoted and starts a work that answers it: that work, its helper, its Continue and its closing
    record say when it was written, not only when it came."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.owner_words import safety_sources, work_words_text
    from ouroboros.post_task_synthesis import capture_task_inputs

    def opened(ctx):
        held_owner_messages(ctx)
        _initialize_owner_directives(ctx, [{"role": "user", "content": "Do the long work."}])
        return ctx

    door.place(desk.root)
    main = door.owner_turn(desk)
    held_owner_messages(main)
    turn = door.place_turn(desk, MINE, text="Publish it", sent_at=None, sent_at_epoch=1766600000)
    [address] = opening_address(turn)
    assert "Queued for" in _tell_task(turn, main.task_id, "", quote=[address])
    _heard(desk, main)
    work = opened(door.started(desk, main, "Build", owner_source=address))
    helper = door.helper(desk, work)
    record = capture_task_inputs(work, desk.running[work.task_id]["task"], desk.root, [])["owner_requirements_and_decisions"]
    for rows, text in ((safety_sources(work), work_words_text(work)), (safety_sources(helper), work_words_text(helper)),
                       (record, None), (safety_sources(again := opened(door.continued(desk, work))), work_words_text(again))):
        [word] = [row for row in rows if row.get("content") == "Publish it"]
        assert word["sent_at"] == "2025-12-24T18:13:20+00:00" < word["received"]
        assert text is None or f"[2025-12-24T18:13:20+00:00 (received {word['received']}) · owner · " in text


def test_a_late_message_shows_when_it_was_written_and_when_it_came(desk):  # noqa: F811
    """"Publish it", written before "not yet" and heard after it: neither the work nor its Safety check may take it for the
    later word. An edit's words are as old as the edit."""
    from ouroboros.owner_continue import _later_time, owner_corpus_rows, owner_sources
    from ouroboros.owner_words import safety_sources, work_words_text

    door.place(desk.root)
    site = door.started(desk, door.owner_turn(desk), "Site")
    running = door.helper(desk, site)
    turn = door.place_turn(desk, MINE, text="Publish it", sent_at=None, sent_at_epoch=1766600000)
    assert "Queued for" in _tell_task(turn, site.task_id, "", quote=opening_address(turn))
    assert "[Owner words quoted verbatim; 2025-12-24T18:13:20+00:00; Admin · group;" in _heard(desk, site)
    [word] = [row for row in safety_sources(site) if row.get("content") == "Publish it"]
    assert word["sent_at"] == "2025-12-24T18:13:20+00:00" and word["received"] == word["ts"] > word["sent_at"]
    both = f"2025-12-24T18:13:20+00:00 (received {word['ts']})"
    assert f"[{both} · owner · " in work_words_text(site), "a reviewer of the work reads both"
    _drain_incoming_messages([], stdqueue.Queue(), Path(running.drive_root), running.task_id, None, set(), owner_ctx=running)
    [carried] = [row for row in safety_sources(running) if row.get("content") == "Publish it"]
    assert carried["sent_at"] == word["sent_at"] and f"[{both} · owner · " in work_words_text(running), "so does a helper at work"
    kept = owner_sources(desk.root, {"origin_message_text": "Do it", "origin_message_ref": {}, "owner_mailbox": {
        "rows": [], "read_complete": True}}, site.task_id)
    assert [_later_time(row) for row in owner_corpus_rows(kept) if row["content"] == "Publish it"] == [both], "and so does a Continue"

    edited = door.place_turn(desk, MINE, sid="e-2", text="Use red", sent_at="2026-12-03T10:00:00+00:00", edited_at="2026-12-24T09:00:00Z")
    assert "Queued for" in _tell_task(edited, site.task_id, "", quote=opening_address(edited))
    assert "[Owner words quoted verbatim; 2026-12-24T09:00:00+00:00; Admin · group;" in _heard(desk, site)
