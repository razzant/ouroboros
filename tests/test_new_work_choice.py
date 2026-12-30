"""A message sent as new work on the model chosen for its room.

The composer's pick is saved for the room (or the Main chat) and answered with a token of that choice. The next
message names the token; its first acceptance assigns the model and tier from the saved choice itself, refuses the
whole message when another window changed the choice first, and keeps what it assigned on the accepted row. The
routing then starts that message's own turn on what was assigned and hands it to no work already running.
"""
from __future__ import annotations

import json

import pytest

import server
from ouroboros import config, route_choice, server_owner_routing
from ouroboros import projects_registry as projects
from ouroboros import server_routing_context as routing
from ouroboros.composer_cognition import model_choice_token, saved_choice, update_project_model_choice
from supervisor import message_ingress
from supervisor.message_ingress import ModelChoiceChanged, new_work_choice
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated root
from tests.test_chat_attachments import _history, _web_bridge
from tests.test_project_routing_v664 import _ctx

MAIN = "claudexor::codex=fictional-main"
BETA = "claudexor::codex=fictional-beta"
GAMMA = "openrouter-fiction/gamma"
CHOSEN = {"kind": "model", "model": BETA, "use_local": False}
OTHER = {"kind": "model", "model": GAMMA, "use_local": False}
ROLE = {"OUROBOROS_MODEL": MAIN, "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "acc-main"}),
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": json.dumps({"main": 123456}),
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({"main": "standard"})}


@pytest.fixture
def rooms(isolated_runtime):  # noqa: F811 -- the imported fixture, used by name
    save_owner(ROLE)
    room = projects.create_project(isolated_runtime, "fable-room", origin="owner_ui")
    return isolated_runtime, room


def _choose(root, project_id, choice, tier=""):
    """The owner's pick as its writer saves it; returns the token the page was answered with."""
    if project_id:
        update_project_model_choice(root, project_id, choice)
        if tier:
            from ouroboros.composer_cognition import project_processing_fields, update_project_processing_choice

            shown = project_processing_fields(projects.get_project(root, project_id))
            update_project_processing_choice(root, project_id, tier, if_target=shown["processing_target"])
    else:
        from ouroboros.composer_cognition import main_chat_choice, main_chat_route_setting
        from ouroboros.gateway.owner_effort import write_main_chat_processing

        save_owner({**json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8")),
                    "OUROBOROS_MAIN_CHAT_MODEL": main_chat_route_setting(choice),
                    "OUROBOROS_MAIN_CHAT_PROCESSING": ""})
        if tier:
            write_main_chat_processing(None, tier, if_target=main_chat_choice(withheld=True)["processing_target"])
    return model_choice_token(project_id, choice)


@pytest.mark.parametrize("scope", ["room", "main"])
def test_the_acceptance_assigns_the_saved_choice_and_refuses_one_that_changed(rooms, scope):
    root, room = rooms
    project_id, chat_id = (room["id"], room["chat_id"]) if scope == "room" else ("", 1)
    token = _choose(root, project_id, CHOSEN, tier="economy")
    assert saved_choice(root, project_id)["choice_token"] == token
    # The frame names only the choice; what the work starts on is read from what is saved.
    assert new_work_choice(root, chat_id, "Compare the two drafts", None, token) == {
        "model_choice": CHOSEN, "processing_choice": "economy"}
    # Nothing asked, a host command and a Reply addressed to a work do not spend the choice.
    for text, reply, named in (("Plain words", None, ""), ("Plain words", None, None), ("/status", None, token),
                               ("Go on", {"address": "task:a", "work_task_id": "a"}, token),
                               ("Go on", {"address": "task:a", "work_task_id": ""}, token)):
        assert new_work_choice(root, chat_id, text, reply, named) is None
    # A path or a sentence that begins with a slash is words like any other.
    for text in ("/tmp/report.txt", "/status endpoint returns 500"):
        assert new_work_choice(root, chat_id, text, None, token)["model_choice"] == CHOSEN
    # A quote of an ordinary row addresses no work: still new work.
    assert new_work_choice(root, chat_id, "About this", {"address": "row:1", "ordinary": True}, token)["model_choice"] == CHOSEN
    # Another window changed the choice before this message was accepted: refused, with the typed cause.
    _choose(root, project_id, OTHER)
    with pytest.raises(ModelChoiceChanged) as refused:
        new_work_choice(root, chat_id, "Compare the two drafts", None, token)
    assert refused.value.reason_code == "model_choice_changed" and "Nothing was sent" in str(refused.value)
    # A Reply addressed to a living work by its id is that work's whatever became of the pick: the work keeps its own
    # model, the Reply is never refused for a choice that changed, and it spends nothing.
    assert new_work_choice(root, chat_id, "Go on", {"address": "task:a", "work_task_id": "a"}, token) is None
    # A token never names another room's choice, nor one the frame made up.
    for forged in (model_choice_token("elsewhere", OTHER), "not-a-token"):
        with pytest.raises(ModelChoiceChanged):
            new_work_choice(root, chat_id, "Compare the two drafts", None, forged)
    # A tier that moved alone is no change of the choice: the acceptance takes the tier saved now.
    from ouroboros.provider_connections import live_connection_account

    save_owner({**json.loads(config.SETTINGS_PATH.read_text()), "OPENROUTER_API_KEY": "synthetic-router"})
    current = _choose(root, project_id, OTHER, tier="fast")
    assert new_work_choice(root, chat_id, "Again", None, current) == {
        "model_choice": OTHER, "processing_choice": "",
        "processing": {"source": "room", "bound_tier": "fast", "chosen_on": [GAMMA, False],
                       "connection": live_connection_account(GAMMA)}}


@pytest.mark.parametrize("detached", [False, True], ids=["finished-room-turn", "live-work"])
def test_main_letter_reply_spends_a_new_choice_only_for_room_delivery(rooms, detached):
    from ouroboros.chat_references import ingress_reply
    from ouroboros.task_results import write_task_result
    from tests._peer_letter_reply import _row, _selection

    root, _ = rooms
    token = _choose(root, "", CHOSEN)
    card = _row(root)
    task = card["task_id"]
    work = {"detached_at": "2026-12-21T10:11:14Z"} if detached else {}
    write_task_result(root, task, "running" if detached else "completed", chat_id=1, _is_direct_chat=True,
                      metadata={"origin_suppressed": True}, execution_owner={"kind": "direct", "lane": "conversation"},
                      root_task_id=task, delegation_role="root", **work)
    ref = ingress_reply(root, _selection(card, "letter"), web_chat_id=1, route_work=True)
    assert ref["task_id"] == task  # the source for a jump either way
    choice = new_work_choice(root, 1, "Check the report", ref, token)
    if detached:
        assert ref["work_task_id"] == task and choice is None
    else:
        assert ref["ordinary"] and choice["model_choice"] == CHOSEN
        from ouroboros.composer_cognition import accepted_web_choices
        from ouroboros.conversation_lease import _intake_path

        intake = _intake_path(root, task)
        intake.parent.mkdir(parents=True, exist_ok=True)
        intake.write_text("[]", encoding="utf-8")  # no proof this author reads the room
        assert accepted_web_choices(root, 1, "/tmp/report.txt", ref, token, []) == (choice, None)
        assert new_work_choice(root, 1, "/status", ref, token) is None


@pytest.mark.parametrize("stored", [True, False], ids=["stored-result", "before-any-result"])
def test_a_letters_reply_spends_the_pick_only_after_its_turn_stopped_reading(rooms, monkeypatch, stored):
    """The page names its pick on every Reply to a letter. While the turn that wrote it reads this chat, the Reply is
    that turn's input: it spends no pick and no changed pick refuses it. After that the words, a literal path too, are
    new work on the pick. Another turn reading here hears none of them."""
    from types import SimpleNamespace

    from ouroboros.conversation_lease import follow_loop_admission, open_author_intake
    from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
    from ouroboros.task_results import write_task_result
    from tests._peer_letter_reply import _row, _selection

    root, _ = rooms
    stale, token = _choose(root, "", OTHER), _choose(root, "", CHOSEN)
    card, carrier, turns = _row(root), {"kind": "direct", "lane": "conversation"}, []
    author = card["task_id"]
    facts = {"chat_id": 1, "_is_direct_chat": True, "delegation_role": "root", "metadata": {"origin_suppressed": True}}
    if stored:
        write_task_result(root, author, "running", root_task_id=author, execution_owner=carrier, **facts)
    ctx = _ctx(root, direct=lambda *args, **kwargs: turns.append((args[1], kwargs["task_metadata"])), running={
        turn: {"task": {"id": turn, "root_task_id": turn, "_execution_owner": carrier, "_attempt": 1, **facts},
               "lane": "conversation", "reply_expected": True, "attempt": 1} for turn in (author, "beside")})
    for turn in ctx.RUNNING:
        assert open_author_intake(root, turn, "owner:1", attempt=1)
    bridge, echoes = _web_bridge(root, monkeypatch)

    def send(words, message_id, named):
        """One frame through the web door, the dispatch and the router: what its row and echo say of the pick."""
        bridge.ui_send(words, broadcast=True, sender_session_id="window-1", client_message_id=message_id, chat_id=1,
                       task_metadata={**_selection(card, "letter"), "new_work_token": named})
        row, echo = message_ingress.accepted_chat_message(root, 1, message_id), echoes[-1]
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        return row.get("new_work"), echo.get("new_work")

    def heard(turn):
        return [mail["msg_id"] for mail in iter_mail_records(_mailbox_path(root, turn))]

    assert send("Check the report", "fresh", token) == send("And its source", "stale", stale) == (None, None)
    assert heard(author) == [f"fresh:{author}", f"stale:{author}"] and not turns

    follow_loop_admission(SimpleNamespace(task_metadata={}, drive_root=root, task_id=author, task_attempt=None), False)
    ctx.RUNNING.pop(author)
    if stored:
        write_task_result(root, author, "completed", result="Done.")
    with pytest.raises(ModelChoiceChanged):
        send("/tmp/report.txt", "refused", stale)
    assigned, told = send("/tmp/report.txt", "path", token)
    [(words, metadata)] = turns
    assert words == "/tmp/report.txt" and metadata["new_work"] == assigned and told is True
    assert assigned["model_choice"] == CHOSEN
    assert heard("beside") == [] and len(heard(author)) == 2


@pytest.mark.parametrize("pick", ["current", "changed"])
@pytest.mark.parametrize("left", ["parking", "asleep", "stopped-asleep", "stopped-before", "ended"])
def test_a_letters_author_that_leaves_while_its_words_are_read_is_asleep_or_ended(rooms, monkeypatch, left, pick):
    """The author leaves just before or during the read of the letter's omitted words, before the pick is decided.
    Asleep, its row parked or not yet, it still takes the Reply: one mail, no turn, the pick
    unspent and a changed one no refusal. Ended, also by a Stop in that sleep, the words are new work on the pick, and a
    changed pick refuses them."""
    from types import SimpleNamespace

    from ouroboros.budget_pause import RAIL_MODEL_SLEEP, exact_pause_marker, set_budget_pause
    from ouroboros.conversation_lease import author_intake_accepting, follow_loop_admission, open_author_intake
    from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
    from ouroboros.task_results import write_task_result
    from supervisor.worker_chat_lane import close_owner_intake
    from tests._peer_letter_reply import _row, _selection

    root, _ = rooms
    tokens = {"changed": _choose(root, "", OTHER), "current": _choose(root, "", CHOSEN)}
    whole, carrier, turns = "The letter as it was sent.", {"kind": "direct", "lane": "conversation"}, []
    card = _row(root, text=None, text_chars=len(whole))
    author = card["task_id"]
    facts = {"chat_id": 1, "_is_direct_chat": True, "delegation_role": "root", "root_task_id": author,
             "metadata": {"origin_suppressed": True}}
    write_task_result(root, author, "running", execution_owner=carrier, **facts)
    task = {"id": author, "_execution_owner": carrier, "_attempt": 1, **facts}
    ctx = _ctx(root, direct=lambda *args, **kwargs: turns.append((args[1], kwargs["task_metadata"])), running={
        author: {"task": task, "lane": "conversation", "reply_expected": True, "attempt": 1}})
    assert open_author_intake(root, author, "owner:1", attempt=1)
    bridge, echoes = _web_bridge(root, monkeypatch)

    def leaves_meanwhile(*_args):
        """The retained words, read while the author goes: its pause is saved, then its carrier closes its intake."""
        assert author_intake_accepting(root, author, "owner:1", attempt=1)  # awake until this very read
        if left == "ended":
            follow_loop_admission(
                SimpleNamespace(task_metadata={}, drive_root=root, task_id=author, task_attempt=None), False)
        else:
            pause = set_budget_pause(root, author, {
                "pause_id": "p-sleep", "state": "pausing" if left == "parking" else "paused", "task_attempt": 1,
                "reason": "sleep", "rail": RAIL_MODEL_SLEEP, "scope": "root", "root_task_id": author, "paused_at": 1.0,
                "source_ref": "src-sleep", "physical_calls": 1,
                "sleep": {"sleep_id": "s", "until": "2099-01-01T00:00:00Z"}})
            close_owner_intake(task, root)
        if left != "parking":  # "parking": the supervisor has not parked its row yet
            ctx.RUNNING.pop(author)
        if left == "asleep":
            ctx.PENDING.append({**task, "_budget_pause": exact_pause_marker(pause)})
        elif left != "parking":
            write_task_result(root, author, "completed" if left == "ended" else "cancelled", result="Over.")
        return whole

    if left == "stopped-before":  # the same Stop, but its pause is already on file when the Reply arrives
        leaves_meanwhile()
        monkeypatch.setattr("ouroboros.place_projection.letter_words", lambda *_: whole)
    else:
        monkeypatch.setattr("ouroboros.place_projection.letter_words", leaves_meanwhile)
    over = left in ("stopped-asleep", "stopped-before", "ended")
    frame = dict(broadcast=True, sender_session_id="window-1", client_message_id="reply", chat_id=1,
                 task_metadata={**_selection(card, "letter"), "new_work_token": tokens[pick]})
    if over and pick == "changed":
        with pytest.raises(ModelChoiceChanged):
            bridge.ui_send("Check the report", **frame)
        assert message_ingress.accepted_chat_message(root, 1, "reply") is None and echoes == []
        return
    bridge.ui_send("Check the report", **frame)
    row, echo = message_ingress.accepted_chat_message(root, 1, "reply"), echoes[-1]
    server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    mails = list(iter_mail_records(_mailbox_path(root, author)))
    assert row["reply_to"]["ordinary"] is True and "work_task_id" not in row["reply_to"]
    if over:
        [(words, metadata)] = turns
        assert words == "Check the report" and metadata["new_work"] == row["new_work"] and mails == []
        assert row["new_work"]["model_choice"] == CHOSEN and echo["new_work"] is True
    else:
        [mail] = mails
        assert mail["work_reply"] is True and [heard["text"] for heard in mail["owner_rows"]] == ["Check the report"]
        assert turns == [] and "new_work" not in row and "new_work" not in echo


@pytest.mark.parametrize("chat_id", [1, 777001], ids=["reads-main", "reads-another-owner-chat"])
@pytest.mark.parametrize("recipient", ["same", "other-model", "other-connection"])
def test_a_letters_pick_and_file_follow_one_reading_of_who_takes_the_words(rooms, monkeypatch, chat_id, recipient):
    """A Reply with a video names the room's pick. While the letter's author reads, in Main or in another chat my human
    opened it from, the pick is not spent. The turn only gets an original for the same model and connection the window
    showed. Once it reads no more, the words, the pick and the file are the room's."""
    from types import SimpleNamespace

    from ouroboros import conversation_lease
    from ouroboros.chat_uploads import store_upload
    from ouroboros.gateway import ws
    from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
    from ouroboros.task_results import write_task_result
    from supervisor import queue
    from tests._peer_letter_reply import _row, _selection
    from tests._vision_media_fixtures import GEMINI, MP4, OTHER as alternate, shown_route

    root, _ = rooms
    save_owner({**ROLE, "OPENROUTER_API_KEY": "sk-or-test-synthetic"})
    picked = alternate if recipient == "other-model" else GEMINI
    token = _choose(root, "", {"kind": "model", "model": picked, "use_local": False})
    card, carrier = _row(root, roles={"chat_id": chat_id}), {"kind": "direct", "lane": "conversation"}
    author, turns, looks = card["task_id"], [], []
    facts = {"chat_id": chat_id, "_is_direct_chat": True, "delegation_role": "root", "root_task_id": author,
             "metadata": {"origin_suppressed": True, "lead": {"source": "room", "model": GEMINI, "use_local": False}}}
    write_task_result(root, author, "running", execution_owner=carrier, **facts)
    ctx = _ctx(root, direct=lambda *args, **kwargs: turns.append((args[1], kwargs["task_metadata"])), running={
        author: {"task": {"id": author, "_execution_owner": carrier, "_attempt": 1, **facts},
                 "lane": "conversation", "reply_expected": True, "attempt": 1}})
    monkeypatch.setattr(queue, "RUNNING", ctx.RUNNING)  # acceptance and delivery see the same live work
    assert conversation_lease.open_author_intake(root, author, f"owner:{chat_id}", attempt=1)
    bridge, _echoes = _web_bridge(root, monkeypatch)
    reading = conversation_lease.author_intake_accepting
    monkeypatch.setattr(conversation_lease, "author_intake_accepting",
                        lambda *args, **kwargs: looks.append(args[1]) or reading(*args, **kwargs))

    def send(words, message_id):
        """The composer's frame with a video: its accepted row, and whom its acceptance asked whether they read."""
        path, ref = store_upload(MP4, "clip.mp4", data_dir=root)
        looks.clear()
        shown = shown_route(picked)
        if message_id == "reads" and recipient == "other-connection":
            shown["witness"] = "0" * 24
        ws._accept_with_attachments(bridge, words, dict(
            broadcast=True, sender_session_id="window-1", client_message_id=message_id, chat_id=1,
            task_metadata={**_selection(card, "letter"), "new_work_token": token,
                           "attachment_recipient_shown": shown}),
            [{"filename": path.name, "display_name": "clip.mp4", "mime": ref["mime"]}])
        asked = list(looks)
        server._process_bridge_updates(bridge, 0, ctx, timeout=0)
        return message_ingress.accepted_chat_message(root, 1, message_id), asked

    row, asked = send("Compare it with this clip", "reads")
    assert asked == [author] and "new_work" not in row
    [mail] = iter_mail_records(_mailbox_path(root, author))
    pin = mail["_attachment_route"]
    assert not turns and pin["task_id"] == author
    if recipient == "same":
        assert pin == {**row["_attachment_route"], "task_id": author} and pin["model"] == GEMINI
    else:
        assert "shown at Send" in pin["none"] and "key" not in pin

    conversation_lease.follow_loop_admission(
        SimpleNamespace(task_metadata={}, drive_root=root, task_id=author, task_attempt=None), False)
    ctx.RUNNING.pop(author)
    write_task_result(root, author, "completed", result="Done.")
    row, asked = send("And with this one", "ended")
    [(words, metadata)] = turns
    assert asked == [author] and words == "And with this one" and metadata["new_work"] == row["new_work"]
    assert row["new_work"]["model_choice"]["model"] == row["_attachment_route"]["model"] == picked
    assert "task_id" not in row["_attachment_route"] and metadata["_attachment_route"] == row["_attachment_route"]
    assert len(list(iter_mail_records(_mailbox_path(root, author)))) == 1


def test_a_room_that_cannot_be_read_refuses_the_message(rooms):
    root, room = rooms
    token = _choose(root, room["id"], CHOSEN)
    # A chat that is neither Main nor a room has no choice of its own, and never takes the Main chat's.
    main = _choose(root, "", OTHER)
    for named in (token, main):
        with pytest.raises(ModelChoiceChanged, match="could not be confirmed"):
            new_work_choice(root, room["chat_id"] + 1, "Compare the two drafts", None, named)
    assert new_work_choice(root, 1, "Compare the two drafts", None, main)["model_choice"] == OTHER
    projects.begin_project_deletion(root, room["id"])
    with pytest.raises(ModelChoiceChanged, match="could not be confirmed"):
        new_work_choice(root, room["chat_id"], "Compare the two drafts", None, token)


def test_a_rooms_acceptance_reads_the_registry_once(rooms, monkeypatch):
    """The strict routing read already holds the room's row: its saved choice is taken from that row."""
    from ouroboros import project_admission

    root, room = rooms
    token = _choose(root, room["id"], CHOSEN, tier="fast")
    reads: list = []
    snapshot = project_admission._registry_snapshot
    monkeypatch.setattr(project_admission, "_registry_snapshot",
                        lambda *args, **kwargs: reads.append(1) or snapshot(*args, **kwargs))
    assert new_work_choice(root, room["chat_id"], "Compare the two drafts", None, token) == {
        "model_choice": CHOSEN, "processing_choice": "",
        "processing": {"source": "room", "bound_tier": "fast", "chosen_on": [BETA, False]}}
    assert len(reads) == 1, reads


def test_the_accepted_row_keeps_the_first_answer_whatever_a_repeat_or_another_window_says(rooms, monkeypatch):
    root, room = rooms
    token = _choose(root, room["id"], CHOSEN, tier="economy")
    bridge, echoes = _web_bridge(root, monkeypatch)
    sent = dict(broadcast=True, sender_session_id="window-1", client_message_id="msg-1",
                chat_id=room["chat_id"], project_id=room["id"])
    bridge.ui_send("Compare the two drafts", task_metadata={"new_work_token": token}, **sent)
    row = message_ingress.accepted_chat_message(root, room["chat_id"], "msg-1")
    assigned = {"model_choice": CHOSEN, "processing_choice": "economy"}
    assert row["new_work"] == assigned and echoes[-1]["new_work"] is True
    [update] = bridge.get_updates(0, timeout=0)
    assert update["message"]["task_metadata"]["new_work"] == assigned
    assert "new_work_token" not in update["message"]["task_metadata"]
    # Window 2 changes the room afterwards; the same id sent again (Send again, a reload's kept copy, a forged
    # answer of its own) rejoins the accepted row and takes what that first acceptance assigned.
    save_owner({**json.loads(config.SETTINGS_PATH.read_text()), "OPENROUTER_API_KEY": "synthetic-router"})
    stale = _choose(root, room["id"], OTHER, tier="fast")
    for repeat in ({"new_work_token": token}, {"new_work_token": stale}, {},
                   {"new_work": {"model_choice": OTHER, "processing_choice": "ultrafast"}}):
        bridge.ui_send("Compare the two drafts", task_metadata=repeat, **sent)
        assert message_ingress.accepted_chat_message(root, room["chat_id"], "msg-1") == row
        assert echoes[-1]["new_work"] is True
    assert bridge.get_updates(0, timeout=0) == []  # the dispatch it owed was taken once
    # History replays the row as its echo said it, so a window that lost the echo still learns the answer from the
    # saved row; an ordinary message's row carries no such mark, in its echo or in history.
    bridge.ui_send("Plain words", **{**sent, "client_message_id": "msg-9"})
    replayed = {row.get("client_message_id"): row for row in _history(root, room["chat_id"])}
    assert replayed["msg-1"]["new_work"] is True and replayed["msg-1"]["ingress_accepted"] is True
    assert "new_work" not in replayed["msg-9"] and "new_work" not in echoes[-1]


@pytest.mark.parametrize("scope,tier", [("room", "fast"), ("main", "ultrafast")])
def test_pending_send_keeps_acceleration_on_its_payer_through_recovery(rooms, monkeypatch, scope, tier):
    from ouroboros import dialogue_store
    from ouroboros.gateway.owner_effort import write_main_chat_processing
    from ouroboros.model_slots import send_processing_preference
    from supervisor import message_bus, worker_chat_lane

    root, room = rooms
    save_owner({**ROLE, "OPENROUTER_API_KEY": "synthetic-router", "OUROBOROS_MODEL_FALLBACKS": GAMMA,
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({"fallback": ["economy"]})})
    if scope == "room":
        project_id, chat_id = room["id"], room["chat_id"]
        token = _choose(root, project_id, CHOSEN, tier=tier)
        carrier = {"source": "room", "bound_tier": tier, "chosen_on": [BETA, False]}
    else:
        project_id, chat_id = "", 1
        token = _choose(root, project_id, CHOSEN)
        write_main_chat_processing(None, tier, confirmed=[BETA, False, "", ""])
        carrier = {"source": "room", "tier": tier, "route": [BETA, False, ""]}

    bridge, echoes = _web_bridge(root, monkeypatch)
    sent = dict(text="Compare drafts", client_message_id="pending", chat_id=chat_id, project_id=project_id)
    with monkeypatch.context() as interrupted:
        interrupted.setattr(message_ingress, "hand_over", lambda *_: False)  # after commit, before dispatch
        bridge.ui_send(**sent, task_metadata={"new_work_token": token})
    [(stored, pending)] = dialogue_store.pending_dispatches(root)
    # 7.14.8 reads only the flat tier on either path. It must see Default.
    assigned = {"model_choice": CHOSEN, "processing_choice": "", "processing": carrier}
    assert stored.row["new_work"] == pending["message"]["task_metadata"]["new_work"] == assigned
    assert echoes[-1]["new_work"] is True and bridge.get_updates(0, timeout=0) == []

    later = _choose(root, project_id, OTHER, tier="economy")
    recovered = message_bus.LocalChatBridge()
    assert message_bus.recover_pending_dispatches(recovered, root) == 1
    recovered.ui_send(**sent, task_metadata={"new_work_token": later})  # same id only rejoins
    turns = []
    ctx = _ctx(root, direct=lambda *args, **kwargs: turns.append(worker_chat_lane._seed_task(*args, **kwargs)))
    server._process_bridge_updates(recovered, 0, ctx, timeout=0)
    [task] = turns
    worker_chat_lane._stamp_admitted_choice(task, root)
    meta = task["metadata"]
    assert meta["routing_contract"]["new_work"] == {"rule": routing.NEW_WORK_RULE}
    assert "new_work" not in meta and meta["lead"]["model"] == BETA and meta["processing"] == carrier
    assert send_processing_preference(meta, BETA, False, "lead") == tier
    assert send_processing_preference(meta, GAMMA, False, "fallback:0") == "economy"


def test_a_refused_message_saves_no_row_and_reaches_nobody(rooms, monkeypatch):
    root, room = rooms
    token = _choose(root, room["id"], CHOSEN)
    _choose(root, room["id"], OTHER)  # another window, before this message's first acceptance
    bridge, echoes = _web_bridge(root, monkeypatch)
    with pytest.raises(ModelChoiceChanged):
        bridge.ui_send("Compare the two drafts", broadcast=True, sender_session_id="window-1",
                       client_message_id="msg-2", chat_id=room["chat_id"], project_id=room["id"],
                       task_metadata={"new_work_token": token})
    assert message_ingress.accepted_chat_message(root, room["chat_id"], "msg-2") is None
    assert echoes == [] and bridge.get_updates(0, timeout=0) == []
    # A caller's own ``new_work`` is never an answer: an ordinary message carries none.
    bridge.ui_send("Plain words", broadcast=True, sender_session_id="window-1", client_message_id="msg-3",
                   chat_id=room["chat_id"], project_id=room["id"],
                   task_metadata={"new_work": {"model_choice": OTHER, "processing_choice": ""}})
    assert "new_work" not in message_ingress.accepted_chat_message(root, room["chat_id"], "msg-3")
    assert "new_work" not in echoes[-1]
    assert "new_work" not in bridge.get_updates(0, timeout=0)[0]["message"]["task_metadata"]


def test_the_socket_names_the_refusal_so_the_page_can_tell_it_apart(rooms, monkeypatch):
    import asyncio

    from ouroboros.gateway import ws

    root, room = rooms
    token = _choose(root, room["id"], CHOSEN)
    _choose(root, room["id"], OTHER)
    bridge, _echoes = _web_bridge(root, monkeypatch)
    sent: list = []

    class Socket:
        async def send_text(self, text):
            sent.append(json.loads(text))

    def accept():
        bridge.ui_send("Compare the two drafts", broadcast=True, sender_session_id="window-1",
                       client_message_id="msg-4", chat_id=room["chat_id"], project_id=room["id"],
                       task_metadata={"new_work_token": token})

    asyncio.run(ws._accept_chat_after(Socket(), None, accept, "msg-4", room["chat_id"]))
    [notice] = sent
    assert notice["system_type"] == "initialization_notice" and notice["client_message_id"] == "msg-4"
    assert notice["reason_code"] == "model_choice_changed" and "changed elsewhere" in notice["content"]


ASSIGNED = {"model_choice": CHOSEN, "processing_choice": "economy"}


class _Roots:
    """One live reader in every room asked: the work an ordinary message would reach."""
    gap = ""

    def rows(self, chat_id=None):
        return [{"task_id": "running-a", "room_reader": True, "status": "running", "chat_id": chat_id}]


@pytest.fixture
def busy(rooms, monkeypatch):
    """A busy room and a busy Main: the reader's delivery is recorded, never performed."""
    root, room = rooms
    delivered = []
    ctx = _ctx(root, running={"running-a": {"task": {"id": "running-a"}, "attempt": 1}})
    monkeypatch.setattr(server_owner_routing, "_deliver_to_reader",
                        lambda _ctx, candidate, *a, **kw: delivered.append(candidate["task_id"]) or candidate["task_id"])
    monkeypatch.setattr(server_owner_routing, "_ordinary_room_reader", lambda *_a: True)
    monkeypatch.setattr(server_owner_routing, "_owner_turn_key", lambda *_a: "owner:1")
    monkeypatch.setattr(server_owner_routing, "_owner_turn_closed", lambda *_a: False)
    return ctx, room, delivered


def test_words_sent_as_new_work_reach_no_work_already_running_and_a_clarification_still_does(busy):
    ctx, room, delivered = busy
    project = lambda metadata, **kw: server_owner_routing._route_project_chat_to_running_task(  # noqa: E731
        ctx, room["chat_id"], "Compare the two drafts", "msg-1", task_metadata=metadata, roots=_Roots(), **kw)
    main = lambda metadata, **kw: server_owner_routing._route_main_followup(  # noqa: E731
        ctx, 1, "Compare the two drafts", "msg-1", task_metadata=metadata, roots=_Roots(), **kw)
    # A clarification without a pick keeps its path: the one work reading the room takes it.
    assert project({}) == main({}) == "running-a" and delivered == ["running-a", "running-a"]
    delivered.clear()
    # Accepted as new work: neither reader is asked, so the words start their own turn.
    assert project({"new_work": ASSIGNED}) == main({"new_work": ASSIGNED}) == "" and delivered == []
    # Anything but that acceptance's whole answer is no such word.
    for broken in ("beta", {"model_choice": {"kind": "model"}}, None):
        delivered.clear()
        assert project({"new_work": broken}) == main({"new_work": broken}) == "running-a"
    # A late answer's own thread and an agent's note keep their readers whatever the metadata carries.
    delivered.clear()
    rows = _Roots()
    rows.rows = lambda chat_id=None: [{"task_id": "running-a", "room_reader": True, "late_input_of": "author", "chat_id": chat_id}]
    assert server_owner_routing._route_project_chat_to_running_task(
        ctx, room["chat_id"], "An answer", "msg-2", task_metadata={"new_work": ASSIGNED}, thread_of="author", roots=rows) == "running-a"
    assert main({"new_work": ASSIGNED}, note={"author": {"kind": "agent", "label": "fiction"}}) == "running-a"


def test_the_turn_starts_on_what_was_assigned_and_is_told_it_is_new_work(rooms, monkeypatch):
    from supervisor import worker_chat_lane

    root, room = rooms
    turns = []
    ctx = _ctx(root, direct=lambda *_a, **kwargs: turns.append(kwargs["task_metadata"]))
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))
    monkeypatch.setattr(server_owner_routing, "_carry_project_room_context", lambda *a, **kw: None)
    for chat_id, project_id in ((room["chat_id"], room["id"]), (1, "")):
        turns.clear()
        server_owner_routing._route_owner_message(object(), ctx, {
            "chat_id": chat_id, "text": "Compare the two drafts", "client_message_id": "msg-1", "source": "web",
            "log_text": "Compare the two drafts", "task_metadata": {"new_work": ASSIGNED}})
        [metadata] = turns
        assert metadata["routing_contract"]["new_work"] == {"rule": routing.NEW_WORK_RULE}
        # The seed turns the acceptance's answer into the turn's own carriers; its admission then adds nothing.
        task = worker_chat_lane._seed_task(chat_id, "Compare the two drafts", None, None, metadata)
        assert task["metadata"]["lead"] == {"source": "room", "model": BETA, "use_local": False}
        assert task["metadata"]["processing"] == {"source": "room", "tier": "economy"}
        assert "new_work" not in task["metadata"]
        stamped = (dict(task["metadata"]["lead"]), dict(task["metadata"]["processing"]))
        update_project_model_choice(root, room["id"], OTHER)  # a later change of the room reaches only later work
        route_choice.capture_lead(task, root)
        assert (task["metadata"]["lead"], task["metadata"]["processing"]) == stamped
        update_project_model_choice(root, room["id"], {"kind": "main"})
    # An ordinary turn is told nothing of the kind and takes its room's choice at its own admission.
    turns.clear()
    server_owner_routing._route_owner_message(object(), ctx, {
        "chat_id": room["chat_id"], "text": "Plain words", "client_message_id": "msg-2", "source": "web",
        "log_text": "Plain words", "task_metadata": {}})
    assert "new_work" not in turns[0]["routing_contract"]
    plain = worker_chat_lane._seed_task(room["chat_id"], "Plain words", None, None, turns[0])
    assert "lead" not in plain["metadata"] and "processing" not in plain["metadata"]


def test_a_send_on_the_model_a_room_started_with_is_never_told_as_its_owners_choice(isolated_runtime, monkeypatch):  # noqa: F811
    """The accepted row, the bus and the turn's carrier all keep that its owner did not choose the model there; the
    token names the model alone, so their pick of that very model answers the same token and drops the mark."""
    from ouroboros import lead_fact
    from supervisor import worker_chat_lane

    root = isolated_runtime
    save_owner(ROLE)
    _choose(root, "", {"kind": "main"}, tier="fast")
    room = projects.create_project(root, "fable-room", origin="owner_ui")
    started = {"kind": "model", "model": MAIN, "use_local": False}
    token = saved_choice(root, room["id"])["choice_token"]
    assert room["model_choice"] == started and token == model_choice_token(room["id"], started)
    bridge, _echoes = _web_bridge(root, monkeypatch)
    sent = dict(broadcast=True, sender_session_id="window-1", chat_id=room["chat_id"], project_id=room["id"])
    lead = {"source": "room", "model": MAIN, "use_local": False}
    for message_id, mark in (("msg-1", {"model_choice_copied": True}), ("msg-2", {})):
        bridge.ui_send("Compare the two drafts", client_message_id=message_id, task_metadata={"new_work_token": token}, **sent)
        assigned = {"model_choice": started, "processing_choice": "", **mark,
                    "processing": {"source": "room", "bound_tier": "fast", "chosen_on": [MAIN, False]}}
        assert message_ingress.accepted_chat_message(root, room["chat_id"], message_id)["new_work"] == assigned
        [update] = bridge.get_updates(0, timeout=0)
        assert update["message"]["task_metadata"]["new_work"] == assigned
        task = worker_chat_lane._seed_task(room["chat_id"], "Compare the two drafts", None, None,
                                           update["message"]["task_metadata"])
        expected = {**lead, **({"copied": True} if mark else {})}
        assert task["metadata"]["lead"] == expected
        route_choice.capture_lead(task, root)
        assert task["metadata"]["lead"] == expected
        assert ("did not choose it here" in lead_fact.chooser_words("room", expected)) is bool(mark)
        assert _choose(root, room["id"], started) == token


def test_only_the_web_acceptances_answer_rides_the_bus(rooms, monkeypatch):
    root, _room = rooms
    bridge, _echoes = _web_bridge(root, monkeypatch)
    bridge.enqueue_local_message("From elsewhere", source="skill:fiction", chat_id=77, user_id=77,
                                 task_metadata={"new_work": ASSIGNED, "kept": True})
    bridge.enqueue_local_message("From the web acceptance", source="web", task_metadata={"new_work": ASSIGNED})
    elsewhere, web = (update["message"]["task_metadata"] for update in bridge.get_updates(0, timeout=0))
    assert elsewhere == {"kept": True} and web == {"new_work": ASSIGNED}


def test_the_carriers_are_built_only_from_a_whole_answer():
    assert route_choice.new_work_carriers({"model_choice": CHOSEN, "processing_choice": "fast"}) == {
        "lead": {"source": "room", "model": BETA, "use_local": False},
        "processing": {"source": "room", "bound_tier": "fast", "chosen_on": []}}
    assert route_choice.new_work_carriers({"model_choice": {"kind": "main"}}) == {
        "lead": {"source": "main"}, "processing": {"source": "default"}}
    assert route_choice.new_work_carriers({"model_choice": CHOSEN, "model_choice_copied": True})["lead"] == {
        "source": "room", "model": BETA, "use_local": False, "copied": True}
    for broken in (None, "beta", {}, {"model_choice": "beta"}, {"model_choice": {"kind": "model", "model": ""}},
                   {"model_choice": {"kind": "model", "model": BETA}}):
        assert route_choice.new_work_carriers(broken) == {}


def test_only_a_room_can_supply_the_pending_sends_acceleration():
    assigned = {"model_choice": CHOSEN, "processing_choice": ""}
    fast = {"source": "room", "bound_tier": "fast", "chosen_on": [BETA, False]}
    for invalid in (None, {"source": "room", "tier": "fast"}, {**fast, "source": "owner"},
                    {"source": "room", "tier": "ultrafast", "route": [BETA, False]}):
        assert route_choice.new_work_carriers({**assigned, "processing": invalid})["processing"] == {"source": "default"}
    assert route_choice.new_work_carriers({**ASSIGNED, "processing": fast})["processing"] == {
        "source": "room", "tier": "economy"}
    legacy = {"model_choice": CHOSEN, "processing_choice": "fast", "processing_chosen_on": [BETA, False]}
    assert route_choice.new_work_carriers(legacy)["processing"] == fast
