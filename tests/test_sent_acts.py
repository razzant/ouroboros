"""A note and a start say the last proven fact; a refusal finds whoever sent it.

The real tools, store, mailboxes and supervisor handlers; only the bus between them is a list, so a test decides how
late the control lane is, and only the conversation lane's door is a recorder, so no model turn runs.
"""
from __future__ import annotations

import json
import queue as stdqueue
from types import SimpleNamespace

import pytest

from ouroboros import custody_owed, dialogue_store, obligations, routing_wait, store, store_access
from ouroboros.chat_chain import format_address, row_address
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_mailbox import drain_owner_entries
from ouroboros.owner_relay import retain_owner_message
from ouroboros.project_dialogue import AGENT_RECEIPT_ID_PREFIX
from ouroboros.projects_registry import bind_task_to_project, create_project, update_project
from ouroboros.promotion_intent import claim_promotion_intent, prepare_promotion_intent, reconcile_promotion_intents, sender_name
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.control_relay import _tell_task
from ouroboros.tools.control_routing import _start_task
from ouroboros.tools.tool_context import ToolContext
from ouroboros.utils import utc_now_iso
from supervisor import queue, steering, workers
from supervisor.events import EVENT_HANDLERS
from supervisor.worker_chat_lane import admit_owner_turn  # the real door, taken before the host fixture closes the lane
from tests._swarm_host import host  # noqa: F401 -- the real queue, pool and admission of one supervisor

TARGET, TELLER = "example-target", "example-teller"


@pytest.fixture
def desk(host, monkeypatch):  # noqa: F811
    """One supervisor, its late bus (``lane``) and the door of the conversation lane (``turns``)."""
    lane, turns = [], []
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: SimpleNamespace(put=lane.append))
    host.ctx.handle_chat_direct = lambda chat, text, image=None, task_constraint=None, task_metadata=None: (
        turns.append((chat, text, task_metadata)) or {"task": {"id": "opened"}})

    def catch_up():
        while lane:
            event = json.loads(json.dumps(lane.pop(0)))
            EVENT_HANDLERS[event["type"]](event, host.ctx)

    def work(tid, status="running", *, live=True, chat=1, **facts):
        write_task_result(host.root, tid, status, chat_id=chat, root_task_id=tid, delegation_role="root", **facts)
        if live:
            host.running[tid] = {"task": {"id": tid, "root_task_id": tid, "chat_id": chat, **{
                key: facts[key] for key in ("title", "project_id", "metadata") if key in facts}}, "attempt": 1}

    def end(tid, status="completed"):
        host.running.pop(tid, None)
        write_task_result(host.root, tid, status, result="done", terminal_origin="model_final",
                          outcome_axes={"execution": {"status": "ok"}})

    def teller(tid=TELLER, chat=1, **metadata):
        ctx = ToolContext(repo_dir=host.root, drive_root=host.root, task_id=tid, current_chat_id=chat,
                          task_metadata=metadata, event_queue=SimpleNamespace(put_nowait=lane.append))
        ctx.is_direct_chat = bool(metadata.get("origin_message_ref"))
        ctx.task_attempt, ctx._active_builtin_tool_result = 1, None
        return ctx

    def owed():
        return obligations.members(host.root, obligations.SENT_NOTES)

    def mail(tid):
        return drain_owner_entries(host.root, tid, include_acknowledged=True)

    return SimpleNamespace(born=lambda: monkeypatch.setattr(steering, "_BORN", utc_now_iso()), root=host.root, notices=host.notices, ctx=host.ctx, running=host.running, pending=host.pending, lane=lane, turns=turns,
                           catch_up=catch_up, work=work, end=end, teller=teller, owed=owed, mail=mail, run_async=host.run_async,
                           tick=lambda: steering.return_letters(host.ctx))


def boundary(desk, ctx, messages=None):
    messages = [] if messages is None else messages
    shown = routing_wait.append_routing_receipts(SimpleNamespace(
        tools=SimpleNamespace(_ctx=ctx), drive_root=desk.root, messages=messages))
    return shown, messages


def letters(entries):
    return [row for row in entries if (row.get("work_attention") or {}).get("kind") == "act_refused"]


# --- 1. a control lane that is a minute late ---------------------------------------------------------------------


def test_a_note_is_answered_at_once_and_told_once_when_the_late_lane_delivers_it(desk, monkeypatch):
    desk.work(TARGET, title="Catalogue the moths")
    desk.work(TELLER)
    ctx = desk.teller()
    reads, saved = [], []
    ctx.event_queue.put_nowait = lambda event: saved.append(desk.owed()) or desk.lane.append(event)
    monkeypatch.setattr(routing_wait, "recorded_act_receipt",
                        lambda *a, _read=routing_wait.recorded_act_receipt: reads.append(a) or _read(*a))

    answer = _tell_task(ctx, TARGET, "The east case is ready.")

    [event] = desk.lane
    assert answer == (f'Queued for delivery to "Catalogue the moths" ({TARGET}); relay_id={event["relay_id"]}. '
                      "Delivery of the note is not confirmed. "
                      "If it is refused, that comes back here while this work runs, later to its room or its result.")
    assert reads == [] and ctx._active_builtin_tool_result is None, "no look at the lane, and no error"
    assert saved == [{event["relay_id"]: {"event": event}}] == [desk.owed()], "its row was whole when it went on the bus"
    assert boundary(desk, ctx) == (False, []), "still queued: nothing to tell yet"

    desk.catch_up()
    [entry] = desk.mail(TARGET)
    assert entry["text"] == "The east case is ready." and desk.owed() == {}
    shown, messages = boundary(desk, ctx)
    assert shown and len(messages) == 1 and messages[0]["content"].startswith(routing_wait.SENT_ACTS_HEADER)
    assert f"steer_task → Catalogue the moths ({TARGET}): delivered" in messages[0]["content"]
    assert boundary(desk, ctx, messages)[0] is False and len(messages) == 1, "told once"
    desk.tick()
    assert not letters(desk.mail(TELLER)) and desk.turns == [], "a landing wakes nobody"


def test_a_start_is_answered_at_once_and_its_landing_carries_what_admission_knew(desk):
    desk.work(TELLER)
    ctx = desk.teller()
    answer = _start_task(ctx, "Draw the east case.", title="East case", project_name="Moth Hall")
    [event] = desk.lane
    tid = event["task_id"]
    assert answer.startswith(f'Queued to start: separate task {tid} "East case" for project \'Moth Hall\'; '
                             "its whole assignment is saved."), answer
    assert "here while this work runs, later to its room or its result." in answer and "Not confirmed" not in answer
    assert desk.owed() == {} and load_task_result(desk.root, tid)["promotion_intent"]["objective"] == "Draw the east case."
    # admission put it elsewhere, left a file out and attached a source: the queued answer could not say so
    create_project(desk.root, "real-room", name="Real Room")
    write_task_result(desk.root, tid, "scheduled", project_id="real-room", attachment_manifest=[
        {"ordinal": 1, "status": "staged", "label": "plan.txt"},
        {"ordinal": 2, "status": "rejected", "reason": "file_too_large", "label": "scan.tif"}],
        promotion_admission={"status": "scheduled", "routing_token": event["routing_token"], "source_note": "attached /cases"})
    shown, [row] = boundary(desk, ctx)
    line = row["content"].splitlines()[1]
    assert shown and line.startswith(f"- promote_chat_to_task → East case ({tid}): scheduled in project 'Real Room' (real-room) "
                                     "(attached /cases), files not staged: scan.tif (file_too_large), recorded"), line
    assert boundary(desk, ctx)[0] is False


@pytest.mark.parametrize("receipt", ["written", "failed"])
def test_a_real_admission_is_told_once_with_the_file_it_could_not_take(desk, tmp_path, monkeypatch, receipt):
    """The supervisor's own admission, staging included. A receipt line that failed changes nothing: the work is queued."""
    plan = tmp_path / "plan.txt"
    plan.write_text("plan\n", encoding="utf-8")
    desk.work(TELLER)
    ctx = desk.teller(client_message_id="owner-words", chat_attachment_uploads=[
        {"path": str(plan), "label": "plan.txt"}, {"path": str(tmp_path / "gone.txt"), "label": "gone.txt"}])
    _start_task(ctx, "Draw the east case.", title="East case", workspace="none")
    tid = desk.lane[0]["task_id"]
    if receipt == "failed":
        monkeypatch.setattr("ouroboros.project_dialogue.append_chat_annotation", lambda *_a, **_k: False)
    desk.catch_up()
    admission = load_task_result(desk.root, tid)["promotion_admission"]
    assert [task["id"] for task in desk.pending] == [tid] and admission["status"] == (
        "scheduled" if receipt == "written" else "unconfirmed")
    shown, [row] = boundary(desk, ctx)
    assert shown and f"→ East case ({tid}): scheduled, files not staged: gone.txt (source_missing), recorded" in row["content"], row
    desk.tick()
    assert boundary(desk, ctx)[0] is False and not letters(desk.mail(TELLER)) and desk.owed() == {}, "it owes no letter"


def test_the_owner_message_list_leaves_out_this_works_own_acts(desk):
    """My own act on a message of my human's is told in its own row; the list of what was done with that message keeps
    another turn's acts and its own comparison."""
    row = {"chat_id": 1, "direction": "in", "ts": "2031-05-04T10:00:00Z", "text": "Move the moths.", "source": "web",
           "client_message_id": "owner-words"}
    dialogue_store.append(desk.root, "chat", row)
    handle = format_address(row_address(row))
    desk.work(TARGET, title="Moths")
    desk.work("other-work", title="Beetles")
    desk.work(TELLER)
    from ouroboros.owner_relay import owner_row_source

    ctx = desk.teller(origin_message_ref=owner_row_source(row)[0], client_message_id="owner-words")
    retain_owner_message(ctx, row)
    _tell_task(ctx, TARGET, "", quote=[handle])
    desk.catch_up()
    shown, messages = boundary(desk, ctx)
    assert shown and [message["content"].split(" ")[0] for message in messages] == [routing_wait.SENT_ACTS_HEADER]
    another = desk.teller("another-turn", origin_message_ref=owner_row_source(row)[0], client_message_id="owner-words")
    retain_owner_message(another, row)
    _tell_task(another, "other-work", "", quote=[handle])
    desk.catch_up()
    shown, messages = boundary(desk, ctx, messages)
    assert shown and messages[-1]["content"].startswith(routing_wait.ROUTING_RECEIPTS_HEADER)
    assert "Beetles" in messages[-1]["content"] and "Moths" not in messages[-1]["content"]


# --- 2. refused while the sender still works ----------------------------------------------------------------------


def test_a_note_refused_while_its_sender_works_comes_back_as_one_system_letter(desk):
    desk.work(TARGET, title="Catalogue the moths")
    desk.work(TELLER)
    ctx = desk.teller()
    _tell_task(ctx, TARGET, "The east case is ready.")
    desk.end(TARGET)
    desk.catch_up()

    [letter] = letters(desk.mail(TELLER))
    assert letter["provenance"] == "system" and letter["source_task_id"] == TARGET
    assert letter["text"].startswith(f'Note from {TELLER} to "Catalogue the moths" ({TARGET}), sent ')
    assert "UTC, was not delivered: that task is no longer running." in letter["text"]
    assert letter["text"].endswith(
        f'It said: "The east case is ready." get_task_result({TARGET!r}) shows what became of it.')
    assert desk.owed() == {} and desk.turns == [] and not desk.mail(TARGET)
    for _ in range(3):
        desk.tick()
    assert len(letters(desk.mail(TELLER))) == 1, "one letter, whatever the ticks"
    assert boundary(desk, ctx) == (False, []), "the letter tells a refusal, never the receipts row"

    messages = []
    controls = _drain_incoming_messages(messages, stdqueue.Queue(), desk.root, TELLER, None, set(), owner_ctx=ctx)
    assert controls["agent_note"] is True, "a final answer waits one round for it"
    assert messages[0]["content"].startswith("[System task message]\nNote from ")


def test_a_sleep_on_that_very_work_ends_with_the_refusal(desk, monkeypatch):
    """The work itself still runs (its stop is only requested), so nothing but the letter can end that sleep."""
    from ouroboros import cancel_intents
    from ouroboros.model_sleep import wake_reason

    desk.work(TARGET)
    desk.work(TELLER)
    ctx = desk.teller()
    _tell_task(ctx, TARGET, "Wait for me.")
    stopping = lambda _root, tid, **_k: tid == TARGET  # noqa: E731
    monkeypatch.setattr(cancel_intents, "cancel_pending", stopping)
    assert wake_reason(ctx, {"tasks": [TARGET]}) == ""
    desk.catch_up()
    assert wake_reason(ctx, {"tasks": ["elsewhere"]}) == "", "a sleep on other work reads it when it wakes"
    assert wake_reason(ctx, {"tasks": [TARGET]}) == f"work_attention:{TARGET}"
    assert "was not delivered: that task is being stopped." in letters(desk.mail(TELLER))[0]["text"]


# --- 3. refused after the sender finished --------------------------------------------------------------------------


@pytest.mark.parametrize("room", ["main", "project", "telegram"])
def test_a_finished_works_refusal_opens_exactly_one_turn_in_its_own_room(desk, monkeypatch, room):
    project = create_project(desk.root, "moth-hall", name="Moth Hall") if room == "project" else {}
    chat = {"main": 1, "telegram": 738201}.get(room) or project["chat_id"]
    desk.work(TARGET, title="Moths")
    desk.work(TELLER, chat=chat, project_id=project.get("id", ""), metadata={"work_kind": "owner"})
    if project:
        bind_task_to_project(desk.root, TELLER, "moth-hall", chat, origin={"absent": "system"})
    _tell_task(desk.teller(chat=chat, work_kind="owner"), TARGET, "The east case is ready.")
    desk.end(TARGET)
    past = {TELLER: True}
    monkeypatch.setattr(queue, "task_settlement_liveness", lambda tid, **_k: past.get(tid, False))
    desk.end(TELLER)
    desk.catch_up()
    assert desk.turns == [], "its own last words may still be on their way"
    assert list(desk.owed().values())[0]["letter"].startswith("Note from "), "meanwhile the letter is kept, not the event"

    past.clear()
    desk.tick()
    desk.tick()
    [(where, text, metadata)] = desk.turns
    token = metadata.pop("act_refused")
    assert where == chat and metadata == {"work_kind": "owner", **({"project_id": "moth-hall"} if project else {})}
    heading, letter = text.split("\n", 1)
    assert heading == "[From the program that runs me, not from my human]" and letter.startswith(f'Note from {TELLER} to "Moths"')
    assert desk.owed() == {} and token and not letters(desk.mail(TELLER))

    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.tools.control_runtime import completion_request

    opened = desk.teller("opened", chat=chat, **metadata, act_refused=token)
    opened.is_direct_chat = True
    assert run_origin({"metadata": opened.task_metadata})["owner_ingress"] is False, "never my human's words"
    assert completion_request(opened, {"action": "finish", "silent": True})[1] == "", "it owes nobody words"


AGAIN = {"work_kind": "owner", "act_refused": "an earlier act"}  # what a turn a letter opened carries


def published(desk, monkeypatch):
    """The real send seam: every event a connector hears, a System row with its address among them."""
    from supervisor import message_bus

    events, bridge = [], message_bus.LocalChatBridge()
    for name, value in (("DATA_DIR", desk.root), ("get_bridge", lambda: bridge), ("load_state", desk.ctx.load_state),
                        ("publish_event", lambda _topic, event: events.append(event))):
        monkeypatch.setattr(message_bus, name, value)
    desk.ctx.bridge, desk.ctx.send_with_budget = bridge, message_bus.send_with_budget
    return events


def phoned(desk, monkeypatch, events, mode="all"):
    """What the owner's Telegram mirror sends of these events: its real handler, only its client is a recorder."""
    from tests.test_telegram_format_parity import _load_skill

    plugin, sent = _load_skill()[0], []

    def client(*_args):
        async def send_message(_chat, text, **_options):
            sent.append(text)
            return len(sent)
        return SimpleNamespace(send_message=send_message, bot_id="123")

    def failed(_api, _what, error):
        raise error

    for name, value in (("_telegram_client", client), ("_report_failure", failed), (
            "_load_settings", lambda _api: {"TELEGRAM_CHAT_ID": "42", "TELEGRAM_MIRROR_MODE": mode})):
        monkeypatch.setattr(plugin, name, value)
    handle = plugin._make_outbound(SimpleNamespace(get_state_dir=lambda: str(desk.root / "skill"),
                                                   get_runtime_info=lambda: {"data_dir": str(desk.root)}))
    for event in events:
        desk.run_async(handle(dict(event)))
    return sent


@pytest.mark.parametrize("talks", [False, True], ids=["nobody_talks", "my_human_talks"])
@pytest.mark.parametrize("act", ["note", "start", "start_its_handler_left"])
def test_a_turn_a_letter_opened_opens_no_further_turn_by_its_own_refusal(desk, monkeypatch, act, talks):
    """What it sent was refused after it had ended: my human's live turn there hears it, else the room reads one System
    row, so nobody waits for what did not start, and the letter stays as that turn's unread mail."""
    from ouroboros import promotion_intent
    from ouroboros.task_carrier import LANE_CONVERSATION
    from ouroboros.task_custody import capture_unread_mail
    from supervisor import worker_promotion

    desk.work(TARGET, title="Moths")
    desk.work(TELLER, metadata=AGAIN)
    ctx = desk.teller(**AGAIN)
    if act == "note":
        _tell_task(ctx, TARGET, "Once more.")
        desk.end(TARGET)
    else:
        _start_task(ctx, "Once more.", title="East case")
        monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "task_id_lookup_failed")
    if act == "start_its_handler_left":  # it could not tell, but that start's own record proves that it never began
        monkeypatch.setattr(promotion_intent, "claim_promotion_intent",
                            lambda *_a: (_ for _ in ()).throw(store.StoreBusy("another writer", reason="contention")))
    desk.end(TELLER)
    if talks:
        desk.work("talking", metadata={"work_kind": "owner", "origin_message_ref": {"chat_id": 1, "client_message_id": "w"}})
        desk.running["talking"].update(lane=LANE_CONVERSATION)
    desk.catch_up()
    desk.tick()
    desk.tick()
    assert desk.turns == [] and desk.owed() == {}
    assert len(letters(desk.mail("talking"))) == int(talks)
    assert bool((capture_unread_mail(desk.root, TELLER) or {}).get("rows")) is not talks
    line = {"note": ("steer_not_delivered", "Ouroboros → Moths · Not delivered: that task is no longer running"),
            "start": ("task_not_started", "East case · Not started: the task record could not be read"),
            "start_its_handler_left": ("task_not_started", "East case · Not started: the task record could not be saved")}[act]
    said = [(row["chat_id"], row["role"], row["system_type"], row["text"]) for row in desk.notices]
    assert said == ([] if talks else [(1, "system", *line)]), said


@pytest.mark.parametrize("target", ["still_prepared", "never_recorded", "never_started"])
def test_the_rooms_row_gives_the_cause_its_letter_gave(desk, monkeypatch, target):
    """"No longer running" is untrue of a work that never ran, and what becomes of it before the row is written does not
    change why the note did not arrive."""
    from supervisor import worker_promotion

    desk.work(TELLER, metadata=AGAIN)
    ctx, tid = desk.teller(**AGAIN), "never-heard-of"
    if target == "still_prepared":
        tid, _event = cloning(desk, monkeypatch, ctx)
    elif target == "never_started":
        _start_task(ctx, "Draw it.", title="East case")
        tid = desk.lane[0]["task_id"]
        monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "task_id_lookup_failed")
    _tell_task(ctx, tid, "Once more.")
    ending = {TELLER: True}  # its own last words may still be on their way, so its letters wait
    monkeypatch.setattr(queue, "task_settlement_liveness", lambda tid, **_k: ending.get(tid, False))
    desk.end(TELLER)
    desk.catch_up()
    if target == "still_prepared":
        write_task_result(desk.root, tid, "running")
    ending.clear()
    desk.tick()
    name, cause = {"still_prepared": ("East case", "its start is not confirmed yet"),
                   "never_recorded": ("Task", "no work with this id is recorded"),
                   "never_started": ("East case", "that task did not start")}[target]
    assert [row["text"] for row in desk.notices if row["system_type"] == "steer_not_delivered"] == [
        f"Ouroboros → {name} · Not delivered ({cause})"]
    assert sum(f"was not delivered: {cause}." in letter["text"] for letter in letters(desk.mail(TELLER))) == 1


@pytest.mark.parametrize("cut", ["on_the_bus", "being_admitted", "before_its_letter_was_read", "a_note"])
def test_past_a_restart_a_start_is_told_from_its_own_record_and_a_note_from_its_owed_row(desk, monkeypatch, cut):
    from supervisor import worker_promotion

    desk.work(TARGET, title="Moths")
    desk.work(TELLER, metadata=AGAIN)
    ctx = desk.teller(**AGAIN)
    if cut == "a_note":
        _tell_task(ctx, TARGET, "Once more.")
        desk.end(TARGET)
    else:
        _start_task(ctx, "Once more.", title="East case")
    desk.end(TELLER)
    if cut == "being_admitted":
        claim_promotion_intent(desk.root, desk.lane[0])
    elif cut != "on_the_bus":  # refused, and its letter had nobody yet when the process ended
        with monkeypatch.context() as ends:
            ends.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "task_id_lookup_failed")
            ends.setattr(steering, "_hand_over", lambda *a: False)
            desk.catch_up()
    reconcile_promotion_intents(desk.root, protected=set())
    restarted(desk)
    desk.tick()
    desk.tick()
    line = {"on_the_bus": ("task_not_started", "East case · Not started (the program restarted before it was admitted)"),
            "being_admitted": ("task_start_unconfirmed", "East case · Not confirmed: the task may or may not have started"),
            "before_its_letter_was_read": ("task_not_started", "East case · Not started: the task record could not be read"),
            "a_note": ("steer_not_delivered", "Ouroboros → Moths · Not delivered: that task is no longer running")}
    assert [(row["chat_id"], row["system_type"], row["text"]) for row in desk.notices] == [(1, *line[cut])]
    assert desk.turns == [] and desk.owed() == {} and len(letters(desk.mail(TELLER))) == 1


@pytest.mark.parametrize("end, words, line", [
    ("refused", "did not start: the working folder can't be used", "Not started: the working folder can't be used"),
    ("unknown", "The program cannot tell whether task", "Not confirmed: the source hand-off could not be published")])
@pytest.mark.parametrize("sender", ["my_humans", "a_places"])
def test_a_stop_right_after_a_start_was_refused_loses_no_letter(desk, monkeypatch, sender, end, words, line):
    """The letter lies in the store from the moment the refusal does; the next process tells it, once."""
    from supervisor import worker_promotion
    from supervisor.events_project_routing import _persist_promote_rejection

    events = published(desk, monkeypatch)
    if sender == "a_places":
        ctx, _place = a_places_turn(desk)
    else:
        desk.work(TELLER, metadata={"work_kind": "owner"})
        ctx = desk.teller(work_kind="owner")
    _start_task(ctx, "Write the report.", title="Weekly report", **({"destination": "place"} if sender == "a_places" else {}))
    desk.end(TELLER)
    if end == "unknown":
        event = desk.lane.pop()
        _persist_promote_rejection(desk.ctx, event, {
            "status": "unconfirmed", "reason": "source_continuation_publish_failed", "detail": "gone",
            "task_id": event["task_id"]}, status="unconfirmed")
    else:
        with monkeypatch.context() as ends:
            ends.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "workspace_unusable")
            ends.setattr(steering, "owe_start", lambda *a, **k: None)  # nobody is left to be told
            desk.catch_up()
    events.clear()
    restarted(desk)
    desk.tick()
    desk.tick()
    rows = [event["text"] for event in events if event.get("role") == "system"]
    if sender == "a_places":
        assert rows == [f"Slack · Example person: Weekly report · {line}"] and desk.turns == []
        assert words in letters(desk.mail(TELLER))[0]["text"]
    else:
        assert rows == [] and len(desk.turns) == 1 and words in desk.turns[0][1]
    assert desk.owed() == {}


@pytest.mark.parametrize("act, asked", [("note", "the_sender"), ("start", "the_sender"), ("note", "the_target")])
def test_the_rooms_row_goes_where_the_ended_turn_answered(desk, monkeypatch, act, asked):
    """A Telegram chat that asked that turn reads the row too, for its helper's act as for its own, without the anchor of
    a message nobody is answering. A work it only wrote to lends the row no address."""
    from ouroboros.chat_references import TURN_ADDRESS
    from supervisor import worker_promotion

    address = {"kind": "telegram", "host_address": "reply", "conversation_id": "42", "bot_id": "123"}
    phone = {TURN_ADDRESS: {**address, "exact_reply": {"owner_message_id": 55}}}
    events = published(desk, monkeypatch)
    room = create_project(desk.root, "moth-hall", name="Moth Hall")["chat_id"]
    desk.work(TARGET, title="Moths", metadata={"work_kind": "owner", **(phone if asked == "the_target" else {})})
    desk.work(TELLER, chat=room, project_id="moth-hall", metadata={**AGAIN, **(phone if asked == "the_sender" else {})})
    bind_task_to_project(desk.root, TELLER, "moth-hall", room, origin={"absent": "system"})
    write_task_result(desk.root, "helper", "completed", chat_id=room, parent_task_id=TELLER, root_task_id=TELLER,
                      delegation_role="subagent", result="done", terminal_origin="model_final", metadata={"work_kind": "owner"},
                      outcome_axes={"execution": {"status": "ok"}})
    helper = desk.teller("helper", chat=room, work_kind="owner", project_id="moth-hall", parent_task_id=TELLER, root_task_id=TELLER)
    if act == "note":
        assert _tell_task(helper, TARGET, "Once more.").startswith("Queued")
        desk.end(TARGET)
    else:
        assert _start_task(helper, "Once more.", title="East case", project_id="moth-hall").startswith("Queued")
        monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "task_id_lookup_failed")
    desk.end(TELLER)
    desk.catch_up()
    desk.tick()
    [row] = [event for event in events if event.get("role") == "system"]
    assert (row["chat_id"], row["transport"]) == (room, address if asked == "the_sender" else {})
    assert desk.turns == [] and desk.owed() == {}


def test_a_quote_of_my_humans_words_is_told_under_them_and_by_no_second_row(desk):
    row = {"chat_id": 1, "direction": "in", "ts": "2031-05-04T10:00:00Z", "text": "Move the moths.", "source": "web",
           "client_message_id": "owner-words"}
    dialogue_store.append(desk.root, "chat", row)
    desk.work(TARGET, title="Moths")
    desk.work(TELLER, metadata=AGAIN)
    ctx = desk.teller(**AGAIN)
    retain_owner_message(ctx, row)
    assert _tell_task(ctx, TARGET, "", quote=[format_address(row_address(row))]).startswith("Queued")
    desk.end(TARGET)
    desk.end(TELLER)
    desk.catch_up()
    desk.tick()
    assert [(ack["client_message_id"], ack["cause"]) for ack in desk.ctx.bridge.acks if ack.get("cause")] == [
        ("owner-words", "Not delivered: that task is no longer running")]
    assert desk.notices == [] and desk.turns == [] and desk.owed() == {} and len(letters(desk.mail(TELLER))) == 1


def a_places_turn(desk, group="", **facts):
    """A turn that answers one person of a place with many conversations, in a direct chat or in the ``group`` so named:
    their captured message, the turn its admission builds, and that conversation's chat."""
    from ouroboros import places
    from ouroboros.presence_admission import admit_presence_turn
    from ouroboros.presence_events import PresenceTurnEvent
    from ouroboros.presence_runner import capture_presence_event

    places.connect_place(desk.root, connector="bridge", provider="slack", account_id="acme", label="Slack", wakes=["direct_message"])
    admission = admit_presence_turn(drive_root=desk.root, authenticated_transport_skill="bridge", provider="slack",
                                    account_id="acme", conversation_id="D1")
    task = capture_presence_event(admission, PresenceTurnEvent("event-1", "slack", "acme", "D1", "", "slack:acme:D1:0", {
        "platform_actor_id": "U1", "display_name": "Example person"}, {"title": group, "chat_type": "group"} if group else {}, {},
        "Send me the report.", facts=("mention" if group else "direct_message",)), drive_root=desk.root)
    metadata = {**task["metadata"], **facts}
    desk.work(TELLER, chat=task["chat_id"], metadata=metadata)
    return desk.teller(chat=task["chat_id"], **metadata), task["chat_id"]


def hang_up(desk):
    """A call's ordinary end in its own words: the host's last word, never a model final."""
    from ouroboros.realtime_setup import call_ending

    words, usage = call_ending("finished", "ok", opened=True)
    assert usage["terminal_origin"] != "model_final"
    desk.running.pop(TELLER)
    write_task_result(desk.root, TELLER, "completed", result=words, terminal_origin=usage["terminal_origin"],
                      outcome_axes={"execution": {"status": usage["execution_status"]}})


@pytest.mark.parametrize("who", ["the_turn", "its_helper", "a_call", "the_turn_before_a_restart"])
def test_my_human_hears_once_what_a_places_ended_turn_could_not_start(desk, monkeypatch, who):
    """A person there may have been promised it, and nobody else would know. One System row in Main names the place, the
    person, the work and the cause, and so does the phone's one line: the start's own receipt, or that row where there was
    none. Their conversation gets no word. No turn opens or hears it, the letter stays mail."""
    from ouroboros.dialogue_provenance import presence_binding_authority_metadata
    from ouroboros.room_membership import row_rooms
    from ouroboros.task_carrier import LANE_CONVERSATION
    from ouroboros.task_custody import capture_unread_mail
    from supervisor import worker_promotion

    events = published(desk, monkeypatch)
    ctx, place = a_places_turn(desk, **({"execution_transport": {"kind": "live_conversation"}} if who == "a_call" else {}))
    if who == "its_helper":
        inherited = presence_binding_authority_metadata(ctx.task_metadata)
        write_task_result(desk.root, "helper", "completed", chat_id=place, parent_task_id=TELLER, root_task_id=TELLER,
                          delegation_role="subagent", result="done", terminal_origin="model_final", metadata=inherited,
                          outcome_axes={"execution": {"status": "ok"}})
        ctx = desk.teller("helper", chat=place, parent_task_id=TELLER, root_task_id=TELLER, **inherited)
    assert _start_task(ctx, "Write the report.", title="Weekly report", destination="place").startswith("Queued")
    hang_up(desk) if who == "a_call" else desk.end(TELLER)
    desk.work("talking", metadata={"work_kind": "owner", "origin_message_ref": {"chat_id": 1, "client_message_id": "w"}})
    desk.running["talking"].update(lane=LANE_CONVERSATION)
    cause = "Not started: the working folder can't be used"
    if who == "the_turn_before_a_restart":
        cause = "Not started (the program restarted before it was admitted)"
        reconcile_promotion_intents(desk.root, protected=set())
        restarted(desk)
    else:
        monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "workspace_unusable")
        desk.catch_up()
    for _ in range(3):
        desk.tick()
    said = f"Slack · Example person: Weekly report · {cause}"
    assert phoned(desk, monkeypatch, events) == [said] and phoned(desk, monkeypatch, events, "telegram_only") == []
    arrival, row = [entry.row for entry in dialogue_store.iter_rows(desk.root, "chat")]
    assert (row["chat_id"], row["type"], row["text"]) == (1, "task_not_started", said)
    assert row_rooms(1, row, frozenset(), lambda *_a: 0) == {1}, "Main shows it, though the work was a place's"
    receipts = [event for event in events if event.get("annotation_type") == "routing_ack"]
    assert [(event["chat_id"], event["client_message_id"], event["cause"]) for event in receipts] == {
        "its_helper": [(place, "", cause)], "the_turn_before_a_restart": []}.get(
            who, [(arrival["chat_id"], arrival["client_message_id"], cause)])
    assert [(event["chat_id"], event["text"], event["transport"]) for event in events if event not in receipts] == [(1, said, {})]
    assert desk.turns == [] and desk.owed() == {} and not letters(desk.mail("talking"))
    assert "did not start" in json.dumps(capture_unread_mail(desk.root, ctx.task_id)["rows"])


@pytest.mark.parametrize("cut", [False, True], ids=["refused", "cut_by_a_restart"])
def test_my_humans_private_work_that_a_place_started_is_named_alone_and_told_once(desk, monkeypatch, cut):
    """They asked for it in their answer to a private question; the person whom that turn answers did not. Their phone
    hears of it once: by the receipt on that answer, or by the row where a restart left no receipt."""
    from ouroboros.owner_relay import held_owner_messages
    from ouroboros.presence_owner_contact import contact_origin
    from supervisor import worker_promotion

    events = published(desk, monkeypatch)
    ctx, _place = a_places_turn(desk)
    now = utc_now_iso()
    answer = {"chat_id": 1, "ts": now, "task_id": TELLER, "direction": "system", "type": "quiz_answer",
              "source": "owner_quiz_answer", "client_message_id": "quiz_answer:example", "text": "Review my plan.", "quiz": {
                  "quiz_id": "example", "state": "answered", "question": "Anything else?", "comment": "Review my plan.",
                  "answered_at": now, "presence_contact": contact_origin(ctx)}}
    dialogue_store.append(desk.root, "chat", answer)
    retain_owner_message(ctx, answer)
    [handle] = held_owner_messages(ctx)
    assert _start_task(ctx, "Review my plan.", title="Plan review", destination="owner", owner_quote=handle).startswith("Queued")
    desk.end(TELLER)
    said = "Plan review · Not started: the working folder can't be used"
    if cut:
        said = "Plan review · Not started (the program restarted before it was admitted)"
        reconcile_promotion_intents(desk.root, protected=set())
        restarted(desk)
    else:
        monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "workspace_unusable")
        desk.catch_up()
    desk.tick()
    desk.tick()
    assert [(event["chat_id"], event["text"]) for event in events if event.get("role") == "system"] == [(1, said)]
    assert phoned(desk, monkeypatch, events) == [said]
    assert desk.turns == [] and desk.owed() == {}


@pytest.mark.parametrize("label, event, named", [
    ("Slack", {"actor": {"display_name": "Example person", "platform_actor_id": "U1"}, "facts": ["direct_message"]},
     "Slack · Example person"),
    ("Slack · Example person", {"actor": {"display_name": "Example person"}, "facts": ["direct_message"]},
     "Slack · Example person"),
    ("Telegram", {"actor": {"username": "moth_keeper", "platform_actor_id": "42"}, "facts": ["any_message", "direct_message"]},
     "Telegram · moth_keeper"),
    ("Telegram", {"actor": {"username": "", "first_name": "Example", "last_name": "person", "platform_actor_id": "42"},
                  "facts": ["direct_message"]}, "Telegram · Example person"),
    ("", {"provider": "slack", "actor": {"platform_actor_id": "U1"}, "facts": ["direct_message"]}, "slack · U1"),
    ("Telegram", {"actor": {"display_name": "Example\nperson"}, "facts": ["mention"], "conversation": {"title": "Moth\nclub"}},
     "Telegram · Moth club, turn opened by Example person"),
    ("Moth club (7)", {"actor": {"username": "moth_keeper"}, "conversation": {"title": "Moth club"}},
     "Moth club (7) · turn opened by moth_keeper"),
    ("Telegram · Moth club (-1007)", {"conversation": {"title": "Moth club"}}, "Telegram · Moth club (-1007)"),
    ("Telegram · DevOps", {"conversation": {"title": "Ops"}}, "Telegram · DevOps · Ops"),
    ("Telegram", {"conversation": {"title": 7}}, "Telegram · 7"),
    ("Slack", {"actor": {"display_name": "Example\u202e\x00person"}, "facts": ["direct_message"]}, "Slack · Example person"),
    ("Slack", {"actor": {"display_name": "Example person"}}, "Slack · turn opened by Example person"),
    ("", {}, "A place")])
def test_main_names_a_place_and_only_the_person_it_knows(label, event, named):
    """In a group another person may have asked for the work: who opened the turn is all the program knows. A title is left
    out only where the label holds it whole."""
    assert steering.place_name({"presence": {"place": {"label": label}, "event": event}}) == named


@pytest.mark.parametrize("case", ["a_note", "still_reading", "stopped", "failed", "after_a_panic"])
def test_no_other_refusal_of_a_place_makes_a_row(desk, monkeypatch, case):
    """``still_reading``: the turn itself hears it and can tell the person. The phone hears of a refused start at once,
    whatever became of the turn that sent it; one that a restart cut off has no receipt."""
    from ouroboros import installation_stop
    from ouroboros.task_custody import capture_unread_mail
    from supervisor import worker_promotion

    events = published(desk, monkeypatch)
    ctx, _place = a_places_turn(desk)
    if case == "a_note":
        assert _tell_task(ctx, "never-heard-of", "Hello.").startswith("Queued")
    else:
        assert _start_task(ctx, "Write the report.", title="Weekly report", destination="place").startswith("Queued")
    monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "workspace_unusable")
    if case != "still_reading":
        desk.end(TELLER, {"stopped": "cancelled", "failed": "failed"}.get(case, "completed"))
    if case == "after_a_panic":
        reconcile_promotion_intents(desk.root, protected=set())
        restarted(desk)
        monkeypatch.setattr(installation_stop, "held_input", lambda _root: {"received": "example"})
    desk.catch_up()
    desk.tick()
    desk.tick()
    said = "Slack · Example person: Weekly report · Not started: the working folder can't be used"
    assert phoned(desk, monkeypatch, events) == ([] if case in {"a_note", "after_a_panic"} else [said])
    assert phoned(desk, monkeypatch, events, "telegram_only") == []
    assert [entry.row["type"] for entry in dialogue_store.iter_rows(desk.root, "chat")] == ["place_arrival"]
    assert desk.turns == [] and desk.owed() == {} and capture_unread_mail(desk.root, TELLER)["rows"]


@pytest.mark.parametrize("act", ["a_places_start", "a_note"])
def test_a_row_waits_for_a_busy_history_and_a_restart_in_between_loses_nothing(desk, monkeypatch, act):
    """What owes the row stays until the row is written, and nothing is shown before that."""
    from supervisor import worker_promotion

    events = published(desk, monkeypatch)
    if act == "a_places_start":
        ctx, _place = a_places_turn(desk)
        assert _start_task(ctx, "Write the report.", title="Weekly report", destination="place").startswith("Queued")
        monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "workspace_unusable")
    else:
        desk.work(TARGET, title="Moths")
        desk.work(TELLER, metadata=AGAIN)
        assert _tell_task(desk.teller(**AGAIN), TARGET, "The east case is ready.").startswith("Queued")
        desk.end(TARGET)
    desk.end(TELLER)

    waits = []

    def busy(*_args, **_facts):
        waits.append(store_access.bounded_wait(30))
        raise store.StoreBusy("held by another writer", reason="contention")

    def shown():
        return ([event["text"] for event in events if event.get("role") == "system"],
                [entry.row["text"] for entry in dialogue_store.iter_rows(desk.root, "chat") if entry.row["chat_id"] == 1])

    with monkeypatch.context() as patch:
        patch.setattr(dialogue_store, "append", busy)  # the store itself: its writer renames what it raises
        desk.catch_up()  # the refusal's own handler tries first
        desk.tick()
    assert shown() == ([], []) and len(desk.owed()) == 1
    assert waits and not any(waits), "the supervisor's loop never stands before a busy store"
    restarted(desk)
    desk.tick()
    desk.tick()
    live, kept = shown()
    assert len(live) == 1 and live == kept and desk.owed() == {} and len(letters(desk.mail(TELLER))) == 1


@pytest.mark.parametrize("talk", ["my_human", "returned", "an_agents_note", "a_place", "a_wake", "another_room"])
def test_only_my_humans_live_turn_in_that_room_hears_it_instead_of_a_new_one(desk, talk):
    """``returned``: a restart brought that turn back to its lane, and no carrier has taken it yet."""
    from ouroboros.task_carrier import LANE_CONVERSATION

    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Wait.")
    desk.end(TARGET)
    desk.end(TELLER)
    desk.work("talking", chat=2 if talk == "another_room" else 1, metadata={
        "a_place": {"presence": {"binding_id": "example-place"}},
        "a_wake": {"initiator": "consciousness", "work_kind": "consciousness"}}.get(talk, {
            "work_kind": "owner", "origin_message_ref": {"chat_id": 1, "client_message_id": "owner-words"}}))
    desk.running["talking"].update(lane=LANE_CONVERSATION)
    if talk == "an_agents_note":  # what that turn says never reaches a chat outside the app
        desk.running["talking"]["task"]["admission_author"] = {"author": {"kind": "agent", "label": "example"}}
    if talk == "returned":
        desk.pending.append({**desk.running.pop("talking")["task"], "_is_direct_chat": True,
                             "_execution_owner": {"kind": "direct", "lane": LANE_CONVERSATION}})
    desk.catch_up()
    heard = talk in {"my_human", "returned"}
    assert (len(letters(desk.mail("talking"))), len(desk.turns)) == ((1, 0) if heard else (0, 1)) and desk.owed() == {}


def test_a_helpers_refusal_answers_where_its_root_was_asked(desk):
    """A helper reads its own letters first, then its root does; with both over, the turn answers the Telegram chat the
    root's own turn answered, without the anchor of a message nobody is answering."""
    from ouroboros.chat_references import TURN_ADDRESS

    address = {"kind": "telegram", "host_address": "reply", "conversation_id": "42", "bot_id": "123"}
    project = create_project(desk.root, "moth-hall", name="Moth Hall")
    desk.work(TARGET)
    desk.work(TELLER, chat=project["chat_id"], project_id="moth-hall", metadata={
        "work_kind": "owner", TURN_ADDRESS: {**address, "exact_reply": {"owner_message_id": 55}}})
    bind_task_to_project(desk.root, TELLER, "moth-hall", project["chat_id"], origin={"absent": "system"})
    write_task_result(desk.root, "helper", "completed", chat_id=project["chat_id"], parent_task_id=TELLER, root_task_id=TELLER,
                      delegation_role="subagent", result="done", terminal_origin="model_final", metadata={"work_kind": "owner"},
                      outcome_axes={"execution": {"status": "ok"}})
    helper = desk.teller("helper", chat=project["chat_id"], work_kind="owner", parent_task_id=TELLER, root_task_id=TELLER)
    _tell_task(helper, TARGET, "While the root works.")
    _tell_task(helper, TARGET, "After it ended.")
    desk.end(TARGET)
    later = desk.lane.pop()
    desk.catch_up()
    [letter] = letters(desk.mail(TELLER))
    assert letter["text"].startswith("Note from helper to ") and desk.turns == [], "its root hears it, and whose it was"
    desk.end(TELLER)
    desk.lane.append(later)
    desk.catch_up()
    [(chat, text, metadata)] = desk.turns
    assert chat == project["chat_id"] and "After it ended." in text
    assert metadata["project_id"] == "moth-hall" and metadata[TURN_ADDRESS] == address


def test_a_paused_sender_keeps_its_letter(desk, monkeypatch):
    from ouroboros import work_reply

    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Wait.")
    desk.end(TARGET)
    monkeypatch.setattr(work_reply, "_state", lambda *_a, **_k: "paused")
    desk.catch_up()
    assert len(letters(desk.mail(TELLER))) == 1 and desk.turns == [] and desk.owed() == {}


@pytest.mark.parametrize("closed", ["repo_writer_gate_closed", "restart_pending"])
def test_a_closed_gate_is_waited_for(desk, monkeypatch, closed):
    from supervisor import worker_chat_lane

    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Wait.")
    desk.end(TARGET)
    desk.end(TELLER)
    gate = [closed]
    monkeypatch.setattr(worker_chat_lane, "wake_gate_refusal", lambda: gate[0])
    desk.catch_up()
    desk.tick()
    assert desk.turns == [] and len(desk.owed()) == 1 and not letters(desk.mail(TELLER)), "asked first, nothing refused aloud"
    gate[0] = ""
    desk.tick()
    desk.tick()
    assert len(desk.turns) == 1 and desk.owed() == {}


@pytest.mark.parametrize("case", ["own", "place", "stopped", "closed", "hidden", "a_calls_helper"])
def test_a_refusal_with_nobody_to_wake_stays_as_unread_mail(desk, monkeypatch, case):
    from ouroboros.task_custody import capture_unread_mail

    metadata = {"own": {"initiator": "consciousness", "work_kind": "consciousness"},
                "place": {"presence": {"binding_id": "example-place"}}}.get(case, {"work_kind": "owner"})
    chat = 0 if case == "hidden" else 1
    if case == "closed":
        chat = create_project(desk.root, "shut-room", name="Shut Room")["chat_id"]
    desk.work(TARGET)
    desk.work(TELLER, chat=chat, metadata=metadata)
    if case == "a_calls_helper":  # its own record names no call; its root's does
        desk.work("call", metadata={**metadata, "execution_transport": "realtime"})
        desk.end("call")
        monkeypatch.setattr("ouroboros.work_reply.letter_readers", lambda _ctx, tid: [(tid, "call")])
    if case == "closed":
        bind_task_to_project(desk.root, TELLER, "shut-room", chat, origin={"absent": "system"})
    ctx = desk.teller(chat=chat, **({} if case == "place" else metadata))
    _tell_task(ctx, TARGET, "Wait.")
    desk.end(TARGET)
    desk.end(TELLER, "cancelled" if case == "stopped" else "completed")
    if case == "closed":
        update_project(desk.root, "shut-room", closed={"at": "2031-05-04T10:00:00Z", "by": "test", "note": "done"})
    desk.catch_up()
    desk.tick()
    assert desk.turns == [] and desk.owed() == {}
    unread = capture_unread_mail(desk.root, TELLER)
    assert "was not delivered" in json.dumps(unread["rows"])


def test_a_refused_admission_of_the_turn_is_never_asked_again(desk):
    """The gates are open and the door still refuses: it has told my human so, so the letter stays as mail."""
    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Wait.")
    desk.end(TARGET)
    desk.end(TELLER)
    asked = []
    desk.ctx.handle_chat_direct = lambda *a, **k: asked.append(a)
    desk.catch_up()
    for _ in range(3):
        desk.tick()
    assert len(asked) == 1 and len(letters(desk.mail(TELLER))) == 1 and desk.owed() == {}


def test_a_gate_that_closes_under_the_turn_says_nothing_to_my_human_and_is_waited_for(desk, monkeypatch):
    """The door saves my human's own words for after the update and says so. This turn has none of theirs: the real
    door answers quietly, and the letter opens its turn once the gate is open again."""
    from ouroboros import server_restart

    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Wait.")
    desk.end(TARGET)
    desk.end(TELLER)
    opens, said = desk.ctx.handle_chat_direct, []
    monkeypatch.setattr(workers, "send_with_budget", lambda *a, **k: said.append(a))

    def closing(chat, text, image, **kwargs):  # the update takes the gate between the letter's look and the door's
        monkeypatch.setitem(server_restart._AGENT_RESTART, "status", "ready")
        return admit_owner_turn(chat, text, image, **kwargs)

    desk.ctx.handle_chat_direct = closing
    desk.catch_up()
    assert (said, desk.pending, len(desk.owed()), letters(desk.mail(TELLER))) == ([], [], 1, [])
    monkeypatch.delitem(server_restart._AGENT_RESTART, "status")
    desk.ctx.handle_chat_direct = opens
    desk.tick()
    assert len(desk.turns) == 1 and desk.owed() == {}


# --- 4. a busy store ----------------------------------------------------------------------------------------------


def test_a_busy_store_delays_the_letter_and_never_doubles_it(desk, monkeypatch):
    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Wait.")
    desk.end(TARGET)
    [event] = desk.lane
    busy, opened = [True], store.open_store

    def contended(root, *args, **kwargs):
        if busy[0] and store_access._WAIT_BUDGET.get() == 0:  # exactly what must not wait on the loop
            raise store.StoreBusy("test: another writer", reason="contention")
        return opened(root, *args, **kwargs)

    monkeypatch.setattr(store, "open_store", contended)
    desk.catch_up()
    desk.tick()
    assert not letters(desk.mail(TELLER)) and "letter" not in desk.owed()[event["relay_id"]], "nothing waited, nothing told"
    busy[0] = False
    desk.tick()
    desk.tick()
    assert len(letters(desk.mail(TELLER))) == 1 and desk.owed() == {}


@pytest.mark.parametrize("breaks", ["publication", "receipt"])
def test_what_fails_after_the_append_takes_no_landing_back(desk, monkeypatch, breaks):
    from ouroboros import owner_relay

    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Hello.")

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(*((owner_relay, "publish_relay") if breaks == "publication" else (steering, "_steer_receipt")), broken)
    desk.catch_up()
    desk.tick()
    assert len(desk.mail(TARGET)) == 1 and not letters(desk.mail(TELLER)) and desk.owed() == {}


def test_a_note_settled_before_never_gets_its_row_back(desk):
    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Hello.")
    [event] = desk.lane
    obligations.remove(desk.root, obligations.SENT_NOTES, event["relay_id"])
    desk.end(TARGET)
    desk.catch_up()
    desk.tick()
    assert desk.owed() == {} and not letters(desk.mail(TELLER)) and steering._owed(desk.ctx) == {}


def test_a_landed_notes_row_leaves_later_when_the_store_is_busy(desk, monkeypatch):
    desk.work(TARGET)
    desk.work(TELLER)
    monkeypatch.setattr(custody_owed, "_FACTS", {})
    _tell_task(desk.teller(), TARGET, "Hello.")
    with monkeypatch.context() as busy:
        busy.setattr(obligations, "remove", lambda *a: (_ for _ in ()).throw(store.StoreBusy("test", reason="contention")))
        desk.catch_up()
    assert len(desk.mail(TARGET)) == 1 and len(desk.owed()) == 1 and custody_owed.pending() == 1
    assert custody_owed.drain() == 0 and desk.owed() == {}


# --- 5. a restart -------------------------------------------------------------------------------------------------


def restarted(desk, **attributes):
    """The next process: a new bus, an empty memory, a later birth."""
    desk.lane.clear()
    desk.born()
    fresh = SimpleNamespace(**{key: value for key, value in vars(desk.ctx).items() if not key.startswith("_")}, **attributes)
    desk.ctx = fresh
    desk.tick = lambda: steering.return_letters(fresh)

    def catch_up():
        while desk.lane:
            event = desk.lane.pop(0)
            EVENT_HANDLERS[event["type"]](event, fresh)
    desk.catch_up = catch_up


def test_a_queued_note_survives_a_restart_and_lands_once_with_its_sending_time(desk):
    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Hello.")
    restarted(desk)
    desk.tick()
    [event] = desk.lane
    assert event["message"] == "Hello." and event["late"] is True
    desk.catch_up()
    desk.tick()
    [entry] = desk.mail(TARGET)
    assert entry["sent_at"] == event["ts"][11:16] and desk.owed() == {} and desk.lane == []
    messages = []
    reader = desk.teller(TARGET)
    _drain_incoming_messages(messages, stdqueue.Queue(), desk.root, TARGET, None, set(), owner_ctx=reader)
    assert f", sent {entry['sent_at']} UTC]\nHello." in messages[0]["content"]


@pytest.mark.parametrize("receipt", [True, False], ids=["with_its_receipt", "before_its_receipt"])
def test_a_note_that_landed_before_the_restart_is_neither_refused_nor_doubled(desk, monkeypatch, receipt):
    """Its receipt settles it, though the work has ended since; without one it is sent again and its mailbox keeps one."""
    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Hello.")
    with monkeypatch.context() as crash:  # the process ends after the append: its row is still there
        crash.setattr(steering, "_drop_row", lambda *a: None)
        if not receipt:
            crash.setattr(steering, "_steer_receipt", lambda *a, **k: {})
        desk.catch_up()
    assert len(desk.owed()) == 1 and len(desk.mail(TARGET)) == 1
    if receipt:
        desk.end(TARGET)
    restarted(desk)
    desk.tick()
    assert len(desk.lane) == (0 if receipt else 1)
    desk.catch_up()
    desk.tick()
    assert desk.owed() == {} and not letters(desk.mail(TELLER)) and (receipt or len(desk.mail(TARGET)) == 1)


def test_a_refusal_recorded_before_the_restart_becomes_its_letter_and_no_second_act(desk, monkeypatch):
    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Hello.")
    desk.end(TARGET)
    with monkeypatch.context() as crash:
        crash.setattr(steering, "_pay", lambda *a: None)
        desk.catch_up()
    restarted(desk)
    desk.tick()
    assert desk.lane == [] and desk.owed() == {}
    [letter] = letters(desk.mail(TELLER))
    assert "was not delivered: that task is no longer running" in letter["text"]


@pytest.mark.parametrize("claimed", [False, True], ids=["not_started", "held"])
def test_a_start_the_restart_cut_is_told_and_never_started(desk, claimed):
    desk.work(TELLER)
    _start_task(desk.teller(), "Draw the east case.", title="East case")
    [event] = desk.lane
    if claimed:
        claim_promotion_intent(desk.root, event)
    report = reconcile_promotion_intents(desk.root, protected=set())
    assert report["held" if claimed else "not_started"] == [event["task_id"]]
    restarted(desk)
    desk.tick()
    [letter] = letters(desk.mail(TELLER))
    tid = event["task_id"]
    assert letter["text"] == (
        f'The program cannot tell whether task {tid} "East case", sent by {TELLER}, started: it stopped in the middle of admitting it. '
        f"get_task_result('{tid}') shows what is recorded." if claimed else
        f'Task {tid} "East case", sent by {TELLER}, did not start: the program restarted before it was admitted. '
        f"Its whole assignment is kept: get_task_result('{tid}', authority_fields=['promotion_intent']).")
    assert desk.lane == [] and desk.pending == [] and desk.owed() == {}


@pytest.mark.parametrize("began", [False, True], ids=["never_claimed", "claimed"])
def test_a_start_its_handler_gave_up_is_settled_as_soon_as_the_store_allows(desk, monkeypatch, began):
    """Unclaimed, its record proves that it never began, so nobody sleeps on it until the next restart; claimed, only a
    restart may judge it, and says nothing more to a sender that was told."""
    from ouroboros import promotion_intent
    from ouroboros.model_sleep import wake_reason
    from ouroboros.tools.control_task_results import _get_task_result

    desk.work(TELLER)
    ctx = desk.teller()
    _start_task(ctx, "Draw the east case.", title="East case")
    tid, opened, busy = desk.lane[0]["task_id"], store.open_store, [True]

    def contended(root, *args, **kwargs):
        if busy[0] and store_access._WAIT_BUDGET.get() == 0:
            raise store.StoreBusy("another writer", reason="contention")
        return opened(root, *args, **kwargs)

    def claim(root, event):
        if began:
            claim_promotion_intent(root, event)
        raise store.StoreBusy("another writer", reason="contention")

    monkeypatch.setattr(store, "open_store", contended)
    monkeypatch.setattr(promotion_intent, "claim_promotion_intent", claim)
    desk.catch_up()
    desk.tick()
    assert not letters(desk.mail(TELLER)), "nothing waited on the loop, nothing was told"
    busy[0] = False
    desk.tick()
    desk.tick()
    [letter] = letters(desk.mail(TELLER))
    read = _get_task_result(ctx, tid)
    why = "the task record could not be saved: StoreBusy: another writer"
    assert desk.owed() == {}
    if began:
        assert f"started: its admission could not be confirmed: {why}. get_task_result(" in letter["text"], letter["text"]
        assert "elapsed time alone cannot prove this work was not started" in read and "queued since" not in read
        assert reconcile_promotion_intents(desk.root, protected=set())["held"] == [tid] and desk.owed() == {}, (
            "a later start holds it and tells nobody a second time")
        return
    assert f"did not start: {why}. Its whole assignment is kept" in letter["text"], letter["text"]
    assert f"Task {tid}: not_started." in read and '"objective": "Draw the east case."' in read
    kept = _get_task_result(ctx, tid, authority_fields=["promotion_intent"])  # the reader the letter names, no notice
    assert '"objective": "Draw the east case."' in kept and "not_started." not in kept, kept[:300]
    refused = _tell_task(ctx, tid, "Are you there?")
    assert refused.startswith(f"TELL_REJECTED: {tid}: target_not_started. Nothing was delivered."), "it never ran to finish"
    assert wake_reason(ctx, {"tasks": [tid]}, seen={letter["msg_id"]}), "a second wait on it ends at once"


def test_a_refused_start_whose_record_was_lost_is_told_did_not_start_and_retryable(desk, monkeypatch):
    """#6795 case 1: the bind refuses on a busy store and the refusal's own record cannot be saved either.
    The work never started: the sender is told the first cause — never the unsaved record's error — and the
    record settles as not_started with retry as soon as the letter is paid."""
    from ouroboros import projects_registry
    from ouroboros.tools.control_task_results import _get_task_result

    desk.work(TELLER)
    ctx = desk.teller()
    _start_task(ctx, "Draw the east case.", title="East case", project_name="Moth Hall")
    event = desk.lane.pop(0)
    tid = event["task_id"]

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("another writer", reason="contention")

    with monkeypatch.context() as contended:
        contended.setattr(projects_registry, "bind_task_to_project", busy)
        contended.setattr("supervisor.task_admission.write_task_result", busy)
        outcome = EVENT_HANDLERS[event["type"]](event, desk.ctx)

    assert (outcome["status"], outcome["reason"]) == ("needs_manual_target", "project_binding_failed")
    assert outcome["detail"] == "StoreBusy: another writer" and outcome.get("never_admitted") is True
    assert desk.pending == [], "a refused start never reaches the queue"
    [letter] = letters(desk.mail(TELLER))
    assert "did not start: the project could not be set up: StoreBusy: another writer" in letter["text"], letter["text"]
    assert "cannot tell" not in letter["text"] and "promotion_persistence_failed" not in letter["text"]
    stored = load_task_result(desk.root, tid)
    assert stored["status"] == "failed" and stored["reason_code"] == "promotion_not_started"
    assert stored["promotion_admission"]["status"] == "not_started"
    assert stored["promotion_admission"]["retry_available"] is True
    read = _get_task_result(ctx, tid)
    assert "not_started" in read and "An explicit retry is available" in read, read
    assert desk.owed() == {}, "the letter is told once and nothing stays owed"


def test_a_queued_start_whose_confirmation_was_lost_is_not_told_it_did_not_start(desk, monkeypatch):
    """#6795 case 2: the work is queued and its snapshot persisted; only the scheduled confirmation row was
    lost to the busy store. The sender is owed no "did not start" letter, the work stays queued, and the
    confirmation row is owed again beside the queue so the record catches up to what runs."""
    desk.work(TELLER)
    _start_task(desk.teller(), "Draw the east case.", title="East case")
    event = desk.lane.pop(0)
    tid = event["task_id"]

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("another writer", reason="contention")

    with monkeypatch.context() as contended:
        contended.setattr("supervisor.events_project_routing.write_task_result", busy)
        outcome = EVENT_HANDLERS[event["type"]](event, desk.ctx)

    assert (outcome["status"], outcome["reason"], outcome.get("queued")) == (
        "unconfirmed", "promotion_persistence_failed", True)
    assert [row["id"] for row in desk.pending] == [tid], "the work is queued and waiting to run"
    desk.tick()
    assert letters(desk.mail(TELLER)) == [] and desk.owed() == {}, "no did-not-start letter for queued work"
    assert load_task_result(desk.root, tid)["status"] == "requested", "the lost row is not forged back yet"
    custody_owed.drain()
    stored = load_task_result(desk.root, tid, strict=True)
    assert stored["status"] == "scheduled" and stored["promotion_admission"]["status"] == "scheduled"
    assert stored["promotion_admission"]["routing_token"] == event["routing_token"]
    assert [row["id"] for row in desk.pending] == [tid], "the catch-up writes the record, never the queue"
    desk.tick()
    assert letters(desk.mail(TELLER)) == [] and desk.owed() == {}


def test_the_mark_that_an_unknown_start_was_told_is_saved_with_its_letter(desk):
    """The process may end right after that mark, before the letter's own turn: the next one hands over what is saved."""
    desk.work(TELLER)
    _start_task(desk.teller(), "Draw the east case.", title="East case")
    [event] = desk.lane
    claim_promotion_intent(desk.root, event)
    reconcile_promotion_intents(desk.root, protected=set(), given_up=(
        event["task_id"], event["routing_token"], "unknown", "promotion_persistence_failed", "OSError: disk"))
    assert "its admission could not be confirmed: " in desk.owed()[event["routing_token"]]["letter"]
    restarted(desk)
    assert reconcile_promotion_intents(desk.root, protected=set())["held"] == [event["task_id"]]
    desk.tick()
    [letter] = letters(desk.mail(TELLER))
    assert letter["text"].endswith("shows what is recorded.") and "OSError: disk" in letter["text"] and desk.owed() == {}


def test_a_start_refused_after_its_claim_is_settled_at_once_and_told_once(desk, monkeypatch):
    """The supervisor could not read the record it had just claimed, so it refused the start and left the row as it was."""
    from ouroboros.tools.control_task_results import _get_task_result
    from supervisor import worker_promotion

    desk.work(TELLER)
    ctx = desk.teller()
    _start_task(ctx, "Draw the east case.", title="East case")
    tid = desk.lane[0]["task_id"]
    monkeypatch.setattr(worker_promotion, "_promote_duplicate_reason", lambda *a, **k: "task_id_lookup_failed")
    desk.catch_up()
    [letter] = letters(desk.mail(TELLER))
    assert "did not start: the task record could not be read" in letter["text"], letter["text"]
    assert load_task_result(desk.root, tid)["promotion_admission"]["status"] == "not_started"
    assert f"Task {tid}: not_started." in _get_task_result(ctx, tid)
    assert reconcile_promotion_intents(desk.root, protected=set()) == {"not_started": [], "held": []} and desk.owed() == {}


def test_after_a_panic_nothing_is_sent_again_and_no_turn_opens(desk, monkeypatch):
    from ouroboros import installation_stop

    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Hello.")
    desk.end(TELLER)
    restarted(desk)
    with monkeypatch.context() as panic:
        panic.setattr(installation_stop, "held_input", lambda _root: {"received": "example"})
        panic.setattr("ouroboros.owner_mailbox.write_task_message", lambda *_a, **_k: False)  # a busy mail lock
        desk.tick()
    assert desk.lane == [] and [row["quiet"] for row in desk.owed().values()] == [True], "kept, and kept quiet"
    restarted(desk)  # an ordinary start later: the letter written after the Panic still wakes nobody
    desk.tick()
    desk.tick()
    assert desk.lane == [] and desk.turns == [] and not desk.mail(TARGET) and desk.owed() == {}
    [letter] = letters(desk.mail(TELLER))
    assert "was not delivered: a Panic stopped the program before it was delivered." in letter["text"]


def test_the_first_tick_judges_only_the_last_processes_acts_and_no_bad_row_stops_it(desk, monkeypatch):
    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Before.")
    [before] = desk.lane
    desk.end(TARGET)
    with monkeypatch.context() as crash:  # refused, its receipt without a reason, and the process ends before the letter
        crash.setattr(steering, "_pay", lambda *a: None)
        crash.setattr(steering, "_deliver_steer", lambda evt, ctx: steering._steer_receipt(
            ctx, evt, TARGET, target_label="", status="needs_manual_target") and ("refused", ""))
        desk.catch_up()
    restarted(desk)
    obligations.add(desk.root, obligations.SENT_NOTES, "unreadable", {"event": {
        "type": "steer_task", "relay_id": "unreadable", "chat_id": "no number", "ts": before["ts"], "message": "?"}})
    desk.work("still-here")
    _tell_task(desk.teller(), "still-here", "After.")
    desk.tick()
    assert [event["message"] for event in desk.lane] == ["After."], "sent by this process: on its bus once"
    [letter] = letters(desk.mail(TELLER))
    assert 'was not delivered: delivery was refused. It said: "Before."' in letter["text"], "no Panic, so none is blamed"
    desk.catch_up()
    assert [row["text"] for row in desk.mail("still-here")] == ["After."] and list(desk.owed()) == ["unreadable"]


# --- 6. the door ---------------------------------------------------------------------------------------------------


def test_the_door_refuses_only_what_the_targets_own_record_already_says(desk, monkeypatch):
    desk.work(TELLER)
    ctx = desk.teller()
    desk.work("ended", title="Old case")
    desk.end("ended")
    write_task_result(desk.root, "helper", "running", delegation_role="subagent", parent_task_id=TARGET, root_task_id=TARGET)
    refused = _tell_task(ctx, "ended", "Hello.")
    assert refused.startswith("TELL_REJECTED: ended: target_finished. Nothing was delivered. Recorded about it:"), refused
    assert "TELL_REJECTED: helper: subagent_target. Nothing was delivered." in _tell_task(ctx, "helper", "Hello.")
    assert ctx._active_builtin_tool_result.meta["operation_outcome"] == "completed_no_effect"
    assert desk.lane == [] and desk.owed() == {}

    def unreadable(*_args, **_kwargs):
        raise store.StoreBusy("test: another writer", reason="contention")

    with monkeypatch.context() as busy:
        busy.setattr("ouroboros.task_results.load_task_result", unreadable)
        assert _tell_task(ctx, "ended", "Hello.").startswith("Queued for delivery to ended;")
    assert _tell_task(ctx, "never-heard-of", "Hello.").startswith("Queued for delivery to never-heard-of;"), "absent is no refusal here"
    desk.catch_up()
    old, absent = (row["text"] for row in letters(desk.mail(TELLER)))  # the supervisor judges both when they arrive
    assert 'to "Old case" (ended), sent' in old and "that task is no longer running." in old and "get_task_result('ended')" in old
    assert "to never-heard-of, sent" in absent and "was not delivered: no work with this id is recorded." in absent
    assert "get_task_result" not in absent, "nothing is recorded there to read"


def test_a_refused_note_of_the_turn_leaves_one_receipt_and_none_on_the_owners_message(desk):
    desk.work(TELLER)
    ctx = desk.teller(origin_message_ref={"chat_id": 1, "client_message_id": "owner-message"})
    assert _tell_task(ctx, "never-heard-of", "Hello.").startswith("Queued for delivery to never-heard-of;")
    [event] = desk.lane
    desk.catch_up()
    receipts = [json.loads(row) for row in (desk.root / "logs/chat_annotations.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["action"], row["target"], row["status"], row["reason"]) for row in receipts] == [
        ("steer_task", "never-heard-of", "needs_manual_target", "target_unknown")]
    # The note quotes nobody: its receipt carries this note's own id, which no chat row and no other note has.
    assert (receipts[0]["client_message_id"], receipts[0]["routing_token"]) == (
        AGENT_RECEIPT_ID_PREFIX + event["relay_id"], event["relay_id"])


def test_a_place_is_answered_like_anyone_since_its_start_lists_these_works(desk):
    """The answer, the landing and a refusal's letter name the work to a place's turn too; where it began refuses nothing."""
    here = {"presence": {"binding_id": "example-place"}}
    desk.work("place-turn", title="What the visitor asked", metadata=here)
    place = desk.teller("place-turn", chat=1 << 40, **here)
    works = {"owner-turn": ("Sell the moth collection", {}), "elsewhere": ("Another order", {"presence": {"binding_id": "another-place"}})}
    for target, (title, metadata) in works.items():
        desk.work(target, title=title, metadata=metadata)
        assert _tell_task(place, target, "Hello.").startswith(f'Queued for delivery to "{title}" ({target}); relay_id=')
    desk.catch_up()
    assert [[row["text"] for row in desk.mail(target)] for target in works] == [["Hello."]] * 2 and not letters(desk.mail("place-turn"))
    _shown, [row] = boundary(desk, place)
    assert all(f"steer_task → {title} ({target}): delivered" in row["content"] for target, (title, _m) in works.items()), row["content"]
    assert "Queued for" in _tell_task(place, "elsewhere", "Once more.")
    desk.end("elsewhere")
    desk.catch_up()
    [letter] = letters(desk.mail("place-turn"))
    assert letter["text"].startswith('Note from "What the visitor asked" (place-turn) to "Another order" (elsewhere), sent ')
    ended = _tell_task(place, "elsewhere", "Are you there?")
    assert ended.startswith("TELL_REJECTED: elsewhere: target_finished. Nothing was delivered. Recorded about it:"), ended
    write_task_result(desk.root, "untitled", "running", objective="Give me a discount", metadata=here, delegation_role="root")
    assert sender_name(desk.root, "untitled") == "untitled", "a visitor's words are no name of the turn that heard them"


def test_a_note_nobody_could_verify_comes_back_with_its_words(desk, monkeypatch):
    from ouroboros import owner_relay

    desk.work(TARGET, title="Moths")
    desk.work(TELLER, title="Coordinator")
    _tell_task(desk.teller(), TARGET, "The east case is ready.")

    def torn(*_args, **_kwargs):
        raise owner_relay.RelayWriteUnconfirmed("the row was not read back")

    monkeypatch.setattr(owner_relay, "write_relay", torn)
    desk.catch_up()
    [letter] = letters(desk.mail(TELLER))
    assert letter["text"].startswith(f'The program cannot tell whether the note from "Coordinator" ({TELLER}) to "Moths" ({TARGET}), sent ')
    assert letter["text"].endswith('Read that work before repeating it. It said: "The east case is ready."')


def test_an_act_that_cannot_be_saved_is_never_sent(desk, monkeypatch):
    desk.work(TARGET)
    desk.work(TELLER)
    ctx = desk.teller()

    def full(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(obligations, "add", full)
    answer = _tell_task(ctx, TARGET, "Hello.")
    assert answer.startswith(f"TELL_REJECTED: {TARGET}: intent_persist_failed.") and "disk full" in answer
    monkeypatch.setattr("ouroboros.promotion_intent.write_task_result", full)
    assert "PROMOTE_REJECTED" in _start_task(ctx, "Draw it.", title="East case")
    assert desk.lane == [] and ctx.unconfirmed_routing_acts == []


# --- 7. a start still being prepared --------------------------------------------------------------------------------


def cloning(desk, monkeypatch, ctx):
    """A start whose source is still being cloned: its id, and the event the clone's own thread was given."""
    from supervisor import events_project_routing as routing

    _start_task(ctx, "Draw it.", title="East case", source="https://example.invalid/cases.git")
    tid, clones = desk.lane[0]["task_id"], []
    monkeypatch.setattr(routing, "threading", SimpleNamespace(  # the clone runs off the loop, for as long as it takes
        Thread=lambda *, args, **_k: SimpleNamespace(start=lambda: clones.append(args[0]))))
    desk.catch_up()
    return tid, clones.pop()


def test_a_note_to_a_start_still_being_prepared_comes_back_at_once(desk, monkeypatch):
    """Nobody knows yet which drive that start will read its mail from: the note is not parked, its sender sends it again."""
    desk.work(TELLER)
    ctx = desk.teller()
    tid, _event = cloning(desk, monkeypatch, ctx)
    _tell_task(ctx, tid, "First.")
    desk.catch_up()
    [letter] = letters(desk.mail(TELLER))
    assert 'was not delivered: its start is not confirmed yet. It said: "First."' in letter["text"], letter["text"]
    assert not desk.mail(tid) and desk.owed() == {}


@pytest.mark.parametrize("lost", [False, True], ids=["refused", "continuation_lost"])
def test_a_start_whose_source_failed_is_told_once_and_keeps_its_assignment(desk, monkeypatch, lost):
    from ouroboros.tools.control_task_results import _get_task_result
    from supervisor import events_project_routing as routing

    desk.work(TELLER)
    ctx = desk.teller()
    tid, event = cloning(desk, monkeypatch, ctx)
    if lost:  # the clone's own thread cannot publish its continuation: the loop's next tick tells the sender
        monkeypatch.setattr("ouroboros.promotion_source.resolve_promote_source", lambda *a, **k: ("", "", "", "", False))
        with monkeypatch.context() as gone:
            gone.setattr(workers, "get_event_q", lambda *_a, **_k: SimpleNamespace(put=lambda _evt: 1 / 0))
            routing._prepare_promote_source_off_loop(event, desk.ctx)
        assert not letters(desk.mail(TELLER)), "that thread only fills memory"
    else:
        desk.lane.append({**event, "_source_prepared": True, "_source_error": "no such branch."})
        desk.catch_up()
    desk.tick()
    desk.tick()
    [letter] = letters(desk.mail(TELLER))
    assert desk.owed() == {}
    if lost:
        assert letter["text"] == (
            f'The program cannot tell whether task {tid} "East case", sent by {TELLER}, started: its admission could not be '
            "confirmed: the source hand-off could not be published: ZeroDivisionError: division by zero. "
            f"get_task_result('{tid}') shows what is recorded."), "the program never stopped, so it does not say so"
        return
    assert letter["text"] == (
        f'Task {tid} "East case", sent by {TELLER}, did not start: the project folder could not be attached: no such branch. '
        f"Its whole assignment is kept: get_task_result('{tid}', authority_fields=['promotion_intent']).")
    assert '"objective": "Draw it."' in _get_task_result(ctx, tid, authority_fields=["promotion_intent"]), "the named reader"
    ordinary = _get_task_result(ctx, tid)
    assert "[SUBTASK_OUTCOME]" in ordinary and "project_source_error" in ordinary, "a refused start is an ordinary result"


# --- 8. a reply about it, and a place's deferred work --------------------------------------------------------------


def test_a_queued_act_is_a_work_this_owner_turn_may_reply_about(desk):
    from ouroboros.tools.control_runtime import completion_request

    row = {"chat_id": 1, "direction": "in", "ts": "2031-05-04T10:00:00Z", "text": "Start it.", "source": "web",
           "client_message_id": "owner-words"}
    from ouroboros.owner_relay import owner_row_source

    dialogue_store.append(desk.root, "chat", row)
    desk.work(TARGET)
    desk.work(TELLER)
    ctx = desk.teller(origin_message_ref=owner_row_source(row)[0], client_message_id="owner-words")
    told = _tell_task(ctx, TARGET, "Hello.")
    started = _start_task(ctx, "Draw it.", title="East case")
    tid = desk.lane[1]["task_id"]
    assert told.endswith(f"For a reply about this queued note, use finish_task(about_work={TARGET!r}, …) so Replies address it.")
    assert started.endswith(f"use finish_task(about_work={tid!r}, …) so Replies address it.")
    for work in (TARGET, tid):
        request, error = completion_request(ctx, {"action": "finish", "answer": "Sent.", "about_work": work})
        assert not error and request["about_work_task_id"] == work
    assert "about_work" in completion_request(ctx, {"action": "finish", "answer": "x", "about_work": "never-sent"})[1]


@pytest.mark.parametrize("act", ["note", "start", "start_the_boot_settled", "start_an_older_boot_settled"])
def test_an_act_in_a_wait_saved_before_letters_tells_its_refusal_once(desk, act):
    """The version that saved the wait wrote no letter for it, so the resumed turn reads the recorded refusal itself."""
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.project_dialogue import append_chat_annotation

    desk.work(TELLER)
    note = act == "note"
    asked = desk.teller()
    asked.unconfirmed_routing_acts = [{"action": "steer_task" if note else "promote_chat_to_task", "target": TARGET,
                                       "client_message_id": "agent-steer:old" if note else "", "routing_token": "old"}]
    state = json.loads(json.dumps(continuation_state(asked, [], {}, {}, 1, [], set())))
    state["confirmed_reply_works"] = []  # that version always wrote it
    if note:
        assert append_chat_annotation(desk.root, "agent-steer:old", source_chat_id=1, action="steer_task", target=TARGET,
                                      target_label="Moths", status="needs_manual_target", reason="target_finished",
                                      routing_token="old")
    elif act == "start":
        write_task_result(desk.root, TARGET, "failed", promotion_admission={
            "status": "rejected", "routing_token": "old", "reason": "worker_pool_unavailable"})
    else:
        prepare_promotion_intent(desk.root, {"type": "promote_chat_to_task", "task_id": TARGET, "routing_token": "old",
                                             "objective": "Draw it.", "objective_author": {"task_id": TELLER}})
        assert reconcile_promotion_intents(desk.root, protected=set())["not_started"] == [TARGET]
        if act == "start_an_older_boot_settled":  # it gave the same verdict and wrote nobody
            admission = {key: value for key, value in load_task_result(desk.root, TARGET)["promotion_admission"].items()
                         if key != "letter"}
            write_task_result(desk.root, TARGET, "failed", promotion_admission=admission)
            obligations.remove(desk.root, obligations.SENT_NOTES, "old")
    resumed = desk.teller()
    restore_continuation_state(SimpleNamespace(_ctx=resumed), state, [], {}, {}, set())
    shown, messages = boundary(desk, resumed)
    desk.tick()
    if act == "start_the_boot_settled":
        assert not shown and len(letters(desk.mail(TELLER))) == 1, "its letter alone tells it"
        return
    named, outcome = {"note": (f"Moths ({TARGET})", "needs_manual_target (target_finished)"),
                      "start": (TARGET, "rejected (worker_pool_unavailable)")}.get(act, (TARGET, "not_started"))
    assert shown and f"→ {named}: {outcome}" in messages[0]["content"], messages
    assert boundary(desk, resumed, messages)[0] is False and not letters(desk.mail(TELLER))


def test_a_places_queued_start_is_its_deferred_work_until_it_is_refused(desk):
    from ouroboros.presence_continuation import _handoff_ref

    ctx = desk.teller()
    evt = {"type": "promote_chat_to_task", "task_id": "started", "routing_token": "token", "objective": "Draw it."}
    prepare_promotion_intent(desk.root, evt)
    ctx._swarm_handoff_attempt = {"task_id": "started", "routing_token": "token", "status": "queued"}
    assert _handoff_ref(ctx) == "started"
    write_task_result(desk.root, "started", "failed", promotion_admission={
        "status": "rejected", "routing_token": "token", "reason": "worker_pool_unavailable"})
    assert _handoff_ref(ctx) == ""


@pytest.mark.parametrize("held", [False, True], ids=["still_prepared", "held_by_the_boot"])
def test_a_connector_waits_for_a_start_only_while_somebody_prepares_it(desk, held):
    """A restart cut its admission: nobody will change that record, so the poll ends as an unknown outcome."""
    from ouroboros.presence_context import _previous_turn_line
    from ouroboros.presence_recovery import retained_work_view
    from ouroboros.presence_runner import _write_previous_turn, current_previous_turn

    event = {"type": "promote_chat_to_task", "task_id": TARGET, "routing_token": "start", "objective": "Study.",
             "presence": {"binding_id": "example-place"}}
    prepare_promotion_intent(desk.root, event)
    claim_promotion_intent(desk.root, event)
    if held:
        assert reconcile_promotion_intents(desk.root, protected=set())["held"] == [TARGET]
    code, view = retained_work_view(load_task_result(desk.root, TARGET), TARGET, desk.root)
    _write_previous_turn(desk.root, "conversation", "turn", outcome="deferred", message="I will look.", sends=[],
                         work_ref=TARGET, finished_at="2031-05-04T10:00:00+00:00", delivery="unknown")
    line = _previous_turn_line(current_previous_turn(desk.root, "conversation")[0])
    if not held:
        assert (code, view["status"]) == (202, "pending") and f"Work continues as task {TARGET}" in line
        return
    assert (code, view["status"], view["outcome"], view["text"], view["output_ref"]) == (200, "failed", "silent", "", "")
    assert (view["code"], view["reason_code"]) == ("presence_attempt_outcome_unknown", "promotion_admission_unknown")
    assert f"Whether its deferred work (task {TARGET}) started is unknown" in line and "Work continues" not in line
    assert desk.lane == [] and desk.pending == [], "and nothing is sent again"


# --- 9. the tool's own claim ----------------------------------------------------------------------------------------


def test_a_returned_call_holds_nothing_for_an_act_that_is_only_queued(desk):
    from ouroboros.tool_custody import claim_still_owns_effect

    receipts = [{"type": "promote_chat_to_task", "routing_token": "start", "task_id": "started", "client_message_id": ""},
                {"type": "steer_task", "routing_token": "note", "client_message_id": "agent-steer:note", "task_id": ""}]
    move = {"type": "ensure_project_scope", "routing_token": "move", "client_message_id": "agent-steer:move", "task_id": TELLER}
    assert claim_still_owns_effect(desk.root, {"state": "returned", "control_receipts": receipts}) is False
    for one in receipts:  # a call whose owner died never answered: each act it may have sent is still looked up
        assert claim_still_owns_effect(desk.root, {"state": "owner_dead", "control_receipts": [one]}) is True
    assert claim_still_owns_effect(desk.root, {"state": "returned", "control_receipts": [move]}) is True
    assert claim_still_owns_effect(desk.root, {"state": "returned", "host_unconfirmed": "x", "control_receipts": []}) is True
