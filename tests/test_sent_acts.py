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
from ouroboros.projects_registry import bind_task_to_project, create_project, update_project
from ouroboros.promotion_intent import claim_promotion_intent, prepare_promotion_intent, reconcile_promotion_intents
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.control_relay import _tell_task
from ouroboros.tools.control_routing import _start_task
from ouroboros.tools.tool_context import ToolContext
from supervisor import queue, steering, workers
from supervisor.events import EVENT_HANDLERS
from tests._shared import write_queue_document
from tests.test_swarm_host_admission import host  # noqa: F401 -- the real queue, pool and admission of one supervisor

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

    return SimpleNamespace(root=host.root, ctx=host.ctx, running=host.running, pending=host.pending, lane=lane, turns=turns,
                           catch_up=catch_up, work=work, end=end, teller=teller, owed=owed, mail=mail,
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
    reads = []
    monkeypatch.setattr(routing_wait, "recorded_act_receipt",
                        lambda *a, _read=routing_wait.recorded_act_receipt: reads.append(a) or _read(*a))

    answer = _tell_task(ctx, TARGET, "The east case is ready.")

    [event] = desk.lane
    assert answer == (f'Queued for "Catalogue the moths" ({TARGET}), not delivered yet; relay_id={event["relay_id"]}. '
                      "If it is refused, that comes back: here while this work runs, then in its room. "
                      "Nothing to check or send again.")
    assert reads == [] and ctx._active_builtin_tool_result is None, "no look at the lane, and no error"
    assert desk.owed() == {event["relay_id"]: {"event": event}}, "saved whole before it was sent"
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
    assert answer.startswith(f'Queued: separate task {tid} "East case" for new project \'Moth Hall\', not started yet; '
                             "its whole assignment is saved."), answer
    assert "here while this work runs, then in its room" in answer and "Not confirmed" not in answer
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
    assert letter["text"].startswith(f'Note to "Catalogue the moths" ({TARGET}), sent ')
    assert "UTC, was not delivered: that task is no longer running." in letter["text"]
    assert 'Recorded about it: "Catalogue the moths" in Main' in letter["text"]
    assert letter["text"].endswith('It said: "The east case is ready."')
    assert desk.owed() == {} and desk.turns == [] and not desk.mail(TARGET)
    for _ in range(3):
        desk.tick()
    assert len(letters(desk.mail(TELLER))) == 1, "one letter, whatever the ticks"
    assert boundary(desk, ctx) == (False, []), "the letter tells a refusal, never the receipts row"

    messages = []
    controls = _drain_incoming_messages(messages, stdqueue.Queue(), desk.root, TELLER, None, set(), owner_ctx=ctx)
    assert controls["agent_note"] is True, "a final answer waits one round for it"
    assert messages[0]["content"].startswith("[System task message]\nNote to ")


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
    assert list(desk.owed().values())[0]["letter"].startswith("Note to "), "meanwhile the letter is kept, not the event"

    past.clear()
    desk.tick()
    desk.tick()
    [(where, text, metadata)] = desk.turns
    token = metadata.pop("act_refused")
    assert where == chat and metadata == {"work_kind": "owner", **({"project_id": "moth-hall"} if project else {})}
    heading, letter = text.split("\n", 1)
    assert heading == "[From the program that runs me, not from my human]" and letter.startswith('Note to "Moths"')
    assert desk.owed() == {} and token and not letters(desk.mail(TELLER))

    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.tools.control_runtime import completion_request

    opened = desk.teller("opened", chat=chat, **metadata, act_refused=token)
    opened.is_direct_chat = True
    assert run_origin({"metadata": opened.task_metadata})["owner_ingress"] is False, "never my human's words"
    assert completion_request(opened, {"action": "finish", "silent": True})[1] == "", "it owes nobody words"


def test_a_live_turn_in_that_room_hears_it_instead_of_a_second_one(desk):
    from ouroboros.task_carrier import LANE_CONVERSATION

    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Wait.")
    desk.end(TARGET)
    desk.end(TELLER)
    desk.work("talking")
    desk.running["talking"].update(lane=LANE_CONVERSATION)
    desk.catch_up()
    assert len(letters(desk.mail("talking"))) == 1 and desk.turns == [] and desk.owed() == {}


@pytest.mark.parametrize("case", ["own", "place", "stopped", "closed", "hidden"])
def test_a_refusal_with_nobody_to_wake_stays_as_unread_mail(desk, case):
    from ouroboros.task_custody import capture_unread_mail

    metadata = {"own": {"initiator": "consciousness", "work_kind": "consciousness"},
                "place": {"presence": {"binding_id": "example-place"}}}.get(case, {"work_kind": "owner"})
    chat = 0 if case == "hidden" else 1
    if case == "closed":
        chat = create_project(desk.root, "shut-room", name="Shut Room")["chat_id"]
    desk.work(TARGET)
    desk.work(TELLER, chat=chat, metadata=metadata)
    if case == "closed":
        bind_task_to_project(desk.root, TELLER, "shut-room", chat, origin={"absent": "system"})
    ctx = desk.teller(chat=chat, **({} if case == "place" else metadata))
    answer = _tell_task(ctx, TARGET, "Wait.")
    if case in {"own", "hidden"}:
        assert "after that it stays in this work's result" in answer, "promised only as far as it is true"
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
    """The next generation: a new bus, an empty memory."""
    desk.lane.clear()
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


@pytest.mark.parametrize("proof", ["receipt", "mailbox"])
def test_a_note_that_landed_before_the_restart_is_never_told_as_refused(desk, monkeypatch, proof):
    desk.work(TARGET)
    desk.work(TELLER)
    _tell_task(desk.teller(), TARGET, "Hello.")
    with monkeypatch.context() as crash:  # the process ends after the append: its row is still there
        crash.setattr(steering, "_drop_row", lambda *a: None)
        if proof == "mailbox":
            crash.setattr(steering, "_steer_receipt", lambda *a, **k: {})
        desk.catch_up()
    assert len(desk.owed()) == 1
    desk.end(TARGET)
    restarted(desk)
    desk.tick()
    assert desk.lane == [] and desk.owed() == {} and not letters(desk.mail(TELLER))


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
        f'The program cannot tell whether task {tid} "East case" started: it stopped in the middle of admitting it. '
        f"get_task_result('{tid}') shows what is recorded." if claimed else
        f'Task {tid} "East case" did not start: the program restarted before it was admitted. Nothing of it runs. '
        f"Its whole assignment is kept: get_task_result('{tid}').")
    assert desk.lane == [] and desk.pending == [] and desk.owed() == {}


def test_after_a_panic_nothing_is_sent_again_and_no_turn_opens(desk, monkeypatch):
    from ouroboros import installation_stop

    desk.work(TARGET)
    desk.work(TELLER, metadata={"work_kind": "owner"})
    _tell_task(desk.teller(work_kind="owner"), TARGET, "Hello.")
    desk.end(TELLER)
    restarted(desk)
    monkeypatch.setattr(installation_stop, "held_input", lambda _root: {"received": "example"})
    desk.tick()
    desk.tick()
    assert desk.lane == [] and desk.turns == [] and not desk.mail(TARGET)
    [letter] = letters(desk.mail(TELLER))
    assert "was not delivered: a Panic stopped the program before it was delivered." in letter["text"]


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
    place = desk.teller("place-turn", presence={"binding_id": "example-place"})
    desk.work(TARGET)
    write_queue_document(desk.root / "state" / "queue_snapshot.json",
                         {"running": [{"id": TARGET, "task": desk.running[TARGET]["task"]}], "pending": []})
    assert "presence_work_not_related" in _tell_task(place, TARGET, "Hello.")
    assert desk.lane == [] and desk.owed() == {}

    def unreadable(*_args, **_kwargs):
        raise store.StoreBusy("test: another writer", reason="contention")

    with monkeypatch.context() as busy:
        busy.setattr("ouroboros.task_results.load_task_result", unreadable)
        assert _tell_task(ctx, "ended", "Hello.").startswith("Queued for ended,")
    assert _tell_task(ctx, "never-heard-of", "Hello.").startswith("Queued for never-heard-of,"), "absent is no refusal here"
    desk.catch_up()
    assert len(letters(desk.mail(TELLER))) == 2, "the supervisor judges both when they arrive"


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


@pytest.mark.parametrize("outcome", ["admitted", "refused", "unconfirmed", "lost"])
def test_notes_to_a_start_still_being_prepared_wait_for_its_real_mailbox(desk, monkeypatch, outcome):
    """A cloned source forks the new work's drive, so its mail is read there: the notes wait for the admission, then go
    out in order before it is dispatched, or come back when it is refused or nobody can tell, never waiting again."""
    from supervisor import events_project_routing as routing

    desk.work(TELLER)
    ctx = desk.teller()
    _start_task(ctx, "Draw it.", title="East case", source="https://example.invalid/cases.git")
    tid, clones = desk.lane[0]["task_id"], []
    monkeypatch.setattr(routing, "threading", SimpleNamespace(  # the clone runs off the loop, for as long as it takes
        Thread=lambda *, args, **_k: SimpleNamespace(start=lambda: clones.append(args[0]))))
    desk.catch_up()
    assert _tell_task(ctx, tid, "First.").startswith(f'Queued for "East case" ({tid}), not delivered yet')
    _tell_task(ctx, tid, "Second.")
    desk.catch_up()
    assert not desk.mail(tid) and len(desk.owed()) == 2 and not letters(desk.mail(TELLER)), "neither delivered nor refused"
    desk.tick()
    assert len(desk.owed()) == 2

    drive = desk.root / "state" / "headless_tasks" / tid / "data"
    drive.mkdir(parents=True)

    def admit(event, _ctx):
        if outcome == "unconfirmed":
            raise OSError("the queue could not be read back")
        if outcome == "refused":
            return {"status": "needs_manual_target", "reason": "project_source_error", "detail": "no such branch.",
                    "task_id": tid, "never_admitted": True}
        desk.pending.append({"id": tid, "root_task_id": tid, "chat_id": 1, "drive_root": str(drive), "title": "East case"})
        return {"status": "scheduled", "task_id": tid}

    monkeypatch.setattr(workers, "promote_chat_to_task", admit)
    if outcome == "lost":  # the clone's own thread cannot publish its continuation: the loop's next tick settles it
        monkeypatch.setattr("ouroboros.promotion_source.resolve_promote_source", lambda *a, **k: ("", "", "", "", False))
        with monkeypatch.context() as gone:
            gone.setattr(workers, "get_event_q", lambda *_a, **_k: SimpleNamespace(put=lambda _evt: 1 / 0))
            routing._prepare_promote_source_off_loop(clones.pop(), desk.ctx)
        assert len(desk.owed()) == 2 and not letters(desk.mail(TELLER)), "that thread only fills memory"
        desk.tick()
    else:
        desk.lane.append({**clones.pop(), "_source_prepared": True})
        desk.catch_up()
    assert desk.owed() == {}
    if outcome == "admitted":
        assert [row["text"] for row in drain_owner_entries(drive, tid)] == ["First.", "Second."]
        assert not desk.mail(tid) and not letters(desk.mail(TELLER))
        return
    told = [row["text"] for row in letters(desk.mail(TELLER))]
    cause = "that task did not start" if outcome == "refused" else "its start is not confirmed"
    assert len(told) == 3 and all(f"was not delivered: {cause}. It said:" in text for text in told[:2]), told
    if outcome != "refused":
        assert told[2].startswith(f'The program cannot tell whether task {tid} "East case" started')
        return
    assert told[2] == (f'Task {tid} "East case" did not start: the project folder could not be attached: no such branch. '
                       f"Nothing of it runs. Its whole assignment is kept: get_task_result('{tid}').")
    from ouroboros.tools.control_task_results import _get_task_result

    kept = _get_task_result(ctx, tid)
    assert "the project folder could not be attached" in kept and '"objective": "Draw it."' in kept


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
    assert told.endswith(f"use finish_task(about_work={TARGET!r}, …) so Replies address it.")
    assert started.endswith(f"use finish_task(about_work={tid!r}, …) so Replies address it.")
    for work in (TARGET, tid):
        request, error = completion_request(ctx, {"action": "finish", "answer": "Sent.", "about_work": work})
        assert not error and request["about_work_task_id"] == work
    assert "about_work" in completion_request(ctx, {"action": "finish", "answer": "x", "about_work": "never-sent"})[1]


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


# --- 9. the tool's own claim ----------------------------------------------------------------------------------------


def test_a_returned_call_holds_nothing_for_an_act_that_is_only_queued(desk):
    from ouroboros.tool_custody import claim_still_owns_effect

    receipts = [{"type": "steer_task", "routing_token": "note", "client_message_id": "agent-steer:note", "task_id": ""},
                {"type": "promote_chat_to_task", "routing_token": "start", "task_id": "started", "client_message_id": ""}]
    move = {"type": "ensure_project_scope", "routing_token": "move", "client_message_id": "agent-steer:move", "task_id": TELLER}
    assert claim_still_owns_effect(desk.root, {"state": "returned", "control_receipts": receipts}) is False
    assert claim_still_owns_effect(desk.root, {"state": "owner_dead", "control_receipts": receipts}) is True
    assert claim_still_owns_effect(desk.root, {"state": "returned", "control_receipts": [move]}) is True
    assert claim_still_owns_effect(desk.root, {"state": "returned", "host_unconfirmed": "x", "control_receipts": []}) is True
