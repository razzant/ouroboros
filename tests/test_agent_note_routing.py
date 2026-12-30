"""Where an agent's note goes once the bridge hands it over, and where the turn it opens answers.

Real rows, registry, mailboxes, intake facts and bridge on one fictional Project; no model, worker or network. The
sibling tests/test_agent_note_rooms.py owns the room and key a note is accepted under; tests/test_agent_notes.py Main
and later replies.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from copy import deepcopy
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import conversation_lease, event_bus, projects_registry, server_restart, store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.dialogue_provenance import recorded_author
from ouroboros.gateway import agent_note
from ouroboros.owner_mailbox import PROVENANCE_AGENT_NOTE, drain_owner_entries
from ouroboros.project_dialogue import ROUTING_REFUSAL_CAUSES
from ouroboros.task_results import load_task_result, write_task_result
from supervisor import message_bus
from supervisor.message_ingress import accepted_chat_message

WORDS = "  The comparison is ready.\n"
NOTE = {"text": WORDS, "author": {"kind": "agent", "label": "Codex (0a1b2c3d)"}}
AUTHOR = {"author": recorded_author("Codex (0a1b2c3d)"), "row_address": "row:1@2026-12-11T00:00:00+00:00#0123456789ab"}
BOUND = {"kind": "telegram", "conversation_id": "-10042", "bot_id": "77"}
LINEAGE = {tid: {"delegation_role": "subagent", "parent_task_id": turn, "root_task_id": turn}
           for tid, turn in (("note-helper", "note-turn"), ("plain-helper", "plain-turn"))}


@pytest.fixture
def host(tmp_path, monkeypatch):
    """One Project room behind the real bridge and router; the turn a message would open is only recorded."""
    from ouroboros import settings_integrity
    from supervisor import queue

    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "state.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    bridge = message_bus.LocalChatBridge()
    frames, opened, owner_updates = [], [], []
    bridge._broadcast_fn = frames.append
    ctx = SimpleNamespace(
        DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[], BUDGET_ROOT_FENCES={},
        load_state=lambda: {"owner_id": 1, "owner_chat_id": 1},
        update_state=owner_updates.append,
        handle_chat_direct=lambda chat, text, images, **metadata: opened.append((chat, text, metadata)),
    )
    published = []
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(message_bus, "publish_event", lambda topic, event: published.append((topic, event)))
    monkeypatch.setattr(settings_integrity, "effective_subagents_mode", lambda **_: "swarm")
    room = projects_registry.create_project(tmp_path, "harbor", name="Harbor")["chat_id"]
    return SimpleNamespace(root=tmp_path, bridge=bridge, ctx=ctx, frames=frames, opened=opened,
                           owner_updates=owner_updates, published=published, room=room)


@pytest.fixture
def speaking(host, monkeypatch):
    """The room bound to a connector, with a turn of my human's, one a note opened and that one's helper at work."""
    from supervisor import card_delivery, queue, state

    for module in (message_bus, state):
        monkeypatch.setattr(module, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "_BRIDGE", host.bridge)
    monkeypatch.setattr(card_delivery, "publish_event", message_bus.publish_event)
    turns = {"plain-turn": {}, "note-turn": {"admission_author": AUTHOR},
             "note-helper": {"delegation_role": "subagent", "parent_task_id": "note-turn", "root_task_id": "note-turn"}}
    monkeypatch.setattr(queue, "RUNNING", {
        tid: {"task": {"id": tid, "chat_id": host.room, **facts}} for tid, facts in turns.items()})
    host.bridge.enqueue_local_message("Hello", chat_id=host.room, user_id=9, source="telegram", transport=BOUND)
    [update] = host.bridge.get_updates(offset=0, timeout=0)
    host.bridge.activate_update_transport(update["message"])
    return host


def _accept(host):
    body = {**NOTE, "project_id": "harbor"}
    return agent_note._accept_routed(host.bridge, host.root, *agent_note.note_request(body), body)[0]


def _hand_over(host):
    import server

    server._process_bridge_updates(host.bridge, 0, host.ctx, timeout=0)


def _says(host, words, message_id):
    """My human writes in the room, from the app."""
    host.bridge.handle_web_message(words, client_message_id=message_id, chat_id=host.room, project_id="harbor")
    _hand_over(host)


def _works(host, tid, *, reads=True, handoff="", **facts):
    """Work running in the room; ``reads``: its loop already opened its mail."""
    write_task_result(host.root, tid, "running", chat_id=host.room, project_id="harbor", root_task_id=tid,
                      task_attempt=1)
    task = {"id": tid, "root_task_id": tid, "chat_id": host.room, "project_id": "harbor",
            "drive_root": str(host.root), **facts}
    host.ctx.RUNNING[tid] = {"task": task, "attempt": 1, **({"phase_generation": handoff} if handoff else {})}
    if reads:
        assert conversation_lease.open_root_intake(host.root, task)


def _mail(host, tid):
    return drain_owner_entries(host.root, tid)


def _receipts(host):
    return [frame for frame in host.frames if frame.get("type") == "message_annotation"]


def _turns(host):
    return [(chat, text) for chat, text, _ in host.opened]


def _first_step(host, opened):
    """What the carrier does with an admitted turn before any model work: here it binds the turn to its Project."""
    from supervisor.worker_chat_lane import _seed_task, prepare_conversation_task

    chat, text, ingress = opened
    task = _seed_task(chat, text, None, None, ingress["task_metadata"], ingress.get("admission_author"))
    return prepare_conversation_task(SimpleNamespace(), task, host.root)


def _project_of(host, task):
    return projects_registry.project_id_for_task(host.root, task["id"], strict=True)


def _is_closed(host):
    return "closed" in projects_registry.get_reserved_project(host.root, "harbor")


def _close(host):
    projects_registry.update_project(host.root, "harbor",
                                     closed={"at": "2026-12-11T00:00:00Z", "by": "owner", "note": "done"})


def _start_deleting(host):
    projects_registry.begin_project_deletion(host.root, "harbor")


def _delete(host):
    _start_deleting(host)
    assert projects_registry.complete_project_deletion(host.root, "harbor")["lifecycle"] == "tombstoned"


def _lose_row(host):
    registry = host.root / "state" / "projects.json"
    saved = json.loads(registry.read_text(encoding="utf-8"))
    registry.write_text(json.dumps({**saved, "projects": []}), encoding="utf-8")


def test_a_note_reaches_the_rooms_one_reader_and_no_connector(host):
    _works(host, "reader-1")
    row = _accept(host)
    _hand_over(host)
    [letter] = _mail(host, "reader-1")
    assert letter["text"] == WORDS and letter["provenance"] == PROVENANCE_AGENT_NOTE
    assert letter["agent_note"]["author"] == row["declared_author"]
    assert letter["agent_note"]["row_address"] == format_address(row_address(row))
    assert host.opened == host.owner_updates == host.published == []
    [receipt] = _receipts(host)
    assert (receipt["action"], receipt["target"], receipt["status"], receipt["client_message_id"]) == (
        "mailbox_delivery", "reader-1", "delivered", row["client_message_id"])


def test_two_readers_leave_a_note_its_own_turn_and_hear_only_my_humans_words(host):
    from ouroboros.owner_relay import ROUTED_BY_HEAD

    readers = ("reader-1", "reader-2")
    for tid in readers:
        _works(host, tid)
    _accept(host)
    _hand_over(host)
    assert _turns(host) == [(host.room, WORDS)]
    assert [_mail(host, tid) for tid in readers] == [[], []]
    _says(host, "Which of you two has it?", "owner-1")
    assert len(host.opened) == 2
    for tid in readers:
        assert {entry["host_carried"]["went_to"] for entry in _mail(host, tid)} == {ROUTED_BY_HEAD}


def test_a_note_without_a_reader_opens_a_turn_bound_to_its_project(host):
    _accept(host)
    _hand_over(host)
    [(chat, text, ingress)] = host.opened
    facts = ingress["task_metadata"]
    assert (chat, text, facts["project_id"]) == (host.room, WORDS, "harbor")
    assert not {"work_kind", "origin_message_ref", "origin_suppressed"} & set(facts)  # no mark of my human's door
    assert ingress["admission_author"]["author"]["label"] == NOTE["author"]["label"]
    assert _project_of(host, _first_step(host, host.opened[0])) == "harbor"


@pytest.mark.parametrize("state, reads", [("none_yet", True), ("open", True), ("earlier_handoff_closed", True),
                                          ("closed", False), ("writer_gone", False)])
def test_a_note_joins_a_reader_only_while_this_handoff_may_still_read(host, monkeypatch, state, reads):
    _works(host, "reader-1", reads=False, handoff="put-2")
    if state != "none_yet":
        handoff = "put-1" if state == "earlier_handoff_closed" else "put-2"
        assert conversation_lease.open_author_intake(host.root, "reader-1", "work:reader-1", attempt=1, handoff=handoff)
    if state.endswith("closed"):  # the loop's last drain
        assert conversation_lease.close_author_intake(host.root, "reader-1", own=True, attempt=1, leave_closed=True)
    if state == "writer_gone":
        monkeypatch.setattr(conversation_lease, "_writer_alive", lambda _pid: False)
    _accept(host)
    _hand_over(host)
    assert [entry["text"] for entry in _mail(host, "reader-1")] == ([WORDS] if reads else [])
    assert _turns(host) == ([] if reads else [(host.room, WORDS)])


@pytest.mark.parametrize("change, reason", [
    (_close, "project_routing_fence"), (_start_deleting, "project_unavailable"), (_delete, "project_unavailable"),
    (_lose_row, "project_unavailable")], ids=["closed", "deleting", "deleted", "row_lost"])
def test_a_project_gone_or_closed_before_the_handover_starts_nothing_and_says_why(host, change, reason):
    row = _accept(host)
    change(host)
    _hand_over(host)
    assert host.opened == host.published == []
    assert accepted_chat_message(host.root, host.room, row["client_message_id"])  # kept where it was sent
    assert accepted_chat_message(host.root, 1, row["client_message_id"]) is None  # and never moved to Main
    [receipt] = _receipts(host)
    assert receipt["status"] == "project_unavailable" and ROUTING_REFUSAL_CAUSES[reason] in receipt["cause"]


def test_only_my_humans_words_reopen_a_closed_project(host):
    _accept(host)
    _close(host)
    _hand_over(host)
    assert _is_closed(host) and host.opened == []
    _says(host, "Carry on here.", "owner-1")
    assert not _is_closed(host) and _turns(host) == [(host.room, "Carry on here.")]


def test_a_project_closed_before_a_turns_first_step_takes_my_humans_turn_and_not_a_notes(host):
    from supervisor.worker_chat_lane import ConversationRefusal

    _accept(host)
    _hand_over(host)
    _close(host)
    with pytest.raises(ConversationRefusal) as refused:
        _first_step(host, host.opened[0])
    assert refused.value.code == "agent_note_room_unavailable" and _is_closed(host)
    [issue] = _admission_issues(host)
    assert (issue["stage"], issue["error_type"], issue["outcome"]) == ("project_bind", "ValueError", refused.value.code)
    mine = {"project_id": "harbor", "client_message_id": "owner-1", "origin_suppressed": True}
    task = _first_step(host, (host.room, "Carry on.", {"task_metadata": mine}))
    assert _project_of(host, task) == "harbor" and not _is_closed(host)


@pytest.fixture
def note_carriers(host, monkeypatch):
    """The real conversation lane with two in-process slots and no pool growth."""
    from supervisor import queue, workers, workspace_preparation
    from tests.conversation_carrier_support import isolate_lane_pool

    slots = isolate_lane_pool(monkeypatch, host.root, spares=2, event_q=Queue())
    queue.init(host.root)
    host.ctx.RUNNING, host.ctx.PENDING = workers.RUNNING, workers.PENDING
    monkeypatch.setattr(queue, "QUEUE_SEQ_COUNTER_REF", {"value": 0})
    monkeypatch.setattr(queue, "prepare_root_billing", lambda task: None)
    monkeypatch.setattr(workspace_preparation, "_CURRENT", [None])
    monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
    monkeypatch.setattr(workers, "repo_writer_admission_closed", lambda: "")
    monkeypatch.setattr(workers, "send_with_budget", Mock())
    monkeypatch.setattr(message_bus, "_BRIDGE", host.bridge)
    return slots


@pytest.mark.parametrize("door", ["restart", "apply"])
def test_deferred_note_respects_project_closure_at_admission(host, note_carriers, monkeypatch, door):
    from ouroboros import project_placement
    from supervisor import queue, worker_chat_lane, workers

    row = _accept(host)
    _hand_over(host)
    _says(host, "Carry on here.", "owner-1")
    [(chat, text, note), (_, words, owner)] = host.opened
    _close(host)  # Both routed while open, closed before admission.
    writes = []
    monkeypatch.setattr(project_placement, "submit_project_write", lambda fn: writes.append(fn) or True)
    if door == "apply":
        monkeypatch.setattr(workers, "repo_writer_admission_closed", lambda: "managed_update:smart")
        monkeypatch.setattr(workers, "_repo_writer_return_id", "")
    else:
        server_restart._AGENT_RESTART["status"] = "ready"
    worker_chat_lane.handle_chat_direct(chat, text, None, **note)
    [sent] = workers.send_with_budget.call_args_list
    assert not queue.RUNNING and not queue.PENDING and not writes and _is_closed(host)
    assert (sent.args[0], sent.kwargs["system_type"], sent.kwargs["local_only"]) == (host.room, "task_not_started", True)
    assert sent.kwargs["progress_meta"]["client_message_id"] == row["client_message_id"]
    assert sent.kwargs["progress_meta"]["notice"]["details"] == "project_routing_fence"
    assert accepted_chat_message(host.root, host.room, row["client_message_id"])
    assert not accepted_chat_message(host.root, 1, row["client_message_id"])

    worker_chat_lane.handle_chat_direct(chat, words, None, **owner)
    [saved] = queue.PENDING
    assert workers.send_with_budget.call_args.kwargs["system_type"] == "restart_notice"
    assert load_task_result(host.root, saved["id"], strict=True)["host_admission"]["status"] == "accepted"
    [reopen] = writes
    reopen()
    assert not _is_closed(host)


def _admission_issues(host):
    rows = (host.root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
    return [row for row in map(json.loads, rows) if row.get("type") == "program_turn_admission"]


def _late_letter(host):
    """A tool's original Project work ends normally before the skill returns its letter."""
    from ouroboros import extension_late_result as late
    from ouroboros.gateway import host_late_result
    from ouroboros.tools.tool_context import ToolContext

    tid = "first-work"
    billing = {"billing_group_id": tid, "billing_group_limit_usd": 2, "billing_group_limit_source": "initial_task_admission",
               "billing_group_limit_revision": "2026-12-11T00:00:00Z"}
    write_task_result(host.root, tid, "running", chat_id=host.room, project_id="harbor", root_task_id=tid,
                      task_attempt=1, billing_group=billing, task_contract={"constraints": "Use this room only."})
    ctx = ToolContext(repo_dir=host.root, drive_root=host.root, task_id=tid, task_lifecycle_bound=True)
    ctx._current_llm_call_meta = {"model": "local-example", "physical_model": "local-example (local)",
                                  "physical_provider": "local", "dispatch_account": "example-local-binding",
                                  "use_local": True, "processing_preference": ""}
    ref = late.mint(ctx, {"skill": "letters", "content_hash": "example-build"})
    assert ref
    write_task_result(host.root, tid, "completed", result="Done.", terminal_origin="model_final",
                      outcome_axes={"execution": {"status": "ok"}})
    service = SimpleNamespace(data_dir=host.root, bridge_getter=lambda: host.bridge)
    report = late.report_input({"call_ref": ref, "report_id": "letter-1", "label": "Example agent", "text": WORDS})
    with pytest.raises(late.LateResultWaiting):
        host_late_result._accept(service, "letters", "example-build", *report)
    return lambda: host_late_result._accept(service, "letters", "example-build", *report)


def _received_turn(host, late=False):
    """Run the real handoff, retaining the seed instead of dispatching a worker."""
    from supervisor import worker_chat_lane as lane

    def admit(chat, text, images, **ingress):
        task = lane._seed_task(chat, text, images, None, ingress["task_metadata"], ingress["admission_author"])
        lane._stamp_admitted_choice(task, host.root)
        task["_conversation_prepare"] = {"quiet": False}
        host.opened.append(task)
        return {"task": task}

    host.ctx.handle_chat_direct = admit
    if late:
        receipt = _late_letter(host)
    else:
        _accept(host)
    _hand_over(host)
    [task] = host.opened
    if late:
        assert receipt() == "handed_off"
        lane._verify_late_turn(host.root, task, task["admission_author"]["late_report_ref"], admit=True)
    return task


def _run_once(host, task, put):
    from supervisor.worker_process import _run_task_body

    starts = []
    _run_task_body(SimpleNamespace(handle_task=starts.append), task, str(host.root), SimpleNamespace(put=put))
    assert starts == host.opened == [task]
    assert task["text"] == WORDS and task["chat_id"] == host.room and "_conversation_prepare" not in task
    assert _project_of(host, task) == "harbor" and host.published == []
    if task["admission_author"].get("late_report_ref"):
        assert task["task_contract"]["allowed_resources"]["network"] is False
        assert task["metadata"]["billing_group"]["billing_group_id"] == "first-work"


def _refused_turn(host, task, code):
    from supervisor.worker_chat_lane import ConversationRefusal, prepare_conversation_task

    with pytest.raises(ConversationRefusal) as refused:
        prepare_conversation_task(None, task, host.root, broadcast=lambda _: pytest.fail("no admission to publish"))
    assert refused.value.code == refused.value.usage["reason_code"] == code
    assert host.opened == [task] and host.published == []
    message_id = task["metadata"]["client_message_id"]
    assert accepted_chat_message(host.root, host.room, message_id)
    assert accepted_chat_message(host.root, 1, message_id) is None
    return refused.value


def test_an_unreadable_project_file_keeps_the_note_without_a_store_retry(host):
    task = _received_turn(host)
    registry = host.root / "state" / "projects.json"
    registry.rename(registry.with_suffix(".unavailable"))
    refusal = _refused_turn(host, task, "agent_note_room_unavailable")
    [failure] = _admission_issues(host)
    assert (failure["source"], failure["stage"], failure["error_type"]) == ("agent_note", "project_read", "FileNotFoundError")
    assert failure["outcome"] == refusal.code and not failure["contention"]
    assert str(host.root) not in str((failure, refusal.usage))


def test_late_source_contention_gets_one_probe_but_an_unreadable_source_is_terminal(host, monkeypatch):
    from supervisor import message_ingress

    task = _received_turn(host, late=True)
    calls = []

    def unavailable(*args, **kwargs):
        calls.append(store.bounded_wait(1))
        if len(calls) == 1:
            raise store.StoreBusy(WORDS, reason="contention")
        raise PermissionError(f"private error {host.root}")

    monkeypatch.setattr(message_ingress, "accepted_chat_message", unavailable)
    code = "late_result_source_unavailable"
    refused = _refused_turn(host, task, code)
    assert len(calls) == 2 and calls[-1] == 0 and not _project_of(host, task)
    retry, failure = _admission_issues(host)
    assert (retry["outcome"], failure["outcome"], failure["task_id"]) == ("retry_probe", code, task["id"])
    assert failure["stage"] == "late_result_source"
    assert failure["source"] == "late_result"
    assert failure["error_type"] == "PermissionError"
    for private in (WORDS.strip(), str(host.root), "private error", task["admission_author"]["author"]["label"]):
        assert private not in str((retry, failure, refused.usage))


@pytest.mark.parametrize("late", [False, True])
def test_one_rolled_back_binding_retries_the_same_turn_once(host, monkeypatch, late):
    from ouroboros import store_bindings

    task = _received_turn(host, late)
    puts, frames, put = [], [], store_bindings._put

    def busy_once(txn, tid, value, seq, found):
        result = put(txn, tid, value, seq, found)
        puts.append((tid, seq, found, store.bounded_wait(1)))
        if len(puts) == 1:
            raise sqlite3.OperationalError("database is locked")  # real transaction must roll back the INSERT
        return result

    monkeypatch.setattr(store_bindings, "_put", busy_once)
    _run_once(host, task, frames.append)
    assert len(puts) == 2 and [entry[:3] for entry in puts] == [(task["id"], puts[0][1], False)] * 2
    assert puts[1][-1] == 0
    assert [f["task_id"] for f in frames if "_project_admission" in f["facts"]] == [task["id"]]
    [issue] = _admission_issues(host)
    assert (issue["stage"], issue["outcome"], issue["store_phase"]) == ("project_bind", "retry_probe", "body")
    assert issue["contention"] and issue["rollback_confirmed"]


@pytest.mark.parametrize("fault", ["persistent", "uninspectable", "unknown", "after_commit", "later_rollback",
                                   "misleading", "timeout", "panic", "stop", "late_unknown"])
def test_a_bind_needs_positive_rollback_and_contention_and_gets_at_most_one_retry(host, monkeypatch, fault):
    from ouroboros import cancel_intents, server_control

    late = fault == "late_unknown"
    task = _received_turn(host, late)
    calls, bind = [], projects_registry.bind_task_to_project

    def refused(*args, **kwargs):
        calls.append(args[1])
        if fault == "timeout":
            raise TimeoutError("lock timed out")
        error = store.StoreBusy("private error", reason="uninspectable" if fault == "uninspectable" else "contention")
        if fault in ("after_commit", "later_rollback"):
            bind(*args, **kwargs)
            error.rollback_confirmed = fault == "later_rollback"
        elif fault not in ("unknown", "late_unknown"):
            error.rollback_confirmed = True
        if fault == "misleading":
            raise error from sqlite3.OperationalError("unable to open /locked/private")
        raise error

    monkeypatch.setattr(projects_registry, "bind_task_to_project", refused)
    if fault == "panic":
        monkeypatch.setattr(server_control, "panic_termination_requested", lambda: True)
    if fault == "stop":
        monkeypatch.setattr(cancel_intents, "cancel_pending", lambda *_a, **_k: True)
    refusal = _refused_turn(host, task, "late_result_room_unavailable" if late else "agent_note_room_unavailable")
    assert refusal.owner_text == ("The letter was kept without starting a turn." if late else
                                  "This Project could not take the agent's note. It was kept without starting a turn.")
    assert calls == [task["id"]] * (2 if fault == "persistent" else 1)
    assert bool(_project_of(host, task)) is (fault in ("after_commit", "later_rollback"))
    issue = _admission_issues(host)[-1]
    assert issue["stage"] == ("binding_present" if fault == "later_rollback" else "project_bind")
    assert issue["outcome"] == refusal.code


@pytest.mark.parametrize("change", ["closed", "replaced", "late_reopened", "folder_added"])
def test_retry_holds_the_original_project_and_rechecks_the_late_source(host, monkeypatch, change, tmp_path_factory):
    task = _received_turn(host, late=change == "late_reopened")
    bases, bind = [], projects_registry.bind_task_to_project

    def interrupted(*args, **kwargs):
        bases.append(kwargs["admission_basis"])
        if len(bases) > 1:
            return bind(*args, **kwargs)
        if change == "replaced":
            path = host.root / "state" / "projects.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data["projects"][0]["routing_incarnation"] = "replacement"
            path.write_text(json.dumps(data), encoding="utf-8")
        elif change == "folder_added":
            projects_registry.update_project(host.root, "harbor", working_dir=str(tmp_path_factory.mktemp("later")))
        else:
            _close(host)
            if change == "late_reopened":
                projects_registry.update_project(host.root, "harbor", closed=None)
        error = store.StoreBusy("writer busy", reason="contention")
        error.rollback_confirmed = True
        raise error

    monkeypatch.setattr(projects_registry, "bind_task_to_project", interrupted)
    if change == "folder_added":
        _run_once(host, task, lambda _: None)
        assert not task["_project_admission"]["project"]["working_dir"]
    else:
        _refused_turn(host, task, "late_result_source_unavailable" if change == "late_reopened" else "agent_note_room_unavailable")
        assert not _project_of(host, task) and _is_closed(host) is (change == "closed")
    assert len(bases) == (1 if change == "late_reopened" else 2)
    assert all(basis == bases[0] and basis["frozen"] for basis in bases)


@pytest.mark.parametrize("late", [False, True])
def test_lost_binding_frame_does_not_refuse_or_repeat_a_committed_turn(host, monkeypatch, late):
    task = _received_turn(host, late)
    counted = Mock(wraps=projects_registry.bind_task_to_project)
    frames = []

    def lost(frame):
        frames.append(frame)
        raise OSError(f"{host.root}/private {WORDS}")

    monkeypatch.setattr(projects_registry, "bind_task_to_project", counted)
    _run_once(host, task, lost)
    counted.assert_called_once()
    [frame] = frames
    assert frame["facts"]["_project_admission"] == task["_project_admission"]
    [issue] = _admission_issues(host)
    assert (issue["stage"], issue["outcome"], issue["error_type"]) == ("broadcast", "bound", "OSError")
    assert str(host.root) not in str(issue) and WORDS.strip() not in str(issue)


def _request_note_pause(root, tid, monkeypatch, *, park_task=None):
    from ouroboros import budget_pause
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx, _quiet_external

    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    ctx, limit = _loop_ctx(root, tid, direct=True)
    if park_task is not None:
        ctx.model_wait_context = SimpleNamespace(task=park_task, continuation_state=lambda: {})
    try:
        with pytest.raises(budget_pause.BudgetPauseRequested) as paused:
            budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED, scope="global",
                                       reason_text="money gone", root_task_id=tid)
        return paused.value.pause
    finally:
        budget_pause.end_dispatch_fence(tid)


def _dead_note_job(host, first, tid):
    first.proc.is_alive = lambda: False
    meta = host.ctx.RUNNING[tid]
    return {"worker": first, "worker_id": first.wid, "task_id": tid, "task": dict(meta["task"]), "meta": meta,
            "attempt": meta["attempt"], "exitcode": 1, "drive_root": str(host.root)}


@pytest.mark.parametrize("case, mismatch", [
    pytest.param("direct", {}, id="lost-folderless"),
    pytest.param("restart", {}, id="delayed-restart"),
    pytest.param("direct", {"task_attempt": 1}, id="other-attempt"),
    pytest.param("restart", {"chat_id": 1}, id="other-chat"),
    pytest.param("direct", {"task_id": "other"}, id="other-task"),
    pytest.param("pause", {}, id="exact-pause"),
    pytest.param("event", {}, id="pause-event-first"),
    pytest.param("event", {"_attempt": 2}, id="pause-other-attempt"),
    pytest.param("event", {"admission_author": AUTHOR}, id="pause-other-note"),
    pytest.param("frame", {}, id="late-frame"),
    pytest.param("frame", {"task_attempt": 2}, id="late-other-attempt"),
])
def test_note_crash_retry_uses_the_folder_its_carrier_bound(
        host, note_carriers, monkeypatch, tmp_path_factory, case, mismatch):
    from ouroboros.agent import OuroborosAgent
    from ouroboros.workspace_admission import room_chat_lens_dir, room_lens_applies
    from supervisor import conversation_lane, queue, worker_assignment, worker_chat_lane, worker_health, workers
    from tests.conversation_carrier_support import dispatched_tasks

    first, spare = note_carriers
    deferred = case in {"restart", "frame"}
    host.ctx.handle_chat_direct = worker_chat_lane.handle_chat_direct
    if deferred:
        server_restart._AGENT_RESTART["status"] = "ready"
    _accept(host)
    _hand_over(host)
    original = "" if case == "direct" else str(tmp_path_factory.mktemp("first").resolve())
    if deferred:
        server_restart._AGENT_RESTART.clear()
        _close(host)  # A closure after acceptance cannot discard the saved work.
        saved = queue.PENDING.pop()
        queue.enqueue_task(saved, restoring_snapshot=True)
        [restored] = queue.PENDING
        assert restored["id"] == saved["id"] and restored["_project_admission"]["legacy_basis"] and _is_closed(host)
        projects_registry.update_project(host.root, "harbor", closed=None, working_dir=original)
        assert worker_assignment._assign_returned_turns(queue, 10.0, set())
    elif original:
        projects_registry.update_project(host.root, "harbor", working_dir=original)
    [packet] = dispatched_tasks(first)
    task = deepcopy(packet)  # The carrier prepares its own copy.
    publish = Mock(side_effect=None if deferred else OSError("lost binding frame"))
    bind = Mock(wraps=projects_registry.bind_task_to_project)
    monkeypatch.setattr(projects_registry, "bind_task_to_project", bind)
    worker_chat_lane.prepare_conversation_task(None, task, host.root, broadcast=publish)
    tid = task["id"]
    if case != "frame":
        actor = SimpleNamespace(env=SimpleNamespace(drive_root=host.root))
        assert OuroborosAgent._persist_running_record(actor, task)
    pausing = case in {"pause", "event"}  # The carrier can die before or after sending the saved pause.
    if pausing:
        pause = _request_note_pause(host.root, tid, monkeypatch)
    stored = load_task_result(host.root, tid, strict=True)
    if case != "frame":
        assert stored["task_attempt"] == (1 if deferred else 0)
        assert stored["_project_admission"] == task["_project_admission"]
        stored = {**stored, **mismatch}
    later = str(tmp_path_factory.mktemp("later").resolve())
    projects_registry.update_project(host.root, "harbor", working_dir=later)
    assert room_chat_lens_dir(host.root, "harbor") == (later, "")

    monkeypatch.setattr(workers, "reconstruct_task_cost", lambda *a, **kw: {})
    job = _dead_note_job(host, first, tid)
    if deferred:
        [frame] = [call.args[0] for call in publish.call_args_list if "_project_admission" in call.args[0].get("facts", {})]
    if case == "frame":
        # The carrier died before recording its start. Drain its frame just before readmission takes Q.
        assert (stored or {}).get("_project_admission") != task["_project_admission"]
        prepare = queue.bindings_before_q

        def drain(*args, **kwargs):
            conversation_lane.handle_direct_turn_bound({**frame, **mismatch}, workers)
            return prepare(*args, **kwargs)

        monkeypatch.setattr(queue, "bindings_before_q", drain)
    elif deferred and not mismatch:
        # A second restart can return the same seed before its binding frame arrives, too.
        from supervisor import restart_retention
        from tests.test_conversation_lane_saved_turn_restore import _save_work

        _save_work(host.root, SimpleNamespace(id=tid))
        [returned] = restart_retention.recover_saved_running(
            [deepcopy(job["meta"])], host.root, transaction={"return_ids": [tid]}, cause="update_aborted")
        assert returned["_project_admission"] == stored["_project_admission"]
    if case == "event":
        from ouroboros import budget_pause
        from supervisor.events_budget import _handle_budget_pause
        from tests._budget_pause_exact_helpers import _supervisor_ctx

        event = budget_pause.pause_event(task, pause)
        event["task"].update(mismatch)
        _handle_budget_pause({**event, "worker_id": first.wid}, _supervisor_ctx(host.root, workers, queue, [], []))
    else:
        worker_health._recover_crashed_task_without_terminal(job, queue, current=stored)
    if pausing:
        [parked] = queue.PENDING
        assert not queue.RUNNING and not dispatched_tasks(spare)
        assert parked["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
        retry = deepcopy(parked)
    else:
        [retry] = dispatched_tasks(spare)
    assert (retry["id"], retry["_attempt"], retry["chat_id"]) == (tid, 1 if pausing else 2, host.room)
    assert retry["admission_author"] == task["admission_author"] and retry["project_id"] == "harbor"
    if mismatch:
        assert retry.get("_project_admission") == packet.get("_project_admission")
        return
    if case == "restart":
        conversation_lane.handle_direct_turn_bound(frame, workers)
    assert retry["_project_admission"] == task["_project_admission"]
    worker_chat_lane.prepare_conversation_task(None, retry, host.root)
    bind.assert_called_once()
    assert room_lens_applies(retry)
    assert room_chat_lens_dir(host.root, retry["project_id"], basis=retry["_project_admission"]) == (original, "")


@pytest.fixture
def bound_note(host, note_carriers, tmp_path_factory):
    """Only the carrier has the binding. The room changes folders before the supervisor gets its frame."""
    from ouroboros.workspace_admission import room_chat_lens_dir
    from supervisor import worker_chat_lane
    from tests.conversation_carrier_support import dispatched_tasks

    first, spare = note_carriers
    host.ctx.handle_chat_direct = worker_chat_lane.handle_chat_direct
    _accept(host)
    _hand_over(host)
    original = str(tmp_path_factory.mktemp("first").resolve())
    projects_registry.update_project(host.root, "harbor", working_dir=original)
    [task] = deepcopy(dispatched_tasks(first))
    frames = []
    worker_chat_lane.prepare_conversation_task(None, task, host.root, broadcast=frames.append)
    [frame] = [f for f in frames if "_project_admission" in f.get("facts", {})]
    assert "_project_admission" not in host.ctx.RUNNING[task["id"]]["task"]
    later = str(tmp_path_factory.mktemp("later").resolve())
    projects_registry.update_project(host.root, "harbor", working_dir=later)
    assert room_chat_lens_dir(host.root, "harbor") == (later, "")
    return SimpleNamespace(task=task, tid=task["id"], frame=frame, original=original, first=first, spare=spare)


def _parked_note(host, note):
    from ouroboros.workspace_admission import room_chat_lens_dir, room_lens_applies
    from tests.conversation_carrier_support import dispatched_tasks

    [parked] = host.ctx.PENDING
    assert not host.ctx.RUNNING and not dispatched_tasks(note.spare)
    assert (parked["id"], parked.get("_attempt", 1), parked["chat_id"]) == (note.tid, 1, host.room)
    assert parked["admission_author"] == note.task["admission_author"] and parked["project_id"] == "harbor"
    assert not parked.get("_project_admission_restore_hold")
    assert parked["_project_admission"] == note.task["_project_admission"] and room_lens_applies(parked)
    assert room_chat_lens_dir(host.root, "harbor", basis=parked["_project_admission"]) == (note.original, "")
    return parked


@pytest.mark.parametrize("case", ["hold", "settle"])
def test_paused_note_keeps_binding_received_after_the_reaper_took_its_copy(host, bound_note, monkeypatch, case):
    from ouroboros import budget_pause, working_checkpoint
    from ouroboros.work_stop import continuation_refusal
    from supervisor import budget_resume, conversation_lane, events_budget, restart_retention, worker_health, workers

    tid = bound_note.tid
    _request_note_pause(host.root, tid, monkeypatch)
    job = _dead_note_job(host, bound_note.first, tid)
    conversation_lane.handle_direct_turn_bound(bound_note.frame, workers)
    assert "_project_admission" not in job["task"]
    assert job["meta"]["task"]["_project_admission"] == bound_note.task["_project_admission"]
    row = budget_pause.budget_pause_row(host.root, tid)
    if case == "hold":  # The worker died with an unused grant whose withdrawal cannot be saved.
        row.update(state=budget_pause.STATE_RESUME_GRANTED, grant={"grant_id": "example"})
        monkeypatch.setattr(budget_resume, "revoke_exact_budget_resume", lambda *a: False)
        reason = events_budget.HOLD_REVOCATION_UNWRITTEN
    else:  # Its pause still needs the working state from a busy archive.
        row.update(state=budget_pause.STATE_PAUSING, source_ref=None)
        monkeypatch.setattr(working_checkpoint, "complete_pause_from_working", Mock(side_effect=OSError("busy")))
        reason = restart_retention.PAUSE_SOURCE_SETTLING
    monkeypatch.setattr(budget_pause, "budget_pause_row", lambda *a: row)
    assert worker_health._complete_exact_budget_pause_after_death(
        job, host.root, job["task"], tid, job["attempt"]) == (True, True)
    assert continuation_refusal(_parked_note(host, bound_note))["reason"] == reason


def test_note_paused_before_its_body_keeps_the_binding_from_the_pause_event(host, bound_note):
    from ouroboros import budget_pause
    from supervisor import events_budget, queue, workers
    from tests._budget_pause_exact_helpers import _supervisor_ctx

    owner = SimpleNamespace(executed_seconds=lambda: 0.0, prestart_pause_fence={"fence_id": "before-body"})
    error = SimpleNamespace(before_task_start=True, control_reason=budget_pause.RAIL_OWNER_PAUSE)
    event = budget_pause.prestart_pause_event(bound_note.task, error, owner)
    assert event and event["task"]["_project_admission"] == bound_note.task["_project_admission"]
    events_budget._handle_budget_pause({**event, "worker_id": bound_note.first.wid},
                                       _supervisor_ctx(host.root, workers, queue, [], []))
    assert _parked_note(host, bound_note)["_budget_pause"]["before_task_start"]


def test_note_crash_before_pause_event_keeps_binding_saved_only_in_park_task(host, bound_note, monkeypatch):
    from supervisor import queue, worker_health

    tid = bound_note.tid
    pause = _request_note_pause(host.root, tid, monkeypatch, park_task=bound_note.task)
    stored = load_task_result(host.root, tid, strict=True)
    assert "_project_admission" not in stored
    assert stored["park_task"]["_project_admission"] == bound_note.task["_project_admission"]
    job = _dead_note_job(host, bound_note.first, tid)
    worker_health._recover_crashed_task_without_terminal(job, queue, current=stored)
    assert _parked_note(host, bound_note)["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]


def test_restoring_a_paused_note_keeps_the_binding_saved_only_in_its_result(host, bound_note, monkeypatch):
    from ouroboros.agent import OuroborosAgent
    from supervisor import queue_snapshot

    tid = bound_note.tid
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=host.root))
    assert OuroborosAgent._persist_running_record(actor, bound_note.task)
    pause = _request_note_pause(host.root, tid, monkeypatch)
    stored = load_task_result(host.root, tid, strict=True)
    assert stored["_project_admission"] == bound_note.task["_project_admission"] and not stored.get("park_task")
    # Boot finds the unbound RUNNING seed and a saved pause whose event never arrived.
    [parked] = queue_snapshot._park_pausing_running_rows([host.ctx.RUNNING.pop(tid)], [])
    queue_snapshot._restore_retained([parked], {tid: parked}, [], (set(), False, False), {tid}, {})
    assert _parked_note(host, bound_note)["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]


@pytest.mark.parametrize("source", ["result", "park_task"])
def test_note_resumed_after_aborted_update_keeps_original_folder(host, bound_note, monkeypatch, source):
    from ouroboros import budget_pause
    from ouroboros.agent import OuroborosAgent
    from ouroboros.workspace_admission import room_chat_lens_dir
    from supervisor import queue, restart_retention, state, worker_chat_lane, workers

    tid = bound_note.tid
    monkeypatch.setattr(restart_retention, "_update_returns", {})
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    monkeypatch.setattr(queue, "publish_queue_snapshot", lambda *a, **kw: True)
    if source == "result":
        actor = SimpleNamespace(env=SimpleNamespace(drive_root=host.root))
        assert OuroborosAgent._persist_running_record(actor, bound_note.task)
    pause = _request_note_pause(host.root, tid, monkeypatch,
                                park_task=bound_note.task if source == "park_task" else None)
    row = budget_pause.budget_pause_row(host.root, tid)
    budget_pause.set_budget_pause(host.root, tid, {**row, "state": budget_pause.STATE_PAUSED})
    bound_note.first.proc.is_alive = lambda: False
    with queue._queue_lock:
        batch = restart_retention.capture_update_returns(host.root, queue.RUNNING, workers.WORKERS, return_ids=[tid])
        batch["quiesced"] = True
        queue.RUNNING[tid][restart_retention.RETAINED_FOR_BOOT] = True
        assert restart_retention.recover_aborted_update(host.root, queue.RUNNING, queue.PENDING)
    [task] = queue.PENDING
    assert task["_budget_pause"]["checkpoint"]["pause_id"] == pause["pause_id"]
    assert queue.resume_budget_paused_task(tid)["ok"]
    assert task["_budget_pause_resume"]["pause_id"] == pause["pause_id"]
    retry = deepcopy(task)
    worker_chat_lane.prepare_conversation_task(None, retry, host.root)
    assert room_chat_lens_dir(host.root, retry["project_id"], basis=retry["_project_admission"]) == (bound_note.original, "")


@pytest.mark.parametrize("during", ["binding", "broadcast"])
def test_program_admission_leaves_cancellation_to_the_carrier(host, monkeypatch, during):
    from concurrent.futures import CancelledError
    from supervisor.worker_chat_lane import prepare_conversation_task

    task = _received_turn(host)
    cancel = Mock(side_effect=CancelledError)
    if during == "binding":
        monkeypatch.setattr(projects_registry, "bind_task_to_project", cancel)
    with pytest.raises(CancelledError):
        prepare_conversation_task(None, task, host.root, broadcast=cancel)
    cancel.assert_called_once()
    assert bool(_project_of(host, task)) is (during == "broadcast")


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed-meanwhile"])
def test_a_refused_acts_turn_binds_its_open_project_and_says_nothing_in_a_closed_one(host, monkeypatch, closed):
    """The program opened it (``steering.return_letters``) and nobody waits for it: a Project closed before its first
    step stays closed, and no row speaks of a note or a failure there."""
    import queue

    from ouroboros import agent_task_pipeline
    from ouroboros.task_results import load_task_result
    from supervisor import worker_chat_lane

    monkeypatch.setattr(agent_task_pipeline, "_run_post_task_processing_async", lambda *_a, **_k: None)
    letter = "[From the program that runs me, not from my human]\nNote to example-work was not delivered."
    metadata = {"project_id": "harbor", "work_kind": "owner", "act_refused": "example-token"}
    if not closed:
        assert _project_of(host, _first_step(host, (host.room, letter, {"task_metadata": metadata}))) == "harbor"
        return
    _close(host)
    task = worker_chat_lane._seed_task(host.room, letter, None, None, metadata)
    with pytest.raises(worker_chat_lane.ConversationRefusal) as refused:
        worker_chat_lane.prepare_conversation_task(SimpleNamespace(), task, host.root)
    assert refused.value.code == "act_refused_room_closed" and _is_closed(host)
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=host.root, repo_dir=host.root, drive_path=lambda p: host.root / p),
                            memory=None, llm=None, tools=SimpleNamespace(_ctx=None))
    frames = queue.Queue()
    worker_chat_lane.refusal_terminal(actor, task, refused.value, frames)
    assert not [row for row in frames.queue if row.get("type") == "send_message" and str(row.get("text") or "").strip()]
    assert load_task_result(host.root, task["id"])["status"] == "completed"


def _say_everything(host, tid):
    """Each kind of row a turn can show, its own stored card included; returns the types of the frames the app drew."""
    from ouroboros.card_store import write_card
    from ouroboros.owner_quiz import record_asked
    from supervisor.card_delivery import send_card

    host.frames.clear()
    host.published.clear()
    quiz, options, assumed = f"q-{tid}", ["First", "Second"], "The first one."
    message_bus.send_with_budget(host.room, "Reading both.", is_progress=True, task_id=tid)
    message_bus.send_with_budget(host.room, "Both agree.", task_id=tid)
    record_asked(host.root, tid, quiz_id=quiz, question="Which one first?", options=options, assumption=assumed)
    card = write_card(host.root, chat_id=host.room, task_id=tid, title="Comparison", fallback_text="Both agree.",
                      kind="components", body={"components": [{"type": "markdown", "text": "Both agree."}]})
    shown = [
        host.bridge.send_photo(host.room, b"\x89PNG\r\n\x1a\n" + b"0" * 16, caption="A sketch", task_id=tid),
        host.bridge.send_links(host.room, [{"label": "Notes", "url": "https://example.com/"}], title="Notes",
                               task_id=tid),
        host.bridge.send_quiz(host.room, quiz, "Which one first?", [{"label": label} for label in options],
                              assumption=assumed, task_id=tid),
        send_card(host.bridge, card, host.room, task_id=tid, interactive=False)]
    assert all(sent for sent, _why in shown), shown
    host.bridge.send_quiz_state(quiz, tid, "answered", chat_id=host.room)
    host.bridge.send_chat_action(host.room, "typing", activity_id=tid)
    return [frame["type"] for frame in host.frames]


def test_a_turn_a_note_opened_shows_everything_in_the_app_and_nothing_to_the_rooms_connector(speaking):
    _accept(speaking)
    _hand_over(speaking)
    assert speaking.bridge.chat_transport(speaking.room) == BOUND  # the note neither takes nor clears the binding
    assert speaking.published == []

    answers = []
    speaking.bridge.subscribe_response(speaking.room, answers.append)
    drawn = _say_everything(speaking, "plain-turn")
    assert {topic for topic, _ in speaking.published} >= {
        event_bus.CHAT_OUTBOUND, event_bus.CHAT_PHOTO, event_bus.CHAT_LINKS, event_bus.CHAT_QUIZ,
        event_bus.CHAT_QUIZ_STATE, event_bus.CHAT_CARD, event_bus.CHAT_TYPING}
    assert all(event["transport"] == BOUND for _, event in speaking.published)
    assert answers == ["Both agree."]
    for tid in ("note-turn", "note-helper"):  # no event at all: a connector may mirror every one it hears
        assert _say_everything(speaking, tid) == drawn
        assert speaking.published == [] and answers == ["Both agree."]


def test_a_helper_still_waiting_to_start_has_its_scheduled_card_go_where_its_root_turn_speaks(speaking):
    """A helper's scheduled card is written while the helper still waits to start, before any record of it is live:
    the root the host stamped on the card decides, so a note-opened turn's helper stays in the app and a helper of my
    human's turn reaches the room's connector as before."""
    for root, heard in (("note-turn", []), ("plain-turn", [event_bus.CHAT_OUTBOUND])):
        speaking.published.clear()
        message_bus.send_with_budget(
            speaking.room, "Scheduled subagent waiting-helper: compare both", is_progress=True,
            task_id="waiting-helper", role="system", system_type="task_scheduled",
            progress_meta={"root_task_id": root, "parent_task_id": root, "delegation_role": "subagent"})
        assert [topic for topic, _ in speaking.published] == heard


@pytest.mark.parametrize("parked", [False, True], ids=["running", "parked"])
def test_a_finished_helpers_card_follows_its_root_turn_running_or_parked_in_the_queue(speaking, monkeypatch, parked):
    """A helper ends while its root waits parked in the queue (a budget pause, a sleep): the root's saved task still
    says who opened it, so a note-opened turn's helper card stays in the app and my human's turn's reaches the room's
    connector as before. The finished helper itself is no longer live."""
    from supervisor import queue

    if parked:
        monkeypatch.setattr(queue, "PENDING", [queue.RUNNING.pop(tid)["task"] for tid in ("plain-turn", "note-turn")])
    for root in ("note-turn", "plain-turn"):
        speaking.published.clear()
        message_bus.send_with_budget(
            speaking.room, "Subagent finished.", is_progress=True, task_id="done-helper", role="system",
            system_type="subagent_terminal_notice",
            progress_meta={"root_task_id": root, "parent_task_id": root, "delegation_role": "subagent",
                           "subagent_event": "completed", "subagent_task_id": "done-helper"})
        assert bool(speaking.published) is (root == "plain-turn"), (root, speaking.published)


def _activity(tid, after):
    """A typed delegated-activity record of ``tid``'s run, its seqs ``after`` to ``after + 2``: one message."""
    return {"v": 1, "task_id": tid, "run_id": "run-1", "after_seq": after, "through_seq": after + 2, "gaps": [],
            "source": {"kind": "run_events", "read_through": after + 2},
            "parts": [{"kind": "message", "text": "Comparing."}]}


def _saved(host, lineage):
    """The records the host saves while each turn runs: who opened it (``admission_author``), a helper's lineage."""
    for tid, facts in {"plain-turn": {"metadata": {"origin_suppressed": True}},
                       "note-turn": {"admission_author": AUTHOR}, **lineage}.items():
        write_task_result(host.root, tid, "running", chat_id=host.room, **facts)


def _ends(host, *task_ids):
    """These turns end (a completion, a deadline, a Stop): they leave the queue and their saved records settle, the
    terminal write merged over what each record already kept."""
    from supervisor import queue

    for tid in task_ids:
        queue.RUNNING.pop(tid, None)
        write_task_result(host.root, tid, "cancelled", result="Stopped.")


@pytest.mark.parametrize("ended", ["queued", "out_of_order"])
@pytest.mark.parametrize("root", ["note-turn", "plain-turn"])
def test_a_helpers_binding_retry_preserves_order_and_audience_after_stop(speaking, monkeypatch, root, ended):
    """A Stop can remove live rows before a retry. Typing goes first; queued completion waits for its own progress.
    Delegated activity reads exact saved origin, and ordinary progress keeps the program opener's local-only stamp."""
    from ouroboros import server_liveness, store, store_bindings
    from ouroboros.agent import OuroborosAgent
    from supervisor import events, events_chat_delivery, log_addressing, queue, workers
    from supervisor.event_observation import ObservedEventQueue

    helper, other = ("note-helper", "plain-helper") if root == "note-turn" else ("plain-helper", "note-helper")
    typing = ended == "queued"
    queue.RUNNING.setdefault("plain-helper", {"task": {"id": "plain-helper", "chat_id": speaking.room,
                                                       **LINEAGE["plain-helper"]}})
    _saved(speaking, LINEAGE)
    bus = ObservedEventQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: bus)
    monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *_: 0)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 10)
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda evt, _ctx: _ends(speaking, evt["task_id"]))
    for tid, after in ((helper, 0), (helper, 2), (other, 0)):
        bus.put({"type": "send_message", "chat_id": speaking.room, "task_id": tid, "text": "Comparing.",
                 "is_progress": True, "role": "system", "system_type": "host_progress",
                 "progress_meta": {"delegated_activity": _activity(tid, after), "narration": False, **LINEAGE[tid]}})
    for tid in ("note-turn", "plain-turn"):
        sender = log_addressing.task_event_queue(bus, queue.RUNNING[tid]["task"])
        agent = SimpleNamespace(_event_queue=sender, _current_task_id=tid, _current_chat_id=speaking.room,
                                _subagent_progress_meta=lambda _event: {})
        assert OuroborosAgent._emit_progress(agent, f"🔍 Searching: {tid}")
        if typing:
            OuroborosAgent._emit_typing_start(agent)
    for tid in (helper, root) if typing else ():
        bus.put({"type": "task_done", "task_id": tid})
    real, waits = store_bindings._current, []

    def current(*args, **kwargs):
        waits.append(store.bounded_wait(1))
        if len(waits) == 1:
            raise store.StoreBusy("database is locked", reason="contention")
        if ended == "out_of_order":
            assert not speaking.frames and not speaking.published, "retry precedes every delivery effect"
            _ends(speaking, helper, "note-turn", "plain-turn")
        return real(*args, **kwargs)

    monkeypatch.setattr(store_bindings, "_current", current)
    ctx = SimpleNamespace(DRIVE_ROOT=speaking.root, RUNNING=queue.RUNNING, bridge=speaking.bridge,
                          send_with_budget=message_bus.send_with_budget,
                          append_jsonl=lambda *_a, **_k: pytest.fail("delivery raised"))
    speaking.frames.clear()
    speaking.published.clear()
    server_liveness.drain_worker_events(bus, ctx, [time.monotonic(), {}, time.thread_time(), None],
                                        on_restart=lambda *_: pytest.fail("no restart here"))
    assert bus.qsize() == 0 and waits == [0, 0.25] and not {helper, root} & set(queue.RUNNING)
    activity = [(row["task_id"], row["after_seq"]) for frame in speaking.frames
                if (row := frame.get("delegated_activity"))]
    assert activity == [(helper, 0), (helper, 2), (other, 0)], "each shown in the app once, in order"
    ordinary = [(f["task_id"], f["role"], f["system_type"], f["chat_id"]) for f in speaking.frames
                if "Searching:" in f.get("content", "")]
    # The completion's tree barrier selects the terminating root's earlier progress ahead of the other root.
    turn_order = ("plain-turn", "note-turn") if typing and root == "plain-turn" else ("note-turn", "plain-turn")
    assert ordinary == [(tid, "system", "host_progress", speaking.room) for tid in turn_order]
    assert [f["activity_id"] for f in speaking.frames if f["type"] == "typing"] == (
        ["note-turn", "plain-turn"] if typing else [])
    shown = [(topic, event.get("task_id") or event.get("activity_id")) for topic, event in speaking.published]
    assert shown == ([(event_bus.CHAT_TYPING, "plain-turn")] if typing else []) + [
        (event_bus.CHAT_OUTBOUND, "plain-helper")] * (1 if root == "note-turn" else 2) + [
        (event_bus.CHAT_OUTBOUND, "plain-turn")]
    assert all(event["transport"] == BOUND for _, event in speaking.published)


@pytest.mark.parametrize("source", ["body", "worker"])
@pytest.mark.parametrize("first", ["its_own", "another_trees"])
def test_a_helpers_frames_from_the_body_or_its_worker_keep_their_audience_after_stop(speaking, monkeypatch, first, source):
    """Both producers and a retained replay go through the strict late-audience seam, in order."""
    from functools import partial

    from ouroboros import delegate_feed, delegate_progress, server_liveness
    from ouroboros.agent import OuroborosAgent
    from ouroboros.subagent_messages import subagent_message_meta
    from supervisor import events_chat_delivery, log_addressing, queue, workers
    from supervisor.event_observation import ObservedEventQueue

    queue.RUNNING["plain-helper"] = {"task": {"id": "plain-helper", "chat_id": speaking.room,
                                              **LINEAGE["plain-helper"]}}
    _saved(speaking, LINEAGE)
    bus = ObservedEventQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: bus)
    monkeypatch.setattr(delegate_feed, "_bus", lambda: bus)
    monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *_: 0)
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})

    def worker(tid):
        """The helper's progress channel as its worker binds it, on its task endpoint over the bus."""
        row = queue.RUNNING[tid]["task"]
        agent = SimpleNamespace(_last_progress_ts=None, _event_queue=log_addressing.task_event_queue(bus, row),
                                _current_chat_id=speaking.room, _current_task_id=tid,
                                tools=SimpleNamespace(_ctx=SimpleNamespace()))
        agent._emit_progress = partial(OuroborosAgent._emit_progress, agent)
        return OuroborosAgent._bind_task_progress(agent, tid, speaking.room,
                                                  subagent_message_meta(row, task_id=tid, event="progress"), 0)

    targets = delegate_feed.live_tasks(list(LINEAGE))
    channels = {tid: delegate_feed.publisher(tid, target) if source == "body" else worker(tid)
                for tid, target in targets.items()}
    replays = {tid: worker(tid) for tid in LINEAGE}  # bound while their turns live, used once those have ended
    order = ([("note-helper", 0), ("note-helper", 2), ("plain-helper", 0)] if first == "its_own"
             else [("plain-helper", 0), ("note-helper", 0), ("note-helper", 2)])
    for tid, after in order:
        channels[tid]("Comparing.", delegated_activity=_activity(tid, after))
    _ends(speaking, *LINEAGE, "note-turn", "plain-turn")
    for tid, replay in replays.items():
        assert delegate_progress._hand_over(SimpleNamespace(emit_progress_fn=replay),
                                            [(_activity(tid, 4), lambda: None)], "retained")
    ctx = SimpleNamespace(DRIVE_ROOT=speaking.root, RUNNING=queue.RUNNING, send_with_budget=message_bus.send_with_budget,
                          append_jsonl=lambda *_a, **_k: pytest.fail("delivery raised"))
    speaking.published.clear()
    server_liveness.drain_worker_events(bus, ctx, [time.monotonic(), {}, time.thread_time(), None],
                                        on_restart=lambda *_: pytest.fail("no restart here"))
    assert bus.qsize() == 0
    shown = [(frame["delegated_activity"]["task_id"], frame["delegated_activity"]["after_seq"])
             for frame in speaking.frames if frame.get("delegated_activity")]
    assert shown == [*order, ("note-helper", 4), ("plain-helper", 4)], "each shown in the app once, in order"
    assert [event["task_id"] for topic, event in speaking.published if topic == event_bus.CHAT_OUTBOUND] == [
        "plain-helper", "plain-helper"]
    assert not [event for _topic, event in speaking.published
                if {event.get("task_id"), event.get("activity_id")} & {"note-helper", "note-turn"}]


@pytest.mark.parametrize("record", ["saved", "missing", "busy", "another_root", "incomplete"])
def test_a_late_typed_frame_reaches_the_connector_only_from_my_humans_saved_turn(speaking, monkeypatch, record):
    """Read exact saved lineage, not the frame's root hint. Missing, incomplete, busy and program stay in the app."""
    from ouroboros import store, task_results
    from supervisor import queue

    tid = "note-helper" if record == "another_root" else "plain-helper"
    if record in ("missing", "incomplete"):
        for ended in ("note-helper", "note-turn", "plain-turn"):
            queue.RUNNING.pop(ended)
        if record == "incomplete":
            write_task_result(speaking.root, "plain-turn", "cancelled", chat_id=speaking.room, result="Stopped.")
            write_task_result(speaking.root, tid, "cancelled", chat_id=speaking.room, **LINEAGE[tid])
    else:
        _saved(speaking, LINEAGE)
        _ends(speaking, *LINEAGE, "note-turn", "plain-turn")
        settled = {turn: task_results.load_task_result(speaking.root, turn, strict=True)
                   for turn in ("note-turn", "plain-turn", tid)}
        assert [(settled[turn]["status"], settled[turn].get("admission_author")) for turn in ("note-turn", "plain-turn")
                ] == [("cancelled", AUTHOR), ("cancelled", None)], "each terminal write merged over who opened it"
        assert settled[tid]["root_task_id"] == LINEAGE[tid]["root_task_id"]
    if record == "busy":
        def busy(*_a, **_k):
            raise store.StoreBusy("database is locked", reason="contention")

        monkeypatch.setattr(task_results, "read_document", busy)
    speaking.published.clear()
    message_bus.send_with_budget(
        speaking.room, "Comparing.", is_progress=True, task_id=tid, role="system", system_type="host_progress",
        progress_meta={"delegated_activity": _activity(tid, 0), "narration": False, **LINEAGE["plain-helper"]})
    assert [frame["task_id"] for frame in speaking.frames if frame.get("delegated_activity")] == [tid]
    assert [topic for topic, _ in speaking.published] == ([event_bus.CHAT_OUTBOUND] if record == "saved" else [])


def test_live_progress_and_typing_need_no_saved_turn_read(speaking, monkeypatch):
    from ouroboros import task_results, task_status

    def unexpected(*_a, **_kw):
        pytest.fail("live progress should not read a saved task body")

    monkeypatch.setattr(task_results, "load_task_result", unexpected)
    monkeypatch.setattr(task_status, "load_effective_task_result", unexpected)
    for tid in ("plain-turn", "note-helper"):
        message_bus.send_with_budget(speaking.room, "Reading.", is_progress=True, task_id=tid, role="system")
        speaking.bridge.send_chat_action(speaking.room, "typing", activity_id=tid)
    assert [(topic, e.get("task_id") or e.get("activity_id")) for topic, e in speaking.published] == [
        (event_bus.CHAT_OUTBOUND, "plain-turn"), (event_bus.CHAT_TYPING, "plain-turn")]


def test_skill_lifecycle_synthetic_card_is_not_a_delegated_turn(speaking, monkeypatch):
    from ouroboros import skill_lifecycle_queue as lifecycle
    from supervisor import worker_chat_lane

    monkeypatch.setattr(worker_chat_lane, "_WORKER_BUS", None)
    for key, value in (("_events", lifecycle._events.copy()), ("_dedupe_jobs", {}), ("_lock", None), ("_active", None)):
        monkeypatch.setattr(lifecycle, key, value)

    async def review():
        return "reviewed"

    assert asyncio.run(lifecycle.run_lifecycle_job(kind="review", target="weather", chat_id=speaking.room,
                                                    runner=review)) == "reviewed"
    cards = [event for topic, event in speaking.published
             if topic == event_bus.CHAT_OUTBOUND and event.get("system_type") == "skill_lifecycle"]
    assert cards and cards[-1]["lifecycle"]["status"] == "succeeded"
    assert all(event["task_id"].startswith("skill_lifecycle_review_weather_") and event["transport"] == BOUND
               for event in cards)


def test_settling_a_turn_preserves_who_opened_it_for_late_quiz_updates(speaking):
    from supervisor import queue

    for tid in ("plain-turn", "note-turn"):
        task = queue.RUNNING.pop(tid)["task"]
        write_task_result(speaking.root, tid, "running", chat_id=speaking.room,
                          admission_author=task.get("admission_author"))
        write_task_result(speaking.root, tid, "completed", result="Finished.")
        speaking.published.clear()
        speaking.bridge.send_quiz_state(f"q-{tid}", tid, "answered", chat_id=speaking.room)
        assert [topic for topic, _ in speaking.published] == ([event_bus.CHAT_QUIZ_STATE] if tid == "plain-turn" else [])


def test_a_note_opened_turn_still_answers_relayed_words_and_keeps_its_start_receipts_in_the_app(speaking):
    from supervisor.events_project_routing import _publish_routing_ack

    message_bus.send_with_budget(speaking.room, "It agrees.", task_id="note-turn",
                                 progress_meta={"reply_to_relay": "relay-1"})
    assert [topic for topic, _ in speaking.published] == [event_bus.CHAT_OUTBOUND]
    for tid, heard in (("plain-turn", 1), ("note-turn", 0)):
        speaking.frames.clear()
        speaking.published.clear()
        _publish_routing_ack(
            SimpleNamespace(DRIVE_ROOT=speaking.root, bridge=speaking.bridge),
            {"chat_id": speaking.room, "client_message_id": "m1", "objective_author": {"kind": "task", "task_id": tid}},
            {"action": "promote_chat_to_task", "target": "work-1", "status": "scheduled"})
        assert (len(_receipts(speaking)), len(speaking.published)) == (1, heard)


def test_a_connectors_words_pass_by_a_turn_a_note_opened_and_my_humans_reach_it(host):
    _works(host, "note-turn", reads=False, admission_author=AUTHOR)
    host.bridge.enqueue_local_message("Is it done?", chat_id=host.room, source="telegram", client_message_id="tg-1",
                                      transport=BOUND)
    _hand_over(host)
    [(_, text, ingress)] = host.opened  # a turn of its own, which answers where it was asked
    assert text == "Is it done?" and "admission_author" not in ingress
    assert "tg-1:note-turn" not in {entry["msg_id"] for entry in _mail(host, "note-turn")}
    _says(host, "Show me the difference.", "owner-2")
    assert "owner-2:note-turn" in {entry["msg_id"] for entry in _mail(host, "note-turn")}
    assert len(host.opened) == 1


def test_a_review_without_a_mail_loop_is_no_reader_of_a_note_or_my_humans_words(host):
    _works(host, "review-1", reads=False, type="deep_self_review")  # ``/review`` never drains its mail
    _accept(host)
    _hand_over(host)
    _says(host, "Is the review done?", "owner-3")
    assert [text for _, text in _turns(host)] == [WORDS, "Is the review done?"]  # each its own turn, none lost
    assert _mail(host, "review-1") == []


@pytest.mark.parametrize("from_connector", [False, True], ids=["app", "connector"])
def test_in_main_a_connectors_words_pass_by_a_turn_a_note_opened_too(monkeypatch, from_connector):
    """Main's sibling of the Project rule above: the candidate filter with the real ``_opened_by_note``."""
    from ouroboros import server_owner_routing as routing

    delivered = []
    monkeypatch.setattr(routing, "_owner_turn_key", lambda *_a: "owner:1")
    monkeypatch.setattr(routing, "_owner_turn_closed", lambda *_a: False)
    monkeypatch.setattr(routing, "_deliver_to_reader",
                        lambda _ctx, row, *_a, **_kw: delivered.append(row["task_id"]) or row["task_id"])
    for tid, facts in (("note-turn", {"admission_author": AUTHOR}), ("owner-turn", {})):
        ctx = SimpleNamespace(RUNNING={tid: {"task": {"id": tid, "chat_id": 1, **facts}, "attempt": 1}})
        roots = SimpleNamespace(gap="", rows=lambda chat_id=None, tid=tid: [{"task_id": tid, "room_reader": True}])
        reached = routing._route_main_followup(ctx, 1, "Is it done?", "m-" + tid, task_metadata={}, roots=roots,
                                               from_connector=from_connector)
        assert reached == ("" if from_connector and facts else tid)  # its own turn answers where it was asked
    assert delivered == (["owner-turn"] if from_connector else ["note-turn", "owner-turn"])


@pytest.mark.parametrize("source", ["web", "skill:bridge"])
def test_main_routing_knows_whether_a_connector_sent_the_words(host, monkeypatch, source):
    from ouroboros import server_owner_routing as routing

    seen = []
    monkeypatch.setattr(routing, "_route_main_followup", lambda *_a, **kw: seen.append(kw["from_connector"]) or "")
    if source == "web":
        host.bridge.handle_web_message("Is it done?", client_message_id="main-1")
    else:  # Host Service ``/chat/inject`` hands a granted skill's owner words over this way
        host.bridge.enqueue_local_message("Is it done?", chat_id=1, source=source, client_message_id="main-1")
    _hand_over(host)
    assert seen == [source != "web"] and len(host.opened) == 1  # no reader took them: their own turn


def test_an_update_saves_a_notes_turn_like_my_humans_words_and_says_so_in_the_app_alone(monkeypatch, tmp_path):
    from supervisor import queue, worker_chat_lane, workers

    told, saved = [], []
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "send_with_budget", lambda *_, **sent: told.append(sent.get("local_only", False)))
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt", lambda task, **_k: saved.append(task) or task)
    for number, author in enumerate((None, AUTHOR)):
        task = {"id": f"turn-{number}", "chat_id": 7, "text": "x", "_is_direct_chat": True,
                **({"admission_author": author} if author else {})}
        worker_chat_lane._defer_chat_for_restart(task, 7, {"client_message_id": f"m-{number}"}, "")
    assert told == [False, True] and [task["_execution_owner"]["lane"] for task in saved] == ["conversation"] * 2


def _shown_after_a_reload(host, chat):
    """Whether this room's history, as the page reads it again, holds the note."""
    from ouroboros.gateway.history import make_chat_history_endpoint

    request = SimpleNamespace(query_params={"chat_id": str(chat)})
    answer = asyncio.run(make_chat_history_endpoint(host.root)(request))
    assert answer.status_code == 200  # a refused read is an empty list too
    return any(WORDS.strip() in str(item.get("text")) for item in json.loads(answer.body)["messages"])


@pytest.mark.parametrize("later", [None, _lose_row, _delete], ids=["kept", "row_lost", "deleted"])
def test_a_project_note_stays_out_of_main_live_and_after_a_reload(host, later):
    row = _accept(host)
    if later:
        later(host)
    _hand_over(host)
    [frame] = [frame for frame in host.frames if frame.get("type") == "chat"]
    assert (frame["chat_id"], frame["content"]) == (host.room, WORDS)
    # What the page's Main refuses it by, its Project still registered or not (chat_activity.mainThreadAccepts).
    assert (frame["kind"], frame["role"], frame["source"]) == ("room_echo", "user", "web")
    assert frame["ingress_accepted"] is True and row["kind"] == "room_echo"
    (host.root / "logs").mkdir(exist_ok=True)
    (host.root / "logs" / "progress.jsonl").touch()
    assert not _shown_after_a_reload(host, 1)
    if later is None:  # the same search finds the note where it belongs
        assert frame["project_thread"] is True and _shown_after_a_reload(host, host.room)


def _torn_after_the_object(monkeypatch, mailbox_name):
    """An append to ``mailbox_name`` lands its whole JSON object (after the record boundary the real append keeps)
    but not the newline that confirms it, and reports False, as ``append_jsonl`` does after a torn write. Every other
    append is the real one."""
    from ouroboros import owner_mailbox
    from ouroboros.utils import machine_json

    real = owner_mailbox.append_jsonl

    def append(path, entry, **kw):
        if path.name != mailbox_name:
            return real(path, entry, **kw)
        path.parent.mkdir(parents=True, exist_ok=True)  # append_jsonl owns the first write's directory
        torn = path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n")
        with path.open("ab") as handle:
            handle.write((b"\n" if torn else b"") + machine_json(entry).encode("utf-8"))
        return False

    monkeypatch.setattr(owner_mailbox, "append_jsonl", append)


def test_a_note_whose_append_is_unconfirmed_stays_with_its_reader_and_opens_no_second_turn(host, monkeypatch):
    """The note's object landed whole without its newline; the reader's drain reads it, so a turn of its own would
    answer it twice. Its receipt says unconfirmed. A definite refusal (no append began: the reader's intake closed)
    still opens the note's own turn: ``test_a_note_joins_a_reader_only_while_this_handoff_may_still_read[closed]``."""
    _works(host, "reader-1")
    _torn_after_the_object(monkeypatch, "reader-1.jsonl")
    row = _accept(host)
    _hand_over(host)
    assert not (host.root / "memory" / "owner_mailbox" / "reader-1.jsonl").read_bytes().endswith(b"\n")
    [letter] = _mail(host, "reader-1")
    assert letter["text"] == WORDS and letter["provenance"] == PROVENANCE_AGENT_NOTE
    assert host.opened == [] and host.published == []
    [receipt] = _receipts(host)
    assert (receipt["action"], receipt["target"], receipt["status"], receipt["client_message_id"]) == (
        "mailbox_delivery", "reader-1", "unconfirmed", row["client_message_id"])


def test_only_a_task_message_that_asks_raises_on_an_unconfirmed_append_and_a_refusal_writes_nothing(tmp_path,
                                                                                                   monkeypatch):
    from ouroboros.owner_mailbox import MailboxWriteUnconfirmed, write_task_message

    mailbox = tmp_path / "memory" / "owner_mailbox" / "reader-1.jsonl"
    note = {"author": AUTHOR["author"]}
    assert write_task_message(tmp_path, "Refused.", "reader-1", source_task_id="", provenance=PROVENANCE_AGENT_NOTE,
                              agent_note=note, admit=lambda: False, raise_on_unconfirmed=True) is False
    assert not mailbox.exists() or mailbox.read_bytes() == b""  # a definite refusal: nothing to read, no raise
    _torn_after_the_object(monkeypatch, "reader-1.jsonl")
    with pytest.raises(MailboxWriteUnconfirmed) as unconfirmed:
        write_task_message(tmp_path, "Torn.", "reader-1", source_task_id="", provenance=PROVENANCE_AGENT_NOTE,
                           agent_note=note, raise_on_unconfirmed=True)
    assert unconfirmed.value.task_id == "reader-1"
    # Every other sender keeps its contract: False, never an exception.
    assert write_task_message(tmp_path, "Torn again.", "reader-1", source_task_id="sender") is False
    assert [entry["text"] for entry in drain_owner_entries(tmp_path, "reader-1")] == ["Torn.", "Torn again."]


@pytest.mark.parametrize("teller, heard", [("plain-turn", True), ("note-turn", False), ("note-helper", False)])
def test_a_note_a_program_turn_tells_another_work_stays_in_the_app(speaking, teller, heard):
    """``tell_task`` from a turn a note opened (or its helper) is that turn's own output: the receiving work's room
    draws it, its connector hears nothing. An ordinary teller's note still reaches the room's connector, and the
    receiving work's answer to relayed owner words still goes where they were said
    (``test_a_note_opened_turn_still_answers_relayed_words_and_keeps_its_start_receipts_in_the_app``)."""
    from ouroboros.owner_relay import publish_relay, write_relay

    write_task_result(speaking.root, "receiver", "running", chat_id=speaking.room, origin_message_text="Receiver")
    entry, _ = write_relay(speaking.root, "receiver", relay_id=f"r-{teller}", note="Compare both runs.", quotes=[],
                           chat_id=speaking.room, teller_task_id=teller)
    answers = []
    speaking.bridge.subscribe_response(speaking.room, answers.append)
    speaking.frames.clear()
    speaking.published.clear()
    publish_relay(speaking.root, "receiver", entry, speaking.bridge)
    [frame] = [frame for frame in speaking.frames if frame.get("type") == "chat"]
    assert (frame["chat_id"], frame["content"], frame["system_type"]) == (speaking.room, "Compare both runs.",
                                                                          "relay_entry")
    outbound = [event for topic, event in speaking.published if topic == event_bus.CHAT_OUTBOUND]
    assert [event["transport"] for event in outbound] == ([BOUND] if heard else [])
    assert answers == (["Compare both runs."] if heard else [])
