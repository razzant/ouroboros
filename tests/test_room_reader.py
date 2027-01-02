"""Ordinary room readers, their admissions and holds."""
from types import SimpleNamespace

import pytest

from ouroboros.room_reader import is_reading
from ouroboros.server_routing_context import _addressable_root_tasks


@pytest.mark.parametrize("fields,running,expected", [
    ({}, True, True), ({}, False, False), ({"_owner_hold": True}, True, False),
    ({"_project_admission_restore_hold": {"reason": "verify"}}, True, False),
    ({"_cancel_intent_authority_hold": {"reason": "unreadable"}}, True, False),
    ({"_budget_pause": {"status": "paused"}}, True, False),
    ({"owner_wait": {"state": "waiting", "kind": "quiz"}}, True, True),
])
def test_structural_reader_state(tmp_path, fields, running, expected):
    assert is_reading(tmp_path, "work", {"id": "work", **fields}, running=running, fences={}) is expected


BINDING = "binding-1"
RELATION = {"presence_binding_relation": {"binding_id": BINDING}}  # the owner's work related to a place
AUTHORITY = {"presence_binding_authority": {"binding_id": BINDING}}  # work acting for a place, or an old owner root
DOOR = {"origin_message_ref": {"chat_id": 1, "client_message_id": "owner-late-answer", "ts": "2026-10-29T13:00:00Z"}}


@pytest.mark.parametrize("record,visible", [
    ({}, True),
    ({"metadata": RELATION}, True),  # a late answer's root, as admission writes it now
    ({"metadata": {"work_kind": "owner", **AUTHORITY}, **DOOR}, True),  # an old one: the owner door's stamp at top level
    ({"metadata": {**AUTHORITY, **DOOR}}, True), ({"metadata": {**AUTHORITY, "origin_suppressed": True}}, True),
    ({"metadata": AUTHORITY}, False),  # a place's delegated work: authority alone
    ({"metadata": AUTHORITY, "parent_task_id": "parent", **DOOR}, False),
    ({"metadata": AUTHORITY, "delegation_role": "subagent", **DOOR}, False),
    ({"metadata": {**AUTHORITY, **RELATION}}, False),  # several carriers never widen
    ({"metadata": {"presence_binding_relation": "malformed"}}, False),  # it narrows to nothing, never widens
    ({"metadata": {"presence": {"binding_id": BINDING}}, **DOOR}, False),  # a speaker stays a speaker
    ({"_presence_turn": True}, False),
    ({"task_contract": {"capability_ceiling": {}}}, False),  # a lost carrier under a Presence ceiling
    ({"_execution_owner": {"kind": "direct", "executor": "inline_call"}}, False),  # a live call keeps its own intake
])
def test_an_owner_visible_reader_is_decided_by_the_whole_record(record, visible):
    from ouroboros.room_reader import owner_visible_reader

    assert owner_visible_reader({"id": "work", "chat_id": 1, "delegation_role": "root", **record}) is visible


def test_only_a_work_with_a_tool_loop_drains_mail():
    from ouroboros.room_reader import drains_mail

    assert drains_mail({"type": "task"}) and drains_mail({})
    assert not drains_mail({"type": "deep_self_review"}) and not drains_mail({"type": "Deep_Self_Review"})


def test_the_hold_keys_readers_judge_are_the_ones_the_dispatcher_writes_and_refuses():
    """One predicate, backed by its producers: the real writer's key, the dispatcher's own refusal and the restore's
    cancel-authority field. A key no producer writes is no hold."""
    from ouroboros.project_admission import hold_unreadable_result
    from ouroboros.room_reader import DISPATCH_HOLDS, dispatch_held
    from supervisor import queue, worker_assignment, workers

    written = {"id": "project-work", "project_id": "p"}
    assert hold_unreadable_result(written) is True  # the Project producer writes its own key
    assert [key for key in written if key.endswith("_hold")] == ["_project_admission_restore_hold"]
    assert dispatch_held(written) and "_project_admission_restore_hold" in DISPATCH_HOLDS
    assert workers._CANCEL_INTENT_AUTHORITY_HOLD_FIELD in DISPATCH_HOLDS
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD

    # The dispatcher refuses exactly these rows; a host admission writes the last while its receipt is undecided.
    for key in ("_owner_hold", "_project_admission_restore_hold", ADMISSION_RECEIPT_HOLD):
        with queue._queue_lock:
            assert worker_assignment._candidate_ineligible(queue, {"id": "queued", key: {"reason": "x"}}, 5.0, {}) is True
        assert key in DISPATCH_HOLDS
    assert not dispatch_held({"_project_admission_hold": {"reason": "no producer writes this key"}})
    assert not dispatch_held({"_owner_hold": None, "_project_admission_restore_hold": {}})


def test_restored_direct_root_stays_addressable_but_queued_root_does_not_read(tmp_path):
    task = {"id": "restored", "chat_id": 1, "drive_root": str(tmp_path), "_is_direct_chat": True}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[task], BUDGET_ROOT_FENCES={})
    rows = _addressable_root_tasks(ctx, 1)
    assert rows[0]["task_id"] == "restored" and rows[0]["room_reader"] is False
    ctx.RUNNING, ctx.PENDING = {"restored": {"task": task}}, []
    assert _addressable_root_tasks(ctx, 1)[0]["room_reader"] is True


@pytest.mark.parametrize("hold", ["_owner_hold", "_project_admission_restore_hold", "_cancel_intent_authority_hold",
                                  "_admission_receipt_hold"])
def test_the_routing_roster_names_a_held_root_no_room_reader(tmp_path, hold):
    task = {"id": "held", "chat_id": 1, "drive_root": str(tmp_path), hold: {"reason": "x"}}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"held": {"task": task}}, PENDING=[], BUDGET_ROOT_FENCES={})
    (row,) = _addressable_root_tasks(ctx, 1)
    assert row["task_id"] == "held" and row["room_reader"] is False, "listed and addressable, but it reads nothing now"


@pytest.mark.parametrize("hold_at_admission", [False, True])
def test_room_intake_rechecks_the_current_task_after_staging(tmp_path, monkeypatch, hold_at_admission):
    from ouroboros import server_owner_routing as routing
    from ouroboros.projects_registry import create_project
    from ouroboros.owner_mailbox import drain_owner_entries
    from supervisor import queue as q
    from tests.test_project_routing_v664 import _ctx
    room = create_project(tmp_path, "reader-race")
    task = {"id": "reader", "chat_id": room["chat_id"], "drive_root": str(tmp_path)}
    ctx = _ctx(tmp_path, running={"reader": {"task": task}})
    stage = routing._stage_mailbox_attachments

    def race(*args):
        assert not q._queue_lock._is_owned()
        with q._queue_lock:
            task["_owner_hold"] = hold_at_admission
        return stage(*args)

    monkeypatch.setattr(routing, "_stage_mailbox_attachments", race)
    result = routing._route_project_chat_to_running_task(ctx, room["chat_id"], "followup", "reader-race")
    assert result == ("" if hold_at_admission else "reader")
    assert [e["text"] for e in drain_owner_entries(tmp_path, "reader")] == ([] if hold_at_admission else ["followup"])


@pytest.mark.parametrize("case", ["alone", "second", "closed", "opens", "ends", "main"])
def test_only_a_reading_project_call_takes_or_competes_for_text_and_files(tmp_path, monkeypatch, case):
    from pathlib import Path
    from threading import Lock

    from ouroboros import server_owner_routing as routing
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project
    from supervisor import active_activity

    chat = 1 if case == "main" else create_project(tmp_path, "call-room")["chat_id"]
    room = {} if chat == 1 else {"project_id": "call-room"}
    task = {"id": "call", "chat_id": chat, "_is_direct_chat": True, **room,
            "metadata": {**room, "execution_transport": {"kind": "live_conversation", "call_id": "audio"}},
            "_execution_owner": {"kind": "direct", "lane": "conversation", "executor": "inline_call"}}
    actor = SimpleNamespace(_busy=True, _current_chat_id=chat, _current_task_id="call", _task_started_ts=5.0,
                            _current_task_metadata=task["metadata"], _owner_message_admission_lock=Lock(),
                            _accepting_owner_messages=case not in ("closed", "opens"), _owner_message_generation=0)
    registry = active_activity.DirectActivityRegistry()
    monkeypatch.setattr(active_activity, "get_direct_activity_registry", lambda: registry)
    registry.register("call", chat, actor=actor, **room).executor = "inline_call"
    running = {"call": {"task": task, "lane": "conversation", "executor": "inline_call"}}
    if case in ("second", "closed", "opens"):
        running["reader"] = {"task": {"id": "reader", "chat_id": chat, **room}}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, PENDING=[])
    route = routing._route_main_followup if chat == 1 else routing._route_project_chat_to_running_task
    source = tmp_path / "note.txt"
    source.write_text("details", encoding="utf-8")
    stage, staged = routing._stage_mailbox_attachments, []

    def change_intake(*args):
        result = stage(*args)
        staged.append(Path(result[1][0]["abs_path"]))
        if case in ("opens", "ends"):
            actor._accepting_owner_messages = case == "opens"
        return result

    monkeypatch.setattr(routing, "_stage_mailbox_attachments", change_intake)
    target = route(ctx, chat, "typed", "more", task_metadata={"chat_attachment_uploads": [{"path": str(source)}]})
    assert target == {"alone": "call", "closed": "reader"}.get(case, "")
    assert actor._owner_message_generation == int(target == "call")
    assert [path.exists() for path in staged] == ([] if case in ("second", "main") else [bool(target)])
    mail = [(tid, row) for tid in running for row in drain_owner_entries(tmp_path, tid)]
    assert [tid for tid, _ in mail] == ([target] if target else [])
    if target:
        assert mail[0][1]["text"].startswith("typed")
        assert Path(mail[0][1]["attachment_manifest"][0]["abs_path"]).read_bytes() == source.read_bytes()


@pytest.mark.parametrize("state", ["held", "pending", "budget", "review", "sealed"])
@pytest.mark.parametrize("revived", [False, True])
def test_nonreader_needs_no_opening_but_can_return_during_staging(tmp_path, monkeypatch, state, revived):
    from ouroboros import room_membership, server_owner_routing as routing
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project
    from supervisor import queue

    chat = create_project(tmp_path, "here")["chat_id"]
    reader = {"id": "reader", "chat_id": chat, "project_id": "here"}
    other = {**reader, "id": "other", "metadata": {"objective_author": {"kind": "task", "task_id": "lost"}}}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"reader": {"task": reader}}, PENDING=[])
    if state == "pending":
        ctx.PENDING.append(other)
    else:
        other.update({"held": {"_owner_hold": True}, "budget": {"_budget_pause": {"reason": "budget"}},
                      "review": {"type": "deep_self_review"}, "sealed": {}}[state])
        if state == "sealed":
            monkeypatch.setattr(queue, "ACCEPTANCE_FENCES", {"other": {"status": "sealed"}})
        ctx.RUNNING["other"] = {"task": other}
    monkeypatch.setattr(room_membership, "_opening_record", lambda *_: pytest.fail("read a nonreader's opening"))
    stage = routing._stage_mailbox_attachments

    def release(*args):
        if revived:
            for key in ("_owner_hold", "_budget_pause", "type"):
                other.pop(key, None)
            if state == "pending":
                ctx.RUNNING["other"] = {"task": ctx.PENDING.pop()}
            if state == "sealed":
                queue.ACCEPTANCE_FENCES.pop("other")
        return stage(*args)

    monkeypatch.setattr(routing, "_stage_mailbox_attachments", release)
    assert routing._route_project_chat_to_running_task(ctx, chat, "more", "msg") == ("" if revived else "reader")
    assert [row["text"] for row in drain_owner_entries(tmp_path, "reader")] == ([] if revived else ["more"])
    assert not drain_owner_entries(tmp_path, "other")


@pytest.mark.parametrize("address", ["string", "missing", "bool", "float", "fraction"])
def test_a_project_claim_needs_an_exact_opening_address_in_mail_and_hints(tmp_path, address):
    from ouroboros import server_owner_routing as routing
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.project_admission import project_scope_admission
    from ouroboros.projects_registry import create_project

    chat = create_project(tmp_path, "here")["chat_id"]
    task = {"id": "reader", "project_id": "here", "_project_admission": project_scope_admission(tmp_path, project_id="here")}
    if address != "missing":
        task["chat_id"] = {"string": str(chat), "bool": True, "float": float(chat), "fraction": chat + 0.5}[address]
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"reader": {"task": task}}, PENDING=[])
    roots = routing.addressable_roots(ctx)
    assert [r["task_id"] for r in roots.rows(chat)] == (["reader"] if address == "string" else [])
    assert not roots.rows(1)
    target = routing._route_project_chat_to_running_task(ctx, chat, "typed", "m", roots=roots)
    hints = routing._decision_turn_metadata(ctx, chat, "m", {}, roots, decided_project_id="here")
    if address == "string":
        assert target == "reader" and [r["text"] for r in drain_owner_entries(tmp_path, "reader")] == ["typed"]
        assert [r["task_id"] for r in hints["current_chat"]["running_tasks"]] == ["reader"]
    else:
        assert target == "" and not drain_owner_entries(tmp_path, "reader")
        assert hints["routing_contract"]["live_roots_unavailable"] == "RoomMembershipUnconfirmed"
        assert not hints["project_routing_manifest"]["active_roots"]


@pytest.mark.parametrize("chat", [2, 777])
def test_registered_web_room_opens_then_joins_its_own_reader(tmp_path, monkeypatch, chat):
    from ouroboros import server_owner_routing as routing
    from ouroboros.owner_mailbox import drain_owner_entries
    from tests.test_project_routing_reads import _write
    from tests.test_project_routing_v664 import _ctx
    from tests.test_routing_root_snapshot import _route

    _write(tmp_path, [{"id": "small", "chat_id": chat}])
    opened = []
    ctx = _ctx(tmp_path, direct=lambda *args, **kw: opened.append((args[0], kw["task_metadata"])))
    monkeypatch.setattr(routing, "_record_routing_receipt", lambda *a, **kw: None)
    _route(ctx, "opening", chat)
    [(where, metadata)] = opened
    assert (where, metadata["project_id"]) == (chat, "small")
    assert "project_routing_manifest" in metadata and "main_routing_manifest" not in metadata
    ctx.RUNNING["turn"] = {"task": {"id": "turn", "chat_id": chat, "project_id": "small", "metadata": metadata}}
    _route(ctx, "correction", chat)
    assert len(opened) == 1
    assert [row["client_message_id"] for row in drain_owner_entries(tmp_path, "turn")] == ["correction"]


@pytest.mark.parametrize("arrival", ["running", "saved", "moved", "existing_move", "post_work", "helper", "presence", "other_room"])
@pytest.mark.parametrize("before_selection", [True, False], ids=["stale-roster", "during-staging"])
def test_only_a_competing_reader_invalidates_an_ordinary_delivery(tmp_path, monkeypatch, arrival, before_selection):
    from ouroboros import server_owner_routing as routing
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result
    from supervisor.conversation_lane import PREPARE_KEY, saved_opening
    from tests.test_project_routing_v664 import _ctx

    chat = create_project(tmp_path, "here")["chat_id"]
    other = create_project(tmp_path, "elsewhere")["chat_id"]
    task = {"id": "reader", "chat_id": chat, "project_id": "here"}
    ctx = _ctx(tmp_path, running={"reader": {"task": task}}, pending=[{"id": "q1"}, {"id": "q2"}])
    if arrival == "post_work":
        write_task_result(tmp_path, "done", "completed", result="Already answered")
        ctx.RUNNING["done"] = {"task": {**task, "id": "done"}}
    if arrival == "existing_move":
        ctx.RUNNING["second"] = {"task": {"id": "second", "chat_id": other, "project_id": "elsewhere"}}
    roots = routing.addressable_roots(ctx)
    assert [r["task_id"] for r in roots.rows(chat)] == ["reader"]

    def arrive():
        newcomer = {**task, "id": "second"}
        if arrival == "existing_move":
            bind_task_to_project(tmp_path, "second", "here", origin={"absent": "system"})
            return  # the queue has not changed
        if arrival == "saved":
            newcomer.update(_is_direct_chat=True, metadata={"origin_suppressed": True},
                            _execution_owner={"kind": "direct", "lane": "conversation"})
            newcomer[PREPARE_KEY] = {"reply_expected": True}
            assert saved_opening(newcomer)
            ctx.PENDING.append(newcomer)
            return
        if arrival == "helper":
            newcomer.update(delegation_role="subagent", parent_task_id="reader")
            ctx.PENDING.reverse()
            ctx.PENDING.append({**newcomer, "id": "waiting-helper"})
        elif arrival == "presence":
            newcomer["_presence_turn"] = True
        elif arrival == "post_work":
            return
        elif arrival in ("other_room", "moved"):
            newcomer.update(chat_id=other, project_id="elsewhere")
            if arrival == "moved":
                bind_task_to_project(tmp_path, "second", "here", origin={"absent": "system"})
        ctx.RUNNING["second"] = {"task": newcomer}

    if before_selection:
        arrive()
    else:
        stage = routing._stage_mailbox_attachments

        def race(*args):
            arrive()
            return stage(*args)

        monkeypatch.setattr(routing, "_stage_mailbox_attachments", race)
    result = routing._route_project_chat_to_running_task(ctx, chat, "correction", "msg", roots=roots)
    rival = arrival in ("running", "saved", "moved", "existing_move")
    assert result == ("" if rival else "reader")
    assert [row["text"] for row in drain_owner_entries(tmp_path, "reader")] == ([] if rival else ["correction"])
    assert not drain_owner_entries(tmp_path, "second")


@pytest.mark.parametrize("change", [
    "already-here", "here", "before-append", "elsewhere", "unchanged", "ended", "unknown",
    "reopen", "reopen-and-move", "reopen-elsewhere", "stay-closed", "move-closed",
])
def test_an_accepting_presence_author_can_join_the_room_while_files_are_staged(tmp_path, monkeypatch, change):
    from pathlib import Path
    from unittest.mock import Mock

    from ouroboros import conversation_lease as lease, owner_mailbox, server_owner_routing as routing
    from ouroboros.projects_registry import bind_task_to_project, create_project, project_id_for_task
    from tests._bindings import save_bindings

    chat = create_project(tmp_path, "here")["chat_id"]
    create_project(tmp_path, "elsewhere")
    reader = {"id": "reader", "chat_id": chat, "project_id": "here"}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"reader": {"task": reader}}, PENDING=[])
    authors = [{"task_id": "visitor", "local": False, "state": "running", "row": {"chat_id": 42}}]
    census = Mock(return_value={"roots": authors, "complete": True})
    monkeypatch.setattr(lease, "resolved_presence_turns", census)
    assert lease.open_author_intake(tmp_path, "visitor", "place:42")
    turn = SimpleNamespace(drive_root=tmp_path, task_id="visitor", task_metadata={"presence": {}})
    if change.startswith("reopen") or change.endswith("closed"):
        lease.follow_loop_admission(turn, False)
        assert not lease.author_intake_accepting(tmp_path, "visitor")
        if change in ("reopen", "stay-closed"):
            bind_task_to_project(tmp_path, "visitor", "here", origin={"absent": "system"})
    roots = routing.addressable_roots(ctx)
    assert not roots.gap and [row["task_id"] for row in roots.rows()] == ["reader"]
    if change in ("already-here", "ended"):  # after the roster, before the first placement read
        project = "here" if change == "already-here" else "elsewhere"
        bind_task_to_project(tmp_path, "visitor", project, origin={"absent": "system"})
    source = tmp_path / "note.txt"
    source.write_text("details", encoding="utf-8")
    staged, stage = [], routing._stage_mailbox_attachments

    def race(*args):
        result = stage(*args)
        staged.append(Path(result[1][0]["abs_path"]))
        if change in ("here", "elsewhere"):
            bind_task_to_project(tmp_path, "visitor", change, origin={"absent": "system"})
        elif change in ("reopen-and-move", "reopen-elsewhere", "move-closed"):
            destination = "elsewhere" if change == "reopen-elsewhere" else "here"
            bind_task_to_project(tmp_path, "visitor", destination, origin={"absent": "system"})
        elif change == "ended":
            authors.clear()
            lease.close_author_intake(tmp_path, "visitor")
            save_bindings(tmp_path, {"bindings": {}})  # losing an unrelated address changes nothing here
        elif change == "unknown":
            save_bindings(tmp_path, {"bindings": {"visitor": None}})
        if change.startswith("reopen"):
            lease.follow_loop_admission(turn, True)
            assert lease.author_intake_accepting(tmp_path, "visitor")
        return result

    monkeypatch.setattr(routing, "_stage_mailbox_attachments", race)
    if change == "before-append":
        write = owner_mailbox.write_owner_message

        def move_then_write(*args, **kwargs):
            bind_task_to_project(tmp_path, "visitor", "here", origin={"absent": "system"})
            return write(*args, **kwargs)

        monkeypatch.setattr(owner_mailbox, "write_owner_message", move_then_write)
    target = routing._route_project_chat_to_running_task(
        ctx, chat, "details", "more", roots=roots, task_metadata={"chat_attachment_uploads": [{"path": str(source)}]})
    if change in ("already-here", "here", "before-append", "reopen", "reopen-and-move"):
        assert project_id_for_task(tmp_path, "visitor", strict=True) == "here"
        hints = routing._decision_turn_metadata(ctx, chat, "more", {}, roots, decided_project_id="here")
        assert hints["routing_contract"]["live_roots_unavailable"] == "RoomMembershipUnconfirmed"
        assert hints["project_routing_manifest"]["omissions"]["active_roots"] is None
    census.assert_called_once()
    delivered = change in ("unchanged", "elsewhere", "ended", "reopen-elsewhere", "stay-closed", "move-closed")
    assert target == ("reader" if delivered else "")
    received = owner_mailbox.drain_owner_entries(tmp_path, "reader")
    assert [entry["client_message_id"] for entry in received] == (["more"] if delivered else [])
    assert not owner_mailbox.drain_owner_entries(tmp_path, "visitor")
    assert [path.exists() for path in staged] == ([] if change == "already-here" else [delivered])


@pytest.mark.parametrize("reopen", [False, True])
def test_a_local_presence_rival_uses_its_actor_without_locking_it_under_mail(tmp_path, monkeypatch, reopen):
    from threading import Lock
    from unittest.mock import MagicMock

    from ouroboros import conversation_lease as lease, owner_mailbox, server_owner_routing as routing
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result

    chat = create_project(tmp_path, "here")["chat_id"]
    reader = {"id": "reader", "chat_id": chat, "project_id": "here"}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"reader": {"task": reader}}, PENDING=[])
    write_task_result(tmp_path, "visitor", "running", execution_owner={"kind": "presence"}, chat_id=42)
    bind_task_to_project(tmp_path, "visitor", "here", origin={"absent": "system"})
    actor = SimpleNamespace(_owner_message_admission_lock=Lock(), _busy=True,
                            _current_task_id="visitor", _accepting_owner_messages=False)
    monkeypatch.setattr(lease, "live_presence_roots", lambda *_: {
        "roots": [{"task_id": "visitor", "local": True}], "complete": True})
    monkeypatch.setattr(lease, "presence_author_agent", lambda *_: actor)
    if not reopen:  # the process-local door can close before the durable one
        assert lease.open_author_intake(tmp_path, "visitor", "place:42")
    write = owner_mailbox.write_owner_message

    def race(*args, **kwargs):
        actor._accepting_owner_messages = reopen
        with monkeypatch.context() as patch:
            lock = MagicMock()
            lock.acquire.side_effect = lock.__enter__.side_effect = lambda *_: pytest.fail("nested actor lock")
            patch.setattr(actor, "_owner_message_admission_lock", lock)
            patch.setattr(lease, "presence_author_agent", lambda *_: pytest.fail("looked up another actor at append"))
            return write(*args, **kwargs)

    monkeypatch.setattr(owner_mailbox, "write_owner_message", race)
    assert routing._route_project_chat_to_running_task(ctx, chat, "more", "msg") == ("" if reopen else "reader")
    assert [e["text"] for e in owner_mailbox.drain_owner_entries(tmp_path, "reader")] == ([] if reopen else ["more"])
    assert not owner_mailbox.drain_owner_entries(tmp_path, "visitor")


@pytest.mark.parametrize("local, change", [
    *((local, change) for change in ("handoff", "aba", "elsewhere", "closed") for local in (False, True)),
    (True, "split_read"),
])
def test_presence_rivals_must_be_closed_together_at_the_room_read(tmp_path, monkeypatch, local, change):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    from ouroboros import conversation_lease as lease, owner_mailbox, room_reader, server_owner_routing as routing
    from ouroboros.projects_registry import bind_task_to_project, create_project

    chat = create_project(tmp_path, "here")["chat_id"]
    reader = {"id": "reader", "chat_id": chat, "project_id": "here"}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"reader": {"task": reader}}, PENDING=[])
    actor = SimpleNamespace(_owner_message_admission_lock=Lock(), _busy=True,
                            _current_task_id="a", _accepting_owner_messages=False)
    authors = [{"task_id": tid, "local": local and tid == "a", "state": "running", "row": {"chat_id": chat_id}}
               for tid, chat_id in (("a", 42), ("b", 43))]
    monkeypatch.setattr(lease, "resolved_presence_turns", lambda *_: {"roots": authors, "complete": True})
    monkeypatch.setattr(lease, "presence_author_agent", lambda *_: actor)
    turns = {}
    for tid in ("a", "b"):
        turns[tid] = SimpleNamespace(drive_root=tmp_path, task_id=tid, task_metadata={"presence": {}})
        assert lease.open_author_intake(tmp_path, tid, f"place:{tid}")
        lease.follow_loop_admission(turns[tid], False)
        bind_task_to_project(tmp_path, tid, "elsewhere" if change == "elsewhere" else "here", origin={"absent": "system"})
    if change == "closed":
        from tests._bindings import load_bindings, save_bindings

        saved = load_bindings(tmp_path)
        saved["bindings"]["b"] = None  # no placement proof needed for a closed author
        save_bindings(tmp_path, saved)
    roots = routing.addressable_roots(ctx)
    assert [row["task_id"] for row in roots.rows()] == ["reader"]

    write, read = owner_mailbox.write_owner_message, room_reader.ordinary_bindings
    probe = room_reader._accepting if local else lease.presence_intake
    if local:
        turns["a"].owner_message_admission_agent = actor
        if change == "aba":  # the local author still runs if the initial publication failed
            assert lease.close_author_intake(tmp_path, "a")
    observed = []

    def switch(tid, accepting):
        if local and tid == "a":
            actor._accepting_owner_messages = accepting
            if change == "handoff":
                return  # the local flag leads the file
        lease.follow_loop_admission(turns[tid], accepting)

    def after_probe(source, tid):
        if change == "split_read" and tid == "a" and observed:
            # The second probe has already sampled the revision. Finish
            # publishing the open, then close again before it reads the flag.
            writer.submit(lease.follow_loop_admission, turns["a"], True).result()
            writer.submit(switch, "a", False).result()
        result = probe(source, tid)
        if tid == "a" and not observed and change == "handoff":
            observed.append((result if local else result[1], lease.author_intake_accepting(tmp_path, "b")))
            writer.submit(switch, "a", True).result()
            writer.submit(switch, "b", False).result()  # always at least one other reader
        return result

    def placement(*args, **kwargs):
        if change == "split_read":
            actor._accepting_owner_messages = True  # just before follow_loop_admission
        if change in ("aba", "elsewhere"):
            writer.submit(switch, "a", True).result()
        opened = probe(actor, "a") if local else probe(tmp_path, "a")[1]
        observed.append((opened, lease.author_intake_accepting(tmp_path, "b")))
        result = read(*args, **kwargs)
        if change in ("aba", "elsewhere"):
            writer.submit(switch, "a", False).result()
        return result

    def race(*args, **kwargs):
        if change == "handoff":
            switch("b", True)
        with monkeypatch.context() as patch:
            patch.setattr(room_reader if local else lease, "_accepting" if local else "presence_intake", after_probe)
            patch.setattr(room_reader, "ordinary_bindings", placement)
            return write(*args, **kwargs)

    monkeypatch.setattr(owner_mailbox, "write_owner_message", race)
    with ThreadPoolExecutor(max_workers=1) as writer:  # each author changes its own intake outside the reader's mail lock
        target = routing._route_project_chat_to_running_task(ctx, chat, "more", "msg", roots=roots)
    assert observed == ([(False, True), (True, False)] if change == "handoff" else [(change != "closed", False)])
    if change in ("aba", "elsewhere", "split_read"):
        if local and change == "aba":
            assert lease.presence_intake(tmp_path, "a") is None
        else:
            assert lease.author_intake_closed(tmp_path, "a", "place:a", attempt=None)
        assert not actor._accepting_owner_messages
    delivered = change in ("closed", "elsewhere")
    assert target == ("reader" if delivered else "")
    assert [e["text"] for e in owner_mailbox.drain_owner_entries(tmp_path, "reader")] == (["more"] if delivered else [])
    assert not any(owner_mailbox.drain_owner_entries(tmp_path, tid) for tid in turns)


def test_a_listed_presence_author_reopens_after_the_reader_check(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import conversation_lease as lease, owner_mailbox, server_owner_routing as routing
    from ouroboros.projects_registry import bind_task_to_project, create_project

    chat = create_project(tmp_path, "here")["chat_id"]
    reader = {"id": "reader", "chat_id": chat, "project_id": "here"}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={"reader": {"task": reader}}, PENDING=[])
    author = {"task_id": "visitor", "local": False, "state": "running", "row": {"chat_id": 42}}
    monkeypatch.setattr(lease, "resolved_presence_turns", lambda *_: {"roots": [author], "complete": True})
    assert lease.open_author_intake(tmp_path, "visitor", "place:42")
    bind_task_to_project(tmp_path, "visitor", "here", origin={"absent": "system"})
    turn = SimpleNamespace(drive_root=tmp_path, task_id="visitor", task_metadata={"presence": {}})
    reading, checks = routing._reading, []

    def check(*args, confirming=None):
        if confirming is None:
            lease.follow_loop_admission(turn, False)
        active = reading(*args, confirming=confirming)
        checks.append([r.tid for r in active])
        if confirming is not None:
            writer.submit(lease.follow_loop_admission, turn, True).result()
        return active

    monkeypatch.setattr(routing, "_reading", check)
    with ThreadPoolExecutor(max_workers=1) as writer:
        target = routing._route_project_chat_to_running_task(ctx, chat, "more", "msg")
    assert checks == [["reader"], ["reader"]] and lease.author_intake_accepting(tmp_path, "visitor")
    assert target == "" and not owner_mailbox.drain_owner_entries(tmp_path, "reader")


def test_bare_direct_turns_with_the_same_owner_key_keep_their_opening_rooms(tmp_path):
    from ouroboros import dialogue_store, server_owner_routing as owner, server_routing_context as routing
    from ouroboros.conversation_lease import open_author_intake, owner_conversation_key
    from ouroboros.owner_relay import owner_row_source
    from tests.test_project_routing_reads import _write
    from tests.test_project_routing_v664 import _ctx

    _write(tmp_path, [{"id": "here", "chat_id": 777}])
    ctx = _ctx(tmp_path)
    for tid, source, mid in (("room", "web", "web-message"), ("private", "skill:telegram", "tg:9:777:12")):
        row = dialogue_store.append(tmp_path, "chat", {"chat_id": 777, "direction": "in", "source": source,
            "client_message_id": mid, "text": tid, "ts": "2026-12-29T10:15:00+00:00"}).row
        task = {"id": tid, "chat_id": 777, "_is_direct_chat": True, "origin_message_ref": owner_row_source(row)[0]}
        assert owner_conversation_key(task) == "owner:777"
        ctx.RUNNING[tid] = {"task": task, "lane": "conversation"}
    roots = routing.addressable_roots(ctx)
    for project, expected in (("here", "room"), ("", "private")):
        local = routing._decision_turn_metadata(ctx, 777, "msg", {}, roots, decided_project_id=project)
        assert [r["task_id"] for r in local["current_chat"]["running_tasks"]] == [expected]
    assert open_author_intake(tmp_path, "private", "owner:777", attempt=1)
    assert owner._route_main_followup(ctx, 777, "for Telegram", "tg:9:777:13", roots=roots) == "private"
    assert owner._route_project_chat_to_running_task(ctx, 777, "for Web", "second", roots=roots) == "room"


def test_a_project_id_for_a_folder_does_not_choose_the_reader_of_a_room(tmp_path, tmp_path_factory):
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.project_admission import project_admission_basis, project_scope_admission
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.server_owner_routing import _route_project_chat_to_running_task
    from ouroboros.task_results import write_task_result

    folder = str(tmp_path_factory.mktemp("garden").resolve())
    chat = create_project(tmp_path, "garden", working_dir=folder)["chat_id"]
    scope = project_scope_admission(tmp_path, workspace_root=folder)
    assert scope["project_id"] == "garden"
    write_task_result(tmp_path, "phone", "completed", chat_id=chat, _is_direct_chat=True,
                      metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:8"})
    tasks = {
        "private": {"_project_scope_none": True},
        "folder": {"project_id": "garden", "_project_admission": project_admission_basis("garden", None, frozen=True)},
        "other": {"project_id": "elsewhere"},
        "from-main": {"project_id": "garden", "chat_id": 1},
        "from-phone": {"project_id": "garden", "_project_admission": scope, "workspace_root": folder,
                       "metadata": {"objective_author": {"kind": "task", "task_id": "phone"}}},
        "reader": {"project_id": "garden"},
    }
    running = {tid: {"task": {"id": tid, "chat_id": chat, **facts}} for tid, facts in tasks.items()}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, PENDING=[])
    assert _route_project_chat_to_running_task(ctx, chat, "first", "one") == "reader"
    del running["reader"]
    assert _route_project_chat_to_running_task(ctx, chat, "second", "two") == ""
    bind_task_to_project(tmp_path, "from-phone", "garden", origin={"absent": "system"})
    assert _route_project_chat_to_running_task(ctx, chat, "third", "three") == "from-phone"
    assert [(tid, row["text"]) for tid in tasks for row in drain_owner_entries(tmp_path, tid)] == [
        ("from-phone", "third"), ("reader", "first")]


@pytest.mark.parametrize("missing", ["address", "admission", "opening"])
def test_a_possible_second_reader_with_missing_evidence_blocks_implicit_delivery(tmp_path, monkeypatch, missing):
    from ouroboros import server_owner_routing as routing
    from ouroboros.projects_registry import create_project

    chat = create_project(tmp_path, "here")["chat_id"]
    task = {"id": "reader", "chat_id": chat, "project_id": "here"}
    rival = {"address": {}, "admission": {**task, "_project_admission": None},
             "opening": {**task, "metadata": {"objective_author": {"kind": "task", "task_id": "unknown"}}}}[missing]
    running = {"reader": {"task": task}, "other": {"task": {**rival, "id": "other"}}}
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, PENDING=[])
    monkeypatch.setattr(routing, "_deliver_to_reader", lambda *_a, **_kw: pytest.fail("unconfirmed room"))
    assert routing._route_project_chat_to_running_task(ctx, chat, "more", "msg") == ""


@pytest.mark.parametrize("opening", ["before", "during", "alone"])
def test_main_answers_before_a_saved_opening_even_if_it_appears_while_staging(tmp_path, monkeypatch, opening):
    from ouroboros import server_owner_routing as routing
    from ouroboros.conversation_lease import open_author_intake
    from ouroboros.owner_mailbox import drain_owner_entries
    from supervisor.conversation_lane import PREPARE_KEY, saved_opening
    from tests.test_project_routing_v664 import _ctx

    seed = {"id": "waiting", "chat_id": 1, "_is_direct_chat": True, "metadata": {"origin_suppressed": True},
            "_execution_owner": {"kind": "direct", "lane": "conversation"}, PREPARE_KEY: {"reply_expected": True}}
    assert saved_opening(seed)
    ctx = _ctx(tmp_path, pending=[] if opening == "during" else [seed])
    if opening != "alone":
        ctx.RUNNING["answering"] = {"task": {**seed, "id": "answering"}, "lane": "conversation"}
        assert open_author_intake(tmp_path, "answering", "owner:1", attempt=1)
    if opening == "during":
        stage = routing._stage_mailbox_attachments

        def save(*args):
            ctx.PENDING.append(seed)
            return stage(*args)

        monkeypatch.setattr(routing, "_stage_mailbox_attachments", save)

    target = "waiting" if opening == "alone" else "answering"
    assert routing._route_main_followup(ctx, 1, "Tuesday", "when") == target
    assert [row["text"] for tid in ("answering", "waiting") for row in drain_owner_entries(tmp_path, tid)] == ["Tuesday"]


@pytest.mark.parametrize("starter", ["here", "elsewhere", "missing"])
def test_legacy_drafted_work_keeps_the_starters_reservation_not_the_quoted_messages(tmp_path, starter):
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.server_owner_routing import _route_project_chat_to_running_task
    from ouroboros.task_results import write_task_result
    from tests.test_project_routing_reads import _write
    from tests.test_project_routing_v664 import _ctx

    _write(tmp_path, [{"id": "here", "chat_id": 777}, {"id": "elsewhere", "chat_id": 888}])
    if starter != "missing":
        # A scheduled follow-up can keep its original physical number after admission elsewhere.
        write_task_result(tmp_path, "starter", "running", chat_id=777, project_id=starter, actor_id="scheduler")
    task = {"id": "draft", "chat_id": 777, "source": "promote_chat_to_task",
            "objective_author": {"kind": "task", "task_id": "starter"},
            "metadata": {"client_surface": {"channel": "skill:telegram"}, "client_message_id": "tg:9:777:12"}}
    ctx = _ctx(tmp_path, running={"draft": {"task": task}})
    target = _route_project_chat_to_running_task(ctx, 777, "for the room", "msg")
    assert target == ("draft" if starter == "here" else "")
    assert bool(drain_owner_entries(tmp_path, "draft")) == (starter == "here")


def test_a_suppressed_legacy_direct_opening_needs_its_own_intake_to_prove_main(tmp_path):
    from ouroboros import server_owner_routing as routing
    from ouroboros.conversation_lease import open_author_intake
    from ouroboros.owner_mailbox import drain_owner_entries
    from tests.test_project_routing_reads import _write
    from tests.test_project_routing_v664 import _ctx

    _write(tmp_path, [{"id": "here", "chat_id": 777}])
    drive = tmp_path / "child"
    drive.mkdir()
    task = {"id": "direct", "chat_id": 777, "_is_direct_chat": True, "child_drive_root": str(drive),
            "metadata": {"origin_suppressed": True}}
    ctx = _ctx(tmp_path, running={"direct": {"task": task, "lane": "conversation", "attempt": 2}})
    assert routing._route_project_chat_to_running_task(ctx, 777, "Web", "web") == ""
    assert open_author_intake(drive, "direct", "owner:777", attempt=2)
    assert routing._route_main_followup(ctx, 777, "Telegram", "tg:9:777:12") == "direct"
    assert [row["text"] for row in drain_owner_entries(drive, "direct")] == ["Telegram"]
    assert not drain_owner_entries(tmp_path, "direct")


def test_a_rooms_local_hints_use_current_placement_and_a_wakes_global_hints_remain_whole(tmp_path):
    from ouroboros import server_routing_context as routing
    from ouroboros.projects_registry import bind_task_to_project
    from tests.test_project_routing_reads import _write
    from tests.test_project_routing_v664 import _ctx

    _write(tmp_path, [{"id": "here", "chat_id": 777}, {"id": "there", "chat_id": 888}])
    ctx = _ctx(tmp_path, running={
        "private": {"task": {"id": "private", "chat_id": 777, "_project_scope_none": True}},
        "old-api": {"task": {"id": "old-api", "chat_id": 777, "metadata": {"source": "api_task"}}},
        "moved": {"task": {"id": "moved", "chat_id": 888, "project_id": "there"}},
    })
    before = routing.addressable_roots(ctx)
    bind_task_to_project(tmp_path, "moved", "here", origin={"absent": "system"})
    local = routing._decision_turn_metadata(ctx, 777, "room", {}, before, decided_project_id="here")
    for rows in (local["current_chat"]["running_tasks"], local["project_routing_manifest"]["active_roots"]):
        assert [(r["task_id"], r["project_id"]) for r in rows] == [("old-api", "here"), ("moved", "here")]
    wake = routing.main_lane_routing_metadata(ctx, 777)
    assert [r["task_id"] for r in wake["current_chat"]["running_tasks"]] == ["private"]
    assert {r["task_id"] for r in wake["main_routing_manifest"]["root_tasks"]} == set(ctx.RUNNING)


@pytest.mark.parametrize("handoff,expected", [("previous", "worker"), ("now", "")])
def test_only_the_current_handoff_can_close_an_ordinary_project_reader(tmp_path, handoff, expected):
    from ouroboros import conversation_lease as lease
    from ouroboros.projects_registry import create_project
    from ouroboros.server_owner_routing import _route_project_chat_to_running_task
    from tests.test_project_routing_v664 import _ctx

    chat = create_project(tmp_path, "drain")["chat_id"]
    task = {"id": "worker", "project_id": "drain", "chat_id": chat}
    ctx = _ctx(tmp_path, running={"worker": {"task": task, "attempt": 1, "phase_generation": "now"}})
    assert lease.open_author_intake(tmp_path, "worker", "work:worker", attempt=1, handoff=handoff)
    assert lease.close_author_intake(tmp_path, "worker", own=True, attempt=1, leave_closed=True)
    assert _route_project_chat_to_running_task(ctx, chat, "new words", "correction") == expected


@pytest.mark.parametrize("case", ["closed", "reopens", "previous-attempt", "previous-handoff", "second", "alone"])
def test_missing_opening_can_block_delivery_only_while_reading(tmp_path, monkeypatch, case):
    from ouroboros import conversation_lease as lease, server_owner_routing as routing
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project

    chat = create_project(tmp_path, "here")["chat_id"]
    reader = {"id": "reader", "chat_id": chat, "project_id": "here"}
    other = {**reader, "id": "other", "metadata": {"objective_author": {"kind": "task", "task_id": "lost"}}}
    running = {"other": {"task": other, "attempt": 2, "phase_generation": "now"}}
    if case != "alone":
        running["reader"] = {"task": reader}
    if case == "second":
        running["second"] = {"task": {**reader, "id": "second"}}
        assert lease.open_author_intake(tmp_path, "second", "work:second", attempt=1)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, PENDING=[])
    attempt = 1 if case == "previous-attempt" else 2
    handoff = "old" if case == "previous-handoff" else "now"
    assert lease.open_author_intake(tmp_path, "other", "work:other", attempt=attempt, handoff=handoff)
    if case != "alone":
        assert lease.close_author_intake(tmp_path, "other", own=True, attempt=attempt, leave_closed=True)
    assert lease.author_intake_closed(tmp_path, "other", "", attempt=2, handoff="now") == (
        case in ("closed", "reopens", "second"))
    stage, staged = routing._stage_mailbox_attachments, []

    def race(*args):
        staged.append(args[2])
        if case == "reopens":
            lease.follow_loop_admission(SimpleNamespace(drive_root=tmp_path, task_id="other",
                                                       task_attempt=2, task_metadata=other["metadata"]), True)
        return stage(*args)

    monkeypatch.setattr(routing, "_stage_mailbox_attachments", race)
    roots = routing.addressable_roots(ctx)
    target = routing._route_project_chat_to_running_task(ctx, chat, "more", "msg", roots=roots)
    assert staged == (["reader"] if case in ("closed", "reopens") else [])
    if case == "reopens":
        assert lease.author_intake_accepting(tmp_path, "other", "work:other", attempt=2)
    assert target == ("reader" if case == "closed" else "")
    assert [(tid, row["text"]) for tid in running for row in drain_owner_entries(tmp_path, tid)] == (
        [("reader", "more")] if case == "closed" else [])
    hints = routing._decision_turn_metadata(ctx, chat, "msg", {}, roots, decided_project_id="here")
    assert hints["routing_contract"]["live_roots_unavailable"] == "OpeningUnavailable"
    assert {r["task_id"] for r in hints["project_routing_manifest"]["active_roots"]} == running.keys() - {"other"}


@pytest.mark.parametrize("changed", [False, True])
def test_late_input_follows_only_the_same_authors_thread_through_staging(tmp_path, monkeypatch, changed):
    from ouroboros import server_owner_routing as routing
    from ouroboros.owner_mailbox import drain_owner_entries
    from tests.test_project_routing_v664 import _ctx

    first = {"id": "first", "chat_id": 1, "metadata": {"late_answer": {"task_id": "author", "quiz_id": "q1"}}}
    ctx = _ctx(tmp_path, running={"first": {"task": first, "started_at": 1},
                                  "other": {"task": {"id": "other", "chat_id": 1}}})
    stage = routing._stage_mailbox_attachments

    def race(*args):
        if changed:
            first["metadata"]["late_answer"]["task_id"] = "someone-else"
        return stage(*args)

    monkeypatch.setattr(routing, "_stage_mailbox_attachments", race)
    target = routing._route_project_chat_to_running_task(ctx, 1, "second answer", "late", thread_of="author")
    assert target == ("" if changed else "first")
    assert [row["text"] for row in drain_owner_entries(tmp_path, "first")] == ([] if changed else ["second answer"])
    assert not drain_owner_entries(tmp_path, "other")


def test_attempt_is_checked_even_after_the_last_intake_read(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from ouroboros import conversation_lease, task_custody
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project
    from ouroboros.server_owner_routing import _route_project_chat_to_running_task
    from supervisor import queue
    from tests.test_project_routing_v664 import _ctx

    chat = create_project(tmp_path, "retry")["chat_id"]
    meta = {"task": {"id": "reader", "chat_id": chat, "project_id": "retry"}, "attempt": 1}
    ctx = _ctx(tmp_path, running={"reader": meta})
    original = task_custody.task_mail_lock
    stale = conversation_lease.author_intake_stale

    def change(*args, **kw):
        result = stale(*args, **kw)
        meta["attempt"] = 2
        return result

    @contextmanager
    def mail(*args, **kw):
        assert not queue._queue_lock._is_owned()
        with original(*args, **kw) as held, monkeypatch.context() as patch:
            patch.setattr(conversation_lease, "author_intake_stale", change)
            yield held

    monkeypatch.setattr(task_custody, "task_mail_lock", mail)
    assert _route_project_chat_to_running_task(ctx, chat, "more", "m") == ""
    assert meta["attempt"] == 2 and not drain_owner_entries(tmp_path, "reader")


@pytest.mark.parametrize("changed", ["", "chat", "project"], ids=["same", "another-chat", "another-project"])
def test_ordinary_admission_never_reenters_an_actor_or_the_queue_from_mail(tmp_path, monkeypatch, changed):
    from contextlib import contextmanager
    from ouroboros import conversation_lease, server_owner_routing, server_routing_context, task_custody
    from ouroboros.projects_registry import create_project
    from supervisor import queue
    from supervisor.active_activity import get_direct_activity_registry
    from tests.test_acceptance_fence_lock_order import TURN_ID, _direct_agent
    from tests.test_project_routing_v664 import _ctx

    chat = create_project(tmp_path, "racer")["chat_id"]
    actor = _direct_agent(tmp_path, queue, chat, [])
    registry = get_direct_activity_registry()
    lock = actor._owner_message_admission_lock
    original = task_custody.task_mail_lock
    events = []

    @contextmanager
    def mail(*args, **kw):
        assert lock._lock.locked() and not queue._queue_lock._is_owned()
        with original(*args, **kw) as held:
            events.append("mail")
            if changed == "chat":
                actor._current_chat_id = 1  # even if the task id still matches
            elif changed == "project":
                actor._current_task_metadata["project_id"] = "elsewhere"
            yield held
            events.append("released")

    def outside(fn):
        def check(*args, **kw):
            assert not lock._lock.locked() and not queue._queue_lock._is_owned() and events != ["mail"]
            return fn(*args, **kw)
        return check

    monkeypatch.setattr(task_custody, "task_mail_lock", mail)
    for module, name in ((server_routing_context, "_active_direct_roots"),
                         (server_routing_context, "_root_rooms"), (registry, "actors"),
                         (conversation_lease, "author_intake_open"), (server_owner_routing, "_stage_mailbox_attachments")):
        monkeypatch.setattr(module, name, outside(getattr(module, name)))
    registry.register(TURN_ID, chat, project_id="racer", actor=actor)
    try:
        target = server_owner_routing._route_project_chat_to_running_task(_ctx(tmp_path), chat, "more", "m")
        assert target == ("" if changed else TURN_ID)
        assert events == ["mail", "released"] and actor._owner_message_generation == (0 if changed else 1)
    finally:
        registry.unregister(TURN_ID)


def test_an_unheld_cold_sleep_reads_question_mail_but_never_room_intake(tmp_path):
    from ouroboros.room_reader import unheld_cold_sleep

    sleep = {"reason": "sleep", "sleep": {"sleep_id": "s"}}
    task = {"id": "work", "_budget_pause": sleep}
    assert is_reading(tmp_path, "work", task, running=False, fences={}) is False  # room intake: a new head
    assert unheld_cold_sleep(tmp_path, "work", task, fences={}) is True
    granted = {"id": "work", "_budget_pause_resume": {"selected_by": "sleep_wake", "pause": sleep}}
    assert unheld_cold_sleep(tmp_path, "work", granted, fences={}) is True  # its capacity-delayed start
    for blocked in ({"_owner_hold": True}, {"_project_admission_restore_hold": {"reason": "verify"}},
                    {"_cancel_intent_authority_hold": {"reason": "unreadable"}},
                    {"_budget_pause_hold": {"reason": "owner_restart_hold"}}):
        assert unheld_cold_sleep(tmp_path, "work", {**task, **blocked}, fences={}) is False
    assert unheld_cold_sleep(tmp_path, "work", task, fences={"work": {"status": "active"}}) is False  # money
    for paused in ({"reason": "budget"}, {"reason": "sleep"}):  # money; an interrupted pause awaiting Resume
        assert unheld_cold_sleep(tmp_path, "work", {"id": "work", "_budget_pause": paused}, fences={}) is False
    assert unheld_cold_sleep(tmp_path, "work", {"id": "work"}, fences={}) is False  # plain queued work
