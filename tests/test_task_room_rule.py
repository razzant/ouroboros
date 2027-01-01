"""One room rule (owner decision A4): the bus write seam, replay membership and cognition
agree on the room a task-addressed row belongs to, and a warm frame costs no store read.

Two-sided: every case fails on d375d9fd0 (the bus never re-addressed a row that reached
it without lineage, and replay membership read only the explicit-roots map) and asserts
the still-working case beside it (a Main direct task with a project_id stays Main, a
pinned or origin-addressed row keeps its producer's address).
"""
from __future__ import annotations

from tests import _dialogue as dialogue_test

import json
from types import SimpleNamespace

import pytest

from ouroboros import projects_registry as pr
from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES, room_membership
from ouroboros.task_results import write_task_result
from tests._cases import case_folders



def _bus(monkeypatch, root):
    from supervisor import message_bus

    sent = []
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1, "owner_chat_id": 1})
    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(send_message=lambda *a, **k: sent.append((a, k))))
    return message_bus, sent


def _progress_rows(root):
    return dialogue_test.log_rows(root / "logs/progress.jsonl")


def _world(root, *, direct_chat=1):
    """A converted root with a cancelled child, a root bound to A with a child bound to B, a
    room-born root, and a Main direct task that carries a project_id."""
    a, b, native = (pr.create_project(root, pid, name=pid) for pid in ("room-a", "room-b", "room-native"))
    write_task_result(root, "root-1", "running", root_task_id="root-1", chat_id=1)
    pr.bind_task_to_project(root, "root-1", a["id"], origin={"absent": "system"})
    write_task_result(root, "kid-1", "cancelled", delegation_role="subagent", parent_task_id="root-1",
                      root_task_id="root-1", chat_id=1)
    write_task_result(root, "mid-1", "running", delegation_role="subagent", parent_task_id="root-1",
                      root_task_id="root-1", chat_id=1)
    pr.bind_task_to_project(root, "mid-1", b["id"], origin={"absent": "system"})
    write_task_result(root, "grand-1", "running", delegation_role="subagent", parent_task_id="mid-1",
                      root_task_id="root-1", chat_id=1)
    write_task_result(root, "born-1", "running", root_task_id="born-1", chat_id=native["chat_id"],
                      project_id=native["id"])
    write_task_result(root, "direct-1", "running", root_task_id="direct-1", chat_id=direct_chat, _is_direct_chat=True,
                      project_id=native["id"])
    return {"a": a["chat_id"], "b": b["chat_id"], "native": native["chat_id"]}


def _membership(root, chat):
    projects = pr.reserved_project_chat_ids(root)
    return room_membership(chat if chat in projects else 1, projects, [], pr.RoomResolver(root))


@pytest.mark.parametrize("task_id, room", [
    ("kid-1", "a"),        # a child of a converted root that carries only its id
    ("grand-1", "b"),      # root bound to A, its parent bound to B: the nearest conversion wins
    ("born-1", "native"),  # born in a Project, bound to nothing
])
def test_the_bus_and_replay_put_a_project_tasks_bare_row_in_its_room(tmp_path, monkeypatch, task_id, room):
    rooms = _world(tmp_path)
    bus, sent = _bus(monkeypatch, tmp_path)
    bus.send_with_budget(1, "Stopped by Ouroboros", is_progress=True, task_id=task_id, role="system",
                         system_type="subagent_terminal_notice")
    row = _progress_rows(tmp_path)[-1]
    assert row["chat_id"] == rooms[room] == sent[-1][0][0], "the durable row and the live frame share the room"
    if task_id != "born-1":
        assert (row["delegation_role"], row["parent_task_id"], row["root_task_id"]) == (
            "subagent", {"kid-1": "root-1", "grand-1": "mid-1"}[task_id], "root-1"), "lineage rides the row"
    # Replay: the row as it was recorded before the seam (chat 1, task id only) lives in the same room.
    legacy = {"type": "send_message", "task_id": task_id, "chat_id": 1}
    assert _membership(tmp_path, rooms[room])(1, legacy) is True
    assert _membership(tmp_path, 1)(1, legacy) is False, "Main does not keep another room's task"
    assert all(_membership(tmp_path, rooms[other])(1, legacy) is False for other in rooms if other != room)


def test_live_routing_and_replay_agree_for_a_deep_chain_with_two_conversions(tmp_path):
    rooms = _world(tmp_path)
    assert pr.project_chat_for_task_tree(tmp_path, "grand-1") == rooms["b"]
    assert pr.project_chat_for_task_tree(tmp_path, "grand-1", "mid-1", "root-1") == rooms["b"], "a supplied root never shortcuts the parent chain"
    assert pr.project_chat_for_task_tree(tmp_path, "kid-1", "root-1", "root-1") == rooms["a"]
    row = {"task_id": "grand-1", "parent_task_id": "mid-1", "root_task_id": "root-1"}
    assert _membership(tmp_path, rooms["b"])(1, row) and not _membership(tmp_path, rooms["a"])(1, row)


def test_a_main_direct_task_with_a_project_id_stays_main(tmp_path, monkeypatch):
    rooms = _world(tmp_path)
    bus, sent = _bus(monkeypatch, tmp_path)
    for meta in ({"_is_direct_chat": True}, {}):  # the flagged turn and its unflagged finalization frame
        bus.send_with_budget(1, "Thinking", is_progress=True, task_id="direct-1", role="system",
                             system_type="host_progress", progress_meta=meta)
        assert _progress_rows(tmp_path)[-1]["chat_id"] == 1 == sent[-1][0][0]
    assert pr.project_chat_for_task_tree(tmp_path, "direct-1") == 0, "project_id is a copy, never the room"
    assert _membership(tmp_path, 1)(1, {"task_id": "direct-1"}) is True
    assert _membership(tmp_path, rooms["native"])(1, {"task_id": "direct-1"}) is False


def test_requested_lineage_and_its_ancestors_are_local_to_the_read(tmp_path, monkeypatch):
    from ouroboros import store, store_bindings

    rooms = _world(tmp_path)
    write_task_result(tmp_path, "early", "requested", create_only=True)
    write_task_result(tmp_path, "leaf", "running", parent_task_id="early", root_task_id="root-1")
    resolver = pr.RoomResolver(tmp_path)
    assert resolver.warm(["early", "leaf"])
    assert resolver.lineage("early")["chat_id"] is None
    with resolver.defer_answers():
        assert resolver("early") == 0 and resolver("leaf") == rooms["a"]
    write_task_result(tmp_path, "new", "requested", create_only=True)

    def busy(*args):
        raise store.StoreBusy("bindings busy", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(store_bindings, "_current", busy)
        assert pr.RoomResolver(tmp_path)("new") == 0
        with pytest.raises(store.StoreBusy):
            pr.RoomResolver(tmp_path, current=True)("new")
    write_task_result(tmp_path, "new", "running", chat_id=rooms["native"])
    assert pr.RoomResolver(tmp_path, current=True)("new") == rooms["native"]
    write_task_result(tmp_path, "early", "running", delegation_role="subagent", parent_task_id="mid-1",
                      root_task_id="root-1", chat_id=rooms["native"])
    current = pr.RoomResolver(tmp_path, current=True)
    assert current.lineage("early") == {"parent_task_id": "mid-1", "root_task_id": "root-1",
                                        "delegation_role": "subagent", "chat_id": rooms["native"]}
    assert current("early") == current("leaf") == rooms["b"]
    assert pr.RoomResolver(tmp_path, strict=True)("leaf") == rooms["b"]
    assert pr.RoomResolver(tmp_path)("leaf") == rooms["b"]


@pytest.mark.parametrize("stamp", [{"parent_task_id": "root-1"}, {"root_task_id": "root-1"}])
def test_historical_stamp_yields_to_requested_then_admitted_lineage(tmp_path, stamp):
    rooms = _world(tmp_path)
    display = pr.RoomResolver(tmp_path)
    with display.defer_answers():
        assert display("orphan", **stamp) == display("orphan") == rooms["a"]
        assert pr.RoomResolver(tmp_path)("orphan") == 0
    assert pr.RoomResolver(tmp_path)("orphan") == rooms["a"]
    assert pr.RoomResolver(tmp_path, current=True)("orphan") == 0
    assert pr.RoomResolver(tmp_path, strict=True)("orphan") == 0
    assert pr.project_chat_for_task_tree(tmp_path, "orphan") == 0, "a live frame never takes history's hint"
    write_task_result(tmp_path, "orphan", "requested", create_only=True)
    assert pr.RoomResolver(tmp_path)("orphan") == 0
    write_task_result(tmp_path, "orphan", "running", parent_task_id="mid-1", chat_id=1)
    assert pr.RoomResolver(tmp_path)("orphan") == rooms["b"]
    assert pr.RoomResolver(tmp_path, current=True)("orphan") == rooms["b"]


@pytest.mark.parametrize("failure", ["torn", "lost", "importing"])
def test_unbound_main_and_internal_work_keep_their_own_chat_during_registry_repair(tmp_path, failure):
    from ouroboros.dialogue_evidence import own_room_chat
    from ouroboros.dialogue_history_evidence import ProjectHistoryImportPending
    from ouroboros.store import StoreError
    from tests._bindings import break_bindings

    for task, chat in (("main", 1), ("internal", -7), ("possible", 2)):
        write_task_result(tmp_path, task, "running", chat_id=chat)
    path = pr._registry_path(tmp_path)
    if failure == "importing":
        dialogue_test.seed(tmp_path, live={"chat": [{"chat_id": 1, "text": "pending"}]})
        error = ProjectHistoryImportPending
    elif failure == "lost":
        pr._registry_witness_path(tmp_path).touch()
        error = FileNotFoundError
    else:
        path.write_bytes(b"{torn")
        error = ValueError

    rooms = pr.RoomResolver(tmp_path, strict=True)
    for task, chat in (("main", 1), ("internal", -7)):
        assert rooms(task) == 0
        assert own_room_chat(SimpleNamespace(task_id=task), tmp_path, strict=True) == chat
    with pytest.raises(error):
        rooms("possible")  # the same reader still needs to verify every other positive address
    assert (path.read_bytes() if path.exists() else None) == (b"{torn" if failure == "torn" else None)
    break_bindings(tmp_path)
    with pytest.raises(StoreError):
        pr.RoomResolver(tmp_path, strict=True)("main")


def test_a_live_display_rechecks_missing_registry_and_honours_legacy_reservations(tmp_path):
    from tests._bindings import save_bindings

    for task, chat in (("main", 1), ("small", 2)):
        write_task_result(tmp_path, task, "running", chat_id=chat)
    assert pr.project_chat_for_task_tree(tmp_path, "main") == 0
    pr._registry_witness_path(tmp_path).touch()
    with pytest.raises(FileNotFoundError):
        pr.project_of_room(tmp_path, 1)
    pr._registry_path(tmp_path).write_text(json.dumps({"projects": [
        {"id": "legacy", "chat_id": 1}, {"id": "small", "chat_id": 2}]}))
    for strict in (False, True):
        rooms = pr.RoomResolver(tmp_path, strict=strict)
        assert (rooms("main"), rooms("small")) == (1, 2)
    save_bindings(tmp_path, {"bindings": {"parent": {"project_id": "small", "project_chat_id": 2}}})
    pr._registry_path(tmp_path).write_bytes(b"{torn")
    with pytest.raises(ValueError):  # even a Main task's binding through its parent still needs the registry
        pr.RoomResolver(tmp_path, strict=True)("main", "parent")


def _direct_activity(task, kind, seq):
    exact = kind == "run_events"
    return {"v": 1, "task_id": task, "run_id": "run-1", "after_seq": seq - 1, "through_seq": seq,
            "source": {"kind": kind, **({"read_through": seq, "events": 1} if exact else
                                       {"reason": "stream_not_listed", "rows": 1})}, "gaps": [],
            "parts": [{"kind": "message", "text": f"Step {seq}", **({"seq": seq} if exact else {})}]}


@pytest.mark.parametrize("chat_id", [1, 42], ids=["web", "owner_telegram"])
@pytest.mark.parametrize("kind", ["run_events", "timeline_window"])
def test_direct_delegated_progress_follows_a_binding_written_after_first_delivery(tmp_path, monkeypatch, kind, chat_id):
    from functools import partial

    from ouroboros import server_liveness
    from ouroboros.agent import OuroborosAgent
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.event_bus import CHAT_OUTBOUND
    from supervisor import log_addressing, message_bus, queue
    from supervisor.event_observation import ObservedEventQueue

    task = "direct-1"
    rooms = _world(tmp_path, direct_chat=chat_id)  # room-native's project_id is a copy, not a binding
    live, published, bus = [], [], ObservedEventQueue()
    bridge = message_bus.LocalChatBridge()
    bridge._broadcast_fn = live.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "publish_event", lambda topic, event: published.append((topic, event)))
    # The bridge checks admission in supervisor.queue.RUNNING, not just in the handler's context.
    turn = {"id": task, "type": "task", "chat_id": chat_id, "root_task_id": task, "project_id": "room-native",
            "_is_direct_chat": True, "_execution_owner": {"kind": "direct", "lane": "conversation"}}
    reply_transport = {"kind": "telegram", "host_address": "reply", "conversation_id": str(chat_id), "bot_id": "17"}
    if chat_id != 1:
        turn["metadata"] = {"exact_reply_transport": {**reply_transport, "exact_reply": {"message_id": 2}}}
    running = {task: {"task": turn}}
    monkeypatch.setattr(queue, "RUNNING", running)
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 10)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, EVENT_Q=bus, send_with_budget=message_bus.send_with_budget,
                          append_jsonl=lambda *_: pytest.fail("delivery raised"))
    agent = SimpleNamespace(_event_queue=log_addressing.task_event_queue(bus, turn))
    agent._emit_progress = partial(OuroborosAgent._emit_progress, agent)
    emit = OuroborosAgent._bind_task_progress(agent, task, chat_id, {"project_id": "room-native"})
    records = []

    def progress(seq):
        record = _direct_activity(task, kind, seq)
        assert emit(f"Step {seq}", delegated_activity=record)
        records.append(record)

    counts = _count_store_work(monkeypatch)
    real_origin, origin_reads = message_bus.stamp_message_origin, []

    def observe_origin(*args, **kwargs):
        before = counts["open_store"]
        real_origin(*args, **kwargs)
        origin_reads.append(counts["open_store"] - before)

    monkeypatch.setattr(message_bus, "stamp_message_origin", observe_origin)

    def drain(expected_origin_reads):
        before = counts.copy()
        offset = len(origin_reads)
        server_liveness.drain_worker_events(bus, ctx, [0, {}, 0, None], on_restart=lambda *_: pytest.fail("no restart"))
        assert origin_reads[offset:] == expected_origin_reads, "only the cold unbound outbound label needs lineage"
        assert counts["open_store"] - before["open_store"] == sum(expected_origin_reads), "no lookup to route the direct frame"
        assert counts["load_effective_task_result"] == before["load_effective_task_result"]
        assert counts["bindings"] == before.get("bindings", 0) + 1, "one current binding snapshot for the whole pass"
        assert bus.qsize() == 0

    progress(1)
    drain([1])
    assert [row["chat_id"] for row in _progress_rows(tmp_path)] == [chat_id]
    progress(2)  # already queued with the original address when the owner converts the live turn
    pr.bind_task_to_project(tmp_path, task, "room-a", origin={"absent": "mid_task_no_origin"})
    progress(3)  # the same endpoint still carries the original chat
    drain([0, 0])
    stored = _progress_rows(tmp_path)
    frames = [row for row in live if row.get("type") == "chat"]
    assert [topic for topic, _ in published] == [CHAT_OUTBOUND] * 3
    outbound = [row for _, row in published]
    addresses = [format_address(row_address(row)) for row in stored]
    assert len(set(addresses)) == 3 and all(addresses), "each frame has its own durable row"
    for rows in (stored, frames, outbound):
        assert [row["chat_id"] for row in rows] == [chat_id, rooms["a"], rooms["a"]]
        assert [row["delegated_activity"] for row in rows] == records
        assert [(row["role"], row["system_type"], row["task_id"]) for row in rows] == [("system", "host_progress", task)] * 3
        assert all(row["_is_direct_chat"] is True for row in rows), "the carrier flag survives placement"
    assert [row["row_address"] for row in frames] == [row["row_address"] for row in outbound] == addresses
    assert [bool(row.get("project_thread")) for row in frames] == [False, True, True]
    if chat_id != 1:
        assert [row["transport"] for row in outbound] == [reply_transport] * 3, "exact Reply transport, without its anchor"


@pytest.mark.parametrize("recover", [True, False], ids=["one_retry", "no_fallback_when_busy"])
@pytest.mark.parametrize("kind", ["run_events", "timeline_window"])
def test_direct_telegram_activity_warms_the_same_strict_binding_the_sender_reads(tmp_path, monkeypatch, recover, kind):
    from ouroboros import server_liveness, store, store_bindings
    from supervisor.event_observation import ObservedEventQueue

    chat_id, task = 42, "direct-1"
    rooms = _world(tmp_path, direct_chat=chat_id)
    pr.bind_task_to_project(tmp_path, task, "room-a", origin={"absent": "system"})
    sender, sent = _bus(monkeypatch, tmp_path)
    bus = ObservedEventQueue()
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, EVENT_Q=bus, send_with_budget=sender.send_with_budget,
                          append_jsonl=lambda *_: pytest.fail("delivery raised"))
    current, waits = store_bindings._current, []

    def read_binding(*args):
        waits.append(store.bounded_wait(1))
        if len(waits) == 1 or not recover:
            raise store.StoreBusy("database is locked", reason="contention")
        return current(*args)

    monkeypatch.setattr(store_bindings, "_current", read_binding)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 10)
    for seq in (1, 2):
        bus.put({"type": "send_message", "is_progress": True, "_is_direct_chat": True, "chat_id": chat_id,
                 "task_id": task, "text": f"Step {seq}", "progress_meta": {"delegated_activity": _direct_activity(task, kind, seq)}})
    with store.acquisition_budget(0.125):
        server_liveness.drain_worker_events(bus, ctx, [0, {}, 0, None], on_restart=lambda *_: pytest.fail("no restart"))
    assert bus.qsize() == 0 and waits == ([0, 0.125] if recover else [0, 0.125, 0]), "only one wait per pass"
    assert bus.delivered_activity(task, "run-1") == ([(1, 2)] if recover and kind == "run_events" else [])
    expected_rooms = [rooms["a"]] * 2 if recover else []
    assert [row["chat_id"] for row in _progress_rows(tmp_path)] == [call[0][0] for call in sent] == expected_rooms


@pytest.mark.parametrize("chat_id, system_type", [
    (42, "main_notice"), (0, "host_progress"), (-42, "host_progress"), (1 << 40, "host_progress"),
], ids=["fixed", "hidden", "a2a", "place_range"])
def test_carried_direct_activity_does_not_warm_or_apply_a_binding_outside_its_route(tmp_path, monkeypatch, chat_id, system_type):
    from ouroboros import server_liveness
    from supervisor.event_observation import ObservedEventQueue

    task = "direct-1"
    _world(tmp_path, direct_chat=chat_id)
    pr.bind_task_to_project(tmp_path, task, "room-a", origin={"absent": "system"})
    sender, sent = _bus(monkeypatch, tmp_path)
    bus = ObservedEventQueue()
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, EVENT_Q=bus, send_with_budget=sender.send_with_budget,
                          append_jsonl=lambda *_: pytest.fail("delivery raised"))
    counts = _count_store_work(monkeypatch)
    bus.put({"type": "send_message", "is_progress": True, "_is_direct_chat": True, "chat_id": chat_id,
             "task_id": task, "text": "Step 1", "system_type": system_type,
             "progress_meta": {"delegated_activity": _direct_activity(task, "run_events", 1)}})
    server_liveness.drain_worker_events(bus, ctx, [0, {}, 0, None], on_restart=lambda *_: pytest.fail("no restart"))
    assert counts == {"open_store": 0, "load_effective_task_result": 0}, "no warm-up or line-of-descent lookup"
    assert _progress_rows(tmp_path)[-1]["chat_id"] == sent[-1][0][0] == chat_id


def test_a_fixed_row_type_keeps_its_producers_address_and_borrows_no_lineage(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for system_type in sorted(ROOM_FIXED_ROW_TYPES):
        tmp_path = next(case_paths)
        with subtests.test(system_type=system_type), monkeypatch.context() as monkeypatch:
            rooms = _world(tmp_path)
            bus, sent = _bus(monkeypatch, tmp_path)
            bus.send_with_budget(rooms["native"], "Not delivered", task_id="kid-1", role="system", system_type=system_type)
            stored = dialogue_test.log_rows(tmp_path / "logs/chat.jsonl")[-1]
            assert stored["chat_id"] == rooms["native"] == sent[-1][0][0], "the producer's address stands"
            assert not {"delegation_role", "parent_task_id", "root_task_id"} & set(stored), "the target is not the speaker"


def _count_store_work(monkeypatch):
    """``open_store``: the lineage and task reads the rule makes (bodies, results); ``bindings``: its reads of the
    bindings' current revision (``store_bindings._current``, one per resolver: a map served only after it)."""
    from ouroboros import store_bindings, task_status, task_store

    counts = {"open_store": 0, "load_effective_task_result": 0}
    real_open, real_load, real_map = pr.open_store, task_status.load_effective_task_result, store_bindings._current

    def _open(*a, **k):
        counts["open_store"] += 1
        return real_open(*a, **k)

    def _load(*a, **k):
        counts["load_effective_task_result"] += 1
        return real_load(*a, **k)

    def _map(*a, **k):
        counts["bindings"] = counts.get("bindings", 0) + 1
        return real_map(*a, **k)

    monkeypatch.setattr(task_store, "open_store", _open)
    monkeypatch.setattr(pr, "open_store", _open)
    monkeypatch.setattr(task_status, "load_effective_task_result", _load)
    monkeypatch.setattr(store_bindings, "_current", _map)
    return counts


@pytest.mark.parametrize("through_handler", [False, True], ids=["send_with_budget", "event_queue_handler"])
def test_a_warm_frame_opens_no_store_and_a_cold_task_id_opens_at_most_once(tmp_path, monkeypatch, through_handler):
    from supervisor.events_chat_delivery import _handle_send_message

    rooms = _world(tmp_path)
    bus, sent = _bus(monkeypatch, tmp_path)
    counts = _count_store_work(monkeypatch)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, send_with_budget=bus.send_with_budget)

    def frame(task_id, meta, n=10):
        for i in range(n):
            if through_handler:
                _handle_send_message({"type": "send_message", "chat_id": 1, "text": f"frame {i}", "is_progress": True,
                                      "role": "system", "system_type": "host_progress", "task_id": task_id,
                                      "progress_meta": dict(meta)}, ctx)
            else:
                bus.send_with_budget(1, f"frame {i}", is_progress=True, task_id=task_id, progress_meta=dict(meta),
                                     role="system", system_type="host_progress")

    lineage = {"delegation_role": "subagent", "parent_task_id": "root-1", "root_task_id": "root-1"}
    frame("kid-1", lineage)
    per_frame = counts.pop("bindings") / 10
    assert counts == {"open_store": 0, "load_effective_task_result": 0}, "a frame carrying its lineage opens nothing"
    assert per_frame == (2 if through_handler else 1), "one current bindings revision per room rule, nothing more"
    frame("grand-1", {})
    opened = counts["open_store"]
    assert 0 < opened <= 2, "one indexed read per unseen id on the chain (grand-1, mid-1 is bound)"
    frame("grand-1", {})
    assert counts["open_store"] == opened, "warm frames read no lineage"
    assert counts["load_effective_task_result"] == 0, "the seam never parses a result body"
    assert {a[0][0] for a in sent} == {rooms["a"], rooms["b"]}


def test_a_conversion_invalidates_room_answers_and_a_store_commit_does_not(tmp_path):
    rooms = _world(tmp_path)
    assert pr.project_chat_for_task_tree(tmp_path, "kid-1") == rooms["a"]
    write_task_result(tmp_path, "kid-1", "cancelled", progress_note="a later commit")
    assert pr.RoomResolver(tmp_path).answers.get("kid-1") == rooms["a"], "a commit keeps the warm answer"
    c = pr.create_project(tmp_path, "room-c", name="room-c")
    pr.bind_task_to_project(tmp_path, "kid-1", c["id"], origin={"absent": "system"})
    assert pr.project_chat_for_task_tree(tmp_path, "kid-1") == c["chat_id"], "the nearest conversion wins at once"


def test_an_unadmitted_id_is_answered_but_a_miss_is_never_remembered(tmp_path):
    rooms = _world(tmp_path)
    assert pr.project_chat_for_task_tree(tmp_path, "later-1") == 0 and pr.RoomResolver(tmp_path).lineage("later-1") == {}
    assert pr.project_chat_for_task_tree(tmp_path, "later-2", "root-1", "root-1") == rooms["a"], "supplied lineage routes an unseen id"
    for task_id in ("later-1", "later-2"):
        write_task_result(tmp_path, task_id, "scheduled", delegation_role="subagent", parent_task_id="root-1",
                          root_task_id="root-1", chat_id=1)
        assert pr.project_chat_for_task_tree(tmp_path, task_id) == rooms["a"], "admission creates the facts"


def test_every_task_addressed_send_takes_its_room_now_or_is_held_never_the_producers(tmp_path, monkeypatch):
    """The one send seam reads the room rule strictly for every task-addressed send. While the bindings cannot be
    read now a durable row (required, or a chat row) raises, so its producer or the outbox keeps it owed, and a
    transient progress frame is withheld: nothing reaches the producer's room. Readable, a bound task's rows reach
    its Project room and an unbound task's its own chat."""
    from ouroboros import store
    from tests._bindings import break_bindings, heal_bindings

    rooms = _world(tmp_path)
    bus, sent = _bus(monkeypatch, tmp_path)
    write_task_result(tmp_path, "free-1", "running", root_task_id="free-1", chat_id=1)
    break_bindings(tmp_path)
    for kwargs in ({"require_write": True}, {}):
        with pytest.raises(store.StoreError):
            bus.send_with_budget(1, "Answer", task_id="root-1", role="system", system_type="host_notice", **kwargs)
    held = bus.send_with_budget(1, "Working", is_progress=True, task_id="root-1", role="system", system_type="host_progress")
    assert held == {"chat_id": 0, "withheld": "task_room_unreadable"} and sent == []
    heal_bindings(tmp_path)
    assert bus.send_with_budget(1, "Answer", task_id="root-1", role="system", system_type="host_notice",
                                require_write=True)["chat_id"] == rooms["a"]
    assert bus.send_with_budget(1, "Answer", task_id="free-1", role="system", system_type="host_notice",
                                require_write=True)["chat_id"] == 1, "a proved unbound task keeps its own chat"
    assert [args[0] for args, _kwargs in sent] == [rooms["a"], 1]


@pytest.mark.parametrize("stamped_first, parent", [(True, "root-1"), (False, "root-1"), (True, "middle")])
def test_an_indexed_room_follows_only_the_sent_rows_own_stamp(tmp_path, monkeypatch, stamped_first, parent):
    from ouroboros import chat_chain, dialogue_store
    from tests._history_navigation import _found, _read

    chat = pr.bind_task_to_project(tmp_path, "root-1", "garden", origin={"absent": "system"})["project_chat_id"]
    if parent == "middle":
        write_task_result(tmp_path, parent, "running", chat_id=1, parent_task_id="root-1")
    bus, sent = _bus(monkeypatch, tmp_path)
    stamped = {"chat_id": 1, "ts": "2026-10-01T00:00:00Z", "direction": "out", "task_id": "unseen",
               "text": "With parent", "parent_task_id": parent}
    if stamped_first:
        dialogue_store.append(tmp_path, "chat", stamped)
    # A grouping that already has both rows can use the stamp. It must not change a send or an indexed read.
    history = pr.RoomResolver(tmp_path)
    assert history("unseen", parent) == history("unseen") == chat
    assert bus.send_with_budget(1, "New words", task_id="unseen", require_write=True)["chat_id"] == 1
    assert [args[0] for args, _kwargs in sent] == [1]
    bare = dialogue_test.chat_rows(tmp_path)[-1]
    assert not bare.get("parent_task_id") and not bare.get("root_task_id")
    if not stamped_first:
        dialogue_store.append(tmp_path, "chat", stamped)
    if parent == "middle":
        # A stamp that names a descendant still addresses the row while the parent runs and after it ends.
        address = chat_chain.format_address(chat_chain.row_address(stamped))
        active = _found(tmp_path, address, chat)
        (evidence,) = [row for row in active["messages"]
                       if row["system_type"] == "task_evidence" and row["task_id"] == parent]
        assert evidence["task_phase"] == "unfinished"
        assert evidence["continuation_offer"] == {"eligible": False, "cause": "", "refusal": "predecessor_live"}
        write_task_result(tmp_path, parent, "completed", chat_id=1, parent_task_id="root-1")

    for room, expected in ((1, bare), (chat, stamped), (1, bare)):
        address = chat_chain.format_address(chat_chain.row_address(expected))
        status, page = _read(tmp_path, chat_id=room)
        assert status == 200
        assert [row["text"] for row in page["messages"] if row.get("task_id") == "unseen"] == [expected["text"]]
        _found(tmp_path, address, room)
        for only in (None, ["unseen"]):
            rows = chat_chain.room_rows(tmp_path, room, only_tasks=only)
            assert [e.row["text"] for e in rows if e.row.get("task_id") == "unseen"] == [expected["text"]]


def test_cost_never_borrows_a_missing_tasks_room(tmp_path):
    from ouroboros.gateway.cost_period import _cost_room

    room = pr.bind_task_to_project(tmp_path, "parent", "garden", origin={"absent": "system"})["project_chat_id"]
    assert pr.RoomResolver(tmp_path)("child", "parent") == room
    rooms = pr.RoomResolver(tmp_path)
    assert _cost_room(rooms, "child") == 0
    assert _cost_room(rooms, "parent") == room


def test_a_task_addressed_send_reads_its_room_within_one_slice_and_names_contention_typed(tmp_path, monkeypatch):
    """R2-7: the send's address read is bounded by one acquisition slice, a producer-owned required row included (it
    used to wait the store's full wait); R2-3: contention reaches the producer as StoreBusy (it retries), a typed
    unavailability as StoreError, and the events handler puts a row without a delivery id back for a later pass."""
    from ouroboros import store, store_bindings
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from supervisor.events_chat_delivery import _send_message
    from tests._bindings import break_bindings, heal_bindings

    _world(tmp_path)
    bus, sent = _bus(monkeypatch, tmp_path)
    real, waits = store_bindings._current, []

    def busy(*args, **kwargs):
        waits.append(store.bounded_wait(store.STORE_WAIT_SEC))
        raise store.StoreBusy("database is locked", reason="contention")

    monkeypatch.setattr(store_bindings, "_current", busy)
    with pytest.raises(store.StoreBusy):
        bus.send_with_budget(1, "Answer", task_id="root-1", role="system", system_type="host_notice", require_write=True)
    assert waits == [ACQUISITION_SLICE_SEC] and sent == []
    from supervisor import workers

    requeued = []  # the supervisor's own events context names no bus: the handler takes the server's
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: SimpleNamespace(put=requeued.append))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, send_with_budget=bus.send_with_budget,
                          append_jsonl=lambda *a, **k: None)
    event = {"type": "send_message", "chat_id": 1, "task_id": "root-1", "text": "Words", "role": "system",
             "system_type": "host_notice"}
    assert _send_message(event, ctx) is False
    assert [row["_room_retries"] for row in requeued] == [1] and sent == [], "put back for a later pass, never dropped"
    monkeypatch.setattr(store_bindings, "_current", real)
    break_bindings(tmp_path)
    with pytest.raises(store.StoreError) as unavailable:
        bus.send_with_budget(1, "Answer", task_id="root-1", role="system", system_type="host_notice")
    assert not isinstance(unavailable.value, store.StoreBusy), "a definitive unavailability is no contention"
    heal_bindings(tmp_path)


def test_a_busy_lineage_read_puts_an_owner_facing_row_back_and_a_readable_one_delivers_it(tmp_path, monkeypatch):
    """R3 (Opus N7): the room rule's other store read, the task lineage, meeting a busy store keeps the contention
    typed (StoreBusy), so the events handler puts a row without a delivery id back on the bus, never drops it; with the
    store answering the same row reaches its chat."""
    from ouroboros import store
    from supervisor import workers
    from supervisor.events_chat_delivery import _send_message

    _world(tmp_path)
    write_task_result(tmp_path, "free-1", "running", root_task_id="free-1", chat_id=1)
    bus, sent = _bus(monkeypatch, tmp_path)
    pr._TASK_LINEAGE.clear()  # a task whose lineage this process has not read yet
    busy, requeued = {"on": True}, []
    _busy_store(monkeypatch, busy)  # the lineage read meets a busy store; the bindings map still reads
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_k: SimpleNamespace(put=requeued.append))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, send_with_budget=bus.send_with_budget,
                          append_jsonl=lambda *a, **k: None)
    event = {"type": "send_message", "chat_id": 1, "task_id": "free-1", "text": "Words", "role": "system",
             "system_type": "host_notice"}
    with pytest.raises(store.StoreBusy):
        bus.send_with_budget(1, "Words", task_id="free-1", role="system", system_type="host_notice")
    assert _send_message(dict(event), ctx) is False
    assert [row["_room_retries"] for row in requeued] == [1] and sent == [], "put back for a later pass, never dropped"
    busy["on"] = False
    assert _send_message(dict(requeued[0]), ctx) is not False
    assert [args[0] for args, _kw in sent] == [1] and len(requeued) == 1, "readable: delivered once, nothing put back"


@pytest.mark.parametrize("telemetry_count", [0, 3])
def test_busy_room_retry_stays_outside_its_pass_and_keeps_priority(tmp_path, monkeypatch, telemetry_count):
    from ouroboros import server_liveness as sl, store, store_bindings
    from supervisor import events
    from supervisor.event_observation import ObservedEventQueue

    _world(tmp_path)
    bridge, sent = _bus(monkeypatch, tmp_path)
    bus, served, calls = ObservedEventQueue(), [], []
    real_take, real_current = bus.drain_pass_batch, store_bindings._current
    busy = [True]

    def take(limit, remaining):
        calls.append(limit)
        return real_take(limit, remaining)

    def read(*args, **kwargs):
        if busy[0]:
            raise store.StoreBusy("database is locked", reason="contention")
        return real_current(*args, **kwargs)

    monkeypatch.setattr(bus, "drain_pass_batch", take)
    monkeypatch.setattr(store_bindings, "_current", read)
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 2)
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 10.0)
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_heartbeat",
                        lambda evt, _ctx: served.append((evt["n"], len(sent))))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, EVENT_Q=bus, send_with_budget=bridge.send_with_budget,
                          append_jsonl=lambda *_a, **_k: None)
    bus.put({"type": "send_message", "chat_id": 1, "task_id": "root-1", "text": "Words", "role": "system",
             "system_type": "host_notice", "progress_meta": {"answers_owner_rows": ["row / 1 / owner"]}})
    for n in range(telemetry_count):
        bus.put({"type": "task_heartbeat", "n": n})

    assert sl.drain_worker_events(bus, ctx, [0, {}, 0, None], on_restart=lambda *_: None) is bool(telemetry_count)
    assert calls == [2] * (2 if telemetry_count else 1)  # second RPC meets the new control head
    assert sent == [] and served == ([(0, 0)] if telemetry_count else [])
    assert bus.answers_delivery_outstanding("root-1"), "the original receipt's release must leave the queued retry owed"
    [retried, *tail] = bus.drain(10)
    assert retried[0]["_room_retries"] == 1, "the real retry was not rehandled within its own pass"
    bus.restore_front(retried[3])
    busy[0] = False
    sl.drain_worker_events(bus, ctx, [0, {}, 0, None], on_restart=lambda *_: None)
    assert len(sent) == 1 and bus.empty()
    assert not bus.answers_delivery_outstanding("root-1")
    assert served == ([(0, 0), (1, 1), (2, 1)] if telemetry_count else [])


@pytest.fixture
def progress_retry_host(tmp_path, monkeypatch):
    from ouroboros import store_bindings
    from supervisor.event_observation import ObservedEventQueue

    rooms = _world(tmp_path)
    sender, sent = _bus(monkeypatch, tmp_path)
    bus, journal = ObservedEventQueue(), []
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, EVENT_Q=bus, RUNNING={}, send_with_budget=sender.send_with_budget,
                          append_jsonl=lambda _path, row: journal.append(row))
    evt = dict(type="send_message", chat_id=1, task_id="root-1", text="After the reply", is_progress=True)
    return SimpleNamespace(ctx=ctx, bus=bus, evt=evt, sent=sent, journal=journal, room=rooms["a"],
                           read=store_bindings._current)


@pytest.mark.parametrize("dispatch", ["plain_drain", "direct_dispatch"])
def test_unbatched_busy_progress_requeues_without_a_running_entry(monkeypatch, progress_retry_host, dispatch):
    import queue
    from ouroboros import server_liveness, store, store_bindings
    from supervisor import events, workers

    h = progress_retry_host
    bus = queue.Queue()
    h.ctx.EVENT_Q = None
    monkeypatch.setattr(workers, "get_event_q", lambda **_: bus)

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("database is locked", reason="contention")

    monkeypatch.setattr(store_bindings, "_current", busy)
    if dispatch == "plain_drain":
        bus.put(h.evt)
        assert server_liveness.drain_worker_events(bus, h.ctx, [0, {}, 0, None], on_restart=lambda *_: None)
    else:
        events.dispatch_event(h.evt, h.ctx)
    assert h.sent == [] and not _progress_rows(h.ctx.DRIVE_ROOT)
    retry = bus.get_nowait()
    assert retry["_local_room_retry_until"] > 0
    assert retry == {**h.evt, "_room_retries": 1, "_local_room_retry_until": retry["_local_room_retry_until"]}
    assert bus.empty()
    monkeypatch.setattr(store_bindings, "_current", h.read)
    events.dispatch_event(retry, h.ctx)
    assert bus.empty() and h.journal == []
    assert [args[0] for args, _ in h.sent] == [h.room]
    assert [row["text"] for row in _progress_rows(h.ctx.DRIVE_ROOT)] == [h.evt["text"]]


def test_busy_progress_expires_since_its_first_refusal_and_reports_one_loss(monkeypatch, progress_retry_host):
    from ouroboros import server_liveness, store, store_bindings
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from supervisor import event_observation, events

    h = progress_retry_host
    attempted, complete = [], []
    real_dispatch = events.dispatch_event

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("database is locked", reason="contention")

    def dispatch(evt, ctx):
        if evt["type"] == "send_message":
            attempted.append(evt.get("_room_retries", 0))
        return real_dispatch(evt, ctx)

    monkeypatch.setattr(store_bindings, "_current", busy)
    monkeypatch.setattr(events, "dispatch_event", dispatch)
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda *_: complete.append(True))
    now = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(server_liveness, "time", clock)
    monkeypatch.setattr(event_observation, "time", clock)
    h.bus.put(h.evt)
    h.bus.put({"type": "task_done", "task_id": h.evt["task_id"]})
    now[0] += 20 * event_observation.SUPERVISOR_EVENT_BATCH_MAX_SEC  # already old at the *first* refusal

    def drain():
        return server_liveness.drain_worker_events(h.bus, h.ctx, [0, {}, 0, None], on_restart=lambda *_: None)

    for _ in range(4):  # bridge traffic can cause several passes before the next retry is due
        assert drain() == event_observation.ProgressRetryWait(ACQUISITION_SLICE_SEC)
        assert h.bus.qsize() == 2 and complete == [] and attempted == [0]
    now[0] += ACQUISITION_SLICE_SEC
    assert drain() == event_observation.ProgressRetryWait(ACQUISITION_SLICE_SEC)
    now[0] += event_observation.SUPERVISOR_EVENT_BATCH_MAX_SEC - ACQUISITION_SLICE_SEC
    drain()
    assert attempted == [0, 1, 2] and complete == [True] and h.bus.empty()
    assert h.sent == [] and not _progress_rows(h.ctx.DRIVE_ROOT)
    [loss] = h.journal
    assert (loss["type"], loss["task_id"], loss["retries"]) == ("progress_room_retry_exhausted", "root-1", 2)
    assert h.evt["text"] not in repr(loss)


@pytest.mark.parametrize("boundary", ["unreadable", "declared", "after_append"])
def test_progress_retries_neither_an_unproven_refusal_nor_a_declared_activity(
    monkeypatch, progress_retry_host, boundary,
):
    from ouroboros import chat_references, server_liveness, store, store_bindings

    h = progress_retry_host
    if boundary == "after_append":
        def fail_after_append(*_a, **_kw):
            assert [row["text"] for row in _progress_rows(h.ctx.DRIVE_ROOT)] == [h.evt["text"]]
            raise store.StoreBusy("failure after the dialogue append")

        monkeypatch.setattr(chat_references, "program_turn", fail_after_append)
        h.ctx.RUNNING["root-1"] = {"task": {"id": "root-1"}}  # the old generic exception retry was reachable
    else:
        def unavailable(*_a, **_kw):
            if boundary == "declared":
                raise store.StoreBusy("database is locked", reason="contention")
            raise store.StoreError("bindings are damaged")

        monkeypatch.setattr(store_bindings, "_current", unavailable)
        if boundary == "declared":
            # A valid window declares activity without a carried run-events claim.
            h.evt["progress_meta"] = {"delegated_activity": _direct_activity("root-1", "timeline_window", 1)}
    h.bus.put(h.evt)
    server_liveness.drain_worker_events(h.bus, h.ctx, [0, {}, 0, None], on_restart=lambda *_: None)
    assert h.bus.empty() and h.sent == []
    assert [row["text"] for row in _progress_rows(h.ctx.DRIVE_ROOT)] == (
        [h.evt["text"]] if boundary == "after_append" else [])
    assert [row["type"] for row in h.journal] == (["send_message_event_error"] if boundary == "after_append" else [])


def _busy_store(monkeypatch, busy):
    """``open_store`` raises StoreBusy while ``busy["on"]``: the store under contention."""
    from ouroboros import store

    real_open = store.open_store

    def _open(*a, **k):
        if busy["on"]:
            raise store.StoreBusy("database is locked")
        return real_open(*a, **k)

    monkeypatch.setattr(pr, "open_store", _open)
    return _open


def test_an_unavailable_ancestor_read_is_never_memoized(tmp_path, monkeypatch):
    """Astra's counterexample: leaf -> middle -> mid (bound to B) -> root (bound to A); the leaf's
    facts are warm, the middle's read hits a busy store. The fallback answer of that call may
    be wrong, but it is not remembered: once the store answers again the leaf resolves to B."""
    a, b = (pr.create_project(tmp_path, pid, name=pid) for pid in ("room-a", "room-b"))
    write_task_result(tmp_path, "root", "running", root_task_id="root", chat_id=1)
    pr.bind_task_to_project(tmp_path, "root", a["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "mid", "running", delegation_role="subagent", parent_task_id="root", root_task_id="root", chat_id=1)
    pr.bind_task_to_project(tmp_path, "mid", b["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "middle", "running", delegation_role="subagent", parent_task_id="mid", root_task_id="root", chat_id=1)
    write_task_result(tmp_path, "leaf", "running", delegation_role="subagent", parent_task_id="middle", root_task_id="root", chat_id=1)
    assert pr.RoomResolver(tmp_path).lineage("leaf")["parent_task_id"] == "middle"  # warm leaf facts, cold middle
    busy = {"on": True}
    _busy_store(monkeypatch, busy)
    contended = pr.project_chat_for_task_tree(tmp_path, "leaf")
    assert contended in (0, a["chat_id"]), "a best-effort answer while the middle is unreadable"
    assert "leaf" not in pr.RoomResolver(tmp_path).answers, "an incomplete ancestry read is not memoized"
    busy["on"] = False
    assert pr.project_chat_for_task_tree(tmp_path, "leaf") == b["chat_id"], "the retried read finds the nearer conversion"
    assert pr.RoomResolver(tmp_path).answers["leaf"] == b["chat_id"], "a complete read is memoized"


def test_a_healthy_warm_frame_still_opens_no_store(tmp_path, monkeypatch):
    rooms = _world(tmp_path)
    assert pr.project_chat_for_task_tree(tmp_path, "grand-1") == rooms["b"]
    counts = _count_store_work(monkeypatch)
    for _ in range(10):
        assert pr.project_chat_for_task_tree(tmp_path, "grand-1") == rooms["b"]
    assert counts["open_store"] == 0 and counts["bindings"] == 10, "each frame: its bindings revision, no lineage"


def test_an_absent_id_is_read_once_per_resolver(tmp_path, monkeypatch):
    _world(tmp_path)
    counts = _count_store_work(monkeypatch)
    rooms = pr.RoomResolver(tmp_path)
    for _ in range(5):
        assert rooms("ghost-1") == 0 and rooms.lineage("ghost-1") == {}
    assert counts["open_store"] == 1, "one read per resolver for an id the store holds no row for"
    rooms.warm(["ghost-1", "ghost-2"])
    assert counts["open_store"] == 2 and rooms("ghost-2") == 0 and counts["open_store"] == 2
    assert pr.RoomResolver(tmp_path)("ghost-1") == 0 and counts["open_store"] == 3, "a fresh resolver (a new frame) asks again"


def test_a_warm_follows_the_ancestors_of_remembered_tasks_and_says_when_it_could_not(tmp_path, monkeypatch):
    """Children whose lineage is remembered still send the rule to their ancestors: the warm reads those
    too, so the rule then walks them with no read per id, and it answers False while the store cannot
    answer them (a memory count is then not reused) instead of leaving one failing read per task."""
    rooms = _world(tmp_path)
    leaves = [f"leaf-{i}" for i in range(6)]
    for leaf in leaves:
        write_task_result(tmp_path, leaf, "running", delegation_role="subagent", parent_task_id="grand-1",
                          root_task_id="root-1", chat_id=1)
    for key in [key for key in pr._TASK_LINEAGE if key[0] == str(tmp_path)]:
        del pr._TASK_LINEAGE[key]
    assert set(pr._read_lineage(tmp_path, leaves)) == set(leaves)  # the leaves are remembered, their ancestors not
    attempts, real = [], pr._read_lineage
    monkeypatch.setattr(pr, "_read_lineage", lambda *args, **_kwargs: attempts.append(sorted(args[1])))  # None: busy
    assert pr.RoomResolver(tmp_path).warm(leaves) is False and attempts == [["grand-1"]]  # a root is only asked its binding
    monkeypatch.setattr(pr, "_read_lineage", real)
    counts = _count_store_work(monkeypatch)
    resolver = pr.RoomResolver(tmp_path)
    assert resolver.warm(leaves) is True and counts["open_store"] == 2  # two generations: grand-1, then its parent and root
    assert [resolver(leaf) for leaf in leaves] == [rooms["b"]] * 6 and counts["open_store"] == 2


def test_a_warm_stops_where_the_rule_stops_at_a_remembered_tasks_binding(tmp_path, monkeypatch):
    """A remembered task whose walk ends at a bound parent needs no further lineage: the warm reads none
    (not the bound parent, not the root), even while the store is busy, and the rule still answers."""
    rooms = _world(tmp_path)
    for key in [key for key in pr._TASK_LINEAGE if key[0] == str(tmp_path)]:
        del pr._TASK_LINEAGE[key]
    assert set(pr._read_lineage(tmp_path, ["grand-1"])) == {"grand-1"}  # remembered; its parent mid-1 is bound to B
    attempts, real = [], pr._read_lineage
    monkeypatch.setattr(pr, "_read_lineage", lambda *args, **_kwargs: attempts.append(sorted(args[1])))  # None: busy
    assert pr.RoomResolver(tmp_path).warm(["grand-1"]) is True and attempts == []
    monkeypatch.setattr(pr, "_read_lineage", real)
    counts = _count_store_work(monkeypatch)
    resolver = pr.RoomResolver(tmp_path)
    assert resolver.warm(["grand-1"]) is True and resolver("grand-1") == rooms["b"] and counts["open_store"] == 0


def _request(root, body):
    async def _json():
        return body

    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=root)), json=_json)


def _history(root, chat):
    import asyncio

    from ouroboros.gateway.history import make_chat_history_endpoint

    response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={"chat_id": str(chat)})))
    assert response.status_code == 200, response.body
    return [row["task_id"] for row in json.loads(response.body)["messages"] if row.get("task_id")]


def test_converting_a_middle_task_moves_its_subtrees_earlier_rows_out_of_the_old_room(tmp_path, monkeypatch):
    """Astra's counterexample through the real conversion endpoint: root R bound to A, its child C
    emits a row into A, then the owner turns C into project B. Live delivery already goes to B;
    history, chat_chain and the memory inventory must show C's earlier row in B only."""
    import asyncio

    from ouroboros import chat_chain, memory_inventory
    from ouroboros.gateway.projects import api_project_from_task

    monkeypatch.setattr("ouroboros.gateway.state._chat_activities_snapshot_safe", lambda *_a, **_k: [])
    a = pr.create_project(tmp_path, "room-a", name="Room A")
    write_task_result(tmp_path, "root-1", "running", root_task_id="root-1", chat_id=1)
    pr.bind_task_to_project(tmp_path, "root-1", a["id"], origin={"absent": "system"})
    write_task_result(tmp_path, "kid-1", "running", delegation_role="subagent", parent_task_id="root-1",
                      root_task_id="root-1", chat_id=1)
    bus, sent = _bus(monkeypatch, tmp_path)
    bus.send_with_budget(1, "Root planning", is_progress=True, task_id="root-1", role="system", system_type="host_progress")
    bus.send_with_budget(1, "Child working", is_progress=True, task_id="kid-1", role="system", system_type="host_progress")
    assert [row["chat_id"] for row in _progress_rows(tmp_path)] == [a["chat_id"]] * 2, "before: both rows live in A"
    assert _history(tmp_path, a["chat_id"]) == ["root-1", "kid-1"]

    response = asyncio.run(api_project_from_task(_request(
        tmp_path, {"task_id": "kid-1", "id": "task-kid-1", "name": "Child's room"},
    )))
    payload = json.loads(response.body)
    b = int(payload["project"]["chat_id"])
    assert response.status_code == 200 and payload["binding"]["project_id"] == payload["project"]["id"] and b != a["chat_id"]

    bus.send_with_budget(1, "Child still working", is_progress=True, task_id="kid-1", role="system", system_type="host_progress")
    assert sent[-1][0][0] == b, "live delivery follows the conversion"
    assert _history(tmp_path, a["chat_id"]) == ["root-1"], "A no longer shows the converted subtree's earlier row"
    assert _history(tmp_path, b) == ["kid-1", "kid-1"], "B shows the earlier row beside the new one"
    assert _history(tmp_path, 1) == [], "Main shows neither"
    assert [row.get("task_id") for _addr, row, _pos in chat_chain.iter_room_rows(tmp_path, a["chat_id"])] == []
    assert [row.get("task_id") for _addr, row, _pos in chat_chain.iter_room_rows(tmp_path, b)] == []
    facts = memory_inventory.membership_facts(tmp_path)
    early = _progress_rows(tmp_path)[1]
    assert memory_inventory.rooms_of_row(memory_inventory.row_meta(early), facts) == {str(b)}
    # Controls: the root's own row stays in its room, a Project-born row in its own room, Main work in Main.
    assert memory_inventory.rooms_of_row(memory_inventory.row_meta(_progress_rows(tmp_path)[0]), facts) == {str(a["chat_id"])}
    native = pr.create_project(tmp_path, "room-native", name="Native")
    write_task_result(tmp_path, "born-1", "running", root_task_id="born-1", chat_id=native["chat_id"])
    facts = memory_inventory.membership_facts(tmp_path)  # the registry facts of the moment, as a capture takes them
    assert memory_inventory.rooms_of_row({"chat_id": native["chat_id"], "task_id": "born-1"}, facts) == {str(native["chat_id"])}
    assert memory_inventory.rooms_of_row({"chat_id": 1, "task_id": "direct-9"}, facts) == {"1"}


def test_new_quiz_uses_the_same_nearest_ancestor_room_then_keeps_its_publication(tmp_path):
    from supervisor.log_addressing import resolve_quiz_publication

    rooms = _world(tmp_path)
    write_task_result(tmp_path, 'great-1', 'running', parent_task_id='grand-1',
                      root_task_id='root-1', chat_id=1, delegation_role='subagent')
    assert resolve_quiz_publication(tmp_path, 'great-1', {}, 1, 'grand-1', 'root-1') == rooms['b']
    assert resolve_quiz_publication(tmp_path, 'born-1', {}, 1) == rooms['native']
    assert resolve_quiz_publication(tmp_path, 'direct-1', {}, 1) == 1
    pinned = {'publication_chat_id': 1, 'publication_evidence': 'pre_exposure'}
    assert resolve_quiz_publication(tmp_path, 'great-1', pinned, rooms['b']) == 1
    # An outage may not silently select Main for a new publication; an already-bound one needs no resolver.
    from ouroboros.store import StoreError
    from tests._bindings import break_bindings
    break_bindings(tmp_path)
    with pytest.raises(StoreError):
        resolve_quiz_publication(tmp_path, 'great-1', {}, 1)
    assert resolve_quiz_publication(tmp_path, 'great-1', pinned, 0) == 1


@pytest.mark.parametrize('kind', ['quiz', 'quiz_answer', 'quiz_closed'])
def test_quiz_display_follows_current_room_without_rewriting_publication(tmp_path, kind):
    rooms = _world(tmp_path)
    row = {'type': kind, 'task_id': 'grand-1', 'chat_id': rooms['native'],
           'quiz': {'quiz_id': 'accepted-before-conversion'}}
    assert not _membership(tmp_path, rooms['native'])(rooms['native'], row)
    assert _membership(tmp_path, rooms['b'])(rooms['native'], row)
    assert row['chat_id'] == rooms['native'], 'membership never rewrites the publication address'
    assert not _membership(tmp_path, 1)(rooms['native'], row)
    # Ordinary work still obeys the public room rule.
    assert _membership(tmp_path, rooms['b'])(rooms['native'], {**row, 'type': 'send_message'})


def test_for_tasks_reads_even_warm_ancestors_and_bindings_in_one_transaction(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing, contextmanager

    from ouroboros import store, store_binding_rows, store_bindings as sb

    monkeypatch.setattr(store, "_journal_mode", lambda *_: "WAL")  # allow a commit during this synthetic read
    chats = _world(tmp_path)
    write_task_result(tmp_path, "early", "requested", create_only=True)
    write_task_result(tmp_path, "first", "running", parent_task_id="grand-1")
    write_task_result(tmp_path, "second", "running", parent_task_id="early")
    monkeypatch.setattr(pr, "_TASK_LINEAGE", {})
    pr._read_lineage(tmp_path, ["grand-1", "direct-1"])
    batches, selections, registries, active = [], [], [], []
    read, slim, registry = store_binding_rows.capture_lineage, sb.slim_rows_in, pr.reserved_rooms
    open_store = pr.open_store

    @contextmanager
    def reading(root, *, write):
        assert not active and not write
        with open_store(root, write=write) as txn:
            active.append(txn)
            yield txn
        active.clear()

    def generation(txn, ids):
        assert active == [txn] and txn.conn.in_transaction
        batches.append(set(ids))
        result = read(txn, ids)
        if len(batches) == 1:
            # The next generation changes together with a binding of the first.
            with closing(sqlite3.connect(store.store_path(tmp_path), timeout=0)) as writer, writer:
                writer.row_factory = sqlite3.Row
                other = store.Txn(writer)
                writer.execute("UPDATE tasks SET parent_task_id='mid-1', status='running' WHERE task_id='early'")
                seq = sb._state(other)["seq"] + 1
                sb._put(other, "first", {"project_id": "room-a", "project_chat_id": chats["a"]}, seq, False)
                sb._put(other, "unrelated", None, seq + 1, False)
                other.set_meta(sb.SEQ, seq + 1)
        return result

    def selected(txn, ids):
        assert active == [txn] and txn.conn.in_transaction
        selections.append(set(ids))
        return slim(txn, selections[-1])

    def reservations(root):
        assert not active
        registries.append(root)
        return registry(root)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected full map or storage read")

    monkeypatch.setattr(pr, "open_store", reading)
    monkeypatch.setattr(store_binding_rows, "capture_lineage", generation)
    monkeypatch.setattr(sb, "slim_rows_in", selected)
    monkeypatch.setattr(sb, "projection", forbidden)
    monkeypatch.setattr(sb, "display", forbidden)
    monkeypatch.setattr(sb, "display_read", forbidden)
    monkeypatch.setattr(pr, "reserved_rooms", reservations)
    named = {"first", "second", "born-1", "missing"}
    rooms = pr.RoomResolver.for_tasks(tmp_path, iter(named))
    assert batches == [named, {"grand-1", "early"}, {"mid-1", "root-1"}]
    assert selections == [set.union(*batches)]
    assert registries == [tmp_path]
    assert {key[1] for key in pr._TASK_LINEAGE} == {"grand-1", "direct-1"}
    for lookup in (rooms, rooms.binding_chat, rooms.lineage):
        with pytest.raises(KeyError):
            lookup("direct-1")  # remembered by the process, outside this selection
    current = pr.RoomResolver.for_tasks(tmp_path, ["first", "second"])
    assert current("first") == chats["a"] and current("second") == chats["b"]
    monkeypatch.setattr(pr, "_TASK_LINEAGE", {})
    monkeypatch.setattr(pr, "open_store", forbidden)
    monkeypatch.setattr(store, "open_store", forbidden)
    monkeypatch.setattr(pr, "get_reserved_project", forbidden)
    monkeypatch.setattr(pr, "reserved_project_chat_ids", forbidden)
    monkeypatch.setattr(pr, "reserved_rooms", forbidden)
    assert rooms("first") == chats["b"] and rooms.binding_chat("first") == 0
    assert rooms("second") == 0 and rooms("born-1") == chats["native"]
    assert rooms.lineage("early")["parent_task_id"] == ""
    assert rooms.lineage("grand-1")["parent_task_id"] == "mid-1"
    assert rooms("missing") == rooms.binding_chat("missing") == 0 and rooms.lineage("missing") == {}
    assert rooms.warm(named)
    with pytest.raises(KeyError):
        rooms.warm(["outside"])
    with pytest.raises(RuntimeError, match="whole bindings"):
        getattr(rooms, "bindings", {})
    assert pr.RoomResolver.for_tasks(tmp_path, [])("") == 0


def test_for_tasks_uses_exact_reservations_and_keeps_early_bindings(tmp_path, monkeypatch):
    from ouroboros import store_binding_rows
    from tests._bindings import save_bindings

    for task, chat in (("main", 1), ("small", 2), ("hidden", 0), ("internal", -7)):
        write_task_result(tmp_path, task, "running", chat_id=chat)
    write_task_result(tmp_path, "child", "running", parent_task_id="early", root_task_id="child")
    write_task_result(tmp_path, "a", "running", parent_task_id="b")
    write_task_result(tmp_path, "b", "running", parent_task_id="a", root_task_id="early")
    save_bindings(tmp_path, {"bindings": {"early": {"project_id": "legacy", "project_chat_id": 1}}})
    pr._registry_path(tmp_path).write_text('{"projects":[{"id":"legacy","chat_id":1},{"id":"old","chat_id":2}]}')
    with pr.open_store(tmp_path, write=False) as txn:
        facts = store_binding_rows.lineage_in(txn, iter(["a"]))
    assert set(facts) == {"a", "b", "early"} and facts["early"] == {}
    selected = pr.RoomResolver.for_tasks(tmp_path, ["child", "main", "small", "hidden", "internal"])
    assert selected("child") == selected("early") == selected("main") == 1
    assert selected("small") == 2 and selected.home_reservations(2)[0]["id"] == "old"
    assert selected("internal") == selected("hidden") == 0
    assert selected.lineage("internal")["chat_id"] == -7 and selected.lineage("hidden")["chat_id"] == 0

    def unavailable(root):
        raise OSError("registry unavailable")

    monkeypatch.setattr(pr, "reserved_rooms", unavailable)
    with pytest.raises(OSError):
        pr.RoomResolver.for_tasks(tmp_path, ["main"])
    with pytest.raises(OSError):
        pr.RoomResolver.for_tasks(tmp_path, ["hidden"], read_reserved=unavailable)
    # Their walks need no registry. Left unread, it is not the empty one a caller proved.
    unread = pr.RoomResolver.for_tasks(tmp_path, ["hidden", "internal"])
    assert unread("hidden") == unread("internal") == 0 and unread.reserved is None
    assert unread.home_reservations(1) is None
    with pytest.raises(RuntimeError, match="not prepared"):
        pr.routed_reservation(tmp_path, 1, rows=unread.home_reservations(1))
    assert pr.RoomResolver.for_tasks(tmp_path, ["hidden"], reserved={}).home_reservations(1) == []


def test_for_tasks_keeps_hints_local_and_requires_their_ids_up_front(tmp_path, monkeypatch):
    chats = _world(tmp_path)
    reserved = {row["id"]: row for row in pr.reserved_rooms(tmp_path)}
    monkeypatch.setattr(pr, "reserved_rooms", lambda *_: pytest.fail("already supplied"))
    ids = ["grand-1", "mid-1", "root-1", "missing"]
    full = pr.RoomResolver(tmp_path, strict=True, reserved=reserved)
    selected = pr.RoomResolver.for_tasks(tmp_path, ids, reserved=reserved)
    assert selected.reserved is reserved
    for rooms in (full, selected):
        with rooms.defer_answers():
            assert rooms("grand-1") == chats["b"]
            assert rooms("grand-1", "root-1") == chats["a"]
            assert rooms("missing", "mid-1") == chats["b"]
            assert rooms("missing", root_task_id="root-1") == chats["a"]
        assert rooms.answers["grand-1"] == chats["b"] and "missing" not in rooms.answers
        assert rooms("grand-1", "root-1") == chats["a"]
        assert rooms("missing") == 0 and rooms("grand-1") == chats["b"]
    for hints in ({"parent_task_id": "outside"}, {"root_task_id": "outside"}):
        with pytest.raises(KeyError):
            selected("mid-1", **hints)  # even when a direct binding wins


def test_for_tasks_needs_a_legacy_body_only_for_its_own_admitted_address(tmp_path):
    from ouroboros.gateway.main_decisions import CurrentQuestions
    from ouroboros.store_binding_rows import InvalidBinding

    a, b = (pr.create_project(tmp_path, pid)["chat_id"] for pid in ("a", "b"))
    pr.bind_task_to_project(tmp_path, "leaf", "a", origin={"absent": "system"})
    broken = ("old", "missing-body", "bad-text", "array")
    with pr.open_store(tmp_path, write=True) as txn:
        for tid in broken:
            txn.store_task({"task_id": tid, "status": "running", "chat_id": a})
        txn.store_task({"task_id": "leaf", "status": "running", "parent_task_id": "old"})
        txn.store_task({"task_id": "child", "status": "running", "parent_task_id": "old", "chat_id": b})
        txn.store_task({"task_id": "via-root", "status": "running", "root_task_id": "leaf"})
        txn.store_task({"task_id": "healthy", "status": "running", "chat_id": str(b)})
        txn.store_task({"task_id": "absent", "status": "running"})
        txn.conn.execute("UPDATE tasks SET chat_id=NULL")
        txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id IN ('old','leaf','via-root')")
        txn.conn.execute("UPDATE task_bodies SET body='[]' WHERE task_id='array'")
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='missing-body'")
        txn.conn.execute("UPDATE task_bodies SET body=CAST(? AS TEXT) WHERE task_id='bad-text'",
                         (b'{"task_id":"bad-text","chat_id":"\xff"}',))

    assert pr.RoomResolver.for_tasks(tmp_path, ["leaf"])("leaf") == a
    rooms = pr.RoomResolver.for_tasks(tmp_path, ["leaf", "child", "healthy", "absent", "via-root", *broken])
    assert rooms("leaf") == rooms("via-root") == a
    assert rooms("child") == rooms("healthy") == b
    assert rooms("absent") == 0
    current = CurrentQuestions(rooms=rooms)
    assert current.place("via-root", actor_chat=b)[0]["id"] == "a"
    assert current.place("absent", actor_chat=b)[0]["id"] == "b"
    for tid in broken:
        with pytest.raises(InvalidBinding):
            rooms(tid)
        assert current.place(tid, actor_chat=b) is None
    assert not current.unread, "the store answered with a known defect"
    facts = pr._read_lineage(tmp_path, ["healthy", "old"], strict=True)
    assert facts["healthy"]["chat_id"] == b and facts["old"]["chat_unavailable"]
    with pytest.raises(ValueError, match="project_source_unknown"):
        pr.RoomResolver(tmp_path, strict=True)("old")


def test_missing_legacy_body_keeps_the_nearest_parent_binding_without_warming_an_answer(tmp_path):
    from ouroboros.store import StoreError
    from ouroboros.store_binding_rows import InvalidBinding

    chats = _world(tmp_path)
    with pr.open_store(tmp_path, write=True) as txn:
        for tid, parent in (("leaf", "middle"), ("middle", "mid-1"), ("unknown", "")):
            txn.store_task({"task_id": tid, "status": "running", "parent_task_id": parent,
                            "root_task_id": "root-1" if parent else tid, "chat_id": 1})
        txn.conn.execute("UPDATE tasks SET chat_id=NULL WHERE task_id IN ('middle','unknown')")
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id IN ('middle','unknown')")

    for rooms, error in (
        (pr.RoomResolver(tmp_path), None),
        (pr.RoomResolver(tmp_path, indexed=True), None),
        (pr.RoomResolver(tmp_path, current=True), StoreError),
        (pr.RoomResolver(tmp_path, current=True, indexed=True), StoreError),
        (pr.RoomResolver(tmp_path, strict=True), InvalidBinding),
        (pr.RoomResolver(tmp_path, strict=True, indexed=True), InvalidBinding),
        (pr.RoomResolver.for_tasks(tmp_path, ["leaf", "unknown"]), InvalidBinding),
    ):
        assert rooms.warm(["leaf"])
        assert rooms("leaf") == chats["b"] != chats["a"]  # root-1 is farther away
        assert rooms.lineage("middle")["parent_task_id"] == "mid-1"
        assert "leaf" not in rooms.answers and (str(tmp_path), "middle") not in pr._TASK_LINEAGE
        assert rooms.complete
        if error is not None:
            with pytest.raises(error):
                rooms("unknown")
        else:
            with rooms.defer_answers():
                assert rooms("unknown") == 0
            assert not rooms.complete
        assert "unknown" not in rooms.answers and (str(tmp_path), "unknown") not in pr._TASK_LINEAGE
    with pr.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "unknown", "status": "running", "chat_id": chats["native"]})
    assert pr.RoomResolver(tmp_path)("unknown") == chats["native"]


def test_history_and_memory_keep_both_rows_and_report_a_damaged_legacy_chat(tmp_path):
    from ouroboros import dialogue_store, memory_inventory
    from ouroboros.chronicle_store import ChronicleStore
    from tests._history_navigation import _read
    from tests._store_shared import seed_old_task

    dialogue_test.confirm_first_use(tmp_path)
    dialogue_test.import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    tasks = ["damaged", "healthy"]
    with pr.open_store(tmp_path, write=True) as txn:
        for tid in tasks:
            seed_old_task(txn, tid, chat_id=1)
        txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id='damaged'")
    for index, tid in enumerate(tasks):
        dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": f"2026-10-01T00:00:0{index}Z",
                                                 "direction": "out", "task_id": tid, "text": tid})

    status, page = _read(tmp_path)
    assert status == 200, page
    assert [row["text"] for row in page["messages"] if row.get("text")] == tasks
    assert not page["window"]["complete"] and "chat_projection_failed" in page["window"]["truncated_by"]
    assert not page.get("after_cursor")
    lost = {}
    opened = memory_inventory.open_rows_by_room(tmp_path, lost=lost)
    assert [meta["task_id"] for _, meta, _ in opened["1"]] == tasks
    assert lost["room_gap"] == "rooms_unreadable_bindings"


def test_nul_task_keys_survive_batched_lineage_and_slim_reads(tmp_path, monkeypatch):
    from ouroboros import store_binding_rows, store_bindings as sb, store_capture
    from tests._bindings import save_bindings

    child, parent, broken = "child\x00one", "parent\x00one", "parent\x00two"
    room = {"task_id": parent, "project_id": "room", "project_chat_id": 7}
    full = dict(room, source_text="retained opening")
    save_bindings(tmp_path, {"bindings": {broken: None, "parent": None, parent: full}})
    with pr.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "child", "status": "running", "parent_task_id": "parent"})
        txn.store_task({"task_id": child, "status": "running", "parent_task_id": parent})
        txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id=?", (broken,))

    batches, capture = [], store_capture.capture

    def record(conn, sql, params, columns):
        assert conn is txn.conn and conn.in_transaction
        batches.append(tuple(params))
        return capture(conn, sql, params, columns)

    ids = [parent, *(f"miss-{i}" for i in range(1100)), broken, parent]
    with pr.open_store(tmp_path, write=False) as txn, monkeypatch.context() as patch:
        patch.setattr(store_capture, "capture", record)
        lineage = store_binding_rows.lineage_in(txn, [child])
        selected = sb.slim_rows_in(txn, iter(ids))
    # Exercise the older JSON1 boundary even on SQLite versions that no longer truncate.
    assert any(child in batch for batch in batches) and any(broken in batch for batch in batches)
    assert any(len(batch) > 1 for batch in batches)
    assert set(lineage) == {child, parent} and lineage[child]["parent_task_id"] == parent
    assert list(selected.slim(isolate_errors=True).items()) == [(broken, None), (parent, room)]
    with pytest.raises(sb.UnreadableBinding):
        selected.slim()
    assert sb.room_rows(tmp_path, 7, selected={parent: room}) == sb.with_texts(tmp_path, [room]) == [full]
    assert pr.RoomResolver.for_tasks(tmp_path, [child], reserved={"room": {"chat_id": 7}})(child) == 7


def test_for_tasks_matches_strict_key_and_legacy_chat_conversions(tmp_path):
    import sqlite3

    reserved = {str(chat): {"id": str(chat), "chat_id": chat} for chat in (1, 7, 8)}
    with pr.open_store(tmp_path, write=True) as txn:
        for tid, chat in (("1", 7.8), ("True", " 8 "), ("0", True), ("hidden", False), ("list", [7])):
            txn.store_task({"task_id": tid, "status": "running", "chat_id": chat})
        txn.conn.execute("UPDATE tasks SET chat_id=NULL")
        if sqlite3.sqlite_version_info >= (3, 42):  # the previous JSON1 reader accepts nonfinite costs
            txn.conn.execute("""UPDATE task_bodies SET body='{"task_id":"True","chat_id":" 8 ","cost":NaN}'
                                WHERE task_id='True'""")
    full = pr.RoomResolver(tmp_path, strict=True, reserved=reserved)
    # True and 1 must become strings before deduplication. Only the text "0" names a task.
    rooms = pr.RoomResolver.for_tasks(tmp_path, [True, 1, 0, "0", "hidden", "list"], reserved=reserved)
    for tid, expected in ((1, 7), (True, 8), (0, 0), ("0", 1), ("hidden", 0), ("list", 0)):
        assert rooms(tid) == full(tid) == expected
        assert rooms.lineage(tid) == full.lineage(tid)


def test_for_tasks_normalizes_bindings_but_follows_exact_stored_links(tmp_path):
    chats = _world(tmp_path)
    cases = {"by-root": "a", "by-parent": "b", "by-link": "b", "by-miss": "native"}
    with pr.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "by-root", "status": "running", "root_task_id": " root-1 "})
        assert txn.row("by-root", "root_task_id") == " root-1 "
        for tid in ("by-parent", "by-link", "by-miss"):
            txn.store_task({"task_id": tid, "status": "running", "chat_id": chats["native"]})
        # The two parent rows differ. Only the exact one leads to B, and ' kid-1 ' has no row.
        txn.store_task({"task_id": "parent", "status": "running", "parent_task_id": "root-1"})
        txn.store_task({"task_id": " parent ", "status": "running", "parent_task_id": "mid-1"})
        # Set the stored parent links directly because today's writer strips them.
        txn.conn.executemany("UPDATE tasks SET parent_task_id=? WHERE task_id=?",
                             [("\tmid-1\u00a0", "by-parent"), (" parent ", "by-link"), (" kid-1 ", "by-miss")])
    full = pr.RoomResolver(tmp_path, strict=True)
    display = pr.RoomResolver(tmp_path)
    together = pr.RoomResolver.for_tasks(tmp_path, [*cases, "root-1", "mid-1", "parent", "kid-1"])
    for tid, expected in cases.items():
        alone = pr.RoomResolver.for_tasks(tmp_path, [tid])
        assert alone(tid) == together(tid) == full(tid) == chats[expected]
        assert display(tid) == chats[expected]
        if tid == "by-miss":
            with pytest.raises(KeyError):
                alone("kid-1")  # only its binding key and the distinct ' kid-1 ' task were needed
    assert together("by-link", " parent ") == chats["a"], "caller hints use normalized task ids"


def test_indexed_history_keeps_a_bare_row_when_the_stored_link_is_not_an_exact_match(tmp_path):
    from ouroboros import dialogue_store
    from tests._history_navigation import _read

    dialogue_test.confirm_first_use(tmp_path)
    dialogue_test.import_all(tmp_path)
    chats = _world(tmp_path)
    with pr.open_store(tmp_path, write=True) as txn:
        for tid, link in (("exact", "root-1"), ("padded", " root-1 ")):
            txn.store_task({"task_id": tid, "status": "running", "root_task_id": link})
            assert txn.row(tid, "root_task_id") == link
    for index, tid in enumerate(("exact", "padded")):
        dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": f"2026-10-01T00:00:0{index}Z",
                                                 "direction": "out", "task_id": tid, "text": tid})
    seen = {}
    for chat in (1, chats["a"]):
        status, page = _read(tmp_path, chat_id=chat)
        assert status == 200, page
        seen[chat] = [row["text"] for row in page["messages"] if row.get("text") in ("padded", "exact")]
    assert seen == {1: ["padded"], chats["a"]: ["exact"]}


def test_current_rooms_require_a_present_binding_task_id_to_match_its_key(tmp_path):
    from ouroboros.store_binding_rows import InvalidBinding
    from tests._bindings import save_bindings

    chats = _world(tmp_path)
    rows = pr.project_task_bindings(tmp_path, strict=True)
    rows["mid-1"]["task_id"] = "root-1"
    rows["kid-1"] = {**rows["mid-1"], "task_id": ""}
    rows["legacy"] = {"project_id": "room-b", "project_chat_id": chats["b"]}
    save_bindings(tmp_path, {"bindings": rows})

    selected = pr.RoomResolver.for_tasks(tmp_path, ["grand-1", "kid-1", "legacy"])
    for rooms in (pr.RoomResolver(tmp_path, current=True), pr.RoomResolver(tmp_path, strict=True), selected):
        for tid in ("mid-1", "kid-1", "grand-1"):
            with pytest.raises(InvalidBinding):
                rooms(tid)  # Neither a bad binding nor a bad ancestor can fall through to root-1.
        assert rooms.binding_chat(" root-1 ") == chats["a"]
        assert rooms("legacy") == chats["b"]

    assert pr.RoomResolver(tmp_path)("mid-1") == chats["b"]
    assert pr.RoomResolver(tmp_path, strict=True, indexed=True)("mid-1") == chats["b"]


def test_strict_direct_bindings_and_results_check_the_normalized_key(tmp_path):
    from ouroboros import store_bindings as sb
    from ouroboros.project_admission import task_project_membership
    from ouroboros.store_binding_rows import InvalidBinding
    from tests._bindings import save_bindings

    legacy = {"project_id": "garden", "project_chat_id": 7}
    rows = {"legacy": legacy, "work": dict(legacy, task_id="work"), "wrong": dict(legacy, task_id="work")}
    save_bindings(tmp_path, {"bindings": rows})
    for read in (pr.project_binding_for_task, pr.project_chat_for_task, pr.project_id_for_task):
        with pytest.raises(InvalidBinding):
            read(tmp_path, " wrong ", strict=True)
        assert read(tmp_path, "wrong") == read(tmp_path, " work ", strict=True)
    with pytest.raises(InvalidBinding):
        pr.project_binding_for_task(tmp_path, "wrong", strict=True, bindings_snapshot=rows)
    assert pr.project_binding_for_task(tmp_path, " legacy ", strict=True) == legacy
    with pytest.raises(InvalidBinding):
        task_project_membership(None, {"id": "wrong", "root_task_id": "legacy"}, bindings_snapshot=rows)
    assert task_project_membership(None, {"id": "legacy"}, bindings_snapshot=rows) == ("garden", True)
    with pr.open_store(tmp_path, write=False) as txn:
        assert sb.result_project(txn, " legacy ") == legacy
        assert sb.result_project(txn, " work ") == rows["work"]
        with pytest.raises(InvalidBinding):
            sb.result_project(txn, " wrong ")


def test_for_tasks_distinguishes_bad_values_from_a_failed_source(tmp_path, monkeypatch):
    from ouroboros import store, store_bindings as sb
    from ouroboros.project_admission import InvalidRoomRoute
    from ouroboros.store_binding_index import UnreadableBinding
    from ouroboros.store_binding_rows import InvalidBinding
    from tests._bindings import break_bindings, save_bindings

    prior = {"project_id": "before", "project_chat_id": 6}
    save_bindings(tmp_path, {"bindings": {
        "null": None, "torn": prior, "bad": {"project_id": "ok", "project_chat_id": True},
        "gone": {"project_id": "gone", "project_chat_id": 7},
        "broken": {"project_id": "broken", "project_chat_id": 8},
        "ok": {"project_id": "ok", "project_chat_id": 9},
    }})
    assert sb.slim_rows(tmp_path, ["torn"]) == {"torn": prior}
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id='torn'")
    shown = sb.slim_rows(tmp_path, ["ok", "torn", "absent"], strict=False)
    assert shown == {"ok": {"project_id": "ok", "project_chat_id": 9}, "torn": None}
    with pytest.raises(UnreadableBinding) as damaged:
        sb.slim_rows(tmp_path, ["torn"])
    assert isinstance(damaged.value.__cause__, json.JSONDecodeError)
    assert sb.observe_result_project(tmp_path, "torn") == ("", "UnreadableBinding")
    sb.forget(tmp_path)
    assert sb.slim_rows(tmp_path, ["torn"], strict=False) == {"torn": None}
    with pytest.raises(UnreadableBinding):
        pr.project_binding_for_task(tmp_path, "torn")
    path = pr._registry_path(tmp_path)
    path.write_text('{"projects":[{"id":"ok","chat_id":9},{"id":"broken","chat_id":8,"lifecycle":false}]}')
    ids = ["null", "torn", "bad", "gone", "broken", "ok", "missing"]
    rooms = pr.RoomResolver.for_tasks(tmp_path, ids)
    for tid in ("null", "torn", "bad"):
        with pytest.raises(InvalidBinding):
            rooms(tid, "ok")
    for tid in ("gone", "broken"):
        with pytest.raises(InvalidRoomRoute) as error:
            rooms(tid, "ok")
        assert not isinstance(error.value, InvalidBinding), "the registry may change independently"
    assert rooms("missing", "ok") == rooms("ok") == 9
    path.write_text('{"projects":[{"id":"gone","chat_id":11}]}')
    assert pr.RoomResolver.for_tasks(tmp_path, ["gone"])("gone") == 11
    with pytest.raises(InvalidRoomRoute, match="project_source_unknown"):
        rooms("gone")  # the earlier snapshot still has no reservation
    path.write_text("{")
    with pytest.raises(ValueError):
        pr.RoomResolver.for_tasks(tmp_path, ["ok"])
    loan = pr.RoomResolver.for_tasks(tmp_path, ids, reserved=rooms.reserved)
    assert loan("ok") == 9
    with pytest.raises(ValueError):
        loan("broken")
    assert pr.RoomResolver.for_tasks(tmp_path, ["ok"], reserved={"ok": {"chat_id": 10}})("ok") == 10
    supplied = pr.RoomResolver.for_tasks(tmp_path, ["ok"], reserved={})
    with pytest.raises(ValueError, match="project_source_unknown"):
        supplied("ok")
    assert pr.RoomResolver.for_tasks(tmp_path, ["missing"])("missing") == 0
    with monkeypatch.context() as fault:
        _busy_store(fault, {"on": True})
        with pytest.raises(store.StoreBusy):
            pr.RoomResolver.for_tasks(tmp_path, ["other"])
    break_bindings(tmp_path)
    with pytest.raises(store.StoreMigrating):
        pr.RoomResolver.for_tasks(tmp_path, ["missing"])
    assert rooms("ok") == 9
    with sb.one_read():
        monkeypatch.setattr(pr, "open_store", lambda *a, **k: pytest.fail("read under an outer scope"))
        with pytest.raises(RuntimeError, match="one_read"):
            pr.RoomResolver.for_tasks(tmp_path, ["other"])
        with sb.read_before(tmp_path):
            with pytest.raises(RuntimeError, match="read_before"):
                pr.RoomResolver.for_tasks(tmp_path, ["other"])


def test_from_selection_is_strict_and_never_reads_or_publishes_a_partial_map(tmp_path, monkeypatch):
    from ouroboros import store, store_bindings
    from ouroboros.store_binding_rows import InvalidBinding

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected storage read")

    for module, name in ((store, "open_store"), (pr, "open_store"), (pr, "reserved_rooms"),
                         (pr, "get_reserved_project"), (pr, "reserved_project_chat_ids")):
        monkeypatch.setattr(module, name, forbidden)
    lineage = {"leaf": {"parent_task_id": "parent", "chat_id": 1}, "parent": {}, "bad": {}, "elsewhere": {}}
    bindings = {"parent": {"project_id": "garden", "project_chat_id": 7}, "bad": None}
    reserved = {"garden": {"id": "garden", "chat_id": 8}}
    rooms = pr.RoomResolver.from_selection(tmp_path, lineage=lineage, bindings=bindings, reserved=reserved)
    assert rooms.strict and rooms.current and rooms.complete
    assert rooms("leaf") == 8 and rooms.home_reservations(8) == [reserved["garden"]]
    assert rooms("elsewhere", "parent") == 8 and rooms("elsewhere") == 0
    with pytest.raises(InvalidBinding):
        rooms("bad")
    with pytest.raises(KeyError):
        rooms("outside")
    with pytest.raises(RuntimeError, match="whole bindings"):
        getattr(rooms, "bindings", {})
    with pytest.raises(TypeError):
        pr.RoomResolver.from_selection(tmp_path, lineage=lineage, bindings=None, reserved=reserved)
    assert not store_bindings.last_known(tmp_path)


def test_from_selection_supplies_the_reservation_key_to_both_room_readers(tmp_path):
    reserved = {"garden": {"chat_id": 8, "name": "Garden"}}
    bindings = {"moved": {"project_id": "garden", "project_chat_id": 7}}
    rooms = pr.RoomResolver.from_selection(tmp_path, lineage={"moved": {}, "born": {"chat_id": 8}},
                                           bindings=bindings, reserved=reserved)
    assert rooms.binding_chat("moved") == rooms("born") == 8
    project = pr.routed_reservation(tmp_path, 8, rows=rooms.home_reservations(8))
    assert project["id"] == rooms.reserved["garden"]["id"] == "garden"
    assert project["name"] == "Garden" and "id" not in reserved["garden"]


def test_invalid_room_route_distinguishes_a_bad_reservation_from_a_failed_read(tmp_path, monkeypatch):
    from ouroboros import project_admission

    failure = ValueError("registry read failed")

    def unavailable(*args, **kwargs):
        raise failure

    monkeypatch.setattr(project_admission, "_registry_snapshot", unavailable)
    with pytest.raises(ValueError) as caught:
        project_admission.reserved_project_for_chat(tmp_path, 1)
    assert caught.value is failure

    broken = {"id": "legacy", "chat_id": 1, "working_dir": False}
    assert pr.routed_reservation(tmp_path, 1, rows=[]) is None
    assert pr.routed_reservation(tmp_path, 2, rows=[broken]) is None
    with pytest.raises(RuntimeError, match="not prepared"):
        pr.routed_reservation(tmp_path, 1, rows=None)
    with pytest.raises(project_admission.InvalidRoomRoute, match="legacy") as damaged:
        pr.routed_reservation(tmp_path, 1, rows=[broken])
    assert isinstance(damaged.value.__cause__, ValueError)


def test_for_tasks_reads_only_addressed_rows_and_keeps_project_names_for_main(tmp_path, monkeypatch):
    from ouroboros import project_admission, store_bindings as sb
    from ouroboros.project_dialogue import project_question_pointer
    from tests._bindings import save_bindings

    row = {"project_id": "alpha", "project_chat_id": 9, "source_text": "retained opening"}
    bindings = {f"other-{n}": row for n in range(1024)}
    bindings["selected"] = row
    save_bindings(tmp_path, {"bindings": bindings})
    pr._registry_path(tmp_path).write_text(json.dumps({"projects": [
        {"id": "alpha", "chat_id": 9, "name": "Blue Room", "last_active_at": "2025"},
        {"id": "beta", "chat_id": 10, "name": "Green Room", "last_active_at": "2026"},
    ]}))
    reads, parses = [], []
    tuples, snapshot = sb._Rows.tuples, project_admission._registry_snapshot

    def counted(self):
        records = tuples(self)
        reads.append((self.texts, [item[0] for item in records]))
        return records

    monkeypatch.setattr(sb._Rows, "tuples", counted)
    monkeypatch.setattr(project_admission, "_registry_snapshot", lambda *a, **k: parses.append(1) or snapshot(*a, **k))
    rooms = pr.RoomResolver.for_tasks(tmp_path, iter([" selected ", "selected", "missing"]))
    assert list(rooms.reserved) == ["alpha", "beta"]
    assert rooms.reserved["beta"]["name"] == "Green Room"
    project, = rooms.home_reservations(rooms("selected"))
    pointer = project_question_pointer({"task_id": "selected", "quiz_id": "q"}, {}, project)
    assert pointer["project_name"] == "Blue Room" and pointer["project_chat_id"] == 9
    assert rooms("missing") == 0 and not sb.last_known(tmp_path)
    assert reads == [(False, ["selected"])] and parses == [1]
    print("Bindings captured / stored, opening joins, registry reads:",
          sum(len(ids) for _, ids in reads), len(bindings), sum(texts for texts, _ in reads), len(parses))
