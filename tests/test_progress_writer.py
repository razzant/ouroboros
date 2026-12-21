"""The actual foreground loop, bridge and bus around a controlled dialogue write."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from functools import partial
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_retry, dialogue_store, store, store_bindings, task_activity_facts, utils
from supervisor import events, message_bus
from supervisor.event_observation import ObservedEventQueue
from supervisor.log_addressing import make_server_log_sink, task_event_queue
from supervisor.progress_writer import ProgressWriter, capture_progress_predecessor, physical_pending_for


class Bus(ObservedEventQueue):
    def __init__(self):
        super().__init__()
        self.takes = self.restores = 0

    def drain_pass_batch(self, *args, **kwargs):
        snapshot = super().drain_pass_batch(*args, **kwargs)
        self.takes += bool(snapshot[0])
        return snapshot

    def restore_front(self, first_seq, *, retry_first=False):
        self.restores += 1
        return super().restore_front(first_seq, retry_first=retry_first)


def progress(n, *, chat_id=0, meta=None, **more):
    return {"type": "send_message", "task_id": "child", "chat_id": chat_id, "text": f"P{n}",
            "is_progress": True, "role": "assistant", "format": "markdown", "ts": "2026-01-01T00:00:00+00:00",
            "progress_meta": {"narration": True, "root_task_id": "root", "parent_task_id": "parent",
                              "subagent_task_id": "subagent", **(meta or {})}, **more}


def activity(n):
    return {"delegated_activity": {"v": 1, "task_id": "child", "run_id": "run-1", "after_seq": n - 1,
                                   "through_seq": n, "source": {"kind": "run_events", "read_through": n},
                                   "parts": [{"kind": "message", "text": f"P{n}", "seq": n}]}}


def emit_turn_step(bus, task, text):
    from ouroboros.agent import OuroborosAgent

    endpoint = task_event_queue(bus, task)
    actor = SimpleNamespace(_event_queue=endpoint)
    actor._emit_progress = partial(OuroborosAgent._emit_progress, actor)
    emit = OuroborosAgent._bind_task_progress(actor, task["id"], task["chat_id"])
    assert emit(text, narration=True)
    endpoint.end_turn()


@pytest.fixture
def host(monkeypatch, tmp_path):
    import server
    from ouroboros import server_liveness
    from supervisor import log_addressing

    trace, accepted, bridge, bus, stop = [], [], message_bus.LocalChatBridge(), Bus(), threading.Event()
    writer = ProgressWriter(tmp_path, signal=bridge.inbox_signal, stopping=stop.is_set)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, bridge=bridge, EVENT_Q=bus, progress_writer=writer,
                          load_state=lambda: {}, send_with_budget=message_bus.send_with_budget, append_jsonl=utils.append_jsonl)
    offset, foreground = [0], threading.get_ident()
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", ctx.load_state)
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    for name, value in {"_rows": OrderedDict(), "_bytes": 0, "_counts": dict.fromkeys(dialogue_retry._counts, 0),
                        "_requested": threading.Event(), "_wake": None, "_retry_after": 0.0,
                        "_in_flight": None, "_eviction_burst": False}.items():
        monkeypatch.setattr(dialogue_retry, name, value)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 10)
    read_bindings = store_bindings.projection
    monkeypatch.setattr(store_bindings, "projection", lambda _root: {})
    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *_a, **_k: None)
    monkeypatch.setattr(message_bus, "record_inbound_message", lambda *_a, **_k: {})
    monkeypatch.setattr(server, "_route_owner_message", lambda *_: trace.append(("intake", threading.get_ident())))
    monkeypatch.setattr(utils, "_log_sink", make_server_log_sink(bridge, tmp_path, running=ctx.RUNNING))
    monkeypatch.setattr(message_bus, "publish_event", lambda _topic, frame: trace.append(("connector", frame, threading.get_ident())))
    monkeypatch.setattr(task_activity_facts, "record_narration",
                        lambda _, row, *, seq, defer=False: trace.append(("card", seq, threading.get_ident())))
    bridge._broadcast_fn = lambda frame: trace.append((frame["type"], frame, threading.get_ident()))

    def append(root, row):
        assert root == tmp_path and threading.get_ident() != foreground
        accepted.append(row)
        return dialogue_store.Receipt("progress", len(accepted) * 10, row, False, None, 10)

    persist = dialogue_store.append_progress
    monkeypatch.setattr(dialogue_store, "append_progress", append)
    host = SimpleNamespace(bus=bus, bridge=bridge, ctx=ctx, offset=offset, writer=writer, trace=trace,
                           accepted=accepted, stop=stop, foreground=foreground, append=append,
                           persist=persist, read_bindings=read_bindings)
    try:
        yield host
    finally:
        writer.close()


def drain(host, *, restart_requested=None):
    import server

    return server._drain_foreground(host.bus, host.ctx, [time.monotonic(), {}, time.thread_time(), None],
                                    host.offset, stopping=host.stop.is_set, on_restart=lambda *_: pytest.fail("no restart"),
                                    restart_requested=restart_requested, idle_timeout=0)


def observe_foreground_wait(host, monkeypatch, observe):
    signal = host.bridge.inbox_signal
    wait = signal.wait

    def observed(timeout=None):
        if threading.get_ident() == host.foreground:
            observe()  # the condition stays locked until the foreground has parked
        return wait(timeout)

    monkeypatch.setattr(signal, "wait", observed)


def test_fast_writes_keep_the_taken_batch_instead_of_restoring_it(host, monkeypatch):
    credit = threading.Semaphore(0)

    def append(root, row):
        assert credit.acquire(timeout=5), "the main thread must wait in its own segment"
        return host.append(root, row)

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    observe_foreground_wait(host, monkeypatch, credit.release)
    monkeypatch.setattr(message_bus, "SUPERVISOR_BRIDGE_STOP_CHECK_SEC", 30)  # require notification before the pass deadline
    for n in range(8):
        host.bus.put(progress(n))
    assert drain(host) is False
    assert (host.bus.takes, host.bus.restores) == (1, 0)
    assert [item[0] for item in host.trace] == ["card", "chat", "connector", "log"] * 8
    assert all(item[2] == host.foreground for item in host.trace if item[0] != "card")


@pytest.mark.parametrize(("initial", "deferred"), [({}, False), ({"provider": "before"}, False),
                                                 ({"provider": "before"}, True)])
def test_intake_runs_while_pending_but_cannot_change_the_saved_or_live_audience(host, monkeypatch, initial, deferred):
    import server

    monkeypatch.setattr(message_bus, "SUPERVISOR_BRIDGE_STOP_CHECK_SEC", 30)  # the stop probe cannot deliver this input
    entered, parked, release = (threading.Event() for _ in range(3))
    observe_foreground_wait(host, monkeypatch, parked.set)
    host.bridge._chat_transports[6] = initial
    host.bus.put(progress(1, chat_id=6))
    host.bus.put({"type": "task_done", "task_id": "child"})
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda *_, **__: host.trace.append(("done",)))

    def append(root, row):
        entered.set()
        assert release.wait(5), "routing the incoming message must not wait for this write"
        if deferred:
            raise OSError("temporary storage failure before the write")
        return host.append(root, row)

    def route(*_):
        root = dialogue_retry.dialogue_root(host.ctx.DRIVE_ROOT)
        for tid in ("child", "root", "parent", "subagent", "other"):
            assert physical_pending_for(root, {tid}) is (tid != "other")
        assert dialogue_retry.pending_across(frozenset({root.key}), frozenset({"other"})) == 0
        assert host.accepted == host.trace == [] and host.bus.takes == 1
        assert host.bus.qsize() == host.bus.restores == 0  # the pass still owns the untouched task_done
        host.trace.append(("intake",))
        release.set()

    def enqueue():
        if entered.wait(5) and parked.wait(5):
            host.bridge.enqueue_local_message("change the shot", chat_id=6, user_id=6, source="test",
                                              client_message_id="accepted", transport={"provider": "after"})

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    monkeypatch.setattr(server, "_route_owner_message", route)
    input_thread = threading.Thread(target=enqueue)
    input_thread.start()
    try:
        drain(host)
    finally:
        release.set()
        input_thread.join(timeout=6)
    assert [item[0] for item in host.trace] == ["intake", *([] if deferred else ["card"]), "chat", "connector", "log", "done"]
    assert host.offset == [2] and host.bus.qsize() == 0 and not host.writer.pending
    assert host.bridge.chat_transport(6) == {"provider": "after"}
    rows = dialogue_retry.held_rows(host.ctx.DRIVE_ROOT, "progress") if deferred else host.accepted
    assert [row["chat_id"] for row in rows] == [6]
    chat, outgoing, log = [item[1] for item in host.trace if item[0] in ("log", "chat", "connector")]
    assert log["chat_id"] == chat["chat_id"] == outgoing["chat_id"] == 6
    if deferred:
        assert all(not ({"stored_history_id", "row_address"} & frame.keys()) for frame in (log["data"], chat, outgoing))
        assert log["data"]["pending_row"] == chat["pending_row"] == outgoing["pending_row"]
    else:
        assert log["data"]["stored_history_id"] == chat["stored_history_id"] == outgoing["stored_history_id"] == "progress:10"
        assert log["data"]["row_address"] == chat["row_address"] == outgoing["row_address"]
    assert chat["transport"] == outgoing["transport"] == initial


def test_delayed_progress_keeps_the_producers_physical_attempt_in_history(host, monkeypatch):
    from ouroboros.project_completion_facts import matches_result_attempt
    from tests._dialogue import confirm_first_use, progress_rows

    root = host.ctx.DRIVE_ROOT
    confirm_first_use(root)
    producer = {"id": "child", "chat_id": 1, "_execution_owner": {"task_id": "child", "task_attempt": 0}}
    emit_turn_step(host.bus, producer, "First attempt's step")
    host.ctx.RUNNING["child"] = {"task": {**producer, "_attempt": 2}, "attempt": 2}
    monkeypatch.setattr(dialogue_store, "append_progress", host.persist)
    drain(host)
    [row] = [row for row in progress_rows(root) if row.get("system_type") == "model_narration"]
    assert row["task_attempt"] == 0  # no inference from RUNNING, history or a nonzero queue number
    assert matches_result_attempt(row, 0) and not matches_result_attempt(row, 2)
    [frame] = [payload for tag, payload, *_ in host.trace if tag == "chat"]
    assert frame["task_attempt"] == 0


@pytest.mark.parametrize("lane", ["conversation", "project"], ids=["stamped", "unstamped"])
def test_direct_turn_progress_cannot_delay_an_already_accepted_owner_correction(host, monkeypatch, lane):
    import server
    from ouroboros.conversation_lease import open_author_intake
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.server_owner_routing import _route_main_followup
    from supervisor import message_ingress, queue

    root = host.ctx.DRIVE_ROOT
    task = {"id": "turn", "chat_id": 1, "root_task_id": "turn", "_is_direct_chat": True,
            "_execution_owner": {"kind": "direct", "lane": "conversation"},
            "metadata": {"origin_suppressed": True}, "drive_root": str(root)}
    host.ctx.RUNNING["turn"] = {"task": task, "lane": "conversation", "attempt": 1}
    monkeypatch.setattr(queue, "RUNNING", host.ctx.RUNNING)
    assert open_author_intake(root, "turn", "owner:1", attempt=1)
    receipt = message_ingress.accept_chat(1, 1, "change the shot", source="web", client_message_id="correction")
    source, _ = owner_row_source(receipt.row)
    monkeypatch.setattr(message_bus, "record_inbound_message", message_ingress.record_inbound_message)
    emit_turn_step(host.bus, {**task, "_execution_owner": {"kind": "direct", "lane": lane}}, "Original shot")

    entered, release = threading.Event(), threading.Event()

    def append(root, row):
        entered.set()
        assert release.wait(5), "the correction and the write must make progress independently"
        return host.append(root, row)

    def route(_bridge, ctx, incoming):
        assert physical_pending_for(root, {"turn"}) and not host.accepted
        assert incoming["origin_message_ref"] == source
        roots = SimpleNamespace(gap=False, rows=lambda _chat: [{"task_id": "turn", "room_reader": True}])
        assert _route_main_followup(ctx, 1, incoming["text"], incoming["client_message_id"], roots=roots,
                                    task_metadata={"origin_message_ref": source}) == "turn"
        [letter] = drain_owner_entries(root, "turn")
        assert (letter["msg_id"], letter["text"]) == ("correction:turn", "change the shot")
        host.trace.append(("intake",))
        release.set()

    def enqueue():
        if entered.wait(5):
            host.bridge.enqueue_local_message("change the shot", client_message_id="correction",
                                              accepted_source_ref=source, accepted_source_row=receipt.row)

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    monkeypatch.setattr(server, "_route_owner_message", route)
    input_thread = threading.Thread(target=enqueue)
    input_thread.start()
    try:
        drain(host)
    finally:
        release.set()
        input_thread.join(timeout=6)
    assert [item[0] for item in host.trace] == ["intake", "card", "chat", "connector", "log"]
    [step] = host.accepted
    assert step["task_id"] == "turn" and step["narration"] is True
    assert (step.get("_is_direct_chat") is True) is (lane == "conversation")
    assert step["text"] == "💬 Original shot"


@pytest.mark.parametrize("deferred", [False, True], ids=["saved", "retained"])
def test_direct_delegate_activity_keeps_the_room_chosen_before_a_move(host, monkeypatch, deferred):
    import server
    from ouroboros import delegate_feed, projects_registry
    from supervisor import queue
    from tests._dialogue import confirm_first_use

    root = host.ctx.DRIVE_ROOT
    confirm_first_use(root)
    project = projects_registry.create_project(root, "review-room", name="Review")
    monkeypatch.setattr(store_bindings, "projection", host.read_bindings)
    host.ctx.RUNNING["child"] = {"task": {"id": "child", "chat_id": 1, "_is_direct_chat": True}}
    monkeypatch.setattr(queue, "RUNNING", host.ctx.RUNNING)
    monkeypatch.setattr(delegate_feed, "_bus", lambda: host.bus)
    emit = delegate_feed.publisher("child", {"chat_id": 1, "meta": {}, "attempt": 1, "direct": True})
    emit("P1", **activity(1))
    emit("P2", **activity(2))

    entered, release = threading.Event(), threading.Event()

    def append(root, row):
        if row["text"] == "💬 P1":
            entered.set()
            assert release.wait(5)
            if deferred:
                raise OSError("dialogue storage unavailable before the write")
        return host.append(root, row)

    def move(*_):
        assert not host.accepted and physical_pending_for(root, {"child"})
        projects_registry.bind_task_to_project(root, "child", project["id"], origin={"absent": "system"})
        assert projects_registry.project_chat_for_task(root, "child", strict=True) == project["chat_id"]
        release.set()

    def enqueue():
        if entered.wait(5):
            host.bridge.enqueue_local_message("Move while P1 is writing", client_message_id="move")

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    monkeypatch.setattr(server, "_route_owner_message", move)
    input_thread = threading.Thread(target=enqueue)
    input_thread.start()
    try:
        drain(host)
    finally:
        release.set()
        input_thread.join(timeout=6)

    expected = [1, project["chat_id"]]
    rows = dialogue_retry.held_rows(root, "progress") if deferred else host.accepted
    assert [row["chat_id"] for row in rows] == expected
    for kind in ("log", "chat", "connector"):
        frames = [frame for tag, frame, _thread in host.trace if tag == kind]
        steps = [frame["data"] if kind == "log" else frame for frame in frames]
        steps = [frame for frame in steps if frame.get("delegated_activity")]
        assert [frame["chat_id"] for frame in steps] == expected
        assert [("stored_history_id" in frame, "row_address" in frame) for frame in steps] == [(not deferred, not deferred)] * 2
        assert [frame["delegated_activity"]["through_seq"] for frame in steps] == [1, 2]
    assert host.bus.delivered_activity("child", "run-1") == [(1, 2)]


def test_late_program_turn_progress_uses_the_slot_and_keeps_its_private_audience(host):
    # This execution's producer stamp, not a successor's live metadata, supplied both facts.
    task = {"id": "old", "chat_id": 1, "_is_direct_chat": True,
            "_execution_owner": {"kind": "direct", "lane": "conversation"}, "admission_author": {"kind": "task"}}
    emit_turn_step(host.bus, task, "Late private line")
    assert "old" not in host.ctx.RUNNING
    host.bridge._chat_transports[1] = {"provider": "another"}
    drain(host)
    [row] = host.accepted
    assert row["task_id"] == "old" and row["_is_direct_chat"] is True
    assert [item[0] for item in host.trace] == ["card", "chat", "log"]
    assert host.trace[1][1]["transport"] == {}


def test_an_unreadable_binding_cannot_offer_direct_progress_to_the_old_room(host, monkeypatch):
    def unavailable(_root):
        raise store.StoreError("the room binding is unreadable")

    monkeypatch.setattr(store_bindings, "projection", unavailable)
    host.bus.put(progress(1, chat_id=1, _is_direct_chat=True))
    drain(host)
    assert host.accepted == host.trace == []
    assert host.writer.snapshot()["outcomes"] == {"withheld_room": 1}


def test_required_bus_progress_and_off_bus_direct_sends_keep_their_writers(host):
    from supervisor import terminal_delivery
    from tests._dialogue import progress_rows

    root = host.ctx.DRIVE_ROOT
    message_bus.send_with_budget(1, "Immediate", task_id="child", is_progress=True,
                                 progress_meta={"_is_direct_chat": True})
    host.bus.put(progress(1, chat_id=1, _is_direct_chat=True, require_write=True))
    named = progress(2, chat_id=1, _is_direct_chat=True, delivery_id="receipt:child:one")
    assert terminal_delivery.register_pending_delivery(root, named)
    host.bus.put(named)
    drain(host)
    assert host.accepted == [] and not host.writer.snapshot()["outcomes"].get("offered")
    assert [row["text"] for row in progress_rows(root)] == ["Immediate", "P1", "P2"]
    assert terminal_delivery.already_delivered(root, named["delivery_id"])
    assert dialogue_retry.pending_progress(root, None) == 0


@pytest.mark.parametrize("row_error", [True, False], ids=["invalid-row", "unknown"])
@pytest.mark.parametrize("direct", [False, True], ids=["work", "direct"])
def test_claim_of_a_refused_step_is_withdrawn_only_with_positive_proof(host, monkeypatch, row_error, direct):
    chat_id = 6 if direct else 0
    for n in (1, 2):
        host.bus.put(progress(n, chat_id=chat_id, meta=activity(n), _is_direct_chat=direct))

    def append(root, row):
        if row["text"] == "P1":
            return host.append(root, row)
        assert host.bus.delivered_activity("child", "run-1") == [(1, 2)], "a terminal reader sees the in-flight claim"
        if row_error:
            raise ValueError("unencodable row")
        exc = store.StoreError("commit could not be confirmed")
        exc.rollback_confirmed = False
        raise exc

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    drain(host)
    assert host.bus.delivered_activity("child", "run-1") == [(1, 1 if row_error else 2)]
    assert [frame[1]["content"] for frame in host.trace if frame[0] == "chat"] == (["P1"] if row_error else ["P1", "P2"])
    if not row_error:
        for tag, payload, _ in host.trace:
            frame = payload["data"] if tag == "log" else payload
            if tag in ("log", "chat", "connector") and frame.get("content", frame.get("text")) == "P2":
                assert not ({"stored_history_id", "row_address", "pending_row"} & frame.keys())
                assert frame["delegated_activity"]["through_seq"] == 2
    assert [row["text"] for row in host.accepted] == ["P1"]
    assert dialogue_retry.pending_progress(host.ctx.DRIVE_ROOT, None) == 0
    assert not host.writer.pending and host.bus.qsize() == 0


def test_busy_dialogue_shows_the_step_without_a_storage_wait_and_saves_it_once(host, monkeypatch):
    from tests._dialogue import pin_retry_store as pinned, progress_rows, seed_retry_store as seed

    root = host.ctx.DRIVE_ROOT
    monkeypatch.setattr(dialogue_store, "probed_tier", lambda _: store.TIER_ENFORCED)
    seed(root, monkeypatch)
    refusals = []

    def append(root, row):
        try:
            return host.persist(root, row)
        except store.StoreBusy as exc:
            refusals.append((exc.reason, exc.store_phase, exc.store_busy_timeout_sec))
            raise

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    host.bus.put(progress(0, chat_id=6))  # a working connection; no earlier progress debt
    drain(host)
    assert [row["text"] for row in progress_rows(root)] == ["P0"]
    host.trace.clear()
    with pinned(root, writer=True):
        host.bus.put(progress(1, chat_id=6))
        drain(host)
        assert refusals == [("contention", "acquire", 0)]  # SQLite's own witness, not a wall-clock bound
        assert [item[1]["content"] for item in host.trace if item[0] == "chat"] == ["P1"]
        assert [row["text"] for row in progress_rows(root)] == ["P0"]

    host.bus.put(progress(2, chat_id=6))  # the now-free database must not let it overtake P1
    drain(host)
    assert [row["text"] for row in progress_rows(root)] == ["P0"]
    live = list(host.trace)
    assert [kind for kind, *_ in live] == ["chat", "connector", "log"] * 2
    for kind, frame, _ in live:
        assert not ({"row_address", "stored_history_id"} & (frame["data"] if kind == "log" else frame).keys())
    assert dialogue_retry.drain() == 2
    assert [row["text"] for row in progress_rows(root)] == ["P0", "P1", "P2"]
    assert [item for item in host.trace if item[0] not in {"card", "chat_row_saved"}] == live
    receipts = [frame for kind, frame, *_ in host.trace if kind == "chat_row_saved"]
    assert [frame["pending_row"] for frame in receipts] == [frame["pending_row"] for kind, frame, *_ in live if kind == "chat"]


@pytest.mark.parametrize("socket_outcome", ["accepted", "refused", "raised"])
def test_ordered_log_is_companion_only_when_the_same_room_socket_took_chat(host, monkeypatch, socket_outcome):
    attempted = []

    def live(frame):
        if frame["type"] == "chat":
            attempted.append(frame)
            if socket_outcome == "raised":
                raise OSError("the socket did not return a receipt")
            if socket_outcome == "refused":
                return False
        host.trace.append((frame["type"], frame, threading.get_ident()))
        return True

    monkeypatch.setattr(host.bridge, "_broadcast_fn", live)
    host.bus.put(progress(1, chat_id=6))
    drain(host)
    [chat] = attempted
    [log] = [frame for kind, frame, *_ in host.trace if kind == "log"]
    assert log["chat_id"] == chat["chat_id"] == 6
    assert log["data"]["type"] == "send_message" and chat["type"] == "chat"
    assert (log["data"].get("chat_row_companion") is True) is (socket_outcome == "accepted")
    assert log["data"]["stored_history_id"] == chat["stored_history_id"]
    assert log["data"]["row_address"] == chat["row_address"]
    assert "chat_row_companion" not in host.accepted[-1]
    assert sum(kind == "chat" for kind, *_ in host.trace) == (socket_outcome == "accepted")
    assert sum(kind == "connector" for kind, *_ in host.trace) == (socket_outcome != "raised")
    assert not host.writer.pending and host.bus.qsize() == 0


def test_an_independent_step_can_commit_while_progress_is_still_owed(host, monkeypatch):
    attempts = []

    def append(root, row):
        attempts.append(store.bounded_wait(10))
        number = int(row["text"][1:])
        if number in (0, 4, 6, 7):
            return host.append(root, row)
        exc = store.StoreBusy("a measured refusal", reason="contention")
        exc.rollback_confirmed = True
        exc.store_phase = "body" if number == 1 else "acquire"
        raise exc

    monkeypatch.setattr(dialogue_store, "append_progress", append)

    def plan(n):
        return progress(n, task_id=f"task-{n}", meta={key: f"{key}-{n}" for key in
                                             ("root_task_id", "parent_task_id", "subagent_task_id")})

    for n in range(6):
        host.bus.put(plan(n))
    drain(host)
    drain(host)  # an empty bus does not clear the retained debt
    host.bus.put(plan(6))
    drain(host)
    assert attempts == [0] * 7 and host.writer.snapshot()["outcomes"]["acquire_busy"] == 3
    assert [row["text"] for row in host.accepted] == ["P0", "P4", "P6"]
    assert [row["text"] for row in dialogue_retry.held_rows(host.ctx.DRIVE_ROOT, "progress")] == ["P1", "P2", "P3", "P5"]
    with monkeypatch.context() as retry:
        retry.setattr(dialogue_store, "append_progress", host.persist)
        assert dialogue_retry.drain() == 4
    host.bus.put(plan(7))
    drain(host)
    assert attempts == [0] * 8 and host.accepted[-1]["text"] == "P7"


def test_an_identical_step_in_one_tree_waits_behind_its_predecessor_and_sse_sees_both(host, monkeypatch):
    import asyncio

    from starlette.requests import Request

    from ouroboros.cli import _parse_sse_lines
    from ouroboros.gateway import task_events
    from ouroboros.task_results import write_task_result
    from supervisor import workers
    from tests._dialogue import progress_rows

    root = host.ctx.DRIVE_ROOT
    write_task_result(root, "root", "running", chat_id=0)
    host.trace.clear()  # first-use current-store import precedes the task's progress
    attempts, tokens = [], []
    emit = message_bus.publish_event

    def live_frames():
        return [frame for kind, frame, _thread in host.trace if kind in ("log", "chat", "connector")]

    def connector(topic, frame):
        token = capture_progress_predecessor(root, ["root"])
        assert token is not None and token is capture_progress_predecessor(root, None) and token() is None
        assert capture_progress_predecessor(root, ["foreign"]) is None
        tokens.append(token)
        emit(topic, frame)

    def refused(_root, row):
        attempts.append(row)
        exc = store.StoreLost("temporary store loss")
        exc.rollback_confirmed, exc.store_phase = True, "body"
        raise exc

    monkeypatch.setattr(dialogue_store, "append_progress", refused)
    monkeypatch.setattr(message_bus, "publish_event", connector)
    host.bus.put(progress(1))
    host.bus.put(progress(1))  # byte-identical is two steps, not a content-addressed replay
    drain(host)
    assert len(attempts) == 1  # the second step never reached SQLite
    held = dialogue_retry.held_rows(root, "progress")
    assert len(held) == 2 and held[0] == attempts[0]
    assert [{k: v for k, v in row.items() if k != "progress_offer_id"} for row in held] == [
        {k: v for k, v in attempts[0].items() if k != "progress_offer_id"}] * 2
    keys = [frame["pending_row"] for kind, frame, *_ in host.trace if kind == "chat"]
    assert len(keys) == len(set(keys)) == 2
    assert all(dialogue_retry.resolve_pending(root, key) is None for key in keys)
    assert host.writer.snapshot()["outcomes"]["write_deferred"] == 1
    assert host.writer.snapshot()["outcomes"]["retry_predecessor"] == 1
    assert not host.writer.pending
    one, two = tokens
    assert 0 < one() < two() == dialogue_retry.pending_progress(root, None)
    assert capture_progress_predecessor(root, None) is None
    roots = frozenset({dialogue_retry.dialogue_root(root).key})
    parts = ("child", "parent", "root", "subagent")
    assert dialogue_retry.pending_across(roots, frozenset({"foreign"})) == 0
    assert all(dialogue_retry.pending_across(roots, frozenset({part})) == two() for part in parts)
    assert not physical_pending_for(root, {*parts, "foreign"})

    live = live_frames()
    assert [kind for kind, *_ in host.trace] == ["chat", "connector", "log"] * 2
    assert all(thread == host.foreground for _kind, _frame, thread in host.trace)
    monkeypatch.setattr(dialogue_store, "append_progress", host.persist)
    write_task_result(root, "root", "completed", chat_id=0, result="Finished")
    monkeypatch.setattr(workers, "get_event_q", lambda *, create: host.bus)
    observed = []

    async def finish_writes(_delay):
        assert not observed and not progress_rows(root)
        observed.append(dialogue_retry.drain())

    async def follow():
        request = Request({"type": "http", "method": "GET", "path_params": {"task_id": "root"},
                           "query_string": b"wait=5", "headers": [],
                           "app": SimpleNamespace(state=SimpleNamespace(drive_root=root))})
        response = await task_events.api_task_events(request)
        assert response.status_code == 200
        return [event async for frame in response.body_iterator
                for event in _parse_sse_lines(frame.encode().splitlines(keepends=True))]

    monkeypatch.setattr(task_events, "asyncio", SimpleNamespace(to_thread=asyncio.to_thread, sleep=finish_writes))
    stream = asyncio.run(follow())
    assert observed == [2]
    assert [event["data"]["content"] for event in stream if event["type"] == "progress"] == ["P1", "P1"]
    assert [event["type"] for event in stream if event["type"] in {"progress", "task_result", "error"}] == [
        "progress", "progress", "task_result"]
    assert stream[-1]["data"]["result"] == "Finished"
    saved = progress_rows(root)
    assert saved == held
    resolved = [dialogue_retry.resolve_pending(root, key) for key in keys]
    assert [entry.row for entry in resolved] == held
    assert len({entry.seq for entry in resolved}) == 2
    receipts = [frame for kind, frame, *_ in host.trace if kind == "chat_row_saved"]
    assert [frame["pending_row"] for frame in receipts] == keys
    assert [frame["stored_history_id"] for frame in receipts] == [f"progress:{entry.seq}" for entry in resolved]
    assert len({frame["row_address"] for frame in receipts}) == 2
    assert all("content" not in frame and "text" not in frame for frame in receipts)
    assert dialogue_retry.drain() == 0
    assert sum(kind == "chat_row_saved" for kind, *_ in host.trace) == 2
    assert not physical_pending_for(root, {"root"}) and live_frames() == live
    assert 0 < one() < two() and dialogue_retry.pending_progress(root, None) == 0
    assert [item[1] for item in host.trace if item[0] == "card"] == sorted(
        row.seq for row in dialogue_store.newest(root, "progress", limit=2))


@pytest.mark.parametrize("lineage", [("alias",), None], ids=["alias", "unknown"])
def test_send_seam_carries_ordering_lineage_without_adding_it_to_the_row(host, lineage):
    root = host.ctx.DRIVE_ROOT
    old = {"task_id": "old", "chat_id": 1, "ts": "2026-01-01T00:00:00+00:00", "text": "P1"}
    assert dialogue_retry.retain_progress(root, old, lineage=("alias",))
    message_bus.send_with_budget(1, "P2", is_progress=True, task_id="new",
                                 offer_progress=host.writer.offer, withdraw_progress=lambda: pytest.fail("is live"),
                                 progress_lineage=lineage)
    token = capture_progress_predecessor(root, ["alias" if lineage else "foreign"])
    assert token is not None and token() is None
    assert host.writer.publish_ready() and not host.accepted
    previous, new = dialogue_retry.held_rows(root, "progress")
    assert previous == old and new["task_id"] == "new" and new["text"] == "P2"
    assert not ({"lineage", "progress_lineage"} & new.keys())
    assert token() == dialogue_retry.pending_progress(root, ["alias" if lineage else "foreign"])
    assert token() == dialogue_retry.pending_progress(root, None) > 0
    roots = frozenset({dialogue_retry.dialogue_root(root).key})
    assert not physical_pending_for(root, {"alias", "new"})
    assert dialogue_retry.pending_across(roots, frozenset({"alias"})) == 0
    assert dialogue_retry.pending_across(roots, frozenset({"new"})) == token()
    assert [item[1]["content"] for item in host.trace if item[0] == "chat"] == ["P2"]


def test_retry_overflow_keeps_the_slot_and_claim_through_the_last_live_sink(host, monkeypatch):
    from supervisor import queue

    root = host.ctx.DRIVE_ROOT
    tokens = []
    host.ctx.RUNNING["child"] = {"task": {"id": "child", "chat_id": 6}}
    monkeypatch.setattr(queue, "RUNNING", host.ctx.RUNNING)
    monkeypatch.setattr(dialogue_retry, "MAX_BYTES", 1)

    def refused(_root, _row):
        raise OSError("dialogue storage unavailable before the write")

    def connector(topic, frame):
        assert topic == message_bus.CHAT_OUTBOUND
        assert physical_pending_for(root, {"child"}) and dialogue_retry.pending_progress(root, None) == 0
        token = capture_progress_predecessor(root, ["child"])
        assert token is not None and token() is None
        tokens.append(token)
        host.trace.append(("connector", frame, threading.get_ident()))

    broadcast = host.bridge._broadcast_fn

    def check_log(frame):
        if frame["type"] == "log" and frame["data"]["type"] == "send_message":
            assert physical_pending_for(root, {"child"}) and tokens[0]() is None
        return broadcast(frame)

    monkeypatch.setattr(dialogue_store, "append_progress", refused)
    monkeypatch.setattr(message_bus, "publish_event", connector)
    monkeypatch.setattr(host.bridge, "_broadcast_fn", check_log)
    host.bus.put(progress(1, chat_id=6, meta={**activity(1), "row_address": "unconfirmed", "stored_history_id": "progress:999"}))
    drain(host)
    assert [kind for kind, *_ in host.trace] == ["chat", "connector", "log"]
    for kind, payload, thread in host.trace:
        frame = payload["data"] if kind == "log" else payload
        assert not ({"stored_history_id", "row_address", "pending_row"} & frame.keys())
        assert frame["delegated_activity"]["through_seq"] == 1 and thread == host.foreground
    assert not physical_pending_for(root, {"child"}) and dialogue_retry.pending_progress(root, None) == 0
    assert host.writer.snapshot()["outcomes"]["retry_unretained"] == 1
    assert dialogue_retry.snapshot()["evicted"] == 1 and [token() for token in tokens] == [0]
    assert host.bus.delivered_activity("child", "run-1") == [(1, 1)]


@pytest.mark.parametrize("ordinary", [False, True], ids=["abort", "drain"])
def test_close_records_a_slot_whose_daemon_never_took_it(host, monkeypatch, ordinary):
    root = host.ctx.DRIVE_ROOT
    signal = host.bridge.inbox_signal
    may_start = threading.Event()
    start, notify = host.writer._run, signal.notify_all

    def start_late():
        assert may_start.wait(5)
        start()

    def notify_close():
        if host.writer._closed:
            may_start.set()
        notify()

    monkeypatch.setattr(host.writer, "_run", start_late)
    monkeypatch.setattr(signal, "notify_all", notify_close)
    message_bus.send_with_budget(1, "Not yet started", is_progress=True, task_id="child",
                                 offer_progress=host.writer.offer, withdraw_progress=lambda: None)
    assert host.writer.pending and not host.writer.ready
    token = capture_progress_predecessor(root, ["child"])
    assert token is not None and token() is None
    host.writer.close(retain_unwritten=ordinary)
    assert not host.writer.pending and not host.accepted and not host.trace
    assert host.writer.snapshot()["outcomes"]["closed_before_write"] == 1
    assert [row["text"] for row in dialogue_retry.held_rows(root, "progress")] == (["Not yet started"] if ordinary else [])
    assert token() is None  # retained or abandoned, this generation never published its live step
    assert bool(dialogue_retry.pending_progress(root, None)) is ordinary


@pytest.mark.parametrize("outcome", ["no-effect", "unknown", "invalid", "already-retained", "committed"])
def test_close_transfers_only_a_proven_unwritten_step_not_already_handed_off(host, monkeypatch, outcome):
    root = host.ctx.DRIVE_ROOT
    signal = host.bridge.inbox_signal

    def append(_root, _row):
        if outcome == "committed":
            return host.append(_root, _row)
        if outcome == "unknown":
            exc = store.StoreError("commit unknown")
            exc.rollback_confirmed = False
            raise exc
        if outcome == "invalid":
            raise ValueError("unencodable row")
        raise OSError("dialogue storage unavailable before the write")

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    message_bus.send_with_budget(1, "P1", is_progress=True, task_id="child", narration=True,
                                 offer_progress=host.writer.offer, withdraw_progress=lambda: None)
    with signal:
        assert signal.wait_for(lambda: host.writer.ready, 5)
    token = capture_progress_predecessor(root, ["child"])
    assert token is not None and token() is None
    if outcome == "already-retained":
        assert host.writer.publish_ready()
    else:
        host.stop.set()
        assert not host.writer.publish_ready() and physical_pending_for(root, {"child"})
    before = list(host.trace)
    host.writer.close(retain_unwritten=True)
    assert not host.writer.pending and host.trace == before
    kept = outcome in ("no-effect", "already-retained")
    assert [row["text"] for row in dialogue_retry.held_rows(root, "progress")] == (["P1"] if kept else [])
    if outcome == "committed":
        # The writer projected the confirmed card before ready; Stop still kept every live sink silent.
        [card] = before
        assert card[:2] == ("card", 10) and card[2] != host.foreground
    else:
        assert [item[0] for item in before] == (["chat", "connector", "log"] if outcome == "already-retained" else [])
    assert bool(host.accepted) is (outcome == "committed")
    if outcome != "already-retained":
        assert token() is None  # a concurrent replay must not advance even if P committed without a frame


@pytest.mark.parametrize("wait_inside_pass", [True, False], ids=["inside-pass", "carried-slot"])
def test_an_ordinary_stop_releases_either_foreground_wait_before_the_append(host, monkeypatch, wait_inside_pass):
    entered, parked, returned, release = (threading.Event() for _ in range(4))
    observe_foreground_wait(host, monkeypatch, parked.set)
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda *_: pytest.fail("the suffix was not taken"))

    def append(root, row):
        entered.set()
        assert release.wait(15)
        return host.append(root, row)

    def stop():
        if entered.wait(5) and parked.wait(5):
            host.stop.set()  # no inbox write, ready notification or stop callback
            if returned.wait(3):
                return
        release.set()  # fail the test without stranding a waiter on the broken path

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    if wait_inside_pass:
        host.bus.put(progress(1, chat_id=1, _is_direct_chat=True))
    else:
        # A previous intake returned with its write still outstanding, before the next take.
        host.writer.offer({"task_id": "child", "text": "P1"},
                          lambda _: pytest.fail("a stopped foreground must not publish"), lambda: None)
    host.bus.put({"type": "task_done", "task_id": "child"})
    stopper = threading.Thread(target=stop)
    stopper.start()
    try:
        drain(host)
        assert not release.is_set(), "the foreground still waited for the writer or the whole pass deadline"
        assert host.stop.is_set() and host.writer.pending and host.trace == host.accepted == []
        assert host.bus.qsize() == 1 and host.bus.takes == int(wait_inside_pass)
    finally:
        returned.set()
        release.set()
        stopper.join(timeout=6)


def test_the_duty_cannot_replay_an_ordinary_final_queued_behind_a_held_progress_step(host, monkeypatch):
    from supervisor import terminal_delivery

    replayed, puts, failures, entered = [], [], [], threading.Event()
    finished = threading.Event()
    host.bus.put(progress(1, chat_id=6))
    did = terminal_delivery.delivery_id_for("child", "F")
    final = {"type": "send_message", "task_id": "child", "chat_id": 6, "text": "F",
             "delivery_id": did, "role": "assistant", "terminal_origin": "model_final"}
    root = host.ctx.DRIVE_ROOT
    assert terminal_delivery.register_pending_delivery(root, final)
    host.bus.put(final)
    host.bus.put({"type": "task_done", "task_id": "child"})
    monkeypatch.setitem(events.EVENT_HANDLERS, "task_done", lambda *_, **__: host.trace.append(("done",)))
    monkeypatch.setattr(terminal_delivery, "_REPLAY_MIN_AGE_SEC", 0)  # make the ordinary debt due during the hold
    put_unless_outstanding = host.bus.put_unless_outstanding

    def attempt(event):
        admitted = put_unless_outstanding(event)
        puts.append((event["delivery_id"], event.get("_delivery_replay"), admitted))
        return admitted

    def append(root, row):
        entered.set()
        assert finished.wait(5), "the off-loop duty must finish without waiting on this write"
        return host.append(root, row)

    def replay():
        try:
            assert entered.wait(5) and host.writer.pending
            [pending] = terminal_delivery.pending_deliveries(root)
            assert pending["delivery_id"] == did and not pending.get("delivery_deferred")
            assert host.bus.delivery_outstanding(did)
            replayed.extend(terminal_delivery.replay_pending_deliveries(root, event_queue=host.bus))
            assert host.trace == [] and host.bus.delivery_outstanding(did)
        except Exception as exc:
            failures.append(exc)
        finally:
            finished.set()

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    monkeypatch.setattr(host.bus, "put_unless_outstanding", attempt)
    duty = threading.Thread(target=replay)
    duty.start()
    try:
        drain(host)
    finally:
        finished.set()
        duty.join(timeout=6)
    assert not failures and not replayed and puts == [(did, True, False)]
    assert terminal_delivery.already_delivered(root, did) and not host.bus.delivery_outstanding(did)
    assert [item[1]["text"] for item in host.trace if item[0] == "connector"] == ["P1", "F"]
    assert [item[1]["content"] for item in host.trace if item[0] == "chat"] == ["P1", "F"]
    [logged_step] = [i for i, item in enumerate(host.trace) if item[0] == "log" and item[1]["data"].get("content") == "P1"]
    [chat_final] = [i for i, item in enumerate(host.trace) if item[0] == "chat" and item[1]["content"] == "F"]
    assert logged_step < chat_final  # neither live lane of P1 can be overtaken by the final
    assert host.trace[-1] == ("done",) and host.bus.qsize() == 0


def test_restart_during_the_append_finishes_the_taken_tail_after_its_pass_budget(host, monkeypatch):
    from ouroboros import server_liveness
    from ouroboros.task_results import new_task_id
    from supervisor import terminal_delivery
    from tests._dialogue import chat_rows, progress_rows

    root = host.ctx.DRIVE_ROOT
    restart, clock = threading.Event(), [10.0]
    monkeypatch.setattr(server_liveness, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 0.25)
    # A fresh task has its own id; another test's receipt must not suppress this transport.
    task_id = new_task_id()
    did = terminal_delivery.delivery_id_for(task_id, "F")
    final = {"type": "send_message", "task_id": task_id, "chat_id": 1, "text": "F", "delivery_id": did,
             "terminal_origin": "model_final", "role": "assistant"}
    assert not terminal_delivery.pending_deliveries(root)
    host.bus.put(progress(1, chat_id=1, task_id=task_id))
    host.bus.put(final)  # deliberately uninsured when the foreground takes it

    def append(root, row):
        assert threading.get_ident() != host.foreground
        restart.set()
        clock[0] += 1.0  # longer than the shared pass since the bus took both rows
        host.bus.put(progress(2, chat_id=1, task_id=task_id))  # outside the take
        host.bridge.enqueue_local_message("Next generation", client_message_id="queued")
        return host.persist(root, row)

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    drain(host, restart_requested=restart.is_set)
    assert [item[1]["content"] for item in host.trace if item[0] == "chat"] == ["P1", "F"]
    assert [row["text"] for row in progress_rows(root)] == ["P1"]
    assert [row["text"] for row in chat_rows(root) if row.get("direction") == "out"] == ["F"]
    assert terminal_delivery.already_delivered(root, did)
    assert host.bridge.has_pending_inbox() and host.offset == [0]
    assert (host.bus.takes, host.bus.restores, host.bus.qsize(), host.writer.pending) == (1, 0, 1, False)


@pytest.mark.parametrize("closing", [False, True], ids=["next-pass", "ordinary-close"])
def test_running_child_terminal_notice_does_not_block_parent_mail_or_lose_log_on_next_pass(host, monkeypatch, closing):
    import server
    from ouroboros import server_control, server_maintenance
    from ouroboros.conversation_lease import open_author_intake
    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.server_owner_routing import _route_owner_message
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import message_ingress, queue
    from tests._dialogue import chat_rows, confirm_first_use, progress_rows
    from tests._dialogue import seed_retry_store as seed
    from tests.test_task_done_durable_vs_transport import _seed

    root = host.ctx.DRIVE_ROOT
    confirm_first_use(root)
    monkeypatch.setattr(dialogue_store, "probed_tier", lambda _: store.TIER_ENFORCED)
    monkeypatch.setattr(store_bindings, "projection", host.read_bindings)
    seed(root, monkeypatch, mode="WAL")
    child = {"id": "child", "chat_id": 1, "delegation_role": "subagent", "role": "reader", "type": "task",
             "parent_task_id": "middle", "root_task_id": "root-9", "_progress_ancestors": ["middle", "ancestor", "root-9"]}
    parent = {"id": "root-9", "root_task_id": "root-9", "chat_id": 1, "drive_root": str(root),
              "_is_direct_chat": True, "_execution_owner": {"kind": "direct", "lane": "conversation"},
              "metadata": {"origin_suppressed": True}}
    host.ctx.RUNNING.update({"child": {"task": child}, "root-9": {"task": parent, "attempt": 1, "lane": "conversation"}})
    host.ctx.WORKERS = {}
    host.ctx.persist_queue_snapshot = lambda **_: None
    host.ctx.handle_chat_direct = lambda *_a, **_k: pytest.fail("the correction started another turn")
    monkeypatch.setattr(queue, "RUNNING", host.ctx.RUNNING)
    write_task_result(root, "root-9", "running", chat_id=1, root_task_id="root-9", delegation_role="root")
    _seed(root, "child", 1, parent_task_id="middle")
    assert not prepare_terminal_task_files(root, child)["error"]
    assert open_author_intake(root, "root-9", "owner:1", attempt=1)
    host.bridge.handle_web_message("fail this intake", client_message_id="fail")
    host.bridge.handle_web_message("change the plan", client_message_id="correction")
    updates = host.bridge.get_updates(0, timeout=0)
    assert [item["message"]["client_message_id"] for item in updates] == ["fail", "correction"]
    receipt = dialogue_store.accepted_row(root, 1, "correction")
    source, _ = owner_row_source(receipt.row)
    host.bus.put({"type": "task_done", "task_id": "child", "chat_id": 1, "_files_prepared_attempt": 1})
    entered, release = threading.Event(), threading.Event()
    commit = store.commit

    def held_commit(conn, *args, **kwargs):
        if conn.in_transaction and threading.current_thread().name == "supervisor-progress-writer" and not release.is_set():
            assert conn.execute("SELECT count(*) FROM dialogue WHERE stream='progress'").fetchone()[0] == 1
            entered.set()
            assert release.wait(5), "an accepted correction must run before the held progress commit can finish"
        return commit(conn, *args, **kwargs)

    def durable_done():
        file = root / "logs" / "events.jsonl"
        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []
        return [row for row in rows if (row.get("type"), row.get("task_id")) == ("task_done", "child")]

    def summaries():
        return [row for row in chat_rows(root) if row.get("summary_id") == "task-terminal:child"]

    def route(bridge, ctx, incoming):
        assert physical_pending_for(root, ["child"]) and physical_pending_for(root, ["root-9"])
        assert len(durable_done()) == 1 and not summaries()  # the lifecycle source already survived
        assert capture_progress_predecessor(root, ["ancestor"]) is not None
        assert capture_progress_predecessor(root, ["sibling"]) is None
        if incoming["text"] == "fail this intake":
            raise ValueError("an accepted update failed")
        assert incoming["origin_message_ref"] == source
        _route_owner_message(bridge, ctx, incoming)
        [letter] = drain_owner_entries(root, "root-9")
        assert (letter["msg_id"], letter["text"]) == ("correction:root-9", "change the plan")
        assert letter["origin_message_ref"] == source
        release.set()

    def enqueue():
        if entered.wait(5):
            host.bridge.requeue_updates(updates)

    monkeypatch.setattr(store, "commit", held_commit)
    monkeypatch.setattr(dialogue_store, "append_progress", host.persist)
    monkeypatch.setattr(message_bus, "record_inbound_message", message_ingress.record_inbound_message)
    monkeypatch.setattr(server, "_route_owner_message", route)
    thread = threading.Thread(target=enqueue)
    thread.start()
    try:
        with pytest.raises(ValueError, match="an accepted update failed"):
            drain(host)
        assert host.writer.pending and not release.is_set() and len(durable_done()) == 1
        assert "child" not in host.ctx.RUNNING and "root-9" in host.ctx.RUNNING
        if closing:
            latch = threading.Lock()
            monkeypatch.setattr(server_maintenance, "host_duty", lambda _: SimpleNamespace(latch=latch))
            host.stop.set()
            release.set()  # ordinary close starts before the COMMIT returns
            server_control.finish_supervisor_progress(root, host.writer, deadline=time.monotonic() + 4)
            assert not latch.locked()
        else:
            drain(host)  # the bridge tail is requeued; the terminal publication stays with its slot
    finally:
        release.set()
        thread.join(timeout=6)
    [row] = [row for row in progress_rows(root) if row.get("system_type") == "subagent_terminal_notice"]
    assert row["task_id"] == "child"
    [done] = durable_done()
    assert "executor_route" not in done and "execution_evidence" not in done
    assert len(summaries()) == 1
    assert load_task_result(root, "child")["canonical_terminal_projection"]["summary_id"] == "task-terminal:child"
    trace = [(tag, p.get("system_type") if tag == "chat" else p["data"].get("type"))
             for tag, p, _ in host.trace if (tag == "chat" and p.get("role") != "user")
             or (tag == "log" and p["data"].get("type") == "task_done")]
    assert trace == ([] if closing else [("chat", "subagent_terminal_notice"), ("log", "task_done")])
    assert not host.writer.pending and "child" not in host.ctx.RUNNING and "root-9" in host.ctx.RUNNING


@pytest.mark.parametrize("tier", [store.TIER_NAME, store.TIER_ENFORCED], ids=["name", "persist"])
def test_child_ending_keeps_its_summary_while_current_lock_is_held_as_its_notice_returns(host, monkeypatch, tier):
    import sqlite3
    from contextlib import closing

    from ouroboros import store_import
    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.task_results import load_task_result
    from supervisor import queue
    from tests._dialogue import chat_rows, confirm_first_use
    from tests.test_task_done_durable_vs_transport import _seed

    root = host.ctx.DRIVE_ROOT
    monkeypatch.setattr(store_import, "_lock_tier", lambda *_a: {"tier": tier, "basis": "test"})
    if tier == store.TIER_ENFORCED:
        current = store.store_path(root)
        filesystem = store._filesystem_type
        # The importer chooses the journal on a sibling before publishing current.sqlite.

        def current_filesystem(path):
            if path == current or (path.parent == current.parent and path.name.startswith(f"{current.name}.import-")):
                return None
            return filesystem(path)

        monkeypatch.setattr(store, "_filesystem_type", current_filesystem)
    confirm_first_use(root)
    child = {"id": "child", "chat_id": 1, "delegation_role": "subagent", "role": "reader", "type": "task",
             "parent_task_id": "root-9", "root_task_id": "root-9"}
    host.ctx.RUNNING["child"] = {"task": child}
    host.ctx.WORKERS = {}
    host.ctx.persist_queue_snapshot = lambda **_: None
    monkeypatch.setattr(queue, "RUNNING", host.ctx.RUNNING)
    _seed(root, "child", 1)
    assert store.probe(root) == ("present", tier)
    assert not prepare_terminal_task_files(root, child)["error"]
    host.trace.clear()
    events.dispatch_event({"type": "task_done", "task_id": "child", "chat_id": 1, "_files_prepared_attempt": 1},
                          host.ctx, progress_writer=host.writer)
    assert "child" not in host.ctx.RUNNING and host.writer.pending  # the ending waits for its notice
    with host.bridge.inbox_signal:
        assert host.bridge.inbox_signal.wait_for(lambda: host.writer.ready, 5)
    take, held, release = threading.Event(), threading.Event(), threading.Event()

    def hold():
        if take.wait(10):
            if tier == store.TIER_NAME:
                with store.name_lock(root, store.LOCK_NAME, timeout_sec=5):
                    held.set()
                    release.wait(30)
            else:
                with closing(sqlite3.connect(store.store_path(root), timeout=5)) as conn:
                    assert conn.execute("PRAGMA journal_mode=PERSIST").fetchone()[0] == "persist"
                    conn.execute("BEGIN EXCLUSIVE")
                    held.set()
                    release.wait(30)
                    conn.rollback()

    holder = threading.Thread(target=hold)
    holder.start()
    slot = host.writer._slot
    publish = slot.publish

    def published(receipt, **shown):
        publish(receipt, **shown)
        take.set()  # another worker excludes readers as the notice publication returns
        assert held.wait(5)
        if tier == store.TIER_ENFORCED:
            with store.acquisition_budget(0), pytest.raises(store.StoreBusy) as blocked:
                load_task_result(root, "child", strict=True)
            assert blocked.value.lock_name is None and store.busy(blocked.value.__cause__, exact=True)
            assert blocked.value.__cause__.store_phase == "acquire"

    slot.publish = published
    try:
        assert host.writer.publish_ready()
        assert held.is_set() and holder.is_alive()  # the ending ran under the lock and did not wait for it
        [live] = [frame["data"] for tag, frame, *_ in host.trace
                  if tag == "log" and frame["data"].get("type") == "task_done"]
        assert (live["task_id"], live["status"]) == ("child", "completed")
    finally:
        take.set()
        release.set()
        holder.join(timeout=6)
    assert not holder.is_alive()
    dialogue_retry.drain()
    [summary] = [row for row in chat_rows(root) if row.get("summary_id") == "task-terminal:child"]
    assert summary["task_id"] == "child"
    # The receipt stays a compare-and-set: it was refused under the lock, never written past it.
    assert not load_task_result(root, "child").get("canonical_terminal_projection")


_HELD_ANSWER_CASES = [*((outcome, "model_final") for outcome in (
    "sent", "refused", "refused-before-done", "outbox-absent", "restart", "restart-with-root", "restart-after-ack",
    "restart-ack-in-recovery", "reaped", "reaped-without-live-row")),
    # A host-authored System final's receipt names no attempt: after Restart its saved locator still orders the root.
    ("restart-after-ack", "host_notice"), ("restart-ack-in-recovery", "host_notice")]


@pytest.mark.parametrize("answer_outcome, origin", _HELD_ANSWER_CASES,
                         ids=[outcome if origin == "model_final" else f"{outcome}-{origin}"
                              for outcome, origin in _HELD_ANSWER_CASES])
def test_child_ending_follows_its_exact_held_answer(host, monkeypatch, request, answer_outcome, origin):
    from contextlib import ExitStack
    from ouroboros import agent_task_pipeline as pipeline, server_control, server_maintenance
    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.task_results import load_task_result, new_task_id, write_task_result
    from ouroboros.terminal_projection import _publication_lock
    from supervisor import events_chat_delivery as delivery, progress_delivery, queue, terminal_delivery as td, workers
    from tests._dialogue import chat_rows, confirm_first_use

    root, tid = host.ctx.DRIVE_ROOT, new_task_id()
    confirm_first_use(root)
    child = {"id": tid, "type": "task", "chat_id": 1, "role": "reader", "text": "Inspect the sample",
             "delegation_role": "subagent", "parent_task_id": "root-9", "root_task_id": "root-9", "_attempt": 7,
             "_execution_owner": {"task_id": tid, "task_attempt": 7}}
    host.ctx.RUNNING[tid] = {"task": child, "attempt": 7, "worker_id": 9}
    slot = SimpleNamespace(busy_task_id=tid)
    host.ctx.WORKERS = {9: slot}
    host.ctx.persist_queue_snapshot = lambda **_: None
    monkeypatch.setattr(queue, "RUNNING", host.ctx.RUNNING)
    monkeypatch.setattr(progress_delivery, "_fences", {})
    monkeypatch.setattr(progress_delivery, "_unconfirmed", {})
    # Every variant starts as its own serving process: no receipt cache from an earlier variant.
    from collections import deque

    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(delivery, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(delivery, "_DEFERRED_DELIVERIES", set())
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0)
    # The real worker persists its physical owner before emit_task_results; the latter does not mint an attempt.
    write_task_result(root, tid, "running", chat_id=1, delegation_role="subagent", root_task_id="root-9",
                      parent_task_id="root-9", task_attempt=7, execution_owner=child["_execution_owner"])
    pending = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=root, repo_dir=root), None, None, pending, child,
                               "The sample is intact.", {"rounds": 1, "terminal_origin": origin},
                               {"tool_calls": [], "reasoning_notes": []}, time.time(), root / "logs")
    [final] = [event for event in pending if event["type"] == "send_message"]
    [done] = [event for event in pending if event["type"] == "task_done"]
    assert final["delivery_id"] == td.delivery_id_for(tid, final["text"]) and final["task_attempt"] == 7
    assert not prepare_terminal_task_files(root, child)["error"]

    # One child step names both tasks: it also holds the root's own answer below.
    earlier = {"chat_id": 1, "task_id": tid, "root_task_id": "root-9", "ts": "2026-01-01T00:00:00Z", "text": "older step",
               "role": "assistant", "direction": "out", "is_progress": True, "narration": True}
    assert dialogue_retry.retain_progress(root, earlier)
    assert not delivery._handle_send_message(final, host.ctx)
    assert progress_delivery.holds_task_terminal(root, tid)
    # The phase-local handoff can insure F while the earlier progress is still owed.
    # This also makes deletion below an observed disappearance, rather than a never-registered first send.
    assert delivery.handoff_volatile(root) == 0
    assert [row["delivery_id"] for row in td.pending_deliveries(root)] == [final["delivery_id"]]
    sends_refused, send = [], message_bus.send_with_budget

    def refuse_without_receipt(chat_id, text, **kwargs):
        if text == final["text"]:
            sends_refused.append(chat_id)
            raise store.StoreLost("the answer's chat append returned no receipt")
        return send(chat_id, text, **kwargs)

    reaped = answer_outcome.startswith("reaped")
    unrelated_fences = []
    if reaped:
        from supervisor.task_reaper import _finish_self_finalized_task

        # The reaper has the saved result and prepared files, without the worker's buffered task_done.
        # Neither an older attempt nor an independent delivery of this one can own the ending.
        stale_final = {**final, "task_attempt": 6, "text": "Previous attempt's answer",
                       "delivery_id": td.delivery_id_for(tid, "Previous attempt's answer")}
        _, [companion] = delivery.bundled_rows({**final, "terminal_custody_notice": "Custody notice"})
        for unrelated in (stale_final, companion):
            key = progress_delivery.delivery_key(root, unrelated)
            assert progress_delivery.hold(key, unrelated, {}, (tid,), root=root)
            unrelated_fences.append((key, unrelated))
        observed = []

        def put(frame):
            observed.append(frame)
            host.bus.put(frame)

        q = SimpleNamespace(DRIVE_ROOT=root, _task_drive_for_task=lambda *_: root)
        _finish_self_finalized_task(q, SimpleNamespace(get_event_q=lambda: SimpleNamespace(put=put)),
                                   child, tid, "task", "completed", load_task_result(root, tid), None,
                                   worker_id=9, files_prepared_attempt=7)
        [recovered_done] = observed
        assert "_child_answer_id" not in recovered_done
        if answer_outcome == "reaped-without-live-row":
            host.ctx.RUNNING.pop(tid)
    else:
        if answer_outcome == "refused-before-done":
            # The same unknown first send, closed before task_done attaches: no fence remains to follow.
            with monkeypatch.context() as early:
                early.setattr(dialogue_store, "append_progress", host.persist)
                early.setattr(message_bus, "send_with_budget", refuse_without_receipt)
                assert dialogue_retry.drain() == 1
                td.replay_pending_deliveries(root, event_queue=host.bus)
            assert sends_refused == [1] and not progress_delivery.holds_task_terminal(root, tid)
        host.bus.put({**done, "_files_prepared_attempt": 7, "worker_id": 9})
    host.bus.put({"type": "hurry", "task_id": "unrelated"})
    monkeypatch.setitem(events.EVENT_HANDLERS, "hurry", lambda *_: host.trace.append(("control",)))
    drain(host)
    assert ("control",) in host.trace and slot.busy_task_id is None and tid not in host.ctx.RUNNING
    [logged] = [row for line in (root / "logs" / "events.jsonl").read_text().splitlines()
                if (row := json.loads(line)).get("type") == "task_done" and row.get("task_id") == tid]
    assert logged["status"] == "completed"

    def frames():
        return [frame for tag, frame, _ in (row for row in host.trace if len(row) == 3)
                if tag == "chat" and frame.get("task_id") == tid
                or tag == "log" and frame.get("data", {}).get("task_id") == tid
                and frame["data"].get("type") in {"task_done", "task_outcome_updated"}]

    def summaries():
        return [row for row in chat_rows(root) if row.get("summary_id") == f"task-terminal:{tid}"]

    assert frames() == [] and not summaries(), "task_done lifecycle must not publish the child's ending ahead of F"
    for key, unrelated in unrelated_fences:
        assert progress_delivery._fences[(*key, "")].child is None
        progress_delivery.forget(key, unrelated)
    did = final["delivery_id"]
    # F's own send closes before a Restart while its child's card cannot publish: right before an ordinary exit,
    # or as the next process's replay of the saved F.
    acked = answer_outcome in {"restart-after-ack", "restart-ack-in-recovery"}
    with_root = answer_outcome in {"sent", "restart-with-root"} or acked
    if with_root:
        # The root's own final and task_done queue after the child's, behind the same child step.
        from tests.test_progress_delivery import _answer

        parent = {"id": "root-9", "root_task_id": "root-9", "chat_id": 1, "type": "task", "delegation_role": "root",
                  "_attempt": 7}
        host.ctx.RUNNING["root-9"] = {"task": parent}
        root_final = _answer(SimpleNamespace(root=root), "root-9", text="The root's own answer.")
        write_task_result(root, "root-9", "completed", result=root_final["text"], chat_id=1, task_attempt=7,
                          root_task_id="root-9", delegation_role="root", terminal_origin="model_final")
        assert not prepare_terminal_task_files(root, parent)["error"]
        assert not delivery._handle_send_message(root_final, host.ctx)
        events.dispatch_event({"type": "task_done", "task_id": "root-9", "chat_id": 1, "_files_prepared_attempt": 7},
                              host.ctx, progress_writer=host.writer)
        assert progress_delivery.holds_task_terminal(root, "root-9") and "root-9" not in host.ctx.RUNNING
    projection = ExitStack()  # held: the child's card cannot publish at its real publication lock
    request.addfinalizer(projection.close)

    def chat_sends(delivery_id):
        return [row[1].get("content") for row in host.trace
                if len(row) == 3 and row[0] == "chat" and row[1].get("delivery_id") == delivery_id]

    def restart(writer):
        monkeypatch.setattr(server_maintenance, "host_duty", lambda _: SimpleNamespace(latch=threading.Lock()))
        host.stop.set()
        with monkeypatch.context() as shutdown:
            shutdown.setattr(dialogue_store, "append_progress", host.persist)
            server_control.finish_supervisor_progress(root, writer, deadline=time.monotonic() + 5)
        # A new serving process has no closure, bus or receipt cache from the retiring one.
        monkeypatch.setattr(progress_delivery, "_fences", {})
        monkeypatch.setattr(progress_delivery, "_unconfirmed", {})
        monkeypatch.setattr(delivery, "_DEFERRED_DELIVERIES", set())
        monkeypatch.setattr(delivery, "_ACTIVE_DELIVERIES", set())
        monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
        retiring, replacement = host.ctx.bridge, message_bus.LocalChatBridge()
        replacement._broadcast_fn = retiring._broadcast_fn
        retiring._broadcast_fn = lambda *_: pytest.fail("the retiring bridge must stay silent")
        host.ctx.bridge = replacement
        host.ctx.EVENT_Q = host.bus = Bus()
        monkeypatch.setattr(message_bus, "_BRIDGE", replacement)
        monkeypatch.setattr(utils, "_log_sink", make_server_log_sink(replacement, root, running=host.ctx.RUNNING))

    if answer_outcome == "outbox-absent":
        # A readable snapshot lost this exact row; absence is not a send receipt.
        td._registry_path(root).write_text('{"schema_version":4,"pending":{},"delivered":[]}', encoding="utf-8")
    elif answer_outcome.startswith("restart"):
        early = answer_outcome == "restart-after-ack"
        if early:
            assert projection.enter_context(_publication_lock(root, tid))
            monkeypatch.setattr(workers, "get_event_q", lambda **_: host.bus)
            with monkeypatch.context() as retry:
                retry.setattr(dialogue_store, "append_progress", host.persist)
                assert dialogue_retry.drain(after_progress=delivery.held_delivery_pass(root)) == 1
            assert chat_sends(did) == [final["text"]] and progress_delivery.holds_task_terminal(root, "root-9")
        restart(host.writer)
        assert not summaries() and (early or not frames()), "ordinary shutdown only saves the outstanding publication"
        owed = {row["delivery_id"]: row for row in td.pending_deliveries(root)}
        assert set(owed) == {*([] if early else [did]), *([root_final["delivery_id"]] if with_root else [])}
        # The pending F carries the locator; after its receipt, F's answer binding does.
        locator = td._read_registry(root)["answer_bindings"][did] if early else owed[did]
        assert locator["child_completion"]["task_attempt"] == 7 and "root-9" in locator["child_completion"]["ancestors"]
        if answer_outcome == "restart-ack-in-recovery":
            assert projection.enter_context(_publication_lock(root, tid))
            td.replay_pending_deliveries(root, event_queue=host.bus)
            assert chat_sends(did) == [final["text"]] and not summaries()
            assert not chat_sends(root_final["delivery_id"])
            restart(None)
        if acked:
            # Only the saved locator orders the root behind the unpublished ending; an unrelated tree still sends.
            td.replay_pending_deliveries(root, event_queue=host.bus)
            assert not summaries() and not chat_sends(root_final["delivery_id"]), "the root overtook its child's ending"
            # A System receipt names no attempt (exact_sender_fields); the locator beside it keeps F's own for this order.
            binding = td._read_registry(root)["answer_bindings"][did]
            assert (binding.get("task_attempt"), binding["child_completion"].get("final_attempt")) == (
                (7, None) if origin == "model_final" else (None, 7))
            solo = {"id": "solo-5", "root_task_id": "solo-5", "chat_id": 1, "type": "task", "delegation_role": "root",
                    "_attempt": 7}
            solo_final = _answer(SimpleNamespace(root=root), "solo-5", text="An unrelated task's answer.")
            write_task_result(root, "solo-5", "completed", result=solo_final["text"], chat_id=1, task_attempt=7,
                              root_task_id="solo-5", delegation_role="root", terminal_origin="model_final")
            assert not prepare_terminal_task_files(root, solo)["error"]
            delivery._handle_send_message(solo_final, host.ctx)
            assert chat_sends(solo_final["delivery_id"]) == [solo_final["text"]]
            projection.close()

    if answer_outcome == "sent":
        assert dialogue_retry.retain_progress(root, {**earlier, "text": "later step"})
        monkeypatch.setattr(workers, "get_event_q", lambda **_: host.bus)

        def ordered_append(path, row):
            if row["text"] == "later step":
                assert any(frame.get("delivery_id") == did for frame in frames()), "later P extended F's first cut"
                assert summaries(), "the ready child ending was left behind later progress"
            return host.persist(path, row)

        with monkeypatch.context() as retry:
            retry.setattr(dialogue_store, "append_progress", ordered_append)
            assert dialogue_retry.drain(after_progress=delivery.held_delivery_pass(root)) == 2
    elif not answer_outcome.startswith("restart") and answer_outcome != "refused-before-done":
        with monkeypatch.context() as retry:
            retry.setattr(dialogue_store, "append_progress", host.persist)
            assert dialogue_retry.drain() == 1

    with monkeypatch.context() as sender:
        if answer_outcome == "refused":
            sender.setattr(message_bus, "send_with_budget", refuse_without_receipt)
        td.replay_pending_deliveries(root, event_queue=host.bus)
    if answer_outcome.startswith("restart"):
        while host.bus.qsize():
            evt = host.bus.get_nowait()
            try:
                events.dispatch_event(evt, host.ctx)
            finally:
                host.bus.release_delivery(evt["delivery_id"])
    td.replay_pending_deliveries(root, event_queue=host.bus)
    [summary] = summaries()
    assert summary["status"] == "completed" and summary["outcome_final"] is True
    if acked:  # the restored order proves no sending: only a model receipt names the attempt the card needs
        assert summary.get("terminal_delivery", {}).get("state") == (None if origin == "model_final" else "unknown")
    sends = [frame for frame in frames() if frame.get("delivery_id") == did]
    notices = [frame for frame in frames() if frame.get("system_type") == "subagent_terminal_notice"]
    endings = [frame for frame in frames() if frame.get("data", {}).get("type") in {"task_done", "task_outcome_updated"}]
    if answer_outcome in {"sent", "restart", "restart-with-root"} or reaped or acked:
        [sent] = sends
        assert frames().index(sent) < frames().index(endings[0])
        assert sent["content"] == final["text"]
    else:
        assert not sends
        refused = answer_outcome in {"refused", "refused-before-done"}
        assert summary["terminal_delivery"]["state"] == ("exhausted" if refused else "unknown")
        if refused:  # the same warning whether the unknown send came before or after task_done
            assert summary["terminal_delivery"]["reason"] == "first_send_unconfirmed"
    if answer_outcome in {"refused", "refused-before-done"}:
        assert sends_refused == [1] and not delivery._handle_send_message(dict(final), host.ctx)
    if answer_outcome == "reaped-without-live-row":
        assert not notices and len(endings) == 1  # no RUNNING row to authorize a notice
    elif not answer_outcome.startswith("restart"):
        [notice] = notices
        [ending] = endings
        if sends:
            assert frames().index(sends[0]) < frames().index(notice)
        assert frames().index(notice) < frames().index(ending)
    if with_root:
        def at(tag, wanted):
            return [i for i, row in enumerate(host.trace) if len(row) == 3 and row[0] == tag
                    and wanted(row[1] if tag == "chat" else row[1].get("data", {}))]

        [child_sent] = at("chat", lambda frame: frame.get("delivery_id") == did)
        [child_done] = at("log", lambda data: data.get("task_id") == tid
                          and data.get("type") in {"task_done", "task_outcome_updated"})
        [root_sent] = at("chat", lambda frame: frame.get("delivery_id") == root_final["delivery_id"])
        [root_done] = at("log", lambda data: data.get("task_id") == "root-9" and data.get("type") == "task_outcome_updated")
        # A Restart between the two held answers keeps the same order: the saved locator names the root.
        assert child_sent < child_done < root_sent < root_done, "the root settled ahead of its child's ending"
        if answer_outcome == "sent":
            [child_notice] = at("chat", lambda frame: frame.get("task_id") == tid
                                and frame.get("system_type") == "subagent_terminal_notice")
            assert child_sent < child_notice < child_done
        assert not progress_delivery.holds_task_terminal(root, "root-9")
        assert td.terminal_answer_receipts(root, "root-9")["state"] == "delivered"
    assert not progress_delivery.holds_task_terminal(root, tid)
    assert not [row for row in td.pending_deliveries(root) if row.get("task_id") == tid]
    if acked:  # the published ending retired its locator: no later Restart holds the root again
        assert did not in td._read_registry(root).get("answer_bindings", {})


def test_an_intake_error_keeps_the_offset_without_replaying_the_already_taken_updates(host, monkeypatch):
    import server

    entered, release = threading.Event(), threading.Event()
    seen = []
    host.bus.put(progress(1))

    def append(root, row):
        entered.set()
        assert release.wait(5)
        return host.append(root, row)

    def enqueue():
        if entered.wait(5):
            for n in range(3):
                host.bridge.enqueue_local_message(str(n), client_message_id=f"accepted-{n}")

    def route(_bridge, _ctx, incoming):
        seen.append(incoming["text"])
        if incoming["text"] == "1":
            raise ValueError("the second intake failed")

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    monkeypatch.setattr(server, "_route_owner_message", route)
    thread = threading.Thread(target=enqueue)
    thread.start()
    try:
        with pytest.raises(ValueError, match="the second intake failed"):
            drain(host)
        assert seen == ["0", "1"] and host.offset == [3] and host.writer.pending
    finally:
        release.set()
        thread.join(timeout=6)
    drain(host)
    assert seen == ["0", "1", "2"] and host.offset == [4] and not host.writer.pending


def test_writer_defers_the_card_after_the_closing_generation_commit(host, monkeypatch):
    observed = []

    def commit(root, row):
        receipt = host.append(root, row)
        host.stop.set()  # the COMMIT returned only after close (and possibly after grace)
        return receipt

    monkeypatch.setattr(dialogue_store, "append_progress", commit)
    monkeypatch.setattr(task_activity_facts, "record_narration",
                        lambda _, row, *, seq, defer=False: observed.append((row["text"], seq, defer)))
    message_bus.send_with_budget(1, "P1", is_progress=True, narration=True, task_id="child", offer_progress=host.writer.offer)
    with host.bridge.inbox_signal:
        assert host.bridge.inbox_signal.wait_for(lambda: host.writer.ready, 5)
    host.writer.close(retain_unwritten=True)
    assert host.accepted and not host.trace  # no live publisher, and no duplicate write
    assert observed == [("P1", 10, True)]


def test_service_restart_insures_only_already_taken_named_tail(host, monkeypatch):
    import server
    from ouroboros import server_control, server_maintenance, server_process
    from ouroboros.task_results import new_task_id
    from supervisor import terminal_delivery
    from tests._dialogue import chat_rows, confirm_first_use, progress_rows

    root, latch = host.ctx.DRIVE_ROOT, threading.Lock()
    confirm_first_use(root)
    restart = threading.Event()
    for module in (server, server_process):
        monkeypatch.setattr(module, "_restart_requested", restart)
    for name in ("_supervisor_stop", "_exit_signalled"):
        monkeypatch.setattr(server, name, threading.Event())
    monkeypatch.setattr(server_maintenance, "host_duty", lambda _: SimpleNamespace(latch=latch))
    monkeypatch.setattr(host.writer, "_stopping", partial(server._boot_stopping, include_restart=False))
    tid = new_task_id()
    did = terminal_delivery.delivery_id_for(tid, "F")
    final = {"type": "send_message", "task_id": tid, "chat_id": 1, "text": "F", "role": "assistant",
             "terminal_origin": "model_final", "delivery_id": did}
    outside = {**final, "text": "F not taken", "delivery_id": terminal_delivery.delivery_id_for(tid, "F not taken")}
    host.bus.put(progress(1, chat_id=1, task_id=tid))
    host.bus.put(final)
    closing, release = threading.Event(), threading.Event()

    def append(root, row):
        server._request_restart_exit()  # the actual restart flag, followed by the lifespan's stop latch
        server._supervisor_stop.set()
        host.bus.put(outside)
        closing.set()
        assert release.wait(5), "register the taken answer before waiting for the blocked progress writer"
        return host.persist(root, row)

    register = terminal_delivery.register_pending_delivery

    def insure(root, row, **kw):
        assert latch.locked() and closing.is_set() and host.writer.pending
        try:
            assert row["delivery_id"] == did
            return register(root, row, **kw)
        finally:
            release.set()

    monkeypatch.setattr(dialogue_store, "append_progress", append)
    monkeypatch.setattr(terminal_delivery, "register_pending_delivery", insure)
    try:
        server._drain_foreground(host.bus, host.ctx, [time.monotonic(), {}, time.thread_time(), None], host.offset,
                                 stopping=host.writer._stopping, restart_requested=restart.is_set,
                                 on_restart=lambda *_: pytest.fail("unexpected event"), idle_timeout=0)
        assert closing.is_set() and host.bus.takes == host.bus.restores == 1
        server_control.finish_supervisor_progress(root, host.writer, deadline=time.monotonic() + 4,
                                                   taken_tail=host.ctx.taken_restart_tail)
    finally:
        release.set()
    [owed] = terminal_delivery.pending_deliveries(root)
    assert owed["delivery_id"] == did and owed["text"] == "F" and not owed.get("emitted")
    assert [row["text"] for row in progress_rows(root)] == ["P1"]
    assert not any(row.get("delivery_id") for row in chat_rows(root))
    assert all(tag == "card" for tag, *_ in host.trace)  # no chat, connector or live log
    assert host.bus.qsize() == 2 and not latch.locked()  # neither late event nor restored copy was dispatched


@pytest.mark.parametrize("delivery_end", ["ack", "closed", "ack-after-projection-contention"])
def test_root_done_stays_open_until_the_held_answer_has_an_outcome(host, monkeypatch, delivery_end):
    import asyncio
    from contextlib import nullcontext
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.headless import prepare_terminal_task_files
    from ouroboros.task_results import load_task_result, new_task_id, write_task_result
    from ouroboros.terminal_projection import _publication_lock, settle_terminal_projection
    from supervisor import events_chat_delivery, progress_delivery, queue, terminal_delivery
    from tests._dialogue import chat_rows, confirm_first_use, progress_rows
    from tests.test_progress_delivery import _answer

    root, tid = host.ctx.DRIVE_ROOT, new_task_id()
    confirm_first_use(root)
    task = {"id": tid, "root_task_id": tid, "chat_id": 1, "type": "task", "delegation_role": "root", "_attempt": 7}
    host.ctx.RUNNING[tid] = {"task": task}
    host.ctx.WORKERS = {}
    host.ctx.persist_queue_snapshot = lambda **_: None
    monkeypatch.setattr(queue, "RUNNING", host.ctx.RUNNING)
    monkeypatch.setattr(progress_delivery, "_fences", {})
    earlier = {"chat_id": 1, "task_id": tid, "ts": "2026-01-01T00:00:00Z", "text": "older step",
               "role": "assistant", "direction": "out", "is_progress": True, "narration": True}
    dialogue_store.append(root, "progress", {**earlier, "text": "visible step"})
    assert dialogue_retry.retain_progress(root, earlier)
    final = _answer(SimpleNamespace(root=root), tid)
    did = final["delivery_id"]
    write_task_result(root, tid, "completed", result=final["text"], chat_id=1, task_attempt=7,
                      root_task_id=tid, delegation_role="root", terminal_origin="model_final")
    assert not prepare_terminal_task_files(root, task)["error"]
    # This legacy producer's final has no durable registration and no in-result marker.
    assert not events_chat_delivery._handle_send_message(final, host.ctx)
    assert not terminal_delivery.pending_deliveries(root) and progress_delivery.holds_task_terminal(root, tid)
    host.trace.clear()
    locked = delivery_end == "ack-after-projection-contention"
    with (_publication_lock(root, tid) if locked else nullcontext(True)) as acquired:
        assert acquired
        events.dispatch_event({"type": "task_done", "task_id": tid, "chat_id": 1, "_files_prepared_attempt": 7},
                              host.ctx, progress_writer=host.writer)
        if locked:
            assert not load_task_result(root, tid).get("canonical_terminal_projection_ready")
    assert tid not in host.ctx.RUNNING
    [live] = [frame["data"] for tag, frame, *_ in host.trace if tag == "log" and frame["data"].get("type") == "task_done"]
    assert live["status"] == "completed" and live["outcome_final"] is False and live["task_phase"] == "finalizing"
    assert not [row for row in chat_rows(root) if row.get("task_id") == tid]
    response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={"limit": "20"})))
    shown = [row for row in json.loads(response.body)["messages"] if row.get("task_id") == tid]
    assert shown and any(row.get("outcome_final") is False for row in shown)
    assert not any(row.get("outcome_final") is True for row in shown)
    if locked:
        waits = {}
        settle_terminal_projection(root, tid, waits=waits)  # recovery's next pass may now mint readiness
        assert waits.get("on") == "live_terminal_answer"

    assert [row["text"] for row in progress_rows(root)] == ["visible step"]
    # This test drives the retry duty synchronously, not the fixture's off-thread writer probe.
    with monkeypatch.context() as retry:
        retry.setattr(dialogue_store, "append_progress", host.persist)
        assert dialogue_retry.drain() == 1
    assert [row["text"] for row in progress_rows(root)] == ["visible step", "older step"]
    assert progress_delivery.holds_task_terminal(root, tid)
    assert not [row for row in chat_rows(root) if row.get("task_id") == tid]

    closed_without_send = delivery_end == "closed"
    if closed_without_send:
        # Record a closed disposition without transport; the duty observes it and releases the fence.
        assert events_chat_delivery.handoff_volatile(root) == 0
        terminal_delivery._retire_exhausted(root, [final], reason=terminal_delivery.FIRST_SEND_UNCONFIRMED,
                                             may_send=lambda: False)
        assert terminal_delivery.replay_pending_deliveries(root, event_queue=host.bus) == []
        settle_terminal_projection(root, tid, prepare=False, event_queue=host.bus)
    else:
        assert terminal_delivery.replay_pending_deliveries(root, event_queue=host.bus) == [did]
    assert not progress_delivery.holds_task_terminal(root, tid)
    assert terminal_delivery.replay_pending_deliveries(root, event_queue=host.bus) == []
    receipts = terminal_delivery.terminal_answer_receipts(root, tid)
    assert receipts["state"] == ("exhausted" if closed_without_send else "delivered")
    assert not receipts["owed_delivery_ids"]
    chat = [row for row in chat_rows(root) if row.get("task_id") == tid]
    summary = chat[-1]
    assert summary["summary_id"] == f"task-terminal:{tid}" and summary["outcome_final"] is True
    assert len(chat) == (1 if closed_without_send else 2)
    updates = [(i, frame["data"]["current_outcome"]) for i, (tag, frame, *_) in enumerate(host.trace)
               if tag == "log" and frame["data"].get("type") == "task_outcome_updated"
               and frame["data"].get("task_id") == tid]
    [(updated_at, ending)] = updates
    sent = [(i, frame) for i, (tag, frame, *_) in enumerate(host.trace)
            if tag == "chat" and frame.get("delivery_id") == did]
    assert ending["status"] == "completed"
    if closed_without_send:
        assert sent == [] and receipts["delivered"] == []
        [kept] = receipts["exhausted"]
        assert kept["delivery_id"] == did and kept["text"] == final["text"]
        assert summary["terminal_delivery"]["state"] == ending["terminal_delivery"]["state"] == "exhausted"
    else:
        [(sent_at, frame)] = sent
        assert sent_at < updated_at and frame["content"] == final["text"]
        assert frame["stored_history_id"].startswith("chat:")
        [receipt] = receipts["delivered"]
        assert receipt["delivery_id"] == chat[0]["delivery_id"] == did
        assert chat[0]["text"] == final["text"] and receipt["task_attempt"] == 7
