from __future__ import annotations

import concurrent.futures
import time
from types import SimpleNamespace

import pytest

from supervisor.active_activity import (
    DirectActivityRegistry,
    get_direct_activity_registry,
    track_direct_activity,
)


def test_registry_basic_lifecycle():
    registry = DirectActivityRegistry()
    assert registry.snapshot() == []

    entry = registry.register(
        "act-1",
        chat_id=1,
        client_message_id="msg-101",
        project_id="proj-alpha",
        kind="direct_chat",
        phase="thinking",
    )
    assert entry.activity_id == "act-1"
    assert entry.chat_id == 1
    assert entry.client_message_id == "msg-101"
    assert entry.project_id == "proj-alpha"
    assert entry.kind == "direct_chat"
    assert entry.phase == "thinking"

    snap = registry.snapshot()
    assert len(snap) == 1
    assert snap[0]["activity_id"] == "act-1"
    assert snap[0]["kind"] == "direct_chat"
    # Snapshot shape is the exact ActiveDirectTurn contract — no extra keys.
    assert set(snap[0].keys()) == {
        "activity_id",
        "chat_id",
        "project_id",
        "client_message_id",
        "kind",
        "phase",
        "started_at",
        "turn_phase",
    }
    assert snap[0]["turn_phase"] == "admitted"

    assert registry.get("act-1") is entry

    removed = registry.unregister("act-1")
    assert removed is not None
    assert removed.activity_id == "act-1"
    assert registry.get("act-1") is None
    assert registry.snapshot() == []


def test_registry_multi_chat_isolation():
    registry = DirectActivityRegistry()
    registry.register("act-main", chat_id=1, kind="direct_chat")
    registry.register("act-proj-2", chat_id=2, project_id="proj-2", kind="direct_chat")
    registry.register("act-proj-3", chat_id=3, project_id="proj-3", kind="direct_chat")

    assert len(registry.snapshot()) == 3
    assert len(registry.snapshot(chat_id=1)) == 1
    assert registry.snapshot(chat_id=1)[0]["activity_id"] == "act-main"
    assert len(registry.snapshot(chat_id=2)) == 1
    assert registry.snapshot(chat_id=2)[0]["activity_id"] == "act-proj-2"
    assert len(registry.snapshot(chat_id=3)) == 1
    assert len(registry.snapshot(chat_id=99)) == 0

    registry.unregister("act-proj-2")
    assert len(registry.snapshot()) == 2
    assert len(registry.snapshot(chat_id=2)) == 0
    assert len(registry.snapshot(chat_id=1)) == 1
    assert len(registry.snapshot(chat_id=3)) == 1


def test_track_direct_activity_context_manager():
    registry = get_direct_activity_registry()
    registry.clear()

    assert len(registry.snapshot(chat_id=1)) == 0

    with track_direct_activity(
        "act-cm-1",
        chat_id=1,
        client_message_id="msg-cm",
        kind="direct_chat",
        phase="thinking",
    ) as entry:
        assert entry.activity_id == "act-cm-1"
        assert len(registry.snapshot(chat_id=1)) == 1

    # Guaranteed cleanup on clean exit
    assert len(registry.snapshot(chat_id=1)) == 0

    # Guaranteed cleanup on exception
    with pytest.raises(RuntimeError, match="deliberate failure"):
        with track_direct_activity("act-cm-fail", chat_id=1, kind="direct_chat"):
            assert len(registry.snapshot(chat_id=1)) == 1
            raise RuntimeError("deliberate failure")

    assert len(registry.snapshot(chat_id=1)) == 0


def test_registry_concurrent_operations():
    registry = DirectActivityRegistry()

    def worker(worker_id: int):
        for i in range(50):
            aid = f"worker-{worker_id}-act-{i}"
            registry.register(aid, chat_id=worker_id % 5, kind="direct_chat")
            time.sleep(0.0001)
            registry.unregister(aid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(worker, i) for i in range(10)]
        for f in concurrent.futures.as_completed(futures):
            f.result()

    assert registry.snapshot() == []
    assert registry.executions() == []


def test_a_turn_execution_moves_forward_only_and_ends_with_its_entry(monkeypatch):
    from ouroboros import update_generation_facts

    # The after-update facts take a first dispatch only from the server's record of the turn's receipt
    # (tests/test_update_generation_facts.py): the turn's own thread writes none.
    monkeypatch.setattr(update_generation_facts, "_direct", None)
    registry = DirectActivityRegistry()
    execution = registry.begin_execution(4, client_message_id="m-4")
    assert execution.phase == "accepted" and registry.executions() == [execution]
    assert registry.snapshot() == []  # begun is not registered: the census lists admitted turns only
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as other:
        elsewhere = other.submit(registry.register, "act-other", 4).result()
    assert elsewhere.execution is not execution  # only the thread that began it adopts it
    registry.unregister("act-other")
    entry = registry.register("act-4", 4, reply_expected=True)
    assert entry.execution is execution and execution.task_id == "act-4"
    registry.end_execution(execution)  # admission returned before the activity
    assert registry.executions() == [execution] and execution.ended_at is None
    assert registry.snapshot()[0]["turn_phase"] == "admitted"
    execution.observe("log_event", {"type": "context_building_started"})
    call = {"llm_call_id": "llm-1"}
    execution.observe("main_llm_call_state", {**call, "phase": "started"})
    assert registry.snapshot()[0]["turn_phase"] == "requested"
    # The engine preparing the request and its queue are no dispatch: the first observation of it going out is.
    for activity in ({"phase": "preparing"}, {"phase": "queued", "blockers": [{"kind": "thread_busy"}]},
                     {"phase": "dispatching"}, {"phase": "awaiting_response"}):
        frame = {**call, "phase": "observed", "model_activity": activity}
        execution.observe("main_llm_call_state", frame)
        assert "direct_turn" not in frame
    assert execution.phase == "requested" and execution.dispatch == "", "no dispatch fact before the request goes out"
    requested_at = execution.marks[-1][1]
    while time.monotonic() - requested_at < 0.01:  # a coarse monotonic clock (Windows: 15.6 ms ticks) must move first
        time.sleep(0.005)
    sent = {**call, "phase": "observed", "model_activity": {"phase": "awaiting_response"}, "dispatch_evidence": "started"}
    execution.observe("main_llm_call_state", sent)
    assert registry.snapshot()[0]["turn_phase"] == "dispatched" and execution.dispatch == "engine_dispatch_observed"
    assert execution.marks[-1][1] - execution.marks[-2][1] >= 0.01, "the observation's instant, not the start's"
    receipt = sent["direct_turn"]  # the owner turn's receipt rides this frame to the supervisor, by value
    assert (receipt["task_id"], receipt["execution_id"], receipt["dispatch"]) == (
        "act-4", execution.execution_id, "engine_dispatch_observed")
    # A late or repeated fact never moves it back; other frames move nothing.
    assert execution.advance("context_built") is False
    execution.observe("log_event", {"type": "context_building_finished"})
    execution.observe("main_llm_call_state", {**call, "phase": "observed", "model_activity": {"phase": "awaiting_response"}})
    execution.observe("main_llm_call_state", {**call, "phase": "finished"})
    execution.observe("log_event", {"type": "task_started"})
    assert [phase for phase, _ in execution.marks] == [
        "accepted", "admitted", "context_building", "requested", "dispatched"]
    again = {**call, "phase": "observed", "model_activity": {"phase": "dispatching"}}
    execution.observe("main_llm_call_state", again)
    assert "direct_turn" not in again, "a repeated dispatch frame reports nothing again"
    assert update_generation_facts._direct is None
    stamps = [at for _, at in execution.marks]
    assert stamps == sorted(stamps)
    registry.unregister("act-4")
    assert registry.executions() == [] and execution.ended_at >= stamps[-1]
    ended = execution.ended_at
    registry.end_execution(execution)  # the thread's own end after its entry's is a no-op
    assert registry.executions() == [] and execution.ended_at == ended


def test_a_call_its_route_never_observes_is_dispatched_at_its_start_once_it_finished(monkeypatch):
    from supervisor import active_activity

    now = 100.0
    monkeypatch.setattr(active_activity, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))
    registry = DirectActivityRegistry()
    # A route without the engine observes nothing between a call's start and its end; a failed call proves no send.
    execution = registry.register("act-6", 6, reply_expected=True).execution
    execution.observe("main_llm_call_state", {"llm_call_id": "llm-1", "phase": "started"})
    first_start = execution.marks[-1][1]
    assert first_start == now
    execution.observe("main_llm_call_state", {"llm_call_id": "llm-1", "phase": "failed"})
    now += 1
    execution.observe("main_llm_call_state", {"llm_call_id": "llm-2", "phase": "started"})
    second_start = execution.call[1]
    assert second_start == now
    now += 1  # Finishing proves the send, but the dispatch stamp belongs to the second start.
    execution.observe("main_llm_call_state", {"llm_call_id": "llm-other", "phase": "finished"})  # not this call
    assert execution.phase == "requested" and execution.dispatch == ""
    finished = {"llm_call_id": "llm-2", "phase": "finished"}
    execution.observe("main_llm_call_state", finished)
    assert execution.marks[-2:] == [("requested", first_start), ("dispatched", second_start)]
    assert second_start > first_start and finished["direct_turn"]["dispatch"] == "unobserved_call_start"
    assert finished["direct_turn"]["handler_wait_sec"] == second_start - execution.marks[0][1]


def test_a_retried_physical_route_keeps_its_first_empty_answer_without_backdating():
    from supervisor.active_activity import TurnExecution, dispatch_basis

    execution = TurnExecution(chat_id=1, task_id="owner", owner_turn=True)
    frames = [
        {"phase": "started"}, {"phase": "dispatched", "context_attempt": {"attempt_id": "one"}},
        {"phase": "dispatched", "context_attempt": {"attempt_id": "two"}},
        {"phase": "failed"}, {"phase": "failed", "processing_last": None},
        {"phase": "started", "llm_call_id": "another"}, {"phase": "finished", "llm_call_id": "another"},
    ]
    rows = [{"llm_call_id": "call", **frame} for frame in frames]
    for row in rows:
        execution.observe("main_llm_call_state", row)
    [first] = [row for row in rows if "direct_turn" in row]
    assert first is rows[4] and dispatch_basis(first["phase"], first) == "response_only"
    assert "observed_at" in first["direct_turn"] and "handler_wait_sec" not in first["direct_turn"]


def test_a_registered_turn_without_a_begun_execution_gets_one_and_a_replacement_drops_it():
    registry = DirectActivityRegistry()
    first = registry.register("act-5", 5, client_message_id="m-5")
    assert first.execution is not None and first.execution.phase == "admitted"
    assert first.execution.client_message_id == "m-5" and registry.executions() == [first.execution]
    # A replacement can fail after taking the id but before the entry adopts it.
    refused = registry.begin_execution(5)
    with pytest.raises(ValueError):
        registry.register("act-5", "invalid-chat")
    registry.end_execution(refused)
    assert refused.ended_at is not None and registry.executions() == [first.execution]
    second = registry.register("act-5", 5)
    assert registry.executions() == [second.execution] and second.execution is not first.execution
    registry.clear()
    assert registry.executions() == []


def test_the_turn_queue_shows_its_own_frames_to_its_observer_only():
    import queue

    from supervisor.log_addressing import TurnEventQueue

    seen: list = []
    turn = TurnEventQueue(queue.Queue(), "t-own", 1, on_frame=lambda kind, data: seen.append((kind, data["type"])))
    turn.put({"type": "log_event", "data": {"type": "context_building_started", "task_id": "t-own"}})
    turn.put({"type": "log_event", "data": {"type": "context_building_started", "task_id": "t-other"}})
    turn.put({"type": "main_llm_call_state", "task_id": "t-own", "phase": "started"})
    assert seen == [("log_event", "context_building_started"), ("main_llm_call_state", "main_llm_call_state")]

    def broken(kind, data):
        raise RuntimeError("observer bug")

    inner: queue.Queue = queue.Queue()
    TurnEventQueue(inner, "t-own", 1, on_frame=broken).put({"type": "main_llm_call_state", "task_id": "t-own"})
    assert inner.get_nowait()["type"] == "main_llm_call_state"  # a failing observer never costs the frame


def test_only_an_owner_turn_reports_its_first_dispatch():
    registry = DirectActivityRegistry()
    # A consciousness wake or an auto-resume after restart runs as a direct turn the owner did not send.
    wake = registry.register("wake-1", 4).execution
    frames = [{"phase": phase} for phase in ("started", "finished")]
    for frame in frames:
        wake.observe("main_llm_call_state", frame)
    assert wake.phase == "dispatched" and not any("direct_turn" in frame for frame in frames)
    registry.unregister("wake-1")
    owner = registry.register("owner-1", 4, reply_expected=True).execution
    frames = [{"phase": phase} for phase in ("started", "finished", "started", "finished")]
    for frame in frames:
        owner.observe("main_llm_call_state", frame)
    # Its first dispatch's frame carries its receipt, once: the server's record of it is what the facts observe.
    assert [(frame["direct_turn"]["task_id"], frame["direct_turn"]["execution_id"]) for frame in frames
            if "direct_turn" in frame] == [("owner-1", owner.execution_id)]
    registry.unregister("owner-1")


def test_inline_start_adopts_only_explicit_owned_execution(monkeypatch):
    from collections import deque
    import contextlib

    from ouroboros.task_carrier import EXECUTOR_INLINE_CALL, EXECUTOR_INLINE_DEGRADED
    from supervisor import active_activity, conversation_lane, inline_carrier

    registry = DirectActivityRegistry()
    running: dict = {}
    pool = SimpleNamespace(
        RUNNING=running,
        WORKERS={},
        Worker=lambda **kw: SimpleNamespace(**kw),
        _repo_writer_gate_lock=contextlib.nullcontext(),
        get_event_q=lambda **kw: None,
    )
    monkeypatch.setattr(active_activity, "_DIRECT_ACTIVITY_REGISTRY", registry)
    monkeypatch.setattr(active_activity, "_DIRECT_TURNS", deque(maxlen=active_activity.DIRECT_TURNS_KEPT))
    monkeypatch.setattr("supervisor.state.append_jsonl", lambda *a, **kw: True)
    monkeypatch.setattr("supervisor.queue.persist_queue_snapshot", lambda **kw: None)
    monkeypatch.setattr(inline_carrier, "_pool", lambda: pool)
    monkeypatch.setattr(
        inline_carrier,
        "InlineCarrier",
        lambda target, name, on_stop=None: SimpleNamespace(start=lambda: None, pid=None),
    )
    monkeypatch.setattr(conversation_lane, "armed", lambda: False)
    monkeypatch.setattr(conversation_lane, "binding_allowed", lambda *a, **kw: True)
    monkeypatch.setattr(conversation_lane, "binding_queue", lambda gate=None: contextlib.nullcontext(gate))
    monkeypatch.setattr(conversation_lane, "_stop_projection_identity", lambda: None)
    monkeypatch.setattr(conversation_lane, "_held_by_a_stop", lambda rows, **kw: set())
    monkeypatch.setattr(conversation_lane, "_placement_waiting", lambda meta: False)

    def start_inline(task_id: str, chat_id: int, client_message_id: str = "", *,
                     executor: str = EXECUTOR_INLINE_DEGRADED, execution=None):
        meta = {
            "task": {"id": task_id, "chat_id": chat_id, "_is_direct_chat": True},
            "client_message_id": client_message_id,
            "reply_expected": True,
            "worker_id": None,
        }
        running[task_id] = meta
        agent = SimpleNamespace(owner_wait_callback=None, _event_queue=None)
        slot = inline_carrier.start_inline_turn(
            meta, executor=executor, reason="degraded", agent=agent, execution=execution,
        )
        assert slot is not None
        return registry.get(task_id)

    # Inline start without explicit execution (e.g. dispatch_awaiting_turns on admission's thread) gets
    # a fresh execution even when chat_id and empty client_message_id match, or when either differs.
    door_named = registry.begin_execution(11, client_message_id="m-first")
    older_other = start_inline("older-other", 22, "m-older")
    assert older_other.execution is not door_named
    older_other.execution.bind_thread()
    assert (older_other.execution.chat_id, older_other.execution.client_message_id) == (22, "m-older")
    assert door_named.task_id == ""
    registry.end_execution(door_named)
    assert door_named.ended_at is not None and registry.executions() == [older_other.execution]

    door_same_empty = registry.begin_execution(11, client_message_id="")
    older_same_empty = start_inline("older-same-empty", 11, "")
    assert older_same_empty.execution is not door_same_empty
    older_same_empty.execution.bind_thread()
    assert (older_same_empty.execution.chat_id, older_same_empty.execution.client_message_id) == (11, "")
    assert door_same_empty.task_id == ""
    registry.end_execution(door_same_empty)
    assert door_same_empty.ended_at is not None
    assert set(registry.executions()) == {older_other.execution, older_same_empty.execution}

    # Explicit execution (handle_chat_direct -> run_inline_turn) is adopted only when it belongs to this turn,
    # and only the adopting actor holds it past end_execution until unregister.
    call_exec = registry.begin_execution(11, client_message_id="m-call")
    mismatch = start_inline("wrong-chat", 99, "m-call", executor=EXECUTOR_INLINE_CALL, execution=call_exec)
    assert mismatch.execution is not call_exec and call_exec.task_id == ""
    call_entry = start_inline("live-call", 11, "m-call", executor=EXECUTOR_INLINE_CALL, execution=call_exec)
    assert call_entry.execution is call_exec and call_exec.task_id == "live-call"
    already_claimed = start_inline("second-claim", 11, "m-call", executor=EXECUTOR_INLINE_CALL, execution=call_exec)
    assert already_claimed.execution is not call_exec and call_exec.task_id == "live-call"
    registry.end_execution(call_exec)
    assert call_exec.ended_at is None and call_exec in registry.executions()

    for aid in ("older-other", "older-same-empty", "wrong-chat", "second-claim"):
        registry.unregister(aid)
    assert registry.executions() == [call_exec]
    registry.unregister("live-call")
    assert call_exec.ended_at is not None and registry.executions() == []

    # Direct register calls still adopt only a matching unclaimed direct_chat execution on this thread.
    direct_begun = registry.begin_execution(11, client_message_id="m-direct")
    other_direct = registry.register("direct-other-msg", 11, client_message_id="m-other")
    presence_entry = registry.register("presence-1", 11, client_message_id="m-direct", kind="presence")
    own_direct = registry.register("direct-own", 11, client_message_id="m-direct", reply_expected=True)
    assert other_direct.execution is not direct_begun and presence_entry.execution is not direct_begun
    assert own_direct.execution is direct_begun and direct_begun.task_id == "direct-own"
    registry.end_execution(direct_begun)
    assert direct_begun.ended_at is None
    for aid in ("direct-other-msg", "presence-1", "direct-own"):
        registry.unregister(aid)
    assert direct_begun.ended_at is not None and registry.executions() == []
