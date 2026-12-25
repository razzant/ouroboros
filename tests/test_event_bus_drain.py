"""Cost law L11: the supervisor takes one RPC per batch.

``get_nowait`` per event paid a manager proxy round trip each (~940 a minute on 01.11).
``ObservedEventQueue.drain(n)`` serves the same envelopes in the same order that ``n``
consecutive ``get`` calls would, with the same idle-input bookkeeping. ``restore_front`` puts
an unserved tail back at its original sequences and stamps, so a pass cut by time or a raise leaves the
bus exactly as a get-per-event consumer stopping at the same point would have. Every guard is
pinned both ways; the manager-backed shape runs on the real spawn-context manager.
"""
from __future__ import annotations

import multiprocessing
import queue as stdqueue
import time
from types import SimpleNamespace

import pytest

from ouroboros import server_liveness as sl
from supervisor.event_observation import EventQueueManager, ObservedEventQueue
from supervisor.event_taxonomy import CONTROL_LANE, PROGRESS_LANE, TELEMETRY_LANE


def _mixed(n: int) -> list:
    """Interleaved puts: best-effort sends between heartbeats and usage rows."""
    events = []
    for i in range(n):
        if i % 3 == 0:
            events.append({"type": "send_message", "n": i, "task_id": f"t{i}", "is_progress": True, "chat_id": 1})
        else:
            events.append({"type": ("task_heartbeat", "llm_usage")[i % 2], "n": i, "task_id": f"t{i}"})
    return events


def _filled(events) -> ObservedEventQueue:
    bus = ObservedEventQueue()
    for event in events:
        bus.put(dict(event))
    return bus


def test_drain_serves_what_consecutive_gets_would_and_keeps_the_idle_index():
    events = _mixed(12)
    by_get, by_drain = _filled(events), _filled(events)
    expected = [by_get.get_nowait()["n"] for _ in range(7)]
    taken = by_drain.drain(7)
    assert [event["n"] for event, *_ in taken] == expected
    assert expected[:4] == [0, 3, 6, 9], "progress ahead of telemetry in a combined drain"
    assert by_drain.pending_idle_inputs() == by_get.pending_idle_inputs()
    assert by_drain.qsize() == by_get.qsize() == 5
    assert [by_drain.get_nowait()["n"] for _ in range(5)] == [by_get.get_nowait()["n"] for _ in range(5)]
    assert by_drain.drain(10) == [] and by_drain.drain(0) == []


def test_restore_front_returns_an_unserved_tail_as_if_never_taken(monkeypatch):
    from supervisor import event_observation

    clock = [100.0]
    monkeypatch.setattr(event_observation.time, "monotonic", lambda: clock[0])
    bus = ObservedEventQueue()
    did = "final:t0:0123456789abcdef"
    for event in _mixed(6):
        bus.put({**event, **({"delivery_id": did} if event["n"] == 0 else {})})
        clock[0] += 1.0
    pending_before = bus.pending_idle_inputs()
    taken = bus.drain(6)  # puts were stamped 100..105: n0 100, n1 101, n2 102, n3 103, n4 104, n5 105
    # Each envelope's wait in the bus, on its own clock at this take (106), never a producer's ``ts``.
    assert [(event["n"], waited) for event, _put_at, waited, *_ in taken] == [(0, 6.0), (3, 3.0), (1, 5.0), (2, 4.0),
                                                                          (4, 2.0), (5, 1.0)]
    bus.put({"type": "send_message", "n": 99, "task_id": "late", "is_progress": True, "chat_id": 1})
    bus.put({"type": "task_heartbeat", "n": 98, "task_id": "late"})
    bus.restore_front(taken[1][3])  # the first one (n0) was served; the rest were not
    clock[0] = 111.0
    facts = bus.lane_facts()
    # Restored envelopes keep their first put stamps: the oldest progress is n3 (103), telemetry n1 (101).
    assert (facts[PROGRESS_LANE]["oldest_age_sec"], facts[TELEMETRY_LANE]["oldest_age_sec"]) == (8.0, 10.0)
    assert (facts[CONTROL_LANE]["depth"], facts[PROGRESS_LANE]["depth"], facts[TELEMETRY_LANE]["depth"]) == (0, 2, 5)
    assert bus.pending_idle_inputs() == (pending_before - {"t0"}) | {"late"}
    assert bus.delivery_outstanding(did) is True, "taking and restoring never touches delivery membership"
    assert [bus.get_nowait()["n"] for _ in range(bus.qsize())] == [3, 99, 1, 2, 4, 5, 98]


class _CountingBus:
    """The real bus behind a counter of the consumer's round trips (each proxy call is one)."""

    def __init__(self, bus: ObservedEventQueue) -> None:
        self.bus, self.calls = bus, []

    def __getattr__(self, name):
        method = getattr(self.bus, name)

        def call(*args, **kwargs):
            self.calls.append(name)
            return method(*args, **kwargs)

        return call


def _ctx():
    return SimpleNamespace(dispatched=[], DRIVE_ROOT=None)


def test_a_batch_takes_one_round_trip_even_when_empty(monkeypatch):
    from supervisor import events as events_mod

    monkeypatch.setattr(events_mod, "dispatch_event", lambda evt, ctx: ctx.dispatched.append(evt["n"]))
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_EVENTS", 5)
    counting = _CountingBus(_filled(_mixed(12)))
    ctx = _ctx()
    assert sl.drain_worker_events(counting, ctx, [time.monotonic(), {}, 0.0, None],
                                  on_restart=lambda *_: None) is True
    assert counting.calls == ["drain_pass_batch"]
    assert ctx.dispatched == [0, 3, 6, 9, 1]
    counting.calls.clear()
    while sl.drain_worker_events(counting, ctx, [time.monotonic(), {}, 0.0, None], on_restart=lambda *_: None):
        pass
    assert counting.calls == ["drain_pass_batch"] * 2
    assert sorted(ctx.dispatched) == list(range(12))
    counting.calls.clear()
    assert not sl.drain_worker_events(counting, ctx, [time.monotonic(), {}, 0.0, None], on_restart=lambda *_: None)
    assert counting.calls == ["drain_pass_batch"], "idle takes one RPC, without a depth probe"


@pytest.mark.parametrize("case,count,backlog", [
    ("idle", 0, False), ("telemetry_only", 0, False), ("full", 2, True),
    ("deadline", 1, True), ("inbox", 1, True),
])
def test_split_control_pass_only_polls_again_when_it_would_idle(monkeypatch, case, count, backlog):
    from supervisor import events

    now = [10.0]
    monkeypatch.setattr(sl, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 2)
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 1.0)
    bus = _CountingBus(_filled({"type": "mind_task_control", "n": n} for n in range(count)))
    if case == "telemetry_only":
        bus.bus.put({"type": "task_heartbeat", "n": 0})
    ctx = _ctx()

    def dispatch(event, ctx):
        ctx.dispatched.append(event["n"])
        if case == "deadline":
            now[0] += 2

    monkeypatch.setattr(events, "dispatch_event", dispatch)
    assert sl.drain_worker_events(bus, ctx, [10.0, {}, 0.0, None], on_restart=lambda *_: None,
                                  split_telemetry=True,
                                  inbox_pending=lambda: case == "inbox" and bool(ctx.dispatched)) is backlog
    assert ctx.dispatched == list(range(count))
    assert bus.calls == ["drain_pass_batch"]
    assert bus.bus.qsize() == int(case == "telemetry_only")


def test_a_fast_backlog_uses_five_binding_scopes_and_one_retry(monkeypatch):
    from ouroboros import store_bindings
    from supervisor import events, event_observation

    clock = SimpleNamespace(monotonic=lambda: 42.0)
    monkeypatch.setattr(sl, "time", clock)
    monkeypatch.setattr(event_observation, "time", clock)
    scopes, retries = [], []

    def dispatch(evt, ctx):
        ctx.dispatched.append(evt["n"])
        scopes.append(store_bindings._ONE_READ.get())
        retries.append(event_observation.activity_room_retry.get())
        if len(retries) == 1:
            event_observation.activity_room_retry.set(None)  # the binding's one retry was used

    monkeypatch.setattr(events, "dispatch_event", dispatch)
    items = _mixed(503)
    bus, ctx = _CountingBus(_filled(items)), _ctx()
    expected = [e["n"] for e in sorted(items, key=event_observation.event_lane)]
    assert sl.drain_worker_events(bus, ctx, [42.0, {}, 0, None], on_restart=lambda *_: None)
    assert ctx.dispatched == expected[:500]
    assert bus.calls == ["drain_pass_batch"] * 5
    assert retries[0] == 44.0 and retries[1:] == [None] * 499
    assert len({id(scope) for scope in scopes}) == 5
    for i, scope in enumerate(scopes):
        assert scope is not None and scope is scopes[(i // 100) * 100]
    assert event_observation.activity_room_retry.get() is None and store_bindings._ONE_READ.get() is None
    assert [bus.bus.get_nowait()["n"] for _ in range(3)] == expected[500:]


def test_continuously_ready_inbox_still_serves_a_worker_event_per_pass(monkeypatch):
    from supervisor import events
    from supervisor.message_bus import LocalChatBridge

    monkeypatch.setattr(events, "dispatch_event", lambda event, ctx: ctx.dispatched.append(event["n"]))
    bus = _CountingBus(_filled({"type": "task_heartbeat", "n": n} for n in range(8)))
    bridge, ctx = LocalChatBridge(), _ctx()
    for n in range(3):
        bridge.enqueue_local_message(str(n))
        assert sl.drain_worker_events(bus, ctx, [time.monotonic(), {}, 0, None], on_restart=lambda *_: None,
                                      inbox_pending=bridge.has_pending_inbox)
        [update] = bridge.get_updates(0, timeout=0)
        assert update["message"]["text"] == str(n)
    assert ctx.dispatched == [0, 1, 2]
    assert bus.calls == ["drain_pass_batch"] * 3, "known bridge backlog needs no unserved tail transfer"


@pytest.mark.parametrize(("slow_call", "takes", "served", "pending"), [
    (1, 3, [0, 1, 2, 3], [4]), (2, 2, [0, 1], [2, 3, 4]),
])
def test_first_take_opens_the_budget_but_later_takes_cannot_renew_it(monkeypatch, slow_call, takes, served, pending):
    from supervisor import events

    clock, calls = [10.0], []
    monkeypatch.setattr(sl, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 2)
    monkeypatch.setattr(events, "dispatch_event", lambda event, ctx: ctx.dispatched.append(event["n"]))
    bus = _filled({"type": "task_heartbeat", "n": n} for n in range(5))
    take = bus.drain_pass_batch

    def delayed(limit, remaining, **kwargs):
        calls.append(limit)
        clock[0] += 3 if len(calls) == slow_call else 1
        return take(limit, remaining, **kwargs)

    monkeypatch.setattr(bus, "drain_pass_batch", delayed)
    ctx = _ctx()
    assert sl.drain_worker_events(bus, ctx, [10.0, {}, 0, None], on_restart=lambda *_: None)
    assert calls == [2] * takes and ctx.dispatched == served
    assert [bus.get_nowait()["n"] for _ in range(bus.qsize())] == pending


@pytest.mark.parametrize("handler_seconds, expected_served", [(0.03, [0, 3]), (0.06, [0])])
def test_a_pass_cut_by_its_time_bound_restores_its_tail_to_the_front(monkeypatch, handler_seconds, expected_served):
    from supervisor import events as events_mod

    clock = [100.0]
    monkeypatch.setattr(sl, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    late = {"type": "send_message", "n": 50, "task_id": "late", "is_progress": True, "chat_id": 1}

    def dispatch(evt, ctx):
        ctx.dispatched.append(evt["n"])
        if evt["n"] == 3:
            counting.bus.put(dict(late))  # arrives while the pass runs
        clock[0] += handler_seconds

    monkeypatch.setattr(events_mod, "dispatch_event", dispatch)
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 0.05)
    counting = _CountingBus(_filled(_mixed(12)))
    ctx = _ctx()
    assert sl.drain_worker_events(counting, ctx, [clock[0], {}, 0.0, None],
                                  on_restart=lambda *_: None) is True
    served = list(ctx.dispatched)
    assert served == expected_served and counting.calls == ["drain_pass_batch", "restore_front"]
    # What remains is what a get-per-event consumer stopping at the same point leaves queued.
    reference = _filled(_mixed(12))
    for _ in served:
        reference.get_nowait()
    if 3 in served:
        reference.put(dict(late))
    assert [counting.bus.get_nowait()["n"] for _ in range(counting.bus.qsize())] == \
        [reference.get_nowait()["n"] for _ in range(reference.qsize())]


def test_a_raise_out_of_the_pass_restores_the_unserved_tail(monkeypatch):
    from ouroboros import finalization_timing

    def stamp(evt):
        if evt.get("n") == 3:
            raise RuntimeError("stamp failed")

    monkeypatch.setattr(finalization_timing, "stamp_finalization_dequeue", stamp)
    monkeypatch.setattr(sl, "observe_worker_event_lag", lambda *_a: None)
    from supervisor import events as events_mod

    monkeypatch.setattr(events_mod, "dispatch_event", lambda evt, ctx: ctx.dispatched.append(evt["n"]))
    bus = _filled(_mixed(6))
    ctx = _ctx()
    with pytest.raises(RuntimeError):
        sl.drain_worker_events(bus, ctx, [time.monotonic(), {}, 0.0, None], on_restart=lambda *_: None)
    assert ctx.dispatched == [0], "the event whose start raised is consumed, as with get"
    assert [bus.get_nowait()["n"] for _ in range(bus.qsize())] == [1, 2, 4, 5]


def test_a_plain_queue_is_still_read_one_event_at_a_time(monkeypatch):
    from supervisor import events as events_mod

    monkeypatch.setattr(events_mod, "dispatch_event", lambda evt, ctx: ctx.dispatched.append(evt["n"]))
    plain: "stdqueue.Queue" = stdqueue.Queue()
    for n in range(3):
        plain.put({"type": "worker_event", "n": n})
    ctx = _ctx()
    assert sl.drain_worker_events(plain, ctx, [time.monotonic(), {}, 0.0, None], on_restart=lambda *_: None) is False
    assert ctx.dispatched == [0, 1, 2]


def test_drain_and_restore_ride_the_real_manager_proxy():
    context = multiprocessing.get_context("spawn")
    with EventQueueManager(ctx=context) as manager:
        endpoint = manager.Queue()
        for event in _mixed(9):
            endpoint.put(event)
        taken = endpoint.drain(4)
        assert [event["n"] for event, _put_at, waited, *_ in taken if waited >= 0] == [0, 3, 6, 1]
        endpoint.restore_front(taken[2][3])
        assert endpoint.qsize() == 7
        assert [endpoint.get_nowait()["n"] for _ in range(7)] == [6, 1, 2, 4, 5, 7, 8]
        for n in range(4):
            endpoint.put({"type": "task_heartbeat", "n": n})
        taken, remaining, blocked = endpoint.drain_pass_batch(2, None)
        assert [event["n"] for event, *_ in taken] == [0, 1] and remaining and not blocked
        endpoint.put({"type": "send_message", "n": 99})
        assert endpoint.drain_pass_batch(2, remaining) == ([], remaining, True)
        endpoint.put({"type": "task_heartbeat", "n": 100})
        taken, remaining, blocked = endpoint.drain_pass_batch(2, None)
        assert [event["n"] for event, *_ in taken] == [99, 2] and remaining and not blocked
        endpoint.restore_front(taken[1][3])
        assert [endpoint.get_nowait()["n"] for _ in range(3)] == [2, 3, 100]
