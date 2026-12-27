"""The supervisor loop's events phase is BOUNDED.

A starvation class of a live incident: a producer that keeps the worker event queue
non-empty used to hold the loop inside its drain until the queue was empty, so an owner
message waited behind every queued event. One events pass now drains at most N events or
T seconds (``runtime_limits``), FIFO, the remainder in one more pass or the next turn; bridge intake runs every
turn and only polls when the pass stopped at its bound (its 1 s wait would idle a turn
that has work). The compatibility projection the drained ``llm_usage`` events mark is
written once per marked pass, off the loop (tests/test_display_projections.py).
Every guard is pinned in both directions.
"""

from __future__ import annotations

import queue
import time
from types import SimpleNamespace

import pytest

from ouroboros import server_liveness as sl
from supervisor.event_observation import ProgressRetryWait


def _ctx(dispatched: list):
    return SimpleNamespace(dispatched=dispatched, restarts=[], DRIVE_ROOT=None)


@pytest.fixture
def dispatch_spy(monkeypatch):
    """Route ``dispatch_event`` to the ctx so a test sees order and count."""
    from supervisor import events as events_mod

    monkeypatch.setattr(events_mod, "dispatch_event", lambda evt, ctx: ctx.dispatched.append(evt["n"]))


def _liveness():
    return [time.monotonic(), {}, time.thread_time(), None]


@pytest.mark.parametrize("stamped", [False, True])
def test_one_events_pass_is_count_bounded_and_intake_runs_with_events_still_queued(monkeypatch, dispatch_spy, stamped):
    """A producer that keeps the queue non-empty still lets an owner message be taken
    by intake within one turn: the pass stops at its bound, the remainder stays queued
    in FIFO order and the turn's next step (intake) sees the queue non-empty. The lag
    is the bus's own wait from its put stamp: a plain queue keeps none and measures no
    lag, whatever ``ts`` its producers wrote."""
    from supervisor.event_observation import ObservedEventQueue

    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_EVENTS", 5)
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 60.0)
    event_q: "queue.Queue" = ObservedEventQueue() if stamped else queue.Queue()
    for n in range(12):
        event_q.put({"type": "worker_event", "n": n, "ts": "2026-09-25T00:00:00+00:00"})
    ctx = _ctx([])
    liveness = _liveness()
    inbox = ["owner message"]
    turns = []

    def one_turn():
        backlog = sl.drain_worker_events(event_q, ctx, liveness, on_restart=lambda evt, c: None)
        taken = inbox.pop() if inbox else None  # bridge intake of this turn
        turns.append((backlog, event_q.qsize(), taken))

    one_turn()
    assert turns == [(True, 7, "owner message")], turns
    assert ctx.dispatched == [0, 1, 2, 3, 4]
    assert (liveness[sl._LAG] is not None) is stamped, "the bus's own put-to-take wait, never a producer's ts"
    one_turn()
    one_turn()
    assert ctx.dispatched == list(range(12))
    assert turns[1:] == [(True, 2, None), (False, 0, None)]


def test_one_events_pass_is_time_bounded(monkeypatch):
    from supervisor import events as events_mod

    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_EVENTS", 1000)
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 0.05)
    monkeypatch.setattr(events_mod, "dispatch_event",
                        lambda evt, ctx: (ctx.dispatched.append(evt["n"]), time.sleep(0.03)))
    event_q: "queue.Queue" = queue.Queue()
    for n in range(50):
        event_q.put({"type": "worker_event", "n": n})
    ctx = _ctx([])

    assert sl.drain_worker_events(event_q, ctx, _liveness(), on_restart=lambda evt, c: None) is True
    assert 1 <= len(ctx.dispatched) < 50
    assert event_q.qsize() == 50 - len(ctx.dispatched)


def test_restart_requests_are_routed_and_an_empty_queue_ends_the_pass(dispatch_spy):
    event_q: "queue.Queue" = queue.Queue()
    event_q.put({"type": "worker_event", "n": 1})
    event_q.put({"type": "restart_request", "n": 2})
    event_q.put({"type": "worker_event", "n": 3})
    ctx = _ctx([])

    backlog = sl.drain_worker_events(
        event_q, ctx, _liveness(), on_restart=lambda evt, c: c.restarts.append(evt["n"]))

    assert backlog is False and ctx.dispatched == [1, 3] and ctx.restarts == [2]


def test_a_dequeued_send_is_released_after_its_handler_returned_or_raised(monkeypatch, caplog):
    """The consumer owns the one release of a send's delivery membership: after the
    handler returned, after it raised, and after a restart intercept alike. A bus
    without the membership (a plain queue) is fail-soft, logged once per class."""
    import logging

    from ouroboros import server_event_consumers
    from supervisor import events as events_mod
    from supervisor.event_observation import ObservedEventQueue

    did = "final:t:0123456789abcdef"

    def dispatch(evt, ctx):
        ctx.dispatched.append(evt["n"])
        if evt.get("boom"):
            raise RuntimeError("handler failed")

    monkeypatch.setattr(events_mod, "dispatch_event", dispatch)
    bus = ObservedEventQueue()
    bus.put({"type": "send_message", "n": 1, "task_id": "t", "delivery_id": did, "boom": True})
    bus.put({"type": "send_message", "n": 2, "task_id": "t", "delivery_id": did})
    bus.put({"type": "restart_request", "n": 3, "delivery_id": did})
    ctx = _ctx([])
    with pytest.raises(RuntimeError):
        sl.drain_worker_events(bus, ctx, _liveness(), on_restart=lambda evt, c: c.restarts.append(evt["n"]))
    assert ctx.dispatched == [1] and bus.delivery_outstanding(did) is True, "one of two puts released"
    assert sl.drain_worker_events(bus, ctx, _liveness(), on_restart=lambda evt, c: c.restarts.append(evt["n"])) is False
    assert ctx.dispatched == [1, 2] and ctx.restarts == [3]
    assert bus.delivery_outstanding(did) is False

    monkeypatch.setattr(server_event_consumers, "_RELEASE_FAILURES_SEEN", set())
    plain: "queue.Queue" = queue.Queue()
    for n in (4, 5):
        plain.put({"type": "send_message", "n": n, "task_id": "t", "delivery_id": did})
    with caplog.at_level(logging.WARNING, logger=server_event_consumers.log.name):
        assert sl.drain_worker_events(plain, ctx, _liveness(), on_restart=lambda evt, c: None) is False
    assert ctx.dispatched == [1, 2, 4, 5]
    assert sum("Delivery membership release failed" in rec.message for rec in caplog.records) == 1


class _InboxBridge:
    """The chat bridge the loop opens, over a real inbox: every intake call records its wait,
    what it took and the loop thread's clocks at entry, and blocks exactly as the bridge does
    (``queue.Queue.get`` with that timeout), so an idle tick really waits."""

    def __init__(self, queued=()):
        self._broadcast_fn = None
        self._inbox: "queue.Queue" = queue.Queue()
        for item in queued:
            self._inbox.put(item)
        self.calls: list = []

    def get_updates(self, offset, timeout=10):
        entered, cpu = time.monotonic(), time.thread_time()
        try:
            taken = self._inbox.get(timeout=timeout)
        except queue.Empty:
            taken = None
        self.calls.append((timeout, taken, entered, cpu))
        return []  # what intake took is recorded; routing it is not this test's subject


def _ticks(monkeypatch, tmp_path, backlogs, *, queued=(), real_sleep=False):
    """Run the REAL ``server._run_supervisor`` (its collaborators stubbed by the shutdown suite's
    harness) for one tick per entry, the verdicts of that tick's passes; returns the bridge and the idle sleeps."""
    import server
    from supervisor import message_bus as bus_mod
    from tests.test_server_shutdown import _run, _supervisor_harness

    intake = server._process_bridge_updates
    rec = _supervisor_harness(monkeypatch, tmp_path, ["ok"] * len(backlogs) + ["stop"])
    bridge, verdicts, sleeps = _InboxBridge(queued), [verdict for tick in backlogs for verdict in tick], []
    monkeypatch.setattr(bus_mod, "LocalChatBridge", lambda _settings: bridge)
    monkeypatch.setattr(server, "_dialogue_bridge", None)
    monkeypatch.setattr(server, "_process_bridge_updates", intake)
    monkeypatch.setattr(server, "drain_worker_events", lambda *_a, **_k: verdicts.pop(0))
    monkeypatch.setattr(server, "time", SimpleNamespace(
        sleep=lambda sec: (sleeps.append(sec), time.sleep(sec) if real_sleep else None),
        monotonic=time.monotonic, time=time.time, thread_time=time.thread_time))
    _run(rec, server)
    assert not verdicts, "every scripted pass ran"
    return bridge, sleeps


def test_a_tick_whose_drain_stopped_at_its_bound_polls_intake_and_an_idle_tick_keeps_its_wait(monkeypatch, tmp_path):
    """Under a backlog the owner message is still taken in the same tick, without the 1 s wait;
    an idle tick keeps today's wait, and only it pays the idle sleep."""
    bridge, sleeps = _ticks(monkeypatch, tmp_path, [[True, True], [False], [True, False]], queued=["owner message"])
    assert [(timeout, taken) for timeout, taken, *_ in bridge.calls] == [
        (0, "owner message"), (1, None), (0, None)], bridge.calls
    assert sleeps == [0.5]


RETRY = ProgressRetryWait(0.05)


@pytest.mark.parametrize("verdicts, during, passes, wait, busy", [
    ([True, True], "", 2, 0, True),               # events still wait: a second pass before the rest of the turn
    ([True, False], "", 2, 0, True),              # and no idle wait after a turn that had more than one pass of work
    ([True, RETRY], "", 2, 0.05, True),
    ([RETRY], "", 1, 0.05, True),                 # only a busy room holds the next step: its short wait, no second pass
    ([False], "", 1, 1, False),
    ([True], "message waits", 1, 0, True),        # my human's message goes before a second pass
    ([True], "message taken", 1, None, True),     # and so it does when a step's write let it in
    ([True], "stop", 1, None, True),
    ([True], "restart", 1, None, True),
])
def test_a_turn_gives_waiting_events_one_more_pass_unless_somebody_goes_first(verdicts, during, passes, wait, busy):
    """The rest of a loaded turn lasts longer than one pass, so progress lines came minutes late. The second pass finds
    a fresh stamp of the same phase and keeps the turn's worst lag."""
    state, waits, stamps = {"now": ""}, [], []
    bridge = SimpleNamespace(has_pending_inbox=lambda: state["now"] == "message waits")

    def one_pass(_event_q, _ctx, liveness, *, progress_intake, **_kw):
        stamps.append((liveness[0], liveness[1].get("phase")))
        liveness[0] = 0.0
        state["now"] = during
        if during == "message taken":
            progress_intake()
            waits.clear()
        return verdicts[len(stamps) - 1]

    server = SimpleNamespace(drain_worker_events=one_pass,
                             _process_bridge_updates=lambda _b, at, _c, *, timeout, **_kw: waits.append(timeout) or at)
    liveness = [5.0, {"phase": "events"}, time.thread_time(), 7.0]
    turn_busy = sl.drain_foreground(
        server, None, SimpleNamespace(bridge=bridge, progress_writer=object()), liveness, [0],
        stopping=lambda: state["now"] == "stop", restart_requested=lambda: state["now"] == "restart",
        on_restart=lambda *_: None)
    assert (len(stamps), waits, turn_busy) == (passes, [] if wait is None else [wait], busy)
    assert stamps[0] == (5.0, "events") and all(at > 5.0 and phase == "events" for at, phase in stamps[1:])
    assert liveness[3] == 7.0


@pytest.mark.parametrize("arrives", [False, True])
def test_a_message_that_arrives_as_the_second_pass_begins_comes_before_its_first_event(monkeypatch, dispatch_spy, arrives):
    """A first event of the second pass can be a restart, after which nobody would answer the message."""
    from supervisor.event_observation import ObservedEventQueue

    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_BATCH_MAX_EVENTS", 2)
    bus, ctx, inbox, order = ObservedEventQueue(), _ctx([]), [], []
    for n in range(2):
        bus.put({"type": "worker_event", "n": n})
    bus.put({"type": "restart_request", "n": 2})
    bus.put({"type": "worker_event", "n": 3})
    ctx.bridge = SimpleNamespace(has_pending_inbox=lambda: bool(inbox))
    take = bus.drain_pass_batch

    def taken(*args, **kwargs):
        if arrives and len(ctx.dispatched) == 2 and not inbox:
            inbox.append("owner message")
        return take(*args, **kwargs)

    monkeypatch.setattr(bus, "drain_pass_batch", taken)
    server = SimpleNamespace(drain_worker_events=sl.drain_worker_events,
                             _process_bridge_updates=lambda _b, at, _c, **_kw: order.append(("intake", list(inbox))) or at)
    assert sl.drain_foreground(server, bus, ctx, _liveness(), [0], stopping=lambda: False,
                               on_restart=lambda evt, _c: order.append(("restart", evt["n"]))) is True
    if arrives:
        assert ctx.dispatched == [0, 1] and order == [("intake", ["owner message"])]
        assert [bus.get_nowait()["n"] for _ in range(bus.qsize())] == [2, 3]
    else:
        assert ctx.dispatched == [0, 1, 3] and order == [("restart", 2), ("intake", [])] and bus.empty()


def test_an_idle_loop_waits_on_its_inbox_without_spinning(monkeypatch, tmp_path):
    """One idle tick, intake to intake, is the inbox wait plus the idle sleep, and the loop
    thread spends that time blocked: its CPU over the tick stays far below the wall."""
    bridge, sleeps = _ticks(monkeypatch, tmp_path, [[False], [False]], real_sleep=True)
    (_t0, _x0, wall0, cpu0), (_t1, _x1, wall1, cpu1) = bridge.calls
    assert [call[0] for call in bridge.calls] == [1, 1] and sleeps == [0.5, 0.5]
    assert wall1 - wall0 >= 1.4, "the idle wait and the idle sleep both ran"
    assert cpu1 - cpu0 < 0.5, f"an idle tick burned {cpu1 - cpu0:.3f}s of CPU in {wall1 - wall0:.3f}s"


@pytest.mark.parametrize("stop_at", ["before_take", "inside_take", "handler", "restart"])
def test_stop_restores_an_unserved_tail_and_restart_finishes_only_its_taken_batch(monkeypatch, stop_at):
    from supervisor import events
    from supervisor.event_observation import ObservedEventQueue

    bus, ctx, takes = ObservedEventQueue(), _ctx([]), []
    latch = [stop_at == "before_take"]
    for n in range(4):
        bus.put({"type": "restart_request" if stop_at == "restart" and n == 0 else "control_probe", "n": n})
    monkeypatch.setattr(sl, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 2)
    take = bus.drain_pass_batch

    def take_batch(limit, remaining):
        takes.append(limit)
        if stop_at == "inside_take":
            latch[0] = True
        return take(limit, remaining)

    def handler(event, ctx):
        ctx.dispatched.append(event["n"])
        if stop_at == "handler" or event["type"] == "restart_request":
            latch[0] = True

    monkeypatch.setattr(bus, "drain_pass_batch", take_batch)
    monkeypatch.setitem(events.EVENT_HANDLERS, "control_probe", handler)
    assert not sl.drain_worker_events(bus, ctx, _liveness(), on_restart=handler,
                                      stopping=(lambda: latch[0]) if stop_at != "restart" else None,
                                      restart_requested=(lambda: latch[0]) if stop_at == "restart" else None)
    expected = {"before_take": [], "inside_take": [], "handler": [0], "restart": [0, 1]}[stop_at]
    assert takes == ([] if stop_at == "before_take" else [2]) and ctx.dispatched == expected
    assert [bus.get_nowait()["n"] for _ in range(bus.qsize())] == list(range(len(expected), 4))
