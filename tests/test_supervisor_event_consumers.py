"""Independently served telemetry, its process-bus binding, and observable shutdown custody."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import server_control, server_event_consumers as consumers, server_liveness, store_bindings
from supervisor.event_observation import ObservedEventQueue


class _Observed(ObservedEventQueue):
    def __init__(self):
        super().__init__()
        self.reading, self.closed = threading.Event(), threading.Event()
        self.calls, self.sizes = [], []
        self.stops = 0

    def drain_telemetry(self, limit, timeout=0):
        self.calls.append((limit, timeout))
        self.reading.set()
        batch = super().drain_telemetry(limit, timeout)
        self.sizes.append(len(batch))
        return batch

    def stop_telemetry(self):
        self.stops += 1
        super().stop_telemetry()
        self.closed.set()


@pytest.fixture
def bus(monkeypatch):
    monkeypatch.setattr(consumers, "_TELEMETRY", None)
    monkeypatch.setattr(consumers, "_TELEMETRY_STOP_MAX_SEC", 5.0)  # the positive checks do not measure scheduler speed
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    q = _Observed()
    yield q
    worker = consumers._TELEMETRY
    if worker is not None and worker.thread.is_alive():
        q.stop_telemetry()
        worker.thread.join(5)
        assert not worker.thread.is_alive(), "the test left a telemetry reader alive"


def _log_frame(n):
    return {"type": "log_event", "data": {"type": "synthetic_event", "n": n}}


def _ctx(root, push):
    return SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, bridge=SimpleNamespace(push_log=push))


@pytest.fixture
def presence_frames(monkeypatch, tmp_path, bus):
    from ouroboros import presence_carrier as carrier
    from ouroboros.presence_executions import PresenceTurnExecutions
    from ouroboros.presence_runner import PresenceTurnResult
    from supervisor import events, queue

    ctx = _ctx(tmp_path, lambda _: None)
    ctx.WORKERS = {}
    ctx.append_jsonl = lambda *_a, **_kw: pytest.fail("worker frame dispatch failed")
    registry, seen = PresenceTurnExecutions(), []
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **_: True)
    monkeypatch.setattr("ouroboros.conversation_lease.close_author_intake", lambda *_a: None)
    monkeypatch.setattr("ouroboros.peer_replies.deliver_owed", lambda *_a: None)
    monkeypatch.setitem(events.EVENT_HANDLERS, "send_message", lambda e, _: seen.append(e["text"]))
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_BATCH_MAX_SEC", 20)

    def producer(execution, generation):
        tid, wid = execution.turn_id, 17
        binding = {carrier.PRESENCE_RUN_KEY: {"host_execution_id": execution.carrier_id},
                   "_phase_generation": generation}
        ctx.RUNNING[tid] = {"task": binding, "worker_id": wid, "phase_generation": generation}
        identity = carrier._frame_identity(binding, wid)
        ctx.WORKERS[wid] = SimpleNamespace(busy_task_id=tid, proc=SimpleNamespace(pid=identity["pid"]))
        return carrier.FrameExecution(tid, bus, identity), identity

    def register(generation):
        execution, started = registry.start_or_dispatch(
            "turn", reserve=lambda: True, release=lambda: seen.append("capacity"), dispatch=lambda e: e.bind_carrier(),
        )
        assert started
        execution.initial.add_done_callback(lambda f: seen.append(f.result().status))
        frame, owner = producer(execution, generation)
        return execution, frame, owner

    def ready(frame, *, park=False):
        frame.publish_initial(PresenceTurnResult(outcome="deferred", text="", task_id="turn", status="continuing",
                                                 continuation_ref="turn", continuation_version=2), return_capacity=park)

    def end(owner, *, parked=""):
        result = carrier._result_payload(PresenceTurnResult("message", "hello", "turn"))
        bus.put({"type": "presence_turn_settled", "turn_id": "turn", "task_id": "turn", "physical_id": "turn",
                 "result": result, **owner, "parked": parked})

    def control():
        server_liveness.drain_worker_events(bus, ctx, [time.monotonic(), {}, 0.0, None], split_telemetry=True,
                                             on_restart=lambda *_: None)

    return SimpleNamespace(ctx=ctx, registry=registry, seen=seen, producer=producer, register=register,
                           ready=ready, end=end, control=control)


@pytest.mark.parametrize("stall", ["control", "telemetry", "queue_lock"])
def test_saved_presence_ack_and_its_ordered_fallback(monkeypatch, bus, presence_frames, stall):
    from supervisor import events, loop_load, queue

    p = presence_frames
    execution, author, owner = p.register("phase-1")
    blocked, release, observed = threading.Event(), threading.Event(), threading.Event()
    q_attempts, q_repeated = [], threading.Event()
    monkeypatch.setattr(loop_load, "CONSUMER", loop_load.ConsumerWindow())

    def wait():
        blocked.set()
        release.wait(10)

    def push(row):
        if row["n"] == 1:
            wait()
        else:
            observed.set()

    p.ctx.bridge.push_log = push
    if stall == "control":
        monkeypatch.setitem(events.EVENT_HANDLERS, "control_probe", lambda *_: wait())
        bus.put({"type": "control_probe"})
    elif stall == "queue_lock":
        handle = events.handle_presence_turn_initial

        def watch(evt, ctx, *, ready_hint=False):
            retry = handle(evt, ctx, ready_hint=ready_hint)
            if retry:
                q_attempts.append(evt)
                if len(q_attempts) >= 2:
                    q_repeated.set()
            return retry

        monkeypatch.setattr(events, "handle_presence_turn_initial", watch)

    main = threading.Thread(target=p.control) if stall == "control" else None
    try:
        if stall == "telemetry":
            bus.put(_log_frame(1))
            consumers.start_telemetry(bus, p.ctx, stopping=lambda: False)
            assert blocked.wait(5)  # ensure this handler is already in flight before the later hint
        bus.put({"type": "send_message", "task_id": "turn", "is_progress": True, "text": "prior step"})
        p.ready(author)
        p.ready(author, park=True)
        p.ready(author, park=True)  # a repeated park has no second reservation to return
        p.end(owner)
        bus.put({"type": "send_message", "task_id": "turn", "text": "later delivery"})
        bus.put(_log_frame(2))
        if main is not None:
            main.start()
            assert blocked.wait(5) and bus.lane_facts()["control"]["depth"] == 0  # main has already taken its batch
        if stall == "queue_lock":
            with queue._queue_lock:
                consumers.start_telemetry(bus, p.ctx, stopping=lambda: False)
                assert observed.wait(5), "the hint stalled telemetry waiting for Q"
                assert q_repeated.wait(5), "the same ready frame was lost after a short contention"
                assert not execution.initial.done()
            assert execution.initial.result(timeout=5).continuation_ref == "turn"
            assert p.seen == ["continuing"] and not execution.result.done()
            assert p.ctx.WORKERS[17].busy_task_id == "turn" and p.registry.find("turn") is execution
        elif stall == "control":
            consumers.start_telemetry(bus, p.ctx, stopping=lambda: False)
            assert observed.wait(5)
            assert execution.initial.result(timeout=0).continuation_ref == "turn"
            assert p.seen == ["continuing"] and not execution.result.done()
            assert p.ctx.WORKERS[17].busy_task_id == "turn" and p.registry.find("turn") is execution
        else:
            assert not execution.initial.done()
        if main is None:
            p.control()
        assert stall != "telemetry" or not observed.is_set()
    finally:
        release.set()
        if main is not None and main.ident is not None:
            main.join(5)
    assert main is None or not main.is_alive()
    assert consumers.finish_telemetry(time.monotonic() + 5)
    assert execution.initial.result(timeout=0).continuation_version == 2
    assert execution.result.result(timeout=0).text == "hello"
    prefix = ["prior step", "continuing"] if stall == "telemetry" else ["continuing", "prior step"]
    assert p.seen == [*prefix, "capacity", "later delivery"]
    assert not p.registry.live() and not p.ctx.RUNNING and p.ctx.WORKERS[17].busy_task_id is None
    measured = loop_load.CONSUMER.drain(time.monotonic())
    assert measured["handlers"]["presence_turn_initial"]["count"] == 3  # no duplicate event accounting
    assert measured["handlers"]["presence_turn_settled"]["count"] == 1


@pytest.mark.parametrize("changed", ["registration", "physical_phase", "physical_pid"])
def test_late_presence_frames_cannot_answer_or_release_the_new_carrier(bus, presence_frames, changed):
    p = presence_frames
    first, old_author, old_owner = p.register("phase-1")
    if changed == "registration":
        p.registry.settle_from_frame(first, result=SimpleNamespace(status="retired"))
        live, author, owner = p.register("phase-1")  # same durable id, wid, pid and attempt
    else:
        live = first
        author, owner = p.producer(live, "phase-2" if changed == "physical_phase" else "phase-1")
        if changed == "physical_pid":
            old_owner["pid"] += 1  # old process, same registration, attempt, slot and phase
    p.seen.clear()
    catchup = threading.Event()
    p.ctx.bridge.push_log = lambda _: catchup.set()
    consumers.start_telemetry(bus, p.ctx, stopping=lambda: False)
    p.ready(old_author)
    p.ready(old_author, park=True)
    p.end(old_owner, parked="old-pause")
    p.end(old_owner)
    bus.put(_log_frame(1))
    assert catchup.wait(5)
    p.control()
    assert not live.initial.done() and not live.result.done() and p.seen == []
    assert p.ctx.WORKERS[17].busy_task_id == "turn" and "turn" in p.ctx.RUNNING
    p.ready(author)
    p.end(owner)
    p.control()
    assert live.initial.result(timeout=0).continuation_ref == "turn" and live.result.result(timeout=0).text == "hello"
    assert p.seen == ["continuing", "capacity"]


def test_parked_presence_settles_its_own_reservation_after_project_resume(presence_frames, monkeypatch):
    p = presence_frames
    execution, author, owner = p.register("phase-1")
    p.ready(author)
    p.control()
    old_slot = p.ctx.WORKERS[17]
    # A saved Project turn carries its own execution facts, not the old Host's seed or waiter.
    newer = p.ctx.RUNNING["turn"] = {"task": {"id": "turn"}, "worker_id": 18, "phase_generation": "phase-2"}
    new_slot = p.ctx.WORKERS[18] = SimpleNamespace(busy_task_id="turn", proc=old_slot.proc)
    effects = []
    monkeypatch.setattr("ouroboros.conversation_lease.close_author_intake", lambda *_: effects.append("close"))
    monkeypatch.setattr("ouroboros.peer_replies.deliver_owed", lambda *_: effects.append("send"))
    p.end(owner, parked="pause-1")
    p.control()
    assert execution.result.result(timeout=0).text == "hello" and p.seen == ["continuing", "capacity"]
    assert not p.registry.live() and old_slot.busy_task_id is None
    assert p.ctx.RUNNING["turn"] is newer and new_slot.busy_task_id == "turn" and effects == []


@pytest.mark.parametrize("retire", ["expired", "shutdown"])
def test_presence_hint_retry_retires_without_polling_or_a_false_shutdown_cut(monkeypatch, bus, presence_frames, retire):
    from supervisor import queue

    p = presence_frames
    execution, author, owner = p.register("phase-1")
    if retire == "expired":
        monkeypatch.setattr(consumers, "_READY_RETRY_WINDOW_SEC", 0.2)
    timed, idle = threading.Event(), threading.Event()
    drain = bus.drain_telemetry

    def observe(limit, timeout=None):
        if timeout is not None:
            timed.set()
        elif timed.is_set():
            idle.set()
        return drain(limit, timeout)

    monkeypatch.setattr(bus, "drain_telemetry", observe)
    with queue._queue_lock:
        p.ready(author)
        worker = consumers.start_telemetry(bus, p.ctx, stopping=lambda: False)
        assert timed.wait(5)
        if retire == "expired":
            assert idle.wait(5) and worker.thread.is_alive() and not worker.drained
        assert consumers.finish_telemetry(time.monotonic() + 5) and worker.drained
        assert not execution.initial.done() and worker.failure == ""
    p.end(owner)
    p.control()
    assert execution.initial.result(timeout=0).continuation_ref == "turn"
    assert execution.result.result(timeout=0).text == "hello" and p.seen == ["continuing", "capacity"]


def test_every_control_subbatch_excludes_telemetry(monkeypatch, tmp_path, bus):
    from supervisor import events

    seen, splits = [], []
    take = bus.drain_pass_batch

    def recording_take(limit, remaining, *, split_telemetry=False):
        splits.append(split_telemetry)
        return take(limit, remaining, split_telemetry=split_telemetry)

    monkeypatch.setattr(bus, "drain_pass_batch", recording_take)
    monkeypatch.setattr(server_liveness, "SUPERVISOR_EVENT_TAKE_MAX_EVENTS", 2)
    monkeypatch.setitem(events.EVENT_HANDLERS, "control_probe", lambda e, _ctx: seen.append(e["n"]))
    for n in range(6):
        bus.put(_log_frame(n))
        bus.put({"type": "control_probe", "n": n})
    server_liveness.drain_worker_events(bus, _ctx(tmp_path, lambda _row: pytest.fail("telemetry served on control")),
                                         [time.monotonic(), {}, 0.0, None], split_telemetry=True,
                                         on_restart=lambda *_args: None)
    assert seen == list(range(6)) and splits == [True, True, True]
    assert [row[0]["data"]["n"] for row in bus.drain_telemetry(100)] == list(range(6))


def test_telemetry_caps_batches_and_reads_bindings_in_separate_scopes(monkeypatch, tmp_path, bus):
    from supervisor import loop_load

    served, scopes = [], []
    monkeypatch.setattr(loop_load, "CONSUMER", loop_load.ConsumerWindow())
    for n in range(205):
        bus.put(_log_frame(n))

    def push(row):
        served.append(row["n"])
        scopes.append(store_bindings._ONE_READ.get())

    consumers.start_telemetry(bus, _ctx(tmp_path, push), stopping=lambda: False)
    assert consumers.finish_telemetry(time.monotonic() + 5)
    assert served == list(range(205)) and bus.sizes == [100, 100, 5, 0]
    assert scopes[0] is not None and all(scope is scopes[0] for scope in scopes[:100])
    assert all(scope is scopes[100] for scope in scopes[100:200])
    assert all(scope is scopes[200] for scope in scopes[200:])
    assert len({id(scopes[0]), id(scopes[100]), id(scopes[200])}) == 3
    measured = loop_load.CONSUMER.drain(time.monotonic())
    assert measured["handlers"]["log_event"]["count"] == 205 and "telemetry" in measured["lag"]


def test_supervisor_load_keeps_a_blocked_telemetry_handler_visible_with_an_empty_bus(monkeypatch, tmp_path, bus):
    from supervisor import loop_load

    clock = [100.0]
    test_time = SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter)
    for module in (consumers, loop_load, server_liveness):
        monkeypatch.setattr(module, "time", test_time)
    monkeypatch.setattr(loop_load, "CONSUMER", loop_load.ConsumerWindow())
    monkeypatch.setattr(server_liveness, "_load_sections", lambda: {})
    monkeypatch.setattr(server_liveness, "_publish_store_sites", lambda _root: None)
    monkeypatch.setattr(server_liveness.BOOT, "_load", None)
    blocked, release = threading.Event(), threading.Event()
    served = []

    def push(row):
        if row["n"] == 1:
            blocked.set()
            release.wait(10)
        served.append(row["n"])

    for n in range(4):
        bus.put(_log_frame(n))
    consumers.start_telemetry(bus, _ctx(tmp_path, push), stopping=lambda: False)
    try:
        assert blocked.wait(5) and served == [0]
        assert bus.sizes == [4] and bus.empty()
        clock[0] = 160.0
        row = server_liveness.publish_supervisor_load(bus, tmp_path)
        assert row["handlers"]["log_event"]["count"] == 1
        assert row["lanes"]["telemetry"]["depth"] == 0
        assert row["telemetry_active"] == {"kind": "log_event", "elapsed_sec": 60.0, "unserved": 2}

        clock[0] = 220.0
        following = server_liveness.publish_supervisor_load(bus, tmp_path)
        assert following["handlers"] == {} and following["lanes"]["telemetry"]["depth"] == 0
        assert following["telemetry_active"] == {"kind": "log_event", "elapsed_sec": 120.0, "unserved": 2}
        assert bus.calls == [(100, None)]  # observation does not make the reader poll
    finally:
        release.set()

    assert consumers.finish_telemetry(clock[0] + 5)
    assert served == [0, 1, 2, 3]
    clock[0] += 60.0
    recovered = server_liveness.publish_supervisor_load(bus, tmp_path)
    assert recovered["handlers"]["log_event"]["count"] == 3 and "telemetry_active" not in recovered
    clock[0] += 60.0
    assert server_liveness.publish_supervisor_load(bus, tmp_path) is None


def test_normal_stop_finishes_the_prefix_before_the_last_display_pass(monkeypatch, tmp_path, bus):
    holding, release = threading.Event(), threading.Event()
    seen = []

    def push(row):
        if row["n"] == 1:
            holding.set()
            release.wait(5)
        seen.append(row["n"])

    worker = consumers.start_telemetry(bus, _ctx(tmp_path, push), stopping=lambda: False)
    monkeypatch.setattr(server_control, "_half_of_the_grace_left", lambda: time.monotonic() + 5)
    monkeypatch.setattr(server_control, "drain_display_projections", lambda _: seen.append("display"))
    monkeypatch.setattr(server_control, "_finish_record_handoffs", lambda _: seen.append("socket"))
    bus.put(_log_frame(1))
    assert holding.wait(5)
    bus.put(_log_frame(2))  # arrives after the main loop stopped, while producer custody is finishing
    stop = threading.Thread(target=server_control.finish_display_and_socket_lines)
    stop.start()
    try:
        assert bus.closed.wait(5) and seen == []
        bus.put(_log_frame(3))  # unrelated late puts cannot extend shutdown indefinitely
    finally:
        release.set()
        stop.join(6)
    assert not stop.is_alive() and worker.drained and not worker.thread.is_alive()
    assert seen == [1, 2, "display", "socket"] and bus.qsize() == 1
    assert consumers.finish_telemetry(time.monotonic() + 1) and bus.stops == 1


@pytest.mark.parametrize("door", ["display", "restart", "fault"])
def test_stop_uses_the_shared_grace_to_finish_an_in_flight_clock_pass(monkeypatch, door):
    import server
    from ouroboros import consciousness, startup_historical_audit
    from ouroboros.consciousness_controls import TickFlight
    from supervisor import workers

    flight = TickFlight()
    monkeypatch.setattr(consciousness, "_TICK_FLIGHT", flight)
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    touched, releasing, closed = threading.Event(), threading.Event(), threading.Event()
    seen, outcomes = [], []
    deadline = time.monotonic() + 10

    def finish_clock(bound):
        assert bound == deadline
        touched.set()
        return flight.finish(bound)

    def telemetry(bound):
        seen.append(("telemetry", bound))
        return False  # alive when its grace expired

    def still_alive():
        # At restart it exited while the rest of the owned work was stopping.
        return door != "restart" or ("owned", deadline) not in seen

    monkeypatch.setattr(consumers, "_TELEMETRY", SimpleNamespace(thread=SimpleNamespace(is_alive=still_alive)))

    def display(bound):
        assert not flight.active()
        seen.append(("display", bound))
        return True

    monkeypatch.setattr(consciousness, "finish_tick", finish_clock)
    for module in (server_control, server):
        monkeypatch.setattr(module, "_half_of_the_grace_left", lambda: deadline)
        monkeypatch.setattr(module, "finish_supervisor_telemetry", telemetry)
        monkeypatch.setattr(module, "drain_display_projections", display)
    monkeypatch.setattr(server_control, "_finish_record_handoffs", lambda end: seen.append(("socket", end)))
    monkeypatch.setattr(server, "_restart_requested", SimpleNamespace(is_set=lambda: door == "restart"))
    monkeypatch.setattr(server, "_owner_restart_requested", SimpleNamespace(is_set=lambda: False))
    monkeypatch.setattr(server, "_managed_update_pending_kwargs", lambda: {})
    monkeypatch.setattr(server, "begin_owned_stop", lambda *a, **k: None)
    monkeypatch.setattr(server, "_stop_owned_daemon_for_new_pin", lambda: None)
    monkeypatch.setattr(server, "stop_owned_work", lambda _: seen.append(("owned", deadline)))
    monkeypatch.setattr(server.body_adoption, "arm", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.gateway.history_reader.reader.wait_stopped", lambda: None)
    monkeypatch.setattr("ouroboros.extension_companion.panic_kill_all", lambda: None)
    monkeypatch.delitem(server.sys.modules, "ouroboros.local_model", raising=False)
    monkeypatch.setattr(startup_historical_audit, "stop_background_children", lambda: [])
    monkeypatch.setattr(startup_historical_audit, "live_background_children", lambda _: [])
    monkeypatch.setattr(workers, "kill_workers", lambda **_kw: None)
    monkeypatch.setattr(workers, "last_worker_exit_census", lambda: {"unconfirmed": []})
    monkeypatch.setattr("multiprocessing.active_children", lambda: [])

    def in_flight():
        try:
            assert releasing.wait(10)
        finally:
            flight.done()

    def stop():
        action = server_control.finish_display_and_socket_lines if door == "display" else server._emergency_process_cleanup
        outcomes.append(action())
        closed.set()

    assert flight.take()
    writer = threading.Thread(target=in_flight)
    closer = threading.Thread(target=stop)
    writer.start()
    closer.start()
    try:
        assert touched.wait(5) and not closed.is_set()
        assert seen == [("telemetry", deadline)]
    finally:
        releasing.set()
        writer.join(5)
        closer.join(5)
    assert closed.is_set() and not writer.is_alive() and not closer.is_alive()
    tail = ["display", "socket"] if door == "display" else ["owned", "display"]
    assert seen == [(kind, deadline) for kind in ["telemetry", *tail]]
    if door != "display":
        assert outcomes[0]["consciousness_pass_alive"] is False
        assert outcomes[0]["telemetry_pass_alive"] is (door == "fault")


def test_clock_teardown_cannot_renew_an_expired_pass_and_panic_takes_no_lock(monkeypatch):
    from ouroboros import consciousness
    from ouroboros.consciousness_controls import TickFlight

    flight = TickFlight()
    monkeypatch.setattr(consciousness, "_TICK_FLIGHT", flight)
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    assert flight.take()
    with monkeypatch.context() as patch:
        patch.setattr(flight._changed, "wait", lambda *a, **k: pytest.fail("expired clock grace must not wait"))
        assert not server_control.finish_consciousness_tick(time.monotonic() - 1)
        assert not server_control.finish_consciousness_tick(time.monotonic() + 100)
        with monkeypatch.context() as panic:
            panic.setattr(server_control, "_restart_stop_requested", True)
            panic.setattr(flight, "_changed", None)  # even acquiring the synchronization lock would fail here
            assert not server_control.finish_consciousness_tick(time.monotonic() + 100)
    assert consciousness.tick_in_flight()
    flight.done()
    assert server_control.finish_consciousness_tick(None)
    assert flight.take()
    assert flight._finish_by is None  # a different pass/renewed supervisor does not inherit the prior deadline
    flight.done()


def test_an_idle_reader_survives_revival_without_a_competing_reader(monkeypatch, tmp_path, bus):
    received = []
    old = _ctx(tmp_path, lambda e: received.append(("old", e)))
    new = _ctx(tmp_path, lambda e: received.append(("new", e)))
    assert consumers.start_telemetry(bus, old, stopping=lambda: True) is None and bus.calls == []
    first = consumers.start_telemetry(bus, old, stopping=lambda: False)
    assert bus.reading.wait(5) and bus.calls == [(100, None)]
    bus.put({"type": "send_message", "text": "control only"})
    assert consumers.start_telemetry(bus, new, stopping=lambda: False) is first
    with pytest.raises(RuntimeError, match="previous event bus"):
        consumers.start_telemetry(_Observed(), new, stopping=lambda: False)
    bus.put(_log_frame(1))
    assert consumers.finish_telemetry(time.monotonic() + 5)
    assert [(name, e["n"]) for name, e in received] == [("new", 1)]
    assert bus.calls == [(100, None)] * 2 and bus.stops == 1
    assert bus.get_nowait()["text"] == "control only"


def test_panic_and_an_expired_grace_neither_join_nor_send_a_stop_rpc(monkeypatch, tmp_path, bus):
    diagnostics = []
    monkeypatch.setattr(consumers._STOP_LOG, "log", lambda _log, _level, message, *args: diagnostics.append(message % args))
    worker = consumers.start_telemetry(bus, _ctx(tmp_path, lambda _row: None), stopping=lambda: False)
    assert bus.reading.wait(5)
    with monkeypatch.context() as mock:
        mock.setattr(worker.thread, "join", lambda **_kw: pytest.fail("Panic/expired grace joined telemetry"))
        mock.setattr(server_control, "_restart_stop_requested", True)
        assert not server_control.finish_supervisor_telemetry(time.monotonic() + 10)
        assert bus.stops == 0 and diagnostics == [] and worker.stop_by is None
        mock.setattr(server_control, "_restart_stop_requested", False)
        assert not server_control.finish_supervisor_telemetry(time.monotonic() - 1)
        assert bus.stops == 0 and len(diagnostics) == 1 and "incomplete" in diagnostics[0]
        # A later door cannot grant the first expired door new time.
        assert not server_control.finish_supervisor_telemetry(time.monotonic() + 10)
    assert bus.stops == 0 and len(diagnostics) == 1 and not worker.drained


def test_a_blocked_stop_rpc_does_not_hold_the_teardown_door(monkeypatch, tmp_path, bus):
    finished, release = threading.Event(), threading.Event()
    outcomes = []
    stop = bus.stop_telemetry

    def blocked_stop():
        release.wait(5)
        stop()

    monkeypatch.setattr(bus, "stop_telemetry", blocked_stop)
    worker = consumers.start_telemetry(bus, _ctx(tmp_path, lambda _row: None), stopping=lambda: False)
    assert bus.reading.wait(5)

    def finish():
        outcomes.append(consumers.finish_telemetry(time.monotonic() + 0.2))
        finished.set()

    closer = threading.Thread(target=finish)
    closer.start()
    try:
        assert finished.wait(3), "the stop door waited for the Manager to answer its stop RPC"
        assert outcomes == [False] and worker.thread.is_alive() and not worker.drained
    finally:
        release.set()
        closer.join(5)
