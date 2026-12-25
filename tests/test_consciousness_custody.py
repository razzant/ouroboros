"""The own clock follows one wake through binding, settlement gaps and carrier changes: its custody is the
admitted RUNNING row the conversation lane carries, until the wake's pooled terminal settles it."""

import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import consciousness as clock_module
from ouroboros.consciousness import APPOINTMENT_STATE_KEY, BackgroundConsciousness
from supervisor.active_activity import get_direct_activity_registry
from tests import test_consciousness as clocks
from tests.test_consciousness import AVAILABLE, T0, FLOOR, DEFAULT, _launched, _register

clock = clocks.clock


@pytest.mark.parametrize("shape", ["main", "auto_resume", "post_answer"])
def test_owner_work_never_holds_its_own_clock(clock, shape):
    registry = get_direct_activity_registry()
    entry = registry.register("owner", 7, project_id="room" if shape == "project" else "")
    if shape != "auto_resume":
        registry.unregister("owner")
        entry = _register("owner")
        entry.project_id = "room" if shape == "project" else ""
    if shape == "parked":
        registry.mark_parked("owner", {"state": "waiting", "quiz_id": "q1"}, drive_root=clock.root)
    if shape == "post_answer":
        entry.reply_handed_off = True
        entry.actor._busy = False
    assert clock.clock.live_wake() == ""
    assert clock.clock.tick(T0 + FLOOR + 1) == "launched"
    assert registry.get("owner") is entry
    assert clock.clock.tick(T0 + FLOOR + 2) == "wake_live"
    assert len(clock.launches) == 1


def test_settlement_gap_keeps_custody_until_the_finish_is_persisted(clock, monkeypatch):
    """The pooled terminal is settled before the row is released (the task_done order): while the clock
    reads the terminal, the row still answers for the wake and no second one starts."""
    from ouroboros import task_results

    finished = _launched(clock)
    entered, release = threading.Event(), threading.Event()
    def read(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return {"status": "completed"}
    monkeypatch.setattr(task_results, "load_task_result", read)
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    callback = threading.Thread(target=finished, args=("wake0001", True))
    callback.start()
    try:
        assert entered.wait(5)
        assert clock.clock.tick(T0 + 5000) == "wake_live"
        assert len(clock.launches) == 1
    finally:
        release.set()
        callback.join(5)
    assert not callback.is_alive()
    assert clock.clock.live_wake() == ""
    assert clock.store[APPOINTMENT_STATE_KEY] == T0 + 5000 + DEFAULT
    assert clock.clock.tick(T0 + 5000 + DEFAULT - 1) == "not_due"
    clock.receipt["task_id"] = "wake0002"
    assert clock.clock.tick(T0 + 5000 + DEFAULT) == "launched"


@pytest.mark.parametrize("raises", [False, True])
def test_admission_failure_after_binding_releases_direct_custody(clock, monkeypatch, raises):
    from supervisor import workers

    normal = workers.handle_wake_direct
    def refuse(chat_id, text, metadata, *, bind_input, **kwargs):
        bind_input({"id": "refused", "metadata": metadata})
        assert clock.clock.live_wake() == "refused"
        if raises:
            raise RuntimeError("carrier table unavailable")
        return {"admitted": False, "reason": "admission_failed"}
    monkeypatch.setattr(workers, "handle_wake_direct", refuse)
    if raises:
        with pytest.raises(RuntimeError, match="carrier table unavailable"):
            clock.clock.tick(T0 + FLOOR)
    else:
        assert clock.clock.tick(T0 + FLOOR) == "rejected:admission_failed"
    assert clock.clock.live_wake() == ""
    monkeypatch.setattr(workers, "handle_wake_direct", normal)
    assert clock.clock.tick(clock.clock.next_wake_at) == "launched"


def test_another_callback_cannot_release_this_wakes_custody(clock):
    finished = _launched(clock)
    finished("another-id", True)
    assert clock.clock.live_wake() == "wake0001"
    finished("wake0001", True)
    assert clock.clock.live_wake() == ""


@pytest.mark.parametrize("stop_at", ["before_binding", "after_binding", "none"])
def test_stop_during_admission_reaches_the_wake_and_leaves_owner_running(clock, monkeypatch, stop_at):
    import server
    from ouroboros import owner_mailbox
    from ouroboros.task_results import write_task_result
    from supervisor import queue, workers, consciousness_carriers, task_lifecycle
    from tests.test_delivery_forced_finalization import _forced_test_context
    from tests.test_transport_commands import Bridge, Ctx

    monkeypatch.setattr(queue, "DRIVE_ROOT", clock.root)
    monkeypatch.setattr(workers, "DRIVE_ROOT", clock.root)
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "RUNNING", {})
    # The real Stop fences parent1's tree in this per-process registry; it must not outlive the test.
    monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {})
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "get_event_q", lambda: SimpleNamespace(put=lambda event: None))
    monkeypatch.setattr("ouroboros.config.get_direct_turn_stop_wait_sec", lambda: 0)
    monkeypatch.setattr("supervisor.message_bus.log_chat", lambda *a, **k: None)
    ctx = Ctx(clock.store)
    ctx.consciousness = clock.clock
    owner = _register("owner").actor
    bound, deliver, stopped, intent_written = (threading.Event() for _ in range(4))
    actor = SimpleNamespace(_busy=False, _owner_message_admission_lock=threading.Lock())
    registry = get_direct_activity_registry()
    actual_stop = consciousness_carriers.stop_pooled_wake
    def record_stop(task_id):
        actual_stop(task_id)
        intent_written.set()
    monkeypatch.setattr(consciousness_carriers, "stop_pooled_wake", record_stop)
    def lane(chat_id, text, metadata, *, bind_input, **kwargs):
        registry.register("parent1", chat_id, actor=actor)
        task = {"id": "parent1", "metadata": metadata}
        if stop_at != "before_binding":
            bind_input(task)
        bound.set()
        assert deliver.wait(5)
        if stop_at == "before_binding":
            bind_input(task)
        actor._busy = actor._accepting_owner_messages = True
        actor._current_task_id, actor._current_chat_id = "parent1", chat_id
        actor._current_task_metadata, actor._current_task_text = metadata, text
        write_task_result(clock.root, "parent1", "running", chat_id=chat_id, metadata=metadata, _is_direct_chat=True)
        return {"admitted": True, "task_id": "parent1"}
    monkeypatch.setattr(workers, "handle_wake_direct", lane)
    launched = []
    launch = threading.Thread(target=lambda: launched.append(clock.clock.tick(T0 + FLOOR)))
    def bg_stop():
        server._process_bridge_updates(Bridge([{
            "chat": {"id": 7}, "from": {"id": 7}, "source": "web", "text": "/bg stop",
        }]), 0, ctx)
        stopped.set()
    stop = threading.Thread(target=bg_stop)
    launch.start()
    try:
        assert bound.wait(5)
        assert workers.direct_chat_turn("parent1") is None
        if stop_at != "none":
            stop.start()
            assert stopped.wait(5), "Stop must not wait behind admission's clock lock"
            if stop_at == "after_binding":
                assert intent_written.wait(5)
    finally:
        deliver.set()
        launch.join(5)
        if stop.ident is not None:
            stop.join(5)
    assert launched == ["launched"]
    if stop_at != "none":
        assert intent_written.wait(5)
        assert clock.store["bg_consciousness_enabled"] is False
    task_lifecycle.sweep_cancel_intents()
    controls = owner_mailbox.drain_owner_entries(clock.root, "parent1")
    assert bool(controls) is (stop_at != "none")
    if controls:
        control, = controls
        assert control["kind"] == "finalize_now"
        loop, tool_registry, context, trace = _forced_test_context(clock.root)
        loop._replace_delivery_candidate(tool_registry, context, trace, "Retained wake note.", control="candidate")
        monkeypatch.setattr(loop, "call_llm_with_retry", lambda *a, **k: pytest.fail("stopped wake must make no call"))
        _text, usage, _trace = loop._handle_forced_finalization(context, control["text"])
        assert usage["execution_status"] == "failed"
        assert usage["reason_code"] == "owner_requested_finalization" and "Retained wake note." in _text
        actor._busy = False
        registry.unregister("parent1")
        clock.clock._wake_finished("parent1", True)
        assert clock.clock.live_wake() == ""
    else:
        assert clock.clock.live_wake() == "parent1" and actor._busy
    assert owner._busy and registry.get("owner").actor is owner
    assert owner_mailbox.drain_owner_entries(clock.root, "owner") == []


@pytest.mark.parametrize("witness", ["identity", "metadata", "none"])
def test_restarted_clock_requires_a_carrier_witness(clock, witness):
    """A carrier witness is the lane's RUNNING row the pool restored, or an inline executor's registered
    actor (by identity, or by its own-clock metadata when the persisted admission is gone)."""
    _launched(clock)
    if witness != "row":
        clock.running.pop("wake0001")  # no carrier holds the row: the pool is no witness
    if witness == "identity":
        get_direct_activity_registry().register("wake0001", 7)
    elif witness == "metadata":
        clock.store.pop(clock_module.OWN_WAKE_STATE_KEY)
        _register("wake0001", initiator="consciousness")
    restarted = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0 + FLOOR)
    assert restarted.live_wake() == ("" if witness == "none" else "wake0001")
    assert restarted.tick(restarted.next_wake_at) == ("launched" if witness == "none" else "wake_live")


@pytest.mark.parametrize("outcome", ["allowance_unknown", "owner_chat_unknown", "refused"])
def test_skips_refusals_and_restart_keep_the_appointment(clock, monkeypatch, outcome):
    finished = _launched(clock)
    monkeypatch.setattr(clock_module.time, "time", lambda: T0 + 5000)
    finished("wake0001", True)
    appointment = clock.store[APPOINTMENT_STATE_KEY]
    if outcome.startswith("allowance"):
        monkeypatch.setattr(clock_module, "allowance_window", lambda *a, **k: {"status": outcome})
    elif outcome == "owner_chat_unknown":
        clock.store["_recovery"] = {"unconfirmed": ["owner_chat_id"]}
    else:
        clock.receipt.update(admitted=False, reason="repo_writer_gate_closed")
    assert clock.clock.tick(appointment).startswith(("skipped:", "rejected:"))
    assert clock.clock.next_wake_at > appointment
    assert clock.store[APPOINTMENT_STATE_KEY] == appointment
    restarted = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=appointment + 1)
    assert restarted.status_snapshot()["appointment_at"] == clock_module._iso(appointment)


@pytest.mark.parametrize("lateness,word", [(0, "on time"), (60, "due 1 min ago"),
                                         (5400, "due 1 h 30 min ago"), (None, "")])
def test_launch_reason_reports_appointment_punctuality_only(clock, lateness, word):
    now = T0 + FLOOR
    clock.clock._appointment_at = now - lateness if lateness is not None else 0
    assert clock.clock.tick(now) == "launched"
    launch = clock.launches[-1]
    assert f"[Wake-up · heartbeat{' (' + word + ')' if word else ''}]" in launch["text"]
    assert launch["metadata"]["wake_reason"] == "heartbeat"
    assert "- wake cause: the scheduled wake time; events never move it" in launch["text"]


def test_clock_never_holds_writer_gate_while_waiting_for_queue(clock, monkeypatch):
    """The clock renders nothing of its own now; its last own step before the lane is the preparation
    facts it admits with (the live roots). Paused there while another thread holds Q, the lane's lock
    order (Q, then the gate) must find the gate free: the clock never took it."""
    from supervisor import queue, workers

    preparing, held, entering_lane = threading.Event(), threading.Event(), threading.Event()
    acquired = []
    def roots_while_queue_held():
        preparing.set()
        assert held.wait(5)
        return []
    def hold_queue():
        assert preparing.wait(5)
        with queue._queue_lock:
            held.set()
            assert entering_lane.wait(5)
            got_gate = workers._repo_writer_gate_lock.acquire(timeout=2)
            acquired.append(got_gate)
            if got_gate:
                workers._repo_writer_gate_lock.release()
    def lane(*args, **kwargs):
        entering_lane.set()
        with queue._queue_lock, workers._repo_writer_gate_lock:
            return {"admitted": False, "reason": "repo_writer_gate_closed"}
    monkeypatch.setattr("supervisor.queue.live_consciousness_roots", roots_while_queue_held)
    monkeypatch.setattr(workers, "handle_wake_direct", lane)
    holder = threading.Thread(target=hold_queue)
    holder.start()
    try:
        assert clock.clock.tick(T0 + FLOOR) == "rejected:repo_writer_gate_closed"
    finally:
        holder.join(5)
    assert not holder.is_alive() and acquired == [True]


def _wait_for_clock_pass():
    deadline = time.monotonic() + 5
    while clock_module.tick_in_flight() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not clock_module.tick_in_flight()


def test_idle_or_live_clock_does_not_start_a_checker(clock, monkeypatch):
    due = clock.clock.next_wake_at
    _launched(clock)
    with monkeypatch.context() as patch:
        patch.setattr(clock_module, "threading", SimpleNamespace(
            Thread=lambda **kwargs: pytest.fail("a quiet clock started a thread")))
        clock.clock.tick_background(due + 1, stopping=lambda: False)  # the lane carries our own wake
        clock.clock.tick_background(due + 1, stopping=lambda: True)
        clock.clock.tick_background(due - 1, stopping=lambda: False)
    assert not clock_module.tick_in_flight()


@pytest.mark.parametrize("phase", ["allowance", "routing"])
def test_due_checker_leaves_the_loop_free_during_a_blocking_read(clock, monkeypatch, phase):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    reads = []

    def blocked():
        entered.set()
        assert release.wait(10)

    def allowance(root, *, now, allow_stale, **kwargs):
        reads.append((threading.current_thread(), allow_stale, kwargs))
        if phase == "allowance":
            blocked()
        return dict(AVAILABLE)

    monkeypatch.setattr(clock_module, "allowance_window", allowance)
    if phase == "routing":
        monkeypatch.setattr(clock.clock, "_routing_metadata_fn", lambda cid: blocked() or {"route_test": cid})
    due = clock.clock.next_wake_at

    def supervisor_passes():
        clock.clock.tick_background(due, stopping=lambda: False)
        assert entered.wait(5)
        clock.clock.tick_background(due + 1, stopping=lambda: False)
        returned.set()

    loop = threading.Thread(target=supervisor_passes, daemon=True)
    loop.start()
    try:
        assert entered.wait(5)
        assert returned.wait(3), "the loop could not reach its next pass while a wake read was blocked"
        assert clock_module.tick_in_flight()
        assert clock.clock._lock.acquire(blocking=False), "the blocked read owns the switch/terminal lock"
        try:
            assert not clock.launches and len(reads) == 1
        finally:
            clock.clock._lock.release()
    finally:
        release.set()
        loop.join(5)
        _wait_for_clock_pass()
    assert reads[0][0] is not loop and reads[0][1:] == (False, {})
    assert len(clock.launches) == 1
    launch = clock.launches[0]
    assert launch["metadata"]["root_cost_ceiling_usd"] == 17.5
    if phase == "routing":
        assert launch["metadata"]["route_test"] == 7


@pytest.mark.parametrize("status,expected_launches", [("allowance_unknown", 0), ("available", 1)])
def test_background_admission_uses_a_strict_read_not_the_cached_display(clock, monkeypatch, status, expected_launches):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    due = clock.clock.next_wake_at
    assert clock.clock._read_allowance(due - 1) == AVAILABLE  # the display's, fresh when the check comes
    calls = []

    def allowance(root, *, now, allow_stale, **kwargs):
        calls.append((allow_stale, kwargs))
        if status == "allowance_unknown":
            return {"status": status, "limit_usd": 20.0, "error": "usage unavailable"}
        return {**AVAILABLE, "unknown_unmetered": 3, "unresolved_upper_bound_usd": 200.0}

    monkeypatch.setattr(clock_module, "allowance_window", allowance)
    clock.clock.tick_background(due, stopping=lambda: False)
    _wait_for_clock_pass()
    assert calls == [(False, {})] and len(clock.launches) == expected_launches
    if expected_launches:
        assert clock.launches[0]["prepare"]["window"]["unknown_unmetered"] == 3
        assert clock.launches[0]["metadata"]["root_cost_ceiling_usd"] == 17.5
    else:
        assert clock.store[clock_module.LAST_SKIP_STATE_KEY]["reason"] == "allowance_unknown"
        assert clock.clock.next_wake_at == due + FLOOR


@pytest.mark.parametrize("change", ["off", "off_on", "new_limit", "generation"])
def test_blocked_allowance_cannot_carry_its_old_switch_limit_or_generation(clock, monkeypatch, change):
    from supervisor import consciousness_carriers

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    monkeypatch.setattr(consciousness_carriers, "cited_owner_schedules", lambda root: [])
    stopped, entered, release = threading.Event(), threading.Event(), threading.Event()
    limits = []

    def window(root, *, now=None, allow_stale=False, **kwargs):
        limit = clock_module.get_consciousness_daily_usd()
        if not allow_stale:
            limits.append(limit)
            if len(limits) == 1:
                entered.set()
                assert release.wait(10)
        return {**AVAILABLE, "limit_usd": limit, "remaining_usd": limit - 2.5}

    monkeypatch.setattr("ouroboros.consciousness_allowance.allowance_window", window)
    monkeypatch.setattr(clock_module, "allowance_window", window)
    original = clock.clock
    alarm = original
    due = original.next_wake_at
    original.tick_background(due, stopping=stopped.is_set)
    try:
        assert entered.wait(5)
        if change in {"off", "off_on"}:
            original.stop(source=clock_module.OWNER_STOP)
            assert not original.enabled and clock.store["bg_consciousness_enabled"] is False
            if change == "off_on":
                original.start()
                assert original.enabled and clock.store["bg_consciousness_enabled"] is True
        if change == "generation":
            stopped.set()  # a new clock can be constructed before the retired pass leaves its read
            alarm = BackgroundConsciousness(clock.root, clock.root / "repo", lambda: 7, now=T0)
        if change != "off":
            monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "7")
            alarm.tick_background(alarm.next_wake_at, stopping=lambda: False)
        assert limits == [20] and not clock.launches and clock_module.tick_in_flight()
    finally:
        release.set()
        _wait_for_clock_pass()
    assert not clock.launches and not clock.store.get(clock_module.OWN_WAKE_STATE_KEY)
    assert clock_module.LAST_SKIP_STATE_KEY not in clock.store
    if change != "off":
        alarm.tick_background(alarm.next_wake_at, stopping=lambda: False)
        _wait_for_clock_pass()
        assert limits == [20, 7] and len(clock.launches) == 1
        assert clock.launches[0]["metadata"]["root_cost_ceiling_usd"] == 4.5
