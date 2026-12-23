"""A task's activity is dated by its frames' own time, never by the moment the supervisor serves them.

The telemetry lane may run hours behind, and a control lane under load serves commands minutes late.
A usage row or a progress line handled late used to stamp ``last_progress_at`` with the handling time, so
the record described a task as working now while it had gone silent long before. These tests pin the rule
on its four owners (``note_progress``) and the Restart reader that tells a live worker's queued beat from
a worker that stopped sending any.
"""

from __future__ import annotations

import datetime as dt
import math
import time
from types import SimpleNamespace

import pytest

from supervisor import events_budget, events_worker_reports
from supervisor.events_worker_reports import note_progress, pending_fresh_heartbeats, pending_heartbeat_rows

STARTED = 1_000.0
NOW = 10_000.0


def _iso(epoch: float) -> str:
    return dt.datetime.fromtimestamp(epoch, tz=dt.timezone.utc).isoformat()


def _meta(**extra):
    return {"task": {"id": "t1", "root_task_id": "r1"}, "attempt": 2, "started_at": STARTED, "last_progress_at": 2_000.0, **extra}


# ``note_progress``: the one owner of the stamp


def test_a_frame_dates_progress_by_its_own_time_and_never_moves_the_stamp_back():
    meta = _meta()
    # Served at NOW, spoken at 3000: the task's last work is 3000, as if the telemetry lane were not behind.
    assert note_progress({"ts": _iso(3_000.0)}, meta, now=NOW) == 3_000.0
    # A repeated or out-of-order frame spoken earlier leaves the newest date alone (threads may interleave).
    assert note_progress({"ts": _iso(2_500.0)}, meta, now=NOW) == 3_000.0
    assert meta["last_progress_at"] == 3_000.0
    # An epoch stamp reads the same as an ISO one.
    assert note_progress({"ts": 4_000.0}, meta, now=NOW) == 4_000.0


def test_a_frame_of_another_attempt_or_before_this_attempt_started_is_no_progress():
    meta = _meta(last_progress_at=2_000.0)
    assert note_progress({"ts": _iso(9_000.0), "task_attempt": 1}, meta, now=NOW) is None
    # Without an attempt on the frame, the attempt's own start bounds it: an earlier attempt's work is not this one's.
    assert note_progress({"ts": _iso(900.0)}, meta, now=NOW) == 2_000.0 and meta["last_progress_at"] == 2_000.0
    # A first frame dated before the start floors the row at its start, never earlier.
    fresh = {"attempt": 1, "started_at": STARTED}
    assert note_progress({"ts": _iso(900.0)}, fresh, now=NOW) == STARTED
    # A frame dated after now (clock skew) is no evidence of progress.
    late = _meta()
    assert note_progress({"ts": _iso(NOW + 500)}, late, now=NOW) is None
    assert late["last_progress_at"] == 2_000.0


def test_a_frame_without_a_stamp_is_no_evidence_of_work_however_late_it_is_served():
    fresh = {"attempt": 2, "started_at": STARTED}  # a row never dated before
    assert note_progress({"type": "send_message", "is_progress": True}, fresh, now=7_000.0) is None
    assert "last_progress_at" not in fresh
    meta = _meta()
    assert note_progress({}, meta, now=NOW) is None and meta["last_progress_at"] == 2_000.0
    assert note_progress({"ts": "not a date"}, meta, now=NOW) is None  # an unreadable stamp is none


def test_note_progress_leaves_a_row_it_does_not_own_alone():
    assert note_progress({"ts": _iso(9_000.0)}, None, now=NOW) is None
    meta = {"attempt": 3}
    assert note_progress({"ts": _iso(9_000.0), "task_attempt": "3"}, meta, now=NOW) == 9_000.0


@pytest.mark.parametrize("started", [STARTED, NOW + 20])
def test_after_wall_clock_rollback_only_valid_progress_can_replace_a_future_watermark(started):
    meta = _meta(started_at=started, last_progress_at=NOW + 60)
    valid = {"ts": _iso(NOW - 40), "task_attempt": 2}

    def clock():
        assert events_worker_reports._ACTIVITY_LOCK.locked()
        return NOW

    assert note_progress({**valid, "task_attempt": 1}, meta, clock=clock) is None
    assert note_progress({**valid, "ts": _iso(NOW + 30)}, meta, clock=clock) is None
    assert meta["last_progress_at"] == NOW + 60
    assert note_progress(valid, meta, clock=clock) == NOW - 40
    assert note_progress(valid, meta, now=NOW + 1) == NOW - 40  # re-serving the frame cannot re-date it


# The four owners


def _usage_ctx(tmp_path, running):
    (tmp_path / "logs").mkdir(exist_ok=True)
    frames = []
    return SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, budget_projection_dirty=False,
                           bridge=SimpleNamespace(push_log=frames.append), frames=frames), frames


def test_a_lagging_usage_row_no_longer_dates_the_task_as_working_now(tmp_path, monkeypatch):
    marked = []
    monkeypatch.setattr("ouroboros.display_projections.mark_budget_dirty", lambda ctx: marked.append(ctx), raising=False)
    ctx, _frames = _usage_ctx(tmp_path, {"t1": _meta()})
    events_budget._handle_llm_usage({"type": "llm_usage", "ts": _iso(3_000.0), "task_id": "t1", "task_attempt": 2,
                                     "model": "m", "usage": {"prompt_tokens": 3, "cost": 0.01}}, ctx)
    assert ctx.RUNNING["t1"]["last_progress_at"] == 3_000.0  # spoken then; served now
    assert marked == [ctx] and ctx.budget_projection_dirty is False  # the mark is the display duty's own, taken and cleared there
    # Another attempt's usage is no progress of the one RUNNING holds.
    events_budget._handle_llm_usage({"type": "llm_usage", "ts": _iso(9_000.0), "task_id": "t1", "task_attempt": 1,
                                     "model": "m", "usage": {}}, ctx)
    assert ctx.RUNNING["t1"]["last_progress_at"] == 3_000.0
    # Main usage emitted after response persistence cannot shift the stamp later than its matched close.
    events_budget._handle_llm_usage({"type": "llm_usage", "ts": _iso(9_500.0), "task_id": "t1", "task_attempt": 2,
                                     "model": "m", "usage": {}, "response_received_at": _iso(3_000.0)}, ctx)
    assert ctx.RUNNING["t1"]["last_progress_at"] == 3_000.0 and ctx.frames[-1]["ts"] == _iso(9_500.0)


def _call(task_attempt, phase, spoken, **extra):
    identity = {"task_attempt": task_attempt, "llm_call_id": "call-1", "execution_id": "exec-1", "round_id": "round-1",
                "call_attempt": 1}
    return {"type": "main_llm_call_state", "phase": phase, "task_id": "t1", "ts": spoken, **identity, **extra}, identity


def test_delayed_usage_for_a_pre_rollback_response_cannot_recredit_it_after_valid_progress(tmp_path, monkeypatch):
    from supervisor import events

    wall = NOW + 3_600
    clock = SimpleNamespace(time=lambda: wall)
    monkeypatch.setattr(events, "time", clock)
    monkeypatch.setattr(events_budget, "time", clock)
    marked = []
    monkeypatch.setattr("ouroboros.display_projections.mark_budget_dirty", marked.append)
    meta = _meta()
    ctx, frames = _usage_ctx(tmp_path, {"t1": meta})
    before_rollback = _iso(wall)
    close, identity = _call(2, "finished", before_rollback, response_received_at=before_rollback)
    meta["active_llm_call"] = identity
    events._handle_main_llm_call_state(close, ctx)
    assert meta["last_progress_at"] == wall

    wall = NOW + 60
    close, identity = _call(2, "finished", _iso(wall), llm_call_id="call-2")
    meta["active_llm_call"] = {**identity, "llm_call_id": "call-2"}
    events._handle_main_llm_call_state(close, ctx)
    assert meta["last_progress_at"] == NOW + 60

    wall = NOW + 1_200
    events_budget._handle_llm_usage({"type": "llm_usage", "task_id": "t1", "task_attempt": 2,
                                     "model": "m", "ts": before_rollback, "response_received_at": before_rollback,
                                     "usage": {"prompt_tokens": 3, "cost": 0.01}}, ctx)
    assert meta["last_progress_at"] == NOW + 60
    assert marked == [ctx] and frames[-1]["ts"] == before_rollback and frames[-1]["cost"] == 0.01


@pytest.mark.parametrize("first_direct", [False, True])
def test_the_main_call_s_own_answer_frame_dates_progress_on_the_control_lane(first_direct):
    from supervisor import events

    if first_direct:
        meta = _meta(attempt=1, task={"id": "t1", "_execution_owner": {"task_id": "t1", "task_attempt": 0}})
    else:
        meta = _meta()
    attempt = meta["attempt"]
    evt, identity = _call(attempt, "finished", _iso(4_000.0))
    meta["active_llm_call"] = dict(identity)
    events._handle_main_llm_call_state(evt, SimpleNamespace(RUNNING={"t1": meta}, DRIVE_ROOT=None))
    assert meta["last_progress_at"] == 4_000.0 and "active_llm_call" not in meta
    # A failed close without a received response is no progress.
    failed, identity = _call(attempt, "failed", _iso(9_000.0))
    meta["active_llm_call"] = dict(identity)
    events._handle_main_llm_call_state(failed, SimpleNamespace(RUNNING={"t1": meta}, DRIVE_ROOT=None))
    assert meta["last_progress_at"] == 4_000.0
    # The call's identity protects even a failed close that bears a real response timestamp.
    meta["active_llm_call"] = dict(identity)
    received = {**failed, "response_received_at": _iso(4_100.0)}
    ctx = SimpleNamespace(RUNNING={"t1": meta}, DRIVE_ROOT=None)
    events._handle_main_llm_call_state({**received, "llm_call_id": "replayed-other"}, ctx)
    assert meta["last_progress_at"] == 4_000.0 and "active_llm_call" in meta
    events._handle_main_llm_call_state(received, ctx)
    assert meta["last_progress_at"] == 4_100.0 and "active_llm_call" not in meta
    other, identity = _call(attempt + 1, "finished", _iso(9_500.0))
    meta["active_llm_call"] = {**identity, "task_attempt": attempt}
    events._handle_main_llm_call_state(other, SimpleNamespace(RUNNING={"t1": meta}, DRIVE_ROOT=None))
    assert meta["last_progress_at"] == 4_100.0


def test_a_finished_tool_or_review_lease_closes_into_its_frame_s_own_date():
    from supervisor.cognitive_operations import _handle_cognitive_operation

    meta = _meta()
    ctx = SimpleNamespace(RUNNING={"t1": meta})
    _handle_cognitive_operation({"type": "cognitive_operation", "task_id": "t1", "operation_id": "op", "phase": "started",
                                 "kind": "tool", "task_attempt": 2, "ts": _iso(2_500.0)}, ctx)
    assert meta["last_progress_at"] == 2_000.0  # a lease that opens is not work that ended
    _handle_cognitive_operation({"type": "cognitive_operation", "task_id": "t1", "operation_id": "op", "phase": "finished",
                                 "kind": "tool", "task_attempt": 2, "ts": _iso(3_500.0)}, ctx)
    assert meta["last_progress_at"] == 3_500.0 and "active_operation_leases" not in meta


def _task_endpoint(monkeypatch, bus, task):
    from supervisor import log_addressing

    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    return log_addressing.task_event_queue(bus, task)


def test_a_pooled_task_s_usage_and_progress_carry_the_producer_clock_and_attempt(monkeypatch):
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: _iso(3_000.0))
    captured = []
    endpoint = _task_endpoint(monkeypatch, SimpleNamespace(put=captured.append, put_nowait=captured.append),
                              {"id": "t1", "chat_id": 7, "_attempt": 4})
    endpoint.put_nowait({"type": "llm_usage", "task_id": "t1", "usage": {}})
    assert (captured[-1]["ts"], captured[-1]["task_attempt"]) == (_iso(3_000.0), 4)
    endpoint.put_nowait({"type": "llm_usage", "task_id": "t1", "ts": 0, "task_attempt": 9, "usage": {}})
    assert (captured[-1]["ts"], captured[-1]["task_attempt"]) == (0, 9)  # explicit producer facts win
    endpoint.put_nowait({"type": "send_message", "is_progress": True, "task_id": "t1", "chat_id": 1, "text": "working"})
    assert (captured[-1]["ts"], captured[-1]["task_attempt"], captured[-1]["chat_id"]) == (_iso(3_000.0), 4, 1)


def test_two_threads_handling_one_task_s_frames_never_move_the_stamp_back():
    import threading

    meta = _meta()
    barrier = threading.Barrier(4)

    def worker(offset: int) -> None:
        barrier.wait()
        for step in range(200):
            note_progress({"ts": _iso(2_000.0 + ((offset + step * 7) % 500))}, meta, now=NOW)

    threads = [threading.Thread(target=worker, args=(offset,)) for offset in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert meta["last_progress_at"] == 2_000.0 + 499  # the newest frame spoken, whichever thread served it last


def test_a_heartbeat_of_another_attempt_is_not_this_attempt_s_life():
    from supervisor.events_worker_reports import _beat

    meta = {**_meta(), "last_heartbeat_at": STARTED}
    ctx = SimpleNamespace(RUNNING={"t1": meta}, DRIVE_ROOT=__import__("pathlib").Path("/nonexistent-5612"),
                          bridge=SimpleNamespace(push_log=lambda frame: None), WORKERS={})
    _beat({"type": "task_heartbeat", "task_id": "t1", "ts": _iso(9_000.0), "task_attempt": 1}, ctx)
    assert meta["last_heartbeat_at"] == STARTED
    _beat({"type": "task_heartbeat", "task_id": "t1", "ts": _iso(9_000.0), "task_attempt": 2}, ctx)
    assert meta["last_heartbeat_at"] == 9_000.0 and "heartbeat_phase" not in meta  # no phase on the frame
    _beat({"type": "task_heartbeat", "task_id": "t1", "ts": _iso(8_000.0), "task_attempt": 2}, ctx)
    assert meta["last_heartbeat_at"] == 9_000.0  # a late earlier beat never moves the stamp back


def test_the_worker_s_beat_names_the_attempt_of_its_task_at_put(monkeypatch):
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: _iso(3_000.0))
    captured = []
    endpoint = _task_endpoint(monkeypatch, SimpleNamespace(put=captured.append, put_nowait=captured.append),
                              {"id": "t1", "chat_id": 7, "_attempt": 3})
    endpoint.put_nowait({"type": "task_heartbeat", "task_id": "t1", "phase": "running", "ts": _iso(1_500.0)})
    endpoint.put_nowait({"type": "cognitive_operation", "task_id": "t1", "operation_id": "op", "phase": "finished",
                         "kind": "tool", "task_attempt": 3})
    assert captured[0]["task_attempt"] == 3 and captured[0]["ts"] == _iso(1_500.0)
    assert (captured[1]["ts"], captured[1]["task_attempt"]) == (_iso(3_000.0), 3)


# Restart: a queued fresh beat is liveness, a silent worker still is not


def _rows(*rows):
    return SimpleNamespace(pending_heartbeats=lambda: list(rows))


@pytest.mark.parametrize("micros", [19, 23], ids=["iso-ahead", "seconds-ahead"])
def test_one_clock_tick_reaches_the_bus_the_live_frame_and_restart(micros, tmp_path, monkeypatch):
    from ouroboros import server_restart
    from ouroboros.deadline_utils import activity_clock
    from supervisor import event_observation, queue

    # The worker's UTC clock truncates to microseconds. time.time() rounds the nanoseconds
    # to a double before division. At these two instants the higher reading swaps sides.
    epoch = 1_797_600_000
    ns = epoch * 1_000_000_000 + micros * 1000
    iso = dt.datetime.fromtimestamp(epoch, dt.timezone.utc).replace(microsecond=micros)
    seconds = float(ns) / 1e9
    assert iso.timestamp() > seconds if micros == 19 else iso.timestamp() < seconds
    current = max(iso.timestamp(), seconds)
    future = math.nextafter(current, math.inf)
    monkeypatch.setattr(time, "time_ns", lambda: ns)
    assert activity_clock(time.time) == (seconds, current)  # Hard deadlines keep ordinary seconds.
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(events_worker_reports.LIVE_ROOT_COSTS, "fields", lambda *args: {})
    bus = event_observation.ObservedEventQueue()
    frames = []
    meta = _meta(started_at=epoch - 30, last_heartbeat_at=epoch - 200, worker_id=1)
    slot = SimpleNamespace()
    ctx = SimpleNamespace(RUNNING={"t1": meta}, WORKERS={1: slot}, EVENT_Q=bus, DRIVE_ROOT=tmp_path,
                          bridge=SimpleNamespace(push_log=frames.append))
    beat = {"type": "task_heartbeat", "task_id": "t1", "task_attempt": 2, "ts": iso.isoformat(),
            "_carrier_rss": {"rss_bytes": 42, "rss_measure": "peak"}}
    bus.put_nowait(beat)
    bus.put_nowait({**beat, "ts": future})
    assert [row["ts"] for row in bus.pending_heartbeats()] == [beat["ts"]]
    assert server_restart._live_running_task_ids(ctx) == ["t1"]
    for event, *_ in bus.drain_telemetry(8):
        events_worker_reports._handle_task_heartbeat(event, ctx)
    assert [frame["ts"] for frame in frames] == [beat["ts"]]
    assert slot.rss["rss_bytes"] == 42 and meta["last_heartbeat_at"] == iso.timestamp()
    assert server_restart._live_running_task_ids(ctx) == ["t1"]
    # A newer ISO stamp must not look like a clock rollback when an older frame arrives.
    events_worker_reports._beat({**beat, "ts": _iso(epoch - 5), "_carrier_rss": {"rss_bytes": 1}}, ctx)
    assert slot.rss["rss_bytes"] == 42 and meta["last_heartbeat_at"] == iso.timestamp()
    bus.put_nowait({**beat, "type": "send_message", "is_progress": True})
    bus.put_nowait({**beat, "type": "send_message", "is_progress": True, "ts": future})
    assert bus.pending_idle_inputs(max_age=60)[1] == [{"task_id": "t1", "task_attempt": 2, "ts": iso.timestamp()}]
    assert bus.pending_idle_inputs(now=epoch, max_age=60)[1] == []
    for stamp, expected in ((beat["ts"], iso.timestamp()), (seconds, seconds)):
        fresh = _meta()
        assert note_progress({"ts": stamp}, fresh) == expected
        saved = fresh["last_progress_at"]
        assert note_progress({"ts": epoch - 5}, fresh) == saved
        assert note_progress({"ts": future}, fresh) is None
        assert note_progress({"ts": (iso + dt.timedelta(microseconds=1)).isoformat()}, fresh) is None
        assert note_progress({"ts": stamp}, fresh, now=epoch) is None
        assert note_progress({"ts": stamp}, fresh, clock=lambda: epoch) is None


def _first_beat(nanos, tmp_path, monkeypatch, *, bound_after=0):
    """A pooled attempt on one coarse clock: its dispatch and the agent's own first beat read the same tick, and the
    row is bound ``bound_after`` ns later. The agent's ISO clock reads that tick too, cut to whole microseconds."""
    from ouroboros import agent as agent_module
    from ouroboros import deadline_utils
    from supervisor import conversation_lane, event_observation, queue, worker_assignment, workers

    epoch = 1_797_600_000
    clock = SimpleNamespace(ns=epoch * 10**9 + nanos)

    def seconds():
        return float(clock.ns) / 1e9

    def iso():
        whole = dt.datetime.fromtimestamp(epoch, dt.timezone.utc)
        return (whole + dt.timedelta(microseconds=clock.ns // 1000 - epoch * 10**6)).isoformat()

    monkeypatch.setattr(time, "time_ns", lambda: clock.ns)
    monkeypatch.setattr(time, "time", seconds)
    monkeypatch.setattr(deadline_utils, "_SYSTEM_TIME", seconds)  # still the system clock, with its two readings
    monkeypatch.setattr(agent_module, "utc_now_iso", iso)
    # The plain size Windows and Linux beats carry; macOS sizes are read by their own monotonic time.
    monkeypatch.setattr(conversation_lane, "beat_rss", lambda generation: {"rss_bytes": 42, "rss_measure": "current"})
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "RUNNING", {})
    costs, frames = [], []
    monkeypatch.setattr(events_worker_reports.LIVE_ROOT_COSTS, "fields",
                        lambda root, task_id, task, event: costs.append(task_id) or {})

    task = {"id": "t1", "type": "task", "root_task_id": "t1", "_attempt": 2, "_execution_dispatched_at": time.time()}
    bus, slot = event_observation.ObservedEventQueue(), SimpleNamespace(wid=1)
    agent = object.__new__(agent_module.OuroborosAgent)
    agent._current_task_id, agent._current_task_metadata = "t1", {}
    agent._event_queue = _task_endpoint(monkeypatch, bus, task)
    agent._emit_task_heartbeat("t1", "start")
    clock.ns += bound_after
    worker_assignment._bind_running(SimpleNamespace(persist_queue_snapshot=lambda **_: None), task, slot)
    ctx = SimpleNamespace(RUNNING=workers.RUNNING, WORKERS={1: slot}, EVENT_Q=bus, DRIVE_ROOT=tmp_path,
                          bridge=SimpleNamespace(push_log=frames.append))

    def serve():
        for event, *_ in bus.drain_telemetry(8):
            events_worker_reports._handle_task_heartbeat(event, ctx)

    return SimpleNamespace(clock=clock, iso=iso, agent=agent, bus=bus, slot=slot, ctx=ctx, meta=workers.RUNNING["t1"],
                           costs=costs, frames=frames, serve=serve)


@pytest.mark.parametrize(("nanos", "shown", "iso_is_earlier"), [
    (19_000, 19, False), (23_000, 23, True), (9_900, 10, True), (22_999, 23, True),
], ids=["iso-ahead", "whole-microsecond", "fraction", "just-below-a-microsecond"])
def test_a_beat_of_the_start_s_own_tick_is_served_and_counts_for_restart(
        nanos, shown, iso_is_earlier, tmp_path, monkeypatch):
    from ouroboros import server_restart

    run = _first_beat(nanos, tmp_path, monkeypatch)
    started = run.meta["started_at"]
    assert (dt.datetime.fromisoformat(run.iso()).timestamp() < started) is iso_is_earlier
    run.meta["last_heartbeat_at"] = started - 5_000  # the bind's own fresh mark would answer Restart for the beat
    live = [server_restart._live_running_task_ids(run.ctx)]  # queued
    taken = run.bus.drain_telemetry(8)
    live.append(server_restart._live_running_task_ids(run.ctx))  # taken by the consumer, not served yet
    for event, *_ in taken:
        events_worker_reports._handle_task_heartbeat(event, run.ctx)
    assert run.bus.drain_telemetry(8) == run.bus.pending_heartbeats() == []
    live.append(server_restart._live_running_task_ids(run.ctx))  # only the mark the beat left
    shown_at = f"2026-12-18T13:20:00.{shown:06d}+00:00"
    assert (live, [(frame["phase"], frame["ts"]) for frame in run.frames]) == ([["t1"]] * 3, [("start", shown_at)])
    assert run.costs == ["t1"] and run.meta["last_progress_at"] == started


@pytest.mark.parametrize("stray", ["older-attempt", "nearest-number-below-the-start", "iso-of-the-tick-without-attempt",
                                   "future", "clock-behind-the-start-without-attempt"])
def test_the_start_s_tick_admits_no_other_beat(stray, tmp_path, monkeypatch):
    from ouroboros import server_restart

    run = _first_beat(23_000, tmp_path, monkeypatch)
    [(own, *_)] = run.bus.drain_telemetry(8)
    assert run.bus.drain_telemetry(8) == []  # the attempt's own beat is out of the way, unserved
    started = run.meta["started_at"]
    if stray == "clock-behind-the-start-without-attempt":
        run.clock.ns -= 10 * 10**9
    changed = {"older-attempt": {"task_attempt": 1},
               "nearest-number-below-the-start": {"ts": math.nextafter(started, 0)},
               "iso-of-the-tick-without-attempt": {"ts": run.iso(), "task_attempt": None},
               "future": {"ts": math.nextafter(started, math.inf)},
               "clock-behind-the-start-without-attempt": {"ts": time.time(), "task_attempt": None}}[stray]
    run.meta["last_heartbeat_at"] = started - 5_000
    before = dict(run.meta)
    run.bus.put_nowait({**own, "ts": started, **changed})
    assert server_restart._live_running_task_ids(run.ctx) == []
    run.serve()
    assert run.frames == run.costs == [] and run.meta == before and not hasattr(run.slot, "rss")


@pytest.mark.parametrize(("nanos", "bound_after"), [(19_000, 0), (23_000, 0), (23_000, 2 * 10**9)],
                         ids=["bound-on-the-tick-iso-ahead", "bound-on-the-tick", "bound-later"])
def test_the_row_s_phase_and_a_plain_size_wait_for_a_beat_newer_than_the_bind(
        nanos, bound_after, tmp_path, monkeypatch):
    """The bind marks the row alive itself. A first beat no later than that mark is shown live with its own phase and
    send time, and leaves the row's phase and, off macOS, the worker's size to the next beat; no beat dates progress."""
    run = _first_beat(nanos, tmp_path, monkeypatch, bound_after=bound_after)
    bound = time.time()

    def row():
        return ([frame["phase"] for frame in run.frames], run.meta["last_heartbeat_at"],
                run.meta.get("heartbeat_phase"), getattr(run.slot, "rss", {}).get("rss_bytes"),
                run.meta["last_progress_at"])

    run.serve()
    assert row() == (["start"], bound, None, None, bound)
    assert run.frames[0]["ts"] == f"2026-12-18T13:20:00.{nanos // 1000:06d}+00:00"  # the tick it was sent on
    run.clock.ns += 30 * 10**9
    run.agent._emit_task_heartbeat("t1", "running")
    run.serve()
    assert row() == (["start", "running"], time.time(), "running", 42, bound)


def test_restart_counts_a_worker_whose_fresh_beat_is_still_queued_and_no_one_else():
    from ouroboros import server_restart

    now = time.time()
    silent = {"task": {"id": "silent"}, "attempt": 1, "started_at": now - 5_000, "last_heartbeat_at": now - 5_000}
    queued = {**silent, "task": {"id": "queued"}, "attempt": 2}
    other_attempt = {**silent, "task": {"id": "other-attempt"}, "attempt": 3}
    too_old = {**silent, "task": {"id": "too-old"}, "attempt": 4}
    not_started = {**silent, "task": {"id": "new-attempt"}, "attempt": 5, "started_at": now - 10}
    future = {**silent, "task": {"id": "future"}, "attempt": 2}
    ctx = SimpleNamespace(RUNNING={"silent": silent, "queued": queued, "other-attempt": other_attempt,
                                  "too-old": too_old, "new-attempt": not_started, "future": future},
                          EVENT_Q=_rows({"task_id": "queued", "ts": now - 30, "task_attempt": 2},
                                        {"task_id": "other-attempt", "ts": now - 30, "task_attempt": 2},
                                        {"task_id": "too-old", "ts": _iso(now - 121), "task_attempt": 4},
                                        {"task_id": "new-attempt", "ts": _iso(now - 11), "task_attempt": 5},
                                        {"task_id": "future", "ts": _iso(now + 60), "task_attempt": 2},
                                        {"task_id": "silent", "ts": _iso(now - 300), "task_attempt": 1}))
    live = server_restart._live_running_task_ids(ctx)
    assert set(live) & ctx.RUNNING.keys() == {"queued"}
    assert pending_fresh_heartbeats(pending_heartbeat_rows(ctx), now, 120, ctx.RUNNING) == {"queued"}
    stale_index = SimpleNamespace(RUNNING=ctx.RUNNING, EVENT_Q=_rows({"task_id": "queued", "ts": now - 120}))
    assert pending_fresh_heartbeats(pending_heartbeat_rows(stale_index), now, 120, stale_index.RUNNING) == set()


def test_restart_counts_a_pending_launch_that_binds_while_reading_the_bus(monkeypatch):
    from ouroboros import server_restart
    from supervisor import queue

    pending = [{"id": "starting", "_launch_claim": "claim", "admitted_dispatch": "possible"}, {"id": "unclaimed"}]
    monkeypatch.setattr(queue, "PENDING", pending)
    ctx = SimpleNamespace(RUNNING={})
    under_lock = []

    def read_beats():
        under_lock.append(queue._queue_lock._is_owned())
        with queue._queue_lock:  # _bind_running moves one entry between the two containers in this section
            task = pending.pop(0)
            ctx.RUNNING[task["id"]] = {"task": task, "attempt": 1, "last_heartbeat_at": time.time()}
        return []

    ctx.EVENT_Q = SimpleNamespace(pending_heartbeats=read_beats)
    assert server_restart._live_running_task_ids(ctx) == ["starting"]
    assert under_lock == [False]


def test_restart_dates_a_processed_heartbeat_after_reading_its_stamp(monkeypatch):
    from ouroboros import server_restart
    from supervisor import queue

    wall = NOW

    class DuringRead(dict):
        def get(self, key, default=None):
            nonlocal wall
            if key == "last_heartbeat_at":
                wall += 1.0  # a telemetry write enters after census starts, before the stamp is read
                self[key] = wall
            return super().get(key, default)

    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(server_restart, "time", SimpleNamespace(time=lambda: wall))
    meta = DuringRead(_meta(last_heartbeat_at=STARTED))
    ctx = SimpleNamespace(RUNNING={"t1": meta}, EVENT_Q=_rows())
    assert server_restart._live_running_task_ids(ctx) == ["t1"]


@pytest.mark.parametrize("first_is_future", [False, True])
def test_restart_keeps_valid_pending_and_in_flight_beats_after_clock_rollback(first_is_future, tmp_path, monkeypatch):
    from ouroboros import server_restart
    from supervisor import event_observation, queue

    wall = NOW + 120
    clock = SimpleNamespace(time=lambda: wall, monotonic=time.monotonic)
    for module in (event_observation, events_worker_reports, server_restart):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(events_worker_reports.LIVE_ROOT_COSTS, "fields", lambda *args: {})
    bus = event_observation.ObservedEventQueue()
    processed = _meta(last_heartbeat_at=NOW + 90)
    ctx = SimpleNamespace(RUNNING={"t1": processed, "future": _meta(last_heartbeat_at=STARTED),
                                  "malformed": _meta(last_heartbeat_at=STARTED)},
                          EVENT_Q=bus, DRIVE_ROOT=tmp_path, bridge=SimpleNamespace(push_log=lambda frame: None))

    def beat(stamp, task_id="t1", attempt=2):
        return {"type": "task_heartbeat", "task_id": task_id, "task_attempt": attempt, "ts": stamp}

    valid, future = beat(NOW - 10), beat(_iso(NOW + 90))
    for event in ((future, valid) if first_is_future else (valid, future)):
        bus.put_nowait(event)
    bus.put_nowait(beat(_iso(NOW + 90), task_id="future"))
    bus.put_nowait(beat(_iso(NOW - 1), task_id="malformed", attempt=2.0))
    assert bus.pending_heartbeats()[0]["ts"] == future["ts"]

    wall = NOW
    assert server_restart._live_running_task_ids(ctx) == ["t1"]  # both still pending
    first = bus.drain_telemetry(1)
    assert server_restart._live_running_task_ids(ctx) == ["t1"]  # one is in flight on either order
    for take in (lambda: first, lambda: bus.drain_telemetry(8)):
        for event, *_ in take():
            events_worker_reports._beat(event, ctx)
    assert bus.drain_telemetry(8) == [] and bus.pending_heartbeats() == []
    assert processed["last_heartbeat_at"] == NOW - 10
    assert server_restart._live_running_task_ids(ctx) == ["t1"]  # only processed liveness remains


def test_only_exact_attempt_survives_clock_rollback_behind_start(tmp_path, monkeypatch):
    from supervisor import event_observation

    clock = SimpleNamespace(time=lambda: NOW, monotonic=time.monotonic)
    monkeypatch.setattr(events_worker_reports, "time", clock)
    monkeypatch.setattr(event_observation, "time", clock)
    monkeypatch.setattr(events_worker_reports.LIVE_ROOT_COSTS, "fields", lambda *args: {})
    meta = _meta(started_at=NOW + 90, last_heartbeat_at=NOW + 99)
    ctx = SimpleNamespace(RUNNING={"t1": meta}, DRIVE_ROOT=tmp_path, bridge=SimpleNamespace(push_log=lambda frame: None))
    bus = event_observation.ObservedEventQueue()
    frame = {"type": "task_heartbeat", "task_id": "t1", "ts": _iso(NOW - 10)}
    for event in (frame, {**frame, "task_attempt": 1}):
        bus.put_nowait(event)
        events_worker_reports._beat(event, ctx)
    assert pending_fresh_heartbeats(bus.pending_heartbeats(), NOW, 120, ctx.RUNNING) == set()
    assert meta["last_heartbeat_at"] == NOW + 99
    bus.put_nowait({**frame, "task_attempt": "2"})
    assert pending_fresh_heartbeats(bus.pending_heartbeats(), NOW, 120, ctx.RUNNING) == {"t1"}
    events_worker_reports._beat({**frame, "task_attempt": "2"}, ctx)
    assert meta["last_heartbeat_at"] == NOW - 10


def test_a_bus_without_the_queued_beat_index_keeps_the_restart_contract_of_a_running_heartbeat(monkeypatch):
    from ouroboros import server_restart

    now = time.time()
    stale = {"task": {"id": "stale"}, "started_at": now - 5_000, "last_heartbeat_at": now - 5_000}
    fresh = {"task": {"id": "fresh"}, "started_at": now - 50, "last_heartbeat_at": now - 50}
    for bus in (None, SimpleNamespace()):  # no bus attached, or one built before the index existed
        ctx = SimpleNamespace(RUNNING={"stale": stale, "fresh": fresh}, EVENT_Q=bus)
        with monkeypatch.context() as patch:
            patch.setattr("supervisor.workers.get_event_q", lambda **_: (_ for _ in ()).throw(RuntimeError("not attached")))
            assert server_restart._live_running_task_ids(ctx) == ["fresh"]
