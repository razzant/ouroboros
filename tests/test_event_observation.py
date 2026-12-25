"""The existing bus exposes pending idle inputs without treating them as work, and is whole or over."""
from __future__ import annotations

import json
import multiprocessing
import os
import queue
import signal
import sys
import time

import pytest

from supervisor.event_observation import ObservedEventQueue, idle_input_addresses, pending_idle_observations
from supervisor.event_taxonomy import EVENT_DISPOSITIONS


@pytest.mark.parametrize("kind", [
    "main_llm_call_state",
    "budget_resume_child",
])
def test_idle_input_kinds_are_declared_by_the_event_registry(kind):
    assert EVENT_DISPOSITIONS[kind].idle_input
    assert idle_input_addresses({"type": kind, "task_id": "child", "parent_task_id": "middle",
                                 "root_task_id": "root"}) == {"child", "middle", "root"}


@pytest.mark.parametrize("event", [
    {"type": "task_heartbeat"}, {"type": "send_message", "is_progress": True, "host_narration": True},
    {"type": "llm_usage"}, {"type": "log_event", "data": {"type": "llm_usage", "task_id": "t"}},
])
def test_liveness_and_telemetry_are_not_pending_idle_inputs(event):
    bus = ObservedEventQueue()
    bus.put({**event, "task_id": "t"})
    assert bus.qsize() == 1 and pending_idle_observations(bus) == set()
    bus.put({"type": "send_message", "task_id": "t", "is_progress": True})
    assert pending_idle_observations(bus) == {"t"}


def test_pending_index_has_the_same_put_get_boundary_and_no_history():
    bus = ObservedEventQueue(maxsize=2)
    first = {"type": "main_llm_call_state", "task_id": "t"}
    bus.put(first)
    bus.put_nowait({"type": "cognitive_operation", "task_id": "t"})
    with pytest.raises(queue.Full):
        bus.put_nowait({"type": "cognitive_operation", "task_id": "refused"})
    assert pending_idle_observations(bus) == {"t"}
    # Local caller mutation cannot corrupt the retained count's address.
    first["task_id"] = "changed-after-put"
    assert bus.get_nowait() is first
    assert pending_idle_observations(bus) == {"t"}
    bus.get()
    with pytest.raises(queue.Empty):
        bus.get_nowait()
    assert pending_idle_observations(bus) == set()


def test_pending_idle_snapshot_separates_lifecycle_and_dates_progress_by_its_producer():
    bus = ObservedEventQueue()
    progress = {"type": "send_message", "is_progress": True, "task_id": "child", "root_task_id": "root"}
    bus.put({"type": "task_done", "task_id": "ended", "parent_task_id": "parent", "root_task_id": "root"})
    for attempt, source in ((1, 4800), ("1", 4960), (1, 5100), (2, 4980), (True, 4990), ("", 4910)):
        bus.put({**progress, "task_attempt": attempt, "ts": source})
    bus.put({**progress, "task_attempt": 1, "ts": 4995, "host_narration": True})
    bus.put({**progress, "task_id": "old", "task_attempt": 1, "ts": 4900})  # exactly at the cutoff
    bus.put({**progress, "task_id": "undated", "task_attempt": 1})
    bus.put({"type": "llm_usage", "task_id": "child", "task_attempt": 1, "ts": 5000})
    snapshot = pending_idle_observations(bus, now=5000, max_age=100)
    assert snapshot == ({"ended", "parent", "root"}, [
        {"task_id": "child", "task_attempt": 1, "ts": 4960.0},
        {"task_id": "child", "task_attempt": 2, "ts": 4980.0},
        {"task_id": "child", "task_attempt": None, "ts": 4910.0},
    ])
    # Lifecycle ownership does not depend on the age of the still-queued progress stubs.
    assert pending_idle_observations(bus, now=5300, max_age=100) == (snapshot[0], [])
    assert pending_idle_observations(queue.Queue(), now=5000, max_age=100) is None


@pytest.mark.parametrize("endpoint", [None, queue.Queue()])
def test_missing_observation_is_unknown_not_an_empty_queue(endpoint):
    assert pending_idle_observations(endpoint) is None


def _activity(after, through, *, gaps=(), fence=None, run="run-1", task="child", reason="not_served", **source):
    """A typed delegated-activity frame as a worker or the body's follow puts it (``Agent._emit_progress``)."""
    record = {"v": 1, "task_id": task, "run_id": run, "after_seq": after, "through_seq": fence or through,
              "source": {"kind": "run_events", "read_through": through, **source}, "parts": [],
              "gaps": [{"after_seq": a, "through_seq": b, "reason": reason} for a, b in gaps]}
    return {"type": "send_message", "chat_id": 1, "task_id": task, "is_progress": True, "text": "activity",
            "progress_meta": {"delegated_activity": record, "narration": False}}


def test_the_bus_keeps_exactly_the_seqs_activity_frames_carried_and_takes_back_a_withdrawn_frames(monkeypatch):
    """What a terminal replay asks first (``delivered_activity``): each accepted frame's ``(after_seq, read_through]``
    outside its gaps, joined only where seqs touch; never its observed fence, a window, a provisional view, another
    run, a malformed record, a send that is not progress or a record of another task than its frame's. A frame no
    room took withdraws only its own seqs (``revoke_activity``). A bus that cannot answer is unknown, never an empty
    record. A queued or in-flight frame's claim stays exact, however many; the handled ones are bounded when their
    batch retires, the oldest dropped first, also when a withdrawal cuts a hole inside a span."""
    from supervisor import event_observation
    from supervisor.event_observation import delivered_activity, revoke_activity
    from supervisor.log_addressing import TurnEventQueue

    bus = ObservedEventQueue()
    carried = _activity(4, 9, gaps=((5, 6), (7, 8)), fence=12)
    for frame in (_activity(0, 4), carried, _activity(0, 30, run="run-2"), _activity(0, 30, kind="timeline_window"),
                  _activity(0, 30, provisional=True), _activity(9, 3), _activity(0, 30, gaps=(("x", 2),)),
                  {**_activity(0, 30), "type": "log_event"}, {"type": "send_message", "task_id": "child"},
                  {**_activity(0, 30), "is_progress": False}, {**_activity(0, 30), "task_id": "other"}):
        bus.put(frame)
    endpoint = TurnEventQueue(bus, "child", 1)
    assert delivered_activity(endpoint, "child", "run-1") == [(1, 5), (7, 7), (9, 9)]
    assert delivered_activity(bus, "child", "run-2") == [(1, 30)] and delivered_activity(bus, "other", "run-1") == []
    bus.put(_activity(9, 10))
    assert bus.qsize() == 12, "an observation never changes what the bus holds"
    assert len(bus.drain(20)) == 12  # the consumer took them; the one no room took withdraws its own
    revoke_activity(bus, carried)
    assert delivered_activity(bus, "child", "run-1") == [(1, 4), (10, 10)], "only the withdrawn frame's own seqs"
    for unobservable in (None, queue.Queue(), TurnEventQueue(queue.Queue(), "child", 1),
                         type("Bus", (), {"delivered_activity": lambda self, *a: [(3, 1)]})()):
        assert delivered_activity(unobservable, "child", "run-1") is None
    revoke_activity(queue.Queue(), carried)  # a bus that cannot be told keeps its claim, logged

    monkeypatch.setattr(event_observation, "_ACTIVITY_SPANS", 2)
    monkeypatch.setattr(event_observation, "_ACTIVITY_RUNS", 2)
    bounded, every = ObservedEventQueue(), [(1, 1), (3, 3), (5, 5)]
    for after in (0, 2, 4):
        bounded.put(_activity(after, after + 1))
    assert bounded.delivered_activity("child", "run-1") == every, "queued: every frame's claim, past the bound"
    bounded.restore_front(bounded.drain(3)[1][3])  # the consumer's pass served one; its tail went back
    assert bounded.delivered_activity("child", "run-1") == every, "in flight or returned, still exact"
    bounded.drain(5)  # the next pass: the first batch retired, the returned tail in flight
    assert bounded.delivered_activity("child", "run-1") == every, "one handled, two in flight"
    bounded.drain(5)
    assert bounded.delivered_activity("child", "run-1") == [(3, 3), (5, 5)], "handled: a run keeps its highest spans"
    for run in ("run-2", "run-1", "run-3"):  # run-1 handled again: run-2 is now the least recently handled
        bounded.put(_activity(0, 1, run=run))
    bounded.drain(5), bounded.drain(5)
    assert [bounded.delivered_activity("child", run) for run in ("run-1", "run-2", "run-3")] == [
        [(3, 3), (5, 5)], [], [(1, 1)]]
    bounded.put(_activity(1, 9, run="run-3"))
    bounded.drain(5), bounded.drain(5)
    for after in (2, 5):  # each withdrawal cuts a hole inside: three spans, the lowest dropped
        revoke_activity(bounded, _activity(after, after + 1, run="run-3"))
    assert bounded.delivered_activity("child", "run-3") == [(4, 5), (7, 9)]


def test_a_served_line_shown_unreadable_counts_carried_and_a_seq_not_served_does_not():
    """``activity_spans``: an ``unreadable`` gap is a line the stream served and this reader could not use, the same in
    every range holding it, so the frame that showed it as such carried it. A seq not served, or a collapsed
    ``not_read`` run that may hold some, stays out for a later range to fill."""
    from supervisor.event_observation import activity_spans

    assert {reason: activity_spans(_activity(0, 6, gaps=((1, 3),), reason=reason)["progress_meta"]["delegated_activity"])
            for reason in ("unreadable", "not_served", "not_read")} == {
        "unreadable": [(1, 6)], "not_served": [(1, 1), (4, 6)], "not_read": [(1, 1), (4, 6)]}


def test_span_subtraction_keeps_a_cut_that_extends_to_later_disjoint_spans():
    from supervisor.event_observation import minus_spans

    assert minus_spans([(13, 20), (7, 11), (1, 5), (30, 30)],
                       [(31, 40), (14, 18), (5, 15), (2, 3), (-2, 0)]) == [(1, 1), (4, 4), (19, 20), (30, 30)]


def test_a_withdrawn_frame_in_flight_spares_the_coverage_a_handled_frame_shares_with_it():
    """A frame the consumer withdraws is in flight (its batch is handled until the next drain): only its own claim goes.
    A handled frame that showed the same seqs before keeps them carried, however exactly they overlap. Once its batch
    retired, the same receipt cuts that retired coverage."""
    from supervisor.event_observation import revoke_activity

    bus = ObservedEventQueue()
    bus.put(_activity(0, 4))
    bus.drain(5), bus.drain(5)  # handled, its batch retired
    in_flight = _activity(0, 4)  # a re-read showed the same seqs; the consumer finds no room for it
    bus.put(in_flight)
    bus.get_nowait()
    revoke_activity(bus, in_flight)
    assert bus.delivered_activity("child", "run-1") == [(1, 4)], "only the frame in flight gave up its claim"
    bus.put(_activity(9, 12))
    bus.drain(5), bus.drain(5)
    revoke_activity(bus, _activity(9, 12))  # the same receipt once its batch retired
    assert bus.delivered_activity("child", "run-1") == [(1, 4)], "retired coverage no other frame shares is cut"


def test_telemetry_cannot_retire_mains_in_flight_activity_claims(monkeypatch):
    from supervisor import event_observation
    from supervisor.event_observation import revoke_activity

    monkeypatch.setattr(event_observation, "_ACTIVITY_SPANS", 1)
    bus, first, second = ObservedEventQueue(), _activity(0, 1), _activity(2, 3)
    bus.put(first)
    bus.put(second)
    assert len(bus.drain_pass_batch(2, None, split_telemetry=True)[0]) == 2
    bus.put({"type": "llm_usage", "task_id": "child"})
    assert len(bus.drain_telemetry(2)) == 1
    assert bus.delivered_activity("child", "run-1") == [(1, 1), (3, 3)]
    revoke_activity(bus, second)
    assert bus.delivered_activity("child", "run-1") == [(1, 1)]


@pytest.mark.parametrize("winner", ["feed_partial", "feed_whole", "other_recovery", "recovery_before_feed"])
def test_retained_progress_checks_the_put_after_a_racing_producer(tmp_path, monkeypatch, winner):
    """Interleave after the terminal reader has framed its first offer, before its actual worker put."""
    from collections import OrderedDict
    from functools import partial
    from types import SimpleNamespace

    from ouroboros import delegate_activity, delegate_feed, delegate_progress
    from ouroboros.agent import OuroborosAgent
    from ouroboros.gateways.claudexor_run_events import RunEvent, RunEventsRead
    from supervisor.event_observation import activity_spans
    from supervisor.log_addressing import TurnEventQueue

    task, run, bus = "child", "run-1", ObservedEventQueue()
    monkeypatch.setattr(delegate_activity, "_MEMO", OrderedDict())
    monkeypatch.setattr(delegate_feed, "_bus", lambda: bus)

    def worker():
        endpoint = TurnEventQueue(bus, task, 1)
        ctx = SimpleNamespace(task_id=task, drive_root=tmp_path, task_metadata={}, event_queue=endpoint)
        agent = SimpleNamespace(_event_queue=endpoint, tools=SimpleNamespace(_ctx=ctx))
        agent._emit_progress = partial(OuroborosAgent._emit_progress, agent)
        ctx.emit_progress_fn = OuroborosAgent._bind_task_progress(agent, task, 1)
        return ctx

    def wire(seq, **payload):
        value = {"type": "harness.event", "seq": seq, "run_id": run,
                 "payload": {"harness_id": "fixture", "attempt_id": "attempt", **payload}}
        return RunEvent(seq, value["type"], json.dumps(value), value)

    items = [wire(seq, type="message", text=word, speech={"key": "draft", "op": "fragment"})
             for seq, word in enumerate(("α ", "left ", "middle ", "right "), 1)]
    items += [wire(6, type="tool_call", tool={"name": "read"}), wire(7, type="message", text="Done.", final=True)]
    ctx, fired = worker(), False
    real_emit = ctx.emit_progress_fn
    kept = delegate_activity._persist(ctx, task, run, items)
    assert kept

    def feed(after, events, *, ended=False):
        owner = delegate_feed._context(tmp_path, SimpleNamespace(task_id=task, run_id=run),
                                       {"chat_id": 1, "meta": {}, "attempt": 0, "direct": False}, [])
        delegate_progress.emit_stream(owner, run, RunEventsRead(events=events, through_seq=events[-1].seq,
                                                                 ended=ended), after_seq=after)

    def interleave(text, **meta):
        nonlocal fired
        if not fired:
            fired = True
            # The stale candidate really did cover the entire range, not a test of the early snapshot skip.
            assert bus.delivered_activity(task, run) == []
            assert activity_spans(meta["delegated_activity"]) == [(1, 4), (6, 7)]
            if winner == "feed_partial":
                feed(2, items[2:4])
            elif winner == "feed_whole":
                feed(0, items, ended=True)
            elif winner == "other_recovery":
                delegate_progress.emit_retained(worker(), run)
        real_emit(text, **meta)  # an observing wrapper, not another owner of the receipt

    ctx.emit_progress_fn = interleave
    delegate_progress.emit_retained(ctx, run)
    assert fired
    if winner == "recovery_before_feed":
        feed(0, items, ended=True)
    rows = [evt["progress_meta"]["delegated_activity"] for evt, *_ in bus.drain(10)]
    spans = [activity_spans(row) for row in rows]
    assert bus.delivered_activity(task, run) == [(1, 4), (6, 7)]
    if winner == "feed_partial":
        assert spans == [[(3, 4)], [(1, 2)], [(6, 7)]]
        assert rows[1]["parts"][0]["text"] == "α left " and rows[1]["parts"][0]["cuts"] == [[2, 2]]
        assert rows[2]["gaps"] == [{"after_seq": 4, "through_seq": 5, "reason": "not_served"}]
        assert rows[2]["technical"]["seqs"] == [[6, 6]] and rows[2]["parts"][0]["final"] is True
        assert [row["source"]["ref"] for row in rows[1:]] == [kept, kept]
    elif winner == "recovery_before_feed":
        assert spans == [[(1, 4), (6, 7)]] * 2
        assert not rows[0]["source"].get("ended") and rows[1]["source"]["ended"] is True
        assert rows[1]["parts"][-1]["final"] is True  # Feed adds final journal coverage; the reader joins by seq
    else:
        assert spans == [[(1, 4), (6, 7)]]
        assert bool(rows[0]["source"].get("ended")) == (winner == "feed_whole")


def _produce(bus, accepted, release, phase):
    bus.put({"type": "main_llm_call_state", "task_id": "spawned", "phase": phase,
             "task_attempt": 2, "llm_call_id": "call", "execution_id": "exec",
             "round_id": "exec:1", "call_attempt": 1})
    accepted.set()
    release.wait(30)


def _fresh_bus(tmp_path, monkeypatch):
    from supervisor import workers

    ctx = multiprocessing.get_context("spawn")
    for key, value in (("DRIVE_ROOT", tmp_path), ("_CTX", ctx), ("_EVENT_Q", None),
                       ("_EVENT_Q_MANAGER", None), ("_EVENT_Q_GENERATION", ""),
                       ("_EVENT_Q_SHUTDOWN", False)):
        monkeypatch.setattr(workers, key, value)
    return workers, ctx, workers.get_event_q()


def _stopped_rows(tmp_path):
    rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row.get("type") == "event_queue_generation_stopped"]


def test_original_manager_survives_killed_producer_and_accepts_replacement(tmp_path, monkeypatch):
    """The bus is whole or it is over (ARCHITECTURE §5): a killed PRODUCER leaves the bus, which keeps
    serving (quiet); the MANAGER's own death is read on the cached return as a waitpid fact (``EventBusLost``
    with its exit code), so nothing is handed a dead proxy and nothing respawns onto a dead bus."""
    workers, ctx, bus = _fresh_bus(tmp_path, monkeypatch)
    manager, generation = workers._EVENT_Q_MANAGER, workers.event_queue_generation()
    children = []
    try:
        for phase in ("started", "finished"):
            accepted, release = ctx.Event(), ctx.Event()
            child = ctx.Process(target=_produce, args=(bus, accepted, release, phase), daemon=True)
            children.append(child)
            child.start()
            assert accepted.wait(15), "spawned producer never reached the existing bus"
            assert pending_idle_observations(bus) == {"spawned"}
            child.kill()
            child.join(10)
            assert not child.is_alive() and child.exitcode != 0
            assert workers.get_event_q() is bus
            assert workers.event_queue_generation() == generation
            assert bus.get(timeout=3)["phase"] == phase
            assert pending_idle_observations(bus) == set()
        with pytest.raises(Exception):  # serialization fails before manager Queue.put
            bus.put({"type": "llm_usage", "task_id": "not-accepted", "value": lambda: None})
        assert pending_idle_observations(bus) == set()
        assert workers.event_bus_exitcode() is None and workers.get_event_q() is bus  # alive: the cached return
        manager._process.kill()  # the manager itself, by handle: the 05.11 pattern kill
        manager._process.join(10)
        with pytest.raises(workers.EventBusLost) as lost:
            workers.get_event_q()
        assert lost.value.exitcode == manager._process.exitcode and lost.value.exitcode not in (None, 0)
        assert workers.event_bus_exitcode() == lost.value.exitcode and isinstance(lost.value, RuntimeError)
        with pytest.raises(workers.EventBusLost):
            workers.get_event_q(create=False)  # a producer without an endpoint is refused the same way
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
                child.join(10)
        workers.shutdown_event_q()
        assert not manager._process.is_alive()
    assert pending_idle_observations(bus) is None
    stopped = _stopped_rows(tmp_path)
    assert stopped[-1]["exitcode_before_shutdown"] == lost.value.exitcode and stopped[-1]["killed"] is False


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM semantics are POSIX; TerminateProcess cannot be ignored")
def test_the_manager_ignores_the_groups_sigterm_and_shutdown_ends_it_even_when_the_rpc_fails(tmp_path, monkeypatch):
    """The SIGTERM-immune bus (ARCHITECTURE §5): a SIGTERM aimed at the server's group (the launcher's group stop, #1142)
    leaves the bus alive and serving, so ``get_event_q`` keeps answering and a put still lands (quiet);
    ``shutdown_event_q`` ends the manager even when the RPC ``shutdown()`` fails (kill + join: the fire direction, no
    orphan bus), and journals that the manager was alive when the teardown reached it."""
    workers, _ctx, bus = _fresh_bus(tmp_path, monkeypatch)
    manager = workers._EVENT_Q_MANAGER
    try:
        os.kill(manager._process.pid, signal.SIGTERM)
        time.sleep(0.5)
        assert manager._process.is_alive() and workers.get_event_q() is bus and workers.event_bus_exitcode() is None
        bus.put({"type": "task_heartbeat", "task_id": "t"})
        assert bus.get(timeout=5)["task_id"] == "t"
        monkeypatch.setattr(manager, "shutdown", lambda: (_ for _ in ()).throw(RuntimeError("rpc refused")))
    finally:
        workers.shutdown_event_q()
    assert not manager._process.is_alive() and manager._process.exitcode == -signal.SIGKILL
    stopped = _stopped_rows(tmp_path)
    assert stopped[-1]["exitcode_before_shutdown"] is None and stopped[-1]["killed"] is True
    with pytest.raises(RuntimeError):
        workers.get_event_q()  # shut down: nothing creates a second bus in this process


def test_a_real_attempt_stopped_after_its_start_is_ended_before_the_next_bus_starts(tmp_path, monkeypatch):
    """The one new process behaviour of the boot's head start (#3376): a Stop seen just after a REAL manager started
    kills it before its queue is published; the next ordinary creating call ends that manager first (journaled with no
    generation), then starts the one bus, which serves; the teardown ends that. Both are gone by their own exit codes."""
    from supervisor import workers

    for key, value in (("DRIVE_ROOT", tmp_path), ("_EVENT_Q", None), ("_EVENT_Q_MANAGER", None),
                       ("_EVENT_Q_GENERATION", ""), ("_EVENT_Q_SHUTDOWN", False)):
        monkeypatch.setattr(workers, key, value)
    checks = []

    def stop_requested():  # clear before the manager starts, set once its process exists (the Panic/Stop latch)
        checks.append(len(checks))
        return len(checks) > 1

    with pytest.raises(RuntimeError, match="preparation stopped"):
        workers.get_event_q(drive_root=tmp_path, stop_requested=stop_requested)
    first, second = workers._EVENT_Q_MANAGER, None
    try:
        assert first is not None and first._process.pid and checks == [0, 1]
        assert workers._EVENT_Q is None and workers._EVENT_Q_GENERATION == "", "nothing was published"
        first._process.join(10)  # killed by its handle at the Stop; joined here so the journal row is exact
        assert first._process.exitcode not in (None, 0)
        bus = workers.get_event_q(drive_root=tmp_path)
        second, generation = workers._EVENT_Q_MANAGER, workers._EVENT_Q_GENERATION
        assert second is not first and second._process.is_alive() and generation
        bus.put({"type": "task_heartbeat", "task_id": "after-the-stopped-attempt"})
        assert bus.get(timeout=5)["task_id"] == "after-the-stopped-attempt"
    finally:
        workers.shutdown_event_q()
    assert first._process.exitcode not in (None, 0) and second is not None and second._process.exitcode is not None
    rows = [json.loads(line) for line in (tmp_path / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["generation"] for row in rows if row.get("type") == "event_queue_generation_started"] == [generation]
    stopped = _stopped_rows(tmp_path)
    assert [row["generation"] for row in stopped] == ["", generation], stopped
    assert stopped[0]["exitcode_before_shutdown"] == first._process.exitcode and stopped[0]["killed"] is False
    assert stopped[1]["exitcode_before_shutdown"] is None, "the bus was alive when the teardown reached it"
