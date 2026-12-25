"""Update facts survive generations and reach both consumers without host speech."""
import asyncio
import builtins
import concurrent.futures
import datetime
import io
import itertools
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest

from ouroboros import config, context, server_process, update_generation_facts as facts
from ouroboros.gateway import control, update_progress as progress
from ouroboros.utils import atomic_write_json
from tests.test_update_progress import (isolated_progress, _boot, _next_server,  # noqa: F401
                                        _restart_requested_attempt, _seen)


def _iso(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc).isoformat()


def _receipt(task_id: str, handler: float, *, owner: float | None = None, at: float = 1_790_000_000.0, **extra) -> dict:
    """A dispatched owner turn's receipt with the fields this fact reads (``TurnExecution.receipt``)."""
    row = {"type": "direct_turn", "task_id": task_id, "execution_id": f"turn_{task_id}", "dispatch": "engine_dispatch_observed",
           "handler_wait_sec": handler, "dispatched_at": _iso(at), **extra}
    if owner is not None:
        row.update(accepted_at=_iso(at - owner), wait_before_entry_sec=round(owner - handler, 3), owner_wait_sec=owner)
    return row


def _dispatch_frame(execution, *, observed: bool = True, generation: str = "") -> dict:
    """The frame of the execution's first dispatch as its turn's queue hands it on, the receipt riding it:
    an observed send, or the end of a call its route never observes (dispatched at the call's start)."""
    from supervisor.log_addressing import TurnEventQueue

    frames: queue.Queue = queue.Queue()
    turn = TurnEventQueue(frames, execution.task_id, 1, on_frame=execution.observe, phase_generation=generation)
    call = {"type": "main_llm_call_state", "task_id": execution.task_id, "task_attempt": 1, "llm_call_id": "call-1",
            "execution_id": "execution-1", "round_id": "round-1", "call_attempt": 1}
    turn.put({**call, "phase": "started"})
    turn.put({**call, "phase": "observed", "model_activity": {"phase": "awaiting_response"},
              "dispatch_evidence": "started"} if observed
             else {**call, "phase": "finished"})
    frames.get_nowait()
    return frames.get_nowait()


@pytest.fixture(autouse=True)
def samples(monkeypatch):
    monkeypatch.setattr(facts, "_duties", {})
    monkeypatch.setattr(facts, "_direct", None)
    monkeypatch.setattr(facts, "_pending", False)
    monkeypatch.setattr(facts, "_retry_at", None)
    monkeypatch.setattr(facts, "_cpu_sample", None)
    monkeypatch.setattr(facts, "_rss", lambda: (512 * 1024 * 1024, "current"))
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: "a" * 40)


def test_the_first_dispatch_is_published_by_the_projection_duty_never_the_turn_or_loop(isolated_progress, monkeypatch, tmp_path):  # noqa: F811
    """A message accepted long before its turn's thread entered (a boot wait), then dispatched at once: the turn's
    own thread observes nothing, the loop records its receipt (journal) and only notes it in memory, and the
    display-projection duty publishes both waits apart, each for what it is."""
    from ouroboros import display_projections
    from supervisor import active_activity, events
    from supervisor.active_activity import TurnExecution
    from supervisor.log_addressing import TurnEventQueue

    _restart_requested_attempt()
    _next_server(isolated_progress, monkeypatch)
    _boot(monkeypatch, _seen("applied"))
    clock = [101.0]
    monkeypatch.setattr(active_activity, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    entered = 1_790_000_000.0
    execution = TurnExecution(chat_id=1, task_id="owner", owner_turn=True, entered_at=entered,
                              marks=[("accepted", 100.0)], accepted_at=_iso(entered - 40.0))
    frames = queue.Queue()
    turn = TurnEventQueue(frames, "owner", 1, on_frame=execution.observe)
    frame = {"type": "main_llm_call_state", "task_id": "owner", "phase": "started", "task_attempt": 1,
             "llm_call_id": "call-1", "execution_id": "execution-1", "round_id": "round-1", "call_attempt": 1}
    # Time the first observation of engine dispatch, not the start of the call.
    sent = {**frame, "phase": "observed", "model_activity": {"phase": "awaiting_response"}, "dispatch_evidence": "started"}
    calls = []

    def watch(owner, name):
        original = getattr(owner, name)

        def observed(*args, **kwargs):
            calls.append((name, threading.get_ident()))
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, observed)

    for owner, name in ((builtins, "open"), (io, "open"), (os, "open"),
                        (progress, "_read_saved"), (facts, "sample"), (progress, "_store")):
        watch(owner, name)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as producer:
        producer.submit(turn.put, frame).result()
        assert execution.phase == "requested"
        # The supervisor handles the start frame before any send: nothing is pending, nothing is read.
        events._handle_main_llm_call_state(frames.get_nowait(), SimpleNamespace(RUNNING={}))
        clock[0] = 102.5
        producer.submit(turn.put, sent).result()
    assert execution.phase == "dispatched"
    assert calls == [], "the turn observer must not read state, sample or write before model dispatch"
    # A carrier's memory never reaches the server's duty: only the server's record of the receipt is the fact.
    assert facts._direct is None and not facts.pending()
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]["direct_message_first_dispatch"] is None

    # The send frame carries the turn's receipt, which the loop writes to the journal (its own opens) and notes
    # in memory, never publishing it: that waits for the display-projection duty, which needs no live registry
    # entry (the turn may have ended: no RUNNING row or registry entry handles this frame).
    sent_frame = frames.get_nowait()
    receipt = sent_frame["direct_turn"]
    assert receipt["execution_id"] == execution.execution_id
    monkeypatch.setattr("supervisor.active_activity._DIRECT_TURNS", deque(maxlen=100))
    events._handle_main_llm_call_state(sent_frame, SimpleNamespace(RUNNING={}, DRIVE_ROOT=tmp_path))
    assert [call for call in calls if call[0] != "open"] == [], "the loop reads, samples or writes no update fact"
    assert facts.pending()
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]["direct_message_first_dispatch"] is None
    calls.clear()
    duty = threading.Thread(target=display_projections.project, args=(None,), name=display_projections.DUTY_NAME)
    duty.start()
    duty.join(10)
    after = isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]["direct_message_first_dispatch"]
    assert after == {"task_id": "owner", "attempt_id": execution.execution_id, "dispatch": "engine_dispatch_observed",
                     "dispatched_at": receipt["dispatched_at"], "seconds": receipt["handler_wait_sec"],
                     "owner_wait_sec": receipt["owner_wait_sec"]}
    # The owner waited the forty seconds before the turn's entry too; the handler's own wait stays its own.
    assert (after["owner_wait_sec"], after["seconds"]) == (42.5, 2.5)
    assert after["owner_wait_sec"] == pytest.approx(receipt["wait_before_entry_sec"] + after["seconds"], abs=2e-3)
    assert facts.first_call_words(after) == "42.5 s from acceptance (handler 2.5 s, to observed engine dispatch start)"
    assert [call for call in calls if call[0] != "open"] == [(name, duty.ident) for name in ("_read_saved", "sample", "_store")]
    assert not facts.pending()
    calls.clear()
    # The same frame handled again, a repeat and another round carry no new first-dispatch fact: the next pass
    # does no persistence work.
    events._handle_main_llm_call_state(sent_frame, SimpleNamespace(RUNNING={}, DRIVE_ROOT=tmp_path))
    events._handle_main_llm_call_state(frame, SimpleNamespace(RUNNING={}))
    turn.put({**frame, "round_id": "round-2", "llm_call_id": "call-2"})
    events._handle_main_llm_call_state(frames.get_nowait(), SimpleNamespace(RUNNING={}))
    assert not facts.pending()
    display_projections.project(None)
    assert calls == []


@pytest.mark.parametrize("carrier", ["worker", "inline"])
def test_the_shared_worker_body_publishes_first_owner_dispatch_for_both_carriers(isolated_progress, monkeypatch, tmp_path, carrier):  # noqa: F811
    """Drive the real task endpoint and carrier hooks; replace only the model body and unrelated intake."""
    from ouroboros import display_projections
    from supervisor import active_activity, events, log_addressing, worker_chat_lane, worker_process
    from supervisor.conversation_lane import PREPARE_KEY

    _restart_requested_attempt()
    _next_server(isolated_progress, monkeypatch)
    _boot(monkeypatch, _seen("applied"))
    registry = active_activity.DirectActivityRegistry()
    monkeypatch.setattr(active_activity, "_DIRECT_ACTIVITY_REGISTRY", registry)
    monkeypatch.setattr(active_activity, "_DIRECT_TURNS", deque(maxlen=active_activity.DIRECT_TURNS_KEPT))
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    monkeypatch.setattr(worker_chat_lane, "open_owner_intake", lambda *_: None)
    monkeypatch.setattr(worker_process, "_drain_dialogue_retry", lambda: None)
    task_id, actor = "owner-carried", SimpleNamespace()
    accepted = _iso(time.time() - 40)
    task = {"id": task_id, "chat_id": 1, "_is_direct_chat": True, "_attempt": 1, "_phase_generation": "gen",
            "_execution_owner": {"lane": "conversation", "executor": "inline_degraded" if carrier == "inline" else "worker"},
            "origin_message_ref": {"ts": accepted}, PREPARE_KEY: {"reply_expected": True}}
    if carrier == "inline":
        entry = registry.register(task_id, 1, reply_expected=True, origin_message_ref=task["origin_message_ref"])

    def model_frames(_runner, _task, _root, endpoint, *_):
        call = {"type": "main_llm_call_state", "task_id": task_id, "task_attempt": 1, "call_attempt": 1,
                "llm_call_id": "call", "execution_id": "call-execution", "round_id": "round"}
        for phase in ("started", "observed", "finished"):
            endpoint.put({**call, "phase": phase, **({"model_activity": {"phase": "awaiting_response"},
                          "dispatch_evidence": "started"} if phase == "observed" else {})})
        return []

    monkeypatch.setattr(worker_process, "_run_task_body", model_frames)
    meta, frames = {"attempt": 1, "task": task, "phase_generation": "gen"}, queue.Queue()
    worker_process.run_worker_task(actor, task, wid=2, out_q=frames, repo_dir=str(tmp_path), drive_root=str(tmp_path))
    seen, phases = [], []
    while not frames.empty():
        frame = frames.get_nowait()
        if frame["type"] == "direct_turn_phase":
            phases.append(frame["execution_id"])
            meta["turn_execution"] = frame["execution_id"]
        if frame["type"] == "main_llm_call_state":
            if "direct_turn" in frame:
                seen.append(frame["direct_turn"])
            events._handle_main_llm_call_state(frame, SimpleNamespace(RUNNING={task_id: meta}, DRIVE_ROOT=tmp_path))
    [receipt] = seen
    assert receipt["phase_generation"] == "gen"
    assert set(phases) == {receipt["execution_id"]}
    if carrier == "inline":
        assert receipt["execution_id"] == entry.execution.execution_id
    display_projections.project(None)
    after = isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]["direct_message_first_dispatch"]
    assert (after["task_id"], after["dispatch"], after["attempt_id"]) == (task_id, "engine_dispatch_observed", receipt["execution_id"])
    assert after["owner_wait_sec"] == pytest.approx(receipt["wait_before_entry_sec"] + after["seconds"], abs=2e-3)


def test_resumed_missing_invalid_late_and_repeated_receipts_keep_their_words(monkeypatch, tmp_path):
    """Through the events consumer, each turn gone before its frame is handled: a resumed turn and one whose
    acceptance stamp is missing or later than its entry name no wait from acceptance, never a zero; a frame
    handled late never replaces a newer dispatch (their wall-clock stamps decide, never monotonic ones from
    different processes); a repeated frame records nothing; a receipt the journal could not take still counts
    once; a call its route never observes says the dispatch is its start."""
    from supervisor import active_activity, events
    from supervisor.active_activity import TurnExecution

    monkeypatch.setattr(active_activity, "_DIRECT_TURNS", deque(maxlen=active_activity.DIRECT_TURNS_KEPT))
    monkeypatch.setattr("supervisor.state.append_jsonl", lambda *a, **k: False)  # the journal is unavailable
    ctx = SimpleNamespace(RUNNING={}, PENDING=[], DRIVE_ROOT=tmp_path)
    now = time.time()

    def frame(task_id, entered, accepted="", **fields):
        execution = TurnExecution(chat_id=1, task_id=task_id, owner_turn=True, entered_at=now - entered,
                                  accepted_at=_iso(now - accepted) if accepted else "", **fields)
        return _dispatch_frame(execution)

    early = frame("early", 100, accepted=160)
    resumed = frame("resumed", 50, accepted=3600, resumed="owner_wait")
    events._handle_main_llm_call_state(resumed, ctx)
    held = facts.sample()["direct_message_first_dispatch"]
    assert (held["task_id"], held["owner_wait_sec"], held["resumed"]) == ("resumed", None, "owner_wait")
    assert held["seconds"] == resumed["direct_turn"]["handler_wait_sec"] and facts.pending()
    assert facts.first_call_words(held) == (
        f"resumed, no wait from acceptance (handler {held['seconds']:.1f} s, to observed engine dispatch start)")
    # The earlier turn's frame, handled late and twice, holds an older dispatch: it replaces nothing.
    events._handle_main_llm_call_state(early, ctx)
    events._handle_main_llm_call_state(early, ctx)
    assert facts.sample()["direct_message_first_dispatch"] == held
    assert [row["task_id"] for row in active_activity.direct_turns()] == ["resumed", "early"]
    assert {row["journal"] for row in active_activity.direct_turns()} == {"not_written"}
    for task_id, entered, accepted in (("missing", 40, 0), ("after-entry", 30, 20), ("under-ms", 22, 21.9999)):
        sent = frame(task_id, entered, accepted=accepted)
        receipt = sent["direct_turn"]
        assert not {"accepted_at", "owner_wait_sec", "wait_before_entry_sec"}.intersection(receipt)
        events._handle_main_llm_call_state(sent, ctx)
        held = facts.sample()["direct_message_first_dispatch"]
        assert (held["task_id"], held["owner_wait_sec"]) == (task_id, None) and "resumed" not in held
        assert facts.first_call_words(held) == (
            f"acceptance unknown (handler {held['seconds']:.1f} s, to observed engine dispatch start)")
    unobserved = _dispatch_frame(TurnExecution(chat_id=1, task_id="quiet-route", owner_turn=True, entered_at=now - 20,
                                               accepted_at=_iso(now - 25)), observed=False)
    events._handle_main_llm_call_state(unobserved, ctx)
    held = facts.sample()["direct_message_first_dispatch"]
    assert (held["task_id"], held["dispatch"]) == ("quiet-route", "unobserved_call_start")
    assert held["owner_wait_sec"] == pytest.approx(5.0 + held["seconds"], abs=2e-3)
    assert facts.first_call_words(held) == (
        f"{held['owner_wait_sec']:.1f} s from acceptance (handler {held['seconds']:.1f} s, call start: send unobserved)")


def test_the_first_answered_direct_api_call_keeps_its_start_despite_an_empty_reply_and_retry(tmp_path, monkeypatch):
    from ouroboros import loop_llm_call
    from supervisor import active_activity, events
    from supervisor.log_addressing import TurnEventQueue
    from tests.test_output_exhaustion import MESSAGES, OK_RESPONSE, _ScriptedLLM

    clock, entered = [101.25], 1_790_000_000.0
    monkeypatch.setattr(active_activity, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time))
    monkeypatch.setattr(active_activity, "_DIRECT_TURNS", deque(maxlen=100))

    def backoff(*_args, **_kwargs):
        clock[0] = 119.0
        return True

    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", backoff)
    execution = active_activity.TurnExecution(chat_id=1, task_id="owner", owner_turn=True,
                                              entered_at=entered, accepted_at=_iso(entered - 40), marks=[("accepted", 100.0)])
    frames = queue.Queue()
    turn = TurnEventQueue(frames, "owner", 1, on_frame=execution.observe)
    model = _ScriptedLLM(({"role": "assistant", "content": ""}, {"response_finish_reason": "stop"}), OK_RESPONSE)
    msg, _cost = loop_llm_call.call_llm_with_retry(model, MESSAGES, "openai/gpt-5.5", None, "high", 3,
                                                  tmp_path / "logs", "owner", 1, turn, {}, "task", task_attempt=1)
    assert msg == OK_RESPONSE[0] and model.calls == 2
    ctx = SimpleNamespace(RUNNING={}, PENDING=[], DRIVE_ROOT=tmp_path)
    carriers = []
    while not frames.empty():
        frame = frames.get_nowait()
        if frame["type"] == "main_llm_call_state":
            if "direct_turn" in frame:
                carriers.append(frame)
            events._handle_main_llm_call_state(frame, ctx)
    [answered] = carriers
    assert answered["phase"] == "failed" and "processing_last" in answered and answered["processing_last"] is None
    assert facts.sample()["direct_message_first_dispatch"] == {
        "task_id": "owner", "attempt_id": execution.execution_id, "dispatch": "unobserved_call_start",
        "dispatched_at": _iso(entered + 1.25), "seconds": 1.25, "owner_wait_sec": 41.25,
    }


def test_legacy_inverted_acceptance_does_not_shorten_the_vitals_wait():
    from ouroboros.context_runtime_facts import _owner_turn

    row = {"ts": _iso(100.0), "chat_id": 1, "entered_at": _iso(90.0), "accepted_at": _iso(90.0001),
           "dispatch": "unobserved_call_start", "owner_wait_sec": 10.0, "handler_wait_sec": 10.0}
    assert "waited 10.0 s from entry (acceptance stamp unknown)" in _owner_turn(row, {}, "1970-01-01")


def test_a_stale_or_unbound_receipt_is_journalled_but_lends_the_facts_nothing(monkeypatch, tmp_path):
    """The reachable stale frame: a Resume handed the pooled turn to a new execution under the same attempt (its
    RUNNING row's ``turn_execution``, claimed by that execution's first phase frame), and the earlier execution's
    first-dispatch frame is handled late. Its receipt is journalled as before, yet the after-update facts take
    nothing from it, nor from a frame of an older attempt, a receipt naming another task or one whose basis its
    frame's phase does not prove. The row's own execution's frame counts; the frame's call ``execution_id`` is
    never taken for the turn's."""
    from supervisor import active_activity, events
    from supervisor.active_activity import TurnExecution

    monkeypatch.setattr(active_activity, "_DIRECT_TURNS", deque(maxlen=active_activity.DIRECT_TURNS_KEPT))
    now = time.time()

    def execution(entered):
        return TurnExecution(chat_id=1, task_id="pooled", owner_turn=True, entered_at=now - entered,
                             accepted_at=_iso(now - entered - 5))

    earlier, resumed, older_attempt, own = execution(90), execution(70), execution(50), execution(10)
    row = {"attempt": 1, "turn_execution": resumed.execution_id, "task": {"id": "pooled", "_attempt": 1}}
    ctx = SimpleNamespace(RUNNING={"pooled": row}, PENDING=[], DRIVE_ROOT=tmp_path)
    late = _dispatch_frame(earlier)
    assert late["execution_id"] == "execution-1" != late["direct_turn"]["execution_id"] == earlier.execution_id
    events._handle_main_llm_call_state(late, ctx)
    ctx.RUNNING["pooled"] = {"attempt": 2, "task": {"id": "pooled", "_attempt": 2}}  # a retry took the task
    events._handle_main_llm_call_state(_dispatch_frame(older_attempt), ctx)
    other_task = _dispatch_frame(execution(40))
    other_task["direct_turn"]["task_id"] = "another-task"
    unproved = _dispatch_frame(execution(30))
    unproved["phase"] = "finished"  # an observed send's receipt on a frame that proves only a call's end
    gone = SimpleNamespace(RUNNING={}, PENDING=[], DRIVE_ROOT=tmp_path)
    for frame in (other_task, unproved):
        events._handle_main_llm_call_state(frame, gone)
    assert facts._direct is None and not facts.pending(), "no stale or unbound receipt lends an observation"
    assert len(active_activity.direct_turns()) == 4, "each receipt is still journalled once"
    ctx.RUNNING["pooled"] = {"attempt": 1, "turn_execution": own.execution_id, "task": {"id": "pooled"}}
    sent = _dispatch_frame(own)
    events._handle_main_llm_call_state(sent, ctx)
    held = facts.sample()["direct_message_first_dispatch"]
    assert (held["attempt_id"], held["seconds"]) == (own.execution_id, sent["direct_turn"]["handler_wait_sec"])
    assert held["owner_wait_sec"] == pytest.approx(5.0 + held["seconds"], abs=2e-3) and facts.pending()


def test_same_attempt_resume_rejects_old_receipts_before_binding_the_new_turn(monkeypatch, tmp_path):
    """Resume reused the attempt; its new generation, not a first phase that has yet to arrive, fences the receipt."""
    from supervisor import active_activity, events

    monkeypatch.setattr(active_activity, "_DIRECT_TURNS", deque(maxlen=100))
    meta = {"attempt": 1, "task": {"id": "pooled"}, "phase_generation": "new"}
    ctx = SimpleNamespace(RUNNING={"pooled": meta}, DRIVE_ROOT=tmp_path)
    old, missing, current = [active_activity.TurnExecution(chat_id=1, task_id="pooled", owner_turn=True) for _ in range(3)]
    for frame in (_dispatch_frame(old, generation="old"), _dispatch_frame(missing)):
        events._handle_main_llm_call_state(frame, ctx)
    assert "turn_execution" not in meta and facts._direct is None and not facts.pending()
    assert [row["execution_id"] for row in active_activity.direct_turns()] == [old.execution_id, missing.execution_id]
    frame = _dispatch_frame(current, generation="new")
    events._handle_main_llm_call_state(frame, ctx)
    assert facts._direct["attempt_id"] == current.execution_id and facts.pending()


def test_update_records_before_and_after_and_events_update_only_its_generation(isolated_progress, monkeypatch):  # noqa: F811
    # Each sample's monotonic read advances by one second, so the CPU interval is never the zero
    # that two fast reads of a coarse clock (Windows) give; the CPU time itself stays real.
    ticks = itertools.count(1.0)
    monkeypatch.setattr(facts, "time", SimpleNamespace(monotonic=lambda: next(ticks), process_time=time.process_time))
    facts.observe_duty_overrun("reconcile")
    facts.observe_direct_turn(_receipt("before", 2.0, owner=9.5))
    _restart_requested_attempt()
    before = isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["before"]
    assert before["rss_bytes"] == 512 * 1024 * 1024 and before["cpu_seconds"] >= 0
    assert before["duty_overruns"] == {"reconcile": 1}
    assert before["direct_message_first_dispatch"]["seconds"] == 2
    assert before["direct_message_first_dispatch"]["owner_wait_sec"] == 9.5
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"] is None
    _next_server(isolated_progress, monkeypatch)
    monkeypatch.setattr(facts, "_duties", {})
    monkeypatch.setattr(facts, "_direct", None)
    view = _boot(monkeypatch, _seen("applied"))
    assert view["generation_facts"]["before"] == before
    assert view["generation_facts"]["after"]["source_sha"] == "c" * 40
    assert view["generation_facts"]["after"]["direct_message_first_dispatch"] is None
    facts.observe_direct_turn(_receipt("after", 33.0))  # no canonical acceptance known: owner wait None
    facts.observe_duty_overrun("custody")
    facts.publish_pending()  # the display-projection duty's step: both observations in one publication
    after = isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]
    assert after["direct_message_first_dispatch"]["seconds"] == 33
    assert after["direct_message_first_dispatch"]["task_id"] == "after"
    assert after["direct_message_first_dispatch"]["owner_wait_sec"] is None
    assert after["duty_overruns"] == {"custody": 1}
    assert isinstance(after["cpu_percent"], float)
    # A later ordinary restart cannot relabel the prior generation's evidence.
    _next_server(isolated_progress, monkeypatch, generation="server-c")
    facts.observe_direct_turn(_receipt("other-generation", 1.0, at=1_790_000_100.0))
    facts.publish_pending()
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"] == after
    # One attempt, no growing sample history: admission replaces it.
    progress.begin(base_sha="c" * 40, target_sha="d" * 40)
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"] is None
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["before"]["generation"] == "server-c"


def test_an_observation_made_during_a_publication_is_published_by_the_next_pass(isolated_progress, monkeypatch):  # noqa: F811
    """The display-projection duty coalesces: one publication carries every observation made before it, one
    made while it writes stays pending for the next pass, and a pass with nothing newer reads nothing."""
    _restart_requested_attempt()
    _next_server(isolated_progress, monkeypatch)
    _boot(monkeypatch, _seen("applied"))
    real_store, reads = progress._store, []

    def store(mutate):
        facts.observe_duty_overrun("late")  # found by the watchdog while this publication writes
        monkeypatch.setattr(progress, "_store", real_store)
        return real_store(mutate)

    monkeypatch.setattr(progress, "_store", store)
    facts.observe_duty_overrun("custody")
    facts.observe_duty_overrun("custody")
    facts.publish_pending()
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]["duty_overruns"] == {"custody": 2}
    assert facts.pending()
    facts.publish_pending()
    after = isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]
    assert after["duty_overruns"] == {"custody": 2, "late": 1} and not facts.pending()
    real_read = progress._read_saved
    monkeypatch.setattr(progress, "_read_saved", lambda: reads.append(1) or real_read())
    facts.publish_pending()
    assert reads == []


@pytest.mark.parametrize("recovers", [True, False])
def test_one_failed_after_sample_gets_one_retry_without_another_observation(isolated_progress, monkeypatch, recovers):  # noqa: F811
    _restart_requested_attempt()
    _next_server(isolated_progress, monkeypatch)
    _boot(monkeypatch, _seen("applied"))
    now = 100.0
    monkeypatch.setattr(facts, "time", SimpleNamespace(monotonic=lambda: now, process_time=time.process_time))
    real_store, writes = progress._store, []

    def store(mutate):
        writes.append(now)
        if len(writes) == 1 or not recovers:
            raise TimeoutError("state lock held")
        return real_store(mutate)

    monkeypatch.setattr(progress, "_store", store)
    facts.observe_direct_turn(_receipt("retained", 3.0))
    facts.publish_pending()
    assert not facts.pending()
    facts.publish_pending()
    assert writes == [100.0]  # an unrelated pass or the drain cannot spin on this write
    now += facts.BUDGET_PROJECTION_RETRY_SEC
    assert facts.pending()
    facts.publish_pending()
    after = isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"]["direct_message_first_dispatch"]
    assert (after is not None) is recovers
    if recovers:
        assert (after["task_id"], after["seconds"]) == ("retained", 3.0)
    now += 100.0
    assert not facts.pending() and len(writes) == 2


@pytest.mark.parametrize("outcome,bootstrap", [("not_applied", True), ("rolled_back", True), ("applied", False)])
def test_refusal_or_unconfirmed_boot_does_not_claim_an_after_sample(isolated_progress, monkeypatch, outcome, bootstrap):  # noqa: F811
    _restart_requested_attempt()
    _next_server(isolated_progress, monkeypatch)
    _boot(monkeypatch, _seen(outcome), bootstrap_ok=bootstrap)
    facts.observe_direct_turn(_receipt("unconfirmed", 1.0, owner=2.0))
    facts.publish_pending()
    assert isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["after"] is None


def test_record_reaches_panel_api_and_real_context_builder_without_chat(isolated_progress, tmp_path, monkeypatch):  # noqa: F811
    from supervisor import git_ops, message_bus
    monkeypatch.setattr(message_bus, "send_with_budget", lambda *a, **k: pytest.fail("host must not speak"))
    _restart_requested_attempt()
    _next_server(isolated_progress, monkeypatch)
    _boot(monkeypatch, _seen("applied"))
    facts.observe_direct_turn(_receipt("visible-task", 3.0, owner=12.5))
    facts.publish_pending()
    # A before sample written before the server recorded receipts: its seconds are the handler's (monotonic
    # stamps of one process), and nothing in it ever was a wait from acceptance.
    isolated_progress.saved[progress.STATE_KEY]["generation_facts"]["before"]["direct_message_first_dispatch"] = {
        "task_id": "old-task", "attempt_id": "turn_5a1d2c3b4e5f", "accepted_at": 90411.25, "dispatched_at": 90413.75,
        "seconds": 2.5}
    state_file = tmp_path / "state" / "state.json"
    atomic_write_json(state_file, isolated_progress.saved)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda **k: {"current_sha": "c" * 40, "latest_sha": ""})
    monkeypatch.setattr(context, "get_git_info", lambda _: ("local", "c" * 40))
    expected = facts.projection(drive_root=tmp_path)
    assert expected["after"]["direct_message_first_dispatch"]["task_id"] == "visible-task"
    panel = json.loads(asyncio.run(control.api_update_status(None)).body)
    assert panel["after_update"] == expected
    env = SimpleNamespace(repo_dir=tmp_path / "repo", drive_root=tmp_path,
                          repo_path=lambda path: tmp_path / "repo" / path,
                          drive_path=lambda path: tmp_path / path)
    before = state_file.read_bytes()
    text = context.build_runtime_section(env, {"id": "reader", "type": "task"})
    for rendered in (text, text.operative_view):
        assert isinstance(rendered, str)
        runtime, _ = json.JSONDecoder().raw_decode(rendered.split("\n\n", 1)[1])
        # The mind reads the samples once, as the body fact's last update; the Runtime copy of the
        # update projection no longer repeats them (the panel keeps its own reader above).
        assert "after_update" not in runtime["official_update"]
        assert runtime["vitals"]["last_update"] == (
            "applied " + "b" * 12 + ": first model call before handler 2.5 s → after 12.5 s from acceptance"
            " (handler 3.0 s, to observed engine dispatch start); rss 512 → 512 MiB; record state/state.json managed_update_attempt")
        assert "cpu" not in runtime["vitals"]["last_update"]  # a share over a sub-second interval is noise, not a fact
    assert state_file.read_bytes() == before  # passive readers never resample/write


@pytest.mark.parametrize("held", [False, True])
def test_the_last_update_says_why_it_did_not_land_and_asks_a_restart_of_its_own_server_only(
        isolated_progress, tmp_path, monkeypatch, held):  # noqa: F811
    """The mind that asked for the update may be the one its stop interrupted: its next start reads the refusal's
    reason and what blocked it (#5710). The restart belongs to the server that still holds the work."""
    from starlette.responses import JSONResponse

    from ouroboros.context_runtime_facts import _last_update

    blocker = "custody_service:4242 (service:web): did not end"
    progress.begin(base_sha="a" * 40, target_sha="b" * 40)
    progress._finish(JSONResponse({"error": "Nothing was applied.", "reason": "update_writer_fence_blocked",
                                   "blockers": [blocker], "restart_required": held}, status_code=409), None)
    atomic_write_json(tmp_path / "state" / "state.json", isolated_progress.saved)
    why = f"not_applied {'b' * 12} (update_writer_fence_blocked; {blocker}"
    assert _last_update(tmp_path).startswith(why + ("; needs a restart): " if held else "): "))
    _next_server(isolated_progress, monkeypatch)
    assert _last_update(tmp_path).startswith(why + "): ")
    # One line of the runtime facts, whatever an error said and however many processes were left.
    record = isolated_progress.saved[progress.STATE_KEY]
    record.update(reason="", error="Git refused:\n  index.lock", blockers=[f"worker:{n}\n" for n in range(7)])
    atomic_write_json(tmp_path / "state" / "state.json", isolated_progress.saved)
    assert _last_update(tmp_path).startswith(
        f"not_applied {'b' * 12} (Git refused: index.lock; worker:0; worker:1; worker:2; worker:3; worker:4; 2 more): ")


def test_unknown_rss_and_unobserved_dispatch_are_not_zero(monkeypatch):
    monkeypatch.setattr(facts, "_rss", lambda: (None, "unobserved"))
    monkeypatch.setattr(facts, "_duties", None)
    row = facts.sample()
    assert row["rss_bytes"] is None and row["direct_message_first_dispatch"] is None
    assert row["duty_overruns"] is None
    assert row["cpu_percent"] is None
    # Only a genuine dispatched owner receipt counts: no dispatch, an unknown basis, no task or execution, a
    # negative or non-numeric handler wait, or a dispatch stamp that is no wall-clock time leaves it unobserved.
    for broken in (_receipt("never-sent", 1.0, dispatch="not_observed"), _receipt("odd-basis", 1.0, dispatch="queued"),
                   _receipt("", 1.0), {**_receipt("no-execution", 1.0), "execution_id": ""},
                   _receipt("bad-clock", -1.0), _receipt("flag", True), _receipt("text", "2"),
                   {**_receipt("monotonic", 1.0), "dispatched_at": 148798.76}, {**_receipt("wake", 1.0), "type": "wake"}):
        facts.observe_direct_turn(broken)
    assert facts.sample()["direct_message_first_dispatch"] is None and not facts.pending()
    assert [facts.first_call_words(direct) for direct in (None, {"seconds": None}, {"seconds": 1.5, "owner_wait_sec": -3})] == [
        "none", "handler unknown", "acceptance unknown (handler 1.5 s)"]


def test_a_response_only_receipt_orders_by_observation_without_becoming_a_dispatch_stamp():
    facts.observe_direct_turn(_receipt("before", 2, at=1_790_000_000))
    facts.observe_direct_turn({"type": "direct_turn", "task_id": "response", "execution_id": "turn_response",
                              "dispatch": "response_only", "observed_at": _iso(1_790_000_010)})
    hold = facts.sample()["direct_message_first_dispatch"]
    assert hold["task_id"] == "response" and "dispatched_at" not in hold
    facts.observe_direct_turn(_receipt("late", 2, at=1_790_000_005))
    assert facts.sample()["direct_message_first_dispatch"] == hold
    facts.observe_direct_turn(_receipt("new", 2, at=1_790_000_015))
    assert facts.sample()["direct_message_first_dispatch"]["task_id"] == "new"


# --- the memory a sample names: now where the platform says, the lifetime peak named as peak -----------------

_MEASURED = facts._rss  # the real reader; the autouse fixture stands in for it in every other test


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="the POSIX platforms with an in-process measure")
def test_memory_is_measured_now_and_an_unmapped_block_leaves_it(monkeypatch):
    import mmap

    monkeypatch.setitem(sys.modules, "psutil", None)  # the POSIX builds ship none: its import fails
    block = mmap.mmap(-1, 128 << 20)  # a mapping of its own: unmapped on close, never kept in an allocator's cache
    for offset in range(0, len(block), mmap.PAGESIZE):
        block[offset] = 1  # written, so charged to the process
    held, measure = _MEASURED()
    block.close()
    freed, again = _MEASURED()
    assert measure == again == ("footprint" if sys.platform == "darwin" else "current")
    assert held - freed >= 64 << 20  # a lifetime high-water mark never falls; this measure does


@pytest.mark.skipif(sys.platform != "darwin", reason="the kernel's own footprint high-water mark")
def test_the_macos_footprint_peak_keeps_what_the_current_footprint_gives_back():
    import mmap

    block = mmap.mmap(-1, 128 << 20)
    for offset in range(0, len(block), mmap.PAGESIZE):
        block[offset] = 1
    held = facts._footprint()
    block.close()
    assert held - facts._footprint() >= 64 << 20  # the current measure falls
    assert facts._footprint(peak=True) >= held  # its lifetime mark does not


@pytest.mark.skipif(os.name == "nt", reason="POSIX: Windows ships psutil")
def test_psutil_or_the_platform_measures_now_and_otherwise_the_peak_is_named_peak(monkeypatch, tmp_path):
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=7 << 20))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: process))
    monkeypatch.setattr(facts, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(facts, "_footprint", lambda: 9 << 20)
    assert _MEASURED() == (9 << 20, "footprint")  # macOS with psutil too: its resident size leaves compressed pages out
    monkeypatch.setattr(facts, "sys", SimpleNamespace(platform="linux"))
    assert _MEASURED() == (7 << 20, "current")
    monkeypatch.setitem(sys.modules, "psutil", None)
    statm = tmp_path / "statm"
    statm.write_text("9000 250 100 1 0 300 0\n", encoding="ascii")
    monkeypatch.setattr(facts, "_STATM", str(statm))
    monkeypatch.setattr(facts, "sys", SimpleNamespace(platform="linux"))
    assert _MEASURED() == (250 * os.sysconf("SC_PAGE_SIZE"), "current")
    statm.write_text("", encoding="ascii")  # a size that cannot be read: the high-water mark, named as such
    assert _MEASURED()[1] == "peak"
    monkeypatch.setattr(facts, "sys", SimpleNamespace(platform="sunos5"))
    assert _MEASURED()[1] == "peak"
