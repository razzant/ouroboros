"""A bounded event drain is not proof that a task has been observed idle."""
from __future__ import annotations

from datetime import datetime, timezone
import multiprocessing
import queue as stdqueue
from types import SimpleNamespace

import pytest

from ouroboros import server_liveness
from supervisor import events, queue, workers
from supervisor.event_observation import EventQueueManager, ObservedEventQueue, pending_idle_observations


@pytest.fixture
def host(tmp_path, monkeypatch):
    clock = [5000.0]
    bus = ObservedEventQueue()
    meta = {"task": {"id": "root", "root_task_id": "root", "_attempt": 1, "chat_id": 7},
            "attempt": 1, "started_at": 1000.0, "last_progress_at": 1000.0, "worker_id": 0}
    running = {"root": meta}
    for mod in (queue, workers):
        monkeypatch.setattr(mod, "DRIVE_ROOT", tmp_path)
        monkeypatch.setattr(mod, "RUNNING", running)
        monkeypatch.setattr(mod, "PENDING", [])
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "get_event_q", lambda **kwargs: bus)
    monkeypatch.setattr(queue, "load_state", lambda: {})
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 900.0)
    monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: None)
    monkeypatch.setattr(queue, "FINALIZATION_GRACE_SEC", 120)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kwargs: True)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(queue, "_reap_queue", stdqueue.Queue())
    monkeypatch.setattr("supervisor.owner_stop.running_owner_stop_tasks", lambda *args, **kw: set())
    monkeypatch.setattr("supervisor.queue_timeouts.time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(events, "time", SimpleNamespace(time=lambda: clock[0]))
    ctx = SimpleNamespace(RUNNING=running, DRIVE_ROOT=tmp_path,
                          append_jsonl=lambda *args: None, send_with_budget=lambda *args, **kw: True)
    liveness = [0.0, {}, 0.0, None]

    def drain(endpoint=None, **options):
        return server_liveness.drain_worker_events(bus if endpoint is None else endpoint, ctx, liveness,
                                                   on_restart=lambda *args: None, **options)

    def pending(endpoint=None):
        return pending_idle_observations(bus if endpoint is None else endpoint, now=clock[0],
                                         max_age=queue.get_task_idle_timeout_sec())

    def tick(endpoint=None):
        queue.enforce_task_timeouts(pending_events=pending(endpoint))

    return SimpleNamespace(bus=bus, meta=meta, running=running, clock=clock, drain=drain, tick=tick, pending=pending,
                           root=tmp_path)


def _call(task_id="root", attempt=1):
    return {"type": "main_llm_call_state", "task_id": task_id, "phase": "started",
            "task_attempt": attempt, "call_attempt": 1, "llm_call_id": "call",
            "execution_id": "exec", "round_id": "exec:344"}


def _controls(host):
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, drain_owner_entries
    return [row for row in drain_owner_entries(host.root, "root") if row.get("kind") == KIND_FINALIZE_NOW]


def _put_call(endpoint):
    endpoint.put(_call())


def test_spawned_call_behind_real_manager_backlog_reaches_the_same_idle_owner(host, monkeypatch):
    monkeypatch.setitem(events.EVENT_HANDLERS, "noise", lambda *args: None)
    context = multiprocessing.get_context("spawn")
    with EventQueueManager(ctx=context) as manager:
        endpoint = manager.Queue()
        for _ in range(server_liveness.SUPERVISOR_EVENT_BATCH_MAX_EVENTS):
            endpoint.put({"type": "noise", "task_id": "foreign"})
        child = context.Process(target=_put_call, args=(endpoint,), daemon=True)
        child.start()
        try:
            child.join(15)
            assert child.exitcode == 0
            assert host.drain(endpoint) is True and endpoint.qsize() == 1
            host.tick(endpoint)
            assert _controls(host) == [] and "active_llm_call" not in host.meta
            assert host.drain(endpoint) is False
            host.tick(endpoint)
            assert host.meta["active_llm_call"]["llm_call_id"] == "call"
            assert _controls(host) == []
        finally:
            if child.is_alive():
                child.kill()
                child.join(10)


def test_call_start_after_bounded_batch_does_not_create_idle_control(host, monkeypatch):
    # Exercise the complete pass, including any refills, ahead of the call reducer.
    monkeypatch.setitem(events.EVENT_HANDLERS, "noise", lambda *args: None)
    for _ in range(server_liveness.SUPERVISOR_EVENT_BATCH_MAX_EVENTS):
        host.bus.put({"type": "noise", "task_id": "other"})
    host.bus.put(_call())
    assert host.drain() is True
    owner_intake = []
    owner_intake.append("owner message")  # ordinary next phase is reached with work queued
    host.tick()
    assert owner_intake == ["owner message"] and host.bus.qsize() == 1
    assert "active_llm_call" not in host.meta and "finalization_requested_at" not in host.meta
    assert _controls(host) == []
    assert host.drain() is False
    assert host.meta["active_llm_call"]["llm_call_id"] == "call"
    host.tick()
    assert _controls(host) == []


def test_time_bound_keeps_pending_task_input_visible(host, monkeypatch):
    mono = [0.0]
    monkeypatch.setattr(server_liveness, "time", SimpleNamespace(monotonic=lambda: mono[0]))
    monkeypatch.setitem(events.EVENT_HANDLERS, "slow", lambda *args: mono.__setitem__(0, 3.0))
    host.bus.put({"type": "slow"})
    host.bus.put(_call())
    assert host.drain() is True
    host.tick()
    assert host.bus.qsize() == 1 and _controls(host) == []


def test_foreign_backlog_and_own_heartbeat_do_not_hide_silence(host):
    for phase in ("initial", "grace_elapsed"):
        for _ in range(101):
            host.bus.put({"type": "llm_usage", "task_id": "foreign"})
            host.bus.put({"type": "task_heartbeat", "task_id": "root"})
            host.bus.put({"type": "send_message", "task_id": "root", "is_progress": True,
                           "host_narration": True})
        host.tick()
        if phase == "initial":
            assert host.meta["silence_attention"]["state"] == "pending_attention"
            host.clock[0] += 121
    assert _controls(host) == [] and queue._reap_queue.empty()
    assert "root" in host.running


@pytest.mark.parametrize("descendant", [True, False])
def test_pending_child_progress_affects_only_its_current_ancestors(host, descendant):
    host.running["child"] = {"task": {"id": "child", "root_task_id": "root" if descendant else "elsewhere",
                                     "parent_task_id": "root" if descendant else "elsewhere"},
                             "started_at": 1000.0, "last_progress_at": 1000.0, "attempt": 1}
    # No parent/root stamp on this event: membership comes from current RUNNING.
    host.bus.put({"type": "llm_usage", "task_id": "child", "usage": {}})
    assert host.pending() == (set(), [])  # a delayed usage log does not defer attention
    host.bus.put(_call("child"))
    host.tick()
    assert bool(host.meta.get("silence_attention")) is not descendant


@pytest.mark.parametrize(("unreadable", "rail"), [(False, "deadline"), (True, "absolute_ceiling")])
def test_pending_or_unreadable_observation_never_spares_hard_axes(host, monkeypatch, rail, unreadable):
    if rail == "deadline":
        host.meta["task"]["deadline_at"] = "1970-01-01T01:00:00+00:00"
    else:
        monkeypatch.setattr(queue, "get_task_abs_ceiling_sec", lambda: 1000.0)
    host.bus.put(_call())
    queue.enforce_task_timeouts(pending_events=None if unreadable else host.pending())
    assert _controls(host)[0]["text"] == rail


def test_pending_observation_defers_attention_but_only_folded_progress_resolves(host, monkeypatch):
    host.tick()
    episode = host.meta["silence_attention"]["episode_id"]
    host.clock[0] += 121
    host.bus.put({"type": "send_message", "task_id": "root", "chat_id": 7, "text": "Made progress",
                   "is_progress": True, "ts": "1970-01-01T01:25:21+00:00", "task_attempt": 1})
    host.tick()
    assert queue._reap_queue.empty() and _controls(host) == []
    assert host.meta["silence_attention"]["episode_id"] == episode
    assert host.meta["silence_attention"]["state"] == "pending_attention"
    assert host.meta["last_progress_at"] == 1000.0
    monkeypatch.setattr("supervisor.events_worker_reports.time", SimpleNamespace(time=lambda: host.clock[0]))
    host.drain()
    host.tick()
    assert host.meta["last_progress_at"] == host.clock[0]
    assert _controls(host) == [] and "finalization_requested_at" not in host.meta
    assert host.meta["silence_attention"]["state"] == "progress_observed"


@pytest.mark.parametrize("silent_sec, dated", [(899.0, False), (901.0, True)])
def test_the_configured_window_itself_dates_silence(host, silent_sec, dated):
    """Owner 30 Oct (A): the silence window is Idle Timeout itself (900 s here), no longer floored at
    the retired per-call ceiling plus 120 s (1920 s by default). Attention is a fact: nothing
    finalizes, reaps or leaves the pool."""
    host.meta["last_progress_at"] = host.clock[0] - silent_sec
    host.tick()
    assert bool(host.meta.get("silence_attention")) is dated
    assert _controls(host) == [] and queue._reap_queue.empty() and host.running["root"] is host.meta


def test_unknown_observation_does_not_invent_progress(host):
    queue.enforce_task_timeouts(pending_events=None)
    assert _controls(host) == [] and host.meta["last_progress_at"] == 1000.0
    host.tick()
    assert host.meta["silence_attention"]["state"] == "pending_attention" and _controls(host) == []


def test_old_attempt_input_defers_only_until_its_existing_reducer_rejects_it(host):
    host.bus.put(_call(attempt=2))
    host.tick()
    assert _controls(host) == []
    host.drain()
    host.tick()
    assert "active_llm_call" not in host.meta and _controls(host) == []
    assert host.meta["silence_attention"]["state"] == "pending_attention"


@pytest.mark.parametrize("attempt", [0, 1], ids=["matching-physical", "queue-ordinal-is-not-physical"])
def test_queued_progress_spares_the_matching_subtree_only_until_its_source_ages_out(host, attempt):
    root = host.meta
    child = {"task": {"id": "child", "root_task_id": "root", "parent_task_id": "root",
                      "_execution_owner": {"task_id": "child", "task_attempt": 0}},
             "started_at": 1000.0, "last_progress_at": 1000.0, "attempt": 1}
    host.running["child"] = child
    # No frame lineage: the producer's current RUNNING row establishes the parent. Strict control
    # can leave this step queued throughout the idle window; the minimum service still happens.
    progress = {"type": "send_message", "task_id": "child", "task_attempt": attempt,
                "is_progress": True, "ts": 4999.0}
    host.bus.put(progress)
    for wall, fresh in ((5000.0, True), (5898.0, True), (5899.0, False), (7000.0, False)):
        host.clock[0] = wall
        host.bus.put({"type": "unrelated-control", "task_id": "other"})
        assert host.bus.get_nowait()["type"] == "unrelated-control"
        host.tick()
        assert host.bus.qsize() == 1
        for meta in (root, child):
            assert meta["last_progress_at"] == 1000.0  # the pending index cannot record progress or end an episode
            assert bool(meta.get("silence_attention")) == (not fresh or attempt != 0)


@pytest.mark.parametrize("received", [True, False], ids=["empty-response-with-usage", "no-transport-response"])
def test_retry_sleep_dates_only_a_received_response_before_its_usage_is_served(host, monkeypatch, received):
    from ouroboros import loop_llm_call, pricing

    def utc_stamp():
        return datetime.fromtimestamp(host.clock[0], timezone.utc).isoformat()

    monkeypatch.setattr(loop_llm_call, "utc_now_iso", utc_stamp)
    monkeypatch.setattr(pricing, "utc_now_iso", utc_stamp)
    # Simulate the time taken by persisting a returned answer, after its reception but before its two frames.
    def record_response(*args, **kwargs):
        host.clock[0] = 5020.0
        return {}

    monkeypatch.setattr(loop_llm_call, "record_main_response", record_response)
    (host.root / "logs").mkdir(exist_ok=True)
    call_ids, sleeps = [], []

    def chat(**kwargs):
        host.drain(split_telemetry=True)
        assert host.meta["active_operation_leases"]
        call_ids.append(host.meta["active_llm_call"]["llm_call_id"])
        if received:
            return {"content": "", "tool_calls": [], "finish_reason": None}, {"cost": 0.01}
        failure = RuntimeError("503 service unavailable")
        failure.status_code = 503  # a retryable diagnosis without a received HTTP response object
        raise failure

    def backoff(*args, **kwargs):
        sleeps.append(True)
        host.drain(split_telemetry=True)  # settle both leases; the usage queue is deliberately unserved
        assert "active_llm_call" not in host.meta and "active_operation_leases" not in host.meta
        host.tick()
        assert host.meta["last_progress_at"] == (5000.0 if received else 1000.0)
        assert bool(host.meta.get("silence_attention")) is not received
        usage_rows = [row for row, *_ in host.bus.drain_telemetry(100) if row.get("type") == "llm_usage"]
        if received:
            event, = usage_rows
            assert event["llm_call_id"] == call_ids[0]
            assert event["response_received_at"] == datetime.fromtimestamp(5000.0, timezone.utc).isoformat()
            assert event["ts"] == utc_stamp() and event["ts"] != event["response_received_at"]
        else:
            assert not usage_rows
        return False  # end the simulated retry wait without a second send

    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", backoff)
    message, _cost = loop_llm_call.call_llm_with_retry(
        SimpleNamespace(chat=chat), [], "openai-compatible::test", None, "medium", 2,
        host.root / "logs", "root", 1, host.bus, {}, task_attempt=1, initial_messages=[],
    )
    assert message is None and sleeps == [True] and len(call_ids) == 1


@pytest.mark.parametrize("answer", ["a red square", "", None], ids=["caption", "empty-reply", "no-response"])
def test_caption_receive_time_spares_ancestor_while_usage_waits(host, monkeypatch, answer):
    from ouroboros import llm, pricing, utils, vision_routing as vision
    from supervisor import cognitive_operations
    from supervisor.log_addressing import TurnEventQueue

    def stamp():
        return datetime.fromtimestamp(host.clock[0], timezone.utc).isoformat()

    for module in (vision, pricing, utils):
        monkeypatch.setattr(module, "utc_now_iso", stamp)
    monkeypatch.setattr(cognitive_operations, "time", SimpleNamespace(time=lambda: host.clock[0]))
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 60.0)
    monkeypatch.setattr(vision, "get_image_input_mode", lambda: "caption")
    monkeypatch.setattr(vision, "resolve_vision_caption_model", lambda *a, **kw: "openrouter::test/caption")
    monkeypatch.setattr(llm.LLMClient, "_resolve_remote_target", lambda *a, **kw: {"provider": "openrouter"})
    child_task = {"id": "child", "_attempt": 2, "parent_task_id": "root", "root_task_id": "root"}
    child = {"task": child_task, "attempt": 2, "started_at": 4935.0, "last_progress_at": 4935.0}
    host.running["child"] = child
    host.clock[0] = 4935.0
    endpoint = TurnEventQueue(host.bus, "child", 7, lineage=child_task, telemetry_only=True, attempt=2)
    call_ids = []

    def vision_query(_prompt, images, **kwargs):
        assert kwargs["purpose"] == "caption" and len(images) == 1
        host.drain(split_telemetry=True)
        (operation_id,) = child["active_operation_leases"]
        call_ids.append(operation_id)
        host.clock[0] = 5000.0  # model took 65 s; the parent has no other recent progress
        if answer is None:
            raise TimeoutError("no model response")
        return answer, {"prompt_tokens": 1, "completion_tokens": 0 if not answer else 3,
                        "cost": 0.01, "ledger_attempt_ids": ["caption-ledger-id"]}

    add_usage = llm.add_usage

    def account(*args):
        host.clock[0] = 5007.0
        add_usage(*args)

    def persist(_drive, *, call_type, **kwargs):
        if call_type == "vision_caption_response":
            host.clock[0] = 5020.0
        return {}

    monkeypatch.setattr(llm, "add_usage", account)
    monkeypatch.setattr(vision, "persist_call", persist)
    usage = {}
    context = vision.VisionRoutingContext(
        "openrouter::test/main", SimpleNamespace(vision_query=vision_query), usage,
        drive_root=host.root, event_queue=endpoint, task_id="child", task_attempt=2,
    )
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}]}]
    out = vision.prepare_messages_for_send(messages, routing=context)
    text = out[0]["content"][0]["text"]
    assert len(call_ids) == 1
    if answer:
        assert text == f"[image caption: {answer}]"
    else:
        reason = "no model response" if answer is None else "returned an empty caption"
        assert text.startswith("[image caption unavailable:") and reason in text
    host.drain(split_telemetry=True)  # serve the close without ever consuming its usage event
    assert "active_operation_leases" not in child
    assert host.pending() == (set(), [])
    host.tick()
    received = answer is not None
    assert child["last_progress_at"] == (5000.0 if received else 4935.0)
    assert host.meta["last_progress_at"] == 1000.0
    assert bool(host.meta.get("silence_attention")) is not received
    assert _controls(host) == []
    if received:
        # A delayed receipt must not extend the parent's protection to its emission or close time.
        for now, silent in ((5059.0, False), (5060.0, True)):
            host.clock[0] = now
            host.tick()
            assert bool(host.meta.get("silence_attention")) is silent
        (event, _put_at, _wait), = host.bus.drain_telemetry(100)
        assert event["source"] == "vision_caption" and event["llm_call_id"] == call_ids[0]
        assert event["task_attempt"] == 2 and event["root_task_id"] == "root"
        assert event["response_received_at"] == datetime.fromtimestamp(5000.0, timezone.utc).isoformat()
        assert event["ts"] == datetime.fromtimestamp(5007.0, timezone.utc).isoformat()
        assert event["cost"] == usage["cost"] == 0.01
        assert event["ledger_attempt_ids"] == ["caption-ledger-id"]
    else:
        assert not host.bus.drain_telemetry(100) and "cost" not in usage


@pytest.mark.parametrize("owner_task_id", ["root", "other"])
def test_first_direct_caption_dates_progress_before_usage_only_with_its_own_wait(host, monkeypatch, owner_task_id):
    from ouroboros import llm, loop_llm_call, vision_routing as vision
    from ouroboros.model_wait import task_model_wait_scope
    from supervisor import cognitive_operations
    from supervisor.conversation_lane import stamp_conversation_seed
    from supervisor.log_addressing import task_event_queue

    task = {"id": "root", "chat_id": 7, "drive_root": host.root, "_is_direct_chat": True}
    stamp_conversation_seed(task, "first", quiet=False, reply_expected=True, census={})
    assert "_attempt" not in task and task["_execution_owner"]["task_attempt"] == 0
    host.meta.update(task=task, started_at=4935.0, last_progress_at=4935.0)
    host.clock[0] = 4935.0
    endpoint = task_event_queue(host.bus, task)
    monkeypatch.setattr(queue, "get_task_idle_timeout_sec", lambda: 60.0)
    monkeypatch.setattr(cognitive_operations, "time", SimpleNamespace(time=lambda: host.clock[0]))
    monkeypatch.setattr(vision, "utc_now_iso", lambda: datetime.fromtimestamp(host.clock[0], timezone.utc).isoformat())
    monkeypatch.setattr(vision, "get_image_input_mode", lambda: "caption")
    monkeypatch.setattr(vision, "resolve_vision_caption_model", lambda *a, **kw: "openrouter::test/caption")
    monkeypatch.setattr(llm.LLMClient, "_resolve_remote_target", lambda *a, **kw: {"provider": "openrouter"})
    monkeypatch.setattr(vision, "persist_call", lambda *a, **kw: {})

    def caption(*args, **kwargs):
        host.drain(split_telemetry=True)
        assert host.meta["active_operation_leases"]
        host.clock[0] = 5000.0
        return "a red square", {"cost": 0.01}

    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}]}]
    with task_model_wait_scope(task={**task, "id": owner_task_id}, drive_root=host.root,
                               event_queue=endpoint, worker_slot_held=False) as owner:
        assert owner.attempt == host.meta["attempt"] == 1
        prepared = loop_llm_call._prepare_main_messages(
            messages, model="openrouter::test/main", llm=SimpleNamespace(vision_query=caption),
            accumulated_usage={}, drive_root=host.root, task_id="root", event_queue=endpoint, use_local=False,
        )
        assert prepared[0]["content"][0]["text"] == "[image caption: a red square]"
        host.drain(split_telemetry=True)
        assert "active_operation_leases" not in host.meta
        host.tick()
        matches = owner_task_id == "root"
        assert host.meta["last_progress_at"] == (5000.0 if matches else 4935.0)
        assert bool(host.meta.get("silence_attention")) is not matches
        (usage, *_), = host.bus.drain_telemetry(100)
        assert usage["source"] == "vision_caption" and usage["task_attempt"] == 0


@pytest.mark.parametrize(("terminal", "progress", "lease_remains"), [
    ({}, True, False),
    ({"operation_id": "another"}, False, True),
    ({"task_attempt": 1}, False, True),
    ({"task_attempt": None}, False, False),
    ({"response_received_at": None}, False, False),
    ({"phase": "failed"}, False, False),
], ids=["matching-zero", "another-call", "another-attempt", "missing-attempt", "bare-finish", "failed"])
def test_vlm_completion_progress_requires_the_matching_lease(host, monkeypatch, terminal, progress, lease_remains):
    from ouroboros.utils import emit_cognitive_operation_event
    from supervisor import cognitive_operations

    host.meta.update(attempt=0)
    host.meta["task"]["_attempt"] = 0
    monkeypatch.setattr(cognitive_operations, "time", SimpleNamespace(time=lambda: host.clock[0]))
    identity = {"task_id": "root", "operation_id": "caption", "task_attempt": 0, "kind": "vlm"}
    emit_cognitive_operation_event(host.bus, phase="started", **identity)
    host.drain(split_telemetry=True)
    assert set(host.meta["active_operation_leases"]) == {"caption"}
    close = {**identity, "phase": "finished", "response_received_at": 4999.0, **terminal}
    emit_cognitive_operation_event(host.bus, **close)
    host.drain(split_telemetry=True)
    assert bool(host.meta.get("active_operation_leases")) is lease_remains
    assert host.meta["last_progress_at"] == (4999.0 if progress else 1000.0)
