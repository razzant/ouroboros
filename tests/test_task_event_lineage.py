"""Telemetry is self-contained: lineage and chat ride the frame, stamped by the producer.

With control and telemetry served independently, a task's ``task_done`` can be
handled before that task's earlier ``llm_usage`` and ``log_event`` frames, so
the supervisor's RUNNING row is gone when they arrive. The pooled worker now
creates one endpoint per task at task start (``log_addressing.task_event_queue``,
the direct lane's ``TurnEventQueue`` shape) and hands it down: every telemetry
frame carries the task's chat and lineage by value, a late callback keeps the
facts of the task it belongs to while a warm worker runs the next one, and the
supervisor's RUNNING fill is a fallback, never the source. Both directions of
each guard are pinned.
"""
from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from supervisor.log_addressing import (
    TASK_LINEAGE_FIELDS,
    stamp_recorded_row,
    task_event_queue,
    task_lineage,
)

LINEAGE = {
    "root_task_id": "root-1", "parent_task_id": "parent-1", "delegation_role": "subagent",
    "task_group_id": "group-1", "requested_model_lane": "auto", "effective_model_lane": "sonnet",
}


def _task(task_id="child-1", chat_id=7, **extra):
    return {"id": task_id, "type": "task", "chat_id": chat_id, "text": "work", **LINEAGE, **extra}


def _capture():
    captured = []
    return captured, SimpleNamespace(put=captured.append, put_nowait=captured.append)


def test_the_pooled_endpoint_stamps_lineage_and_chat_only_on_usage_and_log_frames(monkeypatch):
    captured, inner = _capture()
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: "2026-12-17T00:00:00Z")
    endpoint = task_event_queue(inner, _task(_attempt=2))
    assert endpoint.task_id == "child-1" and task_lineage(_task()) == LINEAGE

    endpoint.put_nowait({"type": "llm_usage", "task_id": "child-1", "usage": {"prompt_tokens": 1}})
    endpoint.put({"type": "log_event", "data": {"type": "tool_call_started", "task_id": "child-1", "tool": "read_file"}})
    usage, frame = captured
    for key in TASK_LINEAGE_FIELDS:
        assert usage[key] == LINEAGE[key] and frame["data"][key] == LINEAGE[key]
    assert usage["chat_id"] == 7 and frame["data"]["chat_id"] == 7
    # A pooled task is not a direct turn: no lane fact, no Stop marker, no origin label.
    assert "_is_direct_chat" not in frame["data"] and "cancelable" not in frame["data"]

    # Explicit producer values win over the task's own facts.
    endpoint.put({"type": "llm_usage", "task_id": "child-1", "chat_id": 0, "effective_model_lane": "opus"})
    assert captured[-1]["chat_id"] == 0 and captured[-1]["effective_model_lane"] == "opus"
    assert captured[-1]["root_task_id"] == "root-1"

    # Terminal and ordinary delivery events keep their producer shape. A beat needs its own time and attempt.
    done = {"type": "task_done", "task_id": "child-1", "status": "completed"}
    assert endpoint.stamp(done) == {"type": "task_done", "task_id": "child-1", "status": "completed"}
    heartbeat = endpoint.stamp({"type": "task_heartbeat", "task_id": "child-1", "phase": "running"})
    assert "_carrier_rss" in heartbeat, "the worker's own size rides every task's beat (memory admission)"
    heartbeat.pop("_carrier_rss")
    assert heartbeat == {"type": "task_heartbeat", "task_id": "child-1", "phase": "running",
                         "ts": "2026-12-17T00:00:00Z", "task_attempt": 2}
    send = {"type": "send_message", "task_id": "child-1", "text": "answer"}
    assert "root_task_id" not in endpoint.stamp(send) and "chat_id" not in send

    # Another task's frame passes through untouched.
    other = {"type": "llm_usage", "task_id": "other", "usage": {}}
    assert endpoint.stamp(other) == {"type": "llm_usage", "task_id": "other", "usage": {}}

    # For a nested log, the inner task owns the inner attempt even if the envelope names another work.
    endpoint.put({"type": "log_event", "task_id": "other", "task_attempt": 3,
                  "data": {"task_id": "child-1", "type": "tool_call_finished"}})
    assert captured[-1]["task_attempt"] == 3 and captured[-1]["data"]["task_attempt"] == 2
    endpoint.put({"type": "log_event", "task_id": "child-1", "data": {"task_id": "other", "type": "tool_call_finished"}})
    assert captured[-1]["data"] == {"task_id": "other", "type": "tool_call_finished"}


def test_absent_chat_stamps_nothing_while_the_hidden_partition_is_kept():
    captured, inner = _capture()
    task_event_queue(inner, _task(chat_id=None)).put({"type": "llm_usage", "task_id": "child-1"})
    assert "chat_id" not in captured[-1] and captured[-1]["root_task_id"] == "root-1"
    task_event_queue(inner, _task(chat_id=0)).put({"type": "llm_usage", "task_id": "child-1"})
    assert captured[-1]["chat_id"] == 0
    task_event_queue(inner, _task(chat_id="")).put({"type": "llm_usage", "task_id": "child-1"})
    assert "chat_id" not in captured[-1]


def test_a_direct_turn_resumed_on_a_pooled_worker_keeps_its_lane_fact_by_value():
    captured, inner = _capture()
    task_event_queue(inner, _task(_is_direct_chat=True)).put(
        {"type": "log_event", "data": {"type": "llm_round_finished", "task_id": "child-1"}})
    assert captured[-1]["data"]["_is_direct_chat"] is True
    assert "cancelable" not in captured[-1]["data"], "the Stop marker is the direct lane's own stamp"


def test_the_dispatch_resolution_seam_refreshes_the_effective_lane_by_value():
    captured, inner = _capture()
    endpoint = task_event_queue(inner, _task(effective_model_lane=""))
    endpoint.put({"type": "llm_usage", "task_id": "child-1"})
    assert "effective_model_lane" not in captured[-1]
    resolved = {"type": "task_dispatch_resolved", "task_id": "child-1",
                "resolution": {"effective_model_lane": "opus", "model": "anthropic/claude-opus-5.5"}}
    endpoint.put(resolved)
    assert captured[-1] is resolved and "chat_id" not in resolved, "the control event itself is not stamped"
    endpoint.put({"type": "llm_usage", "task_id": "child-1"})
    assert captured[-1]["effective_model_lane"] == "opus"


def test_a_warm_workers_next_task_does_not_relabel_the_previous_tasks_late_frames():
    captured, inner = _capture()
    first = task_event_queue(inner, _task("task-1", chat_id=1, root_task_id="root-1"))
    second = task_event_queue(inner, _task("task-2", chat_id=2, root_task_id="root-2", parent_task_id="parent-2"))
    # A callback that outlived task-1 still holds task-1's endpoint.
    first.put({"type": "llm_usage", "task_id": "task-1"})
    second.put({"type": "log_event", "data": {"type": "tool_call_finished", "task_id": "task-2"}})
    late, current = captured
    assert late["chat_id"] == 1 and late["root_task_id"] == "root-1"
    assert current["data"]["chat_id"] == 2 and current["data"]["root_task_id"] == "root-2"
    # Neither endpoint touches the other task's frame.
    stray = {"type": "llm_usage", "task_id": "task-1"}
    assert second.stamp(stray) == {"type": "llm_usage", "task_id": "task-1"}
    # The worker's own appended rows (sink-forwarded) are stamped by THEIR task id.
    row = stamp_recorded_row({"type": "llm_api_error", "task_id": "task-1", "error": "boom"})
    assert row["chat_id"] == 1 and row["root_task_id"] == "root-1"
    assert stamp_recorded_row({"type": "llm_api_error", "task_id": "task-2"})["chat_id"] == 2
    unknown = {"type": "llm_api_error", "task_id": "never-ran"}
    assert stamp_recorded_row(unknown) == {"type": "llm_api_error", "task_id": "never-ran"}


@pytest.mark.parametrize("metadata,named", [({}, True),
    ({"initiator": "consciousness", "wake_cause": "own_clock"}, False),
    ({"initiator": "consciousness", "wake_cause": "focus"}, False),
    ({"initiator": "consciousness", "usage_category": "consciousness_task"}, True)])
def test_the_conversation_carrier_endpoint_keeps_its_turn_stamps(monkeypatch, tmp_path, metadata, named):
    """The carrier names working Main turns, while a wake supplies its own title at finish."""
    from ouroboros import project_naming
    from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION
    from supervisor.worker_process import run_worker_task

    (tmp_path / "logs").mkdir()
    captured, inner = _capture()
    fired = []
    monkeypatch.setattr(project_naming, "spawn_turn_namer", lambda *a, **kw: fired.append(1))
    agent = SimpleNamespace()

    def handle_task(task):
        turn = agent._event_queue
        turn.put({"type": "task_done", "task_id": task["id"]})
        assert captured[-1]["chat_id"] == 42 and captured[-1]["_is_direct_chat"] is True
        assert captured[-1].get("initiator", "") == metadata.get("initiator", "")
        turn.put({"type": "log_event", "data": {"type": "tool_call_started", "task_id": task["id"], "tool": "read_file"}})
        return []

    agent.handle_task = handle_task
    # The admitted seed as the lane dispatches it: the carrier facts and the first-step facts.
    task = {"id": "turn-1", "chat_id": 42, "text": "Work", "metadata": dict(metadata), "_is_direct_chat": True,
            "_execution_owner": {"kind": "direct", "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER},
            "_conversation_prepare": {"quiet": False, "reply_expected": True}}
    run_worker_task(agent, task, wid=0, out_q=inner, repo_dir=str(tmp_path), drive_root=str(tmp_path))
    assert captured[-1]["data"]["cancelable"] is True and fired == ([1] if named else [])
    assert "root_task_id" not in captured[-1]["data"], "a turn without lineage stamps none"


def test_a_turn_binds_its_context_on_its_own_catalog_and_the_worker_keeps_nothing_of_it(tmp_path):
    """A turn's tool context holds its plan and its memory view. The worker's catalog is never bound to it: a producer
    that outlives the turn keeps the turn's own catalog and context while the next turn binds another, and once that
    producer is gone, so is the context."""
    import gc
    import weakref

    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from supervisor.worker_process import run_worker_task

    (tmp_path / "logs").mkdir()
    _captured, inner = _capture()
    agent = SimpleNamespace(tools=ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path))
    catalog, idle, late, contexts = agent.tools, agent.tools._ctx, {}, []

    def handle_task(task):
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
        ctx.task_id = task["id"]
        agent.tools.set_context(ctx)
        late[task["id"]] = agent.tools  # what a tool thread outliving the turn holds
        contexts.append(weakref.ref(ctx))
        return []

    agent.handle_task = handle_task
    for task_id in ("first", "second"):
        run_worker_task(agent, {"id": task_id, "chat_id": 42, "text": "Work",
                                "_execution_owner": {"kind": "pooled", "lane": "project"}},
                        wid=0, out_q=inner, repo_dir=str(tmp_path), drive_root=str(tmp_path))
        assert agent.tools is catalog and catalog._ctx is idle
    assert [late[task_id]._ctx.task_id for task_id in ("first", "second")] == ["first", "second"]
    late.clear()
    gc.collect()
    assert [held() for held in contexts] == [None, None]


def test_a_pool_worker_frees_the_cycles_of_an_ended_turn_before_it_waits_again(tmp_path, monkeypatch):
    """A turn's context and its catalog copy refer to each other (the context keeps its schema registry, handlers close
    over the catalog), so dropping the worker's reference leaves them to the cyclic collector, which a context build
    rests. A pool worker collects at the turn's end: nothing of the turn waits for some later allocation. The server's
    inline executor runs the same body and does not pay a collection of its whole heap."""
    import gc
    import time
    import weakref

    from ouroboros import memory_view_job
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from supervisor.worker_process import run_worker_task

    (tmp_path / "logs").mkdir()
    _captured, inner = _capture()
    agent = SimpleNamespace(tools=ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path))
    contexts = []

    def handle_task(task):
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
        agent.tools.set_context(ctx)
        ctx._schema_reference_registry = agent.tools  # the cycle a real turn makes
        contexts.append(weakref.ref(ctx))
        return []

    agent.handle_task = handle_task
    task = {"id": "turn", "chat_id": 42, "text": "Work", "_execution_owner": {"kind": "pooled", "lane": "project"}}
    gc.disable()
    try:
        run_worker_task(agent, dict(task), wid=0, out_q=inner, repo_dir=str(tmp_path), drive_root=str(tmp_path))
        assert contexts[-1]() is not None, "no worker: the cycle waits for the collector"
        monkeypatch.setattr(memory_view_job, "JOBS_SINCE", time.time())
        run_worker_task(agent, dict(task), wid=0, out_q=inner, repo_dir=str(tmp_path), drive_root=str(tmp_path))
        assert [held() for held in contexts] == [None, None]
    finally:
        gc.enable()


def test_agent_turn_exit_releases_transcript_and_breaks_registry_cycles_without_cyclic_gc(tmp_path, monkeypatch):
    """An ended turn releases ctx.messages and breaks registry<->context/closure cycles by refcount alone,
    while preserving identity fields on ctx."""
    import gc
    import weakref

    from ouroboros import memory_view_job
    from ouroboros.agent import Env, OuroborosAgent
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.tool_discovery import bind_resident_schemas
    from supervisor.worker_process import run_worker_task

    monkeypatch.setattr(memory_view_job, "JOBS_SINCE", None)  # prove release_turn does not run gc.collect()

    (tmp_path / "logs").mkdir()
    agent = OuroborosAgent(Env(repo_dir=tmp_path, drive_root=tmp_path))

    class _Blob:
        pass

    class _ResidentList(list):
        pass

    blob = _Blob()
    resident = _ResidentList([{"type": "function", "function": {"name": "read_file"}}])
    blob_ref = weakref.ref(blob)
    resident_ref = weakref.ref(resident)
    ctx_ref = None
    turn_tools_ref = None

    def fake_prepare(task, _authority_refusal):
        nonlocal ctx_ref, turn_tools_ref
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id=task["id"])
        agent.tools.set_context(ctx)
        bind_resident_schemas(agent.tools, resident, gateway=True)
        ctx.messages = [{"role": "user", "content": "payload", "_blob": blob}]
        ctx_ref = weakref.ref(ctx)
        turn_tools_ref = weakref.ref(agent.tools)
        return ctx, ctx.messages, {"budget_remaining": 10.0}

    monkeypatch.setattr("ouroboros.agent.validate_task_authority_sources", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.agent._persist_early_origin_stub", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.agent.prepare_turn_step", lambda _self, _task, fn, *a, **k: fn(*a, **k))
    monkeypatch.setattr(agent, "_prepare_task_context", fake_prepare)
    monkeypatch.setattr(agent, "_record_executor_facts", lambda *_a, **_k: None)
    monkeypatch.setattr(agent, "_start_task_heartbeat_loop", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.agent.run_llm_loop", lambda **_k: ("ok", {}, {"reasoning_notes": [], "tool_calls": []}))
    monkeypatch.setattr("ouroboros.agent.emit_task_results", lambda *_a, **_k: [])

    # Direct handle_task path (no run_worker_task): ctx stays attached with task_id, but transcript and cycles are cleared.
    agent._handle_task_scoped({"id": "direct-turn", "chat_id": 1, "text": "hi", "type": "task"})
    assert agent.tools._ctx.task_id == "direct-turn"
    assert agent.tools._ctx.messages is None
    assert getattr(agent.tools._ctx, "_schema_reference_registry", None) is None
    assert getattr(agent.tools._ctx, "_resident_tool_schemas", None) is None
    del blob, resident
    gc.disable()
    try:
        assert blob_ref() is None, "transcript must be released without cyclic GC"
        assert resident_ref() is None, "bound resident schemas must be released without cyclic GC"

        # Pooled/inline run_worker_task path: the turn's copied catalog and ToolContext are freed by refcount alone.
        blob2 = _Blob()
        resident2 = _ResidentList([{"type": "function", "function": {"name": "read_file"}}])
        blob = blob2
        resident = resident2
        blob2_ref, res2_ref = weakref.ref(blob2), weakref.ref(resident2)
        del blob2, resident2
        _captured, inner = _capture()
        run_worker_task(agent, {"id": "worker-turn", "chat_id": 1, "text": "hi", "type": "task",
                                "_execution_owner": {"kind": "pooled", "lane": "project"}},
                        wid=0, out_q=inner, repo_dir=str(tmp_path), drive_root=str(tmp_path))
        del blob, resident
        assert blob2_ref() is None
        assert res2_ref() is None
        assert turn_tools_ref() is None, "turn ToolRegistry copy must not stay trapped in a reference cycle"
        assert ctx_ref() is None, "turn ToolContext must not stay trapped in a reference cycle"
    finally:
        gc.enable()


def test_task_model_wait_close_during_live_wait_publishes_resolved_and_frees_without_gc(tmp_path, monkeypatch):
    """Closing TaskModelWait while wait() is active must keep ReplyWait.left() working, publish resolved,
    leave quota, raise typed ModelWaitInterrupted('task_ended'), and still free waiter without cyclic GC."""
    import gc
    import threading
    import weakref

    from ouroboros import config
    from ouroboros.model_wait import ModelWaitInterrupted, TaskModelWait

    (tmp_path / "logs").mkdir()
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="wait-close")
    waiter = TaskModelWait(
        task={"id": "wait-close", "chat_id": 1, "type": "task"},
        drive_root=tmp_path,
        event_queue=None,
        worker_slot_held=False,
    )
    ctx.model_wait_context = waiter
    waiter.tool_context = ctx
    waiter.reply_wait.emit_progress = lambda _text, **_kw: ctx.task_id
    waiter_ref, ctx_ref = weakref.ref(waiter), weakref.ref(ctx)
    published = []
    quota_left = []
    entered_sleep = threading.Event()
    release_sleep = threading.Event()
    orig_publish = TaskModelWait._publish

    def track_publish(self_w, row, *, resolution=None):
        res = orig_publish(self_w, row, resolution=resolution)
        if self_w.task_id == "wait-close":
            published.append((row.get("state"), resolution))
        return res

    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    write_task_result(tmp_path, "wait-close", STATUS_RUNNING)
    monkeypatch.setattr(TaskModelWait, "_publish", track_publish)
    monkeypatch.setattr(TaskModelWait, "quota_leave", lambda _s, wid, sid: quota_left.append((wid, sid)))
    monkeypatch.setattr("ouroboros.model_wait.model_wait_reason", lambda *_a, **_k: "quota")
    monkeypatch.setattr(config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.01)
    monkeypatch.setattr("ouroboros.model_wait.time.sleep", lambda _s: (entered_sleep.set(), release_sleep.wait(10)))

    caught = []

    def run_wait():
        try:
            waiter.wait(
                SimpleNamespace(),
                RuntimeError("quota exhausted"),
                {"model": "openai::gpt-5", "use_local": False, "model_role": "main"},
            )
        except BaseException as exc:
            caught.append(exc)

    t = threading.Thread(target=run_wait, daemon=True)
    t.start()
    assert entered_sleep.wait(10)
    waiter.close()
    release_sleep.set()
    t.join(timeout=10)
    assert not t.is_alive()
    assert len(caught) == 1 and isinstance(caught[0], ModelWaitInterrupted)
    assert caught[0].control_reason == "task_ended"
    assert any(state == "resolved" and res == "task_ended" for state, res in published), published
    assert len(quota_left) == 1
    assert waiter.tool_context is None and waiter.reply_wait.emit_progress is None
    monkeypatch.undo()
    caught.clear()
    gc.disable()
    try:
        del waiter, ctx, orig_publish, track_publish, run_wait, t
        assert waiter_ref() is None, "TaskModelWait <-> ReplyWait stayed alive without cyclic GC"
        assert ctx_ref() is None, "ToolContext bound to TaskModelWait stayed alive without cyclic GC"
    finally:
        gc.enable()


@pytest.mark.parametrize("fail_tool", [False, True], ids=["late_ok", "late_exception"])
def test_late_tool_future_releases_registry_and_context_without_cyclic_gc(tmp_path, monkeypatch, fail_tool):
    """Real _execute_with_timeout timeout + logical turn exit before worker settlement keeps emit_progress_fn
    callable and messages/plan/_custom_schema_reads readable while live, then clears and frees all refs by refcount."""
    import gc
    import threading
    import time
    import weakref

    from ouroboros import agent as agent_module, budget_pause, loop_tool_execution, safety
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    (tmp_path / "logs").mkdir()
    release_worker = threading.Event()
    worker_entered = threading.Event()
    emitted, out_q = _capture()

    def _run_once():
        ag = agent_module.OuroborosAgent(agent_module.Env(repo_dir=tmp_path, drive_root=tmp_path), event_queue=out_q)
        ag._current_chat_id, ag._current_task_id, ag._current_task_metadata = 77, "late-tool", {}
        bound_emit = ag._bind_task_progress_for_task({"id": "late-tool", "chat_id": 77, "_attempt": 1})
        agent_ref = weakref.ref(ag)
        ctx = ToolContext(
            repo_dir=tmp_path, drive_root=tmp_path, task_id="late-tool", current_chat_id=77,
            event_queue=out_q, emit_progress_fn=bound_emit,
        )
        ctx.messages = [{"role": "user", "content": "keep readable until late worker settles"}]
        ctx.context_fit_plan = SimpleNamespace(core="heavy-plan")
        ctx._custom_schema_reads = {"demo": True}
        tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        tools.set_context(ctx)
        del ag, bound_emit
        assert agent_ref() is None, "task-bound emit_progress_fn must not strongly pin OuroborosAgent"

        def slow_probe(tool_ctx, *, _resolved_binding=None, **_kw):
            worker_entered.set()
            assert release_worker.wait(10)
            assert tool_ctx.messages and tool_ctx.context_fit_plan is not None
            assert tool_ctx._custom_schema_reads == {"demo": True}
            assert tool_ctx.emit_progress_fn("late plan failure notice") is True
            return "late-ok"

        tools.override_handler("list_files", slow_probe)
        if fail_tool:
            def _failing_single_tool(reg, *_a, **_kw):
                slow_probe(reg._ctx)
                raise RuntimeError("late boom")
            monkeypatch.setattr(loop_tool_execution, "_execute_single_tool", _failing_single_tool)
        slot: dict = {}
        tc = {"id": "tc-1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
        try:
            timed_out = loop_tool_execution._execute_with_timeout(
                tools, tc, tmp_path / "logs", timeout_sec=0.2, task_id="late-tool", slot=slot,
            )
            assert timed_out["is_error"] is True and worker_entered.wait(10)
            fut_ref = weakref.ref(slot["invocation"]["_worker_future"])
            # Logical turn exits BEFORE the timed-out worker settles.
            tools.release_turn_refs()
            assert callable(ctx.emit_progress_fn)
            assert ctx.messages is not None and ctx.context_fit_plan is not None and ctx._custom_schema_reads == {"demo": True}
            release_worker.set()
            drained = budget_pause.drain_local_tool_futures(ctx, timeout_sec=10)
            assert drained["drained"] is True
            assert "_worker_future" not in slot["invocation"], "_execute_with_timeout must pop _worker_future on late settlement"
            assert ctx.messages is None and ctx.context_fit_plan is None and ctx._custom_schema_reads is None
            budget_pause.forget_tool_scope(ctx)
            return agent_ref, weakref.ref(tools), weakref.ref(ctx), fut_ref
        finally:
            release_worker.set()

    gc.disable()
    try:
        agent_ref, tools_ref, ctx_ref, fut_ref = _run_once()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (tools_ref() is not None or ctx_ref() is not None or fut_ref() is not None):
            time.sleep(0.01)
        assert agent_ref() is None, "OuroborosAgent stayed alive across detached emit_progress_fn"
        assert tools_ref() is None, "late tool settlement kept ToolRegistry in a cycle"
        assert ctx_ref() is None, "late tool settlement kept ToolContext in a cycle"
        assert fut_ref() is None, "budget_pause row / worker traceback <-> Future cycle survived settlement"
    finally:
        gc.enable()
    assert any(row.get("type") == "send_message" and "late plan failure notice" in str(row.get("text", ""))
               for row in emitted), emitted


@pytest.mark.parametrize("dispatch_evidence", [None, "started"])
def test_a_pooled_task_publishes_its_start_phases_until_its_first_call(tmp_path, dispatch_evidence):
    """#2862: a pooled root's endpoint feeds the same start-phase producer as a carried turn (``TurnPhaseFrames``):
    one execution, its attempt, forward only, nothing after its body ended and no direct-turn receipt."""
    from supervisor.worker_process import run_worker_task

    (tmp_path / "logs").mkdir()
    captured, inner = _capture()
    agent = SimpleNamespace()
    held = {}

    def handle_task(task):
        turn = held["endpoint"] = agent._event_queue
        tid = task["id"]
        turn.put({"type": "log_event", "data": {"type": "context_building_started", "task_id": tid}})
        turn.put({"type": "log_event", "data": {"type": "context_building_finished", "task_id": tid}})
        turn.put({"type": "main_llm_call_state", "task_id": tid, "llm_call_id": "c1", "phase": "started"})
        turn.put({"type": "main_llm_call_state", "task_id": tid, "llm_call_id": "c1", "phase": "observed",
                  "model_activity": {"phase": "awaiting_response"},
                  **({"dispatch_evidence": dispatch_evidence} if dispatch_evidence else {})})
        turn.put({"type": "log_event", "data": {"type": "context_building_started", "task_id": tid}})  # a later round
        return []

    agent.handle_task = handle_task
    task = {"id": "pooled-root", "chat_id": 42, "text": "Work", "_attempt": 2,
            "_execution_owner": {"kind": "pooled", "lane": "project"}}
    run_worker_task(agent, task, wid=3, out_q=inner, repo_dir=str(tmp_path), drive_root=str(tmp_path))
    held["endpoint"].put({"type": "log_event", "data": {"type": "context_building_started", "task_id": "pooled-root"}})
    phases = [frame for frame in captured if frame.get("type") == "direct_turn_phase"]
    # Its first frame leaves at the start (the slot's row says Preparing and is bound to this execution at once).
    expected = ["started", "context_building", "context_built", "requested"]
    assert [frame["phase"] for frame in phases] == expected + (["dispatched"] if dispatch_evidence else [])
    assert {(frame["task_id"], frame["task_attempt"], frame["worker_id"]) for frame in phases} == {("pooled-root", 2, 3)}
    assert len({frame["execution_id"] for frame in phases}) == 1
    assert not any("direct_turn" in frame for frame in captured), "a pooled execution leaves no direct-turn receipt"


def test_the_worker_body_installs_the_endpoint_around_handle_task_and_the_sink_stamps_by_task():
    from supervisor.worker_process import run_worker_task, worker_main

    body = inspect.getsource(run_worker_task)
    assert "task_queue = task_event_queue(out_q, task" in body
    assert "runner._event_queue = task_queue" in body and "runner._event_queue = pool_queue" in body
    assert "task_queue.put(stamp_finalization_enqueue(e2))" in body
    assert "stamp_recorded_row(dict(obj))" in inspect.getsource(worker_main)


@pytest.fixture
def host(tmp_path):
    (tmp_path / "logs").mkdir()
    frames = []
    return SimpleNamespace(
        DRIVE_ROOT=tmp_path, RUNNING={}, frames=frames,
        bridge=SimpleNamespace(push_log=frames.append),
        append_jsonl=__import__("ouroboros.utils", fromlist=["append_jsonl"]).append_jsonl,
    )


def test_a_usage_row_handled_after_task_done_keeps_its_lineage_and_chat(host):
    """RUNNING is empty (task_done already popped the row): the durable row still
    carries the producer-stamped attribution; the RUNNING fill is only a fallback."""
    from supervisor.events_budget import _handle_llm_usage

    captured, inner = _capture()
    task_event_queue(inner, _task()).put({"type": "llm_usage", "task_id": "child-1", "model": "m",
                                          "usage": {"prompt_tokens": 3, "cost": 0.01}})
    _handle_llm_usage(captured[-1], host)
    row = json.loads((host.DRIVE_ROOT / "logs" / "events.jsonl").read_text(encoding="utf-8"))
    assert {key: row[key] for key in TASK_LINEAGE_FIELDS} == LINEAGE
    assert row["chat_id"] == 7 and host.frames[-1]["chat_id"] == 7
    # The fallback still fills a gap an older emitter left, from RUNNING, when it is there.
    host.RUNNING["old-1"] = {"task": {"id": "old-1", "root_task_id": "root-old", "delegation_role": "subagent"}}
    _handle_llm_usage({"type": "llm_usage", "task_id": "old-1", "usage": {"prompt_tokens": 1}}, host)
    rows = [json.loads(line) for line in (host.DRIVE_ROOT / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["root_task_id"] == "root-old" and rows[-1]["delegation_role"] == "subagent"


def test_a_real_checkpoint_envelope_handled_after_task_done_routes_to_the_right_chat(host):
    """The checkpoint producer emits through the task endpoint; the supervisor's
    log handler addresses the frame from what it carries: the task chat without a
    Project, the Project thread (resolved from the carried lineage) with one."""
    from ouroboros.loop_messages import _emit_checkpoint_event
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from supervisor.events_worker_reports import _handle_log_event

    captured, inner = _capture()
    _emit_checkpoint_event(task_event_queue(inner, _task()), "child-1", host.DRIVE_ROOT / "logs", {
        "checkpoint_kind": "usage_lock_wait", "owner_visible": True, "phase": "entered",
        "role": "system", "system_type": "task_checkpoint", "content": "Waiting for accounting access",
    })
    envelope = captured[-1]
    assert envelope["type"] == "log_event" and envelope["data"]["root_task_id"] == "root-1"
    assert envelope["data"]["chat_id"] == 7
    _handle_log_event(envelope, host)
    frame = host.frames[-1]
    assert frame["type"] == "task_checkpoint" and frame["chat_id"] == 7
    assert frame["parent_task_id"] == "parent-1" and frame["root_task_id"] == "root-1"

    project = create_project(host.DRIVE_ROOT, "proj", name="Project")
    bind_task_to_project(host.DRIVE_ROOT, "root-1", "proj", origin={"absent": "system"})
    _handle_log_event(envelope, host)
    assert host.frames[-1]["chat_id"] == int(project["chat_id"]), "the binding resolves from the carried lineage"
    assert host.RUNNING == {}
