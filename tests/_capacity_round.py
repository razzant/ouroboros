"""The rows a person reads when a window cannot hold the next request (#3206, #3276, #3773), each from its real
producer: the refused-after-Resume round (one working task, one exact owner Resume, one unsent required-book refusal),
refused starts and an ended call. Kept outside test modules so the scene and its browser reading reuse them."""
from dataclasses import replace
import queue
from types import SimpleNamespace

import pytest

from ouroboros import agent, budget_pause, context, context_fit, loop, working_checkpoint
from ouroboros.context_view_facts import SIZE_REFUSAL_KEY
from ouroboros.model_wait import current_model_wait, task_model_wait_scope
from ouroboros.outcomes import derive_loop_outcome
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.tool_result import ToolResult
from ouroboros.utils import utc_now_iso
from supervisor.events_budget import install_exact_budget_pause
from supervisor.owner_pause_control import request_owner_pause
from tests._budget_pause_exact_helpers import _idle_worker, _install_queue, _supervisor_ctx
from tests._native_model_testing import MODEL, ROUTE, result
from tests._reference_book_fixtures import RATIO, RESERVE, SCHEMAS, _core
from tests._shared import saved_settings
from tests._usage_store_testing import dispatched_attempts

KEY = "context_requires_development"  # the task contract's own answer: this work requires the development handbook


def resumed_book_round(main_call, monkeypatch, *, intermediate=""):
    """Run the round on ``main_call`` (``tests._native_model_testing``): ``SimpleNamespace(task_id, usage, text,
    notice_row, outcome)`` of the resumed attempt's refused, unsent request."""
    initial, gateway, _, events, *_ = main_call
    root, task_id = initial.drive_root, initial.task_id
    # This round's projects stay in its own tree; the handbook's sizes read at the book tests' pinned density.
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root.parent / "projects_root"))
    monkeypatch.setattr(context_fit, "main_output_reserve_tokens", lambda **_kw: RESERVE)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: RATIO)
    monkeypatch.setattr("ouroboros.capability_evidence.resolve_main_token_density",
                        lambda *_a, **_kw: (RATIO, "fresh_route_usage"))
    supervisor_queue, state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    saved_settings(monkeypatch, root, OUROBOROS_MODEL=MODEL, OUROBOROS_MODEL_FALLBACKS="")
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "low")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("MCP_ENABLED", "false")

    task = {"id": task_id, "root_task_id": task_id, "type": "task", "chat_id": 1, "text": "Work", "_attempt": 1,
            "workspace": "none", "task_contract": {KEY: True}, "model": MODEL, "drive_root": str(root)}
    workers.RUNNING[task_id] = {"task": task, "attempt": task["_attempt"]}
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=root), _task_started_ts=agent._settle_start_origin(task))
    assert agent.OuroborosAgent._persist_running_record(actor, task)

    # The new worker's bare setup fits both windows. Only the restored transcript can cross the second bound.
    usable = 1_000_000

    def route(*_a, **_kw):
        return ({"model": MODEL, "provider": "claudexor", "use_local": False,
                 "options": {"account_fingerprint": ROUTE["accountFingerprint"]}},
                SimpleNamespace(route_fp=f"resume-scene-{usable}", status="confirmed", stale=False,
                                window_kind="input", window_tokens=usable, source="metadata", ts=utc_now_iso(),
                                source_id=ROUTE["source"], credential_profile_id=ROUTE["credentialProfileId"],
                                account_fingerprint=ROUTE["accountFingerprint"]))

    monkeypatch.setattr(context, "_context_fit_route", route)
    schemas = SCHEMAS[:4]  # The real registry knows these names across the cold schema reconciliation.

    def fresh(row, *, started_at):
        required = row["task_contract"][KEY]
        core = replace(_core(root, required=required, book_tokens=60_000, memory=False), section_task_id=task_id)
        plan = context_fit.build_context_fit_plan(SimpleNamespace(drive_root=root), core, row, preferred_mode="low",
                                              tool_schemas=schemas, route_resolver=route)
        registry = ToolRegistry(repo_dir=root, drive_root=root)
        monkeypatch.setattr(registry, "schemas", lambda *_a, **_kw: list(schemas))
        ctx = registry._ctx
        ctx.context_fit_plan = replace(plan, model=MODEL, provider="claudexor", model_role="main", model_route=ROUTE)
        ctx.task_id, ctx.task_attempt = row["id"], row["_attempt"]
        ctx.task_contract, ctx.current_chat_id = row["task_contract"], 1
        ctx.task_model_override = MODEL
        ctx.budget_drive_root = str(root)
        ctx.owner_wait_callback = lambda *_a, **_kw: pytest.fail("the pause must be cold")
        ctx.model_wait_context = current_model_wait()
        ctx.model_wait_context.tool_context = ctx
        ctx.task_started_at = started_at
        agent._restore_saved_clocks(ctx, row)
        return registry, ctx.context_fit_plan.messages_for("low")

    def run(registry, messages):
        return loop.run_llm_loop(messages, registry, initial.llm, initial.drive_logs, lambda *_a, **_kw: None,
                                 queue.Queue(), task_type="task", task_id=task_id, drive_root=root,
                                 event_queue=events, budget_remaining_usd=5.0)

    # One accepted reply, possibly with intermediate work beside its synthetic read.
    # The read asks for its whole body explicitly, so Low delivers it whole (an unasked body would share the
    # measured eighth and the checkpoint would hold only a head+tail view).
    body = "A chosen read. " * 14_000 + "END OF SYNTHETIC READ"
    reply = result()
    reply["message"] = {"role": "assistant", "content": intermediate, "tool_calls": [{
        "id": "resume-read", "type": "function", "function": {"name": "read_file",
        "arguments": '{"path":"synthetic.txt","max_chars":%d}' % len(body)}}]}
    reply["usage"]["input_tokens"] = 76_000
    gateway.results = [reply]
    reads = []
    first, seed = fresh(task, started_at=actor._task_started_ts)

    def read_once(name, _args):
        assert name == "read_file" and not reads
        reads.append(name)
        return ToolResult(status="ok", code="OK", text=body)

    monkeypatch.setattr(first, "execute_result", read_once)
    save = working_checkpoint.save_or_log

    def pause_after_save(limit, boundary):
        saved = save(limit, boundary)
        if boundary == "post_batch":
            checkpoint = working_checkpoint.read_working(root, task_id, task["_attempt"])[1]
            assert checkpoint["working"]["boundary"] == "post_batch"
            assert any(row.get("tool_call_id") == "resume-read" and body in row["content"]
                       for row in checkpoint["messages"])
            requested = request_owner_pause(task_id, request_id="capacity-scene-pause")
            assert requested["ok"], requested
        return saved

    with monkeypatch.context() as before_pause:
        before_pause.setattr(working_checkpoint, "save_or_log", pause_after_save)
        try:
            with pytest.raises(budget_pause.BudgetPauseRequested) as exc:
                run(first, seed)
        finally:
            budget_pause.end_dispatch_fence(task_id)
    paused = exc.value.pause
    assert paused["rail"] == budget_pause.RAIL_OWNER_PAUSE and paused["source_ref"]
    assert reads == ["read_file"] and len(gateway.creates) == 1
    before_dispatches = len(dispatched_attempts(root))
    assert before_dispatches == 1

    # The supervisor parks its actual source, grants the same task, and assigns it to a queue-only worker.
    supervisor = _supervisor_ctx(root, workers, supervisor_queue, [], [])
    install_exact_budget_pause(supervisor, task_id, budget_pause.exact_pause_marker(paused)["checkpoint"])
    assert task_id not in workers.RUNNING
    assert budget_pause.budget_pause_row(root, task_id)["state"] == budget_pause.STATE_PAUSED
    grant = supervisor_queue.resume_budget_paused_task(task_id)
    assert grant["ok"] and grant["exact_continuation"], grant
    sent = []
    _idle_worker(workers, sent)
    workers.assign_tasks()
    [assigned] = sent
    assert assigned["id"] == task_id and assigned["_attempt"] == task["_attempt"]

    # Read a smaller, explicitly INPUT-only capability for the new worker. Its start receives no tool result.
    usable = 100_000
    with task_model_wait_scope(task=assigned, drive_root=root, event_queue=events, worker_slot_held=True):
        resumed, bare = fresh(assigned, started_at=agent._settle_start_origin(assigned))
        assert resumed._ctx.task_started_at == first._ctx.task_started_at
        assert body not in str(bare)
        monkeypatch.setattr(resumed, "execute_result", lambda *_a: pytest.fail("the read was replayed"))
        monkeypatch.setattr(gateway, "create_model_operation", lambda *_a, **_kw: pytest.fail("Resume sent a model request"))
        text, usage, trace = run(resumed, bare)
    consumed = budget_pause.budget_pause_row(root, task_id)
    assert consumed["state"] == budget_pause.STATE_RESUMED and consumed["pause_id"] == paused["pause_id"]
    assert usage["budget_pause_resume"]["grant_id"] == consumed["grant"]["grant_id"]
    assert len(dispatched_attempts(root)) == before_dispatches
    assert any(row.get("tool_call_id") == "resume-read" and body in row["content"] for row in resumed._ctx.messages)

    slot = usage[SIZE_REFUSAL_KEY]
    assert slot["basis"] == "known_window_prediction" and slot["book"] > 0
    assert slot["capacity"] - slot["reserve"] == usable
    assert slot["tokens"] - slot["book"] <= usable < slot["tokens"]
    notice_row = usage["host_notice_row"]
    return SimpleNamespace(task_id=task_id, usage=usage, text=text, notice_row=notice_row,
                           outcome=derive_loop_outcome(text, usage, trace))



def refused_start_row():
    """The row of a start refused on an input limit, as ``agent_dispatch`` writes it (measured, no handbook)."""
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from ouroboros.context_view_facts import refusal_route
    from ouroboros.context_window import WindowLimit, WindowRecord

    unfit = context_fit.MinimumViewUnfit("cannot fit", fixed_tokens=260_000, memory_tokens=40_000, reserve_tokens=24_576,
                                         window_tokens=296_576, ratio=1.0)
    limit = WindowLimit(272_000, "input", "provider_metadata", "2026-11-29T10:00:00+00:00")
    refusal_route(unfit, {"model": "synthetic/model"}, WindowRecord("scene", input=limit, reserve=24_576))
    return _context_capacity_terminal(unfit)[1]["host_notice_row"]


def advised_start_row(root, monkeypatch, *, editable=True):
    """A synthetic text start refused by the real fitter, with the advice computed before the normal notice."""
    from ouroboros import capability_evidence
    from ouroboros.agent_dispatch import _context_capacity_terminal
    from tests._context_start_testing import build_minimum_view

    with monkeypatch.context() as patch:
        patch.setattr(capability_evidence, "canonical_evidence_root", lambda: root)
        with pytest.raises(context_fit.MinimumViewUnfit) as raised:
            source = capability_evidence.SOURCE_USER_SETTING if editable else capability_evidence.SOURCE_PROVIDER_METADATA
            build_minimum_view(root, patch, "memory", window_source=(source, ""))
    unfit = raised.value
    assert unfit.memory_measured and unfit.retry_limit_tokens is not None
    return _context_capacity_terminal(unfit)[1]["host_notice_row"], unfit


def ended_call_row():
    """The row of an opened call its window ended at the next connection, as ``realtime_setup`` writes it."""
    from dataclasses import asdict

    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.realtime_setup import session_refusal_notice

    facts = RouteFacts(296_576, None, 24_576, "estimator", "synthetic", "2026-11-29")
    return session_refusal_notice(SimpleNamespace(
        _session_opened=True, turn=SimpleNamespace(engine="Synthetic · Voice", native_model="synthetic-voice"),
        trace={"fit_refusal": {"route_facts": asdict(facts), "detail": "", "fit": {"measurement": {
            "estimated_input_tokens": 300_000, "response_reserve_tokens": 24_576, "capacity_total_tokens": 296_576}}}}))
