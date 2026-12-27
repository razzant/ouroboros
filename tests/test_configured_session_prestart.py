"""Charter pre-start contracts: definite refusals terminal at $0, ambiguity wakes.

Ported f9356572 test contracts, rewritten for the pre-start seam (sprint plan
SS8): a typed refusal that provably left no run behind ends the child unrun and
typed before any model round; anything ambiguous wakes the model instead.
"""

import json
from types import SimpleNamespace

import pytest

from ouroboros.delegate_shared import _fail, delegate_result
from ouroboros.tools.tool_result import ToolResult

from tests.test_available_subagents_runtime import _session_row, _settings, _snapshot
from tests._store_shared import read_result


@pytest.mark.parametrize(("reason", "extra"), [
    ("credential_pool_exhausted", {}),
    ("subscription_window_exhausted", {}),
    # #882: an argument the host judged BEFORE the daemon call. The reason stays
    # OUT of the frozenset on purpose — the same string is also returned after a
    # gateway call, where a run may exist and only the marker separates the two.
    ("directory_execution_unavailable", {"definitely_unrun": True}),
])
def test_definite_configured_session_start_refusal_terminalizes_before_llm(
    monkeypatch, tmp_path, reason, extra,
):
    # Ported f9356572 contract (rewritten for the pre-start seam): a typed
    # refusal that provably left no run behind ends the child unrun and typed
    # at $0 — bootstrap returns an empty wake and the agent's terminal gate
    # takes over, so no model round ever exists.
    import ouroboros.subagent_runtime as runtime
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    monkeypatch.setattr(runtime, "exact_start", lambda _ctx, _prompt, _spec: _fail(
        "delegate_start", reason, "the route refused this start",
        reset_at="2030-01-01T00:00:00Z", **extra,
    ))
    monkeypatch.setattr(
        runtime, "current_subagent_alternatives", lambda _exclude: [],
    )
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    ctx = SimpleNamespace(
        task_id="child-refused", drive_root=tmp_path,
        budget_drive_root=str(tmp_path), task_metadata={},
    )
    dispatch = SimpleNamespace(
        executor="harness", blocked=False,
        executor_resolution=SimpleNamespace(route=SimpleNamespace(route_id="codex")),
    )
    task = {"id": "child-refused", "configured_subagent": snapshot,
            "task_contract": {"objective": "Build"}}
    assert bootstrap_before_context(ctx, task, dispatch) == ""
    assert ctx._configured_startup_refusal["reason"] == reason
    assert ctx._configured_startup_refusal["reset_at"] == "2030-01-01T00:00:00Z"
    assert task["subagent_availability"]["route_kind"] == "agent_session"
    assert task["subagent_availability"]["host_fallback"] is False


def test_a_refused_start_is_recorded_blocked_not_as_an_unused_substrate(monkeypatch, tmp_path):
    """Audit 05.11 item 5: refused starts were recorded ``harness``, so the completion seam read their zero runs
    as ``delegated_substrate_unused``. A refused start records ``blocked`` with the refusal in the delta and
    keeps the route that refused (the finished card's terminal frame reads it); a started leaf keeps its own."""
    import ouroboros.subagent_runtime as runtime
    from ouroboros.agent_dispatch import _blocked_executor_terminal
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.subagent_dispatch_notes import _fill_executor_blocked_caps
    from ouroboros.subagents import envelope_from_task

    monkeypatch.setattr(runtime, "exact_start", lambda _ctx, _prompt, _spec: _fail(
        "delegate_start", "credential_pool_exhausted", "the route refused this start"))
    monkeypatch.setattr(runtime, "current_subagent_alternatives", lambda _exclude: [{"subagent_id": "api-scout"}])
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    dispatch = SimpleNamespace(executor="harness", blocked=False,
                               executor_resolution=SimpleNamespace(route=SimpleNamespace(route_id="codex")))

    def child(task_id):
        ctx = SimpleNamespace(task_id=task_id, drive_root=tmp_path, budget_drive_root=str(tmp_path), task_metadata={})
        return ctx, {"id": task_id, "configured_subagent": snapshot, "task_contract": {"objective": "Build"},
                     "budget_drive_root": str(tmp_path), "requested_executor": "harness",
                     "effective_executor": "harness", "executor_route": "codex",
                     "capability_delta": {"effective_executor": "harness", "reduced": False, "reduction_reasons": []}}

    ctx, task = child("child-refused")
    assert bootstrap_before_context(ctx, task, dispatch) == ""
    cap_info = {}
    _fill_executor_blocked_caps(ctx, cap_info, dispatch, task)
    assert (task["effective_executor"], task["executor_route"]) == ("blocked", "codex")
    assert task["capability_delta"]["reduced"] is True
    assert task["capability_delta"]["reduction_reasons"] == ["credential_pool_exhausted"]
    assert cap_info["executor_blocked_route"] == "codex"  # the live frame names the route that refused
    envelope = envelope_from_task(task, status="failed")
    assert (envelope["effective_executor"], envelope["executor_route"]) == ("blocked", "codex")
    assert "delegated_substrate_unused" not in (envelope["capability_delta"].get("substrate_disclosures") or [])
    text, usage, _trace = _blocked_executor_terminal(cap_info, task)
    assert "the route refused this start" in text and "api-scout" in text and "NOT run" in text
    assert (usage["unavailable_reason"], usage["host_fallback"], usage["terminal_origin"], usage["reason_code"]) == (
        "credential_pool_exhausted", False, "host_notice", "subagent_executor_unavailable")

    # The text names the alternative and the exact read of this task's record; the row stays whole in the usage.
    assert 'get_task_result(task_id="child-refused", authority_fields=["subagent_availability"])' in text
    assert usage["alternatives"] == [{"subagent_id": "api-scout"}]

    # Quiet: a leaf the host started keeps its record, and zero runs at completion stay an honest disclosure.
    ctx, task = child("child-started")
    cap_info = {}
    _fill_executor_blocked_caps(ctx, cap_info, dispatch, task)
    assert cap_info == {} and (task["effective_executor"], task["executor_route"]) == ("harness", "codex")
    envelope = envelope_from_task(task, status="completed")
    assert "delegated_substrate_unused" in envelope["capability_delta"]["substrate_disclosures"]


def test_a_refused_start_names_its_alternatives_and_leaves_their_rows_to_the_record(monkeypatch, tmp_path):
    """Owner, 27.11.2026: the notice no longer repeats every configured row with its description (14 040 characters
    on one install, the roster the parent already holds). It names the alternatives recorded at this refusal, quoted
    as the scheduler takes them, and the exact read of their rows; the usage and the recorded
    ``subagent_availability`` keep them whole, and the parent's registered reader returns them. Without the task's
    address the notice names them only; without alternatives it says nothing about them, as before."""
    import ouroboros.subagent_runtime as runtime
    from ouroboros.agent_dispatch import executor_blocked_outcome
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.subagents import SubagentExecutorResolution
    from ouroboros.task_results import write_task_result
    from tests.test_task_result_authority_fields import _ctx, _read

    advice = {name: f"The owner's own advice for {name}: when to use it and how to brief it. " * 8
              for name in ("agy=gemini-4-neon-xhigh", "ollama=qwen4 (local)")}
    rows = [{"subagent_id": name, "recommended_use": text, "route_kind": "agent_session", "target_id": name,
             "availability": "check_at_dispatch"} for name, text in advice.items()]
    monkeypatch.setattr(runtime, "exact_start", lambda _ctx, _prompt, _spec: _fail(
        "delegate_start", "credential_pool_exhausted", "Every account of this route is spent.", definitely_unrun=True))
    monkeypatch.setattr(runtime, "current_subagent_alternatives", lambda _exclude: [dict(row) for row in rows])
    ctx = SimpleNamespace(task_id="child", drive_root=tmp_path, budget_drive_root=str(tmp_path), task_metadata={})
    task = {"id": "child", "configured_subagent": _snapshot(_settings(_session_row()), "session-builder"),
            "task_contract": {"objective": "Critique"}, "budget_drive_root": str(tmp_path)}
    assert bootstrap_before_context(ctx, task, SimpleNamespace(executor="harness", blocked=False)) == ""
    refusal = SubagentExecutorResolution(requested="harness", executor="blocked", reason="credential_pool_exhausted")
    text, usage = executor_blocked_outcome(refusal, availability=task["subagent_availability"], task_id="child")
    assert all(json.dumps(name) in text for name in advice)
    assert 'get_task_result(task_id="child", authority_fields=["subagent_availability"])' in text
    assert "Every account of this route is spent." in text and "NOT run" in text
    assert not any(words[:40] in text for words in advice.values())  # no description is repeated
    assert usage["alternatives"] == rows and task["subagent_availability"]["alternatives"] == rows

    parent = _ctx(tmp_path)  # the parent's own registered reader, on the child's record
    write_task_result(parent.drive_root, "child", "failed", result=text, terminal_origin="host_notice",
                      parent_task_id="parent", root_task_id="parent",
                      subagent_availability=task["subagent_availability"])
    result, view = _read(parent, authority_fields=["subagent_availability"])
    assert result.status == "ok" and view["authority"]["subagent_availability"]["alternatives"] == rows

    unaddressed, _usage = executor_blocked_outcome(refusal, availability=task["subagent_availability"])
    assert all(json.dumps(name) in unaddressed for name in advice) and "get_task_result" not in unaddressed
    bare, _usage = executor_blocked_outcome(refusal, availability={"alternatives": []}, task_id="child")
    assert "alternatives" not in bare and "get_task_result" not in bare


@pytest.mark.parametrize("reason", ["registration_busy", "execution_snapshot_failed"])
def test_a_start_refused_for_its_working_folder_says_so_and_offers_no_other_model(monkeypatch, tmp_path, reason):
    """The producer refused the start while it prepared the child's working folder (its registration hold, its
    private copy) and says so (``workspace_unprepared``): no request to start its model was sent. The parent's notice
    states just that in place of "its route cannot run", says it proves nothing about the route or a sign-in and
    names no other model; the record keeps the alternatives whole, the card leads with the start that was not sent
    and its cause, and the trace names that one cause. The same code without the producer's word reads as before:
    the notice follows what the producer recorded, never a reason's name."""
    import ouroboros.subagent_runtime as runtime
    from ouroboros.agent_dispatch import _blocked_executor_terminal, executor_blocked_outcome
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.subagent_dispatch_notes import _fill_executor_blocked_caps
    from ouroboros.subagents import SubagentExecutorResolution

    rows = [{"subagent_id": "helper-b", "route_kind": "agent_session", "target_id": "agy=model-b"}]
    detail = "Could not take the lock for registering this folder: the lock was not free in time. Nothing was sent."
    monkeypatch.setattr(runtime, "exact_start", lambda _ctx, _prompt, _spec: _fail(
        "delegate_start", reason, detail, definitely_unrun=True, workspace_unprepared=True))
    monkeypatch.setattr(runtime, "current_subagent_alternatives", lambda _exclude: [dict(row) for row in rows])
    ctx = SimpleNamespace(task_id="child", drive_root=tmp_path, budget_drive_root=str(tmp_path), task_metadata={})
    task = {"id": "child", "configured_subagent": _snapshot(_settings(_session_row()), "session-builder"),
            "task_contract": {"objective": "Critique"}, "budget_drive_root": str(tmp_path)}
    assert bootstrap_before_context(ctx, task, SimpleNamespace(executor="harness", blocked=False)) == ""
    assert task["subagent_availability"]["workspace_unprepared"] is True, "the producer's word rides the record"
    cap_info = {}
    _fill_executor_blocked_caps(ctx, cap_info, None, task)
    text, usage, trace = _blocked_executor_terminal(cap_info, task)  # the child's own $0 terminal
    assert text.startswith(f"⚠️ SUBAGENT_UNAVAILABLE: this subagent could not start: Ouroboros could not prepare its "
                           f"working folder ({reason}), so no request to start its model was sent. {detail}"), text
    assert "NOT run and spent nothing" in text and text.endswith(
        "By itself this says nothing about whether its route is available or needs a new sign-in; this subagent can be "
        "scheduled again once the cause above is cleared."), text
    assert "route cannot run" not in text and "alternatives" not in text and "helper-b" not in text, text
    assert (usage["reason_code"], usage["unavailable_reason"], usage["host_fallback"]) == (
        "subagent_workspace_unprepared", reason, False)
    assert trace["reasoning_notes"] == ["subagent_workspace_unprepared"], "one cause per record"
    assert usage["alternatives"] == rows and task["subagent_availability"]["alternatives"] == rows
    record = {"status": "failed", "reason_code": usage["reason_code"], "outcome_axes": {"execution": {
        "status": usage["execution_status"], "reason_code": usage["reason_code"]}}}
    assert _completion_verdict(record, {}) == "No start sent: working folder not prepared; nothing was spent."
    unmarked = {key: value for key, value in task["subagent_availability"].items() if key != "workspace_unprepared"}
    plain, plain_usage = executor_blocked_outcome(
        SubagentExecutorResolution(requested="harness", executor="blocked", reason=reason), availability=unmarked,
        task_id="child")
    assert f"its route cannot run: {reason}" in plain and '"helper-b"' in plain, plain
    assert plain_usage["reason_code"] == "subagent_executor_unavailable"
    both, both_usage = executor_blocked_outcome(  # the folder's word outranks the inputs' (never stamped together)
        SubagentExecutorResolution(requested="harness", executor="blocked", reason=reason),
        availability={**task["subagent_availability"], "inputs_unprepared": True}, task_id="child")
    assert (both, both_usage["reason_code"]) == (text, "subagent_workspace_unprepared")


@pytest.mark.parametrize("payload", [
    # A custody handle means a run may exist: never a $0 terminal.
    {"status": "refused", "reason": "credential_pool_exhausted", "run_id": "run-x"},
    {"status": "refused", "reason": "daemon_unreachable",
     "pending_invocation_id": "inv-1"},
    {"status": "started_uncustodied", "run_id": "run-x", "pending_invocation_id": "inv-1"},
    # The producer's words that nothing was sent yield to a handle too.
    {"status": "refused", "reason": "readonly_inputs_unavailable", "definitely_unrun": True,
     "inputs_unprepared": True, "pending_invocation_id": "inv-1"},
    # Unparseable output proves nothing about the run's absence.
    "not-json-at-all",
])
def test_startup_refusal_classifier_preserves_ambiguous_wakes(
    monkeypatch, tmp_path, payload,
):
    # Ported f9356572 B4 contract (in spirit): a false "spent nothing" terminal
    # over a possibly-live run is the one direction the classification must
    # never fail toward — everything ambiguous wakes the model instead.
    import ouroboros.subagent_runtime as runtime
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    started = (delegate_result(payload) if isinstance(payload, dict)
               else ToolResult(status="ok", code="OK", text=payload))
    monkeypatch.setattr(runtime, "exact_start", lambda _ctx, _prompt, _spec: started)
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    ctx = SimpleNamespace(
        task_id="child-ambiguous", drive_root=tmp_path,
        budget_drive_root=str(tmp_path), task_metadata={},
    )
    dispatch = SimpleNamespace(
        executor="harness", blocked=False,
        executor_resolution=SimpleNamespace(route=SimpleNamespace(route_id="codex")),
    )
    task = {"id": "child-ambiguous", "configured_subagent": snapshot,
            "task_contract": {"objective": "Build"}}
    out = bootstrap_before_context(ctx, task, dispatch)
    assert out != ""
    parsed = json.loads(out)
    assert parsed["status"] == "configured_session_startup_fault"
    assert getattr(ctx, "_configured_startup_refusal", None) is None
    if isinstance(payload, dict):
        assert parsed["startup"] == payload  # the live handle or retry identity reaches supervision unchanged
    if isinstance(payload, dict) and payload.get("status") == "started_uncustodied":
        # A possibly-live run must also fence a false zero-run claim.
        assert ctx._configured_actor_bootstrap["physical_started"] is True

def test_blocked_session_bootstrap_terminals_unrun_with_alternatives(monkeypatch, tmp_path):
    # Charter D2 (owner 2026-08-28, N2=A): a route that is blocked AT DISPATCH
    # ends the child unrun and typed at $0 — no model episode, no metered
    # fallback. The bootstrap returns an empty wake and stashes the typed
    # refusal; agent._prepare_task_context turns it into the existing
    # executor-blocked terminal. The dc4c0204 non-empty wake retired with this.
    from ouroboros import delegate_custody as custody
    import ouroboros.subagent_runtime as runtime
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    alternatives = [{
        "subagent_id": "api-scout", "route_kind": "api_model",
        "target_id": "google/gemini-3.7-flash", "availability": "check_at_dispatch",
    }]
    monkeypatch.setattr(
        runtime, "current_subagent_alternatives", lambda _exclude: list(alternatives),
    )
    ctx = SimpleNamespace(
        task_id="child1",
        drive_root=tmp_path,
        budget_drive_root=str(tmp_path),
        task_metadata={
            "root_task_id": "root",
            "parent_task_id": "root",
            "delegation_role": "subagent",
            "budget_drive_root": str(tmp_path),
        },
    )
    dispatch = SimpleNamespace(
        blocked=True,
        executor_resolution=SimpleNamespace(
            reason="subscription_window_exhausted", reset_at="2030-01-01T00:00:00Z",
        ),
    )
    task = {"id": "child1", "configured_subagent": snapshot}
    assert bootstrap_before_context(ctx, task, dispatch) == ""
    assert ctx._configured_startup_refusal == {
        "reason": "subscription_window_exhausted",
        "reset_at": "2030-01-01T00:00:00Z",
        "requested": "harness",
        "detail": "",  # a blocked route carries no producer sentence; a refused provision does (#1241)
    }
    availability = task["subagent_availability"]
    assert {key: availability[key] for key in (
        "status", "reason", "reset_at", "alternatives", "host_fallback", "route_kind",
    )} == {
        "status": "unavailable",
        "reason": "subscription_window_exhausted",
        "reset_at": "2030-01-01T00:00:00Z",
        "alternatives": alternatives,
        "host_fallback": False,
        "route_kind": "agent_session",
    }
    # The frozen route/work-order authority still exists (recovery/economics
    # readers consume it), and the blocked fact is durable custody evidence.
    bootstrap = ctx._configured_actor_bootstrap
    assert bootstrap["selected_subagent_id"] == "session-builder"
    assert len(bootstrap["work_order_fingerprint"]) == 64
    rows = [json.loads(line) for line in custody.event_log_path(tmp_path).read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["type"] == "delegate_run_configured_startup_fault"
    assert rows[-1]["reason"] == "subscription_window_exhausted"
    assert rows[-1]["host_fallback"] is False


@pytest.mark.parametrize("declared,reason,explanation", [
    ([], "model_context_capability_unread", "unknown; nothing was sent"),
    ([{"method": "POST", "path": "/v2/runs", "parameters": []}],
     "model_context_unsupported", "Update Claudexor"),
])
def test_scheduled_cursor_context_refusal_explains_the_remedy_without_another_engine_read(
        monkeypatch, tmp_path, declared, reason, explanation):
    from unittest.mock import Mock, call

    from ouroboros import subagent_runtime as runtime
    from ouroboros.agent_dispatch import _blocked_executor_terminal
    from ouroboros.subagent_bootstrap import bootstrap_before_context
    from ouroboros.subagent_dispatch_notes import _fill_executor_blocked_caps
    from tests._delegated_transport_shared import CURSOR_CONTEXT_SELECTOR

    gateway = Mock(spec=["agent_capabilities", "operations", "close"])
    gateway.agent_capabilities.return_value = {"runControlKeys": ["strictModel"]}
    gateway.operations.return_value = declared
    monkeypatch.setattr("ouroboros.execution_domain.native_gateway", lambda **_kw: gateway)
    monkeypatch.setattr(runtime, "current_subagent_alternatives", lambda _exclude: [])
    start = Mock(side_effect=AssertionError("a pre-admission refusal must not start a run"))
    monkeypatch.setattr(runtime, "exact_start", start)
    row = _session_row(target=f"cursor={CURSOR_CONTEXT_SELECTOR}")
    del row["effort"]  # The chosen window already names its level.
    snapshot = _snapshot(_settings(row), "session-builder")
    task = {"id": "cursor-blocked", "configured_subagent": snapshot, "budget_drive_root": str(tmp_path)}
    ctx = SimpleNamespace(task_id=task["id"], drive_root=tmp_path, budget_drive_root=str(tmp_path), task_metadata={})

    dispatch = runtime.resolve_configured_actor_dispatch(task, task_type="task")
    assert dispatch.blocked and dispatch.executor_resolution.reason == reason
    task.update(dispatch.record_fields())
    assert bootstrap_before_context(ctx, task, dispatch) == ""
    cap_info = {}
    _fill_executor_blocked_caps(ctx, cap_info, dispatch, task)
    text, usage, _trace = _blocked_executor_terminal(cap_info, task)

    assert reason in text and explanation in text
    assert "choose Default under Context in Settings › Agents" in text
    assert usage["unavailable_reason"] == reason and usage["host_fallback"] is False
    assert gateway.mock_calls == [call.agent_capabilities(), call.operations(), call.close()]
    start.assert_not_called()


def test_fence_outranks_the_blocked_terminal_and_carries_the_route_fact(
    monkeypatch, tmp_path,
):
    # Charter F6 conjunction (grok triad finding): a durable zero-run fence over
    # a BLOCKED dispatch must ride the episode — never the $0 terminal — and the
    # wake receipt must carry the typed route_blocked facts visibly.
    import ouroboros.subagent_bootstrap as bootstrap_module
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    monkeypatch.setattr(
        bootstrap_module, "_durable_zero_run_receipt",
        lambda _ctx, gap_reasons=None: {
            "zero_run_decision": "incomplete", "zero_run_basis": "recorded earlier",
        },
    )
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    ctx = SimpleNamespace(
        task_id="child-fenced", drive_root=tmp_path,
        budget_drive_root=str(tmp_path), task_metadata={},
    )
    dispatch = SimpleNamespace(
        blocked=True,
        executor_resolution=SimpleNamespace(
            reason="subscription_window_exhausted", reset_at="2030-01-01T00:00:00Z",
        ),
    )
    task = {"id": "child-fenced", "configured_subagent": snapshot,
            "task_contract": {"objective": "Build"}}
    raw = bootstrap_before_context(ctx, task, dispatch)
    assert raw != ""  # the fence WAKES; no unrun terminal over a possibly-lived run
    out = json.loads(raw)
    assert out["status"] == "configured_session_actor_ready"
    assert out["route_blocked"]["reason"] == "subscription_window_exhausted"
    assert out["route_blocked"]["reset_at"] == "2030-01-01T00:00:00Z"
    assert "not observed" in out["route_blocked"]["engine_pool"]
    assert getattr(ctx, "_configured_startup_refusal", None) is None


def test_definite_refusal_reaches_the_zero_dollar_terminal_without_a_model_round(
    monkeypatch, tmp_path,
):
    # End-to-end pin (fable triad finding): the pre-start refusal seam is glue
    # between two halves — this drives _handle_task_scoped and asserts the
    # model is NEVER called and the durable record is the typed $0 terminal.

    from ouroboros import agent as agent_module
    import ouroboros.subagent_runtime as runtime
    from tests.test_model_slot_role_model import _enqueue_through_supervisor

    # The agent's tool registry below can be the first importer of two modules that bind patched
    # names by value: ``tools.delegate`` re-exports ``exact_start`` and ``harness_maintenance``
    # imports ``ensure_owned_gateway``. Import them before the doubles, or a double imported
    # there outlives this test and later tests in the process run it (#2850).
    import ouroboros.harness_maintenance  # noqa: F401
    import ouroboros.tools.delegate  # noqa: F401

    monkeypatch.setenv("OUROBOROS_MODEL", "provider::main")
    monkeypatch.setattr(agent_module.OuroborosAgent, "_log_worker_boot_once", lambda self: None)
    monkeypatch.setattr("ouroboros.agent.build_llm_messages", lambda **kwargs: ([], {}))
    calls: list = []
    monkeypatch.setattr(agent_module, "run_llm_loop", lambda **kw: (
        calls.append(kw) or ("model ran", {}, {"reasoning_notes": [], "tool_calls": []})
    ))
    monkeypatch.setattr(runtime, "exact_start", lambda _ctx, _prompt, _spec: _fail(
        "delegate_start", "credential_pool_exhausted", "no credential profile is available",
        reset_at="2030-01-01T00:00:00Z",
    ))
    monkeypatch.setattr(runtime, "current_subagent_alternatives", lambda _x: [])
    import ouroboros.subagents as subagents
    monkeypatch.setattr(subagents, "route_health", lambda *_a, **_k: ("", ""))
    import ouroboros.claudexor_daemon as daemon
    monkeypatch.setattr(daemon, "ensure_owned_gateway", lambda: SimpleNamespace(close=lambda: None))

    repo = tmp_path / "repo"; repo.mkdir()
    drive = tmp_path / "drive"; drive.mkdir()
    pinned = _enqueue_through_supervisor(tmp_path / "sched", monkeypatch, executor="harness")
    pinned.update({"id": "pinned-refused", "chat_id": 1, "drive_root": str(drive)})
    agent = agent_module.OuroborosAgent(agent_module.Env(repo_dir=repo, drive_root=drive))
    agent.tools.available_tools = lambda: ["delegate_start", "delegate_wait", "delegate_cancel"]
    agent._handle_task_scoped(dict(pinned))

    assert calls == [], "a definite pre-start refusal must never reach the model"
    record = read_result(drive, "pinned-refused")
    assert float(record.get("cost_usd") or 0.0) == 0.0
    assert "NOT run and spent nothing" in str(record.get("result") or "")


def test_blocked_fault_row_is_visible_attempt_evidence(monkeypatch, tmp_path):
    # Delta finding D1: the fault row must carry the delegate_run prefix or
    # delegate_custody._iter_rows prefilters it into a dead letter — a
    # fenced-blocked child would then be falsely accused of never attempting.
    import ouroboros.subagent_runtime as runtime
    from ouroboros.delegate_evidence import task_execution_evidence
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    monkeypatch.setattr(
        runtime, "current_subagent_alternatives", lambda _exclude: [],
    )
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    ctx = SimpleNamespace(
        task_id="child-fault-evidence", drive_root=tmp_path,
        budget_drive_root=str(tmp_path), task_metadata={},
    )
    dispatch = SimpleNamespace(
        blocked=True,
        executor_resolution=SimpleNamespace(
            reason="subscription_window_exhausted", reset_at="",
        ),
    )
    task = {"id": "child-fault-evidence", "configured_subagent": snapshot,
            "task_contract": {"objective": "Build"}}
    assert bootstrap_before_context(ctx, task, dispatch) == ""
    evidence = task_execution_evidence(tmp_path, "child-fault-evidence")
    assert evidence["delegate_start_attempted"] is True


def _started_actor_ctx(tmp_path):
    return SimpleNamespace(
        task_id="actor-started",
        drive_root=tmp_path,
        budget_drive_root=str(tmp_path),
        _configured_actor_bootstrap={
            "physical_started": True,
            "exact_start_pending": False,
            "route_available": True,
            "selected_subagent_id": "session-a",
            "work_order_fingerprint": "a" * 64,
        },
    )


@pytest.mark.parametrize("failure", ["marker", "raise"])
def test_unreadable_custody_projects_unknown_not_clean(tmp_path, monkeypatch, failure):
    # Final-gate finding (sol+fable converged): unreadable custody evidence on
    # a STARTED actor must project typed unknown — never None, which every
    # consumer (finalization nudge, terminal projection) reads as clean.
    import ouroboros.delegate_evidence as evidence_mod
    from ouroboros.subagent_bootstrap import (
        actor_first_terminal_projection,
        actor_first_unresolved_fact,
    )

    if failure == "marker":
        monkeypatch.setattr(
            evidence_mod, "task_execution_evidence",
            lambda _root, _tid: {"evidence_read_failed": True},
        )
    else:
        def _boom(_root, _tid):
            raise OSError("custody log unreadable")
        monkeypatch.setattr(evidence_mod, "task_execution_evidence", _boom)

    ctx = _started_actor_ctx(tmp_path)
    fact = actor_first_unresolved_fact(ctx, drive_root=tmp_path)
    assert fact == {
        "status": "unknown",
        "reason": "evidence_read_failed",
        "route_available": True,
    }
    # No invented counts: unknown means the log may hold a settled run.
    assert "delegated_runs_started" not in fact

    projected, usage_out, _trace = actor_first_terminal_projection(
        ctx, {"id": "actor-started"}, {}, {}, tmp_path,
    )
    assert projected is not None and projected["status"] == "unknown"
    assert usage_out["actor_first_terminal"]["reason"] == "evidence_read_failed"


def test_failure_state_truncation_is_disclosed(tmp_path, monkeypatch):
    # Final-gate finding (sol): the terminal fact bounds failure states at 12
    # like the acceptance projection — bounded but DISCLOSED, never silent.
    import ouroboros.delegate_evidence as evidence_mod
    from ouroboros.subagent_bootstrap import actor_first_unresolved_fact

    monkeypatch.setattr(
        evidence_mod, "task_execution_evidence",
        lambda _root, _tid: {
            "delegated_runs_started": 13,
            "delegated_runs_settled": 13,
            "delegated_runs_succeeded": 0,
            "delegated_runs_failed": 13,
            "delegated_run_failure_states": [f"state_{i:02d}" for i in range(13)],
        },
    )
    fact = actor_first_unresolved_fact(_started_actor_ctx(tmp_path), drive_root=tmp_path)
    assert fact["status"] == "incomplete"
    assert len(fact["delegated_run_failure_states"]) == 12
    assert fact["failure_states_omitted"] == 1


def test_all_failed_producer_binds_the_interrupted_first_attempt(tmp_path):
    # R2 (Astra): the parity fixture pre-sets the fact; this drives the REAL producer —
    # actual custody rows for an interrupted first run and a failed later run — and
    # asserts the all-failed aggregate binds the first attempt's own typed state, so
    # the sentence key and the card line read the producer's output, not a hand-set field.
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_bootstrap_identity import claim_initial_invocation
    from ouroboros.project_dialogue import _completion_verdict
    from ouroboros.subagent_bootstrap import actor_first_unresolved_fact
    from ouroboros.tool_error_words import first_attempt_cause_key

    ctx = SimpleNamespace(task_id="actor-interrupted", drive_root=tmp_path, budget_drive_root=tmp_path,
                          _configured_actor_bootstrap={"physical_started": True}, task_metadata={})
    with custody.actor_decision_lock(tmp_path, "actor-interrupted"):
        assert not claim_initial_invocation(tmp_path, "actor-interrupted", {"invocation_id": "initial"})
    for name, state in (("initial", "interrupted"), ("later", "failed")):
        assert custody.record_started(tmp_path, custody.RunCustody(
            task_id="actor-interrupted", run_id=name, invocation_id=name))
        assert custody.emit(tmp_path, custody.SETTLED, {"task_id": "actor-interrupted", "run_id": name, "state": state})
    fact = actor_first_unresolved_fact(ctx, task_id="actor-interrupted", drive_root=tmp_path)
    assert fact["status"] == "incomplete" and fact["reason"] == "delegated_runs_failed_without_success"
    assert fact["initial_execution"]["state"] == "interrupted"
    assert fact["initial_execution"]["run_id"] == "initial"
    assert first_attempt_cause_key({"actor_first_terminal": fact}) == "configured_actor_first_interrupted"
    record = {"status": "completed", "reason_code": "configured_actor_incomplete", "outcome_axes": {"execution": {
        "status": "degraded", "reason_code": "configured_actor_incomplete", "actor_first_terminal": fact}}}
    assert _completion_verdict(record, {}) == "First coding attempt interrupted."


def test_precustody_refusals_leave_a_durable_start_blocked_row(tmp_path):
    """D5 evidence collapse fix (owner 2026-08-30): every pre-custody refusal
    class in delegate_start_entry lands a START_BLOCKED row - without it the
    terminal evidence read "delegate_start never called" over a call the
    registry provably saw."""
    import ouroboros.subagent_runtime as runtime
    from ouroboros import delegate_custody as custody

    def _rows(root):
        custody._CUSTODY.clear()
        path = custody.event_log_path(root)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if '"delegate_run_start_blocked"' in line]

    ctx = SimpleNamespace(
        task_id="cfg-child", drive_root=tmp_path, budget_drive_root=str(tmp_path),
        task_metadata={},
        _configured_actor_bootstrap={"selected_subagent_id": "session-builder"},
    )
    out = runtime.delegate_start_entry(ctx, "do work", root="skill_payload")
    assert "configured_actor_resource_mismatch" in out.text
    reasons = [row["reason"] for row in _rows(tmp_path)]
    assert reasons == ["configured_actor_resource_mismatch"]

    out = runtime.delegate_start_entry(ctx, "do work", subagent_id="someone-else")
    assert "unknown_subagent_id" in out.text
    reasons = [row["reason"] for row in _rows(tmp_path)]
    assert reasons[-1] == "unknown_subagent_id"

    out = runtime.delegate_start_entry(ctx, "do work")
    assert "configured_work_order_unavailable" in out.text
    reasons = [row["reason"] for row in _rows(tmp_path)]
    assert reasons[-1] == "configured_work_order_unavailable"


def test_a_budget_continuation_never_pre_starts_the_leaf_again_and_hydrates_custody(monkeypatch, tmp_path):
    """#1196 review finding 1: a configured ``agent_session`` nanny that paused
    AFTER its leaf settled and its patch was disposed used to reach
    ``_pre_start_leaf`` again on Resume (no crash handoff, no unsettled custody),
    minting a second invocation with the original canonical assignment before
    the grant was consumed or the transcript restored. A same-ID budget
    continuation now bypasses the physical start, hydrates the durable custody
    facts onto the actor bootstrap and leaves any replacement to the model."""
    import ouroboros.delegate_evidence as evidence_mod
    import ouroboros.subagent_runtime as runtime
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    starts = []
    monkeypatch.setattr(runtime, "exact_start", lambda _ctx, prompt, _spec: (
        starts.append(prompt) or _fail("delegate_start", "start_probe", "probe")))
    monkeypatch.setattr(evidence_mod, "task_execution_evidence", lambda _root, _tid: {
        "delegated_runs_started": 1, "delegated_runs_settled": 1, "delegated_runs_succeeded": 1})
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    dispatch = SimpleNamespace(
        executor="harness", blocked=False,
        executor_resolution=SimpleNamespace(route=SimpleNamespace(route_id="codex")),
    )

    def _ctx():
        return SimpleNamespace(task_id="child-resumed", drive_root=tmp_path,
                               budget_drive_root=str(tmp_path), task_metadata={})

    task = {"id": "child-resumed", "configured_subagent": snapshot,
            "task_contract": {"objective": "Build"},
            "_budget_pause_resume": {"pause_id": "p1", "grant_id": "g1", "grant_generation": 1}}
    ctx = _ctx()
    receipt = json.loads(bootstrap_before_context(ctx, task, dispatch))
    assert starts == []  # no second physical invocation
    assert receipt["status"] == "configured_session_budget_continuation"
    assert receipt["continuation"] == {
        "delegated_runs_started": 1, "physical_start": "not_repeated", "custody_read": "ok",
        "liveness": "unobserved", "runs": [], "pending_invocations": []}
    bootstrap = ctx._configured_actor_bootstrap
    assert bootstrap["physical_started"] is True and bootstrap["exact_start_pending"] is False
    assert ctx._nanny_physical_activity_seed is True  # nanny economics see the adopted run
    assert not hasattr(ctx, "_configured_startup_refusal")  # never an unrun $0 terminal

    # Unreadable custody may hide a prior run: still no start, typed UNKNOWN fence.
    def _boom(_root, _tid):
        raise OSError("custody log unreadable")
    monkeypatch.setattr(evidence_mod, "task_execution_evidence", _boom)
    ctx_unknown = _ctx()
    receipt_unknown = json.loads(bootstrap_before_context(ctx_unknown, task, dispatch))
    assert starts == [] and receipt_unknown["continuation"]["custody_read"] == "failed"
    unknown = ctx_unknown._configured_actor_bootstrap
    assert unknown["zero_run_evidence_status"] == "unknown" and unknown["exact_start_pending"] is False
    assert unknown["physical_started"] is False

    # Control: the same task WITHOUT the continuation handoff pre-starts the exact leaf.
    task.pop("_budget_pause_resume")
    bootstrap_before_context(_ctx(), task, dispatch)
    assert len(starts) == 1 and "Build" in starts[0]


@pytest.mark.parametrize("gap", ["scratch_unavailable", ""])
def test_a_restored_settled_run_repeats_the_gap_its_start_request_recorded(monkeypatch, tmp_path, gap):
    """A budget continuation's first receipt lists a settled run beside the bare ``service_gap`` code its START_REQUESTED
    row kept (its ``request_event``); an unrelated value on the replayed body or none recorded adds nothing."""
    import ouroboros.delegate_custody_current as current
    import ouroboros.delegate_evidence as evidence_mod
    import ouroboros.subagent_runtime as runtime
    from ouroboros.subagent_bootstrap import bootstrap_before_context

    monkeypatch.setattr(runtime, "exact_start", lambda *_a: pytest.fail("a continuation never starts again"))
    monkeypatch.setattr(evidence_mod, "task_execution_evidence", lambda _root, _tid: {"delegated_runs_started": 1})
    run = SimpleNamespace(run_id="run-1", settled=True, terminal_state="succeeded", review_owned=False,
                          invocation_id="inv-1",
                          request_event={"request": {"service_gap": "service_directories_unavailable"},
                                         **({"service_gap": gap} if gap else {})})
    monkeypatch.setattr(current, "task_snapshot", lambda _root, _tid: {"runs": {"run-1": run}, "pending": []})
    dispatch = SimpleNamespace(executor="harness", blocked=False,
                               executor_resolution=SimpleNamespace(route=SimpleNamespace(route_id="codex")))
    task = {"id": "child-resumed", "configured_subagent": _snapshot(_settings(_session_row()), "session-builder"),
            "task_contract": {"objective": "Build"},
            "_budget_pause_resume": {"pause_id": "p1", "grant_id": "g1", "grant_generation": 1}}
    ctx = SimpleNamespace(task_id="child-resumed", drive_root=tmp_path, budget_drive_root=str(tmp_path), task_metadata={})
    receipt = json.loads(bootstrap_before_context(ctx, task, dispatch))
    listed, = receipt["continuation"]["runs"]
    assert (listed["run_id"], listed["settled"]) == ("run-1", True)
    assert listed.get("service_gap", "") == gap, listed


@pytest.mark.parametrize("receipt_kind", ["budget_resume", "bootstrap_already_claimed"])
@pytest.mark.parametrize("recorded", ["bound_saw_failed", "observed_failed", "bound_saw_running"])
def test_a_continuing_nannys_first_receipt_names_the_end_already_recorded_for_its_work(monkeypatch, tmp_path,
                                                                                      receipt_kind, recorded):
    """The nanny's first receipt after a budget Resume, and after a restart that found its first
    start already claimed, keeps what custody already records of how its accepted work ended: the end the read that
    bound it validated (a sweep saw the command fail), or the terminal custody observed and has not collected. It says
    so by that work's id, beside how delegate_wait collects it, and offers no live run; a binding read running claims
    no end. Read from the invocation's metadata in custody (no request body, no engine), nothing started or settled."""
    import ouroboros.delegate_evidence as evidence_mod
    import ouroboros.subagent_runtime as runtime
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_bootstrap_identity import claim_initial_invocation
    from ouroboros.subagent_bootstrap import _pre_start_leaf, append_startup_receipt, bootstrap_before_context

    monkeypatch.setattr(runtime, "exact_start", lambda *_a, **_k: pytest.fail("the saved start is never repeated"))
    monkeypatch.setattr(evidence_mod, "task_execution_evidence", lambda _root, _tid: {"delegated_runs_started": 1})
    snapshot = _snapshot(_settings(_session_row()), "session-builder")
    identity = {key: str(snapshot.get(key) or "") for key in ("selected_subagent_id", "config_fingerprint")}
    custody._CUSTODY.clear()
    assert custody.record_start_requested(tmp_path, run_id="", task_id="child-resumed", invocation_id="inv-first",
                                          idempotency_key="inv-first", max_seconds=60, request={"prompt": "Build"},
                                          project_id="", project_owned=False, route="codex", **identity)
    assert custody.record_started(tmp_path, custody.RunCustody(
        run_id="job-1", task_id="child-resumed", route_id="codex", invocation_id="inv-first", **identity),
        shape={"accepted_start_lookup": "found", **(
            {"accepted_start_state": "running" if recorded == "bound_saw_running" else "failed"}
            if recorded != "observed_failed" else {})})
    if recorded == "observed_failed":  # observed by its body, not yet collected: no settlement
        assert custody.emit(tmp_path, custody.TERMINAL_OBSERVED, {
            "run_id": "job-1", "task_id": "child-resumed", "state": "failed", "observation_seq": 1,
            "source_ref": {"sha256": "a" * 64}})
    custody._CUSTODY.clear()
    ctx = SimpleNamespace(task_id="child-resumed", drive_root=tmp_path, budget_drive_root=str(tmp_path),
                          task_metadata={})
    if receipt_kind == "budget_resume":
        dispatch = SimpleNamespace(executor="harness", blocked=False,
                                   executor_resolution=SimpleNamespace(route=SimpleNamespace(route_id="codex")))
        task = {"id": "child-resumed", "configured_subagent": snapshot, "task_contract": {"objective": "Build"},
                "_budget_pause_resume": {"pause_id": "p1", "grant_id": "g1", "grant_generation": 1}}
        wake = bootstrap_before_context(ctx, task, dispatch)
        receipt = json.loads(wake)
        assert receipt["status"] == "configured_session_budget_continuation", receipt
        [work] = receipt["continuation"]["runs"]
    else:
        claim_initial_invocation(tmp_path, "child-resumed", {"invocation_id": "inv-first", **identity})
        wake = _pre_start_leaf(ctx, {"id": "child-resumed", "configured_subagent": snapshot}, {})
        receipt = json.loads(wake)
        work = receipt["startup"]
        assert (receipt["status"], work["invocation_state"], work["physical_start"]) == (
            "configured_session_continuation", "started", "not_repeated"), receipt
    assert (work["run_id"], work.get("settled", False)) == ("job-1", False), work
    messages = []
    append_startup_receipt(SimpleNamespace(drive_root=tmp_path, budget_drive_root=str(tmp_path)), messages, wake)
    guidance = messages[0]["content"]
    assert "This saved episode is continuing; the host did not start another leaf." in guidance, guidance
    if recorded == "bound_saw_running":
        assert "accepted_start_state" not in work and "already ended" not in guidance, (work, guidance)
        assert "Liveness is unobserved." in guidance, guidance
        return
    if recorded == "bound_saw_failed":
        assert work["accepted_start_state"] == "failed" and not work.get("terminal_state"), work
        ended = "When the engine was read to bind it, the command it accepted had already ended (failed)."
    else:
        assert work["terminal_state"] == "failed" and "accepted_start_state" not in work, work
        ended = "Custody records that it had already ended (failed)."
    assert (f'For run_id "job-1": {ended} delegate_wait collects such an outcome; if collection is still pending, '
            "the call may wait. Otherwise liveness is unobserved.") in guidance, guidance
    assert not [row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.SETTLED], "nothing settles"
