"""Quota evidence at the main request's cross-model fallback boundary."""

from queue import Queue
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue
from tests._owner_continue_helpers import NONCE, _running_predecessor
from tests._store_shared import seed_result


@pytest.mark.parametrize("selected", ["trail-primary", "trail-east"])
@pytest.mark.parametrize("uncertain_last_route", [False, True])
@pytest.mark.parametrize("all_quota", [False, True])
def test_quota_proof_follows_the_refused_route_through_the_fallback_walk(
    tmp_path, monkeypatch, selected, uncertain_last_route, all_quota,
):
    from ouroboros import failure_classification, loop_llm_call as calls, loop_model_call as walk
    from ouroboros import model_slots, model_wait, primary_route_observation
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, record_quota_refusal
    from ouroboros.task_finalization import _terminal_resource_observation
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setenv("DRIVE_ROOT", str(tmp_path))
    slot = SimpleNamespace(task_metadata={})
    tools = SimpleNamespace(_ctx=slot)
    seen = []
    capture = None
    usage = {}
    messages = [{"role": "user", "content": "Read the trail report."}]

    def synthetic_send(llm, kwargs, *, model, **_):
        nonlocal capture
        seen.append(model)
        capture = PhysicalAttemptCapture(
            attempt_id=f"attempt-{len(seen)}", model=model, provider="claudexor",
            state="released", candidate_measurement_kind="canonical_json_v1",
        )
        problem = {"code": "subscription_window_exhausted", "message": "Synthetic refusal"}
        if model != selected:
            problem["code"] = "credential_pool_exhausted" if all_quota else "bad_request"
            if all_quota:
                problem["context"] = {"poolCause": "quota"}
        error = ClaudexorModelNotDispatched(
            problem,
            operation_id="accepted" if model == "trail-west" and uncertain_last_route else None,
        )
        error.physical_attempt_capture = capture
        error.presence_all_operations_not_started = True
        record_quota_refusal((), error)
        if model == selected:
            deferred = model_wait.ResourceDeferral("main")
            deferred.retain(None, error, {"model": model})
            slot._deferred_resource_refusal = deferred
        raise error

    def ask(model, rows):
        reply, cost = calls.call_llm_with_retry(
            None, rows, model, [], "low", 1, logs, "trail-work", 2, None, usage,
            task_type="task", task_attempt=2, attempt_cap=1, initial_messages=rows,
        )
        return reply, cost, "full"

    monkeypatch.setattr(calls, "_send_main_candidate", synthetic_send)
    monkeypatch.setattr(calls, "last_physical_attempt_capture", lambda: capture)
    monkeypatch.setattr(walk._loop(), "last_physical_attempt_capture", lambda: capture)
    monkeypatch.setattr(walk, "_route_candidates", lambda *args: [
        ("trail-east", "fallback:0", False, False), ("trail-west", "fallback:1", False, False),
    ])
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: None)
    monkeypatch.setattr(model_slots, "route_binding", lambda model, local, role, **kw: (model, local, role))
    monkeypatch.setattr(failure_classification, "attempts_per_model", lambda: 1)
    monkeypatch.setattr(primary_route_observation, "fallback_route_words", lambda slot, model, *args, **kw: model)
    monkeypatch.setattr(walk, "_route_follows", bool)
    monkeypatch.setattr(walk._loop(), "_task_deadline_epoch", lambda tools: None)
    monkeypatch.setattr(walk._loop(), "_rebind_context_fit_plan", lambda *args, **kw: (None, kw["start_mode"]))
    monkeypatch.setattr(walk.output_recovery, "trial_call", lambda call, restore: ask(call.active_model, call.messages))

    assert ask("trail-primary", messages)[0] is None
    result = walk._run_cross_model_fallback_chain(
        llm=None, ctx=slot, tools=tools, messages=messages, active_model="trail-primary",
        active_use_local=False, tool_schemas=[], active_effort="low", max_retries=1,
        drive_logs=logs, task_id="trail-work", round_idx=2, event_queue=None,
        accumulated_usage=usage, task_type="task", emit_progress=lambda *args, **kw: None,
        context_fit_plan=None, active_context_mode="full",
    )
    assert result[0] is None
    assert seen == ["trail-primary", "trail-east", "trail-west"]
    refusal = usage["resource_refusal"]
    assert refusal["model"] == selected
    assert refusal["physical_attempt_id"] == f"attempt-{seen.index(selected) + 1}"
    refusal["round"] = 2
    usage["terminal_origin"] = "host_notice"
    observation = _terminal_resource_observation(usage, "resource_refusal_no_resend", {"tool_calls": []}, 2)
    assert bool(observation.get("unstarted_request")) is (all_quota and not uncertain_last_route)


@pytest.mark.parametrize("earlier,extra_send,same_round,eligible", [
    ("subscription_window_exhausted", False, True, True),
    ("auth_required", False, True, False),
    ("subscription_window_exhausted", True, True, False),
    ("auth_required", False, False, True),
])
def test_only_current_round_physical_quota_refusals_count(earlier, extra_send, same_round, eligible):
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, record_quota_refusal
    from ouroboros.model_wait import RoundQuotaAttempt
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    def refusal(code, attempt_id):
        error = ClaudexorModelNotDispatched({"code": code})
        error.presence_all_operations_not_started = True
        error.physical_attempt_capture = PhysicalAttemptCapture(
            attempt_id=attempt_id, model="trail-model", provider="claudexor", state="released",
            candidate_measurement_kind="canonical_json_v1")
        return error

    usage = {}
    primary = RoundQuotaAttempt(usage, 1, 2)
    first = refusal(earlier, "first")
    chain = record_quota_refusal((), first)
    second = refusal("subscription_window_exhausted", "second")
    record_quota_refusal(chain, second)
    primary.seen.update(["first", "second"])
    if extra_send:
        primary.seen.add("unknown-send")
    primary.refused(second, None)
    fallback = RoundQuotaAttempt(usage, 1, 2 if same_round else 3)
    third = refusal("subscription_window_exhausted", "fallback")
    record_quota_refusal((), third)
    fallback.refused(third, "second")
    expected = ("first", "second", "fallback") if same_round else ("fallback",)
    assert usage["_quota_round"]["attempt_ids"] == (expected if eligible else None)


@pytest.mark.parametrize("before_low", ["none", "local-max", "prior-unknown", "inner-send", "other-precondition"])
def test_promoted_project_continue_after_local_max_and_quota(tmp_path, monkeypatch, before_low):
    from dataclasses import replace

    from ouroboros import loop_llm_call as calls, model_wait, usage_accounting as accounting
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.llm_attempt import _attempt_request, _candidate_before_dispatch
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, record_quota_refusal
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.physical_attempt_context import with_wire_admission
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import execution_owner_record

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setenv("DRIVE_ROOT", str(tmp_path))
    project = create_project(tmp_path, "reports", name="Reports")
    tid = "pred-1"
    _running_predecessor(tmp_path, tid, chat_id=project["chat_id"])
    task = {"id": tid, "root_task_id": tid, "type": "task", "source": "presence_promote",
            "chat_id": project["chat_id"], "project_id": "reports", "_attempt": 2}
    write_task_result(tmp_path, tid, "running", source=task["source"], task_attempt=2,
                      execution_owner=execution_owner_record(tmp_path, task, "pooled"))
    usage = {"execution_id": "trail-execution", "rounds": 1,
             "llm_call_refs": [{"round": 1, "llm_call_id": "prior-read", "usable_solve_response": True}]}
    rows = [{"role": "user", "content": "Read the trail report."}]
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    mode, capture, deferred = "max", None, model_wait.ResourceDeferral("main")
    sent = []

    def earlier_send():
        sent.append("earlier payload entered its sender")
        raise TimeoutError("Synthetic outcome unknown")

    def other_precondition(_request, _candidate, reservation):
        raise accounting.PhysicalAttemptPreconditionFailed("Synthetic wire guard", attempt_id=reservation.attempt_id)

    def synthetic_send(_llm, _kwargs, **_):
        nonlocal capture
        if mode == "max":
            physical = accounting.PhysicalAttemptContext(
                "owner_max", "max", "cold_estimate", "trail-route", "trail-execution:round:2", 90_000, 80_000, True, False)
            candidate = {"model": "trail", "messages": rows, "tools": []}
            predicate = None if before_low == "other-precondition" else lambda _request: False
            wire_guard = other_precondition if before_low == "other-precondition" else None
            with (accounting.bind_physical_attempt_context(physical, predicate), with_wire_admission(wire_guard),
                  accounting.capture_attempt_ids()):
                request = replace(_attempt_request({"provider": "claudexor"}, candidate),
                                  drive_root=tmp_path, reservation_usd=0.0)
                if before_low == "inner-send":
                    with pytest.raises(TimeoutError):
                        accounting.execute_physical_attempt(request, earlier_send)
                try:
                    accounting.execute_physical_attempt(
                        request, lambda: pytest.fail("The refused Max reached its sender"),
                        before_dispatch=_candidate_before_dispatch(candidate, request))
                except accounting.PhysicalAttemptPreconditionFailed as error:
                    capture = error.physical_attempt_capture
                    raise
        error = ClaudexorModelNotDispatched({"code": "subscription_window_exhausted", "message": "Synthetic quota"})
        capture = error.physical_attempt_capture = accounting.PhysicalAttemptCapture(
            "refused-low", "trail", "claudexor", "released", "canonical_json_v1")
        error.presence_all_operations_not_started = True
        record_quota_refusal((), error)
        deferred.retain(None, error, {"model": "trail"})
        raise error

    monkeypatch.setattr(calls, "_send_main_candidate", synthetic_send)
    monkeypatch.setattr(calls, "last_physical_attempt_capture", lambda: capture)

    def once():
        return calls.call_llm_with_retry(None, rows, "trail", [], "low", 1, logs, tid, 2, None, usage,
                                         task_type="task", task_attempt=2, attempt_cap=1, initial_messages=rows)

    previous = accounting.last_physical_attempt_capture()
    try:
        if before_low == "prior-unknown":
            model_wait.RoundQuotaAttempt(usage, 2, 2).refused(TimeoutError("Earlier unknown route"), None)
        if before_low != "none":
            with pytest.raises(accounting.PhysicalAttemptPreconditionFailed) as max_error:
                once()
            assert capture.state == "released" and capture.attempt_id == max_error.value.attempt_id
        mode = "low"
        assert once()[0] is None
    finally:
        accounting.adopt_physical_attempt_capture(previous)
    assert len(sent) == int(before_low == "inner-send")
    usage.update(reason_code="resource_refusal_no_resend", execution_status="infra_failed", terminal_origin="host_notice",
                 resource_refusal={**deferred.terminal(fallbacks_tried=[], owner_wait="not_allowed"), "round": 2})
    trace = {"tool_calls": [{"tool": "read_file", "status": "ok"}, {"tool": "compact_context", "status": "ok"}]}
    _store_task_result(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), task, "Synthetic quota refusal", usage, trace)
    row = load_task_result(tmp_path, tid)
    observed = row["model_execution"]["resource_refusal"]
    offer = continuation_offer(row, tid)
    eligible = before_low in {"none", "local-max"}
    assert not workers.PENDING and not row.get("continued_by")
    assert observed["transport_reason"] == "quota"
    assert observed.get("unstarted_request") == ({"attempt": 2, "round": 2} if eligible else None)
    assert offer == ({"eligible": True, "cause": "subscription_window_exhausted", "refusal": ""} if eligible else
                     {"eligible": False, "cause": "resource_refusal_no_resend", "refusal": "resource_refusal_continue_unconfirmed"})


def _prior_tool_calls(tmp_path, task, events, case):
    from ouroboros.loop_tool_execution import _left_by_control, _typed_result_metadata
    from ouroboros.tools.control_runtime import _finish_task, _send_user_message
    from ouroboros.tools.core import _write_file
    from ouroboros.tools.core_file_tools import _read_file
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.tool_result import LegacyTextResultAdapter, ToolResult

    def row(name, receipt):
        return {"tool": name, "result": receipt.text,
                **_typed_result_metadata(name, receipt.text, receipt.status != "ok", receipt)}

    if case in {"merged", "queued"}:
        outcome = "completed" if case == "merged" else "unknown"
        return [row("pr_merge", ToolResult(status="ok", code="OK", text="Synthetic receipt.",
                                           meta={"operation_outcome": outcome}))]
    if case == "timeout-tool":
        return [row("write_file", ToolResult(status="timeout", code="TOOL_TIMEOUT", text="Synthetic timeout."))]
    if case == "unknown-image":
        return [row("generate_image", ToolResult(status="error", code="IMAGE_OUTCOME_UNKNOWN", text="Synthetic receipt."))]
    if case in {"browser-unknown", "browser-legacy-error"}:
        meta = {"operation_outcome": "unknown"} if case == "browser-unknown" else {}
        return [row("browser_action", ToolResult(status="error", code="TOOL_ERROR",
                                               text="The action may have taken effect.", meta=meta))]

    tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = tools._ctx
    ctx.task_id, ctx.current_chat_id, ctx.event_queue = task["id"], task["chat_id"], events
    if case == "interrupted-tool":
        call = {"id": "trail-write", "function": {"name": "write_file", "arguments": "{}"}}
        result = _left_by_control(tools, call, RuntimeError("stop"), started=True)
        return [{"tool": result["fn_name"], **result["result_meta"]}]

    def invoke(name, handler, **args):
        ctx._active_builtin_tool_result = None
        text = handler(ctx, **args)
        receipt = ctx._active_builtin_tool_result or LegacyTextResultAdapter.from_text(name, text)
        return row(name, receipt)

    if case in {"finish-tool", "malformed-finish"}:
        malformed = case == "malformed-finish"
        finish = invoke("finish_task", _finish_task, action="invalid" if malformed else "finish", answer="Trail report.")
        assert (getattr(ctx, "_completion_request", None) is None) == malformed
        assert (finish["tool_result_meta"].get("operation_outcome") == "completed_no_effect") == malformed
        return [finish]

    path = {"root": "task_drive", "path": "trail.txt"}
    content = "The west trail is open."
    written = invoke("write_file", _write_file, **path, content=content)
    read = invoke("read_file", _read_file, **path)
    assert written["status"] == "ok" and content in read["result"]
    assert read["tool_result_meta"]["operation_outcome"] == "completed_no_effect"
    if case == "late":
        return [read]
    sent = invoke("send_user_message", _send_user_message, text="Checking the trail.")
    refused = invoke("send_user_message", _send_user_message, text=" ")
    assert sent["tool_result_code"] == "OK" and refused["tool_result_code"] == "TOOL_ARG_ERROR"
    assert refused["tool_result_meta"]["operation_outcome"] == "completed_no_effect"
    return [written, read, sent, refused]


@pytest.mark.parametrize("case", ["moved", "event-already-claimed", "unmoved", "origin-bound", "call", "moved-auth",
    "moved-unknown", "binding-unreadable", "binding-malformed", "moved-unconfirmed-tool"])
def test_saved_presence_quota_uses_the_real_non_waiting_path(tmp_path, monkeypatch, case):
    from ouroboros import loop, loop_llm_call, loop_model_call, presence_carrier
    from ouroboros.agent_task_pipeline import _stamp_presence_terminal_facts, _store_task_result
    from ouroboros.dialogue_provenance import presence_task_binding
    from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched, record_quota_refusal
    from ouroboros.model_wait import model_waitable, task_model_wait_scope
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import execution_owner_record
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.usage_accounting import PhysicalAttemptCapture
    from ouroboros.usage_admission import original_group_limit
    from supervisor.continuation_admission import admit_continuation

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setenv("DRIVE_ROOT", str(tmp_path))
    project = create_project(tmp_path, "reports", name="Reports")
    task_id = "pred-1"
    metadata = {
        "initiator": "consciousness", "work_kind": "consciousness", "wake_cause": "focus",
        "presence_event_identity": "synthetic-event",
        "focus": {"place_id": "fixture-place", "conversation_key": "fixture-key",
                  "actor": {"display_name": "Correspondent", "owner_confirmed": False}},
        "presence": {"binding_id": "fixture-place", "observed_text": "Write the Friday report"},
    }
    if case == "call":
        metadata["execution_transport"] = {"kind": "realtime"}
    inline = {"id": task_id, "source": "presence", "type": "presence", "chat_id": 7, "_attempt": 2,
              "root_task_id": task_id, "_presence_turn": True, "_is_direct_chat": True,
              "metadata": metadata, "text": "Write the Friday report", "task_contract": {}}
    if case != "unmoved":
        bind_task_to_project(tmp_path, task_id, "reports", project["chat_id"], origin={"absent": "mid_task_no_origin"})
    task = presence_carrier.saved_turn_record(inline, tmp_path, carried=inline)
    assert task is not None and task["chat_id"] == 7  # the ingress room is not the Project return address
    task["_execution_owner"] = execution_owner_record(tmp_path, task, "pooled")
    billing = {} if original_group_limit(tmp_path, task_id)["source"] == "ledger_first_row" else {"billing_group": {
        "billing_group_id": task_id, "billing_group_limit_usd": 20.0,
        "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "admission-1"}}
    write_task_result(tmp_path, task_id, "running", source=task["source"], task_attempt=2,
                      chat_id=task["chat_id"], root_task_id=task_id, deadline_at="2099-01-01T00:00:00+00:00", **billing,
                      execution_owner=task["_execution_owner"], metadata=task["metadata"],
                      **({"presence_retry_next": "presence-already-claimed"} if case == "event-already-claimed" else {}))
    effects = []
    unknown = case == "moved-unknown"
    quota = case not in {"moved-auth", "moved-unknown"}
    reset_at = "2099-01-01T00:00:00+00:00"
    capture = PhysicalAttemptCapture(attempt_id="this-request", model="test-model", provider="claudexor",
                                     state="unresolved" if unknown else "released",
                                     candidate_measurement_kind="canonical_json_v1")
    previous_capture = None

    class SyntheticTransport:
        @model_waitable
        def chat(self, *, model, model_role, **_kwargs):
            nonlocal previous_capture
            effects.append(model)
            problem = {"code": "auth_required" if case == "moved-auth" else "subscription_window_exhausted",
                       "message": "Synthetic refusal", "context": {"resetsAt": reset_at}}
            if unknown:
                error = ClaudexorModelError(problem, operation_id="unresolved-operation", unknown=True)
            else:
                error = ClaudexorModelNotDispatched(problem)
                error.presence_all_operations_not_started = True
            # A physical capture becomes current only after this send ends, not before it.
            previous_capture = error.physical_attempt_capture = (capture if len(effects) == 1 else
                PhysicalAttemptCapture(attempt_id="successor-request", model="test-model", provider="claudexor",
                                       state="released", candidate_measurement_kind="canonical_json_v1"))
            record_quota_refusal((), error)
            raise error

    def no_summary(*args, **kwargs):
        pytest.fail("A Presence quota refusal must not buy a summary.")

    monkeypatch.setattr(loop_llm_call, "last_physical_attempt_capture", lambda: previous_capture)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: previous_capture)
    monkeypatch.setattr(loop, "_forced_final_answer", no_summary)
    monkeypatch.setattr(loop, "_task_deadline_epoch", lambda _tools: None)
    monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda _ctx: False)
    monkeypatch.setattr("ouroboros.loop_messages.append_context_facts", lambda _ctx: False)
    tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    slot = tools._ctx
    slot.task_id, slot.task_attempt, slot.current_chat_id = task_id, 2, task["chat_id"]
    slot.task_metadata = task["metadata"]
    transport = SyntheticTransport()
    usage, trace, messages = {}, {"tool_calls": []}, [{"role": "user", "content": task["text"]}]
    call = loop_model_call._RoundModelCallContext(
        llm=transport, messages=messages, active_model="test-model", tool_schemas=[], active_effort="low", max_retries=1,
        drive_logs=tmp_path / "logs", task_id=task_id, round_idx=1, event_queue=None, accumulated_usage=usage,
        task_type="presence", active_use_local=False, tools=tools, model_role="main", context_fit_plan=None,
        active_context_mode="max", drive_root=tmp_path, physical_send_claim=None,
    )
    with task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=True) as waiter:
        assert not waiter.waits_allowed
        assert loop_model_call._dispatch_round_model(call, None, attempt_cap=1, tell_changes=False)[0] is None
        assert not waiter.waits
        if unknown:
            assert not usage.get("resource_refusal")
        else:
            refusal = usage["resource_refusal"]
            assert refusal["owner_wait"] == "not_allowed"
            assert refusal["transport_reason"] == ("quota" if quota else "auth")
    assert usage["_quota_round"]["attempt_ids"] == ((capture.attempt_id,) if quota else None)
    assert effects == ["test-model"] and not workers.PENDING
    ctx = loop._RoundLimitContext(
        messages=messages, llm=transport, active_model=call.active_model, active_effort="low", max_retries=1,
        drive_logs=call.drive_logs, task_id=task_id, root_task_id=task_id, round_idx=1, event_queue=None,
        accumulated_usage=usage, task_type="presence", active_use_local=False, max_rounds=200,
        drive_root=tmp_path, tools=tools, llm_trace=trace,
    )
    text, usage, terminal_trace = loop._handle_provider_unavailable(ctx)
    trace = loop._merge_finalization_trace(trace, terminal_trace)
    if case == "moved-unconfirmed-tool":
        from ouroboros.loop_tool_execution import _typed_result_metadata
        from ouroboros.tools.subagent_integration_delegated import _typed_transfer
        from ouroboros.tools.tool_result import ToolResult

        name = "integrate_delegated_patch"
        facts = {"target_root": tmp_path, "files_changed": 1}
        result = ToolResult("blocked", "INTEGRATION_BLOCKED", "Synthetic uncertain apply.",
                            _typed_transfer(facts, settled=False))
        trace["tool_calls"] = [{"tool": name, "result": result.text,
                                **_typed_result_metadata(name, result.text, True, result)}]
    from ouroboros import store_bindings
    from ouroboros.store import StoreBusy

    read = store_bindings.task_row

    def observed_binding(root, tid):
        held, value = read(root, tid)
        assert held and tid == task_id
        if case == "binding-unreadable":
            raise StoreBusy("synthetic unavailable binding")
        adjustment = {"origin_bound": True} if case == "origin-bound" else {"project_chat_id": True}
        return held, {**value, **adjustment}

    with monkeypatch.context() as evidence:
        if case in {"binding-unreadable", "binding-malformed", "origin-bound"}:
            evidence.setattr(store_bindings, "task_row", observed_binding)
        _stamp_presence_terminal_facts(task, usage, trace, slot, usage["reason_code"])
    _store_task_result(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), task, text, usage, trace)
    row = load_task_result(tmp_path, task_id)
    offer = continuation_offer(row, task_id)
    assert not workers.PENDING and effects == ["test-model"]
    if unknown:
        from ouroboros.presence_runner import _retry_reset, _terminal_refusal
        from ouroboros.task_finalization import quota_continue_cause

        assert row["metadata"]["presence_unknown_outcome"]["operation_id"] == "unresolved-operation"
        assert not row["metadata"].get("presence_retry_proof")
        assert _terminal_refusal(row) == "presence_attempt_outcome_unknown"
        assert _retry_reset(row, task_id, "synthetic-event") is None and not row.get("presence_retry_next")
        assert not quota_continue_cause(row)
        # The pre-existing infrastructure Continue starts separate work only on request. It cannot retry this event.
        assert offer == {"eligible": True, "cause": "provider_unavailable", "refusal": ""}
        return
    elif case == "moved-auth":
        from ouroboros.presence_runner import _retry_reset

        assert _retry_reset(row, task_id, "synthetic-event").isoformat() == reset_at
        assert not row["model_execution"]["resource_refusal"].get("unstarted_request")
    if case == "moved":
        assert offer == {"eligible": True, "cause": "subscription_window_exhausted", "refusal": ""}
        assert not row["metadata"].get("presence_retry_proof")
        first = admit_continuation(task_id, action_nonce=NONCE)
        assert first["ok"], first
        successor, = workers.PENDING
        assert (successor["project_id"], successor["chat_id"]) == ("reports", project["chat_id"])
        assert presence_task_binding(successor) == "fixture-place"
        assert "presence" not in successor["metadata"] and not successor.get("_presence_turn")
        assert not successor["metadata"].get("presence_event_identity")
        assert not successor["metadata"]["owner_corpus"]  # the Place correspondent's words are not owner words
        source = successor["metadata"]["continuation"]["owner_sources"]["wake"]
        assert source["observed_text"] == inline["text"] and source["focus"]["actor"]["owner_confirmed"] is False
        assert successor["metadata"]["billing_group"]["billing_group_id"] == task_id
        assert successor["deadline_at"].startswith("2099")
        assert not row.get("presence_retry_next") and effects == ["test-model"]

        # Pressing Continue before quota returns yields a new ordinary Project episode, still acting for the Place.
        from ouroboros.model_wait import TaskModelWait

        def unexpected_owner_wait(*_args, **_kwargs):
            pytest.fail("The Place's continuation tried to open the owner's account-selection wait.")

        assert successor["type"] == "task" and not successor.get("_presence_turn")
        successor_id, attempt = successor["id"], int(successor.get("_attempt") or 1)
        write_task_result(tmp_path, successor_id, "running", chat_id=successor["chat_id"],
                          root_task_id=successor_id, project_id=successor["project_id"], task_attempt=attempt,
                          execution_owner=execution_owner_record(tmp_path, successor, "pooled"), metadata=successor["metadata"])
        next_tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        next_slot = next_tools._ctx
        next_slot.task_id, next_slot.task_attempt, next_slot.current_chat_id = successor_id, attempt, successor["chat_id"]
        next_slot.task_metadata = successor["metadata"]
        continued = loop_model_call._RoundModelCallContext(
            llm=transport, messages=[{"role": "user", "content": successor["text"]}], active_model="test-model",
            tool_schemas=[], active_effort="low", max_retries=1, drive_logs=tmp_path / "logs", task_id=successor_id,
            round_idx=1, event_queue=None, accumulated_usage={}, task_type=successor["type"], active_use_local=False,
            tools=next_tools, model_role="main", context_fit_plan=None, active_context_mode="max", drive_root=tmp_path,
            physical_send_claim=None,
        )
        with monkeypatch.context() as quota_retry:
            quota_retry.setattr(TaskModelWait, "wait", unexpected_owner_wait)
            quota_retry.setattr(loop_model_call, "_fallback_route_follows", lambda _ctx: False)
            with task_model_wait_scope(task=successor, drive_root=tmp_path, event_queue=None, worker_slot_held=True) as control:
                assert loop_model_call._dispatch_round_model(continued, None, attempt_cap=1, tell_changes=False)[0] is None
                assert not control.waits
        refusal = continued.accumulated_usage["resource_refusal"]
        assert (refusal["transport_reason"], refusal["owner_wait"]) == ("quota", "not_allowed")
        assert continued.accumulated_usage["_quota_round"]["attempt_ids"] == ("successor-request",)
        assert effects == ["test-model", "test-model"] and not successor["metadata"]["owner_corpus"]
    else:
        from ouroboros.presence_runner import _retry_reset

        if case in {"unmoved", "origin-bound", "moved-auth"}:
            assert _retry_reset(row, task_id, "synthetic-event").isoformat() == reset_at
        else:
            assert _retry_reset(row, task_id, "synthetic-event") is None
            assert not row["metadata"].get("presence_retry_proof")
        if case in {"binding-unreadable", "binding-malformed", "call", "moved-unconfirmed-tool"}:
            assert "moved_presence_project" not in row["model_execution"]["resource_refusal"]
        if case == "moved-unconfirmed-tool":
            assert "unstarted_request" not in row["model_execution"]["resource_refusal"]
        if case == "event-already-claimed":
            assert row["presence_retry_next"] == "presence-already-claimed"
        assert not offer["eligible"] and not admit_continuation(task_id, action_nonce=NONCE)["ok"]
        assert not workers.PENDING


@pytest.mark.parametrize("flow,settled", [
    ("pending", False), ("status-rate-limit", False), ("other-take", False),
    ("same-take", True), ("failed-take", True), ("download-failed", True), ("unrelated-unknown", False),
    ("create-refused", True), ("create-unknown", False),
])
def test_promoted_project_quota_continue_respects_video_effects(tmp_path, monkeypatch, flow, settled):
    check_promoted_project_quota_continue(tmp_path, monkeypatch, "video", video_flow=flow, video_settled=settled)


def _video_calls_before_quota(tmp_path, monkeypatch, task, flow):
    import httpx

    from ouroboros.loop_tool_execution import _typed_result_metadata
    from ouroboros.tools.registry import ToolRegistry
    from tests._video_fixture import ARGS, MP4, OR, Provider, done, facts, job

    monkeypatch.setenv("DRIVE_ROOT", str(tmp_path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-secret")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda *args: pytest.fail("unexpected real HTTP"))
    post = ("POST", "/api/v1/videos")
    status = ("GET", "/api/v1/videos/job_1")
    download = ("GET", "/api/v1/videos/job_1/content?index=0")
    other_status = ("GET", "/api/v1/videos/job_2")
    other_download = ("GET", "/api/v1/videos/job_2/content?index=0")

    def error(code):
        return httpx.Response(code, json={"error": {"code": code, "message": "fixture: refused"}})

    create = {"create-refused": error(400), "create-unknown": error(408)}.get(
        flow, job(polling_url=f"{OR}/videos/job_1"))
    ended = job(status="failed", usage={"cost": 0.21, "is_byok": False}) if flow == "failed-take" else done()
    provider = Provider(monkeypatch, {
        post: [create, job("job_2", polling_url=f"{OR}/videos/job_2")],
        status: [error(429), ended], download: [error(503) if flow == "download-failed" else MP4],
        other_status: [done("job_2")], other_download: [MP4],
    })
    tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = tools._ctx
    ctx.task_id, ctx.task_attempt, ctx.current_chat_id = task["id"], task["_attempt"], task["chat_id"]
    trace = []

    def invoke(name, args, code, outcome):
        result = tools.execute_result(name, args)
        assert result.code == code, result.text
        assert result.meta["operation_outcome"] == outcome
        trace.append({"tool": name, "args": args, "result": result.text,
                      **_typed_result_metadata(name, result.text, result.status != "ok", result)})
        return result

    if flow == "unrelated-unknown":
        trace.extend(_prior_tool_calls(tmp_path, task, Queue(), "browser-unknown"))
    if flow in {"create-refused", "create-unknown"}:
        refused = flow == "create-refused"
        invoke("generate_video", ARGS, "VIDEO_PROVIDER_REJECTED" if refused else "VIDEO_OUTCOME_UNKNOWN",
               "completed_no_effect" if refused else "unknown")
        assert provider.requests == [post]
        return trace

    pending = invoke("generate_video", ARGS, "VIDEO_GENERATION_PENDING", "unknown")
    attempt = pending.meta["video_attempt_id"]
    assert pending.status == "ok" and facts(pending)["request_id"] == attempt
    if flow == "pending":
        assert provider.requests == [post]
        return trace
    request = {"request_id": attempt, "wait_sec": 0}
    limited = invoke("recover_video", request, "VIDEO_RATE_LIMITED", "unknown")
    assert limited.status == "unavailable" and limited.meta["video_attempt_id"] == attempt
    if flow == "status-rate-limit":
        listing = invoke("recover_video", {}, "OK", "completed_no_effect")
        assert "video_attempt_id" not in listing.meta and provider.requests == [post, status]
    elif flow == "other-take":
        other = invoke("generate_video", ARGS, "VIDEO_GENERATION_PENDING", "unknown").meta["video_attempt_id"]
        assert other != attempt
        collected = invoke("recover_video", {**request, "request_id": other}, "OK", "completed")
        assert collected.meta["video_attempt_id"] == other and collected.meta["artifact_registered"] is True
        assert provider.requests == [post, status, post, other_status, other_download]
    else:
        code = {"failed-take": "VIDEO_GENERATION_ENDED", "download-failed": "VIDEO_DOWNLOAD_FAILED"}.get(flow, "OK")
        completed = invoke("recover_video", request, code, "completed")
        assert completed.meta["video_attempt_id"] == attempt and completed.meta["artifact_registered"] is (code == "OK")
        assert provider.requests == [post, status, status] + ([] if flow == "failed-take" else [download])
    return trace


def check_promoted_project_quota_continue(tmp_path, monkeypatch, case, *, video_flow="", video_settled=False):
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.llm_claudexor import ClaudexorModelError, ClaudexorModelNotDispatched, record_quota_refusal
    from ouroboros.loop_llm_call import _LlmErrorContext, _record_llm_call_error
    from ouroboros.model_wait import ResourceDeferral, RoundQuotaAttempt
    from ouroboros.owner_continue import binding_sha, continuation_offer
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import execution_owner_record
    from ouroboros.usage_accounting import PhysicalAttemptCapture
    from supervisor.continuation_admission import admit_continuation

    _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    project = create_project(tmp_path, "reports", name="Reports")
    tid = "pred-1"
    _running_predecessor(tmp_path, tid, chat_id=project["chat_id"])
    task = {"id": tid, "root_task_id": tid, "type": "task", "source": "presence_promote",
            "chat_id": project["chat_id"], "project_id": "reports", "_attempt": 2}
    if case == "inline":
        task["_is_direct_chat"] = True
    elif case == "unrelated":
        task["source"] = "api"
    owner = execution_owner_record(tmp_path, task, "direct" if case == "inline" else "pooled")
    write_task_result(tmp_path, tid, "running", source=task["source"], task_attempt=2, execution_owner=owner)
    compose_terminal = case in {"accepted-not-started", "received", "retained-candidate", "video"}
    error_type = ClaudexorModelError if case == "received" else ClaudexorModelNotDispatched
    refusal = error_type({
        "code": "auth_required" if case == "caller-classified" else "subscription_window_exhausted",
        "message": "resource refused",
        **({"context": {"diagnosticVendorType": "insufficient_quota"}} if compose_terminal else {}),
    })
    if case == "generic-429":
        refusal = error_type({"code": "rate_limited", "context": {"httpStatus": 429}})
    if case in {"accepted", "accepted-not-started"}:
        from ouroboros.llm_claudexor import _ModelInvocation, presence_refusal_unstarted

        monkeypatch.setattr("ouroboros.llm_claudexor._note_limit_failure", lambda _problem: None)
        detail = {"id": "accepted-op", "state": "failed",
                  "dispatch": {"state": "not_started" if case == "accepted-not-started" else "unknown"}}
        invocation = _ModelInvocation(
            {"usage_model": "claudexor::codex=model"}, {"source": "codex", "account": {"mode": "auto"}},
            {"model_role": "main"},
        )
        invocation.operation_id = "accepted-op"
        refusal = invocation.error(refusal.problem, detail)
    if case in {"caller-classified", "generic-429"}:
        refusal.task_resource_wait_reason = "quota"
    refusal.physical_attempt_capture = PhysicalAttemptCapture(
        attempt_id="a", model="model", provider="claudexor", state="settled" if case == "received" else "released",
        candidate_measurement_kind="canonical_json_v1")
    refusal.presence_all_operations_not_started = case != "received"
    if case in {"accepted", "accepted-not-started"}:
        assert presence_refusal_unstarted(refusal, 1)
        assert not presence_refusal_unstarted(refusal, 2)
    usage = {}
    trace = {"tool_calls": []}
    events = Queue()
    round_idx = 1 if case == "confirmed" else 2
    if round_idx > 1:
        if case == "video":
            trace["tool_calls"] = _video_calls_before_quota(tmp_path, monkeypatch, task, video_flow)
        elif case in {"late", "progress", "merged", "queued", "interrupted-tool", "timeout-tool", "unknown-image",
                       "finish-tool", "malformed-finish", "browser-unknown", "browser-legacy-error"}:
            trace["tool_calls"] = _prior_tool_calls(tmp_path, task, events, case)
        else:
            report = tmp_path / "trail.txt"
            report.write_text("The west trail is open.", encoding="utf-8")
            trace["tool_calls"].append({"tool": "read_file", "status": "ok", "result": report.read_text(encoding="utf-8")})
        usage.update(rounds=1, llm_call_refs=[{"round": 1, "llm_call_id": "read-request", "usable_solve_response": True}])
    if case == "candidate":
        trace["delivery_candidate"] = {"sha256": "ready-to-deliver"}
    if case == "unknown-route":
        RoundQuotaAttempt(usage, 2, round_idx).refused(TimeoutError(), None)
    record_quota_refusal((), refusal)
    proof_attempt = {"string-attempt": "2", "old-attempt": 1}.get(case, 2)
    quota = RoundQuotaAttempt(usage, proof_attempt, round_idx)
    quota.refused(refusal, None)
    if compose_terminal:
        usage["execution_id"] = "e"
    context = _LlmErrorContext(task_id=tid, task_type=task["type"], execution_id="e", llm_call_id="c",
                               round_id=f"e:round:{round_idx}" if compose_terminal else "r",
                               round_idx=round_idx, attempt=0, model="model", request_ref=None, drive_logs=tmp_path / "logs",
                               event_queue=None, accumulated_usage=usage)
    _record_llm_call_error(refusal, context)
    if compose_terminal:
        assert usage["_last_llm_failure"]["diagnostic_vendor_type"] == "insufficient_quota"
    deferred = ResourceDeferral("main")
    deferred.retain(None, refusal, {"model": "model"})
    usage.update(reason_code="resource_refusal_no_resend", execution_status="infra_failed",
                 terminal_origin="model_final" if case == "ready" else "host_notice",
                 resource_refusal=deferred.terminal(fallbacks_tried=[], owner_wait="not_allowed"))
    diagnostic = "Diagnostic"
    if compose_terminal:
        from ouroboros import loop
        from ouroboros.tools.registry import ToolRegistry

        def no_paid_summary(*args, **kwargs):
            pytest.fail("A terminal quota refusal must not buy a summary.")

        monkeypatch.setattr(loop, "_forced_final_answer", no_paid_summary)
        tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        slot = tools._ctx
        slot.task_id, slot.current_chat_id, slot.event_queue = tid, task["chat_id"], events
        slot.task_metadata = task.get("metadata") or {}
        ctx = loop._RoundLimitContext(
            messages=[{"role": "user", "content": "Read the trail report."}], llm=SimpleNamespace(),
            active_model="model", active_effort="low", max_retries=1, drive_logs=tmp_path / "logs",
            task_id=tid, root_task_id=tid, round_idx=round_idx, event_queue=None, accumulated_usage=usage,
            task_type="task", active_use_local=False, max_rounds=200, drive_root=tmp_path, tools=tools, llm_trace=trace,
        )
        if case == "retained-candidate":
            prior = loop._replace_delivery_candidate(
                tools, ctx, trace, "The west trail is open.", control="awaiting_control",
            )
            assert loop._current_delivery_candidate(ctx, trace) is prior
        diagnostic, usage, terminal_trace = loop._handle_provider_unavailable(ctx)
        trace = loop._merge_finalization_trace(trace, terminal_trace)
        forced, published = trace["forced_finalization"], trace["delivery_candidate"]
        assert forced["candidate_sha256"] == published["content_sha256"]
        assert forced["candidate_revision"] == published["revision"]
        if case == "retained-candidate":
            assert forced["source"] == "retained_candidate"
            assert diagnostic == prior.full_text and published["content_sha256"] == prior.content_sha256
            assert usage["terminal_origin"] == "model_final" and "round" not in usage["resource_refusal"]
        else:
            assert forced["source"] == "resource_refusal_no_resend"
            assert usage["terminal_origin"] == "host_notice"
        if case == "accepted-not-started":
            from ouroboros.task_finalization import model_execution_projection

            # The same notice at a different revision, or different bytes at the same revision, cannot stand in.
            for changed in ({"candidate_revision": published["revision"] + 1}, {"candidate_sha256": "a" * 64}):
                stale = {**trace, "forced_finalization": {**forced, **changed}}
                view = model_execution_projection(usage, reason_code=forced["reason_code"], trace=stale, attempt=2)
                assert "unstarted_request" not in view["resource_refusal"]
    elif case in {"late", "selected-answer", "commentary", "tool-prose", "stored-commentary", "pending-tool"}:
        from ouroboros import loop
        from ouroboros.loop_messages import _emit_round_progress, _latch_final_answer_marker
        from ouroboros.tools.registry import ToolRegistry

        messages = [{"role": "user", "content": "Read the trail report."},
                    {"role": "assistant", "tool_calls": [{"id": "read-1", "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"trail.txt"}'}}]},
                    {"role": "tool", "tool_call_id": "read-1", "content": trace["tool_calls"][0]["result"]}]
        if case == "pending-tool":
            messages.pop()
        if case == "selected-answer":
            _latch_final_answer_marker(trace, "FINAL ANSWER: The west trail is open.")
        note = "The report is open; I'll read it next."
        progress = []
        trace["reasoning_notes"] = []
        if case == "tool-prose":
            messages[1]["content"] = note
            _emit_round_progress(note, messages[1], lambda text, **_: progress.append(text), trace)
        if case == "stored-commentary":
            from ouroboros.llm_observability import record_main_response
            from ouroboros.observability import latest_llm_response_text

            record_main_response(
                tmp_path, task_id=tid, llm_call_id="llm_commentary-1", msg={"role": "assistant", "content": note},
                usage={"finish_reason": "commentary"}, accumulated_usage={}, call_ids={"round": 1},
                model="model", display_model="model", provider="claudexor", use_local=False,
                request_ref={}, physical=None, host_route={}, model_account_override=None,
            )
            assert latest_llm_response_text(tmp_path, tid) == note  # the legacy salvage reader would pick it
        tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        tools._ctx.task_id = tid
        ctx = loop._RoundLimitContext(
            messages=messages, llm=SimpleNamespace(), active_model="model", active_effort="low", max_retries=1,
            drive_logs=tmp_path / "logs", task_id=tid, round_idx=round_idx, event_queue=None, accumulated_usage=usage,
            task_type="task", active_use_local=False, max_rounds=200, drive_root=tmp_path, llm_trace=trace, tools=tools)
        if case == "commentary":
            tools._ctx._round_response_facts = {
                "finish_reason_present": True, "finish_reason": "commentary", "response_status": "completed"}
            reply = {"role": "assistant", "content": note}
            assert loop.output_recovery.intermediate_reply(ctx, reply, lambda text, **_: progress.append(text))
            assert messages[-1]["content"] == note
        diagnostic, usage, terminal_trace = loop._handle_provider_unavailable(ctx)
        trace = loop._merge_finalization_trace(trace, terminal_trace)
        assert trace["forced_finalization"]["source"] == "resource_refusal_no_resend"
        if case == "selected-answer":
            assert diagnostic == "The west trail is open." and "round" not in usage["resource_refusal"]
        else:
            assert diagnostic != note and usage["terminal_origin"] == "host_notice"
        if case in {"commentary", "tool-prose"}:
            assert trace["reasoning_notes"] == progress == [note]
    else:
        usage["resource_refusal"]["round"] = (round_idx - 1 if case == "old-round" else
                                             str(round_idx) if case == "string-round" else round_idx)
    if case == "other-request":
        usage["resource_refusal"]["physical_attempt_id"] = "other-request-same-model"
    if case == "unknown":
        usage["_pending_transport_outcome"] = {"outcome": "unknown"}
    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path)
    if case == "old-attempt":
        from ouroboros import obligations
        from ouroboros.task_finalization import model_execution_projection
        from supervisor.terminal_delivery import pending_deliveries

        # The refusal proves non-dispatch for attempt 1. Its author can no longer end this work.
        proof = model_execution_projection(usage, reason_code=usage["reason_code"], trace=trace, attempt=1)
        assert proof["resource_refusal"]["unstarted_request"] == {"attempt": 1, "round": round_idx}
        before, stamp = load_task_result(tmp_path, tid, signed=True)
        assert before["status"] == "running" and before["task_attempt"] == 2 and before["execution_owner"] == owner
        late, late_usage = {**task, "_attempt": 1}, usage.copy()
        late["_execution_owner"] = execution_owner_record(tmp_path, late, "pooled")
        # A ledger too large to inline would leave an artifact even if the final transaction refused it.
        late_trace = {**trace, "verification_events": [{"detail": "x" * 16_000}]}
        assert _store_task_result(env, late, diagnostic, late_usage, late_trace) == before
        assert late_usage["_defer_post_task"] == "refused"
        assert load_task_result(tmp_path, tid, signed=True) == (before, stamp)
        assert not (tmp_path / "task_results" / "artifacts" / tid / "verification_ledger.json").exists()
        assert tid not in obligations.members(tmp_path, obligations.PROJECT_LETTERS)
        assert not pending_deliveries(tmp_path, strict=True) and not workers.PENDING

        # The current author can store that diagnosis, but cannot borrow attempt 1's proof for Continue.
        task["_execution_owner"] = owner
    _store_task_result(env, task, diagnostic, usage, trace)
    row = load_task_result(tmp_path, tid)
    if case == "old-attempt":
        assert row["status"] == "failed" and row["task_attempt"] == 2 and row["execution_owner"] == owner
        assert row["result"] == diagnostic and row["terminal_origin"] == "host_notice"
    if case in {"live-delegate", "recovered-final"}:
        row.update({"delegated_runs_unreconciled": ["trail-writer"]} if case == "live-delegate" else
                   {"finalization_recovery": {"answer": "delivered", "delivery_bound": True, "attempt": 2}})
        seed_result(tmp_path, tid, row)
    if case == "hard-stop":
        row = {**row, "cancel_origin": {"source": "panic"}}
        seed_result(tmp_path, tid, row)
    assert row["reason_code"] == "resource_refusal_no_resend"
    if case == "accepted-not-started":
        assert row["terminal_provider_cause"] == "request_not_sent"
        assert row["terminal_origin"] == "host_notice" and not row.get("final_answer")
    observed = row["model_execution"]["resource_refusal"]
    assert observed["reason"] == "quota"
    assert observed["transport_reason"] == ({"caller-classified": "auth", "generic-429": ""}.get(case, "quota"))
    proven = video_settled or case in {"confirmed", "late", "progress", "merged", "accepted-not-started", "spent-group",
                                      "inline", "unrelated", "hard-stop", "commentary", "tool-prose", "stored-commentary",
                                      "live-delegate", "recovered-final", "malformed-finish"}
    assert observed.get("unstarted_request") == ({"attempt": 2, "round": round_idx} if proven else None)
    if round_idx > 1:
        assert row["model_execution"]["llm_call_id"] == "read-request"
    assert not row.get("continued_by")  # a quota observation or future reset creates no action
    assert not row["metadata"].get("presence_retry_proof") and not workers.PENDING
    offer = continuation_offer(row, tid)
    if case == "spent-group":  # a card's row-only offer is not a budget grant
        from supervisor import continuation_admission

        monkeypatch.setattr(continuation_admission, "_group_money_spent", lambda q, billing: True)
        assert offer["eligible"] is True
        assert admit_continuation(tid, action_nonce=NONCE) == {
            "ok": False, "error": "hard_limit_reached", "cause": "budget_exhausted"}
        assert not workers.PENDING and "continued_by" not in load_task_result(tmp_path, tid)
        return
    if video_settled or case in {"confirmed", "late", "progress", "merged", "accepted-not-started", "malformed-finish",
                                 "commentary", "tool-prose", "stored-commentary"}:
        assert offer == {"eligible": True, "cause": "subscription_window_exhausted", "refusal": ""}
        first = admit_continuation(tid, action_nonce=NONCE)
        assert first["ok"] and not first["replay"]
        started, = workers.PENDING
        assert started["chat_id"] == project["chat_id"] and started["project_id"] == "reports"
        assert "Write the Friday report" in started["text"] and started["deadline_at"].startswith("2099")
        assert started["metadata"]["billing_group"]["billing_group_id"] == tid
        replay = admit_continuation(tid, action_nonce=NONCE)
        assert replay["replay"] and replay["successor_task_id"] == first["successor_task_id"]
        assert workers.PENDING == [started]
        if case == "progress":
            assert started["metadata"]["origin_message_text"] == "Write the Friday report"
            event = events.get_nowait()
            assert (event["chat_id"], event["system_type"], event["text"]) == (
                project["chat_id"], "proactive_message", "Checking the trail.")
            assert events.empty()
        # The new episode has its own attempt, but the host admits it as the same promoted work.
        next_task = {**started, "_attempt": 1}
        next_owner = execution_owner_record(tmp_path, next_task, "pooled")
        write_task_result(tmp_path, started["id"], "running", task_attempt=1, execution_owner=next_owner)
        next_context = _LlmErrorContext(task_id=started["id"], task_type="task", execution_id="e2", round_id="r2",
                                       llm_call_id="c2", round_idx=1, attempt=0, model="model", request_ref=None,
                                       drive_logs=tmp_path / "logs", event_queue=None, accumulated_usage={})
        from dataclasses import replace

        next_refusal = ClaudexorModelNotDispatched({"code": "subscription_window_exhausted"})
        next_refusal.presence_all_operations_not_started = True
        next_refusal.physical_attempt_capture = replace(refusal.physical_attempt_capture, attempt_id="next-attempt")
        record_quota_refusal((), next_refusal)
        RoundQuotaAttempt(next_context.accumulated_usage, 1, 1).refused(next_refusal, None)
        _record_llm_call_error(next_refusal, next_context)
        deferred.retain(None, next_refusal, {"model": "model"})
        next_context.accumulated_usage.update({key: usage[key] for key in (
            "reason_code", "execution_status", "terminal_origin")})
        next_context.accumulated_usage["resource_refusal"] = {**deferred.terminal(fallbacks_tried=[], owner_wait="not_allowed"),
                                                            "round": 1}
        _store_task_result(env, next_task, "Model quota unavailable", next_context.accumulated_usage, {"tool_calls": []})
        settled = load_task_result(tmp_path, started["id"])
        admission = settled["continuation_admission"]
        assert admission["binding"]["promoted_project_work_id"] == tid
        assert continuation_offer(settled, started["id"]) == offer
        # A valid historical admission with no promotion stamp cannot manufacture origin from Continue alone.
        binding = {key: value for key, value in admission["binding"].items() if key != "promoted_project_work_id"}
        historical = {**settled, "continuation_admission": {**admission, "binding": binding, "binding_sha256": binding_sha(binding)}}
        assert continuation_offer(historical, started["id"])["refusal"] == "resource_refusal_continue_unconfirmed"
    else:
        error = "stopped_by_owner" if case == "hard-stop" else "resource_refusal_continue_unconfirmed"
        assert not offer["eligible"] and offer["refusal"] == error
        if case != "hard-stop":
            assert offer["cause"] == "resource_refusal_no_resend"
        assert admit_continuation(tid, action_nonce=NONCE)["error"] == error
        assert not workers.PENDING and "continued_by" not in load_task_result(tmp_path, tid)
