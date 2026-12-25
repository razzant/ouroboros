"""Outage facts reach real delivery projections without rewriting model sources."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import agent_task_pipeline as pipeline, cancel_intents, loop, loop_llm_call, loop_transport
from ouroboros.gateway.host_service_places import _presence_exception
from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
from ouroboros.presence_runner import PresenceTurnError, PresenceTurnGate, presence_result_from_stored, run_presence_turn
from ouroboros.task_finalization import send_provider_death_notice
from ouroboros.task_results import load_task_result
from ouroboros.tools.registry import ToolRegistry
from supervisor.owner_stop import owner_stop_control_id
from supervisor.terminal_delivery import build_completed_result_event, pending_deliveries
from tests.test_delivery_forced_finalization import _forced_test_context
from tests.test_loop_transport_wait import _loop_kwargs, _read_network_wait_events
from tests.test_presence_runner import _admission, _event


RAW = "Exact model source: λ\n\nA useful intermediate result."


@pytest.mark.parametrize(("parameter", "retained"), [
    pytest.param("tools", False, id="nonrepairable"),
    pytest.param("tools", True, id="retained-answer"),
    pytest.param("stream_options", False, id="wire-repair"),
])
def test_no_fallback_distinguishes_request_refusal_from_wire_repair(tmp_path, monkeypatch, parameter, retained):
    import httpx

    from ouroboros import usage_accounting
    from ouroboros.llm import LLMClient
    from ouroboros.task_finalization import terminal_result_fields
    from tests._openai_sse import streamed_reply
    from tests._openrouter_wire import _socket_wire

    model = "openai-compatible::example-model"
    task_id = "request-shape"
    monkeypatch.setenv("OUROBOROS_MODEL", model)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://witness.invalid/v1")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "synthetic-placeholder")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.request_wire_contract.canonical_wire_evidence_root", lambda: tmp_path)

    sent = []

    def peer(request):
        assert request.method == "POST" and str(request.url) == "https://witness.invalid/v1/chat/completions"
        body = json.loads(request.content)
        status = 400 if parameter in body else 200
        sent.append((body, status))
        if status == 200:
            return streamed_reply()
        return httpx.Response(400, json={"error": {
            "type": "invalid_request_error", "code": "unsupported_parameter", "param": parameter,
            "message": f"Unsupported parameter: '{parameter}'.",
        }})

    _socket_wire(monkeypatch, peer)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    if retained:
        recover = loop._recover_failed_round

        def recover_with_candidate(ctx, tools, *args, **kwargs):
            recovered = recover(ctx, tools, *args, **kwargs)
            assert recovered[0] is None
            # Exercise failure of a new request with a current answer already held.
            loop._replace_delivery_candidate(tools, ctx, ctx.llm_trace, RAW, control="selected")
            return recovered

        monkeypatch.setattr(loop, "_recover_failed_round", recover_with_candidate)
    kwargs = _loop_kwargs(tmp_path, registry, [], LLMClient())
    kwargs.update(task_id=task_id, messages=[{"role": "user", "content": "What is 2 + 2?"}])
    with usage_accounting.usage_scope(usage_accounting.UsageScope(
        drive_root=tmp_path, task_id=task_id, root_task_id=task_id,
    )):
        text, usage, trace = loop.run_llm_loop(**kwargs)

    projected = terminal_result_fields(usage)
    incidents = []
    if usage.get("reason_code") == "provider_unavailable":
        send_provider_death_notice(SimpleNamespace(send_with_budget=lambda *a, **k: incidents.append((a, k))),
                                   7, task_id, projected)
    assert sent and sent[0][1] == 400 and parameter in sent[0][0]
    assert all(body["model"] == "example-model" for body, _ in sent)
    if parameter == "stream_options":
        assert [status for _, status in sent] == [400, 200]
        assert parameter not in sent[1][0] and sent[1][0]["stream"] is True
        # The host clock is stamped at each actual dispatch, even in a wire repair.
        first, repaired = ([m for m in body["messages"]
                            if not str(m.get("content", "")).startswith("[Host clock at this request:")]
                           for body, _ in sent)
        assert first == repaired and text == "4" and not incidents
    elif retained:
        assert text == RAW
        assert "request was rejected as invalid" in projected["terminal_provider_notice"]
        assert incidents, "a retained answer still owes the secondary incident naming the refusal"
        for args, kwargs in incidents:
            assert kwargs["progress_meta"]["notice"]["code"] == "provider_request_refused", args[1]
            assert kwargs["progress_meta"]["notice"]["code"] != "provider_outage", args[1]
            # Positively name the unfit request shape, not merely the absence of an outage word.
            assert "request was rejected as invalid" in args[1].casefold(), args[1]
            assert "outage" not in args[1].casefold(), args[1]
    else:
        repeated = [(status, "[PROVIDER_UNAVAILABLE]" in json.dumps(body["messages"]))
                    for body, status in sent[1:] if body.get(parameter) == sent[0][0][parameter]]
        assert not repeated, f"Resent the same rejected {parameter} value: {repeated} (HTTP, forced final)"
        if sent[-1][1] == 400:
            assert "request was rejected as invalid" in text and not incidents


def _technical_refusal_loop(tmp_path, monkeypatch, peer, *, responses=False):
    from ouroboros.llm import LLMClient
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests._openrouter_wire import _socket_wire

    model = "openai::gpt-6.1-terra" if responses else "openai-compatible::example-model"
    monkeypatch.setenv("OUROBOROS_MODEL", model)
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    prefix = "OPENAI" if responses else "OPENAI_COMPATIBLE"
    monkeypatch.setenv(f"{prefix}_BASE_URL", "https://witness.invalid/v1")
    monkeypatch.setenv(f"{prefix}_API_KEY", "synthetic-placeholder")
    if responses:
        monkeypatch.setenv("OPENAI_API_SURFACE", "responses")
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_k: {})
    monkeypatch.setattr("ouroboros.request_wire_contract.canonical_wire_evidence_root", lambda: tmp_path)
    _socket_wire(monkeypatch, peer)
    tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    kwargs = _loop_kwargs(tmp_path, tools, [], LLMClient())
    with usage_scope(UsageScope(drive_root=tmp_path, task_id=kwargs["task_id"], root_task_id=kwargs["task_id"])):
        return loop.run_llm_loop(**kwargs)


@pytest.mark.parametrize("case", ["clamped-unchanged", "changed-wire", "rejected-name", "unnamed-value",
                                  "pause-clamped-unchanged", "pause-changed-wire", "zai-1214"])
def test_ordinary_output_refusal_compares_the_final_wire_value(tmp_path, monkeypatch, case):
    import httpx

    from ouroboros.response_limits import ResponseLimit
    from tests._openai_sse import streamed_reply

    from ouroboros.model_wait import ModelWaitInterrupted

    sent, requested, waits = [], [], []
    real_call = loop.call_llm_with_retry
    interrupted = case.startswith("pause-")
    wire_unchanged = case.endswith("clamped-unchanged")
    final_cap = 16384 if wire_unchanged else 2048
    if interrupted:
        real_prepare = loop_llm_call._prepare_main_messages

        def pause_before_recap(*args, **kwargs):
            if len(requested) == 2:
                assert "_last_llm_failure" not in kwargs["accumulated_usage"]  # cleared by the real caller
                raise ModelWaitInterrupted("owner_pause")
            return real_prepare(*args, **kwargs)

        def warm_resume(_ctx, error):
            assert error.control_reason == "owner_pause"
            waits.append(error.control_reason)
            return None

        monkeypatch.setattr(loop_llm_call, "_prepare_main_messages", pause_before_recap)
        monkeypatch.setattr(loop, "_handle_model_wait_control", warm_resume)
    monkeypatch.setattr("ouroboros.response_limits.response_limit_for_target",
                        lambda _target: ResponseLimit(max_output_tokens=4096))

    def call(*args, **kwargs):
        kwargs["max_tokens"] = 8192 if not requested else final_cap
        requested.append(kwargs["max_tokens"])
        return real_call(*args, **kwargs)

    def peer(request):
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        cap = json.loads(request.content)["max_tokens"]
        sent.append(cap)
        if cap != 4096:
            return streamed_reply()
        if case == "zai-1214":
            return httpx.Response(400, json={"error": {"code": "1214",
                "message": "Parameter `messages[0].content.str` is invalid. Please check the documentation."}})
        code = "unsupported_parameter" if case == "rejected-name" else "invalid_value"
        return httpx.Response(400, json={"error": {"code": code, "type": "invalid_request_error",
            "message": "The request option was rejected.",
            "param": None if case == "unnamed-value" else "max_tokens"}})

    monkeypatch.setattr(loop, "call_llm_with_retry", call)
    text, usage, trace = _technical_refusal_loop(tmp_path, monkeypatch, peer)
    assert waits == (["owner_pause"] if interrupted else [])
    if case.endswith("changed-wire"):
        assert requested == [8192] + [2048] * (1 + interrupted) and sent == [4096, 2048] and text == "4"
    else:
        assert sent == [4096] and trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
        assert requested == ([8192] + [16384] * (1 + interrupted) if wire_unchanged else [8192])
        failure = usage.get("_acting_route_failure") or usage["_last_llm_failure"]
        assert bool(failure.get("refused_output_limit")) is wire_unchanged
        if wire_unchanged:
            assert failure["refused_output_limit"]["value"] == sent[0]
        if case == "zai-1214":
            assert failure["request_parameter_code"] == "invalid_parameter" and failure["failure_code"] == "bad_request"


def test_returned_responses_parameter_error_never_opens_a_recap(tmp_path, monkeypatch):
    import httpx

    sent = []

    def peer(request):
        assert request.method == "POST" and request.url.path == "/v1/responses"
        sent.append(json.loads(request.content))
        base = {"id": "resp_one", "object": "response", "model": "gpt-6.1-terra", "output": []}
        frames = [{"type": "response.created", "response": {**base, "status": "in_progress"}},
                  {"type": "response.failed", "response": {**base, "status": "failed", "error": {
                      "code": "unsupported_parameter", "param": "instructions", "message": "Unknown field."}}}]
        return httpx.Response(200, content="".join(
            f"event: {frame['type']}\ndata: {json.dumps(frame)}\n\n" for frame in frames),
            headers={"content-type": "text/event-stream"})

    _, usage, trace = _technical_refusal_loop(tmp_path, monkeypatch, peer, responses=True)
    assert len(sent) == 1 and sent[0]["stream"] is True
    failure = usage["_last_llm_failure"]
    assert failure["provider_body_status_code"] == 400 and failure["attempt_end_known"] is True
    assert failure["request_parameter_code"] == "unsupported_parameter"
    assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"


def _terminal(tmp_path, *, current, task_id="parent1"):
    usage = {"_last_llm_error_kind": "provider_outcome_unknown",
             loop_llm_call.RESTORED_UNKNOWN_ROUND_KEY: {"round_id": "round", "count": 1,
                                                "error_kind": "provider_outcome_unknown"}}
    _loop, registry, ctx, trace = _forced_test_context(tmp_path, usage=usage)
    ctx.task_id = registry._ctx.task_id = task_id
    registry._ctx.task_metadata["root_task_id"] = task_id
    if current:
        loop._replace_delivery_candidate(registry, ctx, trace, RAW, control="replace")
    else:
        ctx.messages.append({"role": "assistant", "content": RAW})
    text, usage, trace = loop._handle_provider_unavailable(ctx, error_kind="provider_outcome_unknown",
        wait_cause="transport_unavailable", waited_sec=125.0)
    assert text == RAW
    assert "spent 2.1 min in the provider wait" in usage["terminal_provider_notice"]
    assert "no confirmed provider outcome" in usage["terminal_provider_notice"]
    assert "waited and redialed" not in usage["terminal_provider_notice"]
    return text, usage, trace


@pytest.mark.parametrize(("current", "mode"), [(False, "managed"), (True, "direct")])
def test_pipeline_delivery_and_rebuild_keep_raw_bytes_and_known_wait_custody(tmp_path, monkeypatch, mode, current):
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_k: None)
    text, usage, trace = _terminal(tmp_path, current=current)
    task = {"id": "parent1", "type": "task", "chat_id": 7, "text": "finish the task"}
    if mode != "managed":
        task["_is_direct_chat"] = True
    pending = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None,
        pending, task, text, usage, trace, start_time=0.0, drive_logs=tmp_path / "logs")
    sent = next(row for row in pending if row["type"] == "send_message")
    notice = usage["terminal_provider_notice"]
    stored = load_task_result(tmp_path, "parent1")
    assert stored["result"] == RAW and stored["terminal_provider_notice"] == notice
    assert stored["status"] == "failed"  # same provider-outage category
    if current:
        assert sent["text"] == RAW
    else:
        assert RAW not in sent["text"] and notice in sent["text"]
        assert Path(stored["terminal_salvage_path"]).read_text(encoding="utf-8") == RAW
    replay = build_completed_result_event(tmp_path, task, "parent1", stored)
    assert replay["text"] == sent["text"] and replay["delivery_id"] == sent["delivery_id"]
    assert pending_deliveries(tmp_path)[0]["text"] == sent["text"]
    incidents = []
    notified = send_provider_death_notice(SimpleNamespace(send_with_budget=lambda *a, **k: incidents.append((a, k))),
                                          7, "parent1", stored)
    assert notified is current
    if current:
        # The row says one stable phrase; the provider's own diagnostic is its notice's details (RV4 10).
        assert notice in incidents[0][1]["progress_meta"]["notice"]["details"]
        assert "re-run the task" not in incidents[0][0][1]
        assert "Retry when connectivity returns" not in incidents[0][0][1]


@pytest.mark.parametrize(("current", "outcome"), [
    (False, "message"),
    (False, "silent"),
    (True, "deferred"),
    (True, "tool_delivered"),
])
def test_actual_presence_and_cached_read_keep_authored_speech_and_owner_notice_separate(tmp_path, monkeypatch, outcome, current):
    """An unresolved dispatched attempt is a typed empty 409 on the first call and on replay.

    The forced rail still words the durable row ``provider_unavailable`` and keeps the authored
    draft as its result; the pipeline stamps the loop's own no-resend predicate on that row and
    the Host guard reads the marker back. Neither RAW nor the owner notice becomes speech,
    whatever outcome the envelope claims, and the admitted child keeps its custody.
    """
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_k: None)
    notices = []
    monkeypatch.setattr("ouroboros.presence_runner._write_unresolved_notice",
                        lambda _root, task_id: notices.append(task_id))
    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    created, invoked = [], []
    class Agent:
        def handle_task(self, task):
            invoked.append(task["id"])
            text, usage, trace = _terminal(data, current=current, task_id=task["id"])
            task["_skip_post_task_synthesis"] = True
            ctx = SimpleNamespace(
                drive_root=data, task_id=task["id"], task_metadata=dict(task["metadata"]),
                task_contract=task["task_contract"],
                _presence_completion={"outcome": outcome, "message": "Typed Presence reply"},
                _swarm_handoff_attempt={"status": "scheduled", "task_id": "next-task"},
            )
            pending = []
            pipeline.emit_task_results(SimpleNamespace(drive_root=data, repo_dir=repo), None, None,
                pending, task, text, usage, trace, start_time=0.0, drive_logs=data / "logs", ctx=ctx)
            return pending
    def factory(**kwargs):
        created.append(kwargs)
        return Agent()
    args = dict(admission=_admission(), event=_event(), repo_dir=repo, drive_root=data,
                agent_factory=factory, gate=PresenceTurnGate(2))
    with pytest.raises(PresenceTurnError) as first:
        run_presence_turn(**args)
    with pytest.raises(PresenceTurnError) as replay:
        run_presence_turn(**args)
    task_id = first.value.turn_ref
    assert invoked == [task_id] and len(created) == 1  # replay never regenerates
    stored = load_task_result(data, task_id)
    notice = stored["terminal_provider_notice"]
    assert stored["result"] == RAW and "no terminal provider outcome" in notice
    marker = stored["metadata"]["presence_unknown_outcome"]
    assert marker["source"] == "provider_outcome_unknown_no_resend"
    assert marker["error_kind"] == "provider_outcome_unknown"
    assert "presence_retry_proof" not in stored["metadata"]  # unknown is not not_started
    assert stored["metadata"]["presence_work_ref"] == "next-task"
    assert stored["metadata"]["presence_result_text"] == (RAW if current else "")  # the envelope, not speech
    for err in (first.value, replay.value):
        assert err.code == "presence_attempt_outcome_unknown"
        assert (err.turn_ref, err.work_ref) == (task_id, "next-task")  # admitted child custody preserved
        response = _presence_exception(err, 409)
        body = json.loads(response.body)
        assert response.status_code == 409 and body["code"] == "presence_attempt_outcome_unknown"
        assert body["disposition"] == "retained" and not body.get("text") and "outcome" not in body
        assert body["error"] == "presence_attempt_outcome_unknown: source_event_id"
        assert (body["turn_ref"], body["work_ref"]) == (task_id, "next-task")
        assert all(RAW not in str(value) and notice not in str(value) for value in body.values())
    # Each refusal consults the recovery-fact writer (mocked here); production deduplicates
    # its nonfinal room observation through presence_recovery_recorded, without owner speech.
    assert notices == [task_id] * 2
    view = presence_result_from_stored(stored, task_id)
    assert (view.outcome, view.text, view.work_ref) == ("silent", "", "next-task")


@pytest.mark.parametrize("reason", [REASON_OWNER_REQUESTED_FINALIZATION, "deadline", "budget ceiling reached"])
def test_real_mailbox_wait_exit_carries_the_control_cause_without_another_call(tmp_path, monkeypatch, reason):
    calls = []
    def fail(_llm, _messages, _model, _tools, _effort, _retries, _logs, _tid, _round, _queue, usage, *_a, **_k):
        calls.append(_tid)
        mid = "control"
        if reason == REASON_OWNER_REQUESTED_FINALIZATION:
            intent = cancel_intents.request_cancel(tmp_path, "t-wait", requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            mid = owner_stop_control_id(intent)
        write_owner_message(tmp_path, reason, "t-wait", msg_id=mid, kind=KIND_FINALIZE_NOW)
        usage["_last_llm_error_kind"] = "transport_unavailable"
        return None, 0.0
    monkeypatch.setattr(loop, "call_llm_with_retry", fail)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    text, usage, trace = loop.run_llm_loop(**_loop_kwargs(tmp_path, ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path), []))
    assert len(calls) == 1
    assert usage["execution_status"] == "infra_failed" and usage["reason_code"] == "provider_unavailable"
    assert trace["forced_finalization"]["source"] == "transport_unavailable_no_resend"
    assert _read_network_wait_events(tmp_path)[-1]["detail"] == "finalize_now"
    if reason == REASON_OWNER_REQUESTED_FINALIZATION:
        assert "owner requested Wrap up" in text and "own limits ran out" not in text
        assert "no new summary request was sent" in usage["terminal_provider_notice"].lower()
    else:
        assert "owner requested Wrap up" not in text and "ended as an outage" in text


def test_deadline_text_does_not_hide_an_existing_unknown_attempt():
    usage = {"_last_llm_error_kind": "provider_outcome_unknown"}
    text = loop_transport.provider_terminal_fallback_text(usage, is_context_overflow=False,
        is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=True)
    assert "owner deadline" in text and "no terminal provider outcome" in text
    assert "no retry or paid fallback was sent" in text


def test_provider_terminal_text_claims_only_recorded_recovery_facts():
    ordinary = loop_transport.provider_terminal_fallback_text(
        {"_last_llm_error_kind": "provider_transient", "_last_llm_error": "HTTP 503"},
        is_context_overflow=False, is_transport_wait=False, waited_sec=0.0,
        is_deadline_exhausted=False,
    )
    assert "provider returned no usable response" in ordinary
    assert "same-model reroute" not in ordinary

    unknown = loop_transport.provider_terminal_fallback_text(
        {"_last_llm_error_kind": "provider_outcome_unknown"},
        is_context_overflow=False, is_transport_wait=False, waited_sec=0.0,
        is_deadline_exhausted=False,
    )
    assert unknown.count("dispatched request has no terminal provider outcome") == 1
    assert "same-model reroute" not in unknown


def _mismatch_round_context(tmp_path, monkeypatch, *, emit_progress, applied_values):
    """A Main round whose subscription answer reports a lowered effort."""
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    ctx = loop._RoundModelCallContext(
        llm=None, messages=[], tools=registry, context_fit_plan=None,
        active_model="claudexor::codex=model", tool_schemas=[], active_effort="high",
        max_retries=1, drive_logs=tmp_path / "logs", task_id="task-7", round_idx=1,
        event_queue=None, accumulated_usage={}, task_type="task", active_use_local=False,
        active_context_mode="max", drive_root=tmp_path, model_role="main",
        emit_progress=emit_progress,
    )

    route = {"credentialProfileId": "account-a", "model": "codex=model"}

    def chat(**_kwargs):
        reported = next(applied_values)
        return {"role": "assistant", "content": "done"}, {
            "provider": "claudexor", "cost": 0.0,
            "effort": {"requested": "high", "sent": {"options.reasoningEffort": "high"},
                       "reported": reported, "report_source": "provider_applied_options"},
            "claudexor": {"route": dict(route), "requested_options": {"reasoningEffort": "high"},
                          "applied_options": {"reasoningEffort": reported}},
        }

    ctx.llm = SimpleNamespace(chat=chat)
    monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda _ctx: False)
    return ctx


def test_effort_mismatch_emits_no_chat_toast_or_incident_across_rounds(tmp_path, monkeypatch):
    progress = []
    ctx = _mismatch_round_context(
        tmp_path, monkeypatch, applied_values=iter(("medium", "low")),
        emit_progress=lambda text, *, incident=None: progress.append((text, incident)),
    )
    loop._dispatch_round_model(ctx, None, attempt_cap=None)
    loop._dispatch_round_model(ctx, None, attempt_cap=None)

    assert progress == []
    rows = [json.loads(line) for line in (ctx.drive_logs / "events.jsonl").read_text().splitlines()]
    rounds = [row for row in rows if row.get("type") == "llm_round"]
    assert [row["effort"]["reported"] for row in rounds] == ["medium", "low"]
    assert "_options" not in ctx.accumulated_usage


def test_failed_round_route_never_borrows_the_previous_applied_options(tmp_path, monkeypatch):
    """Failed rounds cannot borrow previous options into a fresh success log."""
    from ouroboros.llm_claudexor import ClaudexorModelError

    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    usage = {}
    route_a = {"model": "MODEL-A", "credentialProfileId": "acct-a", "source": "codex"}
    route_b = {"model": "MODEL-B", "credentialProfileId": "acct-b", "source": "claude"}

    def served(route, requested, applied):
        return {"role": "assistant", "content": "done"}, {"claudexor": {
            "route": dict(route), "applied_options_source": "provider_response",
            "requested_options": {"reasoningEffort": requested},
            "applied_options": {"reasoningEffort": applied}}}

    def failed(route):
        raise ClaudexorModelError({"code": "model_operation_failed", "message": "engine down",
                                   "context": {"httpStatus": 503}}, route=route)

    rounds = [lambda: served(route_a, "xhigh", "low"), lambda: failed(route_b),
              lambda: served(route_b, "high", "medium")]

    for index, step in enumerate(rounds):
        monkeypatch.setattr(loop_llm_call, "_send_main_candidate",
                            lambda *_args, _step=step, **_kwargs: _step())
        loop_llm_call.call_llm_with_retry(
            SimpleNamespace(), [], "MODEL", [], "xhigh", 1, logs, "task-1", index, None, usage,
            "task", attempt_cap=1, initial_messages=[])
        assert "_options" not in usage
        if index == 1:
            assert usage["_model_route"] == route_b

    rows = [json.loads(line) for line in (logs / "events.jsonl").read_text().splitlines()]
    rounds = [row for row in rows if row.get("type") == "llm_round"]
    assert [row["claudexor"]["route"] for row in rounds] == [route_a, route_b]
    assert [row["claudexor"]["requested_options"]["reasoningEffort"] for row in rounds] == ["xhigh", "high"]
    assert [row["claudexor"]["applied_options"]["reasoningEffort"] for row in rounds] == ["low", "medium"]
    assert all(row["claudexor"]["applied_options_source"] == "provider_response" for row in rounds)


def test_mismatch_round_never_calls_the_one_argument_tool_context_emitter(tmp_path, monkeypatch):
    """The frozen ToolContext seam takes one argument and stays out of this notice."""
    seen = []
    ctx = _mismatch_round_context(tmp_path, monkeypatch, emit_progress=None,
                                  applied_values=iter(("medium",)))
    ctx.tools._ctx.emit_progress_fn = seen.append  # rejects incident=, exactly like the ABI default

    loop._dispatch_round_model(ctx, None, attempt_cap=None)

    assert seen == [] and "_options" not in ctx.accumulated_usage


def test_body_error_diagnostic_is_masked_before_terminal_publication(tmp_path, monkeypatch):
    from ouroboros.utils import sanitize_tool_result_for_log
    from tests.test_transport_death_retry import _ScriptedLLM, _primary_call

    secret = "synthetic_notice_canary_" + "x" * 32
    body = "Request failed for api_key=" + secret
    assert secret not in sanitize_tool_result_for_log(body)
    usage = {}
    llm = _ScriptedLLM(({"content": "", "tool_calls": []}, {
        "cost": 0.0, "provider_error": {"kind": "provider_error", "code": "401", "message": body},
    }))
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    message, _ = _primary_call(llm, tmp_path / "logs", usage)
    assert message is None and llm.calls == 1
    own = loop_transport.provider_failure_hint(usage, failure=usage["_last_llm_failure"])
    assert "Request failed for api_key=" in own and "***" in own and secret not in own
    # Exercise terminal composition after a lost dispatch, without buying a recap.
    usage["_pending_transport_outcome"] = {"physical_attempt_id": "pa-notice", "outcome": "unknown"}
    _, registry, ctx, trace = _forced_test_context(tmp_path, usage=usage)
    forced_calls = []
    ctx.llm = SimpleNamespace(chat=lambda **kw: forced_calls.append(kw) or (None, {}))
    loop._replace_delivery_candidate(registry, ctx, trace, RAW, control="replace")
    text, usage, trace = loop._handle_provider_unavailable(ctx, error_kind=usage["_last_llm_error_kind"])
    assert forced_calls == []
    notices = []
    assert send_provider_death_notice(SimpleNamespace(send_with_budget=lambda *a, **k: notices.append(
        a[1] + "\n" + k["progress_meta"]["notice"]["details"])), 7, "parent1", usage)  # the words and their details
    assert text == RAW
    assert secret not in usage["_last_llm_error"] + usage["terminal_provider_notice"] + notices[0]
    foreign = usage["terminal_provider_notice"] + "\n" + notices[0]
    assert "Request failed for api_key=" not in foreign and "***" not in foreign


# ---- 12.10 incident: owner-facing terminal truth (transport-not-delivered sprint) ----

def test_host_authored_primary_carries_its_own_notice_without_a_second_row():
    """A host-authored primary (the notice itself, or a salvage receipt) already
    says it; a model-authored primary still gets the separate not-completed row."""
    sent = []
    ctx = SimpleNamespace(send_with_budget=lambda *a, **k: sent.append({"text": a[1], **k}))
    for origin in ("host_notice", "host_salvage"):
        assert send_provider_death_notice(ctx, 7, "t1", {"terminal_origin": origin,
                                                         "terminal_provider_notice": "⚠️ n"}) is False
    assert sent == []
    assert send_provider_death_notice(ctx, 7, "t1", {"terminal_origin": "model_final",
                                                     "terminal_provider_notice": "⚠️ n"}) is True
    assert sent and "⚠️ n" in sent[0]["progress_meta"]["notice"]["details"] and "⚠️" not in sent[0]["text"]


def test_a_request_that_never_started_generation_is_not_called_a_provider_reply():
    from ouroboros.loop_transport import provider_terminal_fallback_text

    flags = dict(is_context_overflow=False, is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=False)
    released = provider_terminal_fallback_text(
        {"_last_llm_error_kind": "auth_error", "_last_llm_attempt_custody": "released"}, **flags)
    assert released.startswith("⚠️ The model request did not start generation.")
    assert "returned no usable response" not in released and "provider rejected" not in released
    answered = provider_terminal_fallback_text(
        {"_last_llm_error_kind": "provider_error", "_last_llm_attempt_custody": "settled"}, **flags)
    assert answered.startswith("⚠️ The model provider returned no usable response.")
    # A stale released fact never hides a dispatched attempt whose outcome is unknown.
    unknown = provider_terminal_fallback_text(
        {"_last_llm_error_kind": "provider_outcome_unknown", "_last_llm_attempt_custody": "released"}, **flags)
    assert "did not start generation" not in unknown


def test_no_terminal_promises_a_retry_that_nothing_performs():
    from ouroboros.loop_transport import provider_recovery_hint, provider_terminal_fallback_text

    flags = dict(is_context_overflow=False, is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=False)
    for kind in ("provider_error", "provider_transient", "rate_limit", "llm_empty_response"):
        assert provider_recovery_hint({"_last_llm_error_kind": kind}) == ""
        assert "consciousness" not in provider_terminal_fallback_text({"_last_llm_error_kind": kind}, **flags)


@pytest.mark.parametrize("code", ["transport_not_delivered", "model_account_unavailable"])
def test_a_waited_out_delivery_failure_names_its_typed_code(code):
    from ouroboros.loop_transport import provider_terminal_fallback_text

    text = provider_terminal_fallback_text(
        {"_last_llm_error_kind": "transport_unavailable", "_last_llm_provider_code": code},
        is_context_overflow=False, is_transport_wait=True, waited_sec=300.0, is_deadline_exhausted=False)
    assert text.startswith("⚠️ The request did not reach the provider; the work waited and redialed for 5.0 min")
    assert text.endswith(f" Last reported code: {code}.")
    assert "Could not establish" not in text and "provider outage" not in text


def test_a_usable_response_clears_the_released_attempt_fact():
    from ouroboros.loop_llm_call import _take_response_facts

    usage = {"_last_llm_attempt_custody": "released", "_last_llm_error_kind": "transport_unavailable"}
    _take_response_facts({}, {"role": "assistant", "content": "ok"}, usage)
    assert "_last_llm_attempt_custody" not in usage and "_last_llm_error_kind" not in usage


def test_a_withheld_route_ends_the_turn_in_the_guards_own_words(monkeypatch):
    """Only a selected attempt's before-send receipt can explain a request the host did not send."""
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.loop_transport import provider_terminal_fallback_text

    flags = dict(is_context_overflow=False, is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=False)
    words = ("The server at http://server.invalid:8000 does not show which program it runs; "
             "nothing was sent. To allow it, turn on the consent in Settings.")
    usage, _ = _record_display(monkeypatch, UnidentifiedRouteWithheld("ollama_guard_consent", words))
    own = usage["_last_llm_failure"]
    assert own["provider_not_dispatched"] is True and own["presend_guidance"] == words
    other = "Different route; nothing was sent."
    usage["_last_llm_route_withheld"] = other
    withheld = provider_terminal_fallback_text(usage, round_idx=2, **flags)
    assert withheld.startswith("⚠️ " + words) and "nothing was sent" in withheld
    assert all(term not in withheld for term in (other, "returned no usable response", "classified the failure"))
    ordinary = provider_terminal_fallback_text(usage, round_idx=3, **flags)
    assert ordinary.startswith("⚠️ The model request ended without a usable response.")
    assert words not in ordinary and other not in ordinary
    loop_llm_call._take_response_facts({}, {"tool_calls": []}, usage)
    assert "_last_llm_route_withheld" not in usage


@pytest.mark.parametrize(("cause", "code"), [
    pytest.param("bad_request", "provider_request_refused", id="request-refused"),
    pytest.param("request_too_large", "provider_request_too_large", id="too-large"),
    pytest.param("quota_exhausted", "provider_quota_refused", id="quota"),
    pytest.param("auth_error", "provider_auth_refused", id="auth"),
    pytest.param("content_filter", "provider_content_refusal", id="content-stop"),
    pytest.param("access_refused", "provider_access_refused", id="refused-403"),
])
def test_a_stamped_refusal_is_one_incident_on_the_card_and_in_the_chat(cause, code):
    """#3547/#4284: a received refusal's stamped cause is one incident: its own code, and the card's provider line is
    the chat incident's phrase; only an unstamped ending keeps the outage default. Display projection only: a
    structured cause with no provider body, network or payload."""
    from ouroboros.task_finalization import _provider_incident, provider_incident_line

    final_result = {"terminal_provider_cause": cause, "terminal_origin": "model_final",
                    "terminal_provider_notice": "⚠️ The model provider returned no usable response."}
    sent = []
    chat = SimpleNamespace(send_with_budget=lambda *a, **k: sent.append((k["progress_meta"]["notice"]["code"], a[1])))
    assert send_provider_death_notice(chat, 7, "shape", final_result)
    assert send_provider_death_notice(chat, 7, "shape", {**final_result, "terminal_provider_cause": ""})
    (said_code, said), (default_code, default) = sent
    assert (said_code, said) == (code, provider_incident_line(final_result)) == _provider_incident(cause)
    assert default_code == "provider_outage" and "outage" in default and "outage" not in said
    assert not any(advice in said.casefold() for advice in ("sign in", "sign-in", "log in", "login"))


_THIS_ROUND = {"round": 2, "round_id": "exec:round:2"}
_ENDED = {**_THIS_ROUND, "attempt_custody_state": "settled", "attempt_end_known": True}
_POLICY_403 = {**_ENDED, "failure_code": "auth_error", "stream_403_display_kind": "content_filter"}
_PLAIN_403 = {**_ENDED, "failure_code": "auth_error", "stream_403_display_kind": "access_refused"}
_FIELD = {**_ENDED, "failure_code": "bad_request", "provider_code": "unsupported_parameter"}


@pytest.mark.parametrize(("rows", "cause"), [
    pytest.param([_POLICY_403], "content_filter", id="content-policy-frame"),
    pytest.param([_PLAIN_403], "access_refused", id="plain-frame"),
    pytest.param([{**_THIS_ROUND, "failure_code": "content_filter"}], "content_filter", id="filtered-reply"),
    pytest.param([_FIELD], "bad_request", id="received-request-refusal"),
    pytest.param([_POLICY_403, _THIS_ROUND], "content_filter", id="a-later-summary-answer-changes-nothing"),
    pytest.param([_POLICY_403, {**_ENDED, "failure_code": "context_overflow", "attempt_custody_state": "released",
                                "attempt_end_known": False}], "content_filter", id="an-unsent-alternative-changes-nothing"),
    pytest.param([_POLICY_403, _PLAIN_403], "access_refused", id="a-later-frame-is-its-own"),
    pytest.param([_POLICY_403, _FIELD], "bad_request", id="a-later-refusal-is-its-own"),
    pytest.param([_POLICY_403, {**_THIS_ROUND, "failure_code": "provider_outcome_unknown",
                                "attempt_custody_state": "unresolved"}], "provider_outcome_unknown", id="a-later-unknown-is-no-content-stop"),
    pytest.param([{**_FIELD, "attempt_custody_state": "dispatched", "attempt_end_known": False}], "",
                 id="a-refusal-without-a-known-end"),
    pytest.param([{**_POLICY_403, "round": 1, "round_id": "exec:round:1"}], "", id="an-earlier-round"),
    pytest.param([{**_POLICY_403, "round_id": ""}], "", id="missing-round-id"),
    pytest.param([{**_POLICY_403, "round_id": "earlier-exec:round:2"}], "", id="another-execution"),
])
def test_a_terminal_names_its_rounds_last_sent_failure(rows, cause):
    """#4284/#3547 over inert rows: the cause a terminal of round 2 stamps is that round's last sent failure the
    provider typed. Display only: no send decision reads it."""
    from ouroboros.primary_route_observation import terminal_display_cause

    usage = {"execution_id": "exec", "llm_call_refs": [{"llm_call_id": f"call-{i}", **row} for i, row in enumerate(rows)]}
    assert terminal_display_cause(usage, 2) == cause


def _record_display(monkeypatch, error, usage=None):
    events, usage = [], {"execution_id": "exec"} if usage is None else usage
    monkeypatch.setattr(loop_llm_call, "append_jsonl", lambda _, event, **kw: events.append(event) or True)
    monkeypatch.setattr(loop_llm_call, "has_log_sink", lambda: True)
    monkeypatch.setattr(loop_llm_call, "canonical_owner_root", lambda *args, **kw: Path(".").resolve())
    monkeypatch.setattr(loop_llm_call, "_scope_lineage", lambda: {})
    loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
        task_id="shape", task_type="task", execution_id="exec", round_id=_THIS_ROUND["round_id"],
        llm_call_id="current", round_idx=2, attempt=0, model="m", use_local=True,
        request_ref=None, drive_logs=Path("logs"), event_queue=None, accumulated_usage=usage))
    return usage, events


def _terminal_views(usage, *, incident_codes=None):
    from ouroboros.primary_route_observation import terminal_display_cause
    from ouroboros.task_finalization import provider_terminal_body
    from ouroboros.terminal_projection import provider_completion_fields

    notice = loop_transport.provider_terminal_fallback_text(
        usage, round_idx=2, is_context_overflow=False, is_transport_wait=False,
        waited_sec=0, is_deadline_exhausted=False)
    record = {"status": "failed", "reason_code": "provider_unavailable", "terminal_origin": "model_final",
              "terminal_provider_cause": terminal_display_cause(usage, 2), "terminal_provider_notice": notice}
    sent = []
    chat = SimpleNamespace(send_with_budget=lambda chat_id, text, **kwargs: sent.append((text, kwargs["progress_meta"])))
    assert send_provider_death_notice(chat, 7, "shape", record)
    [(incident, progress_meta)] = sent
    if incident_codes is not None:
        incident_codes.append(progress_meta["notice"]["code"])
    card = provider_completion_fields(record).get("completion_notice", {}).get("provider_incident", "")
    return notice, card, incident, provider_terminal_body("", notice)


@pytest.mark.parametrize(("value", "words", "incident_code"), [
    pytest.param("server_overloaded", "The provider reported server overload.", "provider_overloaded", id="server-overloaded"),
    pytest.param("overloaded_error", "The provider reported server overload.", "provider_overloaded", id="overloaded-error"),
    pytest.param("resource_unavailable", "The provider reported that a requested resource was unavailable.",
                 "provider_resource_unavailable", id="resource"),
    pytest.param("rate_limit_error", "The provider reported a rate limit.", "provider_rate_limited", id="rate-limit-error"),
    pytest.param("rate_limit_exceeded", "The provider reported a rate limit.", "provider_rate_limited", id="rate-limit-exceeded"),
    pytest.param("server_is_overloaded", "The provider reported server overload.", "provider_overloaded", id="server-is-overloaded"),
    pytest.param("service_unavailable_error", "The provider reported server overload.", "provider_overloaded", id="service-unavailable-error"),
    pytest.param("undocumented_overload_spelling", "", None, id="undocumented-spelling"),
    pytest.param("private-fixture-value", "", None, id="private"),
    pytest.param("   ", "", None, id="blank"),
    pytest.param(7, "", None, id="number"),
    pytest.param({}, "", None, id="object"),
])
def test_diagnostic_type_names_only_this_attempt(monkeypatch, value, words, incident_code):
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.primary_route_observation import failed_attempt_facts

    problem = {"code": "invalid_request", "message": "Codex model request was refused (HTTP 400).",
               "retryable": False, "context": {"httpStatus": 400}}
    ordinary = ClaudexorModelError(problem)
    error = ClaudexorModelError({**problem, "context": {
        **problem["context"], "diagnosticVendorType": value, "providerMessage": "private diagnostic fixture"}})
    assert "private diagnostic fixture" not in error.display_message
    error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="received-fixture", provider_status_code=400)
    error.provider_response_received = True
    usage, events = _record_display(monkeypatch, error)
    failure = usage["_last_llm_failure"]
    assert failure["attempt_end_known"] is True
    assert failure["failure_code"] == loop_llm_call.classify_llm_exception(ordinary).kind
    api = next(event for event in events if event["type"] == "llm_api_error")
    assert api.get("diagnostic_vendor_type") == failure.get("diagnostic_vendor_type") == (value if words else None)
    incident_codes = []
    views = (_terminal_views(usage, incident_codes=incident_codes) + (api["error"], loop_transport.provider_failure_hint(usage),
             loop_transport.fallback_reason_text(usage, "m", True), failed_attempt_facts(usage, "m", True)))
    if words:
        assert loop_transport.owner_provider_fields(error) == {"diagnostic type": value}
        assert all(words in view for view in views)
        assert incident_codes == [incident_code]
    else:
        assert error.display_message == ordinary.display_message
        assert loop_transport.owner_provider_fields(error) == {}
        if isinstance(value, str) and value.strip():
            assert value not in json.dumps([events, views])
    # A later attempt's fields, even on the same model, cannot explain this one.
    usage["llm_call_refs"].append({**_ENDED, "llm_call_id": "later", "failure_code": "bad_request", "model": "m"})
    usage["_last_llm_failure"] = usage["llm_call_refs"][-1]
    assert not any("server overload" in view or "requested resource" in view for view in _terminal_views(usage))


def test_other_technical_refusals_keep_the_reported_field():
    from ouroboros.llm_claudexor import ClaudexorModelError

    error = ClaudexorModelError({"code": "unsupported_parameter", "message": "Request refused.",
                                 "context": {"httpStatus": 400, "vendorCode": "unsupported_parameter", "parameter": "tools"}})
    assert loop_transport.owner_provider_fields(error) == {"code": "unsupported_parameter", "parameter": "tools"}


def _route_view(failure):
    from ouroboros.primary_route_observation import route_facts_text

    ctx = SimpleNamespace(primary_route={"model": "m", "use_local": True, "role": "main"})
    return route_facts_text(ctx, model="local-spare", use_local=True, role="fallback:0", failed_model="m",
                            failure=failure, waiter=None)


@pytest.mark.parametrize(("metadata", "conflict", "kind", "words"), [
    pytest.param({"error_type": "content_policy_violation"}, False, "content_filter",
                 "The provider's content filter stopped this request.", id="explicit-stop"),
    pytest.param({}, False, "access_refused", "The provider refused access to this request.", id="ordinary-403"),
    pytest.param({"other": "content_policy_violation"}, False, "access_refused",
                 "The provider refused access to this request.", id="other-field"),
    pytest.param({"error_type": "content_policy_violation"}, True, "unattributed_403",
                 "The provider reported HTTP 403 on a stream that could not be tied to this request.", id="unrelated-frame"),
])
def test_received_403_projects_only_the_reported_fact(monkeypatch, metadata, conflict, kind, words):
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.primary_route_observation import failed_attempt_facts

    private = "private-fixture-sentence"
    error = ProviderStreamError({"error": {"code": 403, "message": private, "type": "fixture label", "metadata": metadata}})
    error.stream_receipt = {"model_output_received": True, "generation_conflict": conflict}
    usage, events = _record_display(monkeypatch, error)
    api = next(event for event in events if event["type"] == "llm_api_error")
    assert api["error"] == api["provider_message"] == words
    assert api["stream_403_display_kind"] == usage["_last_llm_failure"]["stream_403_display_kind"] == kind
    assert private not in json.dumps(events) and "fixture label" not in json.dumps(events)
    assert "provider_error_type" not in api
    assert not {"_last_llm_provider_message", "_last_llm_provider_answer"} & usage.keys()
    views = _terminal_views(usage) + (failed_attempt_facts(usage, "m", True),)
    assert all(words in view for view in views)
    assert all(term not in view.lower() for view in views for term in (private, "sign in", "sign-in", "api key", "switch_model"))
    # An answering fallback sees the closed projection, even if the operational row carries the private type.
    route = _route_view({**usage["_last_llm_failure"], "error": private, "provider_code": "fixture label"})
    assert route.startswith("[ROUTE FACTS]") and words in route and "HTTP 403" in route
    assert all(term not in route for term in (private, "fixture label", "Recorded error text:"))
    assert error.body["error"]["message"] == private and error.body["error"]["type"] == "fixture label"


def test_stream_timeout_403_has_only_closed_public_diagnostics(monkeypatch):
    from ouroboros.llm_stream import ProviderStreamError

    error = ProviderStreamError({"error": {"code": 403, "type": "timeout_error", "message": "fixture sentence"}})
    error.physical_attempt_capture = SimpleNamespace(state="unresolved", attempt_id="stream-fixture")
    usage, events = _record_display(monkeypatch, error)
    api = next(row for row in events if row["type"] == "llm_api_error")
    assert api["explicit_timeout"] and api["attempt_end_known"] is False
    assert api["status_code"] == 403 and api["provider_code"] == "403"
    assert "provider_error_type" not in api and "stream_403_display_kind" not in api
    assert error.body["error"]["message"] == "fixture sentence"
    views = _terminal_views(usage)
    assert "server timeout" in views[0] and "unconfirmed" in views[0]
    assert "fixture sentence" not in json.dumps([events, views])
    assert "timeout_error" not in json.dumps([events, views])
    route = _route_view(usage["_last_llm_failure"])
    assert "HTTP 403 in a stream timeout" in route and "timeout_error" not in route


def test_terminal_missing_key_guidance_belongs_only_to_the_selected_unsent_attempt(monkeypatch):
    from ouroboros.credential_refusal import CredentialMissing

    first = CredentialMissing("openrouter", "", "m")
    usage, _ = _record_display(monkeypatch, first)
    own = usage["_last_llm_failure"]
    unrelated = CredentialMissing("openai", "", "another-model").route_caution
    skip = {**own, "llm_call_id": "skipped", "model": "another-model", "presend_guidance": unrelated}
    usage.update(_last_llm_route_withheld=unrelated, _acting_route_failure=own, _last_llm_failure=skip)
    usage["llm_call_refs"].append(skip)
    notice = _terminal_views(usage)[0]
    assert "OpenRouter, so m was not asked" in notice and "Settings › Accounts and keys" in notice
    assert "another-model" not in notice
    usage["llm_call_refs"].append({**_ENDED, "llm_call_id": "sent", "model": "sent-model", "failure_code": "bad_request"})
    assert "could not get an API key" not in _terminal_views(usage)[0]


def test_scoped_pre_send_terminal_keeps_its_own_reset_not_the_skipped_route():
    primary = {**_THIS_ROUND, "model": "primary", "attempt_custody_state": "released", "llm_call_id": "primary-call",
               "failure_code": "subscription_window_exhausted", "reset_at": "2026-12-03T08:00:00Z"}
    skipped = {**_THIS_ROUND, "model": "alternative", "llm_call_id": "skip", "provider_not_dispatched": True,
               "failure_code": "provider_policy_refusal", "reset_at": "2026-12-04T08:00:00Z"}
    usage = {"execution_id": "exec", "llm_call_refs": [primary, skipped],
             "_acting_route_failure": primary, "_last_llm_failure": skipped}
    notice, card, incident, _body = _terminal_views(usage)
    assert "did not start generation" in notice and "spent subscription window" in notice
    assert primary["reset_at"] in notice and skipped["reset_at"] not in notice
    assert all("did not start generation" in line for line in (card, incident))
    assert all("outage" not in line and "provider returned" not in line for line in (notice, card, incident))
    # A newer unknown attempt must not be rendered as the earlier pre-send fact.
    usage["llm_call_refs"].append({**_THIS_ROUND, "failure_code": "provider_outcome_unknown", "attempt_custody_state": "unresolved"})
    assert "did not start generation" not in _terminal_views(usage)[0]


def test_round_description_names_only_received_stream_stops_and_sent_alternatives():
    from ouroboros.primary_route_observation import round_failure_words

    usage = {"execution_id": "exec", "llm_call_refs": [
        {**_POLICY_403, "model": "streaming-model"},
        {**_ENDED, "model": "other-model", "failure_code": "provider_transient", "status_code": 503},
        {**_FIELD, "model": "unasked-model", "provider_not_dispatched": True},
    ]}
    words = round_failure_words(usage, 2)
    assert "a content filter stop reported by the provider" in words and "streaming-model" in words
    assert "other-model" in words and "authentication" not in words and "unasked-model" not in words


@pytest.mark.parametrize(("status", "diagnostic", "cause", "code"), [
    (503, "server_overloaded", "server_is_overloaded", "provider_overloaded"),
    (504, "request_timeout", "server_timeout", "provider_server_timeout"),
])
def test_server_diagnostic_keeps_the_incident_and_details(status, diagnostic, cause, code):
    from ouroboros.primary_route_observation import terminal_display_cause
    from ouroboros.task_finalization import terminal_incident_view

    row = {**_ENDED, "status_code": status, "failure_code": "provider_transient", "diagnostic_vendor_type": diagnostic,
           "provider_display": {"_last_llm_provider_fields": {"code": "example_code"}}}
    usage = {"execution_id": "exec", "llm_call_refs": [row]}
    record = _terminal_views(usage)
    assert terminal_display_cause(usage, 2) == cause
    phrase, meta = terminal_incident_view(cause, record[0])
    assert phrase == record[1] == record[2]
    assert "example_code" not in phrase and "Reported error code" in meta["notice"]["details"]
    assert meta["notice"]["code"] == code and "Logs" in meta["notice"]["details"]
    row["attempt_end_known"] = False
    assert terminal_display_cause(usage, 2) == ""


def test_later_unknown_outcome_does_not_quote_the_previous_request():
    usage = {"execution_id": "exec", "_last_llm_provider_message": "a private earlier sentence",
             "_last_llm_provider_call_id": "first", "_last_llm_error_kind": "auth_error",
             "llm_call_refs": [{**_POLICY_403, "llm_call_id": "first"},
                               {**_THIS_ROUND, "llm_call_id": "last", "failure_code": "provider_outcome_unknown",
                                "attempt_custody_state": "unresolved"}]}
    views = _terminal_views(usage)
    for view in views:
        assert any(word in view.lower() for word in ("unknown", "no terminal provider outcome", "no confirmed provider outcome"))
    assert all(term not in view.lower() for view in views for term in ("content filter", "private earlier", "sign-in"))


@pytest.mark.parametrize(("marked", "retained"), [
    pytest.param(True, False, id="marked-primary"),
    pytest.param(True, True, id="marked-retained"),
    pytest.param(False, False, id="plain-primary"),
])
def test_stream_403_reaches_stored_result_and_card(tmp_path, monkeypatch, marked, retained):
    from contextvars import Context

    import httpx

    from ouroboros.llm_stream import ProviderStreamError, consume_stream
    from ouroboros.terminal_projection import provider_completion_fields

    def no_model(*_a, **_kw):
        pytest.fail("displaying recorded facts must not call a model")

    # Fix the no-call branch independently of the diagnostic under test.
    monkeypatch.setattr(loop, "provider_no_call_source", lambda *_a, **_kw: ("test_display_only", False))
    monkeypatch.setattr(loop, "_forced_final_answer", no_model)
    monkeypatch.setattr(loop_llm_call, "_send_main_candidate", no_model)
    monkeypatch.setattr(loop_llm_call, "canonical_owner_root", lambda root: root.resolve())
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)
    usage = {"execution_id": "frame-test"}
    _, registry, ctx, trace = _forced_test_context(tmp_path, usage=usage)
    ctx.llm = SimpleNamespace(chat=no_model)
    if retained:
        loop._replace_delivery_candidate(registry, ctx, trace, RAW, control="selected")

    marker = "synthetic-private-frame-marker"
    # ``flagged_input`` alone says moderation too (OpenRouter documents it for nothing else).
    metadata = {"flagged_input": marker, "error_type": "content_policy_violation"} if marked else {"raw": marker}
    frames = ({"choices": [{"index": 0, "delta": {"content": "part"}}]},
              {"error": {"code": 403, "message": marker, "metadata": metadata}})
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
    with pytest.raises(ProviderStreamError) as received:
        # Buffered bytes, no client or reservation inherited from another test.
        Context().run(consume_stream, httpx.Response(200, content=body))
    assert received.value.stream_receipt["model_output_received"] is True
    loop_llm_call._record_llm_call_error(received.value, loop_llm_call._LlmErrorContext(
        task_id=ctx.task_id, task_type="task", execution_id="frame-test", round_id=f"frame-test:round:{ctx.round_idx}",
        llm_call_id="frame-call", round_idx=ctx.round_idx, attempt=0, model=ctx.active_model, use_local=ctx.active_use_local,
        request_ref=None, drive_logs=ctx.drive_logs, event_queue=None, accumulated_usage=usage))

    kind, code, words = (("content_filter", "provider_content_refusal", "The provider's content filter stopped this request.")
                         if marked else ("access_refused", "provider_access_refused", "The provider refused access to this request."))
    rows = [json.loads(line) for line in (ctx.drive_logs / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    api, = [r for r in rows if r.get("type") == "llm_api_error" and r.get("llm_call_id") == "frame-call"]
    assert api["stream_403_display_kind"] == usage["_last_llm_failure"]["stream_403_display_kind"] == kind
    assert api["error"] == api["provider_message"] == words

    text, usage, trace = loop._handle_provider_unavailable(ctx, error_kind=usage["_last_llm_error_kind"])
    pending = []
    task = {"id": ctx.task_id, "type": "task", "chat_id": 7, "text": "finish the task"}
    pipeline.emit_task_results(SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path), None, None,
                               pending, task, text, usage, trace, start_time=0.0, drive_logs=ctx.drive_logs)
    stored = load_task_result(tmp_path, ctx.task_id)
    assert stored["terminal_provider_cause"] == kind
    assert stored["terminal_provider_notice"] == "⚠️ " + words
    assert provider_completion_fields(stored)["completion_notice"]["provider_incident"] == words
    primary = next(r["text"] for r in pending if r["type"] == "send_message")
    assert primary == stored["result"] == (RAW if retained else stored["terminal_provider_notice"])
    incidents = []
    chat = SimpleNamespace(send_with_budget=lambda _, message, **kw: incidents.append((message, kw["progress_meta"]["notice"])))
    assert send_provider_death_notice(chat, 7, ctx.task_id, stored) is retained
    assert [(message, note["code"]) for message, note in incidents] == ([(words, code)] if retained else [])
    assert marker not in json.dumps([rows, usage["llm_call_refs"], primary, stored["terminal_provider_notice"], incidents])


def test_a_local_template_that_refused_the_tool_exchange_ends_the_turn_in_its_words():
    """A refusal ``local_role_order`` typed (both copies refused while they carried a tool call and its result): after
    the server's own quoted sentence, the host's words say only what was observed (a template with working tools also
    refuses an exchange it cannot read); any other rejected request keeps the generic sentence."""
    import httpx
    import openai

    from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.loop_transport import provider_terminal_fallback_text, stamp_owner_provider_message

    flags = dict(is_context_overflow=False, is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=False)
    said = "Only user, system and assistant roles are supported!"
    body = {"error": {"code": 500, "message": said, "type": "server_error"}}
    request = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
    error = openai.APIStatusError(json.dumps(body), response=httpx.Response(500, json=body, request=request), body=body)
    error.tool_exchange_refused = True  # as ``local_role_order.exchange_refused`` types it
    kind = classify_llm_exception(error)
    usage = {"_last_llm_error_kind": kind.kind, "_last_llm_provider_code": kind.provider_code,
             "_last_llm_attempt_custody": "settled"}
    stamp_owner_provider_message(usage, error, kind)  # the loop's own stamp of the failure
    text = provider_terminal_fallback_text(usage, **flags)
    assert text.startswith("⚠️ The model provider returned no usable response.")
    assert text.index(said) < text.index(TOOL_EXCHANGE_WORDS.strip()) and "rejected as invalid" not in text
    assert TOOL_EXCHANGE_WORDS == (" This server refused the conversation with its previous tool exchange. Its chat "
                                   "template may be unable to read these messages.") and "only converse" not in text
    other = provider_terminal_fallback_text({**usage, "_last_llm_provider_code": "invalid_request_error"}, **flags)
    assert TOOL_EXCHANGE_WORDS.strip() not in other and "rejected as invalid for this route" in other


def test_a_refused_tool_exchange_beside_a_skipped_spare_model_is_diagnosed_once():
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY
    from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS

    def notice(code):
        return _terminal_views({"execution_id": "exec", "llm_call_refs": [{**_FIELD, "provider_code": code}],
                                FALLBACK_PRESEND_SIZE_KEY: {"skipped": [{"route": "fb/one", "words": "no key."}]}})[0]

    refused = notice("tool_exchange_refused")
    assert TOOL_EXCHANGE_WORDS.strip() in refused and refused.count("a rejected request") == 1
    assert "A model request ended with a rejected request." in notice("unsupported_parameter")


def test_an_unavailable_pool_keeps_what_was_tried_and_promises_no_cure():
    refusal = {"reason": "unavailable", "reset_at": "2026-12-26T08:00:00Z",
               "account_rotation": {"stop": "pinned_account"}, "fallbacks_tried": ["a/one", "b/two"]}
    hint = loop_transport.provider_recovery_hint(
        {"resource_refusal": refusal, "_last_llm_reset_at": "another attempt's"}, kind="subscription_window_exhausted")
    assert "quota exhaustion was not established" in hint and "waiting cures" not in hint
    assert "a reset time of 2026-12-26T08:00:00Z; availability remains unconfirmed" in hint and "another" not in hint
    assert "This route asked no further account: it is pinned to one account." in hint
    assert "without an answer: a/one, b/two." in hint
    refusal["account_rotation"] = {"stop": "a_code_without_words"}
    assert " This route asked no further account. Configured" in loop_transport.provider_recovery_hint({"resource_refusal": refusal})
    # A bare reason says no more, and the record of another refusal lends it nothing.
    for other in ({}, {"resource_refusal": {**refusal, "reason": "quota"}}):
        usage = {"_last_llm_resource_refusal": "unavailable", **other}
        assert loop_transport.provider_recovery_hint(usage).endswith("quota exhaustion was not established.")


@pytest.mark.parametrize("error", ["not enough memory for prefill", "provider returned incomplete response (finish_reason=null)"])
def test_a_word_inside_an_error_is_no_diagnosis(error):
    assert loop_transport.provider_recovery_hint({"_last_llm_error_kind": "provider_transient", "_last_llm_error": error}) == ""
    typed = {"_last_llm_error_kind": "bad_request", "_last_llm_error": "conversation must end with a user message"}
    assert "rejected as invalid for this route" in loop_transport.provider_recovery_hint(typed)


def test_a_later_refusal_without_a_code_keeps_no_earlier_code(monkeypatch):
    """Neon (S5 r1): a typed tool-exchange refusal followed in the same task by an unrelated HTTP 400 that names no
    code: the later failure's own class decides the words, never the earlier code."""
    from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS

    first, second = RuntimeError("template refused"), RuntimeError("invalid request payload")
    first.status_code = second.status_code = 400
    first.tool_exchange_refused = True
    usage, _ = _record_display(monkeypatch, first)
    assert usage["_last_llm_provider_code"] == "tool_exchange_refused"
    _record_display(monkeypatch, second, usage)
    assert "_last_llm_provider_code" not in usage and usage["_last_llm_error_kind"] == "bad_request"
    assert loop_transport.provider_recovery_hint(usage) != TOOL_EXCHANGE_WORDS
