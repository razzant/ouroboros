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
        is_transport_wait=False, waited_sec=0.0, interactive=False, is_deadline_exhausted=True)
    assert "owner deadline" in text and "no terminal provider outcome" in text
    assert "no retry or paid fallback was sent" in text


def test_provider_terminal_text_claims_only_recorded_recovery_facts():
    ordinary = loop_transport.provider_terminal_fallback_text(
        {"_last_llm_error_kind": "provider_transient", "_last_llm_error": "HTTP 503"},
        is_context_overflow=False, is_transport_wait=False, waited_sec=0.0,
        interactive=False, is_deadline_exhausted=False,
    )
    assert "provider returned no usable response" in ordinary
    assert "same-model reroute" not in ordinary

    unknown = loop_transport.provider_terminal_fallback_text(
        {"_last_llm_error_kind": "provider_outcome_unknown"},
        is_context_overflow=False, is_transport_wait=False, waited_sec=0.0,
        interactive=False, is_deadline_exhausted=False,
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
    assert "***" in notices[0]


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
    assert text.startswith("⚠️ The request did not reach the provider; the task waited and redialed for 5.0 min")
    assert text.endswith(f" Last reported code: {code}.")
    assert "Could not establish" not in text and "provider outage" not in text


def test_a_usable_response_clears_the_released_attempt_fact():
    from ouroboros.loop_llm_call import _take_response_facts

    usage = {"_last_llm_attempt_custody": "released", "_last_llm_error_kind": "transport_unavailable"}
    _take_response_facts({}, {"role": "assistant", "content": "ok"}, usage)
    assert "_last_llm_attempt_custody" not in usage and "_last_llm_error_kind" not in usage


def test_a_withheld_route_ends_the_turn_in_the_guards_own_words():
    """A send the host withheld (``UnidentifiedRouteWithheld``) never reached a provider: the lasting text is the guard's
    sentence with its one way out, not the provider-failure frame; a later answer or failure no longer carries it."""
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.loop_transport import provider_terminal_fallback_text

    flags = dict(is_context_overflow=False, is_transport_wait=False, waited_sec=0.0, is_deadline_exhausted=False)
    words = UnidentifiedRouteWithheld("ollama_guard_consent", "The server at http://10.0.0.5:8000 does not show which "
                                      "program it runs; nothing was sent. To allow it, turn on the consent in Settings.").route_caution
    withheld = provider_terminal_fallback_text(
        {"_last_llm_error_kind": "bad_request", "_last_llm_route_withheld": words}, **flags)
    assert words in withheld and "nothing was sent" in withheld
    assert "returned no usable response" not in withheld and "classified the failure" not in withheld
    ordinary = provider_terminal_fallback_text({"_last_llm_error_kind": "bad_request"}, **flags)
    assert ordinary.startswith("⚠️ The model provider returned no usable response.") and words not in ordinary
    usage = {"_last_llm_route_withheld": words, "_last_llm_error_kind": "bad_request"}
    loop_llm_call._take_response_facts({}, {"tool_calls": []}, usage)
    assert "_last_llm_route_withheld" not in usage
