"""Terminal diagnoses use received failures and positively unsent alternatives, independently of custody."""
import asyncio
from io import BytesIO
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from ouroboros import dialogue_store, i18n_memory, pricing
from ouroboros.gateway import history
from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, SIZE_REFUSAL_KEY
from ouroboros.host_notice import notice_line
from ouroboros.llm import LLMClient
from ouroboros.loop_llm_call import call_llm_with_retry
from ouroboros.loop_transport import deciding_failure, provider_terminal_fallback_text, server_refusal_cause
from ouroboros.outcomes import derive_loop_outcome, public_task_result
from ouroboros.projects_registry import create_project
from ouroboros.terminal_projection import completion_notice
from supervisor.terminal_delivery import delivery_id_for, project_terminal_result_event
from tests._ollama import TARGET as OLLAMA_TARGET
from tests._ollama import OllamaHTTP, install_http as install_http
from tests._store_shared import seed_result
from tests._usage_store_testing import attempt_rows_in_start_order
from tests._dialogue import confirm_first_use
from tests._native_model_testing import (
    MODEL, ROUTE, ROUTE_B, ROUTE_C, _bounded_creates, _capacity_main, _reply, _run_denial_loop,
    live_wait as live_wait, main_call as main_call, result, setup as setup,
)
from tests.test_host_notice import chat as chat


@pytest.mark.parametrize("wire", ["http-503", "sse-504", "responses-failed", "content-filter"])
def test_unpriced_http_or_stream_fault_and_unsent_fallback(main_call, monkeypatch, tmp_path, wire):  # noqa: F811
    ctx, gateway, owner, events, _decide, _observations = main_call
    # The fallback admits the shown Max view at the switch, where the required handbook may still yield, and holds
    # neither its trial nor the books pass's Low view beside that handbook. Those two edges stand one handbook
    # (82,000 tokens) apart, and the switch prices the standing tool schemas too: the window sits about half a
    # handbook above the view without it, so a residency change moves neither edge across it, and the modes asserted
    # below name the path. (At 150,000 tokens the switch's line stood within the five paired reads' weight.)
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=191_000)
    primary = "openai::primary-test"
    monkeypatch.setenv("OUROBOROS_MODEL", primary)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    if wire == "responses-failed":
        monkeypatch.setenv("OPENAI_API_SURFACE", "responses")
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_a, **_k: [])
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model=primary, provider="openai", model_route={})
    tools._ctx.context_fit_plan = ctx.context_fit_plan
    tools._ctx.task_model_override = primary
    _bounded_creates(monkeypatch, gateway, 0)
    path = "/v1/responses" if wire == "responses-failed" else "/v1/chat/completions"
    count = 1 if wire == "content-filter" else 6
    stream_timeout = wire == "sse-504"
    sent = []

    def respond(request):
        sent.append((request.method, request.url.path))
        assert len(sent) <= count
        if stream_timeout:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content=b'data: {"error":{"code":504,"message":"Synthetic gateway detail"}}\n\n')
        if wire == "http-503":
            return httpx.Response(503, json={"error": {"message": "Service unavailable", "type": "server_error"}})
        if wire == "responses-failed":
            body = {"id": "r1", "object": "response", "created_at": 1, "model": "primary-test", "output": [],
                    "usage": {"input_tokens": 20, "output_tokens": 0, "total_tokens": 20}}
            error = {"code": "server_error", "message": "Synthetic gateway detail"}
            payload = "".join(f"event: {kind}\ndata: " + json.dumps({"type": kind, "sequence_number": seq,
                "response": {**body, "status": status, "error": failure}}) + "\n\n" for seq, (kind, status, failure) in
                enumerate([("response.created", "in_progress", None), ("response.failed", "failed", error)]))
        else:
            payload = "data: " + json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 1,
                "model": "primary-test", "choices": [{"index": 0, "delta": {"role": "assistant"},
                    "finish_reason": "content_filter"}]}) + "\n\ndata: [DONE]\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=payload.encode())

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        sdk = OpenAI(api_key="synthetic", max_retries=0, http_client=transport)
        monkeypatch.setattr(ctx.llm, "_get_remote_client", lambda target: sdk)
        text, usage, trace = _run_denial_loop(ctx, tools, events)
    rows = attempt_rows_in_start_order(ctx.drive_root)
    outcome = derive_loop_outcome(text, usage, trace)
    assert sent == [("POST", path)] * count and not gateway.creates
    # The fallback is checked twice and sent never: its trial, then the books pass's strictly smaller Low check in the
    # same round. Since #4818 the trial reaches the size passes in Max (it was already Low before), so that pass earns it.
    assert [row["state"] for row in rows] == (["settled"] if wire in {"responses-failed", "content-filter"}
                                            else ["unresolved"]) * count + ["released"] * 2
    assert all(row["model"] == rows[-1]["model"] != rows[0]["model"]
               and row["reason"] == "before_dispatch_failed:PhysicalAttemptPreconditionFailed" for row in rows[count:])
    assert [row["physical_context"]["rendered_mode"] for row in rows[count:]] == ["max", "low"]
    assert all(row.get("amount") is None for row in rows[:count])
    assert usage[SIZE_REFUSAL_KEY]["basis"] == "known_window_prediction"
    assert outcome["reason_code"] == "provider_unavailable"
    deciding = deciding_failure(usage)
    assert deciding["attempt_end_known"] is not stream_timeout
    notice = usage["terminal_provider_notice"]
    first = notice.splitlines()[0]
    if wire == "content-filter":
        assert deciding["failure_code"] == "content_filter"
        assert "the provider's content filter stopping this request" in first and "context window" not in first
        ending = {key: usage.get(key) for key in ("terminal_provider_notice", "terminal_provider_cause", "terminal_origin")}
        short = "The provider's content filter stopped this request."
        _check_project_history(tmp_path, ending, short=short)
        # The owner line is generated from the typed fact, never lifted from arbitrary notice prose.
        ending["terminal_provider_notice"] = "Synthetic private diagnostic\nSynthetic detail"
        assert completion_notice({**ending, "status": "failed", "reason_code": "provider_unavailable"})["provider_incident"] == short
        ending.pop("terminal_provider_cause")
        assert "provider_incident" not in completion_notice(ending)
        return
    assert usage["terminal_provider_cause"] == ("server_timeout" if stream_timeout else "server_error")
    if wire == "responses-failed":
        assert deciding["provider_code"] == "server_error" and deciding["provider_body_error"] is True
        assert deciding.get("status_code") is None  # event type/body code are not the HTTP envelope
    else:
        assert deciding["status_code"] == (504 if stream_timeout else 503)
    assert ("reported a server timeout" if stream_timeout else "returned a server error") in first
    assert ("outcome and cost are unconfirmed" in first) is stream_timeout
    assert "last alternative was not sent" in first and "Synthetic gateway detail" not in notice
    ending = {key: usage[key] for key in ("terminal_provider_notice", "terminal_provider_cause", "terminal_origin")}
    _check_project_history(tmp_path, ending)


def test_native_timeout_retains_the_frame_without_any_alternative_send(main_call, monkeypatch):  # noqa: F811
    import requests

    ctx, gateway, owner, events, *_ = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=150_000)
    primary = "anthropic::claude-test"
    monkeypatch.setenv("OUROBOROS_MODEL", primary)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_a, **_kw: [])
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model=primary, provider="anthropic", model_route={})
    tools._ctx.context_fit_plan, tools._ctx.task_model_override = ctx.context_fit_plan, primary
    _bounded_creates(monkeypatch, gateway, 0)
    sent = []

    def respond(*_a, **kwargs):
        sent.append(kwargs["json"]["model"])
        assert len(sent) <= 2
        reply = requests.Response()
        reply.status_code = 200
        reply.raw = BytesIO(b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","model":"claude-test",'
                            b'"role":"assistant","content":[]}}\n\nevent: error\ndata: {"type":"error",'
                            b'"error":{"type":"timeout_error","message":"Synthetic timeout"}}\n\n')
        return reply

    monkeypatch.setattr(requests, "post", respond)
    monkeypatch.setattr(requests.Session, "post", respond)
    text, usage, trace = _run_denial_loop(ctx, tools, events)
    assert sent == ["claude-test"] * 2 and not gateway.creates and FALLBACK_PRESEND_SIZE_KEY not in usage
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "provider_unavailable"
    assert usage["terminal_provider_cause"] == "server_timeout"
    failure = deciding_failure(usage)
    assert failure["reported_stream_timeout"] is True and failure["attempt_end_known"] is False
    assert failure["attempt_custody_state"] == "unresolved" and failure.get("status_code") is None
    first = usage["terminal_provider_notice"].splitlines()[0]
    assert "outcome and cost are unconfirmed" in first and "alternative" not in first


@pytest.mark.parametrize("wire", ["body-503", "sse-503", "read-timeout", "eof"])
def test_response_framing_and_confirmed_outcome(tmp_path, monkeypatch, wire):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    requests = []

    def respond(request):
        requests.append(request.url.path)
        if wire == "read-timeout":
            raise httpx.ReadTimeout("local socket did not respond", request=request)
        if wire == "eof":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b": heartbeat\n\n")
        if wire == "sse-503":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content=b'data: {"error":{"code":503,"message":"Service unavailable"}}\n\n')
        return httpx.Response(200, json={"id": "synthetic-error", "object": "chat.completion",
                                         "model": "primary-test", "created": 1, "choices": [],
                                         "error": {"code": 503, "message": "Service unavailable"}})

    totals = {}
    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        sdk = OpenAI(api_key="synthetic", max_retries=0, http_client=transport)
        client = LLMClient(api_key="synthetic")
        monkeypatch.setattr(client, "_get_remote_client", lambda target: sdk)
        answer, _cost = call_llm_with_retry(
            client, [{"role": "user", "content": "hello"}], "openai::primary-test",
            None, "medium", 1, tmp_path, "body-503", 1, None, totals, attempt_cap=1,
        )
    fact = totals.get("_last_llm_failure", {})
    assert requests == ["/v1/chat/completions"] and answer is None
    assert fact["attempt_custody_state"] == "unresolved"
    assert fact["attempt_end_known"] is (wire == "sse-503")
    if wire == "sse-503":
        assert fact["status_code"] == 503 and fact["failure_code"] == "provider_transient"
        assert server_refusal_cause(fact) == "server_error"
        # A received server timeout is its own cause; a local timeout with no reply names none.
        assert server_refusal_cause({**fact, "status_code": 504}) == "server_timeout"
        assert server_refusal_cause({**fact, "status_code": None, "explicit_timeout": True}) == ""
    else:
        assert fact["failure_code"] == "provider_outcome_unknown"
        assert server_refusal_cause(fact) == ""
        assert not fact.get("reported_stream_timeout")


def test_server_terminal_phrases_offer_only_closed_text_on_send_and_regenerate(chat, monkeypatch):
    from ouroboros import ui_translation
    from ouroboros.gateway import ui_i18n
    from ouroboros.primary_route_observation import terminal_display_cause
    from supervisor import message_bus

    root = chat.root
    monkeypatch.setattr(i18n_memory, "current_language", lambda: "ru")
    monkeypatch.setattr(ui_translation, "on_language_event", lambda *_: None)
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])
    raw = "Synthetic provider evidence /private/only-in-details"
    unsent = {FALLBACK_PRESEND_SIZE_KEY: {"skipped": [{"route": "synthetic-private-route", "words": raw}]}}
    taken = {FALLBACK_PRESEND_SIZE_KEY: {"skipped": [  # the engine accepted it: no "not sent" beside the incident
        {"route": "synthetic-private-route", "words": raw, "ended": f"did not start generation. {raw}"}]}}
    base = {"failure_code": "provider_transient", "attempt_custody_state": "unresolved", "attempt_end_known": True}
    overload = {"status_code": 503, "provider_code": "overloaded_error"}
    cases = (
        (overload, {}, "provider_overloaded", "The model provider reported overload."),
        ({"status_code": 503}, unsent, "provider_server_error",
         "The model provider returned a server error. The last alternative was not sent."),
        ({"status_code": 503}, taken, "provider_server_error", "The model provider returned a server error."),
        ({"status_code": 503, "diagnostic_vendor_type": "server_overloaded",
          "provider_display": {"_last_llm_provider_message": raw}}, {}, "provider_overloaded",
         "The provider reported server overload."),
        ({"reported_stream_timeout": True}, {FALLBACK_PRESEND_SIZE_KEY: {"trailing_skip": True}},
         "provider_server_timeout", "The model provider reported a server timeout. The request's outcome and cost "
         "are unconfirmed. The last alternative was not sent because the request did not fit its context window."),
        ({"reported_stream_timeout": True, "attempt_custody_state": "settled"}, {}, "provider_server_timeout",
         "The model provider reported a server timeout. The request's outcome is unconfirmed."),
    )

    sources = []
    for overrides, usage, code, intro in cases:
        usage = {**usage, "_last_llm_failure": {**base, **overrides}}
        notice = provider_terminal_fallback_text(usage, is_context_overflow=False, is_transport_wait=False,
                                                waited_sec=0, is_deadline_exhausted=False)
        cause = terminal_display_cause(usage, None)
        phrase = intro + " Any files written so far are preserved."
        assert notice.splitlines()[0] == "⚠️ " + phrase
        assert ("ended" in str(usage)) == ("\nAlternative synthetic-private-route did not start generation." in notice)
        for origin in ("host_notice", "host_salvage"):
            before = len(chat.frames)
            result = "Exact saved model output" if origin == "host_salvage" else notice
            event = project_terminal_result_event(root, {"id": "root", "chat_id": 1}, "root", result_text=result,
                                                  terminal_origin=origin, provider_cause=cause, provider_notice=notice)
            full = phrase + " Intermediate output is saved in the task details." if origin == "host_salvage" else phrase
            assert event["delivery_id"] == delivery_id_for("root", result)
            assert event["terminal_origin"] == origin and event.get("terminal_record", result) == result
            message_bus.send_with_budget(1, event["text"], role=event["role"], system_type=event.get("system_type", ""),
                                         progress_meta=event["progress_meta"], local_only=True)
            [frame] = [frame for frame in chat.frames[before:] if frame.get("notice")]
            assert frame["content"] == frame["notice"]["line"] == full
            assert frame["notice"]["code"] == code and frame["role"] == "system"
            assert "template" not in frame["notice"] and "parts" not in frame["notice"]
            assert frame["notice"]["details"] == notice.split("\n", 1)[1]
            sources.append(frame)

    # The same saved-output suffix follows *every* closed incident line, including non-server refusals.
    for cause in ('required_book', 'required_book_unsent', 'codex_content_policy_denied'):
        event = project_terminal_result_event(root, {"id": "root", "chat_id": 1}, "root", result_text="draft",
                                              terminal_origin="host_salvage", provider_cause=cause, provider_notice=raw)
        code = 'model_content_policy_denial' if cause == 'codex_content_policy_denied' else 'context_capacity'
        assert event['progress_meta']['notice']['code'] == code
        assert event['text'].endswith(' Intermediate output is saved in the task details.')
        message_bus.send_with_budget(1, event['text'], role='system', system_type='terminal_incident',
                                     progress_meta=event['progress_meta'], local_only=True)
        frame = chat.frames[-1]
        assert frame['notice']['details'] == raw and frame['content'] == event['text']
        sources.append(frame)

    # A typed code with arbitrary legacy prose may still render as System, but never offers its text.
    message_bus.send_with_budget(1, raw, role="system", progress_meta={"notice": {"code": "provider_overloaded"}},
                                 local_only=True)
    expected = {frame["content"] for frame in sources}
    pending = dict(i18n_memory.take_pending(root, "ru", 50))
    step_key = 'code:notice.step.required_book'
    step = pending.pop(step_key)['context']['source']
    assert set(pending) == expected and all(row["count"] == 1 for row in pending.values())
    assert all(row["context"]["source"] == key for key, row in pending.items())

    def seed(doc):
        translations = {key: {"text": "Перевод: " + key} for key in expected}
        translations[step_key] = {"source": step, "text": "Следующий шаг."}
        i18n_memory.apply_generated(doc, translations, model="fixture")
        return doc

    i18n_memory.update_memory(root, "ru", seed, create=True)
    for frame in sources:
        suffix = ' Следующий шаг.' if frame['notice'].get('step') else ''
        assert notice_line(frame, "ru", drive_root=root) == "Перевод: " + frame["content"] + suffix
        assert notice_line({**frame, "role": "assistant"}, "ru", drive_root=root) == frame["content"]

    response = ui_i18n._regenerate_sync(root, {"language": "ru"})  # no further send
    pending = dict(i18n_memory.take_pending(root, "ru", i18n_memory.MAX_PENDING))
    assert response.status_code == 200 and json.loads(response.body)["removed"] == len(expected) + 1
    assert expected | {step_key} <= set(pending) and raw not in json.dumps(pending, ensure_ascii=False)
    assert "synthetic-private-route" not in json.dumps(pending, ensure_ascii=False)
    assert all(notice_line(frame, "ru", drive_root=root) == frame["notice"]["line"] for frame in sources)


def _check_project_history(tmp_path, ending, *, short=None):
    task_id = "retried-report"
    result = {**ending, "task_id": task_id, "status": "failed", "task_attempt": 2, "reason_code": "provider_unavailable",
              "result": "Saved output", "outcome_axes": {"execution": {"status": "infra_failed",
                                                                       "reason_code": "provider_unavailable"}}}
    canonical = completion_notice(result)
    short = short or ending["terminal_provider_notice"].splitlines()[0].removeprefix("⚠️ ")
    assert canonical["provider_incident"] == short
    detail = public_task_result(result)
    assert detail["completion_notice"] == canonical
    pages = []
    for attempt in (1, 2):
        root = tmp_path / str(attempt)
        confirm_first_use(root)
        project = create_project(root, "reports", name="Reports")
        room = project["chat_id"]
        seed_result(root, task_id, {**result, "chat_id": room, "project_id": project["id"]})
        receipt = {"ts": "2026-09-12T00:00:00Z", "direction": "system", "text": "Recorded publication",
                   "chat_id": room, "task_id": task_id, "type": "task_summary", "task_attempt": attempt,
                   "status": "failed", "task_terminal_status": "failed", "outcome_phase": "error", "outcome_final": True,
                   "reason_code": "provider_unavailable" if attempt == 2 else "tool_error",
                   "completion_notice": canonical if attempt == 2 else {}}
        dialogue_store.append(root, "chat", receipt)
        response = asyncio.run(history.make_chat_history_endpoint(root)(SimpleNamespace(query_params={"chat_id": str(room)})))
        assert response.status_code == 200
        page = json.loads(response.body)
        [published] = [r for r in page["messages"] if r.get("system_type") == "task_summary"]
        current = published if attempt == 2 else published["current_outcome"]
        assert current["task_attempt"] == 2 and current["completion_notice"] == canonical
        if attempt == 1:
            assert not published.get("completion_notice") and published["task_attempt"] == 1
        pages.append(page["messages"])
    # Use real replay and Details consumers on generated data, not a hand-written cause field.
    node = shutil.which("node")
    if node:
        observed = subprocess.run([node, "--input-type=module", "-e", """
            import { readFileSync } from 'node:fs';
            import { replayedTerminalRecords } from './web/modules/settled_card.js';
            import { childCauseFacts, taskReasonDetail } from './web/modules/log_events.js';
            const { pages, detail, short } = JSON.parse(readFileSync(0, 'utf8'));
            const replay = pages.map(rows => replayedTerminalRecords(rows, new Map(), new Map()).get('retried-report').detail);
            for (const record of [...replay, childCauseFacts(detail)]) {
                if (!taskReasonDetail(record).includes(short)) throw new Error(JSON.stringify(record));
            }
        """], input=json.dumps({"pages": pages, "detail": detail, "short": short}),
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=15)
        assert observed.returncode == 0, observed.stderr


def _received_failure(route, status=None, vendor=""):
    context = ({"httpStatus": status} if status else {}) | ({"vendorCode": vendor} if vendor else {})
    return result(outcome="failed", route=route, problem={
        "code": "provider_failed", "message": "Synthetic provider reply", "retryable": True, "context": context})


@pytest.mark.parametrize(("status", "spare"), [(408, "small"), (504, "small"), (504, "fits")])
def test_received_server_timeout_then_unsent_fallback(main_call, monkeypatch, status, spare):  # noqa: F811
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.terminal_projection import completion_notice

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=400_000 if spare == "fits" else 150_000)
    gateway.results = [_received_failure(ROUTE, status)] * 6
    if spare == "fits":  # a fallback that really answers keeps no cause of the primary's
        gateway.results.append(_reply(ROUTE_B, {"role": "assistant", "content": "Spare answered"}))
    gateway.dispatch = ["response_received"] * len(gateway.results)
    _bounded_creates(monkeypatch, gateway, len(gateway.results))
    text, usage, trace = _run_denial_loop(ctx, tools, events)
    accounts = [payload["account"]["profileId"] for payload, _key in gateway.uploads]
    if spare == "fits":
        assert accounts == ["account-a"] * 6 + ["account-b"] and text == "Spare answered"
        assert not {"terminal_provider_cause", "terminal_provider_notice", FALLBACK_PRESEND_SIZE_KEY} & set(usage)
        return
    assert accounts == ["account-a"] * 6
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "provider_unavailable"
    assert usage["_last_llm_error_kind"] == "provider_transient"
    assert usage[FALLBACK_PRESEND_SIZE_KEY]["failure"]["status_code"] == status
    assert usage["terminal_provider_cause"] == "server_timeout"
    notice = usage["terminal_provider_notice"]
    first = notice.splitlines()[0]
    assert "reported a server timeout" in first and "The last alternative was not sent" in first
    for wrong in ("Context-size", "overload", "returned a server error", "outcome", "may still"):
        assert wrong not in first
    ending = {key: usage[key] for key in ("terminal_provider_notice", "terminal_provider_cause", "terminal_origin")}
    assert completion_notice({**ending, "task_id": "t", "status": "failed", "reason_code": "provider_unavailable",
                              "result": "Saved"})["provider_incident"] == first.removeprefix("⚠️ ")


@pytest.mark.parametrize("hold", ["consent", "upgrade"])
def test_server_error_then_withheld_ollama_then_unsent_fallback(main_call, monkeypatch, hold):  # noqa: F811
    from ouroboros.llm_ollama import OllamaUpgradeRequired
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.outcomes import derive_loop_outcome

    ctx, gateway, owner, events, _decide, _observations = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=150_000, third=True)
    words = ("The server at http://10.0.0.5:8000 does not show which program it runs; nothing was sent. "
             "To allow it, turn on the consent in Settings." if hold == "consent" else
             "Ollama 0.12.5 can silently truncate history. Upgrade to 0.12.6 or later.")
    chat = ctx.llm.chat

    def held_b(**kwargs):
        if kwargs.get("model_role") == "fallback:0":
            raise (UnidentifiedRouteWithheld("ollama_guard_consent", words) if hold == "consent"
                   else OllamaUpgradeRequired(words))
        return chat(**kwargs)

    monkeypatch.setattr(ctx.llm, "chat", held_b)
    gateway.results = [_received_failure(ROUTE, 503)] * 6
    gateway.dispatch = ["response_received"] * 6
    _bounded_creates(monkeypatch, gateway, 6)
    text, usage, trace = _run_denial_loop(ctx, tools, events)
    assert [payload["account"]["profileId"] for payload, _key in gateway.uploads] == ["account-a"] * 6
    assert usage[SIZE_REFUSAL_KEY]["route_fp"] == "capacity-account-c"
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "provider_unavailable"
    assert usage[FALLBACK_PRESEND_SIZE_KEY]["failure"]["status_code"] == 503
    assert usage["terminal_provider_cause"] == "server_error"
    notice = usage["terminal_provider_notice"]
    first, details = notice.split("\n", 1)
    assert "returned a server error" in first and "The last alternative was not sent" in first
    assert words in details and "rejected request" not in notice
    from ouroboros.task_finalization import terminal_incident_view

    phrase, meta = terminal_incident_view(usage["terminal_provider_cause"], notice)  # the card/Main line and its Details
    assert phrase == first.removeprefix("⚠️ ") and words not in phrase and words in json.dumps(meta, ensure_ascii=False)


def _ollama_alternatives(monkeypatch, install_http, mode, *, main_window=None):
    from ouroboros import context
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY

    model, base = OLLAMA_TARGET["requested_model"], OLLAMA_TARGET["base_url"]
    missing = mode in {"missing-maximum", "missing-maximum-last"}
    old_last = mode in {"old-last", "missing-maximum-last", "probe-failed-last"}
    paid = mode in {"interleaved", "paid-last"}
    fallback = (f"{MODEL},{model}" if old_last else f"{model},{MODEL}")
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", model if mode == "only-old" else fallback)
    if mode == "interleaved":
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{model},{MODEL},{MODEL}")
        monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["", "account-c", "account-d"]}))
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", base)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "synthetic")
    if missing:
        monkeypatch.setenv(MODEL_CONTEXT_WINDOWS_KEY, json.dumps({"fallback": [0, 400_000] if old_last else [400_000, 0]}))
    prior = context._context_fit_route

    def window(task, **kwargs):
        if task["model"] == model:
            return ({"model": model, "provider": "openai-compatible", "base_url": base},
                    SimpleNamespace(route_fp="fixture-ollama", status="confirmed", stale=False,
                                    window_tokens=400_000, source="manual" if missing else "advertised",
                                    source_id="", account_fingerprint="", credential_profile_id=""))
        role = task["model_role"]
        selection = {**task, "model_role": "fallback:1"} if role == "fallback:2" else task
        target, evidence = prior(selection, **kwargs)
        if role == "main" and main_window is not None:
            evidence.window_tokens = main_window
        elif (old_last and role == "fallback:0") or role == "fallback:2":
            evidence.window_tokens = 140_000 if main_window is not None else 150_000
        elif paid and role == "fallback:1":
            evidence.window_tokens = 400_000
        return target, evidence

    http = OllamaHTTP(loaded=False)
    probes = []

    def respond(req):
        assert req.url.host == "127.0.0.1" and req.url.path != "/api/chat", str(req.url)
        probes.append(req.url.path)
        if req.url.path == "/api/version" and mode.startswith("probe-failed"):
            raise httpx.ConnectError("Synthetic metadata connection failure", request=req)
        if req.url.path == "/api/version" and not missing:
            return httpx.Response(200, json={"version": "0.12.5"})
        if req.url.path == "/api/show" and missing:
            return httpx.Response(200, json={"model_info": {"general.architecture": "qwen35"},
                                             "capabilities": ["completion", "tools"]})
        return http(req)

    monkeypatch.setattr(context, "_context_fit_route", window)
    install_http(respond)
    return probes


@pytest.mark.parametrize("mode", ["old-first", "old-last", "missing-maximum", "interleaved", "paid-last"])
def test_server_reply_survives_actual_ollama_metadata_and_window_skips(main_call, monkeypatch, install_http, mode):
    from ouroboros import failure_classification

    ctx, gateway, owner, events, *_ = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=150_000, third=True)
    probes = _ollama_alternatives(monkeypatch, install_http, mode)
    old_last = mode == "old-last"
    model = OLLAMA_TARGET["requested_model"]
    paid = mode in {"interleaved", "paid-last"}
    sent_c = failure_classification.attempts_per_model() if paid else 0
    gateway.results = [_received_failure(ROUTE, 503)] * 6 + [_received_failure(ROUTE_C, 504)] * sent_c
    gateway.dispatch = ["response_received"] * len(gateway.results)
    _bounded_creates(monkeypatch, gateway, len(gateway.results))
    text, usage, trace = _run_denial_loop(ctx, tools, events)
    assert len(gateway.creates) == 6 + sent_c and "/api/version" in probes
    assert [p["account"]["profileId"] for p, _ in gateway.uploads] == ["account-a"] * 6 + ["account-c"] * sent_c
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "provider_unavailable"
    assert deciding_failure(usage)["status_code"] == (504 if paid else 503)
    assert usage["terminal_provider_cause"] == ("server_timeout" if paid else "server_error")
    first, *details = usage["terminal_provider_notice"].splitlines()
    hint = "Pull the model or use Auto" if mode == "missing-maximum" else "Upgrade to 0.12.6 or later"
    assert ("reported a server timeout" if paid else "returned a server error") in first and hint not in first
    assert ("last alternative was not sent" in first) is (mode != "paid-last")
    relevant = [line for line in details if "was not sent" in line]
    assert len(relevant) == (1 if mode == "paid-last" else 2)
    assert model in relevant[old_last] and hint in relevant[old_last]
    if mode != "paid-last":
        assert "150,000 total" in relevant[not old_last] and ("An earlier" if old_last else "The last") in relevant[not old_last]
    if mode == "interleaved":
        assert "account-d" in relevant[1] and "account-c" not in "\n".join(relevant)


@pytest.mark.parametrize("source", ["local-admission", "received-400"])
@pytest.mark.parametrize("mode", ["only-old", "old-first", "old-last", "missing-maximum", "missing-maximum-last",
                                  "probe-failed-first", "probe-failed-last"])
def test_acting_size_refusal_survives_proved_unsent_alternatives(main_call, monkeypatch, install_http, source, mode):
    from ouroboros import loop
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY

    ctx, gateway, owner, events, *_ = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=140_000, third=True)
    local = source == "local-admission"
    probes = _ollama_alternatives(monkeypatch, install_http, mode, main_window=150_000 if local else 400_000)
    if local:
        # Rebind the *acting* plan before its first send, not only the fallback plan later in the loop.
        plan, active_mode = loop._rebind_context_fit_plan(ctx.context_fit_plan, tools, ctx.messages, model=MODEL,
            use_local=False, start_mode=ctx.active_context_mode, tool_schemas=ctx.tool_schemas, model_role="main",
            model_route=ROUTE, credential_profile_id="account-a")
        assert plan.window_tokens == 150_000 and plan.core.development_required
        ctx.context_fit_plan = tools._ctx.context_fit_plan = plan
        ctx.active_context_mode = tools._ctx.active_context_mode = active_mode
    else:
        gateway.results = [result(outcome="failed", route=ROUTE, problem={
            "code": "invalid_request", "message": "Synthetic context refusal", "retryable": False,
            "context": {"httpStatus": 400, "vendorCode": "context_length_exceeded"},
        })] * 2
        gateway.dispatch = ["response_received"] * 2
    _bounded_creates(monkeypatch, gateway, 0 if local else 2)
    text, usage, trace = _run_denial_loop(ctx, tools, events)

    assert [payload["account"]["profileId"] for payload, _ in gateway.uploads] == ([] if local else ["account-a"] * 2)
    assert len(gateway.creates) == (0 if local else 2)
    assert all("[PROVIDER_UNAVAILABLE]" not in json.dumps(payload) for payload, _ in gateway.uploads)
    assert "/api/version" in probes
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "context_capacity"
    assert trace["forced_finalization"]["source"] == "context_overflow_local_salvage"
    view = usage[FALLBACK_PRESEND_SIZE_KEY]
    own_size = view["size"]
    assert own_size["route_fp"] == "capacity-account-a" and own_size["book"] > 0
    assert own_size["basis"] == ("known_window_prediction" if local else "sent_estimate")
    if local:
        assert "reached" not in view and own_size["window"]["tokens"] == 150_000
    else:
        assert view["reached"]["status_code"] == 400 and view["reached"]["attempt_end_known"] is True
        assert CONTEXT_REFUSAL_ROUND_KEY in usage  # a normal size-recovery send, not a salvage request
    alternatives = view["skipped"]
    assert ["size" in row for row in alternatives] == ([False] if mode == "only-old" else
        [True, False] if mode.endswith("-last") else [False, True])
    assert all(alt["size"]["window"]["tokens"] == 140_000 for alt in alternatives if "size" in alt)
    short, *details = usage["terminal_provider_notice"].splitlines()
    assert "Context-size recovery ended" in short and "Ollama" not in short
    assert "directly requires the whole development handbook" in "\n".join(details)
    hint = ("Pull the model or use Auto" if mode.startswith("missing") else "before dispatch" if mode.startswith("probe-failed")
            else "Upgrade to 0.12.6 or later")
    assert any(hint in detail for detail in details)


@pytest.mark.parametrize("small_first", [False, True])
def test_context_refusal_does_not_buy_a_recap_after_a_spare_never_starts(main_call, monkeypatch, small_first):  # noqa: F811
    from ouroboros import context
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY

    ctx, gateway, owner, events, *_ = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=400_000, third=True)
    profiles = ["account-d", "account-c"] if small_first else ["account-c", "account-d"]
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": profiles}))
    monkeypatch.setattr(type(owner), "waits_allowed", property(lambda _: False))
    prior = context._context_fit_route

    def window(task, **kwargs):
        target, evidence = prior(task, **kwargs)
        if task["model_role"].startswith("fallback:"):
            evidence.window_tokens = 140_000 if profiles[int(task["model_role"][-1])] == "account-d" else 400_000
        return target, evidence

    monkeypatch.setattr(context, "_context_fit_route", window)
    gateway.results = [result(outcome="failed", route=ROUTE, problem={
        "code": "invalid_request", "message": "Synthetic context refusal", "retryable": False,
        "context": {"httpStatus": 400, "vendorCode": "context_length_exceeded"},
    })] * 2 + [result(outcome="failed", route=ROUTE_C, problem={
        "code": "auth_refresh_failed", "message": "Synthetic expired fixture credential", "retryable": False,
    }), _reply(ROUTE, {"role": "assistant", "content": "Unexpected recap"})]
    gateway.dispatch = ["response_received", "response_received", "not_started", "response_received"]
    _bounded_creates(monkeypatch, gateway, 4)
    text, usage, trace = _run_denial_loop(ctx, tools, events)
    assert [p["account"]["profileId"] for p, _ in gateway.uploads] == ["account-a", "account-a", "account-c"]
    assert [row["state"] for row in attempt_rows_in_start_order(ctx.drive_root)].count("settled") == 2
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "context_capacity"
    assert trace["forced_finalization"]["source"] == "context_overflow_local_salvage"
    walk = usage[FALLBACK_PRESEND_SIZE_KEY]
    assert walk["size"]["route_fp"] == "capacity-account-a"
    assert ["size" in skip for skip in walk["skipped"]] == [small_first, not small_first]
    assert "authentication or authorization refusal before dispatch" in usage["terminal_provider_notice"]


def test_received_bad_request_is_not_replayed_after_proved_unsent_alternatives(main_call, monkeypatch, install_http):
    ctx, gateway, owner, events, *_ = main_call
    tools = _capacity_main(monkeypatch, ctx, owner, fallback_window=150_000, third=True)
    probes = _ollama_alternatives(monkeypatch, install_http, "old-last")
    gateway.results = [result(outcome="failed", route=ROUTE, problem={
        "code": "invalid_request", "message": "Synthetic parameter refusal", "retryable": False,
        "context": {"httpStatus": 400, "vendorCode": "invalid_value"},
    })]
    gateway.dispatch = ["response_received"]
    _bounded_creates(monkeypatch, gateway, 1)
    text, usage, trace = _run_denial_loop(ctx, tools, events)
    assert [payload["account"]["profileId"] for payload, _ in gateway.uploads] == ["account-a"]
    assert len(gateway.creates) == 1 and "/api/version" in probes
    refusal = deciding_failure(usage)
    assert (refusal["failure_code"], refusal["status_code"], refusal["requested_profile"]) == ("bad_request", 400, "account-a")
    assert derive_loop_outcome(text, usage, trace)["reason_code"] == "provider_unavailable"
    assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
    assert "Upgrade to 0.12.6 or later" in usage["terminal_provider_notice"]
