"""OpenRouter's own final verdict is re-asked once without fallbacks.

The recorded shape (BYOK incident receipts, 2026-10-22): an HTTP-200 stream whose only
frame is OpenRouter's ``402 payment_required`` (a credit check on paid shared capacity),
with ``openrouter_metadata.attempts`` listing twelve Anthropic attempts that each answered
400; the same request with ``provider.only=["anthropic"]`` and ``allow_fallbacks=False``
answered the upstream's own ``400 prompt is too long: 1067828 tokens > 1000000 maximum``. A $0
probe (2026-10-26, an oversized prompt to a 200k-window model through BYOK keys) showed that
``allow_fallbacks=False`` alone lets the router pick one endpoint itself (Amazon Bedrock, paid
shared capacity) and that ``only`` accepts the receipt's provider names ("Amazon Bedrock",
"Google"). Nothing here touches the network: the SDK create call is a scripted fake, and
accounting runs on a temp root.
"""
from __future__ import annotations

import asyncio
import json
import queue

import httpx
import openai
import pytest

from ouroboros import usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import single_physical_send, track_physical_attempts
from ouroboros.llm_routing import _resolve_or_provider
from ouroboros.llm_stream import AssembledResponse, ProviderStreamError
from ouroboros.loop_llm_call import classify_llm_exception
from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS
from tests._openrouter_wire import CREDITS, http_error
from tests._usage_store_testing import ledger_rows

MODEL = "anthropic/claude-opus-5.5"
OVERFLOW = "prompt is too long: 1067828 tokens > 1000000 maximum"


def receipt(*statuses, providers=("Anthropic",)):
    """The router receipt as the incident recorded it (provider display names, statuses only)."""
    return {"requested": MODEL, "strategy": "direct", "summary": f"available=16, attempts={len(statuses)}",
            "attempt": len(statuses), "is_byok": False,
            "attempts": [{"provider": providers[index % len(providers)],
                          "model": "anthropic/claude-opus-5.5-20260921", "status": s}
                         for index, s in enumerate(statuses)]}


def error_frame(code, message, metadata):
    frame = {"id": f"gen-{code}", "model": "unknown", "provider": "unknown",
             "error": {"code": code, "message": message,
                       "metadata": {"error_type": "payment_required" if code == 402 else "invalid_request"}}}
    if metadata is not None:
        frame["openrouter_metadata"] = metadata
    return frame


MASKED = error_frame(402, CREDITS, receipt(*[400] * 12))
UPSTREAM = error_frame(400, OVERFLOW, receipt(*[400] * 12))
ANSWER = {"id": "gen-answer", "choices": [{"index": 0, "delta": {"content": "answer"}, "finish_reason": "stop"}],
          "usage": {"cost": 0.5, "prompt_tokens": 10, "completion_tokens": 2}}


class Wire:
    """An SSE body that yields the given frames, like the SDK's raw stream response."""

    def __init__(self, *frames):
        self.chunks = [f if isinstance(f, bytes) else ("data: " + json.dumps(f) + "\n\n").encode() for f in frames]
        self.headers = {}

    def iter_bytes(self):
        yield from self.chunks

    def close(self):
        pass


def target(provider="openrouter"):
    return {"provider": provider, "resolved_model": MODEL, "usage_model": MODEL,
            "base_url": "https://openrouter.ai/api/v1", "api_key": "fixture-key",
            "supports_openrouter_extensions": provider == "openrouter", "supports_generation_cost": True}


def request_kwargs(*, stream=True, routing=None):
    kwargs = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 100,
              "extra_body": {"reasoning": {"effort": "xhigh", "exclude": False},
                             "session_id": "ouroboros-session-fixture",
                             "provider": dict(routing or {"require_parameters": True})}}
    if stream:
        kwargs.update(stream=True, stream_options={"include_usage": True})
    return kwargs


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 2.0)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="reask-task", root_task_id="reask-task")):
        yield tmp_path


def drive(script, *, provider="openrouter", kwargs=None, route=None):
    """Run one ladder call over scripted replies; return (result or raised error, sends)."""
    script, sends = list(script), []

    def reply(candidate):
        sends.append(candidate)
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    client = LLMClient()
    payload = kwargs or request_kwargs()
    try:
        result = client._create_chat_completion_with_retries(
            lambda **candidate: reply(candidate), payload, route or target(provider))
    except Exception as exc:  # noqa: BLE001 - the raised error is the outcome under test
        result = exc
    assert not script, "every scripted reply was consumed"
    return result, sends


def routing(send):
    return send["extra_body"]["provider"]


@pytest.mark.parametrize("byok", [False, True], ids=["shared-capacity", "byok-label-without-a-bill"])
def test_masked_402_is_reasked_once_and_the_upstream_overflow_classifies(isolated, byok):
    masked = {**MASKED, "openrouter_metadata": {**MASKED["openrouter_metadata"], "is_byok": byok}}
    outcome, sends = drive([Wire(masked), Wire(UPSTREAM)])

    assert len(sends) == 2
    assert "allow_fallbacks" not in routing(sends[0])
    # The re-ask forbids fallbacks and stays on the attempted providers; the rest of the routing stays.
    assert routing(sends[1]) == {"require_parameters": True, "allow_fallbacks": False, "only": ["Anthropic"]}
    assert sends[1]["extra_body"]["session_id"] == sends[0]["extra_body"]["session_id"]
    assert sends[1]["messages"] == sends[0]["messages"]
    assert isinstance(outcome, ProviderStreamError) and outcome.status_code == 400
    classification = classify_llm_exception(outcome)
    assert classification.kind == "context_overflow"
    assert classification.retry_same_request is False
    # Each send is its own physical attempt in the ledger.
    assert len(ledger_rows(isolated)) == 2


@pytest.mark.parametrize("attempts,only", [
    (receipt(400, 400, 400, providers=("Anthropic", "Amazon Bedrock", "Anthropic")), ["Anthropic", "Amazon Bedrock"]),
    ({"attempts": [{"status": 400}, {"provider": " ", "status": 400}]}, None),  # no names: the router's own choice
], ids=["named-providers-in-order", "unnamed"])
def test_the_reask_stays_on_the_attempted_providers(isolated, attempts, only):
    _outcome, sends = drive([Wire(error_frame(402, CREDITS, attempts)), Wire(UPSTREAM)])

    assert len(sends) == 2 and routing(sends[1])["allow_fallbacks"] is False
    assert routing(sends[1]).get("only") == only


def test_a_successful_reask_is_the_calls_answer(isolated):
    outcome, sends = drive([Wire(MASKED), Wire(ANSWER, b"data: [DONE]\n\n")])

    assert len(sends) == 2 and routing(sends[1])["allow_fallbacks"] is False
    assert outcome.model_dump()["choices"][0]["message"]["content"] == "answer"
    rows = ledger_rows(isolated)
    assert len(rows) == 2
    assert rows[1]["state"] == "settled" and rows[1]["cost_usd"] == 0.5 and rows[1]["cost_final"] is True


@pytest.mark.parametrize("metadata", [
    pytest.param(receipt(400, 402), id="402-among-attempts"),  # an upstream itself answered 402: its own billing verdict
    pytest.param({"requested": MODEL, "attempt": 0, "summary": "available=16"}, id="no-attempts"),  # refused before any upstream
    pytest.param(None, id="no-receipt"),  # no receipt at all
])
def test_a_genuine_402_stays_quota_without_reask(isolated, metadata):
    outcome, sends = drive([Wire(error_frame(402, CREDITS, metadata))])

    assert len(sends) == 1
    assert isinstance(outcome, ProviderStreamError)
    assert classify_llm_exception(outcome).kind == "quota_exhausted"


@pytest.mark.parametrize("status", [402, 403])
@pytest.mark.parametrize("carrier, history, fallback", [
    *[(carrier, history, "") for carrier in ("raised", "body", "stream") for history in (False, True)],
    ("raised", True, "healthy"), ("body", True, "refuses"),
])
def test_key_limit_buys_no_route_variant_or_final_summary(isolated, monkeypatch, history, carrier, fallback, status):
    from ouroboros import config, loop, loop_llm_call, serving_preferences
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.tools.registry import ToolRegistry
    from tests._openrouter_wire import _socket_wire, completion, sse
    from tests._shared import saved_settings

    model, posts = "vendor/test-stream", []
    monkeypatch.setattr(config, "DATA_DIR", isolated)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated))
    saved_settings(monkeypatch, isolated, OPENROUTER_API_KEY="fixture", OUROBOROS_MODEL=model,
                   OUROBOROS_MODEL_FALLBACKS="vendor/third,openrouter@alias::vendor/alias,openrouter@spare::vendor/second"
                   if fallback else "", TOTAL_BUDGET=100,
                   OUROBOROS_CONNECTIONS=[{"kind": "openrouter", "name": "spare", "api_key": "fixture-spare"},
                                          {"kind": "openrouter", "name": "alias", "api_key": "fixture"}])
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *a, **kw: (plan, "max"))
    monkeypatch.setattr(loop_llm_call, "main_loop_wire_options", lambda *a, **kw: {"stream": carrier == "stream"})
    serving_preferences.save_serving_preference(model, {"only": ["small"]}, by="mind", drive_root=isolated)
    metadata = {"scope": "key_limit", "limit_source": "openrouter_key_limit"}
    if history:
        metadata["previous_errors"] = [{"code": 402, "message": "Available for 900 tokens"}]
    words = "Available for 700 tokens. Try again with fewer max_tokens."
    error = {"error": {"code": status, "message": words, "metadata": metadata}}

    def respond(request):
        if request.method != "POST":
            return httpx.Response(404)
        payload = json.loads(request.content)
        posts.append(("recap" if "[PROVIDER_UNAVAILABLE]" in str(payload["messages"]) else payload["model"],
                      payload.get("provider", {}).get("only"), payload["max_tokens"]))
        if payload["model"] == "vendor/second":
            assert request.headers["Authorization"] == "Bearer fixture-spare"
            if fallback == "healthy":
                return httpx.Response(200, json=completion(model=payload["model"]))
            return httpx.Response(400, json={"error": {"code": 400, "message": "Invalid request"}})
        if carrier == "stream":
            return httpx.Response(200, content=sse(error), headers={"Content-Type": "text/event-stream"})
        return httpx.Response(status if carrier == "raised" else 200, json={**error, "choices": []})

    _socket_wire(monkeypatch, respond)
    registry = ToolRegistry(repo_dir=isolated, drive_root=isolated)
    registry._ctx.exact_model_route = not fallback
    progress = "I will look up the report."
    text, usage, trace = loop.run_llm_loop(
        messages=[{"role": "user", "content": "Find the report."}, {"role": "assistant", "content": progress},
                  {"role": "user", "content": "What did it say?"}], tools=registry, llm=LLMClient(),
        drive_logs=isolated / "logs", emit_progress=lambda *_a, **_kw: None, event_queue=queue.Queue(),
        incoming_messages=queue.Queue(), task_id="reask-task", drive_root=isolated)
    expected = [(model, ["small"], MAIN_REPLY_RESERVE_TOKENS)]
    if fallback:
        expected.append(("vendor/second", None, MAIN_REPLY_RESERVE_TOKENS))
    assert posts == expected
    if status == 403 and carrier == "stream":
        assert words not in json.dumps([usage, trace, text], default=str)
        assert words not in (isolated / "logs/events.jsonl").read_text()
    rows = ledger_rows(isolated)
    assert len(rows) == len(posts)
    if history:
        # An unpriced completed body settles without an amount. Raised failures keep an open row.
        assert rows[0]["state"] == ("settled" if carrier == "body" else "unresolved")
        assert rows[0].get("cost_usd") is None and not rows[0].get("cost_final")
    if fallback == "healthy":
        assert text == "done"
    else:
        assert usage["execution_status"] == "infra_failed"
        assert text != progress and usage["terminal_origin"] == "host_notice"
        assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
        if not fallback:
            assert usage["_last_llm_error_kind"] == "quota_exhausted"


@pytest.mark.parametrize("status", [402, 403])
def test_key_limit_is_not_a_masked_upstream_verdict(isolated, status):
    frame = error_frame(status, CREDITS, receipt(503))
    frame["error"]["metadata"]["limit_source"] = "openrouter_key_limit"
    error, sends = drive([Wire(frame)])
    assert len(sends) == 1 and classify_llm_exception(error).kind == "quota_exhausted"


def test_only_openrouters_own_limit_can_overrule_a_transient_body(isolated):
    from ouroboros.llm_attempt import body_error_facts

    error = {"code": 403, "message": "Try again", "metadata": {"limit_source": "openrouter_key_limit"}}
    assert body_error_facts(error, True, target=target("openai-compatible"))["kind"] == "provider_transient"
    assert body_error_facts(error, True, target=target())["kind"] == "quota_exhausted"
    error["metadata"]["error_type"] = "content_policy_violation"
    assert body_error_facts(error, True, target=target()) == {"code": 403, "kind": "content_filter"}
    frame = {"error": error, "openrouter_metadata": receipt(429)}
    outcome, posts = drive([Wire(frame)])
    assert len(posts) == 1 and classify_llm_exception(outcome).kind == "content_filter"


@pytest.mark.parametrize("change", ["routing", "key", "different-key"])
def test_fallback_limit_blocks_only_a_recap_with_its_actual_key(isolated, monkeypatch, change):
    from ouroboros import config, loop, loop_llm_call, route_health
    from ouroboros.tools.registry import ToolRegistry
    from tests._openrouter_wire import _socket_wire, completion
    from tests._shared import saved_settings

    monkeypatch.setattr(config, "DATA_DIR", isolated)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated))
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *a, **kw: (plan, "max"))
    monkeypatch.setattr(loop_llm_call, "main_loop_wire_options", lambda *a, **kw: {"stream": False})
    first = "openrouter@first::vendor/first"
    rows = [{"kind": "openrouter", "name": "first", "api_key": "fixture"},
            {"kind": "openrouter", "name": "second", "api_key": "other" if change == "different-key" else "fixture"}]
    saved_settings(monkeypatch, isolated, OUROBOROS_MODEL=first, OUROBOROS_MODEL_FALLBACKS="openrouter@second::vendor/second",
                   OUROBOROS_CONNECTIONS=rows, TOTAL_BUDGET=100)
    posts = []

    def answer(request):
        if request.method != "POST":
            return httpx.Response(404)
        model = json.loads(request.content)["model"]
        posts.append((model, request.headers["authorization"]))
        if len(posts) == 1:
            return httpx.Response(404, json={"error": {"code": 404, "message": "No endpoints"}})
        if len(posts) == 2:
            rows[0].update(provider_routing={"ignore": ["small"]})
            if change == "key":
                rows[0]["api_key"] = "new"
            saved_settings(monkeypatch, isolated, OUROBOROS_CONNECTIONS=rows)
            return httpx.Response(402, json={"error": {"code": 402, "message": CREDITS, "metadata": {
                "limit_source": "openrouter_key_limit", "previous_errors": [{"code": 402, "message": CREDITS}]}}})
        return httpx.Response(200, json=completion(model=model))

    _socket_wire(monkeypatch, answer)
    text, usage, trace = loop.run_llm_loop(
        messages=[{"role": "user", "content": "Find the report."}], tools=ToolRegistry(repo_dir=isolated, drive_root=isolated),
        llm=LLMClient(), drive_logs=isolated / "logs", emit_progress=lambda *_a, **_kw: None, event_queue=queue.Queue(),
        incoming_messages=queue.Queue(), task_id="reask-task", drive_root=isolated)
    expected = [("vendor/first", "Bearer fixture"), ("vendor/second", "Bearer " + rows[1]["api_key"])]
    if change == "routing":
        assert trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
        assert route_health.refused_key_in_round(usage, 1, first, False)
        assert not route_health.refused_key_in_round(usage, 2, first, False)
        usage["llm_call_refs"].append({"round_id": f"{usage['execution_id']}:round:1", "usable_reply": True})
        assert not route_health.refused_key_in_round(usage, 1, first, False)
    else:
        expected.append(("vendor/first", "Bearer " + rows[0]["api_key"]))
        assert text == "done"
    assert posts == expected and len(ledger_rows(isolated)) == len(posts)


@pytest.mark.parametrize("status", [400, 403], ids=["measured-overflow", "key-limit"])
def test_forced_refresh_keeps_a_new_directive_without_buying_the_same_key_again(isolated, monkeypatch, status):
    from ouroboros import loop_llm_call
    from tests._openrouter_wire import _socket_wire, sse
    from tests.test_delivery_forced_finalization import _forced_test_context

    incoming, posts = queue.Queue(), []
    loop, registry, ctx, _ = _forced_test_context(isolated, incoming=incoming)
    ctx.llm, ctx.active_model = LLMClient(api_key="fixture"), "vendor/test-stream"
    monkeypatch.setattr(loop_llm_call, "main_loop_wire_options", lambda *a, **kw: {"stream": True})

    def answer(request):
        if request.method != "POST":
            return httpx.Response(404)
        posts.append(json.loads(request.content))
        incoming.put("Include the new calibration result")
        error = {"error": {"code": 403, "message": "private frame", "metadata": {"limit_source": "openrouter_key_limit"}}}
        if status == 400:
            error = {"error": {"code": 400, "message": OVERFLOW}}
        return httpx.Response(200, content=sse(error), headers={"Content-Type": "text/event-stream"})

    _socket_wire(monkeypatch, answer)
    text, _, trace = loop._forced_final_answer(ctx, prompt="finalize", fallback_text="fallback", reason_code="round_limit")
    assert len(posts) == 1 and trace["forced_finalization"]["source"] == "same_route_refusal_no_resend"
    assert "Your directive is saved but remains unanswered" in text and "Continue" not in text and "private frame" not in text
    assert ("context window" if status == 400 else "key spending limit") in text
    assert len(registry._ctx._owner_directives) == 1 and "new calibration result" in str(ctx.messages)


def test_a_final_verdict_without_an_http_status_is_not_compared(isolated):
    statusless = {**MASKED, "error": {"message": CREDITS, "type": "overloaded_error"}}
    outcome, sends = drive([Wire(statusless)])

    assert len(sends) == 1 and outcome.stream_rejected is True


def test_typed_refusals_are_never_reasked():
    from ouroboros.llm_attempt import ProcessingNotStarted, ProviderPolicyRefusal

    masked = http_error(402, {key: MASKED[key] for key in ("error", "openrouter_metadata")})
    refusal = ProviderPolicyRefusal("refused before dispatch")
    refusal.status_code, refusal.response = masked.status_code, masked.response
    assert LLMClient._router_reask_kwargs(target(), request_kwargs(), failure=masked) is not None
    for typed in (ProcessingNotStarted(masked, reason="capacity"), refusal):
        assert LLMClient._router_reask_kwargs(target(), request_kwargs(), failure=typed) is None


@pytest.mark.parametrize("carrier", ["stream", "http", "body"])
@pytest.mark.parametrize("history", [False, True])
def test_the_current_measured_overflow_needs_no_router_verdict(isolated, carrier, history):
    frame = error_frame(400, OVERFLOW, receipt(502))
    if history:
        frame["error"]["metadata"]["previous_errors"] = [{"code": 502, "message": "Bad gateway"}]
    refused = {"stream": Wire(frame), "http": http_error(400, frame),
               "body": AssembledResponse({**frame, "choices": []})}[carrier]
    outcome, sends = drive([refused], kwargs=request_kwargs(stream=carrier == "stream"))
    assert len(sends) == len(ledger_rows(isolated)) == 1
    if carrier == "body":
        assert outcome is refused
    else:
        assert classify_llm_exception(outcome).kind == "context_overflow"


@pytest.mark.parametrize("window,allowed", [(1_067_927, False), (1_067_928, True)])
def test_measured_overflow_can_return_to_a_proven_wider_transient_endpoint(monkeypatch, window, allowed):
    from ouroboros import pricing

    def cached(model, *, allow_live_fetch):
        assert model == MODEL and not allow_live_fetch
        return {"anthropic": pricing.PricingSchedule((1, None, None, 2), source={"context_length": window})}

    monkeypatch.setattr(pricing, "_read_endpoint_catalog", cached)
    failure = http_error(400, error_frame(400, OVERFLOW, receipt(502)))
    retry = LLMClient._router_reask_kwargs(target(), request_kwargs(), failure=failure)
    assert bool(retry) == allowed
    if allowed:
        assert routing(retry) == {"require_parameters": True, "only": ["Anthropic"], "allow_fallbacks": False}


@pytest.mark.parametrize("reask", [True, False], ids=["router-verdict", "drop-provider-choice"])
@pytest.mark.parametrize("status", [200, 400], ids=["returned-body", "raised-http"])
def test_wider_endpoint_keeps_the_reply_cap_used_to_prove_room_on_the_wire(isolated, monkeypatch, reask, status):
    from ouroboros import pricing, response_limits

    def cached(model, *, allow_live_fetch):
        assert model == MODEL and not allow_live_fetch
        return {tag: pricing.PricingSchedule((1, None, None, 2), source={
            "context_length": total, "max_completion_tokens": reply})
            for tag, total, reply in (("small", 128_000, 8192), ("anthropic", 160_000, 65_536))}

    route = dict(target(), processing_preference="", _mind_routing_layer_active=not reask)
    payload = request_kwargs(stream=False, routing=None if reask else {"only": ["small"]})
    payload["max_tokens"] = 65_536
    limit = response_limits.ResponseLimit(8192 if reask else 65_536, "confirmed", "metadata")
    monkeypatch.setattr(response_limits, "response_limit_for_target", lambda _: limit)
    monkeypatch.setattr(pricing, "_read_endpoint_catalog", cached)
    rejected = error_frame(400, "prompt is too long: 140000 tokens > 128000 maximum", receipt(502) if reask else None)
    sent = []

    def wire(request):
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            return httpx.Response(status, json={**rejected, "choices": []})
        return httpx.Response(200, json={**ANSWER, "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "fits"}}]})

    with openai.OpenAI(api_key="fixture", base_url="https://wire.invalid/v1", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(wire))) as sdk:
        LLMClient()._create_chat_completion_with_retries(sdk.chat.completions.create, payload, route)
    assert [post["max_tokens"] for post in sent] == [8192, 8192]
    assert sent[1].get("provider", {}).get("only") == (["Anthropic"] if reask else None)
    assert payload["max_tokens"] == 65_536


def test_no_reask_when_fallbacks_are_already_forbidden(isolated):
    kwargs = request_kwargs(routing={"require_parameters": True, "allow_fallbacks": False})
    outcome, sends = drive([Wire(MASKED)], kwargs=kwargs)

    assert len(sends) == 1
    assert classify_llm_exception(outcome).kind == "quota_exhausted"


def test_no_reask_on_a_non_openrouter_route(isolated):
    outcome, sends = drive([Wire(MASKED)], provider="openai-compatible")

    assert len(sends) == 1 and isinstance(outcome, ProviderStreamError)


def test_no_reask_after_model_output_arrived(isolated):
    partial = {"id": "gen-402", "choices": [{"index": 0, "delta": {"content": "partial"}}]}
    outcome, sends = drive([Wire(partial, MASKED)])

    assert len(sends) == 1
    assert outcome.stream_receipt["model_output_received"] is True


@pytest.mark.parametrize("carrier", ["sse-with-prior-usage", "body-with-usage", "http-with-usage", "missing-verdict"])
def test_the_masked_verdict_does_not_erase_work_or_prove_an_incomplete_stream_ended(isolated, carrier):
    from ouroboros.llm_stream import IncompleteProviderStream

    usage = {"prompt_tokens": 10, "completion_tokens": 0, "cost": 0.01}
    counters = {"id": "gen-402", "choices": [], "usage": usage}
    body = {**MASKED, "choices": [], "usage": usage}
    reply = {"sse-with-prior-usage": Wire(counters, MASKED), "body-with-usage": AssembledResponse(body),
             "http-with-usage": http_error(402, body), "missing-verdict": Wire(counters)}[carrier]
    outcome, sends = drive([reply], kwargs=request_kwargs(stream=carrier in {"sse-with-prior-usage", "missing-verdict"}))
    assert len(sends) == 1
    if carrier == "missing-verdict":
        assert type(outcome) is IncompleteProviderStream
    elif carrier == "sse-with-prior-usage":
        assert isinstance(outcome, ProviderStreamError) and outcome.stream_receipt["model_output_received"] is False


def test_reask_keeps_the_wallet_evidence_inside_the_router_receipt(isolated):
    body = {**MASKED, "openrouter_metadata": {**MASKED["openrouter_metadata"], "is_byok": True},
            "usage": {"cost": 0, "cost_details": {"upstream_inference_cost": .03}}}
    outcome, sends = drive([Wire(body)])
    assert isinstance(outcome, ProviderStreamError) and len(sends) == 1
    row, = ledger_rows(isolated)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")


def test_no_reask_inside_a_single_physical_send_scope(isolated):
    with single_physical_send(lambda reservation: None):
        outcome, sends = drive([Wire(MASKED)])

    assert len(sends) == 1
    assert classify_llm_exception(outcome).kind == "quota_exhausted"


class _Tracker:
    """Records each attempt before dispatch and hears each end (``track_physical_attempts``)."""

    def __init__(self):
        self.claimed, self.heard = [], []

    def __call__(self, reservation):
        self.claimed.append(reservation.attempt_id)

    def attempt_ended(self, capture, error):
        self.heard.append((capture.attempt_id, capture.provider_status_code, error is None))


def test_tracking_keeps_the_reask_and_records_every_attempt(isolated):
    tracker = _Tracker()
    with track_physical_attempts(tracker):
        outcome, sends = drive([Wire(MASKED), Wire(ANSWER, b"data: [DONE]\n\n")])

    assert len(sends) == 2 and outcome.model_dump()["choices"][0]["message"]["content"] == "answer"
    assert len(set(tracker.claimed)) == 2 and [attempt for attempt, *_rest in tracker.heard] == tracker.claimed
    assert [(status, read) for _attempt, status, read in tracker.heard] == [(402, False), (None, True)]


def test_an_http_status_verdict_reads_the_receipt_from_the_response(isolated):
    masked = {key: MASKED[key] for key in ("error", "openrouter_metadata")}
    upstream = {key: UPSTREAM[key] for key in ("error", "openrouter_metadata")}
    outcome, sends = drive([http_error(402, masked), http_error(400, upstream)],
                           kwargs=request_kwargs(stream=False))

    assert len(sends) == 2 and routing(sends[1])["allow_fallbacks"] is False
    assert isinstance(outcome, openai.BadRequestError)
    assert classify_llm_exception(outcome).kind == "context_overflow"


def test_an_http_200_body_verdict_is_reasked_and_answered(isolated):
    masked = AssembledResponse({**{key: MASKED[key] for key in ("id", "error", "openrouter_metadata")},
                                "choices": None})
    answer = AssembledResponse({"id": "gen-answer", "usage": {"cost": 0.5, "prompt_tokens": 10, "completion_tokens": 2},
                                "choices": [{"message": {"role": "assistant", "content": "answer"},
                                             "finish_reason": "stop"}]})
    outcome, sends = drive([masked, answer], kwargs=request_kwargs(stream=False))

    assert len(sends) == 2 and routing(sends[1])["allow_fallbacks"] is False
    assert outcome.model_dump()["choices"][0]["message"]["content"] == "answer"


def test_stream_error_retains_the_router_receipt():
    error = ProviderStreamError(MASKED)
    assert error.openrouter_metadata == MASKED["openrouter_metadata"]
    assert error.openrouter_metadata is not MASKED["openrouter_metadata"]
    assert ProviderStreamError({"error": {"code": 402, "message": CREDITS}}).openrouter_metadata is None


def test_openrouter_targets_ask_for_the_routing_receipt():
    client = LLMClient()
    headers = client._resolve_remote_target(MODEL)["default_headers"]
    assert headers["X-OpenRouter-Metadata"] == "enabled"
    assert {key: headers[key] for key in OPENROUTER_APP_HEADERS} == OPENROUTER_APP_HEADERS
    assert "X-OpenRouter-Metadata" not in client._resolve_remote_target(
        "anthropic::claude-opus-5.5")["default_headers"]


@pytest.fixture
def global_routing(monkeypatch):
    """The global ``OUROBOROS_OR_PROVIDER`` seen by the routing resolver, other keys untouched."""
    from ouroboros import llm_route_options

    real = llm_route_options.runtime_setting
    value = json.dumps({"data_collection": "deny", "allow_fallbacks": True})
    monkeypatch.setattr(llm_route_options, "runtime_setting", lambda key, *args, **kwargs: (
        value if key == "OUROBOROS_OR_PROVIDER" else real(key, *args, **kwargs)))
    return json.loads(value)


def provider_block(monkeypatch, model, routing_value, messages=None):
    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _model_id: None)
    route = {**target(), "resolved_model": model, "usage_model": model}
    if routing_value is not None:
        route["provider_routing"] = routing_value
    kwargs = client._build_remote_kwargs(
        route, messages or [{"role": "user", "content": "hello"}], "medium", 64, "auto", None, None)
    return kwargs["extra_body"].get("provider", {})


@pytest.mark.parametrize("routing_value,expected", [
    ("repro", {"data_collection": "deny", "allow_fallbacks": False}),
    ('{"order": ["anthropic"], "allow_fallbacks": false}',
     {"data_collection": "deny", "allow_fallbacks": False, "order": ["anthropic"]}),
    (None, {"data_collection": "deny", "allow_fallbacks": True}),
], ids=["preset", "json-text", "built-in"])
def test_connection_routing_merges_over_the_global_setting(monkeypatch, global_routing, routing_value, expected):
    assert provider_block(monkeypatch, MODEL, routing_value) == {"require_parameters": True, **expected}
    # The global value itself, and so every other connection's requests, are unchanged.
    assert _resolve_or_provider() == global_routing


def test_connection_routing_never_lifts_the_sealed_reasoning_pin(monkeypatch, global_routing):
    sealed = [{"role": "user", "content": "inspect"},
              {"role": "assistant", "content": "thinking",
               "reasoning_details": [{"type": "reasoning.encrypted", "data": "blob"}]}]
    block = provider_block(monkeypatch, "deepseek/deepseek-v4-flash-0731", {"allow_fallbacks": True}, sealed)
    assert block["allow_fallbacks"] is False


@pytest.fixture
def larger_endpoint(monkeypatch):
    """Dropping the mind's provider choice opens a known larger window on the owner's route."""
    from ouroboros import pricing

    catalog = {name: pricing.PricingSchedule((1, None, None, 2), source={"context_length": size})
               for name, size in (("small", 1_000_000), ("large", 2_000_000))}
    monkeypatch.setattr(pricing, "_read_endpoint_catalog", lambda *_a, **_kw: catalog)
    return dict(target(), _mind_routing_layer_active="mind_standing"), request_kwargs(stream=False, routing={"only": ["small"]})


@pytest.mark.parametrize("status", [200, 400], ids=["returned-body", "raised-http"])
def test_inner_refusal_survives_a_successful_retry_and_dispatch_consumes_prepared(isolated, status, larger_endpoint):
    """Main → real retry ladder/SDK/ledger → real compact Logs → ordinary next SDK payload."""
    from types import SimpleNamespace

    from starlette.requests import Request

    from ouroboros.context_view_facts import REFUSED_SENDS_KEY
    from ouroboros.gateway.logs import api_logs_tail
    from ouroboros.loop_llm_call import call_llm_with_retry
    from ouroboros.loop_messages import append_context_facts

    base = {"id": "gen-size", "created": 1, "model": MODEL, "object": "chat.completion"}
    route, restricted = larger_endpoint
    rejected = {**base, **error_frame(400, OVERFLOW, None), "choices": []}
    answer = {**base, "id": "gen-accepted", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "fits"}}],
        "usage": {"prompt_tokens": 300, "completion_tokens": 2, "total_tokens": 302, "cost": 0.5}}
    sent = []

    def wire(request):
        sent.append(json.loads(request.content))
        return httpx.Response(status, json=rejected) if len(sent) == 1 else httpx.Response(
            200, json={**answer, "id": f"gen-accepted-{len(sent)}"})

    transport = httpx.MockTransport(wire)
    client = LLMClient()
    with openai.OpenAI(api_key="fixture", base_url="https://wire.invalid/v1", max_retries=0,
                       http_client=httpx.Client(transport=transport)) as sdk:
        def chat(**kwargs):
            payload = {**restricted, "messages": kwargs["messages"]}
            with ua.capture_attempt_ids() as ids:
                result = client._create_chat_completion_with_retries(sdk.chat.completions.create, payload, route)
            msg, facts = client._normalize_remote_response(result.model_dump(), target(), skip_cost_fetch=True)
            return msg, {**facts, "ledger_attempt_ids": list(ids)}

        usage = {}
        ctx = SimpleNamespace(messages=[{"role": "user", "content": "word " * 60}], context_fit_plan=None,
            tool_schemas=[], active_effort="low", active_model=MODEL, active_context_mode="max", round_idx=1,
            task_id="reask-task", drive_logs=isolated / "logs", accumulated_usage=usage)
        ctx.drive_logs.mkdir(exist_ok=True)

        def call(**kw):
            return call_llm_with_retry(SimpleNamespace(chat=chat), ctx.messages, MODEL, None, "low", 1,
                ctx.drive_logs, "reask-task", ctx.round_idx, None, usage, attempt_cap=1, **kw)[0]

        assert call()["content"] == "fits"
        assert len(sent) == 2 and sent[0]["provider"]["only"] == ["small"] and "only" not in sent[1].get("provider", {})
        [refused, answered] = ledger_rows(isolated)
        [pair] = usage[REFUSED_SENDS_KEY]
        assert pair["physical_attempt_id"] == refused["attempt_id"] != answered["attempt_id"]
        assert pair["provider_counts"]["input"] == 1_067_828 and pair["host"]["input"] > 0
        request = Request({"type": "http", "method": "GET", "path": "/api/logs/events",
            "path_params": {"name": "events"}, "query_string": b"view=compact&limit=150", "headers": [],
            "app": SimpleNamespace(state=SimpleNamespace(drive_root=isolated))})
        compact = asyncio.run(api_logs_tail(request))
        assert compact.status_code == 200
        [loaded] = [row for row in json.loads(compact.body)["entries"] if "refused_send" in row]
        assert loaded["physical_attempt_id"] == pair["physical_attempt_id"] and loaded["refused_send"] == pair

        ctx.round_idx += 1
        assert append_context_facts(ctx, money={})
        with pytest.raises(ua.PhysicalAttemptPreconditionFailed):
            call(physical_fit_predicate=lambda _: False)
        assert len(sent) == 2 and usage[REFUSED_SENDS_KEY] == [pair]  # an unsent candidate cannot consume it
        assert call()["content"] == "fits" and len(sent) == 3
        assert all(pair["text"] not in json.dumps(row["messages"]) for row in sent[:2])
        assert json.dumps(sent[2]["messages"]).count(pair["text"]) == 1
        assert REFUSED_SENDS_KEY not in usage


@pytest.mark.parametrize("reask_fails", [False, True], ids=["terminal-body", "later-auth-error"])
def test_returned_body_refusal_pairs_the_named_capture_not_the_last_returned(isolated, reask_fails, larger_endpoint):
    """The body owns its pair, whether the loop returns it or a later auth failure ends the larger-route retry."""
    from types import SimpleNamespace

    from ouroboros.context_view_facts import REFUSED_SENDS_KEY
    from ouroboros.loop_llm_call import call_llm_with_retry

    route, restricted = larger_endpoint
    original = AssembledResponse({**error_frame(400, OVERFLOW, None), "choices": []})
    later = http_error(401, {"error": {"code": "authentication_error", "message": "unavailable credential"}})
    usage = {}

    def chat(**kw):
        with ua.capture_attempt_ids() as ids:
            raw, sent = drive([original, later] if reask_fails else [original], route=route if reask_fails else None,
                              kwargs={**restricted, "messages": kw["messages"]})
            if reask_fails:
                assert raw is later and len(sent) == 2
                raise later
        assert raw is original and len(sent) == 1
        reply, facts = LLMClient()._normalize_remote_response(raw.model_dump(), target(), skip_cost_fetch=True)
        return reply, {**facts, "ledger_attempt_ids": list(ids)}

    logs = isolated / "logs"
    logs.mkdir(exist_ok=True)
    assert call_llm_with_retry(SimpleNamespace(chat=chat), [{"role": "user", "content": "hello"}],
        MODEL, None, "low", 1, logs, "reask-task", 1, None, usage, attempt_cap=1)[0] is None
    rows = ledger_rows(isolated)
    [counts] = usage[REFUSED_SENDS_KEY]
    assert counts["physical_attempt_id"] == rows[0]["attempt_id"]
    events = [*map(json.loads, (logs / "events.jsonl").read_text().splitlines())]
    [event] = [r for r in events if "refused_send" in r]
    assert event["type"] == "remote_context_overflow" and event["refused_send"] == counts
    if reask_fails:
        [auth] = [r for r in events if r.get("type") == "llm_api_error"]
        assert auth["error_kind"] == "auth_error" and "refused_send" not in auth
        assert auth["physical_attempt_id"] == rows[1]["attempt_id"] != counts["physical_attempt_id"]
