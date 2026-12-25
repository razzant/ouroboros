"""The retry driver distinguishes routing diagnostics from incurred work on the same physical send."""
from __future__ import annotations

import asyncio
import copy
import json

import httpx
import openai
import pytest

from ouroboros import net_transport
from ouroboros.llm import LLMClient
from ouroboros.llm_route_options import with_work_route_options
from ouroboros.llm_stream import AssembledResponse
from tests._openrouter_wire import (_keepalive_wire, completion, http_error, isolated as isolated, payload, rows,
                                    run_driver, sse, target)


def _metadata(status):
    return {"attempts": [{"provider": "Fixture", "status": status}],
            "endpoints": {"available": [{"selected": True}]}}


@pytest.mark.parametrize(("case", "asynchronous"), [
    ("filter", False), ("effort", False), ("affinity", False), ("affinity", True), ("body-field", False),
    ("body-field", True)])
def test_openrouter_routing_metadata_keeps_real_wire_repairs(isolated, case, asynchronous):
    body = payload(temperature=0.2, extra_body={"reasoning": {"effort": "high"}, "session_id": "sticky-fixture"})
    body.pop("reasoning_effort")
    expected = copy.deepcopy(body)
    reply = {"code": 400, "metadata": {"provider_name": "Fixture", "raw": {
        "error": {"type": "BadRequestError", "message": "The endpoint refused this request shape"}}}}
    if case == "filter":
        reply = {"code": 404, "message": "No endpoints found that can handle the requested parameters",
                 "metadata": {"failed_routing_step": "Filter by Parameters"}}
        expected.pop("temperature")
    elif case == "effort":
        reply.update(param="reasoning.effort", message="reasoning.effort: Invalid option: expected one of 'low'|'max'")
        expected["extra_body"]["reasoning"]["effort"] = "low"
    elif case == "affinity":
        reply.update(param="session_id", message="Unsupported parameter: session_id")
        expected["extra_body"].pop("session_id")
    else:
        reply.update(param="temperature", message="Unsupported parameter: temperature")
        expected.pop("temperature")
    refused = {"error": reply, "openrouter_metadata": _metadata(reply["code"])}
    received = AssembledResponse(completion())
    calls = []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if len(calls) == 1:
            if case == "body-field":
                return AssembledResponse({**refused, "choices": []})
            raise http_error(reply["code"], refused)
        return received

    assert run_driver(create, body, target(), asynchronous=asynchronous) is received
    assert calls == [body, expected]
    first, second = rows(isolated)
    assert first["attempt_id"] != second["attempt_id"]
    assert first["model"] == second["model"] and first["provider"] == second["provider"]


@pytest.mark.parametrize("usage", [{}, {"completion_tokens": 1}, {"cost": 0.02}], ids=["pre-work", "output", "charge"])
def test_transient_200_body_only_reroutes_before_work(isolated, usage):
    first = AssembledResponse({"error": {"code": 429, "message": "rate limit exceeded"}, "choices": [],
                               "usage": usage, "openrouter_metadata": _metadata(429)})
    second = AssembledResponse(completion())
    request = payload(messages=[{"role": "user", "content": "Begin."},
                               {"role": "assistant", "content": "I started.", "reasoning_details": [
                                   {"type": "reasoning.encrypted", "data": "fixture"}]},
                               {"role": "user", "content": "Continue."}])
    original = copy.deepcopy(request)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return first if len(calls) == 1 else second

    result = run_driver(create, request, target())
    assert result is (first if usage else second)
    assert len(calls) == len(rows(isolated)) == (1 if usage else 2)
    assert request == original


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("code, message, receipt, first_bill", [
    # A reported zero conflicts with a recorded upstream attempt. The strip case precedes routing.
    pytest.param(429, "Rate limit exceeded", _metadata(429), ("unresolved", None, False), id="reroute-after-upstream"),
    pytest.param(400, "Invalid encrypted content", {"attempt": 0, "attempts": []}, ("settled", 0, True),
                 id="strip-before-upstream"),
])
@pytest.mark.parametrize("retry_end", ["lost", "http-refused", "http-delayed", "http-zero", "http-invalid",
                                      "unsent", "sse-refused"])
def test_openrouter_body_repair_preserves_each_attempt_outcome(
        isolated, asynchronous, code, message, receipt, first_bill, retry_end):
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.observability import read_blob_ref
    from ouroboros.transport_custody import attempt_custody_event_fields
    from ouroboros.usage_accounting import capture_attempt_ids

    body = {"id": "gen-first-refusal", "choices": [], "error": {"code": code, "message": message},
            "usage": {"cost": 0}, "openrouter_metadata": receipt}
    first = AssembledResponse(body)
    request = payload(messages=[{"role": "user", "content": "Begin."},
                               {"role": "assistant", "content": "I started.", "reasoning_details": [
                                   {"type": "reasoning.encrypted", "data": "fixture"}]},
                               {"role": "user", "content": "Continue."}])
    sdk_request = httpx.Request("POST", "https://provider.invalid/v1/chat/completions")
    retry_after = {"http-delayed": "120", "http-zero": "0", "http-invalid": "invalid"}.get(retry_end)
    calls = []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if len(calls) == 1:
            return first
        if retry_end.startswith("http-"):
            error = http_error(503, {"error": {"code": 503, "message": "Second endpoint unavailable"}})
            if retry_after is not None:
                error.response.headers["Retry-After"] = retry_after
            raise error
        if retry_end == "sse-refused":
            raise ProviderStreamError({"error": {"type": "overloaded_error", "message": "Second endpoint unavailable"}})
        cause = httpx.ConnectError if retry_end == "unsent" else httpx.RemoteProtocolError
        raise openai.APIConnectionError(request=sdk_request) from cause("Fixture wire failure", request=sdk_request)

    propagated = {"lost": openai.APIConnectionError, "http-delayed": openai.APIStatusError}.get(retry_end)
    if propagated:
        with pytest.raises(propagated) as failed, capture_attempt_ids():
            run_driver(create, request, target(), asynchronous=asynchronous)
    else:
        assert run_driver(create, request, target(), asynchronous=asynchronous) is first

    assert [call["model"] for call in calls] == [request["model"]] * 2
    assert [call["messages"][1] for call in calls] == [
        request["messages"][1], {"role": "assistant", "content": "I started."}]
    refused, retry = rows(isolated)
    assert refused["attempt_id"] != retry["attempt_id"]
    assert read_blob_ref(isolated, refused["physical_failure"]["evidence_ref"])["body"] == body
    assert (refused["state"], refused.get("cost_usd"), bool(refused.get("cost_final"))) == first_bill
    if propagated:
        fields = attempt_custody_event_fields(failed.value)
        assert failed.value.ledger_attempt_ids == [refused["attempt_id"], retry["attempt_id"]]
        assert fields["physical_attempt_id"] == retry["attempt_id"]
        classification = classify_llm_exception(failed.value)
        if retry_end == "lost":
            assert fields["attempt_end_known"] is False and fields["transport_cause_type"] == "RemoteProtocolError"
            assert classification.kind == "provider_outcome_unknown"
        else:
            assert fields["attempt_end_known"] is True
            assert (classification.kind, classification.status_code, classification.retry_after_sec) == (
                "provider_transient", 503, 120.0)
    assert retry["state"] == ("released" if retry_end == "unsent" else "unresolved")
    assert retry.get("cost_usd") is None and not retry.get("cost_final")
    failure = retry["physical_failure"]
    failure_case = "http-refused" if retry_end.startswith("http-") else retry_end
    assert (failure.get("transport_cause_type"), failure.get("provider_status_code"), bool(failure.get("stream_rejected"))) == {
        "lost": ("RemoteProtocolError", None, False), "http-refused": (None, 503, False),
        "unsent": ("ConnectError", None, False), "sse-refused": (None, 200, True)}[failure_case]


def _wire(monkeypatch, status, refusal):
    """The route's real SDK client over a recording transport: its first POST is refused, a repeat succeeds."""
    posts = []

    def handler(request):
        if request.method != "POST":  # a catalog read: no model listed, nothing recorded
            return httpx.Response(200, json={"data": []}, request=request)
        posts.append((str(request.url), json.loads(request.content)))
        if len(posts) == 1:
            if isinstance(refusal, bytes):
                return httpx.Response(status, content=refusal, headers={"content-type": "text/event-stream"})
            return httpx.Response(status, json=refusal)
        return httpx.Response(200, json={
            "id": "gen-ok", "object": "chat.completion", "created": 0, "model": posts[-1][1]["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4, "cost": 0.0001}})

    _keepalive_wire(monkeypatch, handler)
    monkeypatch.setattr(net_transport, "model_read_get", lambda url, **_kw: handler(httpx.Request("GET", url)))
    return posts


def _send(model, *, asynchronous, messages=None, **options):
    client = LLMClient()
    call = dict(messages=messages if messages is not None else [{"role": "user", "content": "Reply."}],
                model=model, max_tokens=16, **options)
    if not asynchronous:
        try:
            return client.chat(**call)
        finally:
            for sdk in client._remote_clients.values():
                sdk.close()

    async def run():
        try:
            return await client.chat_async(**call)
        finally:
            for sdk in client._async_remote_clients.values():
                await sdk.close()

    return asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("spent", [0.000012, 0], ids=["paid", "free"])
def test_aimlapi_route_bill_on_a_raised_refusal_stops_the_repair(isolated, monkeypatch, spent, asynchronous):
    """AI/ML API states a refusal's charge only as its own ``meta.usage.usd_spent`` (synthetic amounts)."""
    monkeypatch.setenv("AIMLAPI_API_KEY", "aimlapi-test-key-not-real")
    posts = _wire(monkeypatch, 400, {
        "error": {"message": "Unsupported parameter: temperature", "type": "invalid_request_error",
                  "param": "temperature", "code": 400},
        "meta": {"provider": "opentree", "usage": {"usd_spent": spent}}})
    send = dict(asynchronous=asynchronous, default_temperature=0.2)  # a host hint either repair may withdraw
    if spent:
        with pytest.raises(openai.BadRequestError):
            _send("aimlapi::anthropic/claude-sonnet-5.5", **send)
        [(_, first)] = posts
        assert first["temperature"] == 0.2
    else:
        message, _ = _send("aimlapi::anthropic/claude-sonnet-5.5", **send)
        [(_, first), (_, second)] = posts
        assert message["content"] == "ok" and first.pop("temperature") == 0.2 and first == second
    assert {url for url, _ in posts} == {"https://api.aimlapi.com/v1/chat/completions"}


@pytest.mark.parametrize("shape", ["raised", "returned", "stream-error", "prior-stream-report"])
@pytest.mark.parametrize("provider, spent, waits", [
    pytest.param("aimlapi", 0.000012, False, id="aimlapi-paid"),
    pytest.param("aimlapi", 0, True, id="aimlapi-zero"),
    pytest.param("openai-compatible", 0.000012, True, id="other-provider"),
])
def test_route_owned_reply_price_controls_key_wait(isolated, monkeypatch, shape, provider, spent, waits):
    from queue import Queue

    from ouroboros.llm_observability import SendRefusals
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.model_wait import ModelWaitInterrupted, task_model_wait_scope
    from ouroboros.route_health import API_KEY_BILLING
    from ouroboros.task_results import write_task_result
    from ouroboros.transport_custody import track_physical_attempts

    if provider == "aimlapi":
        monkeypatch.setenv("AIMLAPI_API_KEY", "fixture-aiml-key")
        model = "aimlapi::anthropic/claude-sonnet-5.5"
    else:
        monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "fixture-compatible-key")
        monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://compatible.invalid/v1")
        model = "openai-compatible::work-model"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(isolated / "settings.json"))
    meta = {"meta": {"provider": "fixture-upstream", "usage": {"usd_spent": spent}}}
    error = {"error": {"code": 402, "message": "Fixture billing refusal"}}
    stream = shape in {"stream-error", "prior-stream-report"}
    body = {**completion(choices=[], usage={}), **error, **meta}
    if stream:
        body = sse({"choices": [], **meta}, error) if shape == "prior-stream-report" else sse({**error, **meta})
    posts = _wire(monkeypatch, 402 if shape == "raised" else 200, body)
    task = {"id": "attr-task", "type": "task", "chat_id": 1}
    write_task_result(isolated, task["id"], "running", chat_id=1, root_task_id=task["id"])
    events = Queue()
    tracker = SendRefusals(None, isolated / "logs", None, {})
    with (task_model_wait_scope(task=task, drive_root=isolated, event_queue=events, worker_slot_held=True,
                               owner_control=lambda: None if events.empty() else "owner_stop") as owner,
          owner.register_reprepare("main", lambda values: values, api_key_wait=True), track_physical_attempts(tracker)):
        if waits:
            with pytest.raises(ModelWaitInterrupted):
                _send(model, asynchronous=False, model_role="main", stream=stream)
        elif shape == "returned":
            _, usage = _send(model, asynchronous=False, model_role="main")
            assert usage["provider_error"]["code"] == 402
        else:
            with pytest.raises(ProviderStreamError if stream else openai.APIStatusError):
                _send(model, asynchronous=False, model_role="main", stream=stream)
    [attempt] = rows(isolated)
    assert len(posts) == 1 and attempt["provider"] == provider
    if waits:
        # The connection's separate health notice can precede the two states of this wait.
        waiting, resolved = [row for row in events.queue if row["type"] == "task_model_wait"]
        assert waiting["wait_id"] == resolved["wait_id"] and resolved["resolution"] == "owner_stop"
        assert (waiting["state"], waiting["refusal_code"], resolved["state"]) == ("waiting", API_KEY_BILLING, "resolved")
    else:
        assert events.empty()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("charge", [0.002, "unreadable", 0], ids=["charged", "malformed", "zero"])
@pytest.mark.parametrize("status, on_frame", [
    pytest.param(200, False, id="returned-active-routing"),
    pytest.param(400, False, id="raised-replay-usage"),
    pytest.param(400, True, id="raised-replay-frame"),
])
def test_openrouter_completion_charge_keeps_refusal_final(isolated, monkeypatch, charge, status, on_frame, asynchronous):
    """A synthetic partial bill must stop the next rung too: layer shed for a body error, replay strip for HTTP 400."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(isolated / "settings.json"))
    monkeypatch.setattr("ouroboros.serving_preferences._WORK_REFUSALS", {})
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *args, **kwargs: None)
    error = ({"code": 400, "param": "session_id", "message": "Unsupported parameter: session_id"} if status == 200
             else {"code": 400, "message": "Corrupted thought signature"})
    cost = {"cost_details": {"upstream_inference_completions_cost": charge}}
    refusal = {
        "id": "gen-refused", "object": "chat.completion", "created": 0, "model": "vendor/model", "choices": [],
        "error": error, **(cost if on_frame else {"usage": cost})}
    posts = _wire(monkeypatch, status, refusal)
    model = "openrouter::vendor/model"
    replay = [{"type": "reasoning.encrypted", "data": "fixture"}]
    options = {"cache_affinity": "fixture-affinity"} if status == 200 else {"messages": [
        {"role": "user", "content": "Begin."},
        {"role": "assistant", "content": "I started.", "reasoning_details": replay},
        {"role": "user", "content": "Continue."},
    ]}
    with with_work_route_options({"ignore": ["Anthropic"]}, route=model):
        if status == 400 and charge != 0:
            with pytest.raises(openai.BadRequestError) as failed:
                _send(model, asynchronous=asynchronous, **options)
            assert failed.value.response.json() == refusal
        else:
            message, usage = _send(model, asynchronous=asynchronous, **options)
    assert {url for url, _ in posts} == {"https://openrouter.ai/api/v1/chat/completions"}
    first = posts[0][1]
    assert first["provider"]["ignore"] == ["Anthropic"]
    if status == 200:
        assert first["session_id"].startswith("ouroboros-session-")
    else:
        assert first["messages"][1]["reasoning_details"] == replay
    assert len(posts) == len(rows(isolated)) == (2 if charge == 0 else 1)
    if charge != 0:
        if status == 200:
            assert usage["provider_error"]["code"] == 400
        return
    second = posts[1][1]
    assert message["content"] == "ok" and second["model"] == first["model"]
    if status == 200:
        assert second == {key: value for key, value in first.items() if key != "session_id"}
    else:
        assert second["provider"]["ignore"] == ["Anthropic"]
        assert second["messages"][1] == {"role": "assistant", "content": "I started."}
