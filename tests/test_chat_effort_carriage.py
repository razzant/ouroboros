"""The owner's effort on every direct Chat Completions route, read off the HTTP body.

The real OpenAI SDK serializes each request and a ``httpx.MockTransport`` peer reads
the JSON it would put on the wire, so these checks cover the shared builder through
its actual consumers: sync, async, streaming and no-proxy sends. Nothing here calls a
vendor or a socket: the private address is a synthetic gateway that names no program,
which the owner's consent admits to ``/v1``. The refusal bodies below are SYNTHETIC —
constructed for these tests, not recorded provider responses — and prove only the
host's own adaptation rule: a
rejection naming the field adapts that exact route, a nonspecific 400 adapts nothing.
Carriage is not evidence that a provider applied the effort; the reported effort
stays unknown until a provider reports one.
"""

import asyncio
import json

import httpx
import openai
import pytest

from ouroboros.llm import LLMClient
from ouroboros.llm_stream import ProviderStreamError
from tests._ollama import install_http as install_http
from tests.test_transport_b_stream_deadlines import chunk, completion, sse
from tests.test_transport_b_stream_deadlines import isolated as isolated

GATEWAY = "http://127.0.0.1:11434/v1"
ROUTES = {
    "openai-compatible": ("openai-compatible::glm-5", {
        "OPENAI_COMPATIBLE_API_KEY": "compatible-fixture-key",
        "OPENAI_COMPATIBLE_BASE_URL": "https://vllm.invalid/v1"}),
    "minimax": ("minimax::MiniMax-M3.1", {
        "MINIMAX_API_KEY": "minimax-fixture-key", "MINIMAX_REGION": "global_en"}),
    "cloudru": ("cloudru::zai-org/GLM-4.7", {
        "CLOUDRU_FOUNDATION_MODELS_API_KEY": "cloudru-fixture-key",
        "CLOUDRU_FOUNDATION_MODELS_BASE_URL": "https://cloudru.invalid/v1"}),
    # Two models behind one private gateway that relays Ollama's /v1 replies and names no program: the owner's
    # consent admits it to /v1, and each model is its own exact route.
    "ollama": ("openai-compatible::llama3.2:latest", {
        "OPENAI_COMPATIBLE_API_KEY": "ollama", "OPENAI_COMPATIBLE_BASE_URL": GATEWAY,
        "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": GATEWAY}),
    "ollama-thinking": ("openai-compatible::qwen3:latest", {
        "OPENAI_COMPATIBLE_API_KEY": "ollama", "OPENAI_COMPATIBLE_BASE_URL": GATEWAY,
        "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": GATEWAY}),
}
MESSAGES = [{"role": "user", "content": "hello"}]
UNSUPPORTED_FIELD = {"error": {  # SYNTHETIC: names the field as unsupported
    "type": "invalid_request_error", "param": "reasoning_effort",
    "message": "Unrecognized request argument supplied: reasoning_effort"}}
NONSPECIFIC = {"error": {"type": "invalid_request_error", "message": "Bad request"}}  # SYNTHETIC
# The envelope Ollama's /v1/chat/completions builds for a model without the thinking capability
# (server/routes.go ChatHandler, re-encoded by middleware/openai.go BaseWriter.writeError, read at
# ollama/ollama@8718c2bd2363c3f9f422d82bbad322bc2b791d60 on 2026-10-14); served here by the mock.
NO_THINKING = {"error": {"message": '"llama3.2:latest" does not support thinking',
                         "type": "invalid_request_error", "param": None, "code": None}}
# SYNTHETIC, after the wording quoted in #5765: a vLLM chat template refusing the sent tier. vLLM 0.14.0 re-raises
# it as ValueError(str(e)) from e (entrypoints/chat_utils.py L1849-1855) and answers f"{e} {e.__cause__}"
# (entrypoints/openai/serving_chat.py L334-336): that release sends the statement twice (VLLM_014_REFUSAL). A trailing
# " None" is an earlier synthetic form kept as it was.
TEMPLATE_REFUSAL = 'unsupported glm-5 reasoning_effort "medium"; expected xhigh, high, low, or off'
VLLM_014_REFUSAL = TEMPLATE_REFUSAL + " " + TEMPLATE_REFUSAL
# SYNTHETIC: the "expected one of" wording the recovery already read before #5765, as a control.
ONE_OF_REFUSAL = 'reasoning_effort: expected one of "xhigh"|"high"|"low"|"off"'


def _template_refusal(message=TEMPLATE_REFUSAL, status=400, **extra):
    return httpx.Response(status, json={"error": {"message": message, "type": "BadRequestError", "param": None,
                                                  "code": 400}, **extra})


def _refusal_with(message=TEMPLATE_REFUSAL, status=400, **fields):
    return httpx.Response(status, json={"error": {"message": message, "type": "BadRequestError", "code": 400, **fields}})


def _stream_frames(error, *, usage=None):
    """An HTTP 200 stream whose error frame follows a role chunk (carrying ``usage`` when given)."""
    first = chunk({"role": "assistant"}, **({"usage": usage} if usage else {}))
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(first, error, done=False))


class _Sent(list):
    """The JSON bodies a peer received, with the URL each one reached."""

    def __init__(self):
        super().__init__()
        self.urls = []


def _refusal(message, status=400):
    return httpx.Response(status, json={"error": {"message": message, "type": "invalid_request_error"}})


def _answer(payload, script):
    step = script.pop(0) if script else None
    if isinstance(step, httpx.Response):
        return step
    if payload.get("stream"):
        wire = sse(chunk({"role": "assistant", "content": "done"}, "stop", usage=completion()["usage"]))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=wire)
    return httpx.Response(200, json=completion())


@pytest.fixture
def route(monkeypatch, install_http):
    """One provider route whose HTTP peer records each JSON body it receives. Every client reaches that peer;
    the private gateway's own service reads (the check before each send) find no program and are not bodies."""
    opened = []

    def make(provider, *, asynchronous=False, no_proxy=False, script=None):
        model, env = ROUTES[provider]
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        client, sent, script = LLMClient(), _Sent(), list(script or [])

        def respond(request):
            if not request.url.path.endswith("/chat/completions"):
                return httpx.Response(404, json={"detail": "Not Found"})
            payload = json.loads(request.content)
            sent.append(payload)
            sent.urls.append(str(request.url))
            return _answer(payload, script)

        transport = httpx.MockTransport(install_http(respond))
        http = (httpx.AsyncClient if asynchronous else httpx.Client)(transport=transport)
        remote = (openai.AsyncOpenAI if asynchronous else openai.OpenAI)(
            api_key="fixture-not-live", base_url="https://route.invalid/v1", max_retries=0, http_client=http)
        opened.append(remote)
        if no_proxy:
            name = "_make_no_proxy_async_client" if asynchronous else "_make_no_proxy_client"
            monkeypatch.setattr(client, name, lambda *_a, **_kw: (remote, http))
        else:
            monkeypatch.setattr(client, "_get_remote_client", lambda *_a, **_kw: remote)
            monkeypatch.setattr(client, "_get_async_remote_client", lambda *_a, **_kw: remote)
        return client, model, sent

    yield make
    for remote in opened:
        if isinstance(remote, openai.AsyncOpenAI):
            asyncio.run(remote.close())
        else:
            remote.close()


def _chat(client, model, effort, *, asynchronous=False, **kwargs):
    call = dict(messages=list(MESSAGES), model=model, reasoning_effort=effort, max_tokens=64, **kwargs)
    return asyncio.run(client.chat_async(**call)) if asynchronous else client.chat(**call)


@pytest.mark.parametrize("provider", sorted(ROUTES))
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("delivery", ["json", "stream", "no_proxy"])
def test_the_standard_field_reaches_the_wire_on_every_compatible_route(
        isolated, route, provider, asynchronous, delivery):
    client, model, sent = route(provider, asynchronous=asynchronous, no_proxy=delivery == "no_proxy")
    msg, usage = _chat(client, model, "xhigh", asynchronous=asynchronous,
                       stream=delivery == "stream", no_proxy=delivery == "no_proxy")
    assert msg["content"] == "done"
    assert len(sent) == 1 and sent[0]["reasoning_effort"] == "xhigh"
    assert bool(sent[0].get("stream")) is (delivery == "stream")
    # Requested and sent are host facts; what the provider applied stays unknown.
    assert usage["effort"] == {
        "requested": "xhigh", "sent": {"reasoning_effort": "xhigh"}, "sent_state": "explicit",
        "sent_source": "host_candidate", "reported": None, "report_source": None,
    }


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_refusal_naming_the_field_adapts_only_that_route(isolated, route, asynchronous):
    refused = httpx.Response(400, json=UNSUPPORTED_FIELD)
    client, model, sent = route("cloudru", asynchronous=asynchronous, script=[refused])
    msg, usage = _chat(client, model, "high", asynchronous=asynchronous)
    assert msg["content"] == "done"
    assert [("reasoning_effort" in body) for body in sent] == [True, False]
    assert usage["effort"]["requested"] == "high"
    assert usage["effort"]["sent"] == {} and usage["effort"]["sent_state"] == "omitted"
    assert usage["effort"]["reported"] is None
    # Another route keeps its own evidence: one endpoint's refusal is not a global "no".
    other, other_model, other_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(other, other_model, "high", asynchronous=asynchronous)
    assert other_sent[0]["reasoning_effort"] == "high"


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_nonspecific_400_neither_drops_effort_nor_resends(isolated, route, asynchronous):
    client, model, sent = route("minimax", asynchronous=asynchronous,
                                script=[httpx.Response(400, json=NONSPECIFIC)])
    with pytest.raises(Exception):
        _chat(client, model, "high", asynchronous=asynchronous)
    assert len(sent) == 1 and sent[0]["reasoning_effort"] == "high"
    retry_client, _model, retry_sent = route("minimax", asynchronous=asynchronous)
    _chat(retry_client, model, "high", asynchronous=asynchronous)
    assert retry_sent[0]["reasoning_effort"] == "high"  # nothing was learned from it


@pytest.mark.parametrize(("stream", "asynchronous"), [
    pytest.param(False, False, id='json-sync'),
    pytest.param(True, False, id='stream-sync'),
    pytest.param(True, True, id='stream-async'),
])
def test_a_model_without_thinking_is_resent_without_the_field_and_that_route_remembers(
        isolated, route, asynchronous, stream):
    client, model, sent = route("ollama", asynchronous=asynchronous, script=[httpx.Response(400, json=NO_THINKING)])
    msg, usage = _chat(client, model, "medium", asynchronous=asynchronous, stream=stream)
    assert msg["content"] == "done"
    assert [("reasoning_effort" in body) for body in sent] == [True, False]
    assert usage["effort"]["requested"] == "medium" and usage["effort"]["sent_state"] == "omitted"
    # Only that success taught the exact route: its next call starts without the field ...
    again, _model, again_sent = route("ollama", asynchronous=asynchronous)
    _chat(again, model, "medium", asynchronous=asynchronous, stream=stream)
    assert len(again_sent) == 1 and "reasoning_effort" not in again_sent[0]
    # ... while another model on the same server keeps the owner's effort.
    other, other_model, other_sent = route("ollama-thinking", asynchronous=asynchronous)
    _chat(other, other_model, "medium", asynchronous=asynchronous, stream=stream)
    assert other_sent[0]["reasoning_effort"] == "medium"


def test_the_learned_omission_expires_with_its_evidence(isolated, route, monkeypatch):
    import datetime

    from ouroboros import request_wire_contract as wire

    client, model, _sent = route("ollama", script=[httpx.Response(400, json=NO_THINKING)])
    _chat(client, model, "medium")
    later = wire.utc_now() + datetime.timedelta(seconds=wire.REQUEST_WIRE_TTL_SEC + 60)
    monkeypatch.setattr(wire, "utc_now", lambda: later)
    again, _model, again_sent = route("ollama")
    _chat(again, model, "medium")
    assert again_sent[0]["reasoning_effort"] == "medium"


def test_a_fallback_that_does_not_succeed_teaches_nothing(isolated, route):
    client, model, sent = route("ollama", script=[httpx.Response(400, json=NO_THINKING),
                                                  httpx.Response(400, json=NONSPECIFIC)])
    with pytest.raises(Exception):
        _chat(client, model, "medium")
    assert [("reasoning_effort" in body) for body in sent] == [True, False]
    again, _model, again_sent = route("ollama")
    _chat(again, model, "medium")
    assert again_sent[0]["reasoning_effort"] == "medium"


@pytest.mark.parametrize("refusal", [
    _refusal("thinking budget exceeds max_tokens"),  # names thinking, refuses no capability
    _refusal('"llama3.2:latest" does not support tools'),  # refuses another capability
    _refusal('"llama3.2:latest" does not support thinking', status=403),  # not a compatibility status
], ids=["thinking_wording", "other_capability", "non_compatibility_status"])
def test_thinking_wording_alone_adapts_nothing(isolated, route, refusal):
    client, model, sent = route("ollama", script=[refusal])
    with pytest.raises(Exception):
        _chat(client, model, "medium")
    assert len(sent) == 1 and sent[0]["reasoning_effort"] == "medium"


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("message", [TEMPLATE_REFUSAL.replace("glm-5", "<model>"), VLLM_014_REFUSAL],
                         ids=["issue-5765", "vllm-0.14"])
def test_a_listed_effort_refusal_resends_low_to_the_same_model_and_that_value_remembers(
        isolated, route, asynchronous, stream, message):
    """#5765: the refusal lists what the template accepts, so the same model at the same URL gets an explicit
    lower tier; after that success only this route's medium starts there."""
    client, model, sent = route("openai-compatible", asynchronous=asynchronous,
                                script=[_template_refusal(message)])
    msg, usage = _chat(client, model, "medium", asynchronous=asynchronous, stream=stream)
    assert msg["content"] == "done"
    assert [body["reasoning_effort"] for body in sent] == ["medium", "low"]
    assert len({body["model"] for body in sent}) == 1 and len(set(sent.urls)) == 1
    assert usage["effort"]["requested"] == "medium" and usage["effort"]["sent"] == {"reasoning_effort": "low"}
    again, _model, again_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(again, model, "medium", asynchronous=asynchronous, stream=stream)
    assert [body["reasoning_effort"] for body in again_sent] == ["low"]
    # The lesson is about medium on this route: another tier and another route keep what the owner asked.
    higher, _model, higher_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(higher, model, "high", asynchronous=asynchronous, stream=stream)
    assert [body["reasoning_effort"] for body in higher_sent] == ["high"]
    other, other_model, other_sent = route("cloudru", asynchronous=asynchronous)
    _chat(other, other_model, "medium", asynchronous=asynchronous, stream=stream)
    assert [body["reasoning_effort"] for body in other_sent] == ["medium"]


@pytest.mark.parametrize("second", [
    pytest.param(lambda: httpx.Response(400, json=NONSPECIFIC), id="refused-again"),
    pytest.param(lambda: httpx.Response(200, json=completion(choices=[{
        "index": 0, "message": {"role": "assistant", "content": "partial"}, "finish_reason": "error"}])),
        id="failed-finish"),
    pytest.param(lambda: httpx.Response(200, json=completion(choices=[{
        "index": 0, "message": {"role": "assistant", "content": None}, "finish_reason": "stop"}])), id="empty-reply"),
])
@pytest.mark.parametrize("first", [TEMPLATE_REFUSAL, ONE_OF_REFUSAL], ids=["template", "one-of"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_lower_tier_that_does_not_succeed_teaches_nothing(isolated, route, asynchronous, first, second):
    client, model, sent = route("openai-compatible", asynchronous=asynchronous,
                                script=[_template_refusal(first), second()])
    try:
        _chat(client, model, "medium", asynchronous=asynchronous)
    except Exception:
        pass
    assert [body["reasoning_effort"] for body in sent] == ["medium", "low"]
    again, _model, again_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(again, model, "medium", asynchronous=asynchronous)
    assert [body["reasoning_effort"] for body in again_sent] == ["medium"]


@pytest.mark.parametrize("refusal", [
    pytest.param(lambda: _template_refusal('unsupported glm-5 reasoning_effort "medium"; expected string'), id="type"),
    pytest.param(lambda: _template_refusal("unsupported reasoning_effort; expected string"), id="type-unquoted"),
    pytest.param(lambda: _template_refusal(TEMPLATE_REFUSAL.replace("or off", "or high throughput") + " None"),
                 id="partial-list"),
    pytest.param(lambda: _template_refusal(TEMPLATE_REFUSAL.replace('"medium"', '"high"')), id="another-value"),
    pytest.param(lambda: _template_refusal(TEMPLATE_REFUSAL + "; expected one of low, high"), id="second-enum"),
    pytest.param(lambda: httpx.Response(400, json={"error": {"message": TEMPLATE_REFUSAL, "type": "BadRequestError",
                                                             "code": 400, "allowed_values": ["high", "xhigh"]}}),
                 id="typed-list-conflicts"),
    pytest.param(lambda: httpx.Response(400, json={"error": {"message": ONE_OF_REFUSAL, "code": 429}}),
                 id="explicit-enum-status-conflict"),
    pytest.param(lambda: httpx.Response(400, json={"error": {"message": TEMPLATE_REFUSAL, "type": "authentication_error",
                                                     "param": None, "code": 400}}), id="typed-auth"),
    pytest.param(lambda: httpx.Response(400, json={"error": {"message": ONE_OF_REFUSAL, "type": "authentication_error",
                                                             "param": None, "code": 400}}), id="one-of-typed-auth"),
    pytest.param(lambda: httpx.Response(400, json={"error": {"message": ONE_OF_REFUSAL, "type": "invalid_request_error",
                                                             "code": "invalid_api_key"}}), id="one-of-typed-key"),
    pytest.param(lambda: _template_refusal(usage={"prompt_tokens": 9, "completion_tokens": 4}), id="carries-work"),
    pytest.param(lambda: _template_refusal(ONE_OF_REFUSAL, usage={"prompt_tokens": 9, "completion_tokens": 4}),
                 id="one-of-carries-work"),
    pytest.param(lambda: httpx.Response(200, json={"error": {"message": ONE_OF_REFUSAL, "code": 400}, "choices": [],
                                                   "usage": {"prompt_tokens": 9, "completion_tokens": 4}}),
                 id="one-of-returned-with-work"),
    pytest.param(lambda: httpx.Response(200, json={"error": {"message": TEMPLATE_REFUSAL, "type": "BadRequestError",
                                                     "code": 400}, "choices": [],
                                           "usage": {"prompt_tokens": 9, "completion_tokens": 4}}),
                 id="returned-with-work"),
    # The doubled statement reads once, nothing else does; every stated status, list and code must agree.
    pytest.param(lambda: _template_refusal(TEMPLATE_REFUSAL + " " + TEMPLATE_REFUSAL.replace('"medium"', '"high"')),
                 id="doubled-contradicts"),
    pytest.param(lambda: _template_refusal(VLLM_014_REFUSAL + " " + TEMPLATE_REFUSAL), id="tripled"),
    pytest.param(lambda: _template_refusal(TEMPLATE_REFUSAL.replace(", or off", ", or")), id="clipped-list"),
    pytest.param(lambda: _template_refusal(TEMPLATE_REFUSAL + ", None"), id="comma-none"),
    pytest.param(lambda: _refusal_with(status_code=503), id="inner-503"),
    pytest.param(lambda: _refusal_with(ONE_OF_REFUSAL, status_code=503), id="one-of-inner-503"),
    pytest.param(lambda: _refusal_with(allowed_values=None, enum=["high", "xhigh"]), id="null-list-beside-enum"),
    pytest.param(lambda: _template_refusal('unsupported glm-5 reasoning_effort "off"; expected one of low, high'),
                 id="quoted-off-echo"),
    pytest.param(lambda: _refusal_with(type="insufficient_credits"), id="credits"),
    pytest.param(lambda: _refusal_with(ONE_OF_REFUSAL, metadata={"error_type": "rate_limit"}), id="metadata-error-type"),
    pytest.param(lambda: _refusal_with(metadata={"raw": json.dumps({"usage": {"prompt_tokens": 9, "completion_tokens": 4},
                                                                     "provider": "upstream"})}), id="forwarded-json-work"),
    pytest.param(lambda: _refusal_with(metadata={"raw": "data: " + json.dumps(
        {"choices": [{"index": 0, "delta": {"content": "partial"}}]}) + "\n\n"}), id="forwarded-sse-work"),
    pytest.param(lambda: _refusal_with("max_tokens: expected one of low, high", param="reasoning_effort"),
                 id="another-fields-list"),
    pytest.param(lambda: _template_refusal(usage={"prompt_tokens": 9, "completion_tokens": 0, "cost": 0.01}),
                 id="billed-prompt"),
    # A declared list owns the values; a typed key code reads at any status; usage details and quoted frames count.
    pytest.param(lambda: httpx.Response(400, json={"error": {
        "message": "reasoning_effort: expected one of low, medium", "param": "reasoning_effort",
        "allowed_values": None, "enum": ["high", "xhigh"], "code": 400}}), id="typed-enum-against-listed-words"),
    pytest.param(lambda: httpx.Response(422, json={"error": {"message": ONE_OF_REFUSAL, "type": "invalid_request_error",
                                                             "code": "invalid_api_key"}}), id="422-typed-key"),
    pytest.param(lambda: _template_refusal(usage={"prompt_tokens": 9, "completion_tokens": 0,
                                                  "completion_tokens_details": {"accepted_prediction_tokens": 3}}),
                 id="prediction-detail"),
    pytest.param(lambda: _refusal_with(metadata={"raw": json.dumps({"error": {"message": "slow down", "code": 429}})}),
                 id="quoted-upstream-429"),
    pytest.param(lambda: _refusal_with(metadata={"raw": "event: content_block_delta\ndata: " + json.dumps(
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}) + "\n\n"}),
        id="quoted-native-text-delta"),
])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_unread_foreign_or_worked_refusal_sends_once_and_teaches_nothing(isolated, route, asynchronous, refusal):
    client, model, sent = route("openai-compatible", asynchronous=asynchronous, script=[refusal()])
    try:  # a returned error body is the caller's to surface; what matters here is the one send
        _chat(client, model, "medium", asynchronous=asynchronous)
    except Exception:
        pass
    assert [body["reasoning_effort"] for body in sent] == ["medium"]
    again, _model, again_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(again, model, "medium", asynchronous=asynchronous)
    assert [body["reasoning_effort"] for body in again_sent] == ["medium"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_returned_listed_refusal_without_work_resends_low(isolated, route, asynchronous):
    returned = httpx.Response(200, json={"error": {"message": TEMPLATE_REFUSAL, "type": "BadRequestError",
                                                   "code": 400}, "choices": [], "usage": {}})
    client, model, sent = route("openai-compatible", asynchronous=asynchronous, script=[returned])
    msg, _usage = _chat(client, model, "medium", asynchronous=asynchronous)
    assert msg["content"] == "done"
    assert [body["reasoning_effort"] for body in sent] == ["medium", "low"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("message", [TEMPLATE_REFUSAL.replace('"medium"', '"none"'), ONE_OF_REFUSAL],
                         ids=["template", "one-of"])
def test_a_disabled_request_beside_an_offered_off_stays_disabled(isolated, route, asynchronous, message):
    refusal = _template_refusal(message)
    client, model, sent = route("openai-compatible", asynchronous=asynchronous, script=[refusal])
    with pytest.raises(Exception):
        _chat(client, model, "none", asynchronous=asynchronous)
    assert len(sent) == 1 and sent[0].get("reasoning_effort") in (None, "none")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("refusal", [
    pytest.param(lambda: httpx.Response(400, text=ONE_OF_REFUSAL), id="plain-text-one-of"),
    pytest.param(lambda: httpx.Response(400, text=VLLM_014_REFUSAL + "\n"), id="plain-text-vllm-0.14"),
    pytest.param(lambda: _template_refusal(usage={"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100}),
                 id="prompt-counted-alone"),
    pytest.param(lambda: _refusal_with(VLLM_014_REFUSAL, metadata={"raw": "upstream template refused",
                                                                   "provider_name": "vllm"}), id="labelled-words"),
    pytest.param(lambda: _template_refusal(VLLM_014_REFUSAL, provider="vllm"), id="provider-label"),
    pytest.param(lambda: _template_refusal(usage={"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100,
                                                  "cost": 0, "completion_tokens_details": {"reasoning_tokens": 0},
                                                  "cost_details": {"upstream_inference_completions_cost": 0}}),
                 id="zero-charge-prompt-alone"),
])
def test_a_clean_refusal_beside_who_answered_or_a_counted_prompt_resends_low(isolated, route, asynchronous, refusal):
    """Who answered, plain words and a prompt counted alone are no work: the same model at the same URL gets low."""
    client, model, sent = route("openai-compatible", asynchronous=asynchronous, script=[refusal()])
    msg, _usage = _chat(client, model, "medium", asynchronous=asynchronous)
    assert msg["content"] == "done"
    assert [body["reasoning_effort"] for body in sent] == ["medium", "low"] and len(set(sent.urls)) == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 9, "completion_tokens": 4, "cost": 0.02}],
                         ids=["clean-frame", "frame-after-work"])
def test_a_stream_error_frame_keeps_its_existing_single_send(isolated, route, asynchronous, usage):
    """A refusal as the stream's own error frame (HTTP 200, a numeric code, after a role chunk that may count work) is
    an interrupted stream to the planner (``stream_incomplete``), which resends no stream: one send, nothing learned,
    and the caller receives the provider's stream error with what its frames counted."""
    frame = _stream_frames({"error": {"message": VLLM_014_REFUSAL, "type": "BadRequestError", "code": 400}}, usage=usage)
    client, model, sent = route("openai-compatible", asynchronous=asynchronous, script=[frame])
    with pytest.raises(ProviderStreamError) as raised:
        _chat(client, model, "medium", asynchronous=asynchronous, stream=True)
    assert [body["reasoning_effort"] for body in sent] == ["medium"]
    if usage:  # the worked frame reached the error before any resend could be weighed
        counted = json.dumps([raised.value.stream_usage, list(raised.value.stream_prior_usage or ())], default=str)
        assert '"completion_tokens": 4' in counted
    again, _model, again_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(again, model, "medium", asynchronous=asynchronous, stream=True)
    assert [body["reasoning_effort"] for body in again_sent] == ["medium"]


LOW_REFUSAL = 'unsupported glm-5 reasoning_effort "low"; expected xhigh, high, or off'
LOW_ENUM = 'reasoning_effort: expected one of "xhigh"|"high"|"off"'
NOTE_TOOLS = [{"type": "function", "function": {"name": "note", "description": "Keep a note.", "parameters": {
    "type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"]}}}]
NOTE_CALL = {"id": "note-1", "type": "function", "function": {"name": "note", "arguments": '{"note": "x"}'}}


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("first", "second", "stream"), [
    pytest.param(TEMPLATE_REFUSAL, LOW_REFUSAL, False, id="bare-json"),
    pytest.param(TEMPLATE_REFUSAL, LOW_REFUSAL, True, id="bare-stream"),
    pytest.param(TEMPLATE_REFUSAL, LOW_ENUM, False, id="bare-then-enum"),
    pytest.param(ONE_OF_REFUSAL, LOW_REFUSAL, False, id="enum-then-bare"),
])
def test_a_chain_involving_the_bare_list_ends_on_the_second_effort_refusal(
        isolated, route, asynchronous, first, second, stream):
    client, model, sent = route("openai-compatible", asynchronous=asynchronous,
                                script=[_template_refusal(first), _template_refusal(second)])
    with pytest.raises(openai.BadRequestError):
        _chat(client, model, "medium", asynchronous=asynchronous, stream=stream)
    assert [body["reasoning_effort"] for body in sent] == ["medium", "low"]
    assert len({body["model"] for body in sent}) == 1 and len(set(sent.urls)) == 1
    again, _model, again_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(again, model, "medium", asynchronous=asynchronous, stream=stream)
    assert [body["reasoning_effort"] for body in again_sent] == ["medium"]


def test_two_explicit_enum_clauses_keep_their_existing_chain(isolated, route):
    client, model, sent = route("openai-compatible", script=[_template_refusal(ONE_OF_REFUSAL), _template_refusal(LOW_ENUM)])
    msg, _usage = _chat(client, model, "medium")
    assert msg["content"] == "done"
    assert [body["reasoning_effort"] for body in sent] == ["medium", "low", "high"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("finish", "calls", "later", "learned"), [
    pytest.param("tool_calls", [], "", False, id="callless-tool-finish"),
    pytest.param("tool_calls", [NOTE_CALL], "length", False, id="calls-then-later-limit"),
    pytest.param("stop", [], "length", True, id="callless-stop-then-later-limit"),
    pytest.param("tool_calls", [NOTE_CALL], "", True, id="whole-tool-round"),
])
def test_the_retried_tier_teaches_only_on_a_whole_reply(isolated, route, asynchronous, finish, calls, later, learned):
    choice = {"role": "assistant", "content": "Notes are ready.", "tool_calls": calls}
    if later:
        delta = dict(choice, tool_calls=[dict(call, index=i) for i, call in enumerate(calls)])
        reply = httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(
            chunk(delta, finish), chunk({}, later, usage=completion()["usage"])))
    else:
        reply = httpx.Response(200, json=completion(choices=[{"index": 0, "message": choice, "finish_reason": finish}]))
    client, model, sent = route("openai-compatible", asynchronous=asynchronous, script=[_template_refusal(), reply])
    msg, usage = _chat(client, model, "medium", asynchronous=asynchronous, stream=bool(later), tools=NOTE_TOOLS)
    assert msg["content"] == "Notes are ready." and bool(msg.get("tool_calls")) == bool(calls)
    assert [body["reasoning_effort"] for body in sent] == ["medium", "low"]
    assert usage["request_wire"] and usage["effort"]["sent"] == {"reasoning_effort": "low"}
    again, _model, again_sent = route("openai-compatible", asynchronous=asynchronous)
    _chat(again, model, "medium", asynchronous=asynchronous, stream=bool(later), tools=NOTE_TOOLS)
    assert [body["reasoning_effort"] for body in again_sent] == (["low"] if learned else ["medium"])
