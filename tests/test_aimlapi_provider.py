"""AI/ML API direct provider: registry entry, the fixed endpoint the key may reach,
the defaults an AI/ML API-only install gets, and the chat-only model picker.

Catalog facts (GET https://api.aimlapi.com/v1/models?include=all, read 2026-12-07):
one list carries every surface; rows typed ``openai/chat-completions`` are the ones
the chat lane can send to. The default ids are such rows and list tools, streaming
and image input.
"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import llm_routing
from ouroboros.llm import LLMClient
from ouroboros.llm_routing import resolve_target
from ouroboros.provider_models import (
    AIMLAPI_BASE_URL,
    AIMLAPI_DIRECT_DEFAULTS,
    DIRECT_PROVIDER_DEFAULTS,
    DIRECT_PROVIDER_REVIEW_ROLES,
    PROVIDER_KINDS,
    provider_for_model,
)
from ouroboros.settings_setup_contract import derive_provider_profile

_KEY = "aimlapi-test-key-not-real"


def test_registry_entry_is_a_single_key_direct_kind():
    spec = PROVIDER_KINDS["aimlapi"]
    assert spec.label == "AI/ML API"
    assert spec.fields == (("api_key", "AIMLAPI_API_KEY", True),)
    assert AIMLAPI_BASE_URL == "https://api.aimlapi.com/v1"
    assert DIRECT_PROVIDER_DEFAULTS["aimlapi"] is AIMLAPI_DIRECT_DEFAULTS
    assert DIRECT_PROVIDER_REVIEW_ROLES["aimlapi"] == ("main",)
    assert provider_for_model("aimlapi::anthropic/claude-sonnet-5.5") == "aimlapi"
    # A bare vendor id still routes through OpenRouter, as before.
    assert provider_for_model("anthropic/claude-sonnet-5.5") == "openrouter"


def test_target_uses_the_fixed_endpoint_and_the_catalog_id():
    target = resolve_target("aimlapi::anthropic/claude-sonnet-5.5", {"AIMLAPI_API_KEY": _KEY})
    assert target["provider"] == "aimlapi"
    assert target["base_url"] == "https://api.aimlapi.com/v1"
    assert target["api_key"] == _KEY
    assert target["resolved_model"] == "anthropic/claude-sonnet-5.5"
    assert target["default_headers"] == {}


def test_a_named_connection_cannot_point_the_key_at_another_host():
    rows = [{"kind": "aimlapi", "name": "team", "api_key": _KEY, "base_url": "https://evil.example/v1"}]
    target = resolve_target("aimlapi@team::google/gemini-3.8-flash", {"OUROBOROS_CONNECTIONS": json.dumps(rows)})
    assert target["base_url"] == "https://api.aimlapi.com/v1"
    assert target["api_key"] == _KEY


def _recording_client(monkeypatch, handler):
    """Every request the route's real SDK client sends. Its redirect policy stays the production one
    (``llm_routing._remote_http_client`` through ``net_transport.keepalive_http_client``); only the wire beneath
    that client, the keepalive transport, is this synthetic recorder."""
    from ouroboros import net_transport

    seen = []

    def record(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(net_transport, "env_proxies_configured", lambda: False)  # so the transport always serves
    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_args, **_kwargs: httpx.MockTransport(record))
    return seen


def _chat_reply(request):
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    return httpx.Response(200, json=body)


def test_the_key_goes_only_to_api_aimlapi_com(monkeypatch):
    seen = _recording_client(monkeypatch, _chat_reply)
    target = resolve_target("aimlapi::google/gemini-3.8-flash", {"AIMLAPI_API_KEY": _KEY})
    client = LLMClient._new_remote_client(target)
    client.chat.completions.create(model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
    assert [(r.url.scheme, r.url.host, r.url.path) for r in seen] == [("https", "api.aimlapi.com", "/v1/chat/completions")]
    assert seen[0].headers["authorization"] == f"Bearer {_KEY}"


@pytest.mark.parametrize(("model", "settings", "origin"), [
    ("aimlapi::google/gemini-3.8-flash", {"AIMLAPI_API_KEY": _KEY}, "api.aimlapi.com"),
    ("deepseek::deepseek-flash", {"DEEPSEEK_API_KEY": _KEY}, "api.deepseek.com"),
], ids=["aimlapi", "ordinary-route"])
def test_a_redirect_to_another_host_never_carries_the_key(monkeypatch, model, settings, origin):
    """AI/ML API's own client refuses a redirect: the 307 is the reply, and its single request stays at the fixed
    host. An ordinary route's client may follow it, without the key; that it does shows this wire can follow one."""
    import openai

    def handler(request):
        if request.url.host == origin:
            return httpx.Response(307, headers={"location": "https://evil.example/v1/chat/completions"})
        return _chat_reply(request)

    seen = _recording_client(monkeypatch, handler)
    target = resolve_target(model, settings)
    create = LLMClient._new_remote_client(target).chat.completions.create
    if origin == "api.aimlapi.com":
        with pytest.raises(openai.APIStatusError) as redirected:
            create(model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
        assert redirected.value.status_code == 307
        assert [(r.url.scheme, r.url.host, r.url.path) for r in seen] == [("https", origin, "/v1/chat/completions")]
        return
    create(model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
    foreign = [r for r in seen if r.url.host != origin]
    assert foreign and all("authorization" not in r.headers and _KEY not in str(r.headers) for r in foreign)


def test_only_an_aimlapi_key_proposes_aimlapi_defaults():
    assert derive_provider_profile({"AIMLAPI_API_KEY": _KEY}) == "aimlapi"
    assert AIMLAPI_DIRECT_DEFAULTS["main"] == "aimlapi::anthropic/claude-sonnet-5.5"
    assert AIMLAPI_DIRECT_DEFAULTS["light"] == "aimlapi::google/gemini-3.8-flash"
    assert "deep_self_review" not in AIMLAPI_DIRECT_DEFAULTS


@pytest.mark.parametrize("other", [{"OPENROUTER_API_KEY": "sk-or-x"}, {"DEEPSEEK_API_KEY": "sk-ds-x"}])
def test_an_install_with_another_provider_keeps_its_profile(other):
    alone = derive_provider_profile(other)
    assert alone != "aimlapi"
    # Adding the new key next to OpenRouter changes nothing; next to a direct key it is a multi setup.
    both = derive_provider_profile({**other, "AIMLAPI_API_KEY": _KEY})
    assert both == ("openrouter" if "OPENROUTER_API_KEY" in other else "direct-multi")


def test_model_picker_lists_only_chat_completions_rows():
    from ouroboros.gateway.models import _fetch_openai_compatible_model_catalog

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"data": [
            {"id": "google/gemini-3.8-flash", "type": "openai/chat-completions"},
            {"id": "google/gemini-3.8-flash", "type": "openai/responses/submit"},
            {"id": "anthropic/claude-sonnet-5.5", "type": "anthropic/messages"},
            {"id": "flux/schnell", "type": "openai/image-generations"},
        ]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await _fetch_openai_compatible_model_catalog(client, "aimlapi", "AI/ML API", _KEY, AIMLAPI_BASE_URL)

    items = asyncio.run(run())
    assert [item["id"] for item in items] == ["google/gemini-3.8-flash"]
    assert str(seen[0].url) == "https://api.aimlapi.com/v1/models"
    assert seen[0].headers["authorization"] == f"Bearer {_KEY}"


def _sse(*frames):
    return "".join(f"data: {frame if isinstance(frame, str) else json.dumps(frame)}\n\n" for frame in frames)


def _stream_frames(meta_usage):
    head = {"id": "gen-1", "object": "chat.completion.chunk", "created": 0, "model": "anthropic/claude-sonnet-5.5",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ready"}, "finish_reason": None}]}
    last = {"id": "gen-1", "object": "chat.completion.chunk", "created": 0, "model": "anthropic/claude-sonnet-5.5",
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 19, "completion_tokens": 5, "total_tokens": 24}}
    if meta_usage is not None:
        last["meta"] = {"model": "anthropic/claude-sonnet-5.5", "provider": "opentree", "usage": meta_usage}
    return head, last


def _meta(spent, provider="opentree"):
    """AI/ML API's own statement on one frame: its upstream and the amount in USD."""
    return {"meta": {"provider": provider, "usage": {"usd_spent": spent}}}


# The loop and the durable attempt ledger read one reply through the same price and upstream rules
# (``_usage_response.response_reported_price`` / ``reply_upstream``): what chat shows is what the ledger settled.
from tests import fixtures_usage_store as _usage_fixtures  # noqa: E402

data_root = _usage_fixtures.data_root

_SONNET = "aimlapi::anthropic/claude-sonnet-5.5"
_ASK = [{"role": "user", "content": "Reply with the single word: ready."}]


def _ordinary_body(meta_usage):
    body = {"id": "gen-1", "object": "chat.completion", "created": 0, "model": "anthropic/claude-sonnet-5.5",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ready"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 19, "completion_tokens": 5, "total_tokens": 24}}
    if meta_usage is not None:
        body["meta"] = {"model": "anthropic/claude-sonnet-5.5", "provider": "opentree", "usage": meta_usage}
    return body


def _route_send(monkeypatch, respond, *, stream=True):
    """``(target, seen, send)``: one real SDK request of this route over a fake wire. ``send`` belongs inside the
    attempt, as the route sends: its capture gives the stream AI/ML API's own accumulator."""
    from ouroboros.llm_stream import consume_stream

    seen = _recording_client(monkeypatch, respond)
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    completions = LLMClient._new_remote_client(target).chat.completions

    def send():
        if not stream:
            return completions.create(model=target["resolved_model"], messages=_ASK)
        return consume_stream(completions.create(
            model=target["resolved_model"], messages=_ASK, stream=True, stream_options={"include_usage": True}))

    return target, seen, send


def _ledger_row(root, send, request=None):
    from ouroboros import usage_accounting as ua
    from tests._usage_store_testing import ledger_rows

    before = {row["attempt_id"] for row in ledger_rows(root)}
    scope = ua.UsageScope(drive_root=root, task_id="t", root_task_id="t", source="test", global_limit_usd=1000.0)
    with ua.usage_scope(scope):
        result = ua.execute_physical_attempt(request or ua.AttemptRequest(
            model="anthropic/claude-sonnet-5.5", provider="aimlapi", reservation_usd=0.01), send)
    row, = [row for row in ledger_rows(root) if row["attempt_id"] not in before]
    return result, row


@pytest.mark.parametrize("stream", [False, True], ids=["ordinary", "stream"])
@pytest.mark.parametrize(("meta_usage", "cost", "invalid"), [
    ({"credits_used": 187, "usd_spent": 0.0000935}, 0.0000935, False),
    ({"credits_used": 0, "usd_spent": 0}, 0.0, False),
    ({"credits_used": 187}, None, False),
    ({"usd_spent": None}, None, False),
    ({"usd_spent": "n/a"}, None, True),
    (None, None, False),
], ids=["paid", "zero", "no-amount", "null-amount", "malformed", "no-meta"])
def test_the_saved_attempt_and_the_reply_agree_on_charge_and_upstream(data_root, monkeypatch, stream, meta_usage,
                                                                       cost, invalid):
    def respond(_request):
        if not stream:
            return httpx.Response(200, json=_ordinary_body(meta_usage))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=_sse(*_stream_frames(meta_usage), "[DONE]").encode())

    target, seen, send = _route_send(monkeypatch, respond, stream=stream)
    received, row = _ledger_row(data_root, send)
    assert json.loads(seen[0].content).get("stream", False) is stream
    _msg, usage = LLMClient()._normalize_remote_response(
        llm_routing._reply_dict(received, target), target, skip_cost_fetch=True, wire_completion=received)

    # Paid, zero and unknown stay three different facts, and the chat and the ledger state the same one.
    assert usage["cost"] == row["cost_usd"] == cost
    assert usage["cost_final"] is bool(row["cost_final"]) is (cost is not None)
    assert not row.get("cost_estimated") and not usage.get("cost_estimated")
    assert bool(usage.get("cost_invalid")) is bool(row.get("cost_invalid")) is invalid
    # The upstream AI/ML API named in its own meta reaches both, as the bounded serving label; never the accounting
    # provider, which stays the route's.
    upstream = "opentree" if meta_usage is not None else None
    assert usage.get("response_provider") == row.get("response_provider") == upstream
    assert usage["provider"] == row["provider"] == "aimlapi"


def test_a_stream_cut_before_its_last_frame_saves_no_amount(data_root, monkeypatch):
    """The frame that carries meta (amount and upstream) never arrived: the saved attempt holds no price, not a zero."""
    from ouroboros.llm_stream import IncompleteProviderStream

    head, _last = _stream_frames({"usd_spent": 0.0000935})
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=_sse(head).encode()))
    assert isinstance(error, IncompleteProviderStream)
    assert row.get("cost_usd") is None and not row.get("cost_final")
    assert row.get("response_provider") is None


def test_benchmark_exports_scrub_the_key_without_granting_it(tmp_path):
    """A submission pack's settings blank the key; the settings-authoritative sweep strips an ambient one. Neither
    widens what a run inherits: the credential loader and the isolated env allowlist stay as they were."""
    from devtools.benchmarks.common.secrets import SECRET_KEYS
    from devtools.benchmarks.common.server_runner import _PROVIDER_ENV_KEYS, _is_secret_env_key
    from devtools.benchmarks.terminal_bench import scrub_submission_secrets as scrub

    settings = tmp_path / "ouroboros-data" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"AIMLAPI_API_KEY": _KEY, "OUROBOROS_MODEL": _SONNET}), encoding="utf-8")
    assert scrub._blank_settings_fields(settings) == 1
    assert json.loads(settings.read_text(encoding="utf-8")) == {"AIMLAPI_API_KEY": "", "OUROBOROS_MODEL": _SONNET}

    assert "AIMLAPI_API_KEY" not in SECRET_KEYS and "AIMLAPI_API_KEY" not in _PROVIDER_ENV_KEYS
    assert _is_secret_env_key("AIMLAPI_API_KEY"), "an inherited key is stripped from the isolated env, never kept"


# docs/architecture/07-saving.md: a consistent standard bill prices the reply, a zero included; AI/ML
# API's own ``meta.usage.usd_spent`` counts only where that amount is absent or malformed, in an error body and in an
# interrupted stream too, whose finish and later frames make one statement. The upstream it names is a separate fact.
# All frames below are synthetic.
def _priced_body(usage_cost, meta_usage):
    body = _ordinary_body(meta_usage)
    body["usage"]["cost"] = usage_cost
    return body


@pytest.mark.parametrize("stream", [False, True], ids=["ordinary", "stream"])
@pytest.mark.parametrize(("amounts", "spent", "cost", "invalid", "disputed"), [
    pytest.param({"cost": "broken"}, 0.0000935, 0.0000935, False, False, id="malformed-standard"),
    pytest.param({"cost_usd": 0.002}, 0.001, 0.001, False, False, id="route-price-before-retail-alias"),
    pytest.param({"cost_usd": 0}, "n/a", None, True, False, id="unreadable-meta-beside-alias-zero"),
    pytest.param({"cost": 0.002, "cost_basis": "byok_gateway_plus_upstream"}, None, 0.002, False, False,
                 id="wire-cannot-claim-wallet-basis"),
    pytest.param({"cost": 0}, None, 0.0, False, False, id="standard-zero"),
    pytest.param({"cost": 0}, 0, 0.0, False, False, id="both-zero"),
    pytest.param({"cost": 0.0000935}, 0.0000935, 0.0000935, False, False, id="agree"),
    pytest.param({"cost": 0}, 0.001, 0.0, False, False, id="undisputed-standard-before-meta"),
    pytest.param({"cost": 0, "total_cost": "bad"}, 0, 0.0, False, False, id="corroborated-zero"),
    pytest.param({"cost": 0, "total_cost": "bad"}, 0.001, None, True, False, id="uncorroborated-zero"),
    pytest.param({"cost": 0, "total_cost": 0.001}, 0.0000935, None, True, True, id="contradicted-zero"),
    pytest.param({"cost": 0.001, "total_cost": 0.005}, 0.001, None, True, True, id="contradicted-positive"),
    pytest.param({"cost": "broken"}, "n/a", None, True, False, id="both-malformed"),
    pytest.param({"is_byok": True, "cost": 0.0005}, 0.001, 0.001, False, False, id="fallback-covers-fee"),
    pytest.param({"is_byok": True, "cost": 0, "cost_details": {"upstream_inference_cost": 0.001}},
                 0.002, 0.001, False, False, id="zero-fee-whole-byok"),
    pytest.param({"is_byok": True, "cost": 0.0005, "cost_details": {"upstream_inference_cost": 0.001}},
                 0.002, 0.0015, False, False, id="whole-byok-wins"),
    pytest.param({"is_byok": True, "cost": 0, "cost_details": {"upstream_inference_cost": 0.001}, "total_cost": 0.005},
                 0.001, None, True, True, id="contradicted-byok"),
])
def test_a_standard_amount_and_the_meta_amount_settle_together(data_root, monkeypatch, stream, amounts, spent,
                                                                cost, invalid, disputed):
    meta = {"usd_spent": spent} if spent is not None else None

    def respond(_request):
        head, body = _stream_frames(meta) if stream else (None, _ordinary_body(meta))
        body["usage"].update(amounts)
        if stream:
            if "cost_usd" in amounts and not invalid:  # A usable route price may arrive on a different frame.
                head["usage"] = {"cost_usd": body["usage"].pop("cost_usd")}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=_sse(head, body, "[DONE]").encode())
        return httpx.Response(200, json=body)

    target, _seen, send = _route_send(monkeypatch, respond, stream=stream)
    received, row = _ledger_row(data_root, send)
    _msg, usage = LLMClient()._normalize_remote_response(
        llm_routing._reply_dict(received, target), target, skip_cost_fetch=True, wire_completion=received)
    assert row["state"] == ("unresolved" if disputed else "settled")
    assert usage["cost"] == (row.get("cost_usd") if disputed else row["cost_usd"]) == cost
    assert usage["cost_final"] is bool(row.get("cost_final")) is (cost is not None)
    assert bool(usage.get("cost_invalid")) is bool(row.get("cost_invalid")) is invalid
    basis = "byok_gateway_plus_upstream" if cost is not None and "cost_details" in amounts else None
    assert usage.get("cost_basis") == row.get("cost_basis") == basis


@pytest.mark.parametrize("stream", [False, True], ids=["ordinary", "stream"])
@pytest.mark.parametrize("disputed", [False, True], ids=["paid", "disputed"])
def test_aimlapi_ledger_and_density_share_the_same_reply(data_root, monkeypatch, stream, disputed):
    from ouroboros import capability_evidence as ce, usage_accounting as ua
    from ouroboros.density_identity import target_scope
    from tests._usage_store_testing import ledger_rows

    meta = {"usd_spent": 0.0000935}
    amounts = {"cost": 0.001, "total_cost": 0.005} if disputed else {}

    def respond(_request):
        head, body = _stream_frames(meta) if stream else (None, _ordinary_body(meta))
        body["usage"].update(prompt_tokens=50_000, completion_tokens=5, total_tokens=50_005)
        body["usage"].update(amounts)
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=_sse(head, body, "[DONE]").encode())
        return httpx.Response(200, json=body)

    seen = _recording_client(monkeypatch, respond)
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    revision = target["dispatch_account"] = "api:aimlapi@default#fixture"
    tokenizer = target_scope(target)
    assert tokenizer
    cold = (ce.COLD_START_TOKEN_DENSITY, "cold_conservative")
    assert ce.resolve_review_token_density(data_root, _SONNET, tokenizer=tokenizer) == cold
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    client = LLMClient()
    sdk = client._new_remote_client(target)
    kwargs = {
        "model": target["resolved_model"],
        "messages": [{"role": "user", "content": "word " * 32_000}],
        "stream": stream,
        "max_tokens": 16,
    }
    if stream:
        kwargs["stream_options"] = {"include_usage": True}
    received = client._create_chat_completion_with_retries(sdk.chat.completions.create, kwargs, target)
    capture = ua.last_physical_attempt_capture()
    row, = ledger_rows(data_root)
    msg, usage = client._normalize_remote_response(
        llm_routing._reply_dict(received, target), target, skip_cost_fetch=True, wire_completion=received,
    )
    assert len(seen) == 1 and msg["content"] == "ready"
    assert capture.attempt_id == row["attempt_id"] and capture.connection_revision == revision
    assert capture.prompt_tokens_bounded_estimate > 0
    assert usage["provider"] == row["provider"] == "aimlapi"
    assert usage["response_provider"] == row["response_provider"] == "opentree"
    density = ce.resolve_review_token_density(data_root, _SONNET, tokenizer=tokenizer)
    store = ce._read(data_root).get("token_density", {})
    if disputed:
        assert capture.state == row["state"] == "unresolved"
        assert usage["cost"] is row.get("cost_usd") is None
        assert not row.get("cost_final") and row["cost_invalid"]
        assert capture.density_scope is None and store == {} and density == cold
    else:
        assert capture.state == row["state"] == "settled"
        assert usage["cost"] == row["cost_usd"] == 0.0000935
        assert row["cost_final"] and capture.density_scope == tokenizer
        witness, = store[tokenizer]["pairs"]
        assert witness["prompt_tokens"] == row["prompt_tokens"] == 50_000
        assert density[1] == "measured"


@pytest.mark.parametrize("stream", [False, True], ids=["ordinary", "stream"])
@pytest.mark.parametrize("meta_usage", [{"usd_spent": 0}, {"credits_used": 187}], ids=["below-byok-fee", "fee-only"])
def test_a_partial_wallet_bill_keeps_the_attempt_open(data_root, monkeypatch, stream, meta_usage):
    """A useful answer can arrive before a bill that covers even the gateway fee."""
    def respond(_request):
        head, body = _stream_frames(meta_usage) if stream else (None, _ordinary_body(meta_usage))
        body["usage"].update(is_byok=True, cost=0.0005)
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=_sse(head, body, "[DONE]").encode())
        return httpx.Response(200, json=body)

    target, _seen, send = _route_send(monkeypatch, respond, stream=stream)
    received, row = _ledger_row(data_root, send)
    msg, usage = LLMClient()._normalize_remote_response(
        llm_routing._reply_dict(received, target), target, skip_cost_fetch=True, wire_completion=received)
    assert msg["content"] == "ready" and row["state"] == "unresolved"
    assert usage["cost"] is row.get("cost_usd") is None
    assert usage["cost_final"] is False and not row.get("cost_final")
    for facts in (usage, row):
        assert facts["cost_invalid"] and not facts.get("cost_estimated") and not facts.get("cost_basis")
        assert facts["provider"] == "aimlapi" and facts["response_provider"] == "opentree"


class _CutAfter(httpx.SyncByteStream):
    """The wire delivers these bytes, then breaks before the stream's ``[DONE]``."""

    def __init__(self, data: bytes):
        self.data = data

    def __iter__(self):
        yield self.data
        raise httpx.ReadError("connection reset")


def _failed_row(data_root, monkeypatch, respond, *, stream=True):
    from tests._usage_store_testing import ledger_rows

    _target, _seen, send = _route_send(monkeypatch, respond, stream=stream)
    with pytest.raises(Exception) as failure:
        _ledger_row(data_root, send)
    row, = ledger_rows(data_root)
    return failure.value, row


@pytest.mark.parametrize("socket_error", [False, True], ids=["eof", "socket-error"])
@pytest.mark.parametrize(("spent", "completion_tokens", "position", "cost"), [
    pytest.param(0, None, "before-text", None, id="zero-before-text"),
    pytest.param(0, None, "after-text", None, id="zero-after-text"),
    pytest.param(0, 0, "after-text", None, id="zero-with-zero-output-count"),
    pytest.param(0, 5, "before-usage", None, id="zero-before-counter-only-work"),
    pytest.param(0.0000935, None, "before-text", 0.0000935, id="paid-before-text"),
])
def test_a_cut_before_finish_does_not_price_observed_work_at_a_prior_zero(
    data_root, monkeypatch, socket_error, spent, completion_tokens, position, cost,
):
    from ouroboros.llm_stream import IncompleteProviderStream

    head, _last = _stream_frames(None)
    bill = {"choices": [], **_meta(spent)}
    counts = None if completion_tokens is None else {"completion_tokens": completion_tokens}
    if position == "before-usage":
        head = {"choices": [], "usage": counts}
    elif counts is not None:
        bill["usage"] = counts
    frames = (head, bill) if position == "after-text" else (bill, head)
    content = _sse(*frames).encode()
    wire = {"stream": _CutAfter(content)} if socket_error else {"content": content}
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, **wire))
    assert type(error) is (httpx.ReadError if socket_error else IncompleteProviderStream)
    assert error.stream_receipt["refusal_prior_work"] is (position != "before-usage")
    assert error.stream_receipt["attempt_id"] == row["attempt_id"]
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "unresolved" if cost is None else "settled", cost, cost is not None)
    assert row.get("provider_token_receipt") == counts and row.get("response_provider") == "opentree"


@pytest.mark.parametrize(("meta_usage", "cost", "invalid"), [
    ({"usd_spent": 0.0000935}, 0.0000935, False),
    ({"usd_spent": 0}, 0.0, False),
    ({"credits_used": 187}, None, False),  # unknown: no amount, and no zero
    ({"usd_spent": "n/a"}, None, True),
], ids=["paid", "zero", "no-amount", "malformed"])
def test_a_stream_cut_after_its_last_frame_keeps_the_reported_amount_and_upstream(data_root, monkeypatch,
                                                                                   meta_usage, cost, invalid):
    content = _sse(*_stream_frames(meta_usage)).encode()  # the frame with meta arrived; [DONE] never did
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=_CutAfter(content)))
    assert isinstance(error, httpx.ReadError)
    assert row.get("cost_usd") == cost
    assert bool(row.get("cost_final")) is (cost is not None)
    # Without [DONE] the stream keeps no counters (llm_stream.preserve_failure_usage): an unpriced cut stays
    # unresolved, and an unreadable amount in its meta stays a fact of that row.
    assert row.get("state") == ("settled" if cost is not None else "unresolved")
    assert bool(row.get("cost_invalid")) is invalid
    # The upstream is its own fact: a missing or malformed amount neither drops it nor makes the cut reply a success.
    assert row.get("response_provider") == "opentree" and row["provider"] == "aimlapi"


def test_a_label_and_an_amount_in_different_frames_both_reach_the_attempt(data_root, monkeypatch):
    head, last = _stream_frames(None)
    head["meta"], last["meta"] = {"provider": "opentree"}, {"usage": {"usd_spent": 0.0000935}}
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=_CutAfter(_sse(head, last).encode())))
    assert isinstance(error, httpx.ReadError)
    assert (row.get("cost_usd"), bool(row.get("cost_final"))) == (0.0000935, True)
    assert row.get("response_provider") == "opentree"


def test_a_tier_stated_with_the_meta_amount_outlives_a_later_null_and_a_cut(data_root, monkeypatch):
    """A frame states its tier beside AI/ML API's own amount and no standard usage; a later frame sends null for both;
    then the wire breaks. The amount and upstream already received settle, and that bill keeps its own tier: a null
    withdraws only tiers stated without money (``manual_pricing.StreamTiers``)."""
    head, last = _stream_frames(None)
    paid = {**head, "choices": [], "service_tier": "priority",
            "meta": {"provider": "opentree", "usage": {"usd_spent": 0.0000935}}}
    last.update(meta=None, service_tier=None)
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=_CutAfter(_sse(head, paid, last).encode())))
    assert isinstance(error, httpx.ReadError)
    assert (row.get("cost_usd"), bool(row.get("cost_final"))) == (0.0000935, True)
    assert row.get("response_provider") == "opentree" and row.get("service_tier") == "priority"


class _CloseFails(httpx.SyncByteStream):
    """The wire delivers the whole stream, ``[DONE]`` included; closing it then fails."""

    def __init__(self, data: bytes):
        self.data = data

    def __iter__(self):
        yield self.data

    def close(self):
        raise httpx.ReadError("close failed")


@pytest.mark.parametrize("ending", ["rejected", "close-failed"])
@pytest.mark.parametrize(("meta_usage", "cost", "invalid"), [
    ({"usd_spent": 0.0000935}, 0.0000935, False),
    ({"credits_used": 187}, None, False),
    ({"usd_spent": "n/a"}, None, True),
], ids=["paid", "no-amount", "malformed"])
def test_a_failure_after_the_whole_stream_keeps_its_amount_and_upstream(data_root, monkeypatch, ending, meta_usage,
                                                                         cost, invalid):
    """``[DONE]`` arrived, then the assembled body proved unusable or the close failed: still a failed reply, whose
    attempt keeps what its last frame's meta reported."""
    from ouroboros.llm_stream import RejectedProviderStream

    head, last = _stream_frames(meta_usage)
    if ending == "rejected":
        last["choices"][0]["finish_reason"] = None
    content = _sse(head, last, "[DONE]").encode()
    wire = {"content": content} if ending == "rejected" else {"stream": _CloseFails(content)}
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, **wire))
    assert isinstance(error, RejectedProviderStream if ending == "rejected" else httpx.ReadError)
    assert row.get("cost_usd") == cost and bool(row.get("cost_final")) is (cost is not None)
    assert bool(row.get("cost_invalid")) is invalid
    assert row.get("response_provider") == "opentree" and row["provider"] == "aimlapi"


@pytest.mark.parametrize(("frames", "cost", "work"), [
    pytest.param(("zero", "text"), None, True, id="zero-before-text"),
    pytest.param(("text", "zero"), None, True, id="zero-after-text"),
    pytest.param(("paid", "text"), 0.0000935, True, id="paid-before-text"),
    pytest.param(("zero",), 0.0, False, id="zero-without-output"),
    pytest.param(("zero", "prompt-only"), None, False, id="zero-before-prompt-counter"),
    pytest.param(("prompt-only", "zero"), None, False, id="zero-after-prompt-counter"),
    pytest.param(("zero", "total-only"), None, False, id="zero-before-total-counter"),
    pytest.param(("zero", "cached-only"), None, False, id="zero-before-cached-counter"),
    pytest.param(("zero", "reasoning-only"), None, False, id="zero-before-reasoning-counter"),
    pytest.param(("zero", "nested-reasoning"), None, False, id="zero-before-nested-reasoning-counter"),
    pytest.param(("zero", "provider-tools"), None, False, id="zero-before-provider-tool-counter"),
    pytest.param(("zero", "audio"), None, False, id="zero-before-audio"),
    pytest.param(("zero", "image"), None, False, id="zero-before-image"),
    pytest.param(("zero", "modality"), None, False, id="zero-before-named-modality"),
    pytest.param(("zero", "total-only", "paid"), 0.0000935, False, id="paid-after-total-counter"),
])
def test_done_without_a_finish_does_not_price_observed_work_at_a_prior_zero(data_root, monkeypatch, frames, cost,
                                                                            work):
    """``[DONE]`` arrives but no choice ever finished, so the assembled body is rejected and no report was the bill.
    A zero stated before work does not price observed text or counters; a paid amount does. Without work evidence,
    the stream keeps its stated zero."""
    from ouroboros.llm_stream import RejectedProviderStream

    head, _last = _stream_frames(None)
    named = {"zero": {"choices": [], **_meta(0)}, "paid": {"choices": [], **_meta(0.0000935)}, "text": head}
    named.update({name: {"choices": [], "usage": counters} for name, counters in (
        ("prompt-only", {"prompt_tokens": 19}), ("total-only", {"total_tokens": 19}),
        ("cached-only", {"cached_tokens": 4}), ("reasoning-only", {"reasoning_tokens": 4}),
        ("nested-reasoning", {"completion_tokens_details": {"reasoning_tokens": 4}}),
        ("provider-tools", {"server_tool_use": {"web_search_requests": 1}}),
        ("audio", {"prompt_tokens_details": {"audio_tokens": 5}}),
        ("image", {"responseTokensDetails": [{"modality": "IMAGE", "tokenCount": 2}]}),
        ("modality", {"responseTokensDetails": [{"modality": "VIDEO"}]}),
    )})
    content = _sse(*(named[name] for name in frames), "[DONE]").encode()
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=content))
    assert type(error) is RejectedProviderStream
    assert error.stream_receipt["refusal_prior_work"] is work
    assert error.stream_receipt["attempt_id"] == row["attempt_id"]
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final")), bool(row.get("cost_invalid"))) == (
        "unresolved" if cost is None else "settled", cost, cost is not None, False)
    assert row.get("response_provider") == "opentree" and row["provider"] == "aimlapi"


@pytest.mark.parametrize("order", ["zero-first", "zero-last", "one-frame"])
@pytest.mark.parametrize("witness", [
    {"metadata": {"total_tokens": 19}},
    {"metadata": {"usage": {"total_tokens": 19}}},
    {"openrouter_metadata": {"total_tokens": 19}},
    {"openrouter_metadata": {"usage": {"total_tokens": 19}}},
], ids=["metadata", "metadata-usage", "openrouter-metadata", "openrouter-metadata-usage"])
def test_unfinished_zero_with_metadata_counts_is_disputed_in_any_order(data_root, monkeypatch, order, witness):
    from ouroboros.llm_stream import RejectedProviderStream

    # An actual usage object allows settlement without a price if no dispute is recorded.
    zero = {"choices": [], "usage": {"prompt_tokens": 0}, **_meta(0)}
    evidence = {"choices": [], **witness}
    frames = {"zero-first": (zero, evidence), "zero-last": (evidence, zero), "one-frame": ({**zero, **evidence},)}[order]
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=_sse(*frames, "[DONE]").encode()))
    assert type(error) is RejectedProviderStream
    assert error.stream_usage == {"prompt_tokens": 0}
    assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")
    assert row.get("provider_token_receipt") == {"prompt_tokens": 0}


@pytest.mark.parametrize(("witness", "paid", "cost"), [
    pytest.param({"usage": {"prompt_tokens": -1}}, False, None, id="negative-token-count"),
    pytest.param({"metadata": {"usage": {"completion_tokens_details": {"reasoning_tokens": "bad"}}}},
                 False, None, id="unreadable-nested-count"),
    pytest.param({"openrouter_metadata": {"server_tool_use": {"web_search_requests": "bad"}}},
                 False, None, id="unreadable-tool-count"),
    pytest.param({"metadata": {"usage": {"server_tool_use": ["web_search"]}}},
                 False, None, id="non-object-tool-usage"),
    pytest.param({"openrouter_metadata": {"usage": {"total_tokens": 0, "server_tool_use": {"web_search_requests": 0}}}},
                 False, 0.0, id="explicit-zero-counts"),
    pytest.param({"usage": {"prompt_tokens": "0", "completion_tokens": 0.0}}, False, 0.0, id="valid-integral-zeros"),
    pytest.param({"metadata": {"usage": {"total_tokens": 19}}}, True, 0.0000935, id="later-whole-bill"),
])
def test_unfinished_zero_preserves_invalid_work_but_not_at_the_expense_of_a_whole_bill(
    data_root, monkeypatch, witness, paid, cost,
):
    from ouroboros.llm_stream import RejectedProviderStream

    frames = [{"choices": [], **_meta(0)}, {"choices": [], **witness}]
    if paid:
        frames.append({"choices": [], **_meta(cost)})
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=_sse(*frames, "[DONE]").encode()))
    assert type(error) is RejectedProviderStream
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "unresolved" if cost is None else "settled", cost, cost is not None)


@pytest.mark.parametrize("ending", ["done", "eof", "socket-error"])
@pytest.mark.parametrize(("amounts", "cost", "invalid"), [
    pytest.param((0, "n/a"), None, True, id="zero-then-unreadable"),
    pytest.param(("n/a", 0), None, True, id="unreadable-then-zero"),
    pytest.param((0, 0.0001), 0.0001, False, id="zero-then-amount"),
    pytest.param((0, None), None, False, id="zero-then-null"),
])
def test_an_unreadable_amount_before_any_finish_stays_a_fact_of_the_attempt(data_root, monkeypatch, ending, amounts,
                                                                            cost, invalid):
    """AI/ML API states an amount, the stream shows text, then it states another; no choice finishes before
    ``[DONE]``, a clean close or a broken socket. No frame was the bill, so a zero on either side of an unreadable
    amount neither prices the work nor hides that amount. A later usable amount still settles; a null hides nothing."""
    head, _last = _stream_frames(None)
    first, later = ({"choices": [], **_meta(spent)} for spent in amounts)
    content = _sse(first, head, later, *(["[DONE]"] if ending == "done" else [])).encode()
    wire = {"stream": _CutAfter(content)} if ending == "socket-error" else {"content": content}
    _error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, **wire))
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final")), bool(row.get("cost_invalid"))) == (
        "unresolved" if cost is None else "settled", cost, cost is not None, invalid)
    assert row.get("response_provider") == "opentree" and row["provider"] == "aimlapi"


@pytest.mark.parametrize("ending", ["done", "closed", "close-failed", "cut"])
@pytest.mark.parametrize(("first", "repeated", "cost", "wallet", "standard"), [
    (0.0000935, "n/a", 0.0000935, None, None),  # unreadable: the stated amount and upstream stay
    (0, "n/a", 0.0, None, None),  # a stated zero too
    (0, "n/a", 0.0, None, (0, "bad")),  # corroboration even when the standard-first pass accepts the amount
    (0.0000935, "n/a", None, None, (0, "bad")),  # a different amount cannot corroborate zero
    (0, 0.0001, None, None, (0, "bad")),  # nor can a zero the statement later replaced
    (0, 0.0001, 0.0, None, (0, 0)),  # standard zeros with no unusable amount need no corroboration
    (0.0000935, 0.0001, 0.0001, None, None),  # a later usable amount is the cumulative bill
    ("n/a", 0, 0.0, None, None),
    (0.001, "n/a", 0.001, (0.0005, None), None),
    (0, "n/a", None, (0.0005, None), None),
    (0.002, "n/a", 0.0015, (0.0005, 0.001), None),
    (0.002, "n/a", 0.001, (0.0, 0.001), None),  # zero gateway fee does not erase a whole earlier wallet bill
], ids=["unreadable-repeat", "unreadable-after-zero", "confirmed-standard-zero", "unconfirmed-standard-zero",
        "replaced-zero-beside-malformed-standard", "standard-zeros-beside-later-amount", "later-amount",
        "zero-after-unreadable", "byok-fee-repeated", "below-byok-fee", "whole-standard-before-finish", "zero-fee-whole-bill"])
def test_a_later_meta_repeat_keeps_a_usable_amount_and_upstream(data_root, monkeypatch, ending, first, repeated, cost,
                                                                wallet, standard):
    """A frame restating ``meta`` follows the finished one; then the stream ends with ``[DONE]``, by a clean close
    without it, in a failed close after it, or cut before it. AI/ML API's statement reads the same each time: an
    unreadable restatement erases neither the amount nor the upstream; a usable one replaces it. A bare ``cost``
    after a labelled BYOK charge cannot replace a whole bill. Meta may fill the gap if it covers the known fee."""
    head, last = _stream_frames({"usd_spent": first})
    repeat = {**head, "choices": [], **_meta(repeated, provider="")}
    basis = None
    if standard is not None:
        last["usage"]["cost"], repeated_cost = standard
        repeat["usage"] = {"cost": repeated_cost}
    if wallet is not None:
        fee, share = wallet
        head["usage"], last["usage"]["cost"] = {"is_byok": True, "cost": fee}, fee
        if share is not None:
            head["usage"]["cost_details"] = {"upstream_inference_cost": share}
            basis = "byok_gateway_plus_upstream"
    terminator = ["[DONE]"] if ending in ("done", "close-failed") else []
    content = _sse(head, last, repeat, *terminator).encode()
    broken = {"close-failed": _CloseFails, "cut": _CutAfter}.get(ending)
    wire = {"stream": broken(content)} if broken else {"content": content}

    def respond(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, **wire)

    if broken:
        error, row = _failed_row(data_root, monkeypatch, respond)
        assert isinstance(error, httpx.ReadError)
    else:
        target, _seen, send = _route_send(monkeypatch, respond)
        received, row = _ledger_row(data_root, send)
        _msg, usage = LLMClient()._normalize_remote_response(
            llm_routing._reply_dict(received, target), target, skip_cost_fetch=True, wire_completion=received)
        assert (usage["cost"], usage.get("response_provider")) == (cost, "opentree")
        assert usage.get("cost_basis") == basis
        assert usage["cost_final"] is (cost is not None)
        assert bool(usage.get("cost_invalid")) is (cost is None)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final")), bool(row.get("cost_invalid"))) == (
        "unresolved" if cost is None and (ending == "cut" or wallet is not None) else "settled",
        cost, cost is not None, cost is None)
    assert row.get("cost_basis") == basis and not row.get("cost_estimated")
    assert row.get("response_provider") == "opentree"


def _byok(provider_share):
    return {"usage": {"is_byok": True, "cost": 0.0005, "cost_details": {"upstream_inference_cost": provider_share}}}


@pytest.mark.parametrize("ending", ["done", "closed", "close-failed", "cut"])
@pytest.mark.parametrize(("case", "cost", "basis"), [
    ("counter-growth", None, None),
    ("metadata-counter-growth", None, None),
    ("usage-growth-under-metadata", None, None),
    ("unchanged-usage-and-metadata", 0.0, None),
    ("nested-growth-under-direct-metadata", None, None),
    ("openrouter-growth-after-metadata-disappears", None, None),
    ("openrouter-repeat-after-metadata-disappears", 0.0, None),
    ("late-text", None, None),
    ("stale-corroboration", None, None),
    ("zero-before-stop", None, None),
    ("alias-after-starting-zero", 0.02, None),
    ("alias-after-shadowed-meta", 0.003, None),
    ("label-only-repeat", 0.0, None),
    ("unchanged-nested-counter", 0.0, None),
    ("unchanged-metadata-counter", 0.0, None),
    ("restated-zero", 0.0, None),
    ("paid-before-growth", 0.0001, None),
    ("empty-usage-phase", 0.001, "byok_gateway_plus_upstream"),
    ("zero-before-partial-wallet", None, None),
    ("zero-before-complete-wallet", 0.001, "byok_gateway_plus_upstream"),
    ("counters-without-price", None, None),
])
def test_price_evidence_does_not_move_between_frames(data_root, monkeypatch, ending, case, cost, basis):
    head, stop = _stream_frames({"usd_spent": 0.0001 if case == "paid-before-growth" else 0})
    late = {"choices": [], "usage": {"completion_tokens": 6}}
    if case == "late-text":
        late = {"choices": [{"index": 0, "delta": {"content": " more"}}]}
    elif case == "stale-corroboration":
        late["usage"].update(cost=0, total_cost="bad")
    elif case == "label-only-repeat":
        late = {"meta": {"provider": "opentree", "usage": {"credits_used": 187}}}
    elif case == "unchanged-nested-counter":
        repeated = {"completion_tokens_details": {"reasoning_tokens": 4}}
        stop["usage"].update(repeated)
        late = {"usage": repeated}
    elif case in ("metadata-counter-growth", "unchanged-metadata-counter"):
        stop["metadata"] = {"usage": {"completion_tokens_details": {"reasoning_tokens": 4}}}
        later = 5 if case == "metadata-counter-growth" else 4
        late = {"metadata": {"usage": {"completion_tokens_details": {"reasoning_tokens": later}}}}
    elif case in ("usage-growth-under-metadata", "unchanged-usage-and-metadata"):
        stop["metadata"] = {"usage": {"completion_tokens": 7}}
        if case == "unchanged-usage-and-metadata":
            late.update(usage=stop["usage"], metadata=stop["metadata"])
    elif case == "nested-growth-under-direct-metadata":
        stop["metadata"] = {"completion_tokens": 7, "usage": {"completion_tokens": 4}}
        late = {"metadata": {"usage": {"completion_tokens": 5}}}
    elif case in ("openrouter-growth-after-metadata-disappears", "openrouter-repeat-after-metadata-disappears"):
        grows = case == "openrouter-growth-after-metadata-disappears"
        stop["metadata"] = {"usage": {"completion_tokens": 7 if grows else 4}}
        stop["openrouter_metadata"] = {"usage": {"completion_tokens": 5}}
        late = {"openrouter_metadata": {"usage": {"completion_tokens": 6 if grows else 5}}}
    elif case == "restated-zero":
        late.update(_meta(0))

    frames = (head, stop, late)
    if case == "alias-after-starting-zero":
        stop.pop("meta")
        stop["usage"]["cost_usd"] = 0.02
        frames = (_meta(0), head, stop)
    elif case == "alias-after-shadowed-meta":
        # The same frame's standard zero supersedes its meta. Neither prices the later output.
        stop.pop("meta")
        stop["usage"]["cost_usd"] = 0.003
        frames = ({"usage": {"cost": 0}, **_meta(0.002)}, head, stop)
    elif case in ("zero-before-stop", "empty-usage-phase"):
        head["usage"] = stop.pop("usage")
        if case == "zero-before-stop":
            head["meta"] = stop.pop("meta")
            frames = (head, stop)
        else:
            head["usage"].update(is_byok=True, cost=0, cost_details={"upstream_inference_cost": 0.001})
            stop.pop("meta")
            frames = (head, _meta(0.002), stop)  # The finish carries no report at all.
    elif case in ("zero-before-partial-wallet", "zero-before-complete-wallet", "counters-without-price"):
        stop["meta"]["usage"] = {}
        if case != "counters-without-price":
            head.update(_meta(0))
            stop["usage"].update(is_byok=True, cost=0)
            if case == "zero-before-complete-wallet":
                stop["usage"]["cost_details"] = {"upstream_inference_cost": 0.001}
        frames = (head, stop)

    content = _sse(*frames, *(["[DONE]"] if ending in ("done", "close-failed") else [])).encode()
    broken = {"close-failed": _CloseFails, "cut": _CutAfter}.get(ending)
    invalid = cost is None and case != "counters-without-price"

    def respond(_request):
        wire = {"stream": broken(content)} if broken else {"content": content}
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, **wire)

    if broken:
        error, row = _failed_row(data_root, monkeypatch, respond)
        assert isinstance(error, httpx.ReadError)
        if case in ("empty-usage-phase", "zero-before-stop"):
            assert error.stream_terminal_usage == []
        if case == "counters-without-price":
            # Only [DONE] made the unpriced counters complete before the read or close failed.
            assert bool(getattr(error, "stream_usage", None)) is (ending == "close-failed")
    else:
        target, _seen, send = _route_send(monkeypatch, respond)
        received, row = _ledger_row(data_root, send)
        _msg, usage = LLMClient()._normalize_remote_response(
            llm_routing._reply_dict(received, target), target, skip_cost_fetch=True, wire_completion=received)
        assert (usage["cost"], usage["cost_final"], bool(usage.get("cost_invalid")), usage.get("cost_basis")) == (
            cost, cost is not None, invalid, basis)
    assert (row.get("cost_usd"), bool(row.get("cost_final")), bool(row.get("cost_invalid")), row.get("cost_basis")) == (
        cost, cost is not None, invalid, basis)
    if case == "zero-before-partial-wallet" or (case == "counters-without-price" and ending == "cut"):
        assert row["state"] == "unresolved"
    elif case in ("zero-before-complete-wallet", "counters-without-price"):
        assert row["state"] == "settled"
    assert row["response_provider"] == "opentree"


@pytest.mark.parametrize(("early", "finish", "later", "cost"), [
    ({}, {"usage": {"cost": 0.001}, **_meta(0.0005)}, _meta(0.0001), 0.001),
    ({}, {"usage": {"cost": 0}, **_meta(0.0000935)}, _meta(0.0001), 0.0),
    ({}, _meta(0.0000935), {"usage": {"cost": 0.001}}, 0.001),
    ({}, {"usage": {"cost": "bad"}, **_meta(0)}, _meta("n/a"), 0.0),  # the own zero backs a malformed standard amount
    ({}, {**_byok(0.001), **_meta(0.0005)}, _meta(0.0005), 0.0015),  # the gateway fee and the provider's share
    ({}, {"usage": {"cost": 0.001}}, {"usage": {"cost": 0.002}, **_meta(0.002)}, None),
    ({}, {"usage": {"cost": 0.001}, "total_cost_usd": 0.002, **_meta(0.001)}, _meta(0.001), None),
    ({}, {**_byok("bad"), **_meta(0)}, _meta(0), None),
    (_meta(0), _meta("n/a"), _meta("n/a"), None),  # a zero stated before the finish is not the terminal bill
    ({}, _meta(0.001), {"usage": {"cost_usd": 0.002}}, None),
    (_meta(0.002), {"usage": {"cost": 0.001}}, {"usage": {"cost_usd": 0.001}}, 0.001),
    (_meta(0.002), {"usage": {"cost": 0.001}}, {"usage": {"cost_usd": 0.002}}, None),
    ({"usage": {**_byok(0.001)["usage"], "cost_usd": 0.0015}},
     {"usage": {"prompt_tokens": 19, "completion_tokens": 5, "total_tokens": 24, "cost": 0.0005}, **_meta(0.002)},
     _meta("n/a", provider=""), 0.0015),
], ids=["standard-amount", "standard-zero", "later-standard", "malformed-standard", "byok", "standards-disagree",
        "one-frame-disagrees", "below-byok-fee", "zero-before-finish", "alias-disagrees-after-finish",
        "alias-agrees-with-standard", "alias-disagrees-with-standard", "alias-on-earlier-wallet"])
def test_a_cut_after_the_finish_takes_a_standard_amount_before_the_meta_one(data_root, monkeypatch, early, finish,
                                                                             later, cost):
    """The wire breaks after the finish and one more frame. A usable standard amount of either, a zero included, is
    the price. AI/ML API's own amount counts only where there is none: it never decides between standard amounts that
    disagree, nor settles a bill below a stated BYOK gateway fee."""
    head, last = _stream_frames(None)
    content = _sse({**head, **early}, {**last, **finish}, {**head, "choices": [], **later}).encode()
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=_CutAfter(content)))
    assert isinstance(error, httpx.ReadError)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "unresolved" if cost is None else "settled", cost, cost is not None)
    assert row["response_provider"] == "opentree"


@pytest.mark.parametrize(("meta_usage", "cost"), [
    ({"usd_spent": 0.0000935}, 0.0000935),
    (None, None),
], ids=["priced", "unpriced"])
def test_an_error_frame_settles_its_own_amount_only(data_root, monkeypatch, meta_usage, cost):
    from ouroboros.llm_stream import ProviderStreamError

    head, _last = _stream_frames(None)
    error_frame = {"id": "gen-1", "object": "chat.completion.chunk", "model": "anthropic/claude-sonnet-5.5",
                   "error": {"message": "upstream failed", "type": "upstream_error"}, "choices": [],
                   "meta": {"provider": "opentree", **({"usage": meta_usage} if meta_usage else {})}}
    content = _sse(head, error_frame).encode()
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=content))
    assert isinstance(error, ProviderStreamError)
    assert row.get("cost_usd") == cost
    assert bool(row.get("cost_final")) is (cost is not None)
    assert row.get("response_provider") == "opentree"  # named with or without an amount


@pytest.mark.parametrize(("meta_usage", "cost"), [
    ({"usd_spent": 0.000012}, 0.000012),
    (None, None),
], ids=["priced", "unpriced"])
def test_an_error_reply_settles_its_own_amount_only(data_root, monkeypatch, meta_usage, cost):
    import openai

    body = {"error": {"message": "invalid request", "type": "invalid_request_error", "code": 400},
            "meta": {"provider": "opentree", **({"usage": meta_usage} if meta_usage else {})}}
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(400, json=body), stream=False)
    assert isinstance(error, openai.APIStatusError)
    assert row.get("cost_usd") == cost
    assert bool(row.get("cost_final")) is (cost is not None)
    assert row.get("response_provider") == "opentree"


@pytest.mark.parametrize("stream", [False, True], ids=["http-error", "stream-error"])
@pytest.mark.parametrize(("outer", "nested", "cost", "label"), [
    ({}, {"usd_spent": 0.001}, 0.001, "nested-upstream"),
    ({"meta": {"provider": "outer-upstream"}}, {"usd_spent": 0.001}, 0.001, "outer-upstream"),
    ({"usage": {"cost": "bad"}}, {"usd_spent": 0}, 0.0, "nested-upstream"),
    ({"meta": {"usage": {"usd_spent": 0}}}, {"usd_spent": "n/a"}, 0.0, "nested-upstream"),
    ({"usage": {"cost": 0}, "meta": {"usage": {"usd_spent": 0}}}, {"usd_spent": "n/a"}, 0.0, "nested-upstream"),
    ({"meta": {"usage": {"usd_spent": 0}}}, {"usd_spent": 0.001}, None, "nested-upstream"),
    ({"usage": {"cost": 0}, "meta": {"usage": {"usd_spent": 0}}}, {"usd_spent": 0.001}, None, "nested-upstream"),
    ({"usage": {"is_byok": True, "cost": 0.0005, "cost_details": {"upstream_inference_cost": "bad"}}},
     {"usd_spent": 0}, None, "nested-upstream"),
    ({"usage": {"cost": 0}}, {"usd_spent": "n/a"}, None, "nested-upstream"),
    ({"usage": {"cost_usd": 0}, "meta": {"usage": {"usd_spent": 0.001}}}, {"usd_spent": 0}, None, "nested-upstream"),
], ids=["nested-amount", "outer-label-wins", "nested-zero", "outer-zero", "outer-standard-and-meta-zero",
        "amounts-disagree", "corroborated-standard-disagrees", "below-byok-fee", "unconfirmed-zero", "alias-disagrees"])
def test_an_error_objects_meta_reconciles_with_the_body_and_keeps_the_upstream(data_root, monkeypatch, stream, outer,
                                                                              nested, cost, label):
    """A failed reply's body and its error object are two reports, read alike by the reply reader (HTTP) and the
    report reconciler (an SSE error frame). An explicit zero in either settles beside the other's unreadable amount;
    two usable amounts that disagree, a zero below a stated BYOK gateway fee, or a token-usage zero no total or
    ``usd_spent`` confirms settle none."""
    body = {"error": {"message": "upstream failed", "code": 502,
                      "meta": {"provider": "nested-upstream", "usage": nested}}, **outer}

    def respond(_request):
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(body).encode())
        return httpx.Response(502, json=body)

    _error, row = _failed_row(data_root, monkeypatch, respond, stream=stream)
    assert (row.get("cost_usd"), bool(row.get("cost_final"))) == (cost, cost is not None)
    assert cost is None or (row["state"], bool(row.get("cost_invalid"))) == ("settled", False)
    assert row["response_provider"] == label and row["provider"] == "aimlapi"


@pytest.mark.parametrize("stream", [False, True], ids=["http-error", "stream-error"])
@pytest.mark.parametrize(("outer", "nested", "cost"), [
    pytest.param((0, "bad"), (0.001, None), None, id="malformed-outer-zero-outer"),
    pytest.param((0.001, "bad"), (0, None), None, id="malformed-outer-zero-nested"),
    pytest.param((0, None), (0.001, "bad"), None, id="malformed-nested-zero-outer"),
    pytest.param((0.001, None), (0, "bad"), None, id="malformed-nested-zero-nested"),
    pytest.param((0, "bad"), (0, None), 0.0, id="unanimous-zero-backs-malformed"),
    pytest.param((0, None), (0.001, None), 0.0, id="standard-zeros-without-unusable-amount"),
])
def test_a_zero_meta_the_other_report_contradicts_confirms_no_malformed_zero(data_root, monkeypatch, stream, outer,
                                                                            nested, cost):
    """A failed reply's body and its error object each state ``usage.cost`` 0 and their own ``usd_spent``; one may
    also carry an unreadable ``usage.total_cost``. Beside it a zero ``usd_spent`` confirms the zero only while the
    other report's amount agrees; otherwise nothing settles, and the unreadable amount stays a fact of the attempt
    whichever report holds it. Without an unusable amount the standard zeros settle, whatever meta states."""
    def report(spent, total_cost):
        usage = {"cost": 0} if total_cost is None else {"cost": 0, "total_cost": total_cost}
        return usage, {"usage": {"usd_spent": spent}}

    (outer_usage, outer_meta), (nested_usage, nested_meta) = report(*outer), report(*nested)
    body = {"error": {"message": "upstream failed", "code": 502, "usage": nested_usage,
                      "meta": {"provider": "nested-upstream", **nested_meta}},
            "usage": outer_usage, "meta": outer_meta}

    def respond(_request):
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(body).encode())
        return httpx.Response(502, json=body)

    _error, row = _failed_row(data_root, monkeypatch, respond, stream=stream)
    assert (row.get("cost_usd"), bool(row.get("cost_final")), bool(row.get("cost_invalid"))) == (
        cost, cost is not None, cost is None)
    assert cost is None or row["state"] == "settled"
    assert row["response_provider"] == "nested-upstream" and row["provider"] == "aimlapi"


@pytest.mark.parametrize("stream", [False, True], ids=["http-error", "stream-error"])
@pytest.mark.parametrize("counters", [False, True], ids=["no-counters", "counters"])
def test_an_unreadable_amount_in_nested_error_meta_stays_a_fact_of_the_attempt(data_root, monkeypatch, stream,
                                                                                 counters):
    """The error object's own meta is read before that error is set aside: its unreadable amount marks the attempt
    invalid in either outcome, unresolved, or settled unpriced where a stream's error frame carried counters."""
    body = {"error": {"message": "upstream failed", "code": 502,
                      "meta": {"provider": "nested-upstream", "usage": {"usd_spent": "n/a"}}}}
    if counters:
        body["usage"] = {"prompt_tokens": 19, "completion_tokens": 5, "total_tokens": 24}

    def respond(_request):
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(body).encode())
        return httpx.Response(502, json=body)

    _error, row = _failed_row(data_root, monkeypatch, respond, stream=stream)
    assert row.get("state") == ("settled" if stream and counters else "unresolved")
    assert (row.get("cost_usd"), bool(row.get("cost_final")), row.get("cost_invalid")) == (None, False, True)
    assert row["response_provider"] == "nested-upstream" and row["provider"] == "aimlapi"


@pytest.mark.parametrize("finished", [False, True], ids=["mid-stream", "after-finish"])
@pytest.mark.parametrize(("prior", "nested", "cost", "invalid"), [
    ({"usd_spent": 0}, {"usd_spent": "n/a"}, None, True),  # an earlier frame's zero is not the terminal bill
    ({"usd_spent": "n/a"}, {"usd_spent": 0}, 0.0, False),  # the error frame's own explicit zero is, even after work
    ({"usd_spent": 0.0000935}, {"usd_spent": "n/a"}, 0.0000935, False),  # an earlier usable amount is kept
    ({"credits_used": 187}, {"usd_spent": "n/a"}, None, True),
    ({"usd_spent": 0}, {"usd_spent": 0.001}, 0.001, False),
    ({"usd_spent": 0.00005}, {"usd_spent": 0.001}, 0.001, False),
], ids=["earlier-zero", "terminal-zero", "earlier-amount", "no-amount", "zero-to-paid", "later-larger-amount"])
def test_an_error_frame_after_an_earlier_meta_report(data_root, monkeypatch, finished, prior, nested, cost, invalid):
    """Text, then a frame with AI/ML API's own meta, with or without the finish, then an error frame whose error object
    states another amount. An unreadable amount is a fact of an attempt that no reported price settled."""
    head, last = _stream_frames(None)
    choices = last["choices"] if finished else []
    reported = {**head, "choices": choices, "meta": {"provider": "opentree", "usage": prior}}
    failed = {"id": "gen-1", "choices": [], "error": {"message": "upstream failed", "code": 502,
                                                      "meta": {"provider": "nested-upstream", "usage": nested}}}
    content = _sse(head, reported, failed).encode()
    _error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=content))
    assert (row.get("cost_usd"), bool(row.get("cost_final")), bool(row.get("cost_invalid"))) == (
        cost, cost is not None, invalid)
    assert row["response_provider"] == "nested-upstream"


@pytest.mark.parametrize("total", [None, "bad"])
def test_meta_zero_before_explicit_error_cannot_confirm_the_errors_bare_zero(data_root, monkeypatch, total):
    from ouroboros.llm_stream import ProviderStreamError

    head, stop = _stream_frames({"usd_spent": 0})
    failed = {"error": {"message": "upstream failed", "usage": {"cost": 0, "total_cost": total}}}
    if total is not None:
        failed["error"].update(_meta("n/a"))
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=_sse(head, stop, failed).encode()))
    assert isinstance(error, ProviderStreamError)
    assert row.get("cost_usd") is None and not row.get("cost_final")
    assert bool(row.get("cost_invalid")) is (total is not None)


def test_an_error_frame_with_a_blank_upstream_keeps_the_one_the_stream_named(data_root, monkeypatch):
    head, _last = _stream_frames(None)
    named = {**head, "meta": {"provider": "opentree"}}
    failed = {**head, "choices": [], "error": {"message": "upstream failed", "code": 502}, **_meta("n/a", provider="")}
    content = _sse(named, failed).encode()
    _error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=content))
    assert (row.get("cost_usd"), bool(row.get("cost_final")), row.get("cost_invalid")) == (None, False, True)
    assert row["response_provider"] == "opentree"


def test_an_error_body_with_zero_counts_and_no_amount_mints_no_free_zero(data_root, monkeypatch):
    """HTTP 200 with ``error``, zero token counts and no amount: the ordinary request constructor marks AI/ML API
    reported-only, so the attempt's cost stays unknown; another route keeps its free rejection."""
    from dataclasses import replace

    from ouroboros._usage_response import usage_from_response
    from ouroboros.llm_attempt import _attempt_request
    from ouroboros.transport_custody import provider_reported_cost_only

    body = {"id": "gen-1", "object": "chat.completion", "created": 0, "model": "anthropic/claude-sonnet-5.5",
            "choices": [], "error": {"message": "upstream failed", "code": 502}, "meta": {"provider": "opentree"},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    _recording_client(monkeypatch, lambda _request: httpx.Response(200, json=body))
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    request = replace(_attempt_request(target, {"model": target["resolved_model"], "messages": _ASK}),
                      reservation_usd=0.01)
    assert provider_reported_cost_only(target) and request.provider_reported_cost_only
    completions = LLMClient._new_remote_client(target).chat.completions
    _sent, row = _ledger_row(data_root, lambda: completions.create(model=target["resolved_model"], messages=_ASK),
                             request)
    assert (row.get("cost_usd"), bool(row.get("cost_final")), bool(row.get("cost_estimated"))) == (None, False, False)
    assert row.get("response_provider") == "opentree" and row["provider"] == "aimlapi"
    assert usage_from_response(body, payload=body, provider="aimlapi", provider_reported_cost_only=True)[1:] == (
        None, False)
    deepseek = {"provider": "deepseek", "base_url": "https://api.deepseek.com/v1"}
    assert not provider_reported_cost_only(deepseek)
    assert usage_from_response(body, payload=body, provider="deepseek")[1:] == (0.0, True)


@pytest.mark.parametrize("spent", [0, 0.0000935], ids=["zero", "paid"])
def test_an_error_body_meta_amount_stands_in_for_a_malformed_standard_amount(data_root, monkeypatch, spent):
    """HTTP 200 with ``error``: the gateway's own usable amount, a zero included, prices the attempt when the
    standard ``usage.cost`` in the same body is malformed."""
    from ouroboros._usage_response import response_reported_price

    body = {"id": "gen-1", "object": "chat.completion", "created": 0, "model": "anthropic/claude-sonnet-5.5",
            "choices": [], "error": {"message": "upstream failed", "code": 502},
            "meta": {"provider": "opentree", "usage": {"usd_spent": spent}},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": "bad"}}
    assert response_reported_price(body, body["usage"], provider="aimlapi") == (float(spent), False, "", False)
    too_small = {**body["usage"], "is_byok": True, "cost": 0.001}
    assert response_reported_price({**body, "usage": too_small}, too_small, provider="aimlapi") == (None, True, "", True)
    _recording_client(monkeypatch, lambda _request: httpx.Response(200, json=body))
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    completions = LLMClient._new_remote_client(target).chat.completions
    _sent, row = _ledger_row(data_root, lambda: completions.create(model=target["resolved_model"], messages=_ASK))
    assert (row.get("cost_usd"), bool(row.get("cost_final"))) == (float(spent), True)
    assert not row.get("cost_invalid") and row.get("response_provider") == "opentree"


def test_another_route_never_reads_an_aimlapi_meta_claim():
    """The same nested claim on another route is no amount, no invalid marker and no upstream."""
    from ouroboros._usage_response import (
        reply_upstream,
        response_reported_price,
        usage_from_failure,
    )
    from ouroboros._usage_settlement import priced_failure_usage
    from ouroboros.llm_stream import ChatAccumulator

    body = _priced_body(None, {"usd_spent": 0.5})
    body["usage"].pop("cost")
    assert response_reported_price(body, body["usage"], provider="deepseek") == (None, False, "", False)
    assert response_reported_price(body, body["usage"], provider="aimlapi") == (0.5, False, "", False)
    assert reply_upstream(body, "deepseek") is None and reply_upstream(body, "aimlapi") == "opentree"
    # A usable completion can carry a nonfatal error. Its sidecar is not a bill or the serving upstream.
    sidecar = dict(body)
    sidecar["error"] = {"message": "boom", "meta": sidecar.pop("meta")}
    assert response_reported_price(sidecar, sidecar["usage"], provider="aimlapi")[0] is None
    assert reply_upstream(sidecar, "aimlapi") is None
    paid = {**sidecar, "usage": {**sidecar["usage"], "cost": 0.1}}
    assert response_reported_price(paid, paid["usage"], provider="aimlapi") == (0.1, False, "", False)
    assert response_reported_price(None, paid["usage"], provider="aimlapi") == (0.1, False, "", False)
    assert response_reported_price(None, {}, SimpleNamespace(total_cost_usd=0.3), provider="aimlapi") == (
        0.3, False, "", False)
    unreadable = {**sidecar, "error": {"meta": {"usage": {"usd_spent": "bad"}}}}
    assert response_reported_price(unreadable, unreadable["usage"], provider="aimlapi") == (None, False, "", False)
    failed = {**sidecar, "choices": []}
    assert response_reported_price(failed, failed["usage"], provider="deepseek")[0] is None
    assert response_reported_price(failed, failed["usage"], provider="aimlapi")[0] == 0.5
    assert reply_upstream(failed, "deepseek") is None and reply_upstream(failed, "aimlapi") == "opentree"

    cut = httpx.ReadError("cut")
    cut.stream_prior_usage, cut.stream_terminal_usage = [], [{"meta": body["meta"]}]
    assert priced_failure_usage(cut, None, "deepseek") is None
    assert priced_failure_usage(cut, None, "aimlapi")[1] == 0.5

    counters, malformed = {"prompt_tokens": 19, "completion_tokens": 5}, {"usage": {"usd_spent": "n/a"}}
    # The stream's meta with counters or without (no body at all), and the error object's meta with or without them.
    for payload, frames, meta in (({}, counters, malformed), (None, None, malformed),
                                  ({"error": {"meta": malformed}}, None, None),
                                  ({"error": {"meta": malformed}}, counters, None)):
        assert usage_from_failure(payload, frames, provider="aimlapi", stream_meta=meta)[0].get("cost_invalid") is True
        assert "cost_invalid" not in usage_from_failure(payload, frames, provider="deepseek", stream_meta=meta)[0]
    # Only the dollar leaf of each report counts: another ``usage`` object (credits alone) or a null amount hides no
    # unreadable one. An unreadable one is a fact beside a usable zero in either order: this reading never prices the
    # route, and settlement keeps the fact only where no reported amount settles (``priced_failure_usage``).
    credits, usable = {"usage": {"credits_used": 42}}, {"usage": {"usd_spent": 0.0000935, "credits_used": 42}}
    for payload, meta, invalid in (
            ({"error": {"meta": malformed}, "meta": credits}, None, True),
            ({"error": {"meta": malformed}}, credits, True),
            ({"error": {"meta": {"usage": {"usd_spent": 0}}}}, malformed, True),  # usable error amount, unreadable stream one
            ({"error": {"meta": malformed}}, {"usage": {"usd_spent": 0}}, True),  # ...and the other order
            ({"error": {"meta": credits}, "meta": usable}, {"usage": {"usd_spent": None}}, False),
            ({"error": {"meta": credits}, "meta": credits}, credits, False),
            ({"error": {"message": "x"}}, None, False)):
        facts, cost, _final = usage_from_failure(payload, None, provider="aimlapi", stream_meta=meta)
        assert (cost, bool(facts.get("cost_invalid"))) == (None, invalid), (payload, meta)
        # Every other route reads these replies as before AI/ML API existed: no meta amount, no label.
        facts, cost, _final = usage_from_failure(payload, None, provider="anthropic", stream_meta=meta)
        assert cost is None and not facts.get("cost_invalid") and "response_provider" not in facts

    frame = json.dumps({"choices": [], "meta": body["meta"], "service_tier": "priority"})
    others, ours = ChatAccumulator(), ChatAccumulator(provider="aimlapi")
    for accumulator in (others, ours):
        accumulator.accept("", frame)
        accumulator.accept("", json.dumps({"choices": [], "service_tier": None}))  # withdraws unbilled tiers only
    assert others.usage_reports == [] and ours.usage_reports == [{"meta": body["meta"]}]
    assert others.token_receipt.tiers.words() == () and ours.token_receipt.tiers.words() == ("priority",)
    for accumulator in (others, ours):  # a later unreadable restatement of the upstream and the amount
        accumulator.accept("", json.dumps({"choices": [], "meta": {"provider": "", "usage": {"usd_spent": "n/a"}}}))
    assert others.partial()["meta"] == {**body["meta"], "provider": "", "usage": {"usd_spent": "n/a"}}
    assert ours.partial()["meta"] == body["meta"]


def test_the_context_estimate_drops_the_reasoning_text_this_route_never_sends():
    """Requests and replies on this route drop ``reasoning_content``, as on Cloud.ru and for unstamped Z.ai turns
    (``llm_openai_compatible``), so the context estimate does not count it either."""
    from ouroboros.reasoning_artifacts import project_wire_reasoning

    turn = {"role": "assistant", "content": "ok", "reasoning_content": "private"}
    assert project_wire_reasoning(turn, provider="aimlapi") == project_wire_reasoning(turn, provider="zai") == {
        "role": "assistant", "content": "ok"}
    assert project_wire_reasoning(turn, provider="deepseek") == turn  # a route that echoes it keeps it
