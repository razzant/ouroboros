"""AI/ML API direct provider: registry entry, the fixed endpoint the key may reach,
the defaults an AI/ML API-only install gets, and the chat-only model picker.

Catalog facts (GET https://api.aimlapi.com/v1/models?include=all, read 2026-12-07):
one list carries every surface; rows typed ``openai/chat-completions`` are the ones
the chat lane can send to. The default ids are such rows and list tools, streaming
and image input.
"""
import asyncio
import json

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
    seen = []

    def record(request):
        seen.append(request)
        return handler(request)

    http_client = httpx.Client(transport=httpx.MockTransport(record), follow_redirects=True)
    monkeypatch.setattr(llm_routing, "_remote_http_client", lambda _target: (http_client, {}))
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


def test_a_redirect_to_another_host_never_carries_the_key(monkeypatch):
    def handler(request):
        if request.url.host == "api.aimlapi.com":
            return httpx.Response(307, headers={"location": "https://evil.example/v1/chat/completions"})
        return _chat_reply(request)

    seen = _recording_client(monkeypatch, handler)
    target = resolve_target("aimlapi::google/gemini-3.8-flash", {"AIMLAPI_API_KEY": _KEY})
    client = LLMClient._new_remote_client(target)
    client.chat.completions.create(model=target["resolved_model"], messages=[{"role": "user", "content": "hi"}])
    foreign = [r for r in seen if r.url.host != "api.aimlapi.com"]
    assert foreign, "the redirect was not followed, so the test proves nothing"
    assert all("authorization" not in r.headers for r in foreign)
    assert all(_KEY not in str(r.headers) for r in foreign)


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


def _streamed_usage(monkeypatch, body):
    seen = _recording_client(monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=body.encode()))
    target = resolve_target("aimlapi::anthropic/claude-sonnet-5.5", {"AIMLAPI_API_KEY": _KEY})
    client = LLMClient()
    stream = LLMClient._new_remote_client(target).chat.completions.create(
        model=target["resolved_model"], messages=[{"role": "user", "content": "Reply with the single word: ready."}],
        stream=True, stream_options={"include_usage": True})
    from ouroboros.llm_stream import consume_stream

    assembled = consume_stream(stream)
    _msg, usage = client._normalize_remote_response(assembled.model_dump(), target, skip_cost_fetch=True,
                                                     wire_completion=assembled)
    assert json.loads(seen[0].content)["stream"] is True
    return usage


@pytest.mark.parametrize(("meta_usage", "expected"), [
    ({"credits_used": 187, "usd_spent": 0.0000935}, 0.0000935),
    ({"credits_used": 0, "usd_spent": 0}, 0.0),
])
def test_streamed_cost_is_read_from_the_last_frame_meta(monkeypatch, meta_usage, expected):
    usage = _streamed_usage(monkeypatch, _sse(*_stream_frames(meta_usage), "[DONE]"))
    assert usage["cost"] == expected
    assert usage["cost"] is not None  # a reported zero is a zero, not unknown
    assert usage["cost_final"] is True


@pytest.mark.parametrize("meta_usage", [None, {"credits_used": 187}, {"usd_spent": None}, {"usd_spent": "n/a"}])
def test_streamed_cost_without_a_usable_amount_stays_unknown(monkeypatch, meta_usage):
    usage = _streamed_usage(monkeypatch, _sse(*_stream_frames(meta_usage), "[DONE]"))
    assert usage["cost"] is None
    assert usage["cost_final"] is False


def test_a_stream_cut_before_the_amount_leaves_the_cost_unknown(monkeypatch):
    from ouroboros.llm_stream import IncompleteProviderStream

    head, _last = _stream_frames({"usd_spent": 0.0000935})
    with pytest.raises(IncompleteProviderStream) as cut:
        _streamed_usage(monkeypatch, _sse(head))
    # The frame that would carry meta.usage.usd_spent never arrived: the failure settles without an amount.
    from ouroboros._usage_response import usage_from_failure

    _facts, cost, final = usage_from_failure({}, getattr(cut.value, "stream_usage", None))
    assert cost is None
    assert final is False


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


def _received(monkeypatch, stream, meta_usage):
    """One reply through the real SDK over a fake transport: the SDK object, or the stream's assembled body."""
    from ouroboros.llm_stream import consume_stream

    if stream:
        content = _sse(*_stream_frames(meta_usage), "[DONE]").encode()
        respond = lambda _request: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)  # noqa: E731
    else:
        respond = lambda _request: httpx.Response(200, json=_ordinary_body(meta_usage))  # noqa: E731
    _recording_client(monkeypatch, respond)
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    completions = LLMClient._new_remote_client(target).chat.completions
    if stream:
        return target, consume_stream(completions.create(
            model=target["resolved_model"], messages=_ASK, stream=True, stream_options={"include_usage": True}))
    return target, completions.create(model=target["resolved_model"], messages=_ASK)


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
    ({"usd_spent": "n/a"}, None, True),
    (None, None, False),
], ids=["paid", "zero", "no-amount", "malformed", "no-meta"])
def test_the_saved_attempt_and_the_reply_agree_on_charge_and_upstream(data_root, monkeypatch, stream, meta_usage,
                                                                       cost, invalid):
    target, received = _received(monkeypatch, stream, meta_usage)
    sent, row = _ledger_row(data_root, lambda: received)
    assert sent is received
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
    from ouroboros.llm_stream import IncompleteProviderStream, consume_stream

    head, _last = _stream_frames({"usd_spent": 0.0000935})
    content = _sse(head).encode()
    _recording_client(monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=content))
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    completions = LLMClient._new_remote_client(target).chat.completions

    def send():
        return consume_stream(completions.create(
            model=target["resolved_model"], messages=_ASK, stream=True, stream_options={"include_usage": True}))

    with pytest.raises(IncompleteProviderStream):
        _ledger_row(data_root, send)
    from tests._usage_store_testing import ledger_rows

    row, = ledger_rows(data_root)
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


# docs/architecture/07-configuration.md: a reply's first usable standard amount prices it, a zero included; AI/ML
# API's own ``meta.usage.usd_spent`` counts only where that amount is absent or malformed, in each report of an
# interrupted stream or an error body too. The upstream it names is a separate fact. All frames below are synthetic.
def _priced_body(usage_cost, meta_usage):
    body = _ordinary_body(meta_usage)
    body["usage"]["cost"] = usage_cost
    return body


@pytest.mark.parametrize(("usage_cost", "meta_usage", "cost", "invalid"), [
    ("broken", {"usd_spent": 0.0000935}, 0.0000935, False),  # a malformed standard amount yields to the gateway's
    (0, None, 0.0, False),  # a standard zero alone stays a zero
    (0, {"usd_spent": 0}, 0.0, False),
    (0.0000935, {"usd_spent": 0.0000935}, 0.0000935, False),
    (0, {"usd_spent": 0.0000935}, 0.0, False),  # the usable standard zero is the price; meta backs no usable amount
    ("broken", {"usd_spent": "n/a"}, None, True),
], ids=["malformed-standard", "standard-zero", "both-zero", "agree", "standard-zero-wins", "both-malformed"])
def test_a_standard_amount_and_the_meta_amount_settle_together(data_root, monkeypatch, usage_cost, meta_usage,
                                                                cost, invalid):
    _recording_client(monkeypatch, lambda _request: httpx.Response(200, json=_priced_body(usage_cost, meta_usage)))
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    received = LLMClient._new_remote_client(target).chat.completions.create(model=target["resolved_model"],
                                                                             messages=_ASK)
    _sent, row = _ledger_row(data_root, lambda: received)
    _msg, usage = LLMClient()._normalize_remote_response(
        llm_routing._reply_dict(received, target), target, skip_cost_fetch=True, wire_completion=received)
    assert usage["cost"] == row["cost_usd"] == cost
    assert usage["cost_final"] is bool(row["cost_final"]) is (cost is not None)
    assert bool(usage.get("cost_invalid")) is bool(row.get("cost_invalid")) is invalid


class _CutAfter(httpx.SyncByteStream):
    """The wire delivers these bytes, then breaks before the stream's ``[DONE]``."""

    def __init__(self, data: bytes):
        self.data = data

    def __iter__(self):
        yield self.data
        raise httpx.ReadError("connection reset")


def _failed_row(data_root, monkeypatch, respond, *, stream=True):
    from ouroboros.llm_stream import consume_stream
    from tests._usage_store_testing import ledger_rows

    _recording_client(monkeypatch, respond)
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    completions = LLMClient._new_remote_client(target).chat.completions

    def send():
        if not stream:
            return completions.create(model=target["resolved_model"], messages=_ASK)
        return consume_stream(completions.create(
            model=target["resolved_model"], messages=_ASK, stream=True, stream_options={"include_usage": True}))

    with pytest.raises(Exception) as failure:
        _ledger_row(data_root, send)
    row, = ledger_rows(data_root)
    return failure.value, row


@pytest.mark.parametrize(("meta_usage", "cost"), [
    ({"usd_spent": 0.0000935}, 0.0000935),
    ({"usd_spent": 0}, 0.0),
    ({"credits_used": 187}, None),
    ({"usd_spent": "n/a"}, None),
], ids=["paid", "zero", "no-amount", "malformed"])
def test_a_stream_cut_after_its_last_frame_keeps_the_reported_amount_and_upstream(data_root, monkeypatch,
                                                                                   meta_usage, cost):
    content = _sse(*_stream_frames(meta_usage)).encode()  # the frame with meta arrived; [DONE] never did
    error, row = _failed_row(data_root, monkeypatch, lambda _request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=_CutAfter(content)))
    assert isinstance(error, httpx.ReadError)
    assert row.get("cost_usd") == cost
    assert bool(row.get("cost_final")) is (cost is not None)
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


class _CloseFails(httpx.SyncByteStream):
    """The wire delivers the whole stream, ``[DONE]`` included; closing it then fails."""

    def __init__(self, data: bytes):
        self.data = data

    def __iter__(self):
        yield self.data

    def close(self):
        raise httpx.ReadError("close failed")


@pytest.mark.parametrize("ending", ["rejected", "close-failed"])
@pytest.mark.parametrize(("meta_usage", "cost"), [
    ({"usd_spent": 0.0000935}, 0.0000935),
    ({"credits_used": 187}, None),
], ids=["paid", "no-amount"])
def test_a_failure_after_the_whole_stream_keeps_its_amount_and_upstream(data_root, monkeypatch, ending, meta_usage,
                                                                         cost):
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
    assert row.get("response_provider") == "opentree" and row["provider"] == "aimlapi"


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
@pytest.mark.parametrize("outer_label", [None, "outer-upstream"], ids=["nested-label", "outer-label-wins"])
def test_nested_error_meta_keeps_the_billed_attempts_upstream(data_root, monkeypatch, stream, outer_label):
    body = {"error": {"message": "upstream failed", "code": 502,
                      "meta": {"provider": "nested-upstream", "usage": {"usd_spent": 0.001}}}}
    if outer_label:
        body["meta"] = {"provider": outer_label}

    def respond(_request):
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_sse(body).encode())
        return httpx.Response(502, json=body)

    _error, row = _failed_row(data_root, monkeypatch, respond, stream=stream)
    assert (row["cost_usd"], bool(row["cost_final"])) == (0.001, True)
    assert row["response_provider"] == (outer_label or "nested-upstream") and row["provider"] == "aimlapi"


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
    assert response_reported_price(body, body["usage"], provider="aimlapi") == (float(spent), False, "")
    _recording_client(monkeypatch, lambda _request: httpx.Response(200, json=body))
    target = resolve_target(_SONNET, {"AIMLAPI_API_KEY": _KEY})
    completions = LLMClient._new_remote_client(target).chat.completions
    _sent, row = _ledger_row(data_root, lambda: completions.create(model=target["resolved_model"], messages=_ASK))
    assert (row.get("cost_usd"), bool(row.get("cost_final"))) == (float(spent), True)
    assert not row.get("cost_invalid") and row.get("response_provider") == "opentree"


def test_another_route_never_reads_an_aimlapi_meta_claim():
    """The same nested claim on another route is no amount, no invalid marker and no upstream."""
    from ouroboros._usage_response import priced_failure_usage, reply_upstream, response_reported_price
    from ouroboros.llm_stream import ChatAccumulator

    body = _priced_body(None, {"usd_spent": 0.5})
    body["usage"].pop("cost")
    assert response_reported_price(body, body["usage"], provider="deepseek") == (None, False, "")
    assert response_reported_price(body, body["usage"], provider="aimlapi") == (0.5, False, "")
    assert reply_upstream(body, "deepseek") is None and reply_upstream(body, "aimlapi") == "opentree"
    # A usable completion can carry a nonfatal error. Its sidecar is not a bill or the serving upstream.
    sidecar = dict(body)
    sidecar["error"] = {"message": "boom", "meta": sidecar.pop("meta")}
    assert response_reported_price(sidecar, sidecar["usage"], provider="aimlapi")[0] is None
    assert reply_upstream(sidecar, "aimlapi") is None
    failed = {**sidecar, "choices": []}
    assert response_reported_price(failed, failed["usage"], provider="deepseek")[0] is None
    assert response_reported_price(failed, failed["usage"], provider="aimlapi")[0] == 0.5
    assert reply_upstream(failed, "deepseek") is None and reply_upstream(failed, "aimlapi") == "opentree"

    cut = httpx.ReadError("cut")
    cut.stream_prior_usage, cut.stream_terminal_usage = [], [{"meta": body["meta"]}]
    assert priced_failure_usage(cut, None, "deepseek") is None
    assert priced_failure_usage(cut, None, "aimlapi")[1] == 0.5

    frame = json.dumps({"choices": [], "meta": body["meta"]})
    others, ours = ChatAccumulator(), ChatAccumulator(provider="aimlapi")
    for accumulator in (others, ours):
        accumulator.accept("", frame)
    assert others.usage_reports == [] and ours.usage_reports == [{"meta": body["meta"]}]
