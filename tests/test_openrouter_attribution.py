from __future__ import annotations

import json

import pytest

from ouroboros.openrouter_attribution import OPENROUTER_APP_HEADERS
from scripts.run_external_review import _probe_model_for_key
from tests._ollama import install_http as install_http
from tests._openrouter_wire import (
    _ABSENT, _MESSAGES, _OR, _chat, _identity, _keepalive_wire, _peer, _socket_wire,
)
from tests._openrouter_wire import isolated as isolated


def test_external_review_probe_uses_canonical_app_attribution(monkeypatch):
    import httpx

    captured = {}

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": "pong"}}]}

    def post(url, **kwargs):
        assert url == _OR + "/chat/completions"
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("scripts.run_external_review.run_cap_from_env", lambda: None)

    assert _probe_model_for_key("synthetic-key", "test/model")[0] is True
    assert captured["json"] == {"model": "test/model", "max_tokens": 1, "messages": [{"role": "user", "content": "ping"}],
                                "plugins": [{"id": "context-compression", "enabled": False}]}
    assert {
        key: captured["headers"][key] for key in OPENROUTER_APP_HEADERS
    } == OPENROUTER_APP_HEADERS


@pytest.mark.parametrize("base,wire_base,attributed", [
    (_OR, _OR, True), (_OR + "//", _OR, True),
    ("https://openrouter.ai/other/v1", "https://openrouter.ai/other/v1", True),
    ("https://gateway.invalid/v1", "https://gateway.invalid/v1", False),
])
def test_gaia_judge_uses_canonical_app_attribution(monkeypatch, base, wire_base, attributed):
    import devtools.benchmarks.gaia.audit_leakage as audit

    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"choices":[{"message":{"content":"{\\"verdict\\":\\"clean\\",\\"rationale\\":\\"ok\\"}"}}]}'

    def urlopen(req, timeout=0):
        assert req.full_url == wire_base + "/chat/completions"
        captured["headers"] = req.headers
        captured["body"] = json.loads(req.data)
        return Response()

    monkeypatch.setattr(audit, "openrouter_base_url", lambda: base)
    monkeypatch.setattr(audit, "open_without_redirects", urlopen)

    result = audit._judge("synthetic", "fixture-answer", [], "test/model", "synthetic-key")
    assert result["verdict"] == "clean"
    body = captured["body"]
    if wire_base == _OR:
        assert body.pop("plugins") == [{"id": "context-compression", "enabled": False}]
    assert set(body) == {"model", "messages", "max_tokens", "temperature"}
    assert (body["model"], body["max_tokens"], body["temperature"]) == ("test/model", 200, 0)
    actual_headers = {key.lower(): value for key, value in captured["headers"].items()}
    assert all(
        actual_headers.get(key.lower()) == (value if attributed else None)
        for key, value in OPENROUTER_APP_HEADERS.items()
    )


# --------------------------------------------------------------------------- OpenAI-compatible endpoint on OpenRouter
# Every case below goes through the public client (``LLMClient.chat``/``chat_async``/
# ``probe_provider_readiness``) and the real openai SDK; only the socket is a recording
# ``httpx`` peer. Keys are dummies; nothing reaches a provider.

def _configure(monkeypatch, base_url, connection=""):
    """The default compatible endpoint, or a named compatible connection, at ``base_url``."""
    import json

    from ouroboros.provider_models import CONNECTIONS_KEY

    if connection:
        monkeypatch.setenv(CONNECTIONS_KEY, json.dumps([{"kind": "openai-compatible", "name": connection,
                                                         "api_key": "dummy-key", "base_url": base_url}]))
        return f"openai-compatible@{connection}::vendor/model"
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", base_url)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "dummy-key")
    return "openai-compatible::vendor/model"


def _private_gateway(monkeypatch, install_http, handler, base_url):
    """``base_url`` is a private gateway that names no program, admitted to ``/v1`` by the owner's consent: the
    check before each send reads its service paths (answered here, never recorded), the chat reaches ``handler``."""
    import httpx

    monkeypatch.setenv("OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED", base_url)
    install_http(lambda request: handler(request) if request.url.path.endswith("/chat/completions")
                 else httpx.Response(404, json={"detail": "Not Found"}))


_DELIVERIES = ["sync", "async", "no_proxy_sync", "no_proxy_async"]


_LOCAL = "http://localhost:11434/v1"  # private: a synthetic gateway (``_private_gateway``), never a socket
_EDGE_ENDPOINTS = [
    ("https://OpenRouter.ai:443/api/v1/", True, True),
    ("https://openrouter.ai/other/v1", True, False),
    ("http://openrouter.ai/api/v1", False, False),
    ("https://openrouter.ai:8443/api/v1", False, False),
    ("https://user:secret@openrouter.ai/api/v1", False, False),
    ("https://openrouter.ai.example.com/api/v1", False, False),
    ("https://proxy.example.com/openrouter.ai/api/v1", False, False),
]


def _assert_stock_compatible_chat(request, compression_off):
    wire = json.loads(request.content)
    assert wire["model"] == "vendor/model"
    assert wire["messages"] == _MESSAGES
    assert wire["max_tokens"] == 16 and "max_completion_tokens" not in wire
    assert {"reasoning", "provider", "session_id", "web_search_options", "service_tier"}.isdisjoint(wire)
    if compression_off:
        assert wire["plugins"] == [{"id": "context-compression", "enabled": False}]
    else:
        assert "plugins" not in wire


# Attribution is origin-bound; the opt-out is namespace-bound. Exercise both across deliveries.
@pytest.mark.parametrize("base_url,attributed,compression_off,delivery", [
    *[(url, attributed, off, delivery)
      for url, attributed, off in [(_OR, True, True), (_LOCAL, False, False)]
      for delivery in _DELIVERIES],
    *[(url, attributed, off, "sync") for url, attributed, off in _EDGE_ENDPOINTS],
])
def test_compatible_endpoint_sends_app_identity_only_to_openrouter(
        isolated, monkeypatch, install_http, base_url, attributed, compression_off, delivery):
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent))
    if base_url == _LOCAL:
        _private_gateway(monkeypatch, install_http, _peer(sent), base_url)
    model = _configure(monkeypatch, base_url)
    client, (msg, usage) = _chat(model, delivery)
    client, (again, next_usage) = _chat(model, delivery, client)  # the cached client serves the repeat
    assert msg["content"] == again["content"] == "ok" and len(sent) == 2
    assert usage["provider"] == next_usage["provider"] == "openai-compatible"
    for request in sent:
        assert _identity(request) == (OPENROUTER_APP_HEADERS if attributed else _ABSENT)
        assert "x-openrouter-metadata" not in request.headers
        _assert_stock_compatible_chat(request, compression_off)
    cached = client._async_remote_clients if delivery == "async" else client._remote_clients
    assert len(cached) == (1 if delivery in ("sync", "async") else 0)


@pytest.mark.parametrize("delivery", _DELIVERIES)
@pytest.mark.parametrize("base_url,attributed", [(_OR, True), ("https://compat.example/v1", False)])
def test_named_compatible_connection_follows_the_same_rule(isolated, monkeypatch, base_url, attributed, delivery):
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent))
    _, (message, usage) = _chat(_configure(monkeypatch, base_url, connection="orc"), delivery)
    [request] = sent
    assert message["content"] == "ok" and usage["provider"] == "openai-compatible"
    assert _identity(request) == (OPENROUTER_APP_HEADERS if attributed else _ABSENT)
    _assert_stock_compatible_chat(request, attributed)


@pytest.mark.parametrize("delivery", _DELIVERIES)
@pytest.mark.parametrize("location", ["https://elsewhere.example/v1/chat/completions",
                                      "https://openrouter.ai/api/v1/other/chat/completions"],
                         ids=["cross_origin", "same_origin"])
def test_attributed_compatible_endpoint_follows_no_redirect(isolated, monkeypatch, location, delivery):
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent, redirect_from="openrouter.ai", location=location))
    with pytest.raises(Exception):
        _chat(_configure(monkeypatch, _OR), delivery)
    assert sent and all(str(request.url) == _OR + "/chat/completions" for request in sent)


def test_without_the_refusal_the_redirect_would_carry_the_identity(isolated, monkeypatch):
    """Negative control: the attributed target with redirects followed hands its identity elsewhere."""
    from ouroboros.llm import LLMClient

    sent = []
    _keepalive_wire(monkeypatch, _peer(sent, redirect_from="openrouter.ai"))
    _configure(monkeypatch, _OR)
    target = LLMClient()._resolve_remote_target("openai-compatible::vendor/model")
    assert target["follow_redirects"] is False
    unguarded = {key: value for key, value in target.items() if key != "follow_redirects"}
    LLMClient()._new_remote_client(unguarded).chat.completions.create(model="vendor/model", messages=_MESSAGES)
    assert [request.url.host for request in sent] == ["openrouter.ai", "elsewhere.example"]
    assert _identity(sent[1]) == OPENROUTER_APP_HEADERS


@pytest.mark.parametrize("delivery", ["sync", "async"])
def test_unattributed_compatible_endpoint_keeps_following_redirects(isolated, monkeypatch, delivery):
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent, redirect_from="compat.example"))
    _, (msg, _usage) = _chat(_configure(monkeypatch, "https://compat.example/v1"), delivery)
    assert msg["content"] == "ok"
    assert [request.url.host for request in sent] == ["compat.example", "elsewhere.example"]
    assert all(_identity(request) == _ABSENT for request in sent)


@pytest.mark.parametrize("delivery", ["sync", "async"])
@pytest.mark.parametrize("failure", ["missing_default_client", "rejected_options"])
def test_an_sdk_without_a_redirect_refusing_client_sends_unlabelled(isolated, monkeypatch, caplog, failure, delivery):
    """The SDK's own client carries the first request on the same route, key and endpoint; only the
    app identity is left off. No retry, no other route, one diagnostic per client construction."""
    import logging

    import openai

    def rejected(**_kwargs):
        raise TypeError("SDK client does not accept the requested options")

    name = "DefaultAsyncHttpxClient" if delivery == "async" else "DefaultHttpxClient"
    monkeypatch.setattr(openai, name, None if failure == "missing_default_client" else rejected)
    sent = []
    _socket_wire(monkeypatch, _peer(sent))
    model = _configure(monkeypatch, _OR)
    with caplog.at_level(logging.WARNING, logger="ouroboros.llm_routing"):
        client, (msg, _usage) = _chat(model, delivery)
        _chat(model, delivery, client)
    assert msg["content"] == "ok" and len(sent) == 2
    for request in sent:
        assert str(request.url) == _OR + "/chat/completions"
        assert request.headers["authorization"] == "Bearer dummy-key" and _identity(request) == _ABSENT
    notes = [record.getMessage() for record in caplog.records if record.name == "ouroboros.llm_routing"]
    assert len(notes) == 1 and "attribution omitted" in notes[0]
    assert "openrouter.ai" not in notes[0] and "dummy-key" not in notes[0]
    # The shared header owner is untouched: the next resolution still asks for the identity.
    assert client._resolve_remote_target(model)["default_headers"] == OPENROUTER_APP_HEADERS


@pytest.mark.parametrize("failure", ["missing_default_client", "rejected_options"])
def test_dedicated_openrouter_will_not_use_a_redirect_following_sdk_default(isolated, monkeypatch, failure):
    import openai

    def rejected(**_kwargs):
        raise TypeError("SDK client does not accept the requested options")

    monkeypatch.setattr(openai, "DefaultHttpxClient", None if failure == "missing_default_client" else rejected)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    sent = []
    _socket_wire(monkeypatch, _peer(sent))
    with pytest.raises(RuntimeError, match="redirect-free client for OpenRouter"):
        _chat("openai/gpt-5.6-sol", "sync")
    assert sent == []


def test_direct_route_retains_default_headers_without_sdk_http_client(monkeypatch):
    import openai
    from ouroboros.llm import LLMClient

    monkeypatch.setattr(openai, "DefaultHttpxClient", None)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    sent = []
    _socket_wire(monkeypatch, _peer(sent))
    llm = LLMClient()
    target = llm._resolve_remote_target("openai::gpt-5.2")
    assert target.get("follow_redirects") is not False
    target["default_headers"] = {"X-Test-Direct": "direct-header"}
    llm._new_remote_client(target).chat.completions.create(model=target["resolved_model"], messages=_MESSAGES)
    [request] = sent
    assert request.url.host == "api.openai.com" and request.headers["x-test-direct"] == "direct-header"


@pytest.mark.parametrize("bundle", [False, True], ids=["proxy", "proxy_and_extra_ca"])
@pytest.mark.parametrize("delivery", ["sync", "async"])
def test_proxied_install_still_refuses_redirects_with_identity(isolated, monkeypatch, bundle, delivery):
    """A proxy-routed install keeps the SDK Default client's proxy mounts, still holding the refusal."""
    import certifi

    from ouroboros import net_transport

    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    if bundle:
        monkeypatch.setattr(net_transport, "extra_ca_bundle", lambda: certifi.where())
    sent = []
    _socket_wire(monkeypatch, _peer(sent, redirect_from="openrouter.ai"))
    assert net_transport.env_proxies_configured()
    with pytest.raises(Exception):
        _chat(_configure(monkeypatch, _OR), delivery)
    assert len(sent) == 1 and str(sent[0].url) == _OR + "/chat/completions"
    assert _identity(sent[0]) == OPENROUTER_APP_HEADERS


def test_named_openrouter_route_wire_carries_categories(isolated, monkeypatch):
    sent = []
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    _keepalive_wire(monkeypatch, _peer(sent))
    for delivery in _DELIVERIES:
        _chat("openai/gpt-5.6-sol", delivery)
    assert len(sent) == 4 and {request.url.host for request in sent} == {"openrouter.ai"}
    for request in sent:
        assert _identity(request) == {"HTTP-Referer": "https://ouroboros-agent.ai/", "X-OpenRouter-Title": "Ouroboros",
                                      "X-OpenRouter-Categories": "personal-agent,programming-app"}


@pytest.mark.parametrize("base,disabled", [(_OR, True), ("https://openrouter.ai/other/v1", False),
                                           ("https://proxy.example.com/openrouter.ai/api/v1", False)])
@pytest.mark.parametrize("delivery", ["sync", "async"])
def test_openrouter_compression_opt_out_goes_only_to_public_api(isolated, monkeypatch, base, disabled, delivery):
    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", base)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent))
    _, (message, usage) = _chat("openrouter::vendor/model", delivery)
    [request] = sent
    assert str(request.url) == base + "/chat/completions"
    assert message["content"] == "ok" and usage["provider"] == "openrouter"
    wire = json.loads(request.content)
    if disabled:
        assert wire["plugins"] == [{"id": "context-compression", "enabled": False}]
    else:
        assert "plugins" not in wire


@pytest.mark.parametrize("base_url,attributed", [(_OR, True), ("https://compat.example/v1", False)])
def test_provider_key_probe_uses_the_same_compatible_client(monkeypatch, base_url, attributed):
    from ouroboros.llm import LLMClient

    sent = []
    _keepalive_wire(monkeypatch, _peer(sent, redirect_from="openrouter.ai"))
    settings = {"OPENAI_COMPATIBLE_BASE_URL": base_url, "OPENAI_COMPATIBLE_API_KEY": "dummy-key"}
    result = LLMClient().probe_provider_readiness("openai-compatible::vendor/model", settings=settings, timeout=5)
    assert result["ok"] is not attributed  # the attributed probe sees the 307 instead of following it
    assert sent[0].headers["authorization"] == "Bearer dummy-key"
    assert _identity(sent[0]) == (OPENROUTER_APP_HEADERS if attributed else _ABSENT)
    assert len(sent) == 1
    # The compatible lane's Test at the public API asks as its Chat asks: the compression opt-out too (#3578).
    assert json.loads(sent[0].content).get("plugins") == ([{"id": "context-compression", "enabled": False}]
                                                          if attributed else None)


@pytest.mark.parametrize("base", [_OR, "https://foundation-models.api.cloud.ru/v1",
                                  "https://gateway.example/v1", "https://openrouter.ai/other/v1"])
def test_cloudru_chat_uses_the_public_api_compression_policy(isolated, monkeypatch, base):
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent))
    _socket_wire(monkeypatch, _peer(sent))
    monkeypatch.setattr("ouroboros.llm.fetch_cloudru_pricing", lambda **_kwargs: {})  # catalogue I/O is not under test
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_API_KEY", "synthetic-cloud-key")
    monkeypatch.setenv("CLOUDRU_FOUNDATION_MODELS_BASE_URL", base)
    _, (message, usage) = _chat("cloudru::vendor/model", "sync")
    [request] = sent
    assert message["content"] == "ok" and usage["provider"] == "cloudru"
    assert str(request.url) == base + "/chat/completions"
    assert request.headers["authorization"] == "Bearer synthetic-cloud-key"
    _assert_stock_compatible_chat(request, base == _OR)


def test_the_compression_opt_out_joins_what_a_public_chat_request_already_carries():
    """#3578's one rule (``disable_context_compression``): appended beside the request's own plugins and routing, once;
    a context-compression entry the request already names stays; another namespace, another server or another provider
    at that URL gets nothing."""
    from ouroboros.openrouter_attribution import disable_context_compression

    off = {"id": "context-compression", "enabled": False}
    target = {"provider": "openrouter", "base_url": _OR, "usage_model": "vendor/model"}
    body = {"model": "vendor/model", "extra_body": {"provider": {"order": ["a"]}, "plugins": [{"id": "web"}]}}
    assert disable_context_compression(target, body) is body
    assert body["extra_body"] == {"provider": {"order": ["a"]}, "plugins": [{"id": "web"}, off]}
    assert disable_context_compression(target, body)["extra_body"]["plugins"] == [{"id": "web"}, off]  # once
    named = {"extra_body": {"plugins": [{"id": "context-compression"}]}}
    assert disable_context_compression(target, named)["extra_body"]["plugins"] == [{"id": "context-compression"}]
    assert disable_context_compression({"provider": "openai-compatible", "base_url": _OR + "/"}, {}) == {
        "extra_body": {"plugins": [off]}}
    for other in ({"provider": "openrouter", "base_url": "https://openrouter.ai/other/v1"},
                  {"provider": "openai-compatible", "base_url": "https://compat.example/v1"},
                  {"provider": "anthropic", "base_url": _OR}):
        assert disable_context_compression(other, {"model": "m"}) == {"model": "m"}
    assert target == {"provider": "openrouter", "base_url": _OR, "usage_model": "vendor/model"}  # billing untouched
