"""Lane C2 contracts: the covered remote httpx LLM client classes (cached,
no-proxy, web-search OpenAI) are built on the shared keepalive transport
factory; unsupported platforms fall back to the safe minimum; proxy-routed
installs keep env-proxy mounts. No assertions on private httpx internals."""

from __future__ import annotations

import contextlib
import socket
import sys
import types
from unittest.mock import patch

import httpx
import pytest

from ouroboros import net_transport, platform_layer
from ouroboros.config import (
    TCP_KEEPALIVE_IDLE_SEC,
    TCP_KEEPALIVE_INTERVAL_SEC,
    TCP_KEEPALIVE_PROBE_COUNT,
)
from ouroboros.llm import LLMClient


def _target():
    return {
        "provider": "openrouter",
        "resolved_model": "openai/gpt-5.5",
        "usage_model": "openai/gpt-5.5",
        "api_key": "test-key",
        "base_url": "https://openrouter.ai/api/v1",
        "default_headers": {},
        "supports_openrouter_extensions": True,
        "supports_generation_cost": False,
    }


def _clear_proxy_env(monkeypatch):
    """Keep transport-construction tests hermetic against ambient proxies.

    Clears the env vars AND stubs ``urllib.request.getproxies`` (the source
    the detection mirrors) so system proxies on a macOS/Windows runner cannot
    flip these tests either."""
    for name in (
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("urllib.request.getproxies", lambda: {})


def test_keepalive_socket_options_enable_keepalive_everywhere():
    options = platform_layer.tcp_keepalive_socket_options()
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options
    for option in options:
        assert len(option) == 3
        assert all(isinstance(part, int) for part in option)


def test_keepalive_socket_options_unsupported_platform_falls_back_to_minimum(monkeypatch):
    monkeypatch.setattr(platform_layer, "IS_LINUX", False)
    monkeypatch.setattr(platform_layer, "IS_MACOS", False)
    options = platform_layer.tcp_keepalive_socket_options()
    assert options == [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]


def test_keepalive_socket_options_pin_linux_probe_tuning(monkeypatch):
    """Linux gets the full probe tuning with the config constants, in order
    (deleting the IS_LINUX branch must not stay green)."""
    monkeypatch.setattr(platform_layer, "IS_LINUX", True)
    monkeypatch.setattr(platform_layer, "IS_MACOS", False)
    # Guarantee the constants exist on every CI platform.
    monkeypatch.setattr(socket, "TCP_KEEPIDLE", 4, raising=False)
    monkeypatch.setattr(socket, "TCP_KEEPINTVL", 5, raising=False)
    monkeypatch.setattr(socket, "TCP_KEEPCNT", 6, raising=False)

    options = platform_layer.tcp_keepalive_socket_options()

    assert options == [
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, TCP_KEEPALIVE_IDLE_SEC),
        (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, TCP_KEEPALIVE_INTERVAL_SEC),
        (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, TCP_KEEPALIVE_PROBE_COUNT),
    ]


def test_keepalive_socket_options_pin_darwin_idle_spelling(monkeypatch):
    """Darwin spells the idle threshold TCP_KEEPALIVE and then takes the same
    probe interval/count as Linux (CPython exports both on Darwin), in order,
    each carrying its config value."""
    monkeypatch.setattr(platform_layer, "IS_LINUX", False)
    monkeypatch.setattr(platform_layer, "IS_MACOS", True)
    monkeypatch.setattr(socket, "TCP_KEEPALIVE", 0x10, raising=False)
    monkeypatch.setattr(socket, "TCP_KEEPINTVL", 0x101, raising=False)
    monkeypatch.setattr(socket, "TCP_KEEPCNT", 0x102, raising=False)

    options = platform_layer.tcp_keepalive_socket_options()

    assert options == [
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, TCP_KEEPALIVE_IDLE_SEC),
        (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, TCP_KEEPALIVE_INTERVAL_SEC),
        (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, TCP_KEEPALIVE_PROBE_COUNT),
    ]


def test_keepalive_socket_options_darwin_without_interval_count_keeps_idle_only(monkeypatch):
    """An interpreter that does not export the interval/count constants still
    gets the idle threshold: the guards degrade per option, never all-or-nothing."""
    monkeypatch.setattr(platform_layer, "IS_LINUX", False)
    monkeypatch.setattr(platform_layer, "IS_MACOS", True)
    monkeypatch.setattr(socket, "TCP_KEEPALIVE", 0x10, raising=False)
    monkeypatch.delattr(socket, "TCP_KEEPINTVL", raising=False)
    monkeypatch.delattr(socket, "TCP_KEEPCNT", raising=False)

    options = platform_layer.tcp_keepalive_socket_options()

    assert options == [
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, TCP_KEEPALIVE_IDLE_SEC),
    ]


def test_keepalive_socket_options_are_accepted_by_httpx_transports():
    options = platform_layer.tcp_keepalive_socket_options()
    httpx.HTTPTransport(socket_options=options)
    httpx.AsyncHTTPTransport(socket_options=options)


def test_transport_factory_forwards_trust_env_and_limits(monkeypatch):
    """The factory forwards trust_env and limits into the httpx transports
    (an explicit transport is used as-is, so Client-level settings never
    reach the SSL context or the pool)."""
    sync_kwargs = []
    async_kwargs = []

    class FakeTransport:
        def __init__(self, **kwargs):
            sync_kwargs.append(kwargs)

    class FakeAsyncTransport:
        def __init__(self, **kwargs):
            async_kwargs.append(kwargs)

    monkeypatch.setattr(httpx, "HTTPTransport", FakeTransport)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", FakeAsyncTransport)
    limits = httpx.Limits(max_connections=7)

    net_transport.remote_httpx_transport(trust_env=False)
    net_transport.remote_httpx_transport(True, limits=limits)

    assert sync_kwargs[0]["trust_env"] is False
    assert "limits" not in sync_kwargs[0]
    assert sync_kwargs[0]["socket_options"]
    assert async_kwargs[0]["trust_env"] is True
    assert async_kwargs[0]["limits"] is limits


def test_no_proxy_sync_client_carries_keepalive_transport():
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    # Import the SDK before replacing the HTTP classes it inherits at import time.
    with patch("openai.OpenAI"), patch("httpx.Client", FakeClient):
        LLMClient._make_no_proxy_client(_target())

    assert captured.get("trust_env") is False
    assert captured.get("mounts") == {}
    assert isinstance(captured.get("transport"), httpx.HTTPTransport)


def test_no_proxy_async_client_carries_keepalive_transport():
    captured = {}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    with patch("openai.AsyncOpenAI"), patch("httpx.AsyncClient", FakeAsyncClient):
        LLMClient._make_no_proxy_async_client(_target())

    assert captured.get("trust_env") is False
    assert captured.get("mounts") == {}
    assert isinstance(captured.get("transport"), httpx.AsyncHTTPTransport)


def test_no_proxy_transports_ignore_ssl_env_and_keep_httpx_pool_defaults(monkeypatch):
    """The no-proxy clients pass trust_env=False into their transports (SSL
    env isolation survives the explicit transport) and do not override the
    per-call httpx pool defaults."""
    sync_kwargs = []
    async_kwargs = []

    class FakeTransport:
        def __init__(self, **kwargs):
            sync_kwargs.append(kwargs)

    class FakeAsyncTransport:
        def __init__(self, **kwargs):
            async_kwargs.append(kwargs)

    monkeypatch.setattr(httpx, "HTTPTransport", FakeTransport)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", FakeAsyncTransport)
    with patch("openai.OpenAI"), patch("httpx.Client"):
        LLMClient._make_no_proxy_client(_target())
    with patch("openai.AsyncOpenAI"), patch("httpx.AsyncClient"):
        LLMClient._make_no_proxy_async_client(_target())

    assert len(sync_kwargs) == 1 and len(async_kwargs) == 1
    assert sync_kwargs[0]["trust_env"] is False
    assert async_kwargs[0]["trust_env"] is False
    assert "limits" not in sync_kwargs[0]
    assert "limits" not in async_kwargs[0]


def test_cached_sync_client_carries_keepalive_transport(monkeypatch):
    _clear_proxy_env(monkeypatch)
    captured = {}
    built_clients = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeDefaultHttpxClient:
        def __init__(self, **kwargs):
            built_clients.append(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(OpenAI=FakeOpenAI, DefaultHttpxClient=FakeDefaultHttpxClient),
    )
    LLMClient._new_remote_client(_target())

    assert captured.get("max_retries") == 0
    assert isinstance(captured.get("http_client"), FakeDefaultHttpxClient)
    assert len(built_clients) == 1
    assert isinstance(built_clients[0].get("transport"), httpx.HTTPTransport)


def test_cached_async_client_carries_keepalive_transport(monkeypatch):
    _clear_proxy_env(monkeypatch)
    captured = {}
    built_clients = []

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeDefaultAsyncHttpxClient:
        def __init__(self, **kwargs):
            built_clients.append(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(
            AsyncOpenAI=FakeAsyncOpenAI,
            DefaultAsyncHttpxClient=FakeDefaultAsyncHttpxClient,
        ),
    )
    client = LLMClient(api_key="test-key")
    client._get_async_remote_client(_target())

    assert captured.get("max_retries") == 0
    assert isinstance(captured.get("http_client"), FakeDefaultAsyncHttpxClient)
    assert len(built_clients) == 1
    assert isinstance(built_clients[0].get("transport"), httpx.AsyncHTTPTransport)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_cached_sdk_keeps_redirect_policy_separate_for_one_send(monkeypatch, asynchronous):
    import asyncio

    from openai import APIStatusError

    from ouroboros.transport_custody import ProviderNotDispatched, single_physical_send

    _clear_proxy_env(monkeypatch)
    calls = []

    def no_network(*args, **kwargs):
        raise AssertionError("only the inert test transport may receive a request")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_network)

    def receive(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(307, headers={"Location": "/v1/fixture"})
        assert request.url.path == "/v1/fixture"
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "choices": []})

    monkeypatch.setattr(net_transport, "remote_httpx_transport", lambda *_a, **_k: httpx.MockTransport(receive))
    target = {"provider": "openai", "base_url": "https://model.invalid/v1", "api_key": "fixture-key"}
    lane = "_get_async_remote_client" if asynchronous else "_get_remote_client"
    client = LLMClient(api_key="fixture-key")
    get = getattr(client, lane)

    async def submit(sdk):
        result = sdk.chat.completions.create(model="fixture", messages=[{"role": "user", "content": "hello"}])
        return await result if asynchronous else result

    async def check():
        ordinary = get(target)
        strict = None
        try:
            assert (await submit(ordinary)).id == "fixture"
            with single_physical_send(lambda _reservation: None):
                strict = get(target)
                assert strict is not ordinary and get(target) is strict
                with pytest.raises(APIStatusError) as refused:
                    await submit(strict)
                assert refused.value.status_code == 307

                # No redirect-safe transport means no generation, even when
                # the SDK could otherwise construct a default client.
                with monkeypatch.context() as unavailable:
                    unavailable.setattr(net_transport, "keepalive_http_client", lambda **_kwargs: None)
                    with pytest.raises(ProviderNotDispatched):
                        getattr(LLMClient(api_key="fixture-key"), lane)(target)
            assert get(target) is ordinary and (await submit(ordinary)).id == "fixture"
        finally:
            for sdk in (ordinary, strict):
                if sdk is not None:
                    closed = sdk.close()
                    if asynchronous:
                        await closed

    asyncio.run(check())
    first, redirected = ("POST", "/v1/chat/completions"), ("POST", "/v1/fixture")
    assert calls == [first, redirected, first, first, redirected]


def test_the_local_sdk_follows_an_ordinary_redirect_stops_one_strict_send_and_records_its_connections(monkeypatch):
    """The built-in server's client follows a redirect on an ordinary send, as the SDK's own client always did, and one
    strict send (``single_physical_send``) stops at the first one: a received redirect does not authorize a second
    model POST. The two are cached apart, per port, and both record their connections where they open
    (``net_transport.local_http_client``), so a send that must give the model to a turn the owner awaits can be cut.
    An SDK that cannot build the strict client sends nothing under one strict send (review r6, Astra)."""
    from contextlib import ExitStack

    from openai import APIStatusError, OpenAI

    from ouroboros import local_model
    from ouroboros.transport_custody import ProviderNotDispatched, single_physical_send

    _clear_proxy_env(monkeypatch)
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(net_transport, "extra_ca_bundle", lambda: None)
    port = 8345
    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: port)
    calls = []
    first, redirected = ("POST", "/v1/chat/completions"), ("POST", "/v1/fixture")

    def receive(_transport, request):
        call = (request.method, request.url.path)
        calls.append(call)
        if call == first:
            return httpx.Response(307, headers={"Location": redirected[1]})
        assert call == redirected
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "choices": []})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", receive)

    def submit(sdk):
        return sdk.chat.completions.create(model="fixture", messages=[{"role": "user", "content": "hi"}])

    with ExitStack() as clients:
        def build_sdk(**kwargs):
            assert kwargs["max_retries"] == 0
            backend = kwargs["http_client"]._transport._pool._network_backend
            assert isinstance(backend, net_transport._RecordingBackend)
            sdk = OpenAI(**kwargs)
            clients.callback(sdk.close)
            return sdk

        monkeypatch.setattr("openai.OpenAI", build_sdk)
        get = LLMClient(api_key="fixture-key")._get_local_client
        ordinary = get()
        assert submit(ordinary).id == "fixture"
        with single_physical_send(lambda _reservation: None):
            strict = get()
            assert strict is not ordinary and get() is strict
            with pytest.raises(APIStatusError) as caught:
                submit(strict)
            assert caught.value.status_code == 307
        assert get() is ordinary and submit(get()).id == "fixture"
        port = 8346
        moved = get()
        assert moved is not ordinary and moved.base_url.port == 8346
        port = 8345
        assert get() is ordinary

        with monkeypatch.context() as unavailable:
            unavailable.setattr(net_transport, "local_http_client", lambda *_args, **_kwargs: None)
            with single_physical_send(lambda _reservation: None), pytest.raises(ProviderNotDispatched):
                LLMClient(api_key="fixture-key")._get_local_client()

    assert calls == [first, redirected, first, first, redirected]


def test_the_router_gives_an_own_compatible_server_a_client_whose_sends_can_be_cut(monkeypatch):
    """Review r6 (Fable Н3, mutation M10): the router's own SDK clients for a compatible connection to the person's own
    server (llama.cpp, vLLM, LM Studio: ``LLMClient._get_remote_client`` and ``_get_async_remote_client`` through
    ``llm_routing._remote_http_client``) record every connection they open (``net_transport.local_http_client``), so a
    background send there can give the engine to a turn the owner awaits: at a loopback address always, and at a LAN
    or tailnet address while no proxy is configured. The disclosed limit: with a proxy configured, a LAN server gets
    the plain client, whose environment proxy mount reaches it, and its sends are not cut."""
    import asyncio

    from ouroboros import llm_routing

    _clear_proxy_env(monkeypatch)
    monkeypatch.setattr(net_transport, "extra_ca_bundle", lambda: None)

    def transports(base_url):  # what the router's sync and async SDK clients for this server send it through
        settings = {"OUROBOROS_MODEL": "openai-compatible::mock-model", "OPENAI_COMPATIBLE_BASE_URL": base_url,
                    "OPENAI_COMPATIBLE_API_KEY": "test-only"}
        route = llm_routing.resolve_target(settings["OUROBOROS_MODEL"], settings=settings)
        router = LLMClient(api_key="fixture-key")
        sync, asynchronous = router._get_remote_client(route), router._get_async_remote_client(route)
        try:
            return [sdk._client._transport_for_url(httpx.URL(base_url)) for sdk in (sync, asynchronous)]
        finally:
            sync.close()
            asyncio.run(asynchronous.close())

    def backends(base_url):
        return [type(transport._pool._network_backend) for transport in transports(base_url)]

    recording = [net_transport._RecordingBackend, net_transport._RecordingAsyncBackend]
    loopback, lan, tailnet = "http://127.0.0.1:8080/v1", "http://192.168.1.50:8080/v1", "http://100.64.0.7:8080/v1"
    for base_url in (loopback, lan, tailnet):
        assert backends(base_url) == recording, base_url
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9900")  # the proxy httpx mounts from the environment
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"http": "http://proxy.invalid:9900"})
    assert backends(loopback) == recording
    proxied = transports(lan)
    assert [type(transport._pool).__name__ for transport in proxied] == ["HTTPProxy", "AsyncHTTPProxy"]
    assert not any(isinstance(transport._pool._network_backend, net_transport._RecordingBackend)
                   for transport in proxied)


def test_cached_client_transports_carry_sdk_pool_limits(monkeypatch):
    """The cached-client transports forward SDK-equivalent pool limits — an
    explicit transport would otherwise silently downgrade openai's 1000/100
    defaults to the httpx 100/20 defaults."""
    _clear_proxy_env(monkeypatch)
    transports = []

    class FakeTransport:
        def __init__(self, **kwargs):
            transports.append(kwargs)

    monkeypatch.setattr(httpx, "HTTPTransport", FakeTransport)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", FakeTransport)
    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(
            DefaultHttpxClient=lambda **kw: kw,
            DefaultAsyncHttpxClient=lambda **kw: kw,
        ),
    )
    net_transport.keepalive_http_client()
    net_transport.keepalive_http_client(async_client=True)

    assert len(transports) == 2
    for kwargs in transports:
        limits = kwargs["limits"]
        assert limits.max_connections == 1000
        assert limits.max_keepalive_connections == 100
        assert limits.keepalive_expiry == 5.0


def test_cached_clients_keep_env_proxy_mounts_on_proxied_installs(monkeypatch):
    """With HTTP(S)_PROXY configured the cached clients are built WITHOUT an
    explicit transport: httpx enables env-proxy mounts only when no transport
    is passed, so the keepalive transport would break proxy routing."""
    monkeypatch.setattr(
        "urllib.request.getproxies", lambda: {"https": "http://127.0.0.1:3128"}
    )
    sync_captured = {}
    async_captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            sync_captured.update(kwargs)

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs):
            async_captured.update(kwargs)

    def _must_not_build(**_kwargs):
        raise AssertionError("proxied installs must keep SDK default construction")

    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(
            OpenAI=FakeOpenAI,
            AsyncOpenAI=FakeAsyncOpenAI,
            DefaultHttpxClient=_must_not_build,
            DefaultAsyncHttpxClient=_must_not_build,
        ),
    )
    LLMClient._new_remote_client(_target())
    LLMClient(api_key="test-key")._get_async_remote_client(_target())

    assert "http_client" not in sync_captured
    assert "http_client" not in async_captured
    assert sync_captured.get("max_retries") == 0
    assert async_captured.get("max_retries") == 0


def test_env_proxies_detection_ignores_no_proxy_alone(monkeypatch):
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"no": "localhost"})
    assert net_transport.env_proxies_configured() is False
    monkeypatch.setattr(
        "urllib.request.getproxies",
        lambda: {"no": "localhost", "https": "http://127.0.0.1:3128"},
    )
    assert net_transport.env_proxies_configured() is True


def test_system_only_proxy_with_empty_env_disables_keepalive_client(monkeypatch):
    """A system-proxy install (macOS SystemConfiguration / Windows registry —
    surfaced by urllib.request.getproxies() with NO proxy env vars) must keep
    SDK default construction: the detection mirrors httpx, so the explicit
    transport is skipped and the install keeps its only working egress."""
    for name in (
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
        "http_proxy", "https_proxy", "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "urllib.request.getproxies", lambda: {"http": "http://sysproxy.local:8080"}
    )
    assert net_transport.env_proxies_configured() is True
    assert net_transport.keepalive_http_client() is None
    assert net_transport.keepalive_http_client(async_client=True) is None


def test_transport_factory_survives_httpx_without_socket_options(monkeypatch):
    """httpx < 0.25 has no socket_options parameter (the dependency pin is a
    bare httpx): the factory retries without it — keepalive tuning silently
    absent — instead of raising TypeError at every remote client build."""
    built = []

    class OldTransport:
        def __init__(self, **kwargs):
            if "socket_options" in kwargs:
                raise TypeError(
                    "__init__() got an unexpected keyword argument 'socket_options'"
                )
            built.append(kwargs)

    monkeypatch.setattr(httpx, "HTTPTransport", OldTransport)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", OldTransport)

    transport = net_transport.remote_httpx_transport(trust_env=False)
    async_transport = net_transport.remote_httpx_transport(True)

    assert isinstance(transport, OldTransport)
    assert isinstance(async_transport, OldTransport)
    assert len(built) == 2
    assert all("socket_options" not in kwargs for kwargs in built)
    assert built[0]["trust_env"] is False


def test_keepalive_client_falls_back_to_none_when_default_client_rejects_transport(monkeypatch):
    """A Default client class that rejects the transport kwarg (a future SDK
    generation) degrades to SDK default construction (None) instead of
    failing the LLM client build."""
    _clear_proxy_env(monkeypatch)

    def rejecting_default_client(**_kwargs):
        raise TypeError("unexpected keyword argument 'transport'")

    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(
            DefaultHttpxClient=rejecting_default_client,
            DefaultAsyncHttpxClient=rejecting_default_client,
        ),
    )
    assert net_transport.keepalive_http_client() is None
    assert net_transport.keepalive_http_client(async_client=True) is None


def test_cached_client_without_default_classes_still_builds(monkeypatch):
    """An openai SDK build without the Default client classes: the cached
    client is still constructed (max_retries=0), just without an explicit
    http_client — keepalive tuning absent, construction never fails."""
    _clear_proxy_env(monkeypatch)
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI),
    )
    client = LLMClient._new_remote_client(_target())

    assert isinstance(client, FakeOpenAI)
    assert captured.get("max_retries") == 0
    assert "http_client" not in captured


def test_web_search_openai_client_carries_keepalive_transport(monkeypatch):
    """Q16 coverage: the web-search OpenAI client construction rides the
    shared keepalive transport (the anthropic web-search client is a
    disclosed residual)."""
    _clear_proxy_env(monkeypatch)
    captured = {}
    built_clients = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeDefaultHttpxClient:
        def __init__(self, **kwargs):
            built_clients.append(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(OpenAI=FakeOpenAI, DefaultHttpxClient=FakeDefaultHttpxClient),
    )
    net_transport.web_search_openai_client(
        api_key="k", base_url="https://openrouter.ai/api/v1", timeout=30.0,
    )

    assert captured["max_retries"] == 0
    assert captured["timeout"] == 30.0
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert isinstance(captured["http_client"], FakeDefaultHttpxClient)
    assert len(built_clients) == 1
    assert isinstance(built_clients[0].get("transport"), httpx.HTTPTransport)


@pytest.mark.parametrize("proxied", [False, True], ids=["keepalive_transport", "proxy_routed"])
def test_a_web_search_client_that_refuses_redirects_holds_it_on_its_own_http_client(monkeypatch, proxied):
    """DeepSeek Search: openai<2 sends no per-request redirect option, so the real SDK's client itself sends one
    request and returns the 307, on the keepalive transport and through a proxy-routed install's env proxy."""
    import openai

    _clear_proxy_env(monkeypatch)
    if proxied:
        monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": "http://127.0.0.1:9"})
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    sent = []
    init = httpx.HTTPTransport.__init__

    def built(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.test_proxy = kwargs.get("proxy")

    def handle_request(self, request):  # every transport, explicit or built by httpx: nothing leaves the process
        sent.append((str(request.url), self.test_proxy is not None))
        return httpx.Response(307, headers={"location": "https://elsewhere.invalid/"}, request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "__init__", built)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    client = net_transport.web_search_openai_client(api_key="k", base_url="https://search.invalid/v1",
                                                    follow_redirects=False)
    with pytest.raises(openai.APIStatusError) as refused:
        client.post("/tools/search", cast_to=httpx.Response, body={"query": "q"})
    assert refused.value.status_code == 307 and sent == [("https://search.invalid/v1/tools/search", proxied)]


def test_a_web_search_client_that_must_refuse_redirects_is_never_built_on_the_sdk_default(monkeypatch):
    """An SDK without a Default client would build its own, which follows redirects: refused before any send."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda **_k: pytest.fail("never built")))
    with pytest.raises(RuntimeError, match="refuses redirects"):
        net_transport.web_search_openai_client(api_key="k", base_url="https://search.invalid/v1", follow_redirects=False)


def test_llm_openrouter_web_search_routes_through_net_transport_seam(monkeypatch):
    """Call-site wiring: llm.py's openrouter web-search server tool builds its
    client through net_transport.web_search_openai_client (seam assertion —
    no private httpx internals)."""
    from ouroboros import llm as llm_mod
    from ouroboros import net_transport as nt_mod

    recorded = {}

    def seam(**kwargs):
        recorded.update(kwargs)
        raise RuntimeError("seam sentinel")

    monkeypatch.setattr(nt_mod, "web_search_openai_client", seam)
    with patch.object(llm_mod, "_physical_candidate", side_effect=AssertionError):
        try:
            llm_mod.openrouter_web_search_server_tool(
                api_key="k", model="openai/gpt-5.5", query="q",
                search_context_size="low", timeout=12.0,
            )
        except RuntimeError as exc:
            assert "seam sentinel" in str(exc)
        else:
            raise AssertionError("client construction seam was not reached")

    assert recorded["api_key"] == "k"
    assert recorded["base_url"] == "https://openrouter.ai/api/v1"
    assert recorded["timeout"] == 12.0


def test_tools_web_search_routes_through_net_transport_seam(monkeypatch):
    """Call-site wiring: tools/search.py's OpenAI web-search leg builds its
    client through net_transport.web_search_openai_client. The backend pin
    'openai' keeps the failure path hermetic (no cascade to ddgs)."""
    from types import SimpleNamespace

    from ouroboros import net_transport as nt_mod
    from ouroboros.tools import search as search_mod

    recorded = {}

    def seam(**kwargs):
        recorded.update(kwargs)
        raise RuntimeError("seam sentinel")

    monkeypatch.setenv("OUROBOROS_WEBSEARCH_BACKEND", "openai")
    monkeypatch.setattr(nt_mod, "web_search_openai_client", seam)
    monkeypatch.setattr(
        search_mod,
        "_search_target",
        lambda *_args: {"api_key": "key", "base_url": "https://api.test/v1"},
    )
    ctx = SimpleNamespace(task_metadata={}, pending_events=[], task_id="")

    result = search_mod._web_search(ctx, "seam query")

    assert recorded["api_key"] == "key"
    assert recorded["base_url"] == "https://api.test/v1"
    assert isinstance(recorded["timeout"], float)
    assert "seam sentinel" in result


def test_mandatory_proxy_reaches_sync_async_and_recovery_probe(monkeypatch):
    """An unroutable origin is reachable only through this test's local HTTP proxy."""
    import asyncio
    import json
    import threading
    import urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from types import SimpleNamespace

    from ouroboros.llm_ollama import is_ollama
    from ouroboros.llm_probe import upstream_transport_reachable

    requests = []

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            requests.append(("HEAD", self.path))
            self.send_response(204)
            self.end_headers()

        def do_GET(self):
            requests.append(("GET", self.path))
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            requests.append(("POST", self.path))
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply = json.dumps({
                "id": "fixture", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"},
                             "finish_reason": "stop"}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            proxy_url = f"http://127.0.0.1:{proxy.server_port}"
            _clear_proxy_env(monkeypatch)
            monkeypatch.setenv("http_proxy", proxy_url)
            monkeypatch.setenv("https_proxy", proxy_url)
            monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
            # ``env_proxies_configured`` reads the proxy this test configures, as httpx does (no system proxy).
            monkeypatch.setattr("urllib.request.getproxies", urllib.request.getproxies_environment)
            monkeypatch.setenv(net_transport.MODEL_PROXY_REQUIRED_ENV, "1")
            target = _target() | {
                "base_url": "http://model.invalid/v1", "provider": "openai-compatible",
            }
            message = {"role": "user", "content": "fixture"}

            sdk, http = net_transport.make_no_proxy_client(target, timeout=2)
            with http:
                reply = sdk.chat.completions.create(model="fixture", messages=[message])
                assert reply.choices[0].message.content == "OK"

            async def ask():
                sdk, http = net_transport.make_no_proxy_async_client(target, timeout=2)
                async with http:
                    reply = await sdk.chat.completions.create(model="fixture", messages=[message])
                    assert reply.choices[0].message.content == "OK"

            asyncio.run(ask())
            llm = SimpleNamespace(
                _resolve_remote_target=lambda _model: target, _no_proxy_timeout=LLMClient._no_proxy_timeout,
            )
            # This proxy would return 204 without contacting the origin. No probe is sent over plaintext.
            assert upstream_transport_reachable(llm, "openai-compatible::fixture", timeout=2) == {}
            assert is_ollama(
                {**target, "base_url": "http://model.internal/v1",
                 "continue_unconfirmed": "http://model.internal/v1", "settings_test": True},
                no_proxy=True, before_send=True,
            ) is False
            assert requests == [
                ("POST", "http://model.invalid/v1/chat/completions"),
                ("POST", "http://model.invalid/v1/chat/completions"),
                ("GET", "http://model.internal/api/version"),
                ("GET", "http://model.internal/props"),
                ("GET", "http://model.internal/api/v0/models"),
            ]

            # A model engine of the person's own that this process still reaches directly keeps its ordinary
            # client: recorded connections, so cut, and the queue reads the same fact.
            from ouroboros import model_concurrency

            own = target | {"base_url": f"http://127.0.0.1:{proxy.server_port}/v1",
                            "ollama_record": {"protocol": "ollama", "local_model": True}, "ollama_probe_no_proxy": True}
            _, direct_http = net_transport.make_no_proxy_client(own, timeout=2)
            with direct_http:
                assert isinstance(direct_http._transport._pool._network_backend, net_transport._RecordingBackend)

            async def check_direct_async():
                _, client = net_transport.make_no_proxy_async_client(own, timeout=2)
                async with client:
                    assert isinstance(client._transport._pool._network_backend, net_transport._RecordingAsyncBackend)

            asyncio.run(check_direct_async())
            assert net_transport.reaches_directly(own) and model_concurrency._local_engine(False, own)
            assert not net_transport.reaches_directly(target)
            with httpx.Client(trust_env=True) as client:
                assert net_transport.proxy_may_answer(client, "http://model.invalid/v1")
                assert not net_transport.proxy_may_answer(client, "https://model.invalid/v1")
                assert not net_transport.proxy_may_answer(client, "http://localhost/v1")
        finally:
            proxy.shutdown()
            thread.join()


@pytest.mark.parametrize("required", [False, True])
def test_recovery_of_loopback_model_not_listed_in_no_proxy(monkeypatch, tmp_path, required):
    import httpcore

    from ouroboros import capability_evidence as ce
    from ouroboros.llm_probe import upstream_transport_reachable
    from tests._ollama import TARGET

    monkeypatch.setattr("httpx._utils.getproxies", lambda: {"http": "http://proxy.invalid", "no": "127.0.0.1"})
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "capability-evidence")
    if required:
        monkeypatch.setenv(net_transport.MODEL_PROXY_REQUIRED_ENV, "1")
    else:
        monkeypatch.delenv(net_transport.MODEL_PROXY_REQUIRED_ENV, raising=False)
    target = {**TARGET, "base_url": "http://127.0.0.2:11434/v1"}
    seen = []

    def reply(transport, request):  # keep the real client's mounts; replace only the network exchange
        assert not isinstance(transport._pool, httpcore.HTTPProxy)
        seen.append((request.method, request.url.path))
        payload = {"/api/version": {"version": "0.40.16"},
                   "/api/show": {"model_info": {"general.architecture": "text"}, "capabilities": ["completion"]}}
        return httpx.Response(200, json=payload[request.url.path])

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    llm = types.SimpleNamespace(_resolve_remote_target=lambda _: target, _no_proxy_timeout=LLMClient._no_proxy_timeout)
    observed = upstream_transport_reachable(llm, target["requested_model"], timeout=2)
    assert observed["program"] == "ollama" and observed["model"] == target["resolved_model"]
    assert seen == [("GET", "/api/version"), ("POST", "/api/show")]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_without_the_required_proxy_flag_a_one_shot_client_reads_no_proxy_and_keeps_its_direct_transport(
    monkeypatch, asynchronous
):
    """Flag unset: a one-shot client is built as before the flag existed, whatever the environment's proxies, for a
    remote route and for the person's own model alike, and reads no proxy to decide it (a forked worker's send
    discovers no system proxy: ``utils.transport_no_proxy``)."""
    import asyncio

    build = net_transport.make_no_proxy_async_client if asynchronous else net_transport.make_no_proxy_client
    recording = {net_transport._RecordingAsyncBackend, net_transport._RecordingBackend}

    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")  # what httpx would mount; none is mounted
    monkeypatch.delenv(net_transport.MODEL_PROXY_REQUIRED_ENV, raising=False)
    monkeypatch.setattr(net_transport, "env_proxies_configured",
                        lambda: pytest.fail("a proxy read without the flag"))

    for route, own in (({}, False), ({"provider": "openai-compatible", "base_url": "https://192.168.1.50:11434"}, True)):
        _sdk, http = build(_target() | route, timeout=2)
        try:
            backend = http._transport._pool._network_backend
            assert http._mounts == {}
            assert type(backend) in recording if own else type(backend) not in recording
        finally:
            asyncio.run(http.aclose()) if asynchronous else http.close()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_required_proxy_outranks_the_sends_own_no_proxy_read(monkeypatch, asynchronous):
    """``OUROBOROS_MODEL_PROXY_REQUIRED=1`` beside the send's own no-proxy read (a forked worker's,
    ``utils.transport_no_proxy``): the Ollama client of a non-loopback server takes no explicit transport, so httpx
    mounts the environment proxy, and the queue reads the same fact (``net_transport.reaches_directly``). A loopback
    address stays direct; without the flag both read as before."""
    import asyncio

    from ouroboros import llm_ollama, model_concurrency

    _clear_proxy_env(monkeypatch)
    proxy = "http://proxy.invalid:3128"
    monkeypatch.setenv("HTTPS_PROXY", proxy)  # what httpx mounts from the environment
    monkeypatch.setattr("urllib.request.getproxies", lambda: {"https": proxy})  # what ``env_proxies_configured`` reads
    lan = {"provider": "openai-compatible", "base_url": "https://192.168.1.50:11434", "api_key": "k",
           "ollama_record": {"protocol": "ollama", "local_model": True}, "ollama_probe_no_proxy": True}
    loopback = {**lan, "base_url": "https://127.0.0.1:11434"}
    recording = net_transport._RecordingAsyncBackend if asynchronous else net_transport._RecordingBackend

    def sends_through(target):  # ``target``'s client options and the transport their client sends it through
        options = llm_ollama._client_options(target, True, 5.0, async_client=asynchronous)
        client = (httpx.AsyncClient if asynchronous else httpx.Client)(**options)
        try:
            return options, client._transport_for_url(httpx.URL(target["base_url"] + "/api/version"))
        finally:
            asyncio.run(client.aclose()) if asynchronous else client.close()

    monkeypatch.delenv(net_transport.MODEL_PROXY_REQUIRED_ENV, raising=False)
    for target in (lan, loopback):  # without the flag the send's own read reaches both directly: cut and queued
        options, transport = sends_through(target)
        assert options["trust_env"] is False and type(transport._pool._network_backend) is recording
        assert net_transport.reaches_directly(target, True) and model_concurrency._local_engine(False, target)

    monkeypatch.setenv(net_transport.MODEL_PROXY_REQUIRED_ENV, "1")
    options, transport = sends_through(lan)
    assert options["trust_env"] is True and "transport" not in options
    assert type(transport._pool).__name__ == ("AsyncHTTPProxy" if asynchronous else "HTTPProxy")
    assert not net_transport.reaches_directly(lan, True) and not model_concurrency._local_engine(False, lan)
    options, transport = sends_through(loopback)
    assert type(transport._pool._network_backend) is recording
    assert net_transport.reaches_directly(loopback, True) and model_concurrency._local_engine(False, loopback)


@pytest.mark.parametrize(("scheme", "exceptions", "direct"), [
    ("http", "", True), ("https", "", False), ("https", "192.168.1.50", True),
])
def test_required_proxy_agrees_with_the_clients_mount_for_this_server(monkeypatch, scheme, exceptions, direct):
    from ouroboros import model_concurrency

    proxies = {"https": "http://proxy.invalid:3128", "no": exceptions}
    monkeypatch.setattr("httpx._utils.getproxies", lambda: proxies)
    monkeypatch.setenv(net_transport.MODEL_PROXY_REQUIRED_ENV, "1")
    target = {**_target(), "provider": "openai-compatible", "base_url": f"{scheme}://192.168.1.50:11434/v1",
              "ollama_record": {"protocol": "ollama", "local_model": True}, "ollama_probe_no_proxy": True}
    url = httpx.URL(target["base_url"])
    with httpx.Client(trust_env=True) as ordinary:
        assert (ordinary._transport_for_url(url) is ordinary._transport) == direct
    assert model_concurrency._local_engine(False, target) == direct
    _sdk, client = net_transport.make_no_proxy_client(target, timeout=2)
    with client:
        assert (client._transport_for_url(url) is client._transport) == direct
        if direct:
            assert isinstance(client._transport._pool._network_backend, net_transport._RecordingBackend)


@pytest.mark.parametrize("async_client", [False, True], ids=["sync", "async"])
def test_a_direct_transport_trusts_the_environments_certificate_paths_only_under_the_required_proxy(
        monkeypatch, tmp_path, async_client):
    """A launcher that requires its proxy also has the environment's certificate paths trusted on a direct route,
    as the proxied route and the Ollama client trust them: ``SSL_CERT_FILE`` naming no file stops that transport's
    construction. Without the flag the direct transport reads no environment, as before the flag existed."""
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "absent.pem"))
    target = _target() | {"provider": "openai-compatible", "base_url": "https://192.168.1.50:11434/v1"}

    monkeypatch.delenv(net_transport.MODEL_PROXY_REQUIRED_ENV, raising=False)
    direct = net_transport._one_shot_model_transport(target, async_client=async_client)
    assert direct["trust_env"] is False and direct["mounts"] == {} and direct["transport"] is not None

    monkeypatch.setenv(net_transport.MODEL_PROXY_REQUIRED_ENV, "1")
    with pytest.raises(FileNotFoundError):
        net_transport._one_shot_model_transport(target, async_client=async_client)


@contextlib.contextmanager
def _model_server(routes, seen, tls=None):
    """A local server answering ``routes`` (path to JSON body) and recording each request's target: an origin, over
    TLS with ``tls=(cert, key)``, or, addressed by absolute URI, a plain forward proxy. Only the exchange is local."""
    import json
    import ssl
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            seen.append(self.path)
            body = routes.get(urlsplit(self.path).path)
            reply = json.dumps(body).encode()
            self.send_response(404 if body is None else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    class Quiet(ThreadingHTTPServer):
        def handle_error(self, *_args):  # a refused handshake is the expected negative case
            pass

    with Quiet(("127.0.0.1", 0), Handler) as server:
        if tls:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*map(str, tls))
            server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.parametrize("route", ["direct-private-ca", "proxied"])
def test_required_proxy_metadata_reads_return_the_window_on_the_sends_route(monkeypatch, tmp_path, route):
    """``OUROBOROS_MODEL_PROXY_REQUIRED=1``: the model listing and its fallback root reader
    (``server_window.read_metadata_window``, ``read_root_window``) answer with the server's window on the send's own
    route. A loopback server absent from ``NO_PROXY`` is read directly over TLS verified against the launcher's
    ``SSL_CERT_FILE`` (another CA there refuses it); a remote one through the environment's proxy."""
    import json
    import pathlib
    import urllib.request

    from ouroboros import config
    from ouroboros import server_window as sw
    from tests._throwaway_ca import throwaway_ca

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.delenv("OUROBOROS_EXTRA_CA_BUNDLE", raising=False)
    monkeypatch.setattr(net_transport, "_merged_bundle_cache", {})
    monkeypatch.setattr("ouroboros.vision_routing.record_catalog_image_input", lambda *_a, **_k: None)
    _clear_proxy_env(monkeypatch)
    monkeypatch.setattr("urllib.request.getproxies", urllib.request.getproxies_environment)
    monkeypatch.setenv(net_transport.MODEL_PROXY_REQUIRED_ENV, "1")
    props = json.loads((pathlib.Path(__file__).parent / "fixtures" / "server_windows" / "llama-b12421-props.json")
                       .read_text(encoding="utf-8"))
    routes = {"/v1/models": {"data": [{"id": "listed", "max_model_len": 64000}, {"id": "qwen-stand"}]},
              "/props": props}
    seen = []

    def window(base_url, model):
        return sw.read_metadata_window(f"openai-compatible::{model}", base_url, "synthetic",
                                       provider="openai-compatible", evidence_root=tmp_path / "evidence")

    if route == "proxied":
        with _model_server(routes, seen) as port:
            monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{port}")
            monkeypatch.setenv("NO_PROXY", "localhost")
            base_url = "http://model.internal/v1"
            assert window(base_url, "listed") == (64000, sw.SOURCE_SERVER_METADATA)
            assert window(base_url, "qwen-stand") == (80_000, sw.SOURCE_SERVER_METADATA)
        assert seen == ["http://model.internal/v1/models", "http://model.internal/v1/models",
                        "http://model.internal/props"]
        return

    ca, cert, key = throwaway_ca(tmp_path / "ca")
    other, _cert, _key = throwaway_ca(tmp_path / "other", "ouroboros other test ca")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")  # never taken: a loopback server is read directly
    with _model_server(routes, seen, tls=(cert, key)) as port:
        base_url = f"https://127.0.0.1:{port}/v1"
        monkeypatch.setenv("SSL_CERT_FILE", str(ca))
        assert window(base_url, "listed") == (64000, sw.SOURCE_SERVER_METADATA)
        assert window(base_url, "qwen-stand") == (80_000, sw.SOURCE_SERVER_METADATA)
        monkeypatch.setenv("SSL_CERT_FILE", str(other))
        assert window(base_url, "listed") == (0, "")
    assert seen == ["/v1/models", "/v1/models", "/props"]
