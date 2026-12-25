"""Lane C2 contracts: the covered remote httpx LLM client classes (cached,
of one call, web-search OpenAI) are built on the shared keepalive transport
factory; unsupported platforms fall back to the safe minimum; proxy-routed
installs keep env-proxy mounts, for every send and for what is read about its
server, whoever asks, and a child forked on macOS never asks the system."""

from __future__ import annotations

import contextlib
import socket
import sys
import types
import urllib.request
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
from tests._proxies import PROCESSES, behind_a_proxy, windows_settings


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


def _way(client, url):
    """The proxy ``client`` sends ``url`` through ("" for none) and whether a send there can be cut."""
    pool = client._transport_for_url(httpx.URL(url))._pool
    proxy = getattr(pool, "_proxy_url", None)
    return proxy.host.decode() if proxy else "", isinstance(pool._network_backend, net_transport._RecordingBackend)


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


def test_transport_factory_forwards_limits_and_leaves_trust_to_httpx(monkeypatch):
    """The factory forwards limits into the httpx transports (an explicit
    transport is used as-is, so Client-level settings never reach the pool) and
    asks for no isolation from the environment's certificate paths."""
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

    net_transport.remote_httpx_transport()
    net_transport.remote_httpx_transport(True, limits=limits)

    assert "limits" not in sync_kwargs[0]
    assert sync_kwargs[0]["socket_options"]
    assert async_kwargs[0]["limits"] is limits
    assert not any("trust_env" in kwargs for kwargs in (sync_kwargs[0], async_kwargs[0]))


def test_a_direct_client_of_one_call_carries_the_keepalive_transport(monkeypatch):
    _clear_proxy_env(monkeypatch)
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


def test_a_direct_async_client_of_one_call_carries_the_keepalive_transport(monkeypatch):
    _clear_proxy_env(monkeypatch)
    captured = {}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    with patch("openai.AsyncOpenAI"), patch("httpx.AsyncClient", FakeAsyncClient):
        LLMClient._make_no_proxy_async_client(_target())

    assert captured.get("trust_env") is False
    assert captured.get("mounts") == {}
    assert isinstance(captured.get("transport"), httpx.AsyncHTTPTransport)


def test_direct_transports_of_one_call_keep_httpx_pool_defaults(monkeypatch):
    """A direct client of one call does not override the per-call httpx pool defaults."""
    _clear_proxy_env(monkeypatch)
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


@pytest.mark.parametrize(("server", "https", "http"), [
    ("socks=127.0.0.1:1080", ("socks5h", 1080), ("socks5h", 1080)),
    ("https=127.0.0.1:8080;socks=127.0.0.1:1080", ("http", 8080), ("socks5h", 1080)),
    ("http=127.0.0.1:8080;https=127.0.0.1:8080;socks=127.0.0.1:1080", ("http", 8080), ("http", 8080)),
    ("127.0.0.1:8080", ("http", 8080), ("http", 8080)),
])
def test_a_socks_proxy_of_windows_carries_every_client(monkeypatch, server, https, http):
    """Python writes a SOCKS proxy of Windows' settings as ``socks4://``, which httpx cannot build a client for: with one
    alone no list of models came, and beside a proxy for https alone every call to a model failed. Every client takes
    it as SOCKS5 now: the SDK's, that of one call, a plain one such as the lists, GigaChat's library and MCP build."""
    windows_settings(monkeypatch, server)
    assert net_transport.configured_proxies() == {
        scheme: "{}://127.0.0.1:{}".format(*way) for scheme, way in (("http", http), ("https", https))}
    lists = httpx.AsyncClient(mounts=net_transport.LOOPBACK_MOUNTS)
    main, (_sdk, one_call) = LLMClient._new_remote_client(_target()), net_transport.make_no_proxy_client(_target(), 5)
    for client in (main._client, one_call, httpx.Client(), lists):
        for url, way in (("https://openrouter.ai/api/v1", https), ("http://model.example/v1", http)):
            proxy = client._transport_for_url(httpx.URL(url))._pool._proxy_url
            assert (proxy.scheme.decode(), proxy.port) == way, (client, url)
    here = lists._transport_for_url(httpx.URL("http://127.0.0.1:11434/v1"))._pool
    assert getattr(here, "_proxy_url", None) is None  # a server on this computer is still asked directly


@pytest.mark.skipif(sys.platform != "win32", reason="Python reads this registry on Windows alone")
def test_windows_own_reading_is_the_corrected_one(monkeypatch):
    import winreg

    settings = {"ProxyEnable": 1, "ProxyServer": "socks=127.0.0.1:1080"}
    monkeypatch.setattr(winreg, "OpenKey", lambda *_: types.SimpleNamespace(Close=lambda: None))
    monkeypatch.setattr(winreg, "QueryValueEx", lambda _key, name: (settings[name], 1))
    assert urllib.request.getproxies_registry()["https"] == "socks5h://127.0.0.1:1080"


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

    transport = net_transport.remote_httpx_transport()
    async_transport = net_transport.remote_httpx_transport(True)

    assert isinstance(transport, OldTransport)
    assert isinstance(async_transport, OldTransport)
    assert len(built) == 2
    assert all("socket_options" not in kwargs for kwargs in built)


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


def test_a_client_of_one_call_reaches_an_origin_only_the_proxy_can(monkeypatch):
    """An unroutable origin is reachable only through this test's local HTTP proxy: a review's or a picture's send gets
    there, as Main's does. The proxy's plaintext answer never proves that the origin is back."""
    import asyncio
    import json
    import threading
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
            behind_a_proxy(monkeypatch, f"http://127.0.0.1:{proxy.server_port}")
            resolve = socket.getaddrinfo

            def only_the_proxy(host, *args, **kwargs):
                if host != "127.0.0.1":
                    raise socket.gaierror(8, f"no direct way out: {host}")
                return resolve(host, *args, **kwargs)

            monkeypatch.setattr(socket, "getaddrinfo", only_the_proxy)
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
            # This proxy would return 204 without contacting the origin: it is never asked about it.
            assert upstream_transport_reachable(llm, "openai-compatible::fixture", timeout=2) == {}
            assert is_ollama(
                {**target, "base_url": "http://model.internal/v1",
                 "continue_unconfirmed": "http://model.internal/v1", "settings_test": True}, before_send=True,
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
                            "ollama_record": {"protocol": "ollama", "local_model": True}}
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
        finally:
            proxy.shutdown()
            thread.join()


def test_recovery_of_loopback_model_not_listed_in_no_proxy(monkeypatch, tmp_path):
    import httpcore

    from ouroboros import capability_evidence as ce
    from ouroboros.llm_probe import upstream_transport_reachable
    from tests._ollama import TARGET

    behind_a_proxy(monkeypatch, exceptions="127.0.0.1")
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "capability-evidence")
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


def test_recovery_asks_through_the_tunnel_and_never_takes_a_plaintext_proxys_word(monkeypatch):
    """Whether a provider is back is asked on the send's own way: through the proxy's tunnel, where only the provider
    can answer. A proxy could answer a plaintext question for the server, so a LAN model server is asked itself."""
    import httpcore

    from ouroboros.llm_probe import upstream_transport_reachable

    behind_a_proxy(monkeypatch)
    asked = []

    def reply(transport, request):  # keep the real client's mounts; replace only the network exchange
        asked.append((str(request.url), isinstance(transport._pool, httpcore.HTTPProxy)))
        return httpx.Response(204)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    tunnel, lan = "https://provider.invalid/v1", "http://runner.lan:8080/v1"
    for base_url in (tunnel, lan):
        target = _target() | {"provider": "openai-compatible", "base_url": base_url}
        llm = types.SimpleNamespace(_resolve_remote_target=lambda _, target=target: target,
                                    _no_proxy_timeout=LLMClient._no_proxy_timeout)
        assert upstream_transport_reachable(llm, "openai-compatible::fixture", timeout=2)["kind"] == "upstream_http"
    assert asked == [(tunnel, True), (lan, False)]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@PROCESSES
def test_every_client_of_a_provider_goes_the_way_of_mains_cached_one(monkeypatch, forked, system, asynchronous):
    """One rule for a send and for what is read about its server (``net_transport.reaches_directly``), whoever asks: the
    client of one call that reviews and pictures take, the Ollama lane's, the readers' and the queue go where Main's
    cached client goes. That is through the installation's proxy, and directly to this computer and to an exception,
    whether ``NO_PROXY`` names it or the system's own list; a send to an own server there can be cut. A child that may
    not ask the system takes the proxy that its environment names; where only the system has one it goes directly."""
    import asyncio

    from ouroboros import llm_ollama, model_concurrency

    behind_a_proxy(monkeypatch, forked=forked, system=system, exceptions="192.168.1.60,gateway.invalid")
    router, plain = LLMClient(api_key="fixture-key"), httpx.AsyncClient if asynchronous else httpx.Client
    build = net_transport.make_no_proxy_async_client if asynchronous else net_transport.make_no_proxy_client

    def way(client, base_url):
        try:
            return _way(client, base_url)
        finally:
            asyncio.run(client.aclose()) if asynchronous else client.close()

    for base_url, own, excepted in (
        ("https://openrouter.ai/api/v1", False, False), ("https://gateway.invalid/v1", False, True),
        ("https://192.168.1.50:11434/v1", True, False), ("http://192.168.1.60:11434/v1", True, True),
        ("http://127.0.0.1:11434/v1", True, True),
    ):
        target = _target() | {"base_url": base_url} | ({"provider": "openai-compatible"} if own else {})
        direct = excepted or (forked and system)
        expected = ("" if direct else "proxy.invalid", own and direct)
        assert net_transport.reaches_directly(target) is direct, base_url
        cached = (router._get_async_remote_client if asynchronous else router._get_remote_client)(target)
        assert way(cached._client, base_url) == expected, base_url
        assert way(build(target, timeout=2)[1], base_url) == expected, base_url
        assert way(plain(**net_transport.model_read_client_options(target)), base_url)[0] == expected[0], base_url
        if own:
            stated = target | {"ollama_record": {"protocol": "ollama", "local_model": True}}
            options = llm_ollama._client_options(stated, 5.0, async_client=asynchronous)
            assert way(plain(**options), base_url) == expected, base_url
            assert model_concurrency._local_engine(False, stated) is direct


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_kept_client_follows_the_proxy_a_person_switches_under_a_living_process(monkeypatch, asynchronous):
    """A proxy program is quit or started between two turns of a conversation: the next send takes the way there is."""
    router = LLMClient(api_key="fixture-key")

    def kept():
        client = (router._get_async_remote_client if asynchronous else router._get_remote_client)(_target())
        return client, _way(client._client, _target()["base_url"])[0]

    behind_a_proxy(monkeypatch, system=True)
    through, way = kept()
    assert way == "proxy.invalid" and kept()[0] is through  # one client while nothing changes
    behind_a_proxy(monkeypatch, system=True, schemes=())
    assert kept()[1] == ""
    behind_a_proxy(monkeypatch, "http://other.invalid:3128", system=True)
    assert kept()[1] == "other.invalid"
    behind_a_proxy(monkeypatch, system=True)
    assert kept()[0] is through


@pytest.mark.parametrize(("schemes", "exceptions", "direct"), [
    (("https",), "", True), (("http",), "", False), (("all",), "", False),
    (("http",), "192.168.1.50", True), (("http",), "192.168.1.50:11434", True), (("http",), "192.168.1.50:8080", False),
])
def test_the_queue_agrees_with_the_mount_httpx_makes_for_this_server(monkeypatch, schemes, exceptions, direct):
    """A proxy for another scheme alone, or an exception for this server (its port included), leaves the person's own
    model reached directly: it keeps its queue and its sends can be cut."""
    from ouroboros import model_concurrency

    behind_a_proxy(monkeypatch, exceptions=exceptions, schemes=schemes)
    target = {**_target(), "provider": "openai-compatible", "base_url": "http://192.168.1.50:11434/v1",
              "ollama_record": {"protocol": "ollama", "local_model": True}}
    with httpx.Client() as ordinary:
        assert (_way(ordinary, target["base_url"])[0] == "") is direct
    assert model_concurrency._local_engine(False, target) is direct
    _sdk, client = net_transport.make_no_proxy_client(target, timeout=2)
    with client:
        assert _way(client, target["base_url"]) == ("" if direct else "proxy.invalid", direct)


@pytest.mark.parametrize(("exceptions", "direct"), [("10.0.0.0/8,192.168.0.0/16", True), ("10.0.0.0/8", False)])
def test_a_network_among_the_exceptions_counts_although_httpx_reads_none(monkeypatch, exceptions, direct):
    """Docker and company machines name networks in ``NO_PROXY``; ``requests``, curl and Go read them."""
    behind_a_proxy(monkeypatch, exceptions=exceptions)
    target = _target() | {"base_url": "http://192.168.1.50:11434/v1"}
    assert net_transport.reaches_directly(target) is direct
    kept = LLMClient(api_key="fixture-key")._get_remote_client(target)
    assert _way(kept._client, target["base_url"])[0] == ("" if direct else "proxy.invalid")


def test_the_web_search_client_asks_the_same_rule(monkeypatch):
    """The search leg's client goes where Main's goes, and a child that may not ask the system does not."""
    for forked, system in ((False, False), (True, False), (True, True)):
        with monkeypatch.context() as scene:
            behind_a_proxy(scene, forked=forked, system=system, exceptions="search.invalid")
            for base_url, excepted in (("https://openrouter.ai/api/v1", False), ("https://search.invalid/v1", True)):
                sdk = net_transport.web_search_openai_client(api_key="k", base_url=base_url)
                assert _way(sdk._client, base_url)[0] == ("" if excepted or system else "proxy.invalid")
                sdk.close()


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

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.do_GET()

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
def test_metadata_reads_return_the_window_on_the_sends_route(monkeypatch, tmp_path, route):
    """The model listing and its fallback root reader (``server_window.read_metadata_window``, ``read_root_window``)
    answer with the server's window on the send's own route. A loopback server absent from ``NO_PROXY`` is read directly
    over TLS verified against the environment's ``SSL_CERT_FILE`` (another CA there refuses it); a remote one through
    the environment's proxy."""
    import json
    import pathlib

    from ouroboros import config
    from ouroboros import server_window as sw
    from tests._throwaway_ca import throwaway_ca

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.delenv("OUROBOROS_EXTRA_CA_BUNDLE", raising=False)
    monkeypatch.setattr(net_transport, "_merged_bundle_cache", {})
    monkeypatch.setattr("ouroboros.vision_routing.record_catalog_image_input", lambda *_a, **_k: None)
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
            behind_a_proxy(monkeypatch, f"http://127.0.0.1:{port}", exceptions="localhost")
            base_url = "http://model.internal/v1"
            assert window(base_url, "listed") == (64000, sw.SOURCE_SERVER_METADATA)
            assert window(base_url, "qwen-stand") == (80_000, sw.SOURCE_SERVER_METADATA)
        assert seen == ["http://model.internal/v1/models", "http://model.internal/v1/models",
                        "http://model.internal/props"]
        return

    ca, cert, key = throwaway_ca(tmp_path / "ca")
    other, _cert, _key = throwaway_ca(tmp_path / "other", "ouroboros other test ca")
    behind_a_proxy(monkeypatch, "http://127.0.0.1:9")  # never taken: a loopback server is read directly
    with _model_server(routes, seen, tls=(cert, key)) as port:
        base_url = f"https://127.0.0.1:{port}/v1"
        monkeypatch.setenv("SSL_CERT_FILE", str(ca))
        assert window(base_url, "listed") == (64000, sw.SOURCE_SERVER_METADATA)
        assert window(base_url, "qwen-stand") == (80_000, sw.SOURCE_SERVER_METADATA)
        monkeypatch.setenv("SSL_CERT_FILE", str(other))
        assert window(base_url, "listed") == (0, "")
    assert seen == ["/v1/models", "/v1/models", "/props"]


@pytest.mark.parametrize("forked", [False, True], ids=["server_policy", "forked"])
def test_every_send_trusts_the_certificate_the_environment_names(monkeypatch, tmp_path, forked):
    """A provider behind a certificate that ``SSL_CERT_FILE`` and ``REQUESTS_CA_BUNDLE`` name (a company's own
    authority) answers a review and a picture as it answers Main, sync and async, on the compatible, Ollama and
    Anthropic lanes, and the readers beside them; a child that may not ask the system for a proxy trusts it too. Another
    authority there refuses all of them. The server is on this computer: a configured proxy is taken by none of them."""
    import asyncio

    import requests

    from ouroboros import llm_ollama
    from tests._throwaway_ca import throwaway_ca

    monkeypatch.delenv("OUROBOROS_EXTRA_CA_BUNDLE", raising=False)
    behind_a_proxy(monkeypatch, "http://127.0.0.1:9", forked=forked)
    ca, cert, key = throwaway_ca(tmp_path / "ca")
    other, _cert, _key = throwaway_ca(tmp_path / "other", "ouroboros other test ca")
    chat = {"id": "c", "object": "chat.completion", "created": 0, "model": "m", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}
    native = {"id": "m", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn",
              "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 3, "output_tokens": 1}}
    seen, call = [], {"model": "m", "messages": [{"role": "user", "content": "x"}]}

    async def one_call_async(target):
        sdk, http = net_transport.make_no_proxy_async_client(target, 5.0)
        async with http:
            return (await sdk.chat.completions.create(**call)).choices[0].message.content

    def main(target):  # a fresh cached client: it reads the authority where it is built
        return LLMClient()._get_remote_client(target).chat.completions.create(**call).choices[0].message.content

    def one_call(target):
        sdk, http = net_transport.make_no_proxy_client(target, 5.0)
        with http:
            return sdk.chat.completions.create(**call).choices[0].message.content

    def listed(client, target):
        with client:
            return client.get(target["base_url"] + "/models").json()["data"]

    with _model_server({"/v1/chat/completions": chat, "/v1/messages": native, "/v1/models": {"data": "ok"}}, seen,
                       tls=(cert, key)) as port:
        target = _target() | {"provider": "openai-compatible", "base_url": f"https://127.0.0.1:{port}/v1"}
        anthropic = target | {"provider": "anthropic", "resolved_model": "claude-opus-4-5",
                              "usage_model": "anthropic/claude-opus-4-5"}
        sends = {
            "Main": lambda: main(target), "one call": lambda: one_call(target),
            "one call, async": lambda: asyncio.run(one_call_async(target)),
            "Ollama": lambda: listed(httpx.Client(**llm_ollama._client_options(target, 5.0)), target),
            "a read": lambda: listed(httpx.Client(**net_transport.model_read_client_options(target)), target),
            "Anthropic": lambda: LLMClient()._chat_anthropic(
                anthropic, [{"role": "user", "content": "x"}], None, "none", 64, "auto", timeout=5.0)[0]["content"],
        }
        for authority, trusted in ((ca, True), (other, False)):
            monkeypatch.setenv("SSL_CERT_FILE", str(authority))
            monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(authority))
            for name, send in sends.items():
                if trusted:
                    assert send() == "ok", name
                else:
                    with pytest.raises(Exception) as refused:
                        send()
                    assert any(isinstance(error, (httpx.ConnectError, requests.exceptions.SSLError))
                               for error in (refused.value, refused.value.__cause__)), (name, refused.value)
    assert len(seen) == len(sends)
