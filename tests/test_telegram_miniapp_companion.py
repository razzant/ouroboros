from __future__ import annotations

import asyncio
import errno
import json
import socket
import sys
import tempfile
import time
import types
import uuid
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest


def _nonexistent_state_dir() -> Path:
    """A state_dir that provably does not exist, unique per call.

    A FIXED literal (/tmp/nonexistent-telegram-test) broke on a shared host:
    another user's run had squatted the exact name with mode 700, so stat()
    raised PermissionError where the scenario needs FileNotFoundError. A
    per-call unique name under the system tmp dir cannot be squatted and
    creates nothing.
    """
    return Path(tempfile.gettempdir()) / f"nonexistent-telegram-test-{uuid.uuid4().hex}"



SCRIPTS_DIR = Path(__file__).parents[1] / "skills" / "telegram" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import companion  # noqa: E402
import public_gateway as gateway  # noqa: E402


class FakeStream:
    def __init__(self, response: Any) -> None:
        self.response = response

    async def __aenter__(self) -> Any:
        return self.response

    async def __aexit__(self, *_args: Any) -> None:
        return None


class FakeStreamResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self.body = body

    def aiter_bytes(self):
        body = self.body

        class Iterator:
            done = False

            def __aiter__(self):
                return self

            async def __anext__(self) -> bytes:
                if self.done:
                    raise StopAsyncIteration
                self.done = True
                return body

        return Iterator()


def write_config(path: Path, **updates: Any) -> None:
    payload: dict[str, Any] = {
        "schema": 2,
        "core_port": 8765,
        "owner_chat_id": 12345,
        "button_text": "Ouroboros",
        "tunnel": "cloudflare_quick",
    }
    payload.update(updates)
    (path / companion._CONFIG_NAME).write_text(json.dumps(payload), encoding="utf-8")


def test_runtime_config_is_exact_and_has_no_user_origin(tmp_path: Path) -> None:
    state = companion._safe_state_dir(tmp_path / "state")
    write_config(state)
    assert companion.load_runtime_config(state) == {
        "core_port": 8765,
        "owner_chat_id": 12345,
        "button_text": "Ouroboros",
    }
    write_config(state, origin="http://127.0.0.1:8765")
    with pytest.raises(companion.CompanionError, match="unexpected shape"):
        companion.load_runtime_config(state)


def test_runtime_config_rejects_symlink(tmp_path: Path) -> None:
    state = companion._safe_state_dir(tmp_path / "state")
    target = tmp_path / "elsewhere.json"
    target.write_text("{}", encoding="utf-8")
    (state / companion._CONFIG_NAME).symlink_to(target)
    with pytest.raises(companion.CompanionError, match="unsafe|escaped"):
        companion.load_runtime_config(state)


def test_status_is_bounded_and_private(tmp_path: Path) -> None:
    state = companion._safe_state_dir(tmp_path / "state")
    status = companion.RuntimeStatus(state, cloudflared_version="2026.7.2")
    status.transition(
        "ready",
        "x" * 500,
        reason_code="healthy",
        public_url="https://abc.trycloudflare.com/",
    )
    path = state / companion._STATUS_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["state"] == "ready"
    assert len(payload["message"]) == 300
    assert payload["reason_code"] == "healthy"
    assert payload["updated_at_epoch"] > 0
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600


def test_singleton_waits_boundedly_and_releases(tmp_path: Path) -> None:
    state = companion._safe_state_dir(tmp_path / "state")
    first = companion.acquire_singleton(state, timeout_sec=0)
    try:
        started = time.monotonic()
        with pytest.raises(companion.CompanionError, match="still shutting down"):
            companion.acquire_singleton(state, timeout_sec=0.05)
        assert time.monotonic() - started < 0.5
    finally:
        companion.release_singleton(first)
    second = companion.acquire_singleton(state, timeout_sec=0)
    companion.release_singleton(second)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group contract")
def test_parent_lifeline_requests_stop_then_cancels_hard_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        parent = 4242
        parent_alive = [True]
        killed: list[tuple[int, int]] = []
        monkeypatch.setattr(companion.os, "getppid", lambda: parent if parent_alive[0] else 1)
        monkeypatch.setattr(companion, "_pid_alive", lambda _pid: parent_alive[0])
        monkeypatch.setattr(companion.os, "getpgrp", lambda: companion.os.getpid())
        monkeypatch.setattr(companion.os, "killpg", lambda pgid, sig: killed.append((pgid, sig)))
        stop = asyncio.Event()
        cancel, thread = companion.start_parent_lifeline(
            parent,
            asyncio.get_running_loop(),
            stop,
            hard_kill_after_sec=0.25,
        )
        parent_alive[0] = False
        await asyncio.wait_for(stop.wait(), timeout=1)
        cancel.set()
        thread.join(timeout=1)
        assert killed == []

    asyncio.run(scenario())


def test_core_health_retries_cold_boot(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = [0]

    class Bridge:
        state_dir = _nonexistent_state_dir()
        def owner_chat_id(self) -> int:
            return 12345

        def safe_for_exposure(self, owner: int) -> bool:
            return owner == 12345

    class Status:
        def transition(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    async def fake_probe_core(_port: int) -> bool:
        attempts[0] += 1
        return attempts[0] >= 3

    async def fake_wait_or_stop(_delay: float, _stop: asyncio.Event, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(companion, "probe_core", fake_probe_core)
    monkeypatch.setattr(companion, "_wait_or_stop", fake_wait_or_stop)
    ready = asyncio.run(
        companion._wait_for_core_and_owner(
            Bridge(),  # type: ignore[arg-type]
            12345,
            8765,
            Status(),  # type: ignore[arg-type]
            asyncio.Event(),
        )
    )
    assert ready is True
    assert attempts[0] == 3


def test_doh_parser_accepts_public_ipv4_and_rejects_bad_answers() -> None:
    host = "fresh-name.trycloudflare.com"
    valid = {
        "Status": 0,
        "TC": False,
        "Question": [{"name": f"{host}.", "type": 1}],
        "Answer": [
            {"name": f"{host}.", "type": 5, "data": "edge.example.net."},
            {"name": "edge.example.net.", "type": 1, "data": "104.16.230.132"},
            {"name": "edge.example.net.", "type": 1, "data": "104.16.230.132"},
            {"name": "edge.example.net.", "type": 28, "data": "2606:4700::1"},
        ],
    }
    assert gateway._parse_doh_ipv4_response(json.dumps(valid).encode(), host) == (
        "104.16.230.132",
    )

    invalid_payloads = [
        {**valid, "TC": True},
        {**valid, "Question": [{"name": "wrong.example", "type": 1}]},
        {**valid, "Answer": [{"name": host, "type": 1, "data": "127.0.0.1"}]},
        {**valid, "Answer": [{"name": host, "type": 1, "data": "224.0.0.1"}]},
        {**valid, "Answer": [{"name": host, "type": 1, "data": "not-an-ip"}]},
        {**valid, "Answer": []},
    ]
    for payload in invalid_payloads:
        with pytest.raises(gateway._PublicProbeError) as excinfo:
            gateway._parse_doh_ipv4_response(json.dumps(payload).encode(), host)
        assert not isinstance(excinfo.value, gateway._PublicHostAbsentError), payload
    with pytest.raises(gateway._PublicProbeError, match="oversized"):
        gateway._parse_doh_ipv4_response(
            b"{" + b" " * gateway._MAX_DOH_RESPONSE_BYTES + b"}",
            host,
        )


def test_doh_request_uses_literal_ip_with_cloudflare_host_and_sni(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = "fresh-name.trycloudflare.com"
    calls: list[tuple[Any, ...]] = []
    payload = json.dumps(
        {
            "Status": 0,
            "TC": False,
            "Question": [{"name": host, "type": 1}],
            "Answer": [{"name": host, "type": 1, "data": "104.16.230.132"}],
        }
    ).encode()

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeStream:
            calls.append((method, url, kwargs))
            return FakeStream(
                FakeStreamResponse(
                    headers={"content-type": "application/dns-json"},
                    body=payload,
                )
            )

    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **_kwargs: Client())
    assert asyncio.run(gateway._resolve_public_ipv4_via_doh(host, timeout_sec=1)) == (
        "104.16.230.132",
    )
    method, url, kwargs = calls[0]
    assert method == "GET"
    assert url == "https://1.1.1.1/dns-query"
    assert kwargs["params"] == {"name": host, "type": "A"}
    assert kwargs["headers"]["Host"] == "cloudflare-dns.com"
    assert kwargs["extensions"] == {"sni_hostname": "cloudflare-dns.com"}


def test_direct_gateway_probe_preserves_quick_host_and_tls_sni(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, ...]] = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeStream:
            calls.append((method, url, kwargs))
            return FakeStream(
                FakeStreamResponse(
                    headers={gateway.GATEWAY_MARKER_HEADER: "1"},
                    body=b"bootstrap",
                )
            )

    monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **_kwargs: Client())
    host = "fresh-name.trycloudflare.com"
    assert asyncio.run(
        gateway._probe_gateway_via_ipv4(host, "104.16.230.132", timeout_sec=1)
    )
    method, url, kwargs = calls[0]
    assert method == "GET"
    assert url == "https://104.16.230.132/"
    assert kwargs["headers"]["Host"] == host
    assert kwargs["extensions"] == {"sni_hostname": host}


def test_gateway_response_requires_exact_marker_status_and_bounded_body() -> None:
    async def scenario() -> None:
        marker = {gateway.GATEWAY_MARKER_HEADER: "1"}
        assert await gateway._gateway_response_ready(
            FakeStreamResponse(headers=marker, body=b"ok")
        )
        assert not await gateway._gateway_response_ready(
            FakeStreamResponse(status_code=302, headers=marker, body=b"redirect")
        )
        assert not await gateway._gateway_response_ready(
            FakeStreamResponse(headers={gateway.GATEWAY_MARKER_HEADER: "0"}, body=b"wrong")
        )
        assert not await gateway._gateway_response_ready(
            FakeStreamResponse(
                headers=marker,
                body=b"x" * (gateway._MAX_GATEWAY_RESPONSE_BYTES + 1),
            )
        )

    asyncio.run(scenario())


_LINK = "fresh-name.trycloudflare.com"
_EDGES = ["104.16.230.132", "104.16.231.132", "104.16.232.132", "104.16.233.132"]
_HANGS = None


def _answer(status: int = 200, *, marker: bool = False) -> httpx.Response:
    return httpx.Response(status, headers={gateway.GATEWAY_MARKER_HEADER: "1"} if marker else {}, text="page")


def _dns(*edges: str) -> httpx.Response:
    """Cloudflare's DNS answer for the link: its addresses, or a strict NXDOMAIN without any."""
    packet = {"Status": 0 if edges else 3, "TC": False, "Question": [{"name": _LINK, "type": 1}],
              "Answer": [{"name": _LINK, "type": 1, "data": edge} for edge in edges]}
    return httpx.Response(200, headers={"content-type": "application/dns-json"}, json=packet)


def _lookup_failure() -> httpx.ConnectError:
    error = httpx.ConnectError("lookup failed")
    error.__cause__ = socket.gaierror("no address")
    return error


@pytest.mark.parametrize(("link", "slower", "outcome", "asked"), [
    pytest.param(_answer(marker=True), {}, "READY", 1, id="marker"),
    pytest.param(_answer(), {}, "UNHEALTHY_RESPONSE", 1, id="unmarked"),
    pytest.param(httpx.ConnectError("refused"), {}, "OBSERVER_UNAVAILABLE", 1, id="refused"),
    pytest.param(httpx.ConnectTimeout("slow"),
                 {"1.1.1.1": _dns(_EDGES[0]), _EDGES[0]: httpx.ConnectError("certificate verify failed")},
                 "OBSERVER_UNAVAILABLE", 3, id="certificate-error-on-recovery"),
    pytest.param(_lookup_failure(),
                 {"1.1.1.1": _dns(*_EDGES[:2]), _EDGES[0]: _answer(530), _EDGES[1]: _answer(marker=True)},
                 "READY", 4, id="dns-failure"),
    pytest.param(httpx.ConnectTimeout("slow"), {"1.1.1.1": _dns(_EDGES[0]), _EDGES[0]: _answer(marker=True)},
                 "READY", 3, id="httpx-timeout"),
    pytest.param(_HANGS, {"1.1.1.1": (6.0, _dns(_EDGES[0])), _EDGES[0]: (6.58, _answer(marker=True))},
                 "READY", 3, id="asyncio-timeout-then-the-reported-12.58-s"),
    pytest.param(_HANGS, {"1.1.1.1": (12.0, _dns(_EDGES[0])), _EDGES[0]: (12.0, _answer(marker=True))},
                 "OBSERVER_UNAVAILABLE", 3, id="dns-spends-the-same-20-s"),
    pytest.param(httpx.ReadTimeout("slow"), {"1.1.1.1": _dns()}, "HOST_ABSENT", 2, id="name-absent"),
    pytest.param(httpx.ReadTimeout("slow"), {"1.1.1.1": _dns(*_EDGES), _EDGES[1]: _answer(530)},
                 "UNHEALTHY_RESPONSE", 6, id="unmarked-kept-at-the-limit"),
    pytest.param(httpx.ReadTimeout("slow"), {"1.1.1.1": _dns(*_EDGES)},
                 "OBSERVER_UNAVAILABLE", 6, id="nobody-answers"),
])
def test_only_a_timeout_or_dns_failure_earns_the_one_slower_pass(
    monkeypatch: pytest.MonkeyPatch, link: Any, slower: dict[str, Any], outcome: str, asked: int,
) -> None:
    """The real HTTP path and limits over scripted hosts, on a clock that only the loop moves; a host without a
    script never answers, one with a number answers after that many seconds."""
    hosts: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        answer = {_LINK: link, **slower}.get(request.url.host, _HANGS)
        delay, answer = answer if isinstance(answer, tuple) else (0.0, answer)
        await (asyncio.Event().wait() if answer is _HANGS else asyncio.sleep(delay))
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def scenario() -> tuple[str, float]:
        loop = asyncio.get_running_loop()
        now = began = loop.time()

        async def tick() -> None:
            nonlocal now
            while True:
                now += 0.01
                await asyncio.sleep(0)

        monkeypatch.setattr(loop, "time", lambda: now)
        clock = asyncio.create_task(tick())
        seen = await gateway.probe_public_gateway_once(f"https://{_LINK}/", types.SimpleNamespace(returncode=None))
        clock.cancel()
        return seen.name, now - began

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    seen, spent = asyncio.run(scenario())
    assert (seen, hosts) == (outcome, [_LINK, "1.1.1.1", *_EDGES][:asked])
    assert spent < 25, "a check outlived its two limits, 4 s and 20 s"


@pytest.mark.parametrize(("ending", "expected"), [
    ("marker", gateway.PublicProbeOutcome.READY),
    ("exit_during_dns", gateway.PublicProbeOutcome.TUNNEL_EXITED),
    ("tunnel_exit", gateway.PublicProbeOutcome.TUNNEL_EXITED),
    ("stop", gateway.ShutdownRequested),
    ("cancel", asyncio.CancelledError),
    ("error", LookupError),
])
def test_the_slower_pass_asks_every_address_at_once_and_leaves_no_task_behind(
    monkeypatch: pytest.MonkeyPatch, ending: str, expected: Any,
) -> None:
    async def scenario() -> None:
        tunnel, stop = types.SimpleNamespace(returncode=None), asyncio.Event()
        waiting: set[str] = set()
        all_waiting, answer = asyncio.Event(), asyncio.Event()

        async def quick(*_args: Any, **_kwargs: Any) -> bool:
            raise httpx.ConnectTimeout("slow")

        async def resolve(*_args: Any, **_kwargs: Any) -> tuple[str, ...]:
            if ending == "exit_during_dns":
                tunnel.returncode = 0
            return tuple(_EDGES)

        async def direct(_host: str, address: str, **_kwargs: Any) -> bool:
            assert ending != "exit_during_dns", "asked an address after the tunnel exited"
            waiting.add(address)
            if len(waiting) == len(_EDGES):
                all_waiting.set()
            try:
                await (answer if address == _EDGES[-1] else asyncio.Event()).wait()
                if ending == "error":
                    raise LookupError("not a failure to observe")
                return True
            finally:
                waiting.discard(address)

        monkeypatch.setattr(gateway, "_probe_gateway_normally", quick)
        monkeypatch.setattr(gateway, "_resolve_public_ipv4_via_doh", resolve)
        monkeypatch.setattr(gateway, "_probe_gateway_via_ipv4", direct)
        probe = asyncio.create_task(gateway.probe_public_gateway_once(f"https://{_LINK}/", tunnel, stop_event=stop))
        if ending != "exit_during_dns":
            await asyncio.wait_for(all_waiting.wait(), timeout=5)
            if ending == "tunnel_exit":
                tunnel.returncode = 1
            {"stop": stop.set, "cancel": probe.cancel}.get(ending, answer.set)()
        result, = await asyncio.wait_for(asyncio.gather(probe, return_exceptions=True), timeout=1)
        assert result is expected or type(result) is expected
        assert not waiting and asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(scenario())


def test_probe_once_splits_confirmed_absence_from_observer_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the public verdict using the HTTP responses the two observers actually deliver."""
    class Tunnel:
        returncode = None

    host = "fresh-name.trycloudflare.com"
    question = {"name": host.upper() + ".", "type": 1}
    nxdomain = {"Status": 3, "TC": False, "Question": [question]}
    httpx = gateway.httpx
    client = httpx.AsyncClient

    def probe(packet: dict | None, *, local_dns_failure: bool = True) -> gateway.PublicProbeOutcome:
        def respond(request: httpx.Request) -> httpx.Response:
            if request.url.host == host:
                error = httpx.ConnectError("connect failed", request=request)
                if local_dns_failure:
                    raise error from socket.gaierror("name lookup failed")
                raise error
            assert local_dns_failure and request.url.host == "1.1.1.1"
            assert dict(request.url.params) == {"name": host, "type": "A"}
            if packet is None:
                raise httpx.ReadTimeout("resolver timed out", request=request)
            return httpx.Response(200, headers={"content-type": "application/dns-json"}, json=packet)

        monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
        return asyncio.run(gateway.probe_public_gateway_once(f"https://{host}/", Tunnel()))

    soa = {"name": "trycloudflare.com.", "type": 6, "data": "ns.example. hostmaster.example. 1 2 3 4 5"}
    for packet in (nxdomain, {**nxdomain, "Question": [{**question, "class": 1}], "Answer": [], "Authority": [soa]}):
        assert probe(packet) is gateway.PublicProbeOutcome.HOST_ABSENT, packet

    address = {"name": host, "type": 1, "data": "104.16.230.132"}
    alias = {"name": host, "type": 5, "data": "edge.example."}
    for changes in (
        {"Status": 2}, {"Status": 5}, {"Status": "3"}, {"TC": True}, {"TC": None},
        {"Question": []}, {"Question": [question, question]}, {"Question": [{**question, "name": "other.example."}]},
        {"Question": [{**question, "name": host + ".."}]}, {"Question": [{**question, "type": 28}]},
        {"Question": [{**question, "class": 3}]}, {"Question": [{**question, "class": True}]},
        {"Answer": [address]}, {"Answer": [alias]}, {"Answer": [alias, {**address, "name": alias["data"]}]},
        {"Answer": None}, {"Answer": {}},
    ):
        assert probe({**nxdomain, **changes}) is gateway.PublicProbeOutcome.OBSERVER_UNAVAILABLE, changes
    assert probe(None) is gateway.PublicProbeOutcome.OBSERVER_UNAVAILABLE
    assert probe(nxdomain, local_dns_failure=False) is gateway.PublicProbeOutcome.OBSERVER_UNAVAILABLE


def test_is_dns_resolution_error_reads_the_installed_client_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinguish resolver failure from TCP refusal through httpcore's real exception mapping."""
    httpx = gateway.httpx
    real_dns = socket.getaddrinfo
    host = "gateway.invalid"
    resolved: list[Any] = []

    def dns(target: Any, *args: Any, **kwargs: Any) -> Any:
        if target in (host, host.encode()):
            resolved.append(target)
            raise socket.gaierror(socket.EAI_NONAME, "synthetic local resolver failure")
        assert target in ("127.0.0.1", b"127.0.0.1", "::1", b"::1"), target
        return real_dns(target, *args, **kwargs)

    async def scenario() -> None:
        async with httpx.AsyncClient(follow_redirects=False, trust_env=False, http2=False) as client:
            with pytest.raises(httpx.ConnectError) as dns_error:
                await gateway._probe_gateway_normally(client, f"https://{host}/", timeout_sec=2.0)
            assert resolved, "the real client never consulted the substitute resolver"
            assert gateway._is_dns_resolution_error(dns_error.value)

            # TCP control: a refused connect, raised where httpcore's anyio backend connects and mapped by its real
            # OSError -> ConnectError table. A closed local port is not deterministic: Windows retries the SYN until
            # the probe times out (ConnectTimeout) instead of refusing.
            with pytest.raises(httpx.ConnectError) as tcp_error:
                await gateway._probe_gateway_normally(client, "http://127.0.0.1:9/", timeout_sec=2.0)
            assert not gateway._is_dns_resolution_error(tcp_error.value)

    real_connect = anyio.connect_tcp

    async def connect(remote_host: Any, remote_port: int, *args: Any, **kwargs: Any) -> Any:
        if remote_host == "127.0.0.1":
            raise ConnectionRefusedError(errno.ECONNREFUSED, "synthetic TCP refusal")
        return await real_connect(remote_host, remote_port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", dns)
    monkeypatch.setattr(anyio, "connect_tcp", connect)
    asyncio.run(scenario())


def test_public_gateway_stop_cancels_active_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args: Any) -> None:
            return None

    class Tunnel:
        returncode = None

    async def scenario() -> None:
        stop = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_probe(*_args: Any, **_kwargs: Any) -> bool:
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()
            return False

        monkeypatch.setattr(gateway.httpx, "AsyncClient", lambda **_kwargs: Client())
        monkeypatch.setattr(gateway, "_probe_gateway_normally", slow_probe)
        task = asyncio.create_task(
            gateway.probe_public_gateway_once(
                "https://fresh-name.trycloudflare.com/",
                Tunnel(),
                stop_event=stop,
            )
        )
        await asyncio.sleep(0.01)
        stop.set()
        with pytest.raises(gateway.PublicGatewayError, match="shutdown was requested"):
            await asyncio.wait_for(task, timeout=0.5)
        await asyncio.wait_for(cancelled.wait(), timeout=0.5)

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group contract")
def test_companion_requires_host_isolated_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(companion.os, "getpid", lambda: 100)
    monkeypatch.setattr(companion.os, "getpgrp", lambda: 200)
    with pytest.raises(companion.CompanionError, match="isolated process group"):
        companion.require_isolated_process_group()


def test_legacy_lifecycle_ordering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = companion._safe_state_dir(tmp_path / "state")
    write_config(state, core_port=9012)
    events: list[Any] = []

    async def fake_probe_core(port: int, **_kwargs: Any) -> bool:
        events.append(("core", port))
        return True

    class FakeBridge:
        def __init__(self, state_dir: Path, core_port: int) -> None:
            assert state_dir == state and core_port == 9012
            self.state_dir = state_dir

        def owner_chat_id(self) -> int:
            return 12345

        def owned_owner_chat_id(self) -> None:
            return None

        async def activate(self, owner: int) -> bool:
            events.append(("bridge_activate", owner))
            return True

        def safe_for_exposure(self, owner: int) -> bool:
            return owner == 12345

        async def restore(self) -> bool:
            events.append("bridge_restore")
            return True

    class FakeTelegramClient:
        async def aclose(self) -> None:
            events.append("telegram_client_closed")

    class FakeMenu:
        bot = "7"  # the getMe identity a verified manager carries

        def __init__(self, _token: str, chat_id: int, _state: Path, *, client: Any,
                     api_root: str | None = None, bot: str = "") -> None:
            assert chat_id == 12345 and isinstance(client, FakeTelegramClient)

        async def verify_private_owner(self) -> str:
            events.append("owner_verified")
            return "@bot"

        async def install(self, url: str, text: str, *, before_mutation: Any) -> bool:
            before_mutation()
            events.append(("menu_install", url, text))
            return True

        async def restore(self, **_kwargs: Any) -> bool:
            events.append("menu_restore")
            return True

    class FakeSidecar:
        def __init__(self, _token: str, _owner: int, core_port: int, **_kwargs: Any) -> None:
            assert core_port == 9012
            self.public_url: str | None = None

        def set_public_url(self, url: str) -> None:
            self.public_url = url
            events.append(("sidecar_public", url))

        def clear_public_url(self) -> None:
            self.public_url = None
            events.append("sidecar_closed")

        def diagnostics(self) -> dict[str, int]:
            return {}

    class FakeServer:
        should_exit = False

    server_task: asyncio.Task[None] | None = None

    async def fake_start_sidecar(_sidecar: FakeSidecar):
        nonlocal server_task

        async def forever() -> None:
            await asyncio.Event().wait()

        server_task = asyncio.create_task(forever())
        events.append(("sidecar_port", 45678))
        return FakeServer(), server_task, 45678

    async def fake_ensure(state_dir: Path) -> Path:
        assert state_dir == state
        events.append("binary_verified")
        return state / "verified-cloudflared"

    class FakeTunnel:
        def __init__(self, _binary: Path, _state: Path, sidecar_port: int) -> None:
            # The only origin input is the random sidecar port, never core 9012.
            assert sidecar_port == 45678
            self.returncode: int | None = None

        async def start(self) -> None:
            events.append("tunnel_started")

        async def wait_url(self, timeout_sec: float) -> str:
            assert timeout_sec == 30
            return "https://abc.trycloudflare.com/"

        async def stop(self) -> None:
            events.append("tunnel_stopped")

    async def fake_public(url: str, _tunnel: FakeTunnel, **_kwargs: Any):
        events.append(("public_verified", url))
        return companion.PublicProbeOutcome.READY

    async def fake_monitor(
        url: str,
        _tunnel: FakeTunnel,
        context: companion._GenerationContext,
    ) -> tuple[Any, bool]:
        assert context.sidecar.public_url == url  # what tells a generation that its address was withdrawn
        events.append("ready_monitor")
        context.stop_event.set()
        return companion._GenerationResult.RECONNECT, False

    async def fake_stop_sidecar(*_args: Any) -> None:
        assert server_task is not None
        server_task.cancel()
        await asyncio.gather(server_task, return_exceptions=True)
        events.append("sidecar_stopped")

    monkeypatch.setenv("OUROBOROS_SKILL_STATE_DIR", str(state))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setattr(companion, "require_isolated_process_group", lambda: None)
    monkeypatch.setattr(companion, "probe_core", fake_probe_core)
    monkeypatch.setattr(companion, "TelegramSettingsObserver", FakeBridge)
    monkeypatch.setattr(companion.httpx, "AsyncClient", lambda **_kwargs: FakeTelegramClient())
    monkeypatch.setattr(companion, "TelegramMenuManager", FakeMenu)
    monkeypatch.setattr(companion, "TelegramProxySidecar", FakeSidecar)
    monkeypatch.setattr(companion, "start_sidecar", fake_start_sidecar)
    monkeypatch.setattr(companion, "ensure_cloudflared", fake_ensure)
    monkeypatch.setattr(companion, "QuickTunnel", FakeTunnel)
    monkeypatch.setattr(companion, "probe_public_gateway_once", fake_public)
    monkeypatch.setattr(companion, "_monitor_generation", fake_monitor)
    monkeypatch.setattr(companion, "stop_sidecar", fake_stop_sidecar)

    assert asyncio.run(companion.run()) == 0
    assert ("core", 9012) in events
    assert events.index(("public_verified", "https://abc.trycloudflare.com/")) < events.index(
        ("menu_install", "https://abc.trycloudflare.com/", "Ouroboros")
    )
    assert "menu_restore" in events
    assert "tunnel_stopped" in events
    assert "sidecar_stopped" in events


def test_disable_stops_sidecar_restores_menu_once_and_returns_to_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = companion._safe_state_dir(tmp_path / "state-disabled")
    write_config(state, core_port=9012)
    calls = {"owner": 0, "sidecar_stop": 0, "menu_restore": 0}

    class SettingsObserver:
        def __init__(self, _state: Path, _port: int) -> None: pass

    class Client:
        async def aclose(self) -> None: pass

    class Menu:
        bot = "7"

        async def restore(self, **_kwargs: Any) -> bool:
            calls["menu_restore"] += 1
            return True

    class Sidecar:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None: pass
        def clear_public_url(self) -> None: pass
        def diagnostics(self) -> dict[str, int]: return {}

    class Server:
        should_exit = False

    server_task: asyncio.Task[None] | None = None

    async def wait_owner(*_args: Any, **_kwargs: Any):
        calls["owner"] += 1
        if calls["owner"] == 1:
            return 12345, Menu()
        raise companion.ShutdownRequested("idle after disable")

    async def start_sidecar(_sidecar: Sidecar):
        nonlocal server_task
        server_task = asyncio.create_task(asyncio.Event().wait())
        return Server(), server_task, 45678

    async def stop_sidecar(*_args: Any) -> None:
        if len(_args) >= 3 and _args[2] is None:
            return
        calls["sidecar_stop"] += 1
        assert server_task is not None
        server_task.cancel()
        await asyncio.gather(server_task, return_exceptions=True)

    async def disabled_generation(*_args: Any, **_kwargs: Any):
        return companion._GenerationResult.DISABLED

    monkeypatch.setenv("OUROBOROS_SKILL_STATE_DIR", str(state))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setattr(companion, "require_isolated_process_group", lambda: None)
    monkeypatch.setattr(companion, "TelegramSettingsObserver", SettingsObserver)
    monkeypatch.setattr(companion.httpx, "AsyncClient", lambda **_kwargs: Client())
    monkeypatch.setattr(companion, "_wait_for_owner", wait_owner)
    monkeypatch.setattr(companion, "_prior_owner_reconciliation", lambda *_args: _async_value((False, None)))
    monkeypatch.setattr(companion, "_wait_for_cloudflared", lambda *_args, **_kwargs: _async_value(state / "cloudflared"))
    monkeypatch.setattr(companion, "_wait_for_core_and_owner", lambda *_args, **_kwargs: _async_value(True))
    monkeypatch.setattr(companion, "TelegramProxySidecar", Sidecar)
    monkeypatch.setattr(companion, "start_sidecar", start_sidecar)
    monkeypatch.setattr(companion, "_run_tunnel_generations", disabled_generation)
    monkeypatch.setattr(companion, "stop_sidecar", stop_sidecar)

    assert asyncio.run(companion.run()) == 0
    assert calls == {"owner": 2, "sidecar_stop": 1, "menu_restore": 1}


async def _async_value(value: Any) -> Any:
    return value


@pytest.mark.parametrize(
    "initial,named,current,windows,expected",
    [
        (4242, None, 4242, False, 4242),  # legacy host: ordinary parent
        (1, None, 1, False, 0),  # legacy host: PID 1 stays refused
        (1, "1", 1, False, 1),  # bare container server named itself
        (1, "4242", 1, False, 0),  # server died before import: init adopted us
        (777, "4242", 777, False, 0),  # ... or a subreaper did
        (4242, "4242", 777, False, 0),  # reparented between import and check
        (1, "junk", 1, False, 0),  # unreadable name keeps the legacy rule
    ],
)
def test_server_parent_requires_the_named_spawner_when_present(
    monkeypatch: pytest.MonkeyPatch, initial: int, named: str | None, current: int, windows: bool, expected: int
) -> None:
    monkeypatch.setattr(companion, "_INITIAL_PARENT_PID", initial)
    monkeypatch.setattr(companion, "IS_WINDOWS", windows)
    monkeypatch.setattr(companion.os, "getppid", lambda: current)
    if named is None:
        monkeypatch.delenv(companion._PARENT_PID_ENV, raising=False)
    else:
        monkeypatch.setenv(companion._PARENT_PID_ENV, named)
    assert companion._server_parent_pid() == expected


@pytest.mark.parametrize("named", ["1", None])
def test_pid1_server_passes_the_startup_parent_check_only_when_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str | None
) -> None:
    lifelines: list[int] = []
    probed: list[int] = []

    def lifeline(parent: int, *_args: Any, **_kwargs: Any) -> Any:
        lifelines.append(parent)
        raise companion.ShutdownRequested("stop after the parent check")

    monkeypatch.setenv("OUROBOROS_SKILL_STATE_DIR", str(companion._safe_state_dir(tmp_path / "state")))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    if named is None:
        monkeypatch.delenv(companion._PARENT_PID_ENV, raising=False)
    else:
        monkeypatch.setenv(companion._PARENT_PID_ENV, named)
    monkeypatch.setattr(companion, "_INITIAL_PARENT_PID", 1)
    monkeypatch.setattr(companion, "IS_WINDOWS", False)
    monkeypatch.setattr(companion.os, "getppid", lambda: 1)
    monkeypatch.setattr(companion, "require_isolated_process_group", lambda: None)
    monkeypatch.setattr(companion, "_pid_alive", lambda pid: probed.append(pid) or True)
    monkeypatch.setattr(companion, "start_parent_lifeline", lifeline)
    code = asyncio.run(companion.run())
    if named:
        assert (code, probed, lifelines) == (0, [1], [1])
    else:
        assert (code, probed, lifelines) == (1, [], [])
