"""This computer is reached without a proxy, any other address through the configured one (``loopback_http``).

Real sockets on 127.0.0.1: one server stands for Ouroboros, one for a proxy that answers whatever it is asked."""
import contextlib
import json
import socket
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ouroboros import cli, colab_bootstrap, launcher_readiness, loopback_http, packaged_cli


@contextlib.contextmanager
def _serving(answer, host="127.0.0.1"):
    """A server whose ``answer(path) -> (status, body, headers)``; yields its port and the paths it was asked."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib handler name
            asked.append(self.path)
            status, body, headers = answer(self.path)
            self.send_response(status)
            for name, value in {"Content-Length": str(len(body)), **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = ThreadingHTTPServer((host, 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_port, asked
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def proxied(monkeypatch):
    """A company proxy named by the environment, with the usual exception for the name ``localhost`` alone. It answers
    every request itself, so an answer taken from it shows in the body."""
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("no_proxy", "localhost")
    with _serving(lambda path: (200, b"the proxy", {})) as (port, asked):
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{port}")
        loopback_http._opener.cache_clear()
        yield asked
    loopback_http._opener.cache_clear()


def _read(url):
    with loopback_http.open_url(url, timeout=5) as response:
        return response.read()


def test_the_launcher_sees_its_own_server_behind_a_proxy(proxied):
    """The proxy refuses this computer's address or answers in its place; neither counts for the server's own word."""
    health = json.dumps({"status": "ok", "boot": {"phase": "serving"}}).encode()
    with _serving(lambda path: (200, health, {})) as (port, asked):
        assert launcher_readiness.wait_for_server(port, timeout=5) is True
        assert set(asked) == {"/api/health"} and proxied == []
        with urllib.request.build_opener().open(f"http://127.0.0.1:{port}/api/health", timeout=5) as response:
            assert response.read() == b"the proxy", "whom the standard opener asks and believes here"
    assert launcher_readiness.wait_for_server(port, timeout=0.2) is False, "a closed server, and the proxy's 200"


def test_the_launcher_asks_the_bound_address_and_only_that_server(proxied, host="127.0.0.2"):
    """A server bound to one address answers there alone (another loopback address stands for a network one), and
    neither a redirect nor the proxy answers for it."""
    try:
        with socket.socket() as probe:
            probe.bind((host, 0))
    except OSError:
        pytest.skip(f"this system has no {host}")  # macOS configures 127.0.0.1 alone
    with _serving(lambda path: (200, b'{"status": "ok"}', {}), host=host) as (port, asked):
        assert launcher_readiness.wait_for_server(port, timeout=5, host=host) is True and asked == ["/api/health"]
        assert launcher_readiness.wait_for_server(port, timeout=0.2) is False, "nothing listens on the desktop's address"
        with _serving(lambda path: (302, b"", {"Location": f"{launcher_readiness.server_url(host, port)}/api/health"})) as (moved, _):
            assert launcher_readiness.wait_for_server(moved, timeout=0.2) is False
    assert asked == ["/api/health"] and proxied == []


def test_the_command_line_asks_its_own_server_and_not_the_proxy(proxied):
    """Its three kinds of call, and the app's outer command asking whether its server is ready. A server named on
    another computer is still reached the configured way."""
    with _serving(lambda path: (200, b'data: {"type": "done"}\n\n' if path == "/events" else b'{"here": true}', {})) as (port, asked):
        own = cli.OuroborosHTTPClient(f"http://127.0.0.1:{port}", timeout=5)
        assert own.request("GET", "/ask") == {"here": True} and own.get_bytes("/file") == b'{"here": true}'
        assert [event["type"] for event in own.stream_sse("/events", timeout=5)] == ["done"]
        assert packaged_cli._request_json(f"http://127.0.0.1:{port}/ready", timeout=5) == {"here": True}
    assert asked == ["/ask", "/file", "/events", "/ready"] and proxied == []
    assert cli.OuroborosHTTPClient("http://ouroboros.example.invalid:8765", timeout=5).get_bytes("/file") == b"the proxy"


def test_another_computer_keeps_the_proxy_at_every_hop(proxied):
    """A remote ``ouroboros --url`` and a redirect that leaves this computer go the configured way."""
    assert _read("http://ouroboros.example.invalid:8765/api/health") == b"the proxy"
    with _serving(lambda path: (302, b"", {"Location": "http://files.example.invalid/x"})) as (port, asked):
        assert _read(f"http://127.0.0.1:{port}/leaves") == b"the proxy" and asked == ["/leaves"]
    assert proxied == ["http://ouroboros.example.invalid:8765/api/health", "http://files.example.invalid/x"]


def test_a_refusal_keeps_its_status_and_body(proxied):
    """As the notebook's own calls to its server read them."""
    with _serving(lambda path: (409, b'{"error": "stale"}', {})) as (port, asked):
        assert colab_bootstrap._gateway_request("127.0.0.1", port)("GET", "/api/x") == (409, {"error": "stale"})
    assert asked == ["/api/x"] and proxied == []


@pytest.mark.parametrize("url,expected", [
    ("http://localhost:11434/v1", True),
    ("http://127.0.0.2:11434/v1", True),  # the whole 127.0.0.0/8 range is this host
    ("http://10.0.0.5:8000/v1", False),
    ("http://example.com/v1", False),
    ("http://localhost.example/v1", False),  # a name is loopback only when it IS localhost
    ("https://openrouter.ai/api/v1", False),
    ("https://api.anthropic.com/v1", False),
    ("", False),
    ("not a url", False),
    # every inet_aton spelling the OS accepts for a local server, and a trailing-dot name
    ("http://10.1:8000/v1", False),  # an inet_aton shorthand of a remote address stays remote
    ("http://8.8.8.8/v1", False),
    ("http://example.com./v1", False),
])
def test_is_loopback_base_url(url, expected):
    assert loopback_http.is_loopback_base_url(url) is expected
