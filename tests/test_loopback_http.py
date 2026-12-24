"""This computer is reached without a proxy, any other address through the configured one (``loopback_http``).

Real sockets on 127.0.0.1: one server stands for Ouroboros, one for a proxy that answers whatever it is asked."""
import contextlib
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ouroboros import launcher_readiness, loopback_http


@contextlib.contextmanager
def _serving(answer):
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

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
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
        assert asked == ["/api/health"] and proxied == []
        with urllib.request.build_opener().open(f"http://127.0.0.1:{port}/api/health", timeout=5) as response:
            assert response.read() == b"the proxy", "whom the standard opener asks and believes here"
    assert launcher_readiness.wait_for_server(port, timeout=0.2) is False, "a closed server, and the proxy's 200"


def test_another_computer_keeps_the_proxy_at_every_hop(proxied):
    """A remote ``ouroboros --url`` and a redirect that leaves this computer go the configured way."""
    assert _read("http://ouroboros.example.invalid:8765/api/health") == b"the proxy"
    with _serving(lambda path: (302, b"", {"Location": "http://files.example.invalid/x"})) as (port, asked):
        assert _read(f"http://127.0.0.1:{port}/leaves") == b"the proxy" and asked == ["/leaves"]
    assert proxied == ["http://ouroboros.example.invalid:8765/api/health", "http://files.example.invalid/x"]


def test_a_refusal_keeps_its_status_and_body(proxied):
    with _serving(lambda path: (409, b'{"error": "stale"}', {})) as (port, _asked):
        with pytest.raises(urllib.error.HTTPError) as refused:
            _read(urllib.request.Request(f"http://127.0.0.1:{port}/api/x"))
    assert (refused.value.code, refused.value.read()) == (409, b'{"error": "stale"}')
