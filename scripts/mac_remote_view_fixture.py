#!/usr/bin/env python3
"""Reproducible native macOS verification fixture for the isolated remote WKWebView.

Uses ONLY ephemeral local fake HTTP/WebSocket servers on 127.0.0.1:0 — zero real server
names, ports, SSH configs, credentials, or live-machine mutations.

Modes:
  --smoke   OS-agnostic check: starts fake local, modern (HTTP+WS), older (404 entry), and
            harmless foreign-asset loopback servers; verifies HTTP/WS responses and
            WKContentRuleList/navigation/response policies against them.
  (default) macOS native GUI proof: opens a 1512x949 pywebview window with WindowChrome and
            RemoteServerView attached, hosting:
              1. Fake Local Mac Ouroboros (unsent draft, tick counter, in-app launcher).
              2. Fake Modern Remote Server (verifies unbridged WKWebView, isolated storage/
                 cookies, same-origin fetch/img/script/WebSocket ALLOWED, and harmless
                 foreign-loopback fetch/img/script/WebSocket/iframe/redirect/popup BLOCKED).
              3. Fake Older Server (serves '/' with ordinary '+' / project list, returns 404
                 on '/static/project-entry-v1.html' to verify Open home recovery).
              4. Dead loopback port (verifies fail-closed bar with <- This Mac, Retry, Local Panic).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import json
import queue
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ouroboros import launcher_remote_view as lrv  # noqa: E402 - run from this checkout, not an installed copy

FAKE_SCOPE = "0123456789abcdef"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_INNOCUOUS_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><circle cx="8" cy="8" r="6" fill="#22c55e"/></svg>'


def _unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _handle_ws_echo(handler: http.server.BaseHTTPRequestHandler, label: str) -> None:
    """Minimal RFC 6455 handshake + single greeting text frame + clean close (harmless local mock)."""
    key = handler.headers.get("Sec-WebSocket-Key", "")
    if not key:
        handler.send_error(400, "Missing Sec-WebSocket-Key")
        return
    accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
    raw = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
    ).encode("ascii")
    payload = json.dumps({"ok": True, "server": label}).encode("utf-8")
    frame = bytes([0x81, len(payload)]) + payload
    close_frame = struct.pack("!BBH", 0x88, 2, 1000)
    handler.connection.sendall(raw + frame + close_frame)
    handler.close_connection = True


def _make_handler(kind: str, ports: dict[str, int], foreign_hits: list[str]):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, status: int, content_type: str, body: str) -> None:
            raw = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if kind == "foreign":
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if kind == "foreign":
                foreign_hits.append(parsed.path)
                if parsed.path == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
                    _handle_ws_echo(self, "foreign")
                    return
                if parsed.path == "/denied.svg":
                    self._send(200, "image/svg+xml", _INNOCUOUS_SVG)
                    return
                if parsed.path == "/denied.js":
                    self._send(200, "application/javascript", "window.__foreignScriptRan = true;")
                    return
                self._send(200, "application/json", json.dumps({"foreign": True}))
                return
            if kind == "local":
                self._serve_local()
            elif kind == "modern":
                self._serve_modern(parsed)
            elif kind == "older":
                self._serve_older(parsed)

        def do_POST(self) -> None:
            if kind != 'modern' or self.path != '/fixture-proof':
                return self.send_error(404)
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                return self.send_error(400)
            self.server.proofs.put(json.loads(self.rfile.read(length)))
            self._send(200, 'application/json', '{}')

        def _serve_local(self) -> None:
            modern = f"http://127.0.0.1:{ports['modern']}"
            older = f"http://127.0.0.1:{ports['older']}"
            dead = f"http://127.0.0.1:{ports['dead']}"
            local = f"http://127.0.0.1:{ports['local']}"
            permalink = f"{modern}{lrv.PROJECT_ENTRY_PATH}?ouro_project=demo-proj&ouro_room=42&ouro_scope={FAKE_SCOPE}"
            older_entry = f"{older}{lrv.PROJECT_ENTRY_PATH}?ouro_new_project=1"
            self._send(
                200,
                "text/html; charset=utf-8",
                f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="utf-8">
  <meta name="ouroboros-window-chrome" content="integrated">
  <title>Fake Local Mac Ouroboros</title>
  <style>
    body {{ font-family: -apple-system, sans-serif; margin: 64px 32px; background: #0f0f11; color: #efeff2; }}
    .card {{ background: #1a1a1f; border-radius: 18px; padding: 20px; max-width: 820px; margin-bottom: 16px; }}
    button {{ padding: 8px 14px; border-radius: 999px; border: 0; background: #2d2d35; color: #efeff2; cursor: pointer; margin: 4px; font-weight: 600; }}
    button.primary {{ background: #d32d43; color: #fff; }}
    textarea {{ width: 100%; height: 60px; border-radius: 12px; padding: 10px; background: #121216; color: #efeff2; border: 1px solid #333; }}
    pre {{ background: #121216; padding: 12px; border-radius: 12px; overflow: auto; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="card">
    <h2>Fake Local Mac Ouroboros (Privileged Local View)</h2>
    <p>Local tick: <strong id="tick">0</strong> · Bridge: <strong id="bridge">checking…</strong></p>
    <textarea id="draft">Keep this unsent local Mac draft alive!</textarea>
  </div>
  <div class="card">
    <h3>Open Remote Server Inside Native Mac App</h3>
    <button class="primary" onclick="openRemote('{modern}/', 'Fake Modern VPS')">Modern Server (/)</button>
    <button onclick="openRemote('{permalink}', 'Modern Exact Project')">Modern Project Permalink</button>
    <button onclick="openRemote('{older}/', 'Fake Older VPS')">Older Server (/)</button>
    <button onclick="openRemote('{older_entry}', 'Older 404 Entry')">Older Server 404 Entry</button>
    <button onclick="openRemote('{dead}/', 'Unreachable Server')">Unreachable Server</button>
    <button onclick="openRemote('{local}/', 'Self Origin')">Self-Origin Refusal</button>
    <pre id="log">Ready.</pre>
  </div>
  <script>
    let ticks = 0;
    setInterval(() => {{ ticks += 1; document.getElementById('tick').textContent = String(ticks); }}, 1000);
    localStorage.setItem('local_mac_secret', 'LOCAL_MAC_ONLY');
    document.cookie = 'local_mac_cookie=LOCAL_MAC_ONLY; path=/';
    function log(m) {{ document.getElementById('log').textContent = m + '\\n' + document.getElementById('log').textContent; }}
    window.addEventListener('ouro:remote-view-state', (e) => log('remote-view-state: ' + JSON.stringify(e.detail)));
    async function checkBridge() {{
      const api = window.pywebview && window.pywebview.api;
      const info = api && api.shell_info ? await api.shell_info() : null;
      document.getElementById('bridge').textContent = info ? JSON.stringify(info.in_app_server_view) : 'none';
    }}
    window.addEventListener('pywebviewready', checkBridge);
    setTimeout(checkBridge, 400);
    async function openRemote(url, label) {{
      const res = await window.pywebview.api.open_server_view(url, label);
      log('open_server_view -> ' + JSON.stringify(res));
    }}
  </script>
</body>
</html>""",
            )

        def _serve_modern(self, parsed: urllib.parse.SplitResult) -> None:
            foreign = f"http://127.0.0.1:{ports['foreign']}"
            foreign_ws = f"ws://127.0.0.1:{ports['foreign']}/ws"
            if parsed.path == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
                _handle_ws_echo(self, "modern")
                return
            if parsed.path == "/api/ping":
                self._send(200, "application/json", json.dumps({"ok": True, "origin": "modern"}))
                return
            if parsed.path == "/asset.svg":
                self._send(200, "image/svg+xml", _INNOCUOUS_SVG)
                return
            if parsed.path == "/check.js":
                self._send(200, "application/javascript", "window.__sameOriginScriptRan = true;")
                return
            if parsed.path == "/redirect-outside":
                self.send_response(302)
                self.send_header("Location", f"{foreign}/redirected")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send(
                200,
                "text/html; charset=utf-8",
                f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Fake Modern Remote Server</title>
  <script src="/check.js"></script>
  <script src="{foreign}/denied.js"></script>
  <style>
    body {{ font-family: -apple-system, sans-serif; margin: 20px 28px; background: #141418; color: #efeff2; }}
    .card {{ background: #1f1f26; border-radius: 18px; padding: 18px; max-width: 820px; margin-bottom: 14px; }}
    a, button {{ display: inline-block; padding: 8px 12px; border-radius: 999px; background: #2d2d38; color: #efeff2; text-decoration: none; border: 0; margin: 4px; cursor: pointer; }}
    pre {{ background: #101014; padding: 12px; border-radius: 12px; }}
  </style>
</head>
<body>
  <div class="card">
    <h2>Fake Modern Remote Server ({parsed.path})</h2>
    <img id="same-img" src="/asset.svg" alt="same-origin">
    <img id="foreign-img" src="{foreign}/denied.svg" alt="foreign-denied">
    <pre id="proof">Running isolation &amp; allowlist self-checks…</pre>
  </div>
  <div class="card">
    <h3>Navigation &amp; Popup Fence Tests</h3>
    <a href="/">Same-origin Home (/)</a>
    <a href="{lrv.PROJECT_ENTRY_PATH}?ouro_project=demo-proj&ouro_room=42&ouro_scope={FAKE_SCOPE}">Same-origin Project Permalink</a>
    <a href="/redirect-outside">Cross-Origin 302 Redirect (Must Block)</a>
    <a href="{foreign}/link">Cross-Origin Link (Must Block)</a>
    <a href="file:///unused-fixture">file:// Link (Must Block)</a>
    <button onclick="window.open('{foreign}/popup', '_blank')">Cross-Origin Popup (Must Block)</button>
  </div>
  <script>
    (async () => {{
      const results = {{
        unbridged_pywebview_absent: typeof window.pywebview === 'undefined',
        webkit_handlers_empty: Object.keys((window.webkit && window.webkit.messageHandlers) || {{}}).length === 0,
        no_local_storage_leak: localStorage.getItem('local_mac_secret') === null,
        no_local_cookie_leak: !document.cookie.includes('LOCAL_MAC_ONLY'),
        same_origin_script_allowed: window.__sameOriginScriptRan === true,
        foreign_script_blocked: window.__foreignScriptRan !== true,
      }};
      try {{
        const r = await fetch('/api/ping');
        results.same_origin_fetch_allowed = r.ok;
      }} catch {{ results.same_origin_fetch_allowed = false; }}
      try {{
        await fetch('{foreign}/denied.json');
        results.foreign_fetch_blocked = false;
      }} catch {{ results.foreign_fetch_blocked = true; }}
      results.same_origin_ws_allowed = await new Promise((resolve) => {{
        const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
        ws.onmessage = () => resolve(true);
        ws.onerror = () => resolve(false);
        setTimeout(() => resolve(false), 3000);
      }});
      results.foreign_ws_blocked = await new Promise((resolve) => {{
        const ws = new WebSocket('{foreign_ws}');
        ws.onopen = () => {{ ws.close(); resolve(false); }};
        ws.onerror = () => resolve(true);
        setTimeout(() => resolve(false), 3000); // silence alone is not a confirmed refusal
      }});
      // On load, both the allowed and blocked image have settled; a script tag alone is not proof of loading.
      if (document.readyState !== 'complete') await new Promise(resolve => window.addEventListener('load', resolve, {{once: true}}));
      results.same_origin_image_allowed = document.querySelector('#same-img').naturalWidth === 16;
      results.foreign_image_blocked = document.querySelector('#foreign-img').naturalWidth === 0;
      document.getElementById('proof').textContent = JSON.stringify(results, null, 2);
      await fetch('/fixture-proof', {{method: 'POST', body: JSON.stringify(results)}});
    }})();
  </script>
</body>
</html>""",
            )

        def _serve_older(self, parsed: urllib.parse.SplitResult) -> None:
            if parsed.path == lrv.PROJECT_ENTRY_PATH:
                self._send(404, "text/html; charset=utf-8", "<h1>404 Not Found</h1>")
                return
            self._send(
                200,
                "text/html; charset=utf-8",
                """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Fake Older Server</title></head>
<body style="font-family:-apple-system,sans-serif;margin:24px;background:#141418;color:#efeff2">
<h2>Fake Older Server (Root '/' Works)</h2>
<p>Older Ouroboros server without /static/project-entry-v1.html; ordinary '+' and project list work from '/'.</p>
<p id="iso"></p>
<script>document.getElementById('iso').textContent = 'pywebview defined: ' + (typeof window.pywebview !== 'undefined');</script>
</body></html>""",
            )

    return Handler


def start_fixture_servers():
    ports: dict[str, int] = {"dead": _unused_port()}
    foreign_hits: list[str] = []
    servers: dict[str, http.server.ThreadingHTTPServer] = {}
    for kind in ("local", "modern", "older", "foreign"):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(kind, ports, foreign_hits))
        srv.proofs = queue.Queue()
        ports[kind] = int(srv.server_address[1])
        servers[kind] = srv
    for kind, srv in servers.items():
        srv.RequestHandlerClass = _make_handler(kind, ports, foreign_hits)
        threading.Thread(target=srv.serve_forever, daemon=True, name=f"fixture-{kind}").start()
    return servers, ports, foreign_hits


def run_smoke() -> int:
    servers, ports, _foreign_hits = start_fixture_servers()
    try:
        # 1. Same-origin HTTP + older-server 404 check.
        with urllib.request.urlopen(f"http://127.0.0.1:{ports['modern']}/api/ping", timeout=5) as resp:
            assert resp.status == 200 and json.loads(resp.read())["ok"] is True
        with urllib.request.urlopen(f"http://127.0.0.1:{ports['older']}/", timeout=5) as resp:
            assert resp.status == 200
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{ports['older']}{lrv.PROJECT_ENTRY_PATH}?ouro_new_project=1", timeout=5)
            raise AssertionError("expected 404 from older fixture")
        except urllib.error.HTTPError as err:
            assert err.code == 404
            dec = lrv.decide_response_policy(
                ("http", "127.0.0.1", ports["older"]),
                f"http://127.0.0.1:{ports['older']}{lrv.PROJECT_ENTRY_PATH}?ouro_new_project=1",
                404,
            )
            assert dec["allow"] is False and dec["kind"] == "older_server_entry_404"

        # 2. Verify same-origin WebSocket handshake on modern fixture.
        with socket.create_connection(("127.0.0.1", ports["modern"]), timeout=5) as s:
            s.sendall(
                f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{ports['modern']}\r\n"
                "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n".encode("ascii")
            )
            chunks = []
            while chunk := s.recv(4096):
                chunks.append(chunk)
                if b'"server": "modern"' in b"".join(chunks):
                    break
            data = b"".join(chunks)
            assert b"101 Switching Protocols" in data and b'"server": "modern"' in data

        # 3. Verify WKContentRuleList allowlist against modern vs foreign/local origins.
        rules = lrv.build_origin_content_rules(("http", "127.0.0.1", ports["modern"]))
        assert lrv.evaluate_content_rules(rules, f"http://127.0.0.1:{ports['modern']}/api/ping", "raw") is True
        assert lrv.evaluate_content_rules(rules, f"ws://127.0.0.1:{ports['modern']}/ws", "raw") is True
        assert lrv.evaluate_content_rules(rules, f"http://127.0.0.1:{ports['foreign']}/denied.json", "raw") is False
        assert lrv.evaluate_content_rules(rules, f"ws://127.0.0.1:{ports['foreign']}/ws", "raw") is False
        assert lrv.evaluate_content_rules(rules, f"http://127.0.0.1:{ports['local']}/", "raw") is False

        print(json.dumps({"ok": True, "mode": "smoke", "ports": ports}, indent=2))
        return 0
    finally:
        for srv in servers.values():
            srv.shutdown()
            srv.server_close()


def _check_native_window(window, rv, url: str, foreign_hits: list[str], proofs) -> None:
    """Exercise AppKit layout and real delegate completions, not just mocked delegates."""
    deadline = time.monotonic() + 20
    # pywebview installs the local WKWebView as NSWindow.contentView on the
    # first completed navigation. Open through the ready page, like a user,
    # not from the Python startup callback before the page is attached.
    window.events.loaded.wait(15)
    while not (rv.supported and window.evaluate_js("typeof window.pywebview?.api?.open_server_view === 'function'")) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert window.evaluate_js("document.cookie.includes('LOCAL_MAC_ONLY') && localStorage.getItem('local_mac_secret') === 'LOCAL_MAC_ONLY'")
    window.evaluate_js(f"void openRemote({json.dumps(url)}, 'Test server')")
    while rv.status()["phase"] != "connected" and time.monotonic() < deadline:
        time.sleep(0.05)

    def inspect_window():
        guest = rv._session.webview
        assert guest.window() == window.native and not guest.isHiddenOrHasHiddenAncestor(), rv.status()
        assert guest.frame().size.height > 200, "A loaded page is not necessarily visible"
        assert 25 < rv._bar.frame().size.height < 90

    lrv._run_on_main(inspect_window)
    assert rv.status()["phase"] == "connected"
    proof = proofs.get(timeout=12)
    required = ('unbridged_pywebview_absent', 'webkit_handlers_empty', 'no_local_storage_leak', 'no_local_cookie_leak',
                'same_origin_script_allowed', 'same_origin_fetch_allowed', 'same_origin_ws_allowed', 'same_origin_image_allowed',
                'foreign_script_blocked', 'foreign_fetch_blocked', 'foreign_ws_blocked', 'foreign_image_blocked')
    assert proof == dict.fromkeys(required, True), proof
    assert not foreign_hits, foreign_hits
    lrv._run_on_main(lambda: rv._widgets["back"].performClick_(None))
    assert rv.status()["open"] and not rv.status()["active"]
    assert window.evaluate_js("document.querySelector('#draft').value") == "Keep this unsent local Mac draft alive!"
    assert rv.close_view()["open"] is False


def run_native_macos_gui(*, check_window: bool = False) -> int:
    if sys.platform != "darwin":
        print("Native GUI mode requires macOS with pywebview + PyObjC. Use --smoke on Linux.", file=sys.stderr)
        return 2
    import webview

    from ouroboros.launcher_window_chrome import WindowChrome

    servers, ports, foreign_hits = start_fixture_servers()
    rv = lrv.RemoteServerView(
        on_panic=lambda ingress: print(f"[FIXTURE] Local Panic triggered via {ingress} (dry-run)", flush=True),
        local_port=lambda: ports["local"],
    )

    class FixtureApi:
        def shell_info(self) -> dict:
            return {"in_app_server_view": rv.capability()}

        def open_server_view(self, url: str, label: str = "") -> dict:
            return rv.open_url(url, label)

        def show_local_view(self) -> dict:
            return rv.show_local()

        def close_server_view(self) -> dict:
            return rv.close_view()

        def server_view_status(self) -> dict:
            return rv.status()

    window = webview.create_window(
        "Ouroboros — Remote View Native Proof Fixture",
        url=f"http://127.0.0.1:{ports['local']}/",
        js_api=FixtureApi(),
        width=1512,
        height=949,
        min_size=(800, 500),
        background_color="#0f0f11",
        text_select=True,
    )
    WindowChrome().attach(window)
    rv.attach(window)
    print(json.dumps({"mode": "native_macos_gui", "ports": ports}, indent=2), flush=True)
    errors = []

    def verify_and_close():
        try:
            _check_native_window(window, rv, f"http://127.0.0.1:{ports['modern']}/", foreign_hits, servers['modern'].proofs)
        except Exception as exc:
            errors.append(exc)
        finally:
            window.destroy()

    try:
        webview.start(verify_and_close if check_window else None, debug=False, private_mode=True)
    finally:
        print(json.dumps({"foreign_server_hits_should_be_empty": foreign_hits}), flush=True)
        for srv in servers.values():
            srv.shutdown()
            srv.server_close()
    if errors:
        raise errors[0]
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run non-GUI smoke assertions against the fake fixture servers.")
    parser.add_argument("--check-window", action="store_true", help="Check actual macOS guest layout and return to the Mac draft, then close the test window.")
    args = parser.parse_args(argv)
    return run_smoke() if args.smoke else run_native_macos_gui(check_window=args.check_window)


if __name__ == "__main__":
    raise SystemExit(main())
