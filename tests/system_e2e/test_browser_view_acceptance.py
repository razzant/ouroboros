"""Windows-reproducible product acceptance using a local form and a keyless scripted model."""
from __future__ import annotations

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from ouroboros.test_evidence import diagnostic_directory
from ouroboros.tools.browser import _pinned_chromium
from tests.system_e2e.harness import (
    KeylessIsolatedServer,
    ModelGate,
    ScriptedStubModel,
    keyless_settings,
    write_settings_file,
)

pytestmark = pytest.mark.integration
_FORM = b"""<!doctype html><meta charset=utf-8><title>5047-view-form</title>
<style>
  body { margin: 0; background: white; font: 24px system-ui; color: #20232b; }
  #swatch { width: 40px; height: 40px; background: #d32d43; }
  h1 { margin: 25px 40px; }
  label, output { display: block; position: absolute; left: 40px; }
  label { top: 145px; } output { top: 255px; }
  input { position: absolute; left: 40px; top: 185px; width: 400px; height: 46px; font-size: 24px; }
</style>
<div id=swatch></div><h1>5047-view-form</h1>
<label for=shared-field>Shared field</label><input id=shared-field><output></output>
<script>
document.querySelector('input').addEventListener('input', event => {
  const value = event.target.value;
  document.querySelector('output').textContent = value;
  document.querySelector('#swatch').style.background = value === 'AGENT_5047' ? '#22c55e' :
      value === 'OWNER_5047' ? '#2563eb' : '#d32d43';
});
</script>"""


@contextlib.contextmanager
def _form():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_FORM)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join(5)


def _pixel(page, image, colour):
    page.wait_for_function(
        """([selector, target]) => {
            const img = document.querySelector(selector);
            if (!img?.complete || !img.naturalWidth) return false;
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 10, 10, 1, 1, 0, 0, 1, 1);
            const rgb = Array.from(ctx.getImageData(0, 0, 1, 1).data).slice(0, 3);
            return rgb.every((value, index) => Math.abs(value - target[index]) < 22);
        }""",
        arg=[image, colour], timeout=30_000,
    )


def _message(socket, op, **fields):
    socket.send(json.dumps(dict(op=op, **fields)))
    reply = json.loads(socket.recv(timeout=8))
    if reply.get("frame"):
        assert socket.recv(timeout=8).startswith(b"\xff\xd8")
    return reply


@contextlib.contextmanager
def _peer(base, task, room=1):
    ticket = httpx.post(base + "/api/owner/browser-view", headers={"Origin": base}, trust_env=False)
    ticket.raise_for_status()
    with connect(base.replace("http:", "ws:") + "/ws/browser-view", origin=base, proxy=None) as peer:
        peer.send(json.dumps({"ticket": ticket.json()["ticket"], "task": task, "room": room}))
        assert json.loads(peer.recv(timeout=8)) == {"state": "ready"}
        yield peer


def test_owner_edits_the_same_worker_tab(e2e_clone, tmp_path):
    from playwright.sync_api import sync_playwright

    evidence = diagnostic_directory(tmp_path / "evidence", "browser-view-5047", publish=True)
    root = tmp_path / "data"
    root.mkdir()
    opened = ModelGate(lambda body: "5047-view-form" in json.dumps(body), timeout=120)
    filled = ModelGate(lambda body: "Filled #shared-field" in json.dumps(body), timeout=120)

    def hold(body):
        opened(body)
        filled(body)

    with _form() as url:
        script = [
            {"tool": "browse_page", "arguments": {"url": url, "output": "text", "viewport": "960x640"}},
            {"tool": "browser_action", "arguments": {"action": "fill", "selector": "#shared-field",
                                                     "value": "AGENT_5047"}},
            {"tool": "browser_action", "arguments": {"action": "evaluate",
                                                     "value": "document.querySelector('#shared-field').value"}},
        ]
        with ScriptedStubModel(script, gate=hold) as model:
            settings = root / "settings.json"
            write_settings_file(settings, keyless_settings(model, OUROBOROS_MAX_WORKERS=1))
            server = KeylessIsolatedServer(e2e_clone, root, settings, stdio_path=evidence / "server.log")
            try:
                server.start(ready_timeout=120)
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(executable_path=_pinned_chromium(allow_install=False),
                                                 headless=True, chromium_sandbox=True)
                    with contextlib.closing(browser):
                        page = browser.new_page(viewport={"width": 1280, "height": 800})
                        page.add_init_script("""(() => {
                            const Socket = window.WebSocket;
                            window.WebSocket = class extends Socket {
                                constructor(url) {
                                    super(url);
                                    if (!this.url.endsWith('/ws/browser-view')) return;
                                    this.addEventListener('message', ({ data }) => {
                                        if (window.freezeNextTake && typeof data === 'string'
                                                && JSON.parse(data).state === 'taken') {
                                            window.holdBrowserFrame = true;
                                        }
                                    });
                                }
                            };
                        })()""")
                        events = []

                        def watch(socket):
                            if socket.url.endswith("/ws/browser-view"):
                                def sent(payload):
                                    if isinstance(payload, str):
                                        message = json.loads(payload)
                                        op = message.get("op")
                                        if op and op != "frame":
                                            events.append(("sent", op, message.get("event", {}).get("kind")))
                                def received(payload):
                                    if isinstance(payload, str):
                                        answer = json.loads(payload)
                                        if not answer.get("frame") and answer.get("state") != "ready":
                                            events.append(("received", answer.get("state")))
                                socket.on("framesent", sent)
                                socket.on("framereceived", received)

                        page.on("websocket", watch)
                        page.route("**/*", lambda route: route.continue_() if
                                   route.request.url.startswith(server.base_url + "/") else route.abort())
                        page.goto(server.base_url, wait_until="domcontentloaded")
                        field = page.locator("#chat-input")
                        field.fill("Work on our synthetic form.")
                        field.press("Enter")
                        assert opened.arrived.wait(60), model.kinds()
                        tile = page.get_by_role("button", name="Open live task browser")
                        tile.wait_for(timeout=30_000)
                        task = tile.evaluate("el => el.closest('[data-task-id]').dataset.taskId")
                        active = next(x for x in server._state()["active_chat_activities"] if x["activity_id"] == task)
                        assert active.get("carrier") == "worker" or active.get("executor") == "worker", active
                        image = ".task-browser-preview:not([hidden]) img"
                        _pixel(page, image, [211, 45, 67])
                        page.screenshot(path=evidence / "01-before-agent-edit.png")
                        opened.release.set()
                        assert filled.arrived.wait(60), model.kinds()
                        _pixel(page, image, [34, 197, 94])
                        assert tile.evaluate("""el => {
                            const frame = el.getBoundingClientRect();
                            const picture = el.querySelector('img').getBoundingClientRect();
                            const foot = el.closest('[data-task-id]').querySelector('[data-live-foot]').getBoundingClientRect();
                            return picture.bottom < frame.bottom && frame.bottom <= foot.top;
                        }""")
                        page.screenshot(path=evidence / "02-live-thumbnail.png")
                        socket_url = server.base_url.replace("http:", "ws:") + "/ws/browser-view"
                        with pytest.raises(InvalidStatus):
                            connect(socket_url, origin="https://unrelated.invalid", proxy=None)
                        with connect(socket_url, origin=server.base_url, proxy=None) as no_ticket:
                            no_ticket.send(json.dumps({"task": task, "room": 1}))
                            with pytest.raises(ConnectionClosed) as denied:
                                no_ticket.recv(timeout=8)
                            assert denied.value.rcvd.code == 4403
                        with _peer(server.base_url, task, room=999999) as wrong:
                            assert _message(wrong, "frame")["state"] == "unavailable"
                        tile.click()
                        view = page.get_by_role("dialog")
                        screen = view.locator(".task-browser-screen img")
                        _pixel(page, ".task-browser-screen img", [34, 197, 94])
                        view.get_by_role("button", name="Take control").click()
                        view.get_by_text("You control the browser").wait_for()
                        with _peer(server.base_url, task) as other:
                            observed = _message(other, "frame")
                            assert observed["mode"] == "other" and not observed["lease"]
                            address = {key: observed[key] for key in ("generation", "document", "navigation")}
                            assert _message(other, "take", **address)["state"] == "busy"
                        x, y = screen.evaluate("""img => {
                            const r = img.getBoundingClientRect();
                            const scale = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
                            return [r.x + (r.width - img.naturalWidth * scale) / 2 + 100 * scale,
                                    r.y + (r.height - img.naturalHeight * scale) / 2 + 205 * scale];
                        }""")
                        page.mouse.click(x, y)
                        keyboard = view.locator(".task-browser-screen")
                        keyboard.press("Control+a")
                        keyboard.press_sequentially("OWNER_5047", delay=35)
                        try:
                            _pixel(page, ".task-browser-screen img", [37, 99, 235])
                        finally:
                            (evidence / "viewer-events.json").write_text(json.dumps(events), encoding="utf-8")
                            page.screenshot(path=evidence / "03-fullscreen-owner.png")
                        page.emulate_media(color_scheme="dark")
                        page.set_viewport_size({"width": 390, "height": 844})
                        page.wait_for_function("getComputedStyle(document.documentElement).getPropertyValue('--bg-primary').trim() === '#0f0f11'")
                        assert view.evaluate("el => el.scrollWidth <= el.clientWidth")
                        assert view.get_by_role("button", name="Panic").is_visible()
                        page.screenshot(path=evidence / "04-fullscreen-dark-390.png")
                        page.set_viewport_size({"width": 1280, "height": 800})
                        page.emulate_media(color_scheme="light")
                        view.get_by_role("button", name="Return control").click()
                        view.get_by_text("Ouroboros controls the browser").wait_for()
                        with _peer(server.base_url, task) as peer:
                            observed = _message(peer, "frame")
                            address = {key: observed[key] for key in address}
                            taken = _message(peer, "take", **address)
                            assert taken["state"] == "taken"
                            old_lease = taken["lease"]
                            assert _message(peer, "return", lease=old_lease, **address)["state"] == "released"
                            retaken = _message(peer, "take", **address)
                            assert retaken["state"] == "taken"
                            assert _message(peer, "input", lease=old_lease, seq=1, **address,
                                            event={"kind": "text", "text": "STALE"})["state"] == "stale"
                            assert _message(peer, "return", lease=retaken["lease"], **address)["state"] == "released"
                        page.evaluate("""() => {
                            const decode = Image.prototype.decode;
                            Image.prototype.decode = function () {
                                if (window.holdBrowserFrame && this.src.startsWith('blob:')) {
                                    window.browserFrameHeld = true;
                                    return new Promise(resolve => { window.releaseBrowserFrame = resolve; });
                                }
                                return decode.call(this);
                            };
                            window.freezeNextTake = true;
                        }""")
                        view.get_by_role("button", name="Take control").click()
                        page.wait_for_function("window.browserFrameHeld === true")
                        assert events[-1] == ("received", "taken"), events
                        last_frame = tile.locator("img").get_attribute("src")
                        view.get_by_role("button", name="Close browser").click()
                        page.evaluate("""() => {
                            window.holdBrowserFrame = false;
                            window.releaseBrowserFrame();
                        }""")
                        page.wait_for_function(
                            "([selector, previous]) => document.querySelector(selector)?.src !== previous",
                            arg=[image, last_frame], timeout=4000,
                        )
                        _pixel(page, image, [37, 99, 235])
                        with _peer(server.base_url, task) as peer:
                            assert _message(peer, "frame")["mode"] == "agent"
                        filled.release.set()
                        result = server.wait_task(task, timeout=100)
                        assert result["status"] == "completed", result
                        assert model.script_consumed()
                        assert not (opened.timed_out or filled.timed_out)
                        assert any("OWNER_5047" in json.dumps(body) for _, body in model.calls)
                        assert not any('"action": "screenshot"' in json.dumps(body) for _, body in model.calls)
                        with _peer(server.base_url, task) as ended:
                            assert _message(ended, "frame")["state"] == "unavailable"
                        tile.wait_for(state="hidden", timeout=20_000)
                        (evidence / "facts.json").write_text(json.dumps({
                            "sha": server.current_sha(), "task": task, "terminal": result["status"], "carrier": "worker",
                            "agent_read_owner_value": True, "other_origin_denied": True,
                            "unrelated_viewer_denied": True, "old_lease_denied": True,
                            "close_before_lease_frame_released_control": True,
                            "ended_view_unavailable": True,
                        }), encoding="utf-8")
            finally:
                opened.release.set()
                filled.release.set()
                server.stop()
