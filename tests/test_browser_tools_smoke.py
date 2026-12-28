from __future__ import annotations

import base64
import http.server
import io
import json
import logging
import os
import pathlib
import socketserver
import subprocess
import sys
import threading
import time
import types
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor

import pytest

from ouroboros import chromium_runtime, owner_pause
from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
from ouroboros.observability import read_call_payload
from ouroboros.task_results import write_task_result
from ouroboros.tools.browser import _CLICK_TIMEOUT_NOTE, _browse_page, _browser_action, cleanup_browser
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.server_entrypoint import bound_service_socket
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._safety_fixtures import disable_safety


pytestmark = pytest.mark.browser
_EXPECTED_BROWSER_ENGINES = {
    item.strip().lower()
    for item in os.environ.get("OUROBOROS_EXPECT_BROWSER_ENGINES", "").split(",")
    if item.strip()
}
_CHROMIUM_REQUIRED = bool(_EXPECTED_BROWSER_ENGINES & {"chromium", "all"})


class _StaticHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 - stdlib callback name
        body = b"<html><body><h1>Browser smoke OK</h1></body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


# Software WebGL (ANGLE + SwiftShader) must still draw in the pinned headless shell.
_WEBGL_RED_PIXEL = """() => { const canvas = document.createElement('canvas'); canvas.width = canvas.height = 4;
  const gl = canvas.getContext('webgl'); if (!gl) return 'no-webgl';
  gl.clearColor(1, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  const pixel = new Uint8Array(4); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
  return Array.from(pixel).join(','); }"""


def _pinned_executable() -> str:
    from ouroboros.tools import browser as browser_mod

    return browser_mod._pinned_chromium(allow_install=False)


def _pinned_chromium_command_lines() -> list:
    """Command lines of the live processes started from the pinned headless shell
    (Linux ``/proc``, which slim images keep without procps; ``ps`` elsewhere)."""
    folder = str(pathlib.Path(_pinned_executable()).parent)
    if sys.platform.startswith("linux"):
        lines = []
        for entry in pathlib.Path("/proc").iterdir():
            try:
                if entry.name.isdigit():
                    lines.append((entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"))
            except OSError:
                continue
    else:
        lines = subprocess.run(["ps", "-A", "-ww", "-o", "command="], capture_output=True, text=True,
                               timeout=30, check=True).stdout.splitlines()
    return [line for line in lines if folder in line]


def _assert_chromium_sandbox_facts(text: str, sandbox: bool) -> None:
    """The result names the pinned build and the sandbox state, and the processes agree."""
    assert f"chromium {chromium_runtime.CHROMIUM_VERSION} (Playwright; {chromium_runtime.conditions(sandbox)})" in text
    if os.name == "nt":
        return
    lines = _pinned_chromium_command_lines()
    renderers = [line for line in lines if "--type=renderer" in line]
    assert renderers, lines
    assert all(("--no-sandbox" in line) is (not sandbox) for line in lines), lines
    if sandbox and sys.platform == "darwin":
        assert all("--seatbelt-client" in line for line in renderers), renderers


@pytest.fixture()
def static_page_url():
    server = socketserver.TCPServer(("127.0.0.1", 0), _StaticHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_browser_tools_launch_real_chromium(tmp_path, static_page_url, monkeypatch):
    disable_safety(monkeypatch)  # the handler itself, outside a call Safety reads
    from ouroboros.tools import browser as browser_mod

    subagent_ctx = ToolContext(
        repo_dir=tmp_path,
        drive_root=tmp_path,
        task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False),
    )
    with bound_service_socket(tmp_path, "main", "127.0.0.1", 0) as listener:
        own_control = f"http://127.0.0.1:{listener.getsockname()[1]}"
        assert "BROWSER_LOCAL_READONLY_BLOCKED" in _browse_page(subagent_ctx, url=own_control)
    assert "origin_not_granted" in _browse_page(subagent_ctx, url="http://192.168.1.1")
    assert "origin_not_granted" in _browse_page(subagent_ctx, url="http://10.0.0.1")
    assert "BROWSER_LOCAL_READONLY_BLOCKED" in _browse_page(subagent_ctx, url="http://169.254.1.1")
    assert "BROWSER_LOCAL_READONLY_BLOCKED" in _browse_page(subagent_ctx, url="http://[::]/")
    assert "BROWSER_LOCAL_READONLY_BLOCKED" in _browser_action(subagent_ctx, action="evaluate", value="1 + 1")

    install_flags = []

    def fake_ensure_playwright_installed(*, engine="chromium", allow_install=True):
        install_flags.append((engine, allow_install))
        raise RuntimeError("missing browser")

    with monkeypatch.context() as m:
        m.setattr(browser_mod, "_ensure_playwright_installed", fake_ensure_playwright_installed)
        with pytest.raises(RuntimeError, match="missing browser"):
            browser_mod._ensure_browser(subagent_ctx)
    assert install_flags == [("chromium", False)]

    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    expect_chromium = _CHROMIUM_REQUIRED
    try:
        try:
            text = _browse_page(ctx, url=static_page_url)
        except Exception as exc:
            if "Executable doesn't exist" in str(exc) or "playwright install" in str(exc).lower():
                if expect_chromium:
                    raise AssertionError("expected Chromium browser executable is missing") from exc
                pytest.skip(str(exc))
            raise
        if text.startswith("⚠️ BROWSER_INFRA_ERROR"):
            if expect_chromium:  # a required engine's missing executable or driver Node is red, never a skip
                pytest.fail(text)
            pytest.skip(text)
        if text.startswith("⚠️ BROWSER_CHROMIUM_"):
            if expect_chromium:
                pytest.fail(text)
            pytest.skip(text)
        assert "Browser smoke OK" in text
        _assert_chromium_sandbox_facts(text, chromium_runtime.sandbox_enabled())
        assert _browser_action(ctx, action="evaluate", value=_WEBGL_RED_PIXEL).startswith("255,0,0,255")

        screenshot = _browser_action(ctx, action="screenshot")
        if screenshot.startswith("⚠️ BROWSER_INFRA_ERROR"):
            if expect_chromium:
                pytest.fail(screenshot)
            pytest.skip(screenshot)
        raw = base64.b64decode(ctx.browser_state.last_screenshot_b64 or "")
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        cleanup_browser(ctx)  # one actor's session closes before the next actor opens its own
        local = tmp_path / "outside-start" / "index.html"
        local.parent.mkdir()
        local.write_text("<h1>Parent-readable local artifact</h1>", encoding="utf-8")
        try:
            assert "Parent-readable local artifact" in _browse_page(subagent_ctx, url=local.as_uri())
            assert "BROWSER_LOCAL_READONLY_BLOCKED" in _browser_action(subagent_ctx, action="evaluate", value="1 + 1")
        finally:
            cleanup_browser(subagent_ctx)

    finally:
        cleanup_browser(ctx)


def _pinned_chromium_or_skip() -> None:
    """The installed pinned Chromium for a real-browser smoke. Where CI declares chromium required
    (``OUROBOROS_EXPECT_BROWSER_ENGINES``) a missing Playwright or pinned browser FAILS the test;
    only an environment that does not expect it skips."""
    required = _CHROMIUM_REQUIRED
    if required:
        import playwright.sync_api  # noqa: F401 - a required engine's absence must fail, not skip
    else:
        pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    try:
        _pinned_executable()
    except chromium_runtime.ChromiumRefusal as refusal:
        (pytest.fail if required else pytest.skip)(refusal.tool_text())


def test_the_administrator_opt_out_is_real_warned_and_disclosed(tmp_path, static_page_url, monkeypatch, caplog):
    _pinned_chromium_or_skip()
    monkeypatch.setenv(chromium_runtime.SANDBOX_ENV, "off")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    try:
        with caplog.at_level(logging.WARNING, logger="ouroboros.tools.browser"):
            text = _browse_page(ctx, url=static_page_url)
        assert "Browser smoke OK" in text, text
        _assert_chromium_sandbox_facts(text, False)
        assert any("sandbox is OFF" in record.getMessage() for record in caplog.records)
    finally:
        cleanup_browser(ctx)


@pytest.mark.skipif(not (sys.platform.startswith("linux") and hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="Chromium refuses its sandbox for root on Linux only")
def test_root_on_linux_refuses_chromium_without_the_opt_out(tmp_path, static_page_url, monkeypatch):
    _pinned_chromium_or_skip()
    monkeypatch.delenv(chromium_runtime.SANDBOX_ENV, raising=False)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    try:
        text = _browse_page(ctx, url=static_page_url)
        assert text.startswith(f"⚠️ {chromium_runtime.SANDBOX_UNAVAILABLE}: "), text
        assert "running as root" in text.lower() and f"{chromium_runtime.SANDBOX_ENV}=off" in text
        assert ctx.browser_state.browser is None
    finally:
        cleanup_browser(ctx)


def test_browser_tools_launch_real_webkit_mobile_device(tmp_path, static_page_url):
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    expect_webkit = "webkit" in _EXPECTED_BROWSER_ENGINES or "all" in _EXPECTED_BROWSER_ENGINES
    try:
        try:
            text = _browse_page(ctx, url=static_page_url, engine="webkit", device="iPhone 13")
        except Exception as exc:
            msg = str(exc)
            if "Executable doesn't exist" in msg or "playwright install" in msg.lower():
                if expect_webkit:
                    raise AssertionError("expected WebKit browser executable is missing") from exc
                pytest.skip(msg)
            raise
        if text.startswith("⚠️ BROWSER_INFRA_ERROR"):
            if expect_webkit:
                pytest.fail(text)
            pytest.skip(text)
        assert "Browser smoke OK" in text
        assert getattr(ctx.browser_state, "_browser_engine", "") == "webkit"
        assert getattr(ctx.browser_state, "_browser_device", "") == "iPhone 13"
    finally:
        cleanup_browser(ctx)


async def _check_quiet_web_audio(page, script):
    # Record the native edges before the guard captures connect. No sources or microphone.
    context = await page.context.browser.new_context()
    try:
        await context.add_init_script("""(() => {
            const connect = AudioNode.prototype.connect;
            window.edges = [];
            AudioNode.prototype.connect = function (to, ...ports) {
                edges.push([this, to]);
                return connect.call(this, to, ...ports);
            };
        })();
        """ + script)
        probe = await context.new_page()
        await probe.goto("data:text/html,<title>Web Audio</title>")
        assert await probe.evaluate("""async () => {
            const linked = (a, b) => edges.some(([from, to]) => from === a && to === b);
            const offline = new OfflineAudioContext(1, 128, 8000), gain = offline.createGain();
            gain.connect(offline.destination);
            const rendered = await offline.startRendering();
            const ctx = new AudioContext(), out = ctx.destination;
            try {
                const node = ctx.createScriptProcessor(4096, 1, 1), tap = ctx.createGain();
                const returned = node.connect(tap).connect(out, 0, 0);
                const param = node.connect(tap.gain);
                tap.disconnect(out, 0, 0);
                tap.connect(out);
                tap.disconnect(out, 0);
                tap.connect(out);
                tap.disconnect(out);
                node.disconnect(tap.gain);
                node.disconnect(0);
                tap.disconnect();
                return {
                    offline: linked(gain, offline.destination) && rendered.length,
                    tap: linked(node, tap), param: linked(node, tap.gain) && param === undefined,
                    returned: returned === out,
                    speakerGains: edges.filter(([, to]) => to === out)
                        .map(([from]) => linked(tap, from) ? from.gain.value : null)
                };
            } finally { await ctx.close(); }
        }""") == {"offline": 128, "tap": True, "param": True, "returned": True, "speakerGains": [0]}
    finally:
        await context.close()


@pytest.mark.parametrize("engine", ["webkit", "chromium"])
def test_quiet_browser_preserves_real_playback_across_documents(tmp_path, engine):
    """Only silent input, even if the guard is missing. Never construct a speech utterance."""
    from ouroboros.tools.browser import _ensure_browser, quiet_browser_script
    from tests._browser_fakes import run_on

    expected = engine in _EXPECTED_BROWSER_ENGINES or "all" in _EXPECTED_BROWSER_ENGINES
    if engine == "chromium":
        _pinned_chromium_or_skip()
    elif not expected:
        pytest.importorskip("playwright.async_api")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path,
                      task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", ""))
        wav.writeframes(bytes(16000))
    source = "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()
    document = tmp_path / "player.html"
    document.write_text("""<!doctype html><audio autoplay></audio>
        <iframe name="child" srcdoc="<script>window.early = new Audio().muted</script>"></iframe>
        <button>Play</button><script>
          const a = new Audio();
          window.early = a.muted;
          a.muted = false;
          document.body.insertAdjacentHTML("beforeend", "<div><video autoplay></video></div>");
          document.querySelector("button").onclick = async () => {
            const markup = `<audio autoplay controls src="${a.src}"></audio>`;
            const host = window.closedHost = document.body.appendChild(document.createElement("div"));
            const root = host.attachShadow({mode: "closed"});
            root.innerHTML = markup;
            const detached = document.createElement("audio");
            const video = document.createElementNS("http://www.w3.org/1999/xhtml", "video");
            window.created = [detached.muted, video.muted];
            detached.toggleAttribute("autoplay", true);
            video.setAttributeNS(null, "autoplay", "");
            detached.src = video.src = a.src;
            const container = document.body.appendChild(document.createElement("div"));
            container.setHTMLUnsafe(`<div><template shadowrootmode="open">${markup}</template></div>`);
            const parsed = Document.parseHTMLUnsafe(
              `<section><div><template shadowrootmode="open">${markup}</template></div></section>`);
            const tree = document.body.appendChild(parsed.body.firstChild);
            const players = window.players = [root.firstChild, detached, video,
              container.firstChild.shadowRoot.firstChild, tree.firstChild.shadowRoot.firstChild];
            // Check after mutation delivery, before a late play/volumechange event could hide a leak.
            queueMicrotask(() => { window.beforePlayback = players.map(m => m.muted); });
            const states = window.states = [a.muted];
            const playing = a.play();
            window.promise = playing instanceof Promise;
            a.muted = false;
            states.push(a.muted);
            await playing;
            a.muted = false;
            states.push(a.muted);
          };
        </script>""", encoding="utf-8")

    async def exercise(page):
        muted = engine == "webkit"
        for _ in range(2):
            await page.goto(document.as_uri())
            assert await page.frame(name="child").evaluate("window.early") is muted
            states = await page.evaluate("[early, ...Array.from(document.querySelectorAll('audio,video'), m => m.muted)]")
            assert states == [muted] * 3
        await page.evaluate("src => { a.src = src; }", source)
        await page.click("button")
        await page.wait_for_function("states.length === 3 && a.currentTime > 0", timeout=10_000)
        assert await page.evaluate("[promise, ...states]") == [True, muted, muted, muted]
        assert await page.evaluate("""closedHost.shadowRoot === null &&
            players[0].matches("audio[autoplay][controls]:not([muted])")""")
        assert await page.evaluate("created") == [muted, muted]
        assert await page.evaluate("beforePlayback") == [muted] * 5
        assert await page.evaluate("players.map(m => m.muted)") == [muted] * 5
        # The first call comes before any mutation observer, on an element created outside the document.
        assert await page.evaluate("""() => {
            const video = document.createElement("video");
            video.play().catch(() => {});
            const immediately = video.muted;
            video.pause();
            return immediately;
        }""") is muted
        # Native speak rejects a plain EventTarget before it could queue any speech.
        probe = """
            const utterance = new EventTarget(), events = [];
            utterance.addEventListener("error", event => events.push(event.error));
            window.speechSynthesis.speak(utterance);
            await Promise.resolve();
            return events;
        """
        for frame in (page.main_frame, page.frame(name="child")):
            assert await frame.evaluate("async () => {" + probe + "}") == ["not-allowed"]
        assert await page.evaluate("""async () => {
            class SpeechSynthesis { speak() { throw Error("speech reached the device"); } }
            const window = {SpeechSynthesis, speechSynthesis: new SpeechSynthesis()};
            """ + quiet_browser_script("chromium") + ";" + probe + "}") == ["not-allowed"]
        if muted:
            await _check_quiet_web_audio(page, quiet_browser_script(engine))

    try:
        try:
            page, generation = _ensure_browser(ctx, engine=engine)
        except RuntimeError as exc:
            if not expected and "webkit is not already installed" in str(exc):
                pytest.skip(str(exc))
            raise
        run_on(generation, exercise(page))
    finally:
        cleanup_browser(ctx)


# #1606: the repaired built-in, through the registry and its sticky executor, against the
# production module-widget mount (web/modules/widget_module.js) and a plain iframe.
_REPO = pathlib.Path(__file__).resolve().parents[1]
_WIDGET = ("const root=document.querySelector('#root'); root.innerHTML=`<h2>VISIBLE_MODULE_CONTROL</h2>"
           "<button id=\"bridge\">Read through bridge</button><p id=\"answer\">Not read yet</p>`;"
           "document.querySelector('#bridge').onclick=async()=>{const r=await OuroborosWidget.fetch("
           "'/api/extensions/repro/probe'); document.querySelector('#answer').textContent=await r.text();};")
_WIDGET_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>srcdoc observer</title>
<body><h1>VISIBLE_PARENT_CONTROL</h1><iframe id="plain" src="/plain.html"></iframe>
<section><div id="mount"></div></section><pre id="status">Loading</pre>
<script type="module">import {mountModuleWidget} from '/web/modules/widget_module.js';
window.dispose = await mountModuleWidget(document.querySelector('#mount'),
  {skill: 'repro', ws_prefix: 'repro.', tab_id: 'main', generation: 'g1'},
  {kind: 'module', entry: 'widget.js', height: 240});
document.querySelector('#status').textContent = 'Parent mounted';
window.probe = () => { const f = document.querySelector('#mount iframe');
  return {srcdocLength: f.srcdoc.length, csp: f.srcdoc.includes('Content-Security-Policy'),
          sandbox: f.getAttribute('sandbox')}; };</script></body></html>"""


@pytest.fixture()
def widget_page_url():
    bodies = {"/": (_WIDGET_PAGE, "text/html"), "/plain.html": ("<p id='plain-ok'>PLAIN_FRAME_OK</p>", "text/html"),
              "/api/extensions/repro/module/widget.js": (_WIDGET, "text/javascript"),
              "/api/extensions/repro/probe": ("BRIDGE_CONSUMER_OK", "text/plain")}

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(_REPO), **kwargs)

        def do_GET(self):  # noqa: N802 - stdlib callback name
            if self.path not in bodies:
                return super().do_GET()
            body, kind = bodies[self.path][0].encode(), bodies[self.path][1]
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802 - stdlib callback name
            # The parent's lease controls; a classic mount mints its route lease before it frames the module.
            if not self.path.startswith("/api/widgets/asset-leases"):
                return self.send_error(404)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            token = "t" * 43
            reply = {"ok": True} if self.path.endswith("/revoke") else {
                "token": token, "base_url": f"/api/widget-resources/{token}/", "expires_in": 120, "renew_after": 40}
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_builtin_renders_the_production_srcdoc_widget_and_its_bridge(tmp_path, monkeypatch, widget_page_url, engine):
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")

    disable_safety(monkeypatch)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.task_id = registry._ctx.root_task_id = "root"
    expected = engine in _EXPECTED_BROWSER_ENGINES or "all" in _EXPECTED_BROWSER_ENGINES
    frame = "#mount iframe >> internal:control=enter-frame >> "
    with ThreadPoolExecutor(max_workers=1) as executor:
        def call(name, **args):
            return owner_pause.submit_tool(registry._ctx, name, executor.submit, registry.execute_result,
                                           name, args).result()
        try:
            page = call("browse_page", url=widget_page_url, engine=engine, wait_for="text=Parent mounted")
            if "Executable doesn't exist" in page.text or "playwright install" in page.text.lower():
                if expected:
                    pytest.fail(page.text[:500])
                pytest.skip(page.text[:300])
            assert "VISIBLE_PARENT_CONTROL" in (page.producer_text or ""), page.text
            conditions = page.host_annotations[-1]
            assert conditions.startswith(f"Browser conditions: {engine} ") and "except iframe.contentWindow" in conditions
            probe = call("browser_action", action="evaluate", value="JSON.stringify(window.probe())")
            facts = json.loads(probe.producer_text)
            assert facts["srcdocLength"] > 1000 and facts["csp"], facts  # the native setter ran
            assert facts["sandbox"] == "allow-scripts allow-pointer-lock allow-downloads"  # opaque origin kept
            assert probe.host_annotations == (conditions,)
            plain = call("browser_action", action="wait", selector="#plain >> internal:control=enter-frame >> #plain-ok")
            assert json.loads(plain.text)["status"] == "reached", plain.text
            visible = call("browser_action", action="wait", selector=frame + "text=VISIBLE_MODULE_CONTROL")
            assert json.loads(visible.text)["status"] == "reached", visible.text
            assert call("browser_action", action="click", selector=frame + "#bridge").status == "ok"
            answered = call("browser_action", action="wait", selector=frame + "#answer:has-text('BRIDGE_CONSUMER_OK')")
            assert json.loads(answered.text)["status"] == "reached", answered.text
            shot = call("browser_action", action="screenshot")
            assert shot.host_annotations == (conditions,)
            raw = base64.b64decode(registry._ctx.browser_state.last_screenshot_b64 or "")
            assert raw.startswith(b"\x89PNG")
            (tmp_path / f"srcdoc-widget-{engine}.png").write_bytes(raw)  # retained for visual inspection
        finally:
            executor.submit(cleanup_browser, registry._ctx).result()


# R7: the real extraction (Playwright text, DOM, the markdown walker and a caller's expression) is returned
# whole, never cut by the handler before the loop's exact-source delivery.
_BIG_MARKERS = ("BIG_HEAD_41d2", "BIG_MIDDLE_7f3a", "BIG_TAIL_9c1d")


@pytest.fixture()
def large_page_url():
    paragraphs = [f"<p>{('p%05d ' % i) * 10}</p>" for i in range(1600)]  # ~120 000 characters of text
    paragraphs.insert(800, f"<p>{_BIG_MARKERS[1]}</p>")
    body = f"<html><body><p>{_BIG_MARKERS[0]}</p>{''.join(paragraphs)}<p>{_BIG_MARKERS[2]}</p></body></html>".encode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib callback name
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_chromium_large_page_outputs_are_returned_whole(tmp_path, large_page_url, monkeypatch):
    disable_safety(monkeypatch)  # the handler itself, outside a call Safety reads
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    try:
        for output, floor in (("text", 100_000), ("markdown", 100_000), ("html", 110_000)):
            text = _browse_page(ctx, url=large_page_url, output=output)
            if text.startswith("⚠️ BROWSER_INFRA_ERROR"):
                pytest.skip(text[:300])
            assert len(text) > floor and "[truncated]" not in text, (output, len(text))
            assert all(marker in text for marker in _BIG_MARKERS), output
        evaluated = _browser_action(ctx, action="evaluate", value="'E'.repeat(25000) + 'EVAL_TAIL_5a5a'")
        assert "E" * 25_000 + "EVAL_TAIL_5a5a" in evaluated and "[truncated]" not in evaluated  # host notes may follow
    finally:
        cleanup_browser(ctx)


@pytest.fixture()
def click_service():
    """A form with a disabled Send, a Send the receiver answers late and a quick one, and its own receipt of the POSTs."""
    received: list = []
    answered = threading.Event()
    page = (b"<!doctype html><title>Click timer</title>"
            b'<form method="post" action="/late"><button id="off" disabled>Send</button></form>'
            b'<form method="post" action="/late"><button id="late">Send</button></form>'
            b'<form method="post" action="/quick"><button id="quick">Quick</button></form>')

    class Handler(http.server.BaseHTTPRequestHandler):
        def _reply(self, body, kind="text/html; charset=utf-8"):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - stdlib callback name
            if self.path == "/receipt":
                self._reply(json.dumps(received).encode(), "application/json")
            else:
                self._reply(page)

        def do_POST(self):  # noqa: N802 - stdlib callback name
            received.append(self.path)  # the receiver has the form before it answers
            if self.path == "/late":
                time.sleep(2)  # well past the click's 700 ms timer
                answered.set()
            self._reply(b"<!doctype html><title>Received</title><p>Received</p>")

        def log_message(self, *_args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield types.SimpleNamespace(url=f"http://127.0.0.1:{server.server_address[1]}/", received=received,
                                    answered=answered)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


def test_real_click_timer_expiry_may_have_fired_and_nothing_replays(tmp_path, click_service):
    """The same Playwright words end a click on a disabled Send (nothing reached the receiver) and on a working one the
    receiver took and answered late. Through the registry and the loop, the calling model reads that the click may have
    fired, then Playwright's own log, and the saved record holds that same text; the tab stays, nothing clicks twice,
    and the receiver's receipt, read twice, never grows past what the page really sent."""
    _pinned_chromium_or_skip()
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    ctx.task_id = ctx.root_task_id = "click-timer"
    write_task_result(tmp_path, ctx.task_id, "running", root_task_id=ctx.task_id)
    tools = ToolRegistry(tmp_path, tmp_path)
    tools.set_context(ctx)
    executor, messages, trace = StatefulToolExecutor(), [{"role": "user", "content": "go"}], {"tool_calls": []}

    def model_call(name, **args):  # one call as the loop runs a model's request: its tool message and trace entry
        call = {"id": f"call-{len(trace['tool_calls'])}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        handle_tool_calls([call], tools, tmp_path / "logs", ctx.task_id, executor, messages, trace,
                          lambda *_a, **_k: None)
        [read] = [row["content"] for row in messages if row["role"] == "tool" and row["tool_call_id"] == call["id"]]
        return read, trace["tool_calls"][-1]

    def receipt():  # the receiver's own account, read outside the browser
        with urllib.request.urlopen(click_service.url + "receipt", timeout=10) as response:
            return json.load(response)

    try:
        opened, _entry = model_call("browse_page", url=click_service.url)
        if "BROWSER_INFRA_ERROR" in opened:  # where chromium is required a broken engine is red, as above
            (pytest.fail if _CHROMIUM_REQUIRED else pytest.skip)(opened[:300])
        tab, first_lines = ctx.browser_state, set()
        for button, posts in (("off", []), ("late", ["/late"])):
            read, entry = model_call("browser_action", action="click", selector=f"#{button}", timeout=700)
            if posts:
                assert click_service.answered.wait(10), "the receiver finished its late answer"
            assert receipt() == posts, button
            said = f"⚠️ TOOL_ERROR (browser_action): {_CLICK_TIMEOUT_NOTE}"
            assert read.startswith(said + "Page.click: Timeout 700ms exceeded."), read
            assert "Call log:" in read and f'locator("#{button}")' in read, "Playwright's own log reaches the model"
            assert ("The click may already have taken effect" in read
                    and "check the result in the target service before repeating it" in read), button  # the advice, in plain words
            assert entry["is_error"] and entry["tool_result_code"] == "TOOL_ERROR"
            _manifest, record, _ref = read_call_payload(
                tmp_path, task_id=ctx.task_id, call_id=entry["trace_ref"]["manifest_ref"]["call_id"])
            assert record["result"] == read, "the saved details are the text the model read"
            first_lines.add(read.splitlines()[0])
        assert len(first_lines) == 1, "the premise: both timers end in the same words"
        assert receipt() == receipt() == ["/late"], "a read of the receipt clicks nothing"
        assert ctx.browser_state is tab, "the tab stays"
        gone, _entry = model_call("browser_action", action="wait", selector="#off", state="hidden", timeout=5000)
        assert json.loads(gone)["matched_elements"] == 0 and json.loads(gone)["url"].endswith("/late")
        model_call("browse_page", url=click_service.url)
        assert model_call("browser_action", action="click", selector="#quick")[0] == "Clicked: #quick"
        assert receipt() == ["/late", "/quick"]
    finally:
        cleanup_browser(ctx)
        executor.shutdown(wait=True)
