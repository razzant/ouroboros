"""Screens before the interface wear the owner's appearance, in real engines (#1111, owner decision A).

Real here: WebKit and Chromium; the gate's own login form through ``NetworkAuthGate`` on a live socket,
seen by a peer beyond loopback (a phone on the network), then its Unlock; the Telegram sidecar's own
bootstrap response, script and Content-Security-Policy; the launcher's own pre-server window pages (the
actual presenters, with pywebview replaced; the Git window for missing and for unverified Git); and the
terminal document delivered by the crash fuse after a server has served. Stand-ins:
the device's appearance
(``prefers-color-scheme`` emulation); storage the browser blocks (a ``localStorage`` getter that throws,
as with blocked site data); Telegram's SDK (a stub reporting its colour scheme); the network between
Telegram and the sidecar (routes answer with the sidecar's own responses); a failed start's facts (an exit
code and a traceback, worded by the launcher's own helper), pywebview's bridge and both clipboard APIs; and the native
window around a pre-server page (the page alone at that window's content size, its title bar taken as
28 px). The macOS
window's first frame is native: tests/test_launcher_window_chrome.py pins its contract, and only a built
app shows its pixels. ``OUROBOROS_UI_EVIDENCE_DIR`` keeps a screenshot of each screen in each theme.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytestmark = [pytest.mark.ui_browser]

REPO = pathlib.Path(__file__).resolve().parents[1]
PASSWORD = "network-gate-test-password"
ROOMS = {"light": "rgb(255, 255, 255)", "dark": "rgb(15, 15, 17)"}
ENGINES = ["chromium", "webkit"]
PUBLIC_ORIGIN = "https://quiet-river-42.trycloudflare.com"
TELEGRAM_SDK = "https://telegram.org/js/telegram-web-app.js"

# Before any page script: the stored choice, or none, and storage readable or blocked.
STORAGE = """(([saved, blocked]) => {
    try { if (saved === null) localStorage.removeItem('ouroboros.theme'); else localStorage.setItem('ouroboros.theme', saved); }
    catch (_) { /* an opaque document has no storage of its own */ }
    if (blocked) Object.defineProperty(window, 'localStorage', { configurable: true,
        get() { throw new DOMException('The operation is insecure.', 'SecurityError'); } });
    window.__cspViolations = [];
    addEventListener('securitypolicyviolation', (event) => __cspViolations.push(event.violatedDirective));
})(%s)"""


def _storage(saved, blocked) -> str:
    return STORAGE % json.dumps([saved, blocked])

# WCAG contrast of an element's text over what is painted under it (translucent layers composited).
CONTRAST = """(selector) => {
    const parse = (value) => { const m = /rgba?\\(([^)]+)\\)/.exec(value); if (!m) return null;
        const p = m[1].split(/[\\s,\\/]+/).filter(Boolean).map(Number); return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1]; };
    const over = (top, under) => [0, 1, 2].map((i) => top[i] * top[3] + under[i] * (1 - top[3])).concat(1);
    const element = document.querySelector(selector);
    const layers = [];
    for (let node = element; node; node = node.parentElement) layers.push(parse(getComputedStyle(node).backgroundColor));
    let under = [255, 255, 255, 1];
    for (const layer of layers.reverse()) if (layer && layer[3] > 0) under = over(layer, under);
    const ink = over(parse(getComputedStyle(element).color), under);
    const lum = (c) => { const f = (v) => ((v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
        return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
    const [a, b] = [lum(ink), lum(under)].sort((x, y) => y - x);
    return Math.round(((a + 0.05) / (b + 0.05)) * 100) / 100;
}"""


def _shoot(page, name: str) -> None:
    """Keep what the engine painted, when the run asked for evidence."""
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        path = pathlib.Path(root) / "theme-before-interface" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(path))


def _painted(page) -> dict:
    return page.evaluate("""() => ({theme: document.documentElement.dataset.theme,
        room: getComputedStyle(document.body).backgroundColor,
        wide: document.documentElement.scrollWidth > innerWidth,
        tall: document.documentElement.scrollHeight > innerHeight,
        storage: (() => { try { localStorage.length; return 'readable'; } catch (error) { return error.name; } })()})""")


@pytest.fixture
def engines():
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("set OUROBOROS_RUN_UI_SMOKE=1 to run browser UI smoke")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        launched = {}
        try:
            yield lambda name: launched.setdefault(name, getattr(playwright, name).launch(headless=True))
        finally:
            for browser in launched.values():
                browser.close()


@pytest.fixture
def gate_url(monkeypatch):
    """The real gate over the builtin interface tree, answering a peer beyond loopback."""
    import uvicorn
    from starlette.applications import Starlette
    from starlette.responses import HTMLResponse
    from starlette.routing import Route

    from ouroboros import server_auth
    from ouroboros.server_web import ServedUI

    monkeypatch.setattr(server_auth, "get_configured_network_password", lambda: PASSWORD)
    monkeypatch.setattr(server_auth, "_auth_secret_cache", b"\x01" * 32)  # no key file in a data root

    async def unlocked(_request):
        return HTMLResponse("<!doctype html><title>Unlocked</title><p id='unlocked'>Unlocked</p>")

    gate = server_auth.NetworkAuthGate(Starlette(routes=[Route("/", unlocked)]), served_ui=ServedUI(REPO))

    async def phone(scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            scope = {**scope, "client": ("198.51.100.23", 50000)}
        await gate(scope, receive, send)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(phone, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
        assert not thread.is_alive()


LOGIN_CASES = [  # saved choice, the device's appearance, storage blocked -> painted
    ("light", "dark", False, "light"),
    ("dark", "light", False, "dark"),
    ("system", "light", False, "light"),
    ("system", "dark", False, "dark"),
    (None, "light", False, "light"),
    (None, "dark", False, "dark"),
    ("light", "dark", True, "dark"),
    (None, "light", True, "light"),
]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_login_form_follows_the_saved_choice_else_the_device(engines, gate_url, engine):
    browser = engines(engine)
    for saved, device, blocked, expected in LOGIN_CASES:
        context = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                      color_scheme=device)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(_storage(saved, blocked))
        response = page.goto(gate_url + "/", wait_until="load")
        case = (saved, device, blocked)
        assert response.status == 401, case
        painted = _painted(page)
        assert painted["storage"] == ("SecurityError" if blocked else "readable"), case
        assert (painted["theme"], painted["room"]) == (expected, ROOMS[expected]), case
        assert not painted["wide"] and not painted["tall"], case
        assert page.get_attribute("#password", "autofocus") is not None, case  # headless WebKit ignores it
        for selector in (".gate h1", ".gate p", ".gate label", ".gate .btn-primary"):
            assert page.evaluate(CONTRAST, selector) >= 4.5, (case, selector)
        if saved == expected and not blocked and saved in ("light", "dark"):
            _shoot(page, f"login-{engine}-{expected}.png")
        assert errors == [], case
        context.close()


@pytest.mark.parametrize("engine", ENGINES)
def test_a_wrong_password_keeps_the_choice_and_the_right_one_unlocks(engines, gate_url, engine):
    browser = engines(engine)
    for saved, device in (("light", "dark"), ("dark", "light")):
        context = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                      color_scheme=device)
        page = context.new_page()
        page.add_init_script(_storage(saved, False))
        page.goto(gate_url + "/", wait_until="load")
        page.get_by_label("Password", exact=True).fill("not the password")
        with page.expect_navigation():
            page.get_by_role("button", name="Unlock", exact=True).click()
        alert = page.get_by_role("alert")
        assert alert.inner_text() == "Invalid password."
        assert _painted(page)["theme"] == saved
        assert page.evaluate(CONTRAST, ".gate .gate-error") >= 4.5, saved
        error_ink = page.evaluate("getComputedStyle(document.documentElement).getPropertyValue('--status-error-fg').trim()")
        assert alert.evaluate("(node) => getComputedStyle(node).color") == page.evaluate(
            "(ink) => { const probe = document.createElement('i'); probe.style.color = ink; document.body.append(probe);"
            " const value = getComputedStyle(probe).color; probe.remove(); return value; }", error_ink)
        page.locator("#password").focus()
        assert page.evaluate("getComputedStyle(document.activeElement).boxShadow") != "none"  # the field's ring
        page.keyboard.press("Alt+Tab" if engine == "webkit" else "Tab")  # macOS WebKit tabs to buttons with Option
        assert page.evaluate("document.activeElement.textContent.trim()") == "Unlock"
        assert page.evaluate("getComputedStyle(document.activeElement).outlineStyle") == "solid"
        _shoot(page, f"login-error-{engine}-{saved}.png")
        page.get_by_label("Password", exact=True).fill(PASSWORD)
        with page.expect_navigation():
            page.get_by_role("button", name="Unlock", exact=True).click()
        assert page.locator("#unlocked").inner_text() == "Unlocked"
        context.close()


def _sidecar(**seams):
    """The skill's own sidecar module (loaded as its tests load it) and one gateway on the public origin."""
    from tests.test_telegram_miniapp_sidecar import BOT_TOKEN, OWNER_ID, sidecar_module

    gateway = sidecar_module.TelegramProxySidecar(BOT_TOKEN, OWNER_ID, 8765, seams=sidecar_module.SidecarSeams(**seams))
    gateway.set_public_url(PUBLIC_ORIGIN + "/")
    return sidecar_module, gateway


def _sidecar_responses() -> dict:
    """The sidecar's own answers to an unauthenticated Telegram client: the bootstrap page and its script."""
    import httpx

    module, gateway = _sidecar()

    async def fetch():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway), base_url=PUBLIC_ORIGIN) as client:
            return {path: await client.get(path) for path in ("/", module.BOOTSTRAP_JS_PATH)}

    with ThreadPoolExecutor(1) as pool:  # Playwright's sync API already runs a loop on this thread
        answers = pool.submit(asyncio.run, fetch()).result()
    return {path: (answer.status_code, {key: value for key, value in answer.headers.items()
                                        if key not in ("content-length", "content-encoding")}, answer.content)
            for path, answer in answers.items()}


def _telegram_network(answers: dict, stub: str):
    """The network a Telegram client sees: Telegram's SDK (the stub) and the sidecar's own answers."""
    def answer(route):
        url = route.request.url
        if url == TELEGRAM_SDK:
            return route.fulfill(status=200, content_type="application/javascript", body=stub)
        path = url[len(PUBLIC_ORIGIN):] if url.startswith(PUBLIC_ORIGIN) else None
        if path in answers:
            status, headers, body = answers[path]
            return route.fulfill(status=status, headers=headers, body=body)
        if path == "/__telegram/auth":
            return None  # Telegram's launch data is checked elsewhere: the page stays connecting
        return route.abort()

    return answer


TELEGRAM_CASES = [  # saved choice, Telegram's scheme, the device's, storage blocked -> painted
    ("light", "dark", "dark", False, "light"),
    ("dark", "light", "light", False, "dark"),
    ("system", "light", "dark", False, "light"),  # System is Telegram's here, not the device's
    (None, "dark", "light", False, "dark"),
    (None, None, "light", False, "light"),  # no scheme from Telegram: the device's
    ("light", "dark", "light", True, "dark"),  # storage blocked: Telegram's
]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_telegram_connecting_page_follows_the_saved_choice_else_telegram(engines, engine):
    answers = _sidecar_responses()
    browser = engines(engine)
    for saved, scheme, device, blocked, expected in TELEGRAM_CASES:
        for launch in ("connecting", "outside"):
            context = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                          color_scheme=device)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            stub = ("window.Telegram = {WebApp: {colorScheme: %s, initData: %s, ready() { window.__ready = true; },"
                    " expand() {}}};") % ("undefined" if scheme is None else repr(scheme),
                                          repr("query_id=x" if launch == "connecting" else ""))

            page.route("**/*", _telegram_network(answers, stub))
            page.add_init_script(_storage(saved, blocked))
            page.goto(PUBLIC_ORIGIN + "/", wait_until="domcontentloaded")
            status = page.locator("#status")
            words = "Connecting to Ouroboros…" if launch == "connecting" else "Open this app from its Telegram bot menu."
            page.wait_for_function("(words) => document.getElementById('status').textContent === words", arg=words)
            case = (saved, scheme, device, blocked, launch)
            painted = _painted(page)
            assert (painted["theme"], painted["room"]) == (expected, ROOMS[expected]), case
            assert status.get_attribute("role") == "status"
            assert page.evaluate(CONTRAST, "#status") >= 4.5, case
            assert page.evaluate("window.__cspViolations") == [], case
            assert page.evaluate("Boolean(window.__ready)") is (launch == "connecting"), case
            if saved in ("light", "dark") and not blocked:
                _shoot(page, f"telegram-{launch}-{engine}-{expected}.png")
            assert errors == [], case
            context.close()


class _PublicOrigin:
    """The network of a Telegram client after a genuine launch: Telegram's SDK (the stub), and the public origin
    answered by the sidecar's own ASGI app, which validates the launch data, keeps the session and proxies the
    core's builtin page. The sidecar runs on a loop of its own: Playwright's sync API owns this thread's.
    Bounded at the handoff: the interface's own scripts (all but theme.js) are not served, so the page the
    sidecar hands off to paints from theme.js and the stylesheets alone, and nothing boots behind it."""

    def __init__(self, gateway, stub: str):
        import httpx

        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway), base_url=PUBLIC_ORIGIN)
        self.stub, self.seen = stub, []

    def __call__(self, route):
        request = route.request
        if request.url == TELEGRAM_SDK:
            return route.fulfill(status=200, content_type="application/javascript", body=self.stub)
        if not request.url.startswith(PUBLIC_ORIGIN + "/"):
            return route.abort()
        target = request.url[len(PUBLIC_ORIGIN):]
        path = target.split("?", 1)[0]
        if path.startswith("/static/") and path.endswith(".js") and path != "/static/theme.js":
            return route.abort()
        headers = {key: value for key, value in request.all_headers().items() if key != "host" and not key.startswith(":")}
        answer = asyncio.run_coroutine_threadsafe(self.client.request(
            request.method, target, headers=headers, content=request.post_data_buffer), self.loop).result(15)
        self.seen.append((request.method, path, answer.status_code))
        return route.fulfill(status=answer.status_code, body=answer.content, headers={
            key: value for key, value in answer.headers.multi_items()
            if key not in ("content-length", "content-encoding", "transfer-encoding")})

    def close(self):
        asyncio.run_coroutine_threadsafe(self.client.aclose(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


# Logs each document's painted palette: the bootstrap once parsed (it may leave before its load), the page it
# hands off to once its stylesheets have loaded.
PAINTED = """(() => {
    const core = () => !!document.querySelector('meta[name="ouroboros-ui-owner"]');
    const report = () => console.log('painted ' + JSON.stringify({core: core(),
        host: document.documentElement.dataset.ouroborosHost || '', theme: document.documentElement.dataset.theme,
        room: getComputedStyle(document.body).backgroundColor}));
    addEventListener('DOMContentLoaded', () => { if (!core()) report(); });
    addEventListener('load', () => { if (core()) report(); });
})();"""


@pytest.mark.parametrize("engine", ENGINES)
def test_a_genuine_telegram_launch_hands_off_in_the_same_palette(engines, engine):
    """Launch data signed with the bot token passes the sidecar's own check; its session cookie lets the page go
    to ``/``, which the sidecar proxies to the core's builtin page (stamped as the Telegram host). The connecting
    page and the page it hands off to paint the same palette: the saved choice, or with System and no saved choice
    the appearance Telegram and the device agree on. (The interface reads Telegram's scheme only once its Telegram
    adapter binds, after its scripts load: a device that disagrees with Telegram is that adapter's case.)"""
    import httpx
    from starlette.applications import Starlette
    from starlette.routing import Mount, Route

    from ouroboros.server_web import ServedUI
    from tests.test_telegram_miniapp_sidecar import signed_init_data

    served = ServedUI(REPO)
    core = Starlette(routes=[Route("/", served.index_page), Mount("/static", app=served.static)])
    browser = engines(engine)
    for saved, scheme in (("light", "dark"), ("dark", "light"), (None, "light"), (None, "dark")):
        _module, gateway = _sidecar(http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=core)))
        stub = ("window.Telegram = {WebApp: {colorScheme: %s, initData: %s, ready() {}, expand() {}}};"
                % (json.dumps(scheme), json.dumps(signed_init_data(auth_date=int(time.time())))))
        network = _PublicOrigin(gateway, stub)
        context = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                                      color_scheme=scheme)  # with System the device agrees with Telegram here
        page = context.new_page()
        painted, errors = [], []
        page.on("console", lambda message: painted.append(json.loads(message.text[8:]))
                if message.text.startswith("painted ") else None)
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.route("**/*", network)
            page.add_init_script(_storage(saved, False))
            page.add_init_script(PAINTED)
            page.goto(PUBLIC_ORIGIN + "/", wait_until="domcontentloaded")
            deadline = time.monotonic() + 15
            while len(painted) < 2 and time.monotonic() < deadline:
                page.wait_for_timeout(50)  # console events arrive after their document's own
            expected = saved or scheme
            case = (saved, scheme)
            assert [(entry["core"], entry["theme"], entry["room"]) for entry in painted] == [
                (False, expected, ROOMS[expected]), (True, expected, ROOMS[expected])], (case, painted)
            assert painted[1]["host"] == "telegram", case
            steps = [(method, path, status) for method, path, status in network.seen if not path.startswith("/static/")]
            assert steps == [("GET", "/", 200), ("GET", "/__telegram/bootstrap.js", 200),
                             ("POST", "/__telegram/auth", 204), ("GET", "/__telegram/session", 204),
                             ("GET", "/", 200)], (case, network.seen)
            assert ("GET", "/static/theme.js", 200) in network.seen, case
            assert errors == [], case
            if saved:
                _shoot(page, f"telegram-handoff-{engine}-{expected}.png")
        finally:
            context.close()
            network.close()


GIT_WINDOW = "Ouroboros — Setup Required"
FRAMES = {"Ouroboros": "already-running", GIT_WINDOW: "setup-required",
          "Ouroboros — Startup Failed": "startup-failed"}  # a window's name among the evidence frames
PERSONAL_GIT = "/Users/example-owner/Library/Developer/CommandLineTools/usr/bin/git"  # a path only the log may carry


LAST_LINE = "ModuleNotFoundError: No module named 'a_dependency_this_install_does_not_have_yet'"
FAKE_TOKEN = "sk-ant-api03-" + "A" * 90  # a fabricated shape understood by the real diagnostic mask


def _failed_start_output(*, with_token=False):
    from ouroboros.launcher_startup_failure import StartOutput

    # One start's own captured output, with enough lines to scroll and a long last line.
    trace = ["Traceback (most recent call last):", *(
        f'  File "/Users/example/Ouroboros/repo/ouroboros/module_{index}.py", line {index * 7}, in load_{index}'
        for index in range(37))]
    if with_token:
        trace.append(f"provider refused token {FAKE_TOKEN}")
    trace.append(LAST_LINE)
    return StartOutput(SimpleNamespace(returncode=1), SimpleNamespace(join=lambda timeout: None),
                       bytearray("\n".join(trace).encode("ascii") + b"\n"))


def _launcher_pages(monkeypatch) -> list:
    """Call the pre-server presenters with only a recording backend; never start a native loop."""
    import launcher
    from ouroboros.git_selection import GitUnverified
    from ouroboros.launcher_startup_failure import StartupFailure, git_setup_notice, show_git_required

    pages = []

    def capture(title, *, html, width, height, **_unused):
        frame = "-".join(filter(None, (FRAMES[title], case)))
        pages.append((frame, title, html, width, height - 28, notice))  # the ordinary title bar
        return object()

    webview = SimpleNamespace(create_window=capture, start=lambda **_unused: None, windows=[])
    background = SimpleNamespace(pre_main_window=lambda create, windows: nullcontext((create(), None)))
    with monkeypatch.context() as local:
        local.setitem(sys.modules, "webview", webview)
        local.setattr(launcher, "paint_room", lambda _window: None)
        case, notice = "", ()
        launcher._already_running_window("Only one instance can run at a time.")
        for case, unverified in (("missing", None), ("timeout", GitUnverified(PERSONAL_GIT))):
            notice = git_setup_notice(unverified)
            show_git_required(unverified, webview=webview, background=background,
                              attach=lambda _window: None, watch=lambda _window, _face: None)

    case, notice = "", ()
    failure = StartupFailure.of(_failed_start_output(), True, "5.12.0", pathlib.Path("/Users/example/Ouroboros/data/logs"))
    failure.show(webview, attach=lambda _window: None)
    assert sorted(page[0] for page in pages) == [
        "already-running", "setup-required-missing", "setup-required-timeout", "startup-failed"]
    return pages


def _assert_output_end(page):
    details = page.get_by_role("textbox", name="Details", exact=True)
    assert details.input_value().endswith(LAST_LINE)
    assert details.evaluate("node => node.scrollHeight > node.clientHeight && "
                            "node.scrollTop + node.clientHeight >= node.scrollHeight - 1")


def _assert_copy_details(page):
    """Always intercept both clipboard paths: no copy reaches the browser's host."""
    page.evaluate("""() => {
        window.copyProbe = {allow: true, exec: [], async: []};
        Object.defineProperty(document, 'execCommand', {value: (...args) => {
            const field = document.activeElement;
            copyProbe.exec.push([args, field.value.slice(field.selectionStart, field.selectionEnd)]);
            return copyProbe.allow;
        }});
        Object.defineProperty(navigator, 'clipboard', {value: {writeText(text) {
            copyProbe.async.push(text);
            return Promise.reject(new DOMException('fixture refused the copy', 'NotAllowedError'));
        }}});
    }""")
    details = page.locator("#details").input_value()
    button = page.get_by_role("button", name="Copy details", exact=True)
    button.click()
    page.wait_for_function("document.getElementById('status').textContent === 'Details copied.'")
    assert page.evaluate("copyProbe.exec") == [[["copy"], details]]
    assert page.evaluate("copyProbe.async") == []

    page.evaluate("copyProbe.allow = false")
    button.click()
    page.wait_for_function("document.getElementById('status').textContent.startsWith('Select and copy')")
    assert page.evaluate("copyProbe.exec") == [[["copy"], details], [["copy"], details]]
    assert page.evaluate("copyProbe.async") == [details]
    assert page.locator("#details").evaluate("node => node === document.activeElement && "
                                             "node.selectionStart === 0 && node.selectionEnd === node.value.length")


@pytest.mark.parametrize("engine", ENGINES)
def test_windows_before_the_server_follow_the_device(engines, engine, monkeypatch):
    from ouroboros.platform_layer import git_install_hint

    pages = _launcher_pages(monkeypatch)
    browser = engines(engine)
    for frame, title, html, width, height, notice in pages:
        for device in ("light", "dark"):
            context = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=2,
                                          color_scheme=device)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.set_content(html, wait_until="load")
            assert page.title() == title, (frame, device)
            painted = _painted(page)
            assert (painted["theme"], painted["room"]) == (device, ROOMS[device]), (frame, device)
            assert not painted["wide"] and not painted["tall"], (frame, device)
            for selector in ("h2", ".window p"):
                assert page.evaluate(CONTRAST, selector) >= 4.5, (frame, device, selector)
            if page.locator(".window p.muted").count():  # the next step's own line
                assert page.evaluate(CONTRAST, ".window p.muted") >= 4.5, (frame, device)
            else:
                assert not notice, (frame, device)
            if notice:  # the Git window says what launcher.py gives, and each case its own way on
                text = page.locator(".window").inner_text()
                assert all(part in text for part in notice), (frame, text)
                assert "example-owner" not in html, (frame, text)
                if frame.endswith("missing"):
                    assert git_install_hint() in text and "Open Ouroboros again" not in text, (frame, text)
                else:
                    assert "Open Ouroboros again" in text and "launcher.log" in text, (frame, text)
                    assert git_install_hint() not in text, (frame, text)
            _shoot(page, f"window-{frame}-{engine}-{device}.png")
            if frame == "startup-failed":  # the output scrolls in its own field, its end in view; both commands answer
                assert page.get_by_role("heading", name="Ouroboros failed to start", exact=True).is_visible()
                _assert_output_end(page)
                _assert_copy_details(page)
                page.click("#open-logs")  # no pywebview bridge here: the page says so instead of failing silently
                page.wait_for_function("document.getElementById('status').textContent.startsWith('The logs folder did not open')")
            assert errors == [], (frame, device)
            context.close()


@pytest.mark.parametrize("engine", ENGINES)
def test_the_crash_fuse_page_paints_and_its_actions_answer(engines, engine, tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros.launcher_startup_failure import CrashFuse

    monkeypatch.setattr(config, "load_settings", lambda **_kwargs: {})  # synthetic Settings, real output mask
    log_dir = tmp_path / "logs"
    fuse = CrashFuse("5.12.0", log_dir, 120)
    fuse.trip(_failed_start_output(with_token=True), crashes=5, served=True)
    html = fuse.document("http://127.0.0.1:1")["html"]
    assert FAKE_TOKEN not in html
    browser = engines(engine)
    for device in ("light", "dark"):
        # Main's minimum window (800 × 500), less the ordinary title bar as above.
        context = browser.new_context(viewport={"width": 800, "height": 472}, device_scale_factor=2,
                                      color_scheme=device)
        try:
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.set_content(html, wait_until="load")
            assert page.title() == "Ouroboros — Stopped"
            assert page.get_by_role("heading", name="Ouroboros stopped", exact=True).is_visible()
            assert fuse.failure.what_failed in page.locator(".window").inner_text()
            details = page.locator("#details").input_value()
            assert details == fuse.failure.details
            assert all(str(log_dir / name) in details for name in ("launcher.log", "agent_stdout.log"))
            assert "REDACTED" in details and FAKE_TOKEN not in details
            _assert_output_end(page)

            panic = page.locator("#panic")
            assert panic.count() == 1 and not panic.is_visible()  # the page must not offer an unavailable action
            logs = page.get_by_role("button", name="Open logs folder", exact=True)
            logs.click()
            status = page.get_by_role("status")
            assert status.inner_text() == "The logs folder did not open. Its path is above."

            page.evaluate("""() => {
                window.bridgeCalls = [];
                window.pywebview = {api: {
                    open_logs_folder: async (...args) => { bridgeCalls.push(['logs', args]); return {ok: true}; },
                    panic_stop: async (...args) => { bridgeCalls.push(['panic', args]);
                        return {status: 'stopping', persisted: true}; }
                }};
                window.dispatchEvent(new Event('pywebviewready'));
            }""")
            assert panic.is_visible()
            logs.click()
            page.wait_for_function("document.getElementById('status').textContent === ''")
            assert page.evaluate("bridgeCalls") == [["logs", []]]

            painted = _painted(page)
            assert (painted["theme"], painted["room"]) == (device, ROOMS[device])
            assert not painted["wide"] and not painted["tall"], (engine, device, painted)
            for selector in ("h2", ".window p", ".window p.muted", "#details", "#open-logs", "#copy-details", "#panic"):
                assert page.evaluate(CONTRAST, selector) >= 4.5, (engine, device, selector)
            assert page.locator(".failure-actions").evaluate("node => [...node.children].every(button => {"
                "const r = button.getBoundingClientRect(); return r.width > 0 && r.height > 0 && r.left >= 0 && "
                "r.top >= 0 && r.right <= innerWidth && r.bottom <= innerHeight; })"), (engine, device)
            _shoot(page, f"window-stopped-{engine}-{device}.png")

            _assert_copy_details(page)
            page.get_by_role("button", name="Panic", exact=True).click()  # JS stand-in only; no native action
            page.wait_for_function("document.getElementById('status').textContent === 'Panic is stopping Ouroboros.'")
            assert page.evaluate("bridgeCalls") == [["logs", []], ["panic", []]]
            for calls, reply in enumerate(({"persisted": True}, {"status": "stopping", "persisted": 1},
                                           {"status": "stopping"}, None), start=3):
                page.evaluate("""reply => {
                    document.getElementById('status').textContent = '';
                    window.pywebview.api.panic_stop = async (...args) => {
                        bridgeCalls.push(['panic', args]);
                        if (reply === null) throw Error('answer lost after submission');
                        return reply;
                    };
                }""", reply)
                panic.click()
                page.wait_for_function("document.getElementById('status').textContent.startsWith('Panic was not confirmed.')")
                assert "Check Ouroboros on the host computer." in status.inner_text()
                assert page.evaluate("bridgeCalls") == [["logs", []], *([["panic", []]] * (calls - 1))]

            # Main at 200% page zoom: half the CSS viewport in both directions,
            # not merely more screenshot pixels. Deep install paths must wrap.
            long_path = log_dir.joinpath(*(["installation-directory-" * 5] * 3))
            compact = replace(fuse.failure, log_dir=long_path)
            page.set_viewport_size({"width": 400, "height": 236})
            page.set_content(compact.document(), wait_until="load")
            page.evaluate("""() => {
                window.pywebview = {api: {panic_stop: async () => ({status: 'stopping', persisted: true})}};
                window.dispatchEvent(new Event('pywebviewready'));
                window.scrollTo(0, 0);
            }""")
            painted = _painted(page)
            assert not painted["wide"] and painted["tall"], (engine, device, painted)
            heading = page.get_by_role("heading", name="Ouroboros stopped", exact=True)
            bounds = heading.bounding_box()
            assert bounds is not None and 0 <= bounds["y"] < bounds["y"] + bounds["height"] <= 236
            assert str(long_path / "launcher.log") in page.locator("#details").input_value()
            _assert_output_end(page)
            _shoot(page, f"window-stopped-{engine}-{device}-compact.png")
            for control in ("#open-logs", "#copy-details", "#panic"):
                button = page.locator(control)
                button.scroll_into_view_if_needed()
                assert button.evaluate("node => { const r = node.getBoundingClientRect(); "
                                       "return r.width > 0 && r.height > 0 && r.left >= 0 && r.right <= innerWidth "
                                       "&& r.top >= 0 && r.bottom <= innerHeight; }"), (engine, device, control)
            page.locator("#panic").click()
            page.wait_for_function("document.getElementById('status').textContent === 'Panic is stopping Ouroboros.'")
            assert errors == [], (engine, device)
        finally:
            context.close()
