"""The builtin program kept by its content versions, in real engines (Chromium and WebKit).

Real here: this tree's builtin index and ``/static`` (``ServedUI``) under its own gzip middleware in uvicorn on
loopback, and Playwright's own headless browsers with a profile of their own (its caches as a browser keeps
them). Stand-ins: no API, socket or data, so those reads fail; the module graph does not wait for them. The
server's own record of what reached it is the proof: every module of the first load was asked for at one
address only, the one its current version names (so it ran once), an absolute ``/static/modules/...`` import,
as a skill writes it, is the very module the app reached by a relative one, and a second load of the index in
the same browser context asks for no module, library or stylesheet at all.
"""
from __future__ import annotations

import collections
import hashlib
import os
import pathlib
import socket
import threading
import time

import pytest

pytestmark = [pytest.mark.ui_browser]

REPO = pathlib.Path(__file__).resolve().parents[1]
WEB = REPO / "web"
PROGRAM = (".js", ".css")


def _version(rel: str) -> str:
    """SHA-256 over the file's bytes, a script's over its type first."""
    mark = b"text/javascript\0" if rel.lower().endswith((".js", ".mjs")) else b""
    return hashlib.sha256(mark + (WEB / rel).read_bytes()).hexdigest()[:12]


@pytest.fixture
def playwright_api():
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("set OUROBOROS_RUN_UI_SMOKE=1 to run browser UI smoke")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        yield playwright


@pytest.fixture
def served():
    """The builtin interface on a live socket, with the (path, query) of every request that reached it."""
    import uvicorn
    from starlette.applications import Starlette
    from starlette.routing import Route

    from ouroboros import server_web

    interface = server_web.ServedUI(REPO)
    app = Starlette(routes=[Route("/", interface.index_page), *interface.mounts()],
                    middleware=server_web.TEXT_COMPRESSION)
    seen: list[tuple[str, str]] = []

    async def recorded(scope, receive, send):
        if scope["type"] == "http":
            seen.append((scope["path"], scope.get("query_string", b"").decode("latin-1")))
        await app(scope, receive, send)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(recorded, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}", seen
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
        assert not thread.is_alive()


def _settled(page, seen, since: int) -> list[tuple[str, str]]:
    """The program files asked for since ``since``, once the server has heard of no new one for 1.5 s."""
    def program():
        return [(path, query) for path, query in seen[since:]
                if path.startswith("/static/") and path.endswith(PROGRAM)]

    deadline, count, quiet = time.monotonic() + 30, -1, time.monotonic()
    while time.monotonic() < deadline:
        if len(program()) != count:
            count, quiet = len(program()), time.monotonic()
        elif time.monotonic() - quiet >= 1.5:
            break
        page.wait_for_timeout(100)
    return program()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_second_load_asks_for_no_program_file_and_each_module_runs_once(playwright_api, served, engine, tmp_path):
    url, seen = served
    context = getattr(playwright_api, engine).launch_persistent_context(
        str(tmp_path / f"{engine}-profile"), headless=True, viewport={"width": 390, "height": 844})
    try:
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(url + "/", wait_until="load", timeout=90_000)
        addresses = collections.defaultdict(set)
        for path, query in _settled(page, seen, 0):
            addresses[path].add(query)
        assert {"/static/app.js", "/static/theme.js", "/static/ui.css", "/static/modules/toast.js"} <= set(addresses)
        assert len(addresses) > 100, sorted(addresses)
        for path, queries in addresses.items():  # one address each: the one the file's current bytes name
            assert queries == {f"v={_version(path.removeprefix('/static/'))}"}, (path, queries)

        # A skill imports /static/modules/toast.js by its absolute address; the app imported it relatively.
        mark = len(seen)
        same = page.evaluate("async ([plain, versioned]) => (await import(plain)) === (await import(versioned))",
                             ["/static/modules/toast.js", f"/static/modules/toast.js?v={_version('modules/toast.js')}"])
        assert same is True and _settled(page, seen, mark) == []

        mark = len(seen)
        page.goto(url + "/?again=1", wait_until="load", timeout=90_000)  # a new navigation, not a reload
        assert ("/", "again=1") in seen[mark:]  # the index itself is asked for every time
        assert _settled(page, seen, mark) == [], "a kept program file was asked for again"
    finally:
        context.close()
