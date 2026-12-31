"""Terminal startup at the real editor and checked-client seam, without any real network or launch."""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from ouroboros import cli, cli_local_http, packaged_cli
from ouroboros.cli_interactive import Session, _session
from ouroboros.cli_interactive_wire import Gateway, WireError

HINT = "http://127.0.0.1:8765"
INSTALLED = "http://127.0.0.1:8766"


@pytest.fixture(autouse=True)
def synthetic_only(monkeypatch):
    for owner, method in ((Gateway, "socket"), (cli_local_http.LocalOwnerClient, "request"),
                          (cli, "_start_local_server"), (packaged_cli, "_launch_desktop_app")):
        monkeypatch.setattr(owner, method, Mock(side_effect=AssertionError(f"unexpected {method}")))


@asynccontextmanager
async def editor(gateway, **kwargs):
    parts = []

    class Output(DummyOutput):
        def write_raw(self, data):
            parts.append(data)

        write = write_raw

    async def shown(phrase):
        async def wait():
            while phrase not in "".join(parts):
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait(), 3)
        except asyncio.TimeoutError:
            pytest.fail(f"Missing {phrase!r} in {''.join(parts)!r}")

    with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
        session = asyncio.create_task(_session(gateway, "", **kwargs))
        try:
            yield keys.send_text, shown, session
        finally:
            if not session.done():
                session.cancel()
            await asyncio.gather(session, return_exceptions=True)


def fake_launch(monkeypatch, tmp_path, packaged):
    process = Mock()
    process.poll.return_value = None
    source = Mock(return_value=process)
    runtime = packaged_cli.PackagedRuntime(tmp_path / "bundle", tmp_path / "python", tmp_path,
                                          tmp_path / "repo", tmp_path / "data", "fixture")
    app = Mock()
    monkeypatch.setattr(packaged_cli, "resolve_packaged_runtime", Mock(return_value=runtime))
    monkeypatch.setattr(packaged_cli, "_launch_desktop_app", app)
    monkeypatch.setattr(cli, "_start_local_server", source)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    if packaged:
        monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    launch, other = (app, source) if packaged else (source, app)

    def binding():
        if not launch.called:
            raise cli.ConnectionCLIError("No recorded main binding")
        return {"host": "127.0.0.1", "port": 8766}

    monkeypatch.setattr(cli_local_http, "main_binding", binding)
    return launch, other


@pytest.mark.parametrize("packaged, panic", [(False, "/PaNiC NoW  "), (True, "/panic"), (False, "")],
                         ids=["source-panic", "app-panic", "source-exit"])
def test_cold_editor_can_panic_or_exit_during_a_blocked_health_exchange(tmp_path, monkeypatch, packaged, panic):
    launch, other = fake_launch(monkeypatch, tmp_path, packaged)
    probing, release, done = threading.Event(), threading.Event(), threading.Event()
    attempts = []

    def request(client, method, path, body=None):
        assert client.base_url == INSTALLED  # the recorded binding, not the unchanged hint
        if (method, path) == ("GET", "/api/health"):
            probing.set()
            try:
                release.wait(6)
                return {"status": "ok", "abi_version": "fixture", "boot": {"dialogue_ready": False}}
            finally:
                done.set()
        assert (method, path, body["cmd"]) == ("POST", "/api/command", "/panic")
        attempts.append(body)
        return {"status": "ok", "persisted": True}

    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request", request)

    async def check():
        async with editor(Gateway(HINT, local=True), start_at="") as (send, shown, running):
            await shown("Connecting")
            assert await asyncio.to_thread(probing.wait, 2)
            if panic:
                send(f"{panic}\r")
                await shown("Panic accepted.")
                send("/panic now\r" if packaged else "/panic\r")
                await shown("Panic was already attempted")
            send("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    try:
        asyncio.run(check())
        # asyncio.run itself returned with the read still blocked, so /exit didn't merely hide its window.
        assert not done.is_set()
    finally:
        release.set()
        if probing.is_set():
            assert done.wait(2)
    assert len(attempts) == int(bool(panic))
    launch.assert_called_once()
    other.assert_not_called()


def test_the_terminal_reads_panic_as_a_whole_word_and_sends_no_lookalike():
    async def check():
        gateway = SimpleNamespace(panic=AsyncMock(return_value=True))
        with create_pipe_input() as keys, create_app_session(input=keys, output=DummyOutput()):
            session = Session(gateway, "")
            # An older core behind --url takes any word that begins with /panic as Panic: such words stay here.
            for text in ("/panicnow", "/panic-report.txt", "/panic/reports"):
                assert session.special(text)
                assert session.panic_task is None
            assert not session.special("Explain /panic now")
            gateway.panic.assert_not_called()
            for text in ("/panic later", "/panic now please", "/panic\nnow", "/panic!"):
                session = Session(gateway, "")
                assert session.special(text)
                await session.panic_task
            assert gateway.panic.await_count == 4

    asyncio.run(check())


def test_early_panic_without_an_address_is_not_queued_for_the_future_binding(tmp_path, monkeypatch):
    launch, other = fake_launch(monkeypatch, tmp_path, False)
    published = threading.Event()
    binding = cli_local_http.main_binding

    def delayed_binding():
        if not published.is_set():
            raise cli.ConnectionCLIError("No address yet")
        return binding()

    monkeypatch.setattr(cli_local_http, "main_binding", delayed_binding)
    request = Mock(side_effect=AssertionError("no request may be replayed"))
    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request", request)

    async def check():
        async with editor(Gateway(HINT, local=True), start_at="") as (send, shown, running):
            await shown("Starting the local Ouroboros server")
            send("/panic\r")
            await shown("Panic was not confirmed")
            published.set()
            send("/panic\r")
            await shown("Panic was already attempted")
            send("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    launch.assert_called_once_with(HINT)
    other.assert_not_called()
    request.assert_not_called()


def test_cold_named_origin_never_follows_the_other_port(tmp_path, monkeypatch):
    launch, _ = fake_launch(monkeypatch, tmp_path, False)
    request = Mock(side_effect=AssertionError("the owner named a different address"))
    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request", request)

    async def check():
        gateway = Gateway(HINT, local=True)
        async with editor(gateway, start_at=HINT) as (_send, shown, running):
            await shown("not the named address")
            assert await asyncio.wait_for(running, 3) == 2
        assert gateway.base_url == HINT

    asyncio.run(check())
    launch.assert_called_once_with(HINT)
    request.assert_not_called()


def test_a_verified_binding_can_be_published_before_the_listener_accepts(monkeypatch):
    monkeypatch.setattr(cli_local_http, "main_binding", lambda: {"host": "127.0.0.1", "port": 8766})
    health = Mock(side_effect=[cli.ConnectionCLIError("Connection refused"), {
        "status": "ok", "abi_version": "fixture", "boot": {"dialogue_ready": False},
    }])
    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request", health)

    async def check():
        async with editor(Gateway(INSTALLED, local=True)) as (send, shown, running):
            await shown("Dialogue is not ready yet. /panic and /exit are available.")
            send("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    assert health.call_count == 2
    Gateway.socket.assert_not_called()
    cli._start_local_server.assert_not_called()


def test_remote_boot_and_setup_send_owner_to_app_for_panic(monkeypatch):
    async def call(_gateway, method, path):
        assert method == "GET"
        if path == "/api/health":
            return {"status": "ok", "abi_version": "fixture", "boot": {"phase": "ready", "dialogue_ready": False}}
        assert path == "/api/onboarding/bootstrap"
        raise WireError("Sign-in needed", 403)

    monkeypatch.setattr(Gateway, "call", call)

    async def check():
        async with editor(Gateway("https://fixture.invalid")) as (send, shown, running):
            await shown("Dialogue is not ready yet. /exit is available. Use Panic in the app or on the host computer.")
            await shown("To sign in, continue in the app or browser. /exit is available.")
            send("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    Gateway.socket.assert_not_called()
    cli._start_local_server.assert_not_called()


def test_boot_gates_the_room_and_a_moved_binding_does_not_reconnect_the_old_origin(tmp_path, monkeypatch):
    launch, _ = fake_launch(monkeypatch, tmp_path, False)
    health_ready = threading.Event()
    port = 8766
    reads, frames, sockets = [], [], []
    monkeypatch.setattr(cli_local_http, "main_binding", lambda: {"host": "127.0.0.1", "port": port}
                        if launch.called else _missing_binding())

    def request(client, method, path, body=None):
        assert method == "GET" and client.base_url == INSTALLED
        reads.append(path)
        if path == "/api/health":
            return {"status": "ok", "abi_version": "fixture", "boot": {"dialogue_ready": health_ready.is_set()}}
        if path.startswith("/api/chat/history?"):
            return {"messages": []}
        assert path == "/api/state?view=compact"
        return {"works": []}

    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request", request)

    async def check():
        nonlocal port
        disconnected = asyncio.Event()

        class Socket:
            async def recv(self):
                await disconnected.wait()
                raise WireError("synthetic disconnect")

            async def send(self, frame):
                frames.append(json.loads(frame))

        @asynccontextmanager
        async def socket(gateway):
            sockets.append(gateway.base_url)
            yield Socket()

        monkeypatch.setattr(Gateway, "socket", socket)
        async with editor(Gateway(HINT, local=True), start_at="") as (send, shown, running):
            await shown("Dialogue is not ready yet.")
            send("Saved only in the editor\r")
            await shown("Draft kept.")
            assert reads == ["/api/health"] and sockets == frames == []
            health_ready.set()
            await shown("Choose where to talk.")
            send("1\r")
            await shown(f"Connected to {INSTALLED} · Main.")
            assert frames == []
            send("\r")
            await shown("You: Saved only in the editor")
            while not frames:
                await asyncio.sleep(0.01)
            port = 8767
            disconnected.set()
            await shown("it is now at http://127.0.0.1:8767")
            send("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    assert sockets == [INSTALLED]
    assert [(f["chat_id"], f["content"]) for f in frames] == [(1, "Saved only in the editor")]
    launch.assert_called_once_with(HINT)


def _missing_binding():
    raise cli.ConnectionCLIError("No recorded main binding")
