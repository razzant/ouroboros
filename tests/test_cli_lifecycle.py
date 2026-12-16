"""Terminal exit, or a refused startup read, at the editor's own wire boundaries."""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from ouroboros import cli_local_http, cli_rooms
from ouroboros import cli_interactive as cli
from ouroboros import cli_interactive_wire as wire

LOCAL = "http://127.0.0.1:8766"
REMOTE = "https://terminal.example.invalid"


async def _until(ready):
    async def wait():
        while not ready():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), 3)


@asynccontextmanager
async def _editor(gateway, *, network=False):
    chunks = []

    class Output(DummyOutput):
        def write_raw(self, text):
            chunks.append(text)

        write = write_raw

    async def idle():
        await asyncio.Event().wait()

    with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
        session = cli.Session(gateway, "")
        if not network:
            session.network = idle  # use the fixture's selected room/socket, with no dial
        running = asyncio.create_task(session.run())
        try:
            await _until(lambda: chunks)
            yield session, keys.send_text, running, lambda: "".join(chunks)
        finally:
            if not running.done():
                running.cancel()
            await asyncio.gather(running, return_exceptions=True)


async def _ready(session, ws=None):
    session.modal.cancel()  # this fixture supplies a selected room without a real WS or history fetch
    await asyncio.gather(session.modal, return_exceptions=True)
    session.rooms[1] = session.view = cli.RoomView(cli_rooms.Room())
    session.ws = ws if ws is not None else object()
    session.ready = session.online = session.baseline = True
    session.profile = "synthetic-profile"


@pytest.mark.parametrize("leave", ["/exit\r", "\x04"], ids=["exit", "ctrl-d"])
def test_detach_distinguishes_an_outbound_frame_from_one_still_queued(leave):
    async def check():
        async with _editor(wire.Gateway(REMOTE)) as (session, keys, running, text):
            sent = []

            async def send(raw):
                sent.append(json.loads(raw))

            await _ready(session, SimpleNamespace(send=send))
            keys("Send before exit\r")
            await _until(lambda: sent)
            async with session.send_lock:
                keys("Still in the terminal\r")
                await _until(lambda: len(session.view.sends) == 2)
                keys(leave)
                assert await asyncio.wait_for(running, 3) == 0
                assert [frame["content"] for frame in sent] == ["Send before exit"]
                assert "1 message(s) never sent." in text()
                assert "1 send(s) not confirmed as saved." in text()
                assert "Left the terminal." in text() and "Work goes on." not in text()

    asyncio.run(check())


@pytest.mark.parametrize("episode_live, work_live", [(True, True), (True, False), (False, True)],
                         ids=["working-episode", "paused-episode", "ended-episode-live-tail"])
def test_normal_detach_uses_the_live_work_not_the_episode_or_receipt(episode_live, work_live):
    async def check():
        async with _editor(wire.Gateway(REMOTE)) as (session, keys, running, text):
            sent = []

            async def send(raw):
                frame = json.loads(raw)
                sent.append(frame["content"])
                session.receipt(session.view, frame["client_message_id"],
                                {"chat_id": 1, "role": "user", "ingress_accepted": True,
                                 "ingress_dispatched": True}, earlier=False)

            await _ready(session, SimpleNamespace(send=send))
            session.state = {"works": [{"room": 1, "episode": {"task_id": "current", "live": episode_live},
                                        "activity": "working" if work_live else "paused", "live": work_live}]}
            keys("Received work\r")
            await _until(lambda: sent)
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0
            assert sent == ["Received work"] and "Left the terminal." in text()
            assert ("Work goes on." in text()) is work_live
            assert "not confirmed as saved." not in text() and "never sent." not in text()

    asyncio.run(check())


def test_remote_toolbar_does_not_offer_panic_before_socket_but_command_still_reports_failure():
    async def check():
        async with _editor(wire.Gateway(REMOTE)) as (session, keys, running, text):
            assert session.view is None and session.ws is None
            assert "/exit" in session.status(100) and "/panic" not in session.status(100)
            keys("/panic\r")
            await _until(lambda: "Panic was not confirmed" in text())
            assert session.panic_task is not None and "Use Panic in the app or on the host computer." in text()
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())


@pytest.mark.parametrize("receipt", ["idle", "accepted-only", "dispatch-owed", "dispatch-entered"])
def test_detach_never_infers_running_work_from_chat_receipts(receipt):
    async def check():
        async with _editor(wire.Gateway(REMOTE)) as (session, keys, running, text):
            sent = []

            async def send(raw):
                frame = json.loads(raw)
                sent.append(frame)
                facts = {"chat_id": 1, "role": "user", "ingress_accepted": True}
                if receipt == "dispatch-owed":
                    facts["ingress_pending"] = True
                if receipt == "dispatch-entered":
                    facts["ingress_dispatched"] = True
                session.receipt(session.view, frame["client_message_id"], facts, earlier=False)

            await _ready(session, SimpleNamespace(send=send))
            if receipt != "idle":
                keys("I may or may not have started work\r")
                await _until(lambda: sent)
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0
            assert len(sent) == int(receipt != "idle") and "Left the terminal." in text()
            assert "Work goes on." not in text() and "not confirmed as saved" not in text()
            assert ("dispatch still owed" in text()) == (receipt == "dispatch-owed")
            assert ("dispatch unconfirmed" in text()) == (receipt == "accepted-only")

    asyncio.run(check())


class _Blocked:
    """Finite blocking double; always released and joined by the test, not by the terminal."""

    def __init__(self):
        self.entered, self.release, self.done = (threading.Event() for _ in range(3))

    def read(self, *_args):
        self.entered.set()
        try:
            assert self.release.wait(8), "test never released the blocking double"
        finally:
            self.done.set()

    def finish(self):
        self.release.set()
        if self.entered.is_set():
            assert self.done.wait(2)


@pytest.fixture
def local_gateway(monkeypatch):
    monkeypatch.setattr(cli_local_http, "main_binding", lambda: {"host": "127.0.0.1", "port": 8766})
    return wire.Gateway(LOCAL, local=True)


@pytest.mark.parametrize("during", ["state", "matching", "picker"])
def test_exit_does_not_join_a_blocked_read(local_gateway, monkeypatch, during):
    blocked = _Blocked()

    def request(_client, method, path, _body=None):
        assert method == "GET" and path == ("/api/state" if during == "state" else "/api/projects?all=1")
        blocked.read()
        return {"projects": [], "works": [], "complete": True}

    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request", request)
    if during == "matching":
        monkeypatch.setattr(cli_rooms, "place", blocked.read)

    async def check():
        async with _editor(local_gateway) as (session, keys, running, text):
            if during == "state":
                await _ready(session)
                session.refresh_state()
            else:
                session.first_connection.set()
                if during == "picker":
                    await _until(lambda: "Open another Project" in text())
                    keys("2\r")
            await _until(blocked.entered.is_set)
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0
            assert "Left the terminal." in text() and "outcome is unconfirmed" not in text()

    try:
        asyncio.run(check())
        assert not blocked.done.is_set()  # asyncio.run itself returned, not just the editor coroutine
    finally:
        blocked.finish()


@pytest.mark.parametrize(("which", "where", "panic"), [
    ("project", "connect", False), ("project", "response", False),
    ("control", "connect", True), ("control", "response", False),
], ids=["create-before-send", "create-after-send", "control-before-send-panic", "control-after-send"])
def test_local_mutation_cancels_before_write_or_discloses_the_unknown(
        local_gateway, monkeypatch, tmp_path, which, where, panic):
    blocked = _Blocked()
    sent = []
    closed = threading.Event()
    project = {"project": {"id": "some-project", "name": "New room", "chat_id": 93, "working_dir": str(tmp_path)}}

    class Connection:
        def __init__(self, _binding, timeout):
            self.ordinary = timeout == 30

        def connect(self):
            if self.ordinary and where == "connect":
                blocked.read()

        def request(self, method, path, *, body, headers):
            sent.append((method, path, json.loads(body)))

        def getresponse(self):
            if self.ordinary and where == "response":
                blocked.read()
            result = (project if which == "project" else {"ok": True}) if self.ordinary else {"persisted": True}
            return SimpleNamespace(status=200, read=lambda: json.dumps(result).encode())

        def close(self):
            if self.ordinary:
                closed.set()

    monkeypatch.setattr(cli_local_http, "_VerifiedLocalHTTPConnection", Connection)
    if which == "project":
        placement = cli_rooms.Placement(options=(cli_rooms.Option("Create this Project", attach=("New room", str(tmp_path))),))
        monkeypatch.setattr(cli_rooms, "place", lambda *_: placement)

    async def check():
        async with _editor(local_gateway) as (session, keys, running, text):
            if which == "project":
                session.first_connection.set()
                await _until(lambda: "Create this Project" in text())
                keys("1\r")
            else:
                session.start_modal(local_gateway.call("POST", "/api/tasks/target/pause", {"request_id": "one"}))
            await _until(blocked.entered.is_set)
            if panic:
                keys("/panic\r")
                await _until(lambda: "Panic accepted." in text())
                assert not blocked.done.is_set()
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0
            caption = "Project creation unconfirmed." if which == "project" else "action's outcome is unconfirmed."
            assert (caption in text()) == (where == "response")
            assert session.view is None  # an unconfirmed Project was never opened

    try:
        asyncio.run(check())
        assert not blocked.done.is_set()
    finally:
        blocked.finish()
        if blocked.entered.is_set():
            assert closed.wait(2)
    expected = ([("POST", "/api/command", {"cmd": "/panic", "client_surface": wire.SURFACE})] if panic else [])
    if where == "response":
        expected.append(("POST", "/api/projects", {"name": "New room", "path": str(tmp_path)}) if which == "project"
                        else ("POST", "/api/tasks/target/pause", {"request_id": "one"}))
    assert sent == expected


def test_cancelled_remote_control_warns_instead_of_claiming_work_continues():
    async def check():
        sent = asyncio.Event()

        async def respond(request):
            assert request.method == "POST" and request.url.path == "/api/tasks/target/cancel"
            sent.set()
            await asyncio.Event().wait()  # the client has no response, not a refusal

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            gateway = wire.Gateway(REMOTE)
            gateway.http = http
            async with _editor(gateway) as (session, keys, running, text):
                await _ready(session)
                session.start_modal(gateway.call("POST", "/api/tasks/target/cancel", {"stop_action_id": "one"}))
                await asyncio.wait_for(sent.wait(), 2)
                keys("/exit\r")
                assert await asyncio.wait_for(running, 3) == 0
                assert "action's outcome is unconfirmed." in text() and "Work goes on." not in text()

    asyncio.run(check())


@pytest.mark.parametrize("status", [401, 403])
def test_public_health_does_not_mask_a_refused_setup_read(monkeypatch, status):
    requests = []

    async def respond(request):
        requests.append(request.url.path)
        if request.url.path == "/api/health":
            return httpx.Response(200, json={"status": "ok", "abi_version": "fixture",
                                             "boot": {"phase": "ready", "dialogue_ready": False}})
        assert request.url.path == "/api/onboarding/bootstrap"
        return httpx.Response(status, json={"error": "Authentication required."})

    def unexpected(*_args):
        pytest.fail("the terminal tried to open a socket before dialogue was admitted")

    monkeypatch.setattr(wire.Gateway, "socket", unexpected)

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            gateway = wire.Gateway(REMOTE)
            gateway.http = http
            async with _editor(gateway, network=True) as (session, keys, running, text):
                await _until(lambda: session.net_task.done())
                assert "Could not read setup" in text() and "sign in" in text()
                assert not running.done()
                keys("/panic\r")
                await _until(lambda: "Panic was not confirmed." in text())
                keys("/exit\r")
                assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    assert requests == ["/api/health", "/api/onboarding/bootstrap"]


def test_state_reuses_only_the_latest_read_bindings_revision():
    queries = []
    changed = "next+/&="
    sequence = iter([
        (200, {"works": [], "task_bindings_revision": "a", "task_bindings": {}}),
        (503, {"error": "Read unavailable"}),
        (200, {"works": [{"name": "fresh"}], "task_bindings_revision": "a", "task_bindings": None,
               "task_bindings_unchanged": True}),
        (200, {"works": [], "task_bindings_revision": changed}),
        (200, {"works": [], "task_bindings_revision": ""}),
        (200, {"works": []}),  # legacy server
        (200, {"works": []}),
    ])

    async def respond(request):
        address = urlsplit(str(request.url))
        assert address.path == "/api/state"
        queries.append(parse_qs(address.query).get("bindings_since", []))
        status, body = next(sequence)
        return httpx.Response(status, json=body)

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            gateway = wire.Gateway(REMOTE)
            gateway.http = http
            async with _editor(gateway) as (session, keys, running, _text):
                await _ready(session)
                state = [await session.read_state() for _ in range(7)]
                assert state[1] == {} and state[2]["works"] == [{"name": "fresh"}]
                keys("/exit\r")
                assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    assert queries == [[], ["a"], ["a"], ["a"], [changed], [], []]


@pytest.mark.parametrize("newer", ["same-room", "failed", "other-room", "other-socket"])
def test_overtaken_explicit_state_read_returns_only_a_newer_confirmed_snapshot(newer):
    async def check():
        started, release = asyncio.Event(), asyncio.Event()
        paths = []
        fresh = {"works": [{"name": "latest offers"}], "task_bindings_revision": "latest"}

        async def respond(request):
            paths.append(str(request.url))
            if len(paths) == 1:
                started.set()
                await release.wait()
                return httpx.Response(200, json={"works": [{"name": "old offers"}], "task_bindings_revision": "old"})
            assert len(paths) == 2
            return (httpx.Response(503, json={"error": "unavailable"}) if newer == "failed"
                    else httpx.Response(200, json=fresh))

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            gateway = wire.Gateway(REMOTE)
            gateway.http = http
            async with _editor(gateway) as (session, keys, running, text):
                await _ready(session)
                explicit = asyncio.create_task(session.read_state())  # e.g. /answer or an Actions recheck
                try:
                    await asyncio.wait_for(started.wait(), 2)
                    if newer == "other-room":
                        session.view = cli.RoomView(cli_rooms.Room(82, "next", "Another room"))
                    if newer == "other-socket":
                        session.ws = object()
                    session.refresh_state()  # the heartbeat read finishes before the explicit one
                    await asyncio.wait_for(session.state_task, 2)
                    release.set()
                    assert await asyncio.wait_for(explicit, 2) == (fresh if newer == "same-room" else {})
                    assert session.state == ({} if newer == "failed" else fresh)
                    assert session.bindings_revision == ("" if newer == "failed" else "latest")
                finally:
                    explicit.cancel()
                    await asyncio.gather(explicit, return_exceptions=True)
                keys("/exit\r")
                assert await asyncio.wait_for(running, 3) == 0
                assert ("Could not confirm current work:" in text()) == (newer != "same-room")

    asyncio.run(check())
