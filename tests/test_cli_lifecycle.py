"""Terminal exit, or a refused startup read, at the editor's own wire boundaries."""
from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from websockets.exceptions import InvalidStatus

from ouroboros import cli_local_http, cli_rooms
from ouroboros import cli_interactive as cli
from ouroboros import cli_interactive_wire as wire

LOCAL = "http://127.0.0.1:8766"
REMOTE = "https://terminal.example.invalid"


async def _until(ready, timeout=3):
    async def wait():
        while not ready():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), timeout)


@asynccontextmanager
async def _editor(gateway, *, network=False, folder=""):
    chunks = []

    class Output(DummyOutput):
        def write_raw(self, text):
            chunks.append(text)

        write = write_raw

    async def idle():
        await asyncio.Event().wait()

    with create_pipe_input() as keys, create_app_session(input=keys, output=Output()):
        session = cli.Session(gateway, folder)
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

    def request(_client, method, path, body=None):
        if during == "picker":
            assert (method, path, body) == ("POST", "/api/projects/page", {"mode": "cli", "limit": 30})
        else:
            assert (method, path) == ("GET", "/api/state?view=compact")
        blocked.read()
        if during == "picker":
            return {"projects": [], "basis": "message", "next_key": None, "complete": True,
                    "remaining": 0, "total": 0, "catalog_revision": None}
        return {"works": []}

    monkeypatch.setattr(cli_local_http.LocalOwnerClient, "request", request)
    if during == "matching":
        monkeypatch.setattr(cli_rooms, "place", blocked.read)

    async def check():
        async with _editor(local_gateway) as (session, keys, running, text):
            if during == "state":
                await _ready(session)
                session.refresh_state()
            else:
                session.ws = object()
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
        option = cli_rooms.Option("Create this Project", attach=("New room", str(tmp_path)))
        placement = cli_rooms.Placement(options=(option,), profile="", binding=cli_local_http.main_binding())
        monkeypatch.setattr(cli_rooms, "place", lambda *_: placement)

    async def check():
        async with _editor(local_gateway) as (session, keys, running, text):
            if which == "project":
                session.ws = object()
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


@pytest.mark.parametrize("change, scope", [
    ("disconnected", "profile-a"), ("reconnected", "profile-a"), ("disconnected", ""),
    ("restart", ""), ("connect", "profile-a"), ("handoff", "profile-a"), ("conflict", ""), ("unchanged", ""),
], ids=["offline", "new-socket", "offline-legacy", "new-process", "process-at-send", "offline-at-send",
        "name-conflict", "same-legacy"])
def test_create_stays_with_the_connection_and_process_that_offered_it(local_gateway, monkeypatch, tmp_path, change, scope):
    """Exercise the session's real reader, chooser and local write handoff. Only the transports are doubles."""
    record = {"host": "127.0.0.1", "port": 8766, "pid": 17, "fingerprint": {"start_time": "first"}}
    named = {"profile_scope": scope} if scope else {}
    posted = []
    armed, connecting = threading.Event(), _Blocked()
    monkeypatch.setattr(cli_local_http, "main_binding", lambda: record)
    monkeypatch.setattr(cli_rooms, "attach_folder", lambda path: path)

    def restart():
        record["fingerprint"]["start_time"] = "second"  # even the PID and address were reused

    class Connection:
        def __init__(self, binding, timeout):
            pass

        def connect(self):
            if change == "connect" and armed.is_set():
                restart()
            elif change == "handoff" and armed.is_set():
                connecting.read()

        def request(self, method, path, *, body, headers):
            self.status = 200
            if path == "/api/health":
                self.reply = {"status": "ok", "abi_version": "fixture"}
            elif path == "/api/projects/resolve-folder":
                empty = {"status": "no_match", "candidates": []}
                self.reply = {"complete": True, "found": empty, "closed_match": empty, **named}
            elif method == "POST" and path == "/api/projects":
                posted.append((record["fingerprint"]["start_time"], json.loads(body)))
                conflict = change == "conflict" and len(posted) == 1
                self.status, self.reply = 409, {"error_code": "project_exists" if conflict else "busy"}
            else:
                pytest.fail(f"unexpected request {method} {path}")

        def getresponse(self):
            return SimpleNamespace(status=self.status, read=lambda: json.dumps(self.reply).encode())

        def close(self):
            pass

    monkeypatch.setattr(cli_local_http, "_VerifiedLocalHTTPConnection", Connection)

    async def check():
        dropped, sockets = asyncio.Event(), []

        @asynccontextmanager
        async def socket():
            if sockets and change in ("disconnected", "handoff"):
                await asyncio.Event().wait()
            incoming = asyncio.Queue()
            if named:
                incoming.put_nowait(json.dumps({"type": "connection_profile", **named}))

            async def recv():
                if incoming.empty() and len(sockets) == 1:
                    await dropped.wait()
                    raise OSError("connection lost")
                return await incoming.get()

            sockets.append(SimpleNamespace(recv=recv))
            yield sockets[-1]

        monkeypatch.setattr(local_gateway, "socket", socket)
        async with _editor(local_gateway, network=True, folder=str(tmp_path)) as (session, keys, running, text):
            await _until(lambda: "Create Project" in text())
            if change in ("disconnected", "reconnected"):
                dropped.set()
                if change == "disconnected":
                    await _until(lambda: session.ws is None)
                else:
                    await _until(lambda: len(sockets) == 2 and session.profile_heard.is_set())
            elif change == "restart":
                restart()
            armed.set()
            keys("1\r")
            if change == "handoff":
                try:
                    await _until(connecting.entered.is_set)
                    dropped.set()
                    await _until(lambda: session.ws is None)
                finally:
                    connecting.release.set()
            if change == "conflict":
                await _until(lambda: session.term.question and session.term.question.drawn
                             and session.term.question.prompt.startswith("New Project name"))
                restart()
                keys("Other name\r")
            await _until(lambda: session.modal.done() or "Check Projects" in text())
            assert posted == ([("first", {"name": tmp_path.name, "path": str(tmp_path)})]
                              if change in ("unchanged", "conflict") else [])
            if change in ("disconnected", "restart", "connect", "handoff", "conflict"):
                assert session.ws is None and not session.socket_profile and not session.profile_heard.is_set()
            elif change == "reconnected":
                assert session.ws is sockets[-1] and not session.net_task.done()
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())


def test_reconnect_waits_through_temporary_health_and_socket_refusals(monkeypatch):
    gateway = wire.Gateway(REMOTE)
    calls = []

    async def health(method, path):
        calls.append((method, path))
        if len(calls) == 3:
            raise wire.WireError("Restarting", 503)
        return {"status": "ok", "abi_version": "fixture"}

    @asynccontextmanager
    async def socket():
        calls.append(("WS", "/ws"))
        if len(calls) == 5:
            raise InvalidStatus(SimpleNamespace(status_code=502))
        yield SimpleNamespace(recv=recv)

    async def recv():
        if len(calls) == 2:
            raise OSError("lost")
        await asyncio.Event().wait()

    monkeypatch.setattr(gateway, "call", health)
    monkeypatch.setattr(gateway, "socket", socket)

    async def check():
        async with _editor(gateway, network=True) as (session, keys, running, _):
            await _until(lambda: session.net_task.done() or (len(calls) == 7 and session.ws is not None), timeout=6)
            assert session.ws is not None
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    probe, upgrade = ("GET", "/api/health"), ("WS", "/ws")
    assert calls == [probe, upgrade, probe, probe, upgrade, probe, upgrade]


def test_reconnect_cannot_prove_a_legacy_remote_by_the_new_servers_profile(monkeypatch):
    gateway = wire.Gateway(REMOTE)

    async def history(method, path):
        assert method == "GET" and path.startswith("/api/chat/history?")
        return {"profile_scope": "new-profile", "messages": []}

    monkeypatch.setattr(gateway, "call", history)

    async def check():
        async with _editor(gateway) as (session, keys, running, _):
            await _ready(session)
            session.profile = ""  # the previous remote connection supplied no identity
            session.ws, session.online, session.ready = object(), False, False
            session.receive({"type": "connection_profile", "profile_scope": "new-profile"})
            session.sync()
            await asyncio.wait_for(session.sync_task, 1)
            assert session.ws is None and not session.ready
            keys("/exit\r")
            assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())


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


def test_state_reads_stay_compact_after_legacy_replies_and_failures():
    requests = []
    older = {"works": [{"name": "legacy"}], "task_bindings_revision": "r1",
             "task_bindings": {}, "task_bindings_unchanged": False, "project_chat_ids": [7]}
    unchanged = {**older, "works": [{"name": "updated"}], "task_bindings": None, "task_bindings_unchanged": True}
    compact = {"view": "compact", "placement_revision": "place",
               "works": [{"name": "fresh", "room": 1, "episode": {"task_id": "work"},
                          "members": {"states": {"work": {"queue_attempt": 1, "task_attempt": 0}}}}]}
    seen = "&bindings_since=r1"
    sequence = [
        ("", 200, older),  # A server that ignores the view sends the full body.
        (seen, 503, {"error": "Read unavailable"}),
        (seen, 200, unchanged),
        (seen, 200, {**older, "task_bindings_revision": "next+/&="}),
        ("&bindings_since=next%2B%2F%26%3D", 200, {**older, "task_bindings_revision": ""}),
        ("", 200, older),
        (seen, 200, {"works": []}),  # A core predating revisions.
        ("", 200, older),
        (seen, 200, {**compact, "task_bindings_revision": "ignored"}),
        ("", 200, compact),
        ("", 200, compact),
    ]

    async def respond(request):
        _, status, body = sequence[len(requests)]
        requests.append((request.method, str(request.url)))
        return httpx.Response(status, json=body)

    async def check():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            gateway = wire.Gateway(REMOTE)
            gateway.http = http
            async with _editor(gateway) as (session, keys, running, _text):
                await _ready(session)
                for _, status, body in sequence:
                    assert await session.read_state() == (body if status == 200 else {})
                assert session.works() == compact["works"]
                keys("/exit\r")
                assert await asyncio.wait_for(running, 3) == 0

    asyncio.run(check())
    assert requests == [("GET", REMOTE + "/api/state?view=compact" + suffix) for suffix, _, _ in sequence]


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
            if len(paths) == 2 and newer == "failed":
                return httpx.Response(503, json={"error": "unavailable"})
            return httpx.Response(200, json=fresh)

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
                    assert await session.read_state() == fresh
                    path = REMOTE + "/api/state?view=compact"
                    assert paths == [path, path, path if newer == "failed" else path + "&bindings_since=latest"]
                finally:
                    explicit.cancel()
                    await asyncio.gather(explicit, return_exceptions=True)
                keys("/exit\r")
                assert await asyncio.wait_for(running, 3) == 0
                assert ("Could not confirm current work:" in text()) == (newer != "same-room")

    asyncio.run(check())
