"""Terminal attachment journeys with a scripted HTTP origin and socket, no core process."""
import asyncio
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from websockets.protocol import State

from ouroboros import cli_interactive as cli
from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import Terminal
from ouroboros.cli_rooms import Room


class Editor:
    def __init__(self, *_):
        self.ending = False
        self.lines = []
        self.draft = ""

    def say(self, text, tone=""):
        self.lines.append(text)

    def refresh(self):
        pass

    def show_message(self, row, _origin):
        self.say(row.get("text", ""))

    def keep(self, text):
        self.draft = text

    def has_draft(self):
        return bool(self.draft)

    show_help = Terminal.show_help

    async def ask(self, _, *, context=()):
        self.lines.extend(text for text, _ in context)
        return "1"


class Socket:
    def __init__(self):
        self.frames = []

    async def send(self, raw):
        self.frames.append(json.loads(raw))


class Server:
    def __init__(self):
        self.events = []
        self.state = {"works": []}
        self.uploading, self.release = asyncio.Event(), asyncio.Event()
        self.hold_upload = False
        self.lose_upload_receipt = False
        self.delete_status = 200
        self.hold_delete = False

    async def handle(self, request):
        if request.method == "GET" and request.url.path == "/api/state":
            return httpx.Response(200, json=self.state)
        assert request.url.path == "/api/chat/upload"
        if request.method == "POST":
            self.events.append(("POST", request.url.host))
            serial = sum(op == "POST" for op, *_ in self.events)
            self.uploading.set()
            if self.hold_upload:
                await self.release.wait()
            if self.lose_upload_receipt:
                raise httpx.ReadError("upload reply lost", request=request)
            return httpx.Response(200, json={"ok": True, "filename": f"stored-{serial}.pdf"})
        assert request.method == "DELETE"
        name = json.loads(request.content)["filename"]
        self.events.append(("DELETE", request.url.host, name))
        if self.hold_delete:
            await asyncio.Event().wait()
        return httpx.Response(self.delete_status, json={"ok": self.delete_status == 200, "filename": name})


@asynccontextmanager
async def connected(monkeypatch):
    server = Server()
    monkeypatch.setattr(cli, "Terminal", Editor)
    gateway = wire.Gateway("https://original.example.invalid")
    async with httpx.AsyncClient(transport=httpx.MockTransport(server.handle)) as http:
        gateway.http = http
        session = cli.Session(gateway, "")
        session.ws, session.ready, session.profile = Socket(), True, "current"
        session.rooms[1] = session.view = cli.RoomView(Room())
        yield session, server


def source_file(tmp_path):
    file = tmp_path / "my source.pdf"
    file.write_bytes(b"%PDF example only")
    return file


async def attach(session, file):
    session.submit(f'/attach "{file}"', None)
    await asyncio.wait_for(session.modal, 2)


def test_help_and_explicit_clear_use_confirmed_upload_id_once(tmp_path, monkeypatch):
    file = source_file(tmp_path)
    async def check():
        async with connected(monkeypatch) as (session, server):
            session.submit("/help", None)
            session.submit("/attach", None)
            await session.modal
            await attach(session, file)
            for part in ("to this server immediately", "PDF, audio and video go to this room’s model as they are when it takes that format",
                         "with /reply to the task’s model", "Otherwise the model gets a file reference"):
                assert all(part in line for line in session.term.lines[:3])
            assert server.events == [("POST", "original.example.invalid")] and not session.ws.frames
            session.submit("/attach clear", None)
            await asyncio.gather(*session.attachments.cleaning)
            session.submit("/attach clear", None)
            await session.attachments.close(session)
            assert not session.view.staged and file.read_bytes() == b"%PDF example only"
            assert server.events[1:] == [("DELETE", "original.example.invalid", "stored-1.pdf")]
    asyncio.run(check())


@pytest.mark.parametrize("attach_first", [True, False], ids=["attach-then-reply", "reply-then-attach"])
def test_addressed_pdf_discloses_original_and_paused_routing_before_sending(attach_first, tmp_path, monkeypatch):
    file = source_file(tmp_path)

    async def check():
        async with connected(monkeypatch) as (session, server):
            # The aggregate is live only because an earlier subagent is working. Its addressed episode is paused.
            server.state["works"] = [{"room": 1, "work_id": "earlier", "name": "Research notes", "live": True,
                                      "episode": {"task_id": "current", "live": True}, "activity": "paused",
                                      "members": {"ids": ["current", "subagent-a"], "states": {
                                          "current": {"activity": "paused", "live": False},
                                          "subagent-a": {"activity": "working", "live": True},
                                      }}}]
            session.online = True
            if attach_first:
                await attach(session, file)
            start = len(session.term.lines)
            session.submit("/reply" if attach_first else "/actions", None)
            await session.modal
            if not attach_first:
                await attach(session, file)
            before_send = "\n".join(session.term.lines[start:])
            assert "this room answers" in before_send and "as context for when it resumes" in before_send
            assert "with /reply to the task’s model" in before_send and "a file reference" in before_send
            assert server.events == [("POST", "original.example.invalid")] and not session.ws.frames
            session.submit("Check the attachment", None)
            await asyncio.gather(*session.writes)
            [frame] = session.ws.frames
            assert frame["reply_to"] == "task:current"
            assert frame["attachments"] == [{"filename": "stored-1.pdf", "mime": "application/pdf",
                                             "display_name": file.name}]

    asyncio.run(check())


@pytest.mark.parametrize("state", ["queued", "draft", "unknown", "refused", "pending", "saved"])
def test_discard_distinguishes_unsubmitted_and_attempted_sends(state, tmp_path, monkeypatch):
    file = source_file(tmp_path)
    async def check():
        async with connected(monkeypatch) as (session, server):
            await attach(session, file)
            async with session.send_lock:
                session.submit("Send this file", None)
                item = next(iter(session.view.sends.values()))
                if state == "draft":
                    session.ready = False
                    session.term.keep("newer text")  # already occupied: draft remains in /again
                if state == "queued":
                    session.submit("/attach clear", None)
                    assert not session.attachments.cleaning  # queued frame still owns its file
                    session.term.ending = True
                    await session.attachments.close(session)
            await asyncio.gather(*session.writes)
            if state == "draft":
                assert item.state == "draft"
                session.ready = True
                session.submit("/attach clear", None)
                assert not session.attachments.cleaning  # clear did not discard the separate /again draft
                session.term.keep("")
                session.submit("/again", None)
                await session.modal
                assert session.term.draft == "Send this file" and session.view.staged
                session.submit("/attach clear", None)
                await asyncio.gather(*session.attachments.cleaning)
            if state in {"pending", "saved", "refused", "unknown"}:
                cmid = item.frame["client_message_id"]
                assert session.ws.frames[0]["attachments"] == [{"filename": "stored-1.pdf", "mime": "application/pdf",
                                                                "display_name": file.name}]
                if state in {"refused", "unknown"}:
                    # A submission notice is a live socket frame, not a history row.
                    session.receive({"type": "chat", "system_type": "initialization_notice", "role": "system", "chat_id": 1,
                                     "client_message_id": cmid, "content": "This send could not be confirmed.",
                                     **({"reason_code": "ordinary_room_unconfirmed"} if state == "refused" else {})})
                else:
                    session.receipt(session.view, cmid, {"ingress_accepted": True, "ingress_pending": state == "pending"},
                                    earlier=False)
            assert item.state == state
            session.term.ending = True
            await session.attachments.close(session)
            assert [entry[-1] for entry in server.events if entry[0] == "DELETE"] == (
                ["stored-1.pdf"] if state in {"queued", "draft"} else [])
            assert bool(session.ws.frames) == (state not in {"queued", "draft"})
    asyncio.run(check())


@pytest.mark.parametrize("change", ["clear", "room", "socket", "origin", "profile", "panic", "exit"])
def test_late_upload_does_not_enter_another_draft(change, tmp_path, monkeypatch):
    file = source_file(tmp_path)
    async def check():
        async with connected(monkeypatch) as (session, server):
            original = session.view
            panic = []

            async def send_panic(_):
                panic.append(True)
                return True

            monkeypatch.setattr(session.gateway, "panic", send_panic)
            server.hold_upload = True
            session.submit(f'/attach "{file}"', None)
            await asyncio.wait_for(server.uploading.wait(), 1)
            if change == "clear":
                session.submit("/attach clear", None)
            elif change == "room":
                session.view = cli.RoomView(Room(53, "new", "New"))
            elif change == "socket":
                session.ws = Socket()
            elif change == "origin":
                session.gateway.base_url = "https://new.example.invalid"
            elif change == "profile":
                session.profile = "new"
            elif change == "panic":
                session.special("/panic")
                await asyncio.wait_for(session.panic_task, 1)
                assert panic == [True] and session.modal.cancelled()
            else:
                session.term.ending = True
                await asyncio.wait_for(session.attachments.close(session), 0.5)
                assert not session.modal.done()  # Exit does not have to wait for the POST receipt.
            server.release.set()
            await asyncio.gather(session.modal, return_exceptions=change == "panic")
            assert not original.staged and not session.view.staged
            assert server.events[1:] == ([("DELETE", "original.example.invalid", "stored-1.pdf")]
                                         if change in {"clear", "room"} else [])
            if change not in {"clear", "room"}:
                assert any("remain on the server" in line for line in session.term.lines)
    asyncio.run(check())


@pytest.mark.parametrize("during", ["current", "clear", "socket", "cleanup"])
def test_upload_profile_loss_leaves_only_its_current_connection(during, tmp_path, monkeypatch):
    file = source_file(tmp_path)

    async def check():
        async with connected(monkeypatch) as (session, _):
            session.online = True
            session.term.keep("An unsent draft")
            replacement = Socket()

            async def moved(*args, **kwargs):
                if during == "clear":
                    session.submit("/attach clear", None)
                elif during == "socket":
                    session.ws = replacement
                raise wire.WrongProfile("The server changed. Reopen the terminal.")

            if during == "cleanup":
                await attach(session, file)
                monkeypatch.setattr(session.gateway, "delete_upload", moved)
                session.submit("/attach clear", None)
                await asyncio.gather(*session.attachments.cleaning)
            else:
                monkeypatch.setattr(session.gateway, "upload", moved)
                await attach(session, file)
            assert session.term.draft == "An unsent draft" and not session.view.staged
            if during in ("current", "cleanup"):
                assert session.ws is None and not session.online and not session.ready
            else:
                assert session.ready and session.online and (during != "socket" or session.ws is replacement)

    asyncio.run(check())


@pytest.mark.parametrize("status", [409, 503, None])
def test_exit_reports_refused_or_unconfirmed_cleanup_without_retry(status, tmp_path, monkeypatch):
    file = source_file(tmp_path)
    async def check():
        async with connected(monkeypatch) as (session, server):
            await attach(session, file)
            server.hold_delete = status is None
            server.delete_status = status
            session.term.ending = True
            await asyncio.wait_for(session.attachments.close(session), 0.5)
            await session.attachments.close(session)
            assert server.events[1:] == [("DELETE", "original.example.invalid", "stored-1.pdf")]
            assert any(("server kept" if status == 409 else "may remain") in line for line in session.term.lines)
    asyncio.run(check())


def test_local_transport_discards_only_the_original_process_binding(tmp_path, monkeypatch):
    file = source_file(tmp_path)
    gateway = wire.Gateway("http://127.0.0.1:31809", local=True)
    writes = []
    class Client:
        base_url = gateway.base_url
        binding = {"pid": 71}

        def request_body(self, method, path, _body, _headers):
            writes.append((method, path, self.binding["pid"]))
            return {"ok": True, "filename": "stored.pdf"}

        def request(self, method, path, body):
            writes.append((method, path, self.binding["pid"], body))
            return {"ok": True, **body}

    client = Client()
    monkeypatch.setattr(gateway, "_bound", lambda: client)
    async def check():
        receipt = await gateway.upload(file, lambda: True)
        await gateway.delete_upload(receipt, lambda: True, timeout=0.25)
        client.binding = {"pid": 72}
        with pytest.raises(wire.WrongProfile):
            await gateway.delete_upload(receipt, lambda: True, timeout=0.25)

    asyncio.run(check())
    assert writes == [("POST", "/api/chat/upload", 71), ("DELETE", "/api/chat/upload", 71, {"filename": "stored.pdf"})]


def test_lost_post_receipt_never_guesses_at_a_delete(tmp_path, monkeypatch):
    file = source_file(tmp_path)

    async def check():
        async with connected(monkeypatch) as (session, server):
            server.lose_upload_receipt = True
            await attach(session, file)
            session.submit("/attach clear", None)
            await session.attachments.close(session)
            assert server.events == [("POST", "original.example.invalid")]
            assert not session.view.staged and any("Upload not confirmed" in line for line in session.term.lines)

    asyncio.run(check())


def test_cancelled_checked_delete_cannot_start_after_binding_read(tmp_path, monkeypatch):
    gateway = wire.Gateway("http://127.0.0.1:31809", local=True)
    release = threading.Event()
    workers, requests = [], []

    class Client:
        base_url = gateway.base_url
        binding = {"pid": 71}

        def request(self, *args):
            requests.append(args)
            return {"ok": True}

    def blocked_binding():
        workers.append(threading.current_thread())
        release.wait(2)
        return Client()

    monkeypatch.setattr(gateway, "_bound", blocked_binding)
    receipt = wire.Upload({"filename": "stored.pdf"}, gateway.base_url, Client.binding)

    async def run():
        delete = asyncio.create_task(gateway.delete_upload(receipt, lambda: True, timeout=0.25))
        while not workers:
            await asyncio.sleep(0.002)
        delete.cancel()
        await asyncio.gather(delete, return_exceptions=True)

    try:
        asyncio.run(asyncio.wait_for(run(), 1))
    finally:
        release.set()
        for worker in workers:
            worker.join(1)
    assert len(workers) == 1 and not workers[0].is_alive() and not requests


def test_slow_checked_local_upload_does_not_hold_asyncio_shutdown(tmp_path, monkeypatch):
    file = source_file(tmp_path)
    gateway = wire.Gateway("http://127.0.0.1:31809", local=True)
    waiting, release, finished = threading.Event(), threading.Event(), threading.Event()

    def post(*_):
        waiting.set()
        release.wait(3)
        finished.set()
        return {"ok": True, "filename": "stored.pdf"}, {}, "application/pdf"

    monkeypatch.setattr(gateway, "_upload_local", post)
    async def run():
        task = asyncio.create_task(gateway.upload(file, lambda: True))
        while not waiting.is_set():
            await asyncio.sleep(0.002)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    try:
        asyncio.run(asyncio.wait_for(run(), 1))
        assert not finished.is_set()
    finally:
        release.set()
        assert finished.wait(1)


@pytest.mark.parametrize("stage", ["open", "read"])
def test_explicit_upload_keeps_editor_and_panic_responsive_during_file_io(stage, tmp_path, monkeypatch):
    file = source_file(tmp_path)
    blocked, release, closed = threading.Event(), threading.Event(), threading.Event()
    real_open = Path.open

    def stall():
        blocked.set()
        release.wait(2)  # escape even if the editor is incorrectly doing file I/O itself

    class SlowFile:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.handle.close()
            closed.set()

        def read(self, size):
            assert 0 < size <= 64 * 1024
            if stage == "read":
                stall()
            return self.handle.read(size)

    def slow_open(path, *args, **kwargs):
        if path != file:
            return real_open(path, *args, **kwargs)
        if stage == "open":
            stall()
        return SlowFile(real_open(path, *args, **kwargs))

    monkeypatch.setattr(Path, "open", slow_open)

    async def walk():
        async with connected(monkeypatch) as (session, server):
            session.ws.state = State.OPEN
            session.ws.transport = SimpleNamespace(get_write_buffer_size=lambda: 0)
            session.submit(f'/attach "{file}"', None)
            while not blocked.is_set():
                await asyncio.sleep(0.001)
            session.submit("/help", None)
            assert session.term.lines and not session.modal.done()
            session.special("/panic")
            while not session.ws.frames:
                await asyncio.sleep(0.001)
            session.receive({"type": "panic_accepted", "persisted": True})
            await session.panic_task
            assert not release.is_set() and not closed.is_set() and session.modal.cancelled()
            assert session.ws.frames == [{"type": "command", "cmd": "/panic", "client_surface": wire.SURFACE}]
            assert not session.view.staged and not server.events

    try:
        asyncio.run(asyncio.wait_for(walk(), 1))
    finally:
        release.set()
        assert closed.wait(1)
