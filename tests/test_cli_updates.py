"""Terminal update journeys over scripted gateway responses, without a core or a live provider."""

import asyncio
import json
import os
from functools import wraps
from urllib.parse import parse_qs, urlsplit

import pytest
from prompt_toolkit.utils import get_cwidth

from ouroboros import cli_interactive as cli
from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_rooms import Room
from tests._terminal_gateway import Gateway as LoopbackGateway
from tests._terminal_gateway import Pty


PROFILE = "test-profile"
PROJECT = Room(53, "notes", "Notes", "/selected", 7)
FILE = {"filename": "retained.txt", "display_name": "notes.txt", "mime": "text/plain"}
REPLY = ("task:recipient", "The work I chose")


class Editor:
    ending = False

    def __init__(self, *_callbacks):
        self.lines = []
        self.draft = ""
        self.choice = "1"

    def refresh(self):
        pass

    def say(self, text, _tone=""):
        self.lines.append(text)

    def show_message(self, row, _url):
        self.lines.append(row["text"])

    def width(self):
        return 44

    def keep(self, text):
        self.draft = text

    def has_draft(self):
        return bool(self.draft)

    async def ask(self, _prompt):
        return self.choice


class Socket:
    def __init__(self):
        self.frames = []

    async def send(self, raw):
        self.frames.append(json.loads(raw))


def row(text, position, **fields):
    return {"text": text, "chat_id": 1, "role": "assistant", "ts": f"2026-12-15T10:00:{position:02d}Z",
            "history_id": f"chat:{position}", **fields}


def page(*messages, after="latest", older=""):
    return {"profile_scope": PROFILE, "messages": list(messages), "after_cursor": after,
            "next_cursor": older, "has_more": bool(older)}


def census(activity="", *, question=False):
    quiz = {"chat_id": 1, "task_id": "desk-task", "quiz_id": "desk-quiz", "quiz_state": "open"}
    works = [{"room": 1, "live": False, "activity": activity, "controls": [{"action": "resume", "target": "desk"}]}]
    return {"works": works if activity else [], "rooms": {"1": {"activity": activity}},
            "current_questions_complete": True, "current_questions": [quiz] if question else []}


class Gateway:
    base_url = "http://fixture"
    local = False

    def __init__(self):
        self.requests = []
        self.state = census()
        self.history = page()
        self.project = {"id": PROJECT.project_id, "chat_id": PROJECT.chat_id, "name": PROJECT.name, "lifecycle": "active",
                        "working_dir": PROJECT.root, "routing_generation": PROJECT.routing_generation}
        self.history_hook = self.state_hook = self.project_hook = None
        self.panic_sockets = []

    async def call(self, method, address):
        path = urlsplit(address)
        query = {key: value[0] for key, value in parse_qs(path.query).items()}
        self.requests.append((method, path.path, query))
        assert method == "GET", "no side effect should be requested by a read"
        if path.path == "/api/state":
            return await self.state_hook() if self.state_hook else self.state
        if path.path == "/api/chat/history":
            return await self.history_hook(query) if self.history_hook else self.history
        if path.path == "/api/projects":
            return (await self.project_hook() if self.project_hook else
                    {"profile_scope": PROFILE, "projects": [self.project.copy()]})
        raise AssertionError(address)

    def reads(self, path):
        return [query for _, resource, query in self.requests if resource == f"/api/{path}"]

    async def panic(self, socket):
        self.panic_sockets.append(socket)
        return True


@pytest.fixture
def attached(monkeypatch):
    monkeypatch.setattr(cli, "Terminal", Editor)

    def make(room=Room()):
        gateway, ws = Gateway(), Socket()
        session = cli.Session(gateway, "")
        view = session.view = session.rooms.setdefault(room.chat_id, cli.RoomView(room))
        session.ws, session.ready, session.online, session.baseline = ws, True, True, True
        session.profile = session.socket_profile = PROFILE
        session.profile_heard.set()
        return session, view, gateway, ws

    return make


def run_async(test):
    @wraps(test)
    def run(*args, **kwargs):
        return asyncio.run(test(*args, **kwargs))

    return run


async def wait(event):
    await asyncio.wait_for(event.wait(), 1)


async def tick(session):
    session.receive({"type": "heartbeat"})
    for job in (session.sync_task, session.state_task):
        if job:
            await asyncio.wait_for(job, 1)


@run_async
async def test_state_replays_one_coalesced_invalidation_and_polls_nonexecuting_work(attached):
    session, _, gateway, _ = attached()
    entered, release = asyncio.Event(), asyncio.Event()
    gateway.state = session.state = census("waiting")

    async def state():
        snapshot = gateway.state  # HTTP request already captured the old generation
        if not entered.is_set():
            entered.set()
            await release.wait()
        return snapshot

    gateway.state_hook = state
    session.refresh_state()
    await wait(entered)
    gateway.state = census("queued", question=True)
    for _ in range(5):
        session.receive({"type": "typing", "chat_id": 1})
    release.set()
    await asyncio.wait_for(session.state_task, 1)
    assert len(gateway.reads("state")) == 2
    assert "Queued" in session.status(43) and "Question" in session.status(43)

    for activity in ("waiting", "paused", "queued"):
        gateway.state = census(activity)
        await tick(session)  # competing client changed the census without a stored row or WS notice
        assert activity.capitalize() in session.status(43) and "Question" not in session.status(43)
    assert not gateway.reads("chat/history") and not session.term.lines


@run_async
@pytest.mark.parametrize("newest_failed", [False, True])
async def test_slow_old_state_cannot_overwrite_a_newer_owner_action_read(attached, newest_failed):
    session, _, gateway, _ = attached()
    entered, release = asyncio.Event(), asyncio.Event()

    async def state():
        if not entered.is_set():
            entered.set()
            await release.wait()
            return census("working", question=True)
        if newest_failed:
            raise wire.WireError("State read unavailable", 503)
        return census("paused")

    gateway.state_hook = state
    session.refresh_state()
    await wait(entered)
    assert await session.read_state() == ({} if newest_failed else census("paused"))
    release.set()
    await asyncio.wait_for(session.state_task, 1)
    assert ("Work unknown" if newest_failed else "Paused") in session.status(43)
    assert "Question" not in session.status(43)


@run_async
@pytest.mark.parametrize("reset", [True, False], ids=["after-409", "disjoint-without-after"])
async def test_reconnect_rebases_an_exhausted_older_chain(attached, reset):
    session, view, gateway, _ = attached()
    gateway.history = page(row("Read before disconnect", 1), after="old-head" if reset else "")
    session.sync()
    await session.sync_task
    assert view.older == ""

    async def history(query):
        if query.get("mode") == "after":
            assert query["cursor"] == "old-head"
            raise wire.WireError("The previous view changed", 409, {"reason_code": "history_delta_reset"})
        if query.get("mode") == "older":
            assert query["cursor"] == "older-from-latest"
            return page(row("Rows between the two windows", 2), after="")
        return page(row("Newest after reconnect", 3), older="older-from-latest")

    gateway.history_hook = history
    session.ws, session.ready, session.online = Socket(), False, False
    session.sync()
    await session.sync_task
    await session.history("")
    assert session.term.lines.count("Rows between the two windows") == 1
    assert sum(text.startswith("Reconnected to") for text in session.term.lines) == 1


@run_async
async def test_main_takes_telegram_owner_words_from_its_server_filtered_history(attached):
    session, view, gateway, _ = attached()
    view.after = "before-owner-note"
    frame = {"type": "chat", "role": "user", "chat_id": 407, "source": "skill:telegram",
             "client_message_id": "tg:749:407:56", "content": "Frame text alone is not membership"}
    for excluded in ({**frame, "chat_id": 0}, {**frame, "chat_id": -9},
                     {**frame, "source": "skill:telegram-bot"}, {**frame, "source": "web", "kind": "room_echo"},
                     {**frame, "source": "web", "project_thread": True}):
        session.receive(excluded)
    assert not session.sync_task and not session.term.lines

    async def unavailable(_query):
        raise wire.WireError("Project registry not readable yet", 503)

    gateway.history_hook = unavailable
    session.receive(frame)
    assert session.sync_task is not None
    await session.sync_task
    assert session.ready and view.history_gap and not session.term.lines

    gateway.history_hook = None
    gateway.history = page(row("Canonical Main Telegram message", 1, role="user", chat_id=407,
                               source=frame["source"], client_message_id=frame["client_message_id"]))
    for _ in range(2):
        session.receive(frame)
        await session.sync_task
    assert session.term.lines == ["Canonical Main Telegram message"]
    assert [query["chat_id"] for query in gateway.reads("chat/history")] == ["1", "1", "1"]
    assert gateway.reads("chat/history")[1]["cursor"] == "before-owner-note"


@run_async
@pytest.mark.parametrize("fault", ["root", "generation", "read", "profile", "closed"])
async def test_send_rechecks_the_addressed_project_without_a_socket_signal(attached, fault):
    session, view, gateway, ws = attached(PROJECT)
    view.staged, view.reply = [FILE], REPLY

    async def project():
        if fault == "read":
            raise wire.WireError("Registry is busy", 503)
        fresh = gateway.project.copy()
        if fault == "root":
            fresh["working_dir"] = "/replaced-by-other-client"
        elif fault == "generation":
            fresh["routing_generation"] += 2  # clear, then reattach the same path
        elif fault == "closed":
            fresh["lifecycle"] = "deleting"
        return {"profile_scope": "another-profile" if fault == "profile" else PROFILE, "projects": [fresh]}

    gateway.project_hook = project
    session.new_send("The intended message")
    await asyncio.wait_for(asyncio.gather(*session.writes), 1)
    assert not ws.frames and not any("You:" in line for line in session.term.lines)
    assert view.staged == [FILE] and view.reply == REPLY and session.term.draft == "The intended message"
    assert gateway.reads("projects") == [{"id": "notes"}]


@run_async
async def test_project_send_order_survives_a_competing_folder_edit_and_new_draft(attached):
    session, view, gateway, ws = attached(PROJECT)
    entered, release = asyncio.Event(), asyncio.Event()
    view.staged, view.reply = [FILE], REPLY

    async def project():
        if not entered.is_set():
            entered.set()
            await release.wait()
            fresh = gateway.project.copy()
        else:
            fresh = {**gateway.project, "working_dir": "/other"}
        return {"profile_scope": PROFILE, "projects": [fresh]}

    gateway.project_hook = project
    session.new_send("First")
    await wait(entered)
    session.new_send("Second")
    session.term.keep("Newer typing stays")
    assert gateway.reads("projects") == [{"id": "notes"}] and not ws.frames
    release.set()
    await asyncio.wait_for(asyncio.gather(*session.writes), 1)
    assert [frame["content"] for frame in ws.frames] == ["First"]
    assert ws.frames[0]["attachments"] == [FILE] and ws.frames[0]["reply_to"] == REPLY[0]
    assert session.term.draft == "Newer typing stays"
    assert any("Draft kept in /again" in line for line in session.term.lines)
    assert any(item.frame["content"] == "Second" for item in view.sends.values())


@run_async
@pytest.mark.parametrize("during", ["new-socket", "panic"])
async def test_delayed_project_read_never_sends_after_socket_change_or_panic(attached, during):
    session, view, gateway, ws = attached(PROJECT)
    entered, release = asyncio.Event(), asyncio.Event()

    async def project():
        entered.set()
        await release.wait()
        return {"profile_scope": PROFILE, "projects": [gateway.project]}

    gateway.project_hook = project
    session.new_send("Must not leave this editor")
    pending = list(session.writes)
    await wait(entered)
    if during == "panic":
        assert session.special("/panic")
        await asyncio.wait_for(session.panic_task, 1)
        assert gateway.panic_sockets == [ws] and not release.is_set()
    else:
        session.ws = Socket()
        release.set()
    await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 1)
    assert not ws.frames and not session.ws.frames
    if during != "panic":
        assert session.term.draft == "Must not leave this editor"


@run_async
async def test_refusal_and_newer_success_keep_44_columns_clear_and_do_not_poll_history_forever(attached):
    session, view, gateway, ws = attached()
    session.new_send("Refused by gateway")
    await asyncio.gather(*session.writes)
    refused = ws.frames[0]
    session.receive({"type": "chat", "chat_id": 1, "role": "system", "system_type": "initialization_notice",
                     "client_message_id": refused["client_message_id"], "content": "Not ready yet"})
    await tick(session)
    assert not gateway.reads("chat/history")

    session.new_send("Confirmed later message")
    await asyncio.gather(*session.writes)
    session.receive({**ws.frames[-1], "role": "user", "ingress_accepted": True})
    gateway.state = census("paused", question=True)
    view.reply = REPLY
    for _ in range(4):
        await tick(session)
    toolbar = session.status(43)  # Prompt Toolkit's toolbar reserves a cell at width 44.
    assert "1 save unconfirmed · /again" in toolbar and "Question" in toolbar and "Reply to" in toolbar
    assert all(get_cwidth(line) <= 43 for line in toolbar.splitlines())
    assert not gateway.reads("chat/history") and len(ws.frames) == 2
    assert not gateway.reads("projects")  # Main never reads a folder before Send or retry.
    await session.again("")
    await asyncio.gather(*session.writes)
    assert ws.frames[-1] == refused


@run_async
async def test_unknown_send_gets_two_reconciliation_reads_even_when_they_fail(attached):
    session, _, gateway, ws = attached()

    async def unavailable(_query):
        raise wire.WireError("No history result", 503)

    gateway.history_hook = unavailable
    session.new_send("Echo never returned")
    await asyncio.gather(*session.writes)
    for _ in range(5):
        await tick(session)
    assert len(gateway.reads("chat/history")) == 2 and len(ws.frames) == 1
    assert "save unconfirmed · /again" in session.status(43)
    assert session.ready and not any("Connected to" in line for line in session.term.lines)


@pytest.mark.skipif(os.name != "posix", reason="native PTY required")
def test_terminal_paints_save_uncertainty_and_current_recipient_at_44_columns(tmp_path):
    with LoopbackGateway() as gateway, Pty(tmp_path, gateway.url, cols=44, rows=24) as tty:
        gateway.keep = False
        gateway.state = census("paused", question=True)
        gateway.state["works"][0].update(name="Pipeline", episode={"task_id": "desk", "live": True})
        opening = tty.expect(r"Open another Project")
        tty.expect(r"Choice ›", after=opening)
        tty.send("1\r")
        banner = tty.expect(r"Connected to [^\n]+ · Main\.")
        tty.expect("›", after=banner)
        tty.send("This message is held\r")
        [attempt] = gateway.wait_for(lambda: gateway.frames)
        gateway.push({"type": "chat", "role": "system", "chat_id": 1, "system_type": "initialization_notice",
                      "client_message_id": attempt["client_message_id"], "content": "Message not accepted"})
        refused = tty.expect("System: Message not accepted", after=banner)
        tty.expect("›", after=refused)
        tty.send("/reply\r")
        reply = tty.expect(r"Your next message replies to Pipeline", after=refused)
        tty.expect("›", after=reply)
        offset = len(tty.text)
        tty.send("\x0c")  # full repaint rather than inspecting fragments of earlier toolbar states
        recipient = tty.expect("Main · Reply to Pipeline", after=offset)
        tty.expect("1 save unconfirmed · /again · Question", after=recipient)
        tty.send("/exit\r")
        assert tty.wait() == 0 and gateway.frames == [attempt]
