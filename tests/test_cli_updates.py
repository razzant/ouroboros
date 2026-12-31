"""Terminal update journeys over scripted gateway responses, without a core or a live provider."""

import asyncio
import json
import os
from functools import wraps
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit

import pytest
from prompt_toolkit.utils import get_cwidth

from ouroboros import cli_interactive as cli
from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_rooms import ROOM_OPTIONS, Placement, Room
from ouroboros.cli_work_controls import Control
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

    def open_room(self, _chat):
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

    async def ask(self, _prompt, *, context=()):
        self.lines.extend(text for text, _ in context)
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
@pytest.mark.parametrize("arrival", ["projects", "before-reload", "during-latest"])
async def test_buffered_question_delivery_uses_arrival_and_actual_history_read_start(attached, arrival, monkeypatch):
    # Equal clock ticks must not erase the distinction between before and during a read.
    monkeypatch.setattr(cli.time, "monotonic_ns", lambda: 42)
    session, view, gateway, _ = attached(PROJECT)
    key = "project-task", "project-question"
    delivery = {"kind": "answer", "state": "owed", "reason_code": "mailbox_write_failed"}
    answer = {"quiz_id": key[1], "state": "answered", "comment": "Keep my answer"}
    evidence = row("Keep my answer", 4, chat_id=view.chat, task_id=key[0], role="system",
                   system_type="quiz_answer", quiz=answer)
    event = {"type": "quiz_state", "task_id": key[0], **answer, "question_delivery": delivery}
    gateway.history = page({**evidence, "quiz": {**answer, "question_delivery": delivery}}, after="known")
    session.sync()
    await session.sync_task
    assert view.questions[key]["question_delivery"] == delivery
    where = []

    async def project():
        if arrival == "projects":
            where.append("projects")
            session.receive(event)
        return {"profile_scope": PROFILE, "projects": [gateway.project.copy()]}

    async def history(query):
        if query.get("mode") == "after" and arrival == "before-reload":
            where.append("before-reload")
            session.receive(event)
            raise wire.WireError("The previous view changed", 409)
        if arrival == "during-latest":
            assert "cursor" not in query
            where.append("during-latest")
            session.receive(event)
        return page(evidence)  # current saved evidence, without the earlier owed field

    gateway.project_hook, gateway.history_hook = project, history
    before = len(session.term.lines)
    session.sync(latest=arrival == "during-latest")
    await session.sync_task

    assert where == [arrival] and session.ready
    assert view.questions[key]["state"] == "answered" and not view.answers
    if arrival == "during-latest":
        assert view.questions[key]["question_delivery"] == delivery
    else:
        assert "question_delivery" not in view.questions[key]
        assert not any("delivery remains pending" in line for line in session.term.lines[before:])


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
    if fault == "profile":
        assert session.ws is None and not session.online and not session.profile_heard.is_set()
    else:
        assert session.ws is ws and session.online


@run_async
@pytest.mark.parametrize("removed", [True, False], ids=["no-registry-row", "temporarily-unreadable"])
async def test_project_sync_distinguishes_room_reselection_from_retryable_read(attached, removed):
    session, view, gateway, ws = attached(PROJECT)
    session.term.keep("Unsent text")

    async def project():
        if removed:
            return {"profile_scope": PROFILE, "projects": []}
        raise wire.WireError("Project list unavailable", 503)

    gateway.project_hook = project
    session.receive({"type": "projects_changed", "project_id": PROJECT.project_id})
    await session.sync_task
    assert not session.ready and session.view is view and view.room == PROJECT
    assert "/room to choose again" in session.term.lines[-1]
    assert ("/history latest to retry" in session.term.lines[-1]) == (not removed)
    assert not gateway.reads("chat/history") and not ws.frames and session.term.draft == "Unsent text"

    if not removed:
        gateway.project_hook = None
        await session.history("latest")
        await session.sync_task
        assert session.ready and len(gateway.reads("chat/history")) == 1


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
@pytest.mark.parametrize("during", ["new-socket", "panic", "exit"])
async def test_delayed_project_read_never_sends_after_socket_change_panic_or_exit(attached, during):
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
    elif during == "new-socket":
        session.ws = Socket()
        release.set()
    else:
        session.term.ending = True  # the editor ended before run() has cancelled ordinary coroutines
        assert not session.same(view, ws)
        release.set()
    await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), 1)
    assert not ws.frames and not session.ws.frames
    if during == "new-socket":
        assert session.term.draft == "Must not leave this editor"


MOVED = "This installation no longer owns the recorded address. Reopen the terminal."
OTHER_WORDS = {**page(row("Words of another profile", 1)), "profile_scope": "another-profile"}


async def first_choice(session, monkeypatch, placement):
    """A started session chooses its first room: its socket is open and has named the data profile."""
    session.view, session.rooms, session.profile = None, {}, ""
    session.ready = session.online = session.baseline = False
    session.first_connection.set()
    session.net_task = asyncio.create_task(asyncio.Event().wait())  # the socket's own reader
    monkeypatch.setattr(cli.cli_rooms, "place", lambda *_: placement)
    session.start_modal(session.choose_room(first=True))
    await asyncio.wait_for(session.modal, 1)


async def assert_reopen_only(session, ws):
    """The socket is left and carries nothing more, the words stay in the editor, and the reason was said once."""
    await asyncio.gather(session.net_task, return_exceptions=True)
    assert session.net_task.cancelled() and session.ws is None and not (session.ready or session.online)
    assert not session.profile_heard.is_set() and not session.socket_profile
    session.new_send("Unsent words")
    assert session.term.draft == "Unsent words" and not session.writes and not ws.frames
    assert "Reopen the terminal" in session.status(80)
    assert sum("Reopen the terminal" in line for line in session.term.lines) == 1
    assert "Words of another profile" not in session.term.lines


@run_async
@pytest.mark.parametrize("placement", [
    Placement(room=PROJECT, profile="another-profile"),
    Placement(note="No open Project matches.", options=ROOM_OPTIONS, profile="another-profile"),
], ids=["its-room", "an-offer"])
async def test_a_folder_answer_of_another_profile_neither_opens_nor_asks(attached, monkeypatch, placement):
    session, _, gateway, ws = attached()
    await first_choice(session, monkeypatch, placement)
    assert session.view is None and not gateway.requests and len(session.term.lines) == 1
    await assert_reopen_only(session, ws)


@run_async
async def test_a_room_opens_only_on_the_profile_that_answered_about_its_folder(attached, monkeypatch):
    session, _, gateway, ws = attached()

    async def reconnected():  # since that answer the address serves other data, with a Project at the same address
        session.socket_profile = "another-profile"
        return {"profile_scope": "another-profile", "projects": [gateway.project.copy()]}

    gateway.project_hook, gateway.history = reconnected, OTHER_WORDS
    await first_choice(session, monkeypatch, Placement(room=PROJECT, profile=PROFILE))
    await asyncio.wait_for(session.sync_task, 1)
    await assert_reopen_only(session, ws)


@run_async
@pytest.mark.parametrize("scope", ["", PROFILE], ids=["unscoped", "scoped"])
@pytest.mark.parametrize("change, opens", [({}, True), ({"name": "Renamed"}, True), ({"routing_generation": 8}, False)],
                         ids=["as-answered", "renamed", "rebound"])
async def test_an_answered_room_opens_while_it_keeps_its_binding(attached, monkeypatch, scope, change, opens):
    session, _, gateway, _ = attached()
    named = {"profile_scope": scope} if scope else {}
    session.socket_profile = scope
    if not scope:
        session.profile_heard.clear()  # a server without a data profile names none on its socket either
    gateway.project_hook = AsyncMock(return_value={"projects": [{**gateway.project, **change}], **named})
    gateway.history = {**page(row("Saved words", 1)), "profile_scope": scope}
    await first_choice(session, monkeypatch, Placement(room=PROJECT, profile=scope))
    await asyncio.wait_for(session.sync_task, 1)
    assert session.ready is opens and session.outage == ("" if opens else "Room not ready")
    assert ("Saved words" in session.term.lines) is opens and session.profile == scope
    assert session.view.room.name == change.get("name", PROJECT.name)


@run_async
@pytest.mark.parametrize("where", ["older-history", "heartbeat", "control", "room-list", "room-profile",
                                   "reused-room-number"])
async def test_a_profile_lost_while_the_old_socket_is_open_leaves_nothing_ready_to_send(attached, where):
    session, view, gateway, ws = attached(PROJECT)
    session.net_task = asyncio.create_task(asyncio.Event().wait())
    moved = wire.WrongProfile(MOVED)
    gateway.state_hook = AsyncMock(side_effect=moved)
    if where == "older-history":
        view.older, gateway.history = "older-page", OTHER_WORDS
        await session.history("")
    elif where == "heartbeat":
        await tick(session)
    elif where == "control":  # the offer is read again first, so no action is posted
        await session.work_actions.run(session, view, ws, Control("work", "desk", "resume", ("desk",), "", ""), "Work")
    else:
        offered = {"projects": [{**gateway.project, "id": "another"}], "complete": True, "basis": "message",
                   "next_key": None, "total": 1, "remaining": 0, "catalog_revision": None,
                   "profile_scope": "another-profile" if where == "room-profile" else PROFILE}
        gateway.request = Mock(side_effect=[moved if where == "room-list" else offered])
        session.term.ask = AsyncMock(side_effect=["2", "1"])
        session.submit("/room", None)
        await asyncio.wait_for(session.modal, 1)
        gateway.request.assert_called_once_with("POST", "/api/projects/page", {"mode": "cli", "limit": 30})
        assert session.term.ask.await_count == (2 if where == "reused-room-number" else 1)
    await assert_reopen_only(session, ws)
    assert session.view is view and view.room == PROJECT


@run_async
async def test_profile_error_cannot_interrupt_an_outstanding_panic_receipt(attached):
    session, _, gateway, ws = attached(PROJECT)

    async def lost():
        session.special("/panic")  # the result arrives just as the ordinary read is cancelled
        raise wire.WrongProfile(MOVED)

    session.net_task = asyncio.create_task(asyncio.Event().wait())
    gateway.project_hook = lost
    gateway.panic = AsyncMock(return_value=None)
    session.sync()
    await asyncio.gather(session.sync_task, return_exceptions=True)
    assert session.ws is ws and not session.net_task.done()
    gateway.panic.assert_awaited_once_with(ws)
    session.receive({"type": "panic_accepted", "persisted": True})
    await asyncio.wait_for(session.panic_task, 1)
    assert session.panic_saved and any("Panic accepted" in line for line in session.term.lines)
    session.net_task.cancel()


@run_async
@pytest.mark.parametrize("entry", ["room", "url", "unknown-folder"])
@pytest.mark.parametrize("legacy", [False, True])
async def test_picker_checks_the_socket_before_showing_any_project(attached, entry, monkeypatch, legacy):
    session, _, gateway, ws = attached()
    other = {"projects": [{**gateway.project, "name": "Private name"}],
             "profile_scope": "another-profile", "complete": True}
    if legacy:
        contract = {"abi_version": "7.0", "http": [{"method": "GET", "path": "/api/projects"}]}
        gateway.request = Mock(side_effect=[wire.WireError("Missing", 404), contract, other])
    else:
        gateway.request = Mock(return_value={**other, "basis": "message", "next_key": None, "total": 1,
                                             "remaining": 0, "catalog_revision": None})
    session.term.ask = AsyncMock(side_effect=["2", None])
    if entry == "room":
        session.net_task = asyncio.create_task(asyncio.Event().wait())
        session.submit("/room", None)
        await asyncio.wait_for(session.modal, 1)
    else:
        placement = cli.cli_rooms.place(gateway, "" if entry == "url" else os.getcwd())
        assert placement.profile is None
        await first_choice(session, monkeypatch, placement)
    assert session.term.ask.await_count == 1  # neither the title nor the folder reached the second prompt
    await assert_reopen_only(session, ws)


@run_async
@pytest.mark.parametrize("read", ["older-history", "state", "send", "sync"])
@pytest.mark.parametrize("left", ["socket", "room"])
async def test_a_late_profile_error_of_a_left_socket_or_room_keeps_the_current_one(attached, read, left):
    session, view, gateway, _ = attached(PROJECT if read in ("send", "sync") else Room())
    view.older = "older-page"

    async def late(*_query):
        if left == "socket":
            session.ws = Socket()
        else:
            session.view = cli.RoomView(PROJECT)
        raise wire.WrongProfile(MOVED)

    gateway.history_hook = gateway.state_hook = gateway.project_hook = late
    if read == "send":
        session.new_send("Keep my draft")
        await asyncio.gather(*session.writes)
        assert session.term.draft == "Keep my draft" or view.recoveries
    elif read == "sync":
        session.sync()
        await session.sync_task
    else:
        await (session.history("") if read == "older-history" else session.read_state(report=False))
    assert session.ready and session.online and not session.outage
    if read != "send":
        assert not session.term.lines


@run_async
async def test_refusal_and_newer_success_keep_44_columns_clear_and_do_not_poll_history_forever(attached):
    session, view, gateway, ws = attached()
    session.new_send("Refused by gateway")
    await asyncio.gather(*session.writes)
    refused = ws.frames[0]
    session.receive({"type": "chat", "chat_id": 1, "role": "system", "system_type": "initialization_notice",
                     "client_message_id": refused["client_message_id"], "reason_code": "ordinary_room_unconfirmed",
                     "content": "Your message was not saved: Ouroboros could not confirm this room just now."})
    assert view.sends[refused["client_message_id"]].state == "refused"
    await tick(session)
    assert not gateway.reads("chat/history")

    session.new_send("Confirmed later message")
    await asyncio.gather(*session.writes)
    session.receive({**ws.frames[-1], "role": "user", "ingress_accepted": True, "ingress_dispatched": True})
    gateway.state = census("paused", question=True)
    view.reply = REPLY
    for _ in range(4):
        await tick(session)
    toolbar = session.status(43)  # Prompt Toolkit's toolbar reserves a cell at width 44.
    assert "1 refused · /again" in toolbar and "Question" in toolbar and "Reply to" in toolbar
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
    await tick(session)
    assert "Sending" in session.status(80) and "/again" not in session.status(80)
    assert len(gateway.reads("chat/history")) == 1
    for _ in range(4):
        await tick(session)
    assert len(gateway.reads("chat/history")) == 2 and len(ws.frames) == 1
    assert "save unconfirmed · /again" in session.status(43)
    assert session.ready and not any("Connected to" in line for line in session.term.lines)


def owner_row(text, pos, cmid, *, chat=1, **fields):
    result = row(text, pos, role="user", client_message_id=cmid, **fields)
    # gateway/history.py's owner projection carries the physical row address, not necessarily chat_id.
    result.pop("chat_id")
    result["row_address"] = f"row:{chat}@{result['ts']}#{pos:012x}"
    return result


@run_async
async def test_a_healthy_write_waits_for_its_echo_without_offering_retry(attached):
    session, view, gateway, ws = attached()
    session.new_send("Still being saved")
    await asyncio.gather(*session.writes)
    [attempt] = ws.frames
    assert view.sends[attempt["client_message_id"]].state == "sending"
    assert "Sending" in session.status(80) and "/again" not in session.status(80)
    await session.again("")
    assert ws.frames == [attempt] and not session.writes

    owner = owner_row(attempt["content"], 1, attempt["client_message_id"],
                      ingress_accepted=True, ingress_dispatched=True)
    session.receive({**owner, "type": "chat", "chat_id": 1, "content": owner["text"]})
    await tick(session)
    assert "Dispatched" in session.status(80) and not gateway.reads("chat/history")


@run_async
async def test_owed_dispatch_can_be_deliberately_sent_with_the_original_frame(attached):
    session, view, gateway, ws = attached()
    view.staged, view.reply, view.after = [FILE], REPLY, "before-acceptance"
    session.new_send("Attend to the saved message")
    await asyncio.gather(*session.writes)
    [frame] = ws.frames
    cmid = frame["client_message_id"]
    owner = owner_row(frame["content"], 2, cmid, ingress_accepted=True)
    pending = {**owner, "ingress_pending": True}
    gateway.history = page(pending, after="after-acceptance")
    await tick(session)
    assert ws.frames == [frame] and view.sends[cmid].state == "pending"
    assert "dispatch pending" in session.status(80) and "/again" in session.status(80)

    await session.again("")
    await asyncio.gather(*session.writes)
    assert ws.frames == [frame, frame] and frame["attachments"] == [FILE] and frame["reply_to"] == REPLY[0]
    assert view.sends[cmid].state == "pending"  # the write did not undo the durable save

    gateway.history = page(after="first-recheck-without-echo")
    await tick(session)
    assert "Retrying dispatch" in session.status(80) and "/again" not in session.status(80)
    assert ws.frames == [frame, frame]

    gateway.history = page({**owner, "ingress_dispatched": True})
    await tick(session)
    assert "cursor" not in gateway.reads("chat/history")[-1]  # dispatch can change without a new row
    assert view.sends[cmid].state == "dispatched"
    session.apply_history(view, page(pending, owner), newest=False, earlier=True)
    session.receive({**pending, "type": "chat", "chat_id": 1, "content": owner["text"]})
    for _ in range(3):
        await tick(session)
    await session.again("")
    assert view.sends[cmid].state == "dispatched" and ws.frames == [frame, frame]
    assert len(gateway.reads("chat/history")) == 3
    assert sum("You: Attend to the saved message" in line for line in session.term.lines) == 1


@run_async
async def test_again_distinguishes_original_recipients_files_and_true_collisions(attached):
    session, view, _, ws = attached()
    for words, reply, files in (
        ("Same instruction", REPLY, []), ("Same instruction", ("task:other", "Another work"), []),
        ("", None, [FILE]), ("", None, [FILE]), ("", None, [{**FILE, "display_name": "report.txt"}]),
    ):
        view.reply, view.staged = reply, files
        session.new_send(words)
        await asyncio.gather(*session.writes)
    cli.cli_receipts.disconnected(view)
    first, second, same_file_a, same_file_b, other_file = ws.frames
    session.term.choice = "4"
    await session.again("")
    await asyncio.gather(*session.writes)
    labels = session.term.lines[-5:]
    assert "Main" in labels[0] and REPLY[1] in labels[0] and "Another work" in labels[1]
    assert "notes.txt" in labels[2] and same_file_a["client_message_id"] in labels[2]
    assert "notes.txt" in labels[3] and same_file_b["client_message_id"] in labels[3]
    assert "report.txt" in labels[4] and other_file["client_message_id"] not in labels[4]
    assert ws.frames == [first, second, same_file_a, same_file_b, other_file, same_file_b]


@run_async
@pytest.mark.parametrize("before", ["no-receipt", "owed"])
async def test_a_saved_row_from_an_ended_process_only_offers_a_text_draft(attached, before):
    session, view, gateway, ws = attached()
    view.staged, view.reply = [FILE], REPLY
    session.new_send("These words were saved")
    await asyncio.gather(*session.writes)
    [frame] = ws.frames
    cmid = frame["client_message_id"]
    saved = owner_row(frame["content"], 2, cmid, ingress_accepted=True)
    pending = {**saved, "ingress_pending": True}
    if before == "owed":
        session.receive({**pending, "type": "chat", "chat_id": 1, "content": saved["text"]})
        assert view.sends[cmid].state == "pending"
    view.after = "from-ended-process"
    wrong = owner_row(frame["content"], 1, cmid, chat=33, ingress_accepted=True, ingress_dispatched=True)
    gateway.history = page(wrong, saved)
    session.ws, session.ready, session.online = Socket(), False, False
    session.sync()
    await session.sync_task
    await session.state_task
    assert ("cursor" not in gateway.reads("chat/history")[-1]) == (before == "owed")
    session.apply_history(view, page(pending), newest=False, earlier=True)  # stale owed projection
    assert view.sends[cmid].state == "saved" and "Dispatch unknown" in session.status(80)
    assert not session.ws.frames and "not confirmed as saved" not in " ".join(session.term.lines)

    session.term.keep("Untouched newer draft")
    await session.again("")
    assert session.term.draft == "Untouched newer draft"
    session.term.keep("")
    await session.again("")
    assert session.term.draft == frame["content"] and not view.staged and view.reply is None
    assert not session.ws.frames and any("Check the original message" in line for line in session.term.lines)
    assert view.sends[cmid].state == "saved"
    session.new_send(session.term.draft)  # only a deliberate new submission may send those words again
    await asyncio.gather(*session.writes)
    [again] = session.ws.frames
    assert again["client_message_id"] != cmid and "attachments" not in again and "reply_to" not in again
    session.receive({**saved, "type": "chat", "chat_id": 1, "content": saved["text"], "ingress_dispatched": True})
    assert view.sends[cmid].state == "dispatched" and cmid not in view.recoveries


@run_async
async def test_still_owed_message_remains_recoverable_after_two_reads_not_an_endless_poll(attached):
    session, view, gateway, ws = attached()
    session.new_send("This was written but not yet handed over")
    await asyncio.gather(*session.writes)
    [frame] = ws.frames
    cmid = frame["client_message_id"]
    pending = owner_row(frame["content"], 2, cmid, ingress_accepted=True, ingress_pending=True)
    session.receive({**pending, "type": "chat", "chat_id": 1, "content": pending["text"]})
    gateway.history = page(pending)
    for _ in range(5):
        await tick(session)
    assert view.sends[cmid].state == "pending" and len(gateway.reads("chat/history")) == 2
    assert ws.frames == [frame]
    await session.again("")
    await asyncio.gather(*session.writes)
    assert ws.frames == [frame, frame]


@run_async
async def test_older_archive_gap_survives_current_arrival_until_covered_replacement(attached):
    session, view, gateway, _ = attached()
    gateway.history = page(row("Newest", 2), older="archive-page")
    session.sync()
    await session.sync_task
    gateway.history = {**page(row("Readable archive row", 1)), "window": {
        "complete": False, "truncated_by": ["page", "chat_malformed_jsonl"]}}
    await session.history("")
    assert view.older == "" and view.history_gap
    assert "Readable archive row" in session.term.lines and "History incomplete" in session.status(100)
    assert any("History incomplete on this page" in line for line in session.term.lines)
    await session.history("")
    assert session.term.lines[-1] == "No earlier page is available here."

    gateway.history = {**page(row("Ordinary new arrival", 3)), "window": {"complete": True, "truncated_by": []}}
    session.sync(quiet=True)
    await session.sync_task
    assert view.history_gap and "Ordinary new arrival" in session.term.lines
    session.sync(quiet=True, latest=True)
    await session.sync_task
    assert not view.history_gap and "History incomplete" not in session.status(100)


def routing_ack(owner, *, chat=1, **fields):
    # LocalChatBridge.send_routing_ack publishes this flat frame; history carries its receipt fields under chat_annotation.
    return {"type": "message_annotation", "annotation_type": "routing_ack", "chat_id": chat,
            "source_row_address": owner["row_address"], "client_message_id": owner["client_message_id"],
            "action": "mailbox_delivery", "target": "t1", "target_label": "Notes › Work", "suppress_bubble": True,
            **fields}


@run_async
async def test_initialization_notice_can_follow_admission_and_history_settles_without_a_resend(attached):
    session, view, gateway, ws = attached()
    view.after = "before-send"
    session.new_send("The queue lost its acknowledgement")
    await asyncio.gather(*session.writes)
    [attempt] = ws.frames
    cmid = attempt["client_message_id"]
    # gateway/ws.py:_accept_chat_after uses this untyped frame even when dispatch began and then raised
    # (test_ingress_undispatched_boundary.py::test_a_web_dispatch_that_was_entered_then_raised_is_unknown).
    notice = {"type": "chat", "chat_id": 1, "role": "system", "system_type": "initialization_notice",
              "client_message_id": cmid, "content": "⚠️ Ouroboros could not confirm that this message was saved (OSError). \"Send again\" will not double it."}
    session.receive(notice)
    assert view.sends[cmid].state == "unknown" and cmid in view.recoveries
    gateway.history = page(after="after-read")
    await tick(session)
    assert view.sends[cmid].state == "unknown" and ws.frames == [attempt]
    saved = owner_row(attempt["content"], 2, cmid, ingress_accepted=True, ingress_dispatched=True)
    gateway.history = page(saved)
    await tick(session)
    for _ in range(3):
        await tick(session)
    assert [q["cursor"] for q in gateway.reads("chat/history")] == ["before-send", "after-read"]
    assert view.sends[cmid].state == "dispatched" and not view.recoveries
    assert ws.frames == [attempt]


@run_async
async def test_refusing_one_retry_does_not_settle_the_original_unconfirmed_send(attached):
    session, view, gateway, ws = attached()
    session.new_send("Original save is unknown")
    await asyncio.gather(*session.writes)
    [attempt] = ws.frames
    session.receive({"type": "chat", "chat_id": 1, "role": "system", "system_type": "initialization_notice",
                     "client_message_id": attempt["client_message_id"], "content": "Unclassified send failure"})
    await session.again("")
    await asyncio.gather(*session.writes)
    session.receive({"type": "chat", "chat_id": 1, "role": "system", "system_type": "initialization_notice",
                     "client_message_id": attempt["client_message_id"], "reason_code": "ordinary_room_unconfirmed",
                     "content": "This room could not be confirmed."})
    await tick(session)
    assert view.sends[attempt["client_message_id"]].state == "unknown"
    assert gateway.reads("chat/history") and ws.frames == [attempt, attempt]


@run_async
async def test_live_unanswered_targets_the_exact_prior_row_and_replays_once(attached):
    session, view, gateway, ws = attached()
    old = owner_row("Original words", 1, "old-id")
    other = owner_row("Another message", 2, "other-id")
    cause = "Not answered: the turn ended before reading this message"
    delivered = {"action": "mailbox_delivery", "target": "t1", "target_label": "Notes › Work", "status": "delivered",
                 "source_row_address": old["row_address"]}
    gateway.history = page({**old, "chat_annotation": delivered}, other)
    session.sync(quiet=True)
    await session.sync_task
    assert session.term.lines == ["Original words", "  Delivered to Notes › Work", "Another message"]

    ack = routing_ack(old, status="unanswered", cause=cause, routing_notice_carrier="routing_ack")
    session.receive({**ack, "chat_id": 11})  # exact same client id and row address, wrong source chat
    session.receive({**ack, "source_row_address": ""})  # host explicitly named no row
    session.receive({**ack, "source_row_address": other["row_address"]})  # address and id must agree
    assert not any(cause in text for text in session.term.lines)
    session.receive(ack)
    session.receive(ack)
    gateway.history = page({**old, "chat_annotation": {**delivered, "status": "unanswered", "cause": cause}}, other)
    session.sync(quiet=True)
    await session.sync_task
    session.receive(routing_ack(old, status="delivered"))  # a stale observation of the same act
    assert [line for line in session.term.lines if cause in line] == [f"  For “Original words”: {cause}"]
    assert sum("Delivered to Notes › Work" in line for line in session.term.lines) == 1
    assert not view.sends and not ws.frames


@run_async
async def test_partial_attachment_receipt_survives_text_delivery_and_later_status(attached):
    session, view, gateway, ws = attached()
    session.new_send("Share these attachments")
    await asyncio.gather(*session.writes)
    [attempt] = ws.frames
    cmid = attempt["client_message_id"]
    owner = owner_row(attempt["content"], 3, cmid, ingress_accepted=True, ingress_dispatched=True)
    manifest = [{"ordinal": 0, "status": "staged", "label": "ok.txt", "abs_path": "/private/runtime/ok.txt"},
                {"ordinal": 1, "status": "rejected", "reason": "copy_failed", "label": "copy-me.txt"},
                {"ordinal": 2, "status": "rejected", "reason": "secret_source", "label": r"C:\private\key.txt",
                 "rule": "secret source /private/runtime/token", "abs_path": "/private/runtime/key.txt"}]
    ack = routing_ack(owner, status="delivered", attachment_manifest=manifest, routing_notice_carrier="routing_ack")
    session.receive(ack)  # before exact echo; no speculative line or settlement
    assert view.sends[cmid].state == "sending" and not any("Not attached" in text for text in session.term.lines)
    session.receive({**owner, "type": "chat", "chat_id": 1, "content": owner["text"]})
    assert view.sends[cmid].state == "dispatched" and not view.recoveries
    session.receive(routing_ack(owner, status="read"))  # no restaging; this ACK carries no manifest
    session.receive(ack)
    gateway.history = page({**owner, "chat_annotation": {key: ack[key] for key in (
        "action", "source_row_address", "target", "status", "target_label", "attachment_manifest")}})
    session.sync(quiet=True)
    await session.sync_task
    assert [line for line in session.term.lines if "Not attached" in line] == [
        "  For “Share these attachments”: Not attached to the task: copy-me.txt, key.txt"]
    transcript = "\n".join(session.term.lines)
    assert "Read by Notes › Work" in transcript and "Delivered to Notes › Work" in transcript
    assert "private" not in transcript and "ok.txt" not in transcript
    assert ws.frames == [attempt]
    # A user-requested page paints the whole row again, together with its addressed
    # receipt; an automatic read or repeated WS annotation must still stay quiet.
    restored = gateway.history["messages"][0]
    view.older = "previous-page"
    for argument in ("", "latest"):
        before = len(session.term.lines)
        gateway.history = page(restored, restored)
        await session.history(argument)
        if argument == "latest":
            await session.sync_task
        assert session.term.lines[before:][-3:] == [
            "Share these attachments", "  Read by Notes › Work", "  Not attached to the task: copy-me.txt, key.txt"]
        assert session.term.lines[before:].count("Share these attachments") == 1
    before = len(session.term.lines)
    session.receive(ack)
    session.sync(quiet=True)
    await session.sync_task
    assert len(session.term.lines) == before and ws.frames == [attempt]


@run_async
async def test_retained_project_copy_wears_its_original_rows_receipt(attached):
    session, view, gateway, _ = attached(PROJECT)
    owner = owner_row("Project opening from Main", 4, "previous-session")
    ack = routing_ack(owner, status="delivered", attachment_manifest=[
        {"ordinal": 0, "status": "rejected", "reason": "copy_failed", "label": "original.txt"}])
    # The original may be missing. History's retained copy names the physical source under source_row_address.
    copy = {**owner, "origin_projected": True, "chat_id": 1, "source_row_address": owner["row_address"]}
    copy.pop("row_address")
    gateway.history = page(copy)
    session.sync(quiet=True)
    await session.sync_task
    session.receive(ack)
    assert session.term.lines == ["Project opening from Main",
                                  "  For “Project opening from Main”: Delivered to Notes › Work",
                                  "  For “Project opening from Main”: Not attached to the task: original.txt"]
    assert not view.sends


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
