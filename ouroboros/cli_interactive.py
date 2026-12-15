"""An interactive client of the running Ouroboros server's ordinary rooms.

The owner's terminal remains an editor while the socket, reads and controls do their work. The server owns routing,
work and persistence. A sent frame is never replayed by a reconnect; only an explicit retry can submit the same frame
again. Panic is an independent, single attempt, never in the chat outbox. See docs/CLIENT_CONTRACT.md §§5–8, 15.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shlex
import sys
import uuid
from pathlib import Path
from typing import Any, Awaitable

from ouroboros import cli_interactive_wire as wire
from ouroboros import cli_rooms
from ouroboros.cli_interactive_view import (
    Terminal,
    answer_input,
    answer_words,
    clip,
    one,
    pick_index,
    room_toolbar,
    safe,
    work_label,
)
from ouroboros.cli_rooms import MAIN_CHAT_ID, Room


def run(args: Any) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Interactive mode needs a terminal. For scripts, see `ouroboros --help`.", file=sys.stderr)
        return 2
    try:
        import prompt_toolkit  # noqa: F401
        import websockets  # noqa: F401
    except ImportError as exc:
        print(safe(f"Interactive mode needs {exc.name}. Update Ouroboros or install its dependencies."), file=sys.stderr)
        return 2

    from ouroboros import cli

    try:
        url, local = cli_rooms.session_endpoint(args)
        gateway = wire.Gateway(url, local)
        folder = cli._caller_folder() if gateway.local else ""
        return asyncio.run(_session(gateway, folder))
    except KeyboardInterrupt:
        return 130
    except (cli.CLIError, wire.WireError, ValueError, OSError) as exc:
        print(safe(f"Could not open the terminal session: {exc}"), file=sys.stderr)
        return 2


async def _session(gateway: wire.Gateway, folder: str) -> int:
    async with gateway:
        return await Session(gateway, folder).run()


def _id() -> str:
    return f"terminal-{uuid.uuid4().hex}"


@dataclasses.dataclass
class Send:
    frame: dict[str, Any]
    note: str = "Sending"
    state: str = "sending"  # sending, unknown, pending, saved, dispatched, retired
    annotation: tuple[str, str, str] | None = None
    pending_annotation: dict | None = None
    address: str = ""


@dataclasses.dataclass
class RoomView:
    room: Room
    seen: set[tuple] = dataclasses.field(default_factory=set)
    questions: dict[tuple[str, str], dict] = dataclasses.field(default_factory=dict)
    answers: dict[tuple[str, str], dict] = dataclasses.field(default_factory=dict)  # original unresolved requests
    sends: dict[str, Send] = dataclasses.field(default_factory=dict)
    staged: list[dict] = dataclasses.field(default_factory=list)
    reply: tuple[str, str] | None = None
    older: str | None = None  # no starting page yet; "" means this chain is exhausted
    after: str = ""
    history_gap: bool = False

    @property
    def chat(self) -> int:
        return self.room.chat_id


def _quiz_key(row: dict) -> tuple[str, str] | None:
    task, quiz = row.get("task_id"), row.get("quiz_id")
    return (task, quiz) if isinstance(task, str) and task and isinstance(quiz, str) and quiz else None


class Session:
    def __init__(self, gateway: wire.Gateway, folder: str):
        self.gateway = gateway
        self.folder = folder
        self.rooms: dict[int, RoomView] = {}
        self.view: RoomView | None = None
        self.ws: Any = None
        self.ready = False
        self.online = False  # the WS has been reconciled with this installation
        self.profile = ""
        self.socket_profile = ""
        self.profile_heard = asyncio.Event()
        self.first_connection = asyncio.Event()
        self.baseline = False
        self.outage = ""
        self.during_read: list[dict] = []
        self.read_gap = False
        self.state: dict = {}
        self.net_task: asyncio.Task | None = None
        self.sync_task: asyncio.Task | None = None
        self.state_task: asyncio.Task | None = None
        self.modal: asyncio.Task | None = None
        self.writes: set[asyncio.Task] = set()
        self.send_lock = asyncio.Lock()
        self.panic_task: asyncio.Task | None = None
        self.panic_ack = asyncio.Event()
        self.panic_saved = False
        self.exit_code = 0
        self.term = Terminal(self.status, self.submit, self.escape, self.special, self.answer_target)

    async def run(self) -> int:
        self.net_task = asyncio.create_task(self.network())
        self.start_modal(self.choose_room(first=True))
        try:
            await self.term.run()
        finally:
            # Retain the emergency door's single attempt through terminal detach. Its wait is bounded.
            if self.panic_task is not None:
                await self.panic_task
            jobs = [task for task in [self.net_task, self.sync_task, self.state_task, self.modal, *self.writes] if task]
            for task in jobs:
                task.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        count = sum(item.state == "unknown" or item.state == "sending" for room in self.rooms.values()
                    for item in room.sends.values())
        if count:
            self.term.say(f"{count} send(s) not confirmed as saved. Check room history; nothing is sent again.")
        if not self.exit_code:
            self.term.say("Left the terminal." if self.panic_task else "Left the terminal. Work goes on.")
        return self.exit_code

    async def setup_hint(self) -> None:
        try:
            setup = await self.gateway.call("GET", "/api/onboarding/bootstrap")
        except wire.WireError:
            return  # the boot fact has already been reported; an optional setup read proves nothing more
        if setup.get("ready") is False:
            self.term.say(f"Set up model access at {self.gateway.base_url}/onboarding. For a browserless host, see "
                          "'First Run Without the Wizard' in docs/DEPLOYMENT.md.", "system")

    def start_modal(self, action: Awaitable[None]) -> None:
        async def run_action() -> None:
            try:
                await action
            except Exception as exc:
                self.term.say(f"Could not complete that action: {one(exc)}", "system")

        self.modal = asyncio.create_task(run_action())

    def special(self, text: str) -> bool:
        word = text.strip().casefold()
        if word in ("/exit", "/quit"):
            self.term.finish()
        elif word == "/panic":
            if self.panic_task is None:
                # The captured connection can carry Panic even when no room is ready. Keep its reader alive.
                self.panic_task = asyncio.create_task(self.panic(self.ws))
                self.ready = False
                for task in (self.modal, self.sync_task, self.state_task, *self.writes):
                    if task and not task.done():
                        task.cancel()
                for room in self.rooms.values():
                    for item in room.sends.values():
                        if item.state in {"sending", "unknown"}:
                            item.state, item.note = "retired", "Save unconfirmed · retry disabled by Panic"
            else:
                self.term.say("Panic was already attempted in this session.", "system")
        elif word.startswith("/panic"):
            self.term.say("Use /panic by itself. Nothing was sent.", "system")
        else:
            return False
        self.term.refresh()
        return True

    async def panic(self, ws: Any) -> None:
        try:
            saved = await self.gateway.panic(ws)
            if saved is None:
                await asyncio.wait_for(self.panic_ack.wait(), 5)
                saved = self.panic_saved
            if saved:
                self.term.say("Panic accepted. The stop was saved; shutdown is not yet confirmed.", "system")
                return
            self.term.say("Panic was not confirmed. Use Panic in the app or on the host computer.", "system")
        except Exception as exc:
            self.term.say(f"Panic was not confirmed. Use Panic in the app or on the host computer. {one(exc)}", "system")

    async def choose_room(self, *, first: bool = False) -> None:
        if first:
            await self.first_connection.wait()
            place = await asyncio.to_thread(cli_rooms.place, self.gateway, self.folder)
        else:
            place = cli_rooms.Placement(note="Talk where?", options=(cli_rooms.Option("Main", room=Room()),
                                                                     cli_rooms.PICK_OPTION))
        room = await cli_rooms.choose(self.gateway, place, self.term.ask, self.term.say)
        if room is None:
            if first and not self.term.has_draft():
                self.term.finish()
            elif first:
                self.term.say("Draft kept. Use /room to choose where to send it.")
        elif not self.panic_task:
            self.open(room)

    def open(self, room: Room) -> None:
        if self.ready and self.view is not None and room == self.view.room:
            return
        if self.view is not None:
            self.view.reply = None
        view = self.rooms.setdefault(room.chat_id, RoomView(room))
        if view.room.project_id != room.project_id:
            raise wire.WrongProfile("The same room number now names another Project. Reopen the terminal.")
        view.room = room
        self.view = view
        self.ready = False
        self.state = {}
        self.term.open_room(view.chat)
        self.term.say(one(room.title) + (f" · {one(room.root)}" if room.root else ""), "strong")
        if self.folder and not room.project_id:
            self.term.say(f"Main does not use {one(self.folder)}.")
        elif self.folder and room.root and self.folder != room.root:
            self.term.say(f"Working in {one(room.root)}; terminal is in {one(self.folder)}.")
        self.term.say("Enter sends · /help for keys")
        self.sync()

    def submit(self, text: str, target: tuple | None) -> None:
        if self.panic_task:
            self.term.say("Panic was attempted. /exit leaves this session.", "system")
            return
        parts = text.split(maxsplit=1)
        word = parts[0].casefold() if parts else ""
        arg = parts[1] if len(parts) > 1 else ""
        actions = {"/room": self._room, "/history": self.history, "/answer": lambda arg: self.answer(arg, target),
                   "/secret": self.secret, "/attach": self.attach, "/again": self.again, "/reply": self.reply, "/actions": self.actions}
        if word == "/help":
            self.term.show_help()
        elif self.modal is not None and not self.modal.done():
            self.term.keep(text)
            self.term.say("Draft kept. Finish the current action first.", "system")
        elif word in actions:
            self.start_modal(actions[word](arg.strip()))
        elif text.strip() or (self.view and self.view.staged):
            self.new_send(text)

    def escape(self) -> None:
        if self.panic_task:
            self.term.say("/exit leaves this session.")
        elif self.view and self.view.reply is not None:
            self.view.reply = None
            self.term.say("Reply cancelled.")
        elif self.modal is None or self.modal.done():
            self.start_modal(self.actions(""))
        else:
            self.term.say("Reading the current action. /panic and /exit are available.")

    async def _room(self, _arg: str) -> None:
        await self.choose_room(first=self.view is None)

    async def network(self) -> None:
        from websockets.exceptions import InvalidStatus

        try:
            health = await self.gateway.call("GET", "/api/health")
            wire.assert_health(health)
        except Exception as exc:
            if self.panic_task:
                return
            self.term.say(f"Could not connect to {self.gateway.base_url}: {one(exc)}", "system")
            if not isinstance(exc, wire.WireError) or not exc.status:
                self.term.say("Open the app, or run `ouroboros interactive --start` on the host computer.")
            self.exit_code = 2
            self.term.finish()
            return
        boot = wire.mapping(health.get("boot"))
        if boot.get("dialogue_ready") is False:
            self.term.say("Dialogue is not ready yet.", "system")
            if boot.get("phase") == "ready":
                self.state_task = asyncio.create_task(self.setup_hint())
        delay = 0.7
        while not self.term.ending and not self.panic_task:
            try:
                async with self.gateway.socket() as ws:
                    if self.panic_task or self.term.ending:
                        return
                    self.ws = ws
                    self.first_connection.set()
                    self.socket_profile = ""
                    self.profile_heard.clear()
                    self.sync()
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), 45)
                        try:
                            frame = json.loads(raw)
                        except ValueError:  # future/non-JSON frames convey no facts
                            continue
                        if isinstance(frame, dict):
                            self.receive(frame)
            except wire.WrongProfile as exc:
                self.outage = "Reopen the terminal"
                self.term.say(one(exc), "system")
                return
            except InvalidStatus as exc:
                self.outage = "Connection refused"
                self.term.say(f"WebSocket refused at {self.gateway.base_url} (HTTP {exc.response.status_code}). "
                              "Check the address or open it in the app or browser to sign in.", "system")
                return
            except Exception as exc:
                why = "Connection lost. Reconnecting…" if self.online else f"Connecting failed: {one(exc)}"
                if not self.outage and not self.panic_task:
                    self.term.say(why, "system")
                self.outage = "Reconnecting"
                if self.online:
                    delay = 0.7
            finally:
                self.first_connection.set()
                self.ws, self.online, self.ready = None, False, False
                self.state = {}
                self.during_read, self.read_gap = [], False
                for task in (self.sync_task, self.state_task):
                    if task and not task.done():
                        task.cancel()
                for room in self.rooms.values():
                    for item in room.sends.values():
                        if item.state == "sending":
                            item.state, item.note = "unknown", "Save unconfirmed"
                self.term.refresh()
            if self.panic_task:
                self.panic_ack.set()  # no further receipt can arrive on the attempted connection
                return
            await asyncio.sleep(delay)
            delay = min(2 * delay, 12)

    def sync(self) -> None:
        if not self.panic_task and self.ws is not None and self.view is not None:
            if self.sync_task and not self.sync_task.done():
                self.sync_task.cancel()
            self.sync_task = asyncio.create_task(self.sync_view(self.view, self.ws))

    async def _match_profile(self, page: dict) -> None:
        profile = str(page.get("profile_scope") or "")
        if profile or self.profile:
            try:
                await asyncio.wait_for(self.profile_heard.wait(), 2)
            except asyncio.TimeoutError:
                raise wire.WrongProfile("This connection did not confirm the history's data profile. Reopen the terminal.") from None
        if profile != self.socket_profile or (self.profile and self.profile != profile):
            raise wire.WrongProfile("The data profile has changed or cannot be confirmed. Reopen the terminal.")
        if self.baseline and not self.online and not (profile or self.gateway.local):
            raise wire.WrongProfile("This endpoint cannot prove it is the same server after reconnect. Reopen the terminal.")
        self.profile = profile

    async def sync_view(self, view: RoomView, ws: Any) -> None:
        try:
            if view.room.project_id:
                project = await self.gateway.call("GET", f"/api/projects?chat_id={view.chat}")
                row = next((p for p in wire.rows(project.get("projects"))
                            if p.get("id") == view.room.project_id and wire.chat_id(p.get("chat_id")) == view.chat
                            and p.get("lifecycle", "active") == "active" and not p.get("closed")), None)
                if row is None:
                    raise wire.WireError("this Project room is no longer confirmed")
                room = cli_rooms.room_of(row)
                if room.root != view.room.root:
                    raise wire.WireError("the Project's working folder changed")
            else:
                project, room = {}, view.room
            page, newest = await self.catch_up(view)
            await self._match_profile(page)
            if project and str(project.get("profile_scope") or "") != self.profile:
                raise wire.WrongProfile("The Project list and chat history belong to different data profiles.")
            if self.view is not view or self.ws is not ws:
                return
            view.room = room
            self.apply_history(view, page, newest)
            if self.read_gap:
                view.history_gap = True
                self.term.say("Some live updates were missed during the read. /history can read the saved messages.", "system")
            for frame in self.during_read:
                self.frame(view, frame)
            self.during_read, self.read_gap = [], False
            reconnected = self.baseline and not self.online
            self.online, self.baseline, self.outage = True, True, ""
            self.ready = self.panic_task is None
            self.refresh_state()
            if reconnected and any(item.state == "unknown" for item in view.sends.values()):
                self.term.say("Send not confirmed as saved. Check /again; nothing was resent.", "system")
            self.term.say(f"{'Reconnected to' if reconnected else 'Connected to'} {self.gateway.base_url} · {one(view.room.title)}.")
        except wire.WrongProfile as exc:
            self.outage = "Reopen the terminal"
            self.term.say(one(exc), "system")
            if self.net_task is not None:
                self.net_task.cancel()
            self.term.refresh()
        except Exception as exc:
            self.outage = "Room not ready"
            self.ready = False
            self.term.say(f"Room could not be synchronized: {one(exc).rstrip('.')}. "
                          "Use /history latest to retry or /room to choose again.", "system")
            self.term.refresh()

    async def catch_up(self, view: RoomView) -> tuple[dict, bool]:
        if view.after:
            try:
                return await self.gateway.call("GET", wire.history_path(view.chat, cursor=view.after,
                                                                         reason="reconnect")), False
            except wire.WireError as exc:
                if exc.status != 409:
                    raise
                self.term.say("The previous history window could not be continued. Reading the latest saved messages.")
        return await self.gateway.call("GET", wire.history_path(view.chat)), True

    def apply_history(self, view: RoomView, page: dict, newest: bool, *, earlier: bool = False) -> None:
        if not isinstance(page.get("messages"), list):
            raise wire.WireError("The server did not return a history page.")
        rows = wire.rows(page["messages"])
        if earlier or (newest and view.older is None):
            view.older = str(page.get("next_cursor") or "") if page.get("has_more") else ""
        if earlier:
            self.term.say("\nEarlier messages")
        else:
            if newest and view.seen and rows and not any(self.seen(view, row) for row in rows):
                self.term.say("There may be messages between these views. /history latest starts again here.", "system")
            view.after = str(page.get("after_cursor") or "")
            limits = wire.mapping(page.get("window")).get("truncated_by") or []
            view.history_gap = any(limit not in {"page", "quota"} for limit in limits)
        for row in rows + wire.rows(page.get("repairs")):
            self.show(view, row, earlier=earlier)

    def receive(self, frame: dict) -> None:
        kind = frame.get("type")
        if kind == "connection_profile":
            self.socket_profile = str(frame.get("profile_scope") or "")
            self.profile_heard.set()
        elif kind == "panic_accepted" and self.panic_task is not None:
            if not self.panic_ack.is_set():
                self.panic_saved = frame.get("persisted") is True
                self.panic_ack.set()
        elif self.panic_task:
            return
        elif kind == "heartbeat":
            if self.ready and (any(w.get("live") for w in self.works()) or self.has_unconfirmed() or not self.state):
                self.refresh_state()
                if self.has_unconfirmed() and self.sync_task and self.sync_task.done():
                    self.sync()
        elif kind == "projects_changed" and self.view is not None and frame.get("project_id") == self.view.room.project_id:
            self.ready = False
            self.sync()
        elif self.view is not None and self.ready and not (self.sync_task and not self.sync_task.done()):
            self.frame(self.view, frame)
        elif kind in wire.STORED or kind in ("quiz_state", "message_annotation"):
            if len(self.during_read) < 256:
                self.during_read.append(frame)
            else:
                self.read_gap = True

    def has_unconfirmed(self) -> bool:
        return bool(self.view and any(item.state in {"sending", "unknown", "pending"} for item in self.view.sends.values()))

    def frame(self, view: RoomView, frame: dict) -> None:
        kind = frame.get("type")
        if kind == "quiz_state":  # Some cores send the exact question identity, without a room.
            key = _quiz_key(frame)
            if key in view.questions and ("chat_id" not in frame or wire.visible(frame, view.chat)):
                self.observe_question(view, {**view.questions[key], **frame}, show=False)
                self.refresh_state()
            return
        if not wire.visible(frame, view.chat):
            return
        if kind in ("task_named", "conversation_finished", "typing"):
            self.refresh_state()
        elif kind == "message_annotation":
            self.annotation(view, frame.get("client_message_id"), frame)
            self.refresh_state()
        elif kind in wire.STORED:
            self.show(view, wire.as_history(frame))
            if (kind == "quiz" or frame.get("task_terminal_status") or frame.get("task_event") == "task_done"
                    or not self.works()):
                self.refresh_state()

    def seen(self, view: RoomView, row: dict) -> bool:
        return any(key in view.seen for key in wire.row_keys(row, view.chat))

    def show(self, view: RoomView, row: dict, *, earlier: bool = False) -> None:
        cmid = row.get("client_message_id")
        if row.get("system_type") == "initialization_notice" and cmid in view.sends:
            item = view.sends[cmid]
            if item.state == "sending":
                item.state, item.note = "unknown", "Save unconfirmed"
        if row.get("role") == "user" and cmid in view.sends:
            self.receipt(view, cmid, row, earlier=earlier)
        seen = self.seen(view, row)
        view.seen.update(wire.row_keys(row, view.chat))
        quiz = wire.question(row)
        if row.get("system_type") in {"quiz_answer", "quiz_closed", "task_evidence", "task_model_wait"}:
            if quiz and not earlier:
                self.observe_question(view, quiz, show=False)
            return
        if quiz:
            self.observe_question(view, quiz, show=not seen, earlier=earlier)
            return
        if seen or row.get("reasoning"):
            return
        if row.get("lifecycle_virtual") or row.get("summary_kind") == "historical_terminal" or row.get("schedule_report_only"):
            return
        if row.get("role") == "user" and cmid in view.sends:
            return
        if row.get("is_progress"):
            if (row.get("narration") is not False or row.get("notice")) and wire.words(row).strip():
                self.term.say("  · " + clip(wire.words(row), self.term.width() - 5))
            return
        self.term.show_message(row, self.gateway.base_url)

    def observe_question(self, view: RoomView, quiz: dict, *, show: bool, earlier: bool = False) -> None:
        key = _quiz_key(quiz)
        if not key:
            return
        if not earlier:
            old = view.questions.get(key, {})
            state, prior = quiz.get("state", "open"), old.get("state", "open")
            if prior in {"answered", "closed", "superseded"} and state in wire.ANSWERABLE:
                # A queued publication or an older page cannot reopen a recorded settlement.
                return
            quiz = view.questions[key] = {**old, **quiz, "state": state}
            if state in {"closed", "superseded"}:
                view.answers.pop(key, None)
            if old and not show and prior != state and state in {"answered", "closed", "superseded"}:
                self.term.say(f"Question {state}: {one(old.get('question') or answer_words(quiz))}")
        if show:
            self.term.say("\nOuroboros asks:", "mind")
            self.term.show_question(quiz, self.gateway.base_url)
        self.term.refresh()

    def receipt(self, view: RoomView, cmid: str, row: dict, *, earlier: bool) -> None:
        item = view.sends[cmid]
        next_state = None
        if row.get("ingress_dispatched") is True:
            next_state = ("dispatched", "Dispatched")
        elif (row.get("ingress_accepted") is True and item.state != "dispatched"
              and (not earlier or item.state in {"sending", "unknown"})):
            next_state = (("pending", "Saved · dispatch pending") if row.get("ingress_pending") is True
                          else ("saved", "Saved"))
        if row.get("row_address"):
            item.address = row["row_address"]
        if next_state and item.state != "retired":
            item.state = next_state[0]
            if item.annotation is None:
                item.note = next_state[1]
        if item.address and item.pending_annotation:
            pending, item.pending_annotation = item.pending_annotation, None
            self.annotation(view, cmid, pending)
        self.annotation(view, cmid, wire.mapping(row.get("chat_annotation")))
        self.term.refresh()

    def annotation(self, view: RoomView, cmid: Any, row: dict) -> None:
        item = view.sends.get(cmid)
        if not item or not row:
            return
        address = row.get("source_row_address")
        if address and not item.address:
            item.pending_annotation = row
            return
        if address and address != item.address:
            return
        action, status = row.get("action"), row.get("status")
        target = one(row.get("target_label") or row.get("project_name") or "the addressed work")
        fact = (action, status, target)
        if item.annotation == fact or (item.annotation and item.annotation[1] in {"delivered", "read"}
                                       and status in {"queued", "scheduled", "pending"}):
            return
        item.annotation = fact
        if status in ("delivered", "read", "queued", "scheduled", "pending"):
            item.note = {"delivered": f"Delivered to {target}", "read": f"Read by {target}",
                         "queued": f"Queued for {target}", "scheduled": f"Scheduled for {target}",
                         "pending": f"Delivery pending for {target}"}[status]
        elif row.get("cause"):
            item.note = one(row["cause"])
            self.term.say(item.note, "system")
        elif action == "needs_manual_target":
            item.note = "Choose where to send this message in the app"
            self.term.say(item.note, "system")
        self.term.refresh()

    def new_send(self, text: str) -> None:
        view = self.view
        if self.panic_task or not self.ready or view is None:
            self.term.keep(text)
            self.term.say("Nothing sent. The draft is still here.", "system")
            return
        cmid = _id()
        frame = {"type": "chat", "content": text, "client_message_id": cmid, "chat_id": view.chat,
                 "client_surface": wire.SURFACE}
        if self.profile:
            frame["profile_scope"] = self.profile
        if view.room.project_id:
            frame["project_id"] = view.room.project_id
        if view.staged:
            frame["attachments"] = view.staged
        if view.reply:
            frame["reply_to"] = view.reply[0]
        self.term.say("\nYou: " + (text or "") + (f" [{len(view.staged)} file(s)]" if view.staged else ""), "owner")
        view.staged, view.reply = [], None
        item = view.sends[cmid] = Send(frame)
        self.transmit(item)

    def transmit(self, item: Send) -> None:
        ws = self.ws
        item.state, item.note = "sending", "Sending"

        async def write() -> None:
            async with self.send_lock:  # WS ingress observes keyboard submit order; Panic takes no such lock
                if item.state == "retired":
                    return
                if not self.panic_task and self.ws is ws and ws is not None:
                    try:
                        await asyncio.wait_for(ws.send(json.dumps(item.frame)), 8)
                        if item.state == "sending":
                            item.state, item.note = "unknown", "Sent · save unconfirmed"
                        self.term.refresh()
                        return
                    except Exception:
                        pass
                item.state, item.note = "unknown", "Save unconfirmed · /again"
            self.term.refresh()

        task = asyncio.create_task(write())
        self.writes.add(task)
        task.add_done_callback(self.writes.discard)
        self.term.refresh()

    def refresh_state(self) -> None:
        if not self.online or (self.state_task and not self.state_task.done()):
            return
        self.state_task = asyncio.create_task(self.read_state(report=False))

    async def read_state(self, *, report: bool = True) -> dict:
        ws, view = self.ws, self.view
        try:
            if not self.online:
                raise wire.WireError("The server connection is not confirmed.")
            state = await self.gateway.call("GET", "/api/state")
            if self.view is view and self.ws is ws and self.online and isinstance(state.get("works"), list):
                self.state = state
                self.term.refresh()
                return state
            raise wire.WireError("The state could not be confirmed on this connection.")
        except Exception as exc:
            if self.view is view and self.ws is ws:
                self.state = {}
                self.term.refresh()
            if report:
                self.term.say(f"Could not confirm current work: {one(exc)}", "system")
            return {}

    def works(self, state: dict | None = None) -> list[dict]:
        if not self.view:
            return []
        state = self.state if state is None else state
        return [work for work in wire.rows(state.get("works")) if wire.chat_id(work.get("room")) == self.view.chat]

    def status(self, width: int) -> str:
        if self.panic_task:
            return clip("Panic attempted · /exit leaves", width)
        connection = self.outage or ("Reading room" if self.ws is not None and self.view else "Connecting")
        if not self.view:
            status = self.outage or ("Choose a room" if self.ws is not None else connection)
            return clip(f"{status} · /room · /panic · /exit", width)
        view = self.view
        room = wire.mapping(wire.mapping(self.state.get("rooms")).get(str(view.chat)))
        activity = {"working": "Working", "queued": "Queued", "waiting": "Waiting", "paused": "Paused",
                    "unknown": "Work unknown"}.get(one(room.get("activity")), "Online" if self.state else "Work unknown")
        attention = ("Question" if self.questions(view, self.state) else "Answer pending" if view.answers
                     else "Your turn" if room.get("turn") else "")
        latest = next(reversed(view.sends.values()), None)
        return room_toolbar(width, one(view.room.title), view.reply[1] if view.reply else "",
                            activity if self.ready else connection, attention, "/actions",
                            "History incomplete" if view.history_gap else "",
                            f"Files: {len(view.staged)}" if view.staged else "", latest.note if latest else "")

    async def pick(self, title: str, items: list[tuple[str, Any]]) -> Any:
        self.term.say(title, "strong")
        for ix, (label, _) in enumerate(items, 1):
            self.term.say(f"  {ix}. {one(label)}")
        answer = await self.term.ask(f"Choose 1–{len(items)} (Esc goes back): ")
        value = pick_index(answer or "", len(items))
        if answer and value is None:
            self.term.say("No option selected. The message draft is unchanged.")
        return items[value][1] if value is not None else None

    async def history(self, arg: str) -> None:
        view, ws = self.view, self.ws
        if not view or not ws:
            self.term.say("Not connected to a room. No history read.")
            return
        if not self.online or view.older is None or arg == "latest":
            if self.sync_task and not self.sync_task.done():
                self.term.say("Reading this room’s history…")
            else:
                if arg == "latest":
                    view.after, view.older = "", None
                self.sync()
            return
        if not view.older:
            self.term.say("No earlier page is available here." if view.history_gap else "No earlier page remains.")
            return
        try:
            page = await self.gateway.call("GET", wire.history_path(view.chat, cursor=view.older, older=True))
            if self.view is not view or self.ws is not ws:
                return
            if self.profile != str(page.get("profile_scope") or ""):
                raise wire.WrongProfile("The data profile has changed. Reopen the terminal.")
            self.apply_history(view, page, newest=False, earlier=True)
        except wire.WireError as exc:
            self.term.say(f"Earlier history could not be read: {one(exc)}", "system")
            if exc.status == 409 and self.ws is ws and self.view is view:
                view.after, view.older = "", None
                self.sync()

    async def attach(self, arg: str) -> None:
        from ouroboros.cli import _from_caller

        view, ws = self.view, self.ws
        if not view:
            return
        if arg == "clear":
            view.staged = []
            self.term.say("No files attached to the next message.")
        elif not arg:
            names = ", ".join(one(item["display_name"]) for item in view.staged) or "none"
            self.term.say(f"Files for the next message: {names}. /attach <file> adds one; /attach clear removes them.")
        elif not self.ready:
            self.term.say("Room is not connected. No file uploaded.")
        else:
            if arg[0] in "\"'":
                parts = shlex.split(arg)
                if len(parts) != 1:
                    raise wire.WireError("Give one path to /attach.")
                arg = parts[0]
            path = Path(_from_caller(os.path.expanduser(arg), "/attach"))
            if not path.is_file():
                raise wire.WireError("Give a regular file to /attach.")
            item = await self.gateway.upload(path)
            if self.panic_task or self.view is not view or self.ws is not ws:
                self.term.say("Upload was recorded, but the connection changed. Nothing was attached.")
                return
            view.staged.append(item)
            self.term.say(f"{one(item['display_name'])} is attached to your next message.")
            self.term.refresh()

    async def again(self, _arg: str) -> None:
        view, ws = self.view, self.ws
        if not self.ready or self.panic_task or not view:
            self.term.say("No retry: the room connection is not confirmed.")
            return
        choices = [(clip(item.frame["content"], 60) or "Message with files", item) for item in view.sends.values()
                   if item.state == "unknown"]
        if not choices:
            self.term.say("No unconfirmed send to retry in this room.")
            return
        item = await self.pick("Resend one unconfirmed message, with its original address and ID?", choices)
        if (item is not None and item.state == "unknown" and self.ready and self.view is view and self.ws is ws
                and not self.panic_task):
            self.transmit(item)

    def questions(self, view: RoomView, state: dict) -> dict[tuple[str, str], dict]:
        ids = {} if state.get("current_questions_complete") is True else view.questions.copy()
        turn = wire.mapping(wire.mapping(state.get("rooms")).get(str(view.chat))).get("turn")
        refs = [row for row in wire.rows(turn) if row.get("kind") in {"question", "open_question"}
                and row.get("code") != "delivery_unknown"]
        refs += [row for row in wire.rows(state.get("current_questions")) if wire.visible(row, view.chat)
                 or wire.chat_id(row.get("project_chat_id")) == view.chat]
        for row in refs:
            if key := _quiz_key(row):
                old = view.questions.get(key, {})
                ids[key] = {**old, **row, "state": row.get("quiz_state", old.get("state", "open"))}
        return {key: row for key, row in ids.items() if not row.get("secret_request")
                and row.get("state", "open") in wire.ANSWERABLE
                and view.questions.get(key, {}).get("state", "open") in wire.ANSWERABLE}

    async def _question_detail(self, view: RoomView, key: tuple[str, str], ref: dict) -> dict:
        task, quiz = key
        detail = await self.gateway.call("GET", wire.task_path(task))
        home = wire.mapping(wire.mapping(detail.get("question_rooms")).get(quiz))
        block = wire.mapping(wire.mapping(detail.get("owner_quiz")).get(quiz))
        room = (wire.chat_id(home.get("chat_id")), str(home.get("project_id") or ""))
        mirror = (wire.chat_id(ref.get("project_chat_id")), ref.get("project_id"))
        visible = (room == (view.chat, view.room.project_id)
                   or (view.chat == MAIN_CHAT_ID and ref.get("system_type") == "project_question_pointer" and room == mirror)
                   or (view.room.project_id and room == (MAIN_CHAT_ID, "")
                       and view.room.project_id in (home.get("also_project_ids") or ())))
        if (detail.get("task_id") != task or home.get("state") != "known" or block.get("quiz_id") != quiz
                or not visible):
            raise wire.WireError("The question is no longer confirmed in this room. Open its card in the app.")
        return {**block, "task_id": task, "options": wire.option_rows(block)}

    def answer_target(self) -> tuple:
        if self.ready and (view := self.view):
            keys = self.questions(view, self.state) or view.answers
            if len(keys) == 1 and (quiz := view.questions.get(key := next(iter(keys)))):
                return key, self.term.quiz_form(quiz)
        return ()

    async def answer(self, arg: str, target: tuple | None = None) -> None:
        view, ws = self.view, self.ws
        if not view or not self.ready:
            return
        state = await self.read_state()
        if not state or not self.same(view, ws):
            return
        options = self.questions(view, state)
        # An answer that was saved but not delivered can disappear from the open-question list.
        # Never select that debt in place of a currently answerable question.
        recovering = not options
        if recovering:
            options = {key: view.questions.get(key, {}) for key in view.answers}
        if not options:
            self.term.say("No answerable question found in this room. For a secret, use /secret.")
            return
        choices = [(clip(row.get("question") or f"Question {key[1]}", 65), key) for key, row in options.items()]
        title = "Which question's answer should be checked?" if recovering else "Which question?"
        key = choices[0][1] if len(choices) == 1 else await self.pick(title, choices)
        if not key or not self.same(view, ws):
            return
        quiz = await self._question_detail(view, key, options[key])
        if not self.same(view, ws):
            return
        if quiz.get("secret_request"):
            await self.secret("")
            return
        self.observe_question(view, quiz, show=False)
        retry = view.answers.get(key)
        qstate = view.questions[key]["state"]
        if qstate not in wire.ANSWERABLE and not self.recoverable_answer(quiz, retry):
            self.term.say(f"This question is {one(qstate)}: {answer_words(view.questions[key])}")
            view.answers.pop(key, None)
            return
        self.term.show_question(quiz, self.gateway.base_url)
        known = target == (key, self.term.quiz_form(quiz))
        if arg and not known:
            self.term.say("This draft is not bound to the question shown here. Choose an answer below.")
        words = (arg if known else "") or (await self.term.ask("Option number or your own words: ") or "").strip()
        if not words or not self.same(view, ws):
            return
        fields = answer_input(words, quiz)
        if retry and fields != {k: v for k, v in retry.items() if k in {"option_index", "comment"}}:
            self.term.say("This question has an unconfirmed answer. Retry the original answer or check the card in the app.")
            return
        view.answers[key] = retry or {"decision_id": f"quiz:{key[0]}:{key[1]}", "request_id": _id(), **fields}
        await self.post_answer(view, key, quiz)

    @staticmethod
    def recoverable_answer(quiz: dict, retry: dict | None) -> bool:
        delivery = wire.mapping(quiz.get("question_delivery"))
        return bool(retry and quiz.get("state") == "answered" and
                    quiz.get("request_id", retry["request_id"]) == retry["request_id"] and
                    delivery.get("state") != "delivered" and delivery.get("dismissed") is not True and
                    delivery.get("reason_code") != "late_answer_delivery_unknown")

    async def post_answer(self, view: RoomView, key: tuple[str, str], quiz: dict) -> None:
        body = view.answers[key]
        try:
            answer = await self.gateway.call("POST", "/api/decisions", body)
            if (answer.get("ok") is True and answer.get("state") == "answered"
                    and answer.get("decision_id", body["decision_id"]) == body["decision_id"]):
                self.record_answer(view, key, {**quiz, **answer})
                delivery = wire.mapping(answer.get("question_delivery"))
                note = ("; forwarded to the room" if answer.get("forwarded") is True else
                        "; delivery is not confirmed" if answer.get("forwarded") is False or delivery.get("state") == "owed"
                        else "")
                self.term.say(f"Answer recorded{note}: {answer_words({**quiz, **answer})}")
            else:
                self.term.say("The server did not confirm that it recorded this answer.", "system")
        except wire.WireError as exc:
            reason = exc.payload.get("reason_code")
            if exc.status == 409 and exc.payload.get("state") in {"answered", "closed", "superseded"}:
                self.record_answer(view, key, {**quiz, **exc.payload})
                self.term.say(f"Already {exc.payload['state']}: {answer_words({**quiz, **exc.payload})}")
            elif reason in {"quiz_history_write_failed", "mailbox_write_failed", "late_answer_not_delivered", "quiz_delivery_failed"}:
                self.term.say("Answer recorded; delivery remains pending. Use the same /answer to check it once more.")
            elif exc.status >= 500 or not exc.status:
                self.term.say(f"Answer not confirmed: {one(exc)}. Use the same /answer to retry its request.", "system")
            else:
                self.term.say(f"Answer refused: {one(exc)}", "system")
                view.answers.pop(key, None)
        except Exception:
            self.term.say("The reply was lost. Use the same /answer to retry its request.", "system")
        self.refresh_state()

    def record_answer(self, view: RoomView, key: tuple[str, str], outcome: dict) -> None:
        view.questions[key] = {**view.questions.get(key, {}), **outcome}
        view.answers.pop(key, None)

    async def secret(self, _arg: str) -> None:
        title = one(self.view.room.title) if self.view else "the room"
        self.term.say(f"Open {self.gateway.base_url}/ in a browser or the app, select {title}, and open the secret "
                      "request’s protected form. Do not paste the value in this terminal or in chat.")

    async def reply(self, arg: str) -> None:
        view, ws = self.view, self.ws
        if not view:
            return
        if arg == "off":
            view.reply = None
            self.term.refresh()
            return
        state = await self.read_state()
        works = [(one(w.get("name") or "Running work"), wire.mapping(w.get("episode")).get("task_id"))
                 for w in self.works(state) if wire.mapping(w.get("episode")).get("live") is True]
        names = [name for name, _ in works]
        candidates = [(work_label(name, task, names), task) for name, task in works if isinstance(task, str) and task]
        items = [(label, (task, label)) for label, task in candidates]
        if not items:
            self.term.say("No running work is confirmed in this room.")
            return
        picked = items[0][1] if len(items) == 1 else await self.pick("Reply to which work?", items)
        if picked and self.same(view, ws):
            task, name = picked
            view.reply = (f"task:{task}", name)
            self.term.say(f"Your next message replies to {name}. Esc cancels.")

    async def actions(self, _arg: str) -> None:
        view, ws = self.view, self.ws
        state = await self.read_state(report=False)
        items = []
        if view and self.same(view, ws):
            works = self.works(state)
            names = [one(w.get("name") or "Current work") for w in works]
            for work in works:
                for action in wire.work_controls(work):
                    control = wire.Control.from_work(work, action)
                    extra = f" ({control.target})" if control.target != control.episode else ""
                    target = work_label(one(control.label), control.episode or control.target, names)
                    items.append((f"{wire.CONTROL_LABELS[control.action]}: {target}{extra}", (control, target)))
            if self.questions(view, state) or view.answers:
                items.append(("Answer a question", self.answer))
            if any(wire.mapping(work.get("episode")).get("live") is True for work in self.works(state)):
                items.append(("Reply to a running work", self.reply))
        items += [("Switch rooms", self._room), ("Enter a secret in the app", self.secret),
                  ("Panic: stop everything now", "/panic"), ("Leave the terminal", "/exit")]
        action = await self.pick("Actions" if state else "Actions · current work unavailable", items)
        if isinstance(action, str):
            self.special(action)
        elif isinstance(action, tuple) and view:
            await self.control(view, ws, *action)
        elif action:
            await action("")

    def same(self, view: RoomView, ws: Any) -> bool:
        return self.view is view and self.ws is ws and self.ready and not self.panic_task

    async def control(self, view: RoomView, ws: Any, choice: wire.Control, name: str) -> None:
        label = wire.CONTROL_LABELS[choice.action]
        if choice.action in {"stop", "stop_earlier", "wrap_up", "close"}:
            answer = await self.term.ask(f"{label}: {name}? [y/N] ")
            if (answer or "").strip().casefold() not in {"y", "yes"}:
                return
        state = await self.read_state()
        offered = [wire.Control.from_work(work, option) for work in self.works(state)
                   for option in wire.work_controls(work)]
        if not self.same(view, ws) or choice not in offered:
            self.term.say("This exact action is no longer confirmed. Open Actions again.", "system")
            return
        path, body = choice.request(_id())
        try:
            receipt = await self.gateway.call("POST", path, body)
        except wire.WireError as exc:
            unknown = not exc.status or (exc.status >= 500 and exc.payload.get("resume_refused") is not True)
            self.term.say(f"{label}: {name} — {'outcome unconfirmed' if unknown else 'not accepted'}: {one(exc)}",
                          "system")
        except Exception as exc:
            self.term.say(f"{label}: {name} — outcome unconfirmed: {one(exc)}", "system")
        else:
            outcome = ("requested; still stopping" if receipt.get("cancel_state") == "pending" else
                       "recorded; still pausing" if receipt.get("latch_pending") is True else
                       "held; work has not started" if receipt.get("held") is True else
                       "result kept" if receipt.get("reason_code") == "result_kept" else
                       "accepted" if receipt.get("ok") is True or receipt.get("status") in ("ok", "cancelled") else
                       "outcome unconfirmed")
            self.term.say(f"{label}: {name} — {outcome}.")
        self.refresh_state()
