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
import sys
import time
import uuid
from typing import Any, Awaitable
from urllib.parse import urlencode

from ouroboros import cli_interactive_wire as wire
from ouroboros import cli_questions, cli_receipts, cli_rooms
from ouroboros.cli_attachments import Attachments
from ouroboros.cli_interactive_view import (
    RestoreDraft,
    Terminal,
    clip,
    one,
    pick_index,
    room_toolbar,
    safe,
    work_label,
)
from ouroboros.cli_receipts import Send
from ouroboros.cli_rooms import Room
from ouroboros.cli_work_controls import WorkActions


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
        url, local, start_at = cli_rooms.session_endpoint(args)
        gateway = wire.Gateway(url, local)
        folder = cli._caller_folder() if gateway.local else ""
        if start_at is None:
            return asyncio.run(_session(gateway, folder))
        return asyncio.run(_session(gateway, folder, start_at=start_at))
    except KeyboardInterrupt:
        return 130
    except (cli.CLIError, wire.WireError, ValueError, OSError) as exc:
        print(safe(f"Could not open the terminal session: {exc}"), file=sys.stderr)
        return 2


async def _session(gateway: wire.Gateway, folder: str, *, start_at: str | None = None) -> int:
    async with gateway:
        return await Session(gateway, folder, start_at=start_at).run()


def _id() -> str:
    return f"terminal-{uuid.uuid4().hex}"


@dataclasses.dataclass
class RoomView:
    room: Room
    seen: set[tuple] = dataclasses.field(default_factory=set)
    questions: dict[tuple[str, str], dict] = dataclasses.field(default_factory=dict)
    answers: dict[tuple[str, str], cli_questions.PendingAnswer] = dataclasses.field(default_factory=dict)
    answer_drafts: list[cli_questions.Draft] = dataclasses.field(default_factory=list)
    sends: dict[str, Send] = dataclasses.field(default_factory=dict)
    unconfirmed: dict[str, None] = dataclasses.field(default_factory=dict)
    probes: dict[str, int] = dataclasses.field(default_factory=dict)  # heartbeat reads still owed on this socket
    routing_receipts: cli_receipts.RoutingReceipts = dataclasses.field(default_factory=cli_receipts.RoutingReceipts)
    staged: list[dict] = dataclasses.field(default_factory=list)
    reply: tuple[str, str] | None = None
    older: str | None = None  # no starting page yet; "" means this chain is exhausted
    after: str = ""
    history_gap: bool = False
    history_owed: bool = False

    @property
    def chat(self) -> int:
        return self.room.chat_id


class Session:
    state_owed, bindings_revision = False, ""
    state_read, state_applied = 0, 0

    def __init__(self, gateway: wire.Gateway, folder: str, *, start_at: str | None = None):
        self.gateway = gateway
        self.folder = folder
        self.start_at = start_at  # None: no launch to resolve; '': implicit; otherwise the owner's fixed URL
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
        self.work_actions = WorkActions(_id)
        self.attachments = Attachments()

    async def run(self) -> int:
        self.net_task = asyncio.create_task(self.network())
        self.start_modal(self.choose_room(first=True))
        try:
            await self.term.run()
        finally:
            ordinary = [task for task in [self.modal, *self.writes] if task]
            for task in ordinary:
                task.cancel()  # stop ordinary effects, but keep the socket for Panic and upload cleanup
            # Retain the emergency door's single attempt through terminal detach. Its wait is bounded.
            if self.panic_task is not None:
                await self.panic_task
            await self.attachments.close(self)
            jobs = [task for task in (self.net_task, self.sync_task, self.state_task) if task]
            for task in jobs:
                task.cancel()
            await asyncio.gather(*jobs, *ordinary, return_exceptions=True)
        states = [item.state for room in self.rooms.values() for item in room.sends.values()]
        unsent = states.count("queued") + states.count("draft")
        unconfirmed = sum(state in {"unknown", "sending", "retired"} for state in states)
        if unsent:
            self.term.say(f"{unsent} message(s) never sent. The terminal did not save them.")
        if unconfirmed:
            self.term.say(f"{unconfirmed} send(s) not confirmed as saved. Check room history; nothing is sent again.")
        if self.gateway.unconfirmed_writes:
            self.term.say("A terminal action's outcome is unconfirmed. Check the app before repeating it.", "system")
        if not self.exit_code:
            continuing = self.baseline and not (self.panic_task or unsent or unconfirmed or self.gateway.unconfirmed_writes)
            self.term.say("Left the terminal. Work goes on." if continuing else "Left the terminal.")
        return self.exit_code

    async def setup_hint(self) -> bool:
        try:
            setup = await self.gateway.call("GET", "/api/onboarding/bootstrap")
        except wire.WireError as exc:
            if exc.status in (401, 403):
                self.outage = "Onboarding access refused"
                self.term.say(f"Could not read setup at {self.gateway.base_url}. "
                              "To sign in, continue in the app or browser. /panic and /exit are available.", "system")
                return False
            return True  # a transient setup-read error does not prove dialogue will stay closed
        if setup.get("ready") is False:
            self.term.say(f"Set up model access at {self.gateway.base_url}/onboarding. For a browserless host, see "
                          "'First Run Without the Wizard' in docs/DEPLOYMENT.md.", "system")
        return True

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
                self.attachments.on_panic(self)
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
            saved = (await self.gateway.panic(ws, installation=True) if self.start_at == ""
                     else await self.gateway.panic(ws))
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
            place = await wire.detachable_io(cli_rooms.place, self.gateway, self.folder)
        else:
            place = cli_rooms.Placement(note="Talk where?", options=(cli_rooms.Option("Main", room=Room()),
                                                                     cli_rooms.PICK_OPTION))
        room = await cli_rooms.choose(self.gateway, place, self.term.ask, self.term.say)
        if self.term.ending or self.panic_task:
            return
        if room is None:
            if first and not self.term.has_draft():
                self.term.finish()
            elif first:
                self.term.say("Draft kept. Use /room to choose where to send it.")
        else:
            self.open(room)

    def open(self, room: Room) -> None:
        if self.ready and self.view is not None and room == self.view.room:
            return
        if self.view is not None and self.view.chat != room.chat_id:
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

    def submit(self, text: str, target: tuple | None, restore: RestoreDraft | None = None) -> None:
        if self.panic_task:
            self.term.say("Panic was attempted. /exit leaves this session.", "system")
            return
        parts = text.split(maxsplit=1)
        word = parts[0].casefold() if parts else ""
        arg = parts[1] if len(parts) > 1 else ""
        actions = {"/room": self._room, "/history": self.history,
                   "/secret": self.secret, "/again": self.again, "/reply": self.reply, "/actions": self.actions}
        busy = self.modal is not None and not self.modal.done()
        if word == "/help":
            self.term.show_help()
        elif word == "/attach" and arg.strip() == "clear" and (not busy or self.attachments.loading):
            self.attachments.clear(self)
        elif busy:
            self.term.keep(text)
            self.term.say("Draft kept. Finish the current action first.", "system")
        elif word == "/answer":
            draft = cli_questions.Draft(text, target) if arg.strip() else None
            self.start_modal(cli_questions.answer(self, arg.strip(), draft, restore, _id()))
        elif word == "/attach":
            self.start_modal(self.attachments.command(self, arg.strip()))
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

    def _pin_start(self, address: str) -> None:
        if self.start_at and cli_rooms.endpoint(self.start_at).port != cli_rooms.endpoint(address).port:
            raise wire.WrongProfile(f"This installation is at {address}, not the named address. "
                                   "Reopen using that address or omit the URL override.")
        self.gateway.base_url = self.start_at or address
        self.start_at = None

    async def wait_dialogue(self) -> bool:
        """Boot owns no editor and nothing is queued for it. An address can carry Panic before chat opens."""
        process, deadline, setup = None, None, None
        starting = self.start_at is not None
        last_phase = None
        if starting:
            # Another client (or the app) may have published the binding since entry. Never open it twice.
            current = await wire.detachable_io(cli_rooms.installed_url)
            if self.term.ending or self.panic_task:
                return False
            if current:
                self._pin_start(current)
            elif os.environ.get("OUROBOROS_PACKAGED_CLI") == "1":
                from ouroboros import packaged_cli

                self.term.say("Opening the Ouroboros app; its window appears while this terminal connects.")
                deadline = packaged_cli.start_for_interactive()
            else:
                from ouroboros import cli

                self.term.say("Starting the local Ouroboros server.")
                process = cli._start_local_server(self.gateway.base_url)
        try:
            while not self.term.ending and not self.panic_task:
                if setup is not None and setup.done() and not setup.result():
                    return False
                if process is not None and (code := process.poll()) is not None:
                    raise wire.WireError(f"The source server exited with code {code} before dialogue opened.")
                if deadline is not None and time.monotonic() >= deadline:
                    raise wire.WireError("The app did not open dialogue in time. Check the app and reopen the terminal.")
                if self.start_at is not None:
                    current = await wire.detachable_io(cli_rooms.installed_url)
                    if not current:
                        await asyncio.sleep(0.5)
                        continue
                    if self.term.ending or self.panic_task:
                        return False
                    self._pin_start(current)
                try:
                    health = await self.gateway.call("GET", "/api/health")
                except wire.WrongProfile:
                    raise
                except wire.WireError as exc:
                    # The main binding is published before the listener accepts connections. A verified local
                    # process still opening its socket is not a missing binding, even when it predated this terminal.
                    opening = self.gateway.local and not isinstance(exc, wire.Unbound)
                    if exc.status or not (starting or opening or self.first_connection.is_set() or last_phase is not None):
                        raise
                else:
                    if self.term.ending or self.panic_task:
                        return False
                    wire.assert_health(health)
                    boot = wire.mapping(health.get("boot"))
                    if boot.get("dialogue_ready") is not False:
                        return True  # older gateways did not report this field
                    if (phase := str(boot.get("phase") or "")) != last_phase:
                        self.term.say("Dialogue is not ready yet. /panic and /exit are available.", "system")
                        last_phase = phase
                    if phase == "ready" and setup is None:
                        deadline = None  # boot finished; opening dialogue can now require the owner's setup
                        setup = asyncio.create_task(self.setup_hint())
                await asyncio.sleep(0.5)
        finally:
            if setup is not None:
                setup.cancel()
                await asyncio.gather(setup, return_exceptions=True)
        return False

    async def network(self) -> None:
        from websockets.exceptions import InvalidStatus

        delay = 0.7
        while not self.term.ending and not self.panic_task:
            try:
                if not await self.wait_dialogue():
                    return
            except Exception as exc:
                if not self.panic_task:
                    self.term.say(f"Could not connect to {self.gateway.base_url}: {one(exc)}", "system")
                    if not self.first_connection.is_set():
                        if not isinstance(exc, wire.WrongProfile):
                            self.term.say("Open the app, or run `ouroboros interactive --start` on the host computer.")
                        self.exit_code = 2
                        self.term.finish()
                    else:
                        self.outage = "Reopen the terminal"
                        self.term.refresh()
                return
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
                self.ws, self.online, self.ready = None, False, False
                self.state = {}
                self.during_read, self.read_gap = [], False
                for task in (self.sync_task, self.state_task):
                    if task and not task.done():
                        task.cancel()
                for room in self.rooms.values():
                    room.probes.clear()
                self.term.refresh()
            if self.panic_task:
                self.panic_ack.set()  # no further receipt can arrive on the attempted connection
                return
            await asyncio.sleep(delay)
            delay = min(2 * delay, 12)

    def sync(self, *, quiet: bool = False, announce: bool = True, latest: bool = False) -> None:
        view, ws = self.view, self.ws
        if self.panic_task or ws is None or view is None:
            return
        if self.sync_task and not self.sync_task.done():
            if quiet and not latest:
                return
            self.sync_task.cancel()
        view.history_owed = False  # a new Telegram arrival during this read asks for one more page
        self.sync_task = asyncio.create_task(self.sync_view(view, ws, quiet=quiet, announce=announce, latest=latest))
        self.sync_task.add_done_callback(self.history_followup)

    def history_followup(self, settled: asyncio.Task) -> None:
        if settled is self.sync_task and self.ready and self.view and self.view.history_owed:
            self.sync(quiet=True)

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

    async def check_project(self, selected: Room) -> tuple[Room, str]:
        project = await self.gateway.call("GET", "/api/projects?" + urlencode({"id": selected.project_id}))
        rows = wire.rows(project.get("projects"))
        if (len(rows) != 1 or rows[0].get("id") != selected.project_id or rows[0].get("chat_id") != selected.chat_id
                or rows[0].get("lifecycle", "active") != "active" or rows[0].get("closed")
                or not isinstance(rows[0].get("working_dir"), str)):
            raise wire.WireError("The selected Project and folder could not be confirmed.")
        room = cli_rooms.room_of(rows[0])
        if (room.root != selected.root or (selected.routing_generation is not None
                                           and room.routing_generation != selected.routing_generation)):
            raise wire.WireError("The Project's working folder changed.")
        return room, str(project.get("profile_scope") or "")

    async def sync_view(self, view: RoomView, ws: Any, *, quiet: bool, announce: bool, latest: bool) -> None:
        try:
            room, project_scope = (await self.check_project(view.room) if view.room.project_id and not quiet
                                   else (view.room, self.profile))
            page, newest, reset = await self.catch_up(view, "" if latest else view.after,
                                                     reason="refresh" if quiet else "reconnect")
            if self.view is not view or self.ws is not ws:
                return
            await self._match_profile(page)
            if room.project_id and project_scope != self.profile:
                raise wire.WrongProfile("The Project list and chat history belong to different data profiles.")
            if self.view is not view or self.ws is not ws:
                return
            reconnected = self.baseline and not self.online
            if latest and isinstance(page.get("messages"), list):
                view.older = None
            self.apply_history(view, page, newest, reset=reset, reconnected=reconnected)
            if not quiet:
                view.room = room
                self.online, self.baseline, self.outage = True, True, ""
                self.ready = self.panic_task is None
            self.apply_buffered_frames(view)
            self.refresh_state()
            if reconnected and view.unconfirmed:
                self.term.say("Send not confirmed as saved. Check /again; nothing was resent.", "system")
            if not quiet and (announce or reconnected):
                self.term.say(f"{'Reconnected to' if reconnected else 'Connected to'} {self.gateway.base_url} · {one(view.room.title)}.")
        except wire.WrongProfile as exc:
            self.outage = "Reopen the terminal"
            self.ready = False
            self.term.say(one(exc), "system")
            if self.net_task is not None:
                self.net_task.cancel()
            self.term.refresh()
        except Exception as exc:
            if quiet:
                if self.view is not view or self.ws is not ws:
                    return
                # Display the gap, not a connection failure; a failed read never authorizes a replay.
                view.history_gap = True
                self.apply_buffered_frames(view)
                self.term.refresh()
                return
            self.outage = "Room not ready"
            self.ready = False
            self.term.say(f"Room could not be synchronized: {one(exc).rstrip('.')}. "
                          "Use /history latest to retry or /room to choose again.", "system")
            self.term.refresh()

    def apply_buffered_frames(self, view: RoomView) -> None:
        if self.read_gap:
            view.history_gap = True
            self.term.say("Some live updates were missed during the read. /history can read the saved messages.", "system")
        frames, self.during_read, self.read_gap = self.during_read, [], False
        for frame in frames:
            self.frame(view, frame)

    async def catch_up(self, view: RoomView, after: str, *, reason: str) -> tuple[dict, bool, bool]:
        reset = False
        if after:
            try:
                return await self.gateway.call("GET", wire.history_path(view.chat, cursor=after,
                                                                         reason=reason)), False, False
            except wire.WireError as exc:
                if exc.status != 409:
                    raise
                reset = True
        return await self.gateway.call("GET", wire.history_path(view.chat, reason=reason)), True, reset

    def apply_history(self, view: RoomView, page: dict, newest: bool, *, earlier: bool = False,
                      reset: bool = False, reconnected: bool = False) -> None:
        if not isinstance(page.get("messages"), list):
            raise wire.WireError("The server did not return a history page.")
        rows = wire.rows(page["messages"])
        disjoint = bool(newest and view.seen and rows and not any(self.seen(view, row) for row in rows))
        if earlier or (newest and (view.older is None or reset or (reconnected and disjoint))):
            view.older = str(page.get("next_cursor") or "") if page.get("has_more") else ""
        if earlier:
            self.term.say("\nEarlier messages")
        else:
            if reset or (disjoint and reconnected):
                self.term.say("The earlier history window changed. /history starts from this page.", "system")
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
            if self.ready:
                self.refresh_state()
                if self.view and self.view.probes and not (self.sync_task and not self.sync_task.done()):
                    # An exact echo may still reconcile at any time; missing receipts buy only two reads.
                    self.view.probes = {key: tries - 1 for key, tries in self.view.probes.items() if tries > 1}
                    self.sync(quiet=True)
        elif kind == "projects_changed" and self.view is not None and frame.get("project_id") == self.view.room.project_id:
            self.ready = False
            self.sync(announce=False)
        elif self.view and wire.history_wakeup(frame, self.view.chat) and not wire.visible(frame, self.view.chat):
            self.view.history_owed = True
            if self.ready:
                self.sync(quiet=True)
        elif self.view is not None and self.ready and not (self.sync_task and not self.sync_task.done()):
            self.frame(self.view, frame)
        elif kind in wire.STORED or kind in ("quiz_state", "message_annotation"):
            if len(self.during_read) < 256:
                self.during_read.append(frame)
            else:
                self.read_gap = True

    def frame(self, view: RoomView, frame: dict) -> None:
        kind = frame.get("type")
        if kind == "quiz_state":
            if cli_questions.frame(self, view, frame) or wire.visible(frame, view.chat):
                self.refresh_state()
            return
        if kind == "message_annotation":
            lines = view.routing_receipts.live(view.chat, frame)
            for line in lines:
                self.term.say(line, "system")
            if lines or wire.visible(frame, view.chat):
                self.refresh_state()
            return
        if not wire.visible(frame, view.chat):
            return
        if kind in ("task_named", "conversation_finished", "typing"):
            self.refresh_state()
        elif kind in wire.STORED:
            self.show(view, wire.as_history(frame))
            if (kind == "quiz" or frame.get("task_terminal_status") or frame.get("task_event") == "task_done"
                    or (frame.get("system_type") != "initialization_notice" and not self.works())):
                self.refresh_state()

    def seen(self, view: RoomView, row: dict) -> bool:
        return any(key in view.seen for key in wire.row_keys(row, view.chat))

    def show(self, view: RoomView, row: dict, *, earlier: bool = False) -> None:
        cmid = row.get("client_message_id")
        item = view.sends.get(cmid) if isinstance(cmid, str) else None
        if (item and row.get("role") == "system" and row.get("system_type") == "initialization_notice"
                and wire.chat_id(row.get("chat_id")) == view.chat):
            if item.notice(row):
                view.probes.pop(cmid, None)
            self.term.refresh()
        mine = cli_receipts.local_echo(row, view.chat, item)
        if mine:
            self.receipt(view, cmid, row, earlier=earlier)
        seen = self.seen(view, row)
        view.seen.update(wire.row_keys(row, view.chat))
        self._show_row(view, row, cmid=cmid if mine else None, seen=seen, earlier=earlier)
        for line in view.routing_receipts.observe(row, under_row=not seen and not mine):
            self.term.say(line, "system")

    def _show_row(self, view: RoomView, row: dict, *, cmid: str | None, seen: bool, earlier: bool) -> None:
        quiz = wire.question(row)
        if row.get("system_type") in {"quiz_answer", "quiz_closed", "task_evidence", "task_model_wait"}:
            if quiz and not earlier:
                self.observe_question(view, quiz, show=False)
            return
        if quiz:
            self.observe_question(view, quiz, show=not seen, earlier=earlier)
            return
        if seen or row.get("reasoning") or row.get("suppress_bubble"):
            return
        if row.get("lifecycle_virtual") or row.get("summary_kind") == "historical_terminal" or row.get("schedule_report_only"):
            return
        if row.get("role") == "user" and cmid in view.sends:
            return
        self.term.show_message(row, self.gateway.base_url)

    def observe_question(self, view: RoomView, quiz: dict, *, show: bool, earlier: bool = False) -> None:
        cli_questions.observe(self, view, quiz, show=show, earlier=earlier)

    def receipt(self, view: RoomView, cmid: str, row: dict, *, earlier: bool) -> None:
        item = view.sends[cmid]
        if item.accept(row, earlier=earlier):
            view.unconfirmed.pop(cmid, None)
            if item.state != "pending":
                view.probes.pop(cmid, None)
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
        item = view.sends[cmid] = Send(frame, view.room, view.reply)
        view.staged, view.reply = [], None
        self.transmit(view, item)

    def restore_send(self, view: RoomView, item: Send) -> bool:
        if self.term.has_draft() or view.staged or view.reply:
            return False  # do not replace a newer draft, file selection or Reply
        self.term.keep(item.frame["content"])
        view.staged, view.reply = wire.rows(item.frame.get("attachments")), item.reply
        cmid = item.frame["client_message_id"]
        view.unconfirmed.pop(cmid, None)
        view.sends.pop(cmid, None)
        return True

    def transmit(self, view: RoomView, item: Send) -> None:
        from websockets.exceptions import ConnectionClosed

        ws = self.ws
        cmid = item.frame["client_message_id"]

        def unsent(reason: str) -> None:
            if item.state == "queued":
                item.state, item.note = "draft", "Draft kept · /again"
                view.unconfirmed[cmid] = None
                restored = self.view is view and (not self.modal or self.modal.done()) and self.restore_send(view, item)
                self.term.say(f"Nothing sent. {reason} " + ("Draft kept." if restored else "Draft kept in /again."), "system")
            else:
                self.term.say(f"No retry sent. {reason} The original save is unconfirmed.", "system")

        async def write() -> None:
            async with self.send_lock:  # WS ingress observes keyboard submit order; Panic takes no such lock
                if self.panic_task or self.term.ending or item.state not in {"queued", "unknown", "refused"}:
                    return
                selected = view.room
                try:
                    if item.room.root != selected.root or item.room.routing_generation != selected.routing_generation:
                        raise wire.WireError("This message was for a different Project folder.")
                    if not self.same(view, ws):
                        raise wire.WireError("The room connection changed.")
                    if selected.project_id:
                        _, profile = await self.check_project(selected)
                        if profile != self.profile:
                            raise wire.WrongProfile("The Project could not be confirmed on this connection.")
                except (ValueError, wire.WireError) as exc:
                    reason = one(exc)
                    if self.same(view, ws) and selected == item.room:
                        self.ready, self.outage = False, "Room not ready"
                        reason = reason.rstrip(".") + ". Use /room to check the folder."
                    unsent(reason)
                    return
                async def send_frame() -> None:
                    if not self.same(view, ws) or view.room != selected or self.term.ending:
                        if not self.panic_task:
                            unsent("The selected room changed.")
                        return
                    if item.state not in {"queued", "unknown", "refused"}:  # receipt could arrive during the check
                        return
                    if item.state == "queued":
                        count = self.attachments.begin_send(item.frame)
                        self.term.say("\nYou: " + item.frame["content"] + (f" [{count} file(s)]" if count else ""), "owner")
                    item.start()
                    view.unconfirmed[cmid] = None
                    await ws.send(json.dumps(item.frame))

                try:
                    await asyncio.wait_for(send_frame(), 8)
                except (ConnectionClosed, OSError, asyncio.TimeoutError, RuntimeError):
                    pass  # the frame may have left; only its receipt or explicit retry can settle it
                if item.state == "sending":
                    item.state, item.note = "unknown", "Save unconfirmed"
                if self.ws is ws and item.state in {"unknown", "pending"}:
                    view.probes[cmid] = 2
                self.term.refresh()

        task = asyncio.create_task(write())
        self.writes.add(task)
        task.add_done_callback(self.writes.discard)
        self.term.refresh()

    def refresh_state(self) -> None:
        if not self.online:
            return
        self.state_owed = True
        if not self.state_task or self.state_task.done():
            self.state_task = asyncio.create_task(self.read_owed_state())

    async def read_owed_state(self) -> None:
        while self.online and not self.panic_task and self.state_owed:
            self.state_owed = False
            await self.read_state(report=False)

    async def read_state(self, *, report: bool = True) -> dict:
        ws, view = self.ws, self.view
        self.state_read += 1
        read = self.state_read

        def current() -> bool:
            return (self.online and self.view is view and self.ws is ws
                    and not self.panic_task and not self.term.ending)

        try:
            if not current():
                raise wire.WireError("The server connection is not confirmed.")
            path = "/api/state"
            if self.bindings_revision:
                path += "?" + urlencode({"bindings_since": self.bindings_revision})
            state = await self.gateway.call("GET", path)
            if not current() or not isinstance(state.get("works"), list):
                raise wire.WireError("The state could not be confirmed on this connection.")
        except Exception as exc:
            state, error = {}, one(exc)
        else:
            error = ""
        if current():
            if read < self.state_applied:  # a heartbeat can overtake an explicit read; never roll it back
                if self.state:
                    return self.state
                error = "A newer read could not confirm the state."
            else:
                self.state_applied, self.state = read, state
                if state:
                    token = state.get("task_bindings_revision")
                    self.bindings_revision = token if isinstance(token, str) else ""
                self.term.refresh()
        if report and error:
            self.term.say(f"Could not confirm current work: {error}", "system")
        return state if not error else {}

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
        attention = ("Question" if self.questions(view, self.state) else "Answer owed" if view.answers
                     else "Your turn" if room.get("turn") else "")
        latest = next(reversed(view.sends.values()), None)
        activity = activity if self.ready else connection
        if view.unconfirmed:
            return room_toolbar(width, one(view.room.title), view.reply[1] if view.reply else "",
                                f"{len(view.unconfirmed)} save unconfirmed · /again", attention, activity)
        return room_toolbar(width, one(view.room.title), view.reply[1] if view.reply else "",
                            activity, attention, "/actions",
                            "History incomplete" if view.history_gap else "",
                            f"Files: {len(view.staged)}" if view.staged else "",
                            view.routing_receipts.summary(latest) if latest else "")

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
        if arg == "latest":
            if self.ready:
                self.term.say("Reading latest saved messages…")
            self.sync(quiet=self.ready, announce=False, latest=True)
            return
        if not self.online or view.older is None:
            if self.sync_task and not self.sync_task.done():
                self.term.say("Reading this room’s history…")
            else:
                self.sync(quiet=self.ready, announce=False)
            return
        if not view.older:
            self.term.say("No earlier page is available here." if view.history_gap else "No earlier page remains.")
            return
        try:
            cursor = view.older
            page = await self.gateway.call("GET", wire.history_path(view.chat, cursor=cursor, older=True))
            if self.view is not view or self.ws is not ws or view.older != cursor:
                return
            if self.profile != str(page.get("profile_scope") or ""):
                raise wire.WrongProfile("The data profile has changed. Reopen the terminal.")
            self.apply_history(view, page, newest=False, earlier=True)
        except wire.WireError as exc:
            self.term.say(f"Earlier history could not be read: {one(exc)}", "system")
            if exc.status == 409 and self.ws is ws and self.view is view and view.older == cursor:
                self.sync(quiet=self.ready, announce=False, latest=True)

    async def again(self, _arg: str) -> None:
        view, ws = self.view, self.ws
        if self.panic_task or not view:
            self.term.say("No retry: the room connection is not confirmed.")
            return
        choices = [(f"{'Restore draft' if item.state == 'draft' else item.note}: "
                    + (clip(item.frame["content"], 60) or "Message with files"), item)
                   for cmid in view.unconfirmed if (item := view.sends[cmid]).state in {"draft", "unknown", "refused"}]
        if not choices:
            self.term.say("No unconfirmed send to retry in this room.")
            return
        item = await self.pick("Resend one unconfirmed message, with its original address and ID?", choices)
        if item is not None and self.view is view and not self.panic_task:
            if item.state == "draft":
                if self.restore_send(view, item):
                    self.term.say("Draft restored. Review its recipient and send when ready.")
                else:
                    self.term.say("This draft is still kept in /again. Clear the editor, files and Reply first.")
            elif item.state in {"unknown", "refused"}:
                if self.same(view, ws):
                    self.transmit(view, item)
                else:
                    self.term.say("No retry: the room connection is not confirmed.")

    def questions(self, view: RoomView, state: dict) -> dict[tuple[str, str], dict]:
        return cli_questions.questions(view, state)

    def answer_target(self) -> tuple:
        return cli_questions.answer_target(self.view, self.state) if self.ready and self.view else ()

    async def answer(self, arg: str) -> None:
        await cli_questions.answer(self, arg, None, None, _id())

    async def secret(self, _arg: str) -> None:
        await cli_questions.secret(self)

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
            items.extend(self.work_actions.items(works))
            if self.questions(view, state) or view.answers or view.answer_drafts:
                items.append(("Answer a question", self.answer))
            if any(wire.mapping(work.get("episode")).get("live") is True for work in works):
                items.append(("Reply to a running work", self.reply))
        items += [("Switch rooms", self._room), ("Find a protected form", self.secret),
                  ("Panic: stop everything now", "/panic"), ("Leave the terminal", "/exit")]
        action = await self.pick("Actions" if state else "Actions · current work unavailable", items)
        if isinstance(action, str):
            self.special(action)
        elif isinstance(action, tuple) and view:
            await self.work_actions.run(self, view, ws, *action)
        elif action:
            await action("")

    def same(self, view: RoomView, ws: Any) -> bool:
        return self.view is view and self.ws is ws and self.ready and not self.panic_task
