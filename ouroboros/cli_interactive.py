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
from itertools import count
from typing import Any, Awaitable, Callable
from urllib.parse import urlencode

from ouroboros import cli_interactive_wire as wire
from ouroboros import cli_questions, cli_receipts, cli_rooms
from ouroboros.cli_attachments import Attachments
from ouroboros.cli_interactive_view import (
    MEDIA_DELIVERY,
    RestoreDraft,
    Terminal,
    clip,
    one,
    pick_index,
    room_toolbar,
    safe,
)
from ouroboros.cli_receipts import Send
from ouroboros.cli_rooms import Room
from ouroboros.cli_work_controls import WorkActions, reply_items
from ouroboros.owner_commands import read_command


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
    recoveries: dict[str, Send] = dataclasses.field(default_factory=dict)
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
    state_owed = False
    state_read, state_applied = 0, 0
    _RESTART_STATUSES = (502, 503, 504)

    def __init__(self, gateway: wire.Gateway, folder: str, *, start_at: str | None = None):
        self.gateway, self.folder = gateway, folder
        self.start_at = start_at  # None: no launch to resolve; '': implicit; otherwise the owner's fixed URL
        self.rooms: dict[int, RoomView] = {}
        self.view: RoomView | None = None
        self.profile, self.profile_heard = "", asyncio.Event()
        self._disconnect()
        self.first_connection = asyncio.Event()
        self.baseline = False
        self.outage = ""
        self._observation_order = count(1)
        self.during_read: list[tuple[dict, int]] = []
        self.read_gap = False
        self.net_task: asyncio.Task | None = None
        self.sync_task: asyncio.Task | None = None
        self.state_task: asyncio.Task | None = None
        self.bindings_revision = ""  # Last confirmed map revision from a core that ignored view=compact.
        self.modal: asyncio.Task | None = None
        self.older_read: asyncio.Task | None = None
        self.writes: set[asyncio.Task] = set()
        self.send_lock = asyncio.Lock()
        self.panic_task: asyncio.Task | None = None
        self.panic_ack = asyncio.Event()
        self.panic_saved = False
        self.exit_code = 0
        self.term = Terminal(self.status, self.submit, self.escape, self.special, self.answer_target)
        self.work_actions = WorkActions(_id)
        self.attachments = Attachments()

    def next_observation(self) -> int:
        """Order arrivals and read starts within this session, even on the same clock tick."""
        return next(self._observation_order)

    async def run(self) -> int:
        self.net_task = asyncio.create_task(self.network())
        self.start_modal(self.choose_room(first=True))
        try:
            await self.term.run()
        finally:
            # A socket write or even a dispatch receipt says nothing about running work.
            work_live = (self.ready and self.online and not self.state_owed
                         and not (self.state_task and not self.state_task.done())
                         and any(work.get("live") is True for work in self.works()))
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
        notices = cli_receipts.detach_notices(self.rooms.values())
        for line in notices:
            self.term.say(line)
        if self.gateway.unconfirmed_writes:
            self.term.say("A terminal action's outcome is unconfirmed. Check the app before repeating it.", "system")
        if not self.exit_code:
            continuing = work_live and not (self.panic_task or notices or self.gateway.unconfirmed_writes)
            self.term.say("Left the terminal. Work goes on." if continuing else "Left the terminal.")
        return self.exit_code

    def stop_hint(self) -> str:
        if self.gateway.local or self.ws is not None:
            return "/panic and /exit are available."
        return "/exit is available. Use Panic in the app or on the host computer."

    async def setup_hint(self) -> bool:
        try:
            setup = await self.gateway.call("GET", "/api/onboarding/bootstrap")
        except wire.WireError as exc:
            if exc.status in (401, 403):
                self.outage = "Onboarding access refused"
                self.term.say(f"Could not read setup at {self.gateway.base_url}. "
                              f"To sign in, continue in the app or browser. {self.stop_hint()}", "system")
                return False
            return True  # a transient setup-read error does not prove dialogue will stay closed
        if setup.get("ready") is False:
            self.term.say(f"Set up model access at {self.gateway.base_url}/onboarding. For a browserless host, see "
                          "'First Run Without the Wizard' in docs/DEPLOYMENT.md.", "system")
        return True

    def start_modal(self, action: Awaitable[None]) -> None:
        async def run_action() -> None:
            view, ws = self.view, self.ws
            try:
                await action
            except Exception as exc:
                if not self.profile_lost(exc, view, ws):
                    self.term.say(f"Could not complete that action: {one(exc)}", "system")

        self.modal = asyncio.create_task(run_action())

    def special(self, text: str, echo: Callable[[], None] | None = None) -> bool:
        word = text.strip().casefold()
        leaving = word in ("/exit", "/quit")
        panic = read_command(text).name == "/panic"
        if not leaving and not panic and not word.startswith("/panic"):
            return False
        starting = panic and self.panic_task is None
        if starting:
            # The captured connection can carry Panic even when no room is ready. Keep its reader alive.
            self.panic_task = asyncio.create_task(self.panic(self.ws))
            self.ready = False
        if echo is not None:
            echo()  # Queue the input before synchronous feedback; no output I/O or wait here.
        if leaving:
            self.term.finish()
        elif starting:
            self.attachments.on_panic(self)
            for task in (self.modal, self.sync_task, self.state_task, *self.writes):
                if task and not task.done():
                    task.cancel()
        elif panic:
            self.term.say("Panic was already attempted in this session.", "system")
        else:
            # An older core behind --url still takes any word that begins with /panic as Panic.
            self.term.say("Nothing was sent: this can be taken for Panic. "
                          "/panic stops everything; to send these words, begin with another one.", "system")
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

    async def choose_room(self, _arg: str = "", *, first: bool = False) -> None:
        first = first or self.view is None
        if first:
            await self.first_connection.wait()
        ws, view = self.ws, self.view
        try:
            self._check_socket(ws)
            place = (await wire.detachable_io(cli_rooms.place, self.gateway, self.folder) if first
                     else cli_rooms.Placement(note="Talk where?", options=cli_rooms.ROOM_OPTIONS))
            room = await cli_rooms.choose(self.gateway, place, self.term.ask, self.term.say,
                                          lambda page: self._match_profile(page, ws),
                                          lambda: self._check_socket(ws, place.profile))
            self._check_socket(ws, place.profile)
            if room is not None:
                self.open(room)
            elif first and not self.term.has_draft():
                self.term.finish()
            elif first:
                self.term.say("Draft kept. Use /room to choose where to send it.")
        except wire.WrongProfile as exc:
            self.profile_lost(exc, view, ws)

    def open(self, room: Room) -> None:
        if self.ready and self.view is not None and room == self.view.room:
            return
        view = self.rooms.setdefault(room.chat_id, RoomView(room))
        if view.room.project_id != room.project_id:
            raise wire.WrongProfile("The same room number now names another Project. Reopen the terminal.")
        if self.view is not None and self.view.chat != room.chat_id:
            self.view.reply = None
        view.room, self.view = room, view
        self.ready, self.state = False, {}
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
        actions = {"/room": self.choose_room, "/history": self.history,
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
        elif self.older_read is not None and self.older_read is self.modal:
            self.older_read.cancel()
            self.term.say("Stopped reading earlier messages. Run /history to continue.")
        elif self.view and self.view.reply is not None:
            self.view.reply = None
            self.term.say("Reply cancelled.")
        elif self.modal is None or self.modal.done():
            self.start_modal(self.actions(""))
        else:
            self.term.say(f"Reading the current action. {self.stop_hint()}")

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
                    reconnect = self.first_connection.is_set()
                    if exc.status and not (reconnect and exc.status in self._RESTART_STATUSES):
                        raise
                    if not (starting or opening or reconnect or last_phase is not None):
                        raise
                else:
                    if self.term.ending or self.panic_task:
                        return False
                    wire.assert_health(health)
                    boot = wire.mapping(health.get("boot"))
                    if boot.get("dialogue_ready") is not False:
                        return True  # older gateways did not report this field
                    if (phase := str(boot.get("phase") or "")) != last_phase:
                        self.term.say(f"Dialogue is not ready yet. {self.stop_hint()}", "system")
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
                status = exc.response.status_code
                if not self.first_connection.is_set() or status not in self._RESTART_STATUSES:
                    self.outage = "Connection refused"
                    self.term.say(f"WebSocket refused at {self.gateway.base_url} (HTTP {status}). "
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
                self._disconnect()
                self.during_read, self.read_gap = [], False
                for task in (self.sync_task, self.state_task):
                    if task and not task.done():
                        task.cancel()
                for room in self.rooms.values():
                    cli_receipts.disconnected(room)
                self.term.refresh()
            if self.panic_task:
                self.panic_ack.set()  # no further receipt can arrive on the attempted connection
                return
            await asyncio.sleep(delay)
            delay = min(2 * delay, 12)

    def sync(self, *, quiet: bool = False, announce: bool = True, latest: bool = False,
             recheck_sends: bool = False) -> None:
        view, ws = self.view, self.ws
        if self.panic_task or ws is None or view is None:
            return
        if self.sync_task and not self.sync_task.done():
            if quiet and not latest:
                return
            self.sync_task.cancel()
        view.history_owed = False  # a new Telegram arrival during this read asks for one more page
        self.sync_task = asyncio.create_task(self.sync_view(view, ws, quiet=quiet, announce=announce, latest=latest,
                                                           recheck_sends=recheck_sends))
        self.sync_task.add_done_callback(self.history_followup)

    def history_followup(self, settled: asyncio.Task) -> None:
        if settled is self.sync_task and self.ready and self.view and self.view.history_owed:
            self.sync(quiet=True)

    def _disconnect(self) -> None:
        """Forget the socket's proof, retaining the session profile a reconnect must match."""
        self.ws, self.online, self.ready = None, False, False
        self.socket_profile, self.state = "", {}
        self.profile_heard.clear()

    def _check_socket(self, ws: Any, profile: str | None = None) -> None:
        from websockets.protocol import State

        if (ws is None or self.ws is not ws or getattr(ws, "state", State.OPEN) is not State.OPEN
                or self.panic_task or self.term.ending):
            if self.net_task is not None and self.net_task.done():
                raise wire.WireError("The connection closed. Reopen the terminal.")
            raise wire.WireError("The connection changed. Use /room to choose again.")
        if profile is not None and (profile != self.socket_profile or (profile and not self.profile_heard.is_set())
                                    or (self.profile and self.profile != profile)):
            raise wire.WrongProfile("The data profile has changed or cannot be confirmed. Reopen the terminal.")

    async def _match_profile(self, page: dict, ws: Any) -> None:
        self._check_socket(ws)
        profile = str(page.get("profile_scope") or "")
        if profile or self.profile:
            try:
                await asyncio.wait_for(self.profile_heard.wait(), 2)
            except asyncio.TimeoutError:
                raise wire.WrongProfile("This connection did not confirm its data profile. Reopen the terminal.") from None
        self._check_socket(ws, profile)
        if self.baseline and not self.online and not (self.profile or self.gateway.local):
            raise wire.WrongProfile("This endpoint cannot prove it is the same server after reconnect. Reopen the terminal.")
        self.profile = profile

    def profile_lost(self, exc: Exception, view: RoomView | None, ws: Any) -> bool:
        """Leave a socket that can no longer carry the selected profile: drafts stay, and nothing here may send them."""
        if not isinstance(exc, wire.WrongProfile):
            return False
        if ws is None or ws is not self.ws or view is not self.view or self.panic_task:
            return True  # a late ordinary result cannot close a new socket or interrupt the Panic receipt
        self._disconnect()
        self.outage = "Reopen the terminal"
        self.term.say(one(exc), "system")
        if self.net_task is not None:
            self.net_task.cancel()
        self.term.refresh()
        return True

    async def sync_view(self, view: RoomView, ws: Any, *, quiet: bool, announce: bool, latest: bool,
                        recheck_sends: bool = False) -> None:
        try:
            room, project_scope = view.room, self.profile
            if room.project_id and not quiet:
                room, project_scope = await cli_rooms.check_project(self.gateway, room, profile_scope=self.profile or None)
            reconnected = self.baseline and not self.online
            owed = reconnected and any(item.state == "pending" for item in view.recoveries.values())
            reason = "navigate" if latest else "read_receipt" if recheck_sends else "refresh" if quiet else "reconnect"
            # A new serving process can know that a saved row no longer owes dispatch without appending anything.
            page, newest, reset, read_order = await self.catch_up(
                view, "" if latest or recheck_sends or owed else view.after, reason=reason)
            if self.view is not view or self.ws is not ws:
                return
            await self._match_profile(page, ws)
            if room.project_id and project_scope != self.profile:
                raise wire.WrongProfile("The Project list and chat history belong to different data profiles.")
            if self.view is not view or self.ws is not ws:
                return
            if recheck_sends:
                for row in wire.rows(page.get("messages")):
                    cmid = row.get("client_message_id")
                    item = view.sends.get(cmid) if isinstance(cmid, str) else None
                    if cli_receipts.local_echo(row, view.chat, item):
                        self.receipt(view, cmid, row, earlier=False)
            else:
                self.apply_history(view, page, newest, reset=reset, reconnected=reconnected, latest=latest, read_order=read_order)
            if not quiet:
                view.room = room
                self.online, self.baseline, self.outage = True, True, ""
                self.ready = self.panic_task is None
            self.apply_buffered_frames(view)
            if not (latest and quiet):
                self.refresh_state()
            if reconnected and cli_receipts.reconnected(view):
                self.term.say("Send not confirmed as saved. Check /again; nothing was resent.", "system")
            if not quiet and (announce or reconnected):
                self.term.say(f"{'Reconnected to' if reconnected else 'Connected to'} {self.gateway.base_url} · {one(view.room.title)}.")
        except wire.WrongProfile as exc:
            self.profile_lost(exc, view, ws)
        except Exception as exc:
            if self.view is not view or self.ws is not ws or self.panic_task:
                return
            if quiet:
                # Display the gap, not a connection failure; a failed read never authorizes a replay.
                if not recheck_sends:
                    view.history_gap = True
                self.apply_buffered_frames(view)
                self.term.refresh()
                return
            self.outage = "Room not ready"
            self.ready = False
            next_step = ("Use /room to choose again." if isinstance(exc, cli_rooms.ProjectReselect)
                         else "Use /history latest to retry or /room to choose again.")
            self.term.say(f"Room could not be synchronized: {one(exc).rstrip('.')}. {next_step}", "system")
            self.term.refresh()

    def apply_buffered_frames(self, view: RoomView) -> None:
        if self.read_gap:
            view.history_gap = True
            self.term.say("Some live updates were missed during the read. /history can read the saved messages.", "system")
        frames, self.during_read, self.read_gap = self.during_read, [], False
        for frame, arrival_order in frames:
            self.frame(view, frame, arrival_order=arrival_order)

    async def catch_up(self, view: RoomView, after: str, *, reason: str) -> tuple[dict, bool, bool, int]:
        reset = False
        if after:
            try:
                read_order = self.next_observation()
                page = await self.gateway.call("GET", wire.history_path(view.chat, cursor=after, reason=reason))
                return page, False, False, read_order
            except wire.WireError as exc:
                if exc.status != 409:
                    raise
                reset = True
        # A 409 has no observation; the replacement request has its own start.
        read_order = self.next_observation()
        page = await self.gateway.call("GET", wire.history_path(view.chat, reason=reason))
        return page, True, reset, read_order

    def apply_history(self, view: RoomView, page: dict, newest: bool, *, earlier: bool = False,
                      reset: bool = False, reconnected: bool = False, latest: bool = False,
                      read_order: int | None = None, continuing: bool = False) -> bool:
        if not isinstance(page.get("messages"), list):
            raise wire.WireError("The server did not return a history page.")
        rows = wire.rows(page["messages"])
        disjoint = bool(newest and view.seen and rows
                        and not any(wire.row_seen(view.seen, wire.row_keys(row, view.chat)) for row in rows))
        replacement = newest and (latest or reset or (reconnected and disjoint))
        if earlier or replacement or (newest and view.older is None):
            view.older = str(page.get("next_cursor") or "") if page.get("has_more") else ""
        if earlier:
            if not continuing:
                self.term.say("\nEarlier messages")
        else:
            if latest:
                self.term.say("\nLatest saved messages")
            if reset or (disjoint and reconnected):
                self.term.say("The earlier history window changed. /history starts from this page.", "system")
            view.after = str(page.get("after_cursor") or "")
        window = wire.mapping(page.get("window"))
        limits = window.get("truncated_by")
        routine_limit = isinstance(limits, list) and bool(limits) and all(tag in ("page", "quota") for tag in limits)
        if not routine_limit and (limits or window.get("complete") is False):
            if (earlier and not continuing) or not view.history_gap:
                self.term.say("History incomplete on this page. Some saved rows may be missing.", "system")
            view.history_gap = True
        elif replacement and (routine_limit or window.get("complete") is True):
            view.history_gap = False
        # An explicit page can be shown again on the tape. Its display identity is
        # page-local; record all its keys for subsequent live frames as usual.
        page_seen: set[tuple] | None = set() if earlier or latest else None
        read_order = read_order if read_order is not None else self.next_observation()
        shown = False
        for row in rows:
            shown = self.show(view, row, earlier=earlier, page_seen=page_seen, read_order=read_order) or shown
        for row in wire.rows(page.get("repairs")):
            self.show(view, row, earlier=earlier, read_order=read_order)
        return shown

    def receive(self, frame: dict) -> None:
        kind = frame.get("type")
        if kind == "connection_profile" and self.ws is not None:
            self.socket_profile = str(frame.get("profile_scope") or "")
            self.profile_heard.set()
        elif kind == "panic_accepted" and self.panic_task is not None:
            if not self.panic_ack.is_set():
                self.panic_saved = frame.get("persisted") is True
                self.panic_ack.set()
        elif self.panic_task:
            return
        elif kind == "heartbeat":
            if self.ready and not self.term.ending:
                self.refresh_state()
                if self.view and self.view.probes and not (self.sync_task and not self.sync_task.done()):
                    cli_receipts.probe(self, self.view, self.ws)
        elif kind == "projects_changed" and self.view is not None and frame.get("project_id") == self.view.room.project_id:
            self.ready = False
            self.sync(announce=False)
        elif self.view and wire.history_wakeup(frame, self.view.chat) and not wire.visible(frame, self.view.chat):
            self.view.history_owed = True
            if self.ready:
                self.sync(quiet=True)
        elif self.view is not None and self.ready and not (self.sync_task and not self.sync_task.done()):
            self.frame(self.view, frame, arrival_order=self.next_observation())
        elif kind in wire.STORED or kind in ("quiz_state", "message_annotation"):
            if len(self.during_read) < 256:
                self.during_read.append((frame, self.next_observation()))
            else:
                self.read_gap = True

    def frame(self, view: RoomView, frame: dict, *, arrival_order: int) -> None:
        kind = frame.get("type")
        if kind == "quiz_state":
            if cli_questions.frame(self, view, frame, arrival_order=arrival_order) or wire.visible(frame, view.chat):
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
            self.show(view, wire.as_history(frame), arrival_order=arrival_order)
            if (kind == "quiz" or frame.get("task_terminal_status") or frame.get("task_event") == "task_done"
                    or (frame.get("system_type") != "initialization_notice" and not self.works())):
                self.refresh_state()

    def show(self, view: RoomView, row: dict, *, earlier: bool = False, page_seen: set[tuple] | None = None,
             read_order: int | None = None, arrival_order: int | None = None) -> bool:
        cmid = row.get("client_message_id")
        item = view.sends.get(cmid) if isinstance(cmid, str) else None
        if (arrival_order is not None and item and row.get("role") == "system" and row.get("system_type") == "initialization_notice"
                and wire.chat_id(row.get("chat_id")) == view.chat):
            cli_receipts.notice(view, item, row)
            self.term.refresh()
        mine = cli_receipts.local_echo(row, view.chat, item)
        if mine:
            self.receipt(view, cmid, row, earlier=earlier)
        keys = wire.row_keys(row, view.chat)
        seen = wire.row_seen(view.seen, keys, remember=True)
        reread = page_seen is not None and not wire.row_seen(page_seen, keys, remember=True)
        shown = self._show_row(view, row, mine=mine, seen=seen, earlier=earlier, reread=reread,
                               read_order=read_order, arrival_order=arrival_order)
        receipts = view.routing_receipts.observe(row, under_row=reread or (not seen and not mine), reread=reread)
        for line in receipts:
            self.term.say(line, "system")
        return shown or bool(receipts)

    def _show_row(self, view: RoomView, row: dict, *, mine: bool, seen: bool, earlier: bool, reread: bool,
                  read_order: int | None, arrival_order: int | None) -> bool:
        kind = row.get("system_type")
        if (kind == "task_summary" or (row.get("summary_kind") and row.get("historical_terminal"))
                or row.get("lifecycle_virtual") or row.get("schedule_report_only")):
            return False  # card metadata; terminal incidents and Project completion messages have their own types
        quiz = wire.question(row)
        if kind in {"task_evidence", "task_model_wait"}:
            if quiz and not earlier:
                cli_questions.observe(self, view, quiz, show=False, arrival_order=arrival_order)
            return False
        if quiz:
            evidence = kind in {"quiz_answer", "quiz_closed"}
            # A stored open publication may lack a readable current block. Only a full projection
            # (including saved evidence of a settlement) can clear an omitted delivery field.
            full = (evidence or quiz.get("state_verified") is True or quiz.get("state") in cli_questions._SETTLED
                    or (kind == "project_question_pointer" and row.get("source_status") != "unavailable"))
            show = not evidence and (reread or not seen)
            cli_questions.observe(self, view, quiz, show=show, earlier=earlier,
                                  reread=reread, read_order=read_order if full else None, arrival_order=arrival_order)
            return show and cli_questions.question_key(quiz) is not None
        if (not reread and (seen or mine)) or row.get("reasoning") or row.get("suppress_bubble"):
            return False
        return self.term.show_message(row, self.gateway.base_url)

    def receipt(self, view: RoomView, cmid: str, row: dict, *, earlier: bool) -> None:
        cli_receipts.receipt(view, view.sends[cmid], row, earlier=earlier)
        self.term.refresh()

    def new_send(self, text: str) -> None:
        view = self.view
        if self.panic_task or self.term.ending or not self.ready or view is None:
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
            if recipient := wire.room_attachment_recipient(self.state, view.room):
                frame["attachment_recipient"] = recipient
        if view.reply:
            frame["reply_to"] = view.reply[0]
        item = view.sends[cmid] = Send(frame, view.room, view.reply)
        view.staged, view.reply = [], None
        cli_receipts.transmit(self, view, item)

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
            path = "/api/state?view=compact"
            if self.bindings_revision:
                path += "&" + urlencode({"bindings_since": self.bindings_revision})
            state = await self.gateway.call("GET", path)
            if not current() or not isinstance(state.get("works"), list):
                raise wire.WireError("The state could not be confirmed on this connection.")
        except Exception as exc:
            state, error = {}, ("" if current() and self.profile_lost(exc, view, ws) else one(exc))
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
                    token = state.get("task_bindings_revision") if state.get("view") != "compact" else None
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
            panic = " · /panic" if self.gateway.local or self.ws is not None else ""
            room = "" if self.net_task is not None and self.net_task.done() else " · /room"
            return clip(f"{status}{room}{panic} · /exit", width)
        view = self.view
        room = wire.mapping(wire.mapping(self.state.get("rooms")).get(str(view.chat)))
        activity = {"working": "Working", "queued": "Queued", "waiting": "Waiting", "paused": "Paused",
                    "unknown": "Work unknown"}.get(one(room.get("activity")), "Online" if self.state else "Work unknown")
        attention = ("Question" if self.questions(view, self.state) else "Answer owed" if view.answers
                     else "Your turn" if room.get("turn") else "")
        latest = next(reversed(view.sends.values()), None)
        activity = activity if self.ready else connection
        if recovery := cli_receipts.recovery_hint(view):
            return room_toolbar(width, one(view.room.title), view.reply[1] if view.reply else "",
                                recovery, attention, "History incomplete" if view.history_gap else "", activity)
        sending = latest and (latest.awaiting or latest.state == "queued")
        return room_toolbar(width, one(view.room.title), view.reply[1] if view.reply else "",
                            activity, attention, latest.note if sending else "", "/actions",
                            "History incomplete" if view.history_gap else "",
                            f"Files: {len(view.staged)}" if view.staged else "",
                            view.routing_receipts.summary(latest) if latest and not sending else "")

    async def pick(self, title: str, items: list[tuple[str, Any]]) -> Any:
        selected = tuple(items)
        context = ((title, "strong"), *((f"  {ix}. {one(label)}", "") for ix, (label, _) in enumerate(selected, 1)))
        answer = await self.term.ask(f"Choose 1–{len(selected)} (Esc goes back): ", context=context)
        value = pick_index(answer or "", len(selected))
        if answer and value is None:
            self.term.say("No option selected. The message draft is unchanged.")
        return selected[value][1] if value is not None else None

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
        cursor, profile, tried = view.older, self.profile, set()

        def current():
            return (self.online and self.view is view and self.ws is ws and self.profile == profile
                    and not self.panic_task and not self.term.ending and view.older == cursor)

        # Only the older transcript walk borrows Escape. Latest and catch-up use sync_task.
        self.older_read = asyncio.current_task()
        try:
            while current():
                tried.add(cursor)
                read_order = self.next_observation()
                path = wire.history_path(view.chat, cursor=cursor, older=True, reason="navigate")
                page = await self.gateway.call("GET", path)
                if not current():
                    return
                if profile != str(page.get("profile_scope") or ""):
                    raise wire.WrongProfile("The data profile has changed. Reopen the terminal.")
                next_cursor = str(page.get("next_cursor") or "") if page.get("has_more") else ""
                continues = page.get("continues_page") is True
                if next_cursor in tried or ((continues or page.get("has_more")) and not next_cursor):
                    raise wire.WireError("The server returned a history cursor that does not advance.")
                if self.apply_history(view, page, newest=False, earlier=True, read_order=read_order,
                                      continuing=len(tried) > 1):
                    return
                if not next_cursor or not continues:
                    tail = "Run /history for the next batch." if next_cursor else (
                        "No earlier page is available here." if view.history_gap else "No earlier page remains.")
                    self.term.say(f"No transcript messages in this batch. {tail}")
                    return
                cursor = next_cursor
                if len(tried) == 1:
                    self.term.say("Reading earlier messages… Esc stops this read.")
        except wire.WireError as exc:
            if not current() or self.profile_lost(exc, view, ws):
                return
            self.term.say(f"Earlier history could not be read: {one(exc)}", "system")
            if exc.status == 409:
                self.sync(quiet=self.ready, announce=False, latest=True)
        finally:
            self.older_read = None

    async def again(self, _arg: str) -> None:
        await cli_receipts.again(self)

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
        items = reply_items(self.works(state))
        if not items:
            self.term.say("No current work to address is confirmed in this room.")
            return
        picked = items[0][1] if len(items) == 1 else await self.pick("Reply to which work?", items)
        if picked and self.same(view, ws):
            task, name, paused = picked
            view.reply = (f"task:{task}", name)
            self.term.say(f"Your next message replies to {name}. Esc cancels.")
            if paused:
                self.term.say("If that work is paused when you send, this room answers; "
                              "the work keeps your message as context for when it resumes.")
            if view.staged:
                self.term.say(MEDIA_DELIVERY)

    async def actions(self, _arg: str) -> None:
        view, ws = self.view, self.ws
        read_order = self.next_observation()
        state = await self.read_state(report=False)
        items = []
        if view and self.same(view, ws):
            works = self.works(state)
            for line in self.work_actions.attention(state, view.chat, one(view.room.title), self.gateway.base_url):
                self.term.say(line, "system")
            for line in cli_questions.delivery_actions(view, state, self.gateway.base_url, read_order):
                self.term.say(line, "system")
            items.extend(self.work_actions.items(works))
            if self.questions(view, state) or view.answers or view.answer_drafts:
                items.append(("Answer a question", self.answer))
            if reply_items(works):
                items.append(("Reply to work", self.reply))
        items += [("Switch rooms", self.choose_room), ("Find a protected form", self.secret)]
        if self.gateway.local or self.ws is not None:
            items.append(("Panic: stop everything now", "/panic"))
        items.append(("Leave the terminal", "/exit"))
        action = await self.pick("Actions" if state else "Actions · current work unavailable", items)
        if isinstance(action, str):
            self.special(action)
        elif isinstance(action, tuple) and view:
            await self.work_actions.run(self, view, ws, *action)
        elif action:
            await action("")

    def same(self, view: RoomView, ws: Any) -> bool:
        return self.view is view and self.ws is ws and self.ready and not self.panic_task and not self.term.ending
