"""Terminal attachment custody: a confirmed upload can be discarded until its first send attempt."""
from __future__ import annotations

import asyncio
import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import ATTACH_HELP, one


@dataclass(frozen=True)
class PendingUpload:
    receipt: wire.Upload
    view: Any
    socket: Any
    profile: str


def _attach_path(arg: str) -> Path:
    from ouroboros.cli import _from_caller
    from ouroboros.platform_layer import IS_WINDOWS

    if arg[0] in "\"'":
        # A Windows share begins with two literal backslashes, not a POSIX escape.
        parts = shlex.split(arg, posix=not IS_WINDOWS)
        if len(parts) != 1:
            raise wire.WireError("Give one path to /attach.")
        arg = parts[0][1:-1] if IS_WINDOWS else parts[0]
    path = Path(_from_caller(os.path.expanduser(arg), "/attach"))
    if not path.is_file():
        raise wire.WireError("Give a regular file to /attach.")
    return path


class Attachments:
    def __init__(self) -> None:
        self.unsent: dict[str, PendingUpload] = {}
        self.loading: tuple[Any, asyncio.Event] | None = None
        self.cleaning: set[asyncio.Task] = set()
        self.closing = False

    async def command(self, session: Any, arg: str) -> None:
        view, ws = session.view, session.ws
        if not arg:
            names = ", ".join(one(item["display_name"]) for item in view.staged) if view else ""
            session.term.say(f"Files for the next message: {names or 'none'}.\n"
                             f"/attach <file> adds a file; /attach clear removes draft files.\n{ATTACH_HELP}")
            return
        if view is None or ws is None or not session.ready:
            session.term.say("Room is not connected. No file uploaded.")
            return
        room, profile, url = view.room, session.profile, session.gateway.base_url
        cancelled = asyncio.Event()

        def selected() -> bool:
            return (not cancelled.is_set() and not self.closing and not session.term.ending
                    and session.same(view, ws) and view.room == room
                    and session.profile == profile and session.gateway.base_url == url)

        self.loading = (view, cancelled)
        try:
            path = await wire.detachable_io(_attach_path, arg)
            if not selected():
                if not self.closing and not session.panic_task:
                    session.term.say("Nothing attached. The upload did not start.", "system")
                return
            session.term.say(ATTACH_HELP)
            try:
                upload = await session.gateway.upload(path, selected)
            except wire.WrongProfile as exc:
                if selected():
                    session.profile_lost(exc, view, ws)
                else:  # the transport also uses WrongProfile when the draft cancelled the upload
                    session.term.say("Nothing attached. The room connection changed before upload.", "system")
                return
            except (wire.WireError, OSError) as exc:
                session.term.say(f"Upload not confirmed: {one(exc)}. A server copy may remain.", "system")
                return

            pending = PendingUpload(upload, view, ws, profile)
            if selected():
                self.unsent[upload.attachment["filename"]] = pending
                view.staged.append(upload.attachment)
                session.term.say(f"{one(upload.attachment['display_name'])} is attached to your next message.")
                session.term.refresh()
            elif not self.closing and not session.panic_task:
                session.term.say("Nothing attached. The upload no longer belongs to this draft.", "system")
                await self.discard(session, [pending], timeout=0.75)
        finally:
            self.loading = None

    def clear(self, session: Any) -> None:
        view = session.view
        if view is None:
            return
        if self.loading and self.loading[0] is view:
            self.loading[1].set()
        pending = [owned for item in view.staged if (owned := self.unsent.pop(item["filename"], None)) is not None]
        view.staged = []
        session.term.say("No files attached to the next message.")
        session.term.refresh()
        if pending:
            job = asyncio.create_task(self.discard(session, pending, timeout=0.75))
            self.cleaning.add(job)
            job.add_done_callback(self.cleaning.discard)

    def begin_send(self, frame: dict) -> int:
        # A retryable refusal is still a frame that left us. A missing receipt never restores this right.
        attachments = wire.rows(frame.get("attachments"))
        for item in attachments:
            self.unsent.pop(item["filename"], None)
        return len(attachments)

    async def discard(self, session: Any, pending: list[PendingUpload], *, timeout: float) -> None:
        unconfirmed, kept = len(pending), 0

        async def delete_all() -> None:
            nonlocal unconfirmed, kept
            for item in pending:
                def allowed() -> bool:
                    # Without a checked binding a new socket cannot authorize cleanup on the old server.
                    return (not session.panic_task and session.profile == item.profile
                            and (item.receipt.binding is not None or session.ws is item.socket))

                if not allowed():
                    continue
                try:
                    receipt = await session.gateway.delete_upload(item.receipt, allowed, timeout=timeout)
                except wire.WrongProfile as exc:
                    if allowed() and not self.closing:
                        session.profile_lost(exc, item.view, item.socket)
                except wire.WireError as exc:
                    if exc.status == 409:
                        kept += 1
                        unconfirmed -= 1
                except OSError:
                    pass  # a local transport failure does not confirm deletion
                else:
                    if receipt.get("ok") is True and receipt.get("filename") == item.receipt.attachment["filename"]:
                        unconfirmed -= 1

        try:
            await asyncio.wait_for(delete_all(), timeout)
        except asyncio.TimeoutError:
            pass  # the whole batch, including all local binding reads, has one short budget
        if not session.panic_task:
            if kept:
                session.term.say(f"The server kept {kept} no-longer-pending upload(s).", "system")
            if unconfirmed:
                session.term.say(f"Cleanup unconfirmed for {unconfirmed} upload(s). Copies may remain on the server.", "system")

    def on_panic(self, session: Any) -> None:
        if self.unsent or self.loading or self.cleaning:
            session.term.say("Upload cleanup stopped for Panic. Unused copies may remain on the server.", "system")
        for job in self.cleaning:
            job.cancel()
        self.unsent.clear()

    async def close(self, session: Any) -> None:
        self.closing = True
        try:
            if session.panic_task:
                return
            if self.loading or self.cleaning:
                session.term.say("Upload or cleanup still unconfirmed. Unused copies may remain on the server.", "system")
            if self.unsent:
                pending = list(self.unsent.values())
                self.unsent.clear()
                await self.discard(session, pending, timeout=0.25)
        finally:
            for job in self.cleaning:
                job.cancel()
