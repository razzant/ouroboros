"""Terminal send recovery and addressed routing feedback from the gateway.

An exact owner echo proves save; only a dispatch fact answers what happened next.
Routing and attachment outcomes belong to their owner's physical row, not an attempt.
"""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import clip, one
from ouroboros.cli_rooms import Room, check_project


NOT_ATTACHED = "Not attached to the task: "
_RETRY = {"unknown", "refused", "pending"}
_RECOVERY = _RETRY | {"draft", "saved"}
_SEND_NOTES = {
    "queued": "Queued to send", "draft": "Draft kept", "sending": "Sending",
    "unknown": "Save unconfirmed", "refused": "Send refused", "pending": "Saved · dispatch pending",
    "saved": "Saved · Dispatch unknown", "dispatched": "Dispatched",
}


@dataclass
class Send:
    frame: dict[str, Any]
    room: Room
    reply: tuple[str, str] | None
    state: str = "queued"
    address: str = ""
    prior_unconfirmed: bool = False
    attempt: int = 0
    awaiting: bool = False

    @property
    def note(self) -> str:
        return "Retrying dispatch" if self.awaiting and self.state == "pending" else _SEND_NOTES[self.state]

    def start(self) -> None:
        self.prior_unconfirmed |= self.state == "unknown"
        self.attempt += 1
        self.awaiting = True
        if self.state != "pending":
            self.state = "sending"

    def unconfirmed(self) -> None:
        self.awaiting = False
        if self.state == "sending":
            self.state = "unknown"

    def notice(self, row: dict) -> bool:
        """Returns whether this is definitively refused, so no history probe is needed.

        gateway/ws.py uses the same envelope before acceptance and after an exception
        anywhere in row → dispatch → echo. Only these pre-write codes distinguish it.
        A definite refusal of a retry does not settle the original attempt.
        """
        self.unconfirmed()
        refused = (self.state == "unknown" and not self.prior_unconfirmed
                   and row.get("reason_code") in ("ordinary_room_unconfirmed", "model_choice_changed"))
        if refused:
            self.state = "refused"
        return refused

    def accept(self, row: dict, *, earlier: bool) -> bool:
        """Apply an already matched physical echo; a routing ACK never calls this."""
        if row.get("ingress_accepted") is not True or self.state == "dispatched":
            return False
        state = "saved"
        if row.get("ingress_dispatched") is True:
            state = "dispatched"
        elif row.get("ingress_pending") is True:
            if self.state == "saved" or (earlier and self.state == "pending"):
                # Replay neither revives a once-owed dispatch nor settles its new retry.
                return False
            state = "pending"
        elif earlier and self.state == "pending":  # an older page cannot withdraw the current offer
            return False
        if address := wire.row_address(row):
            self.address = address
        self.state, self.awaiting = state, False
        return True


def _track(view: Any, item: Send) -> None:
    # Index outstanding items only; no history-sized scan per repaint or heartbeat.
    cmid = item.frame["client_message_id"]
    if item.state in _RECOVERY:
        view.recoveries[cmid] = item
    else:
        view.recoveries.pop(cmid, None)


def notice(view: Any, item: Send, row: dict) -> None:
    if item.notice(row):
        view.probes.pop(item.frame["client_message_id"], None)
    _track(view, item)


def receipt(view: Any, item: Send, row: dict, *, earlier: bool) -> None:
    was = item.state
    if item.accept(row, earlier=earlier):
        _track(view, item)
        cmid = item.frame["client_message_id"]
        if item.state != "pending":
            view.probes.pop(cmid, None)
        elif was != "pending":
            view.probes.setdefault(cmid, 2)


def disconnected(view: Any) -> None:
    view.probes.clear()
    for item in view.sends.values():
        if item.awaiting:
            item.unconfirmed()
            _track(view, item)


def reconnected(view: Any) -> bool:
    """Resume receipt checks for saved rows and report whether any send still lacks a save receipt."""
    for cmid, item in view.recoveries.items():
        if item.state == "pending":
            view.probes.setdefault(cmid, 2)
    return any(item.state == "unknown" for item in view.recoveries.values())


def probe(session: Any, view: Any, ws: Any) -> None:
    observations = [(view.sends[cmid], view.sends[cmid].attempt, left == 1) for cmid, left in view.probes.items()]
    view.probes = {cmid: left - 1 for cmid, left in view.probes.items() if left > 1}
    # A dispatch updates its row in place. A new-arrivals read cannot re-confirm debt already seen.
    session.sync(quiet=True, recheck_sends=any(item.state == "pending" for item, _, _ in observations))

    def checked(_job: asyncio.Task) -> None:
        # A cancelled read (e.g. switching rooms) is still no receipt, not a refusal.
        # The attempt number keeps this read from closing a later deliberate retry.
        for item, attempt, final_probe in observations:
            if final_probe and item.attempt == attempt:
                item.unconfirmed()
                _track(view, item)
        if session.same(view, ws):
            session.term.refresh()

    session.sync_task.add_done_callback(checked)


def recovery_hint(view: Any) -> str:
    counts = Counter(item.state for item in view.recoveries.values() if not item.awaiting)
    for state, label in (("unknown", "save unconfirmed · /again"), ("pending", "dispatch pending · /again"),
                         ("refused", "refused · /again"), ("draft", "draft kept · /again")):
        if count := counts[state]:
            return f"{count} {label}"
    if count := counts["saved"]:
        recoverable = any(item.state == "saved" and item.frame["content"].strip()
                          for item in view.recoveries.values())
        return f"{count} Dispatch unknown" + (" · /again" if recoverable else " · see app")
    return ""


def detach_notices(rooms: Any) -> list[str]:
    states = Counter(item.state for view in rooms for item in view.sends.values())
    notices = []
    if unsent := states["queued"] + states["draft"]:
        notices.append(f"{unsent} message(s) never sent. The terminal did not save them.")
    if unconfirmed := states["unknown"] + states["sending"]:
        notices.append(f"{unconfirmed} send(s) not confirmed as saved. Check room history; nothing is sent again.")
    if count := states["refused"]:
        notices.append(f"{count} send(s) refused before saving. The terminal did not keep the drafts.")
    if count := states["pending"]:
        notices.append(f"{count} saved message(s) with dispatch still owed. Nothing was resent.")
    if count := states["saved"]:
        notices.append(f"{count} saved message(s) with dispatch unconfirmed. Check the app before sending again.")
    return notices


def _restore(session: Any, view: Any, item: Send, *, text_only: bool = False) -> bool:
    if session.term.has_draft() or view.staged or view.reply:
        return False  # do not replace a newer draft, file selection or Reply
    session.term.keep(item.frame["content"])
    if not text_only:  # Save-only leaves the original ID available for a late receipt, never its files or Reply.
        view.staged, view.reply = wire.rows(item.frame.get("attachments")), item.reply
        cmid = item.frame["client_message_id"]
        view.recoveries.pop(cmid, None)
        view.sends.pop(cmid, None)
    return True


def _send_preview(item: Send) -> str:
    recipient = one(item.room.title)
    if item.reply:
        recipient += f" · Reply to {one(item.reply[1])}"
    files = [one(file.get("display_name") or file.get("filename") or "file")
             for file in wire.rows(item.frame.get("attachments"))]
    preview = " · ".join(filter(None, (clip(item.frame["content"], 60), ", ".join(files))))
    return f"{recipient} · {preview or 'Message with files'}"


async def again(session: Any) -> None:
    view, ws = session.view, session.ws
    if session.panic_task or not view or session.term.ending:
        session.term.say("No retry: the room connection is not confirmed.")
        return
    choices = []
    for item in view.recoveries.values():
        if item.awaiting:
            continue
        state = item.state
        preview = _send_preview(item)
        if state in _RETRY:
            choices.append((f"{item.note}: {preview}", (item, state, False)))
        if state in {"draft", "refused"} or (state == "saved" and item.frame["content"].strip()):
            label = "Copy saved text to draft" if state == "saved" else "Restore draft"
            choices.append((f"{label}: {preview}", (item, state, True)))
    if not choices:
        if any(item.state == "saved" for item in view.recoveries.values()):
            session.term.say("Dispatch is unknown for a saved message. Check it in the app before sending again.")
        else:
            session.term.say("No unconfirmed send to retry in this room.")
        return
    title = "Resend one unconfirmed message, with its original address and ID?"
    if any(restore for _, (_, _, restore) in choices):
        title = "Recover a send or restore a draft?"
    elif any(state == "pending" for _, (_, state, _) in choices):
        title = "Retry with the original address and ID? A saved message dispatches only if still owed."
    label_counts = Counter(label for label, _ in choices)
    selected = await session.pick(title, [
        (f"{label} [{item.frame['client_message_id']}]" if label_counts[label] > 1 else label, (item, state, restore))
        for label, (item, state, restore) in choices
    ])
    if selected is None or session.view is not view or session.panic_task or session.term.ending:
        return
    item, state, restore = selected
    if item.state != state or item.awaiting:
        session.term.say("The send status changed. Open /again to see the current choices.")
    elif restore:
        if not _restore(session, view, item, text_only=(state == "saved")):
            session.term.say("Draft kept in /again. Clear the editor, files and Reply first.")
        elif state == "saved":
            session.term.say("Copied text only. Check the original message in the app. Enter would send a new message.")
        else:
            session.term.say("Draft restored. Review its recipient and send when ready.")
    elif session.same(view, ws):
        transmit(session, view, item)
    else:
        session.term.say("No retry: the room connection is not confirmed.")


def transmit(session: Any, view: Any, item: Send) -> None:
    from websockets.exceptions import ConnectionClosed

    ws, state = session.ws, item.state
    cmid = item.frame["client_message_id"]

    def unsent(reason: str) -> None:
        if item.state != state:
            return  # a receipt already changed the offer
        if state == "queued":
            item.state = "draft"
            _track(view, item)
            restored = session.view is view and (not session.modal or session.modal.done()) and _restore(session, view, item)
            session.term.say(f"Nothing sent. {reason} " + ("Draft kept." if restored else "Draft kept in /again."), "system")
        else:
            session.term.say(f"No retry sent. {reason} {item.note}.", "system")

    async def write() -> None:
        async with session.send_lock:  # owner keystroke order; Panic takes no such lock
            if session.panic_task or session.term.ending or item.state != state or item.awaiting:
                return
            selected = view.room
            try:
                if item.room.root != selected.root or item.room.routing_generation != selected.routing_generation:
                    raise wire.WireError("This message was for a different Project folder.")
                if not session.same(view, ws):
                    raise wire.WireError("The room connection changed.")
                if selected.project_id:
                    await check_project(session.gateway, selected, profile_scope=session.profile)
            except (ValueError, wire.WireError) as exc:
                if session.profile_lost(exc, view, ws):
                    unsent("The Project could not be confirmed on this connection.")
                    return
                why = one(exc)
                if session.same(view, ws) and selected == item.room:
                    session.ready, session.outage = False, "Room not ready"
                    why = why.rstrip(".") + ". Use /room to check the folder."
                unsent(why)
                return

            async def send_frame() -> None:
                if not session.same(view, ws) or view.room != selected:
                    if not session.panic_task and not session.term.ending:
                        unsent("The selected room changed.")
                    return
                if item.state != state or item.awaiting:  # a receipt could arrive during the check
                    return
                if state == "queued":
                    count = session.attachments.begin_send(item.frame)
                    session.term.say("\nYou: " + item.frame["content"] + (f" [{count} file(s)]" if count else ""), "owner")
                item.start()
                _track(view, item)
                session.term.refresh()
                await ws.send(json.dumps(item.frame))

            attempt = item.attempt
            try:
                await asyncio.wait_for(send_frame(), 8)
            except (ConnectionClosed, OSError, asyncio.TimeoutError, RuntimeError):
                if item.attempt != attempt:
                    item.unconfirmed()  # socket-write failure can leave an accepted row
                    _track(view, item)
                else:
                    unsent("The send did not start.")
            if item.attempt != attempt and session.ws is ws and item.state in {"sending", "unknown", "pending"}:
                view.probes[cmid] = 2
            session.term.refresh()

    task = asyncio.create_task(write())
    session.writes.add(task)
    task.add_done_callback(session.writes.discard)
    session.term.refresh()


def local_echo(row: dict, chat: int, item: Send | None) -> bool:
    address = wire.row_address(row)
    return (item is not None and item.state not in {"queued", "draft"} and row.get("role") == "user"
            and not row.get("origin_projected") and not row.get("declared_author")
            and wire.physical_room(row) in (None, chat) and (not address or not item.address or address == item.address))


_Key = tuple[int, str, str]
_OPEN = {"accepted", "dispatch_pending", "pending", "queued", "scheduled", "unconfirmed"}


@dataclass(frozen=True)
class _Disposition:
    action: str
    target: str
    token: str
    status: str
    line: str

    def follows(self, previous: _Disposition) -> bool:
        if self == previous:
            return False
        if (self.action, self.target, self.token) != (previous.action, previous.target, previous.token):
            return True
        # A page may predate a live settlement. A read or ended mailbox does not
        # reopen for the same act; newer causes on the same disposition still show.
        return not (self.status in _OPEN and previous.status in {"delivered", "read", "unanswered"}
                    or self.status == "delivered" and previous.status in {"read", "unanswered"}
                    or self.status == "read" and previous.status == "unanswered")


def _disposition(receipt: dict) -> _Disposition:
    status = one(receipt.get("status"))
    action = one(receipt.get("action"))
    target = one(receipt.get("target_label") or receipt.get("project_name") or "the addressed work")
    line = one(receipt.get("cause")) or {
        "delivered": f"Delivered to {target}", "read": f"Read by {target}",
        "queued": f"Queued for {target}", "scheduled": f"Scheduled for {target}",
        "pending": f"Delivery pending for {target}", "dispatch_pending": f"Delivery pending for {target}",
        "unconfirmed": "Delivery unconfirmed", "unanswered": "Not answered",
        "needs_manual_target": "Choose where to send this message in the app",
    }.get(status or action, "")
    return _Disposition(action, one(receipt.get("target")), one(receipt.get("routing_token")), status, line)


def rejected_files(receipt: dict) -> tuple[str, ...]:
    # The manifest also carries internal paths and policy rules. Only the label's
    # basename (or the submitted ordinal) belongs in the terminal transcript.
    names = []
    for index, file in enumerate(wire.rows(receipt.get("attachment_manifest")), 1):
        if file.get("status") == "rejected":
            ordinal = file.get("ordinal")
            label = file.get("label")
            label = one(label.replace("\\", "/").rsplit("/", 1)[-1]) if isinstance(label, str) else ""
            names.append(label or f"file {ordinal + 1 if type(ordinal) is int and ordinal >= 0 else index}")
    return tuple(names)


@dataclass
class _OwnerRow:
    preview: str | None = None
    disposition: _Disposition | None = None
    rejected: tuple[str, ...] = ()
    shown_line: str = ""
    shown_rejected: tuple[str, ...] = ()

    def update(self, receipt: dict) -> None:
        disposition = _disposition(receipt)
        if self.disposition is None or disposition.follows(self.disposition):
            self.disposition = disposition
        # A receipt without a manifest doesn't undo a fact about file staging.
        if rejected := rejected_files(receipt):
            self.rejected = rejected

    def lines(self, *, under_row: bool, reread: bool = False) -> list[str]:
        if self.preview is None:
            return []
        out = []
        prefix = "  " if under_row else f"  For “{self.preview}”: "
        if self.disposition and self.disposition.line and (reread or self.disposition.line != self.shown_line):
            self.shown_line = self.disposition.line
            out.append(prefix + self.shown_line)
        if self.rejected and (reread or self.rejected != self.shown_rejected):
            self.shown_rejected = self.rejected
            out.append(prefix + NOT_ATTACHED + ", ".join(self.rejected))
        return out


class RoutingReceipts:
    """This room's observed owner rows and their live/replayed receipt projections."""

    def __init__(self) -> None:
        self._rows: dict[_Key, _OwnerRow] = {}

    def summary(self, item: Send) -> str:
        entry = self._rows.get((item.room.chat_id, item.frame["client_message_id"], item.address))
        return (entry.disposition.line if entry and entry.disposition else "") or item.note

    def observe(self, row: dict, *, under_row: bool, reread: bool = False) -> list[str]:
        address = wire.row_address(row)
        room = wire.physical_room(row)
        message = row.get("client_message_id")
        if not (row.get("role") == "user" and room and isinstance(message, str) and message
                and address and not row.get("declared_author")):
            return []
        entry = self._rows.setdefault((room, message, address), _OwnerRow())
        if entry.preview is None:
            entry.preview = clip("" if row.get("text_placeholder") else wire.words(row), 48) or "Message with files"
        receipt = wire.mapping(row.get("chat_annotation"))
        if receipt and receipt.get("source_row_address", address) == address:
            entry.update(receipt)
        return entry.lines(under_row=under_row, reread=reread)

    def live(self, chat: int, frame: dict) -> list[str]:
        room = wire.chat_id(frame.get("chat_id"))
        message = frame.get("client_message_id")
        address = frame.get("source_row_address")
        if not (frame.get("annotation_type") == "routing_ack" and room and isinstance(message, str) and message
                and isinstance(address, str) and address):
            # An explicit empty address is unplaced. A legacy unaddressed live
            # update can only be joined by the history producer, not guessed here.
            return []
        key = (room, message, address)
        if room == chat:
            entry = self._rows.setdefault(key, _OwnerRow())  # the ACK can arrive before its echo
        else:
            # A Project's retained copy can wear another room's receipt only
            # after history has shown that exact owner row in this view.
            entry = self._rows.get(key)
            if chat == 1 or entry is None or entry.preview is None:
                return []
        entry.update(frame)
        return entry.lines(under_row=False)
