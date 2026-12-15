"""Terminal send confirmation and addressed routing feedback from the gateway.

The saved-input echo settles the local outbox. Routing and attachment outcomes
belong to the exact owner row in the transcript, whether this terminal sent it or not.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import clip, one
from ouroboros.cli_rooms import Room


@dataclass
class Send:
    frame: dict[str, Any]
    room: Room
    reply: tuple[str, str] | None
    note: str = "Sending"
    state: str = "queued"  # queued/draft (not sent), sending/unknown/refused, pending/saved/dispatched, retired
    address: str = ""
    prior_unconfirmed: bool = False

    def start(self) -> None:
        self.prior_unconfirmed |= self.state == "unknown"
        self.state, self.note = "sending", "Sending"

    def notice(self, row: dict) -> bool:
        """Returns whether this is definitively refused, so no history probe is needed.

        gateway/ws.py uses the same envelope before acceptance and after an exception
        anywhere in row → dispatch → echo. Only these pre-write codes distinguish it.
        A definite refusal of a retry does not settle the original attempt.
        """
        if self.state not in {"sending", "unknown"}:
            return False
        if not self.prior_unconfirmed and row.get("reason_code") in ("ordinary_room_unconfirmed", "model_choice_changed"):
            self.state, self.note = "refused", "Send refused · /again"
            return True
        self.state, self.note = "unknown", "Save unconfirmed"
        return False

    def accept(self, row: dict, *, earlier: bool) -> bool:
        """Apply an already matched physical echo; a routing ACK never calls this."""
        if row.get("row_address"):
            self.address = row["row_address"]
        if self.state == "retired":
            return False
        if row.get("ingress_dispatched") is True:
            self.state, self.note = "dispatched", "Dispatched"
        elif (row.get("ingress_accepted") is True and self.state != "dispatched"
              and (not earlier or self.state in {"sending", "unknown", "refused"})):
            self.state, self.note = (("pending", "Saved · dispatch pending") if row.get("ingress_pending") is True
                                     else ("saved", "Saved"))
        else:
            return False
        return True


def physical_room(row: dict) -> int | None:
    """History can omit the chat id: its row address still names the physical room."""
    address = _address(row)
    named = wire.chat_id(row.get("chat_id"))
    if isinstance(address, str) and address.startswith("row:"):
        return wire.chat_id(address[4:].partition("@")[0])
    return named


def _address(row: dict) -> Any:
    return row.get("row_address") or (row.get("source_row_address") if row.get("origin_projected") else None)


def local_echo(row: dict, chat: int, item: Send | None) -> bool:
    address = _address(row)
    return (item is not None and item.state not in {"queued", "draft"} and row.get("role") == "user"
            and not row.get("origin_projected") and not row.get("declared_author")
            and physical_room(row) in (None, chat) and (not address or not item.address or address == item.address))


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


def _rejected_files(receipt: dict) -> tuple[str, ...]:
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
        if rejected := _rejected_files(receipt):
            self.rejected = rejected

    def lines(self, *, under_row: bool) -> list[str]:
        if self.preview is None:
            return []
        out = []
        prefix = "  " if under_row else f"  For “{self.preview}”: "
        if self.disposition and self.disposition.line and self.disposition.line != self.shown_line:
            self.shown_line = self.disposition.line
            out.append(prefix + self.shown_line)
        if self.rejected and self.rejected != self.shown_rejected:
            self.shown_rejected = self.rejected
            out.append(prefix + "Not attached to the task: " + ", ".join(self.rejected))
        return out


class RoutingReceipts:
    """This room's observed owner rows and their live/replayed receipt projections."""

    def __init__(self) -> None:
        self._rows: dict[_Key, _OwnerRow] = {}

    def summary(self, item: Send) -> str:
        entry = self._rows.get((item.room.chat_id, item.frame["client_message_id"], item.address))
        return (entry.disposition.line if entry and entry.disposition else "") or item.note

    def observe(self, row: dict, *, under_row: bool) -> list[str]:
        address = _address(row)
        room = physical_room(row)
        message = row.get("client_message_id")
        if not (row.get("role") == "user" and room and isinstance(message, str) and message
                and isinstance(address, str) and address and not row.get("declared_author")):
            return []
        entry = self._rows.setdefault((room, message, address), _OwnerRow())
        if entry.preview is None:
            entry.preview = clip("" if row.get("text_placeholder") else wire.words(row), 48) or "Message with files"
        receipt = wire.mapping(row.get("chat_annotation"))
        if receipt and receipt.get("source_row_address", address) == address:
            entry.update(receipt)
        return entry.lines(under_row=under_row)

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
