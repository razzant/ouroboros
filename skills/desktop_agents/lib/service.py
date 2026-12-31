"""The four tools and what the reply watcher does with an answer, over the per-program adapters.

A send is: resolve the requested timing → reserve ``pending_send`` → one transport → observe its own receipt.
A confirmed steer ends there without an answer. Otherwise a proven separate turn can answer. ``store.transition``
selects one carrier: the inline send (the answer returns to the exact work that asked), else the
server's watcher. A later answer goes back through the host's ``POST /late_result`` with the call reference the
host minted for this exact send (``ctx.call_ref``): the host alone decides whether the originating work still reads
(or, after its ordinary completion, a local consideration in its room) and refuses a stopped, paused, closed or
changed origin. The same report is retried on ``429`` or a lost connection, never a new send. An answer inside the
wait of a send that has a reference is that result's one report (``late_answer``) and stays owed until the host
confirms it saved that result: the watcher asks with the same report, ``tool_result`` ends it and hands nothing over
again. A later answer without a reference, and any the host refuses (a result it never saved is one), stays readable
by ``desktop_agent_read(correlation_id)`` in the room that asked, which gets a one-line pointer in the owner's words
(no answer text, no model turn). One inside the wait of a send without a reference ends in that call's result, which
nothing can confirm: it is kept the same way and points at nothing. An answer that cannot be tied to our letter is
``reply_ambiguous`` and never forwarded. ``desktop_agent_read`` only observes. The whole masked answer is kept and
read in parts of ``reports.REPLY_PAGE_CHARS`` (``reply_offset``); a part says what it leaves out and the call that reads on.

Before sending, queueing or changing settings, check Stop, Panic and skill admission. ``_target`` chooses the route.
``authority.Authority`` owns the watcher's lifecycle, grants, withdrawals and first-use connections.
"""
from __future__ import annotations

import pathlib
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from ouroboros.secret_masking import MaskingFailed

from . import antigravity, claude_code, codex, codex_inbox, connect, cursor, reports
from . import common as c
from .authority import Authority, _over
from .notices import Notices
from .reports import result as _result
from .store import (ACTIVE, EXPIRED, FAILED, PENDING_SEND, POSTING, REPLIED, STEERED, WAITING, Outbox, expired,
                    new_corr_id, now_iso, ungranted_sidecar, unproved_reply)

DEFAULT_WAIT_SEC = 25
MAX_WAIT_SEC = 90
TOOL_TIMEOUT_SEC = 120
_TOOL_MARGIN_SEC = 15  # the send returns this long before the host's tool timeout, whatever its transport took
WATCH_TTL_SEC = {"cursor": 86400, "codex": 86400, "claude_code": 86400}
DEFAULT_TTL_SEC = 3600
LATE_RETRY_SEC = 30
_ACK_GRACE_SEC = 10  # how long the host has to save a result that holds an answer before the watcher asks it
_VERIFIED = re.compile(r"[0-9a-f]{32}")  # the reference `verify` returns (`antigravity.launch_ref`), nothing else
LIST_TEXT_CHARS = 12_000  # one listing's sessions, shared by the programs it covers (the host's page is 15,000)
_REASONS = {"claude_code": claude_code.REASON_CODE}
_DEFERRED = (c.QUEUED_NEXT_TURN, c.QUEUED_HELD)
_WAITING = (c.DELIVERED_WAITING, *_DEFERRED)
_DELIVERED = ("ok", c.DELIVERED_REPLIED, c.DELIVERED_STEERED, *_WAITING)
_UNMASKED = "the chat answered, but the answer's secrets could not be masked; it is kept out and looked at again"
_AUTH_INTERRUPTION = "the chat could not answer: its own sign-in failed; nothing was resent and no other account is used"
_NO_TEXT = ("the chat's turn on this letter ended without any words; nothing stands in for an answer and nothing was "
            "resent (the chat's own turns show what it did)")
_LAST_LOOKS = 8  # the looks the last one, at the watch window's end, may take in a row while the chat's record moves
_ENDED = {  # how a watch that ran out ends, by what its last look saw (the record's ``at_expiry``)
    "unclaimed": "no turn on this letter was seen in the chat before the watch window ended; nothing was resent",
    "started": "the turn began, but the watcher could not confirm a complete answer before the watch ended",
    "taken": "the watch ended without a matched reply; the chat's own record confirms the letter was taken",
    "queued": "the watch window ended with the letter in Cursor's queue; nothing was resent",
    "queued_held": "the watch window ended with the letter waiting in Cursor; nothing was resent",
    "answer_unmasked": "the chat answered, but its secrets could not be masked before the watch window ended",
    "unread": "the watch window ended with no answer seen"}


def failed(result: Any) -> bool:
    """A refusal, unconfirmed send or failed reply (the plugin marks it ``ok: false``)."""
    return isinstance(result, dict) and str(result.get("status") or "") not in _DELIVERED


def _interruption(record: dict, mark: dict) -> dict:
    """Project the reply failure without changing what proves that the letter was taken."""
    closed = mark.get("closed")
    if closed == "authentication_failed":
        return {"status": c.AUTH_REQUIRED, "last_error": _AUTH_INTERRUPTION}
    if closed == "no_text":
        return {"status": c.FAILED, "last_error": _NO_TEXT}
    detail = ("the chat was interrupted; this reply check did not confirm a turn on the letter; no answer attributed"
              if record["program"] == "codex" and not mark.get("took") else
              "the chat's turn on this letter was interrupted or failed; no later turn is taken as its answer")
    return {"status": c.FAILED, "last_error": detail + "; nothing was resent"}


class Service(Notices, Authority):
    def __init__(self, state_dir: Any, *,
                 notify: Optional[Callable[[Optional[str], str, str, str], tuple[int, dict]]] = None,
                 stop_state: Optional[Callable] = None, panic: Optional[Callable[[], bool]] = None,
                 late_result: Optional[Callable[[dict], tuple[int, dict]]] = None,
                 origin: Optional[Callable[..., str | tuple[str, datetime | None]]] = None,
                 room: Optional[Callable[[str], dict]] = None,
                 panic_quiet: Optional[Callable[[], bool]] = None, log: Optional[Callable] = None,
                 admitted: Optional[Callable[[], bool]] = None, installation: str = "") -> None:
        self.state_dir = pathlib.Path(state_dir)
        self.installation = str(installation or "")  # this Ouroboros's data folder: a letter's return recipe names it
        self.outbox = Outbox(self.state_dir)
        self.notify = notify  # the host's keyed POST /project-notice: (http status, body)
        self.outbox.tells_rooms = bool(notify)
        self.stop_state = stop_state  # the Stop of the tool call running here; a watcher thread reads ``unbound``
        self.panic = panic  # the installation's Panic, readable anywhere in this server
        self.late_result = late_result  # the host's POST /late_result: (http status, body)
        self.origin = origin  # the sending work: '' may go, 'held' or 'busy' waits, 'gone' withdraws
        self.room = room  # the host's placement of a task: {chat_id, project_id, incarnation}, {} for none
        self.panic_quiet = panic_quiet  # a stat-only look: True while Panic's input is certainly absent
        self.admitted = admitted  # the host's reading at an effect: is this skill still the one switched on here?
        self.log = log or (lambda level, message, **fields: None)  # the host's ``api.log(level, message)``
        self.epoch = ""  # the watcher's current authority epoch ('' while it may not grant)
        self.secret = ""  # this epoch's secret, which an asker and the watcher each prove without sending it
        self.port = 0  # the watcher's loopback port (0 while it does not listen)
        self._grant_lock = threading.Lock()
        self._live = threading.Event()  # set for one run of the watcher, cleared the moment that run is cancelled
        self._repaired = False  # this process has brought its own registrations up to this version
        self._next_check: dict[str, tuple[float, int]] = {}

    def _settings(self) -> dict:
        return connect.settings(self.state_dir)

    def _declined(self, connection: str) -> bool:
        """The person disabled this connection (their saved choice, read without the connection lock)."""
        return connection in (self._settings().get("declined") or [])

    # -- list / read ---------------------------------------------------------------------------------
    def list(self, program: str = "all", workspace_path: str = "", include_closed: bool = False,
             limit: int = 20, after: str = "") -> dict:
        limit = max(1, min(50, int(limit or 20)))
        names = c.PROGRAMS if program in ("", "all") else (program,)
        if any(name not in c.PROGRAMS for name in names):
            return {"status": c.FAILED, "error": f"unknown program {program!r}"}
        position = c.listing_position(after) if after else None
        if after and (position is None or len(names) != 1):
            return {"status": c.FAILED, "error": "after is the position a listing of one program returned "
                                                 "(its next.after); give it with that program"}
        if position is not None and position[0] != names[0]:
            return {"status": c.FAILED, "error": f"this position belongs to the {position[0]} listing; list "
                                                 f"{names[0]} again without after"}
        position = position[1:] if position else None
        # Each adapter chooses this folder's chats past this position by id, folder and time before it reads,
        # masks or previews anything, and reads one page: Codex and Antigravity page through their stores
        # (``c.keyset_page``), Claude Code and Cursor through the chats their programs name (``c.listing_selector``).
        keep = (lambda s: c.within_path(s.get("workspace_path"), workspace_path)) if workspace_path else None
        select = c.listing_selector(keep, position, limit)
        try:
            settings = self._settings()
        except connect.ConnectError:  # the person's choices unread: no connection is offered as if they allowed it
            settings = {"auto_connect": False, "declined": list(connect.TARGETS)}
        declined = set(settings.get("declined") or [])
        found = {}
        for name in names:
            try:
                result = {"claude_code": lambda: claude_code.discover(select=select),
                          "codex": lambda: codex.discover(include_closed=include_closed, keep=keep, after=position,
                                                          limit=limit),
                          "cursor": lambda: cursor.discover(hook=self._hook_road(settings, declined),
                                                            include_closed=include_closed, select=select),
                          "antigravity": lambda: antigravity.discover(
                              self.state_dir, include_closed=include_closed, keep=keep, after=position, limit=limit,
                              declined="antigravity_sidecar" in declined)}[name]()
            except Exception as exc:  # one program's surprise (an unreadable store included) never hides the others
                result = {"installed": None, "bridge_status": "unknown", "error": str(exc)[:300], "sessions": []}
            found[name] = reports.listed_result(result, LIST_TEXT_CHARS // len(names), name,
                                               workspace_path=workspace_path, include_closed=include_closed, limit=limit)
        return {"status": "ok", "programs": found}

    def _hook_road(self, settings: dict, declined: set) -> str:
        """Observe whether the explicit next-turn route already exists or could connect on first use."""
        return connect.cursor_road(self.state_dir, auto_connect=bool(settings.get("auto_connect", True)),
                                   declined="cursor_hooks" in declined)

    def read(self, program: str = "", session_id: str = "", correlation_id: str = "", last_n: int = 6,
             check_reply: Optional[bool] = None, ctx: Any = None, reply_offset: Any = 0, before: Any = None) -> dict:
        last_n = max(1, min(20, int(last_n or 6)))
        offset = _whole_number(reply_offset, 0, 0, None)
        if offset is None:
            return {"status": c.FAILED, "error": "reply_offset must be a whole number of characters, 0 or more"}
        earlier = None if before in (None, "") else _whole_number(before, 0, 0, None)
        if before not in (None, "") and earlier is None:
            return {"status": c.FAILED, "error": "before must be a position a read returned (its earlier.before)"}
        record = self.outbox.get(correlation_id) if correlation_id else None
        if correlation_id and not record:
            return {"status": c.FAILED, "error": f"unknown correlation_id {correlation_id}"}
        if record:  # kept legacy answers and their delivery claims are historical only
            program, session_id = record["program"], record["session_id"]
            record = {**record, **unproved_reply(record)}
            if record.get("state") == EXPIRED and cursor.unproved_expiry(record):
                record.update(historical_status=record["status"],
                              status=c.cursor_observed_status("unconfirmed", c.letter_taken(record)))
        session_id = str(session_id or "").strip()
        if program not in c.PROGRAMS or not session_id:
            return {"status": c.FAILED, "error": "give (program, session_id) or correlation_id"}
        if record and not self._same_room(ctx, record):
            # A letter is read in the room that sent it (its work, or that room's later reader); elsewhere only its
            # state, never its answer or the chat's turns by way of the letter's reference.
            return {"status": "ok", "program": program, "session_id": session_id,
                    "correlation": reports.other_room_correlation(record)}
        out = {"status": "ok", "program": program, "session_id": session_id}
        socket = c.cursor_socket(record or {})
        kept = record is not None and record.get("reply_text") not in (None, "")
        if record:  # before the chat's turns, so a long or unreadable transcript never hides the kept answer
            out["correlation"] = reports.read_correlation(record, offset)
        if not (kept and offset):  # a later part of a kept answer is read from our record alone
            more = {"before": earlier} if earlier is not None else {}
            if program == "claude_code" and (record or {}).get("profile"):
                more["profile"] = record["profile"]  # the letter's chat, not a same-id session of another profile
            view = {"claude_code": claude_code.read, "codex": codex.read, "cursor": cursor.read,
                    "antigravity": antigravity.read}[program]
            try:
                out.update(view(session_id, last_n, **more))
            except Exception as exc:
                if earlier is not None and isinstance(exc, ValueError):  # a position this transcript never returned
                    return {"status": c.FAILED, "error": str(exc)[:300]}
                if record and isinstance(exc, MaskingFailed):
                    out["turns_unavailable"] = "the transcript's secrets could not be masked"
                elif kept or socket:
                    out["turns_unavailable"] = type(exc).__name__ if socket else str(exc)[:300]
                else:
                    raise
            if isinstance(out.get("earlier"), int):
                out["earlier"] = reports.earlier_page(out["earlier"], program, session_id, correlation_id if record else "")
        if record:
            correlation = out["correlation"]
            seen, observed = "", ""
            mark = record.get("pre_send_watermark") or {}
            check = check_reply is None or check_reply
            if check and record.get("state") == WAITING and not record.get("codex_offer"):
                try:  # a look only: nothing written, nothing posted
                    seen, reply, mark = self._progress(record)
                    if program == "codex" and record.get("status") == c.SENT_UNCONFIRMED and not c.letter_taken(record, mark):
                        if seen == "queued_held" or mark.get("closed") == "turn_aborted":
                            correlation["thread_interrupted"] = True
                        if seen in ("queued", "queued_held", "interrupted"):
                            seen = c.SENT_UNCONFIRMED  # a thread interruption cannot prove this letter was queued
                except MaskingFailed:  # an adapter that masks as it reads: never the unmasked words
                    seen, reply = "unmasked", None
                except Exception as exc:
                    seen, reply = "unread" if socket else f"unknown ({exc})", None
                    if socket:
                        mark = {**mark, "why": f"check failed: {type(exc).__name__}"}
                correlation["observed"] = seen
                observed = seen if seen != "replied" or (reply or "").strip() else "interrupted"
                if observed == "interrupted" and seen == "replied":
                    mark = {**mark, "closed": "no_text"}
                if socket or record.get("via_hook") and seen in ("running", "unconfirmed"):
                    correlation["status"] = c.cursor_observed_status(seen, c.letter_taken(record, mark))
                if socket:
                    if history := c.transport_history(record):
                        correlation["receipt"] = history
                    correlation.pop("last_error", None)  # its stale detail went with the receipt, history now
                if observed == "replied":
                    try:
                        correlation["observed_reply"] = c.redact(reply)
                    except MaskingFailed:  # never the unmasked words
                        observed = "unmasked"
                if observed == "unmasked":
                    correlation["observed_reply_withheld"] = "its secrets could not be masked"
                    if socket:
                        mark = {**mark, "why": correlation["observed_reply_withheld"]}
            if mark.get("why"):
                correlation["observed_why"] = mark["why"]
            correlation.update(c.turn_facts(record, mark, observed=observed))
            if observed == "interrupted" and (
                    mark.get("closed") == "authentication_failed"
                    or program == "claude_code" and correlation.get("letter_taken")):
                correlation.update(_interruption(record, mark))
            elif correlation.get("letter_taken") and (
                    seen == "steered" and correlation["turn_effect"] == "steered"
                    or c.peer_now(record) and seen in ("running", "replied", "ambiguous", "unmasked")
                    or program == "cursor" and record.get("via_hook") and seen == "replied"):
                correlation["status"] = {"steered": c.DELIVERED_STEERED,
                                         "ambiguous": c.REPLY_AMBIGUOUS}.get(seen, c.DELIVERED_WAITING)
                correlation.pop("last_error", None)
            if check and not correlation.get("letter_taken") and self._late_take(record):
                # Another fact beside how the watch ended: the record, its outcome and its timing stay as they are.
                correlation.update(letter_taken=True, letter_fate=c.TAKEN, take_seen_after_watch=True)
                correlation.pop("bypass_seen_before_send", None)
            if correlation.get("letter_taken"):
                if (program == "codex" and record.get("state") == WAITING
                        and correlation.get("status") in reports.CODEX_QUEUE_STATES):
                    correlation["status"] = c.DELIVERED_WAITING
                    if correlation.get("last_error") == record.get("transport_detail"):
                        correlation.pop("last_error", None)  # the submission uncertainty has been resolved
                if program == "codex" and correlation.get("observed") in ("queued", "queued_held"):
                    correlation["observed"] = "taken"  # this cursor may not have reached the take yet
                if (correlation.get("at_expiry"), correlation.get("last_error")) == ("unclaimed", _ENDED["unclaimed"]):
                    correlation["last_error"] = "the final watch look did not confirm a take; nothing was resent"
            c.show_placement(correlation, c.missed_now(record, seen if socket else "", mark))
            if correlation["letter_fate"] in (c.UNCONFIRMED, c.WATCH_ENDED) and program == "claude_code":
                out["correlation"] = reports.guide(correlation, program)
        return out

    # -- send ----------------------------------------------------------------------------------------
    def send(self, ctx: Any, program: str, session_id: str, message: str, wait_sec: int = DEFAULT_WAIT_SEC,
             reply_to_correlation_id: str = "", verification_ref: str = "",
             current_turn_only: Optional[bool] = False, cursor_send_now_for: Optional[str] = None,
             delivery: str = c.SEND_NOW) -> dict:
        started, notices, ref = time.monotonic(), [], _call_ref(ctx)
        # Every result says the letter's fate, and to the host that no answer is inline rather than one being absent.
        late = {"letter_fate": c.NOT_SENT, **({"late_answer": None} if ref else {})}
        if program not in c.PROGRAMS:
            return {**_result(c.FAILED, f"unknown program {program!r}"), **late}
        wait = _whole_number(wait_sec, DEFAULT_WAIT_SEC, 0, MAX_WAIT_SEC)
        if wait is None:  # read before anything is looked up, connected, changed or sent
            return {**_result(c.FAILED, f"wait_sec must be a whole number of seconds from 0 to {MAX_WAIT_SEC}; "
                                        "nothing was changed or sent"), **late}
        given = "" if verification_ref is None else verification_ref  # omitted: an ordinary send
        if given != "" and not (isinstance(given, str) and _VERIFIED.fullmatch(given)):
            return {**_result(c.FAILED, "verification_ref is not one that verify returned; nothing was changed or "
                                        "sent"), **late}
        if given and program != "antigravity":
            return {**_result(c.FAILED, "verification_ref goes only with an Antigravity chat; nothing sent"), **late}
        if current_turn_only is not None and not isinstance(current_turn_only, bool):
            return {**_result(c.FAILED, "current_turn_only must be a boolean; nothing was sent"), **late}
        now_for, strict = cursor_send_now_for, current_turn_only is True
        if now_for not in (None, "") and (why := cursor.now_for_refusal(program, now_for, strict)):
            return {**_result(c.FAILED, why), **late}
        if not isinstance(delivery, str) or delivery not in (c.SEND_NOW, c.NEXT_TURN) or (delivery == c.NEXT_TURN and (
                strict or now_for or program not in ("codex", "cursor"))):
            return {**_result(c.FAILED, "delivery must be now or next_turn; next_turn is for Codex or Cursor only, "
                                        "without current_turn_only or cursor_send_now_for; nothing sent"), **late}
        if not self._may_act():  # before any lookup, connection or setting change
            return {**_result(c.FAILED, f"{self._halt()}; nothing was changed or sent"), **late}
        session_id = str(session_id or "").strip()
        if strict and program != "codex":
            result = {**_result(c.CURRENT_TURN_UNAVAILABLE, c.CURRENT_TURN), **late}
            if reply_to_correlation_id:
                result["reply_to"] = {"correlation_id": reply_to_correlation_id, "basis": "declared"}
            return reports.guide(result, program)
        message = str(message or "")
        if not message.strip() or len(message) > c.MAX_MESSAGE_CHARS:
            return {**_result(c.FAILED, f"message must be 1..{c.MAX_MESSAGE_CHARS} characters"), **late}
        if program == "codex" and "\x00" in message:
            return {**_result(c.FAILED, codex.NUL_LETTER), **late}
        previous = self.outbox.get(reply_to_correlation_id) if reply_to_correlation_id else None
        same = (previous or {}).get("program") == program and (previous or {}).get("session_id") == session_id
        profile = str((previous or {}).get("profile") or "") if same and program == "claude_code" else ""
        origin = self._origin(ctx)
        # A confirmed send or exact take can bind a follow-up even when its automatic reply was ambiguous.
        confirmed = previous and (not failed(previous) or previous.get("transport_status") == c.DELIVERED_WAITING
                                  or c.letter_taken(previous))
        where = origin["return_to"]
        if (profile and not confirmed and previous.get("return_to") == where
                and (where == {"chat_id": 1} or where.get("incarnation"))
                and (c.letter_fate(previous) == c.WATCH_ENDED or previous.get("state") == WAITING
                     and previous.get("transport_status") == c.SENT_UNCONFIRMED)):
            # A Project id alone cannot bind a late take after the room closed and reopened.
            confirmed = claude_code.can_follow(previous)
        unbound = same and program == "claude_code" and not (profile and confirmed)
        result = (_result(c.FAILED, "the earlier Claude letter does not prove delivery in a named profile; nothing sent")
                  if unbound else self._send(
                      ctx, origin, program, session_id, message, wait, previous, notices, started, ref, profile,
                      given, now_for or "", delivery))
        result = {**late, **result}  # a fate or an answer the send itself carries stays
        if program == "codex" and delivery == c.SEND_NOW and failed(result):
            result.update(program=program, session_id=session_id)
        if reply_to_correlation_id:
            result["reply_to"] = {"correlation_id": reply_to_correlation_id,
                                  "basis": "declared" if unbound or not previous else "our_letter" if same else "other_chat"}
        if notices:  # connections this send changed (the room was told) or could not make
            result["settings_changed"] = notices
        return reports.guide(result, program)

    def _send(self, ctx: Any, origin: dict, program: str, session_id: str, message: str, wait_sec: int,
              previous: Optional[dict], notices: list, started: float, ref: str, profile: str,
              verification_ref: str, now_for: str, delivery: str) -> dict:
        hop = int((previous or {}).get("hop") or 0) + 1  # counted from our own records, never from message text
        if origin.get("unavailable"):  # before any setting change, queue slot or send: no room could take an answer
            return _result(c.FAILED, "this work's Project is closed or its room could not be confirmed "
                                     f"({origin['unavailable']}); nothing was sent")
        target, refusal, extra = self._target(program, session_id, origin, notices, profile=profile,
                                              verification_ref=verification_ref, now_for=now_for,
                                              delivery=delivery)
        if refusal:
            return {**_result(refusal, extra), **({"reason_code": _REASONS[program]} if
                                                  refusal == c.TRANSPORT_UNVERIFIED and program in _REASONS else {})}
        codex_now = program == "codex" and delivery == c.SEND_NOW
        steer_turn = target.get("steer_turn_id") if codex_now else None
        if codex_now:
            if not steer_turn:
                return _result(c.CURRENT_TURN_UNAVAILABLE, c.CURRENT_TURN)
            if not codex_inbox.inbox.supported():
                return _result(c.CURRENT_TURN_UNAVAILABLE, codex.PEER_RECEIVER_PLATFORM)
        corr_id = new_corr_id()
        text = c.signed_text(message, room=origin["room"], corr_id=corr_id, hop=hop, program=program,
                             session_id=session_id, return_to=origin["return_to"], installation=self.installation)
        if program == "codex":
            if "\x00" in text:
                return _result(c.FAILED, codex.NUL_LETTER)
            body_sha = c.letter_digest(message)
            if self._may_act():
                codex.reconcile_queue(self.outbox, session_id, **({"steer_body_sha256": body_sha} if steer_turn else {}))
        elif program == "cursor" and not target.get("hook") and self.outbox.cursor_slot(session_id) and self._may_act():
            self._chat_holds_letter(session_id)  # withdraw a gone origin's unclaimed hook slot; begin still decides
        ttl = WATCH_TTL_SEC.get(program, DEFAULT_TTL_SEC)
        held = self.outbox.begin(
            check_queue=program in ("codex", "cursor"),
            corr_id=corr_id, program=program, session_id=session_id, session_title=_masked_title(program, target),
            workspace_path=_workspace(program, target), return_to=origin["return_to"],
            origin_task_id=origin["task_id"], room=origin["room"], hop=hop, delivery=delivery,
            **({"origin_root_task_id": origin["root"]} if origin.get("root") else {}),
            pre_send_watermark={**self._watermark(program, target), "letter_sha256": c.letter_digest(text),
                                **({"steer_turn_id": steer_turn} if steer_turn else {})},
            expires_at=(datetime.now(timezone.utc) + timedelta(seconds=ttl)).isoformat(timespec="seconds"),
            idempotency_key=f"peer-reply:{corr_id}", call_ref=ref, **({"send_now_for": now_for} if now_for else {}),
            **({"body_sha256": body_sha} if program == "codex" else {}),
            **({"codex_offer": True, "status": c.SENT_UNCONFIRMED} if steer_turn else {}),
            **({"profile": target["canonical"]} if target.get("canonical") else {}))  # a follow-up goes only there
        if held["corr_id"] != corr_id:  # an earlier letter may still wait for this thread or chat: nothing written
            same_room = self._same_room(ctx, held)
            return _result(c.FAILED, c.held_detail(held, same_room, cursor.OPEN_LETTER) if program == "cursor"
                           else codex.held_detail(held, same_room))
        if not self._may_act():
            self.outbox.transition(corr_id, states={PENDING_SEND}, state=FAILED, status=c.FAILED,
                                   last_error="stopped before sending", transport_status=c.FAILED)
            return _result(c.FAILED, f"{self._halt()} before sending; nothing was sent", corr_id)
        deadline = started + TOOL_TIMEOUT_SEC - _TOOL_MARGIN_SEC
        if steer_turn:
            return codex_inbox.send(self, corr_id, text, wait_sec, deadline)
        sent = self._transport(program, target, text, corr_id, origin, extra, now_for, delivery=delivery, notices=notices)
        status, detail = sent["status"], sent["detail"]
        native_id, ids = sent.get("native_message_id"), sent.get("ids") or {}
        steered = status == c.DELIVERED_STEERED
        receipt = ({"native_message_id": native_id, "initial_thread_state": target.get("observed", "unknown")}
                   if native_id else dict(ids.get("receipt") or {}))
        now = time.monotonic()
        mark = {**self._get(corr_id).get("pre_send_watermark", {}),
                **{f"sent_{key}": ids[key] for key in ("turn_id", "message_id") if key in ids},
                **(ids.get("mark") or {})}
        waiting = status in (*_WAITING, c.SENT_UNCONFIRMED)
        peer = c.peer_now(held)
        missed = c.missed_now(held, status, mark)
        deadline = min(deadline, now + wait_sec) if waiting and not missed else now
        wait = max(0.0, deadline - now)
        recorded = self.outbox.transition(
            corr_id, states={PENDING_SEND}, state=STEERED if steered else WAITING if waiting else FAILED,
            status=c.SENT_UNCONFIRMED if peer and waiting else status,
            sent_at=now_iso(), transport_status=status, transport_detail=detail,
            last_error="" if status in (*_WAITING, c.DELIVERED_STEERED) else detail,
            via_hook=bool(sent.get("via_hook")), pre_send_watermark=mark,
            **receipt, **({"missed_now": True} if missed else {}),
            lease=time.time() + wait + 5 if waiting else 0)
        if recorded is None or waiting and recorded["state"] != WAITING:  # withdrawn, or a sidecar never granted
            return reports.changed_during_send(corr_id, recorded or self._get(corr_id), receipt, mark, missed=missed)
        if not waiting:
            return {**_result(status, detail or (reports.STEERED_DETAIL if steered else ""), corr_id),
                    **receipt, **c.turn_facts(recorded)}
        looked, current = False, recorded
        while (left := deadline - time.monotonic()) > 0:
            time.sleep(min(1.0, left) if peer else 1.0)
            if not self._running():  # Stop or Panic: stop waiting; the watcher holds the letter and acts on nothing
                break
            current = self._get(corr_id)
            if current.get("carrier") != "inline" or current.get("state") != WAITING:
                break
            current = self._check(current, carrier="inline")
            looked = True
            if current.get("carrier") == "inline" and (current.get("state") == POSTING or (
                    current.get("state") == REPLIED and current.get("delivered_by") == "inline")):
                return {**receipt, **({"receipt": c.transport_history(current)} if c.cursor_socket(current) else {}),
                        **reports.answered(current)}
            if (current.get("carrier") != "inline" or current.get("state") != WAITING
                    or current.get("status") == c.QUEUED_HELD or current.get("missed_now")):
                break
        if current.get("carrier") == "inline" and current.get("state") in ACTIVE:
            missed = peer and c.missed_now(current, current["status"], wait_ended=True)
            current = self.outbox.transition(corr_id, states=ACTIVE, by="inline", carrier="watcher", lease=0,
                                             **({"missed_now": True} if missed else {})) or self._get(corr_id)
        return reports.send_status(corr_id, current, program, status, detail, receipt, looked=looked,
                                   has_call_ref=bool(ref))

    def _get(self, corr_id: str) -> dict:
        return self.outbox.get(corr_id) or {"corr_id": corr_id}

    def _origin(self, ctx: Any) -> dict:
        """The room that asked and where a later answer may go: its Project, Main, or (any other room) nowhere but
        ``desktop_agent_read``. The host's current placement of the calling work decides (``room``), as it does for
        ``POST /late_result``: the call's own snapshot can be stale, and a hidden, unknown or unreadable room is
        never Main. Work without a local room keeps its letters to itself, in a bucket of its own task; a Presence or
        other conversation keeps its conversation's bucket. A Project that is not open now, or a placement that
        cannot be read, is neither: ``unavailable`` says why, no address is given, and ``_send`` refuses. ``root`` is
        the work the call belongs to, only where the host's own metadata names it (never guessed from the task)."""
        task_id = str(getattr(ctx, "task_id", "") or "")
        project_id = str(getattr(ctx, "project_id", "") or "")
        chat_id = getattr(ctx, "current_chat_id", None)
        chat_id = chat_id if type(chat_id) is int else None  # a bool, a string or nothing names no room
        meta = getattr(ctx, "task_metadata", None) or {}
        name = str(meta.get("project_name") or "") if isinstance(meta, dict) else ""
        if self.room is not None:
            try:
                place = self.room(task_id) if task_id else {}
            except Exception:  # unreadable: no room it only claims, and not the bucket of work without one
                place = {"unavailable": "the room of this work could not be read"}
            if isinstance(place, dict) and place.get("unavailable"):
                return {"return_to": {}, "task_id": task_id, "room": "no open room",
                        "unavailable": str(place["unavailable"])}
            where = _where(place)
        else:  # a service without a host reader: the call's own facts, read strictly
            where = {"project_id": project_id} if project_id else {"chat_id": 1} if chat_id == 1 else {}
        if where.get("project_id"):
            room = name if name and where["project_id"] == project_id else f"project {where['project_id']}"
        elif where:
            room = "Main"
        elif chat_id is not None and chat_id > 1 and not project_id:
            where, room = {"local": chat_id}, f"chat {chat_id}"
        else:
            where, room = {"local": f"task:{task_id}" if task_id else ""}, f"task {task_id}" if task_id else "no room"
        root = str(meta.get("root_task_id") or "") if isinstance(meta, dict) else ""
        return {"return_to": where, "task_id": task_id, "room": room, **({"root": root} if root else {})}

    def _same_room(self, ctx: Any, record: dict) -> bool:
        """A reader in the room that sent the letter: that Project in the same incarnation, Main, that other
        conversation, or (for work without a room) the sending task itself. The asking work or a later one there; the
        reader's room is the host's current placement of it, so a closed, reopened or moved room reads nothing."""
        theirs = record.get("return_to") or {}
        mine = self._origin(ctx)["return_to"] if ctx is not None else {}
        return bool(theirs) and mine == theirs and mine.get("local", True) not in ("", None)

    def _may_act(self) -> bool:
        """For a tool call, immediately before an effect: whether this skill is still the one admitted here, then,
        last because it is the quick read, the call's own Stop and the installation's Panic."""
        return self._skill_ok() and self._running()

    def _skill_ok(self) -> bool:
        """The host's reading at an effect (``admitted``): is this skill still the one switched on here? Turned off
        or removed since it was registered, it is not; an answer that is not a plain yes, or none at all, is no.
        It belongs to no task, so the watcher asks it too (a grant, a repair), before its own last look at Panic:
        Off is saved before the watcher is cancelled."""
        if not self.admitted:
            return True
        try:
            return self.admitted() is True
        except Exception:
            return False

    def _running(self) -> bool:
        """The call's Stop and the installation's Panic alone: what a wait asks each second, with no admission read."""
        if not self._host_ok():
            return False
        if not self.stop_state:
            return True
        try:
            return str(self.stop_state().get("status")) == "continue"
        except Exception:
            return False

    def _halt(self) -> str:
        """Why a call may not act now, as its result says it."""
        return "the task was stopped" if not self._running() else "this skill was turned off or removed"

    def _panic_stamp(self) -> tuple | None:
        """Identify the entry and, for a link, the regular file the host reads. None cannot prove continuity."""
        from ouroboros.installation_stop import _identity, _regular, panic_input_path

        if not self.installation:  # no file behind an injected reader; the plugin's own reader vetoes a missing root
            return ()
        path = panic_input_path(self.installation)
        try:
            entry = path.lstat()
            if not (entry.st_dev and entry.st_ino):
                return None
            if _regular(entry):
                return (_identity(entry),)
            target = path.stat()
            if not (_regular(target) and target.st_dev and target.st_ino):
                return None
            return _identity(entry), _identity(target)
        except (OSError, ValueError):
            return None

    def _host_ok(self) -> bool:
        """The installation's Panic (any thread); an unreadable answer is Panic."""
        if not self.panic:
            return True
        try:
            return not self.panic()
        except Exception:
            return False

    def _target(self, program: str, session_id: str, origin: dict, notices: list, *, profile: str = "",
                verification_ref: str = "", now_for: str = "",
                delivery: str = c.SEND_NOW) -> tuple[Optional[dict], str, str]:
        if program == "claude_code":
            return claude_code.target(session_id, **({"profile": profile} if profile else {}))
        if program == "codex":
            if delivery == c.NEXT_TURN:
                return codex.target(session_id)
            row, refusal, reason = codex.target(session_id, for_live=True)
            return codex.live_target(row) if row is not None and not refusal else (row, refusal, reason)
        if program == "antigravity":
            return self._antigravity_target(session_id, origin, notices, verification_ref)
        if delivery == c.NEXT_TURN:
            _, refusal, reason = cursor.target(session_id)
            if refusal and refusal != c.SESSION_BUSY:  # explicit deferral permits busy, not a denied or unreadable target
                return None, refusal, reason
            return self._cursor_hook_target(session_id, reason if not refusal else "", notices)
        row, refusal, reason = cursor.target(session_id, now_for)
        if not refusal and reason:  # no implicit switch to the hook, even when the socket is unavailable
            return None, c.PROTOCOL_UNSUPPORTED if cursor.lacks(reason) else c.ADAPTER_NOT_CONNECTED, \
                f"{reason}; nothing was queued or sent"
        return row, refusal, reason

    def _source_state(self, record: dict) -> str:
        return self._source_check(record)[0]

    def _source_check(self, record: dict) -> tuple[str, datetime | None]:
        """A reference includes its room. Otherwise compare the recorded address inside the host's
        verified read. A task bucket is valid only while the work has no local room. A closed
        Project is never such a bucket. Busy or unreadable controls keep the letter for later."""
        if not self.origin:
            return "", None

        def read(**kwargs):
            result = self.origin(record, **kwargs)
            return (result, None) if isinstance(result, str) else result

        try:
            where = record.get("return_to") or {}
            if record.get("call_ref") or not where or not self.room:
                return read()
            if not record.get("origin_task_id"):
                return read() if "local" in where else ("held", None)

            def matches(place):
                if "local" in where:
                    return not (_where(place) or place.get("unavailable"))
                return _where(place) == where

            return read(room_matches=matches)
        except Exception:
            return "held", None

    def _watermark(self, program: str, target: dict) -> dict:
        if program == "codex":
            return target["watermark"]  # same bounded rollout snapshot that chose the target's state
        try:
            return {"antigravity": antigravity.watermark, "claude_code": claude_code.watermark,
                    "cursor": cursor.watermark}[program](target)
        except Exception:
            return {}

    def _transport(self, program: str, target: dict, text: str, corr_id: str, origin: dict, extra: str,
                   now_for: str = "", *, delivery: str = c.SEND_NOW, notices: Optional[list] = None) -> dict:
        if program == "claude_code":  # its preparation takes up to a minute: Stop is asked again at the true send
            status, detail = claude_code.send(target, text, cwd=str(self.state_dir), may_act=self._may_act)
            return {"status": status, "detail": detail}
        if program == "codex":
            return codex.deliver(target, text, delivery=delivery)
        if program == "antigravity":
            epoch = str(target["authority_epoch"])
            if refused := self._admit("antigravity_sidecar", corr_id, authority_epoch=epoch):
                return refused
            status, detail = antigravity.send(target, text, room=origin["room"], state_dir=self.state_dir,
                                              corr_id=corr_id, epoch=epoch)
            return {"status": status, "detail": detail}
        if delivery == c.SEND_NOW:  # rechecks the exact turn, Stop and Panic at the adapter's write
            status, detail, _, ids = cursor.send(target, text, now_for=now_for, may_act=self._may_act)
            return {"status": status, "detail": detail, "ids": ids}
        epoch = str(target["authority_epoch"])
        if target.get("first_use") and (refused := self._admit(
                "cursor_hooks", corr_id, authority_epoch=epoch, via_hook=True) or
                self._cursor_first_use(extra, origin, notices if notices is not None else [], corr_id, epoch)):
            return refused

        def queue() -> Optional[dict]:
            if not connect.cursor_status(self.state_dir).get("enabled"):
                return {"status": c.ADAPTER_NOT_CONNECTED, "detail": "the Cursor hook is not connected; nothing queued"}
            if not self._may_act():
                return {"status": c.FAILED, "detail": c.STOPPED}
            try:
                queued = self.outbox.enqueue_cursor(str(target["sessionId"]), {
                    "corr_id": corr_id, "epoch": epoch, "text": text,
                    "expires_at": time.time() + WATCH_TTL_SEC["cursor"]})
            except OSError as exc:  # the state folder refused the slot: nothing waits, nothing else is tried
                return {"status": c.FAILED, "detail": f"the chat's waiting letter could not be written ({exc}); "
                                                      "nothing queued"}
            return None if queued else {"status": c.FAILED, "detail": "an earlier Ouroboros message to this chat "
                                                                      "still waits for its next turn; nothing queued"}

        if refused := self._admit("cursor_hooks", corr_id, queue, authority_epoch=epoch, via_hook=True):
            return refused
        return {"status": c.QUEUED_NEXT_TURN, "detail": f"queued for the chat's next turn through the Cursor hook "
                                                        f"({extra})", "via_hook": True}

    # -- replies -------------------------------------------------------------------------------------
    def _progress(self, record: dict) -> tuple[str, Optional[str], dict]:
        """Observe without sending. Cursor distinguishes a historical take from current placement."""
        program, mark, corr_id = record["program"], record.get("pre_send_watermark") or {}, record["corr_id"]
        if program == "codex":
            return codex.reply_progress(record, self.outbox)
        if program in ("claude_code", "antigravity"):
            observe = claude_code.progress if program == "claude_code" else antigravity.progress
            state, reply, observed = observe(mark, corr_id, record["session_id"])
            if state in ("queued", "running") and not c.letter_taken(record, observed):
                state = "unconfirmed"  # neither adapter observes a native queue entry for this exact letter
            return state, reply, observed
        if program == "cursor":
            if not record.get("via_hook"):
                return cursor.progress(record["session_id"], mark, corr_id)
            observed = mark.copy()
            state, reply = self._hook_progress(record, observed)
            if state == "replied":
                observed.update(took=True, turn_effect="separate")
            if state == "running" and not c.letter_taken(record, observed):
                state = "unconfirmed"
            return state, reply, observed
        return "running", None, mark

    def _late_take(self, record: dict) -> bool:
        """One more look for the take a finished watch never confirmed. Only proof counts, and nothing is written."""
        if c.letter_fate(record) != c.WATCH_ENDED:
            return False
        try:
            if record["program"] == "codex":
                return codex.observe_take(record)
            if record.get("via_hook"):  # its claim went when the watch ended; the exact input in the chat still tells
                mark = dict(record.get("pre_send_watermark") or {})
                cursor.letter_answer(record["session_id"], mark)
            else:
                mark = self._progress(record)[2]
            return c.letter_taken(record, mark)
        except Exception:  # noqa: BLE001 - a chat that cannot be read proves nothing
            return False

    def _hook_progress(self, record: dict, observed: Optional[dict] = None) -> tuple[str, Optional[str]]:
        """Look for exact input and its own final words after our claim's proven follow-up boundary."""
        if state := self._cursor_claim_status(record):
            return state, None
        state, text = cursor.letter_answer(record["session_id"], observed if observed is not None else
                                          dict(record.get("pre_send_watermark") or {}))
        return (state, text) if state in ("replied", "running") else ("ambiguous", None)

    def _check(self, record: dict, *, carrier: str, live: Optional[threading.Event] = None) -> dict:
        """Advance one record that ``carrier`` holds. ``inline`` keeps an answer for the caller's result; ``watcher``
        keeps it for ``desktop_agent_read`` by the task that asked and leaves the room a pointer. ``live`` is the
        latch of the watcher run that looks. Reading the chat and masking its answer can outlast that run (Off, a
        reload), so the look asks the latch again after each: once its run ended it writes nothing, hands nothing
        over and points at nothing, and the run that serves by then looks again. Of two looks at one answer only
        the one whose write moved the record hands its report over or points at it."""
        corr_id = record["corr_id"]
        inline_peer = carrier == "inline" and c.peer_now(record)

        def lease_live(row: dict) -> bool:
            return float(row.get("lease") or 0) > time.time()

        if inline_peer and not lease_live(record):
            return self._take_expired_inline(record, time.time()) or self._get(corr_id)

        def advance(**changes):
            # The transcript look or SQLite lock may outlast the lease. A new reply lease cannot revive it.
            done = self.outbox.transition(corr_id, states={WAITING}, by=carrier,
                                          where=lease_live if inline_peer else None, **changes)
            if done is None and inline_peer:
                self._take_expired_inline(record, time.time())
            return done

        def step(**changes):
            return advance(**changes) or self._get(corr_id)

        def ended(**changes):
            """An outcome that ends the hook's part, or None when another look or carrier moved the record first.
            The hook's claim goes only once the record holds that outcome: a write that fails, or one another
            carrier won, leaves the claim, so the next look still finds the proven turn instead of a lost letter."""
            done = advance(**changes)
            if done is not None:
                self._finish_hook(done)
            return done

        def settle(**changes):
            return ended(**changes) or self._get(corr_id)

        if carrier == "watcher" and (withdrawn := ungranted_sidecar(record)):
            # Older watchers could still grant in WAITING. Close only the row that still lacks that grant.
            closed = self.outbox.transition(corr_id, states={WAITING}, by=carrier,
                                            where=lambda row: bool(ungranted_sidecar(row)), **withdrawn)
            return closed or self._get(corr_id)
        if record.get("state") == POSTING:
            if unproved := unproved_reply(record):  # earlier unproved answers are kept inert
                return self.outbox.transition(corr_id, states={POSTING}, **unproved) or self._get(corr_id)
            if not record.get("late_report"):  # kept by an earlier version for a room post: kept for reading instead
                return self.outbox.transition(corr_id, states={POSTING}, state=REPLIED, delivered_by="kept_for_read",
                                              post_body=None) or self._get(corr_id)
            return self._return(record, live)
        # The watch window's end is decided after a look, never instead of one: an answer written while this computer
        # slept or the watcher was off is still found, and the letter ends on what that last look saw.
        socket = c.cursor_socket(record)
        peer = record["program"] in ("claude_code", "antigravity")  # includes watches predating delivery modes
        late, mark, text, why = expired(record), record.get("pre_send_watermark") or {}, None, ""
        for _ in range(_LAST_LOOKS if late else 1):  # the last look reads on while the chat's record still moves
            before = mark
            try:
                state, reply, mark = self._progress({**record, "pre_send_watermark": mark})
                text = c.redact(reply or "", limit=None) if state == "replied" else None  # whole: reads cut it
            except MaskingFailed:  # never the unmasked words, whichever side masks (Antigravity masks as it reads):
                # the answer stays owed from the mark it was found after (one past it would hide it from later looks)
                state = "unmasked"
                taken = c.letter_taken(record, mark)
                mark = {**before, **({"took": True} if taken else {}),
                        **({"turn_effect": mark["turn_effect"]} if taken and mark.get("turn_effect") else {})}
                if socket:  # this look found an answer it could not mask: the look before it keeps no reason here
                    mark = {key: value for key, value in mark.items() if key != "why"}
            except Exception as exc:
                state, mark, why = "unread", before, str(exc)
                if socket:
                    mark, why = {**mark, "why": f"check failed: {type(exc).__name__}"}, type(exc).__name__
            if _over(live):
                return record
            # Cursor spent the prompt budget in this snapshot. Do not multiply it by retrying on progress or a gap.
            if record["program"] == "cursor" and mark.pop(cursor.PROMPT_LOOKED, False):
                break
            if mark == before or (state not in ("queued", "queued_held", "running") and not (
                    state == "unconfirmed" and peer)):
                break
        if state == "unread" and not late and not socket:
            return {**record, "last_error": f"check failed: {why}"}
        if state == "replied" and not text:  # a turn that ended without words: nothing stands in for an answer
            state, mark = "interrupted", {**mark, "closed": "no_text"}
        moved = {"pre_send_watermark": mark} if mark != record.get("pre_send_watermark") else {}
        if state == "steered":
            if c.letter_taken(record, mark):
                return settle(state=STEERED, status=c.DELIVERED_STEERED, last_error="", lease=0, **moved)
            state = "unconfirmed"  # a steer label without its take cannot turn into a positive receipt
        if not record.get("missed_now") and c.missed_now(record, state if socket else "", mark):
            moved["missed_now"] = True
        if state == "interrupted":
            return settle(state=FAILED, **_interruption(record, mark), **moved)
        if state == "ambiguous":
            reason = mark.get("why") if socket else None
            if c.peer_now(record) and not c.letter_taken(record, mark):
                # before any take: the letter's placement stands and the timing fact is recorded
                return settle(state=FAILED, missed_now=True, last_error="the chat's answer could not be tied to "
                              "this letter and no take of it was confirmed; nothing was forwarded or resent", **moved)
            return settle(state=FAILED, status=c.REPLY_AMBIGUOUS, last_error=(reason or "the chat's answer could not "
                          "be tied to this letter") + "; nothing was forwarded or resent", **moved)
        if state == "lost":
            return step(state=EXPIRED, status=c.FAILED, at_expiry="unclaimed", last_error=(
                "the Cursor hook got permission, but its claim is gone and no take was confirmed"
                if record.get("granted_at") else "the letter left the queue undelivered (expired or withdrawn before "
                                                 "the chat's next turn)"))
        if late and state != "replied":
            at = ("answer_unmasked" if state == "unmasked" else "started" if state in ("running", "held")
                  or mark.get("seen") else "unread" if state == "unread" else "unclaimed")
            taken = c.letter_taken(record, mark)
            if socket and state in ("queued", "queued_held", "unread", "taken"):
                at = state
            elif at == "unclaimed" and taken:
                at = "taken"
            unread = f"; the last look could not read the chat: {why}"[:240] if state == "unread" else ""
            reason = mark.get("why") if socket and state != "unread" else None
            status = c.cursor_observed_status(state, taken) if socket else c.FAILED
            return settle(state=EXPIRED, status=status, at_expiry=at,
                          last_error=_ENDED[at] + (f"; {reason}" if reason else unread), **moved)
        if socket or record.get("via_hook") and state in ("running", "unconfirmed"):
            if state != "replied":
                error = _UNMASKED if state == "unmasked" else ""
                if state in ("unconfirmed", "taken", "unread"):
                    error = f"{mark.get('why') or 'nothing observed'}; watched, not resent"
                status = c.cursor_observed_status(state, c.letter_taken(record, mark))
                return step(status=status, last_error=error, **moved) if (
                    moved or record.get("status") != status or record.get("last_error") != error) else record
            moved["last_error"] = ""
        if state == "unmasked":
            if c.peer_now(record) and c.letter_taken(record, mark) and record.get("status") == c.SENT_UNCONFIRMED:
                moved["status"] = c.DELIVERED_WAITING
            return step(last_error=_UNMASKED, **moved) if moved or record.get("last_error") != _UNMASKED else record
        if record.get("last_error") == _UNMASKED or state not in ("queued", "queued_held") and not (
                state == "unconfirmed" and peer) and (
                record.get("status") == c.SENT_UNCONFIRMED or (record.get("pre_send_watermark") or {}).get("why")):
            moved = {**moved, "last_error": ""}  # masked on this look, or the chat showed where the letter is
        if state == "held" or state == "queued_held" and record.get("status") == c.QUEUED_NEXT_TURN:
            return step(status=c.QUEUED_HELD, **moved) if record.get("status") != c.QUEUED_HELD or moved else record
        if state == "queued" and record["program"] == "codex" and record.get("status") == c.QUEUED_HELD:
            return step(status=c.QUEUED_NEXT_TURN, **moved)
        if state == "running" and record.get("status") in (c.QUEUED_NEXT_TURN, c.QUEUED_HELD, c.SENT_UNCONFIRMED):
            return step(status=c.DELIVERED_WAITING, **moved)
        if state != "replied":
            return step(**moved) if moved else record
        proof = c.REPLY_PROOFS[record["program"]]
        returns = bool(record.get("call_ref") and self.late_result)
        if carrier == "inline" and not returns:
            # No reference, so nothing can confirm that this call's result was saved: the answer ends in that result
            # and stays kept under the letter's id, with no pointer and no second delivery.
            return settle(state=REPLIED, status=c.DELIVERED_REPLIED, reply_text=text, replied_at=now_iso(),
                          reply_delivered_at=now_iso(), delivered_by="inline", proof=proof, **moved)
        if returns:  # pinned before the first attempt; every retry repeats it
            # An answer inside the wait goes into its send's result, but only the host knows whether that result was
            # saved (a worker can die right after this commit). So its report is owed like a later one: with the
            # sender until ``lease``, then with the watcher, which asks the host with it (``_return``).
            owed = ended(state=POSTING, status=c.DELIVERED_REPLIED, reply_text=text, replied_at=now_iso(),
                         late_report=reports.late_report({**record, **moved}, text)[0], proof=proof, **moved,
                         **({"lease": time.time() + _ACK_GRACE_SEC} if carrier == "inline" else {}))
            if owed is None or carrier != "watcher":  # another look's report to hand over, or its sender's result
                return owed or self._get(corr_id)
            return self._return(owed, live)
        kept = ended(state=REPLIED, status=c.DELIVERED_REPLIED, reply_text=text, replied_at=now_iso(),
                     delivered_by="kept_for_read", proof=proof, **moved)
        return self._keep(kept, live=live) if kept else self._get(corr_id)

    def _return(self, record: dict, live: Optional[threading.Event] = None) -> dict:
        """Hand the pinned report to the host once; retry only that report while the host asks to. For an answer its
        send's result already holds, the host's ``tool_result`` confirms that saved result and hands nothing over
        again; while that result is not saved yet it asks to wait, and a result that never was saved is refused,
        which keeps the answer for its room like any other refusal. A look whose run ended (``live``) hands nothing
        over, and a refusal that came after that end or while this skill is not the one switched on is Off's, not
        the recipient's: the report stays owed to the next run."""
        corr_id = str(record["corr_id"])
        if not self._host_ok() or _over(live):
            return record  # Panic, or this look's run ended: nothing is handed over (the host would refuse it too)
        try:
            code, body = self.late_result({"call_ref": record["call_ref"], **record["late_report"]})
        except Exception as exc:  # unreachable host: the same report later
            code, body = 0, {"code": "retry", "detail": str(exc)[:200]}
        if code == 200 and body.get("ok") is True:
            delivery = str(body.get("delivery") or "")
            inline = delivery == "tool_result"  # delivered when its send returned; only confirmed now
            return self.outbox.transition(
                corr_id, states={POSTING}, state=REPLIED, delivered_by="inline" if inline else "late_result",
                late_delivery=delivery, last_error="",
                reply_delivered_at=(record.get("replied_at") if inline else "") or now_iso()) or self._get(corr_id)
        if code in (0, 429) or code >= 500:
            wait = float(body.get("retry_after_s") or LATE_RETRY_SEC)
            self._next_check[corr_id] = (time.monotonic() + max(1.0, min(wait, 300.0)), 0)
            return self.outbox.transition(corr_id, states={POSTING}, last_error=f"return waits: {code or 'no host'} "
                                          f"{body.get('code') or ''}".strip()) or self._get(corr_id)
        if _over(live) or not self._skill_ok():
            return record
        kept = self.outbox.transition(corr_id, states={POSTING}, state=REPLIED, delivered_by="kept_for_read")
        return self._keep(kept, f"not returned: {code} {body.get('code') or ''}".strip(), live) if kept \
            else self._get(corr_id)

    def _room_still(self, record: dict) -> Optional[bool]:
        """Is the room recorded for a letter (or for a notice owed to it, ``notices.py``) still the room of the work
        that sent it, by the host's current placement of that work: closed, reopened or moved, it is not. Without a
        host reader or a task to ask about, the record stands; a placement that cannot be read is neither (None)."""
        task_id = str(record.get("origin_task_id") or "")
        if not self.room or not task_id:
            return True
        try:
            return _where(self.room(task_id)) == (record.get("return_to") or {})
        except Exception:
            return None

    def _finish_hook(self, record: dict) -> None:
        """Forget a hook letter's slot and claim; called once its record durably holds how it ended."""
        if record.get("via_hook"):
            self.outbox.drop_cursor(record["session_id"], record["corr_id"])

    def _log(self, level: str, message: str) -> None:
        """The host's log, ``(level, message)``; a log that fails never stops the watcher."""
        try:
            self.log(level, message)
        except Exception:  # noqa: BLE001 - logging is best effort here
            pass


def _whole_number(value: Any, default: int, low: int, high: Optional[int]) -> Optional[int]:
    """A number a reader or send argument names: whole int, integral float or digits. None if malformed."""
    if value is None or value == "":
        return default
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        value = int(value.strip())
    if type(value) is not int:
        return None
    return max(low, value if high is None else min(high, value))


def _call_ref(ctx: Any) -> str:
    """The host's private reference for this exact send (``POST /late_result``); '' when it gave none."""
    try:
        return str(getattr(ctx, "call_ref", "") or "")
    except Exception:  # an older host or a context without one: the answer stays readable here
        return ""


def _where(place: Any) -> dict:
    """The host's placement of a work as a return address: its open Project in that room's current incarnation, Main,
    or ``{}`` for no local room."""
    if not isinstance(place, dict):
        return {}
    if place.get("project_id"):
        return {"project_id": str(place["project_id"]), "incarnation": str(place.get("incarnation") or "")}
    return {"chat_id": 1} if type(place.get("chat_id")) is int and place["chat_id"] == 1 else {}


def _workspace(program: str, target: dict) -> str:
    if program in ("codex", "claude_code"):
        return str(target.get("cwd") or "")
    if program == "antigravity":
        return antigravity._workspace(target.get("workspace_uris"))
    return c.local_path(((target.get("workspace") or {}).get("workspacePaths") or [""])[0])


def _masked_title(program: str, target: dict) -> str:
    """The chat's title as our record keeps it: another program's words, masked, and none when they cannot be."""
    try:
        return c.redact(str(target.get("name") or target.get("title") or ""))
    except MaskingFailed:
        return ""
