"""The four tools and what the reply watcher does with an answer, over the per-program adapters.

A send is: refuse what cannot be delivered (typed status, nothing sent) → record ``pending_send`` → one transport
call → wait inline for the answer in the recipient's own store. Each answer has one carrier (``store.transition``):
the send while it waits inline (the answer returns in that call's result, to the exact work that asked), else the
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
read in parts of ``REPLY_PAGE_CHARS`` (``reply_offset``); a part says what it leaves out and the call that reads on.

Every step that cannot be taken back (a transport's send, a queue slot, a change to another program's settings) asks
the call's Stop, Panic and whether the skill is still admitted here (turned off or removed while a call runs, it acts
no more) immediately before it. Who may be handed a waiting letter (the watcher's epoch and grants, withdrawal, a
connection's enable and disable) and the watcher's own run are ``authority.Authority``, which this service composes.
"""
from __future__ import annotations

import pathlib
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from ouroboros.secret_masking import MaskingFailed

from . import antigravity, claude_code, codex, connect, cursor
from . import common as c
from .authority import _SOURCE_GONE, Authority, _over, fence
from .notices import Notices
from .store import (ACTIVE, EXPIRED, FAILED, PENDING_SEND, POSTING, REPLIED, WAITING, Outbox, expired, new_corr_id,
                    now_iso)

DEFAULT_WAIT_SEC = 25
MAX_WAIT_SEC = 90
TOOL_TIMEOUT_SEC = 120
_TOOL_MARGIN_SEC = 15  # the send returns this long before the host's tool timeout, whatever its transport took
WATCH_TTL_SEC = {"cursor": 86400, "codex": 86400, "claude_code": 86400}
DEFAULT_TTL_SEC = 3600
LATE_RETRY_SEC = 30
_ACK_GRACE_SEC = 10  # how long the host has to save a result that holds an answer before the watcher asks it
LATE_TEXT_MAX = 8000  # the host's report limit
REPLY_PAGE_CHARS = c.MAX_REPLY_CHARS  # one read's share of a kept answer; the answer itself is kept whole
LIST_TEXT_CHARS = 12_000  # one listing's sessions, shared by the programs it covers (the host's page is 15,000)
_REASONS = {"claude_code": claude_code.REASON_CODE}
_WAITING = (c.DELIVERED_WAITING, c.QUEUED_NEXT_TURN, c.QUEUED_HELD)
_DELIVERED = ("ok", c.DELIVERED_REPLIED, *_WAITING)  # unconfirmed is not success, but can carry a no-answer receipt
_UNMASKED = "the chat answered, but the answer's secrets could not be masked; it is kept out and looked at again"
_NO_TEXT = ("the chat's turn on this letter ended without any words; nothing stands in for an answer and nothing was "
            "resent (the chat's own turns show what it did)")
_LAST_LOOKS = 8  # the looks the last one, at the watch window's end, may take in a row while the chat's record moves
_ENDED = {  # how a watch that ran out ends, by what its last look saw (the record's ``at_expiry``)
    "unclaimed": "no turn on this letter was seen in the chat before the watch window ended; nothing was resent",
    "started": "the chat's turn on this letter began and gave no final answer before the watch window ended",
    "answer_unmasked": "the chat answered, but its secrets could not be masked before the watch window ended",
    "unread": "the watch window ended with no answer seen"}


def failed(result: Any) -> bool:
    """A result that says nothing was delivered or changed as asked (the plugin marks it ``ok: false``)."""
    return isinstance(result, dict) and str(result.get("status") or "") not in _DELIVERED


def tool_call(name: str, args: str) -> str:
    """One of this skill's tools as a model can call it: the callable name the host registered for it
    (``connect.tool_name``), which ends in the tool's own name, with its arguments."""
    return f"{connect.tool_name(name)}({args})"


class Service(Notices, Authority):
    def __init__(self, state_dir: Any, *,
                 notify: Optional[Callable[[Optional[str], str, str, str], tuple[int, dict]]] = None,
                 stop_state: Optional[Callable] = None, panic: Optional[Callable[[], bool]] = None,
                 late_result: Optional[Callable[[dict], tuple[int, dict]]] = None,
                 origin: Optional[Callable[[dict], str]] = None, room: Optional[Callable[[str], dict]] = None,
                 panic_quiet: Optional[Callable[[], bool]] = None, log: Optional[Callable] = None,
                 admitted: Optional[Callable[[], bool]] = None, installation: str = "") -> None:
        self.state_dir = pathlib.Path(state_dir)
        self.installation = str(installation or "")  # this Ouroboros's data folder: a letter's return recipe names it
        self.outbox = Outbox(self.state_dir)
        self.notify = notify  # the host's keyed POST /project-notice: (http status, body)
        self.stop_state = stop_state  # the Stop of the tool call running here; a watcher thread reads ``unbound``
        self.panic = panic  # the installation's Panic, readable anywhere in this server
        self.late_result = late_result  # the host's POST /late_result: (http status, body)
        self.origin = origin  # the host's reading of a letter's sending work: '' may go, 'held' or 'gone'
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

    def _max_hops(self) -> int:
        try:
            return max(1, min(c.HARD_MAX_HOPS, int(self._settings().get("max_hops") or c.DEFAULT_MAX_HOPS)))
        except (TypeError, ValueError):
            return c.DEFAULT_MAX_HOPS

    # -- list / read ---------------------------------------------------------------------------------
    def list(self, program: str = "all", workspace_path: str = "", include_closed: bool = False,
             limit: int = 20, after: str = "") -> dict:
        limit = max(1, min(50, int(limit or 20)))
        names = c.PROGRAMS if program in ("", "all") else (program,)
        if any(name not in c.PROGRAMS for name in names):
            return {"status": c.FAILED, "error": f"unknown program {program!r}"}
        position = _position(after) if after else None
        if after and (position is None or len(names) != 1):
            return {"status": c.FAILED, "error": "after is the position a listing of one program returned "
                                                 "(its next.after); give it with that program"}
        if position is not None and position[0] != names[0]:
            return {"status": c.FAILED, "error": f"this position belongs to the {position[0]} listing; list "
                                                 f"{names[0]} again without after"}
        position = position[1:] if position else None
        # Each adapter chooses this folder's chats past this position by id, folder and time before it reads,
        # masks or previews anything, and reads one page: Codex and Antigravity page through their stores
        # (``c.keyset_page``), Claude Code and Cursor through the chats their programs name (``_pager``).
        keep = (lambda s: _within(s.get("workspace_path"), workspace_path)) if workspace_path else None
        select = _pager(keep, position, limit)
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
            call = [f"program={name!r}", *([f"workspace_path={workspace_path!r}"] if workspace_path else []),
                    *(["include_closed=True"] if include_closed else []), f"limit={limit}"]
            found[name] = _listed(result, LIST_TEXT_CHARS // len(names), name, call)
        return {"status": "ok", "programs": found}

    def _hook_road(self, settings: dict, declined: set) -> str:
        """Whether a send may use Cursor's next-turn hook, from one reading of the person's choices and the hook
        itself: ``enabled``, ``on_first_send`` (a send's automatic enable would add it) or ``off``
        (``connect.cursor_road``)."""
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
        if record:
            program, session_id = record["program"], record["session_id"]
        session_id = str(session_id or "").strip()
        if program not in c.PROGRAMS or not session_id:
            return {"status": c.FAILED, "error": "give (program, session_id) or correlation_id"}
        if earlier is not None and program == "cursor":
            return {"status": c.FAILED, "error": "Cursor keeps only a chat's latest turn here: there is nothing "
                                                 "before it to read"}
        if record and not self._same_room(ctx, record):
            # A letter is read in the room that sent it (its work, or that room's later reader); elsewhere only its
            # state, never its answer or the chat's turns by way of the letter's reference.
            return {"status": "ok", "program": program, "session_id": session_id, "correlation": {
                **{k: record.get(k) for k in ("corr_id", "state", "status", "created_at") if record.get(k)},
                "answer_kept_for": f"the room that sent it ({record.get('room') or 'unknown'})"}}
        out = {"status": "ok", "program": program, "session_id": session_id}
        kept = record is not None and record.get("reply_text") not in (None, "")
        if record:  # before the chat's turns, so a long or unreadable transcript never hides the kept answer
            out["correlation"] = {k: record.get(k) for k in (
                "corr_id", "state", "status", "last_error", "at_expiry", "created_at", "reply_delivered_at",
                "delivered_by", "late_delivery", "pointer") if record.get(k) not in (None, "")}
            if record.get("state") == WAITING or record.get("at_expiry"):  # until when the chat is looked at, or was
                out["correlation"]["watched_until"] = record.get("expires_at")
            if kept:
                out["correlation"].update(_reply_page(str(record["reply_text"]), str(record["corr_id"]), offset))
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
                elif kept:
                    out["turns_unavailable"] = str(exc)[:300]  # the kept answer still stands
                else:
                    raise
            if isinstance(out.get("earlier"), int):  # the chat's own position, never a kept answer's reply_offset
                address = f"correlation_id={correlation_id!r}" if record else f"program={program!r}, session_id={session_id!r}"
                out["earlier"] = {"before": out["earlier"], "next": tool_call(
                    "desktop_agent_read", f"{address}, before={out['earlier']}")}
        if record:
            if (check_reply is None or check_reply) and record.get("state") == WAITING:
                try:  # a look only: nothing written, nothing posted
                    seen, reply, _ = self._progress(record)
                except MaskingFailed:  # an adapter that masks as it reads: never the unmasked words
                    seen, reply = "unmasked", None
                    out["correlation"]["observed_reply_withheld"] = "its secrets could not be masked"
                except Exception as exc:
                    seen, reply = f"unknown ({exc})", None
                out["correlation"]["observed"] = seen
                if reply:
                    try:
                        out["correlation"]["observed_reply"] = c.redact(reply)
                    except MaskingFailed:  # never the unmasked words
                        out["correlation"]["observed_reply_withheld"] = "its secrets could not be masked"
        return out

    # -- send ----------------------------------------------------------------------------------------
    def send(self, ctx: Any, program: str, session_id: str, message: str, wait_sec: int = DEFAULT_WAIT_SEC,
             reply_to_correlation_id: str = "") -> dict:
        started, notices = time.monotonic(), []
        wait = _whole_number(wait_sec, DEFAULT_WAIT_SEC, 0, MAX_WAIT_SEC)
        if wait is None:  # read before anything is looked up, connected, changed or sent
            return _result(c.FAILED, f"wait_sec must be a whole number of seconds from 0 to {MAX_WAIT_SEC}; nothing "
                                     "was changed or sent")
        if not self._may_act():  # before any lookup, connection or setting change
            return _result(c.FAILED, f"{self._halt()}; nothing was changed or sent")
        session_id, ref = str(session_id or "").strip(), _call_ref(ctx)
        previous = self.outbox.get(reply_to_correlation_id) if reply_to_correlation_id else None
        same = (previous or {}).get("program") == program and (previous or {}).get("session_id") == session_id
        profile = str((previous or {}).get("profile") or "") if same and program == "claude_code" else ""
        # A confirmed send stays confirmed even if its automatic reply was ambiguous or never came.
        confirmed = previous and (not failed(previous) or previous.get("transport_status") == c.DELIVERED_WAITING)
        unbound = same and program == "claude_code" and not (profile and confirmed)
        result = (_result(c.FAILED, "the earlier Claude letter does not prove delivery in a named profile; nothing sent")
                  if unbound else self._send(ctx, program, session_id, str(message or ""), wait,
                                             previous, notices, started, ref, profile))
        if ref:
            result.setdefault("late_answer", None)  # the host distinguishes no inline answer from an absent result
        if reply_to_correlation_id:
            result["reply_to"] = {"correlation_id": reply_to_correlation_id,
                                  "basis": "declared" if unbound or not previous else "our_letter" if same else "other_chat"}
        if notices:  # connections this send changed (the room was told) or could not make
            result["settings_changed"] = notices
        return result

    def _send(self, ctx: Any, program: str, session_id: str, message: str, wait_sec: int,
              previous: Optional[dict], notices: list, started: float, ref: str, profile: str) -> dict:
        if program not in c.PROGRAMS:
            return _result(c.FAILED, f"unknown program {program!r}")
        if not message.strip() or len(message) > c.MAX_MESSAGE_CHARS:
            return _result(c.FAILED, f"message must be 1..{c.MAX_MESSAGE_CHARS} characters")
        hop = int((previous or {}).get("hop") or 0) + 1  # counted from our own records, never from message text
        if hop > self._max_hops():
            return _result(c.LOOP_LIMIT_REACHED, f"hop {hop} exceeds max_hops {self._max_hops()}")
        origin = self._origin(ctx)
        if origin.get("unavailable"):  # before any setting change, queue slot or send: no room could take an answer
            return _result(c.FAILED, "this work's Project is closed or its room could not be confirmed "
                                     f"({origin['unavailable']}); nothing was sent")
        target, refusal, extra = self._target(program, session_id, origin, notices, profile=profile)
        if refusal:
            return {**_result(refusal, extra), **({"reason_code": _REASONS[program]} if
                                                  refusal == c.TRANSPORT_UNVERIFIED and program in _REASONS else {})}
        corr_id = new_corr_id()
        workspace = _workspace(program, target)
        text = c.signed_text(message, room=origin["room"], corr_id=corr_id, hop=hop, program=program,
                             session_id=session_id, workspace=workspace, installation=self.installation)
        ttl = WATCH_TTL_SEC.get(program, DEFAULT_TTL_SEC)
        self.outbox.begin(
            corr_id=corr_id, program=program, session_id=session_id, session_title=_masked_title(program, target),
            workspace_path=workspace, return_to=origin["return_to"], origin_task_id=origin["task_id"],
            room=origin["room"], hop=hop,  # the letter's digest before any effect: a send cut short keeps it too
            pre_send_watermark={**self._watermark(program, target), "letter_sha256": c.letter_digest(text)},
            expires_at=(datetime.now(timezone.utc) + timedelta(seconds=ttl)).isoformat(timespec="seconds"),
            idempotency_key=f"peer-reply:{corr_id}", call_ref=ref,
            **({"profile": target["canonical"]} if target.get("canonical") else {}))  # a follow-up goes only there
        if not self._may_act():
            self.outbox.transition(corr_id, states={PENDING_SEND}, state=FAILED, status=c.FAILED,
                                   last_error="stopped before sending")
            return _result(c.FAILED, f"{self._halt()} before sending; nothing was sent", corr_id)
        sent = self._transport(program, target, text, corr_id, origin, extra, notices)
        status, detail = sent["status"], sent["detail"]
        budget = started + TOOL_TIMEOUT_SEC - _TOOL_MARGIN_SEC - time.monotonic()
        wait = max(0.0, min(float(wait_sec), budget))
        ids = sent.get("ids") or {}
        mark = {**self._get(corr_id).get("pre_send_watermark", {}),
                **({"sent_turn_id": ids["turn_id"], "sent_message_id": ids["message_id"]} if ids else {})}
        waiting = status in (*_WAITING, c.SENT_UNCONFIRMED)  # a send without a receipt is watched, never resent
        recorded = self.outbox.transition(
            corr_id, states={PENDING_SEND}, state=WAITING if waiting else FAILED, status=status,
            sent_at=now_iso(), transport_status=status, transport_detail=detail,
            last_error="" if status in _WAITING else detail,
            via_hook=bool(sent.get("via_hook")), pre_send_watermark=mark,
            **({"native_message_id": sent["native_message_id"]} if sent.get("native_message_id") else {}),
            lease=time.time() + wait + 5)
        if recorded is None:  # someone ended the letter meanwhile (a disable, Panic, its work's Stop): say that
            current = self._get(corr_id)
            return _result(str(current.get("status") or c.FAILED),
                           str(current.get("last_error") or "the letter's record changed while it was being sent; "
                               "its outcome is not confirmed and nothing was resent"), corr_id)
        if not waiting:
            return _result(status, detail, corr_id)
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            time.sleep(1.0)
            if not self._running():  # Stop or Panic: stop waiting; the watcher holds the letter and acts on nothing
                break
            current = self._get(corr_id)
            if current.get("carrier") != "inline" or current.get("state") != WAITING:
                break
            current = self._check(current, carrier="inline")
            if current.get("carrier") == "inline" and (current.get("state") == POSTING or (
                    current.get("state") == REPLIED and current.get("delivered_by") == "inline")):
                return self._answered(current, detail if status in _WAITING else "")  # an answer proves the arrival
            if current.get("state") != WAITING or current.get("status") == c.QUEUED_HELD:
                break
        self.outbox.transition(corr_id, states=ACTIVE, by="inline", carrier="watcher", lease=0)
        current = self._get(corr_id)
        out = _result(str(current.get("status") or status), str(current.get("last_error") or detail), corr_id)
        if current.get("state") in ACTIVE:
            out["note"] = ("A later answer comes back to this work through the host, if it still reads (else to a "
                           "local reply turn in this room)" if ref else "A later answer is kept for this room")
            out["note"] += "; " + tool_call("desktop_agent_read", f"correlation_id='{corr_id}'") + " shows it."
            out["watched_until"] = current.get("expires_at")  # the last look at the chat happens then
        return out

    def _answered(self, record: dict, detail: str) -> dict:
        """The result of a send whose answer came inside its wait. Without the host's reference it is the answer's
        first part (``_reply_page``). With one it is the answer's one report, its text once: the host confirms a
        present answer only in a result it saved whole, so the result stays as small as that report (a longer
        answer is cut there, and ``reply_part`` names the call that reads on from the kept one), and
        ``late_answer`` is never null for an answer that is here."""
        corr_id, reply = str(record["corr_id"]), str(record.get("reply_text") or "")
        out = _result(c.DELIVERED_REPLIED, detail, corr_id)
        report = record.get("late_report") or (self._report(record, reply) if record.get("call_ref") else None)
        if not report:
            return {**out, **_reply_page(reply, corr_id, 0)}
        kept = _report_text(reply, corr_id)[1]
        if kept < len(reply):
            out["reply_part"] = {"from": 0, "to": kept, "of": len(reply), "next": tool_call(
                "desktop_agent_read", f"correlation_id='{corr_id}', reply_offset={kept}")}
        return {**out, "late_answer": report}

    def _get(self, corr_id: str) -> dict:
        return self.outbox.get(corr_id) or {"corr_id": corr_id}

    def _origin(self, ctx: Any) -> dict:
        """The room that asked and where a later answer may go: its Project, Main, or (any other room) nowhere but
        ``desktop_agent_read``. The host's current placement of the calling work decides (``room``), as it does for
        ``POST /late_result``: the call's own snapshot can be stale, and a hidden, unknown or unreadable room is
        never Main. Work without a local room keeps its letters to itself, in a bucket of its own task; a Presence or
        other conversation keeps its conversation's bucket. A Project that is not open now, or a placement that
        cannot be read, is neither: ``unavailable`` says why, no address is given, and ``_send`` refuses."""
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
        return {"return_to": where, "task_id": task_id, "room": room}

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

    def _host_ok(self) -> bool:
        """The installation's Panic (any thread); an unreadable answer is Panic."""
        if not self.panic:
            return True
        try:
            return not self.panic()
        except Exception:
            return False

    def _live_epoch(self) -> str:
        """The epoch the running watcher answers with right now, '' when it does not answer or may not grant."""
        answer = fence.ask(self.state_dir, {"op": "ping"})
        return str(answer.get("epoch") or "") if answer.get("ok") is True else ""

    def _target(self, program: str, session_id: str, origin: dict,
                notices: list, *, profile: str = "") -> tuple[Optional[dict], str, str]:
        if program == "claude_code":
            return claude_code.target(session_id, **({"profile": profile} if profile else {}))
        if program == "codex":
            return codex.target(session_id)
        if program == "antigravity":
            enable = "enable with " + tool_call("desktop_agent_connect",
                                                "program='antigravity_sidecar', action='enable'")
            try:
                declined = self._declined("antigravity_sidecar")
            except connect.ConnectError as exc:  # the person's choices unread: never sent as if they allowed it
                return None, c.FAILED, f"{exc}; nothing sent"
            if declined:  # the person's disable outranks a listener that still runs
                return None, c.ADAPTER_NOT_CONNECTED, f"the Antigravity sidecar was disabled; {enable}"
            row, refusal = antigravity.target(session_id, self.state_dir)
            if refusal == c.ADAPTER_NOT_CONNECTED and self._live_epoch() \
                    and self._auto_connect("antigravity_sidecar", origin, notices):  # no grant, no setting changed
                for _ in range(10):
                    if antigravity.bridge_ready(self.state_dir):
                        break
                    time.sleep(1.0)
                row, refusal = antigravity.target(session_id, self.state_dir)
            if refusal:
                return row, refusal, enable if refusal == c.ADAPTER_NOT_CONNECTED else ""
            epoch = self._live_epoch()
            if not epoch:
                return None, c.ADAPTER_NOT_CONNECTED, ("the skill's watcher in the running Ouroboros does not grant "
                                                       "sends now (stopped, Panic or off); nothing sent")
            return {**row, "authority_epoch": epoch}, "", ""
        row, refusal, reason = cursor.target(session_id)
        if refusal:
            return None, refusal, reason
        if reason:  # Windows' pipe, a socket proven absent or an interface it lacks (cursor.other_road): the hook
            return self._cursor_hook_target(session_id, reason, origin, notices)
        return row, "", ""

    def _auto_connect(self, target: str, origin: dict, notices: list) -> bool:
        """On first need, add only our entry and back up the old file. ``connect`` checks the person's choices
        again under lock and asks ``may_act`` at each write. Before replacing a file it records the notice key
        and room, so startup can tell the owner even if this process dies (``connect.owed_notices``).

        Only real changes, including partial ones, earn one passive notice (``_notice``, no model turn).
        The result repeats its words and adds the paths, copy and any error. No change: result only."""
        try:
            settings = self._settings()
        except connect.ConnectError as exc:  # the person's choices unread: nothing is connected by itself
            notices.append({"text": f"Could not connect {target} automatically: {exc}"})
            return False
        if not settings.get("auto_connect", True) or target in (settings.get("declined") or []) \
                or not self._may_act():
            return False
        key = f"desktop-agents-settings.{target}.{new_corr_id()}"  # one change, one notice, one key for good
        owed = {"key": key, **self._settings_room(origin)} if self.notify else None
        done = connect.run_action(target, "enable", self.state_dir, may_act=self._may_act, automatic=True, owed=owed)
        ok, facts = done.get("status") == "ok", {"changes": done["changes"]} if done.get("changes") else {}
        if ok:
            text = connect.change_notice(target, done)
        elif facts or done.get("changed"):
            text = connect.partly_notice(target)
            facts = {"error": str(done.get("error") or ""), **facts}
        else:
            notices.append({"text": f"Could not connect {target} automatically: {done.get('error')}"})
            return False
        if text:  # another program's file really changed: told once
            notices.append({"text": text, "notice": self._notice(origin, key, text[:400]), **facts})
        return ok

    def _cursor_hook_target(self, session_id: str, reason: str, origin: dict,
                            notices: list) -> tuple[Optional[dict], str, str]:
        if refusal := cursor.local_session(session_id):  # before any setting change or queue slot
            return None, refusal, f"{reason}; Cursor's own records hold no open chat with this exact id"
        epoch = self._live_epoch()
        if not epoch:
            return None, c.ADAPTER_NOT_CONNECTED, (f"{reason}; the skill's watcher in the running Ouroboros does not "
                                                   "grant hook letters now, so no hook may act")
        if not connect.cursor_status(self.state_dir).get("enabled"):
            self._auto_connect("cursor_hooks", origin, notices)
        if not connect.cursor_status(self.state_dir).get("enabled"):
            drifted = cursor.lacks(reason)  # by the reason's kind, never a word of the system's own message
            return None, c.PROTOCOL_UNSUPPORTED if drifted else c.ADAPTER_NOT_CONNECTED, (
                f"{reason}; next-turn delivery needs "
                + tool_call("desktop_agent_connect", "program='cursor_hooks', action='enable'"))
        if self._chat_holds_letter(session_id):
            return None, c.FAILED, "an earlier Ouroboros message to this chat still waits for its next turn"
        meta = cursor._meta(session_id)
        return {"sessionId": session_id, "hook": True, "authority_epoch": epoch, "title": str(meta.get("title") or ""),
                "workspace": {"workspacePaths": list(meta.get("workspacePaths") or [])}}, "", reason

    def _chat_holds_letter(self, session_id: str) -> bool:
        """Does the chat still hold a hook letter? A waiting slot whose letter is over (its record ended, or the work
        that wrote it is proven gone) is withdrawn first, so an obsolete letter never refuses a new one. A letter a
        hook claimed, one whose work is held and one whose work cannot be read keep the chat."""
        taken = str((self.outbox.cursor_slot(session_id, claimed=True) or {}).get("corr_id") or "")
        if taken and (self.outbox.get(taken) or {}).get("state") not in (PENDING_SEND, WAITING):
            self.outbox.drop_cursor(session_id, taken)  # a claim left behind after its record durably ended
        corr_id = str((self.outbox.cursor_slot(session_id) or {}).get("corr_id") or "")
        if corr_id:
            record = self.outbox.get(corr_id)
            over = record is None or record.get("state") not in (PENDING_SEND, WAITING)
            if (over or self._source_state(record) == "gone") \
                    and self.outbox.withdraw_cursor(session_id, corr_id) and not over:
                self.outbox.transition(corr_id, states={PENDING_SEND, WAITING}, state=EXPIRED, status=c.FAILED,
                                       last_error=_SOURCE_GONE)
        return self.outbox.cursor_pending(session_id)

    def _source_state(self, record: dict) -> str:
        """The host's reading of the work that wrote ``record``: '' (its answer would still be taken), 'held' or
        'gone'; a reading that fails is 'held', so its letter is neither handed over nor dropped. A letter with the
        host's reference is read there together with its room. One a Project or Main sent without a reference has
        that room only in our record, so the host's current placement of its work (``room``, one lookup) is compared
        with it here: closed, reopened or moved is 'gone'. A letter kept in a bucket of work without a local room is
        that work's only while it still has none (the same lookup): an earlier version put the letters of a closed or
        unreadable Project there too, so a Project, Main or closed placement now is 'gone'."""
        if not self.origin:
            return ""
        try:
            state, where = str(self.origin(record) or ""), record.get("return_to") or {}
            task_id = str(record.get("origin_task_id") or "")
            if state or record.get("call_ref") or not where or not self.room or "local" in where and not task_id:
                return state
            place = self.room(task_id)
            if "local" in where:
                if not isinstance(place, dict):
                    return "held"
                return "gone" if _where(place) or place.get("unavailable") else ""
            return "" if _where(place) == where else "gone"
        except Exception:
            return "held"

    def _watermark(self, program: str, target: dict) -> dict:
        try:
            return {"codex": codex.watermark, "antigravity": antigravity.watermark, "claude_code": claude_code.watermark,
                    "cursor": cursor.watermark}[program](target)
        except Exception:
            return {}

    def _transport(self, program: str, target: dict, text: str, corr_id: str, origin: dict, extra: str,
                   notices: list) -> dict:
        if program == "claude_code":  # its preparation takes up to a minute: Stop is asked again at the true send
            status, detail = claude_code.send(target, text, cwd=str(self.state_dir), may_act=self._may_act)
            return {"status": status, "detail": detail}
        if program == "codex":
            status, detail = codex.send(target, text)
            queued = codex.receipt_id(detail) if status == c.QUEUED_NEXT_TURN else ""
            return {"status": status, "detail": detail, **({"native_message_id": queued} if queued else {})}
        if program == "antigravity":
            epoch = str(target["authority_epoch"])
            if refused := self._admit("antigravity_sidecar", corr_id, authority_epoch=epoch):
                return refused
            status, detail = antigravity.send(target, text, room=origin["room"], state_dir=self.state_dir,
                                              corr_id=corr_id, epoch=epoch)
            return {"status": status, "detail": detail}
        if not target.get("hook"):
            status, detail, incompatible, ids = cursor.send(target, text)
            if not incompatible:  # sent, unknown, refused or too large: never a second road
                return {"status": status, "detail": detail, "ids": ids}
            target, refusal, why = self._cursor_hook_target(str(target["sessionId"]), detail, origin, notices)
            if refusal:  # the hook road's own reason (it names the socket's too): what the caller can act on
                return {"status": refusal, "detail": why or detail}
            extra = detail
        epoch = str(target["authority_epoch"])

        def queue() -> Optional[dict]:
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
        """``(state, reply, mark)``; state is queued, running, held, replied, interrupted, ambiguous or lost."""
        program, mark, corr_id = record["program"], record.get("pre_send_watermark") or {}, record["corr_id"]
        if program == "codex":
            return codex.progress(mark, corr_id)
        if program == "claude_code":
            return claude_code.progress(mark, corr_id)
        if program == "antigravity":
            return antigravity.progress(mark, corr_id, record["session_id"])
        if program == "cursor" and record.get("via_hook"):
            return (*self._hook_progress(record), mark)
        if program == "cursor":
            return cursor.progress(record["session_id"], mark, corr_id)
        return "running", None, mark

    def _hook_progress(self, record: dict) -> tuple[str, Optional[str]]:
        """The answer is the follow-up generation our claim started: the one generation the hook pinned after the
        claim, whose ``stop`` has ``loop_count`` one higher (Cursor's own follow-up accounting, seen in a live hook
        log), completed. Its words come only from the chat's own store: the final words of the turn whose input is
        exactly our letter, unless the store records it as failed or interrupted (``cursor.letter_answer``); while
        the store still records that turn as running (the stop came first), the watcher reads it again. Anything else
        is ambiguous, never another turn's words; the chat can still answer by the signed reply recipe the letter
        carries. The hook claims by renaming the slot and writes the claim's facts afterwards: a letter is lost only
        when neither place names it on a second look (``Outbox.cursor_letter``), and a claim whose facts are not
        written yet is a turn still running, whatever an older observation beside it says."""
        where, claim, seen = self.outbox.cursor_letter(record["session_id"], record["corr_id"])
        if claim is None:
            return where, None  # queued, or lost
        if "claim_loop" not in claim or "loop" not in seen:
            return "running", None
        if seen["loop"] != int(claim.get("claim_loop") or 0) + 1 or seen.get("status") != "completed":
            return "ambiguous", None
        state, text = cursor.letter_answer(record["session_id"], record.get("pre_send_watermark") or {})
        return (state, text) if state in ("replied", "running") else ("ambiguous", None)

    def _check(self, record: dict, *, carrier: str, live: Optional[threading.Event] = None) -> dict:
        """Advance one record that ``carrier`` holds. ``inline`` keeps an answer for the caller's result; ``watcher``
        keeps it for ``desktop_agent_read`` by the task that asked and leaves the room a pointer. ``live`` is the
        latch of the watcher run that looks. Reading the chat and masking its answer can outlast that run (Off, a
        reload), so the look asks the latch again after each: once its run ended it writes nothing, hands nothing
        over and points at nothing, and the run that serves by then looks again. Of two looks at one answer only
        the one whose write moved the record hands its report over or points at it."""
        corr_id = record["corr_id"]

        def step(**changes):
            return self.outbox.transition(corr_id, states={WAITING}, by=carrier, **changes) or self._get(corr_id)

        def ended(**changes):
            """An outcome that ends the hook's part, or None when another look or carrier moved the record first.
            The hook's claim goes only once the record holds that outcome: a write that fails, or one another
            carrier won, leaves the claim, so the next look still finds the proven turn instead of a lost letter."""
            done = self.outbox.transition(corr_id, states={WAITING}, by=carrier, **changes)
            if done is not None:
                self._finish_hook(done)
            return done

        def settle(**changes):
            return ended(**changes) or self._get(corr_id)

        if record.get("state") == POSTING:
            if not record.get("late_report"):  # kept by an earlier version for a room post: kept for reading instead
                return self.outbox.transition(corr_id, states={POSTING}, state=REPLIED, delivered_by="kept_for_read",
                                              post_body=None) or self._get(corr_id)
            return self._return(record, live)
        # The watch window's end is decided after a look, never instead of one: an answer written while this computer
        # slept or the watcher was off is still found, and the letter ends on what that last look saw.
        late, mark, text, why = expired(record), record.get("pre_send_watermark") or {}, None, ""
        for _ in range(_LAST_LOOKS if late else 1):  # the last look reads on while the chat's record still moves
            before = mark
            try:
                state, reply, mark = self._progress({**record, "pre_send_watermark": mark})
                text = c.redact(reply or "", limit=None) if state == "replied" else None  # whole: reads cut it
            except MaskingFailed:  # never the unmasked words, whichever side masks (Antigravity masks as it reads):
                # the answer stays owed from the mark it was found after (one past it would hide it from later looks)
                state, mark = "unmasked", before
            except Exception as exc:
                state, mark, why = "unread", before, str(exc)
            if _over(live):
                return record
            if mark == before or state not in ("queued", "running"):
                break
        if state == "unread" and not late:
            return {**record, "last_error": f"check failed: {why}"}
        if state == "replied" and not text:  # a turn that ended without words: nothing stands in for an answer
            state, mark = "interrupted", {**mark, "closed": "no_text"}
        moved = {"pre_send_watermark": mark} if mark != record.get("pre_send_watermark") else {}
        if state == "interrupted":
            if mark.get("closed") == "authentication_failed":  # the chat's own sign-in; no other account is tried
                return settle(state=FAILED, status=c.AUTH_REQUIRED, last_error="the chat could not answer: its own "
                              "sign-in failed; nothing was resent and no other account is used", **moved)
            return settle(state=FAILED, status=c.FAILED, last_error=_NO_TEXT if mark.get("closed") == "no_text" else
                          "the chat's turn on this letter was interrupted or failed; no later turn is taken as its "
                          "answer, and nothing was resent", **moved)
        if state == "ambiguous":
            return settle(state=FAILED, status=c.REPLY_AMBIGUOUS, last_error="the chat's answer could not be tied to "
                          "this letter (a later turn, or an interrupted one); nothing was forwarded", **moved)
        if state == "lost":
            return step(state=EXPIRED, status=c.FAILED, at_expiry="unclaimed", last_error="the letter left the queue "
                        "undelivered (expired or withdrawn before the chat's next turn)")
        if late and state != "replied":
            at = ("answer_unmasked" if state == "unmasked" else "started" if state in ("running", "held")
                  or mark.get("seen") else "unread" if state == "unread" else "unclaimed")
            unread = f"; the last look could not read the chat: {why}"[:240] if state == "unread" else ""
            return settle(state=EXPIRED, status=c.FAILED, at_expiry=at, last_error=_ENDED[at] + unread, **moved)
        if state == "unmasked":
            return record if record.get("last_error") == _UNMASKED else step(last_error=_UNMASKED)
        if record.get("last_error") == _UNMASKED or (state != "queued" and record.get("status") == c.SENT_UNCONFIRMED):
            moved = {**moved, "last_error": ""}  # masked on this look, or the chat showed that it has the letter
        if state == "held":
            return step(status=c.QUEUED_HELD, **moved) if record.get("status") != c.QUEUED_HELD or moved else record
        if state == "running" and record.get("status") in (c.QUEUED_NEXT_TURN, c.QUEUED_HELD, c.SENT_UNCONFIRMED):
            return step(status=c.DELIVERED_WAITING, **moved)
        if state != "replied":
            return step(**moved) if moved else record
        returns = bool(record.get("call_ref") and self.late_result)
        if carrier == "inline" and not returns:
            # No reference, so nothing can confirm that this call's result was saved: the answer ends in that result
            # and stays kept under the letter's id, with no pointer and no second delivery.
            return settle(state=REPLIED, status=c.DELIVERED_REPLIED, reply_text=text, replied_at=now_iso(),
                          reply_delivered_at=now_iso(), delivered_by="inline", **moved)
        if returns:  # pinned before the first attempt; every retry repeats it
            # An answer inside the wait goes into its send's result, but only the host knows whether that result was
            # saved (a worker can die right after this commit). So its report is owed like a later one: with the
            # sender until ``lease``, then with the watcher, which asks the host with it (``_return``).
            owed = ended(state=POSTING, status=c.DELIVERED_REPLIED, reply_text=text, replied_at=now_iso(),
                         late_report=self._report(record, text), **moved,
                         **({"lease": time.time() + _ACK_GRACE_SEC} if carrier == "inline" else {}))
            if owed is None or carrier != "watcher":  # another look's report to hand over, or its sender's result
                return owed or self._get(corr_id)
            return self._return(owed, live)
        kept = ended(state=REPLIED, status=c.DELIVERED_REPLIED, reply_text=text, replied_at=now_iso(),
                     delivered_by="kept_for_read", **moved)
        return self._keep(kept, live=live) if kept else self._get(corr_id)

    def _report(self, record: dict, text: str) -> dict:
        """The one report this answer is returned as (in the result of the send that waited for it, or by ``POST
        /late_result``): letter id, author label, text."""
        corr_id = str(record["corr_id"])
        label = (f"{c.DISPLAY.get(record.get('program', ''), 'Desktop agent')} chat "
                 f"{c.short_id(record.get('session_id', ''))}, answering Ouroboros letter {corr_id}")
        return {"report_id": corr_id, "label": label[:240], "text": _report_text(text, corr_id)[0]}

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


def _result(status: str, detail: str = "", corr_id: str = "") -> dict:
    out = {"status": status}
    if detail:
        out["detail"] = detail
    if corr_id:
        out["correlation_id"] = corr_id
    return out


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


def _whole_number(value: Any, default: int, low: int, high: Optional[int]) -> Optional[int]:
    """The whole number an argument names (an int, an integral float or plain digits; ``default`` for none), kept
    within ``low``..``high``; None for anything else, which its caller refuses before it acts."""
    if value is None or value == "":
        return default
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        value = int(value.strip())
    if type(value) is not int:
        return None
    return max(low, value if high is None else min(high, value))


def _position(after: Any) -> Optional[list]:
    """A listing position (``next.after``) as its ``[program, time..., session_id]``; None for anything else."""
    import json
    try:
        found = json.loads(str(after))
    except ValueError:
        return None
    ok = isinstance(found, list) and len(found) in (3, 4) and isinstance(found[0], str) and isinstance(found[-1], str)
    return found if ok and all(isinstance(v, (int, float, str)) and not isinstance(v, bool) for v in found) else None


def _pager(keep: Optional[Callable[[dict], bool]], after: Optional[list], limit: int) -> Callable:
    """The ``select`` of an adapter whose program names its chats in one answer: of its light rows (``session_id``,
    ``workspace_path``), those in the folder, then (each given its ``_pos`` by ``position`` when the adapter orders
    by something it must look up) those past the position, newest first; ``(one page, the position the next page
    starts after, or None)``. A position of another listing raises."""
    def select(rows: list[dict], position: Optional[Callable[[dict], list]] = None) -> tuple[list, Optional[list]]:
        found = [r for r in rows if keep is None or keep(r)]
        for row in found if position else ():
            row["_pos"] = position(row)
        try:
            found = sorted((r for r in found if after is None or r["_pos"] < after), key=lambda r: r["_pos"],
                           reverse=True)
        except TypeError:
            raise ValueError("this position belongs to another listing; list again without after") from None
        return found[:limit], (found[limit - 1]["_pos"] if len(found) > limit else None)
    return select


def _listed(result: dict, room: int, program: str, call: list) -> dict:
    """One program's listing as the tool returns it: its sessions within ``room`` characters (at least one), and
    when the listing goes on, the position and call that continue it (``next``), placed before the sessions so a
    result cut at its end still says how to go on: past the last session shown while more match, or past the last
    chat read when the search for a folder's chats stopped at its bound (``next.note``; a page may then be empty)."""
    import json
    sessions, resume, scanned = list(result.pop("sessions", None) or []), result.pop("next", None), \
        result.pop("scanned", 0)
    positions, kept, used = [s.pop("_pos", None) for s in sessions], [], 0
    for session in sessions:
        size = len(json.dumps(session, ensure_ascii=False, default=str))
        if kept and used + size > room:
            break
        kept.append(session)
        used += size
    if len(kept) < len(sessions):  # more of this page than its text bound holds
        resume, scanned = positions[len(kept) - 1], 0
    if resume is not None:
        after = json.dumps([program, *resume], ensure_ascii=False, separators=(",", ":"))
        result["next"] = {"after": after, "call": tool_call("desktop_agents_list", ", ".join(
            [*call, f"after={after!r}"])), **({"note": f"this call read {scanned} chats without finding more of "
                                                       "this folder's; older ones may still match"}
                                              if scanned else {})}
    result["sessions"] = kept
    return result


def _reply_page(text: str, corr_id: str, offset: int) -> dict:
    """One read's share of a kept answer: ``reply_text`` from ``offset``, at most ``REPLY_PAGE_CHARS``; when that is
    not the whole answer, ``reply_part`` says which characters these are, how many the answer has and the call that
    reads on."""
    page = text[offset:offset + REPLY_PAGE_CHARS]
    if len(page) == len(text):
        return {"reply_text": page}
    end = offset + len(page)
    part: dict = {"from": offset, "to": end, "of": len(text)}
    if end < len(text):
        part["next"] = tool_call("desktop_agent_read", f"correlation_id='{corr_id}', reply_offset={end}")
    return {"reply_part": part, "reply_text": page}  # the part first: a cut result still says how to read on


def _report_text(text: str, corr_id: str) -> tuple[str, int]:
    """``text`` as one report holds it, and how many of its characters that keeps: all of it, or as many as fit
    ``LATE_TEXT_MAX`` with a tail that says what it leaves out and the call that reads the kept answer."""
    if len(text) <= LATE_TEXT_MAX:
        return text, len(text)
    kept = LATE_TEXT_MAX
    for _ in range(4):  # the tail names what it leaves out, which depends on its own length
        tail = (f"\n[cut: {len(text) - kept} more characters of {len(text)}. A reply turn can only finish, so "
                "an ordinary task in the room that sent this letter reads the whole answer in parts with "
                + tool_call("desktop_agent_read", f"correlation_id='{corr_id}'") + "]")
        if kept == LATE_TEXT_MAX - len(tail):
            break
        kept = LATE_TEXT_MAX - len(tail)
    return text[:kept] + tail, kept


def _workspace(program: str, target: dict) -> str:
    if program in ("codex", "claude_code"):
        return str(target.get("cwd") or "")
    if program == "antigravity":
        return antigravity._workspace(target.get("workspace_uris"))
    return c.local_path(((target.get("workspace") or {}).get("workspacePaths") or [""])[0])


def _title(program: str, target: dict) -> str:
    return str(target.get("name") or target.get("title") or "")


def _masked_title(program: str, target: dict) -> str:
    """The chat's title as our record keeps it: another program's words, masked, and none when they cannot be."""
    try:
        return c.redact(_title(program, target))
    except MaskingFailed:
        return ""


def _within(path: Any, base: str) -> bool:
    """``path`` is ``base`` or inside it, by whole path components of this platform's paths (Windows: drive letters,
    either slash, case-folded); a ``file:`` URI on either side is read as the local folder it names."""
    import ntpath
    import posixpath
    from pathlib import PurePosixPath, PureWindowsPath
    path, base = c.local_path(path), c.local_path(base)
    if not path or not base:
        return False
    flavour, pure = (ntpath, PureWindowsPath) if c.windows() else (posixpath, PurePosixPath)
    a, b = (pure(flavour.normcase(flavour.normpath(x))) for x in (path, base))
    return a == b or b in a.parents
