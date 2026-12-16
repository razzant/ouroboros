"""Cursor 3.33+ (Grok Build agent host): the same-user daemon socket first, the global next-turn hook second.

Socket path (the owner's choice): ``~/.grok/agent-host-daemon/daemon.sock`` (Connect JSON over HTTP/2, see
``h2c``). It wakes an idle chat and leaves the unsent composer draft alone, because it never touches the editor.
Rules kept here:

* never present a ``clientInstanceId`` and never ``AttachSession`` a person's chat; the daemon resolves the owning
  window itself;
* the chat keeps the model its person chose: ``SendMessage`` does not inherit it, and without one the daemon runs
  its own default and erases the chat's saved choice, so the letter repeats that choice as ``requestedModel`` from
  the chat's fresh ``ListSessions`` row (``_requested_model``: only ``modelId``, ``maxMode`` and parameter
  ``id``/``value``, never a top-level ``modelId``, credentials or another model). The last saved choice doesn't
  show unsent picker changes or which key Cursor will use (BYOK). Without one, the send says it relies on Cursor's
  default, naming no model;
* never the vendor desktop bridge (``composer.desktopBridge.sendMessage``), which clears the composer draft;
* a refusal of this sender's rights (the operating system's, an HTTP 401/403 or the daemon's own code, in the
  handshake or at send) is ``access_refused`` and ends the send; only a socket proven absent (nothing listens there,
  by the connection's own error) or an interface this daemon explicitly lacks (``lacks``) lets the next-turn hook
  carry the letter (``other_road``); anything else without a clear answer (a socket not this user's private one, a
  timeout even before connecting, another error or status, a malformed answer) fails the send with nothing changed;
* on Windows the daemon listens on a named pipe, not this socket, so the next-turn hook carries every letter there;
* a chat id is used only when it is exactly a folder name of the daemon's store, never normalised into another's;
* right before a send the daemon is asked for that chat again (``session_row``) and a letter goes only where that
  look admits it (``admission``). An ordinary letter (``SendMessage``) needs an idle chat that runs, queues and holds
  back nothing (behind a running turn it would wait unseen; a held letter would join its turn): a busy one is refused
  with its running turn's id, and the sender waits and sends again itself. A letter sent now (``now_for``: exactly
  the running turn its sender may interrupt) is one ``SendAction`` with delivery ``NOW`` while that turn still runs
  alone: Cursor stops it and starts the letter's turn, or by its person's setting folds the letter into it. The
  daemon compares nothing, so a later turn may be the one stopped. Only an ordinary letter may take the hook;
* a chat is named a Send Now target (``read``'s ``running_turn_id``, ``admission``'s hint) only while exactly its one
  turn runs alone with nothing queued: never an idle row's residual running id, never a chat with queued work, and
  never a stale daemon row of a chat its own metadata archives (``_placement`` proves nothing of such a row);
* once a request may have gone out, a timeout or unknown outcome is ``sent_unconfirmed``: never a second copy, by
  the socket or through the hook;
* the receipt's ``deliveredAs`` is kept (``_receipt``), with ``model_default`` when no saved model went along.
  ``QUEUE`` or ``NOW`` is acceptance only, so a look right after places our turn as every later look does
  (``_placement``); ``INTERRUPTED`` also stopped the running turn, said loudly; ``STEERED`` folded the letter into it
  (``reply_ambiguous``, taken); any other mode leaves the turn ``sent_unconfirmed``, watched by its ids.

Replies are read passively from the chat's own ``session.sqlite``, read-only and one snapshot a look (``_look``:
the root its manifest names, else ``meta.json``'s, and the letters held back, ``cursor_history.held``), so watching never attaches.
The latest and its bounded index identify the exact letter by digest and its ``messageId`` when known. A reply
requires its own completed run and no other input in that run, including an adjacent input-only turn. The hook's
own completed follow-up can certify a legacy latest turn without a run record. The daemon's session-wide outcome
cannot certify any such turn for a socket letter. Its exact running ID can prove current placement; an old run
record cannot. An interruption can carry the letter forward, even across an idle interval; watch without resending,
until a later distinct execution completed without it in a whole, ordered store and the idle daemon keeps nothing of
it (``cursor_history._displaced``): then the letter ends ``ambiguous``, taken and unanswered, and only once that end
is recorded does the chat take letters again.

Cursor has no separate role for another agent's message: the signed letter is the chat's ordinary user input (by
the socket or as the hook's follow-up), and the chat keeps its own sandbox, tool policy and approval mode (the letter
grants nothing).
"""
from __future__ import annotations

import errno
import json
import os
import pathlib
import re
import stat
import uuid
from typing import Callable, Optional

from . import common as c
from . import cursor_history as history
from . import h2c

PROGRAM = "cursor"
SERVICE = "agent.v1.AgentHostService/"
SCHEMA_REVISION = "1"
REQUIRED_CAPABILITIES = ("agent_host_list_all_workspaces.v1", "last_turn_outcome.v1", "http_compatibility.v1")
# A refusal of this sender's rights ends the send: no hook fallback routes around it (the owner's rule). An interface
# this daemon does not offer, or a shape it rejects, is an incompatible transport: the next-turn hook may carry it.
_RIGHTS = ("unauthenticated", "permission_denied")
_INCOMPATIBLE = ("unimplemented", "invalid_argument")
# The daemon's AgentHostSendDelivery and session status as its JSON names them (Cursor 3.33.38's daemon, read
# statically): NOW is only asked for, never answered locally; QUEUE is any accepted turn, running or waiting.
QUEUE_DELIVERY = c.QUEUE_DELIVERY
NOW_DELIVERY, STEERED_DELIVERY, INTERRUPTED_DELIVERY = (
    "AGENT_HOST_SEND_DELIVERY_" + mode for mode in ("NOW", "STEERED", "INTERRUPTED"))
IDLE, BUSY, AWAITING = ("AGENT_HOST_SESSION_STATUS_" + state for state in ("IDLE", "RUNNING", "AWAITING_INPUT"))
_STATES = {IDLE: "idle", BUSY: "busy", AWAITING: "held"}
_DENIED_HTTP = (401, 403)
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
PREVIEW_CHARS = 200  # a listing's preview: steps are decoded only until it is filled
NAMED_PIPE = "Cursor's agent-host daemon on Windows listens on a named pipe; the next-turn hook carries letters"


def daemon_dir() -> pathlib.Path:
    return c.operator_home() / ".grok" / "agent-host-daemon"


def socket_path() -> pathlib.Path:
    return daemon_dir() / "daemon.sock"


def installed() -> bool:
    return daemon_dir().exists() or (c.operator_home() / ".cursor").exists()


def _call(method: str, body: dict, timeout: float = 10.0) -> tuple[int, object]:
    return h2c.unary(str(socket_path()), SERVICE + method, body, timeout=timeout)


def _refused(status: int, body: object) -> bool:
    """An answer that refuses this sender's rights (HTTP or the daemon's own code), never an incompatible one."""
    return status in _DENIED_HTTP or (isinstance(body, dict) and str(body.get("code") or "") in _RIGHTS)


_UNCLEAR = "no clear answer from Cursor's daemon"  # no other road: nothing changed or sent
_ABSENT = "daemon socket absent (Cursor not running)"
_DRIFTED = "daemon protocol drifted"
_LACKS = ("daemon schema handshake refused:", "ListSessions refused:", "SendMessage refused:")
_NOBODY = (errno.ENOENT, errno.ENOTDIR, errno.ECONNREFUSED, errno.EAFNOSUPPORT)  # nothing listens: absent


def lacks(reason: str) -> bool:
    """Whether ``reason`` is an interface this daemon explicitly lacks: a well-formed schema mismatch, or an answer
    whose code says so (``_INCOMPATIBLE``, or HTTP 404 without one, as Connect reads it)."""
    return reason.startswith((_DRIFTED, *_LACKS))


def other_road(reason: str) -> bool:
    """Whether ``reason`` lets the next-turn hook carry the letter: Windows' named pipe, a socket proven absent, or
    an interface this daemon lacks (``lacks``). A refusal of rights and anything unclear never do."""
    return reason.startswith((NAMED_PIPE, _ABSENT)) or lacks(reason)


def _absent(exc: BaseException) -> bool:
    """A call whose connection never opened because nothing listens at the socket or this platform has no Unix
    sockets, as the connecting call's own error says (``H2Error.__cause__``: ``_NOBODY``). A timeout or another
    error says nothing of the kind."""
    cause = exc.__cause__ if isinstance(exc, h2c.H2Error) and exc.sent is False else None
    return isinstance(cause, OSError) and cause.errno in _NOBODY


def _unreachable(exc: Exception, what: str) -> str:
    """Why a call got no answer: a refusal of this user's rights; a socket proven absent (``_absent``); else a call
    without a clear answer (``_UNCLEAR``), whether or not it left."""
    if getattr(exc, "denied", False) or isinstance(exc, PermissionError):
        return f"access refused: {what}: {exc}"
    return f"{_ABSENT if _absent(exc) else _UNCLEAR}: {what}: {exc}"


def _code(status: int, body: object) -> str:
    """Only a protocol refusal can justify a second road. A transient HTTP status takes precedence."""
    if status not in (400, 404, 501):
        return ""
    code = body.get("code") if isinstance(body, dict) else None
    if status == 404 and not code:
        return "unimplemented"
    return code if isinstance(code, str) else ""


def _unexpected(status: int, body: object, what: str) -> str:
    """Why an answer was not the expected one: a refusal of rights; ``what`` refused, an interface this daemon
    explicitly lacks (``_code`` in ``_INCOMPATIBLE``); else any other status or a malformed answer (``_UNCLEAR``)."""
    kind = "access refused" if _refused(status, body) else f"{what} refused" if _code(status, body) in _INCOMPATIBLE \
        else _UNCLEAR
    return f"{kind}: {status} {c.redact(body, 200)}"


def gate() -> str:
    """'' when the socket is ours and speaks the expected schema with the needed capabilities, else the reason:
    ``access refused: ...`` for a refusal of this user's rights, which no other route may work around; one that lets
    the next-turn hook carry the letter (``other_road``); any other fails the send with nothing changed."""
    if c.windows():
        return NAMED_PIPE
    path = socket_path()
    try:
        info = path.lstat()
    except PermissionError as exc:
        return f"access refused: cannot look at the daemon socket: {exc}"
    except (FileNotFoundError, NotADirectoryError):
        return _ABSENT
    except OSError as exc:  # a failing disk or another error proves no absence
        return f"{_UNCLEAR}: cannot look at the daemon socket: {exc}"
    if not hasattr(os, "getuid") or not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid() \
            or info.st_mode & 0o077:
        return "daemon socket is not a private socket of this user"
    try:
        # The handshake must restate the daemon's local-loop mode, which differs between installs: try the
        # desktop app's mode, then the other one. Neither changes the daemon; a mismatch is only refused.
        for local_loop in (True, False):
            status, body = _call("GetDaemonInfo", {"expectedApiSchemaRevision": SCHEMA_REVISION,
                                                   "allowNewerSchema": False,
                                                   "desiredLocalLoopEnabled": local_loop}, timeout=5.0)
            if _refused(status, body) or not (isinstance(body, dict)
                                              and "local_loop_enabled mismatch" in str(body.get("message"))):
                break
    except (h2c.H2Error, OSError) as exc:
        return _unreachable(exc, "daemon handshake failed")
    if status != 200 or not isinstance(body, dict):
        return _unexpected(status, body, "daemon schema handshake")
    revision, capabilities = body.get("apiSchemaRevision"), body.get("capabilities", [])  # an empty list may be omitted
    if not isinstance(revision, (str, int)) or not str(revision).isascii() or not str(revision).isdecimal() \
            or not isinstance(capabilities, list) \
            or not all(isinstance(cap, str) and cap and cap.strip() == cap for cap in capabilities):
        return f"{_UNCLEAR}: the daemon schema handshake answered without a readable revision and capabilities"
    missing = [cap for cap in REQUIRED_CAPABILITIES if cap not in capabilities]
    if str(revision) != SCHEMA_REVISION or missing:
        return f"{_DRIFTED} (revision {revision}, missing {missing})"
    return ""


def _list(body: dict) -> tuple[list[dict], str]:
    try:
        status, answer = _call("ListSessions", body)
    except (h2c.H2Error, OSError) as exc:
        return [], _unreachable(exc, "ListSessions failed")
    if status != 200 or not isinstance(answer, dict):
        return [], _unexpected(status, answer, "ListSessions")
    rows = [] if answer.get("sessions") is None else answer["sessions"]
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("sessionId"), str)
                                             and r["sessionId"] for r in rows):
        return [], f"{_UNCLEAR}: ListSessions answered without a readable list of chats"
    return rows, ""


def list_sessions(session_id: str = "", *, include_archives: bool = False) -> tuple[list[dict], str]:
    """This user's chats from the daemon, or none and the reason (``gate``'s). An answer without a readable list,
    or with any row that is not a chat with its id, is unclear; only a list that is empty or omitted is no chats.
    With ``session_id`` the daemon is asked for that chat alone, archived or not; only a daemon that lacks that
    question (``lacks``) or answers it without that chat is asked for all of them, once. With ``include_archives``
    the broad question asks for the archived chats too, and a daemon that lacks that flag (``lacks``) is asked
    once more without it; a refusal of rights is never retried."""
    reason = gate()
    if reason:
        return [], reason
    if session_id:
        rows, reason = _list({"allWorkspaces": True, "sessionId": session_id, "limit": 1, "includeArchived": True})
        if not lacks(reason) and (reason or any(r["sessionId"] == session_id for r in rows)):
            return rows, reason
    elif include_archives:
        rows, reason = _list({"allWorkspaces": True, "includeArchived": True})
        if not lacks(reason):
            return rows, reason
    return _list({"allWorkspaces": True})


def _session_dir(session_id: str) -> Optional[pathlib.Path]:
    """The chat's own folder in the daemon's store, only for an id that is exactly such a folder name."""
    sid = str(session_id or "")
    return daemon_dir() / "sessions" / sid if _ID.fullmatch(sid) else None


def _meta(session_id: str) -> dict:
    folder = _session_dir(session_id)
    try:
        return json.loads((folder / "meta.json").read_text("utf-8")) if folder else {}
    except (OSError, ValueError):
        return {}


def _summary(row: dict) -> dict:
    """A chat the daemon lists; an archived one (``_archived``) is closed and takes no letter."""
    paths, closed = (row.get("workspace") or {}).get("workspacePaths") or [], _archived(row)
    return {"program": PROGRAM, "session_id": row["sessionId"], "title": c.redact(row.get("title"), 200),
            "workspace_path": c.local_path(paths[0]) if paths else "", "live": True, "send_capable": not closed,
            "transport": "daemon_socket",
            "state": "closed" if closed else _STATES.get(str(row.get("status")), "unknown"),
            "last_active_at": str(row.get("updatedAt") or "")}


def _hook_rows(include_closed: bool) -> list[dict]:
    """The chats in Cursor's own session metadata, for the next-turn hook: exact ids, folders and times only (titles
    are masked for the chats shown, ``_hook_session``), nothing sent and nothing attached."""
    out = []
    for path in (daemon_dir() / "sessions").glob("*/meta.json") if (daemon_dir() / "sessions").is_dir() else []:
        meta = _meta(path.parent.name)
        sid = str(meta.get("sessionId") or "")
        if sid != path.parent.name or local_session(sid) not in ("", c.SESSION_CLOSED):
            continue
        closed = bool(meta.get("isArchived")) or bool(local_session(sid))
        if closed and not include_closed:
            continue
        paths = meta.get("workspacePaths") or []
        out.append({"session_id": sid, "workspace_path": c.local_path(paths[0]) if paths else "", "_meta": meta,
                    "_closed": closed, "_pos": [0, _ms(meta.get("updatedAtMs")), sid]})
    return out


def _ms(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _when(value: object) -> list:
    """The daemon's ``updatedAt`` as a listing position orders it: a number by its value, else its text after them
    (the metadata's own time is a number, ``[0, ms]``, so either road's chats order alike)."""
    text = str(value if value is not None else "")
    return [0, int(text)] if text.isdigit() else [1, text]


def _hook_session(light: dict, hook: str = "on_first_send") -> dict:
    meta, closed = light["_meta"], light["_closed"]
    return {"program": PROGRAM, "session_id": light["session_id"], "title": c.redact(meta.get("title"), 200),
            "workspace_path": light["workspace_path"], "live": None, "send_capable": not closed and hook != "off",
            "transport": "cursor_hook", "state": "closed" if closed else "unknown",
            "last_active_at": str(meta.get("updatedAtMs") or "")}


def hook_sessions(*, include_closed: bool = False) -> list[dict]:
    """Chats from Cursor's own session metadata, for the next-turn hook when the socket is absent or incompatible."""
    return [_hook_session(light) for light in _hook_rows(include_closed)]


_HOOK_STATUS = {"enabled": "hook_enabled", "on_first_send": "hook_on_first_send", "off": "connect_required"}


def discover(*, hook: str = "on_first_send", include_closed: bool = False,
             select: Optional[Callable[[list[dict]], tuple[list[dict], Optional[list]]]] = None) -> dict:
    """The chats ``select`` picks (a folder, a position, a page, newest first), by the socket or (without one) from
    Cursor's own metadata for the hook; only those are masked and previewed. ``include_closed`` also requests
    archives when the daemon supports that option. A chat on the hook road can be written
    to only while that road is open: ``hook`` is ``enabled``, ``on_first_send`` (a send adds it) or ``off`` (the
    person disabled it, or turned automatic connection off before it was added). The socket is its own road,
    whatever the hook's. A refusal of rights lists nothing: the hook is no way around it. A reason that opens no
    other road either (``other_road``: a daemon without a clear answer, a socket not this user's private one) shows
    Cursor's own chats and offers none of them."""
    rows, reason = list_sessions(include_archives=include_closed)
    unclear = bool(reason) and not reason.startswith("access refused") and not other_road(reason)
    hook = "off" if unclear else hook
    if reason and not reason.startswith("access refused"):
        light = _hook_rows(include_closed)
        status = "unknown" if unclear else (_HOOK_STATUS.get(hook, "connect_required") if installed()
                                            else "not_installed")
    else:
        light = [{"session_id": str(r["sessionId"]), "_row": r,
                  "_pos": [*_when(r.get("updatedAt")), str(r["sessionId"])],
                  "workspace_path": c.local_path(((r.get("workspace") or {}).get("workspacePaths") or [""])[0])}
                 for r in rows]
        if not include_closed:
            light = [s for s in light if not _archived(s["_row"])]
        status = "socket_ready" if not reason else "access_refused"
    page, resume = select(light) if select else (light, None)
    sessions = []
    for item in page:
        shown = _summary(item["_row"]) if "_row" in item else _hook_session(item, hook)
        turn = _look(item["session_id"], words=PREVIEW_CHARS)["turn"]
        shown["preview"] = c.redact((turn or {}).get("assistant") or (turn or {}).get("user") or "", 200)
        sessions.append({**shown, "_pos": item["_pos"]})
    return {"installed": installed(), "bridge_status": status, "error": reason, "sessions": sessions,
            "next": resume}


def _store(session_id: str):
    """The chat's own ``session.sqlite`` opened read-only, or None."""
    folder = _session_dir(session_id)
    db = folder / "session.sqlite" if folder else None
    try:
        return c.readonly_sqlite(db) if db and db.exists() else None
    except Exception:
        return None


def _look(session_id: str, mark: Optional[dict] = None, *, hook: bool = False, words: object = False,
          prepends: bool = False) -> dict:
    """One SQLite snapshot of the root, latest turn, held letters and any requested input or answer evidence."""
    look = {"root_id": str(_meta(session_id).get("latestRootBlobIdHex") or ""), "root": b"", "turn": None,
            "held": None, "error": "", "prepended": []}
    folder = _session_dir(session_id)
    try:
        present = bool(folder) and (folder / "session.sqlite").exists()
    except OSError as exc:
        return {**look, "error": f"the chat's store cannot be looked at: {type(exc).__name__}"}
    conn = _store(session_id) if present else None
    if conn is None:
        return {**look, "held": None if present else {},
                "error": "the chat's store cannot be opened" if present else "the chat has no store yet"}
    try:
        conn.execute("BEGIN")  # one snapshot for every read below
        items = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'ItemTable'").fetchone()
        named = history.manifest_root(conn) if items else ""
        look["root_id"] = named or look["root_id"]
        try:
            look["held"] = history.held(conn) if items else {}
        except history.Unreadable as exc:
            look["error"] = str(exc)
        head = None
        try:
            if look["root_id"]:
                look["root"] = history.blob(conn, look["root_id"])
            head = history.read_head(conn, look["root"])
            look["latest_id"] = head.latest_id
            if head.latest_id:
                look["turn"] = history.read_turn(conn, head.latest_id, words)
                if prepends:
                    look["prepended"] = history.prepended(conn, head, look["turn"])
        except history.Unreadable as exc:
            look["error"] = look["error"] or str(exc)
        if mark is not None and head is not None:
            look["letter"] = history.observe_letter(conn, look, head, mark, hook=hook, current_root=bool(named))
    except Exception as exc:  # a locked or changing store, a blob not written yet: nothing more was observed
        look["error"] = look["error"] or (str(exc) if isinstance(exc, history.Unreadable)
                                          else f"the chat's store cannot be read: {type(exc).__name__}")
    finally:
        conn.close()
    return look


def last_turn(session_id: str) -> Optional[dict]:
    """The chat's latest turn (``history.read_turn``), read-only; None when unreadable."""
    return _look(session_id, words=True)["turn"]


def letter_answer(session_id: str, mark: dict) -> tuple[str, Optional[str]]:
    """Read the hook's own completed follow-up. A hole can still fill; a displaced unfinished run cannot answer it."""
    look = _look(session_id, mark, hook=True)
    mine, state, reply, gap = look.get("letter", (None, "", None, look["error"]))
    latest = (look["turn"] or {}).get("turn_id")
    return (state, reply) if state else (
        "running" if gap or not latest or (mine or {}).get("turn_id") == latest else "ambiguous", None)


def session_row(session_id: str) -> tuple[Optional[dict], str]:
    """The daemon's fresh row for exactly this chat (``list_sessions``), or None and the reason."""
    rows, reason = list_sessions(session_id)
    return c.first(r for r in rows if r.get("sessionId") == session_id), reason


def _queue(row: dict) -> list:
    queued = row.get("queuedTurnIds")
    return [str(t) for t in queued if t] if isinstance(queued, list) else []


def _running_alone(row: dict) -> str:
    """The one target a live, non-archived row can offer; admission separately checks stored holds."""
    return str(row.get("runningTurnId") or "") if row.get("status") == BUSY and not _queue(row) else ""


def read(session_id: str, last_n: int) -> dict:
    """The latest turn as Cursor keeps it: every input its run answers in order, the input-only blocks stored right
    before it first (``cursor_history.prepended``), each masked, then the assistant words with ``answers_inputs`` when
    they follow more than one input or a steered one (mixed). The last ``last_n`` within ``c.READ_TEXT_CHARS``; ``omitted``
    counts the entries of this turn left out. Where earlier inputs may be unseen (a gap first) ``inputs_incomplete``
    says why and ``answers_inputs_at_least`` replaces the count. An archived chat (its daemon row, or without one its
    exact metadata) is closed: no running turn or queue to name. A running id is named only while its turn runs
    alone with nothing queued, the one turn ``cursor_send_now_for`` may name: never an idle row's residual id."""
    row, reason = session_row(session_id)
    look = _look(session_id, words=True, prepends=True)
    turn, entries = look["turn"], []
    blocks = [*look.get("prepended", []), *([turn] if turn else [])]
    inputs = [entry for block in blocks if "gap" not in block for entry in history.turn_inputs(block)]
    for block in blocks:
        entries += [block] if "gap" in block else [{"role": "user", "text": c.redact(entry.get("text")),
                                                     **({"steer": True} if entry.get("steer") else {})}
                                                    for entry in history.turn_inputs(block)]
    unseen = next((block["gap"] for block in blocks if "gap" in block), "")
    if turn and turn["assistant"]:
        mixed = len(inputs) > 1 or any(entry.get("steer") for entry in inputs)
        entries.append({"role": "assistant", "text": c.redact(turn["assistant"]),
                        **({"answers_inputs_at_least": len(inputs)} if unseen
                           else {"answers_inputs": len(inputs)} if mixed else {})})
    shown, used = [], 0
    for entry in reversed(entries):
        if len(shown) >= last_n or shown and used + len(entry.get("text") or "") > c.READ_TEXT_CHARS:
            break
        shown.insert(0, entry)
        used += len(entry.get("text") or "")
    closed = _archived(row) if row else bool(_meta(session_id).get("isArchived"))
    state = "closed" if closed else _STATES.get(str((row or {}).get("status")), "unknown") if row else (
        "unknown" if reason else "closed")
    out = {"state": state, "turns": shown or ([{"gap": look["error"]}] if look["error"] else []),
           "note": reason or "Cursor exposes the latest turn only"}
    if len(shown) < len(entries):
        out["omitted"] = len(entries) - len(shown)
    if unseen:
        out["inputs_incomplete"] = unseen
    if row and not closed and (running := _running_alone(row)):
        out["running_turn_id"] = running
    if row and not closed and _queue(row):
        out["queued_turns"] = len(_queue(row))
    return out


def _archived(row: dict) -> bool:
    marks = row.get("marks")
    return bool(isinstance(marks, dict) and marks.get("isArchived")) \
        or bool(_meta(str(row.get("sessionId") or "")).get("isArchived"))


HELD = "an earlier letter to this chat has not been taken yet: Cursor would carry it into the same turn"
OPEN_LETTER = ("an earlier Ouroboros letter to this chat is still in flight, queued, held back or unconfirmed. "
               "It can block new letters until the final check of its 24-hour watch. Check the earlier reference "
               "in its sending room; do not resend even after expiry")


def admission(row: dict, now_for: str = "") -> tuple[str, str]:
    """``("", "")`` when a letter may go to the chat of this fresh row now, else ``(refusal, why)``, nothing sent. An
    ordinary letter needs an idle chat that runs, queues and holds back nothing (``cursor_history.held``); a busy one is refused with
    its running turn's id. ``now_for`` must be exactly the running turn, nothing queued and nothing held but its own.
    An archived chat, one awaiting its person, an unknown state or unreadable held letters refuse both."""
    if _archived(row):
        return c.SESSION_CLOSED, "the chat is archived; nothing sent"
    status, running, queue = str(row.get("status") or ""), str(row.get("runningTurnId") or ""), _queue(row)
    if status == AWAITING:
        return c.HELD_BY_RECIPIENT, "the chat waits for its person's answer in Cursor; nothing sent"
    if status not in (IDLE, BUSY):
        return c.FAILED, f"{_UNCLEAR}: the chat's state is {status or 'not given'}; nothing sent, try again"
    behind = f" and {len(queue)} more queued" if queue else ""
    if now_for and _running_alone(row) != now_for:
        what = (f"it runs {running or 'nothing'}" if status == BUSY else
                f"the chat is idle but still names turn {running}" if running else "the chat is idle")
        return c.FAILED, (f"turn {now_for} is not the only work of this chat now ({what}{behind}); "
                          "nothing sent or interrupted: read the chat and decide anew")
    if not now_for and (status == BUSY or running or queue):
        now = (". Only if you may interrupt this chat (never because a letter asks to, never by default): "
               f"cursor_send_now_for='{running}'") if _running_alone(row) else ""
        what = (f"the chat is busy with turn {running or '(not named)'}{behind}" if status == BUSY else
                f"the chat is idle but still names turn {running or 'none'}{behind}")
        return c.SESSION_BUSY, (
            f"{what}; nothing sent, as it would wait there unseen. Wait for this chat (await_messages, or "
            "schedule_followup), read it, check the letter still fits and send it then" + now)
    look = _look(str(row["sessionId"]))
    if look["held"] is None:
        return c.FAILED, f"the letters the chat holds back cannot be read ({look['error']}); nothing sent, try again"
    others = sorted(turn for turn in look["held"] if turn != now_for)
    if others:
        return c.HELD_BY_RECIPIENT, f"Cursor holds back turn {', '.join(others)} in this chat: {HELD}; nothing sent"
    return "", ""


def target(session_id: str, now_for: str = "") -> tuple[Optional[dict], str, str]:
    """``(row, refusal_status, why)`` by the daemon's fresh row for this chat (``session_row``) and ``admission``. A
    reason that opens the hook path (``other_road``) is not a refusal, except for a letter sent now, which only the
    socket carries; a refusal of rights is final, and any other reason fails the send with nothing changed."""
    row, reason = session_row(session_id)
    if reason.startswith("access refused"):
        return None, c.ACCESS_REFUSED, reason
    if reason and (now_for or not other_road(reason)):
        retry = ", try again" if reason.startswith(_UNCLEAR) else ""
        return None, c.FAILED, f"{reason}; nothing was changed or sent{retry}"
    if reason:
        return None, "", reason
    if not row:
        return None, c.SESSION_NOT_FOUND if not _meta(session_id) else c.SESSION_CLOSED, ""
    refusal, why = admission(row, now_for)
    return (None, refusal, why) if refusal else (row, "", "")


def local_session(session_id: str) -> str:
    """Refusal status for the hook road, which no daemon vouches for: Cursor's own metadata must name exactly this
    chat, unarchived, with its store present. ``""`` when it does."""
    meta, folder = _meta(session_id), _session_dir(session_id)
    if not folder or meta.get("sessionId") != session_id:
        return c.SESSION_NOT_FOUND
    if meta.get("isArchived") or not (folder / "session.sqlite").is_file():
        return c.SESSION_CLOSED
    return ""


def watermark(row: dict) -> dict:
    """The latest turn's id before a send, including when the turn's own blob cannot be read yet."""
    look = _look(str(row["sessionId"]))
    return {"turn_id": look.get("latest_id", "")}


def _requested_model(row: dict) -> Optional[dict]:
    """The chat's saved model choice from its ``ListSessions`` row, as ``SendMessage``'s ``requestedModel``: its
    ``requestedModel`` (``modelId``, ``maxMode`` when on, parameters as ``id``/``value`` strings), else the row's
    own ``modelId``; None without either. Only a non-empty string is a model id; nothing else of the row is copied."""
    def model_id(value: object) -> str:
        return value.strip() if isinstance(value, str) else ""

    saved = row.get("requestedModel")
    model = model_id(saved.get("modelId")) if isinstance(saved, dict) else ""
    if model:
        out: dict = {"modelId": model}
        if saved.get("maxMode") is True:
            out["maxMode"] = True
        params = [{"id": p["id"], "value": p["value"]} for p in saved.get("parameters") or []
                  if isinstance(p, dict) and isinstance(p.get("id"), str) and p["id"]
                  and isinstance(p.get("value"), str)] if isinstance(saved.get("parameters"), list) else []
        if params:
            out["parameters"] = params
        return out
    model = model_id(row.get("modelId"))
    return {"modelId": model} if model else None


def now_for_refusal(program: str, value: object, current_turn_only: object) -> str:
    """Why ``cursor_send_now_for`` cannot go with this send ('' when it can): only to a Cursor chat, never with
    ``current_turn_only``, and only as a turn id exactly as the daemon gave it."""
    if program != PROGRAM or current_turn_only is True:
        return "cursor_send_now_for goes only with a Cursor chat, never with current_turn_only=true; nothing was sent"
    if not isinstance(value, str) or not value or value.strip() != value or len(value) > 200:
        return ("cursor_send_now_for must be exactly the chat's running turn id, as desktop_agent_read or a busy "
                "refusal gave it; nothing was sent")
    return ""


def send(row: dict, text: str, *, now_for: str = "", may_act: Optional[Callable[[], bool]] = None
         ) -> tuple[str, str, bool, dict]:
    """``(status, detail, incompatible_before_send, ids)`` of one letter to the chat of ``row``, asked for afresh and
    admitted (``target``) right before the one request, ``may_act`` last: ``SendMessage``, or with ``now_for`` a
    ``SendAction`` with delivery ``NOW``, carrying the chat's saved model (``_requested_model``; a refusal is never
    retried without it). ``ids`` holds the daemon's ``turn_id`` (empty when no answer said it) and our ``message_id``
    once the request may have left, with the ``receipt`` to keep (``model_default`` when no saved model went along,
    whatever the answer) and the ``mark`` (``_receipt``). Only an ordinary
    letter whose socket was proven absent before sending (``_absent``) or whose interface the daemon lacks may take the
    hook; a request that left without a conclusive receipt is ``sent_unconfirmed``, watched by its exact text and
    ``messageId``, never resent."""
    sid = str(row["sessionId"])
    fresh, refusal, why = target(sid, now_for)
    if fresh is None:  # nothing sent; only a road the next-turn hook may take (``other_road``) is incompatible
        why = why or "Cursor's daemon lists this chat no more"
        return refusal or c.FAILED, why if "; nothing" in why else f"{why}; nothing sent", not refusal, {}
    if may_act is not None and not may_act():
        return c.FAILED, "stopped before sending; nothing sent", False, {}
    message_id = str(uuid.uuid4())
    method, payload = ("SendAction", {"sessionId": sid, "delivery": NOW_DELIVERY, "action": {"userMessageAction": {
        "userMessage": {"text": text, "messageId": message_id}}}}) if now_for else \
        ("SendMessage", {"sessionId": sid, "text": text, "messageId": message_id})
    model = _requested_model(fresh)
    if model:
        payload["requestedModel"] = model
    default = {} if model else {"model_default": True}  # Cursor's default ran it and may have erased the choice
    unknown = {"turn_id": "", "message_id": message_id,  # no turn id came back: the watch has our messageId alone
               **({"receipt": default} if default else {})}
    try:
        status, body = _call(method, payload, timeout=20.0)
    except h2c.PayloadTooLarge as exc:
        return c.FAILED, f"letter too large for Cursor's socket ({exc}); nothing sent", False, {}
    except h2c.H2Error as exc:
        if exc.denied:
            return c.ACCESS_REFUSED, f"the daemon socket refused this user: {exc}; nothing sent", False, {}
        if not exc.sent:  # nothing left; only a daemon proven absent lets the hook carry an ordinary letter
            if _absent(exc):
                return c.FAILED, f"{_ABSENT}: {method}: {exc}; nothing sent", not now_for, {}
            return c.FAILED, f"{_UNCLEAR}: {method}: {exc}; nothing sent, try again", False, {}
        return c.SENT_UNCONFIRMED, f"{method} outcome unknown ({exc}); not resent", False, unknown
    except OSError as exc:  # after the connection: the request may have left
        return c.SENT_UNCONFIRMED, f"{method} outcome unknown ({exc}); not resent", False, unknown
    how = body.get("deliveredAs") if isinstance(body, dict) else None
    if status == 200 and isinstance(body, dict) and isinstance(body.get("turnId"), str) and body["turnId"].strip():
        return _receipt(sid, body["turnId"], how, message_id, now_for, default)
    denied = _refused(status, body)
    incompatible = not denied and _code(status, body) in _INCOMPATIBLE
    if not denied and not incompatible and not (400 <= status < 500 and status not in (408, 429)):
        # An incomplete success, timeout, throttle or server error does not establish whether the turn was queued.
        return c.SENT_UNCONFIRMED, f"{method} outcome unknown (HTTP {status}); not resent", False, {
            **unknown, "receipt": {"delivered_as": str(how or ""), **default}}
    refusal = c.ACCESS_REFUSED if denied else c.PROTOCOL_UNSUPPORTED if incompatible else c.FAILED
    return refusal, f"{method} refused: {status} {c.redact(body, 300)}", incompatible and not now_for, {}


def _receipt(session_id: str, turn: str, how: object, message_id: str, now_for: str, default: dict
             ) -> tuple[str, str, bool, dict]:
    """What the daemon's receipt proves, kept with the letter (``receipt``, with ``default``): ``STEERED`` folded it
    into the running turn, whose answer is then not ours alone (taken, ``reply_ambiguous``); ``QUEUE``, ``NOW`` or
    ``INTERRUPTED`` accepted our turn, placed by a look right after (``_placed``), ``INTERRUPTED`` stopping the running
    one, said loudly; any other mode proves nothing of the turn."""
    ids = {"turn_id": turn, "message_id": message_id, "receipt": {"delivered_as": str(how or ""), **default}}
    note = " (no saved model; using Cursor's default)" if default else ""
    if how == STEERED_DELIVERY:
        ids["mark"] = {"seen": turn, "took": True}
        return c.REPLY_AMBIGUOUS, (f"Cursor folded this letter into its running turn {turn} (its person's setting); "
                                   f"that turn's answer is not this letter's alone, so none is forwarded{note}; not "
                                   "resent"), False, ids
    if how not in (QUEUE_DELIVERY, NOW_DELIVERY, INTERRUPTED_DELIVERY):
        return c.SENT_UNCONFIRMED, (f"the daemon named turn {turn} without a known delivery mode, so the letter's "
                                    f"take is unproven{note}; not resent"), False, ids
    status, where, took = _placed(session_id, turn, message_id)
    if took:
        ids["mark"] = {"ran": turn, "seen": turn, "took": True}
    detail = f"turn {turn} {where}{note}; not resent"
    if how == INTERRUPTED_DELIVERY:
        ids["receipt"]["interrupted"] = (
            f"Cursor stopped the turn this chat was running, last seen as {now_for or 'none'} (Cursor compares "
            "nothing: it may have been a later one), to start this letter's; commands it ran may have stopped midway. "
            "Tell your person which chat was interrupted")
        detail = f"{ids['receipt']['interrupted']}; {detail}"
    elif now_for:  # QUEUE: that turn had ended, or Cursor lets it finish first (a summary it runs)
        detail = (f"Cursor stopped no turn for this letter (the one running had ended, or Cursor lets it finish "
                  f"first): nothing was interrupted; {detail}")
    return status, detail, False, ids


def _live_row(session_id: str) -> tuple[Optional[dict], str]:
    """An archived row can establish neither current activity nor that a chat is free."""
    row, reason = session_row(session_id)
    return (None, "the chat is archived") if row and _archived(row) else (row, reason)


def _placement(row: Optional[dict], turn: str, held: Optional[dict], message_id: str) -> str:
    """Where ``_live_row`` and the store's held letters put our turn ``turn``, by positive proof only:
    ``running`` (exactly it runs, BUSY), ``held`` (exactly it waits for its person, AWAITING), ``queued`` (in the
    chat's queue), ``queued_held`` (a held letter is ours, by turn or messageId), else ''. A running id left on an
    idle row proves nothing. A stored hold is independent of the daemon row."""
    row = row or {}
    if turn and str(row.get("runningTurnId") or "") == turn and row.get("status") in (BUSY, AWAITING):
        return "held" if row.get("status") == AWAITING else "running"
    if turn and turn in _queue(row):
        return "queued"
    ours = any(key == turn and turn or message_id and message_id in ids for key, ids in (held or {}).items())
    return "queued_held" if ours else ""


_PLACED = {"running": (c.DELIVERED_WAITING, "runs"),
           "held": (c.QUEUED_HELD, "runs and waits for its person's answer in Cursor"),
           "queued": (c.QUEUED_NEXT_TURN, "waits in the chat's queue: the chat took up other work right before it"),
           "queued_held": (c.QUEUED_HELD, "is held back by Cursor")}


def _placed(session_id: str, turn: str, message_id: str) -> tuple[str, str, bool]:
    """``(status, where, took)`` of our accepted turn right after the send, by ``_placement`` as every later look
    places it: running or held by its person (taken), queued, held back, or not seen yet (``sent_unconfirmed``)."""
    row, reason = _live_row(session_id)
    where = _placement(row, turn, None, "") or _placement(row, turn, _look(session_id)["held"], message_id)
    if where:
        return (*_PLACED[where], where in ("running", "held"))
    shown = reason or "the chat shows it neither running nor queued yet"
    return c.SENT_UNCONFIRMED, f"was accepted, but {shown}", False


def _took(mark: dict, turn_id: str) -> dict:
    return {**mark, "seen": mark.get("seen") or turn_id, "took": True}


def _unproved(mark: dict, why: str) -> tuple[str, None, dict]:
    """A look that proves nothing of this letter, with its reason: ``taken`` once Cursor was seen taking it, else
    ``unconfirmed``; watched on until proof or the window's end, never resent."""
    return ("taken" if mark.get("took") else "unconfirmed"), None, {**mark, "why": why}


_RETIRED = ("This letter's turn has no confirmed result. A later turn completed without it. No answer can be attributed; "
            "the watcher must record this outcome before the letter releases its hold")


def progress(session_id: str, mark: dict, corr_id: str) -> tuple[str, Optional[str], dict]:
    """``(state, reply, mark)``: stored evidence decides attribution, with its reason in ``mark["why"]`` when it is
    ambiguous; a fresh daemon row can only prove placement (``_placement``) or, for an unfinished turn the store shows
    passed (``look["displaced"]``), that nothing of it is left: an open idle chat, no running id, no queue, nothing held."""
    mark = {key: value for key, value in mark.items() if key != "why"}
    look = _look(session_id, mark)
    mine, state, reply, gap = look.get("letter", (None, "", None, look["error"]))
    if mine:
        mark = _took(mark, mine["turn_id"])
    if state:
        return state, reply, ({**mark, "why": gap} if gap else mark)
    row, reason = _live_row(session_id)
    sent = str(mark.get("sent_turn_id") or "")
    where = _placement(row, sent, look["held"], str(mark.get("sent_message_id") or ""))
    if where in ("running", "held"):
        return where, None, {**_took(mark, sent), "ran": sent}
    if where:
        return where, None, mark
    if mine and look.get("displaced") and row and not reason and row.get("status") == IDLE \
            and not row.get("runningTurnId") and not _queue(row) and look["held"] == {}:
        return "ambiguous", None, {**mark, "why": _RETIRED}
    if mine and mine["run"] == history.INTERRUPTED:
        return _unproved(mark, "Cursor interrupted the turn and may still carry this letter into another one")
    if mine:
        # A session-wide lastTurnOutcome or lastTurnStopReason belongs to no named turn, even after our T ran.
        return _unproved(mark, gap or reason or "no record shows how the turn on this letter ended")
    return _unproved(mark, gap or reason or ("the chat's newer turns do not show this letter" if look["turn"] else
                                              "the chat's store shows no turn yet"))


def unproved_expiry(record: dict) -> bool:
    """Older socket watches wrote failed at timeout, not just on proven failure. Hook withdrawals are different."""
    return (c.cursor_socket(record) and record.get("status") == c.FAILED
            and record.get("at_expiry") in ("unclaimed", "unread", "started", "answer_unmasked")
            and record.get("transport_status") in (c.SENT_UNCONFIRMED, c.QUEUED_NEXT_TURN, c.DELIVERED_WAITING))
