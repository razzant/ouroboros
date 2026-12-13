"""Cursor 3.33+ (Grok Build agent host): the same-user daemon socket first, the global next-turn hook second.

Socket path (the owner's choice): ``SendMessage`` over ``~/.grok/agent-host-daemon/daemon.sock`` (Connect
JSON over HTTP/2, see ``h2c``). It wakes an idle chat and leaves the unsent composer draft alone, because it never
touches the editor. Rules kept here:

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
* once a request may have gone out, a timeout or unknown outcome is ``sent_unconfirmed``: never a second copy, by
  the socket or through the hook;
* ``deliveredAs`` must be the daemon's queue (``AGENT_HOST_SEND_DELIVERY_QUEUE``: a new turn after any running one,
  as a live probe recorded); ``..._INTERRUPT`` is reported, never retried. Any unrecognized or missing mode
  leaves the turn ``sent_unconfirmed``, watched by its ids.

Replies are read passively from the chat's own ``session.sqlite`` (read-only), so watching never attaches: its latest
turn and, once another turn displaced ours, its turn index (``agentHost:turns:<n>``, the newest ``INDEX_LOOKBACK``
turns, read once per newer latest turn). A turn is ours only when its input is exactly our letter under our
``messageId`` (``_match``), among indexed turns exactly one. It answers only once its run is known to have completed,
and then only with Cursor's own final words, the last assistant message after its last tool call (``outcome``): by
its own run record (field 17 of the blob that lists its steps). A latest turn without one is judged by its root's
account (``_root_word``) and, on the socket, by the daemon's last outcome read apart from the store
(``_daemon_word``); a displaced one has only its own. A failed or interrupted turn ends the letter; an unfinished or
unrecorded one, or one that ended without final words, is never forwarded (``reply_ambiguous`` once displaced).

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
import struct
import uuid
from typing import Callable, Optional

from . import common as c
from . import h2c

PROGRAM = "cursor"
SERVICE = "agent.v1.AgentHostService/"
SCHEMA_REVISION = "1"
REQUIRED_CAPABILITIES = ("agent_host_list_all_workspaces.v1", "last_turn_outcome.v1", "http_compatibility.v1")
# A refusal of this sender's rights ends the send: no hook fallback routes around it (the owner's rule). An interface
# this daemon does not offer, or a shape it rejects, is an incompatible transport: the next-turn hook may carry it.
_RIGHTS = ("unauthenticated", "permission_denied")
_INCOMPATIBLE = ("unimplemented", "invalid_argument")
QUEUE_DELIVERY = "AGENT_HOST_SEND_DELIVERY_QUEUE"
INTERRUPT_DELIVERY = "AGENT_HOST_SEND_DELIVERY_INTERRUPT"
_STATES = {"AGENT_HOST_SESSION_STATUS_IDLE": "idle", "AGENT_HOST_SESSION_STATUS_RUNNING": "busy",
           "AGENT_HOST_SESSION_STATUS_AWAITING_INPUT": "held"}
_DENIED_HTTP = (401, 403)
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
TURN_INDEX = "agentHost:turns:"  # + a decimal index; the value is a turn's blob id (a local 3.33.38 reader)
INDEX_LOOKBACK = 32  # the newest indexed turns a displaced letter is looked for among; older ones stay ambiguous
RUNNING, COMPLETED, FAILED, INTERRUPTED = 1, 2, 3, 4  # a turn run record's status (its field 2); 0 is unspecified
# ListSessions' ``lastTurnOutcome`` as such a status: it names no turn and outlives its turn (``_daemon_word``)
_OUTCOMES = {"AGENT_HOST_TURN_OUTCOME_COMPLETED": COMPLETED, "AGENT_HOST_TURN_OUTCOME_FAILED": FAILED,
             "AGENT_HOST_TURN_OUTCOME_INTERRUPTED": INTERRUPTED}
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


def list_sessions() -> tuple[list[dict], str]:
    """This user's chats from the daemon, or none and the reason (``gate``'s). An answer without a readable list,
    or with any row that is not a chat with its id, is unclear; only a list that is empty or omitted is no chats."""
    reason = gate()
    if reason:
        return [], reason
    try:
        status, body = _call("ListSessions", {"allWorkspaces": True})
    except (h2c.H2Error, OSError) as exc:
        return [], _unreachable(exc, "ListSessions failed")
    if status != 200 or not isinstance(body, dict):
        return [], _unexpected(status, body, "ListSessions")
    rows = [] if body.get("sessions") is None else body["sessions"]
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("sessionId"), str)
                                             and r["sessionId"] for r in rows):
        return [], f"{_UNCLEAR}: ListSessions answered without a readable list of chats"
    return rows, ""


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
    paths = (row.get("workspace") or {}).get("workspacePaths") or []
    return {"program": PROGRAM, "session_id": row["sessionId"], "title": c.redact(row.get("title"), 200),
            "workspace_path": c.local_path(paths[0]) if paths else "", "live": True, "send_capable": True,
            "transport": "daemon_socket", "state": _STATES.get(str(row.get("status")), "unknown"),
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
    Cursor's own metadata for the hook; only those are masked and previewed. A chat on the hook road can be written
    to only while that road is open: ``hook`` is ``enabled``, ``on_first_send`` (a send adds it) or ``off`` (the
    person disabled it, or turned automatic connection off before it was added). The socket is its own road,
    whatever the hook's. A refusal of rights lists nothing: the hook is no way around it. A reason that opens no
    other road either (``other_road``: a daemon without a clear answer, a socket not this user's private one) shows
    Cursor's own chats and offers none of them."""
    rows, reason = list_sessions()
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
            light = [s for s in light if not _meta(s["session_id"]).get("isArchived")]
        status = "socket_ready" if not reason else "access_refused"
    page, resume = select(light) if select else (light, None)
    sessions = []
    for item in page:
        shown = _summary(item["_row"]) if "_row" in item else _hook_session(item, hook)
        turn = last_turn(item["session_id"])
        shown["preview"] = c.redact((turn or {}).get("assistant") or (turn or {}).get("user") or "", 200)
        sessions.append({**shown, "_pos": item["_pos"]})
    return {"installed": installed(), "bridge_status": status, "error": reason, "sessions": sessions,
            "next": resume}


# --- passive reader of a chat's own store -------------------------------------------------------------------


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while pos < len(data):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
    raise ValueError("truncated varint")


def fields(data: bytes) -> list[tuple[int, object]]:
    """Top-level protobuf fields as ``(number, value)``: bytes for length-delimited, int for varint/fixed."""
    out, pos = [], 0
    while pos < len(data):
        key, pos = _varint(data, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(data, pos)
        elif wire == 2:
            size, pos = _varint(data, pos)
            value, pos = data[pos:pos + size], pos + size
        elif wire == 1:
            value, pos = struct.unpack_from("<Q", data, pos)[0], pos + 8
        elif wire == 5:
            value, pos = struct.unpack_from("<I", data, pos)[0], pos + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        out.append((number, value))
    return out


def _field(data: bytes, number: int) -> list:
    try:
        return [value for num, value in fields(data) if num == number]
    except (ValueError, struct.error):
        return []


def _text(data: bytes, number: int = 1) -> str:
    found = [v for v in _field(data, number) if isinstance(v, bytes)]
    return found[0].decode("utf-8", "replace") if found else ""


class Unreadable(Exception):
    """A blob the chat's store names is not there (not written yet, or the store is mid-change), or the store cannot
    be read: an observation of nothing, never evidence that another turn took our letter's place."""


def _blob(conn, blob_id: str) -> bytes:
    row = conn.execute("SELECT value FROM cursorDiskKV WHERE key = ?", (f"agentKv:blob:{blob_id}",)).fetchone()
    if not row or row[0] is None:
        raise Unreadable(f"the store names blob {blob_id[:12]}… but does not hold it")
    value = row[0]
    return value if isinstance(value, bytes) else str(value).encode("utf-8")


def root_header(raw: bytes) -> dict:
    """The JSON header of a root blob (4-byte little-endian length, then JSON, then a protobuf tail)."""
    if len(raw) < 4:
        return {}
    size = struct.unpack_from("<I", raw, 0)[0]
    try:
        return json.loads(raw[4:4 + size].decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}


def _store(session_id: str):
    """The chat's own ``session.sqlite`` opened read-only, or None."""
    folder = _session_dir(session_id)
    db = folder / "session.sqlite" if folder else None
    try:
        return c.readonly_sqlite(db) if db and db.exists() else None
    except Exception:
        return None


def _turn(conn, turn_id: str) -> dict:
    """``{turn_id, request_id, user_message_id, user, assistant, reply, run}`` of one turn blob. ``user_message_id``
    (the user message's field 2, else the turn's field 10) is the ``messageId`` of the SendMessage that started it;
    ``request_id`` (field 3) is only reported: in live 3.33.38 sessions it differed from SendMessage's ``turnId``.
    ``assistant`` joins every assistant message, to show; ``reply`` is only the last one after the last tool call,
    the final words Cursor itself picks; ``run`` is the status of the turn's own run record (field 17), else None."""
    structure = c.first(_field(_blob(conn, turn_id), 1))
    if not isinstance(structure, bytes):  # a turn without its structure is no turn yet, never an empty one
        raise Unreadable(f"turn {turn_id[:12]}… has no structure")
    user_ids, step_ids = _field(structure, 1), _field(structure, 2)
    user = _blob(conn, user_ids[0].hex()) if user_ids else b""
    said, reply = [], ""
    for step_id in step_ids:
        step = _blob(conn, step_id.hex())
        message = c.first(_field(step, 1))
        words = _text(message) if isinstance(message, bytes) else ""
        if words.strip():
            said.append(words)
            reply = words
        elif _field(step, 2):  # a tool call: what was said before it is not the final word
            reply = ""
    record = c.first(_field(structure, 17))
    run = c.first(_field(record, 2)) if isinstance(record, bytes) else None
    return {"turn_id": turn_id, "request_id": _text(structure, 3),
            "user_message_id": _text(user, 2) or _text(structure, 10), "user": _text(user),
            "assistant": "\n".join(said), "reply": reply, "run": run if isinstance(run, int) else None}


def _latest(session_id: str) -> tuple[str, bytes, Optional[dict]]:
    """``(root id, root blob, latest turn)`` from one read of the chat's store, read-only; the turn is None when
    there is none or it cannot be read (``Unreadable``), the root ``b""`` when it cannot be read. Two equal reads saw
    the same state: the same root and the same data of its latest turn."""
    root_id = str(_meta(session_id).get("latestRootBlobIdHex") or "")
    conn = _store(session_id) if root_id else None
    if conn is None:
        return root_id, b"", None
    root = b""
    try:
        root = _blob(conn, root_id)
        turn_id = str(root_header(root).get("lastTurn") or "")
        return root_id, root, (_turn(conn, turn_id) if turn_id else None)
    except Exception:
        return root_id, root, None
    finally:
        conn.close()


def last_turn(session_id: str) -> Optional[dict]:
    """The chat's latest turn (``_turn``), read-only; None when unreadable."""
    return _latest(session_id)[2]


def _root_word(root: bytes) -> Optional[int]:
    """What a root blob's tail (after its JSON header) says of its latest turn's run: ``RUNNING`` while tool calls
    are pending (field 4) or the tail cannot be read, else the status of its last run record (field 52), None without
    one. A turn cancelled mid-tool, or whose process died, keeps no record of its own and leaves these."""
    try:
        tail = fields(root[4 + struct.unpack_from("<I", root, 0)[0]:])
    except (ValueError, struct.error):
        return RUNNING
    record = c.first(value for number, value in tail if number == 52)
    status = c.first(_field(record, 2)) if isinstance(record, bytes) else None
    return RUNNING if any(number == 4 for number, _ in tail) else (status if isinstance(status, int) else None)


def recent_turns(session_id: str, limit: int = INDEX_LOOKBACK) -> list:
    """The chat's newest indexed turns, newest first, read-only: one range query over the index keys (never the
    whole store) and at most ``limit`` turn reads. The latest turn may not be indexed yet. A turn that cannot be read
    is ``{turn_id, unreadable: True}``; a store that cannot be read raises ``Unreadable``."""
    conn = _store(session_id)
    if conn is None:
        raise Unreadable("the chat's store cannot be opened")
    try:
        rows = conn.execute(
            "SELECT value FROM cursorDiskKV WHERE key >= ? AND key < ? AND length(key) > ?"
            " AND substr(key, ?) NOT GLOB '*[^0-9]*' ORDER BY length(key) DESC, key DESC LIMIT ?",
            (TURN_INDEX, TURN_INDEX[:-1] + ";", len(TURN_INDEX), len(TURN_INDEX) + 1, limit)).fetchall()
        found = []
        for turn_id in (v.hex() if isinstance(v, bytes) else str(v) for (v,) in rows if v):
            try:
                found.append(_turn(conn, turn_id))
            except Unreadable:
                found.append({"turn_id": turn_id, "unreadable": True})
        return found
    except Unreadable:
        raise
    except Exception as exc:  # a locked or changing store: nothing was observed
        raise Unreadable(f"the chat's store cannot be read: {type(exc).__name__}") from None
    finally:
        conn.close()


def _match(turn: dict, mark: dict) -> bool:
    """Ours in this exact chat: a turn after the pre-send watermark whose input is exactly our letter
    (``letter_sha256``, never a quotation) and whose ``messageId`` is ours whenever both are known; another
    ``messageId`` is someone else's turn. The turn's field 3 is neither required nor enough."""
    sent, mid = str(mark.get("sent_message_id") or ""), str(turn.get("user_message_id") or "")
    return (not (sent and mid) or sent == mid) and turn.get("turn_id") != mark.get("turn_id") \
        and c.is_our_letter(turn.get("user"), mark)


def outcome(turn: dict, *, ended: bool = False) -> tuple[str, Optional[str]]:
    """``(state, reply)`` of one of our turns by its run status: ``interrupted`` when it failed or was interrupted;
    when it completed (or, with ``ended``, Cursor's hook saw it end and nothing recorded its run) ``replied`` with its
    final words, or ``ambiguous`` without any; else ``running``, so a record that still runs is never overruled."""
    run = turn.get("run")
    if run in (FAILED, INTERRUPTED):
        return "interrupted", None
    if run == COMPLETED or (ended and run is None):
        return ("replied", turn["reply"]) if turn.get("reply") else ("ambiguous", None)
    return "running", None


def _indexed(session_id: str, mark: dict, latest: str) -> Optional[dict]:
    """A displaced letter's turn: exactly one indexed turn other than ``latest`` is ours (``_match``) and every other
    one was read; else None, and the letter stays where it was. A turn that could not be read might be ours (or a
    second copy of it), so with one among them nothing is decided: ``Unreadable``, and the next look reads again."""
    turns = [t for t in recent_turns(session_id) if t["turn_id"] != latest]
    if any(t.get("unreadable") for t in turns):
        raise Unreadable("an indexed turn cannot be read yet")
    found = {t["turn_id"]: t for t in turns if _match(t, mark)}
    return c.first(found.values()) if len(found) == 1 else None


def letter_answer(session_id: str, mark: dict) -> tuple[str, Optional[str]]:
    """``(state, reply)`` of a hook letter whose follow-up the hook saw complete, from the chat's own store: the turn
    whose input is exactly our letter (``outcome``). The latest is judged by its root's account when it has no record
    of its own (``_root_word``); ``running`` there means its record has not caught up with the stop yet, and the
    watcher reads it again. A displaced turn has only its own record and runs no more: anything but its final words
    after a completed run is ``ambiguous``, as is no such turn beside a readable latest one. When the latest turn
    cannot be read, the index can still prove an outcome; missing evidence does not prove displacement."""
    _, root, turn = _latest(session_id)
    if turn is not None and _match(turn, mark):
        return outcome({**turn, "run": _root_word(root)} if turn["run"] is None else turn, ended=True)
    try:
        found = _indexed(session_id, mark, turn["turn_id"] if turn is not None else "")
    except Unreadable:
        return "running", None
    if not found:
        return ("running" if turn is None else "ambiguous"), None
    state, reply = outcome(found, ended=True)
    return ("ambiguous", None) if state == "running" and turn is not None else (state, reply)


def session_row(session_id: str) -> tuple[Optional[dict], str]:
    rows, reason = list_sessions()
    return c.first(r for r in rows if r.get("sessionId") == session_id), reason


def read(session_id: str, last_n: int) -> dict:
    row, reason = session_row(session_id)
    turn = last_turn(session_id)
    turns = []
    if turn:
        turns = [{"role": "user", "text": c.redact(turn["user"])}] + (
            [{"role": "assistant", "text": c.redact(turn["assistant"])}] if turn["assistant"] else [])
    state = _STATES.get(str((row or {}).get("status")), "unknown") if row else ("unknown" if reason else "closed")
    return {"state": state, "turns": turns[-last_n:], "note": reason or "Cursor exposes the latest turn only"}


def target(session_id: str) -> tuple[Optional[dict], str, str]:
    """``(row, refusal_status, socket_reason)``. A reason that opens the hook path (``other_road``: Windows' named
    pipe, a socket proven absent, an interface the daemon lacks) is not a refusal; a refusal of rights is final, and
    any other reason (a daemon without a clear answer, a socket not this user's private one) fails the send with
    nothing changed."""
    rows, reason = list_sessions()
    if reason.startswith("access refused"):
        return None, c.ACCESS_REFUSED, reason
    if reason and not other_road(reason):
        retry = ", try again" if reason.startswith(_UNCLEAR) else ""
        return None, c.FAILED, f"{reason}; nothing was changed or sent{retry}"
    if reason:
        return None, "", reason
    row = c.first(r for r in rows if r.get("sessionId") == session_id)
    if not row:
        return None, c.SESSION_NOT_FOUND if not _meta(session_id) else c.SESSION_CLOSED, ""
    if _meta(session_id).get("isArchived"):
        return None, c.SESSION_CLOSED, ""
    return row, "", ""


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
    """The latest turn before a send, by its id; the root's own ``lastTurn`` when that turn cannot be read yet."""
    _, root, turn = _latest(str(row["sessionId"]))
    return {"turn_id": str((turn or {}).get("turn_id") or root_header(root).get("lastTurn") or "")}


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


def send(row: dict, text: str) -> tuple[str, str, bool, dict]:
    """``(status, detail, incompatible_before_send, ids)``; ``ids`` holds the daemon's ``turn_id`` and our
    ``message_id`` once it queued the letter (``turn_id`` is empty when no answer said so). The chat's saved model
    goes with it (``_requested_model``); a refusal is never retried without it. Only a socket proven absent before
    anything was sent (``_absent``) or an incompatible interface allows the hook path; a rights refusal, an oversized
    letter, a connection that failed otherwise (a timeout too) or an unknown outcome never does. A request that left
    without a conclusive receipt is ``sent_unconfirmed``: the daemon may have it, so it is watched
    by its exact text and our ``messageId`` and never resent."""
    message_id = str(uuid.uuid4())
    payload = {"sessionId": row["sessionId"], "text": text, "messageId": message_id}
    model = _requested_model(row)
    if model:
        payload["requestedModel"] = model
    unknown = {"turn_id": "", "message_id": message_id}  # no turn id came back: the watch has our messageId alone
    try:
        status, body = _call("SendMessage", payload, timeout=20.0)
    except h2c.PayloadTooLarge as exc:
        return c.FAILED, f"letter too large for Cursor's socket ({exc}); nothing sent", False, {}
    except h2c.H2Error as exc:
        if exc.denied:
            return c.ACCESS_REFUSED, f"the daemon socket refused this user: {exc}; nothing sent", False, {}
        if not exc.sent:  # nothing left; only a daemon proven absent lets the hook carry the letter
            if _absent(exc):
                return c.FAILED, f"{_ABSENT}: SendMessage: {exc}; nothing sent", True, {}
            return c.FAILED, f"{_UNCLEAR}: SendMessage: {exc}; nothing sent, try again", False, {}
        return c.SENT_UNCONFIRMED, f"SendMessage outcome unknown ({exc}); not resent", False, unknown
    except OSError as exc:  # after the connection: the request may have left
        return c.SENT_UNCONFIRMED, f"SendMessage outcome unknown ({exc}); not resent", False, unknown
    if status == 200 and isinstance(body, dict) and isinstance(body.get("turnId"), str) and body["turnId"].strip():
        turn, how = body["turnId"], body.get("deliveredAs")
        ids = {"turn_id": turn, "message_id": message_id}
        if how == INTERRUPT_DELIVERY:
            return c.FAILED, f"turn {turn} delivered as {how}, not queued; not resent", False, ids
        if how != QUEUE_DELIVERY:
            return c.SENT_UNCONFIRMED, f"turn {turn} taken without a known delivery mode; not resent", False, ids
        # The daemon queues for an idle chat too, where the turn starts at once: whether it waits behind another
        # turn is the chat's own state when we sent.
        queued = str(row.get("status") or "") != "AGENT_HOST_SESSION_STATUS_IDLE"
        note = "" if model else " (no saved model; using Cursor's default)"
        return (c.QUEUED_NEXT_TURN if queued else c.DELIVERED_WAITING), f"turn {turn} queued{note}", False, ids
    denied = _refused(status, body)
    incompatible = not denied and _code(status, body) in _INCOMPATIBLE
    if not denied and not incompatible and not (400 <= status < 500 and status not in (408, 429)):
        # An incomplete success, timeout, throttle or server error does not establish whether the turn was queued.
        return c.SENT_UNCONFIRMED, f"SendMessage outcome unknown (HTTP {status}); not resent", False, unknown
    refusal = c.ACCESS_REFUSED if denied else c.PROTOCOL_UNSUPPORTED if incompatible else c.FAILED
    return refusal, f"SendMessage refused: {status} {c.redact(body, 300)}", incompatible, {}


def _daemon_word(row: dict, root: bytes) -> Optional[int]:
    """The daemon's ``lastTurnOutcome`` as a run status, for the chat's latest turn when it has no run record of its
    own (a remote or older writer, or durable run records switched off). It names no turn, holds the previous turn's
    while a new one runs and is gone after a daemon restart, so it counts only for an idle chat with no turn running
    or queued, no stop reason against a completion and a root that agrees (``_root_word``); else None."""
    word = _OUTCOMES.get(str(row.get("lastTurnOutcome") or ""))
    if row.get("runningTurnId") or row.get("queuedTurnIds") or (word == COMPLETED and row.get("lastTurnStopReason")):
        return None
    return word if _root_word(root) in (None, word) else None


def progress(session_id: str, mark: dict, corr_id: str) -> tuple[str, Optional[str], dict]:
    """``(state, reply, mark)``. While our turn (``_match``) is the latest, its own ended run record decides
    (``outcome``) with no question to the daemon, also when Cursor has closed since; an unfinished one waits. Without
    a record of its own, the daemon's last outcome (``_daemon_word``) counts only for an idle chat whose store a second
    read finds as it was before the daemon was asked; a busy chat is ``running``, one awaiting its person ``held``.
    Once a newer turn displaced ours, exactly one indexed turn is it (looked up once per newer latest turn) and its own
    record alone decides, unfinished being ``ambiguous``: the chat's later state is never carried over to it.
    ``queued`` while the daemon lists our ``turnId`` in ``queuedTurnIds`` or nothing newer was recorded; ``ambiguous``
    once ours was seen and another turn replaced it, or the chat went idle on another turn, with no single indexed
    match. The daemon answers later than the store was read: an idle chat proves that only for a store the second
    read finds unchanged, since our own turn may have started and ended in between and is not indexed while it is the
    latest. A look that reads nothing (no readable latest turn, or an indexed turn not readable yet, ``Unreadable``)
    keeps the mark and says ``queued``, or ``running`` once ours was seen: an absence is never taken for a
    displacement. Nothing is guessed."""
    before = _latest(session_id)
    turn = before[2]
    if turn is None:  # nothing readable observed (a store mid-change, a blob not written yet): the same mark waits
        return ("running" if mark.get("seen") else "queued"), None, mark
    ours = _match(turn, mark)
    if ours and turn["run"] in (COMPLETED, FAILED, INTERRUPTED):  # its own record decides: the daemon is not asked
        return (*outcome(turn), {**mark, "seen": turn["turn_id"]})
    row, _ = session_row(session_id)
    status = str((row or {}).get("status") or "")
    if not ours:
        queued = mark.get("sent_turn_id") and mark["sent_turn_id"] in ((row or {}).get("queuedTurnIds") or [])
        if not queued and turn["turn_id"] not in (mark.get("turn_id"), mark.get("looked")):
            try:
                ours = _indexed(session_id, mark, turn["turn_id"])
            except Unreadable:  # looked for again on the next look, as if not looked yet
                return ("running" if mark.get("seen") else "queued"), None, mark
            mark = {**mark, "looked": turn["turn_id"]}
            if ours:
                state, reply = outcome(ours)
                return ("ambiguous" if state == "running" else state), reply, mark
        seen = mark.get("seen")
        if not seen and (queued or status != "AGENT_HOST_SESSION_STATUS_IDLE"):
            return "queued", None, mark
        after = _latest(session_id)
        if after != before:  # the store moved while the daemon was asked; its idle word cannot settle this read
            current = after[2]
            if current and _match(current, mark) and current["run"] in (COMPLETED, FAILED, INTERRUPTED):
                return (*outcome(current), {**mark, "seen": current["turn_id"]})
            return ("running" if seen else "queued"), None, mark
        # An unacknowledged send, or only the pre-send turn, leaves no evidence of what happened to this letter.
        return ("ambiguous" if seen or mark.get("sent_turn_id") and turn["turn_id"] != mark.get("turn_id")
                else "queued"), None, mark
    mark = {**mark, "seen": turn["turn_id"]}
    if status == "AGENT_HOST_SESSION_STATUS_AWAITING_INPUT":
        return "held", None, mark
    if status != "AGENT_HOST_SESSION_STATUS_IDLE":
        return "running", None, mark
    if turn["run"] is None:  # no record of its own: the daemon's word, only for a store that held still around it
        turn = {**turn, "run": _daemon_word(row, before[1]) if _latest(session_id) == before else None}
    return (*outcome(turn), mark)
