"""Antigravity: conversations read from its own summary store and transcripts; delivery through a registered sidecar.

Reading works out of the box. Sending needs the sidecar (registered at first need or by ``desktop_agent_connect``):
Antigravity itself launches ``hooks/antigravity_sidecar.py``, which sends as an agent message (``agentapi
send-message``, never ``--as-user``), so the recipient chat records it as a system message, not as its person. The
skill reaches the sidecar over loopback with the mutual proof of ``hooks/fence.py`` (port, secret and protocol in
``antigravity_bridge.json``), the same on every platform. Choosing the chat reads that file once (``_bridge``) and
asks that launch's proven ``ping`` for this ``SIDECAR_PROTOCOL``; the send hands the letter to that same port and
secret, which a fresh reading of the file may only confirm, never replace with another launch. An update
replaces the sidecar's file but not the process Antigravity runs: a launch that proves its secret and
answers with another protocol is ``outdated`` (reopen Antigravity, its copy first brought up to date by the explicit
enable when it is older: ``reopen_advice``; nothing is written or awaited), one whose port takes the ping and proves
nothing in time is ``busy`` (it answers one request at a time), and one that proves nothing is not running. ``agy
/resume`` is never used: it clones the chat into a CLI copy instead of writing to the open one. An empty chat (zero
steps) is ``session_not_started``.

Our letter in the transcript is only a ``SYSTEM_MESSAGE`` from ``SYSTEM`` carrying exactly the letter sent, bare
or in the agent-message wrapper with ``sender=system`` (``_ours``). Neither agentapi's receipt nor that record names
an active turn. A busy or unreadable pre-send state, or work between the send position and our letter, prevents
assigning a separate answer. In an otherwise idle chat, the model's own finished text after our letter ends at the
next input or the transcript's observed end when the chat is idle again. One exact restart notice can follow
our letter in a continuous transcript; see ``progress``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pathlib
import re
import sqlite3
import stat
from datetime import datetime
from typing import Callable, Optional

from ouroboros.confined_files import open_confined_file
from ouroboros.secret_masking import MaskingFailed

from . import common as c

PROGRAM = "antigravity"
SIDECAR_ID = "ouroboros-bridge"
BRIDGE_FILE = "antigravity_bridge.json"
SIDECAR_PROTOCOL = 2  # hooks/antigravity_sidecar.py's PROTOCOL (a test keeps them equal)
OUTDATED = "an older Ouroboros bridge still runs inside Antigravity (started before this update)"
BUSY = ("the Antigravity sidecar took the connection but answered nothing in time (it answers one request at a time, "
        "so another may still run); try again shortly")
WRAPPER = ("on Windows this agentapi is a cmd.exe wrapper, which would read the letter as commands; the sidecar needs "
           "Antigravity's own executable (ANTIGRAVITY_AGENTAPI_EXE) or its agentapi.exe; nothing sent")
_SIDECAR_COPIES = ("antigravity_sidecar.py", "fence.py")  # what Antigravity runs from the state folder's ``entry/``
_CODE = re.compile(r"[a-z][a-z0-9_]{0,31}")  # a sidecar's code or mode, shown only in this form
# The wrapper Antigravity records around an agent message: a preamble, then exactly this block (anchored, whole).
_WRAPPED = re.compile(r"\A.*?<SYSTEM_MESSAGE>\n\[Message\] timestamp=\S+ sender=(?P<sender>\S+) priority=\S+ "
                      r"content=(?P<body>.*)\n</SYSTEM_MESSAGE>\s*\Z", re.DOTALL)
# Unlike _WRAPPED (also used for older transcripts), do not allow a quote or any unknown preamble to open
# the restart exception. The notice has no message id linking it to a second source in the transcript.
_CANONICAL = re.compile(
    re.escape("The following is a <SYSTEM_MESSAGE> not actually sent by the user. It is provided by the system as "
              "important information to pay attention to.\n\n<SYSTEM_MESSAGE>\n[Message] timestamp=")
    + r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})Z"
    + r" sender=system priority=MESSAGE_PRIORITY_(HIGH|LOW) content=(.*)\n</SYSTEM_MESSAGE>", re.DOTALL)
_RESTART_NOTICE = ("[Notice] All your subagents and background tasks have been stopped due to server restart. "
                   "If you want a subagent to continue working, it needs to be revived by sending it a new message. "
                   "If resuming work, please check on status and restart as needed.")


def app_dir() -> pathlib.Path:
    return c.operator_home() / ".gemini" / "antigravity"


def installed() -> bool:
    return app_dir().exists()


def _summaries(where: str = "", args: tuple = (), limit: int = 50, include_closed: bool = True,
               *, report_errors: bool = False) -> list[dict]:
    db = app_dir() / "conversation_summaries.db"
    if not db.exists():
        return []
    keys = ("conversation_id", "title", "preview", "step_count", "last_modified_time", "workspace_uris", "status",
            "killed", "not_fully_idle")
    sql = (f"SELECT {', '.join(keys)} FROM conversation_summaries WHERE nesting_depth = 0 "
           f"AND COALESCE(battle_id, '') = '' {'' if include_closed else 'AND COALESCE(killed, 0) = 0'} {where} "
           "ORDER BY last_modified_time DESC LIMIT ?")
    try:
        conn = c.readonly_sqlite(db)
        try:
            rows = conn.execute(sql, (*args, int(limit))).fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        if report_errors:
            raise
        return []
    return [dict(zip(keys, row)) for row in rows]


def _workspace(uris) -> str:
    try:
        found = json.loads(uris) if str(uris or "").startswith("[") else [u for u in str(uris or "").split(",") if u]
    except ValueError:
        found = []
    return local_path(str(found[0])) if found else ""


def local_path(uri: str) -> str:
    """The local path a workspace URI names, decoded once (spaces, Cyrillic); '' for another host or scheme."""
    return c.local_path(uri)


def _state(row: dict) -> str:
    if row.get("killed"):
        return "closed"
    status = row.get("status")
    if row.get("not_fully_idle") or status in ("RUNNING", "CASCADE_RUN_STATUS_RUNNING"):
        return "busy"
    return "idle" if status in ("IDLE", "CASCADE_RUN_STATUS_IDLE") else "unknown"


def _confirmed_idle(row: dict) -> bool:
    """A restart can mix two turns. Require explicit evidence at both ends of that reply window."""
    return (row.get("status") in ("IDLE", "CASCADE_RUN_STATUS_IDLE") and row.get("not_fully_idle") == 0
            and row.get("killed") == 0)


def bridge_file(state_dir: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(state_dir) / BRIDGE_FILE


def _bridge(state_dir: pathlib.Path) -> tuple[int, str, int]:
    """The running sidecar's port, secret and protocol as one reading of its file names them (an older launch names
    no protocol: 1); ValueError/OSError/LookupError/TypeError when it names none."""
    live = json.loads(bridge_file(state_dir).read_text(encoding="utf-8"))
    return int(live["port"]), str(live["secret"]), int(live.get("protocol") or 1)


def bridge_state(state_dir: pathlib.Path, snapshot: Optional[tuple] = None) -> str:
    """``ready``, ``outdated``, ``busy`` or ``absent`` for the launch ``snapshot`` (else one reading of the file)
    names: ready when it proves its secret and its ``ping`` and file both name ``SIDECAR_PROTOCOL``; outdated when it
    proves its secret with another protocol (it still runs the code of before an update); busy when its port took the
    ping and proved nothing within two seconds (``fence.Silent``: the sidecar answers one request at a time, so it is
    neither connected again nor used meanwhile); absent when nothing is named or nobody proves it (a launch that
    ended, or a port another program took)."""
    fence = c.fence()
    try:
        port, secret, named = snapshot or _bridge(state_dir)
        answer = fence.exchange(port, secret, {"op": "ping"}, 2.0)
    except fence.Silent:
        return "busy"
    except Exception:  # noqa: BLE001 - not running, stale or unreadable: no launch to use
        return "absent"
    if answer.get("ok") is not True:
        return "absent"
    return "ready" if answer.get("protocol") == SIDECAR_PROTOCOL == named else "outdated"


def _launch_state(state_dir: pathlib.Path) -> tuple[str, Optional[tuple]]:
    """Read the bridge file once and ping at most once. Only a ready launch yields its in-memory snapshot
    (port, secret, protocol) for verify or send; the disposition survives even when no launch may be used."""
    try:
        snapshot = _bridge(state_dir)
    except (OSError, ValueError, LookupError, TypeError):
        return "absent", None
    state = bridge_state(state_dir, snapshot)
    return state, snapshot if state == "ready" else None


def ref_matches(row: dict, ref: str) -> bool:
    """``ref`` is the one ``verify`` returned for this chat through the launch ``target`` chose (an ASCII digest)."""
    launch = row.get("_launch")
    return bool(launch) and ref.isascii() and hmac.compare_digest(
        ref, launch_ref(launch[1], str(row["conversation_id"])))


def launch_ref(secret: str, conversation_id: str) -> str:
    """``verify``'s reference for one chat as one sidecar launch found it: a send that carries it goes only through
    that launch (its secret never leaves; the reference names nothing else)."""
    return hmac.new(secret.encode("utf-8"), f"verification|{conversation_id}".encode("utf-8"),
                    hashlib.sha256).hexdigest()[:32]


def _said(answer: dict) -> str:
    """A sidecar answer's code and launch mode, in that form only."""
    parts = [str(answer.get(k) or "") for k in ("code", "mode")]
    return ", ".join(p for p in parts if _CODE.fullmatch(p)) or "no code"


def reopen_advice(state_dir: pathlib.Path) -> str:
    """What brings this version's sidecar while an older launch answers a switched-on registration: Antigravity
    starts it again from its copy in ``entry/``, so a copy still older than this version (the sidecar was off in
    Antigravity when the update came, or its refresh failed) is brought up to date by the explicit enable first;
    reopening alone would start the same old one again."""
    from . import connect  # built on this module, so asked at call time
    try:
        stale = any(dest.name in _SIDECAR_COPIES for dest, _ in connect.outdated_copies(state_dir))
    except OSError:
        stale = True
    first = (f"run {connect.tool_name('desktop_agent_connect')}(program='antigravity_sidecar', action='enable') to "
             "bring its copy up to date, then " if stale else "")
    return f"{OUTDATED}; {first}quit and reopen Antigravity to start the new one"


def discover(state_dir: pathlib.Path, *, include_closed: bool = False, declined: bool = False,
             keep: Optional[Callable[[dict], bool]] = None, after: Optional[list] = None, limit: int = 20) -> dict:
    """One page of conversations, newest first, from one snapshot of Antigravity's summary store: they are read by
    id, folder and time a batch at a time past the position (``c.keyset_page``), the folder is chosen among those,
    and only the page's conversations are read whole; their titles and previews are masked after the store is
    closed. A store that cannot be read raises, so the listing says so instead of showing no chats. A sidecar the
    person disabled (``declined``), or that Antigravity does not run by its settings (``connect.sidecar_registered``),
    carries nothing even while an earlier one answers; one that does is as its ping finds it (``bridge_state``)."""
    from . import connect  # built on this module, so asked at call time
    bridge = "absent" if declined or not connect.sidecar_registered(state_dir) else bridge_state(state_dir)
    ready = bridge == "ready"
    db, page, resume, stopped, rows = app_dir() / "conversation_summaries.db", [], None, False, {}
    keys = ("conversation_id", "title", "preview", "step_count", "last_modified_time", "status", "killed",
            "not_fully_idle")
    if db.exists():
        conn = c.readonly_sqlite(db)
        try:
            conn.execute("BEGIN")  # the page and its conversations from one state of the store
            where = ("nesting_depth = 0 AND COALESCE(battle_id, '') = ''"
                     + ("" if include_closed else " AND COALESCE(killed, 0) = 0"))

            def fetch(past: Optional[list], n: int) -> list[dict]:
                since = (" AND (COALESCE(last_modified_time, 0) < ? OR (COALESCE(last_modified_time, 0) = ?"
                         " AND conversation_id < ?))")
                found = conn.execute(
                    f"SELECT conversation_id, workspace_uris, COALESCE(last_modified_time, 0) FROM "
                    f"conversation_summaries WHERE {where}{since if past else ''} ORDER BY 3 DESC, "
                    "conversation_id DESC LIMIT ?", (*((past[0], past[0], past[1]) if past else ()), n))
                return [{"session_id": str(i), "workspace_path": _workspace(uris), "_pos": [t, str(i)]}
                        for i, uris, t in found.fetchall()]

            page, resume, stopped = c.keyset_page(fetch, keep, after, limit)
            ids = [p["session_id"] for p in page]
            if ids:
                rows = {str(r[0]): dict(zip(keys, r)) for r in conn.execute(
                    f"SELECT {', '.join(keys)} FROM conversation_summaries WHERE conversation_id IN "
                    f"({', '.join('?' * len(ids))})", ids)}
        finally:
            conn.close()
    sessions = []
    for item in page:
        row = rows.get(item["session_id"])
        if row is None:
            continue
        state = _state(row)
        sessions.append({"program": PROGRAM, "session_id": row["conversation_id"], "title": c.redact(row["title"], 200),
                         "workspace_path": item["workspace_path"], "live": None,
                         "send_capable": ready and state != "closed" and int(row["step_count"] or 0) > 0,
                         "transport": "agentapi_sidecar",
                         "state": state, "last_active_at": str(row["last_modified_time"] or ""),
                         "preview": c.redact(row["preview"], 200), "_pos": item["_pos"]})
    status = {"ready": "sidecar_connected", "outdated": "reopen_antigravity", "busy": "sidecar_busy"}.get(bridge)
    return {"installed": installed(), "sessions": sessions, "next": resume,
            "bridge_status": status or ("connect_required" if installed() else "not_installed"),
            **({"scanned": c.SCAN_ROWS} if stopped else {})}


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,127}")  # an exact id: a folder name, never an option
_FULL = "transcript_full.jsonl"


def transcript(conversation_id: str) -> pathlib.Path:
    """The chat's own transcript; an id that is not exactly a folder name never stands for another chat's."""
    if not _ID.fullmatch(str(conversation_id or "")):
        return app_dir() / "brain" / "-" / "no-such-transcript.jsonl"
    return app_dir() / "brain" / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"


_ROLES = {"USER_INPUT": "user", "PLANNER_RESPONSE": "assistant", "SYSTEM_MESSAGE": "system"}


def _turns(rows: list[dict]) -> list[dict]:
    return [{"role": _ROLES[r["type"]], "at": r.get("created_at", ""), "text": c.redact(r.get("content"), None),
             c.OFFSET: r.get(c.OFFSET)}
            for r in rows if r.get("type") in _ROLES and r.get("source") != "SYSTEM_SDK"
            and str(r.get("content") or "").strip()]


def read(conversation_id: str, last_n: int, before: Optional[int] = None) -> dict:
    try:
        row = c.first(_summaries("AND conversation_id = ?", (conversation_id,), 1, report_errors=True))
    except (sqlite3.Error, OSError) as exc:
        return c.store_gap(exc)
    if not row:
        return {"state": "closed", "turns": [], "note": "conversation not found"}
    return {"state": _state(row), **c.transcript(transcript(conversation_id), _turns, last_n, before)}


def target(conversation_id: str, state_dir: pathlib.Path) -> tuple[Optional[dict], str, str]:
    """``(row, refusal, held)`` for one choice of the chat, looking at the launch once. The row carries the transcript's
    position taken before reading the summary (``_at``), so input during preparation stays in the watched window.
    ``held`` says why a launch that answers this switched-on registration takes no letter: an older version's
    (reopen Antigravity, its copy brought up to date first when it is older: ``reopen_advice``) or one still answering
    another request (``BUSY``); '' otherwise, and always while no registration of this installation is on
    (connecting adds it)."""
    conv = str(conversation_id or "")
    if not _ID.fullmatch(conv):
        return None, c.SESSION_NOT_FOUND, ""
    at = _file(transcript(conv))
    try:
        row = c.first(_summaries("AND conversation_id = ?", (conv,), 1, report_errors=True))
    except (OSError, sqlite3.Error) as exc:  # unread, which says nothing about whether the chat exists
        return None, c.FAILED, f"the Antigravity chat index could not be read ({type(exc).__name__}); nothing was sent"
    if not row:
        return None, c.SESSION_NOT_FOUND, ""
    if row.get("killed"):
        return None, c.SESSION_CLOSED, ""
    if int(row.get("step_count") or 0) == 0:
        return None, c.SESSION_NOT_STARTED, ""
    from . import connect  # built on this module, so asked at call time
    if not connect.sidecar_registered(state_dir):  # not this installation's switched-on sidecar
        return None, c.ADAPTER_NOT_CONNECTED, ""
    state, launch = _launch_state(state_dir)
    if state == "ready" and launch:
        return {**row, "_launch": launch, "_at": at}, "", ""
    why = reopen_advice(state_dir) if state == "outdated" else BUSY if state == "busy" else ""
    return None, c.ADAPTER_NOT_CONNECTED, f"{why}; nothing was sent" if why else ""


def watermark(row: dict) -> dict:
    """The letter's watch anchor: the transcript position ``target`` took before it read the summary row (``_at``),
    kept across the whole connection, so input that reaches the transcript while the launch is checked or the letter
    prepared stays inside the watched window; without one (a direct look) the transcript's current end. The file
    identity travels with the offset. Save the full log's end too, so even a first look after large tool output
    can start there. Keep just the expected next index after a completed reply, never its text."""
    path = transcript(str(row["conversation_id"]))
    seen = row["_at"] if "_at" in row else _file(path)
    state = _state(row) if seen else "unknown"
    if state == "idle" and not _confirmed_idle(row):
        state = "unknown"
    return {"path": str(path), "offset": seen[2] if seen else 0, "full_at": _file(path.with_name(_FULL)),
            "pre_send_state": state,
            "after_reply": _after_reply(path, seen[:2], seen[2]) if seen and state == "idle" else None,
            **({"file": seen[:2]} if seen else {})}


def _file(path: pathlib.Path) -> Optional[list]:
    """``[device, inode, size]`` of the transcript, or None if it cannot be observed."""
    try:
        found = path.stat()
    except OSError:
        return None
    return [found.st_dev, found.st_ino, found.st_size] if stat.S_ISREG(found.st_mode) else None


def send(row: dict, text: str, *, room: str, state_dir: pathlib.Path, corr_id: str, epoch: str,
         timeout: float = 30.0) -> tuple[str, str]:
    """One request to the sidecar, which sends only after the watcher grants ``corr_id`` of ``epoch``, and only to the
    launch ``target`` proved ready (``row["_launch"]``): a fresh reading of the bridge file may confirm that launch
    but never choose another, and the letter leaves this process only to that port after it proved that secret
    (``fence.exchange``). Only a refusal before ``agentapi`` started is ``failed`` or not connected; after it started,
    anything but a confirmed receipt is ``sent_unconfirmed``. Details carry codes, never the program's words, the
    letter or an exception's text."""
    fence, conv, launch = c.fence(), str(row["conversation_id"]), row.get("_launch")
    if not launch:
        return c.ADAPTER_NOT_CONNECTED, "no Antigravity sidecar launch was chosen for this chat; nothing sent"
    try:
        now = _bridge(state_dir)
    except (OSError, ValueError, LookupError, TypeError):
        return c.ADAPTER_NOT_CONNECTED, "the Antigravity sidecar stopped after the chat was chosen; nothing sent"
    if (now[0], now[2]) != (launch[0], launch[2]) or not hmac.compare_digest(now[1].encode(), launch[1].encode()):
        return c.ADAPTER_NOT_CONNECTED, ("Antigravity started its sidecar again after the chat was chosen; "
                                         "verify the new connection; nothing sent")
    request = {"op": "send", "conversation_id": conv, "text": text, "corr_id": corr_id, "epoch": epoch,
               "title": f"Message from Ouroboros ({room})"[:120], "protocol": SIDECAR_PROTOCOL}
    try:
        answer = fence.exchange(launch[0], launch[1], request, timeout)
    except fence.Silent:
        return c.ADAPTER_NOT_CONNECTED, f"{BUSY}; nothing sent"
    except fence.NotDisclosed:
        return c.ADAPTER_NOT_CONNECTED, "the Antigravity sidecar did not prove itself; nothing sent"
    except (OSError, ValueError):  # the request may have reached the sidecar; no receipt
        return c.SENT_UNCONFIRMED, "no complete sidecar receipt; the letter may have arrived; not resent"
    if answer.get("ok") is True and answer.get("outcome") == "accepted":  # the chat's own record is read after it
        return c.DELIVERED_WAITING, (f"agentapi accepted the letter ({_said(answer)}); when the chat takes it is "
                                    "not confirmed")
    if answer.get("refused") is True:  # the grant was refused before agentapi ran: nothing was sent
        return c.ADAPTER_NOT_CONNECTED, ("The sidecar received no usable grant before launch. The watcher may have "
                                         "refused or its answer may not have arrived in time. Nothing sent.")
    if answer.get("outcome") == "not_started":
        if answer.get("code") == "cmd_wrapper":
            return c.UNSUPPORTED, WRAPPER
        return c.FAILED, f"agentapi could not be started ({_said(answer)}); nothing sent"
    return c.SENT_UNCONFIRMED, f"agentapi gave no confirmed receipt ({_said(answer)}); the letter may have arrived; " \
                               "not resent"


def verify_chat(conversation_id: str, state_dir: pathlib.Path, epoch: str, *, may_act: Callable[[], bool]) -> dict:
    """Whether the sidecar Antigravity runs now, of this version, finds one exact chat as a root conversation
    (``agentapi get-conversation-metadata``, on the watcher's grant): ``{"visible", "code", "mode"?}`` and, when
    visible, the ``verification_ref`` a send may carry to go only through this launch. Nothing of the chat's metadata
    is returned; a refusal says nothing was asked. ``may_act`` (the call's Stop, Panic and admission) is asked last,
    after the pings, immediately before the look (``not_asked``)."""
    conv = str(conversation_id or "")
    if not _ID.fullmatch(conv):
        return {"visible": False, "code": "invalid_session_id"}
    state, snapshot = _launch_state(state_dir)
    if state == "outdated":
        return {"visible": False, "code": "outdated_sidecar", "note": f"{reopen_advice(state_dir)}; nothing was asked"}
    if state == "busy":
        return {"visible": False, "code": "sidecar_busy", "note": f"{BUSY}; nothing was asked"}
    if snapshot is None:
        return {"visible": False, "code": "sidecar_not_running"}
    if not may_act():  # read last: the watcher's and the sidecar's pings before it take seconds
        return {"visible": False, "code": "not_asked"}
    fence = c.fence()
    request = {"op": "verify", "conversation_id": conv, "epoch": epoch, "protocol": SIDECAR_PROTOCOL}
    try:
        answer = fence.exchange(snapshot[0], snapshot[1], request, 20.0)
    except fence.Silent:
        return {"visible": False, "code": "sidecar_busy", "note": f"{BUSY}; nothing was asked"}
    except fence.NotDisclosed:
        return {"visible": False, "code": "sidecar_not_running"}
    except (OSError, ValueError):
        return {"visible": False, "code": "no_receipt"}
    code, mode = str(answer.get("code") or ""), str(answer.get("mode") or "")
    found = {"code": code if _CODE.fullmatch(code) else "no_code", **({"mode": mode} if _CODE.fullmatch(mode) else {})}
    if answer.get("ok") is True and code == "root_conversation":
        return {"visible": True, **found, "verification_ref": launch_ref(snapshot[1], conv)}
    return {"visible": False, **found}


def _ours(row: dict, mark: dict) -> bool:
    """The step that is our letter: a ``SYSTEM_MESSAGE`` of ``SYSTEM`` whose whole content is either the agent-message
    wrapper with ``sender=system`` around exactly the letter sent, or exactly the letter. A wrapper of another sender
    or form, extra words, the person's input quoting it, or an injection of the SDK's is never ours."""
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM" or row.get("truncated_fields"):
        return False
    content = str(row.get("content") or "")
    if c.is_our_letter(content, mark):  # exactly the letter, even one whose own text names the wrapper's tag
        return True
    wrapped = _WRAPPED.fullmatch(content) if "<SYSTEM_MESSAGE>" in content else None
    return bool(wrapped and wrapped.group("sender") == "system" and c.is_our_letter(wrapped.group("body"), mark))


def _input(row: dict) -> bool:
    """The person's input or a message from the system."""
    return row.get("type") == "USER_INPUT" or (row.get("type") == "SYSTEM_MESSAGE" and row.get("source") == "SYSTEM")


def _canonical_body(row: dict, priority: str) -> Optional[str]:
    """Antigravity's complete system envelope as recorded in 2.41.1, including a valid UTC clock."""
    if (row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM" or row.get("status") != "DONE"
            or row.get("truncated_fields")):
        return None
    content = row.get("content")
    match = _CANONICAL.fullmatch(content) if isinstance(content, str) else None
    if match is None or match[2] != priority:
        return None
    try:
        datetime.fromisoformat(match[1])
    except ValueError:
        return None
    return match[3]


def _short_letter(row: dict, corr_id: str) -> bool:
    """Only decide whether to look for a full record. A reference supplies no proof."""
    if (row.get("truncated_fields") != ["content"] or c.is_gap(row) or row.get("type") != "SYSTEM_MESSAGE"
            or row.get("source") != "SYSTEM" or row.get("status") != "DONE"
            or type(row.get("step_index")) is not int or row["step_index"] < 0
            or type(row.get("created_at")) not in (str, int, float) or not row["created_at"]
            or not isinstance(row.get("content"), str)):
        return False
    header = c.REF_RE.match(row["content"].partition(" sender=system priority=MESSAGE_PRIORITY_HIGH content=")[2])
    return bool(header and header[1] == corr_id)


def _matches_cut(full: str, short: str) -> bool:
    """Reproduce Antigravity's cut of the entire envelope, counting even split characters as missing."""
    try:
        raw = full.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if len(raw) <= 4096:
        return False
    # raw is valid UTF-8, so only a partial character at a cut can be dropped.
    head = raw[:2048].decode("utf-8", "ignore")
    tail = raw[-2048:].decode("utf-8", "ignore")
    missing = len(raw) - len(head.encode()) - len(tail.encode())
    return short == f"{head}\n<truncated {missing} bytes>\n{tail}"


def _revision(path: pathlib.Path) -> Optional[list]:
    """A wait can skip another read only while neither file has changed."""
    try:
        info = path.lstat()
    except OSError:
        return None
    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
    return None


def _short_digest(rows: list[dict]) -> str:
    """Remember the complete rows already read, including gaps, without keeping their text."""
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _full_window(handle, start: int) -> tuple[list[dict], int]:
    """The send or the previous window may have ended inside a line, even inside valid JSON."""
    handle.seek(max(0, start - 1))
    boundary = not start or handle.read(1) == b"\n"
    data = handle.read(c.TAIL_BYTES)
    if not boundary:
        skipped = data.find(b"\n") + 1 or len(data)
        start, data = start + skipped, data[skipped:]
    return c.jsonl_lines(data, start, c.TAIL_BYTES)


def _full_letter(candidates: list[dict], path: pathlib.Path, mark: dict) -> tuple[Optional[dict], dict]:
    """Read one window of the same chat's full log. Only the short log orders inputs and answers.

    The files can be flushed separately. Keep the short position until the complete line arrives.
    Save only file positions and revisions, never the letter or other full-log content.
    """
    full = path.with_name(_FULL)
    wait_revision, revision = _revision(path), _revision(full)
    wait = {**mark, "full_wait": [wait_revision, revision]}
    if not revision or not wait_revision:
        return None, wait
    anchor = mark.get("full_at")
    if "full_at" in mark and anchor is None:  # the full log first appeared after the send
        anchor = wait["full_at"] = [*revision[:2], 0]
    rotated = anchor and (anchor[:2] != revision[:2] or revision[2] < anchor[2])
    end = 0
    try:
        root = c.operator_home()
        handle, info = open_confined_file(root, full.relative_to(root).parts)
        with handle:
            if revision != [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]:
                return None, mark
            if not anchor or rotated:  # a legacy mark or a replacement has no usable byte position
                rows, _ = c.jsonl_window_on(handle, None, c.TAIL_BYTES)
            else:
                rows, end = _full_window(handle, anchor[2])
    except (OSError, ValueError, RecursionError):
        return None, mark
    if _revision(full) != revision or _revision(path) != wait_revision:
        return None, mark
    # A quote bearing this reference can precede the real input. Check every candidate against the
    # same bounded page, rejecting conflicting records at one step.
    by_step = {}
    for row in rows:
        index = row.get("step_index")
        if type(index) is int:
            by_step[index] = None if index in by_step else row
    for short in candidates:
        row = by_step.get(short["step_index"])
        if not row or c.is_gap(row) or "truncated_fields" in row:
            continue
        body = _canonical_body(row, "HIGH")
        if (body and type(row.get("created_at")) is type(short["created_at"])
                and row["created_at"] == short["created_at"] and _matches_cut(row["content"], short["content"])
                and c.is_our_letter(body, mark)):
            return short, {**mark, "mixed": True} if rotated else mark
    # A rejected quote cannot pin the search while a later candidate still needs its page.
    if anchor and end > anchor[2] and candidates[-1]["step_index"] not in by_step:
        wait["full_at"] = [*revision[:2], end]
        if revision[2] - anchor[2] > c.TAIL_BYTES:
            wait.pop("full_wait")  # another bounded window can still advance without a write
    return None, wait


def _model_answer(row: dict) -> bool:
    """A finished response of the model itself, in the form the transcript records one (``PLANNER_RESPONSE`` from
    ``MODEL``, ``DONE``); a step that only carries the type's name is nobody's answer."""
    return row.get("type") == "PLANNER_RESPONSE" and row.get("source") == "MODEL" and row.get("status") == "DONE" \
        and bool(str(row.get("content") or "").strip())


def _after_reply(path: pathlib.Path, identity: list, start: int) -> Optional[int]:
    """Idle after a restart can also mean interrupted. Check the last complete step at the original position."""
    if start <= 0:
        return None
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if [opened.st_dev, opened.st_ino] != identity:
                return None
            rows, _ = c.jsonl_window_on(handle, start, c.TAIL_BYTES)
    except (OSError, ValueError):
        return None
    prior = rows[-1] if rows else {}
    step = prior.get("step_index")
    if (not c.is_gap(prior) and type(step) is int and step >= 0
            and isinstance(prior.get("content"), str) and _model_answer(prior)):
        return step + 1
    return None


def _at_line_boundary(path: pathlib.Path, identity: list, offset: int) -> bool:
    """Prove the read did not start inside a row whose newline was still owed."""
    if offset == 0:
        return True
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if [opened.st_dev, opened.st_ino] != identity:
                return False
            handle.seek(offset - 1)
            return handle.read(1) == b"\n"
    except OSError:
        return False


def progress(mark: dict, corr_id: str, conversation_id: str) -> tuple[str, Optional[str], dict]:
    """Observe one bounded transcript window. Preserve an exact take separately from answer attribution. Activity
    before the letter (including an unreadable row) can leave only a shared answer, as can a non-idle send. An idle
    snapshot alone proves no steering: it only allows reading an otherwise separate answer. The mark keeps that
    answer's masked words until the next input or a complete read of the same file with the chat idle again.
    Only the first numbered step after our letter can be a restart notice. Once passed, all steps through
    the answer must be consecutive, including across reads."""
    if not mark.get("path"):
        return "queued", None, mark
    path = pathlib.Path(mark["path"])
    seen = bool(mark.get("seen"))
    waiting = "running" if seen else "queued"
    if not _ID.fullmatch(conversation_id):
        return waiting, None, mark
    if ("full_at" in mark or "full_wait" in mark) and path != transcript(conversation_id):
        return waiting, None, mark
    if mark.get("full_wait"):
        if mark["full_wait"] == [_revision(path), _revision(path.with_name(_FULL))]:
            return waiting, None, mark
        mark = {k: v for k, v in mark.items() if k != "full_wait"}
    previous = mark
    before = _file(path)
    if before is None:
        return waiting, None, mark
    start = int(mark.get("offset") or 0)
    mixed = mark.get("pre_send_state") != "idle" or bool(mark.get("mixed"))
    rotated = before[2] < start or (mark.get("file") and mark["file"] != before[:2])
    if pending := mark.get("pending_short"):
        identity, page_start, end, count, digest = pending
        rotated = rotated or page_start != start  # a truncated file can grow past the original send position
        mixed = mixed or identity != before[:2] or before[2] < end
    expected = mark.get("after_reply")
    if rotated:
        if seen or mark.get("took"):
            return _ambiguous(mark)
        start = 0  # never seek in another file using the original offset
    rows, offset = c.jsonl_after(path, start)
    observed = _file(path)
    if observed is None:
        return waiting, None, {**mark, "mixed": True} if rows else mark
    if observed[:2] != before[:2] or offset < start or observed[2] < offset:
        if not seen and not mark.get("took") and not any(_ours(row, mark) for row in rows):
            # We may still find the exact input on the next read, but cannot exclude intervening work.
            return "queued", None, {**mark, "offset": 0, "file": observed[:2], "mixed": True}
        return _ambiguous(mark)
    # A rewind for a late full record must see the same prefix. Even a longer file on the same
    # inode may have lost an input or gap after the candidate. Appended rows are still read below.
    if pending and (offset < end or _short_digest(rows[:count]) != digest):
        mixed = True
    if rotated:
        mixed = mixed or expected is None
        if not mixed and not offset:
            return waiting, None, mark  # wait for the first complete step of the new file
    elif not seen and not mixed and "after_reply" not in mark and mark.get("file") and rows:
        expected = _after_reply(path, before[:2], start)  # a still-waiting 1.0.5 letter
    mark = {**mark, "offset": offset, "file": before[:2]}
    mark.pop("pending_short", None)
    if not seen and not mixed and offset != start:
        # The terminator of a pre-existing input can be followed by the letter and a shared answer in this read.
        mixed = not rows or not _at_line_boundary(path, before[:2], start)
    if seen and mixed:
        return _ambiguous(mark)
    said, ended = list(mark.get("said") or []), False
    next_step, passed = mark.get("next_step"), bool(mark.get("passed_notice"))
    short = None
    for row in rows:
        index = row.get("step_index")
        if not seen:
            # Account for earlier activity before waiting. Rotation can erase those rows between looks.
            if short is None and _short_letter(row, corr_id):
                if path != transcript(conversation_id):
                    return waiting, None, {**previous, "mixed": mixed}
                candidates = [r for r in rows if _short_letter(r, corr_id)]
                short, checked = _full_letter(candidates, path, previous)
                current = _file(path)
                if current is None or current[:2] != observed[:2] or current[2] < observed[2]:
                    return waiting, None, {**previous, "mixed": True}
                mixed = mixed or bool(checked.get("mixed"))
                if short is None:
                    page = [before[:2], start, offset, len(rows), _short_digest(rows)]
                    return waiting, None, {**checked, "pending_short": page, "mixed": mixed or len(candidates) > 1}
            seen = row is short or _ours(row, mark)
            if seen:
                mark = {**mark, "seen": True, "took": True}
                exact_next = (not said and type(index) is int and index == expected
                              and (row is short or c.is_our_letter(_canonical_body(row, "HIGH"), mark)))
                if mixed or (rotated and not exact_next):
                    return _ambiguous(mark)
                if rotated:  # retry masking in this file, but never skip a restart notice across files
                    previous = {**previous, "offset": 0, "file": before[:2], "after_reply": None}
                elif exact_next:
                    next_step = index + 1
            elif rotated or c.is_gap(row) or _input(row) or row.get("source") == "MODEL":
                mixed = True
            expected = None
            mark["after_reply"] = None
            continue
        if c.is_gap(row) or _ours(row, mark) or _short_letter(row, corr_id):
            return _ambiguous(mark)
        adjacent = type(index) is int and index == next_step
        if passed:
            if not adjacent:
                return _ambiguous(mark)
            next_step = index + 1
        elif next_step is not None:
            if adjacent and not said and _canonical_body(row, "LOW") == _RESTART_NOTICE:
                next_step, passed = index + 1, True
                continue
            next_step = None
        if _input(row):
            ended = True
            break
        if _model_answer(row):
            try:
                said.append(c.redact(row["content"], None))
            except MaskingFailed:
                return "unmasked", None, {**previous, "took": True, "turn_effect": "unknown"}
    if not seen:
        return "queued", None, {**mark, "mixed": mixed}
    mark.update(took=True, next_step=next_step, passed_notice=passed)
    if said:
        row = {} if ended else c.first(_summaries("AND conversation_id = ?", (conversation_id,), 1)) or {}
        observed = _file(path)  # the summary could have changed while this file grew or was replaced
        if observed is None:
            return waiting, None, previous
        if observed[:2] != mark["file"] or observed[2] < offset:
            return _ambiguous(mark)
        if ended or (observed[2] == offset and (_confirmed_idle(row) if passed else _state(row) == "idle")):
            return "replied", "\n".join(said), mark
    if ended:
        return _ambiguous(mark)
    return "running", None, {**mark, "said": said}


def _ambiguous(mark: dict) -> tuple[str, None, dict]:
    mark = {k: v for k, v in mark.items() if k != "said"}
    if mark.get("seen"):
        mark.update(took=True, turn_effect="unknown")
    return "ambiguous", None, mark
