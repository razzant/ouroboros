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
or in the agent-message wrapper with ``sender=system`` (``_ours``); the answer is the model's own finished text after
it (``_model_answer``), and ends at the next input of anyone else (the person, or another agent's message).
One exact restart notice can follow the letter in an otherwise clean, idle chat; see ``progress``.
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
    if row.get("not_fully_idle") or str(row.get("status") or "").endswith("RUNNING"):
        return "busy"
    return "idle" if str(row.get("status") or "").endswith("IDLE") else "unknown"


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
    row = c.first(_summaries("AND conversation_id = ?", (conv,), 1))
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
    path = transcript(str(row["conversation_id"]))
    at = row.get("_at")
    state = _state(row) if at else "unknown"
    if state == "idle" and not _confirmed_idle(row):
        state = "unknown"
    seen = at if state == "idle" else _file(path)
    return {"path": str(path), "offset": seen[2] if seen else 0, "pre_send_state": state,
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
        return c.DELIVERED_WAITING, f"agentapi accepted the letter ({_said(answer)})"
    if answer.get("refused") is True:  # the grant was refused before agentapi ran: nothing was sent
        return c.ADAPTER_NOT_CONNECTED, ("Ouroboros did not grant this letter (stopped, Panic, skill off or a stale "
                                         "request); nothing sent")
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
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM":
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
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM" or row.get("status") != "DONE":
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


def _model_answer(row: dict) -> bool:
    """A finished response of the model itself, in the form the transcript records one (``PLANNER_RESPONSE`` from
    ``MODEL``, ``DONE``); a step that only carries the type's name is nobody's answer."""
    return row.get("type") == "PLANNER_RESPONSE" and row.get("source") == "MODEL" and row.get("status") == "DONE" \
        and bool(str(row.get("content") or "").strip())


def _follows_reply(path: pathlib.Path, identity: list, start: int, index: int) -> bool:
    """Idle after a restart can also mean interrupted. Check the last complete step at the original position."""
    if start <= 0 or index <= 0:
        return False
    try:
        with path.open("rb") as handle:
            opened = os.fstat(handle.fileno())
            if [opened.st_dev, opened.st_ino] != identity:
                return False
            rows, _ = c.jsonl_window_on(handle, start, c.TAIL_BYTES)
    except (OSError, ValueError):
        return False
    prior = rows[-1] if rows else {}
    step = prior.get("step_index")
    return (not c.is_gap(prior) and type(step) is int and step == index - 1
            and isinstance(prior.get("content"), str) and _model_answer(prior))


def progress(mark: dict, corr_id: str, conversation_id: str) -> tuple[str, Optional[str], dict]:
    """Read one bounded window after the mark and keep masked model text until the next input or a complete idle read.

    For a chat observed idle after a finished answer, the first step after our letter can be the restart notice.
    The mark carries activity before the letter and this one-step window across reads of the same file. Every other
    input ends the reply window. A gap inside the turn leaves the answer ambiguous.
    """
    if not mark.get("path"):
        return "queued", None, mark
    previous = mark
    path = pathlib.Path(mark["path"])
    before, seen = _file(path), bool(mark.get("seen"))
    waiting = "running" if seen else "queued"
    if before is None:
        return waiting, None, mark
    file, idle = mark.get("file"), mark.get("pre_send_state") == "idle"
    start = int(mark.get("offset") or 0)
    anchored = idle and bool(file) and not mark.get("mixed")
    if (file and file != before[:2]) or before[2] < start:
        if seen:
            return "ambiguous", None, mark
        # Rotation before the letter still allows an ordinary answer. Never pass a notice on this new file.
        start, anchored = 0, False
    rows, offset = c.jsonl_after(path, start)
    if anchored and offset != start:
        observed = _file(path)
        if observed is None:
            return waiting, None, previous
        if observed[:2] != file or offset < start or observed[2] < offset:
            if not seen and not any(_ours(row, mark) for row in rows):
                return "queued", None, {**previous, "offset": 0, "mixed": True}
            return "ambiguous", None, previous
    mark = {**mark, "file": before[:2]}
    # A newline alone may have finished the row that was partial at target selection.
    # Advancing past it must not turn that position into a clean restart anchor.
    mixed = not anchored or (not seen and not rows and offset != start)
    said, ended = list(mark.get("said") or []), False
    # A numbered letter opens exactly one slot. Once used, require consecutive steps through the reply.
    next_step = mark.get("next_step") if anchored and seen else None
    passed = bool(mark.get("passed_notice"))
    for row in rows:
        if c.is_gap(row):
            if seen:
                return "ambiguous", None, {**mark, "offset": offset, "seen": True, "said": said}
            mixed = True
            continue
        ours, index = _ours(row, mark), row.get("step_index")
        if not seen:
            seen = ours
            if (seen and not mixed and not said and type(index) is int
                    and c.is_our_letter(_canonical_body(row, "HIGH"), mark)
                    and _follows_reply(path, file, start, index)):
                next_step = index + 1
            mixed = mixed or not seen
            continue
        adjacent = type(index) is int and index == next_step
        if passed:
            if not adjacent:
                return "ambiguous", None, mark
            next_step = index + 1
        elif next_step is not None:
            if adjacent and not said and _canonical_body(row, "LOW") == _RESTART_NOTICE:
                next_step, passed = index + 1, True
                continue
            next_step = None
        if _input(row) and (not ours or passed):
            ended = True
            break
        if _model_answer(row):
            said.append(c.redact(row["content"], None))
    mark = {**mark, "offset": offset, "seen": seen, "said": said}
    if idle:
        mark.update(mixed=mixed, next_step=next_step, passed_notice=passed)
    if not seen:
        return "queued", None, mark
    summary = c.first(_summaries("AND conversation_id = ?", (conversation_id,), 1)) or {}
    if said and (ended or (_confirmed_idle(summary) if passed else _state(summary) == "idle")):
        observed = _file(path)
        if observed is None:
            return waiting, None, previous
        if observed[:2] != mark["file"] or observed[2] < offset:
            return "ambiguous", None, mark
        if ended or observed[2] == offset:
            return "replied", "\n".join(said), mark
    return ("ambiguous" if ended else "running"), None, mark
