"""Antigravity: conversations read from its own summary store and transcripts; delivery through a registered sidecar.

Reading works out of the box. Sending needs the sidecar (registered at first need or by ``desktop_agent_connect``):
Antigravity itself launches ``hooks/antigravity_sidecar.py``, which sends as an agent message (``agentapi
send-message``, never ``--as-user``), so the recipient chat records it as a system message, not as its person. The
skill reaches the sidecar over loopback with the mutual proof of ``hooks/fence.py`` (port and secret in
``antigravity_bridge.json``), the same on every platform. ``agy /resume`` is never used: it clones the chat into a
CLI copy instead of writing to the open one. An empty chat (zero steps) is ``session_not_started``.

Our letter in the transcript is only a ``SYSTEM_MESSAGE`` from ``SYSTEM`` whose agent-message wrapper names
``sender=system`` and carries exactly the letter sent (``_ours``); the answer is the model's own finished text after
it (``_model_answer``), and ends at the next input of anyone else (the person, or another agent's message).
"""
from __future__ import annotations

import json
import pathlib
import re
import sqlite3
from typing import Callable, Optional

from . import common as c

PROGRAM = "antigravity"
SIDECAR_ID = "ouroboros-bridge"
BRIDGE_FILE = "antigravity_bridge.json"
# The wrapper Antigravity records around an agent message: a preamble, then exactly this block (anchored, whole).
_WRAPPED = re.compile(r"\A.*?<SYSTEM_MESSAGE>\n\[Message\] timestamp=\S+ sender=(?P<sender>\S+) priority=\S+ "
                      r"content=(?P<body>.*)\n</SYSTEM_MESSAGE>\s*\Z", re.DOTALL)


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


def bridge_file(state_dir: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(state_dir) / BRIDGE_FILE


def _bridge(state_dir: pathlib.Path) -> tuple[int, str]:
    """The running sidecar's port and secret as it named them; ValueError/OSError when it names none."""
    live = json.loads(bridge_file(state_dir).read_text(encoding="utf-8"))
    return int(live["port"]), str(live["secret"])


def bridge_ready(state_dir: pathlib.Path) -> bool:
    """The sidecar answers a proven ping now (a port that another program holds proves nothing)."""
    try:
        port, secret = _bridge(state_dir)
        return c.fence().exchange(port, secret, {"op": "ping"}, 2.0).get("ok") is True
    except Exception:  # noqa: BLE001 - not running, stale or unreadable: not ready
        return False


def connected(state_dir: pathlib.Path) -> bool:
    """A send may go through the sidecar: Antigravity is told to run this installation's own sidecar and the person
    has not turned it off, here or in Antigravity's settings (``connect.sidecar_registered``, files only), and it
    answers a proven ping now. A sidecar that still answers after its registration went is never used."""
    from . import connect  # built on this module, so asked at call time
    return connect.sidecar_registered(state_dir) and bridge_ready(state_dir)


def discover(state_dir: pathlib.Path, *, include_closed: bool = False, declined: bool = False,
             keep: Optional[Callable[[dict], bool]] = None, after: Optional[list] = None, limit: int = 20) -> dict:
    """One page of conversations, newest first, from one snapshot of Antigravity's summary store: they are read by
    id, folder and time a batch at a time past the position (``c.keyset_page``), the folder is chosen among those,
    and only the page's conversations are read whole; their titles and previews are masked after the store is
    closed. A store that cannot be read raises, so the listing says so instead of showing no chats. A sidecar the
    person disabled (``declined``) or that is not ``connected`` carries nothing, even while an earlier one answers."""
    ready = not declined and connected(state_dir)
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
    return {"installed": installed(), "bridge_status": "sidecar_connected" if ready else
            ("connect_required" if installed() else "not_installed"), "sessions": sessions, "next": resume,
            **({"scanned": c.SCAN_ROWS} if stopped else {})}


_ID = re.compile(r"[A-Za-z0-9-]{1,128}")


def transcript(conversation_id: str) -> pathlib.Path:
    """The chat's own transcript; an id that is not exactly a folder name never stands for another chat's."""
    if not _ID.fullmatch(str(conversation_id or "")):
        return app_dir() / "brain" / "-" / "no-such-transcript.jsonl"
    return app_dir() / "brain" / conversation_id / ".system_generated" / "logs" / "transcript.jsonl"


_ROLES = {"USER_INPUT": "user", "PLANNER_RESPONSE": "assistant", "SYSTEM_MESSAGE": "system"}


def _turns(rows: list[dict]) -> list[dict]:
    return [{"role": _ROLES[r["type"]], "at": r.get("created_at", ""), "text": c.redact(r.get("content")),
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


def target(conversation_id: str, state_dir: pathlib.Path) -> tuple[Optional[dict], str]:
    row = c.first(_summaries("AND conversation_id = ?", (conversation_id,), 1)) if _ID.fullmatch(
        str(conversation_id or "")) else None
    if not row:
        return None, c.SESSION_NOT_FOUND
    if row.get("killed"):
        return None, c.SESSION_CLOSED
    if int(row.get("step_count") or 0) == 0:
        return None, c.SESSION_NOT_STARTED
    if not connected(state_dir):
        return None, c.ADAPTER_NOT_CONNECTED
    return row, ""


def watermark(row: dict) -> dict:
    path = transcript(str(row["conversation_id"]))
    seen = _file(path)
    return {"path": str(path), "offset": seen[2] if seen else 0, **({"file": seen[:2]} if seen else {})}


def _file(path: pathlib.Path) -> Optional[list]:
    """``[device, inode, size]`` of the transcript as it is now, ``None`` when it cannot be looked at."""
    try:
        found = path.stat()
    except OSError:
        return None
    return [found.st_dev, found.st_ino, found.st_size]


def send(row: dict, text: str, *, room: str, state_dir: pathlib.Path, corr_id: str, epoch: str,
         timeout: float = 30.0) -> tuple[str, str]:
    """One request to the sidecar, which sends only after the watcher grants ``corr_id`` of ``epoch``. The letter
    leaves this process only after the listener proved the sidecar's secret (``fence.exchange``)."""
    request = {"op": "send", "conversation_id": row["conversation_id"], "text": text, "corr_id": corr_id,
               "epoch": epoch, "title": f"Message from Ouroboros ({room})"[:120]}
    fence = c.fence()
    try:
        port, secret = _bridge(state_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return c.ADAPTER_NOT_CONNECTED, f"Antigravity sidecar not running ({exc}); nothing sent"
    try:
        answer = fence.exchange(port, secret, request, timeout)
    except fence.NotDisclosed as exc:
        return c.ADAPTER_NOT_CONNECTED, f"Antigravity sidecar not reachable ({exc}); nothing sent"
    except (OSError, ValueError):  # the request may have reached the sidecar; no receipt
        return c.SENT_UNCONFIRMED, "no complete sidecar receipt; the letter may have arrived; not resent"
    if answer.get("ok"):  # agentapi took the letter; the chat's own record of it (``_ours``) is still to come
        return c.DELIVERED_WAITING, "agentapi accepted the letter; not yet seen in the chat: " + c.redact(
            answer.get("detail") or "no detail", 300)
    if answer.get("refused"):  # the grant was refused before agentapi ran: nothing was sent
        return c.ADAPTER_NOT_CONNECTED, c.redact(answer.get("detail"), 400)
    if answer.get("outcome_unknown") is True:
        return c.SENT_UNCONFIRMED, c.redact(answer.get("detail") or "agentapi outcome unknown; not resent", 400)
    return c.FAILED, c.redact(answer.get("detail") or "agentapi send-message refused", 400)


def _ours(row: dict, mark: dict) -> bool:
    """The step that is our letter: a ``SYSTEM_MESSAGE`` of ``SYSTEM`` whose whole content is either the agent-message
    wrapper with ``sender=system`` around exactly the letter sent, or exactly the letter. A wrapper of another sender
    or form, extra words, the person's input quoting it, or an injection of the SDK's is never ours."""
    if row.get("type") != "SYSTEM_MESSAGE" or row.get("source") != "SYSTEM":
        return False
    content = str(row.get("content") or "")
    if "<SYSTEM_MESSAGE>" in content:
        wrapped = _WRAPPED.fullmatch(content)
        return bool(wrapped and wrapped.group("sender") == "system" and c.is_our_letter(wrapped.group("body"), mark))
    return c.is_our_letter(content, mark)


def _anothers_input(row: dict, mark: dict) -> bool:
    """A step that someone else put in the chat: the person's input, or a system message that is not our letter
    (another agent's message). The model's answer to us ends before it."""
    return row.get("type") == "USER_INPUT" or (row.get("type") == "SYSTEM_MESSAGE" and row.get("source") == "SYSTEM"
                                              and not _ours(row, mark))


def _model_answer(row: dict) -> bool:
    """A finished response of the model itself, in the form the transcript records one (``PLANNER_RESPONSE`` from
    ``MODEL``, ``DONE``); a step that only carries the type's name is nobody's answer."""
    return row.get("type") == "PLANNER_RESPONSE" and row.get("source") == "MODEL" and row.get("status") == "DONE" \
        and bool(str(row.get("content") or "").strip())


def progress(mark: dict, corr_id: str, conversation_id: str) -> tuple[str, Optional[str], dict]:
    """``(state, reply, mark)``: the model's answers after our letter (``_ours``, ``_model_answer``), read forward from
    ``mark`` (which advances and keeps all that was said, masked), up to the next input of anyone else
    (``_anothers_input``: the answer ends there, and with nothing said yet it is ``ambiguous``). ``replied`` once that
    turn ended, or once the chat is idle and nothing of its transcript is left to read: one call reads one bounded
    window, and a long turn's last words come in a later one. That end is seen, never assumed: the same file (``file``)
    still there and exactly as long as what was read; a transcript that is gone or unreadable is waited on, and one
    replaced under our letter is ``ambiguous``."""
    if not mark.get("path"):
        return "queued", None, mark
    previous = mark
    path = pathlib.Path(mark["path"])
    before = _file(path)
    if before is None:
        return ("running" if mark.get("seen") else "queued"), None, mark
    if mark.get("file") and mark["file"] != before[:2]:
        if mark.get("seen"):
            return "ambiguous", None, mark
        mark = {**mark, "offset": 0}  # replaced before our letter showed: read the new file from its start
    mark = {**mark, "file": before[:2]}
    rows, offset = c.jsonl_after(path, int(mark.get("offset") or 0))
    seen, said, ended = bool(mark.get("seen")), list(mark.get("said") or []), False
    for row in rows:
        if c.is_gap(row):  # an unreadable step inside our turn could be anyone's words: never guessed
            if seen:
                return "ambiguous", None, {**mark, "offset": offset, "seen": True, "said": said}
            continue
        if not seen:
            seen = _ours(row, mark)
            continue
        if _anothers_input(row, mark):
            ended = True
            break
        if _model_answer(row):
            said.append(c.redact(row["content"], None))
    mark = {**mark, "offset": offset, "seen": seen, "said": said}
    if not seen:
        return "queued", None, mark
    summary = c.first(_summaries("AND conversation_id = ?", (conversation_id,), 1)) or {}
    if said and (ended or _state(summary) == "idle"):
        observed = _file(path)
        if observed is None:
            return ("running" if previous.get("seen") else "queued"), None, previous
        if observed[:2] != mark["file"]:
            return "ambiguous", None, mark
        if ended or observed[2] == offset:
            return "replied", "\n".join(said), mark
    return ("ambiguous" if ended else "running"), None, mark
