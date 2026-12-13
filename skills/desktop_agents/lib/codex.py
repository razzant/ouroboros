"""Codex: threads from Codex's own state database, delivery only through Codex's own message queue, replies read
from the thread's rollout.

A send is one ``codex queue --thread <full uuid> --message <text>`` under the person's own ``CODEX_HOME`` (the
contract of codex-cli 0.177.1's ``codex queue --help``): Codex keeps the message in its queue store, and the Codex
that holds the thread runs it as the thread's next turn (seen in a live probe). The receipt ``Queued message <id> for
thread <uuid>.`` proves queueing only; the answer is proved by the thread's own next turn carrying our ref. An
archived thread or a finished ``codex exec`` run is refused before the queue. Nothing here observes which thread a
running Codex holds, so ``queued_next_turn`` may wait until the person opens the thread. ``--resume``, ``--remote``,
``codex exec resume`` and a forced wake are never used, and an uncertain submission is never retried.

``codex queue`` takes the text only as ``--message``. On Windows that argv stays whole only through the native
``codex.exe``; a ``codex.cmd``/``.bat`` wrapper passes it through ``cmd.exe``, which cuts a multi-line letter at its
first line break, so such an installation is refused (``unsupported``) before anything is queued. Codex has no
separate role for another agent's message: the signed letter is the thread's ordinary user input, and the thread
keeps its own sandbox, tool policy and approval mode (the letter grants nothing).
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
from typing import Callable, Optional

from . import common as c

PROGRAM = "codex"
QUEUE_TIMEOUT_SEC = 30
_SKIPPED_SOURCES = ("exec",)


def codex_home() -> pathlib.Path:
    return c.program_dir("CODEX_HOME", ".codex")


def _env() -> dict:
    return c.child_env(CODEX_HOME=str(codex_home()))


def binary() -> str:
    """The codex executable; on Windows the native ``codex.exe`` first (on PATH, then the standalone installer's
    places), a wrapper found only as ``codex`` last (``shell_wrapper`` names it)."""
    if not c.windows():
        return shutil.which("codex") or ""
    local = os.environ.get("LOCALAPPDATA", "").strip()
    for found in (shutil.which("codex.exe") or "",
                  str(pathlib.Path(local, "Programs", "OpenAI", "Codex", "bin", "codex.exe")) if local else "",
                  str(codex_home() / "packages" / "standalone" / "current" / "bin" / "codex.exe")):
        if found and os.path.isfile(found):
            return found
    return shutil.which("codex") or ""


def shell_wrapper(exe: str) -> bool:
    """A Windows ``.cmd``/``.bat`` wrapper, whose ``cmd.exe`` would cut a multi-line ``--message``."""
    return c.windows() and os.path.splitext(str(exe))[1].lower() in (".cmd", ".bat")


_WRAPPER = ("on Windows a multi-line letter needs the native codex.exe; this Codex is reached through a cmd.exe "
            "wrapper, which would cut it; nothing queued")


_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_RECEIPT = re.compile(r"^Queued message (\S+) for thread ([0-9a-f-]{36})\.", re.M)


def _state_db() -> Optional[pathlib.Path]:
    found = sorted(codex_home().glob("state_*.sqlite"),
                   key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1)
    return found[-1] if found else None


_COLUMNS = ("id", "rollout_path", "cwd", "title", "name", "archived", "updated_at_ms", "preview", "source")


def threads(*, session_id: str = "", include_closed: bool = False, limit: int = 50,
            include_exec: bool = False, report_errors: bool = False) -> list[dict]:
    db = _state_db()
    if not db:
        return []
    where = ["source NOT LIKE '{%'"] + ([] if include_exec else [f"source != '{s}'" for s in _SKIPPED_SOURCES])
    args: list = []
    if session_id:  # the exact id only: a name is never a write address
        where.append("id = ?")
        args.append(session_id)
    if not include_closed:
        where.append("archived = 0")
    sql = ("SELECT id, rollout_path, cwd, title, name, archived, updated_at_ms, preview, source FROM threads WHERE "
           + " AND ".join(where) + " ORDER BY updated_at_ms DESC LIMIT ?")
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
    return [dict(zip(_COLUMNS, row)) for row in rows]


def _iso(ms) -> str:
    from datetime import datetime, timezone
    try:
        return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).isoformat(timespec="seconds")
    except (TypeError, ValueError, OSError):
        return ""


def discover(*, include_closed: bool = False, keep: Optional[Callable[[dict], bool]] = None,
             after: Optional[list] = None, limit: int = 20) -> dict:
    """One page of threads, newest first, from one snapshot of Codex's store: threads are read by id, folder and
    time a batch at a time past the position (``c.keyset_page``), the folder is chosen among those, and only the
    page's threads are read whole; their titles and previews are masked after the store is closed. A store that
    cannot be read raises, so the listing says so instead of showing no threads."""
    exe = binary()
    sends = bool(exe) and not shell_wrapper(exe)
    db, page, resume, stopped, rows = _state_db(), [], None, False, {}
    if db:
        conn = c.readonly_sqlite(db)
        try:
            conn.execute("BEGIN")  # the page and its threads from one state of the store
            where = " AND ".join(["source NOT LIKE '{%'", *(f"source != '{s}'" for s in _SKIPPED_SOURCES),
                                  *([] if include_closed else ["archived = 0"])])

            def fetch(past: Optional[list], n: int) -> list[dict]:
                since = " AND (COALESCE(updated_at_ms, 0) < ? OR (COALESCE(updated_at_ms, 0) = ? AND id < ?))"
                found = conn.execute(
                    f"SELECT id, cwd, COALESCE(updated_at_ms, 0) FROM threads WHERE {where}{since if past else ''}"
                    " ORDER BY 3 DESC, id DESC LIMIT ?", (*((past[0], past[0], past[1]) if past else ()), n))
                return [{"session_id": str(i), "workspace_path": str(cwd or ""), "_pos": [t, str(i)]}
                        for i, cwd, t in found.fetchall()]

            page, resume, stopped = c.keyset_page(fetch, keep, after, limit)
            ids = [p["session_id"] for p in page]
            if ids:
                rows = {str(r[0]): dict(zip(_COLUMNS, r)) for r in conn.execute(
                    f"SELECT {', '.join(_COLUMNS)} FROM threads WHERE id IN ({', '.join('?' * len(ids))})", ids)}
        finally:
            conn.close()
    out = [{"program": PROGRAM, "session_id": t["id"], "title": c.redact(t["name"] or t["title"], 200),
            "workspace_path": str(t["cwd"] or ""), "live": None,
            "send_capable": sends and not t["archived"] and bool(_UUID.fullmatch(str(t["id"]))),
            "transport": "codex_queue",
            "state": "archived" if t["archived"] else "unknown", "last_active_at": _iso(t["updated_at_ms"]),
            "preview": c.redact(t["preview"], 200), "_pos": p["_pos"]}
           for p in page if (t := rows.get(p["session_id"]))]
    return {"installed": bool(exe), "bridge_status": ("ready" if sends else "read_only") if exe else "not_installed",
            **({"error": _WRAPPER} if exe and not sends else {}), "sessions": out, "next": resume,
            **({"scanned": c.SCAN_ROWS} if stopped else {})}


# Context Codex itself puts in the user's role (project instructions, environment, an abort marker), not anyone's
# words. Only these exact wrappers are hidden: a person's own turn that happens to start with "<" stays a turn, so it
# still counts as someone else's words inside our turn (ambiguous), never as silence. A person can type these very
# words too: ``_typed`` is what tells the two apart.
_INJECTED = re.compile(r"\s*(?:# AGENTS\.md instructions\b|<(?:environment_context|user_instructions|turn_aborted)>)")


def _injected(text: str) -> bool:
    return bool(_INJECTED.match(text))


def _typed(row: dict) -> Optional[str]:
    """The text of Codex's own ``user_message`` event: it marks input the thread was given (typed, steered, queued),
    beside that input's user row, and context Codex injects has none."""
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    given = row.get("type") == "event_msg" and payload.get("type") == "user_message"
    return str(payload.get("message") or "") if given else None


def _media(row: dict) -> bool:
    """Input that is more than text: an image in a user row, or one listed on Codex's ``user_message`` event."""
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    if row.get("type") == "event_msg" and payload.get("type") == "user_message":
        return bool(payload.get("images") or payload.get("local_images"))
    content = payload.get("content") if payload.get("role") == "user" else None
    return isinstance(content, list) and any(isinstance(part, dict) and part.get("type") not in (
        "text", "input_text", "output_text") for part in content)


def _turns(rows: list[dict]) -> list[dict]:
    turns, typed = [], {_typed(row) for row in rows}
    for row in rows:
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        if row.get("type") == "response_item" and payload.get("type") == "message" \
                and payload.get("role") in ("user", "assistant"):
            text = c.text_of(payload.get("content"))
            if text.strip() and (text in typed or not _injected(text)):
                turns.append({"role": payload["role"], "at": row.get("timestamp", ""), "text": c.redact(text),
                              c.OFFSET: row.get(c.OFFSET)})
    return turns


def state_of(rows: list[dict]) -> str:
    """``busy`` after a started turn, ``held`` after an aborted one, else ``idle``."""
    for row in reversed(rows):
        kind = (row.get("payload") or {}).get("type") if row.get("type") == "event_msg" else ""
        if kind == "task_started":
            return "busy"
        if kind == "task_complete":
            return "idle"
        if kind == "turn_aborted":
            return "held"
    return "unknown"


def read(session_id: str, last_n: int, before: Optional[int] = None) -> dict:
    """The thread's last turns (``c.transcript``: ``earlier`` names what lies before them); its state from the
    rollout's end, also when the turns come from further back."""
    try:
        row = c.first(threads(session_id=session_id, include_closed=True, limit=1, report_errors=True))
    except (sqlite3.Error, OSError) as exc:
        return c.store_gap(exc)
    if not row:
        return {"state": "closed", "turns": [], "note": "thread not found"}
    path, tail = pathlib.Path(row["rollout_path"] or ""), []

    def turns_of(rows: list[dict]) -> list[dict]:
        tail[:] = rows  # the rollout's end when no earlier position is asked
        return _turns(rows)

    shown = c.transcript(path, turns_of, last_n, before)
    state = "archived" if row["archived"] else state_of(tail if before is None else c.jsonl_tail(path))
    return {"state": state, **shown}


def target(session_id: str) -> tuple[Optional[dict], str, str]:
    """``(row, refusal, detail)``: the exact thread by its full UUID from Codex's own store, else a typed refusal
    before any queue effect (a name is never an address: ``codex queue`` would also accept an exact name)."""
    exe = binary()
    if not exe:
        return None, c.ADAPTER_NOT_CONNECTED, "the codex CLI is not on PATH"
    if shell_wrapper(exe):
        return None, c.UNSUPPORTED, _WRAPPER
    if not _UUID.fullmatch(session_id):
        return None, c.SESSION_NOT_FOUND, "a Codex thread is addressed by its full UUID only"
    row = c.first(threads(session_id=session_id, include_closed=True, limit=1, include_exec=True))
    if not row or row["id"] != session_id:
        return None, c.SESSION_NOT_FOUND, ""
    if row["archived"]:
        return None, c.SESSION_CLOSED, "the thread is archived"
    if row["source"] in _SKIPPED_SOURCES:
        return None, c.SESSION_CLOSED, "a finished `codex exec` run takes no further turns"
    return row, "", ""


def watermark(row: dict) -> dict:
    path = pathlib.Path(row.get("rollout_path") or "")
    return {"path": str(path), "offset": c.file_size(path)}


def send(row: dict, text: str, *, run=c.run) -> tuple[str, str]:
    """Exactly one ``codex queue`` for the thread ``target`` returned. ``queued_next_turn`` only on Codex's own
    receipt naming this thread; a command that ran without one is ``sent_unconfirmed`` (it may be queued: watched,
    never resent, never another route); one that never started is ``failed``."""
    thread, exe = str(row["id"]), binary()
    if not _UUID.fullmatch(thread) or text.startswith("-"):
        return c.FAILED, "not a full thread UUID or a signed letter; nothing queued"
    if not exe or shell_wrapper(exe):
        return c.UNSUPPORTED, _WRAPPER if exe else "the codex CLI is not on PATH; nothing queued"
    argv = [exe, "queue", "--thread", thread, "--message", text]
    try:
        done = run(argv, timeout=QUEUE_TIMEOUT_SEC, cwd=str(c.operator_home()), env=_env())
    except subprocess.TimeoutExpired:
        return c.SENT_UNCONFIRMED, "codex queue timed out; the message may be queued; not resent"
    except OSError as exc:
        return c.FAILED, f"codex queue could not start: {exc}; nothing queued"
    out = c.redact(f"{done.stdout}\n{done.stderr}".strip(), 400)
    receipt = _RECEIPT.search(done.stdout or "")
    if done.returncode == 0 and receipt and receipt.group(2) == thread:
        return c.QUEUED_NEXT_TURN, f"queued as Codex message {receipt.group(1)}; the answer is the thread's next turn"
    return c.SENT_UNCONFIRMED, (f"codex queue exited {done.returncode} without a receipt for this thread: {out}; "
                                "the outcome is uncertain, not resent")


def receipt_id(detail: str) -> str:
    """The id Codex gave the queued message, as ``send`` recorded it from the receipt ("" if none)."""
    found = re.match(r"queued as Codex message (\S+);", detail or "")
    return found.group(1) if found else ""


def _user_text(row: dict) -> Optional[str]:
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    if row.get("type") == "response_item" and payload.get("type") == "message" and payload.get("role") == "user":
        return c.text_of(payload.get("content"))
    return None


def progress(mark: dict, corr_id: str) -> tuple[str, Optional[str], dict]:
    """``(state, reply, mark)`` of our message in the rollout, read forward from ``mark`` (which advances): ``queued``
    until a user turn that is exactly our letter appears, then ``running`` until the turn's final agent message.
    An aborted turn is ``interrupted`` for good (no later turn is ours); anyone else's words inside it make it
    ``ambiguous``; Codex re-recording our own letter is not someone else's words. A row shaped like injected context
    is Codex's own only in a rollout that marks given input (``_typed``): it marked our letter and not this row. Inside
    our turn every input Codex marks, and every image, is someone's, unless it is exactly our letter again."""
    if mark.get("closed"):  # the turn on our letter ended without an answer: nothing later is attributed
        return "interrupted", None, mark
    if not mark.get("path"):
        return "queued", None, mark
    rows, offset = c.jsonl_after(pathlib.Path(mark["path"]), int(mark.get("offset") or 0))
    seen, marked, context = (bool(mark.get(key)) for key in ("seen", "marked", "context"))
    for row in rows:
        if c.is_gap(row):  # an unreadable record inside our turn could be anyone's words: never guessed
            if seen:
                return "ambiguous", None, {**mark, "offset": offset, "seen": True}
            continue
        text, typed = _user_text(row), _typed(row)
        marked = marked or c.is_our_letter(typed, mark)
        if not seen:
            seen = c.is_our_letter(text, mark)  # exactly what was queued; a quoted ref is someone's words
            continue
        if _media(row) or (typed is not None and not c.is_our_letter(typed, mark)):
            return "ambiguous", None, {**mark, "offset": offset, "seen": True}
        if text is not None and text.strip() and not c.is_our_letter(text, mark):
            if not _injected(text):
                return "ambiguous", None, {**mark, "offset": offset, "seen": True}
            context = True
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        kind = payload.get("type") if row.get("type") == "event_msg" else ""
        if kind == "turn_aborted":
            return "interrupted", None, {**mark, "offset": offset, "seen": True, "closed": "turn_aborted"}
        if kind == "task_complete":
            if context and not marked:
                return "ambiguous", None, {**mark, "offset": offset, "seen": True}
            said = payload.get("last_agent_message")
            reply = said.strip() if isinstance(said, str) else ""
            if not reply:  # a turn that ended with no words (or with something that is not text): no answer
                return "interrupted", None, {**mark, "offset": offset, "seen": True, "closed": "no_text"}
            return "replied", reply, {**mark, "offset": offset}
    return (("running" if seen else "queued"), None,
            {**mark, "offset": offset, "seen": seen, "marked": marked, "context": context})
