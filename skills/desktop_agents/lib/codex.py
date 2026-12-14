"""Codex: threads from Codex's own state database, delivery only through Codex's own message queue, replies read
from the thread's rollout.

A send is one ``codex queue --thread <full uuid> --message <text>`` under the person's own ``CODEX_HOME`` (the
contract of codex-cli 0.177.1's ``codex queue --help``): Codex keeps the message in its queue store, and the Codex
that holds the thread runs it as a turn of its own once the turn running there ends (seen in a live probe). The
receipt ``Queued message <id> for thread <uuid>.`` proves queueing only. An archived thread or a finished ``codex
exec`` run is refused before the queue, and so is a thread observed interrupted as a precaution: its queue may
wait until the person goes on there. The send says whether a turn was running in its snapshot; idle proves
nothing more, since nothing here observes which thread a running Codex holds, so ``queued_next_turn`` may wait until
the person opens the thread and no time is promised. Nothing here puts a letter into a turn already running.
``--resume``, ``--remote``, ``codex exec resume`` and a forced wake are never used, and an uncertain submission is
never retried. While a letter is locally retained, a second to that thread is refused until Codex's own record
shows it taken (``reconcile_queue``, ``Outbox.begin``). A local expiry does not recall or cancel anything.

The answer is proved by identities, never by the absence of other words after a position: a turn whose start, input
and end the rollout records under one turn id, that Codex started from its queue (when it says what started a turn),
whose only input is our exact letter (Desktop's own ``UserMessage`` item, one id, in this thread; else the CLI's
``user_message`` event) and that completed with words, all read on in the same file from where the last read ended
(``_read_on``). A letter taken where no turn's start was seen, beside anyone's other input, under an id that names
another thread or turn, in a turn the person started, across an unreadable or misshapen record or in a replaced or
rewritten file, is ``ambiguous``: that turn's final belongs to no single letter, and an earlier version's answer
taken without this proof is never shown or handed on (``unproved``).

``codex queue`` takes the text only as ``--message``. On Windows that argv stays whole only through the native
``codex.exe``; a ``codex.cmd``/``.bat`` wrapper passes it through ``cmd.exe``, which cuts a multi-line letter at its
first line break, so such an installation is refused (``unsupported``) before anything is queued. Codex has no
separate role for another agent's message: the signed letter is the thread's ordinary user input, and the thread
keeps its own sandbox, tool policy and approval mode (the letter grants nothing).
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
from typing import Any, Callable, Optional

from . import common as c
from .store import EXPIRED, FAILED, PENDING_SEND

PROGRAM = "codex"
QUEUE_TIMEOUT_SEC = 30
_SKIPPED_SOURCES = ("exec",)
_WINDOW = 4_000_000  # one read of a rollout (``c.jsonl_after``'s window)
_TAIL = 256  # the bytes before a mark's offset whose digest, with the file's identity, is the mark's witness
_LOOKS = 8  # the reads a send may take to see whether an earlier letter was taken
# Desktop's note on a user row: its turn and each part's origin. Observed on two local Codex Desktop 0.177.3
# turns (2026-12-13). Recheck on rollout format changes: misclassifying real input as context can mislabel an answer.
_META = "internal_chat_message_metadata_passthrough"
_ENDS = ("task_complete", "turn_aborted")
_ANSWER = ("reply_text", "late_report", "post_body")  # where a letter's record keeps an answer to show or hand on
_ANSWER_HISTORY = (*_ANSWER, "delivered_by", "pointer", "late_delivery", "reply_delivered_at")
HELD = ("an earlier Ouroboros letter may still wait in this thread's Codex queue; it holds this thread until the "
        "rollout proves the letter was taken or outbox cleanup removes its record. A terminal record becomes "
        "eligible for cleanup 30 days after its last change; cleanup does not cancel the letter in Codex")
NUL_LETTER = "a Codex letter cannot contain a NUL character; nothing queued"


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


def _payload(row: dict) -> dict:
    payload = row.get("payload")
    return payload if isinstance(payload, dict) else {}


def _context(payload: dict) -> bool:
    """A user row that is Codex's own context, not anyone's words (such a row has no input item of its own): with
    Desktop's note, text parts only, each marked ``agents_md`` or ``harness`` (one mark per part); without the note,
    one of the exact wrappers the CLI injects. Any other user row is input, never silence: a note that is misshapen,
    leaves a part unmarked, marks one as the person's or of unknown origin, or covers media."""
    content = payload.get("content")
    if payload.get("role") != "user" or not (isinstance(content, str) or isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type") in ("text", "input_text") for part in content)):
        return False
    if _META not in payload:
        return _injected(c.text_of(content))
    meta = payload[_META]
    marks = meta.get("content_item_metadata") if isinstance(meta, dict) else None
    return isinstance(content, list) and isinstance(marks, list) and 0 < len(marks) == len(content) and all(
        isinstance(mark, dict) and isinstance(mark.get("provenance"), dict)
        and mark["provenance"].get("type") in ("agents_md", "harness") for mark in marks)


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
    """The chat's words: every assistant row, and every user row but Codex's own context (one the person typed as
    such context's exact words is still theirs)."""
    turns, typed = [], {_typed(row) for row in rows}
    for row in rows:
        payload = _payload(row)
        role = payload.get("role")
        if row.get("type") == "response_item" and payload.get("type") == "message" and role in ("user", "assistant"):
            text = c.text_of(payload.get("content"))
            if text.strip() and (role == "assistant" or text in typed or not _context(payload)):
                turns.append({"role": role, "at": row.get("timestamp", ""), "text": c.redact(text),
                              c.OFFSET: row.get(c.OFFSET)})
    return turns


def state_of(rows: list[dict]) -> str:
    """``busy`` after a started turn, ``held`` after an aborted one, else ``idle``."""
    for row in reversed(rows):
        kind = _payload(row).get("type") if row.get("type") == "event_msg" else ""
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
    before any queue effect (a name is never an address: ``codex queue`` would also accept an exact name). The row
    carries the state and watermark from the same bounded prefix. A last turn observed interrupted is refused
    as a precaution: the rollout cannot say whether the person's Codex will run another queued letter."""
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
    observed, mark = _snapshot(row)
    if observed == "held":
        return None, c.HELD_BY_RECIPIENT, ("the thread's last observed turn was interrupted and its queue may wait "
                                           "for the person to go on there; nothing was queued")
    return {**row, "observed": observed, "watermark": mark}, "", ""


def _snapshot(row: dict) -> tuple[str, dict]:
    """Observe state and cursor from one bounded tail. Leave a torn append for the watcher without rewinding
    before that tail if no complete line ends there."""
    mark = {"path": row.get("rollout_path") or "", "thread": str(row.get("id") or ""), "offset": 0}
    try:
        with open(mark["path"], "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            start = max(0, size - c.TAIL_BYTES)
            base = max(0, start - 1)
            handle.seek(base)
            tail = handle.read(size - base)
            end = tail.rfind(b"\n") + 1
            cursor = base + end if end else start  # _read_on skips a suffix if this is inside a record
            # At a nonzero start, omit the preceding byte and any first line that starts outside the window.
            head = (1 if tail.startswith(b"\n") else tail.find(b"\n") + 1) if start else 0
            rows, _ = c.jsonl_lines(tail[head:end], 0, len(tail) + 1)
            mark.update(offset=cursor, file=_witness(handle, cursor))
    except OSError:  # no proved position: never skip a possible abort on a second, later read
        return "unknown", mark
    return state_of(rows), mark


def _witness(handle: Any, offset: int) -> list:
    """Which file ``handle`` reads (device, inode) and a digest of its bytes just before ``offset``: a later read that
    finds both again goes on in the same file, only appended to since (not replaced, cut or rewritten there)."""
    info = os.fstat(handle.fileno())
    handle.seek(max(0, offset - _TAIL))
    return [info.st_dev, info.st_ino, hashlib.sha256(handle.read(min(offset, _TAIL))).hexdigest()[:32]]


def _read_on(path: pathlib.Path, offset: int, witness: Any, *,
             before: Optional[int] = None, prior: Optional[tuple[int, Any]] = None) -> tuple[list[dict], int, Any, bool]:
    """The rows written after ``offset``, the offset after them, the witness there (``c.jsonl_after``) and whether
    the file was not the one read before, all from one opened file that the mark's witness first shows to be the file
    read before, also at offset 0. ``before`` chooses a backward window in that same file; only the initial legacy
    read lacks a witness. A replacement or truncation is never read as a continuation. I/O errors leave cursors
    unchanged and are retryable. A jump from a saved queue cursor also checks its ``prior`` witness."""
    with open(path, "rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size < offset or witness is not None and witness != _witness(handle, offset) \
                or prior is not None and prior[1] != _witness(handle, prior[0]):
            return [{c.GAP: "the rollout is not the file read before: replaced, cut or rewritten"}], 0, None, True
        if before is not None:
            rows, earlier = c.jsonl_window_on(handle, before, _WINDOW)
            return rows, earlier, _witness(handle, offset), False
        handle.seek(max(0, offset - 1))
        split = offset > 0 and handle.read(1) != b"\n"
        handle.seek(offset)
        data = handle.read(min(size - offset, _WINDOW))
        head = data.find(b"\n") + 1 if split else 0
        if split and not head:  # in a giant or legacy partial line; never parse its apparent JSON suffix
            rows = [{c.GAP: "resuming inside an incomplete record"}]
            ahead = offset + len(data) if len(data) == _WINDOW else offset
        else:
            rows, ahead = c.jsonl_lines(data[head:], offset + head, _WINDOW)
            if split:
                rows.insert(0, {c.GAP: "resuming inside an incomplete record"})
        return rows, ahead, _witness(handle, ahead), False


_WHEN = {"busy": "a turn was running in the thread, so the letter waits until that turn ends",
         "idle": "the thread was idle; Codex runs the letter once it has this thread open",
         "unknown": "the thread's state could not be read"}


def send(row: dict, text: str, *, run=c.run) -> tuple[str, str]:
    """Exactly one ``codex queue`` for the thread ``target`` returned. ``queued_next_turn`` only on Codex's own
    receipt naming this thread; a command that ran without one is ``sent_unconfirmed`` (it may be queued: watched,
    never resent, never another route); one that never started is ``failed``."""
    thread, exe = str(row["id"]), binary()
    if "\x00" in text:
        return c.FAILED, NUL_LETTER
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
        return c.QUEUED_NEXT_TURN, (f"queued as Codex message {receipt.group(1)}; "
                                    f"{_WHEN.get(str(row.get('observed')), _WHEN['unknown'])}; the answer is the turn "
                                    "Codex runs on this letter alone, and no time is promised")
    return c.SENT_UNCONFIRMED, (f"codex queue exited {done.returncode} without a receipt for this thread: {out}; "
                                "the outcome is uncertain, not resent")


def deliver(row: dict, text: str) -> dict:
    """``send`` as a letter's record keeps it: status, detail and the id Codex gave the queued message."""
    status, detail = send(row, text)
    queued = receipt_id(detail) if status == c.QUEUED_NEXT_TURN else ""
    return {"status": status, "detail": detail, **({"native_message_id": queued} if queued else {})}


def receipt_id(detail: str) -> str:
    """The id Codex gave the queued message, as ``send`` recorded it from the receipt ("" if none)."""
    found = re.match(r"queued as Codex message (\S+);", detail or "")
    return found.group(1) if found else ""


def _id(fields: Any, key: str) -> Optional[str]:
    """An id a row gives: '' when it gives none, None when what it gives is not text (a misshapen row)."""
    value = fields.get(key) if isinstance(fields, dict) else None
    return "" if value is None or value == "" else value if isinstance(value, str) else None


def _input(row: dict) -> Optional[tuple]:
    """``(form, text, media, item_id, turn_id, thread_id)`` of a row that records input the thread was given, None for
    any other row. ``item``: Desktop's own completed ``UserMessage``, whose id is the input's identity (one input,
    whatever its text); ``event``: the CLI's ``user_message`` event for one input (its turn id when it gives one);
    ``row``: the user row in the model's history, which repeats an input (``turn_id`` from Desktop's note, when it
    has one); ``context``: Codex's own context (``_context``); ``gap``: one of these whose fields are not shaped as
    Codex writes them, which shows nothing either way."""
    payload, kind, gap = _payload(row), row.get("type"), ("gap", "", False, "", "", "")
    if kind == "event_msg" and payload.get("type") == "item_completed":
        item = payload.get("item")
        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
            return gap  # it could be anyone's input
        if item["type"] != "UserMessage":
            return None
        parts, ids = item.get("content"), (_id(item, "id"), _id(payload, "turn_id"), _id(payload, "thread_id"))
        if not isinstance(parts, list) or None in ids or not all(
                isinstance(part, dict) and (part.get("type") != "text" or isinstance(part.get("text"), str))
                for part in parts):
            return gap
        return ("item", c.text_of(parts), any(part.get("type") != "text" for part in parts), *ids)
    if kind == "event_msg" and payload.get("type") == "user_message":
        message, turn_id, thread_id = payload.get("message"), _id(payload, "turn_id"), _id(payload, "thread_id")
        if not (message is None or isinstance(message, str)) or turn_id is None or thread_id is None:
            return gap
        return "event", message or "", _media(row), "", turn_id, thread_id
    if kind == "response_item" and payload.get("type") == "message" and payload.get("role") == "user":
        meta, content = payload.get(_META), payload.get("content")
        turn_id = _id(meta, "turn_id") if meta is None or isinstance(meta, dict) else None
        if turn_id is None or not isinstance(content, (str, list)) or isinstance(content, list) and not all(
                isinstance(part, dict) and isinstance(part.get("type"), str) and
                (part.get("type") not in ("text", "input_text", "output_text") or isinstance(part.get("text"), str))
                for part in content):
            return gap
        return "context" if _context(payload) else "row", c.text_of(content), _media(row), "", turn_id, ""
    return None


def _step(row: dict) -> tuple:
    """What one rollout row tells the proof: ``("gap",)`` for a row that cannot be read or is not shaped as Codex
    writes it (it could hide anyone's input, or a turn's start or end), an event or item without a named type among
    them; ``(event, turn_id, payload, thread_id)`` for a turn's start or end; ``("input", form, text, media, item_id,
    turn_id, thread_id)`` (``_input``); else ``("",)``."""
    payload = row.get("payload")
    if c.is_gap(row) or not isinstance(row.get("type"), str) or not isinstance(payload, dict):
        return ("gap",)
    if row["type"] in ("event_msg", "response_item") and not isinstance(payload.get("type"), str):
        return ("gap",)
    kind = payload.get("type") if row.get("type") == "event_msg" else ""
    if kind in ("task_started", *_ENDS):
        ids = (_id(payload, "turn_id"), _id(payload, "thread_id"))
        attribution = payload.get("turn_attribution")
        if attribution is not None and (not isinstance(attribution, dict) or
                                        _id(attribution, "turn_id") not in ("", ids[0])):
            return ("gap",)
        return ("gap",) if None in ids else (kind, ids[0], payload, ids[1])
    found = _input(row)
    return ("",) if found is None else ("gap",) if found[0] == "gap" else ("input", *found)


def _clean(turn: dict) -> bool:
    """Nothing yet tells against the turn being on our letter alone: no one else's input or unreadable record, no
    second input, and (when Codex says what started it) started from its queue."""
    return not turn.get("dirty") and turn.get("trigger") in (None, "queue") and len(turn.get("items") or []) <= 1 \
        and int(turn.get("events") or 0) <= 1


def _take_turn(step: tuple, thread: str, opened: Optional[dict]) -> Optional[dict]:
    """The native turn at this input, independent of whether any answer can be attributed to it."""
    if step[0] == "task_started":
        return {"id": step[1], "where": step[3], "foreign": bool(thread and step[3] and step[3] != thread)}
    if step[0] in _ENDS and opened is not None and (not step[1] or step[1] == opened["id"]):
        where = opened.get("where") if opened.get("foreign") else thread
        if step[3] == where or not step[3] and not opened.get("foreign"):
            return None
    return opened


def _wrong_input(form: str, where: str, turn_id: str, thread: str, opened: Optional[dict]) -> bool:
    return bool(form == "item" and not (where and turn_id) or thread and where and where != thread
                or opened is not None and (opened.get("foreign") or turn_id and turn_id != opened["id"]))


def _seen_take(step: tuple, mark: dict, opened: Optional[dict]) -> bool:
    if step[0] != "input":
        return False
    form, text, media, item_id, turn_id, where = step[1:]
    return ((form == "event" or form == "item" and bool(item_id)) and not media
            and not _wrong_input(form, where, turn_id, str(mark.get("thread") or ""), opened)
            and c.is_our_letter(text, mark))


def progress(mark: dict, corr_id: str, session_id: str = "") -> tuple[str, Optional[str], dict]:
    """``(state, reply, mark)`` of our letter, read forward from ``mark``, which advances and keeps what is known of
    the turn open there, so a read that stops anywhere (or a restart) goes on with the same proof. ``queued`` until
    our letter is taken as input, ``queued_held`` while an interruption since keeps Codex's queue; then ``running``
    in a turn whose start was seen once Codex's own record shows our letter taken (``took``; a mirrored copy alone
    shows nothing), and ``replied`` when that turn ends with words, under its own id, with our letter
    its one input (one ``UserMessage`` id, else one ``user_message`` event; the user rows repeating it are no second
    input) and started from Codex's queue when the turn says what started it. Its context rows are not input. Each
    read first checks that the rollout is still the file read before (``_read_on``). Anyone else's input, an image,
    a second id, an id naming another thread or turn (a start, input or end that names its thread names this one),
    a turn the person started, an unreadable or misshapen record,
    a replaced or rewritten file, a turn that never ended as itself, or our letter taken where no turn's start was
    seen: ``ambiguous``, never that turn's final. An aborted turn, or one that ended without words, is
    ``interrupted`` for good. A mark an earlier version left after seeing our letter (``seen``) cannot show which
    turn took it: ``ambiguous``. ``took`` frees the thread in ``Outbox.begin`` only on Codex's own record of our
    exact text without media as Desktop's ``UserMessage`` item (with its id) or the CLI's
    ``user_message`` event, under no id naming another thread or turn, read on in the same file; a mirrored user row
    is none. A read that has decided is still looked through for that record. Earlier input can be checked by
    ``reconcile_queue``; this reader never looks back for a reply."""
    if "thread" not in mark and mark.get("path"):
        mark = {**mark, "thread": session_id, "legacy": True}
    if mark.get("closed"):  # the turn on our letter ended without an answer: nothing later is attributed
        return "interrupted", None, mark
    if mark.get("seen"):
        return "ambiguous", None, mark
    if not mark.get("path"):
        return "queued", None, mark
    start = int(mark.get("offset") or 0)
    try:
        rows, offset, witness, cut = _read_on(pathlib.Path(mark["path"]), start, mark.get("file"))
    except FileNotFoundError:
        if start or mark.get("file"):
            raise
        return "queued", None, mark  # a fresh rollout may not exist yet
    return _advance(mark, rows, offset, witness, cut)


def _advance(mark: dict, rows: list[dict], offset: int, witness: Any, cut: bool) -> tuple[str, Optional[str], dict]:
    """Track an input being taken separately from whether the whole turn can answer it."""
    thread = str(mark.get("thread") or "")
    turn = dict(mark["turn"]) if isinstance(mark.get("turn"), dict) else None
    take_turn = mark.get("take_turn", turn)
    took, held, rolled = bool(mark.get("took")), bool(mark.get("held")), bool(mark.get("rolled"))
    known: Optional[tuple] = None  # (state, reply, what the mark keeps of it) once this read has decided
    if cut:  # not the file read before: no turn in it is proved ours, and nothing in it shows a take
        known = ("ambiguous", None, {}) if turn is not None and turn.get("ours") else None
        turn, take_turn, rolled = None, None, True
    for row in rows:
        step = _step(row)
        take_turn = _take_turn(step, thread, take_turn)
        took = took or not rolled and _seen_take(step, mark, take_turn)
        if known is not None:  # decided: the rest of this read only for Codex's record that it took our letter
            continue
        if step[0] == "gap":  # an unreadable or misshapen record could be anyone's input, or a turn's start or end
            if turn is not None and turn.get("ours"):
                known = ("ambiguous", None, {})
            elif turn is not None:
                turn["dirty"] = True
        elif step[0] == "task_started":
            if turn is not None and turn.get("ours"):  # another turn began before ours ended as itself
                known = ("ambiguous", None, {})
                continue
            began = step[2].get("turn_attribution") if isinstance(step[2].get("turn_attribution"), dict) else {}
            turn, held = {"id": step[1], "trigger": began.get("turn_trigger")}, False
            if thread and step[3] and step[3] != thread:  # a turn another thread started: nothing in it is ours
                turn.update(foreign=True, dirty=True)
        elif step[0] in _ENDS:
            kind, done, payload, where = step
            if thread and where and where != thread:  # an end another thread reported ends no turn here
                if turn is not None and turn.get("ours"):
                    known = ("ambiguous", None, {})
                elif turn is not None:
                    turn["dirty"] = True
            elif turn is None or not turn.get("ours"):  # a turn without our letter: an interruption keeps the queue
                turn, held = None, held or kind == "turn_aborted"
            elif kind == "turn_aborted":
                known = ("ambiguous", None, {}) if done and done != turn["id"] else (
                    "interrupted", None, {"closed": "turn_aborted"})
            elif not (done and done == turn["id"] and _clean(turn) and (turn.get("items") or turn.get("events"))):
                known = ("ambiguous", None, {})
            else:
                said = payload.get("last_agent_message")
                reply = said.strip() if isinstance(said, str) else ""
                # A turn that ended with no words (or with something that is not text) gives no answer.
                known = ("replied", reply, {"answered": done}) if reply else (
                    "interrupted", None, {"closed": "no_text"})
        elif step[0] == "input" and step[1] != "context":
            form, text, media, item_id, turn_id, where = step[1:]
            ours = c.is_our_letter(text, mark) and not media
            wrong = _wrong_input(form, where, turn_id, thread, turn)
            if form == "row" and not ours and not media and not text.strip():
                continue  # an empty row in the model's history is no one's words
            if ours and (turn is None or rolled):  # taken where no turn's start was seen, or in a replaced file
                known = ("ambiguous", None, {})
                continue
            if turn is None:
                continue
            if not ours or wrong or form == "item" and (turn_id != turn["id"] or not item_id):
                turn["dirty"] = True
            elif form == "item":
                turn["items"] = sorted({*(turn.get("items") or []), item_id})  # two ids are two inputs, same text
            elif form == "event":
                turn["events"] = int(turn.get("events") or 0) + 1
            if ours:
                turn["ours"] = True
            if turn.get("ours") and not _clean(turn):
                known = ("ambiguous", None, {})
    state, reply, more = known or (
        "running" if turn is not None and turn.get("ours") and took else "queued_held" if held else "queued", None, {})
    return state, reply, {**mark, "offset": offset, "file": witness, "turn": turn, "take_turn": take_turn,
                          "took": took, "held": held, "rolled": rolled, **more}


def _look_for_take(source: dict, saved: Optional[dict], thread: str, budget: int, *,
                   forward_only: bool = False) -> tuple[Optional[dict], int]:
    """Resolve only consumption, not attribution. Legacy readers could pass the take, so search backward from
    their cursor as well as forward. A current watcher already checks for takes through its witnessed cursor;
    skip only that covered prefix, carrying its open turn. Keep the legacy backward boundary and the CAS basis."""
    if not (source.get("path") and source.get("letter_sha256")) or source.get("rolled"):
        return saved, 0
    start = int(source.get("offset") or 0)
    legacy = "thread" not in source or source.get("legacy")
    seed = {"offset": start, "file": source.get("file"), "open": source.get("take_turn", source.get("turn")),
            "before": start if legacy else 0}
    mark = dict(saved if saved is not None else seed)
    if mark.get("rolled"):
        return saved, 0
    prior = None
    if (not legacy and not mark["before"] and mark["offset"] < start and mark["file"] and seed["file"]
            and mark["file"][:2] == seed["file"][:2]):
        prior = (mark["offset"], mark["file"])
        mark.update(seed)
    if forward_only and (not mark["file"] or source.get("thread", thread) != thread):
        return saved, 0  # an ordinary read does not start a legacy search without a witnessed position
    proof = {"thread": thread, "letter_sha256": source["letter_sha256"]}
    forward, backward, reads = True, not forward_only and bool(mark["before"]), 0
    while reads < budget and (forward or backward):
        back = backward and (not forward or reads % 2 == 0)
        reads += 1
        pos = mark["before"] if back else mark["offset"]
        try:
            rows, cursor, witness, cut = _read_on(pathlib.Path(source["path"]), mark["offset"], mark["file"],
                                                  before=pos if back else None, prior=prior)
        except (OSError, ValueError):
            if prior is not None:
                return saved, reads  # do not persist a jump we could not validate
            cursor, witness, cut, rows = pos, mark["file"], False, ()
        prior = None
        if cut:
            mark["rolled"] = True
            break
        opened = None if back else mark["open"]
        for row in rows:
            step = _step(row)
            opened = _take_turn(step, thread, opened)
            if _seen_take(step, proof, opened):
                return {"took": True}, reads
        mark["file"] = witness
        if back:
            mark["before"], backward = cursor, 0 < cursor < pos
        else:
            mark["offset"], mark["open"], forward = cursor, opened, cursor > pos
    return (saved if mark == (seed if saved is None else saved) else mark), reads


def observe_take(record: dict) -> bool:
    """An ended watch may have stopped just before the native take. Read one more window for that fact alone."""
    source = record.get("pre_send_watermark") or {}
    if record.get("state") != EXPIRED and not (record.get("state") == FAILED and (
            record.get("status") == c.REPLY_AMBIGUOUS or source.get("closed") in ("turn_aborted", "no_text"))):
        return False
    mark, _ = _look_for_take(source, record.get("queue_observation"), record["session_id"], 1, forward_only=True)
    return (mark or {}).get("took") is True


def reconcile_queue(outbox: Any, session_id: str) -> None:
    """On a send only, advance observations of earlier letters. No rollout I/O inside ``Outbox.begin``'s write
    lock. It checks the current holder again, including a send that may have begun since this look. Only the
    separate queue cursor is written: the active reader alone owns its reply cursor and retention."""
    budget = _LOOKS
    for record in outbox.queue_holders(session_id, budget):
        if not budget or record["state"] == PENDING_SEND:
            break
        prior = record["queue_observation"]
        mark, reads = _look_for_take(record["pre_send_watermark"] or {}, prior, session_id, budget)
        budget -= reads
        if mark is not None and mark != prior:
            outbox.advance_queue(record["corr_id"], prior, mark)
        if not mark or not mark.get("took"):
            break  # this letter still holds unless its active reader has already found the take


def unproved(record: dict) -> dict:
    """What an earlier version's Codex answer becomes, in its stored record and in every read of it: that version took
    it from the thread without the turn proof this one records with an answer (``proof``), so the letter is
    ``reply_ambiguous`` and nothing of the answer is shown or handed on; what that version wrote stays, inert, under
    ``unproved``. {} for any other record."""
    if record.get("program") != PROGRAM or record.get("proof") or not any(record.get(key) for key in _ANSWER):
        return {}
    return {"state": FAILED, "status": c.REPLY_AMBIGUOUS, **dict.fromkeys(_ANSWER_HISTORY), "unproved": {
        key: record[key] for key in ("state", "status", "last_error", *_ANSWER_HISTORY)
        if record.get(key) not in (None, "")},
        "last_error": "an earlier version kept an answer without proving its turn was on this letter alone; "
                      "that answer is withheld from this read; nothing is replayed"}


def held_detail(record: dict, mine: bool) -> str:
    """Why a send to a thread whose earlier letter may still wait was refused; that letter's id only for the room
    that sent it, which can read it (another room learns only that one waits)."""
    which = f"; it is {record.get('corr_id')}, from this room: read it by that correlation_id" if mine else ""
    return f"{HELD}{which}; nothing was queued"
