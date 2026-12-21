"""Read Cursor's local turn records and decide what evidence they give about one letter, and page the chat's
message list for a reader (``page``).

Callers hold one read-only SQLite snapshot. This module reads blobs, the current
root, its numbered indexes and the manifest, but does not resolve chats or query the daemon.
"""
from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from typing import Literal, Optional

from . import common as c

TURN_INDEX = "agentHost:turns:"  # + a decimal index; the value is a turn's blob id
INDEX_LOOKBACK = 32  # newest indexed turns inspected when needed; a cut at a run's edge leaves its reply unproved
MANIFEST = "agentHost:sessionManifest"  # the store's own JSON record of its latest root (``ItemTable``)
HELD_TURN = "agentHost:heldTurn:"  # + a turn the daemon holds back: an ItemTable row and, same key, its request
HELD_LOOKBACK = 16  # the held letters one look reads; a chat holding more proves nothing of ours
MESSAGE = "agentHost:prompt:"  # + 12 digits from 0: the chat's messages in order; the value is a message's blob id
PROMPT_LOOKBACK = 128
PROMPT_WINDOWS = 8  # one snapshot, shared by passive, inline and final watcher looks
PROMPT_BLOB_BYTES = 1024 * 1024  # do not materialize a giant tool result to classify an answer
_PROMPT_RECHECK_ROWS = 4096  # bound the exact re-read of a retained fold separately from decoding new rows
_PROMPT_RECHECK_BYTES = 32 * 1024 * 1024
PROMPT_SCAN = "cursor_prompt_scan"  # opaque checkpoint in the caller's existing watermark
PROMPT_LOOKED = "cursor_prompt_looked"  # transient: this observation spent the body-read budget
_PROMPT_LIMIT = "the chat's prompt evidence exceeds the bounded reply check; no separate answer can be confirmed"
RUNNING, COMPLETED, FAILED, INTERRUPTED = 1, 2, 3, 4  # a turn run record's status (its field 2); 0 is unspecified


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


def blob(conn, blob_id: str) -> bytes:
    row = conn.execute("SELECT value FROM cursorDiskKV WHERE key = ?", (f"agentKv:blob:{blob_id}",)).fetchone()
    if not row or row[0] is None:
        raise Unreadable(f"the store names blob {blob_id[:12]}… but does not hold it")
    value = row[0]
    return value if isinstance(value, bytes) else str(value).encode("utf-8")


def _root_header(raw: bytes) -> dict:
    """The JSON header of a root blob (4-byte little-endian length, then JSON, then a protobuf tail)."""
    if len(raw) < 4:
        return {}
    size = struct.unpack_from("<I", raw, 0)[0]
    header = _json(raw[4:4 + size]) if size <= len(raw) - 4 else None
    return header if isinstance(header, dict) else {}


def _structure(conn, turn_id: str) -> bytes:
    structure = c.first(_field(blob(conn, turn_id), 1))
    if not isinstance(structure, bytes):  # a turn without its structure is no turn yet, never an empty one
        raise Unreadable(f"turn {turn_id[:12]}… has no structure")
    return structure


def read_turn(conn, turn_id: str, words: object = True) -> dict:
    """``{turn_id, request_id, user_message_id, user, inputs, steps, run}`` of one turn blob, with ``_words`` unless
    ``words`` is False (a search needs only its inputs and run; its steps are decoded for the turn it settles on).
    ``inputs`` are its user messages in order (``text``; ``message_id``: its field 2, for the first one else the
    turn's field 10; ``steer``: field 24), several when Cursor carried held or steering letters in; ``user`` and
    ``user_message_id`` are the first's. ``request_id`` (field 3) is not the send's ``turnId``: blocks of one execution
    share it. ``steps`` counts its steps; ``run`` is its own run record's status (field 17), else None."""
    structure = _structure(conn, turn_id)
    inputs = []
    for number, user_id in enumerate(_field(structure, 1)):
        user = blob(conn, user_id.hex())
        inputs.append({"text": _text(user), "message_id": _text(user, 2) or ("" if number else _text(structure, 10)),
                       "steer": any(value != 0 for value in _field(user, 24))})
    first = inputs[0] if inputs else {"text": "", "message_id": _text(structure, 10)}
    record = c.first(_field(structure, 17))
    run = c.first(_field(record, 2)) if isinstance(record, bytes) else None
    turn = {"turn_id": turn_id, "request_id": _text(structure, 3), "user_message_id": first["message_id"],
            "user": first["text"], "inputs": inputs, "steps": len(_field(structure, 2)),
            "run": run if isinstance(run, int) else None}
    return turn if words is False else _words(conn, turn, None if words is True else int(words))


def _words(conn, turn: dict, limit: Optional[int] = None) -> dict:
    """``turn`` with ``assistant`` (every assistant message joined, to show) and ``reply`` (the last one after the
    last tool call, Cursor's final words). With ``limit`` its steps are decoded only until ``assistant`` holds that
    many characters, whole messages only, and ``reply`` stays empty: a preview, never an answer."""
    if "reply" in turn:
        return turn
    said, reply = [], ""
    for step_id in _field(_structure(conn, turn["turn_id"]), 2):
        if limit is not None and len("\n".join(said)) >= limit:
            break
        step = blob(conn, step_id.hex())
        message = c.first(_field(step, 1))
        text = _text(message) if isinstance(message, bytes) else ""
        if text.strip():
            said.append(text)
            reply = text
        elif _field(step, 2):  # a tool call: what was said before it is not the final word
            reply = ""
    return {**turn, "assistant": "\n".join(said), "reply": "" if limit is not None else reply}


def _json(value: object) -> object:
    try:
        return json.loads(value.decode("utf-8") if isinstance(value, bytes) else str(value))
    except (ValueError, UnicodeDecodeError):
        return None


def _manifest(conn) -> dict:
    row = conn.execute("SELECT value FROM ItemTable WHERE key = ?", (MANIFEST,)).fetchone()
    manifest = _json(row[0]) if row else None
    return manifest if isinstance(manifest, dict) else {}


def manifest_root(conn) -> str:
    root_id = _manifest(conn).get("latestRootBlobIdHex")
    return root_id if isinstance(root_id, str) else ""


_ASK = "AskQuestion"
_NO_LIST = "the chat's store keeps no message list to read"


def page(conn, last_n: int, before: Optional[int] = None) -> dict:
    """``{"earlier"?, "turns"}``: the chat's messages ending before message number ``before`` (else the list's end,
    its length the manifest's ``listHeads.prompt``), read back until ``last_n`` are shown or the next would pass
    ``c.READ_TEXT_CHARS`` (the last one is always shown, each whole). A message is ``{"role", "text"}``: the
    assistant's text, the person's input (a user message with ``<user_query>``, ``steer`` when Cursor steered it into
    a running turn; any other user message is the program's own, ``system``), and an ``AskQuestion`` card
    (``_cards``). Tool batches are checked for cards within the blob limit, without returning tool output. A
    message that cannot be read is ``{"gap": why}`` in its place. A ``before`` past the list's end raises ValueError."""
    heads = _manifest(conn).get("listHeads")
    count = heads.get("prompt") if isinstance(heads, dict) else None
    if type(count) is not int or count < 0:
        return {"turns": [{"gap": _NO_LIST}]}
    if before is not None and before > count:
        raise ValueError("this position lies past the chat's last message, so it is not one a read of this chat "
                         "returned; read again without before")
    shown, used, n, earlier = [], 0, count if before is None else before, None
    while n > 0:
        n -= 1
        found = _message(conn, n, count)
        if not found:
            continue
        if "gap" in found[0]:
            shown[:0] = [] if shown and "gap" in shown[0] else found
            continue
        size = sum(len(t["text"]) for t in found)
        words = sum("gap" not in t for t in shown)
        if words and (words >= last_n or used + size > c.READ_TEXT_CHARS):
            earlier = n + 1
            break
        shown[:0], used = found, used + size
    return {**({"earlier": earlier} if earlier else {}), "turns": shown}


def _steered(record: dict) -> bool:
    options = record.get("providerOptions")
    cursor = options.get("cursor") if isinstance(options, dict) else None
    return isinstance(cursor, dict) and cursor.get("turnSteer") is True


def _prompt_id(conn, n: int) -> str:
    row = conn.execute("SELECT value FROM cursorDiskKV WHERE key = ?", (f"{MESSAGE}{n:012d}",)).fetchone()
    return _blob_id(row[0]) if row else ""


def _head(conn, n: int) -> Optional[tuple[str, str, Optional[bool]]]:
    """Return (blob id, role, load) or None for a missing row. A tool batch may end with a
    card even if it starts with shell output. NULL load marks an opaque, oversized batch."""
    blob_id = _prompt_id(conn, n)
    found = conn.execute("SELECT substr(value, 1, 200) FROM cursorDiskKV WHERE key = ?",
                         (f"agentKv:blob:{blob_id}",)).fetchone() if blob_id else None
    if not found or found[0] is None:
        return None
    start = found[0] if isinstance(found[0], bytes) else str(found[0]).encode("utf-8")
    role = start[9:].split(b'"')[0].decode("utf-8", "replace") if start.startswith(b'{"role":"') else ""
    if role != "tool":
        return blob_id, role, True
    (card,) = conn.execute("SELECT CASE WHEN length(CAST(value AS BLOB)) <= ? THEN instr(CAST(value AS BLOB), ?) END"
                           " FROM cursorDiskKV WHERE key = ?",
                           (PROMPT_BLOB_BYTES, f'"{_ASK}"'.encode(), f"agentKv:blob:{blob_id}")).fetchone()
    return blob_id, role, None if card is None else bool(card)


def _message(conn, n: int, count: int) -> list:
    """What message ``n`` shows: none, its turns, or one gap."""
    head = _head(conn, n)
    if head is None:
        return [{"gap": "a message the chat's list names is missing"}]
    if head[2] is None:
        return [{"gap": "a tool batch was too large to check for question cards"}]
    if not head[2]:
        return []
    parts, record = _parts(conn, head[0])
    if record is None:
        return [{"gap": "a message could not be read"}]
    role, text = record.get("role"), c.text_of(record.get("content"))
    said = role if role != "user" or "<user_query>" in text else "system"
    shown = [{"role": said, "text": c.redact(text, None), **({"steer": True} if _steered(record) else {})}
             ] if role in ("user", "assistant") and text.strip() else []
    return shown + _cards(conn, n, count, parts)


def _cards(conn, n: int, count: int, parts: list) -> list:
    """``AskQuestion`` cards (``c.card``), each one turn where its answer is: the tool result and, from the
    assistant message right before the run of tool results it ends, the call's title, questions and options. A call
    that no tool result right after it answers (open, or dismissed) is a card of its questions where it was asked."""
    cards = []
    for part in parts:
        call_id, near = part.get("toolCallId"), n
        if part.get("toolName") != _ASK:
            continue
        if part.get("type") == "tool-call":
            while (near := near + 1) < count and (head := _head(conn, near)) and head[1] == "tool":
                if head[2] and any(p.get("toolCallId") == call_id for p in _parts(conn, head[0])[0]):
                    break
            else:
                cards.append(_card(part.get("args"), None))
        elif part.get("type") == "tool-result":
            while (near := near - 1) >= 0 and (head := _head(conn, near)) and head[1] == "tool":
                pass
            asked = _parts(conn, head[0])[0] if near >= 0 and head else []
            call = c.first((p for p in asked if p.get("toolCallId") == call_id and p.get("type") == "tool-call"), {})
            result = part.get("result")
            if call or result is not None:  # neither question nor answer: nothing to show
                cards.append(_card(call.get("args"), result if isinstance(result, str) or result is None
                                   else json.dumps(result, ensure_ascii=False)))
    return cards


def _parts(conn, blob_id: str) -> tuple[list, Optional[dict]]:
    """A message's content parts and the message itself; ``([], None)`` when it cannot be read."""
    try:
        record = _json(blob(conn, blob_id))
    except Unreadable:
        return [], None
    if not isinstance(record, dict):
        return [], None
    content = record.get("content")
    return [p for p in content if isinstance(p, dict)] if isinstance(content, list) else [], record


def _card(args: object, answer: Optional[str]) -> dict:
    args = args if isinstance(args, dict) else {}
    asked = args.get("questions") if isinstance(args.get("questions"), list) else []
    return c.card(({"id": q.get("id"), "question": q.get("prompt"), "options": q.get("options")}
                   for q in asked if isinstance(q, dict)), answer, str(args.get("title") or ""))


def _prompt_bytes(conn, blob_id: str) -> Optional[bytes]:
    """None if not written; b'' for oversized (opaque) values. Bound each value before materializing it."""
    row = conn.execute("SELECT CASE WHEN length(CAST(value AS BLOB)) <= ? THEN value END, value IS NOT NULL"
                       " FROM cursorDiskKV WHERE key = ?",
                       (PROMPT_BLOB_BYTES, f"agentKv:blob:{blob_id}")).fetchone() if blob_id else None
    if not row or not row[1]:
        return None
    value = row[0]
    raw = value if isinstance(value, bytes) else str(value).encode() if value is not None else b""
    return raw if len(raw) <= PROMPT_BLOB_BYTES else b""


def _reply_prompt(raw: bytes) -> dict:
    record = _json(raw)
    return record if isinstance(record, dict) else {}


def _prompt_present(conn, n: int) -> bool:
    blob_id = _prompt_id(conn, n)
    return bool(blob_id and conn.execute("SELECT 1 FROM cursorDiskKV WHERE key = ? AND value IS NOT NULL",
                                         (f"agentKv:blob:{blob_id}",)).fetchone())


_CardProof = Literal["clear", "answered", "ambiguous", "pending"]


def _scan_cards(parts: list[dict], dismissed: set[str], proof: _CardProof) -> _CardProof:
    for part in reversed(parts):
        if part.get("toolName") != _ASK:
            continue
        kind, call_id = part.get("type"), part.get("toolCallId")
        if kind == "tool-result" and part.get("result") is not None:
            return "answered"  # the result itself is evidence, even without a nearby call
        if isinstance(call_id, str) and 0 < len(call_id) <= 256:
            if kind == "tool-result" and "result" in part and len(dismissed) < PROMPT_LOOKBACK:
                dismissed.add(call_id)  # explicit null result, not a missing result
                continue
            if kind == "tool-call" and call_id in dismissed:
                dismissed.remove(call_id)
                continue
        proof = "ambiguous"  # an unanswered/unreadable card is not a proved dismissal
    return proof


def _hash_prompt(digest, blob_id: str, raw: bytes) -> None:
    digest.update(json.dumps(blob_id).encode())
    digest.update(struct.pack("!I", len(raw)))
    digest.update(raw)


def _prompt_span(conn, start: int, end: int):
    """Return (digest, hit_limit) for a row-bounded fold; a missing row supplies neither.

    Check the references and their current bytes; the vendor can rewrite a blob under the same id.
    The row that reaches the byte limit is itself materialized only up to PROMPT_BLOB_BYTES.
    """
    digest = hashlib.sha256()
    left = _PROMPT_RECHECK_BYTES
    for n in range(end - 1, start - 1, -1):
        blob_id = _prompt_id(conn, n)
        raw = _prompt_bytes(conn, blob_id)
        if raw is None:
            return None, False
        left -= len(raw)
        if left < 0:
            return None, True
        _hash_prompt(digest, blob_id, raw)
    return digest, False


def _personal_input(text: str) -> tuple[bool, str]:
    _, opens, query = text.partition("<user_query>")
    body, closes, _ = query.rpartition("</user_query>")
    return bool(opens and closes), body


def _card_input(conn, look: dict, mark: dict, mine: dict, turns: list) -> tuple[_CardProof, str]:
    """Scan backwards in one snapshot, stopping at the matched input, a gap or the look's row budget.

    A retained fold names the native take and its entire inspected prompt span. Rechecking it must
    leave room to decode older rows. A later append can be skipped only when a distinct personal input
    at or before that boundary resets the fold. Only a complete proof can attribute the final words.
    """
    look[PROMPT_SCAN] = None  # terminal observations discard the checkpoint
    manifest = _manifest(conn)
    heads = manifest.get("listHeads", {})
    if not isinstance(heads, dict):
        return "pending", ""
    if "prompt" not in heads:
        return "clear", ""  # older stores keep no prompt list
    count = heads["prompt"]
    if type(count) is not int or not 0 <= count <= 10**12:
        return "pending", ""
    if any(t and t["turn_id"] != mine["turn_id"] and any(
        (not mine["user_message_id"] or e["message_id"] != mine["user_message_id"])
        and c.is_our_letter(e["text"], mark) for e in t["inputs"]) for t in turns):
        # The prompt list does not supply the native message ids used by _match.
        return "ambiguous", ""

    root = manifest.get("latestRootBlobIdHex")
    binding = [mine["turn_id"], mine["user_message_id"], mark.get("turn_id"), mark.get("letter_sha256")]
    before, end, final, proof, dismissed = count, count, "", "clear", set()
    digest, left, separated, gap = hashlib.sha256(), PROMPT_LOOKBACK * PROMPT_WINDOWS, False, False
    saved = mark.get(PROMPT_SCAN)
    saved = saved if isinstance(saved, dict) else {}
    start, old_end = saved.get("before"), saved.get("end")
    look[PROMPT_LOOKED] = True
    if (saved.get("binding") == binding and type(start) is int and type(old_end) is int
            and 0 < start < old_end <= count and (old_end < count or saved.get("root") == root)):
        span = old_end - start
        if span > _PROMPT_RECHECK_ROWS:
            look["prompt_limit"] = True
            return "ambiguous", ""
        same_head = old_end == count
        if same_head and saved.get("gap") and not _prompt_present(conn, start - 1):
            # The old fold is still only a candidate. Recheck its bytes before using it when the gap clears.
            look[PROMPT_SCAN] = saved
            return "pending", ""
        prior, hit_limit = _prompt_span(conn, start, old_end)
        if hit_limit and span >= left:  # a fresh scan could not go farther than this fold
            look["prompt_limit"] = True
            return "ambiguous", ""
        if prior is not None and prior.hexdigest() == saved.get("span_sha256"):
            separate = same_head or saved.get("separated") is True
            if not separate:
                raw = _prompt_bytes(conn, _prompt_id(conn, old_end))
                left -= 1
                row = _reply_prompt(raw) if raw is not None else {}
                text = c.text_of(row.get("content")) if row.get("role") == "user" else ""
                personal, body = _personal_input(text)
                separate = personal and not (c.is_our_letter(text, mark) or c.is_our_letter(body, mark))
            if separate:
                before, end, digest = start, old_end, prior
                final, proof, dismissed = saved["final"], saved["proof"], set(saved["dismissed"])
                separated = saved.get("separated") is True

    for n in range(before - 1, max(-1, before - left - 1), -1):
        blob_id = _prompt_id(conn, n)
        raw = _prompt_bytes(conn, blob_id)
        if raw is None:
            gap = True
            break  # retry this row; do not advance through bytes that might still be written
        before = n
        _hash_prompt(digest, blob_id, raw)
        record = _reply_prompt(raw)
        role, content = record.get("role"), record.get("content")
        if role not in ("user", "assistant", "tool", "system") or not isinstance(content, (str, list)):
            if proof != "answered":
                proof = "ambiguous"
            continue
        text = c.text_of(content).strip() if role == "user" or role == "assistant" and not final else ""
        if role == "user":
            personal, body = _personal_input(text)
            if c.is_our_letter(text, mark) or personal and c.is_our_letter(body, mark):
                return (proof, final) if final and final != "work" else ("ambiguous", "")
            if personal:  # the block above belongs to a different personal input
                final, proof, dismissed = "", "clear", set()
                separated = True
            elif "<user_query>" in text and proof != "answered":
                proof = "ambiguous"
            continue
        if role == "system":
            continue
        parts = [p for p in content if isinstance(p, dict)] if isinstance(content, list) else []
        if isinstance(content, list) and len(parts) != len(content) and proof != "answered":
            proof = "ambiguous"
        work = role == "tool" or any(p.get("type") == "tool-call" for p in parts)
        if not final and (text or work):
            final = "work" if work else hashlib.sha256(text.encode()).hexdigest()
        if proof != "answered":
            proof = _scan_cards(parts, dismissed, proof)
    else:
        if before == 0:
            return "ambiguous", ""  # a complete prompt list cannot align the final to this input
        look["prompt_limit"] = True

    if 0 < before < end:
        look[PROMPT_SCAN] = {"binding": binding, "root": root, "before": before, "end": end,
                             "span_sha256": digest.hexdigest(), "final": final, "proof": proof,
                             "dismissed": sorted(dismissed), "separated": separated, "gap": gap}
    return "pending", ""


def held(conn) -> dict:
    """``{turn id: its letters' message ids}`` the daemon holds back for this chat: each ``agentHost:heldTurn:<turn>``
    row of ``ItemTable`` (its ``messageId``) and the request kept under that key in ``cursorDiskKV``, with the held
    letters riding in it (field 2 action → 1 user message action → 1 message and 4 prepended ones → 2 id). More than
    ``HELD_LOOKBACK`` rows, or one that cannot be read, are ``Unreadable``."""
    rows = conn.execute("SELECT key, value FROM ItemTable WHERE key >= ? AND key < ? ORDER BY key LIMIT ?",
                        (HELD_TURN, HELD_TURN[:-1] + ";", HELD_LOOKBACK + 1)).fetchall()
    if len(rows) > HELD_LOOKBACK:
        raise Unreadable(f"the chat holds back more than {HELD_LOOKBACK} letters")
    held = {}
    for key, value in rows:
        record = _json(value)
        if not isinstance(record, dict):
            raise Unreadable("a letter the chat holds back cannot be read")
        ids = {str(record.get("messageId") or "")}
        raw = c.first(conn.execute("SELECT value FROM cursorDiskKV WHERE key = ?", (str(key),)).fetchone() or [b""])
        for action in _field(raw if isinstance(raw, bytes) else str(raw or "").encode("utf-8"), 2):
            for letters in _field(action, 1) if isinstance(action, bytes) else ():
                ids.update(_text(m, 2) for m in (*_field(letters, 1), *_field(letters, 4)) if isinstance(m, bytes))
        held[str(key)[len(HELD_TURN):]] = {i for i in ids if i}
    return held


@dataclass(frozen=True)
class Head:
    latest_id: str
    span: Optional[tuple[int, int]]
    root_only: bool


def _blob_id(value: object) -> str:
    return value.hex() if isinstance(value, bytes) else str(value or "")


def read_head(conn, raw_root: bytes) -> Head:
    """A 3.34.14 root has a half-open ``turns`` span; its optional ``lastTurn`` follows that span.

    Confirmed in the daemon's 2026-12-14 static read (``readLinearRootTurns``): keys are 12-digit decimals.
    Older roots without a span use the legacy index; an invalid *declared* span is not an older root.
    """
    header = _root_header(raw_root)
    latest = header.get("lastTurn") or ""
    if not isinstance(latest, str):
        raise Unreadable("the chat's root does not give a readable last turn")
    if "turns" not in header:
        return Head(latest, None, False)
    span = header["turns"]
    if not isinstance(span, list) or len(span) != 2 or any(type(n) is not int for n in span):
        raise Unreadable("the chat's root does not give a readable turn index range")
    start, end = span
    if not 0 <= start <= end <= 10**12:
        raise Unreadable("the chat's root gives an invalid turn index range")
    if latest:
        return Head(latest, (start, end), True)
    if start < end:
        latest = _span_ids(conn, start, end, 1)[0]
        if not latest:
            raise Unreadable("the chat's index skips its latest turn")
    return Head(latest, (start, end), False)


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


def turn_inputs(turn: dict) -> list:
    return turn.get("inputs") or [{"text": turn.get("user"), "message_id": turn.get("user_message_id")}]


def _match(turn: dict, mark: dict) -> bool:
    """Exact letter digest after the pre-send watermark; when the receipt supplied M, the input must supply it too."""
    sent = str(mark.get("sent_message_id") or "")
    return turn.get("turn_id") != mark.get("turn_id") and any(
        (not sent or sent == entry.get("message_id"))
        and c.is_our_letter(entry.get("text"), mark) for entry in turn_inputs(turn))


def _alone(turn: dict) -> bool:
    """Whether the turn answers its one input: no letter carried or steered into it."""
    inputs = turn_inputs(turn)
    return len(inputs) == 1 and not inputs[0].get("steer")


def _span_ids(conn, start: int, end: int, limit: int) -> list[str]:
    """Exact primary-key seeks for only the newest slots of the root's span; an absent slot is an empty id."""
    keys = [f"{TURN_INDEX}{n:012d}" for n in range(end - 1, max(start, end - limit) - 1, -1)]
    if not keys:
        return []
    placeholders = ",".join("?" for _ in keys)
    found = dict(conn.execute(f"SELECT key, value FROM cursorDiskKV WHERE key IN ({placeholders})", keys))
    return [_blob_id(found.get(key)) for key in keys]


def _legacy_index(conn, limit: int) -> tuple[list[str], bool, set]:
    """``(ids, cut, broken)``: the newest ``limit`` indexed turns, newest first; ``cut`` when older ones lie beyond;
    ``broken`` the ids right above a missing number or that repeat. Legacy keys sort by length, then text (3.33.38
    static reader). With no verified end position to seek, SQLite sorts the key range; blob decoding stays bounded.
    """
    rows = conn.execute(
        "SELECT key, value FROM cursorDiskKV WHERE key >= ? AND key < ? AND length(key) > ?"
        " AND substr(key, ?) NOT GLOB '*[^0-9]*' ORDER BY length(key) DESC, key DESC LIMIT ?",
        (TURN_INDEX, TURN_INDEX[:-1] + ";", len(TURN_INDEX), len(TURN_INDEX) + 1, limit + 1)).fetchall()
    ids = [_blob_id(v) for _, v in rows[:limit]]
    numbers = [int(k[len(TURN_INDEX):]) for k, _ in rows]
    broken = {i for i, a, b in zip(ids, numbers, numbers[1:]) if a != b + 1}
    broken.update(i for i in ids if ids.count(i) > 1)
    return ids, len(rows) > limit, broken


_ORDER_CONFLICT = "the chat's latest root disagrees with the order of its turn index"


def _history_ids(conn, head: Head, limit: int) -> tuple[list[str], bool, set, bool, bool]:
    """Newest-first ids, cut, broken edges, contradiction, and whether the latest has a proven position.

    The legacy index can confirm its own head, but not where an unindexed fallback belongs. A declared span gives
    that position and bounds the current history; keys beyond its end may be from a different root.
    """
    latest_id = head.latest_id
    if head.span is not None:
        start, end = head.span
        indexed = _span_ids(conn, start, end, limit)
        conflict = head.root_only and latest_id in indexed
        ids = [latest_id, *indexed] if head.root_only else indexed
        broken = {a for a, b in zip(ids, ids[1:]) if not b}
        broken.update(i for i in indexed if i and indexed.count(i) > 1)
        return ids, end - start > limit, broken, conflict, True

    indexed, cut, broken = _legacy_index(conn, limit)
    at_head = bool(latest_id and indexed[:1] == [latest_id])
    ids = [latest_id, *indexed] if latest_id else indexed
    return list(dict.fromkeys(ids)), cut, broken, not at_head and latest_id in indexed, at_head


def _input_only(turn: dict) -> bool:
    return bool(turn["inputs"]) and not turn["steps"] and turn["run"] is None


_SHARED = "Cursor completed a shared execution, so any answer is not this letter's alone"
_TWICE = "more than one turn of the chat shows this letter"
_WORDLESS = "the turn on this letter completed without final words after its last tool call"
_NO_CURRENT_ROOT = "the chat's current manifest does not confirm this root"
_INDEX_GAP = "an indexed turn cannot be read yet"
_INDEX_HOLE = "the chat's index skips or repeats a turn here: the input order cannot be read in full"
_INDEX_CUT = "the index cuts the history before ours"
_INPUT_GAP = "a request id is missing beside an unfinished turn: its input may have been carried"
_OPEN_SHARED = "the chat does not show how the shared execution on this letter ended"
_HOOK_ENDED = "the hook completed and a later turn finished, but there is no separate answer to this letter"
_UNFINISHED = (INTERRUPTED, RUNNING, None)


def _joins(older: dict, newer: dict) -> Optional[bool]:
    """How two adjacent input blocks relate: joined, separate, or missing the id that would tell them apart.

    An input-only block can be carried despite different ids. Even a run Cursor stopped before its first step
    can belong to the same request; a missing id there is not evidence of a separate execution.
    """
    if not older["inputs"] or not newer["inputs"]:
        return False
    if _input_only(older):
        return True
    if older["request_id"] and newer["request_id"]:
        return older["request_id"] == newer["request_id"]
    return None if older["run"] in _UNFINISHED else False


def _earlier_inputs(ids: list, newer: dict, broken: set, read, cut: str) -> tuple[list, str]:
    """Known input blocks, nearest first, and any gap between them and a proven boundary."""
    earlier = []
    for tid in ids:
        if not tid or newer["turn_id"] in broken:
            return earlier, _INDEX_HOLE
        try:
            older = read(tid)
        except Unreadable as exc:
            return earlier, str(exc)
        if older is None:
            return earlier, _INDEX_GAP
        joined = _joins(older, newer)
        if joined is not True:
            return earlier, _INPUT_GAP if joined is None else ""
        earlier.append(older)
        newer = older
    return earlier, _INDEX_HOLE if newer["turn_id"] in broken else cut


def _mentions_letter(turn: dict, mark: dict) -> bool:
    """A later block may be another take even when it does not prove our exact letter."""
    sent = mark.get("sent_message_id")
    return any((sent and sent == e["message_id"]) or c.is_our_letter(e["text"], mark) for e in turn["inputs"])


def _completed(turn: dict) -> bool:
    return turn["run"] == COMPLETED and turn["steps"] > 0 and bool(turn["inputs"])


def _displaced(group: list, newer: list, mark: dict) -> str:
    """Find a later separate completion from the end of a whole, ordered execution and its readable suffix.

    All inputs in the suffix must be identified; none may repeat either identity of our input or use a request id
    of the group. A later execution can complete on several inputs without belonging to our letter. This does not
    prove the daemon has no queued or held work: ``progress`` still owns that check.
    """
    end = group[0]  # newest block of the execution, not necessarily the one holding our input
    if not end["request_id"] or end["run"] not in _UNFINISHED or _input_only(end):
        return ""
    requests = {t["request_id"] for t in group}
    if any(not t or not t["request_id"] or t["turn_id"] == mark.get("turn_id") or t["request_id"] in requests
           or any(not entry["message_id"] for entry in t["inputs"]) or _mentions_letter(t, mark)
           for t in newer):
        return ""
    older, completion = end, ""
    has_base_input = False
    for turn in reversed(newer):
        if _joins(older, turn) is False:
            if completion:
                return completion
            has_base_input = False
        has_base_input |= any(not entry["steer"] for entry in turn["inputs"])
        completion = turn["turn_id"] if has_base_input and _completed(turn) else ""
        older = turn
    return completion


def _hook_retake(turns: list, matches: list, pos: int, mark: dict) -> bool:
    """A repeated digest is one input only when an interrupted execution carried the same native message id.

    An interrupted block can have a successor in its execution. Check the end of each earlier matching
    execution, not the status stored on the block with our input. This proves the input, not the newer run's end.
    """
    message_id = turns[pos]["user_message_id"]
    if not message_id or matches[0][0] != pos:
        return False
    repeats = {i for i, _ in matches[1:]}
    interrupted = False
    for i in range(pos + 1, matches[-1][0] + 1):
        turn = turns[i]
        joined = _joins(turn, turns[i - 1])
        if joined is not True:
            interrupted = joined is False and turn["run"] == INTERRUPTED
        if i in repeats and (not interrupted or any(e["message_id"] != message_id and c.is_our_letter(e["text"], mark)
                                                    for e in turn["inputs"])):
            return False
    return True


def observe_letter(conn, look: dict, head: Head, mark: dict, *, hook: bool, current_root: bool
                   ) -> tuple[Optional[dict], str, Optional[str], str]:
    """Return matched input, verdict (if any), words and why (a gap, or why it is ambiguous). Inspect adjacent turn
    blocks in the same snapshot, decoding steps only of the turn that may answer (``_words``).

    The newest block decides how a contiguous execution ended, for every known input in it. Closing it without
    an individual answer needs less evidence than forwarding its words. For socket letters only, displacement
    evidence goes in ``look["displaced"]`` for ``progress``; this snapshot never asserts that the daemon is idle.
    """
    latest_id, latest = head.latest_id, look["turn"]
    mine = latest if latest is not None and _match(latest, mark) else None
    latest_run = latest["run"] if latest else None
    if hook and latest and latest_run is None:
        latest_run = _root_word(look["root"])
    if mine:
        if head.span is not None and not current_root:
            return mine, "", None, _NO_CURRENT_ROOT
        if latest_run == FAILED or hook and latest_run == INTERRUPTED:
            return mine, "interrupted", None, ""
        if latest_run != COMPLETED and not (hook and latest_run is None):
            return mine, "", None, ""  # no possible reply yet; no index reads
    if not mine and latest_id and latest_id == mark.get("turn_id"):
        return None, "", None, "the chat's store shows nothing newer than before the send"
    try:
        ids, cut, broken, conflict, positioned = _history_ids(conn, head, INDEX_LOOKBACK)
        if (watermark := mark.get("turn_id")) and watermark in ids:
            ids, cut = ids[:ids.index(watermark) + 1], False  # keep the predecessor as a possible carry

        observed = {latest_id: latest}

        def read(tid):
            if tid not in observed:
                try:
                    observed[tid] = read_turn(conn, tid, words=False) if tid else None
                except Unreadable:
                    observed[tid] = None
            return observed[tid]

        turns = [read(tid) for tid in ids]
        matches = [(i, t) for i, t in enumerate(turns) if t is not None and _match(t, mark)]
        # Prefer a possible later take over an interrupted block. This chooses what to examine, not which
        # execution the hook's stop belongs to.
        candidates = [(i, t) for i, t in matches if t["run"] != INTERRUPTED] or matches[:1]
        unread_index = None in turns[int(bool(latest_id)):]
        if not candidates:
            return None, "", None, _INDEX_GAP if unread_index else look["error"]
        pos, mine = candidates[0]
        if head.span is not None and not current_root:
            return mine, "", None, _NO_CURRENT_ROOT
        if unread_index:
            return mine, "", None, _INDEX_GAP
        if conflict:
            return mine, "", None, _ORDER_CONFLICT

        group, newer = [mine], turns[:pos]
        joined = False
        while newer:
            successor = newer[-1]
            if successor is None or successor["turn_id"] in broken:
                # An unpositioned legacy latest can be missing while an older indexed completion is readable.
                if successor is None and not positioned and len(newer) == 1 and group[0]["run"] in (COMPLETED, FAILED):
                    break
                return mine, "", None, _INDEX_GAP
            joined = _joins(group[0], successor)
            if joined is not True:
                break
            group.insert(0, newer.pop())
        end = group[0]
        earlier, gap = _earlier_inputs(ids[pos + 1:], mine, broken, read, _INDEX_CUT if cut else "")
        group.extend(earlier)
        run = latest_run if end is latest else end["run"]
        shared = len(group) > 1 or not _alone(mine)
        ended = run in (COMPLETED, FAILED) or hook and run == INTERRUPTED
        if gap and not (ended and shared and gap in (_INDEX_CUT, _INPUT_GAP)):
            return mine, "", None, gap

        if joined is None:
            # Older hooks can positively stop even though neither of two separate stored blocks exposes a
            # request id. Preserve the historical no-answer result only with a later recorded completion;
            # this is not proof of separation, and cannot be used to reply or to retire a socket letter.
            if (hook and current_root and head.span is None and not broken and len(candidates) == 1 and not shared
                    and len(newer) == 1 and look.get("held") == {} and end["steps"] and not end["request_id"]
                    and not newer[0]["request_id"] and _completed(newer[0]) and _alone(newer[0])
                    and not _mentions_letter(newer[0], mark)):
                return mine, "ambiguous", None, _HOOK_ENDED
            return mine, "", None, _INPUT_GAP

        if not ended and newer and current_root and positioned and not broken and latest_id:
            if displaced := _displaced(group, newer, mark):
                if not hook:
                    look["displaced"] = displaced
                elif look.get("held") == {}:
                    return mine, "ambiguous", None, _HOOK_ENDED
    except Exception as exc:  # a changing/locked store is not a missing letter or a terminal run
        return mine, "", None, f"the chat's turn index cannot be read: {type(exc).__name__}"

    if run == FAILED or hook and run == INTERRUPTED:
        return mine, "interrupted", None, ""
    implicit_hook = hook and end is latest and run is None  # a stop can certify its own separate follow-up only
    if run == COMPLETED or implicit_hook:
        if shared:
            return (mine, "", None, _OPEN_SHARED) if implicit_hook else (mine, "ambiguous", None, _SHARED)
        if len(candidates) > 1:
            return mine, "ambiguous", None, _TWICE
        # The hook supplies a digest, not a native message id. A complete adjacent group does not rule out
        # another matching execution elsewhere between here and the watermark.
        if hook and (len(matches) > 1 or not mark.get("sent_message_id")):
            if latest_id and latest is None:
                return mine, "", None, _INDEX_GAP
            if any(tid in broken for tid in ids if tid != watermark):
                return mine, "", None, _INDEX_HOLE
            if cut:
                return mine, "", None, _INDEX_CUT
        if hook and len(matches) > 1:
            if not _hook_retake(turns, matches, pos, mark):
                return mine, "ambiguous", None, _TWICE
            if implicit_hook:
                # The hook keeps one stop without the store's request id. Even a proven carried input
                # cannot use that stop to certify a different execution; wait for its own completion.
                return mine, "", None, "no record shows how the later execution on this letter ended"
        try:
            card, final = _card_input(conn, look, mark, mine, turns) if current_root else ("clear", "")
            if card == "pending":
                return mine, "", None, (_PROMPT_LIMIT if look.get("prompt_limit") else
                                         "the chat's prompt list cannot rule out a person's answer to a question")
            if card == "ambiguous" and look.get("prompt_limit"):
                return mine, "ambiguous", None, _PROMPT_LIMIT
            mine = _words(conn, mine)
            if mine["reply"]:
                if card == "ambiguous" or final and final != hashlib.sha256(mine["reply"].strip().encode()).hexdigest():
                    return mine, "ambiguous", None, "the chat's prompt list cannot establish a separate answer to this letter"
                if card == "answered":
                    return mine, "ambiguous", None, _SHARED
        except Unreadable as exc:
            return mine, "", None, str(exc)
        return (mine, "replied", mine["reply"], "") if mine["reply"] else (mine, "ambiguous", None, _WORDLESS)
    if shared or _input_only(mine):
        return mine, "", None, _OPEN_SHARED
    return mine, "", None, "no record shows how the turn on this letter ended" if hook and newer else ""
