"""Slim heads of the stored chat-tail facts, which an automatic memory view reads in two exact passes.

``tail_heads`` (``index.sqlite3``, beside ``tail_rows``) holds, for a stored ordinary fact, its head: what the
open-row grouping (``memory_inventory._group_open``) reads of a row before it knows which rows it shows. It is derived
off the publication lock from the metadata its writer stores and kept with the row's ``pos``, ``seq`` and
``row_sha256``, the metadata version and the head format. A page read joins every stored row to its head on all five
(``HEAD_PAGE_SQL``), extracting full metadata only for terminal rows and ordinary rows without a matching head.
A head is written only in the transaction that adds its row (``store_heads``) or from the row as stored (``fill_heads``).
Deleting or changing a stored row drops its head and the heads' completeness (the triggers), so an older writer's
reset leaves no head behind. No head holds a decision: the one room rule decides rooms, seals and Places at each read.

A head is a typed text, decoded without JSON: ``\\x1f``-separated tokens in ``_FIELDS`` order (``s`` text, ``i``
integer, ``t`` and ``f`` true and false, ``m`` a non-empty mapping, empty for absent), then the parts of the row's
one whole-row source key. A head that needs another value (a Reply's target, a private contact, source keys that do
not follow from one whole-row key, a text holding a separator) is JSON. ``tail_heads`` keeps each head as the frame
a page carries, so a page read copies it rather than building it: ``[pos,seq,`` then the row's sha, its stored legacy
address and the tokens, each after a ``\\x1f``, or the JSON fact ``[pos,seq,sha,legacy,head]``. Both writers frame
the identity the head is stored and joined with and the legacy text exactly as its row stores it (``_framed``).
A page read trusts the position, coordinate and sha a frame repeats without checking them: only these two writers
write heads, each only beside the stored row whose identity its frame repeats, in one transaction.

The grouping then reads the whole facts of the rows it keeps by position (``read_whole``). Each selection is read
in bounded batches from one snapshot and decoded after it closes. Each fact must match the tail source and the
position, coordinate and row identity of its head, whatever was appended or published in between.
What it cannot prove or decode raises ``HeadsUnproven``:
the view drops what it assembled and the full reader, which stays the oracle, captures it again (``memory_view``).

The ``tail_heads`` state names the ``tail`` state the heads are complete for; the job ``memory_tail`` reads both
cursors together and fills missing heads a bounded page at a time (``fill_heads``). A known name-only lock tier
reads and extends the whole facts without maintaining their heads. Missing heads become due on the kernel tier.
"""
from __future__ import annotations

import heapq
import json
import sqlite3
from collections import deque
from collections.abc import Mapping
from contextlib import closing
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ouroboros import store_timing
from ouroboros.chronicle_pages import (_FACT_HEAD, _SEQ, _TERMINAL_GROUP, FactPage, _constant, _frames, _load,
                                       _stored_tasks, _task_values)
from ouroboros.platform_layer import kernel_file_locks_enforced
from ouroboros.store import busy

HEAD_FORMAT = 2  # bumped with ``_FIELDS`` or the frame: a head of another format matches no row, which reads whole

_DELETE_TRIGGER = """
    CREATE TRIGGER IF NOT EXISTS tail_heads_delete AFTER DELETE ON tail_rows BEGIN
        DELETE FROM tail_heads WHERE pos=OLD.pos; DELETE FROM state WHERE key='tail_heads'; END"""
HEADS_SCHEMA = """
    CREATE TABLE IF NOT EXISTS tail_heads (pos INTEGER PRIMARY KEY, seq INTEGER NOT NULL, row_sha256 TEXT NOT NULL,
                                           meta INTEGER NOT NULL, format INTEGER NOT NULL, head TEXT NOT NULL);
    CREATE TRIGGER IF NOT EXISTS tail_heads_update AFTER UPDATE ON tail_rows BEGIN
        DELETE FROM tail_heads WHERE pos IN (OLD.pos, NEW.pos); DELETE FROM state WHERE key='tail_heads'; END;
""" + _DELETE_TRIGGER + ";"
# First DML joins or starts the write transaction. With heads and their receipt cleared, omit the row trigger
# for this one delete so SQLite can clear the whole table. Commit or roll back the trigger with the rows.
TAIL_RESET = ("DELETE FROM tail_heads", "DELETE FROM state WHERE key='tail_heads'",
              "DROP TRIGGER IF EXISTS tail_heads_delete", "DELETE FROM tail_rows", _DELETE_TRIGGER)
HEADS_AVAILABLE = "EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='tail_heads')"
_STATE_KEY = "tail_heads"

# What the grouping reads of a row before it knows which rows it shows, absent and None alike: room membership
# (``room_membership.row_rooms``, ``binding_origin_allowed``, ``private_main_row``, the Place gate's typed source,
# Main's schedule and logical-room stamps, the room rule's task triple), quiet finishes, gists and a local
# conversation's label sample, repeats and later rows (``memory_sealing.LocalSealFacts``). The order is the lane's.
_FIELDS = ("chat_id", "direction", "type", "kind", "source", "task_id", "parent_task_id", "root_task_id",
           "client_message_id", "text_sha256", "summary_kind", "logical_room_chat_id", "schedule_report_only",
           "quiet_finish", "wake_summary", "transport", "presence_provenance", "presence")
_TRUTH = ("wake_summary", "transport")  # read as true or false: a gist's sentence, the label sample's transport
_MAPPING = ("presence_provenance", "presence")  # ``row_provenance`` reads a non-empty mapping, the sample truth
_NESTED = ("reply_to", "presence_contact")  # read whole (a Reply's target and gap, a private contact): JSON heads
_OWNER = len(_FIELDS)  # then the five parts of the row's one whole-row source key, when its other keys follow
_HEAD = 3  # a typed frame's parts before its tokens: ``[pos,seq,``, the row's sha and its stored legacy address
_TASKS = slice(_HEAD + _FIELDS.index("task_id"), _HEAD + _FIELDS.index("root_task_id") + 1)  # the warm's tokens
_MARKED = MappingProxyType({"": True})  # a non-empty mapping, as ``m`` reads: never written to, never emitted

# A page as ``TAIL_PAGE_SQL`` reads it, the same rows in the same frames' order, where an ordinary row with a matching
# head is framed as its head. Select metadata conditionally inside the page so its cursor never materializes
# matched ordinary rows' wide field. Parameters: after, size, metadata version, format.
_JOINED = ("SELECT t.pos, t.seq, t.row_sha256, t.legacy, t.terminal, h.head, "
           "CASE WHEN t.terminal IS NOT NULL OR h.head IS NULL THEN t.meta END AS meta "
           "FROM tail_rows AS t LEFT JOIN tail_heads AS h ON h.pos=t.pos AND h.seq=t.seq "
           "AND h.row_sha256=t.row_sha256 AND h.meta=?3 AND h.format=?4 WHERE t.pos>?1 ORDER BY t.pos LIMIT ?2")
_HEAD_FRAME = f"coalesce(head, {_FACT_HEAD} || (meta || ',null]'))"  # a matching head is stored framed
HEAD_PAGE_SQL = (f"SELECT CAST(group_concat({_HEAD_FRAME}, char(30)) FILTER (WHERE terminal IS NULL) AS BLOB), "
                 f"CAST({_TERMINAL_GROUP} FILTER (WHERE terminal IS NOT NULL) AS BLOB), "
                 f"max(pos), min(seq), max(seq), count(*) FROM ({_JOINED})")
# One scanned page's ordinary rows that no matching head stands for, each a whole fact whose sixth field is its legacy
# address as the page's frames hold it (the stored text, as ``||`` reads it), with the page's last position and size.
_MISSING_SQL = (f"SELECT CAST(group_concat({_FACT_HEAD} || (meta || (',' || json_quote(CAST(legacy AS TEXT)) || ']')), "
                "char(30)) FILTER (WHERE terminal IS NULL AND head IS NULL) AS BLOB), max(pos), count(*) "
                f"FROM ({_JOINED})")
# A batch of whole facts at named positions and the tail state they belong to.
_WHOLE_SQL = ("SELECT (SELECT value FROM state WHERE key='tail'), CAST(group_concat("
              f"{_FACT_HEAD} || (meta || (',' || json_quote(terminal) || ']')), char(30)) AS BLOB) "
              "FROM (SELECT * FROM tail_rows WHERE pos IN (SELECT value FROM json_each(?)) ORDER BY pos)")
_WHOLE_BATCH = 2_000  # bounds the number of rows in one SQLite aggregate and its off-transaction decode
# Heads ``[pos, seq, sha, frame]`` beside the rows the same transaction adds next: only where no row is stored yet.
_ADD = ("INSERT OR REPLACE INTO tail_heads SELECT json_extract(value,'$[0]'), json_extract(value,'$[1]'), "
        "json_extract(value,'$[2]'), ?, ?, json_extract(value,'$[3]') FROM json_each(?) "
        "WHERE NOT EXISTS (SELECT 1 FROM tail_rows WHERE pos=json_extract(value,'$[0]'))")
# The backfill's heads, each only beside the stored ordinary row of the very identity it was derived from.
_SET = ("INSERT OR REPLACE INTO tail_heads SELECT t.pos, t.seq, t.row_sha256, ?, ?, json_extract(value,'$[3]') "
        "FROM json_each(?) JOIN tail_rows AS t ON t.pos=json_extract(value,'$[0]') "
        "AND t.seq=json_extract(value,'$[1]') AND t.row_sha256=json_extract(value,'$[2]') AND t.terminal IS NULL")
_FILL = 2_000  # stored rows scanned per index transaction: bounds one publication-lock hold, as the tail fill does


class HeadsUnproven(Exception):
    """The whole facts a head read needs could not be proved to be those its heads were read from, a page read with
    heads did not decode, or a reader of whole rows met one: the view drops what it assembled and the full reader
    captures it again."""


# --- the head -------------------------------------------------------------------------------------

def head(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """A row's head as JSON keeps it: its metadata as the grouping reads it."""
    kept = {key: meta[key] for key in (*_FIELDS, *_NESTED)
            if key not in _TRUTH and key not in _MAPPING and meta.get(key) is not None}
    kept.update((key, True) for key in _TRUTH if meta.get(key))
    for key in _MAPPING:
        if value := meta.get(key):
            kept[key] = {"": True} if isinstance(value, Mapping) else True
    if (contact := _quiz_contact(meta)) is not None:  # ``private_main_row`` reads only this of a quiz
        kept["quiz"] = {"presence_contact": contact}
    if keys := meta.get("source_keys"):
        kept["source_keys"] = keys
    return kept


def _quiz_contact(meta):
    quiz = meta.get("quiz")
    return quiz.get("presence_contact") if isinstance(quiz, Mapping) else None


def _token(value) -> Optional[str]:
    """A value as the typed lane holds it exactly, or None for one only JSON holds."""
    kind = type(value)
    if kind is str:
        return None if "\x1f" in value or "\x1e" in value or "\x00" in value else "s" + value
    if kind is bool:
        return "t" if value else "f"
    if kind is int and -(1 << 63) <= value < (1 << 63):
        return "i" + str(value)
    return None


def _tokens(meta, sha) -> Optional[List[str]]:
    """The typed lane of a row's head, or None when it needs JSON."""
    if (type(sha) is not str or _token(sha) is None or _quiz_contact(meta) is not None
            or any(meta.get(key) is not None for key in _NESTED)):
        return None
    tokens = []
    for key in _FIELDS:
        value = meta.get(key)
        if key in _TRUTH:
            token = "t" if value else ""
        elif key in _MAPPING:
            token = ("m" if isinstance(value, Mapping) else "t") if value else ""
        elif (token := "" if value is None else _token(value)) is None:
            return None
        tokens.append(token)
    if keys := meta.get("source_keys"):
        key = _owner_key(keys, meta.get("direction") == "in")
        parts = [None] if key is None else [_token(part) for part in key]
        if None in parts:
            return None
        tokens.extend(parts)
    return tokens


def head_text(meta: Mapping[str, Any], sha: Any) -> str:
    """The text of a row's head, which ``_framed`` frames: the typed lane, else JSON (which alone begins ``{``)."""
    tokens = _tokens(meta, sha)
    return _dumps(head(meta)) if tokens is None else "\x1f".join(tokens).rstrip("\x1f")


def _framed(pos, seq, sha, legacy, meta) -> Optional[str]:
    """What ``tail_heads`` keeps of a row's head: the frame a page carries for the row, the very bytes SQLite frames
    from the stored row around the head's text (``head_text``). ``legacy`` is the row's stored legacy address as text,
    framed as stored; one holding a separator or NUL, as no JSON text does, gives no head: the row reads whole."""
    if legacy is not None and _token(legacy) is None:
        return None
    text = head_text(meta, sha)
    if text[:1] == "{":
        return f"[{pos},{seq},{_dumps(sha)},{'null' if legacy is None else legacy},{text}]"
    return f"[{pos},{seq},\x1f{sha}\x1f{'' if legacy is None else legacy}\x1f{text}"


def _rebuilt(key, inbound):
    """An owner row's ``source_keys`` from its one whole-row key, sorted as ``row_meta`` stores them
    (``project_dialogue._entry_source_identities``)."""
    chat, client, stamp, text, _row = key
    return sorted({(chat, c, s, text) for c in (client, "") for s in (stamp, "") if c or inbound} | {tuple(key)})


def _owner_key(keys, inbound) -> Optional[Tuple[Any, ...]]:
    """The one whole-row key when the other keys follow from it exactly, else None."""
    if not isinstance(keys, (list, tuple)):
        return None
    whole, parts = None, []
    for key in keys:
        if (not isinstance(key, (list, tuple)) or len(key) not in (4, 5)
                or type(key[0]) is not int or any(type(part) is not str for part in key[1:])):
            return None
        key = tuple(key)
        if len(key) == 5:
            if whole is not None:
                return None
            whole = key
        parts.append(key)
    return whole if whole is not None and _rebuilt(whole, inbound) == parts else None


class _OwnerKeys:
    """A typed head's ``source_keys``, rebuilt from its whole-row key only when a binding's origin reads them."""

    __slots__ = ("key", "inbound")

    def __init__(self, key, inbound):
        self.key, self.inbound = key, inbound

    def __bool__(self):
        return True

    def __iter__(self):
        return iter(_rebuilt(self.key, self.inbound))


def _value(token):
    tag, text = token[0], token[1:]
    if tag == "s":
        return text
    if tag == "i":
        return int(text)
    if text or tag not in "tfm":
        raise ValueError(f"no head token {token[:12]!r}")
    return _MARKED if tag == "m" else tag == "t"


def _legacy(text):
    """A typed frame's stored legacy address, as ``_load`` reads it; the usual ``["name",line]`` without JSON."""
    if not text:
        return None
    name, comma, line = text[2:-1].rpartition('",')
    digits = line[1:] if line[:1] == "-" else line
    if (text[:2] == '["' and text[-1] == "]" and comma and '"' not in name and "\\" not in name
            and name.isprintable() and digits.isascii() and digits.isdigit()
            and (len(digits) == 1 or digits[0] != "0")):
        return [name, int(line)]
    return _load(text.encode("utf-8", "surrogatepass"))[0]


def _typed(frame: str) -> List[Any]:
    """A typed frame's head fact ``[pos, seq, sha, legacy, meta]``."""
    prefix, sha, legacy, *tokens = frame.split("\x1f")
    comma = prefix.index(",")
    meta = {key: token[1:] if token[0] == "s" else _value(token) for key, token in zip(_FIELDS, tokens) if token}
    if len(tokens) > _OWNER:
        chat, *parts = tokens[_OWNER:]
        if not chat.startswith("i") or len(parts) != 4 or any(not part.startswith("s") for part in parts):
            raise ValueError("a typed head's whole-row key is malformed")
        meta["source_keys"] = _OwnerKeys((int(chat[1:]), *(part[1:] for part in parts)), meta.get("direction") == "in")
    return [int(prefix[1:comma]), int(prefix[comma + 1:-1]), sha, _legacy(legacy), meta]


def _task(token):
    return str(_value(token) or "") if token else ""  # as ``chronicle_pages._task_values`` reads the value


# --- the heads' storage and their state ------------------------------------------------------------

def _dumps(value):  # ``chronicle_store._json``: the text the tail's own facts are stored as
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _state(db, key):
    row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def _complete(held, tail) -> bool:
    return held == {"tail": tail, "format": HEAD_FORMAT, "after": None}


def _refuse(token):
    raise ValueError(f"a non-finite number {token}")


def _finite(text) -> bool:
    """Whether stored metadata that spells ``NaN`` or ``Infinity`` holds no such number. Only the full reader reads
    one (as None or infinity, from SQLite 3.42), so its row reads whole; a string spelling one is ordinary text."""
    try:
        json.loads(text, parse_constant=_refuse)
    except ValueError:
        return False
    return True


def _strict(blob):
    """Frames decoded as ``chronicle_pages._load`` decodes them, except that a non-finite number refuses them."""
    return json.loads(b"[" + blob.replace(b"\x1e", b",") + b"]", parse_constant=_refuse) if blob else []


def derive(rows: Iterable[List[Any]], stored: Iterable[List[Any]], state: Any) -> Optional[Tuple[int, Optional[str]]]:
    """Off the lock, for ``ChronicleStore.extend_tail``: ``(metadata version, packed heads)`` of the ordinary rows it
    adds (``stored``: each row as stored, its legacy address and metadata as text), None when ``state`` names no
    version. A row whose position repeats in the chunk, whose stored metadata holds a non-finite number (decoded
    again only where its text spells one) or whose frame cannot hold its legacy text gets no head: it reads whole."""
    source = state.get("source") if isinstance(state, Mapping) else None
    if not (isinstance(source, Mapping) and type(source.get("meta")) is int):
        return None
    heads, seen, twice = [], set(), set()
    for (pos, seq, sha, _address, meta, terminal), row in zip(rows, stored):
        if type(pos) is not int:
            continue
        (twice if pos in seen else seen).add(pos)
        if (terminal is None and type(seq) is int and -(1 << 63) <= seq < (1 << 63) and type(sha) is str
                and isinstance(meta, Mapping)
                and ("NaN" not in row[4] and "Infinity" not in row[4] or _finite(row[4]))
                and (frame := _framed(pos, seq, sha, row[3], meta)) is not None):
            heads.append([pos, seq, sha, frame])
    heads = [entry for entry in heads if entry[0] not in twice]
    return source["meta"], (_dumps(heads) if heads else None)


def store_heads(db, expected, state, heads, *, replace: bool) -> None:
    """In ``ChronicleStore.extend_tail``'s transaction, before it adds its rows: the heads ``derive`` packed, each only
    beside a row not stored yet (an ignored duplicate keeps the stored row's), and the heads' state: complete after a
    replacement or past a complete prefix, a backfill's cursor carried. Without heads the state stays where it was,
    so the next tail state finds them owed."""
    if heads is None:  # (a replacement dropped every head before its rows: ``ChronicleStore.extend_tail``)
        return
    meta, packed = heads
    if packed:
        db.execute(_ADD, (meta, HEAD_FORMAT, packed))
    held = None if replace else _state(db, _STATE_KEY)
    if replace or _complete(held, expected):
        held = {"tail": state, "format": HEAD_FORMAT, "after": None}
    elif isinstance(held, dict) and held.get("tail") == expected and held.get("format") == HEAD_FORMAT:
        held = {**held, "tail": state}  # the rows it adds have their heads; the cursor's rows are older
    else:
        return
    db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (_STATE_KEY, _dumps(held)))


def heads_enabled(store) -> bool:
    """Use the same cached tier as the fast reader. An unprobed tier is not evidence of name locking."""
    return kernel_file_locks_enforced(store.lock_path, probe=False)


def tail_status(store) -> Tuple[Any, bool]:
    """Read the tail and its head debt from one index snapshot, without fetching history pages."""
    with store._reading(consistent=True) as index:
        tail = index.state("tail")
        source = tail.get("source") if isinstance(tail, dict) and tail.get("complete") else None
        return tail, (isinstance(source, dict) and type(source.get("meta")) is int and heads_enabled(store)
                      and not _complete(index.state(_STATE_KEY), tail))


def _page_heads(blob) -> List[List[Any]]:
    """Off the lock: the framed heads of one scanned page's head-less rows (``_MISSING_SQL``); a row whose fact holds a
    non-finite number or does not decode stays whole."""
    try:
        facts = _strict(blob)
    except ValueError:
        facts = []
        for frame in _frames(blob):
            try:
                facts.extend(_strict(frame))
            except ValueError:
                continue
    heads = []
    for fact in facts:
        if (len(fact) == 6 and type(fact[0]) is int and type(fact[1]) is int and type(fact[2]) is str
                and isinstance(fact[4], Mapping) and (frame := _framed(*fact[:3], fact[5], fact[4])) is not None):
            heads.append([*fact[:3], frame])
    return heads


def fill_heads(store, tail, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """The rest of the job ``memory_tail`` once ``tail`` (the stored state, complete) is: from a fresh cursor, which
    deleting or changing any stored row drops, derive the heads its ordinary rows lack, ``_FILL`` rows scanned an
    index transaction. A change of the tail state stops it; the next run resumes or starts over. Complete heads write
    nothing."""
    meta, items = tail["source"].get("meta"), 0
    if type(meta) is not int or not heads_enabled(store):
        return {"state": "done", "items": 0}
    while True:
        try:
            with store._index() as db:
                held = _state(db, _STATE_KEY)
                if _complete(held, tail):
                    return {"state": "done", "items": items}
                if _state(db, "tail") != tail:
                    return {"state": "pending", "items": items}
                resume = (isinstance(held, dict) and held.get("tail") == tail and held.get("format") == HEAD_FORMAT
                          and type(held.get("after")) is int)
                scan = db.execute(_MISSING_SQL, (held["after"], _FILL, meta, HEAD_FORMAT)).fetchone() if resume else None
            if scan is None:
                heads, after = [], -(1 << 63)  # the cursor first; its write also adds the table to an older index
            else:
                heads, after = _page_heads(scan[0]), (scan[1] if scan[2] == _FILL else None)
            packed = _dumps(heads) if heads else None
            with store._publishing(10) as db:
                if _state(db, "tail") != tail or _state(db, _STATE_KEY) != held:
                    return {"state": "pending", "items": items}
                if packed:
                    db.execute(_SET, (meta, HEAD_FORMAT, packed))
                db.execute("INSERT OR REPLACE INTO state VALUES (?,?)",
                           (_STATE_KEY, _dumps({"tail": tail, "format": HEAD_FORMAT, "after": after})))
                db.commit()
        except (TimeoutError, sqlite3.Error) as exc:
            if not isinstance(exc, TimeoutError) and not busy(exc, exact=True):
                raise
            return {"state": "pending", "items": items}
        items += len(heads)
        if after is None:
            return {"state": "done", "items": items}
        if scan is not None and should_stop():
            return {"state": "pending", "items": items}


# --- the two passes of one capture ----------------------------------------------------------------

def page_keys(store, plan, available: bool) -> Tuple[int, ...]:
    """``(metadata version, head format)`` a capture's stored pages join their heads on, or () to read them whole:
    only a view that asked for heads (``ViewReadPlan.heads``), from an index that has them, where the second pass can
    read without the publication lock."""
    if available and plan is not None and plan.heads and heads_enabled(store):
        return plan.tail_version, HEAD_FORMAT
    return ()


class HeadPage(FactPage):
    """A stored page read with its rows' heads (``HEAD_PAGE_SQL``). The open-row grouping reads it in
    ``FactPage.rows`` order (``facts``): typed heads decoded without JSON, the other frames in one batch, anew at each
    read; the page keeps only its bytes and its terminal facts. A reader of whole rows gets ``HeadsUnproven``."""

    __slots__ = ()

    def facts(self):
        ordinary, terminal = self._heads(), self.terminals()
        return heapq.merge(ordinary, terminal, key=_SEQ) if ordinary and terminal else iter(ordinary or terminal)

    def heads_at(self, wanted) -> Dict[int, List[Any]]:
        """``{pos: fact}`` at ``wanted``'s positions as this page holds them: a head, or a whole fact."""
        return {fact[0]: fact for rows in (self._heads(wanted), self.terminals()) for fact in rows if fact[0] in wanted}

    def _heads(self, wanted=None) -> List[List[Any]]:
        facts, batch = [], []
        try:
            for frame in self.blob.decode("utf-8", "surrogatepass").split("\x1e") if self.blob else ():
                if wanted is not None and int(frame[1:frame.index(",")]) not in wanted:
                    continue
                if "\x1f" in frame:  # JSON escapes the separator in every string: only a typed frame holds one
                    facts.append(_typed(frame))
                else:
                    batch.append(len(facts))
                    facts.append(frame)
            if batch:
                frames = ",".join(facts[at] for at in batch)
                decoded = json.loads(f"[{frames}]", parse_constant=_constant)
                if len(decoded) != len(batch):  # a stored frame that is not one fact must not shift the others
                    raise ValueError("a stored head frame is not one fact")
                for at, fact in zip(batch, decoded):
                    facts[at] = fact
            facts.sort(key=_SEQ)  # stable, as ``FactPage.rows`` sorts the same frames
        except (TypeError, ValueError, IndexError, KeyError, sqlite3.Error) as exc:
            raise HeadsUnproven(f"a stored tail page does not decode: {exc}") from exc
        return facts

    def tasks(self):
        """Warm typed heads from tokens, exceptional heads from JSON, and whole-row misses as in ``FactPage``."""
        raw, exceptional, missing = set(), [], []
        for frame in _frames(self.blob):
            parts = frame.split(b"\x1f", _TASKS.stop)
            if len(parts) == 1:
                # A missing head has the ordinary fact's sixth field; a JSON head ends at its metadata object.
                (missing if frame.endswith(b",null]") else exceptional).append(frame)
                continue
            raw.update(parts[_TASKS])
            if len(parts) < _TASKS.stop:  # trailing absent tokens are not written
                raw.add(b"")
        try:
            found = {_task(token.decode("utf-8", "surrogatepass")) for token in raw}
            if exceptional:
                found.update(_task_values(_load(b"\x1e".join(exceptional))))
            if missing:
                found.update(_stored_tasks(b"\x1e".join(missing)))
            return found | _task_values(self.terminals())
        except (AttributeError, TypeError, ValueError, IndexError, KeyError, sqlite3.Error) as exc:
            raise HeadsUnproven(f"a stored tail page does not decode: {exc}") from exc

    def rows(self):
        raise HeadsUnproven("a reader of whole rows met a page read with heads")

    def at_positions(self, wanted):
        raise HeadsUnproven("a reader of whole rows met a page read with heads")


def read_whole(store, source, wanted: Mapping[int, Tuple[Any, Any]]) -> Dict[int, List[Any]]:
    """``{pos: fact}`` of the stored whole facts at ``wanted``'s positions (``{pos: (seq, row_sha256)}``, as the heads
    were read). All batches share one read transaction; after closing it, decode one batch at a time and prove the
    stored tail of the same ``source`` and each row's position, coordinate and identity. Later appends and
    publications do not matter: the journal's offset is not compared."""
    positions = sorted(wanted)
    db = store._current(probe_lock=False, any_offset=True, passive=store._passive_capture())
    if db is None:
        raise HeadsUnproven("the chronicle index cannot be read without its lock")
    store_timing.count("chronicle.read")
    batches = deque()
    with closing(db):
        try:
            for start in range(0, max(1, len(positions)), _WHOLE_BATCH):
                batch = positions[start:start + _WHOLE_BATCH]
                batches.append(db.execute(_WHOLE_SQL, (json.dumps(batch),)).fetchone())
        except sqlite3.Error as exc:
            raise HeadsUnproven(f"the stored tail facts cannot be read: {exc}") from exc
    try:
        state = batches[0][0]  # the tail state is the same in every batch of this snapshot
        held = json.loads(state).get("source") if state else None
        facts = {}
        while batches:
            facts.update((fact[0], fact) for fact in _load(batches.popleft()[1]))
    except (AttributeError, IndexError, TypeError, ValueError, sqlite3.Error) as exc:  # the full reader says so too
        raise HeadsUnproven(f"a stored tail fact does not decode: {exc}") from exc
    if held != source:
        raise HeadsUnproven("the stored tail facts were replaced")
    if len(facts) != len(wanted) or any(facts[pos][1:3] != [seq, sha] if pos in facts else True
                                        for pos, (seq, sha) in wanted.items()):
        raise HeadsUnproven("a stored tail fact is not the one its head was read from")
    return facts


def defer_membership(derived: dict, proof: Any) -> None:
    """Defer publication of answers to the capture's ``proof`` without moving the first membership read ahead of its
    consumer."""
    derived["membership_proof"] = proof
    proof.callback(derived.pop, "membership_proof")
    if membership := derived.get("membership"):  # a caller can already hold a membership snapshot
        proof.enter_context(membership.rooms.defer_answers())
