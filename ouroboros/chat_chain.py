"""Addressed dialogue reads over ``state/dialog.sqlite``.

A row keeps its content identity ``{chat_id, ts, row_sha256}``; imported rows also
keep every legacy ``(gen, line)`` hint. SQL coordinates are optional hints for new
rows. Stream positions count JSON objects outside A2A exactly as the old memory
cursor did. Room reads probe room/task/origin indexes before applying the shared
membership rule; the whole stream's newest rows in reading order come from
``reading_tail`` without the rest, its dated rows from ``dated_rows`` by their stamps
before their bodies, and every row a search must decode from ``whole_stream``. The frozen
JSONL archive belongs only to the importer.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import heapq
import json
import pathlib
import re
import threading
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext, suppress
from contextvars import copy_context
from functools import cache
from itertools import islice, pairwise
from typing import Any, Callable, Dict, Iterable, Iterator, Optional, Tuple

from ouroboros import dialogue_store as ds, dialogue_positions as dp, store, store_binding_rows, store_capture
from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.recorded_text import has_surrogate, recorded_json

_TEXT_ADDRESS = re.compile(r"row:(-?\d+)@(.*)#([0-9a-f]{12,64})")
_DIGEST = re.compile(r"[0-9a-f]{12,64}")
_FULL_DIGEST = re.compile(r"[0-9a-f]{64}")
_SHORT_IN_TEXT = re.compile(r"(?<![\w#])r([0-9]{1,18})#([0-9a-f]{4,64})(?![\w#])")
_SHORT_ID = re.compile(_SHORT_IN_TEXT.pattern + r"(?: in chat -?\d+)?")  # as a view names a row it shows away from its chat
# A short id's number is the row's byte position, so a mistyped one almost never names a row at all; its digest has to
# catch another row's number. Four hex characters let one such mistake in 65,536 through, and each further character is
# paid on every row a start shows.
_SHORT_DIGEST = 4
_HINT_FIELDS = ("task_id", "client_message_id", "type")
_ADDRESS_PAGE = 500  # rows whose ordinals and legacy hints one read looks up (``dp.ordinals_of`` pages at 500)
_FIRST_ROWS = 32  # a filtered read's first page of bodies and of addresses; each next one doubles
_LINEAGE_FIELDS = ("task_id", "parent_task_id", "root_task_id")
_PROBES = 200  # candidates one read takes (``dialogue_store.iter_probes``' batch)
_STAMP_PAGE = 1600  # the most stamps one ordered read takes, doubled up from ``_PROBES``: a lease like the store's 500 bodies
_WINDOW = 1 << 20  # coordinates of a ``whole_stream`` window: a row spans the bytes of its line as it was appended
_AHEAD = 4  # windows or pages read at once: outside memory a lone reader waits for one disk page after another
_WINDOW_PAGE = 2000  # the most rows of a window decoded at once: short lines fill one with hundreds of thousands
_STAMPS = ("SELECT json_group_array(json_array(seq, ts)) FROM dialogue WHERE stream=? AND seq IN "
           "(SELECT value FROM json_each(?))")
_AT_SLOTS = ("SELECT json_group_array(json_array(asked.key, d.seq)) FROM json_each(?) AS asked CROSS JOIN dialogue AS d "
             "INDEXED BY dialogue_room_ts ON d.stream=? AND d.chat_id IS json_extract(asked.value, '$[0]') "
             "AND d.ts=json_extract(asked.value, '$[1]')")
_ORDERED_STAMPS = ("SELECT json_group_array(json_array(seq, ts, chat_id)) FROM (SELECT seq, ts, chat_id FROM dialogue "
                   "WHERE stream=? AND seq>=? AND seq<? ORDER BY seq LIMIT ?)")
_DATED_ENDS = ("SELECT MIN(seq), MAX(seq) FROM dialogue INDEXED BY dialogue_room_ts WHERE stream='chat' AND (ts>=? AND ts<? "
               "OR ts<>'' AND ts NOT GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*')")
_PAGE_END = "SELECT seq FROM dialogue WHERE stream='chat' AND seq>=? AND seq<? ORDER BY seq LIMIT 1 OFFSET ?"
_TOUCHED = ("SELECT sum(length(CAST(body AS BLOB))) FROM dialogue "  # a body read whole, its size alone given back
            "WHERE stream=? AND seq IN (SELECT value FROM json_each(?))")


def retain_memory_source(context: Any, source_id: str, data: bytes, extension: str = "md") -> Dict[str, Any]:
    """Use existing immutable source storage with a reader valid after this task."""
    from ouroboros.artifacts import store_actor_source_bytes, task_artifact_dir_path
    root, task_id = pathlib.Path(context.drive_root).resolve(), str(context.task_id or "consolidation")
    ref = store_actor_source_bytes(root, task_id, category="context_checkpoints",
                                  source_id=source_id, data=data, extension=extension)
    path = task_artifact_dir_path(root, task_id, create=False) / ref["path"]
    return {**ref, "task_id": task_id, "canonical_root": str(root), "read": {"tool": "read_file",
            "arguments": {"root": "runtime_data", "path": path.relative_to(root).as_posix(), "start_line": 1}}}


class MalformedRowAddress(ValueError):
    """The saved text is not a row address. No lookup was possible."""


class RowChatOutOfRange(MalformedRowAddress):
    """No signed SQLite room key can name this chat."""


class RowAddressError(LookupError):
    """A range bound that does not resolve; ``resolution`` carries the typed status."""

    def __init__(self, resolution: Dict[str, Any]):
        super().__init__(str(resolution.get("status") or "row_missing"))
        self.resolution = resolution


def source_row_id(row: Dict[str, Any]) -> str:
    """Identity of an original raw chat row, before any room/view projection adds fields. A row stored with
    its provider thread by reference carries the identity of its whole row (``dialogue_store.ROW_SHA_KEY``),
    so every address of it is the one its whole row (and an older body's exported line) has, unexpanded."""
    from ouroboros.place_arrivals import SourceProjection
    if isinstance(row, SourceProjection):
        row = row.source_body
    stored = row.get(ds.ROW_SHA_KEY)
    if isinstance(stored, str) and _FULL_DIGEST.fullmatch(stored):
        return stored
    payload = recorded_json(row, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _row_chat_id(row: Dict[str, Any]) -> int:
    try:
        return int(row.get("chat_id", 1))
    except (TypeError, ValueError):
        return 1  # The legacy missing-address convention of chat_history and room evidence.


def row_address(row: Dict[str, Any], *, gen: Optional[str] = None, line: Optional[int] = None,
                sha: Optional[str] = None) -> Dict[str, Any]:
    hint = {key: str(row[key]) for key in _HINT_FIELDS if row.get(key)}
    if gen:
        hint["gen"] = gen
    if line:
        hint["line"] = int(line)
    return {"kind": "chat_row", "chat_id": _row_chat_id(row), "ts": str(row.get("ts") or ""),
            "row_sha256": source_row_id(row) if sha is None else sha, "hint": hint}


def format_address(address: Dict[str, Any]) -> str:
    return f"row:{int(address['chat_id'])}@{address['ts']}#{str(address['row_sha256'])[:12]}"


def address_text(address: Any) -> str:
    """A recorded address as a reader prints it: ``format_address`` of a stored address, a text one as it is, ``?``
    for none or for a stored one missing its parts (``memory_read`` covers, ranges and member listings)."""
    try:
        return format_address(address) if isinstance(address, dict) else str(address or "?")
    except (KeyError, TypeError, ValueError):
        return "?"


def short_address(address: Any, seq: Any = None) -> str:
    """``r<seq>#<first 4 hex of row_sha256>``: a chat row's short id, as my memory view prints it (``full_address`` reads
    it back). ``address`` is a stored address, whose ``hint`` names its coordinate, or its text beside the captured
    ``seq``; without a coordinate (a row imported from the old files) the full text stands. Progress rows are numbered
    apart, so none is ever printed so."""
    text = format_address(address) if isinstance(address, dict) else str(address)
    seq = (address.get("hint") or {}).get("seq") if isinstance(address, dict) else seq
    return f"r{seq}#{text.rpartition('#')[2][:_SHORT_DIGEST]}" if type(seq) is int else text


def full_address(root: Any, text: str) -> str:
    """The full text address of the chat row a short id names; any other text as it came. ``RowAddressError`` where no
    row stands at that number (``row_missing``), or one with another digest (``row_mismatch``: another row's number, or
    words revised since the id was printed); the row found there is never offered in its place."""
    match = _SHORT_ID.fullmatch(text.strip())
    if match is None:
        return text
    seq = int(match[1])
    entry = ds.row_at(root, "chat", seq)
    if entry is None:
        ds.require_imported(root, "chat", lower=seq, upper=seq + 1)
        raise RowAddressError({"status": "row_missing", "given": text})
    address = row_address(entry.row)
    if not address["row_sha256"].startswith(match[2]):
        raise RowAddressError({"status": "row_mismatch", "given": text})
    return format_address(address)


def short_ids(text: str) -> str:
    """``"all"`` for a text that is one short id, ``"some"`` for one that holds any, else ``""``."""
    return "all" if _SHORT_ID.fullmatch(text.strip()) else "some" if _SHORT_IN_TEXT.search(text) else ""


def full_addresses(root: Any, text: str) -> str:
    """``text`` with each short id in it written out in full, so what is kept or sent outlives the numbering of one store;
    an id that names no row now stays as it came."""
    def full(match: "re.Match[str]") -> str:
        try:
            return full_address(root, match[0])
        except (RowAddressError, OSError, ds.StoreError):
            return match[0]

    return _SHORT_IN_TEXT.sub(full, text)


def written_out(ctx: Any, text: Any) -> Any:
    """What the mind wrote for others to read, its short ids in full (``full_addresses``); the caller asks before anything
    keeps, reviews, signs or sends those bytes."""
    if isinstance(text, list):  # a provider's typed blocks
        return [{**block, "text": written_out(ctx, block["text"])} if isinstance(block, dict) and "text" in block else block
                for block in text]
    if not isinstance(text, str) or not short_ids(text):
        return text
    from ouroboros.tool_access_paths import optional_canonical_data_root

    root = optional_canonical_data_root(ctx)
    return text if root is None else full_addresses(root, text)


def parse_address(text: str) -> Dict[str, Any]:
    match = _TEXT_ADDRESS.fullmatch(str(text or "").strip())
    if match is None:
        raise MalformedRowAddress(
            "a chat row address reads row:<chat_id>@<ts>#<first 12 hex of row_sha256>, copied whole as "
            "memory_read or owner_quote_handles prints it, or r<number>#<4 hex> alone, as my memory view does")
    try:
        chat = int(match[1])
    except ValueError as exc:  # the interpreter's decimal digit limit
        raise MalformedRowAddress(str(exc)) from exc
    return {"kind": "chat_row", "chat_id": chat, "ts": match[2], "row_sha256": match[3], "hint": {}}


def row_slot(row: Dict[str, Any]) -> Tuple[Optional[int], str]:
    """The ``(chat_id, ts)`` the store files ``row`` and every copy of it under (``dialogue_store.facts``, its
    ``dialogue_room_ts`` key). Its address may show another: a falsy time is written "" (``0`` is stored ``"0"``),
    a dict or list time is stored "", and a row without a usable chat id is chat 1 there and ``None`` here."""
    columns = ds.facts(row)
    return columns["chat_id"], columns["ts"]


def indexed_stamps(ts: str) -> Tuple[str, ...]:
    """Candidate store keys for a written stamp, not proof of the row's identity (``dialogue_store.facts``)."""
    if not ts:  # A falsy JSON time prints empty; false and numeric zeros still have scalar keys.
        return "", "0", "0.0", "-0.0", "False"
    return (ts, "") if ts[0] in "{[" else (ts,)  # a string or the printed form of a dict/list


def _normalized(address: Any) -> Dict[str, Any]:
    if isinstance(address, str):
        return parse_address(address)
    try:
        wanted = {"kind": "chat_row", "chat_id": int(address["chat_id"]), "ts": str(address["ts"] or ""),
                  "row_sha256": str(address["row_sha256"]).lower(), "hint": dict(address.get("hint") or {})}
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("a chat row address needs chat_id, ts and row_sha256") from exc
    if not _DIGEST.fullmatch(wanted["row_sha256"]):
        raise ValueError("row_sha256 is 12 to 64 lowercase hex characters")
    return wanted


# The context recorded with an inbound row is the row itself, never a copy: a non-focus Presence event's row
# names it so (``presence_runner._log_dialogue``), an admitted or author-mailed arrival in its dedup record
# (``place_arrivals.retain_focus_source``); every row reader shows it as the row's exact address
# (``place_arrivals.project_source``), which ``memory_read(source_ref=…)`` reads (``recorded_context``).
ROW_CONTEXT = {"kind": "chat_row"}


def context_address(row: Dict[str, Any]) -> Dict[str, Any]:
    """The exact address by which ``memory_read(source_ref=…)`` reads the context recorded with ``row``."""
    return {"kind": "chat_row", "chat_id": _row_chat_id(row), "ts": str(row.get("ts") or ""),
            "row_sha256": source_row_id(row)}


def recorded_context(root: Any, address: Any) -> Tuple[Dict[str, Any], bytes]:
    """``(stored address, document)``: the context recorded with the row at ``address``, its provider thread
    whole, as the document a per-event copy held (``recorded_at``, ``source_event_id`` -- the Presence event's,
    else the row's client id -- ``text``, ``transport``; sorted keys, compact). ``RowAddressError`` when the
    address resolves to no row."""
    from ouroboros.place_arrivals import SourceProjection

    row, found = resolve_row(root, address)
    if row is None:
        raise RowAddressError(found)
    whole = ds.whole_row(root, row.source_body if isinstance(row, SourceProjection) else row)
    event = whole.get("presence_provenance") if isinstance(whole.get("presence_provenance"), dict) else {}
    document = {"recorded_at": whole.get("ts"), "source_event_id": event.get("source_event_id") or whole.get("client_message_id"),
                "text": whole.get("text"), "transport": whole.get("transport")}
    return found["address"], recorded_json(document, sort_keys=True, separators=(",", ":")).encode("utf-8")


def stored_address(root: Any, entry: ds.Row) -> Dict[str, Any]:
    """Content identity, with an imported physical hint or a new SQL coordinate."""
    return address_at(entry.row, entry.seq, ds.legacy_address(root, entry.seq) if entry.stream == "chat" else None)


def address_at(row: Dict[str, Any], seq: int, legacy: Any, *, sha: Optional[str] = None) -> Dict[str, Any]:
    """The stored address of the row at ``seq``: its legacy ``(gen, line)`` hint, else the coordinate. ``row`` may
    be the row's ``memory_inventory.row_meta`` (it keeps every field an address reads) with its known ``sha``."""
    address = row_address(row, gen=legacy[0], line=legacy[1], sha=sha) if legacy else row_address(row, sha=sha)
    if legacy is None:
        address["hint"]["seq"] = seq
    return address


def _resolved(root: Any, entry: ds.Row) -> Dict[str, Any]:
    address = stored_address(root, entry)
    hint = address["hint"]
    generation = ds.legacy_generation(root, hint["gen"]) if hint.get("gen") else None
    return {"status": "ok", "path": f"archive/{generation['name']}" if generation else "state/dialog.sqlite",
            "line": hint.get("line"), "gen": hint.get("gen"), "seq": entry.seq, "address": address}


def _same_row(row: Dict[str, Any], wanted: Dict[str, Any]) -> bool:
    return _row_chat_id(row) == wanted["chat_id"] and str(row.get("ts") or "") == wanted["ts"]


def _hint_answers(row: Dict[str, Any], wanted: Dict[str, Any]) -> bool:
    """A row a hint names answers the address when it is the same row and its content identity is the digest."""
    return _same_row(row, wanted) and source_row_id(row).startswith(wanted["row_sha256"])


def _slot_rooms(wanted: Dict[str, Any]) -> tuple:
    return (1, None) if wanted["chat_id"] == 1 else (wanted["chat_id"],)  # ``row_slot``: no usable chat id reads as 1


def resolve_row(root: Any, address: Any, *, stream: str = "chat") -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Resolve a content identity, checking hints and then indexed chat/time candidates.

    Missing coverage raises the store's typed importing/failure outcome. A recorded
    invalid interval is unreadable history, never proof that the row is absent.
    """
    wanted = _normalized(address)
    hint = wanted["hint"]
    hinted = []
    if type(hint.get("seq")) is int:
        entry = ds.row_at(root, stream, hint["seq"])
        hinted = [entry] if entry is not None else []
    elif stream == "chat" and hint.get("gen") and type(hint.get("line")) is int:
        hinted = ds.legacy_candidates(root, hint["gen"], hint["line"])
    for entry in hinted:
        if _hint_answers(entry.row, wanted):
            return entry.row, _resolved(root, entry)
    # The room/time index binds a signed SQLite integer and UTF-8 text. The stamp is otherwise opaque.
    if not -(1 << 63) <= wanted["chat_id"] < 1 << 63:
        raise RowChatOutOfRange("Row address chat id is out of range")
    if has_surrogate(wanted["ts"]):
        raise MalformedRowAddress("A row address needs a UTF-8 timestamp")
    # A pending segment may have committed between a miss and the coverage check. Only a
    # lookup *after* confirmed coverage can prove absence. Matches still take one lookup.
    for attempt in range(2):
        candidates = sorted((entry for room in _slot_rooms(wanted) for key in indexed_stamps(wanted["ts"])
                             for entry in ds.rows_by_identity(root, room, key, stream=stream)
                             if _same_row(entry.row, wanted)), key=lambda entry: entry.seq)
        matches = [entry for entry in candidates if source_row_id(entry.row).startswith(wanted["row_sha256"])]
        distinct = {source_row_id(entry.row): stored_address(root, entry) for entry in matches}
        if len(distinct) > 1:
            return None, {"status": "row_ambiguous", "candidates": list(distinct.values())}
        if matches:
            return matches[0].row, _resolved(root, matches[0])
        if not attempt:
            ds.require_imported(root, stream)
    if candidates:
        return None, {"status": "row_mismatch", "candidates": [stored_address(root, entry) for entry in candidates]}
    gaps = dp.skipped_between(root, stream)
    if gaps:
        return None, {"status": "row_unreadable", "unreadable": [
            {"path": "state/dialog.sqlite", "offset": gap.seq, "length": gap.length, "kind": gap.kind} for gap in gaps]}
    return None, {"status": "row_missing"}


def resolve_history_row(root, address, *, strict_transient=False):
    """Resolve one physical row across chat and progress, independently of room visibility.

    A readable match survives the other stream's import or failure. Only two complete readable
    misses prove absence. A short ambiguous address stays ambiguous, even across streams; a
    full digest can stop on a match because a second match would name the same source. A
    same-time different row beside unreadable lines proves nothing here, though generic
    ``resolve_row`` callers keep that ``row_mismatch`` and its candidates. With
    ``strict_transient``, a busy read with no matching row or proven ambiguity stays retryable.
    """
    matches, states = {}, set()
    busy = None
    for stream in ("chat", "progress"):
        try:
            row, resolution = resolve_row(root, address, stream=stream)
            status = resolution["status"]
            if row is not None:
                digest = resolution["address"]["row_sha256"]
                match = row, {**resolution, "source": stream}
                if isinstance(address, str) and address.endswith("#" + digest):
                    return match
                matches.setdefault(digest, match)
            elif status == "row_mismatch" and dp.skipped_between(root, stream):
                states.add("row_unreadable")
            else:
                states.add(status)
        except ds.StoreMigrating:
            states.add("importing")
        except ds.StoreBusy as exc:
            busy = exc
            states.add("row_unreadable")
        except (OSError, ds.StoreError):
            states.add("row_unreadable")
    if len(matches) > 1 or "row_ambiguous" in states:
        return None, {"state": "ambiguous"}
    if matches:
        return next(iter(matches.values()))
    if strict_transient and busy is not None:
        raise busy
    if "row_unreadable" in states:
        raise ds.StoreError("Dialogue history source unavailable")
    if "importing" in states:
        raise ds.StoreMigrating("Dialogue history is still importing")
    return None, {"state": "absent"}


def rows_by_address(root: Any, addresses: Iterable[Any], *, stream: str = "chat") -> Dict[str, Dict[str, Any]]:
    """``read_by_address``' rows held together, keyed by ``row_sha256``."""
    return dict(read_by_address(root, addresses, stream=stream))


def read_by_address(root: Any, addresses: Iterable[Any], *, stream: str = "chat") -> Iterator[Tuple[str, Dict[str, Any]]]:
    """``resolve_row``'s row for each address, with its ``row_sha256`` (as given, or as normalized from the text form);
    they are read together (by SQL coordinate, which the chat and time of one without a hint find first, then by legacy
    ``(gen, line)``) and accepted on the same identity check, an address no such row answers is resolved alone, as
    ``resolve_row`` goes on to do, and the first address of a key that resolves answers for it.

    The rows at coordinates are read before this returns, in one transaction, and parsed as their pairs are asked for:
    a caller that prints a row and lets it go never holds the bodies of its selection together."""
    wanted: Dict[str, list] = {}
    at: Dict[int, list] = {}  # a coordinate and the addresses its row may answer
    slots: list = []  # ``row_slot`` keys the store may hold an address without a hint under, and that address
    for address in addresses:
        norm = _normalized(address)
        key = str(address["row_sha256"]) if isinstance(address, dict) and "row_sha256" in address else norm["row_sha256"]
        wanted.setdefault(key, []).append(norm)
        if type(norm["hint"].get("seq")) is int:
            at.setdefault(norm["hint"]["seq"], []).append((key, norm))
        elif not _legacy_hint(norm):
            slots += [((room, stamp), key, norm) for room in _slot_rooms(norm) for stamp in indexed_stamps(norm["ts"])]
    pages: list = []
    if at or slots:
        with ds.transaction(root, write=False) as conn:
            if slots:
                found = conn.execute(_AT_SLOTS, (json.dumps([slot for slot, *_named in slots]), stream)).fetchone()[0]
                for index, seq in json.loads(found):
                    at.setdefault(seq, []).append(slots[index][1:])
            seqs = sorted(at)
            with _fetched_ahead(root, conn, stream, seqs):
                pages = ds._pages_at(conn, stream, seqs, _ADDRESS_PAGE)
    return _answers(root, stream, wanted, at, pages)


@contextmanager
def _fetched_ahead(root: Any, conn: Any, stream: str, seqs: list) -> Iterator[None]:
    """While the caller reads the rows at ``seqs`` in order in ``conn``'s read, ``_AHEAD`` threads read the pages past
    its first one and throw them away, so it finds them in the system's memory. Nothing they read or fail at reaches the
    caller: its own read answers, and never waits for the store on their account. They run beside it, not before it, as a
    machine short of memory drops a page it does not need yet. Where all of it is in memory already they cost it time.
    None for a few pages, nor for a store without WAL, where a commit waits for every read under way.

    Plain threads and not a pool: ``submit`` takes a lock that a fork may hold while it waits for the caller's read."""
    later = iter(range(_ADDRESS_PAGE, len(seqs), _ADDRESS_PAGE))  # shared: each thread takes the next page
    over, threads = threading.Event(), []

    def fetch() -> None:
        for start in later:
            if over.is_set():
                return
            with suppress(Exception), ds.transaction(root, write=False, existing_only=True, wait_sec=0) as own:
                own.execute(_TOUCHED, (stream, json.dumps(seqs[start:start + _ADDRESS_PAGE]))).fetchone()

    try:
        if len(seqs) > _AHEAD * _ADDRESS_PAGE and conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
            with suppress(RuntimeError):  # the system starts no more threads
                for _ in range(_AHEAD):
                    thread = threading.Thread(target=fetch, name="chat-ahead", daemon=True)
                    thread.start()
                    threads.append(thread)
            if len(threads) < _AHEAD:
                over.set()  # it gets the started ones back
        yield
    finally:
        over.set()
        for thread in threads:
            thread.join()


def _answers(root: Any, stream: str, wanted: Dict[str, list], at: Dict[int, list],
             pages: list) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """``read_by_address``' pairs: first the keys whose one address its row answers, as the rows are parsed, then the
    others in the order asked. A row is kept only for a key that several addresses name."""
    kept: Dict[int, ds.Row] = {}
    for record in ds._records(pages):
        entry = ds._row(record)
        for key, norm in at.pop(entry.seq):
            if key not in wanted:
                continue  # an equal row filed at the same chat and time answered it
            if len(wanted[key]) > 1:
                kept[entry.seq] = entry
            elif _hint_answers(entry.row, norm):
                del wanted[key]
                yield key, entry.row
    pairs = [_legacy_hint(norm) for listed in wanted.values() for norm in listed
             if type(norm["hint"].get("seq")) is not int and stream == "chat" and _legacy_hint(norm)]
    legacy = ds.legacy_candidates_of(root, pairs) if pairs else {}
    for key, listed in wanted.items():
        for norm in listed:
            seq = norm["hint"].get("seq")
            hinted = (([kept[seq]] if seq in kept else []) if type(seq) is int
                      else legacy.get(_legacy_hint(norm), []) if stream == "chat" else [])
            row = next((entry.row for entry in hinted if _hint_answers(entry.row, norm)), None)
            if row is None:
                row, _found = resolve_row(root, norm, stream=stream)
            if row is not None:
                yield key, row
                break


def _legacy_hint(norm: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    hint = norm["hint"]
    return (str(hint["gen"]), hint["line"]) if hint.get("gen") and type(hint.get("line")) is int else None


def stream_position_of(root: Any, address: Any) -> Optional[int]:
    row, found = resolve_row(root, address)
    if row is None:
        return None
    ordinal = dp.ordinal_at(root, "chat", found["seq"])
    return None if ordinal is None else ordinal.pos


def _bound(root: Any, address: Any) -> Optional[int]:
    if address is None:
        return None
    row, found = resolve_row(root, address)
    if row is None:
        raise RowAddressError(found)
    return found["seq"]


def position_boundary(root: Any, position: int) -> int:
    """The coordinate of one position (EOF if absent); for a range use ``dialogue_positions.position_window``."""
    if position <= 0:
        return 0
    if not ds.stream_end(root, "chat"):
        ds.require_imported(root, "chat")
        return 0
    row = dp.row_at_position(root, position)
    return row.seq if row is not None else ds.stream_end(root, "chat")


def generation_cursor(root: Any, meta: Dict[str, Any]) -> Tuple[int, bool]:
    """Legacy consolidation cursor -> absolute stream ordinal, and missing-generation fact.

    The offset counts non-A2A objects, not bytes. A pre-signature nonzero
    cursor meant the old live file, whose identity the import ledger does not
    retain separately. That ambiguous cursor is a gap, never a guessed position.
    No pending segment can be mistaken for a missing one.
    """
    ds.require_imported(root, "chat")
    signature = meta.get("chat_log_signature") or {}
    gen = str(signature.get("first_line_sha256") or "") if isinstance(signature, dict) else ""
    offset = int(meta.get("last_consolidated_offset", 0) or 0)
    if gen == "dialogue:chat":
        return offset, False
    if gen:
        unit = ds.legacy_generation(root, gen)
        return (int(unit["pos_base"] or 0) + offset, False) if unit else (0, True)
    if not offset:
        return 0, False
    return 0, True


def _addressed(root: Any, entries: Iterable[ds.Row], keep: Optional[Callable[[ds.Row], bool]] = None,
               ) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any], int]]:
    """``(address, row, pos)`` of each row ``paged_rows`` keeps."""
    for entry, legacy, pos in paged_rows(root, entries, keep):
        yield address_at(entry.row, entry.seq, legacy), entry.row, pos


def addressed_rows(root: Any, entries: Iterable[ds.Row]) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any], int]]:
    """``_addressed`` over already-picked rows: the same ``(address, row, pos)`` triples a room read yields,
    with its A2A exclusion, for readers that selected their candidates from an index (``#3742``)."""
    return _addressed(root, entries)


def paged_rows(root: Any, entries: Iterable[ds.Row], keep: Optional[Callable[[ds.Row], bool]] = None,
               ) -> Iterator[Tuple[ds.Row, Optional[Tuple[str, int]], int]]:
    """Each row ``keep`` takes (every one without it), outside A2A, with its legacy hint and stream
    position, looked up a page at a time: the ordinals and the legacy hints of a page's rows in one read
    each, never one per row (every room's open rows come through here, and Main's view reads them each
    turn). A page is ``_ADDRESS_PAGE`` source rows examined, kept or not; a filtered read's first is ``_FIRST_ROWS``
    and each next one doubles, so a reader that stops early looks up few rows beyond what it used. A source that fails
    mid-page (a busy store between its own pages) still answers the rows it read first, then fails, as the one-row
    lookups did."""
    page, examined, source, size = [], 0, iter(entries), _ADDRESS_PAGE if keep is None else _FIRST_ROWS
    while True:
        try:
            entry = next(source)
        except StopIteration:
            break
        except Exception:
            yield from _page(root, page)
            raise
        examined += 1
        if not is_a2a_chat_id(entry.row.get("chat_id", 1)) and (keep is None or keep(entry)):
            page.append(entry)
        if examined == size:
            yield from _page(root, page)
            page, examined, size = [], 0, min(size * 2, _ADDRESS_PAGE)
    yield from _page(root, page)


def _page(root: Any, page: list) -> Iterator[Tuple[ds.Row, Optional[Tuple[str, int]], int]]:
    if not page:
        return
    legacy = ds.legacy_addresses(root, [entry.seq for entry in page if entry.stream == "chat"])
    try:
        ordinals = dp.ordinals_of(root, "chat", [entry.seq for entry in page])
    except ds.StoreBusy:
        raise
    except ds.StoreError:
        ordinals = None  # a unit's counts are unsettled (``dp._uncovered``): the rows before it still answer, one by one
    for entry in page:
        ordinal = ordinals.get(entry.seq) if ordinals is not None else dp.ordinal_at(root, "chat", entry.seq)
        yield entry, legacy.get(entry.seq), ordinal.pos


def iter_rows(root: Any, *, from_addr: Any = None, lower: int = 0,
              upper: Optional[int] = None) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any], int]]:
    """The whole requested stream, in append order, with the persisted memory positions."""
    start = _bound(root, from_addr)
    lower = lower if start is None else start
    upper = ds.stream_end(root, "chat") if upper is None else upper
    ds.require_imported(root, "chat", lower=lower, upper=upper)
    return _addressed(root, ds.iter_rows(root, "chat", lower=lower, upper=upper))


def iter_stream(root: Any, *, lower: int, upper: int) -> Iterator[Tuple[ds.Row, Optional[Tuple[str, int]], int]]:
    """``iter_rows`` keeping each row's stored coordinate: ``(entry, legacy hint, pos)`` for ``address_at``."""
    ds.require_imported(root, "chat", lower=lower, upper=upper)
    return paged_rows(root, ds.iter_rows(root, "chat", lower=lower, upper=upper))


def lineage_positions(root: Any, rows: Iterable[dict], coordinates: Dict[int, int], *, stable: bool) -> Dict[int, int]:
    """Positions for the rows already selected by ``Memory.read_chat_generations``, by the same
    object ids. A missing position (-1) needs the task's own record to prove authorship, as in
    ``dialogue_recall``. A failed page costs only its own positions."""
    from ouroboros.dialogue_provenance import named_by_place

    positions = {}
    for page in _source_pages(rows, _ADDRESS_PAGE, _ADDRESS_PAGE):
        wanted = {id(row): coordinates[id(row)] for row in page if named_by_place(row)}
        try:
            found = dp.ordinals_of(root, "chat", wanted.values()) if wanted and stable else {}
        except (OSError, ds.StoreError):
            found = {}
        for key, seq in wanted.items():
            ordinal = found.get(seq)
            positions[key] = ordinal.pos if ordinal is not None and ordinal.pos is not None else -1
    return positions


def _reached(conn: Any, queries: Iterable[tuple[str, tuple[Any, ...]]]) -> list:
    """Capture the tree in one SQLite step per statement (each step releases the GIL), decoded after release."""
    return [store_capture.capture(conn, sql, params, ("id",)) for sql, params in queries]


def reached_tasks(root: Any, tasks: Iterable[str]) -> set:
    """``tasks`` and their stored descendants by parent or root, captured in one snapshot and decoded after release."""
    if not (queries := store_binding_rows.descendant_queries(tasks)):
        return set()
    with store.open_store(root, write=False) as txn:
        captured = _reached(txn.conn, queries)
    return {str(task) for page in captured for (task,) in page.tuples()}


ROOM_RULE_GAPS = {
    "rooms_unreadable_bindings": "One or more task bindings could not be placed",
    "rooms_unreadable_lineage": "Some room membership could not be checked against task lineage",
    "rooms_unreadable_opening": "A saved room opening could not be resolved",
    "rooms_unreadable_reply": "A Reply's saved target could not be placed",
    "rooms_importing": "history is still importing",
    "rooms_import_failed": "a segment could not be imported",
    "rooms_unreadable_registry": "Project reservations unavailable; recent dialogue rooms unknown",
    "lineage_positions_unknown": "Some positions needed to identify chat authors could not be read",
}


def _room_read(read, gaps, kind, default):
    try:
        return read()
    except (OSError, ValueError, ds.StoreError):
        if gaps is None:
            raise
        gaps.add(kind)
        return default


def _binding_gap(resolver, gaps):
    # Main may first ask for a binding while checking a row, after the probes were made.
    if gaps is not None and not resolver.complete:
        gaps.add("rooms_unreadable_bindings")


def _room_origins(root, bindings, gaps):
    """Use one lookup for both the membership rule and the rows it can reach.
    An unchecked read also admits an exact address by value on independent probes."""
    from ouroboros.project_dialogue import _source_ref_identity, owner_message_entries, projectable_ref

    refs = [ref for row in bindings if (ref := projectable_ref(row)) is not None]
    found = _room_read(lambda: owner_message_entries(root, refs), gaps, "rooms_unreadable_opening", {})
    confirmed = []
    for ref in refs:
        key = _source_ref_identity(ref)
        if found.get(key) is not None or (gaps is None and key is not None and "row_sha256" in ref):
            confirmed.append(ref)
        elif gaps is not None and (key is None or "row_sha256" not in ref):
            gaps.add("rooms_unreadable_opening")  # a partial address can also be ambiguous
    return confirmed, found.values()


_PENDING = ("SELECT base, base + size AS stop FROM import_ledger INDEXED BY ledger_state "
            "WHERE stream=? AND state='pending'")


def import_floor(root: pathlib.Path, source: str, *, snapshot=None, before: Optional[int] = None) -> Optional[int]:
    """Rightmost pending end. For a frozen window, report None until its cutover is planned.

    A re-cutover can keep an earlier base and extend past a later segment. A reader with
    one upper bound needs just the maximum, not a copy of all pending spans.
    """
    with (nullcontext(snapshot) if snapshot is not None else ds.transaction(root, write=False)) as conn:
        if before is None:
            return conn.execute(f"SELECT coalesce(max(stop), 0) FROM ({_PENDING})", (source,)).fetchone()[0]
        # The process cache can have seen cutover on a newer snapshot.
        if ds._meta(conn, "cutover") is None and ds.present(root):
            return None
        return conn.execute(f"SELECT min(?, coalesce(max(stop), 0)) FROM ({_PENDING} AND base<?)",
                            (before, source, before)).fetchone()[0]


def import_window(root: pathlib.Path, source: str) -> Tuple[int, Optional[int]]:
    """Freeze the end and the pending floor together, before the first cutover can finish between reads."""
    with ds.transaction(root, write=False) as conn:
        row = conn.execute("SELECT next_seq FROM streams WHERE stream=?", (source,)).fetchone()
        end = int(row[0]) if row else 0
        return end, import_floor(root, source, snapshot=conn, before=end)


def pending_floor(spans, before=None) -> int:
    """Rightmost pending end in [0, before). A range ending at before overlaps if it starts below this cut."""
    before = ds._bound(before)
    return min(before, max((stop for base, stop in spans if base < before), default=0))


def pending_imports(root, source, *, before=None):
    """The backward paging floor and spans that can acquire new addresses (None until cutover is planned)."""
    from ouroboros.store_capture import capture

    with ds.transaction(root, write=False) as conn:
        if not ds._planned(conn, root):
            return 0, None
        spans = capture(conn, _PENDING, (source,), ("base", "stop"))
    pending = tuple(spans.tuples())
    return pending_floor(pending, before), pending


def _distinct_chats(conn, seek, first, last):
    """Jump to the next address in the index, skipping repeats. NULL ends the walk."""
    seek += " AND chat_id<=:last"
    return conn.execute(
        f"WITH RECURSIVE room(chat_id) AS (SELECT ({seek} AND chat_id>=:first ORDER BY chat_id LIMIT 1) UNION ALL "
        f"SELECT ({seek} AND chat_id>room.chat_id ORDER BY chat_id LIMIT 1) FROM room WHERE chat_id IS NOT NULL) "
        "SELECT json_group_array(chat_id) FROM room WHERE chat_id IS NOT NULL",
        {"first": first, "last": last}).fetchone()[0]


def main_addresses(physical, projects, inbound):
    """Ordinary addresses and potential Telegram collisions. Intersect before any probe LIMIT so other
    conversations cannot displace a collision. Only the room rule can distinguish a web tg: id from a DM.
    With unreadable reservations only Main itself and the independent bridge probes are known.
    With no reliable inbound list (None), keep the full set that could have bridge rows."""
    if projects is None:
        return [1], physical if inbound is None else inbound
    if not projects:
        return physical, ()
    bridges = projects if inbound is None else (chat for chat in inbound if chat in projects)
    return (chat for chat in physical if chat not in projects), bridges


def main_room_probes(root, projects, streams=("chat",), *, browser=False):
    """Main's keys by stream and, for memory, the last reserved chat coordinate for appearance gaps.

    Freeze the requested stream ends first. Later arrivals can add harmless addresses but cannot enter
    the frozen page. An archive can still fill earlier coordinates. Browser readers hold their import
    floor with these keys. Other readers keep all reservations while chat rows can still arrive,
    including across a skill's conversation pages. Memory also checks place chats and room zero.
    """
    from ouroboros.room_membership import ReservedChatIds
    from ouroboros.store_capture import capture

    low, high = ds.PLACE_ROOMS
    rooms = "SELECT chat_id, last_seq FROM rooms"
    need_bridges = "chat" in streams and (projects is None or bool(projects))
    with ds.transaction(root, write=False) as conn:
        planned = need_bridges and (browser or ds._planned(conn, root))
        if browser:
            stored = capture(conn, f"{rooms} WHERE chat_id>0 AND chat_id<? UNION ALL {rooms} WHERE chat_id>?",
                             (low, high), ("chat_id", "last_seq"))
        else:
            stored = capture(conn, f"{rooms} WHERE chat_id>=0", columns=("chat_id", "last_seq"))
        places = "[]"
        if browser and "progress" in streams:
            places = _distinct_chats(conn, "SELECT chat_id FROM dialogue INDEXED BY dialogue_room "
                                     "WHERE stream='progress'", low, high)
        inbound = "[]"
        if need_bridges:
            # Older stores use dialogue_inbound until maintenance builds the selective index.
            inbound = None
            if planned and ds.has_telegram_inbound_index(conn) and (
                    browser or not import_floor(root, "chat", snapshot=conn)):
                first, last = 0, (1 << 63) - 1  # all nonnegative SQLite addresses without a proven range
                if isinstance(projects, ReservedChatIds):
                    first, last = min(projects.first, last), min(projects.last, last)
                inbound = _distinct_chats(conn, "SELECT chat_id FROM dialogue INDEXED BY dialogue_telegram_inbound "
                                          f"WHERE stream='chat' AND {ds._TELEGRAM_INBOUND}", first, last)

    rows = stored.tuples()
    ordinary, bridges = main_addresses((chat for chat, _ in rows), projects,
                                       json.loads(inbound) if inbound is not None else None)
    keys = [("chat_id", chat) for chat in ordinary] + [("chat_id", None)]
    probes = {stream: keys.copy() for stream in streams}
    if "chat" in probes:
        probes["chat"].extend(("telegram_inbound_chat", chat) for chat in bridges)
        probes["chat"].append(("appearance", "room:1"))
    if browser and "progress" in probes:
        probes["progress"].extend(("chat_id", chat) for chat in json.loads(places) if chat not in projects)
    last = -1
    if not browser and projects and "chat" in streams:
        last = max((seq for chat, seq in rows if seq is not None and chat in projects), default=-1)
    return probes, last


def room_keys(root: Any, room_id: Any, *, stream: str = "chat", lower: int = 0, upper: Optional[int] = None,
              gaps: Optional[set] = None, binding: Optional[dict] = None,
              strict: bool = False, include_origin_rows: bool = True, resolver: Any = None,
              stamp_matches: Optional[Callable[[str], bool]] = None,
              ) -> Tuple[list, Dict[int, ds.Row], Callable[[Any], bool], int]:
    """The canonical room rule's indexed candidates, including late task bindings: ``(probe keys, the rows a binding
    names by chat and time, whether a candidate row is the room's, the frozen upper)``. ``binding`` restricts the
    candidates to what that binding newly admits: its tree and origin. ``stamp_matches`` excludes other dated
    openings before reading them. A reference saved without a time is still resolved. Recall and room evidence
    pass a current resolver and ``gaps`` so unreadable membership leaves the other indexed candidates available.
    Gaps include Project appearances. Strict reservation readers also check pending appearances in Main."""
    from ouroboros.project_dialogue import physical_origin_refs, room_membership
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import history_reservations
    from ouroboros.store import store_path

    chat = int(room_id)
    current = resolver is not None and (strict or resolver.current)
    checked = current and gaps is not None
    resolver = resolver if resolver is not None else RoomResolver(root, strict=strict, indexed=True)
    index = resolver.index or history_reservations(root, resolver.reserved, strict)
    projects = index.chat_ids
    selection = None
    if chat in projects:
        if binding is not None:
            bound = {str(binding["task_id"]): binding}
        elif checked and not strict:
            # A capture can lose its binding probes and still prove direct rows and fixed appearances.
            bound = _room_read(lambda: resolver.bindings, gaps, "rooms_unreadable_bindings", {})
        else:
            bound = resolver.bindings
        selection = index.select(bound, chat, gaps=gaps)
        if checked and selection.malformed:
            gaps.add("rooms_unreadable_bindings")

    @cache
    def openings():
        if selection is None:
            return [], ()
        candidates = [row for row in selection.openings.values() if stamp_matches is None
                      or not (ts := row["source_ref"].get("ts")) or stamp_matches(str(ts))]
        if checked or (stream == "chat" and include_origin_rows):
            return _room_origins(root, candidates, gaps if checked else None)
        return [ref for ref in physical_origin_refs(root, candidates) if ref], ()

    def unreadable(_exc):
        # Progress reports a task it cannot place as a binding gap. A failed descendant probe
        # below is a separate lineage gap, even when all the rows we did find can be placed.
        gaps.add("rooms_unreadable_bindings" if stream == "progress" or not resolver.complete
                 else "rooms_unreadable_lineage")

    upper = ds.stream_end(root, stream) if upper is None else upper
    refs = openings()[0] if include_origin_rows else lambda: openings()[0]
    member = room_membership(chat, projects, refs, resolver, on_unreadable=unreadable if checked else None)
    keys = [] if binding is not None else [("chat_id", chat)]
    identities = {}
    if chat == 1 and chat not in projects:
        probes, last_collision = main_room_probes(root, projects, (stream,))
        keys = probes[stream]
        if checked and strict and stream == "chat":
            # Only a Project's physical chat rows may be missed by Main's ordinary and inbound probes.
            collision_upper = min(upper, last_collision + 1)
            if lower < collision_upper:
                from ouroboros.room_appearances import APPEARANCES_DERIVING, pending_below

                if pending_below(root, collision_upper, lower):
                    gaps.add(APPEARANCES_DERIVING)
    if selection is not None:
        tasks = set(selection.tasks)
        if tasks and (current or store_path(root).exists()):
            tasks.update(_room_read(lambda: reached_tasks(root, tasks),
                                    gaps if checked else None, "rooms_unreadable_lineage", ()))
        keys.extend((field, tid) for tid in sorted(tasks) for field in _LINEAGE_FIELDS)
        if stream == "chat":  # rows written elsewhere this room also shows (``room_membership.appearance_keys``)
            shown = ([] if binding is not None else [f"room:{chat}"]) + [f"task:{tid}" for tid in sorted(tasks)]
            keys.extend(("appearance", key) for key in shown)
            if gaps is not None:
                from ouroboros.room_appearances import read_gaps

                gaps.update(read_gaps(root, chat, shown, lower, upper))
            if include_origin_rows:
                for entry in openings()[1]:
                    if entry is not None and lower <= entry.seq < upper:
                        identities[entry.seq] = entry
    _binding_gap(resolver, gaps)

    def admits(row):
        result = _room_read(lambda: member(_row_chat_id(row), row), gaps,
                            "rooms_unreadable_lineage", False)
        _binding_gap(resolver, gaps)
        return result

    return keys, identities, admits, upper


def _opening_refs(resolver: Any, chat: int, gaps=None, *, index=None) -> dict:
    """The openings the Project's bindings name, by identity, unresolved (a read resolves those it meets), from the
    bindings its ordinary read takes (``project_dialogue.lens_bindings``, ``projectable_ref``)."""
    from ouroboros.project_dialogue import _source_ref_identity, projectable_ref
    index = resolver.index if index is None else index
    if chat not in index.by_chat:
        return {}
    selection = index.select(resolver.bindings, chat, gaps=gaps)
    return {key: ref for row in selection.openings.values()
            if (ref := projectable_ref(row)) is not None and (key := _source_ref_identity(ref)) is not None}


def room_holds(root: Any, room_id: Any, *, stream: str = "chat", keys: Optional[list] = None, undated=None,
               stamp_matches: Optional[Callable[[str], bool]] = None, resolver: Any = None, gaps: Optional[set] = None):
    """Filter rows from another index by the room's physical probes and membership.
    Only chat also admits the first stored occurrence of a qualifying bound opening outside those probes.
    When an opening's written stamp may differ from its stored stamp, resolve the room's references together."""
    from ouroboros.project_dialogue import _entry_source_identities, owner_message_entries
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import binding_origin_allowed, history_reservations, room_membership

    chat = int(room_id)
    resolver = resolver if resolver is not None else RoomResolver(root, indexed=True)
    index = resolver.index or history_reservations(root, resolver.reserved, resolver.strict)
    projects = index.by_chat.keys()
    by_rule = room_membership(chat, projects, [], resolver, on_unreadable=(
        (lambda _exc: gaps.add("rooms_unreadable_lineage")) if gaps is not None else None))
    first = {key: hit.seq if hit is not None else None for key, hit in (undated or {}).items()}

    @cache
    def bindings():
        return _opening_refs(resolver, chat, gaps, index=index)

    @cache
    def jointly_resolved():
        if stream != "chat" or not any(
            stamp and len(indexed_stamps(stamp)) > 1 and (stamp_matches is None or stamp_matches(stamp))
            for _, _, stamp, *_ in bindings()
        ):
            return None
        _, openings, admits, _ = room_keys(root, chat, stamp_matches=stamp_matches, resolver=resolver, gaps=gaps)
        return openings, admits

    @cache
    def own_keys():
        return keys if keys is not None else room_keys(
            root, chat, stream=stream, include_origin_rows=False, resolver=resolver, gaps=gaps)[0]

    def held(entries: Iterable[ds.Row], *, already_probed: bool = False) -> Iterator[ds.Row]:
        for page in _source_pages(entries, _FIRST_ROWS if stamp_matches is not None else _PROBES, _PROBES):
            seqs = {entry.seq for entry in page}
            reached = seqs
            if not already_probed:
                probes = own_keys()
                reached = ({entry.seq for entry in page if entry.row.get("chat_id") in (chat, str(chat))}
                           if ("chat_id", chat) in probes else set())
                pending = seqs - reached
                if pending:
                    with ds.transaction(root, write=False) as conn:
                        reached.update(ds._probe_seqs(conn, stream, probes, lower=min(pending),
                                                      before=max(pending) + 1, only=pending))
            keep, openings, needed = set(), {}, set()
            for entry in page:
                seq, row = entry.seq, entry.row
                written = _row_chat_id(row)
                if seq in reached and by_rule(written, row):
                    keep.add(seq)
                    continue
                if chat not in projects or (seq not in reached and stream != "chat"):
                    continue
                identities = _entry_source_identities(row)
                matches = identities & bindings().keys() if identities else set()
                if not matches:
                    continue
                if (joint := jointly_resolved()) is not None:
                    opening_rows, admits = joint
                    if (seq in reached or seq in opening_rows) and admits(row):
                        keep.add(seq)
                    continue
                if not (binding_origin_allowed(written, row) or (seq not in reached and by_rule(written, row))):
                    continue
                if seq in reached and any(len(key) == 5 for key in matches):
                    keep.add(seq)  # a valid physical reference admits each independently probed copy
                else:
                    openings[seq] = matches
                    needed.update(matches)
            missing = needed - first.keys()
            if missing:
                found = owner_message_entries(root, [bindings()[key] for key in missing])
                first.update({key: hit.seq if hit is not None else None for key, hit in found.items()})
            for seq, matches in openings.items():
                if any(first[key] is not None and (seq in reached or first[key] == seq) for key in matches):
                    keep.add(seq)
            _binding_gap(resolver, gaps)  # even an empty page may have lost hits
            yield from (entry for entry in page if entry.seq in keep)

    return held


def room_rows(root: Any, room_id: Any, *, stream: str = "chat", lower: int = 0,
              upper: Optional[int] = None, gaps: Optional[set] = None,
              only_tasks: Optional[Iterable[str]] = None, resolver: Any = None,
              stamp_matches: Optional[Callable[[str], bool]] = None) -> Iterator[ds.Row]:
    """The room's rows by the canonical room rule (``room_keys``), oldest first. ``only_tasks`` reads those tasks' lineage
    candidates alone (#3742): the partial lineage indexes hold every row carrying one, wherever written, and
    ``room_holds`` intersects their coordinates with the room's probes and checks matching bindings.
    An empty set selects nothing. Gaps describe the whole room. A period tests stored stamps before fetching
    bodies (``_timed_probes``, ``_bodies``) and openings by their references' times (``room_keys``). The rule walks
    task lineage read a page at a time (``_with_lineage``). A current resolver checks the evidence
    in both streams. Only chat probes for original rows, so progress can defer opening references."""
    from ouroboros.projects_registry import RoomResolver

    resolver = resolver if resolver is not None else RoomResolver(root, indexed=True)
    room_probes, identities, admits, upper = room_keys(
        root, room_id, stream=stream, lower=lower, upper=upper, gaps=gaps, resolver=resolver,
        include_origin_rows=only_tasks is None and (stream == "chat" or not resolver.current), stamp_matches=stamp_matches)
    keys = room_probes if only_tasks is None else [
        (field, tid) for tid in sorted({str(task) for task in only_tasks}) for field in _LINEAGE_FIELDS]
    candidates = (ds.iter_probes(root, stream, keys, lower=lower, upper=upper) if stamp_matches is None else _bodies(
        root, stream, _timed_probes(root, stream, keys, lower=lower, upper=upper, matches=stamp_matches), _FIRST_ROWS))
    if only_tasks is not None:
        yield from room_holds(root, room_id, stream=stream, keys=room_probes, resolver=resolver, gaps=gaps,
                              stamp_matches=stamp_matches)(candidates)
        return
    candidates = _with_lineage(resolver, candidates, _PROBES if stamp_matches is None else _FIRST_ROWS)
    previous = None
    for entry in heapq.merge(candidates, sorted(identities.values(), key=lambda row: row.seq), key=lambda row: row.seq):
        if entry.seq == previous:
            continue
        previous = entry.seq
        if admits(entry.row):
            yield entry


def _timed_probes(root: Any, stream: str, keys: list, *, lower: int, upper: int,
                  matches: Callable[[str], bool]) -> Iterator[int]:
    """``dialogue_store.iter_probes`` for a period read: the coordinates, in order, of the candidates whose stored
    ``ts`` column ``matches`` accepts (the caller's parser, so zones, fractions and unreadable stamps keep its rules;
    the writer derives the column from the body). Main's physical keys include the chat-less rows. It walks the
    primary key in pages doubling up to ``_STAMP_PAGE``, so an early stop took little and a long run of other times
    costs few reads. ``matches`` answers for any stored text and never raises (``iter_room_rows``' ``in_period``): it is
    asked about every stamp of a page first, other rooms' and unreadable ones included. Other keys are probed only for
    the period's rows outside the set, Telegram keys only for their physical chats.
    A sparse page hands off to the indexed probes, whose stamps are a seek each and stay at ``_PROBES``; a full
    indexed page lets Main sample density again. Both paths stream completed pages in coordinate order, never a
    time-ranked prepass over the suffix."""
    chats = {value for column, value in keys if column == "chat_id"}
    main = ordered = None in chats
    if main:
        bridges = {value for column, value in keys if column == "telegram_inbound_chat"}
        other_keys = [key for key in keys if key[0] not in ("chat_id", "telegram_inbound_chat")]
    size = _PROBES
    while lower < upper:
        if ordered:
            with ds.transaction(root, write=False) as conn:
                raw = conn.execute(_ORDERED_STAMPS, (stream, lower, upper, size)).fetchone()[0]
            captured = sorted(json.loads(raw))
            timely = {seq: chat for seq, stamp, chat in captured if matches(stamp)}
            pending = {seq: chat for seq, chat in timely.items() if chat not in chats}
            reached = ()
            if pending:
                # Telegram probes constrain the written chat; appearances do not. Only captured coordinates
                # can join the page, even if an import inserts rows in its range between the two leases.
                page_keys = [("telegram_inbound_chat", chat) for chat in bridges.intersection(pending.values())]
                page_keys.extend(other_keys)
                if page_keys:
                    with ds.transaction(root, write=False) as conn:
                        reached = ds._probe_seqs(conn, stream, page_keys, before=max(pending) + 1,
                                                 lower=min(pending), only=pending)
            seqs = [seq for seq, _, _ in captured]
            found = [seq for seq, chat in timely.items() if chat in chats or seq in reached]
            full, size = len(seqs) == size, min(size * 2, _STAMP_PAGE)
            # The indexes take over where their page of candidates reaches further than the next page in order.
            ordered = sum(chat in chats for _, _, chat in captured) * size >= len(captured) * _PROBES
        else:
            with ds.transaction(root, write=False) as conn:
                seqs = heapq.nsmallest(_PROBES, ds._probe_seqs(conn, stream, keys, before=upper, lower=lower, limit=_PROBES))
                raw = conn.execute(_STAMPS, (stream, json.dumps(seqs))).fetchone()[0] if seqs else "[]"
            found = [seq for seq, stamp in sorted(json.loads(raw)) if matches(stamp)]
            full, ordered = len(seqs) == _PROBES, main  # the next iteration, if any, follows a full indexed batch
        yield from found
        if not full:
            return
        lower = seqs[-1] + 1


def _source_pages(entries: Iterable[Any], size: int, cap: int) -> Iterator[list]:
    """As with ``paged_rows``, offer the captured prefix before a source failure, then propagate it unchanged."""
    source = iter(entries)
    while True:
        page = []
        try:
            page.extend(islice(source, size))
        except Exception:
            if page:
                yield page
            raise
        if page:
            yield page
        if len(page) < size:
            return
        size = min(size * 2, cap)


def _with_lineage(resolver: Any, entries: Iterable[ds.Row], size: int) -> Iterator[ds.Row]:
    """The same rows, the lineage of the tasks a page names read together, once a generation (``RoomResolver.warm``),
    before the room rule walks it row by row. What that read could not answer, the rule still asks for each row. A place
    arrival is its room's whatever its task (``room_membership.row_rooms``), so its task is not asked for."""
    for page in _source_pages(entries, size, _PROBES):
        resolver.warm(entry.row.get(field) for entry in page if entry.row.get("type") != "place_arrival"
                      for field in _LINEAGE_FIELDS)
        yield from page


def _bodies(root: Any, stream: str, seqs: Iterable[int], size: int, cap: int = _PROBES) -> Iterator[ds.Row]:
    """Read bodies for selected coordinates in order, outside the scalar read's lease."""
    for page in _source_pages(seqs, size, cap):
        rows = ds.rows_at(root, stream, page)
        yield from (rows[seq] for seq in page if seq in rows)


# The last key in each index range includes the implicit primary-key suffix, seq.
# NULL chat ids have their own range because SQLite row comparisons do not order NULL.
_STAMP_SCANS = tuple(
    (f"SELECT json_group_array(json_array({columns})) FROM (SELECT {columns} FROM dialogue "
     f"INDEXED BY dialogue_room_ts WHERE stream='chat' AND {scope}({columns})>({marks}) "
     f"AND seq<? ORDER BY {columns} LIMIT ?)", start)
    for columns, scope, marks, start in (
        ("ts, seq", "chat_id IS NULL AND ", "?,?", ("", -1)),
        ("chat_id, ts, seq", "", "?,?,?", (0, "", -1))))


def _stamp_pages(root: Any, upper: int) -> Iterator[list]:
    for query, cursor in _STAMP_SCANS:
        while True:
            with ds.transaction(root, write=False) as conn:
                raw = conn.execute(query, (*cursor, upper, _PROBES)).fetchone()[0]
            page = json.loads(raw)
            if page:
                yield page
            if len(page) < _PROBES:
                break
            cursor = page[-1]


def dated_rows(root: Any, *, upper: int, matches: Callable[[str], bool]) -> Iterator[ds.Row]:
    """Scan the frozen range's non-A2A stamps in bounded index pages. Keep only possible hits'
    coordinates and fetch their bodies in stored order. The row predicate decides exceptional stamps."""
    def kept(stamp: str) -> bool:
        try:
            return matches(stamp)
        except Exception:  # undecided by its stamp: the row's own check decides
            return True

    chosen = sorted(row[-1] for batch in _stamp_pages(root, upper) for row in batch if kept(row[-2]))
    yield from _bodies(root, "chat", chosen, 500, 500)  # ``dialogue_store.iter_rows``' page


def _all_started(pool: ThreadPoolExecutor) -> bool:
    """Whether each of ``pool``'s ``_AHEAD`` threads starts, settled before any window is asked for: ``submit`` queues
    its work and only then starts a thread, so a window whose thread is refused (a PID-limited container) would stay
    queued, for a running thread to read beside the caller."""
    begun = threading.Event()
    try:
        for _ in range(_AHEAD):
            pool.submit(begun.wait)  # none is idle yet, so each starts a thread
    except RuntimeError:
        return False
    finally:
        begun.set()
    return True


def _window_pages(conn: Any, lower: int, upper: int) -> list:
    """The chat rows with ``lower <= seq < upper`` captured in ``conn``'s read, at most ``_WINDOW_PAGE`` to a page
    (``dialogue_store.range_pages``), so what is decoded at once stays bounded however short the rows are."""
    pages: list = []
    while lower < upper:
        past = conn.execute(_PAGE_END, (lower, upper, _WINDOW_PAGE)).fetchone()  # the next page's first row
        end = upper if past is None else past[0]
        pages += ds.range_pages(conn, "chat", lower, end)
        lower = end
    return pages


def whole_stream(root: Any, *, upper: int) -> Iterator[ds.Row]:
    """The chat rows below ``upper`` as ``dialogue_store.iter_rows`` gives them, for a filter or search that must decode
    every body of a file mostly not in memory. Each window of coordinates is captured once, in one short read of its
    own (``_window_pages``), and decoded here in its turn, where a failed one raises. ``_AHEAD`` threads capture
    neighbouring windows at once. A window is asked for once the one before it has its snapshot, so none shows an older
    state than a lower one, as with one reader; together they are no single snapshot. The caller captures them alone, one
    after another, for a history of one window and for a store without WAL, both without a pool, and when one of the
    pool's threads does not start, once the pool has ended. Without WAL a commit waits for every read under way and the
    next read for that commit, a wait paid once a read however little it takes, so there a window is ``_AHEAD`` times as
    wide."""
    pooled = upper > _WINDOW and store.wal_file(ds.path(root))
    width = _WINDOW if pooled else _AHEAD * _WINDOW
    lowers = range(0, upper, width)

    def window(lower: int, snapshot: Optional[Future] = None) -> list:
        with ds.transaction(root, write=False) as conn:  # entered with its snapshot taken
            if snapshot is not None:
                snapshot.set_result(None)
            return _window_pages(conn, lower, min(lower + width, upper))

    def asked(pool: ThreadPoolExecutor) -> Iterator[Future]:
        for lower in lowers:
            snapshot: Future = Future()
            read = pool.submit(copy_context().run, window, lower, snapshot)
            yield read
            wait((read, snapshot), return_when=FIRST_COMPLETED)
            if not snapshot.done():
                return  # it failed without one: it raises in its turn, and no window past it is read

    def overlapped(pool: ThreadPoolExecutor) -> Iterator[list]:
        reads = asked(pool)
        ahead = deque(islice(reads, _AHEAD))
        while ahead:
            pages = ahead.popleft().result()
            ahead.extend(islice(reads, 1))
            yield pages

    def decoded(captured: Iterable[list]) -> Iterator[ds.Row]:
        return (ds._row(record) for pages in captured for record in ds._records(pages))

    if pooled:
        with ThreadPoolExecutor(_AHEAD, thread_name_prefix="chat-stream") as pool:
            if _all_started(pool):
                yield from decoded(overlapped(pool))
                return
    yield from decoded(map(window, lowers))


def _newest_first(root: Any, keys: list, upper: int, **within: Any) -> Iterator[list]:
    """The keys' chat candidates below ``upper``, newest first: one, then batches that double, so a room whose newest
    candidate is its own decodes that one and a run of another room's rows costs few reads."""
    size = 1
    while True:
        rows = ds.probe_rows(root, "chat", keys, before=upper, limit=size, **within)
        yield rows
        if len(rows) < size:
            return
        upper, size = rows[-1].seq, min(size * 2, _PROBES)


def _slot_seqs(conn: Any, slots: Iterable[tuple], lower: int, upper: int) -> set:
    """The coordinates in ``[lower, upper)`` of the chat rows the store files at the ``(chat, ts)`` ``slots``
    (``dialogue_room_ts``), from scalars alone: the range bounds the rows before any body is read."""
    return set(json.loads(conn.execute(
        "SELECT json_group_array(seq) FROM (SELECT seq FROM json_each(?) AS slot CROSS JOIN dialogue "
        "INDEXED BY dialogue_room_ts WHERE stream='chat' AND chat_id IS json_extract(slot.value, '$[0]') "
        "AND ts=json_extract(slot.value, '$[1]') AND seq>=? AND seq<?)", (json.dumps(list(slots)), lower, upper)
    ).fetchone()[0] or "[]"))


def _unwalked(root: Any, keys: list, slots: set, upper: int) -> set:
    """The chat coordinates below ``upper`` whose position a newest-first walk of ``keys`` does not bound, from scalars
    alone in one read: the keys' rows in every segment that joined the chain (``dialogue_positions.joined_ranges``) and
    the rows at the ``(chat, ts)`` ``slots`` (a row stored without a chat id is chat 1's)."""
    with ds.transaction(root, write=False) as conn:
        found = _slot_seqs(conn, {*slots, *((None, ts) for chat, ts in slots if chat == 1)}, 0, upper)
        for lower, bound in dp.joined_ranges(conn, upper):
            found |= ds._probe_seqs(conn, "chat", keys, before=bound, lower=lower)
    return found


def last_room_position(root: Any, room_id: Any) -> int:
    """The room's greatest stream position now (-1 for none), sealed rows and bound openings included: the ``max`` of the
    full walk without it. A position follows its coordinate, so the room's newest row by coordinate comes first
    (``_newest_first``). Two kinds of rows may read past it: a candidate in a segment that joined the chain at or past the
    cutover (numbered when it was stored) and an opening a binding names in another room. Those are asked by position
    from scalars (``_unwalked``), and only the ones past the position found are read. A non-empty opening time that
    may differ from the stored stamp uses the ordinary room's resolved openings and membership (``room_keys``)."""
    from ouroboros.project_dialogue import owner_message_entries
    from ouroboros.projects_registry import RoomResolver

    upper = ds.stream_end(root, "chat")
    ds.require_imported(root, "chat", upper=upper)
    resolver = RoomResolver(root, indexed=True)
    named = _opening_refs(resolver, int(room_id))
    compound = any(key[2] and len(indexed_stamps(key[2])) > 1 for key in named)
    keys, openings, admits, upper = room_keys(root, room_id, upper=upper, include_origin_rows=compound, resolver=resolver)
    # An undated opening supplies both a candidate position and the proof for the membership filter.
    undated = {} if compound else owner_message_entries(root, [ref for key, ref in named.items() if not key[2]])
    probed = None if compound else room_holds(root, room_id, keys=keys, resolver=resolver, undated=undated)

    def held(entries, *, already_probed=False):
        if probed is None:
            return (entry for entry in entries if admits(entry.row))
        return probed(entries, already_probed=already_probed)

    newest = next((entry for page in _newest_first(root, keys, upper)
                   for entry in held(page, already_probed=True)), None)
    found = -1 if newest is None else dp.ordinal_at(root, "chat", newest.seq).pos
    slots = set() if compound else {(key[0], key[2]) for key in named if key[2]}
    seqs = _unwalked(root, keys, slots, upper)
    if compound:
        seqs.update(openings)
    else:
        seqs.update(entry.seq for entry in undated.values() if entry is not None and entry.seq < upper)
    past = sorted(((at.pos, seq) for seq, at in dp.ordinals_of(root, "chat", seqs).items()
                   if at.pos is not None and at.pos > found), reverse=True)
    for start in range(0, len(past), _PROBES):
        page = past[start:start + _PROBES]
        rows = ds.rows_at(root, "chat", [seq for _pos, seq in page])
        kept = {entry.seq for entry in held(rows.values())}
        for pos, seq in page:
            if seq in kept:
                return pos
    return found


def last_reply_position(root: Any, room_id: Any, lineage: Dict[str, Any]) -> int:
    """The position of my last spoken reply in the room, told or not (-1 for none): the newest of its outgoing rows that is
    one (a shared account's sends arrive as incoming ones), read back from the end in stretches, each four times as long."""
    from ouroboros.dialogue_provenance import row_class

    keys, _openings, admits, upper = room_keys(root, room_id, include_origin_rows=False)
    ends = [upper, *(upper - (4 ** n << 20) for n in range(32) if 4 ** n << 20 < upper), 0]
    return next((pos for before, lower in pairwise(ends) for page in _newest_first(root, keys, before, lower=lower, direction="out")
                 for _address, row, pos in addressed_rows(root, page) if admits(row)
                 and (said := row_class(row, pos=pos, **lineage))["lane"] == 1 and said["author"]["kind"] == "ouroboros"), -1)


def held_from(root: Any, room_id: Any, entries: Iterable[tuple], lower: int, *, start_pos: Optional[int] = None) -> set:
    """The ``row_sha256`` of ``entries`` (``(address, row, ...)``) of which the room holds a copy at or past coordinate
    ``lower`` (``room_holds``): the identities a room read from ``lower`` returns. Every copy of an identity is filed
    under its row's key (``row_slot``), whatever time the address shows: one read finds the keys' coordinates in the
    range (``_slot_seqs``), and only those rows' bodies are read. For a positional frontier, ``lower`` is the
    coordinate envelope's lower bound and the stored positions still decide eligibility."""
    upper, wanted = ds.stream_end(root, "chat"), {}
    for address, row, *_rest in entries:
        wanted.setdefault(row_slot(row), set()).add(address["row_sha256"])
    with ds.transaction(root, write=False) as conn:
        seqs = _slot_seqs(conn, wanted, lower, upper)
    if start_pos is not None and seqs:
        seqs = {seq for seq, counts in dp.ordinals_of(root, "chat", seqs).items()
                if counts.pos is not None and counts.pos >= start_pos}
    rows = ds.rows_at(root, "chat", seqs) if seqs else {}
    copies = [entry for _seq, entry in sorted(rows.items())
              if source_row_id(entry.row) in wanted.get(row_slot(entry.row), ())]
    return {source_row_id(entry.row) for entry in room_holds(root, room_id)(copies)}


def _period_bounds(period: Any) -> Tuple[Optional[_dt.datetime], Optional[_dt.datetime]]:
    if period is None:
        return None, None
    strange = sorted(str(key) for key in period if key not in ("from", "to")) if isinstance(period, dict) else []
    if strange or not isinstance(period, dict):  # a key passed over would read the room from its first row unsaid
        raise ValueError("period is {'from': <ISO time>, 'to': <ISO time>}"
                         + (f"; it takes no {', '.join(strange)}" if strange else ""))
    bounds = []
    for key in ("from", "to"):
        value = period.get(key)
        parsed = parse_deadline_ts(value) if value else None
        if value and parsed is None:
            raise ValueError(f"period.{key} must be an ISO-8601 timestamp")
        bounds.append(parsed)
    return bounds[0], bounds[1]


def _dated_range(root: Any, after: Optional[_dt.datetime], before: Optional[_dt.datetime], lower: int, upper: int) -> Tuple[int, int]:
    """``[lower, upper)`` cut to the coordinates that hold every row the period can take, in any chat: one pass over the
    index of chats and times, whose pages hold no bodies (Main's walk reads the table itself: ``_timed_probes``). A row
    stored late with an early time is between them. A date is its own zone's, less than a day off the UTC one, so a day
    more on each side misses none; a time written any other way is always inside, for the parser to decide."""
    day = _dt.timedelta(days=1)
    first = (after - day).date().isoformat() if after and after.year > 1 else "0"
    past = (before + 2 * day).date().isoformat() if before and before.year < 9999 else ":"
    with ds.transaction(root, write=False) as conn:
        least, most = conn.execute(_DATED_ENDS, (first, past)).fetchone()
    return (lower, lower) if least is None else (max(lower, least), min(upper, most + 1))


def _pinned_member(root: Any, chat: int, entry: ds.Row, gaps: Optional[set]) -> bool:
    """One physical row supplies the candidate, even after a later admission without a binding."""
    from ouroboros import project_routing_reads, room_appearances

    row = entry.row
    unknown = set()
    index, (shown,) = project_routing_reads.dialogue_rooms(root, [(_row_chat_id(row), row)], unknown, requested=chat)
    if index.room(chat) is not None and gaps is not None:
        # Derivation is independent of proof that this particular row belongs here.
        gaps.update(room_appearances.read_gaps(root, chat, (), entry.seq, entry.seq + 1))
    if chat not in shown and gaps is not None:
        gaps.update(unknown)
    return chat in shown


def iter_room_rows(root: Any, room_id: Any, *, from_addr: Any = None, to_addr: Any = None,
                   task_ids: Optional[Iterable[str]] = None, period: Any = None,
                   lower: int = 0, upper: Optional[int] = None, gaps: Optional[set] = None,
                   pin_exact: bool = False,
                   ) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any], int]]:
    """One room's rows with inclusive content-address bounds and original stream positions (``gaps``: ``room_rows``).
    For ``memory_read``, ``pin_exact`` takes a single repeated address as a candidate. For ranges, a task filter reads
    only the tasks' lineage candidates and a period the candidates' stored stamps before their bodies (``room_rows``)."""
    first = _bound(root, from_addr)
    pinned = pin_exact and first is not None and from_addr == to_addr
    last = first if pinned else _bound(root, to_addr)
    lower = lower if first is None else first
    upper = (ds.stream_end(root, "chat") if upper is None else upper) if last is None else last + 1
    ds.require_imported(root, "chat", lower=lower, upper=upper)
    tasks = None if task_ids is None else {str(task) for task in task_ids}
    after, before = _period_bounds(period)
    dated = after is not None or before is not None

    def in_period(stamp: Any) -> bool:
        moment = parse_deadline_ts(stamp)
        return moment is not None and (after is None or moment >= after) and (before is None or moment <= before)

    def selected(entry: ds.Row) -> bool:
        row = entry.row
        if tasks is not None and not tasks.intersection(str(row.get(field) or "") for field in _LINEAGE_FIELDS):
            return False
        return not dated or in_period(row.get("ts"))

    if pinned:
        entry = ds.row_at(root, "chat", first)
        if entry is None or not _hint_answers(entry.row, _normalized(from_addr)):
            raise RowAddressError({"status": "row_missing" if entry is None else "row_mismatch"})
        return _addressed(root, [entry], lambda item: selected(item) and _pinned_member(root, int(room_id), item, gaps))

    if dated and tasks is None and str(room_id) == "1":  # tasks are read by their own indexes
        lower, upper = _dated_range(root, after, before, lower, upper)
    return _addressed(root, room_rows(root, room_id, lower=lower, upper=upper, gaps=gaps, only_tasks=tasks,
                                      stamp_matches=in_period if dated else None),
                      selected if tasks is not None or dated else None)


def recent_outbound_task_ids(root, room_id: int, *, row_limit: int, task_limit: int) -> list[str]:
    """The room chain’s bounded outbound root candidates, without display-only rows."""
    from ouroboros.presence_owner_contact import private_main_row
    from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES

    keys, _, admits, upper = room_keys(root, room_id, strict=True, include_origin_rows=False)
    entries = ds.probe_rows(root, 'chat', keys, before=upper,
                                        limit=row_limit, max_bytes=2 * 1024 * 1024)
    tasks = {}
    for entry in entries:
        row = entry.row
        task = row.get('task_id')
        if (isinstance(task, str) and task and row.get('direction') == 'out'
                and not row.get('parent_task_id') and not row.get('subagent_task_id')
                and row.get('root_task_id') in (None, '', task)
                and row.get('type') not in ROOM_FIXED_ROW_TYPES and not private_main_row(row)):
            try:
                if not admits(row):
                    continue
            except ValueError as exc:
                if exc.args != ('project_source_unknown',):
                    raise
                continue  # one unprovable task cannot authorize disclosure or hide its proved neighbours
            tasks[task] = None
            if len(tasks) == task_limit:
                break
    return list(tasks)


def _tail_sql() -> Dict[str, str]:
    """``reading_tail``'s statements by name (a check reads their plans). ``counts`` reads every room-index entry, never a
    body; ``newest`` walks coordinates newest first (no room reads by time); ``greatest``, ``greatest_null``, ``timed`` and
    ``timed_since`` walk ``dialogue_room_reading`` backwards, whose key holds ``place_arrivals.READING_TIME``/
    ``READING_ORDER`` and the coordinate; ``keys`` computes named rows' scalars from their bodies."""
    from ouroboros.place_arrivals import READING_ORDER, READING_TIME

    ranked = f"ORDER BY {READING_TIME} DESC, {READING_ORDER} DESC, seq DESC"
    keyed = f"SELECT seq, {READING_TIME} AS t, {READING_ORDER} AS o FROM dialogue"
    reading = f"{keyed} INDEXED BY dialogue_room_reading WHERE stream='chat'"
    return {
        "counts": ("SELECT json_group_array(json_array(chat_id, n)) FROM (SELECT chat_id, COUNT(*) AS n FROM dialogue "
                   "INDEXED BY dialogue_room WHERE stream='chat' AND seq<? GROUP BY chat_id)"),
        "newest": ("SELECT json_group_array(seq) FROM (SELECT seq FROM dialogue WHERE stream='chat' AND seq<? "
                   "AND (chat_id IS NULL OR chat_id>=0) ORDER BY seq DESC LIMIT ?)"),
        "greatest": ("SELECT json_group_array((SELECT seq FROM dialogue INDEXED BY dialogue_room_reading "
                     f"WHERE stream='chat' AND chat_id=+value AND seq<? {ranked} LIMIT 1)) FROM json_each(?)"),
        "greatest_null": ("SELECT seq FROM dialogue INDEXED BY dialogue_room_reading WHERE stream='chat' "
                          f"AND chat_id IS NULL AND seq<? {ranked} LIMIT 1"),
        "keys": (f"SELECT json_group_array(json_array(seq, t, o)) FROM ({keyed} WHERE stream='chat' "
                 "AND seq IN (SELECT value FROM json_each(?)))"),
        "timed": f"SELECT json_group_array(json_array(seq, t, o)) FROM ({reading} AND chat_id=? AND seq<? {ranked} LIMIT ?)",
        "timed_since": (f"SELECT json_group_array(json_array(seq, t, o)) FROM ({reading} AND chat_id=? AND seq<? "
                        f"AND {READING_TIME}>=? {ranked} LIMIT ?)"),
    }


def _scalars(text: Any) -> list:
    """``(time, order, coordinate)`` reading keys of a captured JSON list of ``[seq, time, order]``."""
    return [(time, order, int(seq)) for seq, time, order in json.loads(text or "[]")]


def reading_tail(root: Any, *, upper: int, want: int, skip: int = 0, coordinates: Optional[Dict[int, int]] = None,
                 ) -> Optional[Tuple[list, int]]:
    """``(rows, total)``: the last ``want`` rows of ``dialogue_provenance.in_reading_order`` over every chat row below
    ``upper`` outside A2A (an unfiltered ``chat_history`` page), oldest first, less their newest ``skip`` (an offset),
    and how many rows that order holds. A ``skip`` of at least ``min(want, total)`` leaves no row: ``([], total)``
    from the count alone. Otherwise ``None`` when a room that reads by time lies below ``upper`` and the store has not
    built ``dialogue_room_reading`` (a read never builds it), so the caller reads every row.

    That order is ``heapq.merge`` over one unsorted stream: untimed rows keep their append order, and a row of a timed
    room (``place_arrivals.import_rooms_in`` over the chats below ``upper``, as the whole read asks after its rows)
    stands right before the first untimed row whose reading key (``place_arrivals.reading_key``; a coordinate orders
    as the list position does) is greater. A page is a suffix of each side, chosen in ONE read transaction from
    returned scalar keys: the rows per chat (every entry of the room index is counted, no body read), the newest untimed rows
    with their reading scalars, each untimed chat's greatest key below them (a backward seek of the reading index),
    and each timed room's greatest keys at or above that greatest key's time (a timed row below it reads before every
    untimed row of the window). The newest untimed rows come from their rooms' own index entries (SQLite leaves a room
    once its next entry is older than the page; at worst it visits the untimed entries the count already does), so a run
    of timed rows behind them is not walked. Python fetches and decodes only the returned rows' bodies; SQL's ``keys``
    may evaluate body-derived fields, and the exact count visits every room-index entry. Times
    and orders compare as the host writes them (text and integers). ``coordinates`` receives each returned row's
    stored coordinate by its ``id``."""
    from ouroboros.place_arrivals import import_rooms_in

    sql = _tail_sql()
    with ds.transaction(root, write=False) as conn:
        chats = {chat: rows for chat, rows in json.loads(conn.execute(sql["counts"], (upper,)).fetchone()[0] or "[]")
                 if chat is None or chat >= 0}
        total = sum(chats.values())
        size, skip = min(int(want), total), max(0, int(skip))
        if size <= skip:
            return [], total  # the window lies wholly behind the offset: no row is ordered, fetched or decoded
        here = import_rooms_in(conn, chats)
        if here and conn.execute("SELECT 1 FROM sqlite_master WHERE type='index' "
                                 "AND name='dialogue_room_reading'").fetchone() is None:
            return None  # a read never builds it (``place_arrivals._dialogue_indexes``): the caller reads every row
        if here:
            page = _merged_page(conn, sql, chats, here, upper, size)
        else:
            page = sorted(json.loads(conn.execute(sql["newest"], (upper, size)).fetchone()[0]))
        page = page[:max(0, len(page) - skip)]
        # By coordinate: a page decodes at a time, its rows in the order they always did.
        pages = ds._pages_at(conn, "chat", sorted(page))
    rows = {record["seq"]: ds._row(record).row for record in ds._records(pages)}
    if coordinates is not None:
        coordinates.update((id(rows[seq]), seq) for seq in page)
    return [rows[seq] for seq in page], total


def _merged_page(conn: Any, sql: Dict[str, str], chats: Dict[Any, int], timed: set, upper: int, size: int) -> list:
    """The coordinates of the last ``size`` rows of the merge, oldest first (``reading_tail``), from scalars only."""
    others = [chat for chat in chats if chat not in timed]  # None: the rows stored without a chat id
    newest = heapq.nlargest(size, ds._probe_seqs(conn, "chat", [("chat_id", chat) for chat in others], before=upper,
                                                 limit=size, newest_first=True))
    untimed = sorted(_scalars(conn.execute(sql["keys"], (json.dumps(newest),)).fetchone()[0]),
                     key=lambda key: key[2], reverse=True)
    base = None
    if len(untimed) < sum(chats[chat] for chat in others):  # untimed rows lie below
        floor = untimed[-1][2]
        rooms = json.dumps(sorted(chat for chat in others if chat is not None))
        seqs = json.loads(conn.execute(sql["greatest"], (floor, rooms)).fetchone()[0])
        if None in others:
            seqs += [found[0] for found in conn.execute(sql["greatest_null"], (floor,))]
        base = max(_scalars(conn.execute(sql["keys"], (json.dumps([seq for seq in seqs if seq is not None]),)
                                         ).fetchone()[0]), default=None)
    candidates = []
    for chat in sorted(timed):  # a timed row keyed below ``base`` reads before every untimed row of the window
        captured = (conn.execute(sql["timed"], (chat, upper, size)) if base is None else
                    conn.execute(sql["timed_since"], (chat, upper, base[0], size)))
        candidates += _scalars(captured.fetchone()[0])
    greatest = sorted(candidates, reverse=True)[:size]
    reach = [base]  # the greatest untimed key at or below each window row, its older rows included
    for key in reversed(untimed):
        reach.append(key if reach[-1] is None or key > reach[-1] else reach[-1])
    reach.reverse()
    page, at, of = [], 0, 0
    while len(page) < size and (at < len(untimed) or of < len(greatest)):
        if of < len(greatest) and (at == len(untimed) or greatest[of] > reach[at]):
            page.append(greatest[of][2])
            of += 1
        else:
            page.append(untimed[at][2])
            at += 1
    return page[::-1]
