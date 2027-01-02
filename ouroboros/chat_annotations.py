"""Routing receipt journal. A physical source address identifies the row on screen,
and a routing token identifies each act. The picker claims its card under the
same append lock as the writer and compactor.
"""
from __future__ import annotations

import io
import json
import logging
import os
import pathlib
import threading
import uuid
from collections import OrderedDict
from contextlib import suppress
from itertools import chain
from typing import Any, Dict, Optional

from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
from ouroboros.store import StoreError
from ouroboros.utils import iter_jsonl_objects, jsonl_append_lock_path, replace_atomic, utc_now_iso, write_bytes_atomic

log = logging.getLogger(__name__)

_ANNOTATIONS_NAME = "chat_annotations.jsonl"
# Receipt id for a routing act that belongs to NO owner message — the agent's
# own steer of a task it already routed for, or of one it was told about after
# its origin. The act still needs a durable token-bound receipt (the tool waits
# on one through ``routing_wait``, and silence there reports a landed delivery
# as unconfirmed), but it must annotate no owner message: the id is the act's
# routing token, so nothing in any chat joins to it. Chat-row membership is
# therefore the wrong retention test for these rows — compaction applies the
# chat-retention rule only to ids that address a real message, and bounds these
# by the newest-N cap below. Per-id dedupe cannot bound them: every steer mints
# a fresh token, so each act has an id of its own. The colon shape cannot
# collide with a client id: the browser mints ``msg-<epoch_ms>-<n>`` and non-web
# ingress ``host-<uuid5>``.
AGENT_RECEIPT_ID_PREFIX = "agent-steer:"
# Compaction keeps the 64 newest synthetic receipt IDs. This bounds their
# share of the journal, but does not guarantee coverage for every live waiter.
_RETAINED_AGENT_RECEIPTS = 64
_COMPACT_AT_BYTES = 800_000
_COMPACTION_NAME = "chat_annotations.compaction.json"
_UNKNOWN_GENERATION = object()


class _JournalFile:
    """What this process remembers about the journal it last read.

    ``rows`` are the records of whole lines the file held up to ``consumed`` bytes,
    with ``by_message`` naming each client id's indices among them; a torn last
    record (a writer that died between its bytes and its newline) stays unread,
    so the next read takes it whole instead of stepping over it. ``tail`` is the
    record of the bytes after the last newline when they already parse as one —
    the whole-file parser reads them, so a growing read must too — while those
    bytes stay unconsumed: the writer may not have finished. Our next append starts
    its own line after them (``_unterminated``); a foreign append can still join them,
    and this read then agrees with the whole-file parser about the joined line.
    ``complete_lines`` counts every consumed LF-terminated line, including skips.
    """

    __slots__ = ("dev", "ino", "size", "mtime_ns", "generation", "consumed", "rows", "tail", "by_message",
                 "complete_lines")

    def __init__(self, stat, generation, consumed, rows, tail, by_message, *, complete_lines):
        self.dev, self.ino, self.size, self.mtime_ns = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns
        self.generation = generation
        self.consumed, self.rows, self.tail, self.by_message = consumed, rows, tail, by_message
        self.complete_lines = complete_lines

    def same_file(self, stat, generation) -> bool:
        return (generation is not _UNKNOWN_GENERATION and self.generation == generation
                and (self.dev, self.ino) == (stat.st_dev, stat.st_ino))


_JOURNALS: "OrderedDict[str, _JournalFile]" = OrderedDict()
_JOURNAL_LIMIT = 8
_CACHE_LOCK = threading.RLock()  # the remembered journals are this process's shared state


def _after_fork_in_child() -> None:
    """A worker must not reuse a parent's cache or a lock held by a vanished thread."""
    global _CACHE_LOCK, _JOURNALS
    _CACHE_LOCK = threading.RLock()
    _JOURNALS = OrderedDict()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _compaction_checkpoint(path):
    """One small disposable hint, never a source of receipts."""
    try:
        with path.with_name(_COMPACTION_NAME).open("rb") as handle:
            raw = handle.read(256)
        stamp = json.loads(raw) if len(raw) < 256 else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return _UNKNOWN_GENERATION
    if (isinstance(stamp, list) and len(stamp) == 4
            and all(type(value) is int and value >= 0 for value in stamp[:3])
            and isinstance(stamp[3], str) and len(stamp[3]) == 32):
        return stamp
    return _UNKNOWN_GENERATION


def _checkpoint_generation(stamp, stat):
    if stamp is None:
        return None  # unstamped legacy file; replacements by this writer always have a checkpoint
    if stamp is _UNKNOWN_GENERATION or stamp[:2] != [stat.st_dev, stat.st_ino] or stamp[2] > stat.st_size:
        return _UNKNOWN_GENERATION
    return stamp[3]


def _write_compaction_checkpoint(drive_root, stat, generation) -> bool:
    try:
        data = json.dumps([stat.st_dev, stat.st_ino, stat.st_size, generation]).encode("ascii")
        write_bytes_atomic(pathlib.Path(drive_root) / "logs" / _COMPACTION_NAME, data, fsync=True)
    except OSError:
        log.debug("Cannot record routing journal compaction checkpoint", exc_info=True)
        return False
    return True


class _WholeLines:
    """The handle's lines: a newline-terminated one counts as consumed bytes; the
    bytes after the last newline are remembered as the tail, never consumed."""

    def __init__(self, handle):
        self._handle = handle
        self.consumed = 0
        self.count = 0
        self.tail = b""

    def __iter__(self):
        for raw in self._handle:
            if self.tail:  # a chunk-iterating handle: rejoin whatever lacked the newline
                raw, self.tail = self.tail + raw, b""
            if raw.endswith(b"\n"):
                self.consumed += len(raw)
                self.count += 1
                yield raw
            else:
                self.tail = raw


def _open_journal(path):
    """Open the journal for reading (the seam the read-cost checks watch)."""
    return open(path, "rb")


def _remember_journal(key: str, entry: _JournalFile) -> None:
    _JOURNALS[key] = entry
    _JOURNALS.move_to_end(key)
    while len(_JOURNALS) > _JOURNAL_LIMIT:
        _JOURNALS.popitem(last=False)


def _receipt_message_id(row) -> str:
    return str(row.get("client_message_id") or "")


def _message_index(rows, start=0):
    """Each client id's row indices from ``start``, in append order."""
    by_message = {}
    for index in range(start, len(rows)):
        message_id = _receipt_message_id(rows[index])
        if message_id:
            by_message.setdefault(message_id, []).append(index)
    return by_message


def _tail_record(path, raw: bytes):
    """The record of the bytes after the last newline, under the whole file's
    parse rules: a complete record without its newline is read, a torn one
    waits for the bytes that finish its line."""
    if not raw.strip():
        return None
    return next(iter_jsonl_objects(path, _handle=io.BytesIO(raw)), None)


def _journal_rows(path):
    """The journal's records, its unterminated tail and each client id's row
    indices: read whole once and then only as the file grows.

    The journal is append-only between compactions. The compactor publishes a
    generation for its replacement before the rename, so inode reuse alone
    cannot license an incremental read. An unmatched checkpoint never licenses
    reuse. A vanished file forgets its rows; a read that failed is never
    remembered as an empty journal.
    """
    key = str(path)
    with _CACHE_LOCK:
        try:
            stat = os.stat(path)
            remembered = _JOURNALS.get(key)
            if (remembered is not None and remembered.size == stat.st_size
                    and remembered.mtime_ns == stat.st_mtime_ns
                    and remembered.same_file(stat, _checkpoint_generation(_compaction_checkpoint(path), stat))):
                _JOURNALS.move_to_end(key)
                return remembered.rows, remembered.tail, remembered.by_message
            handle = _open_journal(path)
        except FileNotFoundError:
            _JOURNALS.pop(key, None)
            rows = list(iter_jsonl_objects(path))  # the retry may see a newly created file
            return rows, None, _message_index(rows)
        with handle:
            current = os.fstat(handle.fileno())
            generation = _checkpoint_generation(_compaction_checkpoint(path), current)
            start, complete_lines, rows, by_message = 0, 0, [], {}
            if (remembered is not None and remembered.same_file(current, generation)
                    and current.st_size > remembered.size):
                start, rows, by_message = remembered.consumed, remembered.rows, remembered.by_message
                complete_lines = remembered.complete_lines
                handle.seek(start)
            lines = _WholeLines(handle)
            new_rows = list(iter_jsonl_objects(path, _handle=lines))
            tail = _tail_record(path, lines.tail)
            base = len(rows)
            rows.extend(new_rows)  # the remembered list grows in place, so its indices stay stable
            for message_id, indices in _message_index(rows, base).items():
                by_message.setdefault(message_id, []).extend(indices)
            _remember_journal(key, _JournalFile(current, generation, start + lines.consumed,
                                                 rows, tail, by_message,
                                                 complete_lines=complete_lines + lines.count))
            return rows, tail, by_message


def _frozen(value):
    """A caller-safe copy of a record's nested data."""
    if isinstance(value, dict):
        return {key: _frozen(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_frozen(item) for item in value]
    return value


def _row_copy(row: dict) -> dict:
    """A caller's copy: the rows this process remembers stay its own."""
    return {key: _frozen(value) for key, value in row.items()}


def _latest_annotation_rows(rows, tail, *, by_token):
    """Reduce one ordered selection without copying its journal-owned records."""
    latest = {}
    records = chain(rows, (tail,)) if tail is not None else rows
    for row in records:
        message_id = _receipt_message_id(row)
        room = row.get("source_chat_id")
        if message_id and row.get("type") == "chat_annotation" and (room is None or type(room) is int):
            key = (room, message_id)
            if by_token:
                key += (str(row.get("routing_token") or ""),)
            address = row.get("source_row_address", "")
            if not isinstance(address, str):
                continue
            # ``source_row_address: ""`` is the host's stated "unplaced" (``explicit_source_fields``); an OMITTED key is
            # an older receipt. The two never share a key, so neither erases the other's act under one correlation key.
            key += (None if "source_row_address" in row and not address else address,)
            latest.pop(key, None)
            latest[key] = row
    return latest


def _index_snapshot(rows, tail, by_message, *, by_token=False, message_ids=None) -> dict:
    """Select, reduce and copy while the caller holds the cache lock."""
    records = rows
    if message_ids is not None:
        wanted = message_ids if isinstance(message_ids, (set, frozenset)) else set(message_ids)
        positions = sorted(index for message_id in wanted for index in by_message.get(message_id, ()))
        records = (rows[index] for index in positions)
        if tail is not None and _receipt_message_id(tail) not in wanted:
            tail = None
    return {key: _row_copy(row)
            for key, row in _latest_annotation_rows(records, tail, by_token=by_token).items()}


def _annotation_index(path: pathlib.Path, *, by_token=False, message_ids=None) -> dict:
    """Reduce only the requested messages, in the same order as a whole-journal read."""
    if message_ids is not None and not message_ids:
        return {}
    with _CACHE_LOCK:
        return _index_snapshot(*_journal_rows(path), by_token=by_token, message_ids=message_ids)


def _resolve_annotation_rooms(drive_root, index):
    from ouroboros.dialogue_store import annotation_rooms
    from ouroboros.store import StoreError
    try:
        legacy = annotation_rooms(drive_root, (key[1] for key in index if key[0] is None))
    except (OSError, StoreError):
        legacy = {}  # explicit room receipts remain readable while old rows cannot be placed
    resolved = {}
    for (room, message, *token), row in index.items():
        key = (legacy.get(message) if room is None else room, message, *token)
        resolved.pop(key, None)
        resolved[key] = row
    return resolved


def scoped_chat_annotations(drive_root: Any, *, by_token=False) -> dict:
    """Latest annotation for each source room and message. Old unscoped rows need one identifiable source."""
    return _compatible_annotations(pathlib.Path(drive_root) / "logs" / _ANNOTATIONS_NAME, by_token=by_token, scoped=True)


def receipt_source_room(ref, message, fallback):
    """A bound ingress row names a receipt's room even when the turn executes elsewhere."""
    from ouroboros.project_dialogue import owner_message_ref_is_valid

    return (ref["chat_id"] if message and owner_message_ref_is_valid(ref) and ref.get("row_sha256")
            and ref["client_message_id"] == message else fallback)


def routing_source_address(ref, room, message):
    """The physical source an act identifies, when its room and client correlation agree."""
    from ouroboros.chat_chain import format_address

    source_room = receipt_source_room(ref, message, None)
    return format_address(ref) if source_room is not None and source_room == room else ""


def explicit_source_fields(root, ref, room, message, fields, *, suppressed=False, selected=False, picker=False):
    """The placement a receipt states for an act that named an EXPLICIT owner source, else ``{}``.

    Explicit: a provided reference of any shape (a weak or malformed one included), the door's suppression of the origin
    (``suppressed``), or a source the act selected (``selected``). A positive resolution is reused: the row identity the
    host minted (``routing_source_address``), else the one canonical row an older reference names. What the host cannot
    verify is saved as ``source_row_address: ""``: the key's presence with an empty value is the stated outcome "no row
    wears this", so neither the live frame nor a reload places it by client id, and it is never read as an older receipt
    (an OMITTED key: one authoritative legacy match may place it later). An act that named no source, a picker (its
    addressless authority keeps its decisions) and a receipt already placed return ``{}``."""
    if picker or fields.get("source_row_address") or not message:
        return {}
    named = isinstance(ref, dict) and bool(ref) and not suppressed
    if not (named or suppressed or selected):
        return {}
    if named:
        if address := routing_source_address(ref, room, message):
            return {"source_row_address": address}
        from ouroboros.chat_chain import format_address, row_address
        from ouroboros.project_dialogue import owner_message_ref_is_valid, resolve_owner_message_source

        if (owner_message_ref_is_valid(ref) and not ref.get("row_sha256")
                and (ref["chat_id"], ref["client_message_id"]) == (room, message)):
            try:
                if row := resolve_owner_message_source(root, ref):
                    return {"source_row_address": format_address(row_address(row))}
            except Exception:  # an unreadable store verifies nothing: the stated outcome is unplaced, the act still lands
                log.debug("Explicit routing source not verifiable", exc_info=True)
    return {"source_row_address": ""}


class InferredPlacement(dict):
    """An older receipt (no ``source_row_address`` written with its act) placed by finding its client id among the
    dialogue's rows: those rows can move it without the journal (``history_paging._held_rows``). The type is the
    mark; the receipt reads and serializes as written, a stamped read's address included."""


def owner_row_receipt(role, client_message_id, annotations, chat_id=None, address=""):
    """The receipt an owner's row wears on a page, as its live frame painted it (#968), plus the row's ``detail``."""
    annotation = annotations.get((chat_id, client_message_id, address) if chat_id is not None else client_message_id)
    if role != "user" or not isinstance(annotation, dict):
        return None
    view = {key: annotation[key] for key in (*ROUTING_RECEIPT_FIELDS, "detail") if key in annotation}
    return InferredPlacement(view) if isinstance(annotation, InferredPlacement) else view


def _placed_annotations(root, *, by_token=False, message_ids=None, weak_readers=(), placement_gaps=None):
    index = _annotation_index(pathlib.Path(root) / "logs" / _ANNOTATIONS_NAME, by_token=by_token, message_ids=message_ids)
    return _place_annotation_index(root, index, weak_readers=weak_readers, placement_gaps=placement_gaps)


def _place_annotation_index(root, index, *, weak_readers=(), placement_gaps=None):
    """Place a copied index in one lookup, preserving append order and stated unplacement."""
    from ouroboros.dialogue_store import annotation_sources
    from ouroboros.store import StoreError

    weak = {key[1] for key in index if key[-1] == ""}  # omitted keys only: a stated-unplaced key is ``None``
    weak.update(weak_readers)
    try:
        legacy = annotation_sources(root, weak) if index and weak else {}
    except (OSError, StoreError) as exc:
        if placement_gaps is not None:
            placement_gaps.append({"kind": "annotation_placement_unavailable", "detail": type(exc).__name__})
        legacy = {}
    placed = {}
    for (room, message, *token, address), row in index.items():
        if address is None:
            address = ""  # stated unplaced: it stays in its own room, wearing no row
        elif not address:
            room, address = legacy.get((room, message)) or (room, "")
            stamp = address and row.get("action") == "steer_task" and row.get("status") == "read"
            row = InferredPlacement({**row, **({"source_row_address": address} if stamp else {})}) if address else row
        key = (room, message, address, *token)
        placed.pop(key, None)
        placed[key] = row
    return placed, legacy


def message_receipts(root, sources, *, placement_gaps=None):
    """Read each held message's acts. A room/id alone can read an exact act only for one identifiable row; an act
    that wears no address is not read by message/id alone (its issuing token still reads it)."""
    messages = [(room, str(message), extra[0] if extra else "") for room, message, *extra in sources if message]
    if not messages:
        return []
    placed, legacy = _placed_annotations(root, by_token=True, message_ids={msg for _, msg, _ in messages},
                                         weak_readers=[msg for _, msg, address in messages if not address],
                                         placement_gaps=placement_gaps)
    requested = set()
    for room, msg, address in messages:
        identity = (room, address) if address else legacy.get((room, msg), (room, ""))
        if identity and identity[0] is not None and identity[1]:
            requested.add((identity[0], msg, identity[1]))
    return [(key[1], row) for key, row in placed.items() if key[:3] in requested]


def addressed_chat_annotations(root, *, by_token=False, message_ids=None, placement_gaps=None):
    """Only receipts a physical owner row can wear. Append any legacy lookup failure to ``placement_gaps``."""
    placed, _ = _placed_annotations(root, by_token=by_token, message_ids=message_ids, placement_gaps=placement_gaps)
    return {key: row for key, row in placed.items() if key[2]}


def addressed_task_receipts(root, task_ids, *, by_token=False) -> dict:
    """Latest addressed receipts still naming one of ``task_ids`` as its ``target``.

    Select candidate message IDs from one journal snapshot, then reduce all
    their records before resolving placement and checking the final target.
    Chronicle coverage uses the latest receipt per source; the legacy owner
    words carrier keeps the latest receipt of each act with ``by_token=True``.
    """
    wanted = {str(task) for task in task_ids}
    if not wanted:
        return {}
    with _CACHE_LOCK:
        rows, tail, by_message = _journal_rows(pathlib.Path(root) / "logs" / _ANNOTATIONS_NAME)
        messages = {_receipt_message_id(row) for row in chain(rows, (tail,) if tail is not None else ())
                    if str(row.get("target") or "") in wanted} - {""}
        index = _index_snapshot(rows, tail, by_message, by_token=by_token, message_ids=messages)
    placed, _ = _place_annotation_index(root, index)
    return {key: row for key, row in placed.items() if key[2] and str(row.get("target") or "") in wanted}


def page_receipts(root, message_ids) -> dict:
    """The receipts a history page's named owner messages can wear (``addressed_chat_annotations``, nothing else of
    the journal); a journal that cannot be read answers none, so a page never fails on its receipts."""
    try:
        return addressed_chat_annotations(root, message_ids=message_ids)
    except Exception:
        log.debug("Routing receipts unreadable for a history page", exc_info=True)
        return {}


def _origin_message_id(ref):
    return str(ref.get("client_message_id") or "")


class HistoryPageReceipts:
    """One page's routing receipts; a newly encountered origin may extend the initial batch."""

    def __init__(self, root, chat_rows, origin_refs):
        from ouroboros.dialogue_provenance import declared_author

        self.root = root
        self.asked = {_origin_message_id(ref) for ref in origin_refs} - {""}
        self.asked.update(
            str(cmid) for row in chat_rows
            if row.get("role") != "system" and str(row.get("direction", "")).lower() == "in"
            and not declared_author(row) and (cmid := row.get("client_message_id")) not in (None, "")
        )
        self.rows = page_receipts(root, self.asked)

    def include_origin(self, message_id, origins, index):
        if message_id and message_id not in self.asked:
            extra = {_origin_message_id(row.get("ref") or {}) for row in origins[index:]} - self.asked - {""}
            self.asked = self.asked | extra  # keep the initial batch's filter intact
            self.rows.update(page_receipts(self.root, extra))


def placed_token_receipts(root, message_ids, token):
    """One act's saved facts per source, including a legacy fact that remains unplaced."""
    placed, _ = _placed_annotations(root, by_token=True, message_ids=message_ids)
    return {key[:3]: row for key, row in placed.items() if key[3] == token}


def latest_picker_annotation(root, message_id, token):
    """The room and the newest two acts on this picker's one physical source, in append order.

    The prior act can establish that a dispatch receipt belongs to this picker. An intervening act
    on the same source supersedes the picker even if the old dispatch's receipt arrives after it.
    """
    placed, _ = _placed_annotations(root, by_token=True, message_ids={message_id})
    acts, owners = {}, set()
    for (room, _, address, act), row in placed.items():
        pair = acts.setdefault((room, address), [])
        pair[:] = [row, *pair[:1]]
        if act == token:
            owners.add((room, address))
    if len(owners) == 1:
        source = owners.pop()
        newest, *prior = acts[source]
        return source[0], newest, prior[0] if prior else {}
    return None, next(iter(acts.values()))[0] if len(acts) == 1 else {}, {}


def _compatible_annotations(path, *, by_token=False, scoped=False, message_ids=None):
    index = _annotation_index(path, by_token=by_token, message_ids=message_ids)
    if scoped or len(index) != len({key[1:-1] for key in index}):
        index = _resolve_annotation_rooms(path.parent.parent, index)
    latest, rooms, addresses = {}, {}, {}
    for (room, message, *token, address), row in index.items():
        if scoped and room is None:
            continue
        key = (room, message, *token) if scoped else ((message, *token) if by_token else message)
        # A token-bound act can have an older roomless receipt from the same act.
        if room is not None or not by_token:
            rooms.setdefault(key, set()).add(room)
        if address:
            addresses.setdefault(key, set()).add(address)
        latest.pop(key, None)
        latest[key] = row
    return {key: row for key, row in latest.items()
            if len(rooms.get(key, ())) <= 1 and len(addresses.get(key, ())) <= 1}


def latest_chat_annotations(drive_root: Any) -> Dict[str, Dict[str, Any]]:
    """Latest presentation annotation per message; a torn tail is ignored."""
    path = pathlib.Path(drive_root) / "logs" / _ANNOTATIONS_NAME
    return _compatible_annotations(path)


def chat_annotation_receipt(drive_root: Any, client_message_id: str, routing_token: str, *,
                            source_chat_id: Optional[int] = None, source_row_address: Optional[str] = None) -> Dict[str, Any]:
    """The latest annotation written for one routing attempt, read BY TOKEN.

    A later act under the same owner message no longer hides an earlier act's
    receipt: the waiter that minted the token polls for its own outcome, and the
    UI projection stays latest-per-message (``latest_chat_annotations``).
    ``source_chat_id``: the reader knows the message's room too (one act quoting
    two rooms' messages), so it reads that room's row and no other. Every branch
    resolves only its one message, never the journal's other id-only receipts."""
    path = pathlib.Path(drive_root) / "logs" / _ANNOTATIONS_NAME
    message, token = str(client_message_id or ""), str(routing_token or "")
    if source_row_address is not None:
        return dict(placed_token_receipts(drive_root, {message}, token).get((source_chat_id, message, source_row_address)) or {})
    scoped = source_chat_id is not None
    row = _compatible_annotations(path, by_token=True, scoped=scoped, message_ids={message}).get(
        (int(source_chat_id), message, token) if scoped else (message, token))
    return dict(row) if row else {}


def _compact_annotations_locked(drive_root: Any, path: pathlib.Path) -> None:
    try:
        stat = path.stat()
    except OSError:
        return
    if stat.st_size < _COMPACT_AT_BYTES:
        return
    checkpoint = _compaction_checkpoint(path)
    generation = _checkpoint_generation(checkpoint, stat)
    if isinstance(generation, str) and stat.st_size < checkpoint[2] + _COMPACT_AT_BYTES:
        return  # the last writer already checked this generation at that size
    from ouroboros import dialogue_store as ds

    # Incomplete history cannot prove an annotation's source is absent. Leave the
    # sidecar intact until its retained-message decisions can be made truthfully;
    # over an unreadable line (a gap) no source is proven absent, but the newest
    # act per message still replaces the older ones.
    coverage = ds.range_coverage(drive_root, "chat")
    if not coverage["imported"]:
        return
    with _CACHE_LOCK:
        source_rows, tail, _ = _journal_rows(path)
        snapshot = _JOURNALS.get(str(path))
        if snapshot is None or (tail is None and snapshot.consumed < snapshot.size):
            return  # an untracked retry or unfinished record does not authorize replacement
        source_count = snapshot.complete_lines + int(tail is not None)
        index = _latest_annotation_rows(source_rows, tail, by_token=True)
    latest = {key[1]: row for key, row in index.items()}
    kept_receipts = set(sorted(
        (message_id for message_id in latest if message_id.startswith(AGENT_RECEIPT_ID_PREFIX)),
        key=lambda message_id: str(latest[message_id].get("ts") or ""),
    )[-_RETAINED_AGENT_RECEIPTS:])
    named = [message_id for message_id in latest if not message_id.startswith(AGENT_RECEIPT_ID_PREFIX)]
    retained_ids = set(named) if coverage["gaps"] else ds.carried_ids(drive_root, named)
    # Retained per (message, token): an older act's receipt under a message that
    # is still in the chat survives beside the message's newest act.
    rows = [
        row for (_room, message_id, _token, _address), row in index.items()
        if message_id in retained_ids or message_id in kept_receipts
    ]
    if len(rows) == source_count:
        # A no-op shares its baseline too, without re-encoding the journal.
        published = generation if isinstance(generation, str) else uuid.uuid4().hex
        if _write_compaction_checkpoint(drive_root, stat, published) and generation is None:
            with _CACHE_LOCK:
                # Adopt the first stamp only for the same snapshot of the unchanged file.
                if (_JOURNALS.get(str(path)) is snapshot and snapshot.same_file(stat, generation)
                        and (snapshot.size, snapshot.mtime_ns) == (stat.st_size, stat.st_mtime_ns)):
                    snapshot.generation = published
        return
    # Repack accepted JSON without changing escape-only values or the normal UTF-8 spelling.
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8", "backslashreplace")
    generation = uuid.uuid4().hex
    tmp = path.with_name(f".{path.name}.tmp.{generation}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o644)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        compacted = tmp.stat()
        # Publish before the rename: a reader of the old file sees a mismatch,
        # and a reader of the new one never depends on a second publication.
        if not _write_compaction_checkpoint(drive_root, compacted, generation):
            return
        replace_atomic(tmp, path)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
    with _CACHE_LOCK:
        _remember_journal(str(path), _JournalFile(compacted, generation, compacted.st_size,
                                                  rows, None, _message_index(rows),
                                                  complete_lines=len(rows)))


# One owner-routing receipt's fields (#968): its row below, its live frame (`send_routing_ack`) and its history
# replay state this one set; the destination part names the room and the works its words reached.
ROUTING_DESTINATION_FIELDS = ("project_id", "project_chat_id", "project_name", "target_task_ids", "target_titles")
ROUTING_RECEIPT_FIELDS = ("source_row_address", "action", "target", "target_label", "status", "routing_token", "cause", "options",
                          "attachment_manifest", "reasoning_effort", *ROUTING_DESTINATION_FIELDS)


def _settle_picker_claim(root, row, proof, retained_read):
    """Order a picker outcome after its own claim, under the append lock (#198).

    The row is written only while the exact claim (its one-time ``claim_id``, token, source, request and option) is
    the card's newest act, or is followed only by the derived act's receipt (``proof["dispatch_token"]``) with the
    same verdict. So a late outcome never overrides a later choice, an identical later claim of the same request and
    option included, and a receipt written before this claim is not its outcome. A promotion's admission is its
    verdict; once that record says it never started (``proof["settled"]``), its own ``unconfirmed`` line is answered too.
    A steer's receipt (``proof["target"]``) is the verdict and gives the closing its status; while the claim
    is still newest, a steer reopens only when its writer proves nothing was handed off (``proof["unsent"]``)."""
    room, newest, prior = latest_picker_annotation(root, row["client_message_id"], row["routing_token"])

    def exact(claim):
        return (claim.get("source_row_address") == row["source_row_address"]
                and claim.get("routing_token") == row["routing_token"] and claim.get("status") == "dispatch_pending"
                and claim.get("detail") == proof["detail"] and claim.get("reason") == proof["reason"]
                and claim.get("claim_id", "") == proof.get("claim_id", ""))

    if room != row.get("source_chat_id") or not row.get("source_row_address"):
        return False
    refusal, steer = row["status"] == "needs_manual_target", "target" in proof
    if exact(newest):
        return not steer or refusal and bool(proof.get("unsent"))
    if not exact(prior) or newest.get("routing_token") != proof["dispatch_token"]:
        return False
    status = newest.get("status")
    if not steer:
        return (status in {"rejected", "needs_manual_target"}) == refusal or (
            status == "unconfirmed" and bool(proof.get("settled")))
    if newest.get("action") != "steer_task" or newest.get("target") != proof["target"]:
        return False
    if refusal:
        return status in {"rejected", "needs_manual_target"}
    if status not in {"delivered", "read"}:
        return False
    row["status"] = status
    row.update({key: newest[key] for key in ROUTING_DESTINATION_FIELDS if key in newest})
    if status == "read" and retained_read is not None:
        retained_read.update(newest)
    return True


def _unterminated(fd) -> bool:
    """Whether the journal ends without a newline: a writer stopped between a record's bytes and its LF, a tail cut
    by a power loss, or a foreign append. The next record then starts its own line behind one LF, so it never joins
    those bytes into a line that parses as neither (both records would vanish for every reader, a picker's first
    claim #198 included); an empty or newline-terminated journal gets the record alone, byte for byte as before.
    Read on the append's own descriptor under the append lock, so no writer of ours moves the end in between."""
    size = os.fstat(fd).st_size
    if not size:
        return False
    os.lseek(fd, size - 1, os.SEEK_SET)
    return os.read(fd, 1) != b"\n"


def append_chat_annotation(
    drive_root: Any,
    client_message_id: str,
    *,
    action: str,
    target: str = "",
    target_label: str = "",
    project_id: str = "",
    project_chat_id: int = 0,
    status: str,
    routing_token: str = "",
    reason: str = "",
    detail: str = "",
    cause: str = "",
    options: Any = None,
    attachment_manifest: Any = None,
    require_latest_status: Any = None,
    require_latest_token: Any = None,
    require_latest_fields: Any = None,
    source_chat_id: Optional[int] = None,
    reasoning_effort: str = "", source_row_address: str = "",
    project_name: str = "", target_task_ids: Any = None, target_titles: Any = None,
    source_unplaced: bool = False,
    require_latest_absent: bool = False,
    retained_read: Optional[dict] = None,
    picker_claim: Optional[dict] = None,
    claim_id: str = "",
    refused_requests: Any = None,
) -> bool:
    """Append one compact UI annotation.

    Presentation-first with ONE named exception (#198): a routing refusal row
    (status=needs_manual_target) is also the picker's durable decision-card
    authority — its token+options validate the owner's click, and the
    dispatch_pending/closing rows carry the click's first-wins/idempotency
    facts. Routing STATE still lives in the supervisor receipts (task-result
    admission, mailbox); the sidecar only arbitrates the card.

    ``source_unplaced`` writes ``source_row_address: ""`` (``explicit_source_fields``) instead of leaving the key
    out: an empty ``source_row_address`` argument alone still means "no address stated" (an older receipt).

    ``require_latest_status`` (a set of status strings) turns the append into
    a compare-and-append under the annotations lock: the row is written only
    while the message's CURRENT latest status is in the set — the first-wins
    claim seam of the routing picker (#198). Absent/None keeps plain append.
    ``require_latest_fields`` (a mapping) adds that each named field of that latest row equals its value.

    A record its writer left without the final newline gets one LF before this
    record (``_unterminated``), inside the same lock and fsync.

    ``require_latest_absent`` requires an empty exact binding under the same lock. A late open
    mailbox receipt for the same accepted row and task cannot replace its settled unanswered fact.

    For an exact steer, an already saved read wins over a late delivery status of that same act.
    Return False without appending and pass the kept row out via ``retained_read`` so live publication can agree.
    A ``picker_claim`` writes a picker's outcome only in order after its exact claim (``_settle_picker_claim``);
    a steer's read supplies the status on the closing row and is also returned through ``retained_read``.
    ``claim_id`` is a picker claim row's one-time id, compared by its outcomes.
    ``refused_requests``: every New task press this card answered with a refusal (request, option, reason). None is
    dropped while the card keeps its token, since a copy of any may still arrive; private to the gateway, so no window
    or history reply carries them.
    """
    message_id = str(client_message_id or "").strip()
    if not message_id:
        return False
    row = {
        "ts": utc_now_iso(),
        "type": "chat_annotation",
        "client_message_id": message_id[:200],
        **({"source_chat_id": source_chat_id} if source_chat_id is not None else {}),
        **({"source_row_address": source_row_address} if source_row_address
           else {"source_row_address": ""} if source_unplaced else {}),
        "action": str(action or "")[:80],
        "target": str(target or "")[:200],
        "status": str(status or "")[:80],
    }
    if target_task_ids is not None:
        row.update(project_name=project_name, target_task_ids=list(target_task_ids), target_titles=list(target_titles or []))
    if str(target_label or ""):
        row["target_label"] = str(target_label)[:200]
    if project_id and project_chat_id:
        row.update(project_id=str(project_id), project_chat_id=int(project_chat_id))
    if str(routing_token or ""):
        row["routing_token"] = str(routing_token)[:128]
    if str(reason or ""):
        row["reason"] = str(reason)[:200]
    if str(detail or ""):
        row["detail"] = str(detail)[:1000]
    if str(claim_id or ""):
        row["claim_id"] = str(claim_id)[:64]
    if str(cause or ""):
        # Q3=A: the host-owned owner-facing sentence for a refused act; the
        # browser renders it verbatim on the receipt line (reason stays a code).
        row["cause"] = str(cause)[:200]
    if isinstance(options, list):
        row["options"] = [dict(item) for item in options[:100] if isinstance(item, dict)]
    if isinstance(refused_requests, list) and refused_requests:
        row["refused_requests"] = [dict(item) for item in refused_requests if isinstance(item, dict)]
    if isinstance(attachment_manifest, list):
        row["attachment_manifest"] = [
            dict(item) for item in attachment_manifest if isinstance(item, dict)
        ]
    if str(reasoning_effort or ""):
        row["reasoning_effort"] = str(reasoning_effort)[:16]
    path = pathlib.Path(drive_root) / "logs" / _ANNOTATIONS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = jsonl_append_lock_path(path)
    lock_fd = acquire_exclusive_file_lock(lock_path, timeout_sec=2.0, stale_sec=10.0, owner_aware_stale=True)
    if lock_fd is None:
        return False
    try:
        from ouroboros.unanswered_owner_mail import UNANSWERED

        if picker_claim is not None:
            if not _settle_picker_claim(drive_root, row, picker_claim, retained_read):
                return False
        elif (action == "steer_task" and status in {"delivered", "unconfirmed"} and source_chat_id is not None
                and source_row_address and row["target"] and (token := row.get("routing_token"))):
            message = row["client_message_id"]
            prior = _annotation_index(path, by_token=True, message_ids={message}).get(
                (source_chat_id, message, token, source_row_address))
            if (prior and prior.get("action") == action and prior.get("target") == row["target"]
                    and prior.get("status") == "read"):
                if retained_read is not None:
                    retained_read.update(prior)
                return False
        opening = bool(source_row_address and action == "mailbox_delivery" and status in {"delivered", "read", "unconfirmed"})
        requires_row = require_latest_status is not None or require_latest_token is not None or bool(require_latest_fields)
        if opening or require_latest_absent or requires_row:
            if source_row_address:
                latest = addressed_chat_annotations(drive_root, message_ids={message_id}).get(
                    (source_chat_id, message_id, source_row_address))
            else:  # the compare resolves this one message, as the addressed branch does
                scoped = source_chat_id is not None
                latest = _compatible_annotations(path, scoped=scoped, message_ids={message_id}).get(
                    (source_chat_id, message_id) if scoped else message_id)
            if latest is None:
                if requires_row and not require_latest_absent:
                    return False
            else:
                if require_latest_absent or (opening and latest.get("action") == action
                                             and latest.get("target") == row["target"] and latest.get("status") == UNANSWERED):
                    return False
                if require_latest_status is not None and latest.get("status", "") not in require_latest_status:
                    return False
                if require_latest_token is not None and latest.get("routing_token", "") not in require_latest_token:
                    return False
                if any(latest.get(key) != value for key, value in dict(require_latest_fields or {}).items()):
                    return False
        data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0), 0o644)
        try:
            view = memoryview(b"\n" + data if _unterminated(fd) else data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        from ouroboros.store import StoreBusy, StoreMigrating, acquisition_budget

        try:
            with acquisition_budget(0):  # only maintenance; the receipt and its comparison already ran
                _compact_annotations_locked(drive_root, path)
        except (StoreBusy, StoreMigrating):
            pass  # no new checkpoint: a later append retries when the dialogue is readable
        except (OSError, StoreError):
            # The append is durable. Maintenance can retry on a later append; its failure must not suppress the ACK.
            log.warning("Routing receipt saved; journal compaction deferred", exc_info=True)
        return True
    finally:
        release_exclusive_file_lock(lock_path, lock_fd)
