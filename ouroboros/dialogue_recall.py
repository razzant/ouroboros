"""``chat_history(words=…)``: words over the conversation, read only when the mind calls.

One read captures a frozen upper bound of the chat stream and the legacy reader's coverage (import and
invalid-interval gaps, a room's appearance gaps, the frozen consolidation cursor, the durable gap blocks:
``capture_coverage``). Its candidates are the rows of that capture the exact filters keep
(``memory.chat_history_filter``; A2A traffic never); each is re-checked by the one predicate
(``dialogue_words``) on its typed fields, an alternative inside one field.

Two paths recheck the same predicate. Sound word postings (``dialogue_word_index``) supply posting hits,
edited rows and rows not yet posted, intersected with the room's probes and opening rows when scoped.
A period and Main's chats are checked on stored columns first; the bodies left are fetched in short pages,
each judged before the next. Without usable postings or past ``RECHECK_BOUND``, the reader
scans the captured stream or the scoped room's indexed candidates, not a recent sample. The header names
which path answered; coverage gaps limit what either path can claim.

Order. Hits are ordered by recorded time (``ts`` parsed as ISO-8601), ties by stored sequence; a row
whose time cannot be read stands at the oldest end, by stored sequence. ``order`` is the caller's direction:
newest (default) or oldest first. No relevance order and no host choice of a row.

Each hit is resolved for its page only: the rooms that show it now (``room_membership.row_rooms`` over the
project registry, the rule every room reader uses), its acting seals there, its author as
``memory_read(rows=true)`` names it (the lineage epoch and the row's stream position), and a reader that
returns it (one of its showing rooms; a row no room shows is read by its identity, ``source_ref``).
``voice=owner`` selects the rows ``dialogue_provenance.owner_speech`` calls my human's words. On a living
form it matches only recorded independent entry; submitted data still appear under their own labels. On a
separate late quiz bubble it matches only a bound comment; general search keeps the displayed label and its
speaker (``quiz_input_facts`` checks the retained snapshot without importing the store). A row stamped by the API door
(``client_surface.channel == "api_command"``) says that its sender is not recorded; any other row claims
nothing about its route.

The snapshot binds the capture's upper bound, ``meta.chat_text_revision``, durable gap blocks and query.
Selection by room, visibility or owner speech also binds the final ordered row positions, so a late binding
or changed account classification cannot shift a continuation. Incomplete room selection returns proven
hits without a snapshot; a gap limited to labels of returned rows does not shift the selection.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import sqlite3
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ouroboros.dialogue_words import Field, WordQuery, excerpt, fields_of, match_fields, parse

log = logging.getLogger(__name__)

# The bound limits the number of candidate rows whose originals one call rechecks; past it the scan answers
# whole. On a real 974 MB stream, fetching and re-checking 17,620 candidates took 5.9 s on a warm cache (about
# 335 µs a candidate), without ordering and rendering; 50,000 candidates would cost about 17 s of that work,
# where a scan of that stream took about 40 s. Rows of the generated test store are twenty times smaller. A
# named limit, not built: on a store far larger than that one the hand-over point should follow the row count.
RECHECK_BOUND = 50_000
EXCERPT_CHARS = 240  # the shown part of one field around its first match; the row's reader holds it whole
ORDERS = ("newest", "oldest")
VOICES = ("owner",)
OWNER_ACCOUNTS_UNREAD = "owner accounts unreadable: no place row is labelled as my human's"
SPEAKER_WORDS = {"owner": "my human", "host": "host"}  # the mind's labels for those field speakers
_CHUNK = 500  # SQL variables one statement names
_BODIES = 200  # bodies one read takes (``dialogue_store.iter_probes``' page), judged before the next read
# What a period and Main's chats are checked on: columns stored before the body, which stays unread.
_FACTS = ("SELECT json_group_array(json_array(seq, ts, chat_id)) FROM dialogue WHERE stream='chat' "
          "AND seq IN (SELECT value FROM json_each(?))")
# The owner-facing sentence of ``chat_history``'s ``words`` (tools/control.py), beside the reader it describes.
WORDS_DESCRIPTION = (
    "Any item may match: word prefixes that must all occur, in any order, in one field of one row (its text, a card's "
    "question, an option, the comment); a quoted part is an exact word or phrase. My own records and notes with the "
    "words follow, by room. search instead finds a literal piece (an id, part of a word, text without spaces).")


def _room(room_id: Any) -> Optional[int]:
    text = str(room_id if room_id is not None else "").strip()
    if not text:
        return None
    if not text.lstrip("-").isdigit():
        raise ValueError(f"room_id {text!r} is not a room address: a room is its chat id as text (1 is Main), "
                         "as memory_read and my memory view print it")
    return int(text)


def check_arguments(words: Any, *, search: str = "", room_id: Any = "", voice: str = "", order: str = "",
                    filters: Optional[Mapping[str, str]] = None) -> Tuple[Optional[WordQuery], Optional[int]]:
    """``(query or None, room or None)`` for one ``chat_history`` call; ``ValueError`` fit for the caller.

    ``words`` and the legacy ``search`` (any non-empty text, whitespace included) exclude each other;
    ``room_id``, ``voice`` and ``order`` go with ``words`` only, so a call without ``words`` keeps the legacy
    reader's contract exactly. With ``words`` the exact ``filters`` are checked here too (a date that is not
    ISO-8601), before anything is read."""
    if words is None or words == []:
        if words == []:
            parse(words)  # the empty query's own message
        given = [f"{name}={value!r}" for name, value in (("room_id", room_id), ("voice", voice), ("order", order))
                 if str(value if value is not None else "").strip()]
        if given:
            raise ValueError(f"{', '.join(given)} {'apply' if len(given) > 1 else 'applies'} only with words=[…] "
                             "(beginnings of words, given in place of search); without words the latest rows of every "
                             "room and speaker are read (offset goes further back), narrowed by search, dates, transport "
                             "and actor")
        return None, None
    if str(search or ""):
        raise ValueError("words and search exclude each other: words=[…] matches word prefixes within one field, "
                         "search=\"…\" keeps the old substring filter; one call takes one of them")
    if str(voice or "") not in ("", *VOICES):
        raise ValueError(f"voice is {' or '.join(VOICES)} (omit it for every speaker); got {voice!r}")
    if str(order or "") not in ("", *ORDERS):
        raise ValueError(f"order is newest or oldest (default newest); got {order!r}")
    query, room = parse(words), _room(room_id)
    from ouroboros.memory import chat_history_filter

    chat_history_filter(filters or {}, "")
    return query, room


def refusal_problems(ctx: Any, refused: ValueError, words: Any, room_id: Any) -> List[str]:
    """``check_arguments``'s refusal for this caller, with the call that reads one room's rows without ``words``."""
    from ouroboros.tools.arg_feedback import repair_call_available

    problems = [str(refused)]
    if not words and repair_call_available(ctx, "memory_read"):
        try:
            room = _room(room_id)
        except ValueError as address:
            return [*problems, str(address)]
        if room is not None:
            problems.append(f"one room's rows without words: memory_read(room_id='{room}', rows=true), from the first "
                            "stored row on, with period={'from': …, 'to': …} for the dates")
    return problems


def capture_coverage(memory: Any, *, upper: int, imported: Mapping[str, Any], matched: int,
                     shown: Any = (), include_consolidation: bool = True) -> Dict[str, Any]:
    """The legacy reader's coverage of one capture below ``upper`` (``Memory.read_chat_generations`` and both
    paths of the words reader build it here): skipped intervals, import state, a room's appearance gaps, the
    frozen consolidation cursor and the durable gap blocks."""
    from ouroboros import chat_chain, dialogue_store as ds, dialogue_positions as dp

    gaps = [{"kind": "jsonl_malformed" if gap.kind == "invalid" else "jsonl_non_object",
             "path": str(ds.path(memory.drive_root)), "offset": gap.seq, "length": gap.length}
            for gap in dp.skipped_between(memory.drive_root, "chat", upper=upper)]
    if imported["pending"]:
        gaps.append({"kind": "history_importing", "detail": "Dialogue history is still importing"})
    if imported["mismatch"]:
        gaps.append({"kind": "history_import_failed", "detail": "A segment could not be imported"})
    if shown:
        from ouroboros.room_appearances import GAP_DETAILS

        details = {**GAP_DETAILS, **chat_chain.ROOM_RULE_GAPS}
        gaps.extend({"kind": kind, "detail": details[kind]} for kind in sorted(shown))
    coverage = {
        "generations": ([{"path": str(ds.path(memory.drive_root)), "first_line_sha256": "dialogue:chat",
                          "size": upper, "rows": matched}] if upper else []),
        "matched_rows": matched, "gaps": gaps, "capture_attempts": 1,
        "snapshot_changed_during_read": False, "snapshot_stable": bool(imported["imported"]),
        "reader": "chat_history(count, offset, search)",
    }
    if include_consolidation:
        consolidation, durable_gap_ids = consolidation_coverage(memory, imported=imported["imported"])
        gaps.extend(consolidation)
        coverage["durable_gap_ids"] = durable_gap_ids
    return coverage


def consolidation_coverage(memory: Any, *, imported: bool, strict: bool = False) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Non-indexed coverage; a negative proof bypasses lenient readers and their display cache."""
    from ouroboros import chat_chain
    from ouroboros.memory_nomination_receipts import MISSING_CURSOR, missing_cursor

    gaps = []
    blocks = memory.load_dialogue_blocks(strict=True) if strict else None
    if imported:
        meta = memory.load_dialogue_meta(strict=True) if strict else memory.load_dialogue_meta()
        if strict and missing_cursor(meta, has_blocks=bool(blocks)):
            gaps.append({"kind": "consolidation_cursor_missing", "detail": MISSING_CURSOR})
        elif chat_chain.generation_cursor(memory.drive_root, meta)[1]:
            gaps.append({"kind": "consolidation_cursor_generation_missing",
                         "detail": "The consolidation cursor names a generation that is no longer readable."})
    durable_gaps, durable_gap_ids = memory._durable_dialogue_gaps(blocks) if strict else _durable_gaps(memory)
    return gaps + durable_gaps, durable_gap_ids


# (path, file identity, gaps, ids) of the frozen ``memory/dialogue_blocks.json`` last derived; a process
# serves one data root, so one slot.
_DURABLE_GAPS: Optional[tuple] = None


def _durable_gaps(memory: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """``memory._durable_dialogue_gaps()`` of the frozen blocks (nothing writes them), derived again only when
    the file's identity moves; a file changed within the racy window of its read is not remembered
    (``utils.json_snapshot``'s rule). Callers get copies."""
    global _DURABLE_GAPS
    from ouroboros import utils

    started = time.time_ns()
    try:
        path = str((pathlib.Path(memory.drive_root) / "memory" / "dialogue_blocks.json").resolve())
        info = os.stat(path)
    except (OSError, RuntimeError):  # no file to identify (absent, a link to itself): the reader's own answer, unremembered
        return memory._durable_dialogue_gaps()
    held = _DURABLE_GAPS
    if held is None or held[:2] != (path, utils.file_identity(info)):
        held = (path, utils.file_identity(info), *memory._durable_dialogue_gaps())  # stat first, then read
        racy = max(info.st_mtime_ns, info.st_ctime_ns) >= started - utils._RACY_NS
        _DURABLE_GAPS = None if racy else held
    return [dict(gap) for gap in held[2]], list(held[3])


def time_key(row: Mapping[str, Any], seq: int) -> Tuple[int, float, int]:
    """The hit order: recorded time, then stored sequence; an unreadable time at the oldest end."""
    from ouroboros.memory import _history_timestamp  # the legacy reader's own parse of ``ts``

    try:
        return 1, _history_timestamp(row.get("ts")).timestamp(), int(seq)
    except (ValueError, TypeError):
        return 0, 0.0, int(seq)


def _text_revision(root: pathlib.Path) -> int:
    from ouroboros import dialogue_store as ds

    return int(ds.meta(root, "chat_text_revision") or 0)


def _scan(memory: Any, room: Optional[int], keep: Callable[[Dict[str, Any]], bool], *, resolver=None,
          query: Optional[WordQuery] = None, period=None) -> Dict[str, Any]:
    """Recheck a capture against the room rule and exact predicate; use bounded postings when they cover it."""
    from ouroboros import chat_chain, dialogue_store as ds
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id

    root = pathlib.Path(memory.drive_root)
    upper = ds.stream_end(root, "chat")
    imported = ds.range_coverage(root, "chat", upper=upper)
    shown: set = set()
    source, admits = ds.iter_rows(root, "chat", upper=upper), None

    def wanted(row: Dict[str, Any]) -> bool:
        return not is_a2a_chat_id(row.get("chat_id")) and keep(row) and (admits is None or admits(row))

    if room is not None:
        from heapq import merge

        if isinstance(resolver, _UnavailableWorkRooms):
            keys, admits = resolver.partial_scope(room)
            openings = {}  # no bindings to supply a founding row
        else:
            keys, openings, admits, _ = chat_chain.room_keys(root, room, upper=upper, gaps=shown,
                                                             strict=True, resolver=resolver)
        if query is not None:
            indexed = _posted(memory, query, wanted, period=period, scope=(keys, openings), upper=upper)
            if indexed is not None and not indexed.get("handover"):
                return {**indexed, "coverage": capture_coverage(
                    memory, upper=upper, imported=imported, matched=len(indexed["pairs"]), shown=shown)}
        source = merge(ds.iter_probes(root, "chat", keys, upper=upper), sorted(openings.values(), key=lambda r: r.seq),
                       key=lambda r: r.seq)
    pairs, previous = [], None
    for entry in source:
        if entry.seq != previous and wanted(entry.row):
            pairs.append((entry.seq, entry.row))
        previous = entry.seq
    coverage = capture_coverage(memory, upper=upper, imported=imported, matched=len(pairs), shown=shown)
    return {"pairs": pairs, "coverage": coverage,
            "path": "scan of every row" if room is None else f"scan of room {room}"}


def _posted(memory: Any, query: WordQuery, keep: Callable[[Dict[str, Any]], bool], *, period=None, scope=None,
            upper: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """The rows ``keep`` accepts among one capture's candidates. The room (its probes and opening rows) and the
    period narrow the candidates first; the bodies left are read in pages, each its own short read, judged before
    the next. ``None``: no sound postings here; ``{"handover": True}``: more candidates than ``RECHECK_BOUND``.
    In both cases the caller scans."""
    from ouroboros import dialogue_store as ds, dialogue_word_index as dwi

    root = pathlib.Path(memory.drive_root)
    upper = ds.stream_end(root, "chat") if upper is None else upper
    imported = ds.range_coverage(root, "chat", upper=upper) if scope is None else None
    keys, openings = scope if scope is not None else ((), ())
    main = ("chat_id", None) in keys  # only Main shows chat-less rows; its keys name all it shows, without openings
    with ds.transaction(root, write=False) as conn:
        found = dwi.candidates(conn, query, upper=upper, limit=RECHECK_BOUND)
        if scope is not None and not main and found and not found.more and found.seqs:
            matching_probes = ds._probe_seqs(conn, "chat", keys, before=upper, only=found.seqs)
            found = found._replace(seqs=[seq for seq in found.seqs if seq in matching_probes or seq in openings])
    if found is None:
        return None
    if found.more:  # collection stopped past the bound: the scan answers whole
        return {"handover": True}
    seqs = found.seqs
    if main or period is not None:
        seqs = _possible(root, seqs, period, keys if main else (), upper)
    pairs: List[Tuple[int, Dict[str, Any]]] = []
    for at in range(0, len(seqs), _BODIES):  # a page a read: never one transaction for the fetch, nor two pages held
        pairs += [(seq, entry.row) for seq, entry in ds.rows_at(root, "chat", seqs[at:at + _BODIES]).items()
                  if keep(entry.row)]
    coverage = (capture_coverage(memory, upper=upper, imported=imported, matched=len(pairs))
                if imported is not None else None)
    return {"pairs": pairs, "coverage": coverage,
            "path": f"postings ({found.posted} posted, {found.dirty} edited, {found.uncovered} not yet posted)"}


def _possible(root: pathlib.Path, seqs: List[int], period: Optional[Callable[[Any], bool]], keys: Any,
              upper: int) -> List[int]:
    """The candidates that the period and Main (its probe ``keys``; none for another reader) can hold by their stored
    time and chat; no body is read. Main's chats are compared here and only the other rows are probed, as in
    ``chat_chain._timed_probes``: a probe of every chat for every candidate costs their product."""
    from ouroboros import dialogue_store as ds

    def inside(stamp: Any) -> bool:
        try:
            return period is None or period(stamp)
        except Exception:  # undecided by its stamp: the row's own check decides (``chat_chain.dated_rows``)
            return True

    chats = {value for column, value in keys if column == "chat_id"}
    bridges = {value for column, value in keys if column == "telegram_inbound_chat"}
    others = [key for key in keys if key[0] not in ("chat_id", "telegram_inbound_chat")]
    possible: List[int] = []
    for at in range(0, len(seqs), _CHUNK):
        with ds.transaction(root, write=False) as conn:
            facts = conn.execute(_FACTS, (json.dumps(seqs[at:at + _CHUNK]),)).fetchone()[0]
        held = {seq: chat for seq, stamp, chat in json.loads(facts) if inside(stamp)}
        rest = {seq: chat for seq, chat in held.items() if keys and chat not in chats}
        if rest:
            probes = [("telegram_inbound_chat", chat) for chat in bridges.intersection(rest.values())] + others
            with ds.transaction(root, write=False) as conn:
                reached = ds._probe_seqs(conn, "chat", probes, before=upper, only=rest)
            held = {seq: chat for seq, chat in held.items() if seq not in rest or seq in reached}
        possible += sorted(held)
    return possible


def _snapshot(coverage: Mapping[str, Any], query: Mapping[str, Any],
              selected: Optional[List[Tuple[int, Dict[str, Any]]]]) -> str:
    """Bind the generation, v3 owner field rules, query and ordered hits for selection beyond the stream."""
    payload = {"schema_version": 3, "reader": "words", "query": dict(query),
               "generations": [{"name": pathlib.Path(str(row.get("path") or "")).name,
                                "first_line_sha256": str(row.get("first_line_sha256") or ""),
                                "size": int(row.get("size") or 0)}
                               for row in coverage.get("generations") or [] if isinstance(row, Mapping)],
               "durable_gap_ids": [str(value) for value in coverage.get("durable_gap_ids") or []]}
    if selected is not None:
        # Stream positions identify the chosen copies; the text revision binds in-place edits.
        digest = hashlib.sha256()
        for seq, _row in selected:
            digest.update(f"{seq}\n".encode("ascii"))
        payload["ordered_hits_sha256"] = digest.hexdigest()
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8", "surrogatepass")  # bind the original query, including surrogate delimiters
    return hashlib.sha256(encoded).hexdigest()


def field_speaker(field: Field, row: Mapping[str, Any], author: Mapping[str, Any]) -> str:
    """The mind's label for who wrote ``field``: the row's author, ``task <id>`` for the asking or closing work,
    ``my human`` on a card, or ``host`` (the door maps ``field.speaker`` to its own outward words)."""
    if field.speaker == "author":
        from ouroboros.owner_source import speech_label

        return speech_label(row) or str(author.get("label") or "author not recorded")
    if field.speaker == "asker":
        # The late bubble belongs to a new turn; only its bound answer names the asker.
        ask = row["late_answer"] if field.name == "pressed option" else row
        task = str(ask.get("task_id") or "").strip()
        return f"task {task}" if task else "the asking task"
    if field.speaker == "closer":
        quiz = row.get("quiz") if isinstance(row.get("quiz"), Mapping) else {}
        task = str(quiz.get("closed_by_task_id") or "")
        return f"task {task}" if task else "the closing task"
    return SPEAKER_WORDS.get(field.speaker, field.speaker)


def _seals(root: pathlib.Path, wanted: List[Tuple[int, str]]) -> Tuple[Dict[Tuple[int, str], str], str]:
    """``({(room, row_sha256): page id}, gap)`` from the chronicle index as it stands, read-only: no import,
    no catch-up, no lock. The gap names why no seal was read on this path; ``""`` when they were."""
    from ouroboros.chronicle_store import ChronicleStore

    store = ChronicleStore(root)
    if not store.log_path.exists():
        return {}, "chronicle not activated: no page seals any row yet"
    db = store._current()  # the lock-free read path; None when no current read-only index is at hand
    if db is None:
        return {}, ("page seals were not read on this path (no current read-only chronicle index here); "
                    "memory_read of the row's room shows them")
    found: Dict[Tuple[int, str], str] = {}
    try:
        by_room: Dict[int, List[str]] = {}
        for room, sha in wanted:
            by_room.setdefault(room, []).append(sha)
        for room, shas in by_room.items():
            for at in range(0, len(shas), _CHUNK):
                chunk = shas[at:at + _CHUNK]
                for page_id, ref in db.execute(
                        f"SELECT page_id, row_ref FROM page_rows WHERE room=? AND row_ref IN ({','.join('?' * len(chunk))})",
                        (str(room), *chunk)):
                    found[(room, str(ref))] = str(page_id)
    finally:
        db.close()
    return found, ""


def _room_reservations(root: pathlib.Path) -> dict:
    from ouroboros.projects_registry import list_reserved_projects

    return {str(row["id"]): row for row in list_reserved_projects(root, strict=True)}


def room_rule_sources(root: pathlib.Path):
    """Capture reservations and bindings independently; either can prove facts without the other."""
    from ouroboros.project_admission import ProjectAdmissionError
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.store import StoreError

    failures = []

    def capture(source, read):
        try:
            return read()
        except (OSError, ProjectAdmissionError, StoreError, ValueError) as exc:
            failures.append((source, type(exc).__name__))
            return None

    registry = capture("project reservations", lambda: _room_reservations(root))
    resolver = RoomResolver(root, strict=True, reserved=registry)
    bindings = capture("task bindings", lambda: resolver.bindings)
    if not failures:
        return resolver
    sources, errors = zip(*failures)
    return _UnavailableWorkRooms(root, registry, bindings, f"rooms_unreadable ({', '.join(errors)}): "
                                 f"{' and '.join(sources)} could not be read; only confirmed memberships are shown")


class _UnavailableWorkRooms:
    """A failed source is not a map of unbound work, and is not retried for each hit."""

    def __init__(self, root: pathlib.Path, reserved, bindings, gap: str):
        self.root, self.reserved, self._bindings, self.gap = root, reserved, bindings, gap

    def partial_scope(self, room):
        from ouroboros import chat_chain
        from ouroboros.room_membership import HistoryReservations, row_rooms

        projects = None if self.reserved is None else HistoryReservations(self.reserved.values()).chat_ids
        keys = (chat_chain.main_room_probes(self.root, projects)[0]["chat"] if room == 1 else
                [("chat_id", room), ("appearance", f"room:{room}")])

        def admits(row):
            # A matching probe alone establishes nothing. The source gap is already recorded.
            return room in row_rooms(chat_chain._row_chat_id(row), row, projects, self, on_unreadable=lambda _: None)

        return keys, admits

    @property
    def bindings(self):
        if self._bindings is not None:
            return self._bindings  # direct binding absence can confirm a recorded Main stamp
        from ouroboros.store import StoreError

        raise StoreError("Task bindings are unavailable")

    def __call__(self, task_id, *_lineage):
        if str(task_id or "").strip():
            from ouroboros.store import StoreError

            raise StoreError("Task placement requires both reservations and bindings")
        return 0


class Showing:
    """Read the canonical room rule and matching founding references for these rows only.

    A checked reservation and bindings capture is shared with scoped selection. An unavailable
    whole source stays unavailable for this read; a failed individual fact leaves the other proofs
    intact. A certified requested room stays certified. A storage address is never a substitute."""

    sources = ("project reservations", "task bindings", "task lineage", "founding references")

    def __init__(self, root: pathlib.Path, rows: List[Mapping[str, Any]], *, resolver=None, certified_room=None):
        self.gap = ""
        self._certified_room = certified_room
        self._known = self._project(root, rows, resolver=resolver) if rows else {}

    def _unreadable(self, exc: Exception, detail: str = "some room facts could not be read") -> None:
        if not self.gap:
            self.gap = (f"rooms_unreadable ({type(exc).__name__}): {detail}; "
                        "only confirmed memberships are shown")

    def _project(self, root: pathlib.Path, rows: List[Mapping[str, Any]], *, resolver=None) -> Dict[str, List[int]]:
        from ouroboros.chat_chain import source_row_id
        from ouroboros.dialogue_provenance import declared_author
        from ouroboros.memory_inventory import MembershipFacts, rooms_of_row
        from ouroboros.project_dialogue import _entry_source_identities
        resolver = resolver if resolver is not None else room_rule_sources(root)
        registry = resolver.reserved
        projects = (None if registry is None else
                    frozenset(int(row["chat_id"]) for row in registry.values() if row.get("chat_id")) - {0})
        if isinstance(resolver, _UnavailableWorkRooms):
            self.gap = resolver.gap
            bindings = {}
        else:
            bindings = resolver.bindings
        # Membership reads the original placement stamps. Only the founding identities are derived;
        # do not substitute a reduced inventory projection for the row the exact reader can see.
        metas = {source_row_id(dict(row)): {**row, "source_keys": () if declared_author(row) else _entry_source_identities(row)}
                 for row in rows}
        origins = self._origin_rooms(root, metas, projects, resolver, bindings)
        facts = MembershipFacts(projects, {}, origins, resolver)
        return {key: sorted(int(room) for room in rooms_of_row(meta, facts, on_unreadable=self._unreadable))
                for key, meta in metas.items()}

    def _origin_rooms(self, root, metas, projects, resolver, bindings):
        from ouroboros.project_dialogue import _source_ref_identity, physical_origin_refs
        from ouroboros.room_membership import read_room_fact

        keys = {tuple(key) for meta in metas.values() for key in meta.get("source_keys") or ()}
        if not keys or not projects:
            return {}
        exact, partial = [], []
        for binding in bindings.values():
            if not isinstance(binding, dict) or binding.get("source_projectable", True) is not True:
                continue
            ref = binding.get("source_ref")
            if isinstance(ref, dict) and _source_ref_identity(ref) in keys:
                chat = read_room_fact(resolver.opening_chat, binding, on_unreadable=self._unreadable)
                if chat in projects:
                    (exact if "row_sha256" in ref else partial).append((chat, binding))
        by_key: Dict[Tuple[Any, ...], set] = {}
        for group in (exact, partial):  # exact proofs need no legacy-room walk
            if not group:
                continue
            refs = read_room_fact(physical_origin_refs, root, [binding for _chat, binding in group],
                                  on_unreadable=self._unreadable)
            for (chat, _binding), ref in zip(group, refs or ()):
                if ref is None:
                    self._unreadable(ValueError(), "a matching founding reference could not be resolved")
                else:
                    by_key.setdefault(_source_ref_identity(ref), set()).add(chat)
        return {key: frozenset(chats) for key, chats in by_key.items()}

    def rooms(self, row: Mapping[str, Any]) -> List[int]:
        from ouroboros.chat_chain import source_row_id

        known = self._known.get(source_row_id(dict(row)), [])
        if self._certified_room is not None:
            return sorted({self._certified_room, *known})
        return known


def _first_copies(root: pathlib.Path, pairs: List[Tuple[int, Dict[str, Any]]]) -> Dict[int, int]:
    """Where the address of each row reopens: at the first stored copy of it, whose place says whose the row is. One
    read of scalars tells that nothing else is filed at these rooms and times, which is nearly every page."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import _slot_seqs, row_slot, source_row_id

    slots = {seq: row_slot(row) for seq, row in pairs}
    if not slots:
        return {}
    with ds.transaction(root, write=False) as conn:
        filed = _slot_seqs(conn, set(slots.values()), 0, max(slots) + 1)
    if len(filed) == len(set(slots.values())):
        return {seq: seq for seq in slots}
    first = {}
    for seq, row in pairs:
        own = source_row_id(row)
        first[seq] = next((entry.seq for entry in ds.rows_by_identity(root, *slots[seq]) if source_row_id(entry.row) == own), seq)
    return first


def _authors(root: pathlib.Path, pairs: List[Tuple[int, Dict[str, Any]]], lineage: Mapping[str, Any]
             ) -> Tuple[Dict[int, Dict[str, Any]], str]:
    """Each page row's author as ``memory_read(rows=true)`` names it: the lineage epoch with the row's stream
    position, looked up once for the page. A position that could not be read counts as one before the epoch, so the
    row's own task record says whose an outgoing row without lineage is, never its lack of fields; where no record
    names it either, its author is not established here, not "not recorded"."""
    from ouroboros import dialogue_positions as dp
    from ouroboros.chat_references import LINEAGE_UNREAD_AUTHOR
    from ouroboros.dialogue_provenance import named_by_place, row_author, warm_lineage

    gap, positions = "", {}
    if (lineage.get("lineage_epoch") or {}).get("pos", sys.maxsize) != sys.maxsize:  # an unread epoch: every row is before it
        try:
            first = _first_copies(root, [pair for pair in pairs if named_by_place(pair[1])])
            found = dp.ordinals_of(root, "chat", first.values())
            positions = {seq: found[copy].pos for seq, copy in first.items() if copy in found}
        except Exception as exc:
            gap = f"lineage_positions_unknown ({type(exc).__name__}): rows without lineage are named by their task's record"
    placed = [(row, positions.get(seq, -1)) for seq, row in pairs]
    warm_lineage(lineage, placed)  # those tasks in one read
    authors = {seq: row_author(row, pos=pos, **lineage) for (seq, _row), (row, pos) in zip(pairs, placed)}
    for seq, author in authors.items():
        if author.get("lineage") == "unrecorded" and seq not in positions:
            author["label"] = LINEAGE_UNREAD_AUTHOR
    return authors, gap


def label_authors(root: pathlib.Path, pairs: List[Tuple[int, Dict[str, Any]]]
                  ) -> Tuple[Dict[int, Dict[str, Any]], List[str]]:
    """The authors of the ``(seq, row)`` pairs handed in, named as ``search`` names its page rows (and
    ``memory_read(rows=true)`` names them): the places' owner accounts, the lineage epoch and each row's stream
    position. ``(authors by seq, notes)``; the notes say what could not be read."""
    lineage, note = _lineage(root)
    authors, gap = _authors(root, pairs, lineage)
    unread = [] if "owner_accounts" in lineage else [OWNER_ACCOUNTS_UNREAD]
    return authors, unread + [item for item in (note, gap) if item]


def _lineage(root: pathlib.Path) -> Tuple[Dict[str, Any], str]:
    """``row_author`` keywords as ``chronicle_import.row_lineage`` gives them (the places' owner accounts, the
    activation receipt's lineage epoch and the task lookup), the receipt read on the lock-free index path only:
    this reader never catches the chronicle index up. Where that epoch is not read, every row counts as one before
    it (``_authors``). ``(keywords, note)``."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_provenance import task_lineage_lookup

    keywords: Dict[str, Any] = {}
    try:
        from ouroboros.places import place_owner_accounts

        keywords["owner_accounts"] = place_owner_accounts(root)
    except Exception:
        log.debug("owner accounts unreadable for a words read", exc_info=True)
    store = ChronicleStore(root)
    if not store.log_path.exists():
        return keywords, ""
    db = store._current()
    if db is None:
        return {**keywords, "lineage_epoch": {"pos": sys.maxsize}, "lineage_lookup": task_lineage_lookup(root)}, (
            "lineage epoch not read on this path (no current read-only chronicle index): rows without lineage are "
            "named by their task's record")
    try:
        receipt = ChronicleStore._state(db, "activation") or {}
    finally:
        db.close()
    epoch = (receipt.get("metadata") or {}).get("lineage_epoch") if isinstance(receipt, dict) else None
    if isinstance(epoch, dict) and type(epoch.get("pos")) is int:
        keywords.update(lineage_epoch=epoch, lineage_lookup=task_lineage_lookup(root))
    return keywords, ""


def _reader(room: Optional[int], row: Mapping[str, Any], address: str) -> str:
    from ouroboros.chat_chain import context_address

    if room is None:  # no room shows it: its identity reads it
        return f"memory_read(source_ref={json.dumps(context_address(row), sort_keys=True)})"
    return f'memory_read(rows=true, room_id="{room}", from="{address}", to="{address}")'


_TOKEN = re.compile(r"[0-9a-f]{64}")
UNSTABLE_GAP = ("capture_unstable: the conversation changed during this read (an edited row); the count is what it "
                "saw; start again without snapshot or offset")
_REFUSALS = {
    "malformed": "CHAT_HISTORY_SNAPSHOT_INVALID: this snapshot was not issued by a words read; start again with "
                 "offset=0 and no snapshot.",
    "import_failed": "CHAT_HISTORY_SNAPSHOT_CHANGED: a history segment could not be imported; no mixed page was "
                     "returned; retry with offset=0 and no snapshot after the import is repaired.",
    "importing": "CHAT_HISTORY_SNAPSHOT_CHANGED: history import is incomplete; no mixed page was returned; "
                 "restart with offset=0 and no snapshot after it completes.",
    "unstable": "CHAT_HISTORY_SNAPSHOT_CHANGED: the conversation changed during this read; no mixed page was "
                "returned; restart with offset=0 and no snapshot.",
    "changed": "CHAT_HISTORY_SNAPSHOT_CHANGED: the query, the archive/live generations, an edited row or the hit order changed; "
               "no mixed page was returned; restart with offset=0 and no snapshot.",
    "rooms_unreadable": "CHAT_HISTORY_SNAPSHOT_CHANGED: room membership is incomplete; "
                        "no mixed page was returned; restart with offset=0 and no snapshot.",
}


def _refusal(kind: str) -> Dict[str, Any]:
    """A continuation this read cannot serve: ``malformed`` (no read issued it), ``unstable`` (an edit moved the
    capture under it), ``importing`` (history is still importing) or ``changed`` (another capture or query)."""
    return {"refused": _REFUSALS[kind], "refused_kind": kind}


def search(memory: Any, query: WordQuery, *, room: Optional[int], voice: str = "", order: str = "",
           count: int = 100, offset: int = 0, snapshot: str = "", filters: Mapping[str, str],
           visible_only: bool = False) -> Dict[str, Any]:
    """One page of a words read as data, for the two faces that print it (``words_history`` here, the door).

    Keys: ``refused`` (a snapshot sentence, else ``None``); ``hits`` (each: ``row``, ``seq``, ``sha256``,
    ``address`` (the 12-digit form), ``written_chat``, ``rooms`` (showing now), ``reader_room``, ``reader``,
    ``author``, ``reply_to``, ``reply_unresolved``, ``matched``, ``fields`` (each ``name``, ``text``,
    ``speaker`` (``author|asker|owner|closer|host``), ``label``), ``seals`` (``[(room, page)]``));
    ``total`` (exact, else ``None``) and ``observed``; ``offset``, ``more``; ``gaps``, ``notes``, ``seal_gap``;
    ``snapshot`` (this page's token, ``None`` when the capture did not stabilize) and ``unstable`` (why not:
    ``edit``, ``rooms_unreadable``, ``import`` or ``import_failed``); ``path``.
    ``visible_only`` (the neighbour door) keeps only rows a visible room shows now (a positive room id: Main, a
    Project, a place), resolved by the room rule before counting and paging; the mind's reads keep every row."""
    from ouroboros.chat_chain import ROOM_RULE_GAPS, format_address, row_address, source_row_id
    from ouroboros.dialogue_provenance import owner_speech, row_author
    from ouroboros.memory import chat_history_filter, chat_history_period, normalized_chat_history_query
    from ouroboros.room_appearances import GAP_DETAILS

    root = pathlib.Path(memory.drive_root)
    exact, period = chat_history_filter(filters, ""), chat_history_period(filters)
    notes: List[str] = []
    gaps_extra: List[str] = []
    lineage, lineage_note = _lineage(root)
    if lineage_note:
        notes.append(lineage_note)
    if "owner_accounts" not in lineage:  # no place row reads as my human's then; said, never guessed
        notes.append(OWNER_ACCOUNTS_UNREAD)
        if voice == "owner":
            gaps_extra.append("owner_accounts_unreadable: place rows of my human not confirmed")
    accounts = lineage.get("owner_accounts")
    requested = str(snapshot or "").strip().lower()
    if (snapshot and not requested) or (requested and not _TOKEN.fullmatch(requested)):
        return _refusal("malformed")  # all spaces is a token that names nothing, not an absent one
    revision = _text_revision(root)
    judged: Dict[int, List[str]] = {}

    def judge(row: Dict[str, Any]) -> bool:
        if not exact(row):
            return False
        if voice == "owner" and not owner_speech(row, row_author(row, owner_accounts=accounts)):
            return False  # a row selector; each field keeps its speaker
        fields = fields_of(row, owner_voice=voice == "owner")
        matched = match_fields(query, [field for field in fields if field.words])
        if matched:
            judged[id(row)] = matched
        return bool(matched)

    newest = order != "oldest"
    read = _posted(memory, query, judge, period=period) if room is None else None
    handover = (read or {}).get("handover")
    resolver = room_rule_sources(root) if room is not None else None
    scope_gap = resolver.gap if isinstance(resolver, _UnavailableWorkRooms) else ""
    if read is None or handover:
        read = _scan(memory, room, judge, resolver=resolver, query=query, period=period)
        if handover:
            read["path"] += f": more posting candidates than the re-check bound of {RECHECK_BOUND}"
    coverage = read["coverage"]
    seen, hits_all = set(), []
    for seq, row in sorted(read["pairs"], key=lambda pair: time_key(pair[1], pair[0]), reverse=newest):
        address = row_address(row)
        identity = (address["chat_id"], address["ts"], address["row_sha256"])
        if identity not in seen:  # one source row, whatever its fields or physical copies
            seen.add(identity)
            hits_all.append((seq, row))
    # The rooms of exactly the rows this read hands out (all hits for the door's admission, else the page).
    offset, count = max(0, int(offset)), max(1, int(count))
    showing = Showing(root, [row for _seq, row in (hits_all if visible_only else hits_all[offset:offset + count])],
                      resolver=resolver, certified_room=room)
    if visible_only:  # the hidden partition (0) and synthetic traffic are no room a person reads
        hits_all = [(seq, row) for seq, row in hits_all if any(chat > 0 for chat in showing.rooms(row))]
    moved = _text_revision(root) != revision
    gap_kinds = {str(gap.get("kind", "")) for gap in coverage.get("gaps") or []}
    failed = "history_import_failed" in gap_kinds
    scoped_gap = room is not None and bool(ROOM_RULE_GAPS.keys() & gap_kinds)
    appearance_gap = room is not None and bool(GAP_DETAILS.keys() & gap_kinds)
    # The door uses the showing projection to select hits unless a visible room already admits them.
    incomplete_room = bool(scope_gap or scoped_gap or appearance_gap or (
        visible_only and (room is None or room <= 0) and showing.gap))
    stable = bool(coverage.get("snapshot_stable")) and not moved and not incomplete_room
    normalized = {**normalized_chat_history_query(filters, ""), "words": list(query.items),
                  "room_id": "" if room is None else str(room), "voice": voice, "order": order or "newest",
                  "chat_text_revision": revision,
                  **({"visible_only": True} if visible_only else {})}
    selected = hits_all if room is not None or visible_only or voice == "owner" else None
    current = _snapshot(coverage, normalized, selected) if stable else None
    if requested and requested != current:
        return _refusal("changed" if stable else "unstable" if moved else "import_failed" if failed else
                        "rooms_unreadable" if incomplete_room else "importing")
    result: Dict[str, Any] = {"refused": None, "refused_kind": None, "path": read["path"],
                              "unstable": "edit" if moved else None if stable else "import_failed" if failed else
                              "rooms_unreadable" if incomplete_room else "import"}
    gaps = [f"{gap.get('kind') or 'unknown'}" + (f" ({gap['detail']})" if gap.get("detail") else "")
            for gap in coverage.get("gaps") or []] + gaps_extra
    if scope_gap or (showing.gap and not scoped_gap):
        gaps.append(scope_gap or showing.gap)
    if moved:  # an edit landed while this read ran: its count is what it saw, never exact
        gaps.append(UNSTABLE_GAP)
    page = hits_all[offset:offset + count]
    rooms_of = {seq: showing.rooms(row) for seq, row in page}
    authors, lineage_gap = _authors(root, page, lineage)
    if lineage_gap:
        notes.append(lineage_gap)
    wanted = [(chat, source_row_id(row)) for seq, row in page
              for chat in {*rooms_of[seq], *([room] if room is not None else [])}]
    seals, seal_gap = _seals(root, wanted) if page else ({}, "")
    hits = []
    for seq, row in page:
        address = format_address(row_address(row))
        written = row_address(row)["chat_id"]
        rooms = rooms_of[seq]
        reader_room = room if room is not None else (written if written in rooms else (rooms[0] if rooms else None))
        author = authors[seq]
        reply = row.get("reply_to") if isinstance(row.get("reply_to"), Mapping) else {}
        fields = fields_of(row)
        sha = source_row_id(row)
        hits.append({
            "row": row, "seq": seq, "sha256": sha, "address": address, "written_chat": written, "rooms": rooms,
            "reader_room": reader_room, "reader": _reader(reader_room, row, address), "author": author,
            "reply_to": str(reply.get("address") or ""), "reply_unresolved": bool(reply.get("unresolved")),
            "matched": judged.get(id(row), []),
            "fields": [{"name": field.name, "text": field.text, "speaker": field.speaker,
                        "label": field_speaker(field, row, author)} for field in fields],
            "seals": [(chat, seals[(chat, sha)]) for chat in sorted({*rooms, *([room] if room is not None else [])})
                      if (chat, sha) in seals]})
    result.update(hits=hits, total=None if gaps else len(hits_all), observed=len(hits_all), offset=offset,
                  more=max(0, len(hits_all) - offset - len(page)), gaps=gaps, notes=notes, seal_gap=seal_gap,
                  snapshot=current if stable else None)
    return result


def row_speaker(row: Mapping[str, Any], author: Mapping[str, Any]) -> str:
    """Who a history row is by (``author``: ``label_authors``' answer), a host row with its type, then the route,
    delivery and door the row records, each said once; speech in a call says that a program recognized it. One line for
    ``chat_history`` and the outward ``/api/recall``."""
    from ouroboros.dialogue_provenance import dialogue_provenance
    from ouroboros.owner_source import speech_label

    who = (spoken := speech_label(row)) or str(author.get("label") or "author not recorded")
    if not spoken and author.get("kind") == "host" and author.get("type"):  # before the route its label can end with
        who = f"host ({author['type']}){who.removeprefix('host')}"
    provenance = dialogue_provenance(row)
    return who + (f" [{provenance}]" if provenance and provenance not in who else "")


def room_label(row: Mapping[str, Any], chat: int, labels: Any) -> str:
    """The name of a room that shows ``row`` (``labels``: a ``RoomLabelResolver``): where the row was written, its own facts
    name the room too."""
    from ouroboros.chat_chain import _row_chat_id

    entry = {**row, "chat_id": chat} if chat == _row_chat_id(dict(row)) else {"chat_id": chat}
    return labels.label(entry, showing=True)


def row_signature(row: Mapping[str, Any], author: Mapping[str, Any], rooms: List[int], labels: Any) -> str:
    """``<address, with the row's time> · <rooms> · <who>``: the one heading of a history row, in every mode of ``chat_history``.
    ``rooms`` is where ``Showing`` shows the row now, ``labels`` a ``RoomLabelResolver``."""
    from ouroboros.chat_chain import format_address, row_address

    address = row_address(row)  # the row, never a copy: a copied projection loses the stored body its address names
    where = ", ".join(room_label(row, chat, labels) for chat in rooms) or "no confirmed room"
    if rooms and address["chat_id"] not in rooms:
        where += f" (written in chat {address['chat_id']})"
    when = " · time not recorded" if row.get("ts") in (None, "") else ""  # else the address says it, whole
    first = str(version.get("address") or "") if isinstance(version := row.get("version_of"), Mapping) else ""
    return f"{format_address(address)} · {where}{when} · {row_speaker(row, author)}" + (f" · later version of {first}" if first else "")


def signed_rows(root: pathlib.Path, pairs: List[Tuple[int, Dict[str, Any]]], matched_text: Mapping[int, str]
                ) -> Tuple[List[str], List[str]]:
    """The ``(seq, row)`` pairs of a whole page (``chat_history`` without ``words``): each under the heading a words
    read prints, its text beneath it and indented, so that no line quoted inside a text can pass for a row's heading.
    ``matched_text`` holds by ``id`` a row's text as the search already read it. ``(entries, notes)``: the notes say
    what could not be read about authors and rooms."""
    from ouroboros.dialogue_provenance import RoomLabelResolver, dialogue_text

    authors, notes = label_authors(root, pairs)
    showing, labels = Showing(root, [row for _seq, row in pairs]), RoomLabelResolver(root)
    rooms = {seq: showing.rooms(row) for seq, row in pairs}
    labels.warm({chat for chats in rooms.values() for chat in chats})
    entries = []
    for seq, row in pairs:
        text = matched_text.get(id(row))
        body = dialogue_text(row, root=root) if text is None else text
        entries.append(row_signature(row, authors[seq], rooms[seq], labels)
                       + ("\n  " + body.replace("\n", "\n  ") if body else ""))
    return entries, notes + ([showing.gap] if showing.gap else [])


def _line(hit: Mapping[str, Any], query: WordQuery, rooms: Any) -> str:
    from ouroboros.peer_letter_reply import locator

    head = row_signature(hit["row"], hit["author"], hit["rooms"], rooms) + " · matched " + ", ".join(hit["matched"])
    if hit["reply_to"]:
        head += f" · replies to {locator({}, hit['reply_to'])}" + (" (not resolved)" if hit["reply_unresolved"] else "")
    for chat, page in hit["seals"]:
        head += f' · sealed by page {page} in room {chat}: memory_read(node_id="{page}")'
    head += f" · read: {hit['reader']}"
    fields = hit["fields"]
    card = len(fields) > 1 or (fields and fields[0]["name"] != "text")
    shown = fields if card else [field for field in fields if field["name"] in hit["matched"]]
    return head + "".join(f"\n  {field['name']} ({field['label']}): {excerpt(query, field['text'], EXCERPT_CHARS)}"
                          for field in shown)


def words_history(memory: Any, query: WordQuery, *, ctx: Any = None, room: Optional[int], voice: str = "", order: str = "",
                  count: int = 100, offset: int = 0, snapshot: str = "", filters: Mapping[str, str]) -> str:
    """One page of rows whose typed fields satisfy ``query``, as text (``search`` rendered). The first page also says what
    I wrote myself with these words (``own_records``): outside the snapshot, and never in ``search``, whose other
    reader is the door for outside programs."""
    from ouroboros.dialogue_provenance import RoomLabelResolver
    from ouroboros.memory import chat_history_page_text, chat_history_read_error

    root = pathlib.Path(memory.drive_root)
    try:
        found = search(memory, query, room=room, voice=voice, order=order, count=count, offset=offset,
                       snapshot=snapshot, filters=filters)
    except Exception as exc:
        return chat_history_read_error(exc)
    if found["refused"]:
        return found["refused"]
    hits, gaps = found["hits"], found["gaps"]
    counted = f"total={found['total']}" if found["total"] is not None else f"observed={found['observed']}; total_unknown"
    header = (f"Words {json.dumps(list(query.items), ensure_ascii=False)} in "
              + ("every room" if room is None else f"room {room}")
              + (", my human's rows only" if voice == "owner" else "")
              + f", {'oldest' if order == 'oldest' else 'newest'} first: {counted}; "
              f"showing {len(hits)} from offset={found['offset']}; {found['more']} more.")
    if found["snapshot"]:
        header += f" Continue with offset={found['offset'] + len(hits)}, snapshot={found['snapshot']}."
    else:
        header += (" Snapshot unavailable because room membership is incomplete." if
                   found["unstable"] == "rooms_unreadable" else
                   " Snapshot unavailable because the capture did not stabilize.")
    if gaps:
        header += " Gaps: " + "; ".join(gaps) + "."
    if found["seal_gap"]:
        header += f" Seals: {found['seal_gap']}."
    for note in found["notes"]:
        header += f" Note: {note}."
    header += f" Read by {found['path']}."
    mine = ""
    if not offset and ctx is not None:
        from ouroboros.own_records import beside_messages

        try:
            said, mine = beside_messages(ctx, root, query, room=room, voice=voice, order=order, count=count, filters=filters)
        except (OSError, RuntimeError, sqlite3.Error, ValueError) as exc:  # the messages found stand without it
            said = f"My own records and notes: not read ({type(exc).__name__}), unknown here and not none"
        header += f" {said}."
    if hits:
        rooms = RoomLabelResolver(root)
        rooms.warm({chat for hit in hits for chat in hit["rooms"]})
        header += "\n\n" + "\n".join(_line(hit, query, rooms) for hit in hits)
    elif not found["observed"]:
        header += ("\n\n(no rows whose words match)" if found["total"] == 0 else
                   "\n\n(no matching rows in the readable part; absence is not established)")
    return chat_history_page_text(header + mine)
