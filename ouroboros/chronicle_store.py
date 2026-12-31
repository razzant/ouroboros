"""Append-only derived memory (the chronicle) with a disposable indexed projection.

``memory/chronicle/records.jsonl`` is the sole authority. One line is one
transaction ``{"kind": "transaction", "schema": 1, "records": [...],
"scan_state": {...}}``, appended and fsynced under the short
``.publication.lock``. ``index.sqlite3`` is only a projection: deleting it
replays the journal into the same rows, sequences, page coverage and folds; a
torn or invalid transaction becomes an addressed ``gap`` record and its
neighbours stay intact. A reader takes the lock only to bring a stale index up
to date. The index also keeps the facts of the chat rows after the legacy
frontier (``tail_rows``), a projection of ``state/dialog.sqlite`` that
``memory_inventory`` fills and extends. ``scan_state`` merges by top-level key,
so one writer's frontier never erases another's.

A record is never rewritten. A ``page`` seals a SET of row refs of its room
(``page_rows``: chat ``row_sha256`` values and ``note:<id>``), once per level:
a page whose set intersects an already sealed set is refused
``already_sealed``; ``covers.stream_span[0]`` only orders pages. A ``part``
folds adjacent effective records of one lower level of its room (pages, legacy
sections or parts), each at most once (``folded``). A helper's page or part (the
Light writer's, or a delegated child's or nanny's signed with its focus) is
a draft that acts at once; the mind's ``decision`` accepts or rejects it. The same
``accepted=false`` withdraws its own or an accepted page or part: status ``rejected``
opens its rows and unfolds its members. A record folded into a part cannot be
withdrawn while that part acts (``already_folded``). Only the mind corrects, and a correction stands under the
original wherever the record is shown, signed and dated (``_interpret``); it never
replaces the record's words.

An ``account`` is the mind's own text over records of one room or many. It names
the exact versions of the records it is based on (``sources``: id, the revision the mind
read, the body's sha256, and a draft's status then); that relation is provenance, never
ownership: it seals no row, folds nothing, moves no room head, and the same source may
inform several accounts and still be folded locally. Whether an account stands in the
common view, and which named records it tells in their place, is a separate ``selection``
by the mind (the latest per account acts; ``shown`` false withdraws it). Both are
corrected like any record; neither is rewritten. What changed in a source since the
account was written is read at interpretation time (``_source_state``), never written
back into the account.

A ``telling`` is one text that stands in place of what it retells: rows of any rooms (``over.rooms``, sealed in
``page_rows`` beside the pages') and earlier records of any kind that tells (``over.tellings``, frozen as an
account's sources are and held in ``held_by``). A row and a record stand under one acting holder at a time: a
telling that names what another holds is refused ``already_sealed`` / ``already_held`` with the holders' ids, and
to take what is held one stands over its holder. ``cite`` names records read that keep their own place. The
mind's telling acts at once, and so does a helper's draft; a delegated helper's telling over a record that is
neither a legacy section nor its own draft is an offer (``metadata.candidate``) that takes nothing until a
``decision`` accepts it. ``accepted=false``
withdraws a telling: its rows open and what it held stands at the top again, while a record under an acting
telling can be corrected or withdrawn without it (the telling reads the change, ``_source_state``). ``holder_of``
reads the one holder of any record: ``held_by``, else ``folded``, else the selection precedence of ``told``.

Every precondition (``chronicle_rules.RecordRules``) is checked inside the same publication lock, and a refusal
is a typed ``PublishResult`` (not an exception) carrying the current revision
or room head and the conflicting ids, never their text. The room head is the
newest sequence of the records that change what a room's story says; marks and
the activation receipt do not move it. The store reads no chat rows: quotes
are verified by an injected resolver before the lock is taken.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sqlite3
import uuid
from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from operator import itemgetter
from typing import Any, Callable, Dict, Hashable, Iterable, List, Mapping, Optional, Tuple

from ouroboros import store, store_timing
from ouroboros.chronicle_heads import (HEAD_PAGE_SQL, HEADS_AVAILABLE, HEADS_SCHEMA, TAIL_RESET, HeadPage, derive,
                                      heads_enabled, page_keys, store_heads)
from ouroboros.chronicle_pages import FactPage, TAIL_PAGE_SQL, coordinate_pages, read_seals, seal_pairs
from ouroboros.chronicle_quotes import QuoteResolver, quote_refusal
from ouroboros.chronicle_records import (ACTING_PAGES as _ACTING_PAGES, PAGE_VIEW_AVAILABLE, PAGE_VIEW_RESET,
                                        PAGE_VIEW_SCHEMA, RECORD_PAGE_SQL as _RECORD_PAGE_SQL, RECORD_PAGE_VIEW_SQL,
                                        acting_page_text, backfill_page_views, decode_record_page as _decode_record_page,
                                        store_page_view)
from ouroboros.chronicle_rules import (AUTHOR_KINDS, CORRECTABLE, DELEGATED_FOCUS_ROLES,  # noqa: F401  (the store's import surface)
                                       DRAFTABLE, HEAD_KINDS, KINDS, LATE_REVIEW_OPERATION, ChronicleBusy, ChronicleWriteUnconfirmed, PublishResult,
                                       RecordRules, index_json as _json, is_late_review_mark, journal_record, mapping, offers, refuse, seal_rooms)
from ouroboros.context_timing import counted, timed
from ouroboros.platform_layer import (acquire_exclusive_file_lock, kernel_file_locks_enforced,
                                      release_exclusive_file_lock)
from ouroboros.utils import append_jsonl, assert_test_data_path, utc_now_iso

SCHEMA_VERSION = 5
# What a story reader lists by default. A telling is listed where it is asked for by kind, as the view asks.
STORY_KINDS = ("page", "part", "note", "legacy", "gap", "account")
_SOURCE_FIELDS = ("id", "kind", "room_id", "revision", "sha256")  # what an account freezes of each source
_NO_BLOCK = float("inf")

# A shape change bumps SCHEMA_VERSION; an additive index only changes the plan of a compatible query.
_SCHEMA = """
    CREATE TABLE IF NOT EXISTS records (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
        id TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
        room TEXT NOT NULL, target TEXT NOT NULL, body TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS room_records ON records(room, kind, sequence);
    CREATE INDEX IF NOT EXISTS target_records ON records(target, sequence);
    CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS active_marks (
        id TEXT PRIMARY KEY, room TEXT NOT NULL, scope TEXT NOT NULL,
        sequence INTEGER NOT NULL, body TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS room_marks ON active_marks(room, sequence);
    CREATE INDEX IF NOT EXISTS global_marks ON active_marks(scope, sequence);
    CREATE TABLE IF NOT EXISTS page_rows (
        room TEXT NOT NULL, page_id TEXT NOT NULL, row_ref TEXT NOT NULL, UNIQUE(room, row_ref));
    CREATE INDEX IF NOT EXISTS page_rows_page ON page_rows(page_id);
    CREATE TABLE IF NOT EXISTS folded (member_id TEXT PRIMARY KEY, part_id TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS folded_part ON folded(part_id);
    CREATE TABLE IF NOT EXISTS tail_rows (pos INTEGER PRIMARY KEY, seq INTEGER NOT NULL, row_sha256 TEXT NOT NULL,
                                          legacy TEXT, meta TEXT NOT NULL, terminal TEXT);
    CREATE TABLE IF NOT EXISTS told (record TEXT NOT NULL, account TEXT NOT NULL, sequence INTEGER NOT NULL,
                                     PRIMARY KEY (record, account));
    CREATE INDEX IF NOT EXISTS told_account ON told(account);
    CREATE TABLE IF NOT EXISTS held_by (member_id TEXT PRIMARY KEY, holder_id TEXT NOT NULL);
    CREATE INDEX IF NOT EXISTS held_by_holder ON held_by(holder_id);
""" + PAGE_VIEW_SCHEMA + HEADS_SCHEMA
_RESET = ("; ".join(TAIL_RESET) + "; DELETE FROM records; DELETE FROM state; DELETE FROM active_marks; "
          "DELETE FROM page_rows; DELETE FROM folded; DELETE FROM told; DELETE FROM held_by; "
          f"DELETE FROM sqlite_sequence WHERE name='records'; PRAGMA user_version={SCHEMA_VERSION};")


def body_sha256(record: Mapping[str, Any]) -> str:
    """The sha256 of a record's canonical body (``_json`` of the journal record, without its sequence)."""
    body = {key: value for key, value in record.items() if key != "sequence"}
    return hashlib.sha256(_json(body).encode("utf-8")).hexdigest()


def source_time_span(timestamps: Iterable[Any], *, incomplete: bool = False) -> Dict[str, Any]:
    """Known source bounds, never publication time or proof of continuous coverage."""
    from ouroboros.deadline_utils import parse_deadline_ts

    parsed = [parse_deadline_ts(value) for value in timestamps]
    known = [value for value in parsed if value is not None]
    return {"start": min(known).isoformat() if known else None,
            "end": max(known).isoformat() if known else None,
            "incomplete": bool(incomplete or not known or len(known) != len(parsed))}


# The one sentence a delegated child's or nanny's role line adds about the chronicle: a helper is not
# the integrating mind, so tools/chronicle.py signs its page or part as a draft and the mind decides.
CHILD_DRAFT_RIGHT = ("You may also publish chronicle pages and parts as drafts in your own name; the integrating "
                     "mind accepts or rejects them.")


def draft_signer(author: Any) -> str:
    """Who signed a helper's draft page or part, as the view and ``memory_read`` name it.

    A delegated child or nanny drafts under the focus the host signed (``child, task
    <id>``); a helper author without a focus is the Light writer (``Light``).
    """
    author = author if isinstance(author, dict) else {}
    focus = author.get("focus") if isinstance(author.get("focus"), dict) else {}
    role = str(focus.get("role") or "").strip()
    if not role:
        return "Light"
    task = str(author.get("task_id") or focus.get("task_id") or "").strip()
    return f"{role}, task {task}" if task else role


def correction_line(fix: Mapping[str, Any]) -> str:
    """The signature a correction stands under, beside its original: ``[correction <id> by mind (<focus>), <date>]``.

    Only the mind corrects, so the focus (``draft_signer``'s words) and the publication date
    say who and when; the same line wherever the record is shown.
    """
    return f"[correction {fix.get('id')} by mind ({draft_signer(fix.get('author'))}), {str(fix.get('ts') or '')[:10] or 'date not recorded'}]"


def verify_quotes(quotes: Any, resolver: Optional[QuoteResolver]) -> Optional[PublishResult]:
    """Each quote is the words of the row at its address, spoken by the named class (``chronicle_quotes``): a
    typed refusal, or None. ``resolver`` reads chat rows, so it runs before the publication lock is taken."""
    refusal = quote_refusal(quotes, resolver)
    return None if refusal is None else refuse(*refusal)


class _IndexLookups:
    """Every read the readers and the interpretation make, answered by the index itself (a
    publisher's open transaction included): one statement per answer, the SQL in one place."""
    __slots__ = ("db",)

    def __init__(self, db):
        self.db = db

    def get(self, record_id):
        row = self.db.execute("SELECT sequence,body FROM records WHERE id=?", (str(record_id),)).fetchone()
        return {**json.loads(row[1]), "sequence": row[0]} if row else None

    def targeting(self, record_id, kinds, after=0, limit=-1):
        """``(sequence, body)`` of the records of ``kinds`` aimed at a record after ``after`` (at most ``limit``), in order."""
        return [(seq, json.loads(body)) for seq, body in self.db.execute(
            "SELECT sequence,body FROM records WHERE target=? AND kind IN (%s) AND sequence>? ORDER BY sequence LIMIT ?"
            % ",".join("?" * len(kinds)), (str(record_id), *kinds, int(after), int(limit)))]

    def part_of(self, record_id):
        row = self.db.execute("SELECT part_id FROM folded WHERE member_id=?", (str(record_id),)).fetchone()
        return row[0] if row else None

    def under(self, record_id):
        """``(the part that folds a record, the telling that holds it)``; None where none does."""
        return tuple(self.db.execute("SELECT (SELECT part_id FROM folded WHERE member_id=?1), "
                                     "(SELECT holder_id FROM held_by WHERE member_id=?1)", (str(record_id),)).fetchone())

    def tellers(self, record_id):
        """``(account, selection sequence)`` of each acting shown selection that names a record (``told``), oldest first."""
        return self.db.execute("SELECT account,sequence FROM told WHERE record=? ORDER BY sequence",
                               (str(record_id),)).fetchall()

    def helper_tellings(self):
        """``[sequence, room, id, ts, metadata.candidate]`` of the tellings a helper signed, in order; no body read whole."""
        return sorted(json.loads(self.db.execute(_HELPER_TELLINGS).fetchone()[0] or "[]"))

    def rows(self, room=None, kinds=(), after=0, limit=-1, author_kind=None, unfolded=False):
        """``(sequence, stored body)`` of at most ``limit`` records after ``after`` (one room's, of ``kinds``, of one
        author kind, none a part folds), in order."""
        where, args = ["sequence > ?"], [int(after)]
        for clause, value in (("room=?", room), ("json_extract(body,'$.author.kind')=?", author_kind)):
            if value is not None:
                where.append(clause)
                args.append(str(value))
        if kinds:
            where.append("kind IN (%s)" % ",".join("?" * len(kinds)))
            args.extend(kinds)
        if unfolded:
            where.append("id NOT IN (SELECT member_id FROM folded)")
        return self.db.execute("SELECT sequence,body FROM records WHERE " + " AND ".join(where)
                               + " ORDER BY sequence LIMIT ?", [*args, int(limit)]).fetchall()

    def sealed(self, room):
        return {ref for (ref,) in self.db.execute("SELECT row_ref FROM page_rows WHERE room=?", (str(room),))}

    def marks(self, room=None, include_global=True):
        """Stored bodies of the acting marks (one room's and, with ``include_global``, the global ones), in order."""
        if room is None:
            return [body for (body,) in self.db.execute("SELECT body FROM active_marks ORDER BY sequence")]
        query = "SELECT body FROM active_marks WHERE room=?" + (" OR scope='global'" if include_global else "")
        return [body for (body,) in self.db.execute(query + " ORDER BY sequence", (str(room),))]

    def state(self, key, default=None):
        return ChronicleStore._state(self.db, key, default)

    def head(self, room):
        return self.db.execute("SELECT COALESCE(MAX(sequence),0) FROM records WHERE room=? AND kind IN (%s)"
                               % ",".join("?" * len(HEAD_KINDS)), (str(room), *HEAD_KINDS)).fetchone()[0]

    def acting_pages(self, room=None):
        """``[sequence, room, id, author kind, ts, covered end]`` of the acting pages (one room's), in order."""
        return sorted(json.loads(acting_page_text(self.db, room) or "[]"))

    def acting_parts(self):
        """``[id, author kind, metadata.candidate]`` of the parts that fold their members."""
        return json.loads(self.db.execute(_ACTING_PARTS).fetchone()[0] or "[]")

    def members_of(self, record_id):
        """The ids a part names (its ``covers.member_ids``) or a telling does (its ``over.tellings``), read without
        its body; none for any other record."""
        row = self.db.execute("SELECT json_extract(body,'$.covers.member_ids'), json_extract(body,'$.over.tellings') "
                              "FROM records WHERE id=? AND kind IN ('part','telling')", (str(record_id),)).fetchone()
        return _member_ids(*map(json.loads, (row[0] or "[]", row[1] or "[]"))) if row else []


_TERMINAL = "terminal IS NOT NULL"
_TAIL_TERMINAL_INDEX = f"CREATE INDEX IF NOT EXISTS tail_terminal ON tail_rows(pos) WHERE {_TERMINAL}"
_TAIL_PAGE = 2_000  # I/O size, not a bound on the rows read
# The parts that fold (``folded``) act unless ``_status`` names them a candidate. No body is read whole.
_ACTING_PARTS = ("SELECT json_group_array(json_array(id,json_extract(body,'$.author.kind'),"
                 "json_extract(body,'$.metadata.candidate'))) FROM records WHERE id IN (SELECT part_id FROM folded)")
# The tellings a helper signed: a draft that acts at once, or an offer (``metadata.candidate``). No body is read whole.
_HELPER_TELLINGS = ("SELECT json_group_array(json_array(sequence,room,id,json_extract(body,'$.ts'),"
                    "json_extract(body,'$.metadata.candidate'))) FROM records "
                    "WHERE kind='telling' AND json_extract(body,'$.author.kind')='helper'")
# A chunk of tail rows in ONE statement (one step), as a page is read: [pos, seq, sha, legacy text, meta text, terminal].
_TAIL_INSERT = ("INSERT OR IGNORE INTO tail_rows SELECT json_extract(value,'$[0]'), json_extract(value,'$[1]'), "
                "json_extract(value,'$[2]'), json_extract(value,'$[3]'), json_extract(value,'$[4]'), "
                "json_extract(value,'$[5]') FROM json_each(?)")
_RECORD_PAGE = 2_000  # aggregate bytes a page at a time by sequence, one step per page (I/O size, not a limit)
_STATE_SQL = f"SELECT json_group_array(json_array(key,value)), {PAGE_VIEW_AVAILABLE}, {HEADS_AVAILABLE}{{tail_version}} FROM state"
_TAIL_VERSION_SQL = ", max(CASE WHEN key='tail' THEN json_extract(value,'$.source.meta') END)"
_SNAPSHOT_SQL = ("SELECT json_group_array(json_array(member_id,part_id)) FROM folded",
                 "SELECT json_group_array(json_array(sequence,room,scope,body)) FROM active_marks",
                 _ACTING_PAGES, _ACTING_PARTS,
                 "SELECT json_group_array(json_array(member_id,holder_id)) FROM held_by", _HELPER_TELLINGS)
_TAIL_SCOPES = {"all": False, "terminal": True, "none": None}  # a view's tail: every row, terminal rows only, none


def _member_ids(folded: Any, held: Any) -> List[str]:
    """The ids a part's ``covers.member_ids`` and a telling's ``over.tellings`` name, in their own order."""
    return [str(member) for member in folded or ()] + [str(ref["id"]) for ref in held or ()]


def _tail_rows(db, terminal_only: bool, after_pos=None, heads=()) -> List[FactPage]:
    """The stored tail facts captured in one step per page, with the empty page marking the end; with ``heads``
    (``chronicle_heads.page_keys``) every row and each ordinary row's matching head (``HEAD_PAGE_SQL``)."""
    sql = HEAD_PAGE_SQL if heads else TAIL_PAGE_SQL.format(terminal=f" AND {_TERMINAL}" if terminal_only else "")
    pages, after = [], -(1 << 63) if after_pos is None else max(-(1 << 63), after_pos)
    if after >= (1 << 63) - 1:
        return pages  # a persisted ordinal cannot be larger
    while True:
        ordinary, terminals, last, first_seq, last_seq, count = db.execute(sql, (after, _TAIL_PAGE, *heads)).fetchone()
        if last is None:
            return pages
        pages.append((HeadPage if heads else FactPage)(ordinary, terminals, count, (first_seq, last_seq)))
        after = last


def _body(stored: Any) -> Dict[str, Any]:
    """A record as a reader takes it: the index gives its stored text, a capture's snapshot its one parsed record."""
    return json.loads(stored) if isinstance(stored, str) else stored


class _Snapshot:
    """One index state answered off-lock. Seals and compatible tail pages have explicit held coverage;
    ``ChronicleStore`` resolves wider reads. A record's body is parsed once and its nested facts stay read-only;
    ``memo`` holds facts readers derive once."""

    def __init__(self, tables, tail_scope, memo=(), all_seals=True, *, compact_pages=False):
        records, folded, sealed, marks, state, acting, self.parts, held, drafted, *tail = tables
        self.compact_pages = compact_pages
        self.held, self.drafted, self.told = dict(held), sorted(drafted), None  # ``told``: derived when first asked
        self.acting, self.acting_by_room = sorted(acting), {}
        for row in self.acting:
            self.acting_by_room.setdefault(row[1], []).append(row)
        self.records = sorted(records)  # [sequence, id, kind, room, target, body] by sequence
        self.by_id = {row[1]: row for row in self.records}
        self.by_room: Dict[str, List[Any]] = {}
        self.by_target: Dict[str, List[Any]] = {}
        for row in self.records:
            self.by_room.setdefault(row[3], []).append(row)
            self.by_target.setdefault(row[4], []).append(row)
        self.folded = dict(folded)
        self.all_seals, self.page_rows = all_seals, {}
        for room, ref in sealed:
            refs = self.page_rows.setdefault(room, set())
            if ref is not None:
                refs.add(ref)
        self.active = sorted(marks)
        self.values = dict(state)
        self.tail_scope = tail_scope if tail else "none"
        self.tail_pages = coordinate_pages(tail[0], _TAIL_PAGE) if tail else []
        self.memo: Dict[Hashable, Any] = {"tail_scope": tail_scope, **dict(memo)}

    def body(self, row):
        """The record of this index row, parsed once for this snapshot: it replaces the row's stored text."""
        if isinstance(row[5], str):
            counted("records_parsed", key=row[0])
            row[5] = json.loads(row[5])
        return row[5]

    def get(self, record_id):
        row = self.by_id.get(str(record_id))
        return {**self.body(row), "sequence": row[0]} if row else None

    def targeting(self, record_id, kinds):
        return [(row[0], dict(self.body(row))) for row in self.by_target.get(str(record_id), ()) if row[2] in kinds]

    def part_of(self, record_id):
        return self.folded.get(str(record_id))

    def under(self, record_id):
        return self.folded.get(str(record_id)), self.held.get(str(record_id))

    def tellers(self, record_id):
        if self.told is None:  # ``told`` as the index projects it: each account's latest selection, when it is shown
            self.told = {}
            for account, aimed in self.by_target.items():
                chosen = next((row for row in reversed(aimed) if row[2] == "selection"), None) if account else None
                shown = self.body(chosen) if chosen else {}
                for ref in (shown.get("replaces") or ()) if shown.get("shown") else ():
                    self.told.setdefault(str(ref), {})[account] = chosen[0]
        return sorted(self.told.get(str(record_id), {}).items(), key=lambda teller: teller[1])

    def helper_tellings(self):
        return [list(row) for row in self.drafted]

    def rows(self, room=None, kinds=(), after=0, limit=-1, author_kind=None, unfolded=False):
        rows = self.records if room is None else self.by_room.get(str(room), ())
        return [(row[0], self.body(row)) for row in rows if row[0] > int(after) and (not kinds or row[2] in kinds) and not (
            unfolded and row[1] in self.folded) and (author_kind is None or mapping(self.body(row).get("author")).get(
                "kind") == author_kind)][:None if limit < 0 else limit]

    def sealed(self, room):
        return set(self.page_rows.get(str(room), ()))

    def holds_seals(self, room):
        return self.all_seals or str(room) in self.page_rows

    def marks(self, room=None, include_global=True):
        return [body for _seq, held, scope, body in self.active
                if room is None or held == str(room) or include_global and scope == "global"]

    def state(self, key, default=None):
        return json.loads(self.values[key]) if key in self.values else default

    def head(self, room):
        return max((row[0] for row in self.by_room.get(str(room), ()) if row[2] in HEAD_KINDS), default=0)

    def holds_tail(self, terminal_only):
        return self.tail_scope == "all" or terminal_only and self.tail_scope == "terminal"

    def acting_pages(self, room=None):
        return [list(row) for row in (self.acting if room is None else self.acting_by_room.get(str(room), ()))]

    def acting_parts(self):
        return [list(row) for row in self.parts]

    def members_of(self, record_id):
        row = self.by_id.get(str(record_id))
        if not row or row[2] not in ("part", "telling"):
            return []
        return _member_ids(mapping(self.body(row).get("covers")).get("member_ids"),
                           mapping(self.body(row).get("over")).get("tellings"))


def _lookups(db):
    return db if isinstance(db, (_IndexLookups, _Snapshot)) else _IndexLookups(db)


_CAPTURE: ContextVar[Optional[Tuple[str, _Snapshot, bool]]] = ContextVar("chronicle_capture", default=None)


@contextmanager
def capture(data_root: Any, *, tail: str = "all", read_only: bool = False, view_plan=None, compact_pages=False):
    """One state of this installation's chronicle (given by root or store) for every reader inside the block.

    The index is read once (``_read_snapshot``: page by page its records and the stored tail facts its view
    reads, in one read transaction closed before any reader runs, so a publisher never waits on a capture's readers) and
    pinned for the block; inside a capture of the same chronicle this is that capture. A reader asking for more
    seals or tail facts reads the index at the pinned coverage state. ``view_plan`` narrows only a new capture.
    ``compact_pages`` lets the internal view reader use slim frames. An exact page lookup widens lazily at the
    pinned offset, including in nested captures; entry into a capture never reopens an existing cut.
    It yields its memo (``capture_memo``), or None without a journal. Passive captures suppress reader-driven
    tail publication and index catch-up, including inside nested ordinary reads.
    """
    store = data_root if isinstance(data_root, ChronicleStore) else ChronicleStore(data_root)
    snapshot = store._pinned()
    if snapshot is None:
        if not store.log_path.exists():
            if read_only:
                raise OSError("The chronicle journal is absent")
            yield None
            return
        options = {"read_only": True} if read_only else {}
        if view_plan is not None:
            options["view_plan"] = view_plan
        if compact_pages:
            options["compact_pages"] = True
        snapshot = timed("memory_view.chronicle", _read_snapshot, store, tail, **options)
    token = _CAPTURE.set((str(store.index_path), snapshot, read_only or store._passive_capture()))
    try:
        yield snapshot.memo
    finally:
        _CAPTURE.reset(token)


def _read_snapshot(store: "ChronicleStore", tail: str, *, read_only: bool = False, view_plan=None,
                   compact_pages=False) -> _Snapshot:
    """Capture one index state. Materialize records and seals off-lock; the tail pages wait for their readers."""
    terminal_only = _TAIL_SCOPES[tail]
    with (store._index(read_only=True) if read_only else store._index()) as db:
        scoped = view_plan is not None and terminal_only is not None
        state, projected, headed, *version = db.execute(_STATE_SQL.format(tail_version=_TAIL_VERSION_SQL if scoped else "")).fetchone()
        compact = bool(compact_pages and projected)
        record_sql = RECORD_PAGE_VIEW_SQL if compact else _RECORD_PAGE_SQL
        pages = [db.execute(record_sql, (-(1 << 63), _RECORD_PAGE)).fetchone()]  # (bytes, last sequence, size)
        while pages[-1][2] == _RECORD_PAGE:  # a short page is the last
            pages.append(db.execute(record_sql, (pages[-1][1], _RECORD_PAGE)).fetchone())
        texts = [acting_page_text(db, projected=bool(projected)) if sql == _ACTING_PAGES else db.execute(sql).fetchone()[0]
                 for sql in _SNAPSHOT_SQL]
        seals = read_seals(db, view_plan)
        compatible = not scoped or version == [view_plan.tail_version]
        heads = page_keys(store, view_plan, bool(headed) and terminal_only is False)
        held = () if terminal_only is None or not compatible else (_tail_rows(db, terminal_only, heads=heads),)
    pages.reverse()  # parsed in reading order from the end: linear in the pages
    records = [row for _held in range(len(pages)) for row in _decode_record_page(pages.pop()[0])]
    folded, marks, *rest = (json.loads(texts.pop(0) or "[]") for _ in range(len(texts)))
    return _Snapshot([records, folded, seal_pairs(seals, _RECORD_PAGE), marks, json.loads(state or "[]"), *rest, *held],
                     tail, {"view_tail": True} if view_plan is not None else (),
                     view_plan is None or view_plan.seal_room is None, compact_pages=compact)


def capture_memo(data_root: Any, key: Hashable, compute: Callable[[], Any]) -> Any:
    """``compute()`` once per capture of this chronicle, so its readers share one answer; outside a capture,
    each call computes."""
    snapshot = ChronicleStore(data_root)._pinned()
    if snapshot is None:
        return compute()
    if key not in snapshot.memo:
        snapshot.memo[key] = compute()
    return snapshot.memo[key]


class ChronicleStore(RecordRules):
    """One installation's derived pages, parts, tellings, accounts, notes, corrections, decisions and marks."""

    WRITE_SEC = 10
    _exact_pages = True

    def __init__(self, data_root: Any, *, wait=None):
        self._wait = wait  # one tool call's allowance, shared by activation, locked reads and publications
        self.data_root = pathlib.Path(data_root)
        self.directory = self.data_root / "memory" / "chronicle"
        self.log_path = self.data_root / "memory" / "chronicle" / "records.jsonl"
        self.index_path = self.data_root / "memory" / "chronicle" / "index.sqlite3"
        self.lock_path = self.data_root / "memory" / "chronicle" / ".publication.lock"

    def _pinned(self) -> Optional[_Snapshot]:
        held = _CAPTURE.get()
        return held[1] if held is not None and held[0] == str(self.index_path) else None

    def _passive_capture(self) -> bool:
        held = _CAPTURE.get()
        return held is not None and held[0] == str(self.index_path) and held[2]

    def journal_size(self) -> int:
        """The size of ``records.jsonl`` the reads reflect: the file's, or the size a pinned capture indexed."""
        size = self.stored_state()
        return size if size is not None else self.log_path.stat().st_size

    def stored_state(self) -> Optional[int]:
        """The journal size whose records a pinned capture reads; ``None`` outside one."""
        snapshot = self._pinned()
        return None if snapshot is None else snapshot.state("offset", 0)

    # --- projection --------------------------------------------------------------------------------

    @contextmanager
    def _index(self, *, read_only: bool = False):
        """While the index offset equals the size of records.jsonl, SQLite orders one read-only snapshot against
        commits without a lock file, schema script or catch-up. A waiting writer retries a busy probe read-only.
        A stale index or a system without enforced kernel locks (the name tier) needs locked catch-up."""
        read_only = read_only or self._passive_capture()
        current = self._current(probe_lock=False, passive=True) if read_only else self._retry(self._current)
        if current is None and read_only:
            raise OSError("The chronicle index is not current")
        with ExitStack() as locked:
            if current is None:
                yield self._retry(lambda: locked.enter_context(self._publishing()))
            else:
                store_timing.count("chronicle.read")
                yield locked.enter_context(closing(current))

    def _current(self, *, probe_lock: bool = True, any_offset: bool = False,
                 passive: bool = False) -> Optional[sqlite3.Connection]:
        # The platform layer keeps each directory's decided lock tier; an undecided probe is asked again.
        if not self.index_path.exists() or not kernel_file_locks_enforced(self.lock_path, probe=probe_lock):
            return None
        db, current = None, False
        retry = self._wait and probe_lock
        seconds = 5 if passive else self.WRITE_SEC + 1
        try:
            if not probe_lock and store._read_header(self.index_path)[18:20] != b"\x01\x01":
                return None  # A passive reader must not create WAL sidecars. The writer uses rollback mode.
            # Count the open so a raw read cannot drop this snapshot's POSIX locks on close (store._borrow).
            uri = f"{self.index_path.absolute().as_uri()}?mode=ro"
            db = store.counted_connect(uri, self.index_path, uri=True, timeout=0 if retry else seconds)
            db.execute("BEGIN")
            current = db.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION and (any_offset or
                self._state(db, "offset", 0) == (self.log_path.stat().st_size if self.log_path.exists() else 0))
        except (sqlite3.Error, OSError, ValueError) as exc:
            if retry and store.busy(exc, exact=True):
                raise ChronicleBusy("chronicle index busy") from exc
        finally:
            if db is not None and not current:
                db.close()
        return db if current else None

    def _retry(self, attempt):
        """Only an identified lock refusal, after closing the index and releasing the publication lock."""
        return self._wait.retry(attempt) if self._wait else attempt()

    def _open_projection(self, seconds):
        """Only SQLite's verdict on the file warrants one rebuild. An I/O error or busy open preserves it."""
        for rebuild in (True, False):
            db = None
            try:
                db = store.counted_connect(str(self.index_path), self.index_path, timeout=seconds)
                db.executescript(_SCHEMA)
                return db
            except BaseException as exc:
                if db is not None:
                    db.close()
                if not rebuild or not isinstance(exc, sqlite3.DatabaseError) or isinstance(exc, store.StoreOpenUnavailable):
                    raise
                code = (getattr(exc, "sqlite_errorcode", None) or 0) & 255  # no codes on Python 3.10
                damaged = code in (11, 26) or not code and type(exc) is sqlite3.DatabaseError and (
                    "malformed" in str(exc) or "not a database" in str(exc))
                incompatible = code in (0, 1, 24) and (
                    str(exc) == "unsupported file format" or db is not None and str(exc).startswith("no such column: "))
                if not (damaged or incompatible):
                    raise
                self.index_path.unlink(missing_ok=True)

    @contextmanager
    def _publishing(self, wait_sec: Optional[float] = None):
        assert_test_data_path(self.directory)
        wait = self._wait if wait_sec is None else None  # tail work always supplies its own wait
        seconds = wait.check() if wait else self.WRITE_SEC if wait_sec is None else wait_sec
        fd = acquire_exclusive_file_lock(self.lock_path, timeout_sec=0 if wait else seconds, stale_sec=90, owner_aware_stale=True,
                                         outcome=(lock := {}), confirm_contention=wait is not None)
        if fd is None:  # a live holder lets go in time; a refused or unreadable lock is no contention
            raise (ChronicleBusy if lock.get("reason") == "contention" else TimeoutError)("chronicle publication lock unavailable")
        with ExitStack() as locked:
            locked.callback(release_exclusive_file_lock, self.lock_path, fd)
            store_timing.count("chronicle.locked")  # a lock-free read counts "chronicle.read"
            try:
                db = locked.enter_context(closing(self._open_projection(wait.remaining() if wait else seconds)))
                if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                    if wait:
                        wait.narrow(db)
                    db.executescript("BEGIN; " + _RESET + PAGE_VIEW_RESET + "COMMIT;")
                for prepare in (self._catch_up, backfill_page_views):
                    if wait:
                        wait.narrow(db)
                    prepare(db)
                yield db
            except sqlite3.DatabaseError as exc:
                if not store.busy(exc, exact=True):
                    raise
                raise ChronicleBusy("chronicle index busy") from exc

    @staticmethod
    def _state(db, key, default=None):
        row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    @staticmethod
    def _set_state(db, key, value):
        db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (key, _json(value)))

    def _catch_up(self, db):
        offset = self._state(db, "offset", 0)
        if not self.log_path.exists():
            if offset:
                raise ValueError("chronicle authority missing; index is not memory")
            return
        if self.log_path.stat().st_size < offset:
            raise ValueError("chronicle authority shortened")
        with self.log_path.open("rb") as stream:
            stream.seek(offset)
            for raw in stream:
                if not raw.strip():
                    offset = stream.tell()
                    self._set_state(db, "offset", offset)
                    continue
                # Completed transactions remain usable after an interrupted append.
                # The bad payload stays in authority, with a stable addressed gap.
                db.execute("SAVEPOINT journal_transaction")
                try:
                    tx = json.loads(raw)
                    if not isinstance(tx, dict) or tx.get("kind") != "transaction" or not isinstance(tx.get("records"), list):
                        raise ValueError("invalid transaction")
                    self._project(db, tx)
                except (ValueError, KeyError, TypeError, AttributeError, IndexError):
                    db.execute("ROLLBACK TO journal_transaction")
                    payload = raw.rstrip(b"\r\n")
                    end = offset + len(payload)
                    digest = hashlib.sha256(payload).hexdigest()
                    gap = {"id": f"journal-gap-{offset}-{digest}", "kind": "gap", "room_id": "legacy",
                           "ts": "", "author": {"kind": "host", "operation": "journal_recovery"},
                           "text": f"Derived-memory transaction unreadable at bytes {offset}:{end}; "
                                   "its records and source frontiers were not published. Original bytes are retained.",
                           "source_refs": [{"kind": "chronicle_journal", "path": "memory/chronicle/records.jsonl",
                                            "start_byte": offset, "end_byte": end, "sha256": digest}],
                           "metadata": {"source_gap": "unreadable_derived_transaction"}}
                    self._project(db, {"records": [gap]})
                finally:
                    db.execute("RELEASE journal_transaction")
                offset = stream.tell()
                self._set_state(db, "offset", offset)
            db.commit()

    def _project(self, db, tx):
        for record in tx["records"]:
            self._apply(db, record)
        scan = tx.get("scan_state")
        if scan is not None:
            if not isinstance(scan, dict):
                raise ValueError("scan_state merges by top-level key")
            self._set_state(db, "scan", {**self._state(db, "scan", {}), **scan})

    def _apply(self, db, record):
        encoded = _json(record)  # replay the recorded body, including words a new writer could not submit
        old = db.execute("SELECT body FROM records WHERE id=?", (record["id"],)).fetchone()
        if old:
            if old[0] != encoded:
                raise ValueError("chronicle record identity collision")
            return
        kind, room, record_id = record["kind"], str(record.get("room_id", "")), record["id"]
        try:
            seq = db.execute("INSERT INTO records(id,kind,room,target,body) VALUES (?,?,?,?,?)",
                             (record_id, kind, room, record.get("target_id", ""), encoded)).lastrowid
            if kind == "page":
                store_page_view(db, seq)
            if kind == "activation":
                self._set_state(db, "activation", record)
            elif kind == "mark":
                db.execute("INSERT INTO active_marks VALUES (?,?,?,?,?)",
                           (record_id, room, record.get("scope", "room"), seq, encoded))
            elif kind in ("mark_view", "mark_place"):
                target = record["target_id"]
                if active := db.execute("SELECT body FROM active_marks WHERE id=?", (target,)).fetchone():
                    fields = {"room_id": room, "text": record["text"]} if kind == "mark_place" else {
                        "visibility": record["visibility"], "view_decision": record}
                    body = _json({**json.loads(active[0]), **fields})
                    db.execute("UPDATE active_marks SET room=COALESCE(?,room), body=? WHERE id=?",
                               (fields.get("room_id"), body, target))
            elif kind == "mark_release":
                db.execute("DELETE FROM active_marks WHERE id=?", (record["target_id"],))
            elif kind in ("page", "telling") and not record.get("metadata", {}).get("candidate"):
                self._claim(db, record)
            elif kind == "part":
                db.executemany("INSERT INTO folded VALUES (?,?)",
                               [(str(member), record_id) for member in record["covers"]["member_ids"]])
            elif kind == "decision" and not record.get("accepted"):
                # Rejection or withdrawal stops the target acting; its words stay in records.
                db.execute("DELETE FROM page_rows WHERE page_id=?", (record["target_id"],))
                db.execute("DELETE FROM folded WHERE part_id=?", (record["target_id"],))
                db.execute("DELETE FROM held_by WHERE holder_id=?", (record["target_id"],))
            elif kind == "selection":  # an account's latest selection is its only acting claim on what it tells
                db.execute("DELETE FROM told WHERE account=?", (record["target_id"],))
                db.executemany("INSERT OR REPLACE INTO told VALUES (?,?,?)",
                               [(str(ref), record["target_id"], seq) for ref in record["replaces"] if record["shown"]])
            elif kind == "decision" and record.get("accepted"):
                target = self._get(db, record["target_id"])
                if target.get("metadata", {}).get("candidate"):
                    self._claim(db, target)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"chronicle projection conflict: {exc}") from exc

    @staticmethod
    def _claim(db, record):
        """Seal (room, holder id, row ref) in a page's own room or each room of its ``covers.rooms``. A telling
        seals ``over.rooms`` and holds (member id, holder id) for ``over.tellings``. Competing claims fail integrity."""
        holder = str(record["id"])
        rooms = seal_rooms(record)
        if record["kind"] == "telling":
            db.executemany("INSERT INTO held_by VALUES (?,?)", [(str(ref["id"]), holder) for ref in record["over"]["tellings"]])
        db.executemany("INSERT INTO page_rows VALUES (?,?,?)",
                       [(str(room), holder, str(ref)) for room, refs in rooms.items() for ref in refs])

    # --- publication -------------------------------------------------------------------------------

    def _publish(self, transaction: Callable[[sqlite3.Connection], PublishResult], quotes: Any = (),
                 quote_resolver: Optional[QuoteResolver] = None) -> PublishResult:
        """Verify ``quotes`` once, before any lock, then run ``transaction(db)`` under the publication lock. Only
        contention known to come before the append (``ChronicleBusy``) is tried again, as ``_wait`` allows: between
        tries both locks are free, and each try reads every precondition anew."""
        if (refusal := verify_quotes(quotes, quote_resolver)) is not None:
            return refusal

        def attempt():
            db = None
            try:
                with self._publishing() as db:
                    return transaction(db)
            except (OSError, sqlite3.Error, ValueError) as exc:
                # Even a late failure closing the index or releasing the lock belongs to this one append.
                if outcome := getattr(db, "_chronicle_append", None):
                    if outcome.get("write_attempted", True):
                        raise ChronicleWriteUnconfirmed(outcome["records"]) from exc
                    raise OSError("chronicle transaction append failed before writing") from exc
                raise

        return self._retry(attempt)

    def publish(self, records: List[Dict[str, Any]], *, scan_state: Optional[Dict[str, Any]] = None) -> PublishResult:
        """Append records and a scan-state delta in ONE durable transaction.

        An existing id with the same body is ``unchanged`` (its original
        timestamp replays); a different body under that id is ``invalid``. A
        repeated activation returns the existing receipt. ``record`` is the
        batch's last record with its ``sequence``.
        """
        return self._publish(lambda db: self._commit(db, records, scan_state))

    def room_head(self, room_id: Any) -> int:
        with self._reading() as look:
            return look.head(room_id)

    def publish_page(self, *, room_id: Any, text: str, covers: Dict[str, Any], author: Dict[str, Any],
                     quotes: Iterable[Dict[str, Any]] = (), host_stamp: Optional[Dict[str, Any]] = None,
                     record_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None,
                     quote_resolver: Optional[QuoteResolver] = None,
                     expected_sequence: Optional[int] = None) -> PublishResult:
        """Seal a host-expanded row set; a helper author makes it a draft that acts at once."""
        room = str(room_id)
        quotes = list(quotes or ())
        record = {"kind": "page", "room_id": room, "text": text, "author": author, "metadata": metadata or {},
                  "covers": {"room_id": room, **covers} if isinstance(covers, dict) else covers,
                  **({"quotes": quotes} if quotes else {}), **({"host_stamp": host_stamp} if host_stamp is not None else {}),
                  **({"id": str(record_id)} if record_id else {})}
        return self._publish(lambda db: self._commit(
            db, [record], quotes_verified=True, pre=lambda: self._head_refusal(db, room, expected_sequence)), quotes, quote_resolver)

    def publish_part(self, *, room_id: Any, text: str, member_ids: List[str], author: Dict[str, Any],
                     expected_sequence: Optional[int], quotes: Iterable[Dict[str, Any]] = (),
                     metadata: Optional[Dict[str, Any]] = None,
                     quote_resolver: Optional[QuoteResolver] = None,
                     host_stamp: Optional[Dict[str, Any]] = None) -> PublishResult:
        """Fold adjacent effective records of one lower level; the room head it read is required.

        ``host_stamp`` (a helper's part: its members' stamps folded by ``part_stamp``) lies
        where a page keeps its own, so a later fold, the view and ``memory_read`` read it.
        """
        room = str(room_id)
        quotes = list(quotes or ())

        def transaction(db):
            if expected_sequence is None:
                return refuse("revision_required", "a part folds revisable records: pass expected_sequence, "
                              "the room head its text is based on", current_head=self._head(db, room))
            record = {"kind": "part", "room_id": room, "text": text, "author": author,
                      "covers": self._part_covers(db, member_ids), "metadata": metadata or {},
                      **({"quotes": quotes} if quotes else {}), **({"host_stamp": host_stamp} if host_stamp is not None else {})}
            return self._commit(db, [record], quotes_verified=True,
                                pre=lambda: self._head_refusal(db, room, expected_sequence))

        return self._publish(transaction, quotes, quote_resolver)

    def write_note(self, *, room_id: Any, task_id: str, text: str, author: Dict[str, Any],
                   metadata: Optional[Dict[str, Any]] = None) -> PublishResult:
        """The mind's separate record for its future self; a page later covers it by ``note:<id>``."""
        return self.publish([{"kind": "note", "room_id": str(room_id), "task_id": task_id, "text": text,
                              "author": author, **({"metadata": metadata} if metadata else {})}])

    def publish_account(self, *, room_id: Any, text: str, sources: Iterable[Any], author: Dict[str, Any],
                        metadata: Optional[Dict[str, Any]] = None, record_id: Optional[str] = None,
                        quotes: Iterable[Dict[str, Any]] = (), quote_resolver: Optional[QuoteResolver] = None) -> PublishResult:
        """The mind's account over exact source versions; each source is ``{id, revision?}`` or an id.

        The revision named is the one the mind read (the record itself or one of its corrections);
        unnamed, the current one is frozen. A source that is not in this chronicle is
        ``target_missing``; a revision that is not that record's is ``revision_conflict``. ``quotes``
        are the words it keeps verbatim, verified as a page's are, of any room's rows.
        """
        quotes = list(quotes or ())

        def transaction(db):
            refs = []
            for given in sources if isinstance(sources, (list, tuple)) else ():
                frozen, refusal = self._source_version(db, given)
                if refusal is not None:
                    return refusal
                refs.append(frozen)
            record = {"kind": "account", "room_id": str(room_id), "text": text, "author": author, "sources": refs,
                      "metadata": metadata or {}, **({"quotes": quotes} if quotes else {}),
                      **({"id": str(record_id)} if record_id else {})}
            return self._commit(db, [record], quotes_verified=True)

        return self._publish(transaction, quotes, quote_resolver)

    def publish_telling(self, *, room_id: Any, text: str, author: Dict[str, Any],
                        rooms: Optional[Mapping[str, Iterable[Any]]] = None, tellings: Iterable[Any] = (),
                        cite: Iterable[Any] = (), left: Optional[Dict[str, Any]] = None, request: Any = None,
                        through_gist: Optional[Dict[str, Any]] = None, scope: Optional[Dict[str, Any]] = None,
                        quotes: Iterable[Dict[str, Any]] = (), host_stamp: Optional[Dict[str, Any]] = None,
                        record_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None,
                        quote_resolver: Optional[QuoteResolver] = None, accept: Iterable[Any] = (),
                        accept_reason: str = "") -> PublishResult:
        """One text that stands over rows (``rooms``: room -> the row refs it takes there) and over earlier records
        (``tellings``: each ``{id, revision?}`` or an id, frozen as ``publish_account`` freezes a source), homed in
        ``room_id``; ``cite`` names records read that keep their place; ``left``, ``request``, ``through_gist`` and
        ``scope`` are the caller's own account of what it left, what it was asked, which works' rows it took through
        those works' own gist rather than as rows read, and which conversations it stands over, kept verbatim.

        A helper's telling is a draft that acts at once, except a delegated helper's over a record that is neither
        a legacy section nor its own draft: an offer (``chronicle_rules.offers``), which takes nothing until accepted. ``accept`` names offers among
        ``tellings`` to accept in this same transaction (``accept_reason`` is their decisions' reason): the decisions
        and the telling over them are appended together or not at all. A row or record another acting record holds
        refuses the whole telling with the holders' ids. A repeat of the same record under ``record_id`` is ``unchanged``.
        """
        quotes, tellings, cite = list(quotes or ()), list(tellings or ()), list(cite or ())
        ident, taken = str(record_id or uuid.uuid4().hex), dict.fromkeys(str(offer) for offer in accept or ())

        def transaction(db):
            decisions = []
            for offer in taken:
                target = self._get(db, offer)
                if target is None:
                    return refuse("target_missing", conflict_ids=(offer,))
                decisions.append({"id": f"{ident}-takes-{target['id']}", "kind": "decision", "room_id": target["room_id"],
                                  "target_id": target["id"], "accepted": True, "reason": accept_reason, "author": author})
            frozen: Dict[str, List[Dict[str, Any]]] = {"tellings": [], "cite": []}
            for name, given in (("tellings", tellings), ("cite", cite)):
                for each in given:
                    ref, refusal = self._source_version(db, each)
                    if refusal is not None:
                        return refusal
                    # An offer taken here is accepted by the time the telling over it is checked and stored.
                    frozen[name].append({**ref, "status": "accepted"} if name == "tellings" and ref["id"] in taken else ref)
            held = dict.fromkeys(ref["id"] for ref in frozen["tellings"])
            if stray := tuple(offer for offer in taken if offer not in held):
                return refuse("invalid", "accept names offers among the records this telling stands over", conflict_ids=stray)
            offered = offers(author, (self._get(db, member) for member in held))
            told = (("left", left), ("request", request), ("through_gist", through_gist), ("scope", scope))
            over = {"rooms": {str(room): list(refs) if isinstance(refs, (list, tuple)) else refs
                              for room, refs in mapping(rooms).items()},
                    "tellings": frozen["tellings"], **{name: value for name, value in told if value is not None}}
            record = {"id": ident, "kind": "telling", "room_id": str(room_id), "text": text, "author": author, "over": over,
                      "metadata": {**(metadata or {}), **({"candidate": True} if offered else {})},
                      **({"cite": frozen["cite"]} if frozen["cite"] else {}), **({"quotes": quotes} if quotes else {}),
                      **({"host_stamp": host_stamp} if host_stamp is not None else {})}
            return self._commit(db, [*decisions, record], quotes_verified=True)

        return self._publish(transaction, quotes, quote_resolver)

    def select_account(self, account_id: str, *, replaces: Iterable[Any], author: Dict[str, Any], reason: str,
                       shown: bool = True, metadata: Optional[Dict[str, Any]] = None) -> PublishResult:
        """The mind's choice of the common view: show the account (or withdraw it) in place of the named records."""
        replaces = [str(r) for r in (replaces or ())]

        def transaction(db):
            target = self._get(db, account_id)
            if target is None:
                return refuse("target_missing", conflict_ids=(str(account_id),))
            record = {"kind": "selection", "room_id": target["room_id"], "target_id": target["id"],
                      "replaces": replaces, "shown": shown, "reason": reason, "author": author}
            return self._commit(db, [{**record, **({"metadata": metadata} if metadata else {})}])

        return self._publish(transaction)

    def correct(self, target_id: str, text: str, author: Dict[str, Any], *,
                expected_revision: Optional[str] = None, expected_sequence: Optional[int] = None) -> PublishResult:
        """The mind's correction beside the original; it acts at once and moves the target room's head."""
        if not isinstance(author, dict) or author.get("kind") != "mind":
            return refuse("invalid", "only the mind corrects a record")

        def transaction(db):
            target = self._get(db, target_id)
            if target is None:
                return refuse("target_missing", conflict_ids=(str(target_id),))
            record = {"kind": "correction", "room_id": target["room_id"], "target_id": target["id"],
                      "text": text, "author": author}
            return self._commit(db, [record], pre=lambda: self._correction_refusal(
                db, target, expected_sequence, expected_revision))

        return self._publish(transaction)

    def decide(self, draft_id: str, accepted: bool, author: Dict[str, Any], reason: str) -> PublishResult:
        """Accept a helper draft or offer, or withdraw a draft, own or accepted page, part or telling, with a reason."""
        def transaction(db):
            target = self._get(db, draft_id)
            if target is None:
                return refuse("target_missing", conflict_ids=(str(draft_id),))
            return self._commit(db, [{"kind": "decision", "room_id": target["room_id"], "target_id": target["id"],
                                      "accepted": bool(accepted), "reason": reason, "author": author}])

        return self._publish(transaction)

    def mark(self, target_ref: Dict[str, Any], text: str, author: Dict[str, Any], *, room_id: Any,
             scope: str = "room", quote: Optional[str] = None, record_id: Optional[str] = None,
             anchor: Optional[Dict[str, Any]] = None, quote_verified: bool = False) -> PublishResult:
        # ``anchor``: the action the mark's words meet once per task (``mark_anchors.anchored_note``)
        record = {"kind": "mark", "room_id": str(room_id), "target_ref": target_ref, "text": text,
                  "author": author, "scope": scope, "quote": quote, "visibility": "full",
                  **({"anchor": anchor} if anchor is not None else {}), **({"id": str(record_id)} if record_id else {})}
        return self._publish(lambda db: self._commit(db, [record], quotes_verified=quote_verified))

    def set_mark_view(self, mark_id: str, visibility: str, author: Dict[str, Any], reason: str) -> PublishResult:
        return self._mark_decision("mark_view", mark_id, author, reason, visibility=visibility)

    def release_mark(self, mark_id: str, author: Dict[str, Any], reason: str) -> PublishResult:
        return self._mark_decision("mark_release", mark_id, author, reason)

    def _mark_decision(self, kind, mark_id, author, reason, **fields):
        def transaction(db):
            active = db.execute("SELECT room FROM active_marks WHERE id=?", (str(mark_id),)).fetchone()
            return self._commit(db, [{"kind": kind, "room_id": active[0] if active else "", "target_id": str(mark_id),
                                      "author": author, "reason": reason, **fields}])

        return self._publish(transaction)

    def _commit(self, db, records, scan_state=None, *, quotes_verified=False, pre=None) -> PublishResult:
        if scan_state is not None and not isinstance(scan_state, dict):
            return refuse("invalid", "scan_state is an object merged by top-level key")
        if scan_state is not None:
            json.dumps(scan_state, ensure_ascii=False).encode("utf-8")
        if not isinstance(records, (list, tuple)) or not all(isinstance(r, dict) for r in records):
            return refuse("invalid", "records is a list of objects")
        if any(r.get("kind") == "activation" for r in records) and (active := self._state(db, "activation")):
            return PublishResult(True, "unchanged", self._get(db, active["id"]) or active)
        identities = {}
        for supplied in records:
            record = json.loads(journal_record(supplied, verified=quotes_verified))
            record["id"] = str(record.get("id") or uuid.uuid4().hex)
            record["room_id"] = str(record.get("room_id", ""))
            old = db.execute("SELECT body FROM records WHERE id=?", (record["id"],)).fetchone()
            old_record = json.loads(old[0]) if old else identities.get(record["id"])
            if old_record is None and "ts" in record and mapping(record.get("metadata")).get("transfer") is not None:
                return refuse("invalid", "the store dates a transfer's publication; its source's date is legacy_written_at")
            record.setdefault("ts", old_record["ts"] if old_record else utc_now_iso())
            if old_record is not None and old_record != record:
                return refuse("invalid", "identity collision: this id already holds a different record",
                              conflict_ids=(record["id"],))
            identities.setdefault(record["id"], record)
        new = [r for r in identities.values() if not db.execute("SELECT 1 FROM records WHERE id=?", (r["id"],)).fetchone()]
        scan = self._state(db, "scan", {})
        last = next(reversed(identities.values()), None)
        if not new and (scan_state is None or {**scan, **scan_state} == scan):
            return PublishResult(True, "unchanged", self._get(db, last["id"]) if last else None)
        if not db.in_transaction:  # lock-free readers drain BEFORE the authority append: busy refuses here, not after it
            if self._wait:
                self._wait.narrow(db)
            db.execute("BEGIN EXCLUSIVE")
        refusal = (pre() if pre is not None and new else None) or self._trial(db, new, quotes_verified)
        if refusal is not None:
            return refusal
        if (check := getattr(self, "coverage_refusal", None)) and (refusal := check(db)):
            return refusal
        if self._wait is not None:
            self._wait.check()  # Stop or the deadline may have won while BEGIN EXCLUSIVE was waiting
        tx = {"kind": "transaction", "schema": 1, "records": new, "scan_state": scan_state}
        db._chronicle_append = {"records": new}
        if not append_jsonl(self.log_path, tx, ensure_record_boundary=True, require_lock=True, outcome=db._chronicle_append):
            raise OSError("chronicle transaction append failed")
        with self.log_path.open("ab") as stream:
            os.fsync(stream.fileno())
        self._project(db, tx)
        self._set_state(db, "offset", self.log_path.stat().st_size)
        db.commit()
        saved = self._get(db, last["id"]) if last else None
        head = self._head(db, saved["room_id"]) if saved and saved["kind"] in HEAD_KINDS else None
        revision = saved["id"] if saved and saved["kind"] in CORRECTABLE | {"correction"} else None
        return PublishResult(True, "saved", saved, current_revision=revision, current_head=head)

    def _trial(self, db, records, quotes_verified) -> Optional[PublishResult]:
        """Check every record against the index plus the batch's earlier records, then roll back."""
        db.execute("SAVEPOINT chronicle_trial")
        try:
            for record in records:
                refusal = self._rules(db, record, quotes_verified)
                if refusal is not None:
                    return refusal
                try:
                    self._apply(db, record)
                except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                    return refuse("invalid", f"{record.get('kind')} {record['id']}: {exc}")
            return None
        finally:
            db.execute("ROLLBACK TO chronicle_trial")
            db.execute("RELEASE chronicle_trial")

    def _holders(self, db, record_id) -> List[str]:
        """Every acting record a record stands under, the one ``holder_of`` answers first: the telling that holds it
        (``held_by``), then the part that folds it (``folded``), then the account that tells it under the selection
        precedence the story has always used (``memory_view_account.told_map``): the latest shown selection naming
        it, unless the record is an account whose own shown selection is later. A journal from before the telling
        holds records both folded and told; a new claim never adds a second holder."""
        look = _lookups(db)
        part, telling = look.under(record_id)
        tellers = look.tellers(record_id)
        own = self._selection_of(look, record_id) if tellers else None
        told = tellers[-1][0] if tellers and not (own and own["shown"] and own["sequence"] > tellers[-1][1]) else None
        return [holder for holder in (telling, part, told) if holder]

    def _source_version(self, db, given) -> Tuple[Optional[Dict[str, Any]], Optional[PublishResult]]:
        """The frozen form of one source reference (``{id, revision?}`` or an id), or a typed refusal.

        The revision is the one named (the record's own id or one of its corrections'; unnamed, the
        current one); the body's sha256 and a draft's status are the record's as they are now.
        """
        ref = mapping(given) if isinstance(given, Mapping) else {"id": given}
        found = self._get(db, ref.get("id", ""))
        if found is None:
            return None, refuse("target_missing", "a source is a record of this chronicle", conflict_ids=(str(ref.get("id")),))
        revisions = self._revisions(db, found["id"])
        cited = ref.get("revision") or revisions[-1]
        if cited not in revisions:
            return None, refuse("revision_conflict", f"{cited} is not a revision of {found['id']}",
                                current_revision=revisions[-1], conflict_ids=(found["id"],))
        frozen = {"id": found["id"], "kind": found["kind"], "room_id": found["room_id"], "revision": cited,
                  "sha256": body_sha256(found)}
        status = self._status(db, found)
        return ({**frozen, "status": status} if status else frozen), None

    def _head(self, db, room) -> int:
        return _lookups(db).head(room)

    def _revisions(self, db, record_id) -> List[str]:
        """The record's own id, then each correction's, in publication order: every revision it ever had."""
        return [str(record_id)] + [fix["id"] for _seq, fix in _lookups(db).targeting(record_id, ("correction",))]

    # --- order, interpretation ---------------------------------------------------------------------

    def _get(self, db, record_id) -> Optional[Dict[str, Any]]:
        return _lookups(db).get(record_id)

    @staticmethod
    def _by_sequence(db, ids) -> Tuple[str, ...]:
        ids = list(ids)
        return tuple(rid for (rid,) in db.execute(
            "SELECT id FROM records WHERE id IN (%s) ORDER BY sequence" % ",".join("?" * len(ids)), ids))

    def _status(self, db, record) -> Optional[str]:
        if record.get("kind") not in DRAFTABLE:
            return None
        decisions = _lookups(db).targeting(record["id"], ("decision",))
        return ("accepted" if decisions[-1][1].get("accepted") else "rejected") if decisions else self.undecided(record)

    @staticmethod
    def undecided(record) -> str:
        """A page's, part's or telling's status before any decision, what a first decision's rule checks: final,
        candidate (a telling's: an offer) or draft."""
        return "final" if record.get("author", {}).get("kind") != "helper" else (
            "candidate" if record.get("metadata", {}).get("candidate") else "draft")

    def _order_key(self, db, record, cache) -> Tuple[Any, ...]:
        """Legacy sections by block, pages by ``stream_span[0]``, a part by its first member."""
        if record["id"] not in cache:
            covers, kind = record.get("covers") or {}, record["kind"]
            if kind == "part":
                first = self._get(db, (covers.get("member_ids") or [""])[0])
                key = self._order_key(db, first, cache) if first else (2, 0, record["sequence"])
            elif kind == "legacy":
                block = (record.get("metadata") or {}).get("legacy_block")
                key = (0, block if type(block) is int else _NO_BLOCK, record["sequence"])
            else:
                key = (1, (covers.get("stream_span") or [0])[0], record["sequence"])
            cache[record["id"]] = key
        return cache[record["id"]]

    def _unfolded(self, db, room, kind) -> List[str]:
        rows = [{**json.loads(body), "sequence": seq} for seq, body in db.execute(
            "SELECT sequence,body FROM records WHERE room=? AND kind=? AND id NOT IN (SELECT member_id FROM folded) "
            "AND id NOT IN (SELECT member_id FROM held_by) ORDER BY sequence", (room, kind))]
        cache: Dict[str, Tuple[Any, ...]] = {}
        effective = [r for r in rows if self._status(db, r) not in ("rejected", "candidate")]
        return [r["id"] for r in sorted(effective, key=lambda r: self._order_key(db, r, cache))]

    @staticmethod
    def _stream_span(record) -> Optional[List[int]]:
        covers = record.get("covers") or {}
        span = covers.get("stream_span") or (covers.get("raw_range") or {}).get("pos")
        return span if isinstance(span, list) and len(span) == 2 and all(type(v) is int for v in span) else None

    def _part_covers(self, db, member_ids) -> Dict[str, Any]:
        if not isinstance(member_ids, (list, tuple)):
            return {"member_ids": member_ids}
        members = [self._get(db, i) for i in member_ids]
        if any(m is None for m in members) or len({m["kind"] for m in members}) != 1:
            return {"member_ids": [str(i) for i in member_ids]}
        cache: Dict[str, Tuple[Any, ...]] = {}
        members.sort(key=lambda m: self._order_key(db, m, cache))
        covers: Dict[str, Any] = {"member_ids": [m["id"] for m in members]}
        spans = [s for s in (self._stream_span(m) for m in members) if s]
        if spans:
            covers["stream_span"] = [min(s[0] for s in spans), max(s[1] for s in spans)]
        # A legacy section keeps its period inside its raw_range; a page or part, in covers.
        stamps = [(m.get("covers") or {}).get("ts_span") or ((m.get("covers") or {}).get("raw_range") or {}).get(
            "ts_span") or {} for m in members]
        covers["ts_span"] = source_time_span([t.get(k) for t in stamps for k in ("start", "end") if t.get(k)],
                                             incomplete=any(not t or t.get("incomplete") for t in stamps))
        return covers

    def _interpret(self, db, record, *, revision: Optional[str] = None, sources: bool = True) -> Dict[str, Any]:
        """The record as it acts: its own words, then every correction of the mind under them, each signed.

        ``current_text`` keeps the original and adds each correction in publication order under
        ``correction_line``; the author stays the record's. ``revision`` is the last correction's id
        (what ``expected_revision`` names) and ``corrections`` lists them all. A correction never
        replaces a record's words: to say a record anew the mind folds it into a part over it.
        As of a ``revision`` (its own id or a correction's; else ValueError) only corrections up to it, the rest named in
        ``later_corrections``; without ``sources`` an account or telling keeps frozen references; a mark gets
        ``view``/``released``; a record a telling holds names it (``held_by``), beside ``folded_into``.
        """
        record, look = dict(record), _lookups(db)
        fixes = [fix for _seq, fix in look.targeting(record["id"], ("correction",))]
        if revision is not None:
            revisions = [record["id"], *(fix["id"] for fix in fixes)]
            if revision not in revisions:
                raise ValueError(f"{revision} is not a revision of {record['id']}; its revisions: " + ", ".join(revisions))
            fixes, record["later_corrections"] = fixes[:revisions.index(revision)], revisions[revisions.index(revision) + 1:]
        record["current_text"] = "\n\n".join([str(record.get("text", "")),
                                              *(f"{correction_line(fix)}\n{fix.get('text', '')}" for fix in fixes)])
        record["revision"] = fixes[-1]["id"] if fixes else record["id"]
        record["corrections"] = [{"id": fix["id"], "author": fix.get("author"), "ts": fix.get("ts")} for fix in fixes]
        status = self._status(look, record)
        if status:
            record["status"] = status
        record["folded_into"], held = look.under(record["id"])
        if held:  # only a record a telling holds carries it: every other record reads as it always did
            record["held_by"] = held
        if record.get("kind") == "telling" and sources:
            record["over"] = {**record["over"], "tellings": [self._source_state(look, ref) for ref in record["over"]["tellings"]]}
            record.update({"cite": [self._source_state(look, ref) for ref in record["cite"]]} if "cite" in record else {})
        elif record.get("kind") == "account":
            if sources:
                record["sources"] = [self._source_state(look, ref) for ref in record.get("sources") or ()]
            record["selection"] = self._selection_of(look, record["id"])
        elif record.get("kind") == "mark":
            decided = look.targeting(record["id"], ("mark_view", "mark_release"))[::-1]
            record["view"], record["released"] = (next((e for _s, e in decided if e["kind"] == k), None) for k in ("mark_view", "mark_release"))
        return record

    def _source_state(self, db, ref) -> Dict[str, Any]:
        """A frozen source reference plus what changed since: the account's basis stays what it was.

        ``current_revision``, ``later_corrections`` (after the cited revision), ``status_now`` (a
        draft's), ``folded_into`` and, while a telling holds it, ``held_by`` now, and ``missing`` when the record is not
        in this chronicle;
        ``revision_known`` is false when the cited revision is not one this journal holds.
        """
        state, db = {key: mapping(ref).get(key) for key in (*_SOURCE_FIELDS, "status")}, _lookups(db)
        found = self._get(db, state["id"] or "")
        if found is None:
            return {**state, "missing": True, "revision_known": False, "later_corrections": [], "current_revision": None,
                    "status_now": None, "folded_into": None}
        revisions = self._revisions(db, found["id"])
        known = state["revision"] in revisions
        later = revisions[revisions.index(state["revision"]) + 1:] if known else []
        part, held = db.under(found["id"])
        return {**state, "missing": False, "revision_known": known, "current_revision": revisions[-1],
                "later_corrections": later, "status_now": self._status(db, found), "folded_into": part,
                "nested_changes": self._nested_source_changes(db, found), **({"held_by": held} if held else {})}

    def _nested_source_changes(self, db, source) -> List[Dict[str, Any]]:
        """Changes inside retained account/telling/part sources, independent of current display or fold ownership.

        Account and telling edges retain exact cited revisions/statuses. Parts retain member IDs only, so their
        members' corrections and decisions are reported without inventing a revision read by the part.
        Visit only this source graph; a repeated node's immutable edges need expanding just once.
        """
        changes, todo, expanded, db = [], [(source, [])], set(), _lookups(db)
        while todo:
            parent, path = todo.pop()
            if parent["id"] in expanded:
                continue
            expanded.add(parent["id"])
            if parent["kind"] == "account":
                refs = parent.get("sources") or ()
            elif parent["kind"] == "telling":
                refs = [*parent["over"]["tellings"], *parent.get("cite", ())]
            elif parent["kind"] == "part":
                refs = [{"id": ident} for ident in (parent.get("covers") or {}).get("member_ids") or ()]
            else:
                continue
            via = [*path, parent["id"]]
            for ref in refs:
                member = self._get(db, ref["id"])
                if member is None:
                    continue
                revision = ref.get("revision")
                revisions = self._revisions(db, member["id"])
                later = (revisions[revisions.index(revision) + 1:] if revision in revisions else
                         revisions[1:] if revision is None else [])
                for _seq, event in db.targeting(member["id"], ("correction", "decision")):
                    if (event["kind"] == "correction" and event["id"] not in later
                            or event["kind"] == "decision" and revision is not None
                            and ref.get("status") == self._status(db, member)):
                        continue
                    changes.append({"source_id": member["id"], "kind": member["kind"], "room_id": member["room_id"],
                                    "via": via, "revision": revision, "event": event})
                todo.append((member, via))
        return changes

    def _selection_of(self, db, account_id) -> Optional[Dict[str, Any]]:
        """The latest selection of an account (the one that acts), or None while it was never selected."""
        selections = _lookups(db).targeting(account_id, ("selection",))
        if not selections:
            return None
        sequence, chosen = selections[-1]
        return {"id": chosen["id"], "shown": bool(chosen.get("shown")), "replaces": [str(r) for r in chosen.get("replaces") or ()],
                "reason": str(chosen.get("reason") or ""), "ts": chosen.get("ts"), "sequence": sequence}

    # --- the dialogue tail's facts: a projection of state/dialog.sqlite kept beside the journal's ------

    def tail_facts(self, source: Mapping[str, Any], *, terminal_only: bool = False,
                   after_pos=None) -> Optional[Tuple[Dict[str, Any], List[List[Any]]]]:
        """``(state, rows)`` of the stored facts of the chat rows after the legacy frontier (only those with a
        terminal status: ``terminal_only``), when they were projected from ``source`` (``memory_inventory`` names
        the dialogue store and frontier, projects the rows and checks the state's ``anchor``); rows
        ``[pos, seq, row_sha256, legacy, meta, terminal]`` by position."""
        held = self.tail_fact_pages(source, terminal_only=terminal_only, after_pos=after_pos)
        if held is None:
            return None
        state, pages = held
        rows = (list(row) for page in pages for row in (page.terminals() if terminal_only else page.rows())
                if after_pos is None or row[0] > after_pos)
        return state, sorted(rows, key=itemgetter(0))

    def tail_fact_pages(self, source: Mapping[str, Any], *, terminal_only=False, after_pos=None):
        """Matching index state and byte pages in dialogue order, with any position bound applied by the consumer."""
        snapshot = self._pinned()
        if snapshot is not None:
            pinned = snapshot.state("tail")
            if not isinstance(pinned, dict) or pinned.get("source") != source:
                return None  # incompatibility is already proved; do not fetch obsolete pages or sample a later fill
            if snapshot.holds_tail(terminal_only):
                return pinned, snapshot.tail_pages  # apply an additional position bound without reopening the index
        with self._index() as db:
            state = self._state(db, "tail")
            if (not isinstance(state, dict) or state.get("source") != source
                    or snapshot is not None and state != pinned):
                return None
            pages = _tail_rows(db, terminal_only, after_pos)
        return state, coordinate_pages(pages, _TAIL_PAGE)

    def tail_state(self, key: str = "tail") -> Any:
        with self._reading() as look:
            return look.state(key)

    def extend_tail(self, expected: Any, rows: Iterable[List[Any]], state: Dict[str, Any], *, replace: bool = False,
                    wait_sec: float = 0) -> bool:
        """Store projected tail rows and the ``state`` naming them in ONE index transaction, only while the stored
        state is still the ``expected`` one its writer read (compare-and-set: concurrent writers in several
        processes store each row once and never leave a hole). ``replace`` drops the stored rows first. A busy
        lock, a passive capture or a refused write leaves the rows for the next writer."""
        if self._passive_capture():
            return False
        rows = list(rows)  # packed before the lock: the facts as stored and each ordinary row's head (``chronicle_heads``)
        chunk = [[pos, seq, sha, None if legacy is None else _json(legacy), _json(meta), terminal]
                 for pos, seq, sha, legacy, meta, terminal in rows]
        packed, heads = _json(chunk) if chunk else None, derive(rows, chunk, state) if heads_enabled(self) else None
        try:
            with self._publishing(wait_sec) as db:
                if self._state(db, "tail") != expected:
                    return False
                if replace:
                    for statement in TAIL_RESET:
                        db.execute(statement)
                    db.execute(_TAIL_TERMINAL_INDEX)  # create on the empty replacement, never over the obsolete facts
                store_heads(db, expected, state, heads, replace=replace)  # beside the rows it adds next
                if packed:
                    db.execute(_TAIL_INSERT, (packed,))
                self._set_state(db, "tail", state)
                db.commit()
                return True
        except (TimeoutError, sqlite3.Error):
            return False

    # --- reads -------------------------------------------------------------------------------------

    @contextmanager
    def _reading(self, *, pinned: bool = True, pages: bool = False, record_id: Optional[str] = None,
                 consistent: bool = False):
        """Use captured facts or verify their offset for a wider read; ``consistent`` pins even a locked open."""
        snapshot = self._pinned()
        if snapshot is not None and pinned and not (self._exact_pages and snapshot.compact_pages and (
                pages or record_id is not None and snapshot.by_id.get(record_id, (None, None, None))[2] == "page")):
            yield snapshot
            return
        with self._index() as db:
            look = _IndexLookups(db)
            if snapshot is not None or consistent:
                if not db.in_transaction:  # the publisher-locked read path may not have begun a transaction
                    db.execute("BEGIN")
                if snapshot is not None and look.state("offset", 0) != snapshot.state("offset", 0):
                    raise OSError(f"The chronicle changed before the wider {'page' if pinned else 'seal'} read")
            yield look

    def get(self, record_id: str) -> Optional[Dict[str, Any]]:
        with self._reading(record_id=str(record_id)) as look:
            return look.get(record_id)

    def rejected_input(self, room_id: Any, unit_key: str, input_sha256: str,
                       light_binding: Mapping[str, Any]) -> bool:
        """A rejected helper attempt at this exact input/route, including old published drafts.

        Read the addressed room's indexed draft metadata and latest decision;
        never recreate a lost receipt or append published drafts to scan state.
        """
        with self._index() as db:
            rows = db.execute(
                "SELECT body FROM records WHERE room=? AND kind IN ('page','part') "
                "AND json_extract(body, '$.metadata.unit.key')=? "
                "AND json_extract(body, '$.metadata.input_sha256')=?",
                (str(room_id), unit_key, input_sha256))
            for (body,) in rows:
                record = json.loads(body)
                if ((record.get("metadata") or {}).get("light_binding") == dict(light_binding)
                        and self._status(db, record) == "rejected"):
                    return True
        return False

    def records(self, room_id: Any = None, *, kinds: Optional[Iterable[str]] = None, after_seq: int = 0,
                limit: Optional[int] = None, author_kind: Optional[str] = None, unfolded: bool = False) -> List[Dict[str, Any]]:
        """Stored records in order, filtered by the index (room, ``kinds``, author kind, unfolded); ``limit`` bounds the statement."""
        kinds = tuple(kinds or ())
        with self._reading(pages=not kinds or "page" in kinds) as look:
            return [{**_body(body), "sequence": seq} for seq, body in look.rows(
                room_id, kinds, after_seq, -1 if limit is None else int(limit), author_kind, unfolded)]

    def interpret(self, records: Iterable[Mapping[str, Any]], *, revision: Optional[str] = None,
                  sources: bool = True) -> List[Dict[str, Any]]:
        """Interpret the caller's records, preserving any selected subset, with corrections from one read cut."""
        with self._reading() as look:
            return [self._interpret(look, record, revision=revision, sources=sources) for record in records]

    def interpreted(self, room_id: Any = None, *, kinds: Iterable[str] = (), after_seq: int = 0,
                    limit: Optional[int] = None, author_kind: Optional[str] = None, unfolded: bool = False,
                    sources: bool = True) -> List[Dict[str, Any]]:
        """``records`` interpreted in the same one read: a listing costs one index open, never one per record."""
        kinds = tuple(kinds)
        with self._reading(pages=not kinds or "page" in kinds) as look:
            return [self._interpret(look, {**_body(body), "sequence": seq}, sources=sources) for seq, body in look.rows(
                room_id, kinds, after_seq, -1 if limit is None else int(limit), author_kind, unfolded)]

    def targeting(self, record_id: Any, kinds: Iterable[str], *, after_seq: int = 0,
                  limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """At most ``limit`` records of ``kinds`` aimed at one record after ``after_seq``: addressed, never its room's."""
        with self._index() as db:  # an extension's read, outside any capture
            return [{**body, "sequence": seq} for seq, body in
                    _IndexLookups(db).targeting(record_id, tuple(kinds), after_seq, -1 if limit is None else int(limit))]

    def rooms(self, *, after_room: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Rooms holding records in room-id order (the host's room ``""`` first), after ``after_room`` when named."""
        with self._index() as db:
            return [{"room_id": room, "records": count, "newest_sequence": newest, "head": _IndexLookups(db).head(room)}
                    for room, count, newest in db.execute("SELECT room,COUNT(*),MAX(sequence) FROM records WHERE ? IS NULL "
                                                          "OR room>? GROUP BY room ORDER BY room LIMIT ?",
                                                          (after_room, after_room, -1 if limit is None else int(limit)))]

    def telling_selections(self, record_ids: Iterable[Any]) -> Dict[str, List[Dict[str, Any]]]:
        """Per record, the ``told_map`` entries that decide whether an account tells it in the common view: the acting
        shown selections naming it (the ``told`` projection) and, for an account, its own; indexed, never every one."""
        out: Dict[str, List[Dict[str, Any]]] = {str(ident): [] for ident in record_ids}
        with self._index() as db:
            for record, account, seq in db.execute("SELECT record,account,sequence FROM told WHERE record IN "
                                                   "(SELECT value FROM json_each(?))", (_json(sorted(out)),)):
                out[record].append({"id": account, "selection_sequence": seq, "replaces": [record]})
            for ident, entries in out.items():
                own = self._selection_of(db, ident)
                entries += [{"id": ident, "selection_sequence": own["sequence"], "replaces": []}] if own and own["shown"] else []
        return out

    def room_records(self, room_id: Any, *, after_seq: int = 0,
                     kinds: Iterable[str] = STORY_KINDS) -> List[Dict[str, Any]]:
        """A room's (``None``: every room's) pages, parts, accounts, notes, legacy sections and gaps (of ``kinds``),
        without rejected drafts and candidates, in publication order.

        Each is interpreted (``_interpret``): ``current_text`` with the mind's corrections under
        the original, ``revision``, ``corrections``, ``status`` for pages and parts and ``folded_into``.
        """
        return [r for r in self.interpreted(room_id, kinds=kinds, after_seq=after_seq)
                if r.get("status") not in ("rejected", "candidate")]

    def pages_of_room(self, room_id: Any) -> List[Dict[str, Any]]:
        """Effective pages and parts of a room, interpreted, in story order."""
        with self._reading(pages=True) as look:
            rows = [{**_body(body), "sequence": seq} for seq, body in look.rows(room_id, ("page", "part"))]
            cache: Dict[str, Tuple[Any, ...]] = {}
            effective = [r for r in (self._interpret(look, row) for row in rows) if r.get("status") not in ("rejected", "candidate")]
            return sorted(effective, key=lambda r: self._order_key(look, r, cache))

    def accounts(self) -> List[Dict[str, Any]]:
        """Every account, interpreted (sources with their later changes, the acting selection), in publication order."""
        return self.interpreted(kinds=("account",))

    def folded_members(self, part_id: Any) -> List[str]:
        """Every record an acting part folds, through nested parts; withdrawn parts fold nothing (no body read whole)."""
        with self._reading() as look:
            out, todo = [], [str(part_id)]
            while todo:
                parent = todo.pop(0)
                members = [member for member in look.members_of(parent) if look.part_of(member) == parent]
                out += members
                todo += members
            return out

    def row_holders(self, rooms: Mapping[Any, Iterable[Any]]) -> Dict[Tuple[str, str], str]:
        """``(room, row ref) -> the acting record that seals it``, for the refs named, each in its room (``page_rows``):
        indexed, never a room's whole seal."""
        with self._index() as db:
            return {(str(room), ref): holder for room, refs in rooms.items() for ref, holder in db.execute(
                "SELECT row_ref,page_id FROM page_rows WHERE room=? AND row_ref IN (SELECT value FROM json_each(?))",
                (str(room), _json([str(ref) for ref in refs])))}

    def holder_of(self, record_id: Any) -> Optional[str]:
        """The one acting record that stands over this one in the story (``_holders``), or None while it stands at
        the top: a withdrawn holder and a pending offer hold nothing."""
        with self._reading() as look:
            return next(iter(self._holders(look, record_id)), None)

    def held_members(self, holder_id: Any) -> List[str]:
        """Every record that stands under this one, through nested holders, each once and under its one holder
        (``holder_of``): a telling's members, a part's, and the records a shown account tells."""
        with self._reading() as look:
            out, todo = [], [str(holder_id)]
            while todo:
                parent = todo.pop(0)
                own = self._selection_of(look, parent)
                named = [*look.members_of(parent), *(own["replaces"] if own and own["shown"] else ())]
                members = [member for member in dict.fromkeys(named)
                           if member not in out and self._holders(look, member)[:1] == [parent]]
                out += members
                todo += members
            return out

    def acting_pages(self, room_id: Any = None) -> List[Dict[str, Any]]:
        """The acting pages (one room's), in publication order: those whose rows a seal holds, folded ones too,
        with their author's kind, publication time and covered period's end, and no body read whole."""
        with self._reading() as look:
            return [{"room_id": room, "id": ident, "author_kind": kind, "ts": ts, "covered_end": end}
                    for _seq, room, ident, kind, ts, end in look.acting_pages(room_id)]

    def acting_parts(self) -> int:
        """How many parts act (fold their members, and no pending candidate): every room's, folded ones too."""
        with self._reading() as look:
            return sum(self._status(look, {"id": ident, "kind": "part", "author": {"kind": kind},
                                           "metadata": {"candidate": candidate}}) not in ("rejected", "candidate")
                       for ident, kind, candidate in look.acting_parts())

    def waiting_drafts(self) -> List[Tuple[str, str, str]]:
        """``(room, published, id)`` of each acting helper draft no decision of mine met (a retired candidate is none,
        and neither is a telling offered: an offer acts on nothing and returns in its author's result)."""
        with self._reading() as look:
            # Only a helper's record can be a draft (``undecided``): the inventory's author kind skips the rest.
            records = [({"room_id": room, "ts": ts}, {"id": i, "kind": "page", "author": {"kind": k}})
                       for _s, room, i, k, ts, _e in look.acting_pages() if k == "helper"]
            records += [(None, {"id": i, "kind": "part", "author": {"kind": k}, "metadata": {"candidate": c}})
                        for i, k, c in look.acting_parts() if k == "helper"]
            records += [({"room_id": room, "ts": ts}, {"id": i, "kind": "telling", "author": {"kind": "helper"},
                                                       "metadata": {"candidate": c}})
                        for _s, room, i, ts, c in look.helper_tellings()]
            drafts = [(facts or look.get(record["id"]) or {}, record["id"]) for facts, record in records
                      if self._status(look, record) == "draft"]
            return [(str(facts.get("room_id") or ""), str(facts.get("ts") or ""), ident) for facts, ident in drafts]

    def sealed_row_refs(self, room_id: Any) -> set:
        """Row refs (``row_sha256`` and ``note:<id>``) the room's acting pages seal; the rest is open."""
        snapshot = self._pinned()
        if snapshot is not None and snapshot.holds_seals(room_id):
            return snapshot.sealed(room_id)
        with self._reading(pinned=False) as look:
            return look.sealed(room_id)

    def active_marks(self, room_id: Any = None, include_global: bool = True) -> List[Dict[str, Any]]:
        """A room's acting marks (and the global ones); ``room_id=None`` is every room's."""
        with self._reading() as look:
            return [json.loads(body) for body in look.marks(room_id, include_global)]

    def newest_sequence(self) -> int:
        """The newest record's sequence the reads reflect: a pinned capture's own, else the index's."""
        snapshot = self._pinned()
        if snapshot is not None:
            return snapshot.records[-1][0] if snapshot.records else 0
        with self._index() as db:
            return db.execute("SELECT COALESCE(MAX(sequence),0) FROM records").fetchone()[0]

    def mark_changes(self, after: int) -> Tuple[List[Dict[str, Any]], int]:
        """``(changes, newest)`` from one read of the index: the marks, view changes and releases after sequence
        ``after``, oldest first, each with ``mark``, the marked record as it stood then (its visibility as of that
        change), and the newest sequence, where the next read starts (``mark_anchors.append_mark_changes``)."""
        with self._index() as db:
            look = _IndexLookups(db)
            newest = db.execute("SELECT COALESCE(MAX(sequence),0) FROM records").fetchone()[0]
            changes = []
            for seq, body in look.rows(None, ("mark", "mark_view", "mark_release"), after):
                change = {**json.loads(body), "sequence": seq}
                mark = change if change["kind"] == "mark" else look.get(change.get("target_id")) or {}
                views = [view for at, view in look.targeting(mark.get("id", ""), ("mark_view",)) if at <= seq]
                changes.append({**change, "mark": {**mark, **({"visibility": views[-1]["visibility"]} if views else {})}})
            return changes, newest

    def observation_snapshot(self, boundary: Optional[Dict[str, Any]] = None, *, limit: Optional[int] = None):
        """New immutable records (the first ``limit`` of them) plus the newest position, under one read lock.

        Without a previous position, establish a baseline using only the index;
        the caller discloses that earlier changes were not inventoried.
        """
        with self._index() as db:
            latest = db.execute("SELECT sequence,id FROM records ORDER BY sequence DESC LIMIT 1").fetchone()
            current = {"sequence": latest[0] if latest else 0, "record_id": latest[1] if latest else None}
            if boundary is None:
                return [], current
            sequence = boundary.get("sequence")
            if type(sequence) is not int or sequence < 0:
                raise ValueError("invalid accepted memory sequence")
            anchor = db.execute("SELECT id FROM records WHERE sequence=?", (sequence,)).fetchone()
            if sequence and (not anchor or anchor[0] != boundary.get("record_id")):
                raise ValueError("accepted memory boundary no longer matches source")
            rows = db.execute("SELECT sequence,body FROM records WHERE sequence>? ORDER BY sequence LIMIT ?", (sequence, -1 if limit is None else int(limit)))
            return [{**json.loads(body), "sequence": seq} for seq, body in rows], current

    def scan_state(self) -> Dict[str, Any]:
        with self._reading() as look:
            return look.state("scan", {})

    def activation(self) -> Optional[Dict[str, Any]]:
        with self._reading() as look:
            return look.state("activation")

    def ensure_activated(self, *, wait: bool = False) -> Dict[str, Any]:
        """The activation receipt, importing the legacy dialogue memory once (``chronicle_import``)."""
        from ouroboros.chronicle_import import ensure_activated

        return ensure_activated(self, wait=wait)


class ChronicleViewReader(ChronicleStore):
    """Internal view composition: page text, states and seals without ordered ``covers.rows``."""

    _exact_pages = False
