"""Record frames and the page fields used by an automatic chronicle view.

``records`` still holds every exact body. The optional SQLite page projection removes
one redundant row-ref array from the view's input, not a record, a seal or a room.
Missing projections fall back to the original on the same read cut.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any, List


# Keep headers and raw body bytes in the same frame. Non-TEXT keeps SQLite's JSON handling (including BLOB errors).
_RECORD_FRAME = ("CAST(COALESCE(group_concat(CASE WHEN typeof(body)='text' THEN "
                 "json_array(sequence,id,kind,room,target,length(CAST(body AS BLOB)))||char(10)||body "
                 "ELSE json_array(sequence,id,kind,room,target,body,-1)||char(10) END,''),'') AS BLOB), "
                 "max(sequence), count(*)")
_RECORD_PAGE_BY_SEQUENCE = "WHERE records.sequence>? ORDER BY records.sequence LIMIT ?"
RECORD_PAGE_SQL = (f"SELECT /* chronicle_record_page */ {_RECORD_FRAME} "
                   f"FROM (SELECT * FROM records {_RECORD_PAGE_BY_SEQUENCE})")
# Join by record rowid, only for pages. COALESCE does not pull the original overflow body for a projected row.
RECORD_PAGE_VIEW_SQL = (f"SELECT /* chronicle_record_page_view */ {_RECORD_FRAME} FROM ("
                        "SELECT records.sequence,records.id,kind,room,target,coalesce(view_body,body) AS body "
                        "FROM records LEFT JOIN page_view ON page_view.sequence=records.sequence AND kind='page' "
                        f"{_RECORD_PAGE_BY_SEQUENCE})")

# The seal, not the projection, still decides whether a page acts (folded pages count too).
_ACTING = "WHERE kind='page' AND EXISTS (SELECT 1 FROM page_rows WHERE page_id=records.id)"
_ACTING_FRAME = ("json_array({row}sequence,{row}room,{row}id,json_extract({row}body,'$.author.kind'),"
                 "json_extract({row}body,'$.ts'),json_extract({row}body,'$.covers.ts_span.end'))")
_PAGE_FRAME = _ACTING_FRAME.format(row="records.")
ACTING_PAGES = f"SELECT /* chronicle_acting_pages */ json_group_array({_PAGE_FRAME}) FROM records {_ACTING}"
ACTING_PAGES_VIEW = ("SELECT /* chronicle_acting_pages_view */ '['||coalesce(group_concat("
                     f"coalesce(acting_header,{_PAGE_FRAME})), '')||']' FROM records "
                     f"LEFT JOIN page_view ON page_view.sequence=records.sequence {_ACTING}")

PAGE_VIEW_AVAILABLE = "EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='page_view')"


def acting_page_text(db, room=None, *, projected=None):
    """Acting-page tuples from the same transaction; older indexes have no projection table."""
    scope, args = ("", ()) if room is None else (" AND records.room=?", (str(room),))
    if projected is not False:
        try:
            return db.execute(ACTING_PAGES_VIEW + scope, args).fetchone()[0]
        except sqlite3.OperationalError as exc:
            if projected is not None or str(exc) != "no such table: page_view":
                raise  # contention, corruption or malformed data are not an older schema
    return db.execute(ACTING_PAGES + scope, args).fetchone()[0]


# JSON1 sees only canonical record TEXT here. Historical unusual shapes continue through the original body,
# rather than making a new projection error fail their publication or replay. An explicit count (even null) stays.
_VALID_PAGE = ("CASE WHEN typeof({row}body)='text' AND json_valid({row}body) "
               "THEN json_type({row}body,'$.covers.rows')='array' ELSE 0 END")
_PROJECT_PAGE = ("{row}sequence,json_remove(json_insert({row}body,'$.covers.count',"
                 "json_array_length({row}body,'$.covers.rows')),'$.covers.rows')," + _ACTING_FRAME)

_REOPEN_FILL = ("UPDATE state SET value=CAST({sequence}-1 AS TEXT) WHERE key='page_view_backfill' "
                "AND (CAST(value AS INTEGER)<0 OR CAST(value AS INTEGER)>={sequence});")
PAGE_VIEW_RESET = "DELETE FROM page_view; INSERT INTO state VALUES ('page_view_backfill','-1');"
# Triggers only invalidate. Older binaries can insert their original shapes, reset records or amend a local
# index without running any new JSON parser. Only our writer derives page views; an absent row reads the original.
PAGE_VIEW_SCHEMA = f"""
    CREATE TABLE IF NOT EXISTS page_view (
        sequence INTEGER PRIMARY KEY, view_body TEXT NOT NULL, acting_header TEXT NOT NULL);
    CREATE TRIGGER IF NOT EXISTS page_view_insert AFTER INSERT ON records WHEN NEW.kind='page'
        BEGIN DELETE FROM page_view WHERE sequence=NEW.sequence;
              {_REOPEN_FILL.format(sequence='NEW.sequence')} END;
    CREATE TRIGGER IF NOT EXISTS page_view_delete AFTER DELETE ON records WHEN OLD.kind='page'
        BEGIN DELETE FROM page_view WHERE sequence=OLD.sequence; END;
    CREATE TRIGGER IF NOT EXISTS page_view_update AFTER UPDATE ON records WHEN OLD.kind='page' OR NEW.kind='page'
        BEGIN DELETE FROM page_view WHERE sequence IN (OLD.sequence,NEW.sequence);
              {_REOPEN_FILL.format(sequence='min(OLD.sequence,NEW.sequence)')} END;
"""

_PROJECT = ("INSERT OR REPLACE INTO page_view SELECT " + _PROJECT_PAGE.format(row="records.")
            + " FROM records WHERE kind='page' AND ")
_FILL_MISSING = (_PROJECT + "records.sequence>? AND records.sequence<=? AND CASE WHEN NOT EXISTS("
                 "SELECT 1 FROM page_view WHERE page_view.sequence=records.sequence) THEN "
                 + _VALID_PAGE.format(row="records.") + " ELSE 0 END")
_FILL_BATCH = 1_000  # bounded index maintenance, not a bound on visible records


def store_page_view(db, sequence):
    """Derive one native page view in the transaction that inserts its exact record."""
    db.execute(_PROJECT + "records.sequence=? AND " + _VALID_PAGE.format(row="records."), (sequence,))
    # An automatic append is above every earlier record. The trigger may have reopened just this page;
    # never retire a cursor further back. Backfill would skip the same ineligible bodies as _PROJECT.
    db.execute("UPDATE state SET value='-1' WHERE key='page_view_backfill' AND value=?", (str(sequence - 1),))


def backfill_page_views(db) -> None:
    """Advance a bounded old-index suffix and its cursor together under the existing writer lock.

    A passive reader never calls this, and an interrupted fill leaves exact fallback bodies. New inserts
    already project themselves; retiring this cursor or rolling back the body cannot make an old view current.
    """
    row = db.execute("SELECT value FROM state WHERE key='page_view_backfill'").fetchone()
    after = int(row[0]) if row else 0
    if after < 0:
        return
    last, size = db.execute("SELECT max(sequence),count(*) FROM (SELECT sequence FROM records WHERE sequence>? "
                            "ORDER BY sequence LIMIT ?)", (after, _FILL_BATCH)).fetchone()
    if last is not None:
        db.execute(_FILL_MISSING, (after, last))
    db.execute("INSERT OR REPLACE INTO state VALUES ('page_view_backfill',?)", (str(last if size == _FILL_BATCH else -1),))
    db.commit()


def decode_record_page(page: bytes) -> List[List[Any]]:
    """Each UTF-8 frame is a JSON header with a final byte count, LF, and that many raw body bytes."""
    data, offset, headers, bodies = memoryview(page), 0, [], []
    while offset < len(page):
        end = page.index(b"\n", offset)
        size = int(page[page.rindex(b",", offset, end) + 1:end - 1])
        headers.append(page[offset:end])
        start = end + 1
        offset = start + max(0, size)
        if offset > len(page):
            raise ValueError("truncated chronicle record page")
        bodies.append(None if size < 0 else str(data[start:offset], "utf-8", "surrogatepass"))
    rows = json.loads(b"[" + b",".join(headers) + b"]")  # one small JSON decode per page, even with short records
    for row, body in zip(rows, bodies):
        if body is None:  # -1 marks a non-TEXT value already encoded in the header by SQLite
            row.pop()
        else:
            row[-1] = body
    return rows
