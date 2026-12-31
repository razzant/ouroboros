"""The dense form of a finished task's call container: version 2 of the same file, its reader and its fold.

While a task lives its container is made for writing (``task_source_store``): every digest stands as text in several
tables and each piece is compressed alone. When its records have rested, the maintenance job ``call_records``
(``call_record_fold``) gives them this form in the same file, in one SQLite transaction. ``frame``: XZ streams of at most
``FRAME_BYTES`` of raw text, together one raw stream. ``record``: every body by the digest and kind of its row name
(``observability.call_body_name``), the digest of the stored bytes where the name is another one (a request view's
skeleton is named by its whole; empty otherwise), its size and its place in the stream: a start, or a JSON list of
``[start, size]`` where bodies share pieces. ``card``: the card files that moved in (``call_cards``): file name, digest,
size, start and the file's own time; no list or search of bodies sees them. ``meta.origin``: where the former rows'
category, first call and time lie, one JSON line a row. The ordinary tables stay, empty: a late write adds its rows there
as ever, a read looks at them first, and the next fold takes them in. ``user_version`` 2 says all this to this module's
readers, ``meta.schema_version`` 2 makes an older body refuse the file by its type.

``python3 task_source_dense.py CONTAINER FOLDER [NAME ...]`` needs nothing but Python: it writes a finished task's records,
or the named ones, as plain files into FOLDER, a card under its file name, a body as ``<sha256>.<kind>``, a request whole
(a message it shares can lie beside the containers, in ``blobs/``). One that does not come out whole is named, exit code 1.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import lzma
import os
import pathlib
import re
import sqlite3
import sys
import zlib
from collections import OrderedDict
from functools import partial
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

SCHEMA_VERSION = 2
APPLICATION_ID = 0x4F555453  # 'OUTS': every container of ``task_source_store``, in either form
FRAME_BYTES = 4 << 20  # raw text of one XZ stream: what a read of one record decodes, unless it spans several
CARD_FRAME_BYTES = 1 << 20  # of cards: small, much alike and read one at a time
_FRAMES_HELD = 4  # decoded frames a reading connection keeps: a request view reads its parts in about their stored order
_FRAMES_PROVED = 16  # decoded frames the fold keeps while it reads every record back
_PRESET = 6
KINDS = ("json", "txt", "bin", "json.shared")  # a record's kind is its position here; append only
_TABLES = {
    "frame": "(start INTEGER PRIMARY KEY, size INTEGER NOT NULL, payload BLOB NOT NULL)",
    "record": "(sha256 BLOB NOT NULL, kind INTEGER NOT NULL, stored BLOB NOT NULL, size INTEGER NOT NULL, at NOT NULL, "
              "PRIMARY KEY (sha256, kind)) WITHOUT ROWID",
    "card": "(name TEXT PRIMARY KEY, sha256 BLOB NOT NULL, size INTEGER NOT NULL, start INTEGER NOT NULL, "
            "mtime_ns INTEGER NOT NULL) WITHOUT ROWID",
}
Extent = Tuple[int, int]


# ---- reading ---------------------------------------------------------------------------------

def here(conn: sqlite3.Connection) -> bool:
    """Whether this container holds dense records. Asked again by every read that misses among the ordinary rows: a fold
    may have moved them since the connection opened."""
    return conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def may_hold_cards(head: bytes) -> bool:
    """Whether the file that begins with HEAD has to be opened to look for a card: all that a look for a card that is
    nowhere costs a task in work. False for an empty file and an ordinary container. This form, a newer one, a damaged file
    or one that an old body left in WAL mode (its header can lag) is the open's to judge. The caller reads HEAD, through
    ``store._read_header`` where this process may be writing a container (a plain close would drop its locks)."""
    ordinary = b"SQLite format 3\0", b"\1\1", bytes(4), APPLICATION_ID.to_bytes(4, "big")  # its journal is a rollback one
    return bool(head) and (head[:16], head[18:20], head[60:64], head[68:72]) != ordinary


def record_key(name: str) -> Optional[Tuple[bytes, int]]:
    """The record a container row's name (``<sha256>.<kind>``) addresses; ``None`` for a name of another shape."""
    digest, _, kind = str(name).partition(".")
    if len(digest) != 64 or digest.strip("0123456789abcdef") or kind not in KINDS:
        return None
    return bytes.fromhex(digest), KINDS.index(kind)


def _frame(conn: sqlite3.Connection, at: int, table: str = "frame", keep: int = _FRAMES_HELD) -> Tuple[int, bytes]:
    """The decoded frame that holds raw position AT, and its start; ``ValueError`` when none does or it does not decode."""
    held: "OrderedDict[int, bytes]" = conn.__dict__.setdefault("_dense_frames", OrderedDict())
    row = conn.execute(f"SELECT start, size FROM {table} WHERE start <= ? ORDER BY start DESC LIMIT 1", (at,)).fetchone()
    if row is None or not row[0] <= at < row[0] + row[1] or not 0 < row[1] <= FRAME_BYTES:
        raise ValueError(f"dense container failed verification: no frame holds position {at}")
    start, size = int(row[0]), int(row[1])
    if start in held:
        held.move_to_end(start)
        return start, held[start]
    payload = conn.execute(f"SELECT payload FROM {table} WHERE start = ?", (start,)).fetchone()[0]
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
    try:
        raw = decoder.decompress(payload, size + 1)  # never more than the frame says, whatever the stream would give
        raw += decoder.decompress(b"", 1) if not decoder.eof and len(raw) == size else b""
    except (lzma.LZMAError, EOFError, TypeError) as exc:
        raise ValueError(f"dense container failed verification: frame {start} does not decode") from exc
    if len(raw) != size or not decoder.eof:
        raise ValueError(f"dense container failed verification: frame {start} has another size")
    held[start] = raw
    while len(held) > keep:
        held.popitem(last=False)
    return start, raw


def _extents(at: Any, size: int) -> List[Extent]:
    return [(at, size)] if type(at) is int else [(int(start), int(length)) for start, length in json.loads(at)]


def _verified(conn: sqlite3.Connection, name: str, stored: str, size: int, at: Any, **frames: Any) -> Iterator[bytes]:
    """The stored bytes that lie at AT, in chunks; ``ValueError`` at their end unless they are SIZE long and hash to STORED."""
    hasher, total = hashlib.sha256(), 0
    for position, left in _extents(at, size):
        while left > 0:
            start, raw = _frame(conn, position, **frames)
            chunk = raw[position - start:position - start + left]
            position, left, total = position + len(chunk), left - len(chunk), total + len(chunk)
            hasher.update(chunk)
            yield chunk
    if total != size or hasher.hexdigest() != stored:
        raise ValueError(f"source {name} failed sha256 verification: size {total}/{size}, sha {hasher.hexdigest()}/{stored}")


def snapshot(conn: sqlite3.Connection, name: str) -> Optional[Tuple[int, str, Iterator[bytes]]]:
    """``(size, sha256 of the stored bytes, their chunks)`` of the dense record NAME, as
    ``task_source_store._read_snapshot_chunks`` answers for a row; ``None`` when the container holds no such record."""
    key = record_key(name)
    row = conn.execute("SELECT stored, size, at FROM record WHERE sha256 = ? AND kind = ?", key).fetchone() \
        if key and here(conn) else None
    if row is None:
        return None
    stored, size = (bytes(row[0]) or key[0]).hex(), int(row[1])
    return size, stored, _verified(conn, name, stored, size, row[2])


def held(conn: sqlite3.Connection, names: Iterable[str]) -> set:
    """Which of NAMES are dense records here; no byte of them is read."""
    return {name for name in names if (key := record_key(name)) and conn.execute(
        "SELECT 1 FROM record WHERE sha256 = ? AND kind = ?", key).fetchone()} if here(conn) else set()


def rows(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """Every dense record as the row of the ``source`` table it was."""
    if not here(conn):
        return []
    found: Dict[str, Dict[str, Any]] = {}
    for start, size, digest in json.loads(conn.execute("SELECT value FROM meta WHERE key = 'origin'").fetchone()[0]):
        text = b"".join(_verified(conn, "origin", digest, size, start))
        for name, category, source_id, stored_at in map(json.loads, text.decode("utf-8").splitlines()):
            key = record_key(name)
            stored, length = conn.execute("SELECT stored, size FROM record WHERE sha256 = ? AND kind = ?", key).fetchone()
            found[name] = {"rel_path": name, "category": category, "source_id": source_id, "stored_at": stored_at,
                           "size": int(length), "sha256": (bytes(stored) or key[0]).hex(),
                           "retired_at": None, "retired_reason": None, "retired_note": None}
    return list(found.values())


def cards(conn: sqlite3.Connection) -> Dict[str, Tuple[int, int]]:
    """The card files that moved in: ``{file name: (mtime_ns, size)}``."""
    return {str(row[0]): (int(row[1]), int(row[2])) for row in conn.execute("SELECT name, mtime_ns, size FROM card")} \
        if here(conn) else {}


def card_fact(conn: sqlite3.Connection, name: str) -> Optional[Tuple[str, int, int]]:
    """``(sha256, size, place in the stream)`` of the card file so named; ``None`` when it did not move in."""
    row = conn.execute("SELECT sha256, size, start FROM card WHERE name = ?", (name,)).fetchone() if here(conn) else None
    return None if row is None else (bytes(row[0]).hex(), int(row[1]), int(row[2]))


def card(conn: sqlite3.Connection, name: str) -> Optional[bytes]:
    """The verified bytes of the card file so named; ``None`` when it did not move in."""
    fact = card_fact(conn, name)
    return None if fact is None else b"".join(_verified(conn, name, *fact))


# ---- the fold --------------------------------------------------------------------------------

class Fold:
    """The dense form of a container's ordinary rows and of card files, prepared in this connection's temporary tables,
    where it holds no lock and no reader sees it; ``adopt`` puts it in the ordinary rows' place in one transaction."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn, self._pending, self._origin = conn, bytearray(), []
        last = conn.execute("SELECT start + size FROM frame ORDER BY start DESC LIMIT 1").fetchone() if here(conn) else None
        self.size = int(last[0]) if last else 0
        for table, columns in _TABLES.items():
            conn.execute(f"DROP TABLE IF EXISTS temp.new_{table}")
            conn.execute(f"CREATE TEMP TABLE new_{table} {columns}")

    def add(self, raw: bytes, frame_bytes: int = FRAME_BYTES) -> Extent:
        """Append raw text to the stream; its place."""
        self._pending += raw
        self.size += len(raw)
        while len(self._pending) >= frame_bytes:
            self._store(frame_bytes)
        return self.size - len(raw), len(raw)

    def close_frame(self) -> None:
        """End the frame here: what follows is of another nature and read apart."""
        if self._pending:
            self._store(len(self._pending))

    def _store(self, size: int) -> None:
        start, text = self.size - len(self._pending), bytes(self._pending[:size])
        del self._pending[:size]
        packed = lzma.compress(text, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, filters=[
            {"id": lzma.FILTER_LZMA2, "preset": _PRESET, "dict_size": max(4096, size)}])
        self._conn.execute("INSERT INTO temp.new_frame VALUES (?, ?, ?)", (start, size, packed))

    def record(self, name: str, stored: str, size: int, extents: Iterable[Extent], origin: Iterable[str]) -> None:
        """Name a record: its row name, digest and size of its stored bytes, where they lie, in order, and the row's own
        category, first call and time."""
        key, joined = record_key(name), []
        for at, length in extents:
            if joined and sum(joined[-1]) == at:
                joined[-1][1] += length
            elif length:
                joined.append([at, length])
        if key is None or sum(length for _, length in joined) != size:
            raise ValueError(f"not a whole call record: {name!r}")
        self._conn.execute("INSERT INTO temp.new_record VALUES (?, ?, ?, ?, ?)", (
            *key, b"" if bytes.fromhex(stored) == key[0] else bytes.fromhex(stored), size,
            joined[0][0] if len(joined) == 1 else json.dumps(joined, separators=(",", ":"))))
        self._origin.append(json.dumps([name, *origin], separators=(",", ":")))

    def card(self, name: str, raw: bytes, mtime_ns: int) -> None:
        """Take a card file in."""
        start, size = self.add(raw, CARD_FRAME_BYTES)
        self._conn.execute("INSERT INTO temp.new_card VALUES (?, ?, ?, ?, ?)",
                           (name, hashlib.sha256(raw).digest(), size, start, int(mtime_ns)))

    def anything(self) -> bool:
        """Whether there is anything to adopt."""
        return self._conn.execute("SELECT 1 FROM temp.new_frame LIMIT 1").fetchone() is not None

    def finish(self, should_stop: Callable[[], bool]) -> bool:
        """Close the stream and read every prepared record and card back from it, in about its order, by digest and size;
        False once the job must stop. A difference is a ``ValueError``: nothing is adopted."""
        self.close_frame()
        text = "\n".join(self._origin).encode("utf-8")
        self._origin = [[*self.add(text), hashlib.sha256(text).hexdigest()]] if text else []
        self.close_frame()
        self._conn.__dict__.pop("_dense_frames", None)
        found = [((bytes(stored) or bytes(sha256)).hex(), size, at) for sha256, stored, size, at in
                 self._conn.execute("SELECT sha256, stored, size, at FROM temp.new_record")]
        found += [(bytes(sha256).hex(), size, start) for sha256, size, start in
                  self._conn.execute("SELECT sha256, size, start FROM temp.new_card")]
        found += [(digest, size, start) for start, size, digest in self._origin]
        for digest, size, at in sorted(found, key=lambda row: (_extents(row[2], row[1]) or [(0, 0)])[0]):
            if should_stop():
                return False
            for _chunk in _verified(self._conn, digest, digest, size, at, table="temp.new_frame", keep=_FRAMES_PROVED):
                pass
        self._conn.__dict__.pop("_dense_frames", None)
        return True

    def adopt(self) -> None:
        """Inside the caller's write transaction: the ordinary rows go and the prepared ones take their place."""
        conn, earlier = self._conn, None
        if here(conn):
            earlier = conn.execute("SELECT value FROM main.meta WHERE key = 'origin'").fetchone()
        for table in ("span", "source", "piece"):  # first, so that the frames fill the pages they leave
            conn.execute(f"DELETE FROM main.{table}")
        for table, columns in _TABLES.items():
            conn.execute(f"CREATE TABLE IF NOT EXISTS main.{table} {columns}")
            conn.execute(f"INSERT OR REPLACE INTO main.{table} SELECT * FROM temp.new_{table} ORDER BY 1, 2")
            if conn.execute(f"SELECT (SELECT COUNT(*) FROM temp.new_{table}) - (SELECT COUNT(*) FROM temp.new_{table} "
                            f"NATURAL JOIN main.{table})").fetchone()[0]:
                raise ValueError(f"table {table} changed on its way into the container")
        conn.executemany("INSERT OR REPLACE INTO main.meta (key, value) VALUES (?, ?)", (
            ("schema_version", str(SCHEMA_VERSION)),
            ("origin", json.dumps([*(json.loads(earlier[0]) if earlier else ()), *self._origin]))))
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def leave(conn: sqlite3.Connection, version: int) -> None:
    """Inside the caller's write transaction, its ordinary rows written again: the container is of VERSION, as before."""
    for table in _TABLES:
        conn.execute(f"DROP TABLE main.{table}")
    conn.execute("DELETE FROM main.meta WHERE key = 'origin'")
    conn.execute("INSERT OR REPLACE INTO main.meta (key, value) VALUES ('schema_version', ?)", (str(version),))
    conn.execute("PRAGMA user_version = 0")


# ---- by hand ---------------------------------------------------------------------------------

class _Reader(sqlite3.Connection):
    """A connection that can keep decoded frames."""


def by_hand(place: Any) -> sqlite3.Connection:
    """The container at PLACE, opened to read by a program that loads nothing else of the product."""
    return sqlite3.connect(f"{pathlib.Path(place).absolute().as_uri()}?mode=ro", uri=True, factory=_Reader)


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    conn, folder, wanted, written, failed = by_hand(argv[0]), pathlib.Path(argv[1]), set(argv[2:]), 0, []
    blobs = pathlib.Path(argv[0]).absolute().parent.parent / "blobs"
    folder.mkdir(parents=True, exist_ok=True)

    def body(name: str) -> bytes:
        found = snapshot(conn, name)
        return gzip.decompress((blobs / f"{name}.gz").read_bytes()) if found is None else b"".join(found[2])

    def whole(name: str) -> bytes:
        if not name.endswith(".shared"):
            return body(name)  # such words as below are the record's own there
        raw = re.sub(rb'\{"\$shared": ?"([0-9a-f]{64})"\}', lambda part: body(f"{part[1].decode()}.json"), body(name))
        if hashlib.sha256(raw).hexdigest() != name[:64]:
            raise ValueError("its parts do not make it whole")
        return raw

    def save(name: str, read: Callable[[], bytes], mtime_ns: Optional[int] = None) -> int:
        if argv[2:] and name not in wanted:
            return 0
        wanted.discard(name)
        try:
            (folder / name).write_bytes(read())
            if mtime_ns is not None:
                os.utime(folder / name, ns=(mtime_ns, mtime_ns))
            return 1
        except (OSError, EOFError, ValueError, zlib.error) as exc:
            failed.append(name)
            print(f"{name}: {exc}")
            return 0

    for name, (mtime_ns, _) in cards(conn).items():
        written += save(name, partial(card, conn, name), mtime_ns)
    for row in rows(conn) if wanted or not argv[2:] else ():
        written += save(row["rel_path"].removesuffix(".shared"), partial(whole, row["rel_path"]))
    for name in sorted(wanted):
        failed.append(name)
        print(f"{name}: not among this container's dense records")
    late = conn.execute("SELECT COUNT(*) FROM source").fetchone()[0]
    print(f"{written} records written to {folder}" + (f"; {late} written after the fold are not dense yet" if late else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
