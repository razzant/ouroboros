"""A finished task's call records take their dense form, in the same file: ``fold``.

A task in work writes its container and its card files fast. When it is over nothing is written there any more but a rare
late record, and the same bytes fit into about a fifth of the disk (``task_source_dense``). One task at a time:

1. the dense form of its rows and of its evidence cards (``CARD_FAMILIES``) is prepared in temporary tables of one
   connection, under no lock, and every record is read back from there by its digest;
2. if nobody wrote to the container meanwhile (``PRAGMA data_version``), one SQLite transaction puts that form in the
   place of the ordinary rows, and the file gives its empty pages back;
3. in small groups under the task's custody lock, which the promotion of a history holds too, each card file goes whose
   bytes are the ones the container gives then.

A death anywhere leaves the originals or a duplicate, never a gap, and the next fold of that task finishes it. A late
write finds the container by its name and adds ordinary rows beside the dense records. Only the root store is folded: a
helper's drive counts its card files to prove its history complete, and goes as a whole.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import re
import sqlite3
from datetime import datetime
from typing import Callable, Iterator, List, Optional, Tuple

from ouroboros import task_source_dense as dense, task_source_store as tss

#: Cards that are evidence alone, written once under a fresh id. A card somebody asks for to decide about money, a review,
#: a claim or a stop (a model operation's request and response, every review, plan, video and receipt card) stays a file,
#: and so do the card of any family this list does not name and the dispatch of a skill's tool, by which the host tells
#: who hears that a message did not arrive (``presence_delivery``).
CARD_FAMILIES = frozenset({"physical_llm_candidate", "tool_dispatch", "tool_call", "llm_request", "llm_response",
                           "safety_supervisor", "physical_stream", "physical_response"})
_CARD_BYTES = 16 << 20  # a larger file is no card this job reads whole
_PIECES = 64  # rows one short read of a container takes: no read stands while they are compressed
_RELEASED = 64  # card files one hold of the custody lock removes
_CACHE_KIB = 64 << 10  # pages the adopting transaction may hold before it must keep every reader out to write them
_GIVEN_BACK = 4096  # empty pages one hold of the container's lock gives back to the disk


def _pieces(conn: sqlite3.Connection) -> Iterator[Tuple[str, bytes]]:
    """Every stored piece in the order it was written, verified."""
    last = 0
    while rows := conn.execute("SELECT rowid, sha256, codec, payload FROM piece WHERE rowid > ? ORDER BY rowid LIMIT ?",
                               (last, _PIECES)).fetchall():
        for row in rows:
            yield row["sha256"], tss._decompress_piece(row["codec"], row["payload"], row["sha256"])
        last = rows[-1]["rowid"]


def _card_files(folder: pathlib.Path, task_id: str) -> List[Tuple[int, str]]:
    """``(mtime_ns, name)`` of the card files of a task's folder that may move, oldest first. A timed-out call's wait end
    and that call's own card stay: there a later turn of the work looks for a late result (``late_tool_results``). So do
    the cards of a task whose folder has another name than it: ``call_cards`` finds a container by the folder's name."""
    found, awaited = [], set()
    if folder.name != task_id:
        return []
    try:
        with os.scandir(folder) as listing:
            for entry in listing:
                if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                    found.append((entry.stat(follow_symlinks=False).st_mtime_ns, entry.name))
                    if match := re.fullmatch(r"tool_timeout_.*?([0-9a-f]{32})\.json", entry.name):
                        awaited.add(match[1])
    except (FileNotFoundError, NotADirectoryError):
        return []
    return sorted(item for item in found if not any(call in item[1] for call in awaited))


def _evidence_card(folder: pathlib.Path, task_id: str, name: str) -> Optional[Tuple[int, bytes]]:
    """``(mtime_ns, bytes)`` of this task's own evidence card; ``None`` for anything else, which stays where it is."""
    from ouroboros.extension_surface_names import parse_extension_surface_name

    try:
        with open(folder / name, "rb") as handle:
            info, raw = os.fstat(handle.fileno()), handle.read(_CARD_BYTES + 1)
        card = json.loads(raw) if len(raw) <= _CARD_BYTES else None
    except (OSError, ValueError, RecursionError):
        return None
    own = (isinstance(card, dict) and (card.get("task_id"), card.get("call_id")) == (task_id, name[:-len(".json")])
           and isinstance(card.get("call_type"), str) and card["call_type"] in CARD_FAMILIES
           and not (card["call_type"] == "tool_dispatch" and parse_extension_surface_name(card.get("tool"))))
    return (info.st_mtime_ns, raw) if own else None


def _prepare(conn: sqlite3.Connection, folder: pathlib.Path, task_id: str,
             should_stop: Callable[[], bool]) -> Optional[dense.Fold]:
    """The dense form of the container's ordinary rows and of the cards it does not hold yet, read back; ``None`` once the
    job must stop. A card file older than the container's first record is from before tasks had containers: the records of
    those versions stay as they are."""
    form, lies, stored = dense.Fold(conn), {}, [row["stored_at"] for row in dense.rows(conn)]
    for digest, raw in _pieces(conn):
        if should_stop():
            return None
        lies[digest] = form.add(raw)
    form.close_frame()
    for row in conn.execute("SELECT rel_path, category, source_id, stored_at, sha256, size FROM source ORDER BY rowid").fetchall():
        spans = conn.execute("SELECT piece_sha FROM span WHERE rel_path = ? ORDER BY seq", (row["rel_path"],)).fetchall()
        form.record(row["rel_path"], row["sha256"], int(row["size"]), [lies[span[0]] for span in spans],
                    (row["category"], row["source_id"], row["stored_at"]))
        stored.append(row["stored_at"])
    first = datetime.fromisoformat(min(stored)).timestamp() * 1e9 if stored else 0
    held = {name: bytes(digest) for name, digest in conn.execute("SELECT name, sha256 FROM card")} if dense.here(conn) else {}
    for written, name in _card_files(folder, task_id):
        if should_stop():
            return None
        if written >= first and (found := _evidence_card(folder, task_id, name)) and held.get(name) != hashlib.sha256(found[1]).digest():
            form.card(name, found[1], found[0])
    return form if form.finish(should_stop) else None


def fold(root: pathlib.Path, task_id: str, should_stop: Callable[[], bool] = lambda: False) -> Tuple[str, int]:
    """Give one finished task's records their dense form and release the card files it holds: the answer and the bytes that
    came back. The caller has proven that the task is over. ``folded``, ``joined`` (late records joined the dense ones),
    ``done`` (nothing to do) or why it waits: ``foreign``, ``changed``, ``busy``, ``stopped``."""
    from ouroboros import store
    from ouroboros.evidence_index_retry import scratch_bytes
    from ouroboros.observability import call_manifest_directory

    place, folder, answer = tss.call_container_path(root, task_id), call_manifest_directory(root, task_id), "done"
    with tss._container_lock(place, timeout_sec=0):  # an ordinary open: a dead writer's journal rolls back, an old log goes
        before, conn = scratch_bytes(place), tss._connect(place, create=False, drive_root=root)
    if conn is None:
        return answer, 0
    with contextlib.closing(conn):
        if store.wal_file(place):
            return "busy", 0  # somebody reads an old body's log: a commit would stay there, where no look at the file sees it
        conn.execute("PRAGMA fullfsync = ON")  # macOS: past the drive's own cache, before the only other copy goes
        conn.execute(f"PRAGMA cache_size = -{_CACHE_KIB}")
        if conn.execute("SELECT 1 FROM source WHERE retired_at IS NOT NULL OR category != ? LIMIT 1",
                        (tss.OBSERVABILITY_BLOB_CATEGORY,)).fetchone():
            return "foreign", 0  # nothing this job knows wrote it
        seen = conn.execute("PRAGMA data_version").fetchone()[0]
        try:
            form = _prepare(conn, folder, task_id, should_stop)
        except (KeyError, ValueError):
            if conn.execute("PRAGMA data_version").fetchone()[0] == seen:
                raise  # nobody wrote meanwhile: these records do not read whole
            return "changed", 0
        if form is None or should_stop():
            return "stopped", 0
        if form.anything():
            answer = "joined" if dense.here(conn) else "folded"
            with tss._container_lock(place, timeout_sec=0), tss._rollback_on_error(conn):
                if conn.execute("PRAGMA data_version").fetchone()[0] != seen:
                    conn.execute("ROLLBACK")
                    return "changed", 0
                form.adopt()
        _give_pages_back(conn, place, should_stop)
        waits, freed = _release_cards(conn, root, task_id, folder, should_stop)
    return waits or answer, freed + before - scratch_bytes(place)


def _give_pages_back(conn: sqlite3.Connection, place: pathlib.Path, should_stop: Callable[[], bool]) -> None:
    """The file's empty pages go back to the disk, some at a time: a late writer waits for one hold alone. What an earlier
    fold was stopped in goes too."""
    before = None
    while (empty := conn.execute("PRAGMA freelist_count").fetchone()[0]) and empty != before and not should_stop():
        before = empty
        with tss._container_lock(place, timeout_sec=0):
            conn.executescript(f"PRAGMA incremental_vacuum({_GIVEN_BACK});")


def _release_cards(conn: sqlite3.Connection, root: pathlib.Path, task_id: str, folder: pathlib.Path,
                   should_stop: Callable[[], bool]) -> Tuple[str, int]:
    """Remove each card file whose bytes the container gives, asked under the lock of whoever puts a file there: why the
    rest waits (``busy``, ``stopped``, or nothing) and the bytes that came back. The folder itself stays: a late writer
    makes it before it writes."""
    from ouroboros.evidence_index_retry import scratch_bytes
    from ouroboros.task_custody import task_custody_lock

    held, freed = dense.cards(conn), 0
    names = [name for _, name in _card_files(folder, task_id) if name in held]
    for at in range(0, len(names), _RELEASED):
        with task_custody_lock(root, task_id, timeout_sec=0) as custody:
            if not custody or should_stop():
                return "stopped" if custody else "busy", freed
            for name in names[at:at + _RELEASED]:
                raw = dense.card(conn, name)
                with contextlib.suppress(OSError):  # open elsewhere on Windows: a duplicate stays
                    if raw is not None and (folder / name).read_bytes() == raw:
                        size = scratch_bytes(folder / name)
                        (folder / name).unlink()
                        freed += size
    return "", freed
