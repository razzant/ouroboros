"""The maintenance job ``call_records``: a finished task's call records take their dense form, in the same file.

A task in work writes its container and its card files fast. When it is over nothing is written there any more but a rare
late record, and the same bytes fit into about a fifth of the disk (``task_source_dense``). One task at a time:

1. the dense form of its rows and of its evidence cards (``CARD_FAMILIES``) is prepared in temporary tables of one
   connection, under no lock, and every record is read back from there by its digest;
2. if nobody wrote to the container meanwhile (``PRAGMA data_version``), one SQLite transaction puts that form in the
   place of the ordinary rows, and the file gives its empty pages back;
3. in small groups under the task's custody lock, which the promotion of a history holds too, each card file goes whose
   bytes are the ones the container gives then.

A death anywhere leaves the originals or a duplicate, never a gap, and the next fold of that task finishes it. A late
write finds the container by its name and adds ordinary rows beside the dense records; the task's next terminal write
brings it back here. Only the root store is folded: a helper's drive counts its card files to prove its history complete,
and goes as a whole.

The job walks the rows written terminal in their order (``tasks.terminal_seq``), from the last one it passed (``covered``)
to the first task still inside the owner's term for finished work (``retention.get_gc_retention_days``): until then a
record stays a plain file and quick to read. Card files older than their task's container are from before tasks had
containers, and stay. A task that owes the promotion of its history is passed; its next terminal
write brings it back. What a hold alone kept (``waiting``: somebody at work there, a short disk, a clock set back) is
looked at again on the next walk. The first version of the body that knows the job folds nothing and only names itself on
the row (``first_body``), so the version before the one that starts can read what it leaves: an update that fails goes back
there by itself, with nobody to ask. ``unfold`` gives a task its ordinary form back, for one who goes back further:
``python -m ouroboros.call_record_fold --data-root DATA [TASK ...]``.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import os
import pathlib
import re
import shutil
import sqlite3
import stat
import sys
import time
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros import call_cards, maintenance_jobs, store, task_source_dense as dense, task_source_store as tss
from ouroboros.queue_observation import QUEUE_ALIVE_FRESH_SEC
from ouroboros.store_capture import capture
from ouroboros.utils import utc_now_iso

NAME = LANE = "call_records"
LOCK_NAME = "call_records.lock"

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
_PAGE = 256  # task rows one look at the store takes
_WAIT_SEC = 30  # what the command by hand waits for the job's own lock
#: How long the walk waits for the queue's next certificate when a proof fails under an absent or old one
#: (``_wait_for_certificate``): a publication's revoke-to-certify stretch is short and the publisher
#: refreshes well inside the freshness bound. Twice that bound without a certificate proves no live
#: publisher coming (``queue_observation``'s reading of an old stamp), so the walk keeps by name.
_CERTIFICATE_WAIT_SEC = 2 * QUEUE_ALIVE_FRESH_SEC
#: One wait poll: the publisher's next certificate is noticed soon after it lands.
_CERTIFICATE_POLL_SEC = 0.1


# ---- one task --------------------------------------------------------------------------------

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


def _at_home(root: pathlib.Path, *folders: str) -> bool:
    """Whether the records, those of the call folders FOLDERS too, lie in the data root itself. Behind a link they are
    another drive's (a light copy of a data root links its heavy folders), whose writers hold another lock and whose
    program may not know the dense form: nothing is taken from there, and nothing put there. A place that refuses the look
    is an ``OSError``."""
    home = root / "observability"
    for place in (home, home / "call_containers", home / "calls", *(home / "calls" / name for name in folders)):
        with contextlib.suppress(FileNotFoundError):
            facts = place.lstat()
            if stat.S_ISLNK(facts.st_mode) or getattr(facts, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return False
    return True


def fold(root: pathlib.Path, task_id: str, should_stop: Callable[[], bool] = lambda: False) -> Tuple[str, int]:
    """Give one finished task's records their dense form and release the card files it holds: the answer and the bytes that
    came back. The caller has proven that the task is over. ``folded``, ``joined`` (late records joined the dense ones),
    ``done`` (nothing to do) or why it waits: ``foreign``, ``changed``, ``busy``, ``stopped``."""
    from ouroboros.evidence_index_retry import scratch_bytes
    from ouroboros.observability import call_manifest_directory

    place, folder, answer = tss.call_container_path(root, task_id), call_manifest_directory(root, task_id), "done"
    if not _at_home(root, folder.name):
        return "foreign", 0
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


def _newer(path: pathlib.Path) -> bool:
    """Whether a card file stands at PATH; anything else that does is an ``OSError``."""
    try:
        if stat.S_ISREG(path.lstat().st_mode):
            return True
    except FileNotFoundError:
        return False
    raise OSError(f"{path.name} stands among its records and is no file: put it aside first")


def unfold(root: pathlib.Path, task_id: str) -> bool:
    """The task's records in their ordinary form again: its card files, then its rows in one transaction. False when it
    holds no dense ones. A file or a row that stands there already is newer and stays. All of it under the custody lock, or
    the job could remove a file this has seen standing and passed. A disk without room for it is an ``OSError``, and so are
    records behind a link and what stands at a card's address and is no file: the container keeps the only copy."""
    from ouroboros.observability import _chmod_private, _chmod_private_dir, call_manifest_directory
    from ouroboros.task_custody import CustodyBusy, task_custody_lock
    from ouroboros.utils import _atomic_overwrite, fsync_folder

    def draft(path: pathlib.Path, raw: bytes, mtime_ns: int) -> None:
        with open(path, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        _chmod_private(path)
        os.utime(path, ns=(mtime_ns, mtime_ns))

    place, folder = tss.call_container_path(root, task_id), call_manifest_directory(root, task_id)
    if not _at_home(root, folder.name):  # before an open that may already write
        raise OSError(f"its records lie behind a link: put their folder itself back into {root} first")
    with task_custody_lock(root, task_id) as custody:
        if not custody:
            raise CustodyBusy(f"somebody else is writing the history of {task_id}")
        with tss._container_lock(place):
            conn = tss._connect(place, create=False, drive_root=root)
            if conn is None:
                return False
            with contextlib.closing(conn):
                if not dense.here(conn):
                    return False
                # The ordinary form takes no more than its raw text, the journal no more than the file as it is.
                raw = conn.execute("SELECT start + size FROM frame ORDER BY start DESC LIMIT 1").fetchone() or (0,)
                if shutil.disk_usage(place.parent).free < raw[0] + place.stat().st_size:
                    raise OSError(errno.ENOSPC, "not enough room on the disk for its ordinary form")
                conn.execute("PRAGMA fullfsync = ON")  # as in ``fold``: the dense form is the only copy until this commits
                folder.mkdir(parents=True, exist_ok=True)
                _chmod_private_dir(folder)
                for name, (mtime_ns, _) in dense.cards(conn).items():
                    if not _newer(folder / name):
                        raw = dense.card(conn, name)
                        _atomic_overwrite(folder / name, lambda path, raw=raw, at=mtime_ns: draft(path, raw, at))
                fsync_folder(folder)
                with tss._rollback_on_error(conn):
                    for row in dense.rows(conn):
                        name, (size, digest, chunks) = row["rel_path"], dense.snapshot(conn, row["rel_path"])
                        if conn.execute("SELECT 1 FROM source WHERE rel_path = ?", (name,)).fetchone() is None:
                            tss._store_chunk_iter(conn, name, tss._iter_chunks(b"".join(chunks)), digest=digest, size=size,
                                                  category=row["category"], source_id=row["source_id"], now=row["stored_at"])
                            for _ in tss._iter_snapshot_chunks(conn, name, digest, size):
                                pass  # read back: a piece it shares with a late record is that record's, whole or not
                    dense.leave(conn, tss.SCHEMA_VERSION)
                conn.executescript("PRAGMA incremental_vacuum;")
    return True


# ---- the walk --------------------------------------------------------------------------------

def _store_facts(root: pathlib.Path) -> Tuple[int, str]:
    """The terminal-write counter and the commit of the body that runs (``store_import``)."""
    with store.open_store(root, write=False) as txn:
        body = txn.meta("last_store_body")
        return int(txn.meta(store.TERMINAL_WRITES) or 0), str((body or {}).get("sha") or "")


def _rows(root: pathlib.Path, which: str, values: Any) -> List[Tuple[str, int, bool, Optional[float]]]:
    """``(task_id, terminal_seq, settled and owing no promotion of its history, ended)`` of the task rows WHICH names, in the
    order they were written terminal."""
    from ouroboros.task_status import SETTLED_STATUSES

    fields = ("task_id", "terminal_seq", "status", "has_pending_promotion", "drive_retention_at")
    with store.open_store(root, write=False) as txn:
        rows = capture(txn.conn, f"SELECT {', '.join(fields)} FROM tasks {which}", values, fields).tuples()
    return sorted(((task_id, sequence or 0, status in SETTLED_STATUSES and not owes, float(ended) if ended else None)
                   for task_id, sequence, status, owes, ended in rows), key=lambda row: row[1])


def _kept_from(root: pathlib.Path) -> str:
    """Why the records of this data root stay as they are, if they do: a volume without file locks cannot prove that nobody
    has a container open; those behind a link are another drive's (``_at_home``)."""
    from ouroboros import evidence_packs

    if evidence_packs.index_tier(root) != store.TIER_ENFORCED:
        return "no_file_locks"
    return "" if _at_home(root) else "linked_records"


def _term_sec() -> int:
    """The owner's term for finished work, as it is set now."""
    from ouroboros.retention import get_gc_retention_days

    return get_gc_retention_days() * 86400


def due(root: Any, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """The first look of a body that knows the job; then a walk its stop cut short, or rows written terminal beyond the
    last one passed, the first of them now out of the owner's term."""
    root = pathlib.Path(root)
    if why := _kept_from(root):
        return row.get("unsupported") != why
    counter, body = _store_facts(root)
    if not body or row.get("first_body", body) == body:
        return bool(body) and "first_body" not in row
    return row.get("state") != "done" or (counter > int(row.get("covered") or 0)
                                          and time.time() >= float(row.get("resting") or 0) + _term_sec())


def _wait_for_certificate(root: pathlib.Path, should_stop: Callable[[], bool]) -> bool:
    """Wait for the queue's next certificate while the walk's proof failed under an absent or old one
    (#6988), asking ``should_stop``: True once a fresh one stands -- the publisher's next certification,
    which ends its revoke-to-certify stretch (``queue_publication._revoke_alive`` and ``_certify``) or
    answers the first publication after a start. False when ``should_stop`` says, or none came within
    ``_CERTIFICATE_WAIT_SEC``: a publisher that has not certified within twice the freshness bound
    proves no live publisher coming (``queue_observation``'s reading of an old stamp)."""
    from ouroboros.task_status import queue_certificate_is_fresh

    deadline = time.monotonic() + _CERTIFICATE_WAIT_SEC
    while not queue_certificate_is_fresh(root):
        if should_stop() or time.monotonic() >= deadline:
            return False
        time.sleep(_CERTIFICATE_POLL_SEC)
    return True


def run(root: Any, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """Look again at what waited, then walk the rows written terminal in their order until one is still inside the owner's
    term or the child is stopped."""
    from ouroboros.record_compression import _queue_live
    from ouroboros.subagent_worktrees import _task_proven_over
    from ouroboros.task_status import queue_certificate_is_fresh

    root = pathlib.Path(root)
    with store.name_lock(root, LOCK_NAME, timeout_sec=0):
        if why := _kept_from(root):
            maintenance_jobs.record(root, NAME, state="done", unsupported=why)
            return {"state": "done", "items": 0}
        with store.open_store(root, write=True) as txn:
            row = maintenance_jobs.forget_in(txn, NAME, "unsupported")
        body = _store_facts(root)[1]
        if not body or row.get("first_body", body) == body:  # an unknown one may be the first
            if body and "first_body" not in row:
                maintenance_jobs.record(root, NAME, first_body=body)  # no state: the job has not run yet
            return {"state": "done", "items": 0}
        covered, waiting = int(row.get("covered") or 0), set(row.get("waiting") or ())
        holds = maintenance_jobs.Holds(row.get("holds") or ())
        total, items = {"compressed": 0, "saved_bytes": 0, **((row.get("totals") or {}).get("calls") or {})}, 0
        term, live, state, resting = _term_sec(), _queue_live(root), "pending", 0.0
        uncertified = False  # a wait for the queue's next certificate ended without one: no more waiting this walk

        def note() -> None:
            maintenance_jobs.record(root, NAME, state=state, covered=covered, waiting=sorted(waiting), resting=resting,
                                    holds=holds.rows(), totals={"calls": total})

        def proven(task_id: str) -> bool:
            """Whether this task is proven over now. The proof fails on the snapshot's fail-open side too:
            while the queue's certificate is absent or old -- while the publisher is between revoking and
            certifying (``queue_publication._revoke_alive`` and ``_certify``), or after a start -- every task
            reads as live (``task_status.task_has_live_queue_ownership``, GR7-1a), which is no fact about
            this one (#6988). Then the walk waits for the next certificate (asking ``should_stop``) and asks
            the proof once more under it; a task the fresh certificate still names live is kept by name as
            ever. Once a wait ends without a certificate -- stopped, or none within ``_CERTIFICATE_WAIT_SEC``,
            which proves no live publisher coming -- the rest of the walk keeps by name without waiting."""
            nonlocal uncertified
            if _task_proven_over(task_id, root, live):
                return True
            if not live(task_id) or queue_certificate_is_fresh(root):
                return False  # the proof failed on its own merits, or the fresh certificate answered it
            if uncertified or not _wait_for_certificate(root, should_stop):
                uncertified = True
                return False
            return _task_proven_over(task_id, root, live)

        def look(task_id: str) -> None:
            """Fold one task, or keep it waiting by name; what its row says is asked now, not when its page was read."""
            nonlocal items
            place, freed = tss.call_container_path(root, task_id), 0
            try:
                facts = place.stat()
                _, _, settled, ended = next(iter(_rows(root, "WHERE task_id = ?", (task_id,))), (task_id, 0, False, None))
                if not settled:
                    answer = "done"  # gone, at work again or owing: its next terminal write brings it back
                elif time.time() - (facts.st_mtime if ended is None else ended) < term:
                    answer = "young"  # its last record's time where the row names no end; also a time the clock has not reached
                elif shutil.disk_usage(place.parent).free < 2 * facts.st_size:
                    answer = "no_room"  # the prepared form and the transaction's journal lie beside the old one
                elif not proven(task_id):
                    answer = "task_live"
                else:
                    if "began" not in row:  # before the first container changes: Restore and Replace ask it (``update_impact``)
                        row.update(maintenance_jobs.record(root, NAME, began=utc_now_iso()))
                    answer, freed = fold(root, task_id, should_stop)
            except FileNotFoundError:
                answer = "done"  # it kept no container
            except (OSError, sqlite3.OperationalError, store.StoreError):
                answer = "busy"
            except (ValueError, TypeError, KeyError, sqlite3.DatabaseError):
                answer = "record_unreadable"  # not a container this job can read whole: it stays as it is
            total["saved_bytes"] += freed
            if answer == "stopped":
                return
            whole = answer == "folded" or answer == "done" and freed > 0  # the latter: what an earlier walk was stopped in
            items, total["compressed"] = items + whole, total["compressed"] + whole
            waiting.discard(task_id)
            if answer in ("young", "no_room", "task_live", "busy", "changed"):
                waiting.add(task_id)
            elif answer in ("record_unreadable", "foreign"):
                holds.note("record_unreadable", task_id, utc_now_iso())
            if whole:
                note()  # a sudden end loses the count of one task at most

        for task_id in sorted(waiting):
            if not should_stop():
                look(task_id)
        note()
        while state == "pending" and not should_stop():
            page = _rows(root, "INDEXED BY tasks_terminal_seq WHERE terminal_seq > ? ORDER BY terminal_seq LIMIT ?",
                         (covered, _PAGE))
            state = "pending" if page else "done"
            for task_id, sequence, settled, ended in page:
                if settled and ended is not None and 0 <= time.time() - ended < term:  # and so is what ended after it
                    state, resting = "done", ended
                    break
                if settled and not should_stop():
                    look(task_id)
                if should_stop():
                    break
                covered = sequence
            note()
        return {"state": state, "items": items}


# ---- by hand ---------------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    """Give finished tasks' call records their ordinary form back, for a version from before the dense one."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data-root", required=True, type=pathlib.Path)
    parser.add_argument("tasks", nargs="*", metavar="TASK",
                        help="these tasks alone; without a name every one, and this version then compresses none")
    args = parser.parse_args(argv)
    root, done, left, unread = args.data_root.resolve(), 0, 0, set()
    with contextlib.ExitStack() as held:
        if not args.tasks:
            try:
                refusal = "" if _at_home(root) else f"They lie behind a link: put their folder itself back into {root} first."
            except OSError as exc:
                refusal = f"They cannot be looked at now: {exc}"
            if refusal:
                print(f"The records stay as they are. {refusal}")
                return 1
            try:
                held.enter_context(store.name_lock(root, LOCK_NAME, timeout_sec=_WAIT_SEC))
            except store.StoreBusy:
                print("The app is compressing records just now. Close it, or run this again later.")
                return 1
            maintenance_jobs.record(root, NAME, first_body=_store_facts(root)[1], covered=0, waiting=[])
        for task_id in args.tasks or [folder.name for folder in call_cards.folders_under(root, unread)]:
            place = tss.call_container_path(root, task_id)
            try:
                try:
                    if not place.lstat().st_size:
                        continue
                except FileNotFoundError:
                    continue  # it keeps no container; any other refusal to look is no absence
                with tss._ro_conn(root, task_id, place) as (conn, *_):  # what is in it, not what its header says
                    if conn is None:
                        raise OSError("its container does not open now")
                    dense_form = dense.here(conn)
                if dense_form and unfold(root, task_id):
                    done += 1
                    print(f"{task_id}: ordinary files and rows again", flush=True)
            except (OSError, ValueError, sqlite3.Error, store.StoreError) as exc:
                left += 1
                print(f"{task_id}: left as it is, {exc}", flush=True)
        for folder in unread:
            left += 1
            print(f"{folder}: could not be listed")
        if not args.tasks and not left:
            with store.open_store(root, write=True) as txn:
                maintenance_jobs.forget_in(txn, NAME, "state", "began", "totals", "holds", "resting")
    print(f"{done} tasks")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
