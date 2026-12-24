"""The offline unpack of a stopped data root's packed progress rows (formats: docs/PERSISTENCE.md).

``python -m ouroboros.dialogue_unpack --data-root <stopped-copy>`` stores every progress row that a store at
``dialogue_store.PACKED_VERSION`` keeps as one zlib stream as its exact line again (``dialogue_store.body_text``), in
the root's store and in each own child drive's below it, and lowers each finished header from 4 to ``SHARED_VERSION``,
which a body that reads text only opens (``dialogue_import.expand_for_older_body`` then lowers 3 to 2 as for any
store). Nothing runs it by itself: Save, Restart, Restore, the switch and recovery neither check nor lower a header of
4, so an older body handed such a store refuses it typed until this command ran on a stopped copy.

The copy must be independent and stopped: the command holds its ``state/server.lock`` as a server would, and before it
opens any store it accounts for the whole tree or refuses. A link, a reparse point or a special file where a layout
directory or a store's file is, a hard-linked store file, a store's ``-wal``, ``-shm`` or ``-journal`` without the
store, and a layout directory that cannot be opened (unknown, never absent) all refuse; a missing layout, or an
ordinary file where a layout directory would be (task scratch), is none. Each batch of rows is one transaction, so a
stopped run resumes. A header falls only in the transaction that finds no non-TEXT body left, which also records
``UNPACKED_KEY``: the store's free space and journals may still hold compressed bytes that no byte scan reads, so the
raw benchmark scrub refuses such a store. A store at 2 or 3 is never rewritten; a non-TEXT body in it is an error.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import stat
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ouroboros import dialogue_store as ds
from ouroboros import store
from ouroboros.confined_files import confined_directory
from ouroboros.store import StoreBusy, StoreError, StoreLost
from ouroboros.task_custody import HEADLESS_TASKS_DIR, TASK_DRIVES_DIR
from ouroboros.task_results import validate_task_id
from ouroboros.utils import utc_now_iso

UNPACKED_KEY = "progress_unpacked"  # meta: when this store left 4; never removed, whatever runs after
_MAX_BATCH = (1 << 63) - 1  # SQLite binds LIMIT as a signed 64-bit integer


def unpack_progress(root: Any, *, batch: int = 200) -> Dict[str, Any]:
    """Each store's report by its drive, ``{"rows", "version"}`` or ``{"error"}`` (its finished batches stay), and
    ``complete`` when every store reached a text-only header. Each store's handles close before the lock goes."""
    if not 1 <= batch <= _MAX_BATCH:
        raise ValueError(f"an unpack batch must be between 1 and {_MAX_BATCH}")
    root, report = pathlib.Path(root).absolute(), {}
    if ".." in root.parts or root == root.parent:
        raise StoreLost(f"Select the directory of an independent copy: {root}")
    with _server_held(root):
        targets = [drive for drive in (root, *_layouts(root)) if _independent_store(drive)]
        if not targets:
            raise StoreLost(f"No dialogue stores in the supplied copy: {root}")
        for drive in targets:
            try:
                report[str(drive)] = _unpack_drive(drive, batch)
            except (OSError, ValueError, StoreError) as exc:
                report[str(drive)] = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                store.close_connections(ds.path(drive))
    return {"complete": not any("error" in item for item in report.values()), "drives": report}


def _unpack_drive(drive: pathlib.Path, batch: int) -> Dict[str, Any]:
    """Commit TEXT batches by coordinate; a failed batch leaves the resumable header 4. Only a store at 4 is written:
    at 2 or 3 the one check is a scan for a non-TEXT body, which no writer of this tree leaves."""
    rows, lower = 0, -1
    while True:
        with ds.transaction(drive, write=True, existing_only=True) as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            records = [] if version != ds.PACKED_VERSION else conn.execute(
                "SELECT stream, seq, length, body FROM dialogue WHERE stream='progress' AND seq>? "
                "AND typeof(body)='blob' ORDER BY seq LIMIT ?", (lower, batch)).fetchall()
            if not records:
                if conn.execute("SELECT 1 FROM dialogue WHERE typeof(body)<>'text' LIMIT 1").fetchone():
                    raise StoreLost(f"{ds.path(drive)}: a non-TEXT body remains; version stays {version}")
                if version == ds.PACKED_VERSION:
                    conn.execute(f"PRAGMA user_version = {ds.SHARED_VERSION}")
                    ds._set_meta(conn, UNPACKED_KEY, utc_now_iso())
                return {"rows": rows, "version": min(version, ds.SHARED_VERSION)}
            conn.executemany("UPDATE dialogue SET body=? WHERE stream='progress' AND seq=?",
                             [(ds.body_text(record), record["seq"]) for record in records])
        rows += len(records)
        lower = records[-1]["seq"]


def _layouts(root: pathlib.Path) -> List[pathlib.Path]:
    """Every own child layout below ROOT, parents first, in the two shapes ``task_custody.own_child_drives`` opens
    (``state/headless_tasks/<id>/data``, ``task_drives/<id>``). ``store_import.descendant_drives``, the walk of a
    running body, skips a slot it cannot follow; this one lists links too and accounts for each slot."""
    drives = [root]
    for parent in drives:  # a drive is appended only as a plain directory, after its parent
        for base, below in ((HEADLESS_TASKS_DIR.parts, ("data",)), (TASK_DRIVES_DIR.parts, ())):
            if not _plain_directory(parent, base):
                continue
            with confined_directory(parent, base) as directory:
                names = sorted(name for name, _hint in directory.entries(include_links=True))
            for name in names:
                try:
                    owned = validate_task_id(name) == name
                except ValueError:  # a name no task can own is no layout
                    continue
                if owned and _plain_directory(parent, (*base, name, *below)):
                    drives.append(parent.joinpath(*base, name, *below))
    return drives[1:]


def _plain_directory(parent: pathlib.Path, parts: Tuple[str, ...]) -> bool:
    """Whether PARENT/PARTS is reached through plain directories alone. A missing component, or an ordinary file where
    a directory would be (task scratch), answers no; a link, a reparse point or a special file there refuses typed; a
    plain directory that cannot be opened raises its own error: unknown, never absent."""
    try:
        with confined_directory(parent, parts):
            return True
    except OSError as refused:
        path = parent
        for name in parts:
            path = path / name
            try:
                info = path.lstat()
            except FileNotFoundError:
                return False
            reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            if stat.S_ISREG(info.st_mode) and not reparse:
                return False
            if reparse or not stat.S_ISDIR(info.st_mode):
                raise StoreLost(f"Not a layout of an independent copy (link or special file): {path}") from refused
        raise


def _independent_store(drive: pathlib.Path) -> bool:
    """Whether DRIVE holds a store to unpack; each name SQLite or the store's lock touches is absent or an unshared
    regular file. A companion without its store refuses: it may carry the store's pages."""
    if not _plain_directory(drive, ("state",)):
        return False
    target = ds.path(drive)
    companions = [_independent_file(target.with_name(target.name + suffix)) for suffix in ("-wal", "-shm", "-journal")]
    _independent_file(target.with_name(ds.LOCK_NAME))
    if _independent_file(target):
        return True
    if any(companions):
        raise StoreLost(f"A dialogue store's companion without the store: {target}")
    return False


def _independent_file(path: pathlib.Path) -> bool:
    """A name SQLite or the lock owner can touch is absent or an unshared regular file."""
    try:
        info = path.lstat()  # reading a WAL index descriptor can drop another handle's locks
    except FileNotFoundError:
        return False
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise StoreLost(f"Not a file of an independent copy (link or special file): {path}")
    return True


@contextlib.contextmanager
def _server_held(root: pathlib.Path) -> Iterator[None]:
    """ROOT's ``state/server.lock`` held as ``server_entrypoint.admit_data_root`` holds it, so no server serves the
    root meanwhile; a held lock or no kernel locks refuses typed. ROOT and its ``state`` are plain directories and the
    lock an unshared file before it is opened (created if absent, inside the copy); it is never unlinked or replaced."""
    from ouroboros.platform_layer import file_lock_exclusive_nb, file_unlock
    from ouroboros.server_entrypoint import SERVER_LOCK_NAME

    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise StoreLost(f"Select the directory of an independent copy, not a link to one: {root}")
    lock = root / "state" / SERVER_LOCK_NAME
    with confined_directory(root, ("state",)):
        _independent_file(lock)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(str(lock), flags, 0o644)
    try:
        file_lock_exclusive_nb(fd)
    except OSError as exc:
        os.close(fd)
        raise StoreBusy(f"{root} is not provably stopped: its server lock refused ({exc})") from exc
    try:
        os.ftruncate(fd, 0)  # the stamp names the server that holds the lock, and no server does now
        yield
    finally:
        file_unlock(fd)  # a Windows lock goes before its handle
        os.close(fd)


def main(argv: Optional[List[str]] = None) -> int:
    """``unpack_progress``'s report as JSON on stdout (exit 0 when complete, 1 when a drive did not finish), a refusal
    as one JSON line on stderr (exit 2). Both are ASCII, so a path in any script survives a console of any encoding."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Store a stopped data root's packed progress rows as text again.")
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--batch", type=int, default=200)
    args = parser.parse_args(argv)
    try:
        report = unpack_progress(args.data_root, batch=args.batch)
    except (OSError, ValueError, StoreError) as exc:
        print(json.dumps({"refused": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
