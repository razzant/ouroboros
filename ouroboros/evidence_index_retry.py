"""The frozen evidence archives' index: the ``evidence_index`` maintenance job and the cheap physical witnesses of a
rebuild or repair it could not finish.

No body writes a pack any more; the archives under ``observability/packs/`` are read where they lie. Their index
(``evidence_packs.ensure_index``) is a cache a read by sha needs: a missing or damaged one is owed a rebuild, an
incomplete one (sidecars its build could not read) keeps answering every row it holds and is repaired by those
sidecars' keys once they read. The job finds that work from the markers alone (the root's mark or missing file, the
witness on its row, the root's ``CHILD_INDEX`` records of retained child drives), never by walking the descendants.
"""
from __future__ import annotations

import contextlib
import errno
import json
import logging
import pathlib
import re
import shutil
import sqlite3
import stat
import time
from typing import Any, Callable, Dict, Optional, Tuple

from ouroboros import maintenance_jobs, store

log = logging.getLogger(__name__)


class IndexRebuildBlocked(store.StoreBusy):
    """A rebuild failed with a cheap, positive retry witness for the maintenance job row."""

    def __init__(self, retry: dict, *, refusal: Optional[store.StoreBusy] = None) -> None:
        super().__init__(f"Evidence index rebuild blocked: {retry['kind']}",
                         reason=refusal.reason if refusal else "contention", lock_name=refusal.lock_name if refusal else None)
        self.retry = retry


def lock_state(path: pathlib.Path, stale_sec: float) -> Optional[list]:
    try:
        info = path.stat()
    except OSError:
        return None
    # Never let a saved observation strand an abandoned lock: the same name-lock
    # protocol will recheck custody once its ordinary stale window is reached.
    if 0 <= time.time_ns() - info.st_mtime_ns < stale_sec * 1e9:
        return [info.st_dev, info.st_ino, info.st_mtime_ns]
    return None


def space_on(path: pathlib.Path) -> Optional[list]:
    try:
        return [path.stat().st_dev, shutil.disk_usage(path).free]
    except OSError:
        return None


def damaged(exc: Optional[BaseException]) -> bool:
    """SQLite's verdict on the file itself: never a caller's failed statement or a process's own failure to open it."""
    return type(exc) is sqlite3.DatabaseError and any(text in str(exc) for text in ("malformed", "not a database"))


def disk_full(exc: BaseException) -> bool:
    # Python 3.10 has no SQLite error-code attribute or constants.
    return (getattr(exc, "errno", None) == errno.ENOSPC or
            getattr(exc, "sqlite_errorcode", None) == getattr(sqlite3, "SQLITE_FULL", 13) or
            isinstance(exc, sqlite3.OperationalError) and str(exc) == "database or disk is full")


def scratch_bytes(path: pathlib.Path) -> int:
    try:
        info = path.stat()
    except OSError:
        return 0
    return int(info.st_blocks) * 512 if hasattr(info, "st_blocks") else info.st_size


def file_identity(path: pathlib.Path) -> Optional[list]:
    """The index file a failed rebuild left in place: ``None`` when there was none."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def space_witness(index: pathlib.Path, scratch: pathlib.Path, page_bytes: int) -> Optional[dict]:
    """What a build that ran out of space waits for (``None``: unreadable): the free space when it failed, plus the
    SCRATCH it then held (its caller releases it) and one page. A disk that has not gained that much cannot hold this
    build; one a competing writer let go of can. Never the space before the build: what others held then proves
    nothing now."""
    failed = space_on(index.parent)
    if failed is None:
        return None
    held = sum(scratch_bytes(scratch.with_name(scratch.name + suffix)) for suffix in ("", "-journal", "-wal", "-shm"))
    return {"kind": "space", "device": failed[0], "free": failed[1],
            "retry_free": failed[1] + held + max(1, page_bytes), "index": file_identity(index)}


def blocked(retry: Any, *, directory: pathlib.Path, lock: pathlib.Path, stale_sec: float,
            index: Optional[pathlib.Path] = None) -> bool:
    """Only a still-observed blocker defers the job, without opening the index or scanning packs. A space witness
    stands for the build that failed beside one index file: any later state of that file (a rebuild that published,
    a switch or a read that replaced or removed it) is no longer what it measured, and it holds nothing."""
    if not isinstance(retry, dict):
        return False
    if retry.get("kind") == "lock":
        state = lock_state(lock, stale_sec)
        return state is not None and state == retry.get("identity")
    if retry.get("kind") == "space" and type(retry.get("free")) is int:
        state = space_on(directory)
        required = retry.get("retry_free")
        floor = required if type(required) is int and required > retry["free"] else retry["free"] + 1
        if index is None or "index" not in retry:
            return False
        try:
            unchanged = file_identity(index) == retry["index"]
        except OSError:
            return False
        return unchanged and state is not None and state[0] == retry.get("device") and state[1] < floor
    return False


FAULT_NAMES_KEY = "sidecar_error_names"
STAMPS_KEY = "sidecar_error_stamps"  # add-only beside FAULT_NAMES_KEY: each such file as it was before its failed read
FAULT_SQL = ("SELECT key, value FROM meta WHERE key IN ('sidecar_errors', "  # an index's record of its unread sidecars
             f"'{FAULT_NAMES_KEY}', '{STAMPS_KEY}')")
_LEGACY_FAULT = re.compile(r"evidence_corrupt: unreadable sidecar ([^/\\]+\.members\.json)")  # SidecarCorrupt's own words


def recorded_names(recorded: dict) -> Optional[list]:
    """The sidecars an index's build could not read, from its meta rows (``FAULT_SQL``): their names
    (``FAULT_NAMES_KEY``), else, in an index an earlier body built, the names its fault messages carry
    (``sidecar_errors``, the build's ``SidecarCorrupt`` words); ``None`` when a message names no sidecar, which only a
    rebuild can settle (``repair_faults``). Raises ``ValueError`` for rows it cannot decode."""
    if FAULT_NAMES_KEY in recorded:
        return json.loads(recorded[FAULT_NAMES_KEY])
    found = [_LEGACY_FAULT.fullmatch(str(text)) for text in json.loads(recorded.get("sidecar_errors") or "[]")]
    return [match.group(1) for match in found] if all(found) else None


def names_cleared(directory: pathlib.Path, names: Any, read_sidecar: Callable[[pathlib.Path], Any]) -> bool:
    """Whether one of the sidecars a build could not read now reads, or is gone (the index no longer misses it): a
    narrow read of those names alone (``_now_read``), no listing, no lock."""
    return any(_now_read(directory / pathlib.Path(str(name)).name, read_sidecar) is not False for name in names)


def _now_read(path: pathlib.Path, read_sidecar: Callable[[pathlib.Path], Any]) -> Any:
    """``names_cleared``'s narrow look at one recorded sidecar: its content when it reads, ``None`` when it is gone,
    ``False`` when it still fails or cannot be looked at now (a special file is never opened: a FIFO would wait)."""
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            return False
        return read_sidecar(path)
    except FileNotFoundError:
        return None
    except OSError:  # SidecarCorrupt is an OSError: still unreadable, still recorded
        return False


def repair_faults(index: pathlib.Path, tier: str, read_sidecar: Callable[[pathlib.Path], Any],
                  write_rows: Callable[[Any, pathlib.Path, Any], None], owe: Callable[[], Any]) -> Optional[int]:
    """A usable index's own repair of the sidecars its build recorded unreadable (``recorded_names``, an earlier body's
    index included), asked by ``evidence_packs.ensure_index`` under the rebuild lock, never on a reader's path: each
    that reads now has its pack's rows written by their keys into this same index (``write_rows``), one gone is no
    longer missed, and the meta rows keep only those still failing, each as statted just before this read
    (``STAMPS_KEY``), so a change that left one unreadable wakes no look again (``sidecars_changed``). One short write,
    never a second index; every other row stays as it was. Returns how many it settled; ``None`` only for a fault that
    names no sidecar, which only a rebuild settles, and for SQLite's verdict that the file itself is damaged (``damaged``,
    at its read or its write), which is owed first (``owe``: the mark). An index it cannot read now for any other cause
    proves nothing (``0``); a disk too full for the rows raises its space witness (``IndexRebuildBlocked``) and leaves
    the index and its record as they were: every committed row still answers."""
    with contextlib.ExitStack() as opened:
        try:
            conn = opened.enter_context(contextlib.closing(store.connect(index, tier)))
            recorded = dict(conn.execute(FAULT_SQL).fetchall())
            names = recorded_names(recorded)
            if not names:
                return 0 if names is not None else None
            before = {str(name): sidecar_stamp(index.parent / pathlib.Path(str(name)).name) for name in names}
            looked = {name: _now_read(index.parent / pathlib.Path(name).name, read_sidecar) for name in before}
            settled = {name: sidecar for name, sidecar in looked.items() if sidecar is not False}
            left = [name for name in before if name not in settled]
            if not settled and json.loads(recorded.get(STAMPS_KEY) or "null") == {name: before[name] for name in left}:
                return 0
            messages = [text for text in json.loads(recorded.get("sidecar_errors") or "[]")
                        if not (match := _LEGACY_FAULT.fullmatch(str(text))) or match.group(1) not in settled]
            page = int(conn.execute("PRAGMA page_size").fetchone()[0])
        except (sqlite3.Error, ValueError) as exc:
            if damaged(exc):
                owe()
                return None
            return 0
        try:
            with store.transaction(conn, write=True):
                for name, sidecar in settled.items():
                    if sidecar is not None:
                        write_rows(conn, index.with_name(pathlib.Path(name).name.removesuffix(".members.json") + ".xz"),
                                   sidecar)
                conn.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)",
                                 [("sidecar_errors", json.dumps(messages)), *fault_meta(left, before)])
        except sqlite3.Error as exc:  # rolled back: the rows committed before stay as they were
            if damaged(exc):
                owe()
                return None
            if not settled:
                return 0  # the stamps alone are best effort
            if disk_full(exc) and (witness := space_witness(index, index.with_name(".repair"), page)):
                raise IndexRebuildBlocked(witness) from exc
            raise
    return len(settled)


def sidecar_stamp(path: pathlib.Path) -> Optional[list]:
    """A sidecar as a stat sees it: identity, size, write and change times and mode, so a rewrite, a ``chmod`` or a
    replacement all differ (``None``: absent; ``[errno]``: cannot be statted)."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return [exc.errno]
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode]


def stamps(directory: pathlib.Path, names: Any) -> dict:
    """Each named sidecar's ``sidecar_stamp``, taken before the build reads any of them."""
    return {str(name): sidecar_stamp(directory / str(name)) for name in names}


def fault_meta(missing: Any, before: dict) -> list:
    """The build's meta rows for the sidecars it could not index: their names (``FAULT_NAMES_KEY``) and, add-only,
    each one's stamp from before its read (``STAMPS_KEY``). A file changed during or after the build no longer
    matches what failed, so the dispatcher wakes for it; an index without the stamps is read as before."""
    names = sorted(missing)
    return [(FAULT_NAMES_KEY, json.dumps(names)), (STAMPS_KEY, json.dumps({name: before.get(name) for name in names}))]


def sidecar_witness(directory: pathlib.Path, names: Any, recorded: Any = None) -> Optional[dict]:
    """What a usable index missing the sidecars its build recorded unreadable (``FAULT_NAMES_KEY``) waits for: each
    such file's stamp before the read that failed (``STAMPS_KEY``); an index built before stamps were recorded
    gives each file's stamp now. ``None`` when it misses none."""
    if not isinstance(names, list) or not names:
        return None
    recorded = recorded if isinstance(recorded, dict) else {}
    return {"kind": "sidecar", "names": {str(name): recorded[str(name)] if str(name) in recorded
                                         else sidecar_stamp(directory / pathlib.Path(str(name)).name)
                                         for name in sorted(names)}}


def sidecars_changed(directory: pathlib.Path, retry: Any) -> bool:
    """Whether a sidecar witness no longer holds: one of its files appeared, went, was written or had its mode changed
    since the read that failed (stats only). A release that leaves the file's stat as it was (a transient read error)
    is found by an actual read at the retry look (``sidecars_read``); a file still unreadable is witnessed again by the
    build that read it, so an unchanged unreadable sidecar never starts a pass alone."""
    if not isinstance(retry, dict) or retry.get("kind") != "sidecar" or not isinstance(retry.get("names"), dict):
        return False
    return any(sidecar_stamp(directory / pathlib.Path(str(name)).name) != stamp
               for name, stamp in retry["names"].items())


def sidecars_read(directory: pathlib.Path, retry: Any, read_sidecar: Callable[[pathlib.Path], Any]) -> bool:
    """The retry look's narrow read of a sidecar witness's files (``names_cleared``): a refusal released with the
    file's bytes and stat as they were is found only here, so a still unreadable file starts no pass of its own. A
    fault witness (the index's record of them could not be read: ``_missing``) is asked again."""
    if isinstance(retry, dict) and retry.get("kind") == "fault":
        return True
    if not isinstance(retry, dict) or retry.get("kind") != "sidecar" or not isinstance(retry.get("names"), dict):
        return False
    return names_cleared(directory, list(retry["names"]), read_sidecar)


def recorded_witness(directory: pathlib.Path, recorded: dict) -> Optional[dict]:
    """The witness (``sidecar_witness``) of what an index's meta rows (``FAULT_SQL``) record unread, an earlier body's
    index included (its stamps then are the files' now); ``None`` when it records none it can name."""
    try:
        names = recorded_names(recorded)
        return sidecar_witness(directory, names, json.loads(recorded[STAMPS_KEY]) if STAMPS_KEY in recorded else None)
    except ValueError:
        return None


# ---- the ``evidence_index`` job: an owed index of the frozen archives, on the root and its retained drives ----

NAME = "evidence_index"  # the maintenance job (``maintenance.JOBS``, ordinary lane); its row keeps the root's ``retry``
CHILD_INDEX = "evidence_child_index"  # obligations set of the root: retained child drives whose index is owed


def owe_child_index(root: pathlib.Path, drive: pathlib.Path) -> None:
    """Boot's addressed record (``store_journal.prepare_children``) of a retained child drive whose index is owed
    (``evidence_packs.index_owed``). A child has no maintenance of its own, so the root's job rebuilds it at this
    address, never by a walk of the descendants. The debt itself is the child's own mark or missing file: a record
    lost to a refused write is made again by the next boot that sees it. An existing record keeps its witness."""
    # The walk names drives under the physical root, whatever spelling of it the caller holds.
    address = pathlib.Path(drive).relative_to(pathlib.Path(root).resolve()).as_posix()
    with store.open_store(root, write=True) as txn:
        if txn.get_row(CHILD_INDEX, address) is None:
            txn.put_row(CHILD_INDEX, address, {})


def _child_drive(root: pathlib.Path, address: str,
                 custody: Optional[contextlib.ExitStack] = None) -> Optional[pathlib.Path]:
    """A recorded address, accepted only as a chain of own child layouts, each opened as a real directory of its
    parent (``task_custody.own_child_drives``: confined, no link) before the next is asked. ``None``: the address
    names no such layout, or the layout is proven absent. A layout that cannot be opened now raises ``OSError``:
    unknown, never absent. Nothing is read at an address before this accepts it. With ``custody`` each link is
    opened under its owner's custody lock (``task_custody_lock``, taken without waiting into that stack; a held one
    raises ``CustodyBusy``), the lock that settlement moves the link under. A link's lock lives in the drive one
    link further out (``canonical_owner_root``), which the lock already held keeps in place: no lock is taken in a
    drive this walk has not accepted, so a retired link is proven absent and nothing is created where it was."""
    from ouroboros.task_custody import CustodyBusy, child_layout_owner, own_child_drives, task_custody_lock

    parts, drive = pathlib.PurePosixPath(address).parts, root
    if not parts or pathlib.PurePosixPath(address).is_absolute():
        return None
    while parts:
        size = next((size for size in (2, 4) if len(parts) >= size and child_layout_owner(parts[:size])), 0)
        if not size:
            return None
        try:
            owner = child_layout_owner(parts[:size])
            if custody is not None and not custody.enter_context(task_custody_lock(drive, owner, timeout_sec=0)):
                raise CustodyBusy(f"a settlement holds the custody of {owner}")
            layouts = own_child_drives(drive, owner, strict=True)
        except ValueError:  # no task id owns this spelling
            return None
        found = next((path for path in layouts if path.parts[-size:] == parts[:size]), None)
        if found is None:
            return None
        drive, parts = found, parts[size:]
    return drive


def _child_packs(root: pathlib.Path, address: str) -> Optional[pathlib.Path]:
    """The accepted child drive that has a packs folder of its own, else ``None`` (nothing is owed there);
    ``OSError``: cannot be looked at now."""
    from ouroboros import evidence_packs as packs
    from ouroboros.confined_files import real_directory

    drive = _child_drive(root, address)
    return drive if drive is not None and real_directory(packs.packs_dir(drive)) else None


def enroll_observed(drive: pathlib.Path, *, recorded: Optional[dict] = None) -> None:
    """A read's observation of an index debt on an admitted root, recorded where the job looks: a retained child's
    owed index (``evidence_packs.index_owed``) as its ``CHILD_INDEX`` record; an index a read by sha found missing the
    sidecars its meta rows record unread (``recorded``) as their witness (``recorded_witness``), in the child's record
    or, on the main root, the job's ``retry``. The main root's own owed index is its mark, a stat the job reads.
    Never waits: a store held now records nothing, and the next read that meets the same debt records it (a child's
    mark also by a boot that walks the drives, ``owe_child_index``). Never derives the writable root from the reader's path."""
    from ouroboros import evidence_packs as packs, maintenance_jobs
    from ouroboros.confined_files import physical_path, root_spellings
    from ouroboros.install_identity import canonical_root

    try:
        spellings = root_spellings(canonical_root())
        parent, child = spellings[0], physical_path(spellings, drive.absolute())
        if parent != child and not child.is_relative_to(parent):
            return
        witness = None if recorded is None else recorded_witness(packs.packs_dir(child), recorded)
        with store.acquisition_budget(0):
            if parent == child:
                if witness is not None and (maintenance_jobs.job(parent, NAME) or {}).get("retry") != witness:
                    maintenance_jobs.record(parent, NAME, retry=witness)
                return
            address = child.relative_to(parent).as_posix()
            owed = packs.index_owed(child)
            if _child_packs(parent, address) != child or not (owed or witness):
                return
            with store.open_store(parent, write=True) as txn:
                if txn.get_row(CHILD_INDEX, address) != (record := {} if owed else {"retry": witness}):
                    txn.put_row(CHILD_INDEX, address, record)
    except (OSError, ValueError, sqlite3.Error, store.StoreError):
        log.debug("Could not record an observed evidence index debt", exc_info=True)


def _held(drive: pathlib.Path, retry: Any, *, look: bool) -> bool:
    """Whether DRIVE's recorded witness still holds its rebuild back, by stats (``look``: the look of a child that
    runs anyway also reads a witnessed sidecar's bytes, ``sidecars_read``): a fault waits for such a look; a sidecar
    the index was built without, unchanged and still unreadable, holds until it changes or the index is owed again;
    a full disk or a held index lock (``blocked``) while it is still observed."""
    from ouroboros import evidence_packs as packs

    directory = packs.packs_dir(drive)
    if not isinstance(retry, dict):
        return False
    if retry.get("kind") == "fault":
        return not look
    if retry.get("kind") == "sidecar":
        return not (packs.index_owed(drive) or sidecars_changed(directory, retry)
                    or look and sidecars_read(directory, retry, packs.read_sidecar))
    return blocked(retry, directory=directory, lock=drive / "state" / packs.INDEX_LOCK_NAME,
                   stale_sec=packs._INDEX_LOCK_STALE_SEC, index=directory / packs.INDEX_NAME)


def _owes(drive: pathlib.Path, retry: Any, *, look: bool) -> bool:
    from ouroboros import evidence_packs as packs

    return (packs.index_owed(drive) or isinstance(retry, dict)) and not _held(drive, retry, look=look)


def due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Owed work, from the markers alone: the root's owed index (its mark or missing file) or its recorded witness no
    longer holding, then each retained child the root's ``CHILD_INDEX`` records name (one read of the set, a few stats
    at each recorded address: never a walk of the descendant drives). A record whose address names no own child with
    packs any more is due too, to be retired; an address that cannot be looked at now starts nothing."""
    from ouroboros import obligations

    root = pathlib.Path(root)
    if _owes(root, row.get("retry"), look=child):
        return True
    try:
        records = obligations.members(root, CHILD_INDEX)
    except store.StoreError as exc:
        maintenance_jobs.observe_refusal(exc)
        return False  # the store answers later; the records stay

    def owed(address: str, facts: Dict[str, Any]) -> bool:
        try:
            drive = _child_packs(root, address)
            return drive is None or _owes(drive, facts.get("retry") or None, look=child) or not facts
        except OSError:
            return False

    return any(owed(address, facts) for address, facts in records.items())


def _missing(drive: pathlib.Path) -> Optional[Dict[str, Any]]:
    """The witness (``recorded_witness``) of the sidecars DRIVE's usable index was built without: each as it was
    statted before the last read that failed; ``None``: none, or the index is owed its rebuild, a debt of its own. A
    usable index that cannot say now (held past the wait, a refused read) is a fault witness, never none."""
    from ouroboros import evidence_packs as packs

    try:
        with packs.open_index(drive) as conn:
            recorded = dict(conn.execute(FAULT_SQL).fetchall())
    except (OSError, sqlite3.Error, store.StoreError) as exc:
        maintenance_jobs.observe_refusal(exc)
        return None if packs.index_owed(drive) else {"kind": "fault", "class": type(exc).__name__}
    return recorded_witness(packs.packs_dir(drive), recorded)


def _rebuild(drive: pathlib.Path) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """One drive's owed index rebuilt or repaired (``evidence_packs.ensure_index``): ``(whether it was rebuilt, what
    it waits for next)``; ``None``: it owes nothing. Contention propagates (``store.StoreBusy``: due again)."""
    from ouroboros import evidence_packs as packs

    try:
        built = packs.ensure_index(drive) is not None
    except IndexRebuildBlocked as exc:
        maintenance_jobs.observe_refusal(exc)
        return False, exc.retry
    except store.StoreBusy:
        raise
    except (OSError, sqlite3.Error, store.StoreError) as exc:
        packs.record_storage_pack(drive, phase="fault", task_id="", exception_class=type(exc).__name__)
        return False, {"kind": "fault", "class": type(exc).__name__}
    return built, {} if packs.index_owed(drive) else _missing(drive)


def run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """Rebuild the root's owed index, then each recorded child's, under that child's custody: settlement moves a drive
    to the trash only under its owner's custody lock (``task_custody``), so the address is accepted again link by link
    under each custody taken without waiting (``_child_drive``) before the first write, and a drive retired in between
    is proven absent: nothing is created where it was. A record retires when its child owes nothing or its address is
    proven to name no own child with packs; one still owed keeps what it waits for. Stop leaves the rest pending."""
    from ouroboros import evidence_packs as packs, obligations
    from ouroboros.confined_files import real_directory
    from ouroboros.task_custody import CustodyBusy

    root, rebuilt = pathlib.Path(root), 0

    retry = (maintenance_jobs.job(root, NAME) or {}).get("retry")
    if _owes(root, retry, look=True):
        built, retry = _rebuild(root)
        rebuilt += built
        maintenance_jobs.record(root, NAME, retry=retry or None)
    stopped = False
    for address, facts in obligations.members(root, CHILD_INDEX).items():
        if should_stop():
            stopped = True
            break
        try:
            with contextlib.ExitStack() as custody:
                drive = _child_drive(root, address, custody)
                if drive is not None and not real_directory(packs.packs_dir(drive)):
                    drive = None
                if drive is not None and _held(drive, facts.get("retry") or None, look=True):
                    continue
                built, retry = _rebuild(drive) if drive is not None else (False, None)
        except CustodyBusy:
            built, retry = False, {"kind": "fault", "class": "CustodyBusy"}
        except (OSError, store.StoreBusy) as exc:  # unknown, never absence: the record stays as it is
            maintenance_jobs.observe_refusal(exc)
            log.warning("The retained child %s could not be looked at; its index record stays", address, exc_info=True)
            continue
        rebuilt += built
        try:
            with store.open_store(root, write=True) as txn:
                if retry is None:
                    txn.delete_row(CHILD_INDEX, address)
                else:
                    txn.put_row(CHILD_INDEX, address, {"retry": retry} if retry else {})
        except store.StoreError as exc:  # a refused write leaves the record for a later look
            maintenance_jobs.observe_refusal(exc)
    return {"state": "pending" if stopped else "done", "items": rebuilt}
