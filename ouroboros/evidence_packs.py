"""Whole-task xz evidence, verified readers and restore; protocol: docs/PERSISTENCE.md, evidence pack row."""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import lzma
import os
import pathlib
import sqlite3
import stat
import threading
import time
import uuid
import zlib
from functools import partial
from itertools import chain, islice, product
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Tuple

from ouroboros import evidence_index_retry as index_retry
from ouroboros.evidence_index_retry import IndexRebuildBlocked as IndexRebuildBlocked
from ouroboros import store
from ouroboros.evidence_part_cache import (
    HINT_BATCH_VIEWS,
    PART_CACHE_BYTES as PART_CACHE_BYTES,
    active_part_cache,
    call_body_hint_names,
    call_body_hints,
    loose_view_digests,
    part_cache_scope as part_cache_scope,
)
from ouroboros.evidence_xz import ORIGIN, READ_CHUNK as READ_CHUNK, frame_at, frame_map, verified_bytes
from ouroboros.evidence_xz import EvidenceCorrupt as EvidenceCorrupt
from ouroboros.evidence_xz import PackReader as _PackReader
from ouroboros.shared_values import splice_chunks
from ouroboros.utils import fsync_folder, replace_atomic, utc_now_iso, write_bytes_atomic

PACKS_REL = pathlib.Path("observability/packs")
INDEX_NAME = "index.sqlite"
INDEX_LOCK_NAME = "packs_index.lock"  # the name lock under state/ around every index access
DAMAGED_MARK = ".index.sqlite.damaged"  # left by a read that met the live index unusable or damaged; its rebuild removes it
_UNUSABLE = ("no such table: meta", "no such column: key", "no such column: value", "unsupported file format")
INDEX_WAIT_SEC = 5.0
_INDEX_LOCK_STALE_SEC = 90.0  # the same proof window both for the name lock and its retry witness
FORMAT_VERSION = 1
INDEX_SCHEMA_VERSION = 2
CODEC, PRESET = "xz", 1
XZ_FRAME_BYTES = 4 << 30  # target uncompressed bytes per stream; a member stays whole
MIN_DICT_SIZE, MAX_DICT_SIZE = 4096, 64 << 20
CHECKPOINTS_REL = pathlib.PurePosixPath("source_handles/context_checkpoints")
CHECKPOINT = "checkpoint"
BLOB_KINDS = frozenset({"json", "txt", "bin"})
#: ``<sha256>.json.shared.gz``: a request view's skeleton, each repeated element a blob of its own
#: (``observability.write_shared_blob``); ``blob_bytes`` splices the exact whole back and verifies it.
SHARED_PLACEMENT_SUFFIX = ".shared.gz"
_APPLICATION_ID = {store.TIER_ENFORCED: 0x4F555045, store.TIER_NAME: 0x4F55504E}  # 'OUPE' / 'OUPN'
_FRAMES_TABLE = """CREATE TABLE IF NOT EXISTS xz_frames (
  task_id TEXT NOT NULL, generation INTEGER NOT NULL,
  raw_start INTEGER NOT NULL CHECK (typeof(raw_start) = 'integer'),
  packed_start INTEGER NOT NULL CHECK (typeof(packed_start) = 'integer'),
  PRIMARY KEY (task_id, generation, raw_start)) WITHOUT ROWID"""
_INDEX_SCHEMA = """
CREATE TABLE packs (task_id TEXT NOT NULL, generation INTEGER NOT NULL, path TEXT NOT NULL,
  raw_total INTEGER NOT NULL, packed_total INTEGER NOT NULL, verified_at TEXT, members INTEGER NOT NULL,
  PRIMARY KEY (task_id, generation));
CREATE TABLE members (sha256 TEXT NOT NULL, task_id TEXT NOT NULL, generation INTEGER NOT NULL,
  offset INTEGER NOT NULL, size INTEGER NOT NULL, kind TEXT NOT NULL, PRIMARY KEY (sha256, kind, task_id, generation));
CREATE TABLE handles (task_id TEXT NOT NULL, rel_path TEXT NOT NULL, sha256 TEXT NOT NULL,
  generation INTEGER NOT NULL, PRIMARY KEY (task_id, rel_path));
CREATE TABLE swept (task_id TEXT PRIMARY KEY, stamps TEXT NOT NULL);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
""" + _FRAMES_TABLE + ";"
_READERS: Dict[str, "_PackReader"] = {}
_READERS_LOCK = threading.Lock()
_READERS_MAX = 4
_KEPT: Tuple[str, Dict[str, tuple]] = ("", {})  # the task read last: per sidecar path, (file state, brief)


class SidecarCorrupt(OSError):
    """Unreadable pack authority; restore and its preflight must refuse."""


class EvidenceUnavailable(OSError):
    """``evidence_unavailable``: where the bytes lie cannot be learned NOW (``reason``: ``busy``, ``damaged``, ``tier_mismatch``,
    ``unreadable``: a failed open or read, no verdict on the file); the address stays good. Never absence, never corruption.
    ``copy``: the last confirmed pack-copy failure (``absent`` or ``corrupt``) this read observed, else ``""``."""

    def __init__(self, message: str, *, reason: str, copy: str = "", cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.reason, self.copy = reason, copy
        if cause is not None:
            self.__cause__ = cause


def evidence_read_contended(exc: BaseException | None) -> bool:
    """A busy source, including one masked by the preferred diagnostic of this blob lookup."""
    if isinstance(exc, store.StoreBusy):
        return exc.reason == "contention"
    if getattr(exc, "_evidence_read_contended", False) is True:
        return True
    if isinstance(exc, EvidenceUnavailable):
        return exc.reason == "busy"
    if isinstance(exc, sqlite3.Error):
        return store.busy(exc, exact=True)
    from ouroboros.task_source_store import ContainerLockBusy, SourceContainerBusy

    return (isinstance(exc, (ContainerLockBusy, SourceContainerBusy))
            or isinstance(exc, OSError) and getattr(exc, "winerror", None) in (32, 33))


def packs_dir(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / PACKS_REL


def pack_name(task_id: str, generation: int) -> str:
    return f"{task_id}.xz" if int(generation) == 1 else f"{task_id}.{int(generation)}.xz"


def sidecar_name(task_id: str, generation: int) -> str:
    return pack_name(task_id, generation)[:-3] + ".members.json"


def dict_size_for(raw_total: int) -> int:
    """min(64 MiB, next power of two >= the task's raw total), at least 4096."""
    size = MIN_DICT_SIZE
    while size < raw_total and size < MAX_DICT_SIZE:
        size <<= 1
    return min(size, MAX_DICT_SIZE)


def read_sidecar(path: pathlib.Path, *, raw: Optional[bytes] = None) -> Dict[str, Any]:
    """Validate member authority; frame_map only supplies hints, and verify_pack tests them before unlink."""
    try:
        data = json.loads(path.read_text(encoding="utf-8") if raw is None else raw)
        if (not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION or data.get("codec") != CODEC
                or not isinstance(data.get("members"), list) or not data.get("task_id")
                or any(type(data[key]) is not int for key in ("generation", "raw_total", "packed_total", "dict_size", "preset"))
                or data["generation"] < 1 or sidecar_name(data["task_id"], data["generation"]) != path.name
                or len(data["pack_sha256"]) != 64 or data["pack_sha256"].strip("0123456789abcdef")
                or data["packed_total"] <= 0 or data["preset"] != PRESET
                or data["dict_size"] != dict_size_for(data["raw_total"])):
            raise ValueError("invalid pack header")
        offset, blobs = 0, False
        for member in sorted(data["members"], key=lambda m: m["offset"]):
            member.pop("frame", None)  # reader annotation, derived only from the generation's map
            if (member["kind"] not in BLOB_KINDS | {CHECKPOINT}
                    or any(type(member[key]) is not int for key in ("size", "offset"))
                    or member["size"] < 0 or member["offset"] != offset
                    or len(member["sha256"]) != 64 or member["sha256"].strip("0123456789abcdef")):
                raise ValueError("invalid pack member")
            if member["kind"] == CHECKPOINT:
                rel = pathlib.PurePosixPath(member["path"])
                if blobs or len(rel.parts) != 3 or rel.parts[:2] != CHECKPOINTS_REL.parts or rel.stem.rsplit("-", 1)[-1] != member["sha256"]:
                    raise ValueError("invalid checkpoint prefix")
            else:
                blobs = True
            offset += member["size"]
        if offset != data["raw_total"]:
            raise ValueError("invalid pack extent")
        return data
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SidecarCorrupt(f"evidence_corrupt: unreadable sidecar {path.name}") from exc


def _sidecar_names(root: Any) -> set[str]:
    try:
        return {name for name in os.listdir(packs_dir(root))
                if not name.startswith(".") and name.endswith(".members.json")}
    except FileNotFoundError:
        return set()


def _exists(path: pathlib.Path) -> bool:
    """Whether something is at ``path``; a refused look raises (from Python 3.14 ``Path.exists`` calls it absence)."""
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _own_sidecar(name: str, task_id: str) -> bool:
    """A name one of this task's generations may carry: the exact spelling, including task IDs
    containing dots/digits (``a.2`` is ``a`` generation 2 or ``a.2`` generation 1; the sidecar's
    own ``task_id`` decides). A sidecar is valid only under its own name, so no other name holds
    this task's members."""
    prefix = name.removesuffix(".members.json")
    return prefix == task_id or (prefix.startswith(task_id + ".") and prefix[len(task_id) + 1:].isdigit())


def _task_sidecar_names(root: Any, task_id: str) -> Iterator[str]:
    """This task's sidecar names, generation after generation, found by their spelling instead of listing
    the directory. The archives' writer gave a task the first free generation after its newest and no published name
    is ever removed, so the task's occupied generations run from 1 (a torn pack, or a homonym's sidecar
    such as ``a.2`` generation 1 for ``a``, occupies one too) and the first free one ends them."""
    directory, generation = packs_dir(root), 1
    while True:
        name = sidecar_name(task_id, generation)
        if _exists(directory / name):
            yield name
        elif not _exists(directory / pack_name(task_id, generation)):
            return
        generation += 1


def list_sidecars(root: Any, *, errors: Optional[list] = None,
                  names: Optional[set[str]] = None) -> Iterator[Tuple[pathlib.Path, Dict[str, Any]]]:
    """Read pack authority one sidecar at a time: ``names`` (a task's own), else every published one (the
    builder's and the restore's walks, never a reader's); the index builder collects faults in ``errors``."""
    directory = packs_dir(root)
    for name in sorted(_sidecar_names(root) if names is None else names):
        try:
            sidecar = read_sidecar(directory / name)
        except SidecarCorrupt as exc:
            if errors is None:
                raise
            errors.append(exc)
            continue
        yield directory / name, sidecar



def _reader(path: pathlib.Path) -> _PackReader:
    key = str(path)
    with _READERS_LOCK:
        reader = _READERS.get(key)
        if reader is None:
            if len(_READERS) >= _READERS_MAX:
                # A caller still decoding owns its reader until the read returns.
                _evicted = _READERS.pop(next(iter(_READERS)))  # release outside the cache lock
            reader = _READERS[key] = _PackReader(path)
    return reader


def pack_reader_position(path: str) -> tuple:
    """Use an idle cached decoder's actual cursor; never open a pack or wait for a decode to finish."""
    with _READERS_LOCK:
        reader = _READERS.get(path)
    position = reader.position_if_idle() if reader is not None else None
    return () if position is None else (path, position)


def member_bytes(pack_path: pathlib.Path, member: Dict[str, Any], *, anchor: Any = None, witnessed=None,
                 _hint_opener=None) -> bytes:
    """Verify a member with or without an optional seek hint, using a confined descriptor when supplied."""
    offset, size, sha = int(member["offset"]), int(member["size"]), member["sha256"]
    frame = member.get("frame") or ORIGIN
    if anchor is None:
        return _reader(pack_path).read_verified(offset, size, sha, frame=frame, witnessed=witnessed, opener=_hint_opener)
    from ouroboros.confined_files import open_confined_file

    handle, _ = open_confined_file(anchor, pack_path.relative_to(anchor).parts)
    with handle:
        if frame != ORIGIN:
            handle.seek(frame[1])
            try:
                with lzma.LZMAFile(handle, "rb") as stream:
                    return verified_bytes(stream, offset - frame[0], size, sha, pack_path.name)
            except EvidenceCorrupt:
                handle.seek(0)  # retry on the admitted descriptor, not by path
        with lzma.LZMAFile(handle, "rb") as stream:
            return verified_bytes(stream, offset, size, sha, pack_path.name)


def index_tier(root: pathlib.Path) -> str:
    from ouroboros.platform_layer import kernel_file_locks_enforced

    return store.TIER_ENFORCED if kernel_file_locks_enforced(root / "state" / store.LOCK_NAME) else store.TIER_NAME


_damaged = index_retry.damaged  # SQLite's verdict on the file itself, which the in-place repair also meets


def mark_if_damaged(root: Any, exc: Optional[BaseException]) -> None:
    """Leave ``DAMAGED_MARK`` for the index job when ``exc`` is that verdict on ``root``'s index (best effort)."""
    if _damaged(exc):
        with contextlib.suppress(OSError):  # a root may be read-only: the read's answer stands either way
            (packs_dir(root) / DAMAGED_MARK).touch()


def _index_valid(path: pathlib.Path, tier: str, *, wait_sec: float = INDEX_WAIT_SEC, reader: bool = False,
                 deadline: Optional[float] = None) -> bool:
    """The cache's O(1) facts: its header names ``tier`` and its meta row this schema version, which a file refusing
    that read itself (``_UNUSABLE``) fails; damage behind them shows at the read meeting it. Busy, I/O or a refused open
    propagates; only the builder acts on this runtime's tier or journal policy (a reader may be another runtime's)."""
    actual_tier = store.header_tier(path, _APPLICATION_ID)
    if actual_tier != tier:
        if reader and actual_tier is not None:
            raise EvidenceUnavailable("evidence_unavailable: the evidence index uses another lock tier",
                                      reason="tier_mismatch")
        return False
    try:
        with contextlib.closing(store.connect(path, tier, wait_sec=wait_sec, _deadline=deadline)) as conn:
            version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    except sqlite3.Error as exc:
        if isinstance(exc, store.StoreOpenUnavailable):
            raise  # a failed identity probe gives neither a schema verdict nor a journal conversion decision
        if store.busy(exc, exact=True):
            raise store.StoreBusy("evidence index validation busy", reason="contention") from exc
        if _damaged(exc) or isinstance(exc, sqlite3.OperationalError) and str(exc) in _UNUSABLE:
            return False
        if not reader and store.wal_file(path) and store._journal_mode(path, tier) != "WAL":
            return False
        raise
    return version is not None and version[0] == str(INDEX_SCHEMA_VERSION)


def _usable(path: pathlib.Path, tier: str) -> Optional[bool]:
    """The builder's ``_index_valid``: any failure but contention is not usable; ``None``: unknown, never owed for it."""
    with contextlib.suppress(OSError, sqlite3.Error):
        return _index_valid(path, tier)
    return None


def _index_rows(conn: sqlite3.Connection, pack_path: pathlib.Path, sidecar: Dict[str, Any]) -> None:
    """One generation's rows, each by its key: a sidecar never changes, so indexing it again rewrites the
    same rows (a supplied verification time refreshes, a recovery without one preserves it) and scans nothing (the
    members' key leads with the sha)."""
    task_id, generation = str(sidecar["task_id"]), int(sidecar["generation"])
    conn.execute("INSERT OR REPLACE INTO packs VALUES (?,?,?,?,?,coalesce(?,"
                 "(SELECT verified_at FROM packs WHERE task_id=? AND generation=?)),?)", (
        task_id, generation, pack_path.name, int(sidecar.get("raw_total") or 0), int(sidecar.get("packed_total") or 0),
        sidecar.get("verified_at"), task_id, generation, len(sidecar["members"])))
    for member in sidecar["members"]:
        conn.execute("INSERT OR REPLACE INTO members VALUES (?,?,?,?,?,?)", (
            member["sha256"], task_id, generation, int(member["offset"]), int(member["size"]), member["kind"]))
        if member["kind"] == CHECKPOINT and member.get("path"):
            conn.execute("INSERT OR REPLACE INTO handles VALUES (?,?,?,?)",
                         (task_id, str(member["path"]), member["sha256"], generation))
    if frames := frame_map(sidecar):
        conn.execute(_FRAMES_TABLE)  # additive; old schema-2 readers and writers use their tables unchanged
        conn.executemany("INSERT OR REPLACE INTO xz_frames VALUES (?,?,?,?)",
                         ((task_id, generation, raw, packed) for raw, packed in frames[1:]))


def _index_wait(wait_sec: float = INDEX_WAIT_SEC) -> float:
    return store.bounded_wait(min(wait_sec, INDEX_WAIT_SEC))


@contextlib.contextmanager
def _index_rebuild_lock(root: pathlib.Path):
    held = False
    try:
        with store.name_lock(root, INDEX_LOCK_NAME, timeout_sec=_index_wait(), stale_sec=_INDEX_LOCK_STALE_SEC):
            held = True
            yield
    except store.StoreBusy as exc:
        if not held and exc.reason == "contention" and (identity := index_retry.lock_state(root / "state" / INDEX_LOCK_NAME, _INDEX_LOCK_STALE_SEC)) is not None:
            raise IndexRebuildBlocked({"kind": "lock", "identity": identity}, refusal=exc) from exc
        raise


def ensure_index(root: Any) -> Optional[Dict[str, Any]]:
    """The cache's one builder, run by the maintenance job ``evidence_index`` (``evidence_index_retry.run``) on the root
    and on each retained child it owes; the sidecars it reads are frozen (no body writes a pack). A cache marked (``DAMAGED_MARK``), failing its O(1) facts or that the builder cannot open but for contention
    (``_usable``) is rebuilt from the sidecars, one at a time, into a private file that must pass a whole-file check
    before it replaces the old one under the index lock (a usable index another builder published meanwhile wins, with
    its later writes; only a replaced index with journals is removed before rename): its facts, one ``index_rebuilt``
    row; the mark goes. A usable cache missing sidecars its build recorded unreadable gets the rows of each that reads
    now, by their keys (``index_retry.repair_faults``: ``{"repaired": n}``, one ``index_repaired`` row); ``None``: none.
    SQLite's verdict of damage met there owes the cache (the mark) and is rebuilt whole the same way; any other refusal
    of that repair, a full disk among them, leaves the cache unmarked and answering every committed row by sha.
    A disk too full raises its space witness (``IndexRebuildBlocked``; ``evidence_index_retry.blocked``) and owes the
    rebuild (``owe_index``, best effort) only for a cache known unusable: a usable one keeps answering reads by sha."""
    root = pathlib.Path(root)
    path, tier = packs_dir(root) / INDEX_NAME, index_tier(root)
    mark = path.parent / DAMAGED_MARK
    with _index_rebuild_lock(root):
        usable = not mark.exists() and _usable(path, tier)
        repaired = index_retry.repair_faults(path, tier, read_sidecar, _index_rows, lambda: owe_index(root)) if usable else None
    if repaired:
        record_storage_pack(root, phase="index_repaired", repaired=repaired)
    if repaired is not None:
        return {"repaired": repaired} if repaired else None
    started, faults, count = time.monotonic(), [], 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
    page_bytes = 0
    try:
        with contextlib.closing(store.connect(tmp, tier, create=True)) as conn:
            page_bytes = int(conn.execute("PRAGMA page_size").fetchone()[0])
            conn.execute(f"PRAGMA application_id = {_APPLICATION_ID[tier]}")
            conn.executescript(_INDEX_SCHEMA)
            with store.transaction(conn, write=True):
                conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(INDEX_SCHEMA_VERSION),))
                conn.execute("INSERT INTO meta VALUES ('built_at', ?)", (utc_now_iso(),))
                names, indexed = _sidecar_names(root), set()
                before = index_retry.stamps(path.parent, names)  # what a failed read below is compared against
                for sidecar_path, sidecar in list_sidecars(root, errors=faults, names=names):
                    _index_rows(conn, sidecar_path.with_name(pack_name(sidecar["task_id"], sidecar["generation"])), sidecar)
                    indexed.add(sidecar_path.name)
                    count += 1
                conn.execute("INSERT INTO meta VALUES ('sidecar_errors', ?)", (json.dumps([str(e) for e in faults]),))
                conn.executemany("INSERT INTO meta VALUES (?, ?)", index_retry.fault_meta(names - indexed, before))
            if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("the rebuilt evidence index failed its whole-file check")
        with _index_rebuild_lock(root):
            if not mark.exists() and _usable(path, tier) and index_retry.repair_faults(
                    path, tier, read_sidecar, _index_rows, lambda: owe_index(root)) is not None:
                return None  # another builder published; keep its subsequent writes too
            with contextlib.suppress(FileNotFoundError):
                tmp.chmod(path.stat().st_mode)
            journals = [path.with_name(path.name + suffix) for suffix in ("-journal", "-wal", "-shm")]
            if any(journal.exists() for journal in journals):
                for stale in (path, *journals):
                    stale.unlink(missing_ok=True)  # never leave old file without its journals
            replace_atomic(tmp, path)
            store.fsync_directory(path.parent)
            mark.unlink(missing_ok=True)
    except (OSError, sqlite3.Error) as exc:
        witness = index_retry.space_witness(path, tmp, page_bytes) if index_retry.disk_full(exc) else None
        if witness is not None:
            if usable is False:  # never a usable or unknown cache: its committed rows still answer
                owe_index(root)  # without room for the mark the witness still holds
            raise IndexRebuildBlocked(witness) from exc
        raise
    finally:
        for leftover in (tmp, *(tmp.with_name(tmp.name + suffix) for suffix in ("-journal", "-wal", "-shm"))):
            leftover.unlink(missing_ok=True)
    facts = {"sidecars": count, "unreadable": len(faults), "seconds": round(time.monotonic() - started, 3)}
    record_storage_pack(root, phase="index_rebuilt", **facts)
    return facts


def index_owed(root: Any) -> bool:
    """Whether the index job owes ``root`` a rebuild, by stats alone: packs exist and the index file is missing, or
    ``DAMAGED_MARK`` is there: a read met the O(1) facts failing or damage behind them (``open_index``; never a reader's
    own failure to open it), boot met incompatible WAL it could not demote, a switch could not hand it off, or the job
    could not finish a rebuild of a cache known unusable (``owe_index``)."""
    directory = packs_dir(root)
    return directory.is_dir() and ((directory / DAMAGED_MARK).exists() or not (directory / INDEX_NAME).exists())


def owe_index(root: Any) -> bool:
    """Durably owe the index job one rebuild of ``root``'s index (``index_owed``): the mark, then its directory's
    sync. ``True`` only when both were confirmed; a refusal of either (a full or read-only volume) owes nothing for
    sure, and the caller keeps what depended on the debt. The cache itself is never removed for it."""
    directory = packs_dir(root)
    try:
        (directory / DAMAGED_MARK).touch()
        fsync_folder(directory)
    except OSError:
        return False
    return True


@contextlib.contextmanager
def open_index(root: Any, *, write: bool = False, wait_sec: float = INDEX_WAIT_SEC,
               observe: bool = True) -> Iterator[sqlite3.Connection]:
    """One transaction under the name lock, narrowed by the caller's acquisition budget. A cache marked, or whose O(1)
    facts fail (``_index_valid``), is ``EvidenceUnavailable`` until the job's rebuild (``ensure_index``): that, like
    SQLite's verdict that the live file is damaged, leaves ``DAMAGED_MARK``, best effort; a caller's failed statement,
    another tier or its own failure to open the file marks nothing. Until then a read by sha alone is unavailable, while
    a task's own sidecars still answer (``_own_placements``). An optional read-order hint uses the same
    lock and validation without leaving any repair marks or obligations. ``store.StoreBusy`` on contention."""
    root = pathlib.Path(root)
    path, tier = packs_dir(root) / INDEX_NAME, index_tier(root)
    wait_sec = _index_wait(wait_sec)
    deadline = store.acquisition_deadline(wait_sec)
    try:
        with store.name_lock(root, INDEX_LOCK_NAME, timeout_sec=wait_sec):
            marked = (path.parent / DAMAGED_MARK).exists()
            if marked or not _index_valid(path, tier, deadline=deadline, reader=not write):
                if observe and not marked:
                    with contextlib.suppress(OSError):  # the job's due fact; a read-only root keeps the answer
                        (path.parent / DAMAGED_MARK).touch()
                raise EvidenceUnavailable("evidence_unavailable: the evidence index awaits its rebuild by maintenance",
                                          reason="damaged")
            try:
                with contextlib.closing(store.connect(path, tier, _deadline=deadline)) as conn:
                    with store.transaction(conn, write=write, commit_wait_sec=wait_sec if tier == store.TIER_ENFORCED else None):
                        yield conn
            except sqlite3.DatabaseError as exc:
                if observe:
                    mark_if_damaged(root, exc)  # SQLITE_CORRUPT, SQLITE_NOTADB; never a mistyped or refused SQL
                raise
    except (OSError, sqlite3.DatabaseError) as exc:
        if observe and not write and ((isinstance(exc, EvidenceUnavailable) and exc.reason == "damaged") or _damaged(exc)):
            index_retry.enroll_observed(root)  # after releasing the index lock; no read ever runs the builder
        raise


def _own_members(path: pathlib.Path, task_id: str) -> tuple:
    """One sidecar of ``task_id`` in brief (``_brief``), parsed once per file state (size, mtime, inode: a published
    sidecar never changes, so another state is another file, which replaces its entry). A process keeps the briefs
    of the task it read last, all its generations in every root, until it reads another task's; a look-alike's
    (``a.2`` beside ``a``) keeps only whose it is. ``SidecarCorrupt`` as ``read_sidecar``."""
    global _KEPT
    try:
        info = path.stat()
    except OSError:
        return _brief(path)  # never kept: ``read_sidecar`` names the fault
    kept = _KEPT  # read once: another thread may replace it, never this read's dictionary
    if kept[0] != task_id:
        kept = _KEPT = (task_id, {})
    briefs, state = kept[1], (info.st_size, info.st_mtime_ns, info.st_ino)
    if briefs.get(str(path), (None,))[0] != state:
        brief = _brief(path)
        briefs[str(path)] = (state, brief if brief[0] == task_id else (brief[0], brief[1], {}, {}, ()))
    return briefs[str(path)][1]


def _brief(path: pathlib.Path) -> tuple:
    """Task/generation, blob and handle lookup rows, and optional frame starts."""
    sidecar = read_sidecar(path)
    members = sidecar["members"]
    return (sidecar["task_id"], sidecar["generation"], {(m["sha256"], m["kind"]): (m["offset"], m["size"]) for m in members},
            {m["path"]: (m["sha256"], m["offset"], m["size"]) for m in members if m["kind"] == CHECKPOINT and m.get("path")},
            frame_map(sidecar))


def _with_frame(member, frames):
    frame = frame_at(frames, member["offset"])
    return {**member, "frame": frame} if frame[1] else member


def _own_placements(root: pathlib.Path, task_id: str, *, key: Optional[tuple] = None,
                    rel_path: str = "", seek: bool = False) -> Tuple[list, list]:
    """``(placements, errors)``: in this task's own sidecars, found by their names generation after generation
    (``_task_sidecar_names``: no listing, lock or index), the blob ``key`` (``(sha256, kind)``: the first that holds
    it ends the walk) or else its handles (``rel_path``: that one); and the task's sidecars found unreadable."""
    directory, found, errors = packs_dir(root), [], []
    for name in _task_sidecar_names(root, task_id):
        try:
            owner, generation, blobs, handles, frames = _own_members(directory / name, task_id)
        except SidecarCorrupt as exc:
            errors.append(exc)
            continue
        if owner != task_id:
            continue  # a homonym's sidecar (``a.2`` generation 1 beside ``a``) is not this task's
        frames = frames if seek else ()
        pack = directory / pack_name(task_id, generation)
        if key is not None and key in blobs:
            offset, size = blobs[key]
            found.append((pack, _with_frame({"sha256": key[0], "kind": key[1], "offset": offset, "size": size,
                                             "task_id": owner, "generation": generation}, frames)))
            break  # later generations and look-alikes stay unopened
        elif key is None:
            found += [(pack, _with_frame({"sha256": sha, "kind": CHECKPOINT, "offset": offset, "size": size,
                                         "path": path}, frames))
                      for path, (sha, offset, size) in handles.items() if rel_path in ("", path)]
    return found, errors


_MEMBER_SQL = ("SELECT p.path AS pack, p.raw_total, p.packed_total, m.sha256, m.offset, m.size, m.kind, "
               "m.task_id, m.generation FROM members m "
               "JOIN packs p ON p.task_id=m.task_id AND p.generation=m.generation WHERE m.sha256=? AND m.kind=? "
               "AND (m.task_id, m.generation) > (?, ?) ORDER BY m.task_id, m.generation LIMIT 1")  # one copy, by key
_HANDLES_SQL = ("SELECT p.path AS pack, p.raw_total, p.packed_total, m.sha256, m.offset, m.size, m.kind, "
                "h.rel_path AS path, m.task_id, m.generation FROM handles h "
                "JOIN members m ON m.sha256=h.sha256 AND m.task_id=h.task_id AND m.generation=h.generation "
                "JOIN packs p ON p.task_id=h.task_id AND p.generation=h.generation WHERE h.task_id=? AND m.kind=?")
_LOST_SQL = ("SELECT p.path AS pack, p.raw_total, p.packed_total, p.task_id, p.generation, h.rel_path AS path, "
             "m.sha256, m.offset, m.size FROM packs p "
             "LEFT JOIN handles h ON h.task_id=p.task_id AND h.generation=p.generation "
             "LEFT JOIN members m ON m.sha256=h.sha256 AND m.kind=? AND m.task_id=h.task_id AND m.generation=h.generation "
             "WHERE p.path IN (SELECT value FROM json_each(?)) ORDER BY p.task_id, p.generation, m.offset")  # by pack names
_FRAME_SQL = ("SELECT raw_start, packed_start FROM xz_frames WHERE task_id=? AND generation=? "
              "AND raw_start<=? ORDER BY raw_start DESC LIMIT 1")


def _add_indexed_frames(conn: sqlite3.Connection, rows: list) -> None:
    for row in rows:
        raw_total, packed_total = row["raw_total"], row["packed_total"]
        if (not row["offset"] or type(raw_total) is not int or raw_total <= XZ_FRAME_BYTES
                or type(packed_total) is not int):
            continue
        try:
            frame = conn.execute(_FRAME_SQL, (row["task_id"], row["generation"], row["offset"])).fetchone()
        except sqlite3.OperationalError as exc:
            if str(exc) == "no such table: xz_frames":
                return  # valid older schema 2: placements are known, and all reads start at the origin
            raise
        if frame and all(type(n) is int for n in frame):
            raw, packed = frame
            if 0 < raw < raw_total and raw <= row["offset"] and 0 < packed < packed_total:
                row["frame"] = (raw, packed)


def _indexed_placements(root: pathlib.Path, query: str, params: tuple, *, blob_lookup: bool = False,
                        whole: bool = False, seek: bool = False,
                        observe: bool = True) -> List[Tuple[pathlib.Path, Dict[str, Any]]]:
    """The shared index's rows for one lookup, read under its lock within the caller's wait. An index that
    cannot answer is ``EvidenceUnavailable``. An exhausted incomplete index enrolls its skipped sidecars after
    the read lock: blob copies still unknown give ``EvidenceUnavailable``; a handle miss or incomplete listing
    keeps its ``SidecarCorrupt``. No reader walks or rebuilds the index."""
    hint_error = None
    try:
        with (open_index(root) if observe else open_index(root, wait_sec=0, observe=False)) as conn:
            rows = [dict(row) for row in conn.execute(query, params)]
            recorded = {} if rows and not whole else dict(conn.execute(index_retry.FAULT_SQL).fetchall())
            unreadable = json.loads(recorded.get("sidecar_errors") or "[]")
            if seek:
                try:
                    _add_indexed_frames(conn, rows)
                except sqlite3.DatabaseError as exc:
                    hint_error = exc
                    raise  # open_index ends the transaction and marks confirmed damage
    except EvidenceUnavailable:
        raise  # its own reason (another lock tier above all) reaches the caller as it was
    except (store.StoreError, sqlite3.Error, OSError, ValueError) as exc:
        if exc is not hint_error or not observe:  # demand can use the placement without a frame hint
            reason = ("busy" if evidence_read_contended(exc) else
                      "damaged" if _damaged(exc) or isinstance(exc, ValueError) else "unreadable")  # a ValueError: its own fault row
            raise EvidenceUnavailable(f"evidence_unavailable: the evidence index cannot answer now ({reason}); "
                                      "the address stays good", reason=reason) from exc
        del hint_error  # release the failed statement's traceback with its read
    if unreadable:
        if observe:
            index_retry.enroll_observed(root, recorded=recorded)  # past the index lock, as ``open_index``'s
        if blob_lookup:
            raise EvidenceUnavailable(f"evidence_unavailable: incomplete evidence index: {unreadable[0]}",
                                      reason="damaged")
        raise SidecarCorrupt(unreadable[0])
    return [(packs_dir(root) / row["pack"], row) for row in rows]


def _placements(root: pathlib.Path, *, sha256: str = "", kind: str = "", task_id: str = "", rel_path: str = "",
                handles: bool = False, after: tuple = ("", 0), seek: bool = False,
                observe: bool = True) -> List[Tuple[pathlib.Path, Dict[str, Any]]]:
    """Where one lookup's bytes lie in ``root``'s packs, for a task's checkpoint handles (``handles``; ``rel_path``: that
    one) and its blobs: the task's own sidecars, then the shared index. Those sidecars answer a handle whole, the index
    only when one is unreadable (a listing joins its rows: the index may lack a generation just published); a blob may
    lie in any task's pack, so a miss there (or no task) asks the index for its first copy by key ``after`` that
    ``(task_id, generation)``. Nothing lists the packs or rebuilds the cache; an unreadable own sidecar is no absence."""
    if not packs_dir(root).is_dir():
        return []  # a root without packs is left untouched (no cache, no lock file)
    handles = handles or bool(rel_path)
    found, errors = _own_placements(root, task_id, key=None if handles else (sha256, kind),
                                    rel_path=rel_path, seek=seek) if task_id else ([], [])
    if (found and not (errors and handles and not rel_path)) or (handles and not errors):
        return found
    query, params = (_MEMBER_SQL, (sha256, kind, *after)) if not handles else (
        (_HANDLES_SQL + " AND h.rel_path=?", (task_id, CHECKPOINT, rel_path)) if rel_path
        else (_HANDLES_SQL, (task_id, CHECKPOINT)))
    try:
        indexed = _indexed_placements(root, query, params, blob_lookup=not handles, seek=seek, observe=observe)
    except (EvidenceUnavailable, SidecarCorrupt) as exc:
        if not errors:
            raise
        if not found:
            raise errors[0] from exc  # the failed index fallback is part of this unresolved placement
        return found
    known = {(pack, member.get("path")) for pack, member in found}
    found += [row for row in indexed if (row[0], row[1].get("path")) not in known]
    if found or not errors:
        return found
    raise errors[0]


def _task_handles(root: pathlib.Path, task_id: str, rel_path: str = "") -> List[Tuple[pathlib.Path, Dict[str, Any]]]:
    """This task's packed checkpoint handles (``rel_path``: that one), answered by its own sidecars (``_placements``)."""
    return _placements(pathlib.Path(root), task_id=task_id, rel_path=rel_path, handles=True)


def _locate(root: pathlib.Path, *, seek: bool = False, observe: bool = True,
            **identity: str) -> Optional[Tuple[pathlib.Path, Dict[str, Any]]]:
    return next(iter(_placements(root, seek=seek, observe=observe, **identity)), None)


@contextlib.contextmanager
def _after_container_lookup(failure: Optional[BaseException]):
    """Try an exact pack copy after a busy container but do not spend another lock wait.

    If the alternate cannot answer either, the container is still unreadable now; keep the alternate's cause.
    A read with no container contention reports the alternate's own error unchanged.
    """
    if not (isinstance(failure, EvidenceUnavailable) and failure.reason == "busy"):
        yield
        return
    with store.acquisition_budget(0):
        try:
            yield
        except (OSError, ValueError, store.StoreBusy) as exc:
            raise EvidenceUnavailable(str(failure), reason="busy") from exc


def read_position(root: Any, *, sha256: str = "", kind: str = "", task_id: str = "",
                  rel_path: str = "", _container_hints: Optional[Callable] = None) -> Optional[tuple]:
    """Where a read of this blob or task source at ``root`` would decode, for ordering reads of one forward-only
    stream: ``(pack, offset)``, ``()`` for container/loose, ``None`` when absent or left to demand by a container
    that cannot answer. A hint never waits; an unanswered index raises ``EvidenceUnavailable``. The walk can
    pass its current passive batch's lookup for this task; neither a hit nor a miss authorizes a later read."""
    root = pathlib.Path(root)
    if rel_path:
        loose, identity = _handle_path(root, task_id, rel_path), {"task_id": task_id, "rel_path": rel_path}
        if pathlib.PurePosixPath(rel_path).parts[:2] != CHECKPOINTS_REL.parts:
            return () if loose.exists() else None  # only checkpoint handles are ever packed
    else:
        names = call_body_hint_names(sha256, kind)
        held = call_body_hints(root, task_id, names) if _container_hints is None else _container_hints(root, names)
        if held is None or held:
            return None if held is None else ()
        loose = root / "observability" / "blobs" / f"{sha256}.{kind}.gz"
        identity = {"sha256": sha256, "kind": kind, "task_id": task_id}
    if loose.is_file() or (not rel_path and kind == "json" and shared_placement_path(root, sha256).is_file()):
        return ()
    with store.acquisition_budget(0):
        located = _locate(root, observe=False, **identity)
    return None if located is None else (str(located[0]), int(located[1]["offset"]))


def _queued_pack_prefix(root, position, **identity):
    """Price one queued placement from its selected stream start, without a repair or a payload read."""
    with contextlib.suppress(OSError, sqlite3.Error, store.StoreError, ValueError, KeyError, TypeError), store.acquisition_budget(0):
        if located := _locate(root, seek=True, observe=False, **identity):
            pack, member = located
            if (str(pack), member["offset"]) == position:
                return position[1] - member.get("frame", ORIGIN)[0]
    return 0


def blob_ref_fields(ref: Any) -> Tuple[str, str, int]:
    """``(sha256, kind, size)`` of a gzip CAS blob ref (size -1 when the ref carries none), or ``ValueError``."""
    if not isinstance(ref, dict):
        raise ValueError("observability blob ref must be an object")
    kind, sha256 = str(ref.get("kind") or ""), str(ref.get("sha256") or "")
    if kind not in BLOB_KINDS or ref.get("encoding") != "gzip":
        raise ValueError("observability blob ref has an unexpected kind or encoding")
    if len(sha256) != 64 or sha256.strip("0123456789abcdef"):
        raise ValueError("observability blob ref has no sha256")
    try:
        return sha256, kind, -1 if ref.get("size") is None else int(ref["size"])
    except (TypeError, ValueError) as exc:
        raise ValueError("observability blob ref has no valid size") from exc


def _blob_roots(root: pathlib.Path, ref: Dict[str, Any], sha256: str, kind: str) -> List[pathlib.Path]:
    """This root, then the retained child root an absolute ref path names (the same function)."""
    from ouroboros.source_retention import retained_child_root

    roots = [root]
    original = pathlib.Path(str(ref.get("path") or ""))
    if original.is_absolute() and original.parts[-3:] == ("observability", "blobs", f"{sha256}.{kind}.gz"):
        child = pathlib.Path(*original.parts[:-3])
        if child != root and retained_child_root(root, child):
            roots.append(child)
    return roots


def read_loose_gzip(path: pathlib.Path, max_bytes: Optional[int] = None) -> bytes:
    with gzip.open(path, "rb") as handle:
        raw = handle.read() if max_bytes is None else handle.read(max_bytes + 1)
    if max_bytes is not None and len(raw) > max_bytes:
        raise ValueError("blob exceeds byte limit")
    return raw


def shared_placement_path(root: Any, sha256: str) -> pathlib.Path:
    return pathlib.Path(root) / "observability" / "blobs" / f"{sha256}.json{SHARED_PLACEMENT_SUFFIX}"


def loose_view_part_hints(root, views, proven, *, demand, identity, check_open):
    """Skeleton tokens are optional read hints, not custody edges."""
    from ouroboros.task_custody import PublicationClosed

    cache = active_part_cache.get()
    if cache is None or cache.replay is None or not (task := cache.replay.task):
        return
    position, node = demand
    prefix = _queued_pack_prefix(root, position, **identity(node)) if node is not None else 0
    digests = loose_view_digests(cache, views, proven, remaining=max(cache.limit, min(prefix, XZ_FRAME_BYTES)),
                                digest_of=lambda ref: blob_ref_fields(ref)[0], check_open=check_open)
    try:
        yield from packed_part_hints(root, task, digests, check_open=check_open)
    except PublicationClosed:
        raise
    except (store.StoreError, OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        pass  # the verified reader still observes any gap


def packed_part_hints(root, task_id, digests, *, check_open):
    """Offer (position, warm) for the ordinary sweep, without decoding while planning its order.

    Never enroll repairs from a hint. The normal reader still resolves every miss, alternate and error. An own
    sidecar precedes the shared index. A bounded, zero-wait check of the parent container skips exact
    higher-tier placements; it never marks a part verified.
    """
    from ouroboros import observability as obs
    from ouroboros.task_custody import PublicationClosed

    cache, directory = active_part_cache.get(), packs_dir(root)
    if not digests or cache is None or cache.replay is None or not cache.replay.matches(root, task_id):
        return
    replay = cache.replay
    place = str(replay.anchor)
    placements = {}
    pending = (digest for digest in digests if cache.get((place, digest), task_id=task_id) is None)
    while batch := tuple(islice(pending, HINT_BATCH_VIEWS)):
        check_open()
        names = {obs.call_body_name(digest, "json", shared=shared): digest
                 for digest in batch for shared in (False, True)}
        held = call_body_hints(root, task_id, names)
        if held is None:
            return  # demand, not a hint, handles a container that cannot answer now
        in_container = {names[name] for name in held}
        placements.update((digest, None) for digest in batch if digest not in in_container
                          and not (root / "observability" / "blobs" / f"{digest}.json.gz").is_file()
                          and not shared_placement_path(root, digest).is_file())
    if not placements:
        return
    missing, confirmed_misses = set(placements), set()
    for name in _task_sidecar_names(root, task_id):
        check_open()
        try:
            owner, generation, blobs, _, frames = _own_members(directory / name, task_id)
        except SidecarCorrupt:
            break  # the index alone cannot prove a miss across an unreadable own sidecar
        if owner != task_id:
            continue
        pack = directory / pack_name(owner, generation)
        for digest in missing.copy():
            if (span := blobs.get((digest, "json"))) is not None:
                offset, size = span
                placements[digest] = (pack, _with_frame({"sha256": digest, "offset": offset, "size": size,
                                                          "task_id": owner, "generation": generation}, frames))
                missing.remove(digest)
        if not missing:
            break
    else:
        if (directory / INDEX_NAME).is_file():  # an absent index in a packs directory cannot answer shared lookups
            pending = (digest for digest in placements if digest in missing)
            while batch := tuple(islice(pending, HINT_BATCH_VIEWS)):
                check_open()
                try:
                    with store.acquisition_budget(0), open_index(root, wait_sec=0, observe=False) as conn:
                        rows = [dict(row) for digest in batch
                                if (row := conn.execute(_MEMBER_SQL, (digest, "json", "", 0)).fetchone()) is not None]
                        _add_indexed_frames(conn, rows)
                        misses = set(batch).difference(row["sha256"] for row in rows)
                        if misses:
                            faults = dict(conn.execute(index_retry.FAULT_SQL))
                            complete = (json.loads(faults.get("sidecar_errors", "[]")) == []
                                        and index_retry.recorded_names(faults) == [])
                except (store.StoreError, sqlite3.Error, OSError, ValueError):
                    break  # a failed batch and all unasked digests stay unresolved
                placements.update((row["sha256"], (directory / row["pack"], row)) for row in rows)
                if misses:
                    if not complete:
                        break
                    confirmed_misses.update(misses)
    failed_packs = set()

    def warm(pack, row, key):
        check_open()
        if (pack in failed_packs or row["sha256"] in cache.container_hits
                or cache.get((place, row["sha256"]), task_id=task_id) is not None
                or replay.stamp_for(key) is not None):
            return  # demand may already have cached the part or verified this member
        try:
            replay.pack_stamp(pack.name)  # confined regular file in the parent, no XZ data read yet
            cache.read_packed_member(root, task_id, pack, row, read=member_bytes, hint=True)
        except PublicationClosed:
            raise
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, EOFError):
            # A later member could make the decoder walk the same failed prefix again. Only demand may retry.
            failed_packs.add(pack)

    for digest, located in placements.items():
        check_open()
        if located is None:
            if digest in confirmed_misses:
                continue  # e.g. a new message held only beside its producer cannot advance this decoder
            break  # the next splice can still open an earlier member than a later warm
        pack, row = located
        if (type(row["offset"]) is not int or row["offset"] < 0 or type(row["size"]) is not int
                or not 0 < row["size"] <= cache.limit or pack.name != pack_name(row["task_id"], row["generation"])
                or (key := replay.key(root, task_id, pack, row)) is None):
            break
        if not replay.has_loose_part(digest):
            break  # without a refill, warming later parts can put the decoder past this demand
        if replay.stamp_for(key) is None:
            yield (str(pack), row["offset"]), partial(warm, pack, row, key)


def shared_part_reader(root, *, max_bytes=None, admit=None, task_id=None, inside_container=False,
                       _confine_loose=False, _replay_task=None, prefer_loose: bool = False, _allow_own=True):
    """Resolve one splice's tokens at one physical root. A container miss keeps the task for replay
    but not lookup: consult loose bytes and the shared index without reopening the container."""
    cache = active_part_cache.get() if admit is None else None
    place = os.path.realpath(root) if cache is not None else None
    lookup_task = None if inside_container else task_id

    def part(digest: str) -> bytes:
        if cache is not None:
            raw = cache.get((place, digest), taskless=not lookup_task or not _allow_own, task_id=lookup_task)
            if raw is not None:
                return raw
        return blob_bytes(root, {"sha256": digest, "kind": "json", "encoding": "gzip"}, expected_kind="json",
                          max_bytes=max_bytes, admit=admit, task_id=lookup_task, _part="check", _part_place=place,
                          _replay_task=_replay_task or task_id, prefer_loose=prefer_loose, _allow_own=_allow_own,
                          _retention_child=pathlib.Path(root) if _confine_loose else None)

    return part


def _shared_whole(root: pathlib.Path, sha256: str, size: int, max_bytes: Optional[int],
                  admit: Optional[Callable[[pathlib.Path], None]], task_id: Optional[str], *,
                  _confine_loose: bool = False, _replay_task: Optional[str] = None,
                  prefer_loose: bool = False, _allow_own: bool = True) -> Optional[bytes]:
    """The verified whole of a view stored as a skeleton placement plus parts in ``root``; ``None``
    without a placement. Parts are blobs of this root (loose, else packed: the view's task's own),
    each verified by ``blob_bytes``; a part nothing holds raises its own ``FileNotFoundError`` (the
    whole may still lie in a pack), never a shorter view."""
    placement = shared_placement_path(root, sha256)
    try:
        if not stat.S_ISREG(placement.stat().st_mode):
            return None
    except (FileNotFoundError, NotADirectoryError):
        return None
    if admit is not None:
        admit(placement)
    if _confine_loose:
        allowed = placement.parents[1].resolve()
        placement = placement.resolve(strict=True)
        if not placement.is_relative_to(allowed):
            raise ValueError("shared blob placement points outside its observability root")

    part = shared_part_reader(root, max_bytes=max_bytes, admit=admit, task_id=task_id,
                              _confine_loose=_confine_loose, _replay_task=_replay_task,
                              prefer_loose=prefer_loose, _allow_own=_allow_own)
    with gzip.open(placement, "rb") as handle:  # the bound holds the whole: a token may outgrow the element it names
        raw = splice_chunks(iter(lambda: handle.read(1 << 20), b""), part, limit=max_bytes,
                            context=f"view {sha256[:12]}")
    if size not in (-1, len(raw)) or hashlib.sha256(raw).hexdigest() != sha256:
        raise EvidenceCorrupt("evidence_corrupt: observability blob ref failed size or sha256 verification")
    return raw


def blob_bytes(root: Any, ref: Any, *, expected_kind: Optional[str] = None, max_bytes: Optional[int] = None,
               admit: Optional[Callable[[pathlib.Path], None]] = None, task_id: Optional[str] = None, wait_container: bool = False,
               _part: Literal["", "record", "check", "carry"] = "", _witness_reused: Optional[list[bool]] = None,
               _replay_task: Optional[str] = None, _part_place: Optional[str] = None,
               _source_out: Optional[list[tuple[pathlib.Path, pathlib.Path | None, bytes | None, bool]]] = None,
               _retention_child: Optional[pathlib.Path] = None, _read_whole: Callable | None = None,
               prefer_loose: bool = False, _allow_own: bool = True) -> bytes:
    """Read verified bytes: probe the named task's containers without waiting, then try loose files, shared
    placements and own sidecars before the indexes. Retry only busy containers with one wait budget. With
    ``wait_container``, try containers once before those fallbacks, sharing their acquisition deadline.
    A placement gap outranks copy failures; actual contention remains a separate fact on the selected error.

    ``admit`` runs before opening a candidate; its refusal propagates. ``prefer_loose`` tries loose copies
    (including the parts of loose views) before task containers on admitted task reads that do not wait. Promotion
    supplies its bound ``_retention_child`` and tries direct placements before XZ. ``_allow_own=False`` skips
    private sidecars for a splice that cannot use them. ``_source_out`` gets one witness
    ``(drive, file_or_none_for_pack, verified_container_skeleton_or_none, proved_taskless_reach)`` on success.
    Readback and promotion caches never grant taskless reach to a task's private rows or own pack sidecars.
    ``record`` accepts only verified pack bytes; ``check`` and ``carry`` can refill after reselecting/restamping
    a pack. A carry offers new cache bytes only from the shared index. A pack answer counts one ``packed_reads``.
    """
    from ouroboros import observability as obs, task_source_store as tss
    from ouroboros.context_timing import counted
    from ouroboros.store_access import acquisition_until
    from ouroboros.task_custody import PublicationClosed

    root = pathlib.Path(root)
    sha256, kind, size = blob_ref_fields(ref)
    if expected_kind is not None and kind != expected_kind:
        raise ValueError("observability blob ref has an unexpected kind or encoding")
    if max_bytes is not None and size > max_bytes:
        raise ValueError("blob exceeds byte limit")
    task_id = task_id or ref.get("task_id") or None  # before the view's parts and the call container ask for it
    task, replay_task = obs._call_task(task_id), task_id or _replay_task
    cache = active_part_cache.get() if _part and kind == "json" and admit is None else None
    failure: Optional[Exception] = None
    unknown: Optional[Exception] = None  # first copy I/O failure, not proof of corrupt bytes
    unavailable: Optional[EvidenceUnavailable] = None
    contended = nested_refused = False
    copy = ""  # only a known pack placement can give a copy verdict; a loose miss cannot
    roots = _blob_roots(root, ref, sha256, kind)
    if _retention_child is not None:
        roots = list(dict.fromkeys((root, _retention_child, *roots)))
    read_errors = (ValueError, OSError, EOFError, zlib.error, sqlite3.Error, store.StoreBusy)
    retries = []

    def admit_nested(path):
        nonlocal nested_refused
        try:
            admit(path)
        except Exception:
            nested_refused = True
            raise

    nested_admit = admit_nested if admit is not None else None

    def verified(raw, candidate, path, *, offer=True, taskless=False, skeleton=None, container=False):
        if cache is not None:
            cache.offer(candidate, sha256, raw, place=_part_place if candidate == root else None, taskless=taskless,
                        task_id=task_id, from_container=container, cache_bytes=offer)
        if _source_out is not None:
            _source_out.append((candidate, path, skeleton, taskless))
        return raw

    def failed(exc, *, packed=False, nested=False):
        nonlocal failure, unknown, unavailable, contended, copy
        if nested_refused or isinstance(exc, PublicationClosed):
            raise  # the caller's handled exception; don't retain this helper's parameter in its traceback
        contended |= evidence_read_contended(exc)
        if isinstance(exc, EvidenceUnavailable):
            unavailable = unavailable or exc
        elif isinstance(exc, FileNotFoundError) and not nested:
            failure = failure or exc
            if packed:
                copy = "absent"
        elif isinstance(exc, (OSError, sqlite3.Error, store.StoreBusy)) and not isinstance(exc, (FileNotFoundError, gzip.BadGzipFile)):
            unknown = unknown or exc
        else:
            failure = exc  # for shared views keep the missing part's address
            if packed and isinstance(exc, EvidenceCorrupt):
                copy = "corrupt"

    def from_container(candidate, *, probe):
        nonlocal contended
        skeleton = []
        try:
            raw = obs.container_blob_bytes(candidate, ref, max_bytes=max_bytes, admit=nested_admit, task_id=task,
                _skeleton_out=skeleton if _source_out is not None else None, _confine_loose=_retention_child is not None)
        except read_errors as exc:
            if nested_refused or isinstance(exc, PublicationClosed):
                raise
            busy = evidence_read_contended(exc)
            if probe and busy:
                retries.append(candidate)
                return None
            if not isinstance(exc, EvidenceUnavailable) and (busy or isinstance(exc, (store.StoreBusy, tss.SourceContainerUnreadable))
                    or (not probe and isinstance(exc, (OSError, sqlite3.Error))
                        and not isinstance(exc, (FileNotFoundError, gzip.BadGzipFile)) and not _damaged(exc))):
                reason = "busy" if busy else "unreadable"
                exc = EvidenceUnavailable(f"evidence_unavailable: call container is {reason}", reason=reason, cause=exc)
            contended |= not probe and candidate in retries and isinstance(exc, EvidenceUnavailable)
            failed(exc, nested=True)
        else:
            if raw is not None:
                path = tss.call_container_path(candidate, task) if _source_out is not None else None
                return verified(raw, candidate, path, offer=_part != "carry", container=True,
                                skeleton=skeleton[0] if skeleton else None)

    prefer_loose = bool(task and admit is not None and prefer_loose and not wait_container)
    own = ("own",) if task_id and _allow_own else ()
    containers = ("container",) if task else ()
    if prefer_loose:
        order = product(("loose", *containers, *own), roots)
    else:
        tiers = ("loose", *own)
        # Promotion checks every direct copy before trying XZ; ordinary reads keep root order here.
        direct_then_own = (product(tiers, roots) if _retention_child is not None else
                           ((tier, candidate) for candidate, tier in product(roots, tiers)))
        order = chain(product(containers, roots), direct_then_own)
    try:
        with (acquisition_until(store.acquisition_deadline(tss._BUSY_TIMEOUT_SEC))
              if task else contextlib.nullcontext()):
            for tier, candidate in chain(order, product(("index",), roots)):
                if tier == "container":
                    with (contextlib.nullcontext() if wait_container else store.acquisition_budget(0)):
                        if (raw := from_container(candidate, probe=not wait_container)) is not None:
                            return raw
                    continue
                if tier in ("own", "index"):
                    indexed = tier == "index"
                    after: tuple = ("", 0)  # the index returns one copy, then the next only on failure
                    while after:
                        try:
                            if indexed:
                                placements = _placements(candidate, sha256=sha256, kind=kind, after=after, seek=True)
                            else:
                                placements, unreadable = _own_placements(candidate, task_id, key=(sha256, kind), seek=True)
                                for error in unreadable:
                                    cause = error.__cause__
                                    contended |= evidence_read_contended(cause)
                                    if unavailable is None and isinstance(cause, OSError) and (
                                        not isinstance(cause, PermissionError) or getattr(cause, "winerror", None) in (32, 33)
                                    ):
                                        unavailable = EvidenceUnavailable(
                                            "evidence_unavailable: placement sidecar cannot be read now; the address stays good",
                                            reason="damaged", cause=cause)
                                failure = unreadable[0] if unreadable else failure
                        except read_errors as exc:
                            failed(exc)
                            break
                        for pack, member in placements:
                            if admit is not None:
                                admit(pack)
                            try:
                                if max_bytes is not None and int(member["size"]) > max_bytes:
                                    raise ValueError("blob exceeds byte limit")
                                read_member = member_bytes if _read_whole is None else partial(_read_whole, indexed=indexed)
                                if cache is not None and cache.replay is not None:
                                    raw, reused = cache.read_packed_member(candidate, replay_task, pack, member,
                                                                          part=_part, expected_size=size,
                                                                          read=read_member, indexed=indexed)
                                else:
                                    raw, reused = read_member(pack, member), False
                            except read_errors as exc:
                                failed(exc, packed=True)
                            else:
                                if size not in (-1, len(raw)):
                                    raise EvidenceCorrupt(f"evidence_corrupt: packed blob {sha256[:12]} size differs from its ref")
                                if reused and _witness_reused is not None:
                                    _witness_reused.append(True)
                                counted("packed_reads")
                                return verified(raw, candidate, None, offer=not reused and (indexed or _part != "carry"), taskless=indexed)
                        after = (member["task_id"], member["generation"]) if indexed and placements else ()
                    continue
                loose = candidate / "observability" / "blobs" / f"{sha256}.{kind}.gz"
                try:
                    if prefer_loose:
                        loose.lstat()  # a placement hint does not establish a file to admit
                    if nested_admit is not None:
                        nested_admit(loose)
                    physical = (loose if _retention_child is None else obs._blob_ref_path(candidate, {**ref, "path": str(loose)}))
                    raw = read_loose_gzip(physical, max_bytes)
                    if size in (-1, len(raw)) and hashlib.sha256(raw).hexdigest() == sha256:
                        return verified(raw, candidate, loose, offer=_part != "carry", taskless=True)
                    raise EvidenceCorrupt("evidence_corrupt: observability blob ref failed size or sha256 verification")
                except read_errors as exc:
                    failed(exc)
                if kind == "json":
                    try:
                        raw = _shared_whole(candidate, sha256, size, max_bytes, nested_admit, task_id,
                                            _confine_loose=_retention_child is not None, _replay_task=replay_task,
                                            prefer_loose=prefer_loose, _allow_own=_allow_own)
                        if raw is not None:
                            return verified(raw, candidate, shared_placement_path(candidate, sha256),
                                            offer=_part != "carry", taskless=not task_id)
                    except read_errors as exc:
                        failed(exc, nested=True)
            for candidate in retries:
                if (raw := from_container(candidate, probe=False)) is not None:
                    return raw
        if unavailable is not None and copy:  # that copy's verdict stays beside the wait, in fixed words: no path, no file
            failure = EvidenceUnavailable(f"evidence_unavailable: a known pack copy is {copy}; other copies may exist",
                                          reason=unavailable.reason, copy=copy, cause=unavailable)
        else:
            failure = unavailable or unknown or failure or FileNotFoundError(str(root / "observability" / "blobs" / f"{sha256}.{kind}.gz"))
        if not isinstance(failure, EvidenceUnavailable) and (isinstance(failure, store.StoreBusy)
                                                            or (_retention_child is not None and contended)):
            # Promotion treats contention as a pending source; ordinary readers keep their original copy error.
            reason = "busy" if contended else "unreadable"
            raise EvidenceUnavailable(f"evidence_unavailable: blob source is {reason}", reason=reason) from failure
        if contended:
            failure._evidence_read_contended = True
        raise failure
    finally:
        # The kept error's traceback holds this frame: kept past an exit, it is a cycle retaining the callers'
        # frames and payloads until a GC pass. Every exit drops it; a raised error keeps its object and traceback.
        failure = unknown = unavailable = unreadable = cause = error = None


def _handle_path(root: Any, task_id: str, rel_path: str) -> pathlib.Path:
    from ouroboros.artifacts import task_artifact_dir_path

    return task_artifact_dir_path(root, task_id, create=False).joinpath(*pathlib.PurePosixPath(rel_path).parts)


def _confined_handle(root: Any, task_id: str, rel_path: str, anchor: Any, *, info_only: bool = False) -> Any:
    """Preserve admitted roots' placement authority; confine their payload opens.

    Physical scratch custody alone never admits a pathname-opened SQLite index.
    Such retained sources use confined sidecars without granting store authority.
    """
    from ouroboros.confined_files import (
        open_confined_file,
        physical_path,
        relative_parts,
        root_spellings,
    )
    from ouroboros.task_results import validate_task_id

    task_id = validate_task_id(task_id)
    if not relative_parts(rel_path):
        raise ValueError("invalid checkpoint path")
    spellings = root_spellings(anchor)  # ANCHOR as configured; its rows record that spelling
    anchor, root = spellings[0], physical_path(spellings, pathlib.Path(root).absolute())
    loose = _handle_path(root, task_id, rel_path)
    digest, failure = pathlib.PurePosixPath(rel_path).stem.rsplit("-", 1)[-1], None
    try:
        handle, _ = open_confined_file(anchor, loose.relative_to(anchor).parts)
        with handle:
            raw = handle.read()
        if hashlib.sha256(raw).hexdigest() == digest:
            return {"size": len(raw), "sha256": digest, "loose": True} if info_only else raw
        failure = EvidenceCorrupt("evidence_corrupt: loose handle failed sha256 verification")
    except FileNotFoundError:
        pass
    except OSError as exc:
        if not info_only:
            raise
        failure = exc
    if info_only and pathlib.PurePosixPath(rel_path).parts[:2] != CHECKPOINTS_REL.parts:
        if failure is not None:
            raise failure
        return None
    from ouroboros import task_source_views as tsv
    c_res, c_err = tsv.try_container_lookup(tsv.confined_container_handle, anchor, root, task_id, rel_path, info_only=info_only)
    if c_res is not None:
        return c_res
    with _after_container_lookup(c_err):
        alternate = _confined_packed_handle(root, task_id, rel_path, anchor, spellings, info_only=info_only)
    if alternate is not None:
        return alternate
    if failure := c_err if isinstance(c_err, EvidenceUnavailable) else (failure or c_err):
        raise failure
    if info_only:
        return None
    raise FileNotFoundError(str(loose))


def _confined_packed_handle(root, task_id, rel_path, anchor, spellings, *, info_only):
    from ouroboros.confined_files import confined_directory
    from ouroboros.task_custody import recorded_execution_drive
    from ouroboros.task_store import read_document

    if root == anchor or recorded_execution_drive(read_document(anchor, task_id) or {}, root, spellings):
        located = _locate(root, task_id=task_id, rel_path=rel_path, seek=not info_only)
        if located is not None:
            return ({"size": int(located[1]["size"]), "sha256": located[1]["sha256"], "loose": False}
                    if info_only else member_bytes(*located, anchor=anchor))
        return None
    try:
        held = confined_directory(anchor, packs_dir(root).relative_to(anchor).parts)
        directory = held.__enter__()
    except FileNotFoundError:
        directory = None
    if directory is not None:
        try:
            errors = []  # only a name this task's generations may carry can hold its members (``_own_sidecar``)
            for name in sorted(name for name, _ in directory.entries(include_links=True)
                               if name.endswith(".members.json") and _own_sidecar(name, task_id)):
                try:
                    try:
                        handle, _ = directory.open(name)
                        with handle:
                            sidecar = read_sidecar(packs_dir(root) / name, raw=handle.read())
                    except OSError as exc:
                        raise SidecarCorrupt(f"evidence_corrupt: unreadable sidecar {name}") from exc
                    if sidecar["task_id"] != task_id:
                        continue
                    for member in sidecar["members"]:
                        if member["kind"] != CHECKPOINT or member.get("path") != rel_path:
                            continue
                        if info_only:
                            return {"size": int(member["size"]), "sha256": member["sha256"], "loose": False}
                        return member_bytes(packs_dir(root) / pack_name(task_id, sidecar["generation"]),
                                            _with_frame(member, frame_map(sidecar)), anchor=anchor)
                except SidecarCorrupt as exc:
                    errors.append((name, exc))
            if errors:
                raise min(errors, key=lambda item: item[0])[1]
        finally:
            held.__exit__(None, None, None)
    return None


def handle_bytes(root: Any, task_id: str, rel_path: str, *, anchor: Any = None) -> bytes:
    """Verified loose handle bytes, falling back to the pack if the loose digest is wrong."""
    if anchor is not None:
        return _confined_handle(root, task_id, rel_path, anchor)
    rel = pathlib.PurePosixPath(str(rel_path))
    loose, failure = _handle_path(root, task_id, rel.as_posix()), None
    try:
        if not loose.is_symlink():
            raw = loose.read_bytes()
            digest = rel.stem.rsplit("-", 1)[-1]
            if hashlib.sha256(raw).hexdigest() == digest:
                return raw
            failure = EvidenceCorrupt(f"evidence_corrupt: loose handle {rel.name} failed sha256 verification")
    except FileNotFoundError:
        pass
    from ouroboros import task_source_views as tsv
    c_raw, c_err = tsv.try_container_lookup(tsv.container_handle_bytes, root, task_id, rel.as_posix())
    if c_raw is not None:
        return c_raw
    with _after_container_lookup(c_err):
        if (located := _locate(pathlib.Path(root), task_id=str(task_id), rel_path=rel.as_posix(), seek=True)) is not None:
            return member_bytes(*located)
    failure = c_err if isinstance(c_err, EvidenceUnavailable) else (failure or c_err)
    raise failure or FileNotFoundError(str(loose))


def handle_info(root: Any, task_id: str, rel_path: str, *, anchor: Any = None) -> Optional[Dict[str, Any]]:
    """Verified placement metadata; ``None`` only for absence, corruption stays explicit."""
    if anchor is not None:
        return _confined_handle(root, task_id, rel_path, anchor, info_only=True)
    rel = pathlib.PurePosixPath(str(rel_path))
    loose = _handle_path(root, task_id, rel.as_posix())
    failure = None
    try:
        if loose.is_file() and not loose.is_symlink():
            raw, digest = loose.read_bytes(), rel.stem.rsplit("-", 1)[-1]
            if hashlib.sha256(raw).hexdigest() == digest:
                return {"size": len(raw), "sha256": digest, "loose": True}
            failure = EvidenceCorrupt(f"evidence_corrupt: loose handle {rel.name} failed sha256 verification")
    except OSError as exc:
        failure = exc
    if rel.parts[:2] == CHECKPOINTS_REL.parts:
        from ouroboros import task_source_views as tsv
        c_info, c_err = tsv.try_container_lookup(tsv.container_handle_info, root, task_id, rel.as_posix())
        if c_info is not None:
            return c_info
        failure = c_err if isinstance(c_err, EvidenceUnavailable) else (failure or c_err)
        with _after_container_lookup(c_err):
            if (located := _locate(pathlib.Path(root), task_id=str(task_id), rel_path=rel.as_posix())) is not None:
                return {"size": int(located[1]["size"]), "sha256": located[1]["sha256"], "loose": False}
    if failure is not None:
        raise failure
    return None


def packed_checkpoints(root: Any, unread: set, task_id: str = "", *, indexed: bool = False, whole: bool = False,
                       deadline: Optional[float] = None) -> Iterator[Tuple[pathlib.Path, str, Dict[str, Any]]]:
    """``(pack, task, member)`` of each packed checkpoint handle (``task_id``: that task's own), every sidecar read once
    and ``deadline`` before each. A search cut at its limit answers in this order: tasks as their first sidecars are
    listed, whether or not those hold a handle, and a task's handles by name over all its generations (a name packed
    twice: the earlier copy first). So a task is held until its last sidecar is read, and those met meanwhile with it.
    ``unread`` gains the path of each sidecar that does not read; a folder that refuses the look raises. This walk takes
    no lock and writes nothing, so any tree of this layout may be asked.
    ``indexed``, only for a data root of this installation (``open_index`` locks it and may mark it for repair): one read
    of the shared index then lists, after all the others, the handles of the packs whose sidecars did not read (a search
    of one task sorts them in by ``path`` and ``generation``), and each pack it holds, whoever's it is (``a.2``), leaves
    ``unread``. ``whole``: an index that recorded an unreadable sidecar answers for none."""
    directory = packs_dir(root)
    names = list(_task_sidecar_names(root, task_id)) if task_id else sorted(_sidecar_names(root))
    held: Dict[str, list] = {}  # by task, the handles of its sidecars read so far
    for name, later in zip(names, [*names[1:], ""]):
        if deadline is not None and time.monotonic() > deadline:
            return
        try:
            owner, generation, _, handles, frames = (
                _own_members(directory / name, task_id) if task_id else _brief(directory / name))
        except SidecarCorrupt:  # not kept: its traceback holds the whole document
            unread.add(directory / name)
        else:
            if task_id in ("", owner):
                held.setdefault(owner, []).extend((path, generation, *place, frames) for path, place in handles.items())
        for task in list(held):
            if later and later <= sidecar_name(task, 1):
                break  # another generation may still come: none sorts after the first, a digit being before "members"
            for path, generation, sha, offset, size, frames in sorted(held.pop(task)):
                yield (directory / pack_name(task, generation), task, _with_frame(
                    {"path": path, "generation": generation, "sha256": sha, "offset": offset, "size": size}, frames))
    lost = {path.with_name(path.name.removesuffix(".members.json") + ".xz"): path
            for path in unread if path.parent == directory}
    if not (indexed and lost) or deadline is not None and time.monotonic() > deadline:
        return
    rows: list = []
    with contextlib.suppress(EvidenceUnavailable, SidecarCorrupt):  # then every one of them stays unread
        rows = _indexed_placements(pathlib.Path(root), _LOST_SQL, (CHECKPOINT, json.dumps([pack.name for pack in lost])),
                                   whole=whole, seek=True)
    unread.difference_update(lost[pack] for pack, _ in rows)
    for pack, row in rows:
        if row["path"] and task_id in ("", row["task_id"]):  # a pack of blobs alone has one row without a handle
            yield pack, row["task_id"], row


def packed_handle_names(root: Any, task_id: str) -> List[str]:
    """Names of this task's packed checkpoint handles (for directory listings)."""
    return sorted(packed_handle_packs(root, task_id))


def packed_handle_packs(root: Any, task_id: str, *, complete: bool = False, include_container: bool = True) -> Optional[Dict[str, str]]:
    """Each packed or container checkpoint handle's name, with the data-root address of the archive that holds it.
    ``complete``: ``None`` unless the listing is whole: each of the task's own sidecars reads, or else one read of the
    index, which recorded no unreadable sidecar, holds the pack of every one that does not (a name such a listing misses
    may still be packed: unknown, not absent)."""
    from ouroboros import task_source_views as tsv
    container = tsv.container_packed_handle_packs(root, str(task_id)) if include_container else {}
    if complete:
        unread: set = set()
        try:
            pairs = [(pack, member) for pack, _, member in
                     packed_checkpoints(root, unread, str(task_id), indexed=True, whole=True)]
        except OSError:  # the archive folder refused the look
            return None
        if unread:
            return None
    else:
        pairs = _task_handles(pathlib.Path(root), str(task_id))
    return {**container, **{pathlib.PurePosixPath(m["path"]).name: f"observability/packs/{p.name}" for p, m in pairs}}


def _checkpoint_path(path: pathlib.Path) -> Optional[tuple]:
    """Parse the artifact root, checkpoint directory or one checkpoint file once."""
    from ouroboros.task_results import validate_task_id

    parts = pathlib.Path(path).parts
    k = next((i for i in range(len(parts) - 3, -1, -1) if parts[i:i + 2] == ("task_results", "artifacts")), None)
    rest = parts[k + 3:] if k is not None else None
    if rest is None or len(rest) > 3 or rest[:2] != CHECKPOINTS_REL.parts[:len(rest)]:
        return None
    try:
        return pathlib.Path(*parts[:k]), validate_task_id(parts[k + 2]), rest
    except ValueError:
        return None


def _restore_handle(target: pathlib.Path, raw: bytes, sha256: str) -> bool:
    """Write one handle beside its name (temp + rename), skipping a present file."""
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise EvidenceCorrupt(f"evidence_corrupt: handle {target.name} failed verification")
    if target.exists():
        return False
    write_bytes_atomic(target, raw)
    return True


def has_packed_handle(root: Any, task_id: str, rel_path: str) -> bool:
    """Look up a checkpoint placement, without opening, verifying or restoring its payload."""
    from ouroboros import task_source_views as tsv

    rel = pathlib.PurePosixPath(str(rel_path))
    if rel.parts[:2] != CHECKPOINTS_REL.parts:
        return False
    c_info, c_err = tsv.try_container_lookup(tsv.container_handle_info, root, str(task_id), rel.as_posix())
    with _after_container_lookup(c_err):
        if c_info is not None or _locate(pathlib.Path(root), task_id=str(task_id), rel_path=rel.as_posix()) is not None:
            return True
    if c_err is not None:
        raise c_err
    return False


def materialize_handle(root: Any, task_id: str, rel_path: str) -> Optional[pathlib.Path]:
    """The loose path of a checkpoint handle, written back from its container or pack when absent."""
    from ouroboros import task_source_views as tsv
    from ouroboros.saved_state_retirement import owe_written_back, worked_copy

    rel = pathlib.PurePosixPath(str(rel_path))
    target = _handle_path(root, task_id, rel.as_posix())
    if target.exists() or rel.parts[:2] != CHECKPOINTS_REL.parts:
        return target if target.exists() else None
    raw = sha = None
    c_info, c_err = tsv.try_container_lookup(tsv.container_handle_info, root, str(task_id), rel.as_posix())
    if c_info is not None:
        raw, c_err = tsv.try_container_lookup(tsv.container_handle_bytes, root, str(task_id), rel.as_posix())
        sha = c_info["sha256"]
    with _after_container_lookup(c_err):
        if raw is None and (located := _locate(pathlib.Path(root), task_id=str(task_id), rel_path=rel.as_posix(), seek=True)) is not None:
            raw, sha = member_bytes(*located), located[1]["sha256"]
    if raw is None or sha is None:
        if c_err is not None:
            raise c_err
        return None
    if _restore_handle(target, raw, sha) and worked_copy(rel.parts[1], rel.name):
        owe_written_back(root, task_id)  # a saved state back on disk is its retirer's again
    return target


def materialize_path(path: pathlib.Path, *, explain: bool = False) -> Optional[pathlib.Path]:
    """A missed checkpoint handle written back from its container or pack, else None; with ``explain`` (``read_file``)
    a retired saved state raises with its record line, which says when it went and that its work ended or moved on
    (``saved_state_retirement.retired_message``)."""
    parsed = _checkpoint_path(path)
    if not parsed or len(parsed[2]) != 3:
        if explain:  # a rolling working file has no pack, only its record
            _explain_retired(path)
        return None
    restored = materialize_handle(*parsed[:2], pathlib.PurePosixPath(*parsed[2]).as_posix())
    if restored is None and explain:
        _explain_retired(path)
    return restored


def _explain_retired(path: Any) -> None:
    from ouroboros.saved_state_retirement import SavedStateRetired, retired_note_for

    note = retired_note_for(path)
    if note:
        raise SavedStateRetired(note)


def _pack_roots(root: pathlib.Path) -> List[pathlib.Path]:
    from ouroboros.store_import import descendant_drives

    return [root, *(child for child in descendant_drives(root) if packs_dir(child).is_dir())]


def _absent_checkpoints(root: Any, sidecar: Dict[str, Any]) -> Iterator[tuple]:
    for member in sorted((m for m in sidecar["members"] if m["kind"] == CHECKPOINT and m.get("path")), key=lambda m: int(m["offset"])):
        target = _handle_path(root, sidecar["task_id"], member["path"])
        if not target.exists():
            yield member, target


def restore_checkpoint_handles(root: Any) -> Dict[str, Any]:
    """Write every packed checkpoint handle back to its loose name (prefix decode only; blobs stay
    packed) on this root and its retained child roots; ``OSError`` on ANY failure so the switch
    seam refuses before anything moves. A container's handles are the switch's own export
    (``store_switch._export_drive``)."""
    report = {"status": "no_packs", "handles": 0, "bytes": 0, "packs": 0}
    try:
        for candidate in _pack_roots(pathlib.Path(root)):
            for sidecar_path, sidecar in list_sidecars(candidate):
                report["packs"] += 1
                reader = _PackReader(sidecar_path.with_name(pack_name(sidecar["task_id"], sidecar["generation"])))
                for member, target in _absent_checkpoints(candidate, sidecar):
                    parts: List[bytes] = []
                    reader.read_at(int(member["offset"]), int(member["size"]), parts.append)
                    if _restore_handle(target, b"".join(parts), member["sha256"]):
                        report["handles"] += 1
                        report["bytes"] += int(member["size"])
    except (ValueError, KeyError, TypeError) as exc:
        raise OSError(f"evidence pack restore failed: {exc}") from exc
    if report["packs"]:
        report["status"] = "restored"
    return report


UNPACKER_NAME, README_NAME = "unpack_evidence.py", "README.md"
_UNPACKER_SOURCE, _README_SOURCE = "unpack_evidence.py", "unpack_evidence.README.md"


def write_unpacker(root: Any, *, create: bool = True) -> None:
    """Install the data-root unpacker and its README, rewriting only a file whose bytes differ. Without ``create``
    (the boot's refresh, ``store_journal.prepare_archive``) a root with no archive stays without one. Opens no pack."""
    directory = packs_dir(root)
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    elif not directory.is_dir():
        return
    source = pathlib.Path(__file__).parent
    changed = False
    for name, resource in ((UNPACKER_NAME, _UNPACKER_SOURCE), (README_NAME, _README_SOURCE)):
        data = (source / resource).read_bytes()
        path = directory / name
        try:
            if path.read_bytes() == data:
                continue
        except OSError:
            pass
        write_bytes_atomic(path, data, fsync=True)
        changed = True
    if changed:
        store.fsync_directory(directory)


def record_storage_pack(root: Any, **facts: Any) -> None:
    store.supervisor_row(pathlib.Path(root), "storage_pack", facts, best_effort=False)
