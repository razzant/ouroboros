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
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros import evidence_index_retry as index_retry
from ouroboros import evidence_pack_publication as publication
from ouroboros.evidence_index_retry import IndexRebuildBlocked as IndexRebuildBlocked
from ouroboros import store
from ouroboros.evidence_part_cache import PART_CACHE_BYTES as PART_CACHE_BYTES, active_part_cache, part_cache_scope as part_cache_scope, remember_part as remember_part
from ouroboros.evidence_xz import FRAME_KEY, ORIGIN, frame_at, frame_map, verified_bytes, verify_frames
from ouroboros.evidence_xz import EvidenceCorrupt as EvidenceCorrupt
from ouroboros.evidence_xz import PackReader as _PackReader
from ouroboros.shared_values import splice_chunks
from ouroboros.utils import _atomic_overwrite, atomic_write_json, fsync_folder, replace_atomic, utc_now_iso, write_bytes_atomic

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
USAGE_ARCHIVE_REL = pathlib.Path("archive/usage_ledger")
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
_READ_CHUNK = 1 << 20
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

    def __init__(self, message: str, *, reason: str, copy: str = "") -> None:
        super().__init__(message)
        self.reason, self.copy = reason, copy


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


def _own_sidecar(name: str, task_id: str) -> bool:
    """A name one of this task's generations may carry: the exact spelling, including task IDs
    containing dots/digits (``a.2`` is ``a`` generation 2 or ``a.2`` generation 1; the sidecar's
    own ``task_id`` decides). A sidecar is valid only under its own name, so no other name holds
    this task's members."""
    prefix = name.removesuffix(".members.json")
    return prefix == task_id or (prefix.startswith(task_id + ".") and prefix[len(task_id) + 1:].isdigit())


def _task_sidecar_names(root: Any, task_id: str) -> Iterator[str]:
    """This task's sidecar names, generation after generation, found by their spelling instead of listing
    the directory. The packer gives a task the first free generation after its newest and no published name
    is ever removed, so the task's occupied generations run from 1 (a torn pack, or a homonym's sidecar
    such as ``a.2`` generation 1 for ``a``, occupies one too) and the first free one ends them."""
    directory, generation = packs_dir(root), 1
    while True:
        name = sidecar_name(task_id, generation)
        if (directory / name).exists():
            yield name
        elif not (directory / pack_name(task_id, generation)).exists():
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


def member_bytes(pack_path: pathlib.Path, member: Dict[str, Any], *, anchor: Any = None) -> bytes:
    """Verify a member with or without an optional seek hint, using a confined descriptor when supplied."""
    offset, size, sha = int(member["offset"]), int(member["size"]), member["sha256"]
    frame = member.get("frame") or ORIGIN
    if anchor is None:
        return _reader(pack_path).read_verified(offset, size, sha, frame=frame)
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


def verify_pack(pack_path: pathlib.Path, sidecar: Dict[str, Any]) -> None:
    """Re-read the pack from disk: the file's sha256 and EVERY member's size and sha256."""
    digest = hashlib.sha256()
    with open(pack_path, "rb") as handle:
        while chunk := handle.read(_READ_CHUNK):
            digest.update(chunk)
        if handle.tell() != sidecar["packed_total"] or digest.hexdigest() != sidecar.get("pack_sha256"):
            raise EvidenceCorrupt(f"evidence_corrupt: pack file size or sha256 mismatch: {pack_path.name}")
        if FRAME_KEY in sidecar:
            frames = frame_map(sidecar)
            if not frames:
                raise EvidenceCorrupt(f"evidence_corrupt: invalid XZ frame map: {pack_path.name}")
            handle.seek(0)
            verify_frames(handle, sidecar, frames, pack_path.name)
            return
    reader = _PackReader(pack_path)  # a private cursor: verification never shares a resolver's position
    for member in sorted(sidecar["members"], key=lambda item: int(item["offset"])):
        member_digest, seen = hashlib.sha256(), [0]

        def sink(chunk: bytes) -> None:
            member_digest.update(chunk)
            seen[0] += len(chunk)

        reader.read_at(int(member["offset"]), int(member["size"]), sink)
        if seen[0] != int(member["size"]) or member_digest.hexdigest() != member["sha256"]:
            raise EvidenceCorrupt(f"evidence_corrupt: member {member['sha256'][:12]} of {pack_path.name} failed verification")



def index_tier(root: pathlib.Path) -> str:
    from ouroboros.platform_layer import kernel_file_locks_enforced

    return store.TIER_ENFORCED if kernel_file_locks_enforced(root / "state" / store.LOCK_NAME) else store.TIER_NAME


_damaged = index_retry.damaged  # SQLite's verdict on the file itself, which the in-place repair also meets


def mark_if_damaged(root: Any, exc: Optional[BaseException]) -> None:
    """Leave ``DAMAGED_MARK`` for the packing pass when ``exc`` is that verdict on ``root``'s index (best effort)."""
    if _damaged(exc):
        with contextlib.suppress(OSError):  # a root may be read-only: the read's answer stands either way
            (packs_dir(root) / DAMAGED_MARK).touch()


def _index_valid(path: pathlib.Path, tier: str, *, wait_sec: float = INDEX_WAIT_SEC, reader: bool = False) -> bool:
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
        with contextlib.closing(store.connect(path, tier, wait_sec=wait_sec)) as conn:
            version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    except sqlite3.Error as exc:
        if store.busy(exc):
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


def index_retry_blocked(root: Any, retry: Any) -> bool:
    root = pathlib.Path(root)
    return index_retry.blocked(retry, directory=packs_dir(root), lock=root / "state" / INDEX_LOCK_NAME,
                               stale_sec=_INDEX_LOCK_STALE_SEC, index=packs_dir(root) / INDEX_NAME)


@contextlib.contextmanager
def _index_rebuild_lock(root: pathlib.Path):
    held = False
    try:
        with store.name_lock(root, INDEX_LOCK_NAME, timeout_sec=_index_wait(), stale_sec=_INDEX_LOCK_STALE_SEC):
            held = True
            yield
    except store.StoreBusy as exc:
        if not held and exc.reason == "contention" and (identity := index_retry.lock_state(root / "state" / INDEX_LOCK_NAME, _INDEX_LOCK_STALE_SEC)) is not None:
            raise IndexRebuildBlocked({"kind": "lock", "identity": identity}) from exc
        raise


def ensure_index(root: Any) -> Optional[Dict[str, Any]]:
    """The cache's one builder, run by the pass holding the root's ``packs_sweep.lock`` (``evidence_packer.pack_sweep``,
    a retained child's ``repair_children``), behind which every sidecar publication and the debt its writers left wait.
    A cache marked (``DAMAGED_MARK``), failing its O(1) facts or that the builder cannot open but for contention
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
    """Whether the packing pass owes ``root`` a rebuild, by stats alone: packs exist and the index file is missing, or
    ``DAMAGED_MARK`` is there: a read met the O(1) facts failing or damage behind them (``open_index``; never a reader's
    own failure to open it), boot met incompatible WAL it could not demote, a switch could not hand it off, or the pass
    could not finish a rebuild of a cache known unusable or a write the cache refused as damaged (``owe_index``)."""
    directory = packs_dir(root)
    return directory.is_dir() and ((directory / DAMAGED_MARK).exists() or not (directory / INDEX_NAME).exists())


def owe_index(root: Any) -> bool:
    """Durably owe the packing pass one rebuild of ``root``'s index (``index_owed``): the mark, then its directory's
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
def open_index(root: Any, *, write: bool = False, wait_sec: float = INDEX_WAIT_SEC) -> Iterator[sqlite3.Connection]:
    """One transaction under the name lock, narrowed by the caller's acquisition budget. A cache marked, or whose O(1)
    facts fail (``_index_valid``), is ``EvidenceUnavailable`` until the pass's rebuild (``ensure_index``): that, like
    SQLite's verdict that the live file is damaged, leaves ``DAMAGED_MARK``, best effort; a caller's failed statement,
    another tier or its own failure to open the file marks nothing. Until then a read by sha alone is unavailable, while
    a task's own sidecars still answer (``_own_placements``). ``store.StoreBusy`` on contention."""
    root = pathlib.Path(root)
    path, tier = packs_dir(root) / INDEX_NAME, index_tier(root)
    wait_sec = _index_wait(wait_sec)
    try:
        with store.name_lock(root, INDEX_LOCK_NAME, timeout_sec=wait_sec):
            marked = (path.parent / DAMAGED_MARK).exists()
            if marked or not _index_valid(path, tier, wait_sec=wait_sec, reader=not write):
                if not marked:
                    with contextlib.suppress(OSError):  # the pass's due fact; a read-only root keeps the answer
                        (path.parent / DAMAGED_MARK).touch()
                raise EvidenceUnavailable("evidence_unavailable: the evidence index awaits the packing pass's rebuild",
                                          reason="damaged")
            try:
                with contextlib.closing(store.connect(path, tier, wait_sec=wait_sec)) as conn:
                    with store.transaction(conn, write=write):
                        yield conn
            except sqlite3.DatabaseError as exc:
                mark_if_damaged(root, exc)  # SQLITE_CORRUPT, SQLITE_NOTADB; never a caller's mistyped or refused SQL
                raise
    except (OSError, sqlite3.DatabaseError) as exc:
        if not write and ((isinstance(exc, EvidenceUnavailable) and exc.reason == "damaged") or _damaged(exc)):
            from ouroboros.evidence_packer import enroll_observed_child
            enroll_observed_child(root)  # after releasing the index lock; no read ever runs the builder
        raise


def index_upsert(root: Any, pack_path: pathlib.Path, sidecar: Dict[str, Any]) -> None:
    """Record one verified pack by its keys (the pass, after its one ``ensure_index``). A cache owed a rebuild (marked,
    missing, unusable: ``open_index``) or damaged behind its facts is owed it durably (``owe_index``): that rebuild reads
    this sidecar, its members loose until then (``pack_task``). Rows SQLITE_FULL rolls back leave the cache answering
    every row it holds: that raises, as contention and an unconfirmed debt do, and the caller keeps its receipt."""
    try:
        with open_index(root, write=True) as conn:
            _index_rows(conn, pack_path, sidecar)
    except (OSError, sqlite3.Error) as exc:
        if not ((isinstance(exc, EvidenceUnavailable) and exc.reason == "damaged") or _damaged(exc)) or not owe_index(root):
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
            found.append((pack, _with_frame({"sha256": key[0], "kind": key[1], "offset": offset, "size": size}, frames)))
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
_FRAME_SQL = ("SELECT raw_start, packed_start FROM xz_frames WHERE task_id=? AND generation=? "
              "AND raw_start<=? ORDER BY raw_start DESC LIMIT 1")


def _add_indexed_frames(conn: sqlite3.Connection, rows: list) -> None:
    for row in rows:
        raw_total, packed_total = row["raw_total"], row["packed_total"]
        if (not row["offset"] or type(raw_total) is not int or raw_total <= XZ_FRAME_BYTES
                or type(packed_total) is not int):
            continue
        frame = conn.execute(_FRAME_SQL, (row["task_id"], row["generation"], row["offset"])).fetchone()
        if frame and all(type(n) is int for n in frame):
            raw, packed = frame
            if 0 < raw < raw_total and raw <= row["offset"] and 0 < packed < packed_total:
                row["frame"] = (raw, packed)


def _indexed_placements(root: pathlib.Path, query: str, params: tuple, *, blob_lookup: bool = False,
                        whole: bool = False, seek: bool = False) -> List[Tuple[pathlib.Path, Dict[str, Any]]]:
    """The shared index's rows for one lookup, read under its lock within the caller's wait. An index that
    cannot answer is ``EvidenceUnavailable``. An exhausted incomplete index enrolls its skipped sidecars after
    the read lock: blob copies still unknown give ``EvidenceUnavailable``; a handle miss or incomplete listing
    keeps its ``SidecarCorrupt``. No reader walks or rebuilds the index."""
    hint_error = None
    try:
        with open_index(root) as conn:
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
        if exc is not hint_error:  # a failed hint alone leaves the resolved placements usable
            reason = ("busy" if isinstance(exc, store.StoreBusy) or store.busy(exc) else
                      "damaged" if _damaged(exc) or isinstance(exc, ValueError) else "unreadable")  # a ValueError: its own fault row
            raise EvidenceUnavailable(f"evidence_unavailable: the evidence index cannot answer now ({reason}); "
                                      "the address stays good", reason=reason) from exc
        del hint_error  # release the failed statement's traceback with its read
    if unreadable:
        from ouroboros.evidence_packer import enroll_observed_child
        enroll_observed_child(root, recorded=recorded)  # past the index lock, as ``open_index``'s
        if blob_lookup:
            raise EvidenceUnavailable(f"evidence_unavailable: incomplete evidence index: {unreadable[0]}",
                                      reason="damaged")
        raise SidecarCorrupt(unreadable[0])
    return [(packs_dir(root) / row["pack"], row) for row in rows]


def _placements(root: pathlib.Path, *, sha256: str = "", kind: str = "", task_id: str = "", rel_path: str = "",
                handles: bool = False, after: tuple = ("", 0), seek: bool = False) -> List[Tuple[pathlib.Path, Dict[str, Any]]]:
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
        indexed = _indexed_placements(root, query, params, blob_lookup=not handles, seek=seek)
    except (EvidenceUnavailable, SidecarCorrupt):
        if not errors:
            raise
        indexed = []
    known = {(pack, member.get("path")) for pack, member in found}
    found += [row for row in indexed if (row[0], row[1].get("path")) not in known]
    if found or not errors:
        return found
    raise errors[0]


def _task_handles(root: pathlib.Path, task_id: str, rel_path: str = "") -> List[Tuple[pathlib.Path, Dict[str, Any]]]:
    """This task's packed checkpoint handles (``rel_path``: that one), answered by its own sidecars (``_placements``)."""
    return _placements(pathlib.Path(root), task_id=task_id, rel_path=rel_path, handles=True)


def _locate(root: pathlib.Path, *, seek: bool = False, **identity: str) -> Optional[Tuple[pathlib.Path, Dict[str, Any]]]:
    return next(iter(_placements(root, seek=seek, **identity)), None)


def read_position(root: Any, *, sha256: str = "", kind: str = "", task_id: str = "",
                  rel_path: str = "") -> Optional[tuple]:
    """Where a read of this blob or task source at ``root`` would decode, for ordering reads of one forward-only
    stream: ``(pack, offset)``, ``()`` when loose bytes answer first, ``None`` when ``root`` holds neither. A hint
    never waits: an index that cannot answer at once is ``EvidenceUnavailable`` (the order is unknown)."""
    root = pathlib.Path(root)
    if rel_path:
        loose, identity = _handle_path(root, task_id, rel_path), {"task_id": task_id, "rel_path": rel_path}
        if pathlib.PurePosixPath(rel_path).parts[:2] != CHECKPOINTS_REL.parts:
            return () if loose.exists() else None  # only checkpoint handles are ever packed
    else:
        loose = root / "observability" / "blobs" / f"{sha256}.{kind}.gz"
        identity = {"sha256": sha256, "kind": kind, "task_id": task_id}
    if loose.is_file() or (not rel_path and kind == "json" and shared_placement_path(root, sha256).is_file()):
        return ()
    with store.acquisition_budget(0):
        located = _locate(root, **identity)
    return None if located is None else (str(located[0]), int(located[1]["offset"]))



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


def _shared_whole(root: pathlib.Path, sha256: str, size: int, max_bytes: Optional[int],
                  admit: Optional[Callable[[pathlib.Path], None]], task_id: Optional[str]) -> Optional[bytes]:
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
    cache, place = active_part_cache.get(), os.path.realpath(root)

    def part(digest: str) -> bytes:
        raw = cache.get((place, digest)) if cache is not None else None
        if raw is None:
            raw = blob_bytes(root, {"sha256": digest, "kind": "json", "encoding": "gzip"},
                             expected_kind="json", max_bytes=max_bytes, admit=admit, task_id=task_id)
            if cache is not None:
                cache.offer(root, digest, raw)
        return raw

    with gzip.open(placement, "rb") as handle:  # the bound holds the whole: a token may outgrow the element it names
        raw = splice_chunks(iter(lambda: handle.read(1 << 20), b""), part, limit=max_bytes,
                            context=f"view {sha256[:12]}")
    if size not in (-1, len(raw)) or hashlib.sha256(raw).hexdigest() != sha256:
        raise EvidenceCorrupt("evidence_corrupt: observability blob ref failed size or sha256 verification")
    return raw


def blob_bytes(root: Any, ref: Any, *, expected_kind: Optional[str] = None, max_bytes: Optional[int] = None,
               admit: Optional[Callable[[pathlib.Path], None]] = None, task_id: Optional[str] = None) -> bytes:
    """Verified bytes, cheapest place first, in two phases over every admissible root (``_blob_roots``):
    first the loose file, a view's skeleton placement spliced with its parts and, when the caller or the ref
    (``ref["task_id"]``) names the owning task (a cost hint, never a proof of absence), that task's private call
    container (``observability.container_blob_bytes``) and its own sidecars, in each root;
    only then each root's shared index, one copy per question (the next once that one fails). Any copy found
    is right: its size and sha256 are checked. Without bytes, a typed placement gap (index, sidecar I/O or view part)
    outranks copy failures; its ``copy`` names the last pack copy confirmed missing or corrupt, if any.

    ``admit`` (optional) sees each loose, placement, call container or pack file before it is opened; what it
    raises propagates, so a refusal never becomes a miss, corruption or fallback. A read a pack answered
    counts once as the measured window's ``packed_reads`` (``context_timing.counted``)."""
    from ouroboros.context_timing import counted

    root = pathlib.Path(root)
    sha256, kind, size = blob_ref_fields(ref)
    if expected_kind is not None and kind != expected_kind:
        raise ValueError("observability blob ref has an unexpected kind or encoding")
    if max_bytes is not None and size > max_bytes:
        raise ValueError("blob exceeds byte limit")
    task_id = task_id or ref.get("task_id") or None  # before the view's parts and the call container ask for it
    failure: Optional[Exception] = None
    unknown: Optional[OSError] = None  # first copy I/O failure, not proof of corrupt bytes
    unavailable: Optional[EvidenceUnavailable] = None
    copy = ""  # only a known pack placement can give a copy verdict; a loose miss cannot
    roots = _blob_roots(root, ref, sha256, kind)
    try:
        for indexed, candidate in [*((False, each) for each in roots), *((True, each) for each in roots)]:
            if not indexed:
                loose = candidate / "observability" / "blobs" / f"{sha256}.{kind}.gz"
                if admit is not None:
                    admit(loose)
                try:
                    raw = read_loose_gzip(loose, max_bytes)
                    if size in (-1, len(raw)) and hashlib.sha256(raw).hexdigest() == sha256:
                        return raw
                    failure = EvidenceCorrupt("evidence_corrupt: observability blob ref failed size or sha256 verification")
                except FileNotFoundError as exc:
                    failure = failure or exc
                except (ValueError, gzip.BadGzipFile, EOFError, zlib.error) as exc:
                    failure = exc
                except OSError as exc:
                    unknown = unknown or exc
                if kind == "json":
                    shared_refused = False

                    def admit_shared(path):
                        nonlocal shared_refused
                        try:
                            admit(path)
                        except Exception:
                            shared_refused = True
                            raise

                    try:
                        raw = _shared_whole(candidate, sha256, size, max_bytes,
                                            admit_shared if admit is not None else None, task_id)
                        if raw is not None:
                            return raw
                    except (ValueError, OSError, EOFError, zlib.error) as exc:
                        if shared_refused:
                            raise
                        if isinstance(exc, EvidenceUnavailable):
                            unavailable = unavailable or exc
                        elif isinstance(exc, OSError) and not isinstance(exc, (FileNotFoundError, gzip.BadGzipFile)):
                            unknown = unknown or exc
                        else:
                            failure = exc  # a part gone or damaged names itself; the whole may still be packed below
                if task_id:  # the task's private call container, before any pack
                    from ouroboros.observability import container_blob_bytes

                    container_refused = False

                    def admit_container(path):
                        nonlocal container_refused
                        try:
                            admit(path)
                        except Exception:
                            container_refused = True
                            raise

                    try:
                        raw = container_blob_bytes(candidate, ref, expected_kind=expected_kind, max_bytes=max_bytes,
                                                   admit=admit_container if admit is not None else None,
                                                   task_id=task_id)
                        if raw is not None:
                            return raw
                    except (ValueError, OSError, sqlite3.Error) as exc:
                        if container_refused:
                            raise
                        if isinstance(exc, (OSError, sqlite3.Error)) and not isinstance(exc, FileNotFoundError):
                            unknown = unknown or exc  # the container cannot be read now: no verdict on the bytes
                        else:
                            failure = exc  # a damaged body or a part nothing holds names itself; a pack may answer
                if not task_id:
                    continue
            after: tuple = ("", 0)  # the index answers one copy per question; the next one once this one failed
            while after:
                try:
                    if indexed:
                        placements = _placements(candidate, sha256=sha256, kind=kind, after=after, seek=True)
                    else:
                        placements, unreadable = _own_placements(candidate, task_id, key=(sha256, kind), seek=True)
                        if unavailable is None:
                            for error in unreadable:
                                cause = error.__cause__
                                if isinstance(cause, OSError) and (
                                    not isinstance(cause, PermissionError) or getattr(cause, "winerror", None) in (32, 33)
                                ):
                                    unavailable = EvidenceUnavailable(
                                        "evidence_unavailable: placement sidecar cannot be read now; the address stays good",
                                        reason="damaged")
                                    unavailable.__cause__ = cause
                                    break
                        failure = unreadable[0] if unreadable else failure  # the task's own damage is never an absence
                except EvidenceUnavailable as exc:
                    unavailable = unavailable or exc  # neither absence nor a copy's damage is proven
                    break
                except (FileNotFoundError, EvidenceCorrupt) as exc:
                    failure = exc
                    break
                except OSError as exc:
                    unknown = unknown or exc
                    break
                for located in placements:
                    if admit is not None:
                        admit(located[0])
                    try:
                        if max_bytes is not None and int(located[1]["size"]) > max_bytes:
                            raise ValueError("blob exceeds byte limit")  # this copy's record: the next copy may answer
                        raw = member_bytes(*located)
                    except EvidenceUnavailable as exc:
                        unavailable = unavailable or exc
                    except FileNotFoundError as exc:
                        failure, copy = failure or exc, "absent"
                    except ValueError as exc:  # a byte limit is this copy's record, never its verdict
                        failure, copy = exc, ("corrupt" if isinstance(exc, EvidenceCorrupt) else copy)
                    except OSError as exc:
                        unknown = unknown or exc  # opening a pack can fail before any bytes are verified
                    else:  # the verified digest, not this placement, now answers the ref
                        if size not in (-1, len(raw)):
                            raise EvidenceCorrupt(f"evidence_corrupt: packed blob {sha256[:12]} size differs from its ref")
                        counted("packed_reads")
                        return raw
                after = (located[1]["task_id"], located[1]["generation"]) if indexed and placements and located else ()
        if unavailable is not None and copy:  # that copy's verdict stays beside the wait, in fixed words: no path, no file
            raise EvidenceUnavailable(f"evidence_unavailable: a known pack copy is {copy}; other copies may exist",
                                      reason=unavailable.reason, copy=copy) from unavailable
        if unavailable is not None:
            raise unavailable
        raise unknown or failure or FileNotFoundError(str(root / "observability" / "blobs" / f"{sha256}.{kind}.gz"))
    finally:
        # The kept error's traceback holds this frame: kept past an exit, it is a cycle retaining the callers'
        # frames and payloads until a GC pass. Every exit drops it; a raised error keeps its object and traceback.
        failure = unknown = unavailable = None


def _handle_path(root: Any, task_id: str, rel_path: str) -> pathlib.Path:
    from ouroboros.artifacts import task_artifact_dir_path

    return task_artifact_dir_path(root, task_id, create=False).joinpath(*pathlib.PurePosixPath(rel_path).parts)


def _confined_handle(root: Any, task_id: str, rel_path: str, anchor: Any, *, info_only: bool = False) -> Any:
    """Preserve admitted roots' placement authority; confine their payload opens."""
    from ouroboros.confined_files import confined_directory, open_confined_file, physical_path, relative_parts, root_spellings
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
    failure = c_err if isinstance(c_err, EvidenceUnavailable) else (failure or c_err)
    from ouroboros.task_custody import recorded_execution_drive
    from ouroboros.task_store import read_document
    if root == anchor or recorded_execution_drive(read_document(anchor, task_id) or {}, root, spellings):
        located = _locate(root, task_id=task_id, rel_path=rel_path, seek=not info_only)
        if located is not None:
            return ({"size": int(located[1]["size"]), "sha256": located[1]["sha256"], "loose": False}
                    if info_only else member_bytes(*located, anchor=anchor))
        if failure is not None:
            raise failure
        if info_only:
            return None
        raise FileNotFoundError(str(loose))
    try:
        held = confined_directory(anchor, packs_dir(root).relative_to(anchor).parts)
        directory = held.__enter__()
    except FileNotFoundError:
        directory = None
    if directory is not None:
        try:
            errors = []  # only a name this task's generations may carry can hold its members (``_own_sidecar``)
            for name in sorted(n for n, _ in directory.entries(include_links=True)
                               if n.endswith(".members.json") and _own_sidecar(n, task_id)):
                try:
                    try:
                        handle, _ = directory.open(name)
                        with handle:
                            sidecar = read_sidecar(packs_dir(root) / name, raw=handle.read())
                    except OSError as exc:
                        raise SidecarCorrupt(f"evidence_corrupt: unreadable sidecar {name}") from exc
                    if sidecar["task_id"] != task_id:
                        continue
                    for m in sidecar["members"]:
                        if m["kind"] == CHECKPOINT and m.get("path") == rel_path:
                            return ({"size": int(m["size"]), "sha256": m["sha256"], "loose": False} if info_only
                                    else member_bytes(packs_dir(root) / pack_name(task_id, sidecar["generation"]),
                                                      _with_frame(m, frame_map(sidecar)), anchor=anchor))
                except SidecarCorrupt as exc:
                    errors.append((name, exc))
            if errors:
                raise min(errors, key=lambda item: item[0])[1]
        finally:
            held.__exit__(None, None, None)
    if failure is not None:
        raise failure
    if info_only:
        return None
    raise FileNotFoundError(str(loose))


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
    failure = c_err if isinstance(c_err, EvidenceUnavailable) else (failure or c_err)
    located = _locate(pathlib.Path(root), task_id=str(task_id), rel_path=rel.as_posix(), seek=True)
    if located is None:
        raise failure or FileNotFoundError(str(loose))
    return member_bytes(*located)


def handle_info(root: Any, task_id: str, rel_path: str, *, anchor: Any = None) -> Optional[Dict[str, Any]]:
    """Verified placement metadata; ``None`` only for absence, corruption stays explicit."""
    if anchor is not None:
        return _confined_handle(root, task_id, rel_path, anchor, info_only=True)
    rel = pathlib.PurePosixPath(str(rel_path))
    loose, failure = _handle_path(root, task_id, rel.as_posix()), None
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
        if (located := _locate(pathlib.Path(root), task_id=str(task_id), rel_path=rel.as_posix())) is not None:
            return {"size": int(located[1]["size"]), "sha256": located[1]["sha256"], "loose": False}
    if failure is not None:
        raise failure
    return None


def packed_handle_names(root: Any, task_id: str) -> List[str]:
    return sorted(packed_handle_packs(root, task_id))


def packed_handle_packs(root: Any, task_id: str, *, complete: bool = False, include_container: bool = True) -> Optional[Dict[str, str]]:
    """Each packed or container checkpoint handle's name, with the data-root address of the archive that holds it.
    ``complete``: ``None`` unless the listing is whole: the task's own sidecars all read, or else the index holds this
    task's rows and recorded no unreadable sidecar (a name such a listing misses may still be packed: unknown, not
    absent)."""
    from ouroboros import task_source_views as tsv
    container = tsv.container_packed_handle_packs(root, str(task_id)) if include_container else {}
    if not packs_dir(root).is_dir():
        return container
    if not complete:
        return {**container, **{pathlib.PurePosixPath(m["path"]).name: f"observability/packs/{p.name}"
                for p, m in _task_handles(pathlib.Path(root), str(task_id))}}
    pairs, errors = _own_placements(pathlib.Path(root), str(task_id))
    if errors:
        try:
            rows = _indexed_placements(pathlib.Path(root), _HANDLES_SQL, (str(task_id), CHECKPOINT), whole=True)
        except (EvidenceUnavailable, SidecarCorrupt):
            return None
        if not rows:
            return None  # an index without this task's rows proves no absence
        known = {(pack, member.get("path")) for pack, member in pairs}
        pairs += [row for row in rows if (row[0], row[1].get("path")) not in known]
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

    if note := retired_note_for(path):
        raise SavedStateRetired(note)


def _pack_roots(root: pathlib.Path) -> List[pathlib.Path]:
    from ouroboros.store_import import descendant_drives

    return [root, *(child for child in descendant_drives(root) if packs_dir(child).is_dir())]


def _absent_checkpoints(root: Any, sidecar: Dict[str, Any]) -> Iterator[tuple]:
    for m in sorted((m for m in sidecar["members"] if m["kind"] == CHECKPOINT and m.get("path")), key=lambda m: int(m["offset"])):
        if not (target := _handle_path(root, sidecar["task_id"], m["path"])).exists():
            yield m, target


def restore_checkpoint_handles(root: Any) -> Dict[str, Any]:
    """Write every packed or container checkpoint handle back to its loose name (prefix decode only; blobs stay
    packed) on this root and its retained child roots; ``OSError`` on ANY failure so the switch
    seam refuses before anything moves."""
    from ouroboros import task_source_export as tse
    from ouroboros.store_import import descendant_drives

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
        tse.container_restore_checkpoint_handles([pathlib.Path(root), *descendant_drives(pathlib.Path(root))], report)
    except (ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        raise OSError(f"evidence pack restore failed: {exc}") from exc
    if report["packs"]:
        report["status"] = "restored"
    return report


def pending_restore_bytes(root: Any) -> int:
    """Raw bytes of packed and container checkpoint handles whose loose file is absent (the preflight's sum)."""
    from ouroboros import task_source_export as tse
    from ouroboros.store_import import descendant_drives

    total = 0
    for c in _pack_roots(pathlib.Path(root)):
        for _, s in list_sidecars(c):
            _handle_path(c, s["task_id"], "")  # validate even a pack with no checkpoint members
            for m, _ in _absent_checkpoints(c, s):
                total += int(m["size"])
    return total + tse.container_pending_restore_bytes([pathlib.Path(root), *descendant_drives(pathlib.Path(root))])


def row_packable(status: Any, review_pending: Any, plan_pending: Any) -> bool:
    """Terminal row with no review or council that may read loose sources."""
    from ouroboros.task_status import SETTLED_STATUSES

    return str(status) in SETTLED_STATUSES and review_pending == 0 and plan_pending == 0


def task_packable(txn: store.Txn, task_id: str, *, plan_proof=None) -> bool:
    from ouroboros.evidence_packer import _packable, plan_reader_row

    return _packable(plan_reader_row(txn, str(task_id), plan_proof))


def _walk_blob_refs(value: Any, out: List[Tuple[str, str, int]], seen: set) -> None:
    if isinstance(value, dict):
        try:
            sha256, kind, size = blob_ref_fields(value)
        except ValueError:
            for item in value.values():
                _walk_blob_refs(item, out, seen)
            return
        if size >= 0 and (kind, sha256) not in seen:
            seen.add((kind, sha256))
            out.append((kind, sha256, size))
    elif isinstance(value, list):
        for item in value:
            _walk_blob_refs(item, out, seen)


def manifest_blob_refs(root: Any, task_id: str) -> List[Tuple[str, str, int]]:
    """``(kind, sha256, size)`` of every blob the task's call manifests reference, first appearance first."""
    from ouroboros.deadline_utils import parse_deadline_ts

    out: List[Tuple[str, str, int]] = []
    seen: set = set()
    manifests = []
    directory = pathlib.Path(root) / "observability" / "calls" / str(task_id)
    try:
        entries = list(os.scandir(directory))
    except FileNotFoundError:
        return out
    for entry in entries:
        if entry.name.startswith(".") or not entry.name.endswith(".json"):
            continue
        with contextlib.suppress(FileNotFoundError, ValueError):
            value = json.loads(pathlib.Path(entry.path).read_text(encoding="utf-8"))
            created = parse_deadline_ts(value.get("created_at")) if isinstance(value, dict) else None
            first = created.timestamp() if created else entry.stat(follow_symlinks=False).st_mtime_ns / 1e9
            manifests.append((first, entry.name, value))
    for _, _, value in sorted(manifests):
        _walk_blob_refs(value, out, seen)
    return out


def loose_checkpoints(root: Any, task_id: str, *, saved_states: bool = False) -> List[Dict[str, Any]]:
    """Task checkpoint handles (loose + ``sources.sqlite``) for packing or saved-state retirement."""
    from ouroboros import task_source_views as tsv
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.saved_state_retirement import worked_copy

    members, seen = [], set()
    store_dir = task_artifact_dir_path(pathlib.Path(root), task_id, create=False).joinpath(*CHECKPOINTS_REL.parts)
    try:
        with os.scandir(store_dir) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                stem = entry.name.rsplit("-", 1)[-1].split(".", 1)[0]
                if entry.is_file(follow_symlinks=False) and len(stem) == 64 and not stem.strip("0123456789abcdef") \
                        and (worked_copy(CHECKPOINTS_REL.name, entry.name) is not None) == saved_states:
                    seen.add(entry.name)
                    members.append({"sha256": stem, "kind": CHECKPOINT, "size": entry.stat(follow_symlinks=False).st_size,
                                    "path": (CHECKPOINTS_REL / entry.name).as_posix(), "source": pathlib.Path(entry.path)})
    except FileNotFoundError:
        pass
    members.extend(tsv.container_loose_checkpoints(root, task_id, worked_copy, saved_states, seen))
    return members


def loose_members(root: Any, task_id: str, *, missing: Optional[list] = None, saved_states: bool = False) -> List[Dict[str, Any]]:
    """Task members whose bytes are at hand (``loose_checkpoints`` + manifest blobs); absent ones go to ``missing``."""
    root = pathlib.Path(root)
    members = loose_checkpoints(root, task_id, saved_states=saved_states)
    if saved_states:
        return members
    for kind, sha256, size in manifest_blob_refs(root, task_id):
        loose = root / "observability" / "blobs" / f"{sha256}.{kind}.gz"
        placement = shared_placement_path(root, sha256) if kind == "json" else loose
        if loose.is_file():
            members.append({"sha256": sha256, "kind": kind, "size": size, "source": loose})
        elif placement.is_file():  # a view's loose form is its skeleton; the pack keeps the spliced whole
            members.append({"sha256": sha256, "kind": kind, "size": size, "source": placement})
        elif _locate(root, sha256=sha256, kind=kind) is not None:  # a shared sha is duplicated per pack
            members.append({"sha256": sha256, "kind": kind, "size": size, "source": loose})
        elif missing is not None:
            missing.append((kind, sha256, size))
    return members


def published_generations(root: Any, task_id: str) -> List[Dict[str, Any]]:
    """This task's published sidecars, oldest generation first: those its names spell (``_task_sidecar_names``);
    a homonym's (``a.2`` generation 1 beside ``a``) is told by its own ``task_id``."""
    found = [sidecar for _, sidecar in list_sidecars(root, names=set(_task_sidecar_names(root, task_id)))
             if sidecar["task_id"] == str(task_id)]
    return sorted(found, key=lambda sidecar: int(sidecar["generation"]))


def _member_source_bytes(root: pathlib.Path, task_id: str, member: Dict[str, Any]) -> bytes:
    if member["kind"] == CHECKPOINT:
        from ouroboros import task_source_views as tsv
        raw = tsv.container_member_bytes(root, task_id, member) if member.get("container") else member["source"].read_bytes()
    else:
        raw = blob_bytes(root, {"sha256": member["sha256"], "kind": member["kind"], "encoding": "gzip", "size": member["size"]})
    if len(raw) != int(member["size"]) or hashlib.sha256(raw).hexdigest() != member["sha256"]:
        raise EvidenceCorrupt(f"evidence_corrupt: loose member {member['sha256'][:12]} of {task_id} failed verification")
    return raw


def write_pack(root: Any, task_id: str, generation: int, members: List[Dict[str, Any]], *,
               keep_receipt: bool = False) -> Tuple[pathlib.Path, Dict[str, Any]]:
    """Fsync both temps, seal their binding under the pair's own receipt (``publication.seal``), then, under the index
    lock, publish the pack and the sidecar LAST. Until the pack is final a failure (the lock or a rename refused) rolls
    the pair back: no receipt, no temps, its generation free. Once it is final the receipt stays for the sweep to
    finish, and with ``keep_receipt`` (``pack_task``) also after both renames, until its index rows are written.
    Checkpoints lead (the sidecar's prefix rule), then blobs smallest first by ``(size, sha256)``; large generations
    concatenate XZ streams between whole members without changing their global offsets, small ones use one stream."""
    members = sorted(members, key=lambda m: (0, 0, "", "") if m["kind"] == CHECKPOINT
                     else (1, int(m["size"]), m["sha256"], m["kind"]))
    root, directory = pathlib.Path(root), packs_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    pack_path, sidecar_path = directory / pack_name(task_id, generation), directory / sidecar_name(task_id, generation)
    if pack_path.exists() or sidecar_path.exists():
        raise FileExistsError(f"evidence pack generation already occupied: {pack_path.name}")
    publication.require_idle(directory, pack_path)
    raw_total = sum(int(m["size"]) for m in members)
    dict_size = dict_size_for(raw_total)
    suffix = f".tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    tmp_pack, tmp_sidecar = (publication.temp_path(path, suffix) for path in (pack_path, sidecar_path))

    def new_compressor():
        return lzma.LZMACompressor(format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64,
                                   filters=[{"id": lzma.FILTER_LZMA2, "preset": PRESET, "dict_size": dict_size}])

    compressor, frames = new_compressor(), [[0, 0]]
    digest, packed_total, offset, recorded = hashlib.sha256(), 0, 0, []
    created: list = []
    marker = publication.receipt_path(directory, pack_path)  # seal may raise after installing the receipt
    try:
        with open(tmp_pack, "xb") as handle, part_cache_scope():
            created.append(tmp_pack)

            def emit(chunk: bytes) -> None:
                nonlocal packed_total
                if chunk:
                    handle.write(chunk)
                    digest.update(chunk)
                    packed_total += len(chunk)

            for member in members:
                raw = _member_source_bytes(root, task_id, member)
                prefix = offset - frames[-1][0]
                if raw and prefix and prefix + len(raw) > XZ_FRAME_BYTES:
                    emit(compressor.flush())
                    del compressor  # release the old encoder before allocating another dictionary
                    frames.append([offset, packed_total])
                    compressor = new_compressor()
                emit(compressor.compress(raw))
                recorded.append({**{key: member[key] for key in ("sha256", "kind", "size", "path") if key in member}, "offset": offset})
                offset += len(raw)
            emit(compressor.flush())
            handle.flush()
            os.fsync(handle.fileno())
        sidecar = {"task_id": str(task_id), "generation": int(generation), "format_version": FORMAT_VERSION, "codec": CODEC,
                   "preset": PRESET, "dict_size": dict_size, "raw_total": raw_total, "packed_total": packed_total,
                   "pack_sha256": digest.hexdigest(), "created_at": utc_now_iso(), "members": recorded}
        if len(frames) > 1:
            sidecar[FRAME_KEY] = frames
        with open(tmp_sidecar, "x", encoding="utf-8") as handle:
            created.append(tmp_sidecar)
            json.dump(sidecar, handle, ensure_ascii=False, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        publication.seal(directory, str(task_id), generation, suffix, pack_path, sidecar_path)
        placed = False
        try:
            with store.name_lock(root, INDEX_LOCK_NAME, timeout_sec=_index_wait()):  # only the renames hold it
                replace_atomic(tmp_pack, pack_path)
                placed = True
                fsync_folder(directory)
                replace_atomic(tmp_sidecar, sidecar_path)
                fsync_folder(directory)
        except Exception:
            if not placed:  # nothing final: the pair rolls back here, before any other candidate
                publication.clear(directory, marker)
            raise
        if not keep_receipt:
            publication.clear(directory, marker)
    finally:
        if not publication.has_receipt(marker):  # including a receipt installed before seal reported an error
            publication.discard_temps(*created)
    return pack_path, sidecar


def _member_key(member: Dict[str, Any]) -> tuple:
    return member["kind"], member["sha256"], str(member.get("path") or "")


@contextlib.contextmanager
def _unlink_phase(root: Any) -> Iterator[tuple]:
    """Serialize loose deletion with the switch's phase change, without creating a store: the
    write gate's typed refusal (an export began, the boot import runs) defers the deletion."""
    present, _ = store.probe(root)
    if present != "present":
        yield not (store.generation_stamped(root) or store.retired_sibling(root)), None
        return
    entered = False
    try:
        with store.open_store(root, write=True, barrier=True) as txn:
            entered = True
            yield True, txn
            return
    except (store.StoreRetired, store.StoreMigrating):
        if entered:
            raise
    yield False, None


def unlink_loose(root: Any, task_id: str, sidecars: List[Dict[str, Any]], *, revision: str, sweep,
                 members: list) -> Dict[str, int]:
    """Remove loose files whose bytes a VERIFIED pack (``sidecars``) holds, under the task's custody lock; a blob
    a live task's manifests referenced at the pass's census (the sweep's keep-set) stays loose. One check of the
    candidate under a store barrier comes first (``_unlink_phase``: the phase allows deletion, the stamp is the
    census's and the row is still packable, ``task_packable``), and a failed check defers everything. The blobs
    then go under no store lock (their readers go through ``blob_bytes``), then each checkpoint handle, which a
    reader may hold by its path, under a barrier of its own that reads the phase and the row again: an export, a
    review or a resumption that began defers the rest. After each handle's barrier but the last the pass leaves the
    store's write lock free as long as it held it, so a waiting writer gets in at any disk speed. A busy file is
    retried next pass."""
    from ouroboros.evidence_packer import plan_reader_proof, task_stamps
    from ouroboros.task_custody import task_custody_lock

    root = pathlib.Path(root)
    packed = {_member_key(m) for s in sidecars for m in s["members"]}
    report = {"unlinked": 0, "kept": 0, "busy": 0, "deferred": 1}
    todo = [m for m in members if _member_key(m) in packed]
    plan_proof = plan_reader_proof(sweep.portion.get(task_id))

    def still_packable(txn):
        if txn is None:
            return False  # absence cannot vouch for a loose reader
        options = {} if plan_proof is None else {"plan_proof": plan_proof}
        return task_packable(txn, task_id, **options)

    def unlink(member: Dict[str, Any]) -> None:
        from ouroboros import task_source_store as tss
        try:
            removed = tss.delete_source(root, task_id, member["path"], container_path=member["source"], lock_timeout_sec=1.0) if member.get("container") else (os.unlink(member["source"]) or True)
            if removed:
                report["unlinked"] += 1
            elif member.get("container"):
                report["busy"] += 1
        except FileNotFoundError:
            pass
        except (PermissionError, tss.ContainerLockBusy):
            report["busy"] += 1

    with task_custody_lock(root, task_id) as acquired:
        if not acquired:
            return report
        with _unlink_phase(root) as (allowed, txn):
            if not (allowed and still_packable(txn) and task_stamps(root, task_id, txn=txn, plan_proof=plan_proof) == revision):
                return report
        for member in todo:
            if member["kind"] != CHECKPOINT and member["source"].is_file():
                if sweep.unknown or member["sha256"] in sweep.keep:
                    report["kept"] += 1
                else:
                    unlink(member)
        handles = [m for m in todo if m["kind"] == CHECKPOINT and (m.get("container") or m["source"].is_file())]
        for index, member in enumerate(handles):
            with _unlink_phase(root) as (allowed, txn):
                started = time.monotonic()
                if not allowed or not still_packable(txn):
                    return report
                unlink(member)
                held = time.monotonic() - started
            if index + 1 < len(handles):
                time.sleep(held)
        report["deferred"] = 0
    return report


def pack_task(root: Any, task_id: str, *, revision: Optional[str] = None, sweep=None) -> Dict[str, Any]:
    """Publish and index new members, then verify every relied-on generation before unlinking loose files.
    Revisit an older generation only while a member is loose (including a busy retry). References with
    neither loose nor packed bytes are counted as missing."""
    root = pathlib.Path(root)
    from ouroboros.evidence_packer import _stamp, pack_sweep, task_rows

    if sweep is None:
        with pack_sweep(root) as sweep:
            return pack_task(root, task_id, revision=revision, sweep=sweep)
    if task_id not in sweep.portion:  # direct pack_task has no previously addressed portion
        sweep.portion.update(task_rows(root, [task_id]))
    if revision is None:
        revision = _stamp(root, task_id, sweep.portion.get(task_id))
    generations = published_generations(root, task_id)
    already = {_member_key(m) for s in generations for m in s["members"]}
    missing: list = []
    members = loose_members(root, task_id, missing=missing)
    # A saved state an earlier generation holds (packed before they stayed loose) leaves as it did: unlinked once verified.
    members += [m for m in loose_members(root, task_id, saved_states=True) if _member_key(m) in already]
    fresh = [m for m in members if _member_key(m) not in already]
    report: Dict[str, Any] = {"task_id": str(task_id), "generation": None, "members": 0, "raw": 0, "packed": 0,
                              "verified_bytes": 0, "missing": len(missing),
                              "missing_bytes": sum(size for _, _, size in missing)}
    loose = {_member_key(m) for m in members if m.get("container") or m["source"].is_file()}
    if not fresh and not loose:
        from ouroboros.task_source_views import retry_pending_container_unlink
        retry_pending_container_unlink(root, task_id, revision=revision, sweep=sweep, report=report, unlink_phase=_unlink_phase, task_packable=task_packable)
        if missing or report.get("unlinked"):  # a gap or a retried unlink: recorded, never silent
            record_storage_pack(root, phase="packed", **report)
        return report  # nothing can be unlinked: do not decompress historical generations
    relied = [s for s in generations if any(_member_key(m) in loose for m in s["members"])]
    directory, marker = packs_dir(root), None
    if publication.waits_for(directory, str(task_id)):
        # Both names can be visible before their directory sync succeeds. Never unlink from that pair,
        # even when there are no fresh members left; recovery confirms its names first.
        raise store.StoreBusy(f"an evidence pack publication of {task_id} still needs its sweep", reason="contention")
    if fresh:
        generation = 1 + max((int(s["generation"]) for s in generations), default=0)
        while any((packs_dir(root) / name).exists() for name in
                  (pack_name(task_id, generation), sidecar_name(task_id, generation))):
            generation += 1
        pack_path, sidecar = write_pack(root, task_id, generation, fresh, keep_receipt=True)
        marker = publication.receipt_path(directory, pack_path)
        report.update(generation=generation, members=len(fresh), raw=sidecar["raw_total"], packed=sidecar["packed_total"])
        relied.append(sidecar)
    for sidecar in relied:
        pack_path = directory / pack_name(task_id, sidecar["generation"])
        verify_pack(pack_path, sidecar)  # from disk, EVERY member of a relied-on generation, before any unlink
        index_upsert(root, pack_path, {**sidecar, "verified_at": utc_now_iso()})
        if marker is not None and marker.name == pack_path.name:
            publication.clear(directory, marker)  # its rows are written, or an owed rebuild reads its map
            marker = None
        report["verified_bytes"] += int(sidecar["raw_total"])
    write_unpacker(root)
    sweep.take_keep()  # once a pass, outside every lock: what the first unlink waits for, the pack above does not
    # An index owed its rebuild (a damaged write, a reader's mark) answers no read by sha: the loose files do.
    report.update({"unlinked": 0, "deferred": 1} if index_owed(root) else
                  unlink_loose(root, task_id, relied, revision=revision, sweep=sweep, members=members))
    if report["members"] or report["unlinked"] or missing:  # a row records production or a gap, never a re-visit
        record_storage_pack(root, phase="packed", **report)
    return report

def archive_usage_segments(root: Any, *, stop=None) -> Dict[str, int]:
    """Archive usage segments with a verified size/SHA sidecar before unlink; Stop defers unstarted segments."""
    directory = pathlib.Path(root) / USAGE_ARCHIVE_REL
    report = {"archived": 0, "bytes": 0, "compressed": 0, "pending": 0}
    for source in publication.listed(directory, "segment_ep", ".jsonl", (FileNotFoundError,)):  # refused, or a file: never "none"
        if stop is not None and stop():
            report["pending"] = 1
            break
        write_unpacker(root)
        target, meta = source.with_name(source.name + ".xz"), source.with_name(source.name + ".xz.json")
        digest, size = hashlib.sha256(), 0
        def compress(tmp):
            nonlocal size
            with open(source, "rb") as reader, lzma.open(tmp, "wb", format=lzma.FORMAT_XZ, preset=PRESET) as writer:
                while chunk := reader.read(_READ_CHUNK):
                    digest.update(chunk)
                    size += len(chunk)
                    writer.write(chunk)
            # Windows FlushFileBuffers requires a handle opened for writing.
            with open(tmp, "rb+") as handle:
                os.fsync(handle.fileno())
        _atomic_overwrite(target, compress)
        atomic_write_json(meta, {"name": source.name, "size": size, "sha256": digest.hexdigest()}, fsync=True)
        check = hashlib.sha256()
        with lzma.open(target, "rb") as handle:
            while chunk := handle.read(_READ_CHUNK):
                check.update(chunk)
        if check.hexdigest() != digest.hexdigest():
            raise EvidenceCorrupt(f"evidence_corrupt: archived segment {target.name} failed verification")
        with _unlink_phase(root) as (allowed, _txn):
            if not allowed or (stop is not None and stop()):
                report["pending"] += 1
                continue
            source.unlink()
        report["archived"] += 1
        report["bytes"] += size
        report["compressed"] += target.stat().st_size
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
        data, path = (source / resource).read_bytes(), directory / name
        with contextlib.suppress(OSError):
            if path.read_bytes() == data:
                continue
        write_bytes_atomic(path, data, fsync=True)
        changed = True
    if changed:
        store.fsync_directory(directory)


def record_storage_pack(root: Any, **facts: Any) -> None:
    store.supervisor_row(pathlib.Path(root), "storage_pack", facts, best_effort=False)
