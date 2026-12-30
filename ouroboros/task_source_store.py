"""Per-task chunked SQLite container (``sources.sqlite``) for deduplicated evidence storage."""

from __future__ import annotations

import contextlib, errno, hashlib, io, logging, os, pathlib, sqlite3, stat, threading, time, weakref, zlib
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import task_source_dense as dense
from ouroboros.task_results import validate_task_id
from ouroboros.utils import _atomic_overwrite, assert_test_data_path, fsync_folder

log = logging.getLogger(__name__)

SOURCE_CONTAINER_NAME = "sources.sqlite"
SOURCE_CONTAINER_FILES = frozenset({
    SOURCE_CONTAINER_NAME, f"{SOURCE_CONTAINER_NAME}-wal", f"{SOURCE_CONTAINER_NAME}-shm",
    f"{SOURCE_CONTAINER_NAME}-journal", f"{SOURCE_CONTAINER_NAME}.lock",
})
SCHEMA_VERSION = 1
_CONTAINER_APP_ID = dense.APPLICATION_ID
CHECKPOINT_CATEGORY = "context_checkpoints"
# Call bodies live in a task's private call container, never in the public one. The name is also the marker a version
# switch reads in a target's own copy of this file: a body that names it reads every container but a finished task's dense one.
OBSERVABILITY_BLOB_CATEGORY = "observability_blob"
MIN_CHUNK_BYTES = 16384
MAX_CHUNK_BYTES = 131072
ANCHOR_MASK = 255
ZLIB_LEVEL = 1
_BUSY_TIMEOUT_SEC = 30.0
_FILE_READ_BLOCK = MAX_CHUNK_BYTES


class SourceContainerError(ValueError):
    """Raised when an existing SQLite file is not a valid Ouroboros source container."""

class SourceContainerBusy(SourceContainerError):
    """Named by callers that classify container contention; the rollback-journal container no longer raises it."""

class SourceContainerUnreadable(SourceContainerError):
    """Raised when a container in a directory this process cannot write cannot be opened and a WAL log or a rollback
    journal beside it may hold rows the file lacks."""

class SourceSizeExceeded(ValueError):
    """Raised when a container read exceeds a caller-provided ``max_bytes`` budget."""

class SourcePathConflict(ValueError):
    """Raised when merging a source whose path already differs in canonical storage."""

class ContainerLockBusy(OSError):
    """Raised when ``_container_lock`` or its enclosing custody lock times out on contention."""


class _LockBox:
    __slots__ = ("lock", "depth", "fd", "__weakref__")

    def __init__(self) -> None:
        self.lock, self.depth, self.fd = threading.RLock(), 0, None


_DB_LOCKS_GUARD = threading.Lock()
_LOOSE_FALLBACK_LOGGED: set = set()  # the damaged containers this process already reported
_DB_LOCKS: "weakref.WeakValueDictionary[str, _LockBox]" = weakref.WeakValueDictionary()

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS source (rel_path TEXT PRIMARY KEY, category TEXT NOT NULL, source_id TEXT NOT NULL,"
    " sha256 TEXT NOT NULL, size INTEGER NOT NULL, stored_at TEXT NOT NULL, retired_at TEXT, retired_reason TEXT, retired_note TEXT);"
    "CREATE TABLE IF NOT EXISTS piece (sha256 TEXT PRIMARY KEY, raw_size INTEGER NOT NULL, codec TEXT NOT NULL, payload BLOB NOT NULL);"
    "CREATE TABLE IF NOT EXISTS span (rel_path TEXT NOT NULL, seq INTEGER NOT NULL, piece_sha TEXT NOT NULL,"
    " PRIMARY KEY(rel_path, seq)) WITHOUT ROWID;"
    "CREATE INDEX IF NOT EXISTS idx_span_piece ON span(piece_sha);"
)


@contextlib.contextmanager
def _rollback_on_error(conn: sqlite3.Connection, *, section=contextlib.nullcontext) -> Iterator[None]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        if conn.in_transaction:
            conn.execute(f"PRAGMA busy_timeout = {conn._source_commit_wait_ms}")
            with section("blobs.commit"):
                conn.execute("COMMIT")
    except Exception:
        with contextlib.suppress(sqlite3.Error):
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        raise


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _lock_box(db_path: pathlib.Path) -> _LockBox:
    key = os.path.abspath(str(db_path))
    with _DB_LOCKS_GUARD:
        box = _DB_LOCKS.get(key)
        if box is None:
            box = _LockBox()
            _DB_LOCKS[key] = box
        return box


@contextlib.contextmanager
def _db_lock(db_path: pathlib.Path, *, timeout_sec: Optional[float] = None) -> Iterator[_LockBox]:
    box = _lock_box(db_path)
    acquired = box.lock.acquire() if timeout_sec is None else box.lock.acquire(timeout=max(0.0, timeout_sec))
    if not acquired:
        raise ContainerLockBusy(errno.EAGAIN, f"source container thread lock unavailable ({db_path.name})")
    try:
        yield box
    finally:
        box.lock.release()


def _child_drive_target(db_path: pathlib.Path) -> Optional[Tuple[pathlib.Path, pathlib.Path, str]]:
    """Return ``(canonical_owner, child_drive, task_id)`` when ``db_path`` sits inside a child drive."""
    parts = db_path.parts
    if len(parts) < 6 or parts[-2:] != ("source_handles", SOURCE_CONTAINER_NAME) or parts[-5:-3] != ("task_results", "artifacts"):
        return None
    from ouroboros.task_custody import canonical_owner_root
    drive = db_path.parents[4]
    owner = canonical_owner_root(drive)
    if owner == drive.resolve(strict=False):
        return None
    try:
        return owner, drive, validate_task_id(parts[-3])
    except ValueError:
        return None


def _is_link_or_junction(path: pathlib.Path) -> bool:
    if path.is_symlink():
        return True
    if os.name == "nt":
        with contextlib.suppress(OSError):
            return bool(getattr(os.lstat(path), "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    return False


def _infer_drive_root(target: pathlib.Path) -> Optional[pathlib.Path]:
    abs_t = pathlib.Path(os.path.abspath(os.fspath(target)))
    idx = next((i for i in range(len(abs_t.parts) - 2, -1, -1) if abs_t.parts[i : i + 2] == ("task_results", "artifacts")), None)
    return pathlib.Path(*abs_t.parts[:idx]) if idx is not None else None


def _mkdir_and_sync_ancestors(target: pathlib.Path) -> None:
    """Create ``target`` with any missing parents and fsync its parent; links on the way are followed."""
    pathlib.Path(target).mkdir(parents=True, exist_ok=True)
    fsync_folder(pathlib.Path(target).parent)


@contextlib.contextmanager
def _container_lock(db_path: pathlib.Path, *, create_parent: bool = False, timeout_sec: float = _BUSY_TIMEOUT_SEC,
                    deadline: Optional[float] = None) -> Iterator[bool]:
    """Serialize container lifecycle across threads AND processes without leaking lazy directories."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.task_custody import holds_task_custody_lock, task_custody_lock

    lock_path = db_path.with_name(f"{db_path.name}.lock")
    custody = _child_drive_target(db_path)
    if deadline is None:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
    for attempt in range(2):
        with contextlib.ExitStack() as outer:
            if custody is not None and not holds_task_custody_lock(custody[0], custody[2]):
                if attempt or create_parent or (db_path.parent.is_dir() and (db_path.exists() or lock_path.exists())):
                    existed_before = custody[1].is_dir()
                    rem = max(0.0, deadline - time.monotonic())
                    if not outer.enter_context(task_custody_lock(custody[0], custody[2], timeout_sec=rem)):
                        raise ContainerLockBusy(errno.EAGAIN, f"source container custody lock unavailable ({custody[2]})")
                    if existed_before and not custody[1].is_dir():
                        raise FileNotFoundError(f"child drive settled before container lock: {custody[1]}")
            with _db_lock(db_path, timeout_sec=max(0.0, deadline - time.monotonic())) as box:
                need_lock = box.fd is None and (create_parent or (db_path.parent.is_dir() and (db_path.exists() or lock_path.exists())))
                if need_lock and custody is not None and not holds_task_custody_lock(custody[0], custody[2]):
                    continue
                if need_lock:
                    assert_test_data_path(db_path)  # the first filesystem mutation of every mutating entry
                    if create_parent and not db_path.parent.is_dir():
                        from ouroboros.task_custody import fence_publication
                        fence_publication()
                        _mkdir_and_sync_ancestors(db_path.parent)
                    if db_path.parent.is_dir() and not os.access(db_path.parent, os.W_OK | os.X_OK):
                        raise PermissionError(errno.EACCES, f"source container directory not writable: {db_path.parent}")
                    held: Dict[str, Any] = {}
                    fd = acquire_exclusive_file_lock(
                        lock_path, timeout_sec=max(0.0, deadline - time.monotonic()), stale_sec=120.0,
                        poll_sec=0.01, owner_aware_stale=True, outcome=held,
                    )
                    if fd is None:
                        code, reason = held.get("errno"), held.get("reason") or "unknown"
                        cls = ContainerLockBusy if reason == "contention" else OSError
                        msg = f"source container lock unavailable ({reason})"
                        raise cls(code, msg) if isinstance(code, int) else cls(msg)
                    box.fd = fd
                box.depth += 1
                try:
                    yield box.fd is not None
                finally:
                    box.depth -= 1
                    if box.depth == 0 and box.fd is not None:
                        fd, box.fd = box.fd, None
                        release_exclusive_file_lock(lock_path, fd)
                return


@contextlib.contextmanager
def _writer_lock(db_path: pathlib.Path, *, create_parent: bool = False) -> Iterator[Optional[float]]:
    """Keep the container lock and pass the remaining acquisition to SQL, not to COMMIT."""
    from ouroboros.store import acquisition_deadline

    deadline = acquisition_deadline(_BUSY_TIMEOUT_SEC)
    with _container_lock(db_path, create_parent=create_parent, deadline=deadline) as locked:
        yield deadline if locked else None


def _normalize_rel_path(rel_path: Any) -> str:
    pure = pathlib.PurePosixPath(str(rel_path or "").replace("\\", "/").lstrip("/"))
    parts = [p for p in pure.parts if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"invalid source relative path: {rel_path!r}")
    return "/".join(parts)


def container_path_for_task(drive_root: Any, task_id: str) -> pathlib.Path:
    """Return ``<drive_root>/task_results/artifacts/<task_id>/source_handles/sources.sqlite`` without creating it."""
    tid = validate_task_id(task_id)
    return pathlib.Path(drive_root) / "task_results" / "artifacts" / tid / "source_handles" / SOURCE_CONTAINER_NAME


def is_reserved_container_rel_path(relative: Any) -> bool:
    """Whether ``relative``, a task-relative artifact address, is one of the container's own files
    (``SOURCE_CONTAINER_FILES``: the container, its journal, legacy WAL sidecars and lock) directly under the task's
    ``source_handles/``. Independent of the runtime mode; nothing longer and no other name is reserved, and an
    ordinary file named ``sources.sqlite`` anywhere else is not."""
    parts = pathlib.PurePosixPath(str(relative).replace("\\", "/")).parts
    return len(parts) == 2 and parts[0].casefold() == "source_handles" and parts[1].casefold() in SOURCE_CONTAINER_FILES


def drive_task_address(relative: Any) -> str:
    """The task-relative part of a drive-relative address under ``task_results/artifacts/<task>/``; "" for any other
    address (a drive's own file is no task's)."""
    parts = pathlib.PurePosixPath(str(relative).replace("\\", "/")).parts
    return "/".join(parts[3:]) if parts[:2] == ("task_results", "artifacts") else ""


def call_container_path(drive_root: Any, task_id: str) -> pathlib.Path:
    """The private call-body container of ``task_id`` on ``drive_root``,
    ``observability/call_containers/<task>.sqlite``: beside the call manifests but outside ``observability/calls/``
    and outside ``task_results/`` (no public view, folder grant or input selection reaches it). Not created here;
    every store function takes it as ``container_path=`` with ``drive_root`` for the storage tier."""
    return pathlib.Path(drive_root) / "observability" / "call_containers" / f"{validate_task_id(task_id)}.sqlite"


def _resolve_db_path(drive_root: Any, task_id: str, container_path: Any = None) -> pathlib.Path:
    return pathlib.Path(container_path) if container_path is not None else container_path_for_task(drive_root, task_id)


def _storage_tier(db_path: pathlib.Path, drive_root: Any = None) -> str:
    try:
        from ouroboros import evidence_packs, store
        eff = pathlib.Path(drive_root) if drive_root else _infer_drive_root(db_path)
        return evidence_packs.index_tier(eff) if eff else store.TIER_ENFORCED
    except Exception:
        return "enforced"


def _verify_container_identity(conn: sqlite3.Connection, db_path: pathlib.Path, deadline: float) -> None:
    """Refuse a foreign file (another ``application_id``) and a future one (another ``schema_version``)."""
    from ouroboros.store_connections import set_busy_timeout

    set_busy_timeout(conn, deadline)
    app_id = conn.execute("PRAGMA application_id").fetchone()
    if not app_id or int(app_id[0]) != _CONTAINER_APP_ID:
        raise SourceContainerError(f"not an Ouroboros source container: {db_path}")
    set_busy_timeout(conn, deadline)  # the first standalone read released its SQLite lock
    ver = conn.execute("SELECT value, user_version FROM meta, pragma_user_version WHERE key = 'schema_version'").fetchone()
    got = (None, 0) if ver is None else (str(ver[0]).strip(), int(ver[1]))  # one statement: a fold changes both at once
    if got not in ((str(SCHEMA_VERSION), 0), (str(dense.SCHEMA_VERSION), dense.SCHEMA_VERSION)):
        raise SourceContainerError(f"unsupported schema_version {got[0]!r} in Ouroboros source container: {db_path}")


def _configure_conn(conn: sqlite3.Connection, *, readonly: bool, sql_deadline: float) -> sqlite3.Connection:
    from ouroboros.store_connections import set_busy_timeout

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if not readonly:
        set_busy_timeout(conn, sql_deadline)
        conn.execute("PRAGMA synchronous = FULL")
    return conn


def _open_configured(
    target: str, db_path: pathlib.Path, *, uri: bool = False, readonly: bool = False,
    tier: Optional[str] = None, deadline: Optional[float] = None,
) -> sqlite3.Connection:
    from ouroboros import store
    from ouroboros.store_connections import remaining_wait

    deadline = store.acquisition_deadline(_BUSY_TIMEOUT_SEC) if deadline is None else deadline
    sql_deadline = deadline
    if tier == store.TIER_NAME:
        vfs = "win32-none" if os.name == "nt" else "unix-none"
        target = f"{target if uri else _file_uri(pathlib.Path(target), 'rwc')}&vfs={vfs}"
        uri, sql_deadline = True, 0.0
    conn = store.counted_connect(target, db_path, uri=uri, timeout=remaining_wait(sql_deadline),
                                 isolation_level=None, _deadline=deadline)
    try:
        # The writer can wait for rollback-journal readers at COMMIT, independently of open/BEGIN.
        conn._source_commit_wait_ms = int(store.bounded_wait(_BUSY_TIMEOUT_SEC) * 1000) if tier != store.TIER_NAME else 0
        return _configure_conn(conn, readonly=readonly, sql_deadline=sql_deadline)
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.close()
        raise


def _init_container_schema(conn: sqlite3.Connection, deadline: float) -> None:
    from ouroboros.store_connections import set_busy_timeout

    set_busy_timeout(conn, deadline)
    conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
    set_busy_timeout(conn, deadline)
    with _rollback_on_error(conn):
        conn.execute(f"PRAGMA application_id = {_CONTAINER_APP_ID}")
        for stmt in filter(None, (s.strip() for s in _SCHEMA_SQL.split(";"))):
            conn.execute(stmt)
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))


def _file_uri(db_path: pathlib.Path, mode: str) -> str:
    return f"{pathlib.Path(os.path.abspath(str(db_path))).as_uri()}?mode={mode}"


def _convert_from_wal(conn: sqlite3.Connection) -> None:
    """A container a step 1 body left in WAL mode becomes a rollback-journal file: checkpoint, then
    ``journal_mode=DELETE``, run under the container lock. A file another connection holds refuses it at once;
    SQLite then reads and writes it as it is, and a later open converts it."""
    busy_ms = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
    conn.execute("PRAGMA busy_timeout = 0")
    try:
        with contextlib.suppress(sqlite3.OperationalError):
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("PRAGMA journal_mode = DELETE")
    finally:
        conn.execute(f"PRAGMA busy_timeout = {busy_ms}")


def _open_read_only(db_path: pathlib.Path, *, tier: str, deadline: Optional[float] = None,
                    allow_immutable: bool = True) -> sqlite3.Connection:
    """Open and verify with ``mode=ro``. If allowed, a WAL file that cannot access shared memory may use immutable
    only with no non-empty WAL or rollback journal; a busy file stays busy, including rollback-journal files
    with no sidecar."""
    from ouroboros import store

    deadline = store.acquisition_deadline(_BUSY_TIMEOUT_SEC) if deadline is None else deadline
    sql_deadline = 0.0 if tier == store.TIER_NAME else deadline
    conn = _open_configured(_file_uri(db_path, "ro"), db_path, uri=True, readonly=True, tier=tier, deadline=deadline)
    try:
        _verify_container_identity(conn, db_path, sql_deadline)
        return conn
    except sqlite3.OperationalError as exc:
        conn.close()
        if not allow_immutable or store.busy(exc) or not store.wal_file(db_path):
            raise
        wal = pathlib.Path(f"{db_path}-wal")
        with contextlib.suppress(FileNotFoundError):
            pathlib.Path(f"{db_path}-journal").lstat()
            raise SourceContainerUnreadable(f"source container with a log in a read-only directory: {db_path}") from exc
        with contextlib.suppress(FileNotFoundError):
            if wal.stat().st_size > 0:
                raise SourceContainerUnreadable(f"source container with a log in a read-only directory: {db_path}") from exc
    except BaseException:
        conn.close()
        raise
    conn = _open_configured(_file_uri(db_path, "ro&immutable=1"), db_path, uri=True, readonly=True, tier=tier,
                            deadline=deadline)
    try:
        _verify_container_identity(conn, db_path, sql_deadline)
        return conn
    except BaseException:
        conn.close()
        raise


def _connect(
    db_path: pathlib.Path, *, create: bool, readonly: bool = False, drive_root: Any = None, deadline: Optional[float] = None,
    tier: Optional[str] = None, passive: bool = False,
) -> Optional[sqlite3.Connection]:
    """Open ``db_path``; return None when absent (or 0-byte) and ``create`` is False. A ``create`` caller holds the
    container lock that created the task folder; ``tier`` is the caller's, when it already has it.

    Where this process can write the container's directory the connection is read-write: SQLite rolls back a
    crashed writer's journal itself, the first write open creates the schema of an empty file, and a container whose
    header still says WAL is converted (``_convert_from_wal``; the caller holds the container lock). Elsewhere it
    is read-only (``_open_read_only``, which verifies the identity itself). A passive open is strictly
    read-only and leaves legacy WAL to demand."""
    from ouroboros import store
    from ouroboros.store_connections import set_busy_timeout

    if not create:
        try:
            st = db_path.lstat()
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(st.st_mode) or _is_link_or_junction(db_path):
            raise ValueError(f"source container may not be a symlink: {db_path}")
        if not stat.S_ISREG(st.st_mode):
            raise SourceContainerError(f"source container is not a regular file: {db_path}")
        if st.st_size == 0:
            return None
    if _is_link_or_junction(db_path):
        raise ValueError(f"source container may not be a symlink: {db_path}")
    tier = tier or _storage_tier(db_path, drive_root)
    deadline = store.acquisition_deadline(_BUSY_TIMEOUT_SEC) if deadline is None else deadline
    sql_deadline = 0.0 if tier == store.TIER_NAME else deadline
    if passive and store.wal_file(db_path):
        return None
    writable = not passive and (create or (os.access(db_path.parent, os.W_OK | os.X_OK) and os.access(db_path, os.W_OK)))
    if writable:
        conn = _open_configured(_file_uri(db_path, "rwc" if create else "rw"), db_path, uri=True, readonly=readonly,
                                tier=tier, deadline=deadline)
    else:
        conn = _open_read_only(db_path, tier=tier, deadline=deadline, allow_immutable=not passive)
    try:
        if writable:
            if create:
                set_busy_timeout(conn, sql_deadline)
                if conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone() is None:
                    _init_container_schema(conn, sql_deadline)
            _verify_container_identity(conn, db_path, sql_deadline)
            if store.wal_file(db_path):
                _convert_from_wal(conn)
        set_busy_timeout(conn, sql_deadline)
        return conn
    except BaseException:
        conn.close()
        raise


def _find_anchor(haystack: Any, mv: memoryview, scan: int, limit: int) -> int:
    while scan < limit:
        idx = haystack.find(b",", scan, limit)
        if idx == -1:
            return limit
        if idx >= 31 and (zlib.crc32(mv[idx - 31 : idx + 1]) & ANCHOR_MASK) == 0:
            return idx + 1
        scan = idx + 1
    return limit


def _iter_chunks(source: Any) -> Iterator[bytes]:
    """C-stdlib Anchor-CDC splitting on ``b','`` with 32-byte rolling CRC32 window, in bounded memory: the same cuts
    for ``bytes`` and for a file (a ``pathlib.Path``), which is opened and closed here."""
    buf = bytearray()
    eof = False
    with open(source, "rb") if isinstance(source, pathlib.Path) else io.BytesIO(source) as stream:
        while True:
            while not eof and len(buf) < MAX_CHUNK_BYTES:
                if not (block := stream.read(_FILE_READ_BLOCK)):
                    eof = True
                    break
                buf.extend(block)
            if not buf:
                break
            if eof and len(buf) <= MIN_CHUNK_BYTES:
                yield bytes(buf)
                buf.clear()
                break
            mv = memoryview(buf)
            cut = _find_anchor(buf, mv, MIN_CHUNK_BYTES, min(MAX_CHUNK_BYTES, len(buf)))
            yield bytes(mv[:cut])
            del mv, buf[:cut]


def _compress_piece(raw: bytes) -> Tuple[str, bytes]:
    compressed = zlib.compress(raw, ZLIB_LEVEL)
    return ("zlib", compressed) if len(compressed) < len(raw) else ("raw", raw)


def _decompress_piece(codec: str, payload: bytes, expected_sha: str, *, max_raw_bytes: int = MAX_CHUNK_BYTES) -> bytes:
    if not isinstance(payload, bytes):  # SQLite affinity does not enforce BLOB storage.
        raise ValueError(f"piece failed sha256 verification (non-BLOB payload): {expected_sha}")
    limit = max(0, int(max_raw_bytes))
    if codec == "zlib":
        try:
            decomp = zlib.decompressobj()
            raw = decomp.decompress(payload, limit + 1)
            tail = b"" if len(raw) > limit or decomp.unconsumed_tail else decomp.flush(limit - len(raw) + 1)
            if len(raw) > limit or decomp.unconsumed_tail or len(raw) + len(tail) > limit or not decomp.eof:
                raise ValueError(f"piece failed sha256 verification (exceeds {limit} bytes)")
            raw += tail
        except zlib.error as exc:
            raise ValueError(f"piece failed sha256 verification (decompress error): {exc}") from exc
    elif codec == "raw":
        if len(payload) > limit:
            raise ValueError(f"piece failed sha256 verification (exceeds {limit} bytes)")
        raw = bytes(payload)
    else:
        raise ValueError(f"piece failed sha256 verification (unsupported codec {codec!r})")
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"piece failed sha256 verification: expected {expected_sha}")
    return raw


def _delete_orphan_pieces(conn: sqlite3.Connection) -> int:
    return int(conn.execute("DELETE FROM piece WHERE NOT EXISTS (SELECT 1 FROM span WHERE span.piece_sha = piece.sha256)").rowcount or 0)


def _store_chunk_iter(
    conn: sqlite3.Connection, norm_rel: str, chunks: Iterable[bytes], *,
    digest: str, size: int, category: str, source_id: str, now: str,
) -> int:
    stored_delta = 0
    conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
    hasher, seen_size = hashlib.sha256(), 0
    it = iter(chunks)
    try:
        for seq, chunk in enumerate(it):
            c_sha = hashlib.sha256(chunk).hexdigest()
            codec, payload = _compress_piece(chunk)
            cur = conn.execute(
                "INSERT OR IGNORE INTO piece(sha256, raw_size, codec, payload) VALUES (?, ?, ?, ?)",
                (c_sha, len(chunk), codec, payload),
            )
            if cur.rowcount:  # an existing piece of this sha is reused as stored; reads verify it
                stored_delta += len(payload)
            conn.execute("INSERT INTO span(rel_path, seq, piece_sha) VALUES (?, ?, ?)", (norm_rel, seq, c_sha))
            hasher.update(chunk)
            seen_size += len(chunk)
    finally:
        close_it = getattr(it, "close", None)
        if close_it is not None:
            close_it()
    if seen_size != size or hasher.hexdigest() != digest:
        raise ValueError(f"source bytes changed during write for {norm_rel}")
    _upsert_source(conn, norm_rel, digest=digest, size=size, category=category, source_id=source_id, now=now)
    return stored_delta


def _upsert_source(
    conn: sqlite3.Connection, norm_rel: str, *, digest: str, size: int, category: str, source_id: str, now: str,
) -> None:
    """The ``source`` row of ``norm_rel`` (active again if it was retired), its spans already in place."""
    conn.execute(
        "INSERT INTO source(rel_path, category, source_id, sha256, size, stored_at, retired_at, retired_reason, retired_note) "
        "VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL) ON CONFLICT(rel_path) DO UPDATE SET category=excluded.category, "
        "source_id=excluded.source_id, sha256=excluded.sha256, size=excluded.size, stored_at=excluded.stored_at, "
        "retired_at=NULL, retired_reason=NULL, retired_note=NULL", (norm_rel, str(category), str(source_id), digest, size, now))


def _write_row(
    conn: sqlite3.Connection, db_path: pathlib.Path, norm_rel: str, chunks_factory: Any, *,
    digest: str, size: int, category: str, source_id: str, now: str,
    preserve_retired: bool = False, conflict_on_diff: bool = False,
) -> Dict[str, Any]:
    """One source inside the caller's write transaction; an identical active row is reused without reading it back."""
    from ouroboros.task_custody import fence_publication

    result = {"path": norm_rel, "category": str(category), "source_id": str(source_id), "sha256": digest, "size": size,
              "stored_delta": 0, "container": str(db_path)}
    existing = conn.execute("SELECT sha256, size, retired_at FROM source WHERE rel_path = ?", (norm_rel,)).fetchone()
    if existing is not None:
        same_payload = existing["sha256"] == digest and int(existing["size"]) == size
        is_retired = existing["retired_at"] is not None
        if is_retired and preserve_retired and same_payload:
            return {**result, "preserved_retired": True}
        if conflict_on_diff and (not same_payload or (is_retired and not preserve_retired)):
            raise SourcePathConflict(f"conflicting source already exists at {norm_rel}")
        if same_payload and not is_retired:
            return result
    elif (kept := dense.snapshot(conn, norm_rel)) is not None and kept[:2] == (size, digest):
        return result  # a finished task's record, written again late
    fence_publication()
    result["stored_delta"] = _store_chunk_iter(conn, norm_rel, chunks_factory(), digest=digest, size=size,
                                               category=category, source_id=source_id, now=now)
    if existing:
        _delete_orphan_pieces(conn)
    fence_publication()
    return result


def _put_with_chunks(
    drive_root: Any, task_id: str, norm_rel: str, chunks_factory: Any, *,
    digest: str, size: int, category: str, source_id: str,
    container_path: Any = None,
    preserve_retired: bool = False, conflict_on_diff: bool = False, sparse_loose: bool = False,
) -> Dict[str, Any]:
    """Write one source under the container lock; an identical active row is reused without reading it back.

    When SQLite calls a drive's own public container structurally damaged (``_structurally_damaged``; never busy,
    full, I/O, permission, a foreign ``application_id`` or an unsupported schema), the source lands as a loose file at
    its logical address instead (``_write_loose``): the damaged file stays in place and its readable rows keep
    reading. A child drive's container, or any explicit ``container_path``, fails as before."""
    from ouroboros.task_custody import fence_publication
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    try:
        with _writer_lock(db_path, create_parent=True) as deadline:
            fence_publication()
            with contextlib.closing(_connect(db_path, create=True, drive_root=drive_root, deadline=deadline)) as conn:
                assert conn is not None
                with _rollback_on_error(conn):
                    return _write_row(conn, db_path, norm_rel, chunks_factory, digest=digest, size=size,
                                      category=category, source_id=source_id, now=_utc_now_iso(),
                                      preserve_retired=preserve_retired, conflict_on_diff=conflict_on_diff)
    except sqlite3.DatabaseError as exc:
        if not _structurally_damaged(exc) or container_path is not None or _child_drive_target(db_path) is not None:
            raise
        return _write_loose(db_path, norm_rel, chunks_factory, exc, digest=digest, size=size, category=category,
                            source_id=source_id, conflict_on_diff=conflict_on_diff, sparse=sparse_loose)


def _structurally_damaged(exc: BaseException) -> bool:
    """SQLite's own corruption verdict (a plain ``DatabaseError``, not one of its operational subclasses)."""
    text = str(exc).lower()
    return type(exc) is sqlite3.DatabaseError and ("malformed" in text or "not a database" in text)


def _write_loose(
    db_path: pathlib.Path, norm_rel: str, chunks_factory: Any, exc: BaseException, *,
    digest: str, size: int, category: str, source_id: str, conflict_on_diff: bool, sparse: bool,
) -> Dict[str, Any]:
    """The source as a loose file at ``norm_rel`` in the container's task folder, streamed through the atomic writer
    and verified against ``digest`` and ``size`` before it replaces anything; the reader chain (loose, then container,
    then pack) serves it. A present file with those bytes is kept; a differing one is replaced unless
    ``conflict_on_diff``. Reported once per container per process."""
    from ouroboros.artifact_storage import sparse_file_sink

    target = db_path.parent.parent.joinpath(*norm_rel.split("/"))
    result = {"path": norm_rel, "category": str(category), "source_id": str(source_id), "sha256": digest, "size": size,
              "stored_delta": 0, "container": str(db_path), "loose": True}
    if os.path.lexists(target):
        if target.is_file() and not target.is_symlink() and _file_digest(target) == (digest, size):
            return result
        if conflict_on_diff:
            raise SourcePathConflict(f"conflicting source already exists at {norm_rel}")

    def write(temporary: pathlib.Path) -> None:
        hasher, seen = hashlib.sha256(), 0
        sink = sparse_file_sink if sparse else contextlib.nullcontext
        with open(temporary, "wb") as handle, sink(handle) as out:
            for chunk in chunks_factory():
                hasher.update(chunk)
                seen += len(chunk)
                out.write(chunk)
        if (hasher.hexdigest(), seen) != (digest, size):
            raise ValueError(f"source bytes changed during write for {norm_rel}")

    _atomic_overwrite(target, write)
    if str(db_path) not in _LOOSE_FALLBACK_LOGGED:
        _LOOSE_FALLBACK_LOGGED.add(str(db_path))
        log.critical("Source container %s is damaged (%s); new sources of this task land as loose files beside it, "
                     "and its readable rows keep reading", db_path, exc)
    return result


def _file_digest(path: pathlib.Path) -> Tuple[str, int]:
    hasher, size = hashlib.sha256(), 0
    with open(path, "rb") as stream:
        while block := stream.read(1 << 20):
            hasher.update(block)
            size += len(block)
    return hasher.hexdigest(), size


def put_source(
    drive_root: Any, task_id: str, rel_path: Any, data: bytes, *, category: str,
    source_id: str, container_path: Any = None,
) -> Dict[str, Any]:
    """Store ``data`` inside ``sources.sqlite`` with chunk-level deduplication.

    An existing identical row is reused without reading it back.
    """
    norm_rel, raw_bytes = _normalize_rel_path(rel_path), bytes(data)
    return _put_with_chunks(drive_root, task_id, norm_rel, lambda: _iter_chunks(raw_bytes),
                            digest=hashlib.sha256(raw_bytes).hexdigest(), size=len(raw_bytes),
                            category=category, source_id=source_id, container_path=container_path)


def put_source_file(
    drive_root: Any, task_id: str, rel_path: Any, file_path: pathlib.Path, *, category: str,
    source_id: str, container_path: Any = None,
    digest: Optional[str] = None, size: Optional[int] = None,
) -> Dict[str, Any]:
    """Stream ``file_path`` into ``sources.sqlite`` in bounded memory.

    A caller that already hashed the file passes ``digest`` and ``size`` and the file is read once more, to chunk
    it (the chunking pass still checks those bytes); otherwise it is hashed here first. Non-checkpoint file sources
    use a sparse sink if a damaged public container forces a loose write.
    """
    norm_rel, src = _normalize_rel_path(rel_path), pathlib.Path(file_path)
    if digest is None or size is None:
        digest, size = _file_digest(src)
    return _put_with_chunks(drive_root, task_id, norm_rel, lambda: _iter_chunks(src), digest=digest, size=int(size),
                            category=category, source_id=source_id, container_path=container_path,
                            sparse_loose=category != CHECKPOINT_CATEGORY)


def put_sources(
    drive_root: Any, task_id: str, rows: Iterable[Dict[str, Any]], *, container_path: Any = None,
    section=contextlib.nullcontext,
) -> List[Dict[str, Any]]:
    """Store several sources (each ``{"path", "data", "category", "source_id"}``) under one container lock, in one
    transaction and one commit: all of them land or none. Each identical active row is reused as ``put_source``
    reuses it. Returns one ``put_source`` result per row, in order. A call-record writer may measure lock entry,
    SQL setup and writes, and the batch COMMIT separately; journal and cleanup semantics do not change."""
    from ouroboros.task_custody import fence_publication

    items = [(_normalize_rel_path(row["path"]), bytes(row["data"]), row) for row in rows]
    db_path, now = _resolve_db_path(drive_root, task_id, container_path), _utc_now_iso()
    with contextlib.ExitStack() as stack:
        with section("blobs.lock"):
            deadline = stack.enter_context(_writer_lock(db_path, create_parent=True))
        fence_publication()
        with section("blobs.sql"):
            conn = stack.enter_context(contextlib.closing(_connect(db_path, create=True, drive_root=drive_root, deadline=deadline)))
            assert conn is not None
            stack.enter_context(_rollback_on_error(conn, section=section))  # COMMIT follows this SQL span
            return [_write_row(conn, db_path, norm_rel, lambda raw=raw: _iter_chunks(raw),
                               digest=hashlib.sha256(raw).hexdigest(), size=len(raw), category=row["category"],
                               source_id=row["source_id"], now=now) for norm_rel, raw, row in items]


def reuse_source_by_sha(
    drive_root: Any, task_id: str, rel_path: Any, sha256: str, size: int, *, category: str, source_id: str,
    container_path: Any = None,
) -> Optional[Dict[str, Any]]:
    """Add ``rel_path`` as a copy of an active row that already holds exactly ``(sha256, size)``: its spans are copied
    in one transaction and no byte is read or stored again (``stored_delta`` 0, ``reused_from`` names that row).
    ``None`` when the container holds no such row (an absent container included, which is not created): the caller
    then writes the bytes."""
    from ouroboros.task_custody import fence_publication

    norm_rel, db_path = _normalize_rel_path(rel_path), _resolve_db_path(drive_root, task_id, container_path)
    if not os.path.lexists(db_path):
        return None
    with _writer_lock(db_path) as deadline:
        if deadline is None:
            return None
        fence_publication()
        conn = _connect(db_path, create=False, drive_root=drive_root, deadline=deadline)
        if conn is None:
            return None
        with contextlib.closing(conn), _rollback_on_error(conn):
            held = conn.execute("SELECT rel_path FROM source WHERE sha256 = ? AND size = ? AND retired_at IS NULL "
                                "ORDER BY rel_path LIMIT 1", (str(sha256), int(size))).fetchone()
            if held is None:
                return None
            if held["rel_path"] != norm_rel:
                replaced = conn.execute("SELECT 1 FROM source WHERE rel_path = ?", (norm_rel,)).fetchone()
                conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
                conn.execute("INSERT INTO span(rel_path, seq, piece_sha) "
                             "SELECT ?, seq, piece_sha FROM span WHERE rel_path = ?", (norm_rel, held["rel_path"]))
                _upsert_source(conn, norm_rel, digest=str(sha256), size=int(size), category=category,
                               source_id=source_id, now=_utc_now_iso())
                if replaced:
                    _delete_orphan_pieces(conn)
    return {"path": norm_rel, "category": str(category), "source_id": str(source_id), "sha256": str(sha256),
            "size": int(size), "stored_delta": 0, "container": str(db_path), "reused_from": held["rel_path"]}


def _row_to_info(row: sqlite3.Row, db_path: pathlib.Path) -> Dict[str, Any]:
    return {"path": row["rel_path"], "category": row["category"], "source_id": row["source_id"], "sha256": row["sha256"],
            "size": int(row["size"]), "stored_at": row["stored_at"], "retired_at": row["retired_at"],
            "retired_reason": row["retired_reason"], "retired_note": row["retired_note"], "container": str(db_path)}


@contextlib.contextmanager
def _ro_conn(
    drive_root: Any, task_id: str, container_path: Any = None, rel_path: Any = None,
    *, txn: bool = False, timeout_sec: float = _BUSY_TIMEOUT_SEC, passive: bool = False,
) -> Iterator[Tuple[Optional[sqlite3.Connection], pathlib.Path, str]]:
    from ouroboros import store
    from ouroboros.store_connections import remaining_wait

    norm_rel = _normalize_rel_path(rel_path) if rel_path is not None else ""
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    if not os.path.lexists(db_path):
        yield None, db_path, norm_rel
        return
    tier = _storage_tier(db_path, drive_root)
    # A lock-less volume serializes every open by the container lock, and a step 1 container still in WAL mode is
    # converted under it; a directory this process cannot write holds no lock and nothing writes there.
    writable = os.access(db_path.parent, os.W_OK | os.X_OK)
    need_proc_lock = writable and (tier == store.TIER_NAME or (not passive and store.wal_file(db_path)))
    deadline = store.acquisition_deadline(float(timeout_sec))
    lock_cm = _container_lock(db_path, create_parent=False, timeout_sec=remaining_wait(deadline))
    with (lock_cm if need_proc_lock else contextlib.nullcontext(True)) as locked:
        if need_proc_lock and not locked:
            yield None, db_path, norm_rel
            return
        with _db_lock(db_path, timeout_sec=remaining_wait(deadline)):
            conn = _connect(db_path, create=False, readonly=True, drive_root=drive_root, deadline=deadline,
                            tier=tier, passive=passive)
            if conn is None:
                yield None, db_path, norm_rel
                return
            with contextlib.closing(conn):
                if not txn:
                    yield conn, db_path, norm_rel
                    return
                conn.execute("BEGIN")
                try:
                    yield conn, db_path, norm_rel
                finally:
                    with contextlib.suppress(sqlite3.Error):
                        if conn.in_transaction:
                            conn.execute("ROLLBACK")


def get_source_info(
    drive_root: Any, task_id: str, rel_path: Any, *, include_retired: bool = False, container_path: Any = None,
) -> Optional[Dict[str, Any]]:
    """Return metadata for ``rel_path`` in ``sources.sqlite``, or None if absent."""
    with _ro_conn(drive_root, task_id, container_path, rel_path, txn=True) as (conn, db_path, norm_rel):
        if conn is None:
            return None
        clause = "" if include_retired else " AND retired_at IS NULL"
        row = conn.execute(f"SELECT * FROM source WHERE rel_path = ?{clause}", (norm_rel,)).fetchone()
        row = row or next((record for record in dense.rows(conn) if record["rel_path"] == norm_rel), None)
        return _row_to_info(row, db_path) if row else None


def active_source_path_hints(drive_root, task_id, paths, *, container_path):
    """One bounded batch of exact names, metadata only. None means the container could not be checked.

    Callers supply small batches and use matches only to skip speculation, never as verified bytes.
    """
    paths = tuple(paths)
    with _ro_conn(drive_root, task_id, container_path, timeout_sec=0, passive=True) as (conn, path, _):
        if conn is None:
            return None if os.path.lexists(path) else set()
        placeholders = ",".join("?" for _ in paths)
        found = {row[0] for row in conn.execute(
            f"SELECT rel_path FROM source WHERE rel_path IN ({placeholders}) AND retired_at IS NULL", paths)}
        return found | dense.held(conn, paths)


def list_sources(
    drive_root: Any, task_id: str, *, category: Optional[str] = None, include_retired: bool = False,
    container_path: Any = None, lock_timeout_sec: float = 30.0,
) -> List[Dict[str, Any]]:
    """List source entries stored in ``sources.sqlite`` (returns ``[]`` if DB absent)."""
    with _ro_conn(drive_root, task_id, container_path, txn=True, timeout_sec=lock_timeout_sec) as (conn, db_path, _):
        if conn is None:
            return []
        return _list_rows(conn, db_path, category=category, include_retired=include_retired)


def _list_rows(
    conn: sqlite3.Connection, db_path: pathlib.Path, *, category: Optional[str] = None, include_retired: bool = False,
) -> List[Dict[str, Any]]:
    wheres = ([] if include_retired else ["retired_at IS NULL"]) + (["category = ?"] if category is not None else [])
    params: List[Any] = [str(category)] if category is not None else []
    where_sql = f"WHERE {' AND '.join(wheres)}" if wheres else ""
    found = {row["rel_path"]: row for row in dense.rows(conn) if category in (None, row["category"])}
    found.update((row["rel_path"], row) for row in conn.execute(f"SELECT * FROM source {where_sql}", params).fetchall())
    return [_row_to_info(found[path], db_path) for path in sorted(found)]


def _iter_snapshot_chunks(
    conn: sqlite3.Connection, norm_rel: str, expected_sha: str, expected_size: int,
) -> Iterator[bytes]:
    cur = conn.execute(
        "SELECT s.piece_sha, p.codec, p.payload FROM span s LEFT JOIN piece p ON p.sha256 = s.piece_sha"
        " WHERE s.rel_path = ? ORDER BY s.seq ASC",
        (norm_rel,),
    )
    hasher, total = hashlib.sha256(), 0
    for row in cur:
        if row["payload"] is None:
            raise ValueError(f"source {norm_rel} failed sha256 verification: missing piece {row['piece_sha']}")
        raw = _decompress_piece(row["codec"], row["payload"], row["piece_sha"])
        hasher.update(raw)
        total += len(raw)
        yield raw
    if total != expected_size or hasher.hexdigest() != expected_sha:
        raise ValueError(f"source {norm_rel} failed sha256 verification: "
                         f"size {total}/{expected_size}, sha {hasher.hexdigest()}/{expected_sha}")


def _read_snapshot_chunks(
    conn: sqlite3.Connection, norm_rel: str, *, include_retired: bool,
) -> Optional[Tuple[int, str, Iterator[bytes]]]:
    clause = "" if include_retired else " AND retired_at IS NULL"
    meta = conn.execute(f"SELECT sha256, size FROM source WHERE rel_path = ?{clause}", (norm_rel,)).fetchone()
    if meta is None:
        return dense.snapshot(conn, norm_rel)
    expected_sha, expected_size = str(meta["sha256"]), int(meta["size"])
    return expected_size, expected_sha, _iter_snapshot_chunks(conn, norm_rel, expected_sha, expected_size)


def iter_source_chunks(
    drive_root: Any, task_id: str, rel_path: Any, *, include_retired: bool = False, container_path: Any = None,
) -> Iterator[bytes]:
    """Stream chunks of ``rel_path`` in one snapshot transaction and verify piece + whole SHA-256."""
    with _ro_conn(drive_root, task_id, container_path, rel_path, txn=True) as (conn, _db, norm_rel):
        if conn is not None and (snap := _read_snapshot_chunks(conn, norm_rel, include_retired=include_retired)) is not None:
            yield from snap[2]


def _verified_loose(
    drive_root: Any, task_id: str, rel_path: Any, expected_sha: str, expected_size: int, container_path: Any,
) -> Optional[pathlib.Path]:
    """For a drive's public container, the regular loose file at that logical address holding exactly those bytes
    (where a write lands when the container is damaged, ``_write_loose``)."""
    if container_path is not None:
        return None
    task_dir = container_path_for_task(drive_root, task_id).parent.parent
    loose = task_dir.joinpath(*_normalize_rel_path(rel_path).split("/"))
    expected = (str(expected_sha), int(expected_size))
    return loose if loose.is_file() and not loose.is_symlink() and _file_digest(loose) == expected else None


def verify_source_sha256(
    drive_root: Any, task_id: str, rel_path: Any, expected_sha: str, expected_size: int, *, container_path: Any = None,
) -> bool:
    """Streamingly verify ``rel_path`` chunks against ``expected_sha`` and ``expected_size``; its loose file
    (``_verified_loose``) verifies too."""
    if _verified_loose(drive_root, task_id, rel_path, expected_sha, expected_size, container_path) is not None:
        return True
    with _ro_conn(drive_root, task_id, container_path, rel_path, txn=True) as (conn, _db, norm_rel):
        if conn is None or (snap := _read_snapshot_chunks(conn, norm_rel, include_retired=False)) is None:
            return False
        if snap[0] != int(expected_size) or snap[1] != str(expected_sha):
            return False
        for _ in snap[2]:
            pass
        return True


def get_verified_bytes(
    drive_root: Any, task_id: str, rel_path: Any, expected_sha: str, expected_size: int, *, container_path: Any = None,
) -> bytes:
    """A small document's bytes from the place ``verify_source_sha256`` accepts them in; ``ValueError`` for any other."""
    loose = _verified_loose(drive_root, task_id, rel_path, expected_sha, expected_size, container_path)
    raw = loose.read_bytes() if loose else get_source_bytes(drive_root, task_id, rel_path, container_path=container_path)
    if raw is None or (hashlib.sha256(raw).hexdigest(), len(raw)) != (str(expected_sha), int(expected_size)):
        raise ValueError(f"source {rel_path} does not hold its expected bytes")
    return raw


def get_source_bytes(
    drive_root: Any, task_id: str, rel_path: Any, *, include_retired: bool = False, container_path: Any = None,
    max_bytes: Optional[int] = None, lock_timeout_sec: float = 30.0,
) -> Optional[bytes]:
    """Read complete verified bytes for ``rel_path`` in a single snapshot transaction, or None if absent."""
    with _ro_conn(drive_root, task_id, container_path, rel_path, txn=True, timeout_sec=lock_timeout_sec) as (conn, _db, norm_rel):
        if conn is None or (snap := _read_snapshot_chunks(conn, norm_rel, include_retired=include_retired)) is None:
            return None
        return _snapshot_bytes(snap, norm_rel, max_bytes=max_bytes)


def _snapshot_bytes(snap: Tuple[int, str, Iterator[bytes]], norm_rel: str, *, max_bytes: Optional[int] = None) -> bytes:
    """The verified bytes of one ``_read_snapshot_chunks`` result; ``SourceSizeExceeded`` past ``max_bytes``."""
    if max_bytes is not None and snap[0] > max_bytes:
        raise SourceSizeExceeded(f"{norm_rel}: {snap[0]} > {max_bytes}")
    buf = bytearray()
    for chunk in snap[2]:
        if max_bytes is not None and len(buf) + len(chunk) > max_bytes:
            raise SourceSizeExceeded(f"{norm_rel}: > {max_bytes}")
        buf.extend(chunk)
    return bytes(buf)


def retire_source(drive_root: Any, task_id: str, rel_path: Any, *, reason: str, note: str = "", container_path: Any = None) -> bool:
    """Logically retire ``rel_path``, free unreferenced chunks, and give their pages back to the file system
    (``PRAGMA incremental_vacuum``: every free page, best effort; a refused vacuum leaves them for the next retire)."""
    norm_rel, db_path = _normalize_rel_path(rel_path), _resolve_db_path(drive_root, task_id, container_path)
    with _writer_lock(db_path) as deadline:
        if deadline is None:
            return False
        conn = _connect(db_path, create=False, drive_root=drive_root, deadline=deadline)
        if conn is None:
            return False
        with contextlib.closing(conn):
            with _rollback_on_error(conn):
                row = conn.execute("SELECT retired_at FROM source WHERE rel_path = ?", (norm_rel,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return False
                if row["retired_at"] is None:
                    conn.execute("UPDATE source SET retired_at = ?, retired_reason = ?, retired_note = ? WHERE rel_path = ?",
                                 (_utc_now_iso(), str(reason), str(note), norm_rel))
                    conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
                    _delete_orphan_pieces(conn)
                else:
                    conn.execute("ROLLBACK")
            with contextlib.suppress(sqlite3.Error):
                conn.executescript("PRAGMA incremental_vacuum;")
            return True


def has_source_container(task_dir: Any) -> bool:
    """Return True if ``task_dir`` contains a live ``source_handles/sources.sqlite`` container."""
    return (pathlib.Path(task_dir) / "source_handles" / SOURCE_CONTAINER_NAME).is_file()
