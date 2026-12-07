"""Per-task chunked SQLite container (``sources.sqlite``) for deduplicated evidence storage."""

from __future__ import annotations

import contextlib, errno, hashlib, os, pathlib, sqlite3, stat, threading, time, uuid, weakref, zlib
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros.task_results import validate_task_id
from ouroboros.utils import assert_test_data_path, fsync_folder, read_json_dict, update_json_locked

SOURCE_CONTAINER_NAME = "sources.sqlite"
SOURCE_CONTAINER_FILES = frozenset({
    SOURCE_CONTAINER_NAME, f"{SOURCE_CONTAINER_NAME}-wal", f"{SOURCE_CONTAINER_NAME}-shm",
    f"{SOURCE_CONTAINER_NAME}-journal", f"{SOURCE_CONTAINER_NAME}.lock",
})
WRITE_AMP_RELPATH = pathlib.PurePosixPath("state/storage_write_amp.json")
SCHEMA_VERSION = 1
_CONTAINER_APP_ID = 0x4F555453  # 'OUTS'
CHECKPOINT_CATEGORY = "context_checkpoints"
MIN_CHUNK_BYTES = 16384
MAX_CHUNK_BYTES = 131072
ANCHOR_MASK = 255
ZLIB_LEVEL = 1
_BUSY_TIMEOUT_MS = 30000
_FILE_READ_BLOCK = MAX_CHUNK_BYTES


class SourceContainerError(ValueError):
    """Raised when an existing SQLite file is not a valid Ouroboros source container."""

class SourceContainerBusy(SourceContainerError):
    """Raised when WAL conversion or container validation encounters active contention."""

class SourceContainerUnreadable(SourceContainerError):
    """Raised when a read-only container requires WAL sealing that this runtime cannot perform."""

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
_DB_LOCKS: "weakref.WeakValueDictionary[str, _LockBox]" = weakref.WeakValueDictionary()

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS source (rel_path TEXT PRIMARY KEY, category TEXT NOT NULL, source_id TEXT NOT NULL,"
    " sha256 TEXT NOT NULL, size INTEGER NOT NULL, stored_at TEXT NOT NULL, retired_at TEXT, retired_reason TEXT, retired_note TEXT);"
    "CREATE TABLE IF NOT EXISTS piece (sha256 TEXT PRIMARY KEY, raw_size INTEGER NOT NULL, codec TEXT NOT NULL, payload BLOB NOT NULL);"
    "CREATE TABLE IF NOT EXISTS span (rel_path TEXT NOT NULL, seq INTEGER NOT NULL, piece_sha TEXT NOT NULL, PRIMARY KEY(rel_path, seq)) WITHOUT ROWID;"
    "CREATE INDEX IF NOT EXISTS idx_span_piece ON span(piece_sha);"
)


@contextlib.contextmanager
def _rollback_on_error(conn: sqlite3.Connection) -> Iterator[None]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        if conn.in_transaction:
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


def _infer_drive_root(target: pathlib.Path, anchor: Any = None) -> Optional[pathlib.Path]:
    abs_t = pathlib.Path(os.path.abspath(os.fspath(target)))
    if anchor is not None:
        abs_a = pathlib.Path(os.path.abspath(os.fspath(anchor)))
        if abs_t == abs_a or abs_t.is_relative_to(abs_a):
            return abs_a
    idx = next((i for i in range(len(abs_t.parts) - 2, -1, -1) if abs_t.parts[i : i + 2] == ("task_results", "artifacts")), None)
    return pathlib.Path(*abs_t.parts[:idx]) if idx is not None else None


def _check_ancestors_no_symlink(target: pathlib.Path, *, anchor: Any = None) -> Optional[pathlib.Path]:
    stop = _infer_drive_root(target, anchor)
    if stop is None:
        return None
    cur = pathlib.Path(os.path.abspath(os.fspath(target)))
    while cur != stop and cur.parent != cur:
        if _is_link_or_junction(cur):
            raise ValueError(f"source container ancestor may not be a symlink: {cur}")
        cur = cur.parent
    return stop


def _mkdir_and_sync_ancestors(target: pathlib.Path, *, anchor: Any = None) -> None:
    assert_test_data_path(target)
    stop = _check_ancestors_no_symlink(target, anchor=anchor)
    cur = pathlib.Path(os.path.abspath(os.fspath(target)))
    chain: List[pathlib.Path] = []
    while cur.parent != cur and (not os.path.lexists(cur) or (stop is not None and cur != stop and cur.is_relative_to(stop))):
        chain.append(cur)
        cur = cur.parent
    if _is_link_or_junction(cur) and (stop is None or (cur != stop and not stop.is_relative_to(cur))):
        raise ValueError(f"source container ancestor may not be a symlink: {cur}")
    if stop is None and not chain and cur.parent != cur:
        chain.append(cur)
    for folder in reversed(chain):
        try:
            folder.mkdir(exist_ok=False)
        except FileExistsError:
            if _is_link_or_junction(folder) and (stop is None or (folder != stop and not stop.is_relative_to(folder))):
                raise ValueError(f"source container ancestor may not be a symlink: {folder}")
        fsync_folder(folder.parent)


@contextlib.contextmanager
def _container_lock(db_path: pathlib.Path, *, create_parent: bool = False, timeout_sec: float = 30.0, anchor: Any = None) -> Iterator[bool]:
    """Serialize container lifecycle across threads AND processes without leaking lazy directories."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.task_custody import holds_task_custody_lock, task_custody_lock

    lock_path = db_path.with_name(f"{db_path.name}.lock")
    _check_ancestors_no_symlink(db_path.parent, anchor=anchor)
    custody = _child_drive_target(db_path)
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
                    if create_parent:
                        if not db_path.parent.is_dir():
                            from ouroboros.task_custody import fence_publication
                            fence_publication()
                        _mkdir_and_sync_ancestors(db_path.parent, anchor=anchor)
                    if db_path.parent.is_dir() and not os.access(db_path.parent, os.W_OK | os.X_OK):
                        raise PermissionError(errno.EACCES, f"source container directory not writable: {db_path.parent}")
                    held: Dict[str, Any] = {}
                    fd = acquire_exclusive_file_lock(
                        lock_path, timeout_sec=max(0.0, deadline - time.monotonic()), stale_sec=120.0,
                        poll_sec=0.01, owner_aware_stale=True, outcome=held,
                    )
                    if fd is None:
                        code, reason = held.get("errno"), held.get("reason") or "unknown"
                        cls, msg = (ContainerLockBusy if reason == "contention" else OSError), f"source container lock unavailable ({reason})"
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


def _resolve_db_path(drive_root: Any, task_id: str, container_path: Any = None) -> pathlib.Path:
    return pathlib.Path(container_path) if container_path is not None else container_path_for_task(drive_root, task_id)


def _storage_tier(db_path: pathlib.Path, drive_root: Any = None) -> str:
    try:
        from ouroboros import evidence_packs, store
        eff = pathlib.Path(drive_root) if drive_root else _infer_drive_root(db_path)
        return evidence_packs.index_tier(eff) if eff else store.TIER_ENFORCED
    except Exception:
        return "enforced"


def _desired_journal_mode(db_path: pathlib.Path, drive_root: Any = None, tier: Optional[str] = None) -> str:
    """Use WAL only when core store certifies this runtime + filesystem for safe WAL, else DELETE."""
    try:
        from ouroboros import store
        return "WAL" if store._journal_mode(db_path, tier or _storage_tier(db_path, drive_root)) == "WAL" else "DELETE"
    except Exception:
        return "DELETE"


def _verify_container_identity(conn: sqlite3.Connection, db_path: pathlib.Path) -> None:
    app_id = conn.execute("PRAGMA application_id").fetchone()
    if not app_id or int(app_id[0]) != _CONTAINER_APP_ID:
        raise SourceContainerError(f"not an Ouroboros source container: {db_path}")
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if not ({"meta", "source", "piece", "span"} <= tables):
        raise SourceContainerError(f"incomplete Ouroboros source container schema: {db_path}")
    ver = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    if ver is None or str(ver[0]).strip() != str(SCHEMA_VERSION):
        got = ver[0] if ver is not None else None
        raise SourceContainerError(f"unsupported schema_version {got!r} in Ouroboros source container: {db_path}")


def _enforce_delete_journal(conn: sqlite3.Connection, db_path: pathlib.Path, *, error_cls: Any = SourceContainerError) -> None:
    from ouroboros import store
    busy_cls = SourceContainerBusy if error_cls is SourceContainerError else error_cls
    prev_busy = conn.execute("PRAGMA busy_timeout").fetchone()
    conn.execute("PRAGMA busy_timeout = 0")
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()
        if mode and str(mode[0]).lower() == "wal":
            ckpt = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if ckpt and int(ckpt[0]) != 0:
                raise busy_cls(f"database is locked: source container WAL checkpoint busy: {db_path}")
        actual = conn.execute("PRAGMA journal_mode = DELETE").fetchone()
        if not actual or str(actual[0]).lower() != "delete":
            got = actual[0] if actual else None
            cls = busy_cls if str(got or "").lower() == "wal" else error_cls
            raise cls(f"database is locked: source container WAL journal remained {got!r}: {db_path}"
                      if cls is busy_cls else f"source container journal remained {got!r} instead of DELETE: {db_path}")
    except sqlite3.OperationalError as exc:
        cls = busy_cls if store.busy(exc) else error_cls
        raise cls(f"source container WAL conversion failed ({exc}): {db_path}") from exc
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.execute(f"PRAGMA busy_timeout = {int(prev_busy[0]) if prev_busy else _BUSY_TIMEOUT_MS}")


def _remaining_timeout(deadline: Optional[float]) -> float:
    return 30.0 if deadline is None else max(0.0, deadline - time.monotonic())


def _configure_conn(conn: sqlite3.Connection, *, readonly: bool = False, tier: Optional[str] = None, timeout_sec: float = 30.0) -> sqlite3.Connection:
    from ouroboros import store
    busy_ms = 0 if tier == store.TIER_NAME else max(0, int(round(max(0.0, float(timeout_sec)) * 1000)))
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {busy_ms}")
    conn.execute("PRAGMA foreign_keys = ON")
    if not readonly:
        conn.execute("PRAGMA synchronous = FULL")
    return conn


def _open_sqlite(target: str, db_path: pathlib.Path, *, uri: bool = False, tier: Optional[str] = None, timeout_sec: float = 30.0) -> sqlite3.Connection:
    from ouroboros import store
    if tier == store.TIER_NAME:
        vfs = "win32-none" if os.name == "nt" else "unix-none"
        open_target = f"{target}&vfs={vfs}" if uri else f"{pathlib.Path(os.path.abspath(target)).as_uri()}?mode=rwc&vfs={vfs}"
        return store.counted_connect(open_target, db_path, uri=True, timeout=0.0, isolation_level=None)
    return store.counted_connect(target, db_path, uri=uri, timeout=max(0.0, float(timeout_sec)), isolation_level=None)


def _open_configured(target: str, db_path: pathlib.Path, *, uri: bool = False, readonly: bool = False, tier: Optional[str] = None, timeout_sec: float = 30.0) -> sqlite3.Connection:
    conn = _open_sqlite(target, db_path, uri=uri, tier=tier, timeout_sec=timeout_sec)
    try:
        return _configure_conn(conn, readonly=readonly, tier=tier, timeout_sec=timeout_sec)
    except BaseException:
        with contextlib.suppress(sqlite3.Error):
            conn.close()
        raise


def _init_container_schema(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
    with _rollback_on_error(conn):
        conn.execute(f"PRAGMA application_id = {_CONTAINER_APP_ID}")
        for stmt in filter(None, (s.strip() for s in _SCHEMA_SQL.split(";"))):
            conn.execute(stmt)
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))


def _unlink_partial_container(db_path: pathlib.Path, *, sidecars_only: bool = False) -> None:
    for p in (*(() if sidecars_only else (db_path,)), *(pathlib.Path(f"{db_path}{s}") for s in ("-wal", "-shm", "-journal"))):
        with contextlib.suppress(OSError):
            os.unlink(p)


def _file_uri(db_path: pathlib.Path, mode: str) -> str:
    return f"{pathlib.Path(os.path.abspath(str(db_path))).as_uri()}?mode={mode}"


def _open_verified_rw(
    db_path: pathlib.Path, *, tier: str, desired: str, create: bool, deadline: Optional[float] = None,
) -> Optional[sqlite3.Connection]:
    try:
        conn = _open_configured(_file_uri(db_path, "rw"), db_path, uri=True, readonly=False, tier=tier, timeout_sec=_remaining_timeout(deadline))
    except sqlite3.OperationalError:
        if not create and not os.path.lexists(db_path):
            return None
        raise
    try:
        _verify_container_identity(conn, db_path)
        if desired == "DELETE":
            _enforce_delete_journal(conn, db_path)
        elif create:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("PRAGMA journal_mode = WAL")
        return conn
    except Exception:
        conn.close()
        raise


def _open_ro_db(
    db_path: pathlib.Path, *, tier: str, desired: str, drive_root: Any, deadline: Optional[float] = None,
) -> Optional[sqlite3.Connection]:
    from ouroboros import store
    has_wal = store.wal_file(db_path) or os.path.lexists(f"{db_path}-wal")
    can_write = os.access(db_path.parent, os.W_OK | os.X_OK) and os.access(db_path, os.W_OK)
    if desired == "DELETE" and has_wal:
        if not can_write:
            raise SourceContainerUnreadable(f"WAL source container requires sealing on DELETE-only runtime: {db_path}")
        return _open_verified_rw(db_path, tier=tier, desired=desired, create=False, deadline=deadline)
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_configured(_file_uri(db_path, "ro"), db_path, uri=True, readonly=True, tier=tier, timeout_sec=_remaining_timeout(deadline))
        _verify_container_identity(conn, db_path)
        return conn
    except sqlite3.OperationalError as exc:
        if conn is not None:
            conn.close()
        if not os.path.lexists(db_path):
            return None
        if not can_write or store.busy(exc) or (deadline is not None and time.monotonic() >= deadline):
            raise
        return _open_verified_rw(db_path, tier=tier, desired=desired, create=False, deadline=deadline)
    except Exception:
        if conn is not None:
            conn.close()
        raise


def _connect(
    db_path: pathlib.Path, *, create: bool, readonly: bool = False, drive_root: Any = None, deadline: Optional[float] = None,
) -> Optional[sqlite3.Connection]:
    """Open ``db_path``; return None when absent (or 0-byte) and ``create`` is False."""
    _check_ancestors_no_symlink(db_path.parent, anchor=drive_root)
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
    tier = _storage_tier(db_path, drive_root)
    desired = _desired_journal_mode(db_path, drive_root, tier)
    if create:
        assert_test_data_path(db_path)
        _mkdir_and_sync_ancestors(db_path.parent, anchor=drive_root)
        if not (db_path.is_file() and db_path.stat().st_size > 0):
            tmp = db_path.with_name(f".{db_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}")
            tmp_conn = _open_configured(str(tmp), tmp, readonly=False, tier=tier, timeout_sec=_remaining_timeout(deadline))
            try:
                _init_container_schema(tmp_conn)
                tmp_conn.close()
                _unlink_partial_container(tmp, sidecars_only=True)
                os.replace(tmp, db_path)
            except Exception:
                with contextlib.suppress(sqlite3.Error):
                    tmp_conn.close()
                _unlink_partial_container(tmp)
                raise
            fsync_folder(db_path.parent)
        return _open_verified_rw(db_path, tier=tier, desired=desired, create=True, deadline=deadline)
    if readonly:
        return _open_ro_db(db_path, tier=tier, desired=desired, drive_root=drive_root, deadline=deadline)
    return _open_verified_rw(db_path, tier=tier, desired=desired, create=False, deadline=deadline)


def _find_anchor(haystack: Any, mv: memoryview, scan: int, limit: int) -> int:
    while scan < limit:
        idx = haystack.find(b",", scan, limit)
        if idx == -1:
            return limit
        if idx >= 31 and (zlib.crc32(mv[idx - 31 : idx + 1]) & ANCHOR_MASK) == 0:
            return idx + 1
        scan = idx + 1
    return limit


def _chunk_bytes(data: bytes) -> Iterator[bytes]:
    """C-stdlib Anchor-CDC splitting on ``b','`` with 32-byte rolling CRC32 window."""
    length = len(data)
    if length == 0:
        return
    mv = memoryview(data)
    pos = 0
    while pos < length:
        if length - pos <= MIN_CHUNK_BYTES:
            yield bytes(mv[pos:length])
            break
        cut = _find_anchor(data, mv, pos + MIN_CHUNK_BYTES, min(pos + MAX_CHUNK_BYTES, length))
        yield bytes(mv[pos:cut])
        pos = cut


def _iter_file_chunks(file_path: pathlib.Path) -> Iterator[bytes]:
    """Stream Anchor-CDC chunks from ``file_path`` with bounded memory matching ``_chunk_bytes``."""
    buf = bytearray()
    eof = False
    with open(file_path, "rb") as stream:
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


def record_write_amp(
    drive_root: Any, *, logical_bytes: int, stored_bytes: int, category: str, writes: int = 1,
) -> Dict[str, Any]:
    """Record logical vs newly stored compressed piece payload bytes in ``state/storage_write_amp.json``."""
    path = pathlib.Path(drive_root) / WRITE_AMP_RELPATH
    assert_test_data_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    inc = max(1, int(writes))

    def _update(current: Any) -> Dict[str, Any]:
        doc = dict(current) if isinstance(current, dict) else {}
        logical = int(doc.get("logical_bytes") or 0) + max(0, int(logical_bytes))
        stored = int(doc.get("stored_bytes") or 0) + max(0, int(stored_bytes))
        cats = dict(doc.get("by_category") or {}) if isinstance(doc.get("by_category"), dict) else {}
        ce = cats.get(category) if isinstance(cats.get(category), dict) else {}
        cats[str(category)] = {k: int(ce.get(k) or 0) + v for k, v in (("logical_bytes", max(0, int(logical_bytes))), ("stored_bytes", max(0, int(stored_bytes))), ("writes", inc))}
        return {"schema": 1, "logical_bytes": logical, "stored_bytes": stored, "ratio": round(stored / logical, 4) if logical > 0 else 0.0,
                "writes": int(doc.get("writes") or 0) + inc, "by_category": cats, "updated_at": _utc_now_iso()}

    return update_json_locked(path, _update)


def read_write_amp(drive_root: Any) -> Optional[Dict[str, Any]]:
    """Read persisted write-amplification summary without creating state files."""
    path = pathlib.Path(drive_root) / WRITE_AMP_RELPATH if drive_root else None
    data = read_json_dict(path) if (path and path.is_file()) else None
    if not isinstance(data, dict) or not data.get("writes"):
        return None
    return {"logical_bytes": int(data.get("logical_bytes") or 0), "stored_bytes": int(data.get("stored_bytes") or 0),
            "ratio": float(data.get("ratio") or 0.0), "writes": int(data.get("writes") or 0), "updated_at": str(data.get("updated_at") or "")}


def _store_chunk_iter(conn: sqlite3.Connection, norm_rel: str, chunks: Iterable[bytes], *, digest: str, size: int, category: str, source_id: str, now: str) -> Tuple[int, bool]:
    stored_delta, repaired = 0, False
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
            if cur.rowcount:
                stored_delta += len(payload)
            else:
                prev = conn.execute("SELECT codec, payload FROM piece WHERE sha256 = ?", (c_sha,)).fetchone()
                try:
                    if prev is None:
                        raise ValueError("missing piece")
                    _decompress_piece(prev["codec"], prev["payload"], c_sha)
                except (ValueError, zlib.error):
                    conn.execute("INSERT OR REPLACE INTO piece(sha256, raw_size, codec, payload) VALUES (?, ?, ?, ?)", (c_sha, len(chunk), codec, payload))
                    stored_delta += len(payload)
                    repaired = True
            conn.execute("INSERT INTO span(rel_path, seq, piece_sha) VALUES (?, ?, ?)", (norm_rel, seq, c_sha))
            hasher.update(chunk)
            seen_size += len(chunk)
    finally:
        close_it = getattr(it, "close", None)
        if close_it is not None:
            close_it()
    if seen_size != size or hasher.hexdigest() != digest:
        raise ValueError(f"source bytes changed during write for {norm_rel}")
    conn.execute(
        "INSERT INTO source(rel_path, category, source_id, sha256, size, stored_at, retired_at, retired_reason, retired_note) "
        "VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL) ON CONFLICT(rel_path) DO UPDATE SET category=excluded.category, "
        "source_id=excluded.source_id, sha256=excluded.sha256, size=excluded.size, stored_at=excluded.stored_at, "
        "retired_at=NULL, retired_reason=NULL, retired_note=NULL", (norm_rel, str(category), str(source_id), digest, size, now))
    conn.execute("DELETE FROM meta WHERE key = 'unlink_pending'")
    return stored_delta, repaired


def _put_with_chunks(
    drive_root: Any, task_id: str, norm_rel: str, chunks_factory: Any, *,
    digest: str, size: int, category: str, source_id: str,
    container_path: Any = None, record_amp: bool = True, verify_existing: bool = False,
    preserve_retired: bool = False, conflict_on_diff: bool = False,
) -> Dict[str, Any]:
    from ouroboros.task_custody import fence_publication
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    assert_test_data_path(db_path)
    now = _utc_now_iso()
    stored_delta = 0
    with _container_lock(db_path, create_parent=True, anchor=drive_root):
        fence_publication()
        with contextlib.closing(_connect(db_path, create=True, drive_root=drive_root)) as conn:
            assert conn is not None
            with _rollback_on_error(conn):
                existing = conn.execute("SELECT sha256, size, retired_at FROM source WHERE rel_path = ?", (norm_rel,)).fetchone()
                if existing is not None:
                    same_payload = existing["sha256"] == digest and int(existing["size"]) == size
                    is_retired = existing["retired_at"] is not None
                    if is_retired and preserve_retired and same_payload:
                        conn.execute("ROLLBACK")
                        return {"path": norm_rel, "category": str(category), "source_id": str(source_id),
                                "sha256": digest, "size": size, "stored_delta": 0, "container": str(db_path), "preserved_retired": True}
                    if conflict_on_diff and (not same_payload or (is_retired and not preserve_retired)):
                        raise SourcePathConflict(f"conflicting source already exists at {norm_rel}")
                reuse = bool(existing and existing["sha256"] == digest and int(existing["size"]) == size and existing["retired_at"] is None)
                broken_existing = False
                if reuse and verify_existing:
                    try:
                        for _ in _iter_snapshot_chunks(conn, norm_rel, digest, size):
                            pass
                    except ValueError:
                        reuse, broken_existing = False, True
                if reuse:
                    conn.execute("ROLLBACK")
                else:
                    fence_publication()
                    stored_delta, repaired = _store_chunk_iter(conn, norm_rel, chunks_factory(), digest=digest, size=size, category=category, source_id=source_id, now=now)
                    if repaired or broken_existing:
                        for _ in _iter_snapshot_chunks(conn, norm_rel, digest, size):
                            pass
                    if existing:
                        _delete_orphan_pieces(conn)
                    fence_publication()
        if record_amp and drive_root is not None:
            fence_publication()
            with contextlib.suppress(OSError, ValueError):
                record_write_amp(drive_root, logical_bytes=size, stored_bytes=stored_delta, category=category)
    return {"path": norm_rel, "category": str(category), "source_id": str(source_id), "sha256": digest, "size": size, "stored_delta": stored_delta, "container": str(db_path)}


def put_source(
    drive_root: Any, task_id: str, rel_path: Any, data: bytes, *, category: str,
    source_id: str, container_path: Any = None, record_amp: bool = True, verify_existing: bool = False,
) -> Dict[str, Any]:
    """Store ``data`` inside ``sources.sqlite`` with chunk-level deduplication."""
    norm_rel, raw_bytes = _normalize_rel_path(rel_path), bytes(data)
    return _put_with_chunks(drive_root, task_id, norm_rel, lambda: _chunk_bytes(raw_bytes), digest=hashlib.sha256(raw_bytes).hexdigest(), size=len(raw_bytes),
                            category=category, source_id=source_id, container_path=container_path, record_amp=record_amp, verify_existing=verify_existing)


def put_source_file(
    drive_root: Any, task_id: str, rel_path: Any, file_path: pathlib.Path, *, category: str,
    source_id: str, container_path: Any = None, record_amp: bool = True, verify_existing: bool = False,
) -> Dict[str, Any]:
    """Stream ``file_path`` into ``sources.sqlite`` in bounded memory."""
    norm_rel, src, hasher, size = _normalize_rel_path(rel_path), pathlib.Path(file_path), hashlib.sha256(), 0
    with open(src, "rb") as stream:
        while block := stream.read(1 << 20):
            hasher.update(block)
            size += len(block)
    return _put_with_chunks(drive_root, task_id, norm_rel, lambda: _iter_file_chunks(src), digest=hasher.hexdigest(), size=size,
                            category=category, source_id=source_id, container_path=container_path, record_amp=record_amp, verify_existing=verify_existing)


def _row_to_info(row: sqlite3.Row, db_path: pathlib.Path) -> Dict[str, Any]:
    return {"path": row["rel_path"], "category": row["category"], "source_id": row["source_id"], "sha256": row["sha256"],
            "size": int(row["size"]), "stored_at": row["stored_at"], "retired_at": row["retired_at"],
            "retired_reason": row["retired_reason"], "retired_note": row["retired_note"], "container": str(db_path)}


@contextlib.contextmanager
def _ro_conn(
    drive_root: Any, task_id: str, container_path: Any = None, rel_path: Any = None,
    *, txn: bool = False, timeout_sec: float = 30.0,
) -> Iterator[Tuple[Optional[sqlite3.Connection], pathlib.Path, str]]:
    from ouroboros import store
    norm_rel = _normalize_rel_path(rel_path) if rel_path is not None else ""
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    _check_ancestors_no_symlink(db_path.parent, anchor=drive_root)
    if _is_link_or_junction(db_path):
        raise ValueError(f"source container may not be a symlink: {db_path}")
    if not os.path.lexists(db_path):
        yield None, db_path, norm_rel
        return
    tier = _storage_tier(db_path, drive_root)
    desired = _desired_journal_mode(db_path, drive_root, tier)
    has_wal = store.wal_file(db_path) or os.path.lexists(f"{db_path}-wal")
    need_wal_seal_lock = desired == "DELETE" and has_wal and os.access(db_path.parent, os.W_OK | os.X_OK)
    need_proc_lock = tier == store.TIER_NAME or need_wal_seal_lock
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    lock_cm = _container_lock(db_path, create_parent=False, timeout_sec=_remaining_timeout(deadline), anchor=drive_root)
    with (lock_cm if need_proc_lock else contextlib.nullcontext(True)) as locked:
        if need_proc_lock and not locked:
            yield None, db_path, norm_rel
            return
        with _db_lock(db_path, timeout_sec=_remaining_timeout(deadline)):
            conn = _connect(db_path, create=False, readonly=True, drive_root=drive_root, deadline=deadline)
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


def get_source_info(drive_root: Any, task_id: str, rel_path: Any, *, include_retired: bool = False, container_path: Any = None) -> Optional[Dict[str, Any]]:
    """Return metadata for ``rel_path`` in ``sources.sqlite``, or None if absent."""
    with _ro_conn(drive_root, task_id, container_path, rel_path) as (conn, db_path, norm_rel):
        if conn is None:
            return None
        clause = "" if include_retired else " AND retired_at IS NULL"
        row = conn.execute(f"SELECT * FROM source WHERE rel_path = ?{clause}", (norm_rel,)).fetchone()
        return _row_to_info(row, db_path) if row else None


def list_sources(drive_root: Any, task_id: str, *, category: Optional[str] = None, include_retired: bool = False, container_path: Any = None, lock_timeout_sec: float = 30.0) -> List[Dict[str, Any]]:
    """List source entries stored in ``sources.sqlite`` (returns ``[]`` if DB absent)."""
    with _ro_conn(drive_root, task_id, container_path, timeout_sec=lock_timeout_sec) as (conn, db_path, _):
        if conn is None:
            return []
        wheres = ([] if include_retired else ["retired_at IS NULL"]) + (["category = ?"] if category is not None else [])
        params: List[Any] = [str(category)] if category is not None else []
        where_sql = f"WHERE {' AND '.join(wheres)}" if wheres else ""
        return [_row_to_info(r, db_path) for r in conn.execute(f"SELECT * FROM source {where_sql} ORDER BY rel_path", params).fetchall()]


def _iter_snapshot_chunks(
    conn: sqlite3.Connection, norm_rel: str, expected_sha: str, expected_size: int,
) -> Iterator[bytes]:
    cur = conn.execute(
        "SELECT s.piece_sha, p.codec, p.payload FROM span s LEFT JOIN piece p ON p.sha256 = s.piece_sha WHERE s.rel_path = ? ORDER BY s.seq ASC",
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
        raise ValueError(f"source {norm_rel} failed sha256 verification: size {total}/{expected_size}, sha {hasher.hexdigest()}/{expected_sha}")


def _read_snapshot_chunks(
    conn: sqlite3.Connection, norm_rel: str, *, include_retired: bool,
) -> Optional[Tuple[int, str, Iterator[bytes]]]:
    clause = "" if include_retired else " AND retired_at IS NULL"
    meta = conn.execute(f"SELECT sha256, size FROM source WHERE rel_path = ?{clause}", (norm_rel,)).fetchone()
    if meta is None:
        return None
    expected_sha, expected_size = str(meta["sha256"]), int(meta["size"])
    return expected_size, expected_sha, _iter_snapshot_chunks(conn, norm_rel, expected_sha, expected_size)


def iter_source_chunks(drive_root: Any, task_id: str, rel_path: Any, *, include_retired: bool = False, container_path: Any = None) -> Iterator[bytes]:
    """Stream chunks of ``rel_path`` in one snapshot transaction and verify piece + whole SHA-256."""
    with _ro_conn(drive_root, task_id, container_path, rel_path, txn=True) as (conn, _db, norm_rel):
        if conn is not None and (snap := _read_snapshot_chunks(conn, norm_rel, include_retired=include_retired)) is not None:
            yield from snap[2]


def verify_source_sha256(drive_root: Any, task_id: str, rel_path: Any, expected_sha: str, expected_size: int, *, container_path: Any = None) -> bool:
    """Streamingly verify ``rel_path`` chunks against ``expected_sha`` and ``expected_size``."""
    with _ro_conn(drive_root, task_id, container_path, rel_path, txn=True) as (conn, _db, norm_rel):
        if conn is None or (snap := _read_snapshot_chunks(conn, norm_rel, include_retired=False)) is None:
            return False
        if snap[0] != int(expected_size) or snap[1] != str(expected_sha):
            return False
        for _ in snap[2]:
            pass
        return True


def _vacuum_container(conn: sqlite3.Connection, *, max_pages: int = 4096) -> bool:
    conn.executescript(f"PRAGMA incremental_vacuum({max(1, int(max_pages))});")
    rem = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
    mode = conn.execute("PRAGMA journal_mode").fetchone()
    is_wal = bool(mode and str(mode[0]).lower() == "wal")
    if is_wal:
        with contextlib.suppress(sqlite3.Error):
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    had = conn.execute("SELECT 1 FROM meta WHERE key = 'vacuum_pending' AND value = '1'").fetchone() is not None
    if (rem > 0) != had:
        with _rollback_on_error(conn):
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('vacuum_pending', '1')" if rem > 0 else "DELETE FROM meta WHERE key = 'vacuum_pending'")
        if is_wal:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return rem == 0


def get_source_bytes(drive_root: Any, task_id: str, rel_path: Any, *, include_retired: bool = False, container_path: Any = None, max_bytes: Optional[int] = None, lock_timeout_sec: float = 30.0) -> Optional[bytes]:
    """Read complete verified bytes for ``rel_path`` in a single snapshot transaction, or None if absent."""
    with _ro_conn(drive_root, task_id, container_path, rel_path, txn=True, timeout_sec=lock_timeout_sec) as (conn, _db, norm_rel):
        if conn is None or (snap := _read_snapshot_chunks(conn, norm_rel, include_retired=include_retired)) is None:
            return None
        if max_bytes is not None and snap[0] > max_bytes:
            raise SourceSizeExceeded(f"{norm_rel}: {snap[0]} > {max_bytes}")
        buf = bytearray()
        for chunk in snap[2]:
            if max_bytes is not None and len(buf) + len(chunk) > max_bytes:
                raise SourceSizeExceeded(f"{norm_rel}: > {max_bytes}")
            buf.extend(chunk)
        return bytes(buf)


def retire_source(drive_root: Any, task_id: str, rel_path: Any, *, reason: str, note: str = "", container_path: Any = None) -> bool:
    """Logically retire ``rel_path``, free unreferenced chunks, and incrementally vacuum."""
    norm_rel, db_path = _normalize_rel_path(rel_path), _resolve_db_path(drive_root, task_id, container_path)
    assert_test_data_path(db_path)
    with _container_lock(db_path, create_parent=False, anchor=drive_root) as locked:
        if not locked:
            return False
        conn = _connect(db_path, create=False, drive_root=drive_root)
        if conn is None:
            return False
        with contextlib.closing(conn):
            with _rollback_on_error(conn):
                row = conn.execute("SELECT retired_at FROM source WHERE rel_path = ?", (norm_rel,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return False
                if row["retired_at"] is None:
                    conn.execute("UPDATE source SET retired_at = ?, retired_reason = ?, retired_note = ? WHERE rel_path = ?", (_utc_now_iso(), str(reason), str(note), norm_rel))
                    conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
                    _delete_orphan_pieces(conn)
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('vacuum_pending', '1')")
                else:
                    conn.execute("ROLLBACK")
            with contextlib.suppress(sqlite3.Error):
                _vacuum_container(conn)
            return True


def _unlink_with_retry(path: pathlib.Path, *, attempts: int = 5) -> bool:
    for attempt in range(attempts):
        try:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)
            return True
        except PermissionError:
            if attempt + 1 >= attempts:
                return False
            time.sleep(0.05 * (attempt + 1))
        except OSError:
            return not path.exists()
    return not path.exists()


def _seal_container_unlocked(target: pathlib.Path, *, strict: bool = False, anchor: Any = None, wal_only: bool = False) -> None:
    from ouroboros import store
    _check_ancestors_no_symlink(target.parent, anchor=anchor)
    if _is_link_or_junction(target):
        raise ValueError(f"source container may not be a symlink: {target}")
    if not target.is_file() or target.stat().st_size == 0 or (wal_only and not (store.wal_file(target) or os.path.lexists(f"{target}-wal"))):
        return
    tier = _storage_tier(target, anchor)
    try:
        with contextlib.closing(_open_configured(_file_uri(target, "rw"), target, uri=True, readonly=False, tier=tier)) as conn:
            _verify_container_identity(conn, target)
            _enforce_delete_journal(conn, target, error_cls=sqlite3.OperationalError)
    except (sqlite3.Error, ValueError):
        if strict:
            raise


def seal_container(db_path: pathlib.Path, *, strict: bool = False, anchor: Any = None, wal_only: bool = False) -> None:
    """Checkpoint WAL (if present) and convert ``db_path`` to standalone DELETE mode."""
    from ouroboros import store
    target = pathlib.Path(db_path)
    _check_ancestors_no_symlink(target.parent, anchor=anchor)
    if _is_link_or_junction(target):
        raise ValueError(f"source container may not be a symlink: {target}")
    if not target.is_file() or (wal_only and not (store.wal_file(target) or os.path.lexists(f"{target}-wal"))):
        return
    assert_test_data_path(target)
    with _container_lock(target, create_parent=False, anchor=anchor) as locked:
        if not locked:
            return
        _seal_container_unlocked(target, strict=strict, anchor=anchor, wal_only=wal_only)


def _unlink_container_unlocked(target: pathlib.Path) -> bool:
    try:
        _seal_container_unlocked(target, strict=True)
    except sqlite3.Error:
        return False
    if target.exists() and not _unlink_with_retry(target):
        return False
    return all(not (p.exists() and not _unlink_with_retry(p)) for p in (pathlib.Path(f"{target}{s}") for s in ("-wal", "-shm", "-journal")))


def unlink_container(db_path: pathlib.Path) -> bool:
    """Seal ``db_path`` and remove container + SQLite journal sidecars (never ``.lock``)."""
    target = pathlib.Path(db_path)
    assert_test_data_path(target)
    with _container_lock(target, create_parent=False) as locked:
        return True if not locked else _unlink_container_unlocked(target)


def retry_unlink_empty_container(db_path: pathlib.Path, *, lock_timeout_sec: float = 1.0) -> Optional[bool]:
    """Retry unlinking an empty ``unlink_pending='1'`` container; ``None`` if active rows arrived."""
    target = pathlib.Path(db_path)
    assert_test_data_path(target)
    with _container_lock(target, create_parent=False, timeout_sec=lock_timeout_sec) as locked:
        if not locked or not target.exists():
            return True
        conn = _connect(target, create=False, readonly=True)
        if conn is None:
            return _unlink_container_unlocked(target)
        with contextlib.closing(conn):
            pend = conn.execute("SELECT value FROM meta WHERE key = 'unlink_pending'").fetchone()
            if conn.execute("SELECT COUNT(*) FROM source WHERE retired_at IS NULL").fetchone()[0] > 0 or not (pend and pend[0] == "1"):
                return None
        return _unlink_container_unlocked(target)


def vacuum_pending_container(db_path: pathlib.Path, *, lock_timeout_sec: float = 1.0, max_pages: int = 4096) -> Optional[bool]:
    """Reclaim remaining free pages in a ``vacuum_pending='1'`` container; ``None`` if none pending."""
    target = pathlib.Path(db_path)
    assert_test_data_path(target)
    with _container_lock(target, create_parent=False, timeout_sec=lock_timeout_sec) as locked:
        if not locked:
            return None
        conn = _connect(target, create=False)
        if conn is None:
            return None
        with contextlib.closing(conn):
            return _vacuum_container(conn, max_pages=max_pages) if (conn.execute("SELECT value FROM meta WHERE key = 'vacuum_pending'").fetchone() or [None])[0] == "1" else None


def delete_source(drive_root: Any, task_id: str, rel_path: Any, *, container_path: Any = None, lock_timeout_sec: float = 30.0) -> bool:
    """Delete one source row, GC orphan pieces, and unlink DB when zero active rows remain."""
    norm_rel, db_path = _normalize_rel_path(rel_path), _resolve_db_path(drive_root, task_id, container_path)
    assert_test_data_path(db_path)
    with _container_lock(db_path, create_parent=False, timeout_sec=lock_timeout_sec, anchor=drive_root) as locked:
        if not locked:
            return False
        conn = _connect(db_path, create=False, drive_root=drive_root)
        if conn is None:
            return False
        empty = False
        with contextlib.closing(conn):
            with _rollback_on_error(conn):
                conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
                if not conn.execute("DELETE FROM source WHERE rel_path = ?", (norm_rel,)).rowcount:
                    conn.execute("ROLLBACK")
                    return False
                _delete_orphan_pieces(conn)
                empty = conn.execute("SELECT COUNT(*) FROM source").fetchone()[0] == 0
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, '1')", ("unlink_pending" if empty else "vacuum_pending",))
            if not empty:
                with contextlib.suppress(sqlite3.Error):
                    _vacuum_container(conn)
        if empty:
            return _unlink_container_unlocked(db_path)
    return True


def has_source_container(task_dir: Any) -> bool:
    """Return True if ``task_dir`` contains a live ``source_handles/sources.sqlite`` container."""
    return (pathlib.Path(task_dir) / "source_handles" / SOURCE_CONTAINER_NAME).is_file()
