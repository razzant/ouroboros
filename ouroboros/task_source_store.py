"""Per-task chunked SQLite container (``sources.sqlite``) for repeatable source blobs.

Stores compressible/incremental source snapshots (starting with ``context_checkpoints``
and Fork 2A ``workspace_residual`` captures) using C-stdlib Anchor-CDC + ``zlib`` level 1
chunks deduplicated within each task's ``sources.sqlite`` database.

Design invariants:
- Lazy creation: readers never create ``sources.sqlite`` when absent.
- ``auto_vacuum = INCREMENTAL`` configured before schema creation so logical
  retirements reclaim physical disk space via ``PRAGMA incremental_vacuum``.
- Cross-platform sealing and Windows-safe unlinking with short retry backoff.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import pathlib
import re
import sqlite3
import threading
import time
import zlib
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros.task_results import validate_task_id
from ouroboros.utils import read_json_dict, update_json_locked, write_bytes_atomic

log = logging.getLogger(__name__)

SOURCE_CONTAINER_NAME = "sources.sqlite"
SOURCE_CONTAINER_FILES = frozenset({
    SOURCE_CONTAINER_NAME,
    f"{SOURCE_CONTAINER_NAME}-wal",
    f"{SOURCE_CONTAINER_NAME}-shm",
    f"{SOURCE_CONTAINER_NAME}-journal",
    f"{SOURCE_CONTAINER_NAME}.lock",
})
WRITE_AMP_RELPATH = pathlib.PurePosixPath("state/storage_write_amp.json")
SCHEMA_VERSION = 1

MIN_CHUNK_BYTES = 16384
MAX_CHUNK_BYTES = 131072
ANCHOR_MASK = 255
ZLIB_LEVEL = 1
_BUSY_TIMEOUT_MS = 30000
_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: Dict[str, threading.RLock] = {}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source (
    rel_path TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    source_id TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size INTEGER NOT NULL,
    stored_at TEXT NOT NULL,
    retired_at TEXT,
    retired_reason TEXT,
    retired_note TEXT
);
CREATE TABLE IF NOT EXISTS piece (
    sha256 TEXT PRIMARY KEY,
    raw_size INTEGER NOT NULL,
    codec TEXT NOT NULL,
    payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS span (
    rel_path TEXT NOT NULL,
    seq INTEGER NOT NULL,
    piece_sha TEXT NOT NULL,
    PRIMARY KEY(rel_path, seq)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_span_piece ON span(piece_sha);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _db_lock(db_path: pathlib.Path) -> threading.RLock:
    key = os.path.abspath(str(db_path))
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[key] = lock
        return lock


def _normalize_rel_path(rel_path: Any) -> str:
    pure = pathlib.PurePosixPath(str(rel_path or "").replace("\\", "/").lstrip("/"))
    parts = [p for p in pure.parts if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"invalid source relative path: {rel_path!r}")
    return "/".join(parts)


def container_path_for_task(drive_root: Any, task_id: str) -> pathlib.Path:
    """Return ``<drive_root>/task_results/artifacts/<task_id>/sources.sqlite`` without creating it."""
    tid = validate_task_id(task_id)
    return pathlib.Path(drive_root) / "task_results" / "artifacts" / tid / SOURCE_CONTAINER_NAME


def _resolve_db_path(drive_root: Any, task_id: str, container_path: Any = None) -> pathlib.Path:
    if container_path is not None:
        return pathlib.Path(container_path)
    return container_path_for_task(drive_root, task_id)


def _desired_journal_mode(db_path: pathlib.Path, drive_root: Any = None) -> str:
    """Use WAL only when core store certifies this runtime + filesystem for safe WAL, else DELETE."""
    try:
        from ouroboros import evidence_packs, store

        tier = evidence_packs.index_tier(drive_root) if drive_root else store.TIER_ENFORCED
        return "WAL" if store._journal_mode(db_path, tier) == "WAL" else "DELETE"
    except Exception:
        return "DELETE"


def _connect(
    db_path: pathlib.Path, *, create: bool, readonly: bool = False, drive_root: Any = None,
) -> Optional[sqlite3.Connection]:
    """Open ``db_path``; return None when absent and ``create`` is False."""
    if not create and not db_path.is_file():
        return None
    if db_path.is_symlink():
        raise ValueError(f"source container may not be a symlink: {db_path}")
    if create:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    if readonly and db_path.is_file():
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0, isolation_level=None)
    else:
        conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA foreign_keys = ON")
    if create:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='source'").fetchone():
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.executescript(_SCHEMA_SQL)
            conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        with contextlib.suppress(sqlite3.Error):
            conn.execute(f"PRAGMA journal_mode = {_desired_journal_mode(db_path, drive_root)}")
    return conn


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
        scan = pos + MIN_CHUNK_BYTES
        limit = min(pos + MAX_CHUNK_BYTES, length)
        cut = limit
        while scan < limit:
            idx = data.find(b",", scan, limit)
            if idx == -1:
                break
            if idx >= 31 and (zlib.crc32(mv[idx - 31 : idx + 1]) & ANCHOR_MASK) == 0:
                cut = idx + 1
                break
            scan = idx + 1
        yield bytes(mv[pos:cut])
        pos = cut


def _compress_piece(raw: bytes) -> Tuple[str, bytes]:
    compressed = zlib.compress(raw, ZLIB_LEVEL)
    if len(compressed) < len(raw):
        return "zlib", compressed
    return "raw", raw


def _decompress_piece(codec: str, payload: bytes, expected_sha: str) -> bytes:
    if codec == "zlib":
        try:
            raw = zlib.decompress(payload)
        except zlib.error as exc:
            raise ValueError(f"piece decompress error: {exc}") from exc
    elif codec == "raw":
        raw = bytes(payload)
    else:
        raise ValueError(f"unsupported piece codec: {codec!r}")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha:
        raise ValueError(f"piece sha256 mismatch: expected {expected_sha}, got {actual}")
    return raw


def _delete_orphan_pieces(conn: sqlite3.Connection) -> int:
    cur = conn.execute(
        "DELETE FROM piece WHERE NOT EXISTS (SELECT 1 FROM span WHERE span.piece_sha = piece.sha256)"
    )
    return int(cur.rowcount or 0)


def record_write_amp(drive_root: Any, *, logical_bytes: int, stored_bytes: int, category: str) -> Dict[str, Any]:
    """Record logical vs physical container bytes in ``state/storage_write_amp.json``."""
    path = pathlib.Path(drive_root) / WRITE_AMP_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)

    def _update(current: Any) -> Dict[str, Any]:
        doc = dict(current) if isinstance(current, dict) else {}
        logical = int(doc.get("logical_bytes") or 0) + max(0, int(logical_bytes))
        stored = int(doc.get("stored_bytes") or 0) + max(0, int(stored_bytes))
        cats = dict(doc.get("by_category") or {}) if isinstance(doc.get("by_category"), dict) else {}
        ce = dict(cats.get(category) or {}) if isinstance(cats.get(category), dict) else {}
        ce.update(logical_bytes=int(ce.get("logical_bytes") or 0) + max(0, int(logical_bytes)),
                  stored_bytes=int(ce.get("stored_bytes") or 0) + max(0, int(stored_bytes)),
                  writes=int(ce.get("writes") or 0) + 1)
        cats[str(category)] = ce
        return {
            "schema": 1, "logical_bytes": logical, "stored_bytes": stored,
            "ratio": round(stored / logical, 4) if logical > 0 else 0.0,
            "writes": int(doc.get("writes") or 0) + 1, "by_category": cats, "updated_at": _utc_now_iso(),
        }

    return update_json_locked(path, _update)


def read_write_amp(drive_root: Any) -> Optional[Dict[str, Any]]:
    """Read persisted write-amplification summary without creating state files."""
    if not drive_root:
        return None
    path = pathlib.Path(drive_root) / WRITE_AMP_RELPATH
    if not path.is_file():
        return None
    data = read_json_dict(path)
    if not isinstance(data, dict) or not data.get("writes"):
        return None
    return {
        "logical_bytes": int(data.get("logical_bytes") or 0),
        "stored_bytes": int(data.get("stored_bytes") or 0),
        "ratio": float(data.get("ratio") or 0.0),
        "writes": int(data.get("writes") or 0),
        "updated_at": str(data.get("updated_at") or ""),
    }


def put_source(
    drive_root: Any, task_id: str, rel_path: Any, data: bytes,
    *, category: str, source_id: str, container_path: Any = None, record_amp: bool = True,
) -> Dict[str, Any]:
    """Store ``data`` inside ``sources.sqlite`` with chunk-level deduplication."""
    norm_rel = _normalize_rel_path(rel_path)
    raw_bytes = bytes(data)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    size = len(raw_bytes)
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    chunks = list(_chunk_bytes(raw_bytes))
    prepared: List[Tuple[str, int, str, bytes]] = []
    for chunk in chunks:
        c_sha = hashlib.sha256(chunk).hexdigest()
        codec, payload = _compress_piece(chunk)
        prepared.append((c_sha, len(chunk), codec, payload))

    now = _utc_now_iso()
    stored_delta = 0
    with _db_lock(db_path):
        with contextlib.closing(_connect(db_path, create=True, drive_root=drive_root)) as conn:
            assert conn is not None
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute("SELECT sha256, retired_at FROM source WHERE rel_path = ?", (norm_rel,)).fetchone()
                if existing and existing["sha256"] == digest and existing["retired_at"] is None:
                    conn.execute("ROLLBACK")
                else:
                    conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
                    for seq, (c_sha, c_raw, codec, payload) in enumerate(prepared):
                        cur = conn.execute(
                            "INSERT OR IGNORE INTO piece(sha256, raw_size, codec, payload) VALUES (?, ?, ?, ?)",
                            (c_sha, c_raw, codec, payload),
                        )
                        if cur.rowcount:
                            stored_delta += len(payload)
                        conn.execute("INSERT INTO span(rel_path, seq, piece_sha) VALUES (?, ?, ?)", (norm_rel, seq, c_sha))
                    conn.execute(
                        "INSERT INTO source(rel_path, category, source_id, sha256, size, stored_at, "
                        "retired_at, retired_reason, retired_note) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL) "
                        "ON CONFLICT(rel_path) DO UPDATE SET category=excluded.category, source_id=excluded.source_id, "
                        "sha256=excluded.sha256, size=excluded.size, stored_at=excluded.stored_at, "
                        "retired_at=NULL, retired_reason=NULL, retired_note=NULL",
                        (norm_rel, str(category), str(source_id), digest, size, now),
                    )
                    if existing:
                        _delete_orphan_pieces(conn)
                    conn.execute("COMMIT")
            except Exception:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise

    if record_amp and drive_root is not None:
        with contextlib.suppress(OSError, ValueError):
            record_write_amp(drive_root, logical_bytes=size, stored_bytes=stored_delta, category=category)

    return {
        "path": norm_rel, "category": str(category), "source_id": str(source_id),
        "sha256": digest, "size": size, "stored_delta": stored_delta, "container": str(db_path),
    }


def _row_to_info(row: sqlite3.Row, db_path: pathlib.Path) -> Dict[str, Any]:
    return {
        "path": row["rel_path"], "category": row["category"], "source_id": row["source_id"],
        "sha256": row["sha256"], "size": int(row["size"]), "stored_at": row["stored_at"],
        "retired_at": row["retired_at"], "retired_reason": row["retired_reason"],
        "retired_note": row["retired_note"], "container": str(db_path),
    }


def get_source_info(
    drive_root: Any, task_id: str, rel_path: Any,
    *, include_retired: bool = False, container_path: Any = None,
) -> Optional[Dict[str, Any]]:
    """Return metadata for ``rel_path`` in ``sources.sqlite``, or None if absent."""
    norm_rel = _normalize_rel_path(rel_path)
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    with _db_lock(db_path):
        conn = _connect(db_path, create=False, readonly=True)
        if conn is None:
            return None
        with contextlib.closing(conn):
            clause = "" if include_retired else " AND retired_at IS NULL"
            row = conn.execute(f"SELECT * FROM source WHERE rel_path = ?{clause}", (norm_rel,)).fetchone()
            return _row_to_info(row, db_path) if row else None


def list_sources(
    drive_root: Any, task_id: str,
    *, category: Optional[str] = None, include_retired: bool = False, container_path: Any = None,
) -> List[Dict[str, Any]]:
    """List source entries stored in ``sources.sqlite`` (returns ``[]`` if DB absent)."""
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    with _db_lock(db_path):
        conn = _connect(db_path, create=False, readonly=True)
        if conn is None:
            return []
        with contextlib.closing(conn):
            wheres: List[str] = []
            params: List[Any] = []
            if not include_retired:
                wheres.append("retired_at IS NULL")
            if category is not None:
                wheres.append("category = ?")
                params.append(str(category))
            where_sql = f"WHERE {' AND '.join(wheres)}" if wheres else ""
            rows = conn.execute(f"SELECT * FROM source {where_sql} ORDER BY rel_path", params).fetchall()
            return [_row_to_info(r, db_path) for r in rows]


def iter_source_chunks(
    drive_root: Any, task_id: str, rel_path: Any,
    *, include_retired: bool = False, container_path: Any = None,
) -> Iterator[bytes]:
    """Stream chunks of ``rel_path`` and verify both piece and whole-source SHA-256."""
    norm_rel = _normalize_rel_path(rel_path)
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    with _db_lock(db_path):
        conn = _connect(db_path, create=False, readonly=True)
        if conn is None:
            return
        with contextlib.closing(conn):
            clause = "" if include_retired else " AND retired_at IS NULL"
            meta = conn.execute(
                f"SELECT sha256, size FROM source WHERE rel_path = ?{clause}",
                (norm_rel,),
            ).fetchone()
            if meta is None:
                return
            rows = conn.execute(
                """
                SELECT s.piece_sha, p.codec, p.payload
                FROM span s
                JOIN piece p ON p.sha256 = s.piece_sha
                WHERE s.rel_path = ?
                ORDER BY s.seq ASC
                """,
                (norm_rel,),
            ).fetchall()
            # Copy rows before dropping connection so callers iterate cleanly outside SQLite locks.
            loaded = [(r["piece_sha"], r["codec"], bytes(r["payload"])) for r in rows]
            expected_sha = str(meta["sha256"])
            expected_size = int(meta["size"])

    if expected_size == 0 and not loaded:
        if expected_sha != hashlib.sha256(b"").hexdigest():
            raise ValueError(f"empty source sha256 mismatch for {norm_rel}")
        return

    hasher = hashlib.sha256()
    total = 0
    for p_sha, codec, payload in loaded:
        raw = _decompress_piece(codec, payload, p_sha)
        hasher.update(raw)
        total += len(raw)
        yield raw
    if total != expected_size or hasher.hexdigest() != expected_sha:
        raise ValueError(
            f"source integrity mismatch for {norm_rel}: size {total}/{expected_size}, sha {hasher.hexdigest()}/{expected_sha}"
        )


def get_source_bytes(
    drive_root: Any, task_id: str, rel_path: Any,
    *, include_retired: bool = False, container_path: Any = None,
) -> Optional[bytes]:
    """Read complete verified bytes for ``rel_path``, or None if not present."""
    info = get_source_info(drive_root, task_id, rel_path, include_retired=include_retired, container_path=container_path)
    if info is None or info.get("retired_at") and not include_retired:
        return None
    return b"".join(iter_source_chunks(drive_root, task_id, rel_path, include_retired=include_retired, container_path=container_path))


def retire_source(
    drive_root: Any, task_id: str, rel_path: Any,
    *, reason: str, note: str = "", container_path: Any = None,
) -> bool:
    """Logically retire ``rel_path``, free unreferenced chunks, and incrementally vacuum."""
    norm_rel = _normalize_rel_path(rel_path)
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    with _db_lock(db_path):
        conn = _connect(db_path, create=False)
        if conn is None:
            return False
        with contextlib.closing(conn):
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute("SELECT retired_at FROM source WHERE rel_path = ?", (norm_rel,)).fetchone()
                if row is None:
                    conn.execute("ROLLBACK")
                    return False
                if row["retired_at"] is None:
                    conn.execute("UPDATE source SET retired_at = ?, retired_reason = ?, retired_note = ? WHERE rel_path = ?",
                                 (_utc_now_iso(), str(reason), str(note), norm_rel))
                    conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
                    _delete_orphan_pieces(conn)
                    conn.execute("COMMIT")
                else:
                    conn.execute("ROLLBACK")
            except Exception:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
            with contextlib.suppress(sqlite3.Error):
                conn.execute("PRAGMA incremental_vacuum(64)")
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


def seal_container(db_path: pathlib.Path) -> None:
    """Checkpoint WAL (if present) and convert ``db_path`` to standalone DELETE mode."""
    target = pathlib.Path(db_path)
    if not target.is_file():
        return
    with _db_lock(target):
        with contextlib.suppress(sqlite3.Error):
            with contextlib.closing(sqlite3.connect(str(target), timeout=30.0, isolation_level=None)) as conn:
                conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
                mode = conn.execute("PRAGMA journal_mode").fetchone()
                if mode and str(mode[0]).lower() == "wal":
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.execute("PRAGMA journal_mode = DELETE")


def unlink_container(db_path: pathlib.Path) -> bool:
    """Seal ``db_path`` and remove container + SQLite sidecars cleanly."""
    target = pathlib.Path(db_path)
    seal_container(target)
    ok = True
    for suffix in ("", "-wal", "-shm", "-journal", ".lock"):
        sidecar = pathlib.Path(f"{target}{suffix}")
        if sidecar.exists() and not _unlink_with_retry(sidecar):
            ok = False
    return ok


def delete_source(
    drive_root: Any, task_id: str, rel_path: Any, *, container_path: Any = None,
) -> bool:
    """Delete one source row, GC orphan pieces, and unlink DB if empty."""
    norm_rel = _normalize_rel_path(rel_path)
    db_path = _resolve_db_path(drive_root, task_id, container_path)
    empty = False
    with _db_lock(db_path):
        conn = _connect(db_path, create=False)
        if conn is None:
            return False
        with contextlib.closing(conn):
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
                cur = conn.execute("DELETE FROM source WHERE rel_path = ?", (norm_rel,))
                if not cur.rowcount:
                    conn.execute("ROLLBACK")
                    return False
                _delete_orphan_pieces(conn)
                empty = conn.execute("SELECT COUNT(*) FROM source").fetchone()[0] == 0
                conn.execute("COMMIT")
            except Exception:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise
            if not empty:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("PRAGMA incremental_vacuum(64)")
    if empty:
        unlink_container(db_path)
    return True


def export_sources_to_loose(
    drive_root: Any, task_id: str, *, target_root: Any = None,
    container_path: Any = None, categories: Optional[Iterable[str]] = None,
) -> int:
    """Materialize active sources from ``sources.sqlite`` back to loose files atomically."""
    allowed_cats = set(categories) if categories is not None else None
    rows = list_sources(drive_root, task_id, include_retired=False, container_path=container_path)
    base = pathlib.Path(target_root) if target_root is not None else pathlib.Path(drive_root) / "task_results" / "artifacts" / validate_task_id(task_id)
    exported = 0
    for row in rows:
        if allowed_cats is not None and row["category"] not in allowed_cats:
            continue
        rel = row["path"]
        dest = base / rel
        if dest.is_file():
            with contextlib.suppress(OSError):
                if hashlib.sha256(dest.read_bytes()).hexdigest() == row["sha256"]:
                    continue
        raw = get_source_bytes(drive_root, task_id, rel, container_path=container_path)
        if raw is not None:
            write_bytes_atomic(dest, raw)
            exported += 1
    return exported


def _container_targets(search_root: pathlib.Path) -> List[pathlib.Path]:
    root = pathlib.Path(search_root)
    seen: set = set()
    targets: List[pathlib.Path] = []
    if root.is_dir():
        for dirpath, _dirnames, filenames in os.walk(str(root)):
            if SOURCE_CONTAINER_NAME in filenames:
                candidate = pathlib.Path(dirpath) / SOURCE_CONTAINER_NAME
                seen.add(str(candidate))
                targets.append(candidate)
    elif root.name == SOURCE_CONTAINER_NAME and root.is_file():
        seen.add(str(root))
        targets.append(root)
    for anc in (root, *list(root.parents)[:4]):
        candidate = anc / SOURCE_CONTAINER_NAME
        if str(candidate) not in seen and candidate.is_file():
            seen.add(str(candidate))
            targets.append(candidate)
    return sorted(targets)


def search_container_sources(
    search_root: pathlib.Path, query: str, *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Optional[Callable[[pathlib.Path], bool]] = None, deadline: Optional[float] = None,
    dropped: Optional[Dict[str, int]] = None, skip_existing: bool = False,
) -> Tuple[List[Any], bool, bool, bool, int]:
    """Streamingly search ``sources.sqlite`` containers under or enclosing ``search_root`` without disk extraction."""
    from ouroboros.code_search_rg import MAX_FILE_SIZE_BYTES, MAX_SEARCH_FILES_SCANNED, RgMatch, matches_include

    try:
        pattern = re.compile(query if regex else re.escape(query))
    except re.error as exc:
        raise ValueError(f"invalid regex: {exc}") from exc

    matches: List[RgMatch] = []
    files_searched = 0
    truncated = file_capped = deadline_hit = False
    root = pathlib.Path(search_root)

    for db_path in _container_targets(root):
        if deadline is not None and time.monotonic() > deadline:
            deadline_hit = True
            break
        if files_searched >= MAX_SEARCH_FILES_SCANNED or len(matches) >= max_results:
            break
        task_dir = db_path.parent
        rows = list_sources(None, task_dir.name, include_retired=False, container_path=db_path)
        for row in rows:
            if deadline is not None and time.monotonic() > deadline:
                deadline_hit = True
                break
            if files_searched >= MAX_SEARCH_FILES_SCANNED:
                file_capped = True
                break
            if len(matches) >= max_results:
                truncated = True
                break
            rel = row["path"]
            virtual_path = task_dir / rel
            if root.name != SOURCE_CONTAINER_NAME and not (virtual_path == root or virtual_path.is_relative_to(root)):
                continue
            if skip_existing and virtual_path.exists():
                continue
            if not matches_include(virtual_path.name, include):
                continue
            if path_allowed is not None and not path_allowed(virtual_path):
                continue
            if int(row.get("size") or 0) > MAX_FILE_SIZE_BYTES:
                if dropped is not None:
                    dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                continue
            try:
                raw = get_source_bytes(None, task_dir.name, rel, container_path=db_path)
            except Exception:
                if dropped is not None:
                    dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
                continue
            if raw is None:
                continue
            files_searched += 1
            if _scan_virtual_bytes(virtual_path, raw, pattern, max_results, matches):
                truncated = True
                break
        if truncated or file_capped or deadline_hit:
            break

    return matches, truncated, file_capped, deadline_hit, files_searched


# ---- Integration bridges (evidence_packs, saved_state_retirement, search_code) -----------------

CHECKPOINT_CATEGORY = "context_checkpoints"


class ContainerEntryStat:
    """Minimal stat-compatible descriptor for a worked copy inside ``sources.sqlite``."""

    __slots__ = (
        "st_mode", "st_ino", "st_dev", "st_size", "st_mtime_ns", "st_mtime",
        "st_blocks", "is_container", "rel_path", "sha256", "container_path",
    )

    def __init__(self, *, size: int, mtime_ns: int, rel_path: str, sha256: str, container_path: pathlib.Path) -> None:
        self.st_mode, self.st_ino, self.st_dev = 0o100644, 0, 0
        self.st_size, self.st_mtime_ns = int(size), int(mtime_ns)
        self.st_mtime, self.st_blocks = mtime_ns / 1e9, (int(size) + 511) // 512
        self.is_container, self.rel_path, self.sha256, self.container_path = True, rel_path, sha256, container_path


def _parse_iso_ns(stamp: str) -> int:
    try:
        return int(datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp() * 1e9)
    except Exception:
        return 0


def container_handle_info(root: Any, task_id: str, rel_path: str) -> Optional[Dict[str, Any]]:
    info = get_source_info(root, task_id, rel_path)
    return {"size": int(info["size"]), "sha256": info["sha256"], "loose": False} if info else None


def has_source_container(task_dir: Any) -> bool:
    """Return True if ``task_dir`` contains a live ``sources.sqlite`` container."""
    return (pathlib.Path(task_dir) / SOURCE_CONTAINER_NAME).is_file()


def container_loose_checkpoints(
    root: Any, task_id: str, worked_copy_fn: Callable[[str, str], Optional[str]], saved_states: bool, seen: set,
) -> List[Dict[str, Any]]:
    """Return packable/saved-state checkpoint descriptors from ``sources.sqlite`` excluding ``seen`` basenames."""
    db_path = container_path_for_task(root, task_id)
    if not db_path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for row in list_sources(root, task_id, category=CHECKPOINT_CATEGORY, container_path=db_path):
        name = pathlib.PurePosixPath(row["path"]).name
        if name in seen or (worked_copy_fn(CHECKPOINT_CATEGORY, name) is not None) != saved_states:
            continue
        out.append({"sha256": row["sha256"], "kind": "checkpoint", "size": int(row["size"]),
                    "path": row["path"], "source": db_path, "container": True})
    return out


def container_member_bytes(root: Any, task_id: str, member: Dict[str, Any]) -> bytes:
    """Read verified checkpoint bytes for a packed-candidate member from ``sources.sqlite``."""
    from ouroboros.evidence_packs import EvidenceCorrupt

    try:
        raw = get_source_bytes(root, task_id, member["path"], container_path=member["source"])
    except ValueError as exc:
        raise EvidenceCorrupt(f"evidence_corrupt: container member {member['path']}: {exc}") from exc
    if raw is None:
        raise EvidenceCorrupt(f"evidence_corrupt: container member missing: {member['path']}")
    return raw


def store_checkpoint_if_absent(
    drive_root: Any, task_id: str, rel_path: str, data: bytes, *, source_id: str, fence: Callable[[], Any],
) -> None:
    from ouroboros.evidence_packs import handle_info

    if handle_info(drive_root, task_id, rel_path) is None:
        fence()
        put_source(drive_root, task_id, rel_path, data, category=CHECKPOINT_CATEGORY, source_id=source_id)


def container_handle_bytes(root: Any, task_id: str, rel_path: str) -> Optional[bytes]:
    from ouroboros.evidence_packs import EvidenceCorrupt

    try:
        return get_source_bytes(root, task_id, rel_path)
    except ValueError as exc:
        raise EvidenceCorrupt(f"evidence_corrupt: container handle {rel_path}: {exc}") from exc


def container_packed_handle_packs(root: Any, task_id: str) -> Dict[str, str]:
    rows = list_sources(root, task_id, category=CHECKPOINT_CATEGORY)
    return {pathlib.PurePosixPath(r["path"]).name: SOURCE_CONTAINER_NAME for r in rows}


def virtual_handle_names_at(directory: pathlib.Path) -> List[str]:
    """Combined sorted checkpoint names (``sources.sqlite`` + packed ``<task>.xz``) for ``directory``."""
    from ouroboros.evidence_packs import _checkpoint_path, packed_handle_names_at
    names = set(packed_handle_names_at(directory))
    if (parsed := _checkpoint_path(directory)) and len(parsed[2]) == 2:
        names.update(container_packed_handle_packs(parsed[0], parsed[1]))
    return sorted(names)


def read_virtual_handle_bytes(target: pathlib.Path) -> Optional[bytes]:
    """Read raw handle bytes from ``sources.sqlite`` when ``target`` points to a container checkpoint."""
    from ouroboros.evidence_packs import _checkpoint_path
    if (parsed := _checkpoint_path(target)) and len(parsed[2]) == 3:
        return get_source_bytes(parsed[0], parsed[1], pathlib.PurePosixPath(*parsed[2]).as_posix())
    return None


def _iter_task_containers(roots: Iterable[Any]) -> Iterator[Tuple[pathlib.Path, str, pathlib.Path]]:
    for root in roots:
        art_dir = pathlib.Path(root) / "task_results" / "artifacts"
        if not art_dir.is_dir():
            continue
        for entry in os.scandir(art_dir):
            if not entry.is_dir(follow_symlinks=False):
                continue
            db_path = pathlib.Path(entry.path) / SOURCE_CONTAINER_NAME
            if db_path.is_file():
                yield pathlib.Path(root), entry.name, db_path


def seal_all_containers(drive_root: Any) -> None:
    """Seal every ``sources.sqlite`` under ``drive_root`` before a body handoff."""
    for _root, _task_id, db_path in _iter_task_containers((drive_root,)):
        seal_container(db_path)


def container_pending_restore_bytes(roots: Iterable[Any]) -> int:
    total = 0
    for root, task_id, db_path in _iter_task_containers(roots):
        for row in list_sources(root, task_id, category=CHECKPOINT_CATEGORY, container_path=db_path):
            loose = pathlib.Path(root) / "task_results" / "artifacts" / task_id / row["path"]
            if not loose.exists():
                total += int(row["size"])
    return total


def container_restore_checkpoint_handles(roots: Iterable[Any], report: Dict[str, Any]) -> None:
    from ouroboros.evidence_packs import EvidenceCorrupt, _restore_handle

    for root, task_id, db_path in _iter_task_containers(roots):
        seal_container(db_path)
        rows = list_sources(root, task_id, category=CHECKPOINT_CATEGORY, container_path=db_path)
        if not rows:
            continue
        report["packs"] += 1
        for row in rows:
            target = pathlib.Path(root) / "task_results" / "artifacts" / task_id / row["path"]
            if target.exists():
                continue
            try:
                raw = get_source_bytes(root, task_id, row["path"], container_path=db_path)
            except ValueError as exc:
                raise EvidenceCorrupt(f"evidence_corrupt: container handle {row['path']}: {exc}") from exc
            if raw is not None and _restore_handle(target, raw, row["sha256"]):
                report["handles"] += 1
                report["bytes"] += int(row["size"])


def container_worked_copies(
    folder: pathlib.Path, worked_copy_fn: Callable[[str, str], Optional[str]], seen_names: set,
) -> List[Tuple[pathlib.Path, str, ContainerEntryStat]]:
    db_path = pathlib.Path(folder) / SOURCE_CONTAINER_NAME
    if not db_path.is_file():
        return []
    out: List[Tuple[pathlib.Path, str, ContainerEntryStat]] = []
    for row in list_sources(None, pathlib.Path(folder).name, category=CHECKPOINT_CATEGORY, container_path=db_path):
        name = pathlib.PurePosixPath(row["path"]).name
        kind = None if ("context_checkpoints", name) in seen_names else worked_copy_fn("context_checkpoints", name)
        if not kind:
            continue
        info = ContainerEntryStat(
            size=int(row["size"]), mtime_ns=_parse_iso_ns(row["stored_at"]),
            rel_path=row["path"], sha256=row["sha256"], container_path=db_path,
        )
        out.append((pathlib.Path(folder) / pathlib.PurePosixPath(row["path"]), kind, info))
    return out


def read_source_head(folder: pathlib.Path, rel_path: str, size: int) -> bytes:
    db_path = pathlib.Path(folder) / SOURCE_CONTAINER_NAME
    chunks = iter_source_chunks(None, pathlib.Path(folder).name, rel_path, container_path=db_path)
    buf = bytearray()
    for chunk in chunks:
        buf.extend(chunk)
        if len(buf) >= size:
            break
    return bytes(buf[:size])


def _scan_virtual_bytes(
    virtual_path: pathlib.Path, raw: bytes, pattern: "re.Pattern[str]",
    max_results: int, matches: List[Any],
) -> bool:
    from ouroboros.code_search_rg import MATCH_WINDOW_CHARS, RgMatch, match_window, search_text

    text, decodable = search_text(raw)
    for lineno, line in enumerate(text.splitlines(), 1):
        found = pattern.search(line)
        if not found:
            continue
        shown = (
            line.rstrip() if len(line) <= MATCH_WINDOW_CHARS
            else match_window(line, found.start(), found.end(),
                              count=sum(1 for _ in pattern.finditer(line)),
                              read_line=lineno if decodable else 0)
        )
        matches.append(RgMatch(path=virtual_path, line=lineno, text=shown))
        if len(matches) >= max_results:
            return True
    return False


def _search_pack_archives(
    search_root: pathlib.Path, pattern: "re.Pattern[str]",
    *, include: str, max_results: int, path_allowed: Optional[Callable[[pathlib.Path], bool]],
    deadline: Optional[float], dropped: Optional[Dict[str, int]], matches: List[Any],
    files_searched: int, existing_paths: set,
) -> Tuple[bool, bool, bool, int]:
    from ouroboros import evidence_packs as packs
    from ouroboros.code_search_rg import MAX_FILE_SIZE_BYTES, MAX_SEARCH_FILES_SCANNED, matches_include

    parsed = packs._checkpoint_path(search_root)
    if not parsed:
        return False, False, False, files_searched
    root, task_id, rest = parsed
    names = [rest[2]] if len(rest) == 3 else packs.packed_handle_names(root, task_id)
    for name in sorted(names):
        if deadline is not None and time.monotonic() > deadline:
            return False, False, True, files_searched
        if files_searched >= MAX_SEARCH_FILES_SCANNED:
            return False, True, False, files_searched
        if len(matches) >= max_results:
            return True, False, False, files_searched
        rel = (packs.CHECKPOINTS_REL / name).as_posix()
        vpath = root / "task_results" / "artifacts" / task_id / rel
        if str(vpath) in existing_paths or vpath.exists() or not matches_include(vpath.name, include):
            continue
        if path_allowed is not None and not path_allowed(vpath):
            continue
        try:
            info = packs.handle_info(root, task_id, rel)
            if not info or info.get("loose"):
                continue
            if int(info.get("size") or 0) > MAX_FILE_SIZE_BYTES:
                if dropped is not None:
                    dropped["oversized"] = int(dropped.get("oversized") or 0) + 1
                continue
            raw = packs.handle_bytes(root, task_id, rel)
        except Exception:
            if dropped is not None:
                dropped["read_error"] = int(dropped.get("read_error") or 0) + 1
            continue
        files_searched += 1
        if _scan_virtual_bytes(vpath, raw, pattern, max_results, matches):
            return True, False, False, files_searched
    return False, False, False, files_searched


def search_virtual_sources(
    search_root: pathlib.Path, query: str,
    *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Optional[Callable[[pathlib.Path], bool]] = None,
    deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None,
    skip_existing: bool = False,
) -> Tuple[List[Any], bool, bool, bool, int]:
    """Search virtual sources (``sources.sqlite`` + packed checkpoints) without extracting files to disk."""
    matches, truncated, file_capped, deadline_hit, files_searched = search_container_sources(
        search_root, query, regex=regex, include=include, max_results=max_results,
        path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=skip_existing,
    )
    if truncated or file_capped or deadline_hit or len(matches) >= max_results:
        return matches, truncated, file_capped, deadline_hit, files_searched
    pattern = re.compile(query if regex else re.escape(query))
    truncated, file_capped, deadline_hit, files_searched = _search_pack_archives(
        search_root, pattern, include=include, max_results=max_results,
        path_allowed=path_allowed, deadline=deadline, dropped=dropped,
        matches=matches, files_searched=files_searched, existing_paths={str(m.path) for m in matches},
    )
    return matches, truncated, file_capped, deadline_hit, files_searched


def has_virtual_source(path: pathlib.Path) -> bool:
    """True if ``path`` names a virtual checkpoint dir/file inside ``sources.sqlite`` or XZ packs."""
    from ouroboros import evidence_packs as packs

    parsed = packs._checkpoint_path(path)
    if not parsed:
        return False
    root, task_id, rest = parsed
    if len(rest) == 3:
        rel = pathlib.PurePosixPath(*rest).as_posix()
        return container_handle_info(root, task_id, rel) is not None or packs.has_packed_handle(root, task_id, rel)
    if len(rest) == 2:
        if container_packed_handle_packs(root, task_id):
            return True
        return packs.packs_dir(root).is_dir() and bool(packs.packed_handle_names(root, task_id))
    return False


def merge_virtual_search(
    rg_result: Any, search_root: pathlib.Path, query: str,
    *, regex: bool, include: str = "", max_results: int = 200,
    path_allowed: Optional[Callable[[pathlib.Path], bool]] = None,
    deadline: Optional[float] = None, dropped: Optional[Dict[str, int]] = None,
) -> Any:
    """Append virtual source search hits into an ``RgSearchResult`` without disk extraction."""
    from ouroboros.code_search_rg import RgSearchResult

    if rg_result.truncated or len(rg_result.matches) >= max_results:
        return rg_result
    remaining = max(0, max_results - len(rg_result.matches))
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        search_root, query, regex=regex, include=include, max_results=remaining,
        path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True,
    )
    selected = (rg_result.files_selected or 0) + v_files if rg_result.files_selected is not None or v_files else None
    return RgSearchResult(
        [*rg_result.matches, *v_matches], rg_result.truncated or v_trunc,
        rg_result.file_capped or v_capped, rg_result.deadline_hit or v_dead, selected,
    )


def append_fallback_virtual_matches(
    matches: List[str], search_root: pathlib.Path, root_path: pathlib.Path,
    display_fn: Callable[[str], str], query: str, *, regex: bool, include: str, max_results: int,
    path_allowed: Optional[Callable[[pathlib.Path], bool]], deadline: Optional[float], dropped: Optional[Dict[str, int]],
) -> Tuple[int, bool, bool, bool]:
    """Append formatted virtual hits to fallback ``search_code`` output; return ``(files, trunc, capped, dead)``."""
    v_matches, v_trunc, v_capped, v_dead, v_files = search_virtual_sources(
        search_root, query, regex=regex, include=include, max_results=max(0, max_results - len(matches)),
        path_allowed=path_allowed, deadline=deadline, dropped=dropped, skip_existing=True,
    )
    for m in v_matches:
        matches.append(f"{display_fn(m.path.relative_to(root_path).as_posix())}:{m.line}: {m.text}")
    return v_files, v_trunc, v_capped, v_dead
