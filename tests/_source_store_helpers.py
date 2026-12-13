"""Shared container-aware helpers for tests inspecting, deleting, or corrupting actor sources."""

from __future__ import annotations

import contextlib
import hashlib
import pathlib
import sqlite3
import zlib
from typing import Any, List, Mapping, Optional, Union

from ouroboros import artifacts, task_source_store as tss

RefOrRel = Union[Mapping[str, Any], str, pathlib.PurePath]


def source_rel(ref_or_rel: RefOrRel) -> str:
    """Return the normalized ``source_handles/...`` relative path from a ref dict or path."""
    if isinstance(ref_or_rel, Mapping):
        return pathlib.PurePosixPath(str(ref_or_rel["path"])).as_posix()
    text = str(ref_or_rel)
    pure = pathlib.PurePath(text)
    parts = pure.parts
    for idx in range(len(parts) - 2):
        if parts[idx : idx + 2] == ("task_results", "artifacts") and idx + 3 < len(parts):
            return pathlib.PurePosixPath(*parts[idx + 3 :]).as_posix()
    return pathlib.PurePosixPath(text).as_posix()


def _loose_path(root: Any, task_id: str, rel: str) -> pathlib.Path:
    return artifacts.task_artifact_dir_path(root, task_id, create=False) / rel


def retained_source_exists(root: Any, task_id: str, ref_or_rel: RefOrRel) -> bool:
    """True when ``ref_or_rel`` exists as a loose handle file or in ``sources.sqlite``."""
    rel = source_rel(ref_or_rel)
    return _loose_path(root, task_id, rel).exists() or tss.get_source_info(root, task_id, rel) is not None


def read_retained_source_bytes(root: Any, task_id: str, ref_or_rel: RefOrRel) -> bytes:
    """Read raw bytes from the loose handle file if present, else ``sources.sqlite``."""
    rel = source_rel(ref_or_rel)
    loose = _loose_path(root, task_id, rel)
    if loose.exists():
        return loose.read_bytes()
    raw = tss.get_source_bytes(root, task_id, rel)
    if raw is None:
        raise FileNotFoundError(str(loose))
    return raw


def list_retained_sources(root: Any, task_id: str, category: str = "context_checkpoints") -> List[str]:
    """Return sorted unique source basenames across loose ``source_handles/<category>`` and ``sources.sqlite``."""
    names: set[str] = set()
    loose_dir = artifacts.task_artifact_dir_path(root, task_id, create=False) / "source_handles" / category
    if loose_dir.is_dir():
        for entry in loose_dir.iterdir():
            if entry.is_file() and not entry.name.startswith("sources.sqlite"):
                names.add(entry.name)
    for row in tss.list_sources(root, task_id, category=category):
        names.add(pathlib.PurePosixPath(row["path"]).name)
    return sorted(names)


def delete_source(drive_root: Any, task_id: str, rel_path: Any, *, container_path: Any = None) -> bool:
    """Remove one source row from its container (its spans, then the pieces no row references any more), as an older
    body's drain did once a pack held the bytes; the container file stays. ``False`` when it holds no such row."""
    norm_rel = tss._normalize_rel_path(rel_path)
    db_path = tss._resolve_db_path(drive_root, task_id, container_path)
    with tss._container_lock(db_path, create_parent=False) as locked:
        conn = tss._connect(db_path, create=False, drive_root=drive_root) if locked else None
        if conn is None:
            return False
        with contextlib.closing(conn), tss._rollback_on_error(conn):
            conn.execute("DELETE FROM span WHERE rel_path = ?", (norm_rel,))
            if not conn.execute("DELETE FROM source WHERE rel_path = ?", (norm_rel,)).rowcount:
                conn.execute("ROLLBACK")
                return False
            tss._delete_orphan_pieces(conn)
    return True


def delete_retained_source(root: Any, task_id: str, ref_or_rel: RefOrRel) -> None:
    """Delete ``ref_or_rel`` from loose storage and/or ``sources.sqlite``; raise ``FileNotFoundError`` if absent."""
    rel = source_rel(ref_or_rel)
    loose = _loose_path(root, task_id, rel)
    removed = False
    if loose.exists() or loose.is_symlink():
        loose.unlink()
        removed = True
    if tss.get_source_info(root, task_id, rel) is not None:
        removed = delete_source(root, task_id, rel) or removed
    if not removed:
        raise FileNotFoundError(str(loose))


def _mutate_same_size(raw: bytes) -> bytes:
    if not raw:
        return b"!"
    candidate = bytes([raw[0] ^ 0x01]) + raw[1:]
    if candidate != raw:
        return candidate
    return b"!" * len(raw)


def corrupt_retained_source(
    root: Any, task_id: str, ref_or_rel: RefOrRel, bad_bytes: Optional[bytes] = None,
) -> None:
    """Corrupt ``ref_or_rel`` payload (or restore exact bytes) without mutating shared deduped pieces."""
    rel = source_rel(ref_or_rel)
    loose = _loose_path(root, task_id, rel)
    if loose.exists():
        replacement = bytes(bad_bytes) if bad_bytes is not None else _mutate_same_size(loose.read_bytes())
        loose.write_bytes(replacement)
        return
    db_path = tss.container_path_for_task(root, task_id)
    if tss.get_source_info(root, task_id, rel) is None or not db_path.is_file():
        raise FileNotFoundError(str(loose))
    if bad_bytes is None:
        raw = tss.get_source_bytes(root, task_id, rel)
        if raw is None:
            raise FileNotFoundError(str(loose))
        replacement = _mutate_same_size(raw)
    else:
        replacement = bytes(bad_bytes)
    piece_sha = hashlib.sha256(replacement).hexdigest()
    payload = zlib.compress(replacement, 1)
    with tss._container_lock(db_path):
        conn = tss._connect(db_path, create=False, drive_root=root)
        assert conn is not None
        with contextlib.closing(conn):
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO piece(sha256, raw_size, codec, payload) VALUES (?, ?, 'zlib', ?)",
                    (piece_sha, len(replacement), payload),
                )
                conn.execute("DELETE FROM span WHERE rel_path = ?", (rel,))
                conn.execute("INSERT INTO span(rel_path, seq, piece_sha) VALUES (?, 0, ?)", (rel, piece_sha))
                conn.execute("COMMIT")
            except sqlite3.Error:
                with contextlib.suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
                raise


def read_retained_source_bytes_unverified(root: Any, task_id: str, ref_or_rel: RefOrRel) -> bytes:
    """Read stored bytes (loose or container spans) without verifying against ``source.sha256``."""
    rel = source_rel(ref_or_rel)
    loose = _loose_path(root, task_id, rel)
    if loose.exists():
        return loose.read_bytes()
    db_path = tss.container_path_for_task(root, task_id)
    if not db_path.is_file():
        raise FileNotFoundError(str(loose))
    with tss._container_lock(db_path):
        conn = tss._connect(db_path, create=False, readonly=True)
        if conn is None:
            raise FileNotFoundError(str(loose))
        with contextlib.closing(conn):
            rows = conn.execute(
                "SELECT p.codec, p.payload FROM span s JOIN piece p ON p.sha256 = s.piece_sha "
                "WHERE s.rel_path = ? ORDER BY s.seq ASC",
                (rel,),
            ).fetchall()
            if not rows:
                raise FileNotFoundError(str(loose))
            return b"".join(zlib.decompress(row[1]) if row[0] == "zlib" else bytes(row[1]) for row in rows)
