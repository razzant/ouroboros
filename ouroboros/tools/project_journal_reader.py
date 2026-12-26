"""Pages of a Project's append-only JSONL log, each cut from one exact byte prefix of its file.

A cursor ``j2:<bytes>:<sha256>`` names that prefix by its length and by the digest of every byte in it, bound to
the Project and the log. Rows appended later change neither the prefix nor its pages and counts, so a reader
keeps its place and is told how many newer bytes there are. Any other change of the prefix answers no page, and a
read that fails says so instead of passing for an empty or shorter log.

A page takes time linear in the log, and memory for the page, one block and the longest line at any depth.
Rows parsed after their prefix was hashed are hashed again only when the open file's ``file_identity`` moved
meanwhile: inode, size, mtime and, on POSIX, change time (Windows reports the creation time in its place, so there a
rewrite in place shows only in size and mtime). The log's writers only append. So one change stays unseen: an
in-place rewrite of the same length by another program that leaves the mtime, and on POSIX the change time, on the
clock tick they had at the open.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import stat
import sys
from collections import deque
from dataclasses import dataclass
from typing import Any, BinaryIO, Deque, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros.project_facts import project_journal_path, sanitize_project_id
from ouroboros.utils import file_identity

_BLOCK_BYTES = 64 * 1024
_CURSOR = re.compile(r"j2:([0-9]{1,19}):[0-9a-f]{64}")


class _SnapshotChanged(Exception):
    """The log does not begin with the bytes the cursor names."""


class _Moved(Exception):
    """The bytes being read were cut, rewritten or replaced meanwhile, or grew under a first look at the log as it
    is now; either way it is read once more."""


@dataclass(frozen=True)
class _Page:
    rows: List[Dict[str, Any]]  # oldest first
    valid_total: int
    unreadable: int
    snapshot: str
    appended: int  # bytes the log already holds past the snapshot


def _read_at(handle: BinaryIO, start: int, size: int) -> bytes:
    """``size`` bytes of the open log from ``start``; a raw read may answer with less than it was asked for."""
    handle.seek(start)
    data = b""
    while len(data) < size:
        part = handle.read(size - len(data))
        if not part:
            raise _Moved
        data += part
    return data


def _blocks(handle: BinaryIO, end: int, *, newest_first: bool = False) -> Iterator[bytes]:
    """The first ``end`` bytes of the open log, one block at a time."""
    starts = range(0, end, _BLOCK_BYTES)
    for start in reversed(starts) if newest_first else starts:
        yield _read_at(handle, start, min(_BLOCK_BYTES, end - start))


def _hashed(digest: Any, blocks: Iterable[bytes]) -> Iterator[bytes]:
    """Those blocks, each added to ``digest`` as it passes."""
    for block in blocks:
        digest.update(block)
        yield block


def _snapshot(handle: BinaryIO, end: int, key: bytes) -> str:
    digest = hashlib.sha256(key)
    for _block in _hashed(digest, _blocks(handle, end)):
        pass
    return f"j2:{end}:{digest.hexdigest()}"


def _ends_a_line(handle: BinaryIO, end: int) -> bool:
    """Whether the bytes past ``end`` begin a line of their own instead of continuing the last one before it."""
    return not end or b"\n" in _read_at(handle, end - 1, 2)


def _lines(blocks: Iterable[bytes], *, newest_first: bool = False) -> Iterator[bytes]:
    """The lines of those blocks in the blocks' own order, split on LF alone. A line that spans blocks is joined
    once, so a huge one costs linear time."""
    step = -1 if newest_first else 1
    pieces: List[bytes] = []
    for block in blocks:
        for index, piece in enumerate(block.split(b"\n")[::step]):
            if index:
                line, pieces = b"".join(pieces[::step]), []
                yield line
            pieces.append(piece)
    yield b"".join(pieces[::step])


def _row(line: bytes) -> Optional[Dict[str, Any]]:
    """The line's object, or ``None`` for a blank line; a line without a readable object raises."""
    text = line.decode("utf-8").strip()
    if not text:
        return None
    entry = json.loads(text)
    if not isinstance(entry, dict):
        raise ValueError("not a JSON object")
    return entry


def _read_once(path: pathlib.Path, key: bytes, take: int, skip: int, snapshot: str, end: int, last: bool) -> _Page:
    """One attempt at a page of ``snapshot``, which ends at ``end``, or of the log as it is now when it is empty."""
    newest = not snapshot and not skip
    info = os.stat(path)  # before the open, which a pipe in the log's place would hold forever
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"not a regular file: {path.name}")
    if snapshot and info.st_size < end:
        raise _SnapshotChanged
    with path.open("rb", buffering=0) as handle:  # unbuffered: a second look reads the file, never a kept copy
        opened = os.fstat(handle.fileno())
        if not snapshot:
            end = opened.st_size
        elif opened.st_size < end or (opened.st_size > end and not _ends_a_line(handle, end)):
            raise _SnapshotChanged
        if newest:  # one pass: the rows come from the very blocks the digest takes
            digest = hashlib.sha256(key)
            lines = _lines(_hashed(digest, _blocks(handle, end)))
        else:  # the prefix is known before any row is parsed; read backward, no depth keeps more than the page
            token = _snapshot(handle, end, key)
            if snapshot and token != snapshot:
                raise _SnapshotChanged
            lines = _lines(_blocks(handle, end, newest_first=True), newest_first=True)
        rows: Deque[Dict[str, Any]] = deque(maxlen=take)
        valid_total = unreadable = 0
        for line in lines:
            try:
                row = _row(line)
            except (ValueError, RecursionError):
                unreadable += 1
                continue
            if row is None:
                continue
            if newest:
                rows.append(row)
            elif skip <= valid_total < skip + take:
                rows.appendleft(row)
            valid_total += 1
        if newest:
            token = f"j2:{end}:{digest.hexdigest()}"
        # The page stands only on bytes the log still holds under its path, hashed again once the file was written.
        now = os.fstat(handle.fileno())
        if not (snapshot or last) and now.st_size > end:
            raise _Moved  # read again for the new rows: confirming a page never answered would hash it for nothing
        if (now.st_size < end or (now.st_size > end and not _ends_a_line(handle, end))
                or (file_identity(now) != file_identity(opened) and _snapshot(handle, end, key) != token)):
            raise _Moved
        try:
            if not os.path.samestat(now, os.stat(path)):
                raise _Moved
        except FileNotFoundError:
            raise _Moved from None
    return _Page(list(rows), valid_total, unreadable, token, now.st_size - end)


def _read_page(path: pathlib.Path, project_id: str, stream: str, take: int, skip: int = 0, snapshot: str = "") -> _Page:
    """The page ``skip`` valid rows before the newest, of ``snapshot`` or of the log as it is now.

    A log that moved during the read is read once more. So is one that only grew while no snapshot was asked for,
    to take the new row in; if it grows again, the second page stands and counts the newer bytes."""
    cursor = _CURSOR.fullmatch(snapshot)
    if snapshot and cursor is None:
        raise _SnapshotChanged
    end = int(cursor[1]) if cursor else 0
    key = f"journal_snapshot_v2\0{project_id}\0{stream}\0".encode("utf-8")
    try:
        return _read_once(path, key, take, skip, snapshot, end, last=False)
    except _Moved:
        pass  # outside the handler, the first attempt's buffers are released before the second
    return _read_once(path, key, take, skip, snapshot, end, last=True)


def journal_rows(path: pathlib.Path, project_id: str) -> Tuple[List[Dict[str, Any]], int, str]:
    """A Project's whole journal for a search: its readable rows oldest first, how many lines were not readable, and the
    snapshot under which ``journal_read(limit=1, offset=<rows after it>)`` opens each of them."""
    try:
        page = _read_page(path, project_id, "journal", sys.maxsize)
    except _Moved as exc:
        raise OSError("the journal moved while it was read") from exc
    return page.rows, page.unreadable, page.snapshot


def journal_page(path: pathlib.Path, project_id: str, stream: str, *, take: int, skip: int, snapshot: str) -> str:
    """``journal_read``'s answer for one log of a Project: the page, or why there is none."""
    try:
        page = _read_page(path, project_id, stream, take, skip, snapshot)
    except FileNotFoundError:
        if snapshot:
            return ("JOURNAL_READ_SNAPSHOT_CHANGED: the journal source is no longer available; no mixed page was "
                    "returned; restart with offset=0 and no snapshot.")
        return f"(journal for project {project_id} is empty)" if stream == "journal" else (
            f"(no reflection-log rows for project {project_id})")
    except _SnapshotChanged:
        return ("JOURNAL_READ_SNAPSHOT_CHANGED: this log does not begin with the bytes that snapshot names: they were "
                "changed or cut, or the snapshot is of another log or an earlier format; no mixed page was returned; "
                "restart with offset=0 and no snapshot.")
    except _Moved:
        return ("JOURNAL_READ_SNAPSHOT_CHANGED_DURING_READ: the journal changed while the page was captured; no mixed "
                "page was returned; retry with offset=0 and no snapshot.")
    except OSError as exc:
        return f"⚠️ TOOL_ERROR (journal_read): the log could not be read, so no page was returned: {exc}"
    returned = len(page.rows)
    remaining = max(0, page.valid_total - skip - returned)
    selector = "" if stream == "journal" else f"source='{stream}', "
    lines = [
        f"Page: total={page.valid_total + page.unreadable} valid_total={page.valid_total} "
        f"unreadable={page.unreadable} returned={returned} offset={skip} remaining={remaining} "
        f"remaining_scope=valid_rows coverage={'partial' if page.unreadable else 'complete'} "
        f"snapshot={page.snapshot}"
    ]
    if page.appended:
        lines.append(
            f"JOURNAL_APPENDED: {page.appended} newer byte(s) appended after this snapshot; this page is exact "
            f"within snapshot={page.snapshot}; call journal_read(project_id='{project_id}', {selector}offset=0) "
            "for newer entries."
        )
    if page.unreadable:
        lines.append(
            f"JOURNAL_READ_GAP: coverage is partial; {page.unreadable} non-empty physical "
            "row(s) were malformed or non-object JSON. Valid rows remain pageable."
        )
    if remaining:
        lines.append(
            "Next older page: "
            f"journal_read(project_id='{project_id}', {selector}limit={take}, "
            f"offset={skip + returned}, snapshot='{page.snapshot}')"
        )
    if stream == "reflections":
        # Whole recorded rows, dated by their own ts: history, not current understanding.
        lines.extend(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in page.rows)
        return f"## Project reflection log ({project_id})\n\n" + "\n".join(lines)
    for row in page.rows:
        lines.append(
            f"[{str(row.get('ts') or '')[:19]}] {str(row.get('kind') or 'note').upper()}: "
            f"{str(row.get('text') or '')}"
        )
    return f"## Project journal ({project_id})\n\n" + "\n".join(lines)


def journal_tail_digest(project_id: str, *, limit: int = 40) -> str:
    """Recent project-journal milestones for context injection (no ctx needed).

    Cognitive artifact (BIBLE P1): each milestone is shown in FULL — never
    per-row prefix-sliced. Older entries beyond the tail are represented by a
    VISIBLE index pointer to journal_read (horizon preserved via pointer,
    granularity varies), never silently dropped. A journal that could not be
    read, or that kept moving while it was read, is named here too."""
    pid = sanitize_project_id(project_id)
    if not pid:
        return ""
    page_size = max(1, int(limit))
    try:
        page = _read_page(project_journal_path(pid), pid, "journal", page_size)
    except FileNotFoundError:
        return ""
    except _Moved:
        return ("- ⚠ project journal changed during capture, so no milestones are shown; "
                f"restart with journal_read(project_id='{pid}')")
    except OSError as exc:
        return (f"- ⚠ project journal unreadable ({type(exc).__name__}); "
                f"inspect with journal_read(project_id='{pid}')")
    lines = []
    if omitted := page.valid_total - len(page.rows):
        lines.append(
            f"- …[{omitted} earlier milestones; source="
            f"journal_read(project_id='{pid}'); next="
            f"journal_read(project_id='{pid}', limit={page_size}, "
            f"offset={len(page.rows)}, snapshot='{page.snapshot}') ]"
        )
    if page.unreadable:
        lines.append(
            f"- ⚠ coverage partial: {page.unreadable} unreadable journal row(s); "
            f"inspect valid rows with journal_read(project_id='{pid}')"
        )
    lines.extend(
        f"- [{str(row.get('ts') or '')[:16]}] {str(row.get('kind') or 'note')}: {str(row.get('text') or '')}"
        for row in page.rows
    )
    if page.appended:
        lines.append(
            f"- …[{page.appended} newer byte(s) appended during capture; "
            f"journal_read(project_id='{pid}') shows them]"
        )
    return "\n".join(lines)
