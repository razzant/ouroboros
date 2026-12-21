"""Read evidence XZ payloads at a frame origin and verify their physical frame map."""
from __future__ import annotations

import hashlib
import io
import lzma
import os
import pathlib
import threading
from bisect import bisect_right
from contextlib import suppress

from ouroboros.utils import file_identity

READ_CHUNK = 1 << 20
FRAME_KEY = "xz_frames"
ORIGIN = (0, 0)


class EvidenceCorrupt(ValueError):
    """``evidence_corrupt``: a located pack member failed verification; never empty bytes."""


def frame_map(sidecar):
    """Validated optional stream starts, in both uncompressed and compressed bytes."""
    rows = sidecar.get(FRAME_KEY)
    if not isinstance(rows, list) or len(rows) < 2:
        return ()
    points = []
    for pair in rows:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(n) is not int for n in pair):
            return ()
        raw, packed = pair
        if not (0 <= raw < sidecar["raw_total"] and 0 <= packed < sidecar["packed_total"]):
            return ()
        if points and (raw <= points[-1][0] or packed <= points[-1][1]):
            return ()
        points.append((raw, packed))
    return tuple(points) if points[0] == ORIGIN else ()


def frame_at(frames, offset):
    return frames[bisect_right(frames, offset, key=lambda pair: pair[0]) - 1] if frames else ORIGIN


def read_from(stream, offset, size, sink, name):
    """Read a complete range even when the producer's file ends early."""
    try:
        stream.seek(offset)
        while size:
            chunk = stream.read(min(size, READ_CHUNK))
            if not chunk:
                raise EvidenceCorrupt(f"evidence_corrupt: pack stream ends early: {name}")
            size -= len(chunk)
            sink(chunk)
    except (lzma.LZMAError, EOFError) as exc:
        raise EvidenceCorrupt(f"evidence_corrupt: pack stream unreadable: {name}") from exc


class _FrameFile(io.BufferedReader):
    """Expose the compressed frame start as byte zero, including on decoder rewinds."""

    def __init__(self, raw, start):
        super().__init__(raw)
        self.start = start

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            offset += self.start
        return super().seek(offset, whence) - self.start

    def tell(self):
        return super().tell() - self.start


class _Cursor:
    """One decoder and its owned file, interpreted relative to a raw origin."""

    def __init__(self, path, frame, opener=None):
        self.frame = frame
        if opener is None:
            self.file = (_FrameFile(open(path, "rb", buffering=0), frame[1]) if frame != ORIGIN else open(path, "rb"))
        else:
            opened = opener()
            self.file = _FrameFile(opened.detach(), frame[1]) if frame != ORIGIN else opened
        try:
            self.file.seek(0)
            self.stream = lzma.LZMAFile(self.file, "rb")
        except BaseException:
            self.file.close()
            raise

    def close(self):
        try:
            self.stream.close()
        finally:
            self.file.close()


def verified_bytes(stream, offset, size, sha256, name):
    parts = []
    read_from(stream, offset, size, parts.append, name)
    raw = b"".join(parts)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha256:
        raise EvidenceCorrupt(f"evidence_corrupt: member {sha256[:12]} of {name} failed verification")
    return raw


class PackReader:
    """Keep a locked forward cursor and its frame origin across lookups."""

    def __init__(self, path):
        self._identity = self._stream = None
        self.path = pathlib.Path(path)
        self._lock = threading.Lock()

    def _close(self):
        cursor, self._stream = self._stream, None
        if cursor is not None:
            cursor.close()

    def __del__(self):
        self._close()

    def close(self):
        with self._lock:
            self._close()

    def position_if_idle(self) -> int | None:
        if self._lock.acquire(blocking=False):
            try:
                if (cursor := self._stream) is not None:
                    return cursor.frame[0] + cursor.stream.tell()
            finally:
                self._lock.release()
        return None

    def read_at(self, offset, size, sink, *, frame=ORIGIN):
        self._read(offset, frame, lambda stream, start: read_from(stream, start, size, sink, self.path.name))

    def read_verified(self, offset, size, sha256, *, frame=ORIGIN, witnessed=None, opener=None):
        def read(stream, start):
            # Sample the decoder's descriptor, not another file the pathname might name. A changing file
            # may still yield valid bytes, but does not lend its placement to another read.
            before = None
            if witnessed is not None:
                with suppress(OSError):
                    before = file_identity(os.fstat(stream.fileno()))
            raw = verified_bytes(stream, start, size, sha256, self.path.name)
            if before is not None:
                with suppress(OSError):
                    if before == self._identity == file_identity(os.fstat(stream.fileno())):
                        witnessed(before)
            return raw

        return self._read(offset, frame, read, retry=True, opener=opener)

    def _read(self, offset, frame, consume, *, retry=False, opener=None):
        with self._lock:
            try:
                identity = file_identity(self.path.stat())
                cursor = self._stream
                if cursor is not None and (cursor.file.closed or identity != self._identity):
                    self._close()
                    cursor = None
                if cursor is not None and frame[0] <= cursor.frame[0] <= offset:
                    # A SHA-only lookup through an older index may not carry the frame we already know.
                    frame = cursor.frame
                position = cursor.frame[0] + cursor.stream.tell() if cursor is not None else -1
                # At the hinted frame's exact start a new cursor decodes the same bytes and keeps repeats inside it.
                if cursor is None or position < frame[0] or (
                        cursor.frame != frame and (position > offset or position == frame[0])):
                    self._close()
                    self._stream = cursor = _Cursor(self.path, frame, opener)
                    self._identity = identity
                try:
                    return consume(cursor.stream, offset - cursor.frame[0])
                except EvidenceCorrupt:
                    if not retry or cursor.frame == ORIGIN:
                        raise
                # Drop the failed verification's traceback before decoding again, still under the lock.
                self._close()
                self._stream = cursor = _Cursor(self.path, ORIGIN, opener)
                return consume(cursor.stream, offset)
            except Exception:
                self._close()
                raise
