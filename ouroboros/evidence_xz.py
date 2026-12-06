"""Read evidence XZ payloads at a frame origin and verify their physical frame map."""
from __future__ import annotations

import hashlib
import io
import lzma
import pathlib
import threading
from bisect import bisect_right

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

    def __init__(self, path, start):
        super().__init__(open(path, "rb", buffering=0))
        self.start = start

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            offset += self.start
        return super().seek(offset, whence) - self.start

    def tell(self):
        return super().tell() - self.start


class _Cursor:
    """One decoder and its owned file, interpreted relative to a raw origin."""

    def __init__(self, path, frame):
        self.frame = frame
        self.file = _FrameFile(path, frame[1]) if frame != ORIGIN else open(path, "rb")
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

    def read_at(self, offset, size, sink, *, frame=ORIGIN):
        self._read(offset, frame, lambda stream, start: read_from(stream, start, size, sink, self.path.name))

    def read_verified(self, offset, size, sha256, *, frame=ORIGIN):
        return self._read(offset, frame,
                          lambda stream, start: verified_bytes(stream, start, size, sha256, self.path.name),
                          retry=True)

    def _read(self, offset, frame, consume, *, retry=False):
        with self._lock:
            try:
                info = self.path.stat()
                identity = (info.st_ino, info.st_dev, info.st_size, info.st_mtime_ns)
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
                    self._stream = cursor = _Cursor(self.path, frame)
                    self._identity = identity
                try:
                    return consume(cursor.stream, offset - cursor.frame[0])
                except EvidenceCorrupt:
                    if not retry or cursor.frame == ORIGIN:
                        raise
                # Drop the failed verification's traceback before decoding again, still under the lock.
                self._close()
                self._stream = cursor = _Cursor(self.path, ORIGIN)
                return consume(cursor.stream, offset)
            except Exception:
                self._close()
                raise


def _frame_chunks(file, raw_size, packed_size, name):
    """Decode exactly one XZ stream with bounded output chunks and no trailing bytes."""
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
    while not decoder.eof:
        incoming = b""
        if decoder.needs_input:
            incoming = file.read(min(packed_size, READ_CHUNK)) if packed_size else b""
            if not incoming:
                break
            packed_size -= len(incoming)
        out = decoder.decompress(incoming, max_length=READ_CHUNK)
        raw_size -= len(out)
        if raw_size < 0:
            break
        if out:
            yield out
    if raw_size or packed_size or not decoder.eof or decoder.unused_data or decoder.check != lzma.CHECK_CRC64:
        raise EvidenceCorrupt(f"evidence_corrupt: incorrect XZ frame extent: {name}")


def verify_frames(file, sidecar, frames, name):
    """One decoded walk checks exact stream boundaries and every member's original digest."""
    starts = {member["offset"] for member in sidecar["members"] if member["size"]}
    if any(raw not in starts for raw, _ in frames):
        raise EvidenceCorrupt(f"evidence_corrupt: XZ frame does not start at a member: {name}")
    ends = (*frames[1:], (sidecar["raw_total"], sidecar["packed_total"]))
    chunks = (chunk for (raw, packed), (raw_end, packed_end) in zip(frames, ends)
              for chunk in _frame_chunks(file, raw_end - raw, packed_end - packed, name))
    rest = memoryview(b"")
    consumed = 0
    try:
        for member in sorted(sidecar["members"], key=lambda item: item["offset"]):
            if member["offset"] != consumed:
                raise EvidenceCorrupt(f"evidence_corrupt: incorrect member offset: {name}")
            digest, remaining = hashlib.sha256(), member["size"]
            while remaining:
                if not rest:
                    rest = memoryview(next(chunks))
                taken = min(remaining, len(rest))
                digest.update(rest[:taken])
                rest = rest[taken:]
                remaining -= taken
                consumed += taken
            if digest.hexdigest() != member["sha256"]:
                raise EvidenceCorrupt(f"evidence_corrupt: member {member['sha256'][:12]} of {name} failed verification")
        if rest or next(chunks, None) is not None:
            raise EvidenceCorrupt(f"evidence_corrupt: extra decoded bytes: {name}")
    except (StopIteration, lzma.LZMAError, EOFError) as exc:
        raise EvidenceCorrupt(f"evidence_corrupt: pack stream unreadable: {name}") from exc
