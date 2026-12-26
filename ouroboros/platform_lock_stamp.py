"""Owner stamps for temporary lock files. A completed stamp permits a probe, never a takeover by itself."""

import os
import re


def _marker(windows: bool) -> bytes:
    return b"ouroboros_lockfileex=won" if windows else b"ouroboros_flock=won"


def prepare(stamp: bytes, *, birth: str, mark: bool, windows: bool) -> tuple[bytes, int]:
    """Keep pid and optional birth first, ahead of any free-form target. Zero means no slot."""
    pid = re.match(rb"pid=\d+", stamp)
    if not pid:
        return stamp, 0
    head = pid[0] + (f" birth={birth}".encode() if birth else b"")
    tail = stamp[pid.end():]
    if not mark or not tail.startswith(b" "):
        return head + tail, 0
    pending = _marker(windows)[:-3] + b"..."
    return head + b" " + pending + tail, len(head) + 1


def complete(fd: int, slot: int, *, windows: bool) -> None:
    """Only after a verified hold and a full initial write. A short fill cannot spell 'won'."""
    marker = _marker(windows)
    if not windows:
        os.pwrite(fd, marker, slot)
        return
    # Windows has no pwrite. The descriptor is still private to the acquiring thread.
    end = os.lseek(fd, 0, os.SEEK_CUR)
    os.lseek(fd, slot, os.SEEK_SET)
    try:
        os.write(fd, marker)
    finally:
        os.lseek(fd, end, os.SEEK_SET)


def read(header: bytes, *, windows: bool) -> tuple[int, str, bool]:
    """Decode the bounded first line. A path in the target tail cannot supply owner fields."""
    fields = header.partition(b"\n")[0].partition(b" target=")[0].split()
    pid = ([int(f[4:]) for f in fields if f.startswith(b"pid=") and f[4:].isdigit()] or [0])[-1]
    has_birth = len(fields) > 1 and fields[1].startswith(b"birth=")
    birth = fields[1][6:].decode("ascii", "replace") if has_birth else ""
    slot = 2 if windows and has_birth else 1
    return pid, birth, len(fields) > slot and fields[slot] == _marker(windows)
