"""Owner stamps for temporary lock files. A completed stamp permits a probe, never a takeover by itself."""

import contextlib
import os
import re


def _marker(windows: bool) -> bytes:
    return b"ouroboros_lockfileex=won" if windows else b"ouroboros_flock=won"


def prepare(stamp: bytes, *, birth: str, mark: bool, windows: bool) -> tuple[bytes, int]:
    """Keep pid and optional birth first, ahead of any free-form target. Zero means no slot."""
    pid = re.match(rb"pid=\d+(?=\s|$)", stamp)
    if not pid:
        return stamp, 0
    head = pid[0] + (f" birth={birth}".encode() if birth else b"")
    tail = stamp[pid.end():]
    if not mark:
        return head + tail, 0
    pending = _marker(windows)[:-3] + b"..."
    return head + b" " + pending + tail, len(head) + 1


def write_all(fd: int, data: bytes) -> bool:
    """Continue a short write only while the descriptor makes progress."""
    while data:
        count = os.write(fd, data)
        if not count:
            return False
        data = data[count:]
    return True


def complete(fd: int, slot: int, *, windows: bool) -> bool:
    """Record a kernel win on a fully written stamp. A short fill cannot spell 'won'."""
    marker = _marker(windows)
    try:
        if not windows:
            return os.pwrite(fd, marker, slot) == len(marker)
        # Windows has no pwrite. The descriptor is still private to the acquiring thread.
        end = os.lseek(fd, 0, os.SEEK_CUR)
        os.lseek(fd, slot, os.SEEK_SET)
        try:
            return write_all(fd, marker)
        finally:
            os.lseek(fd, end, os.SEEK_SET)
    except OSError:
        return False


def retire(fd: int) -> None:
    """Restore age expiry on an unmarked file we created, never a successor at the path."""
    with contextlib.suppress(OSError):
        os.ftruncate(fd, 0)


def read(header: bytes, *, windows: bool) -> tuple[int, str, bool]:
    """Decode the bounded first line. A path in the target tail cannot supply owner fields."""
    fields = header.partition(b"\n")[0].partition(b" target=")[0].split()
    pid = ([int(f[4:]) for f in fields if f.startswith(b"pid=") and f[4:].isdigit()] or [0])[-1]
    has_birth = len(fields) > 1 and fields[1].startswith(b"birth=")
    birth = fields[1][6:].decode("ascii", "replace") if has_birth else ""
    slot = 2 if windows and has_birth else 1
    return pid, birth, len(fields) > slot and fields[slot] == _marker(windows)


def stamped_pid(path: os.PathLike) -> str:
    """For diagnostics only. The stamp can change between a refused acquisition and this read."""
    with contextlib.suppress(OSError), open(path, "rb", buffering=0) as stream:
        pid, _, _ = read(stream.read(512), windows=os.name == "nt")
        if pid:
            return str(pid)
    return "unknown"
