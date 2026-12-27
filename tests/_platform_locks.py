"""One lock file whose creates and evictions are refused as Windows refuses them, staged on any host."""

import os
import pathlib
import time
from types import SimpleNamespace

from ouroboros import platform_layer as platform


def refuse_creates(monkeypatch, lock, refusals, left=None, *, windows=True):
    """Refuse the first ``refusals`` creates of ``lock`` with errno 13, as Windows does while a deletion finishes; the
    probe then finds no file, or one with the bytes ``left``. Every owner but 424242 is alive, and the name tier needs
    no Windows handle. On the lock's clock each open of the file takes a second. Returns the creates and sleeps as
    they come."""
    seen, opened, now = [], os.open, [0.0]

    def refusing(path, flags, *args, **kwargs):
        if str(path) != str(lock):
            return opened(path, flags, *args, **kwargs)
        now[0] += 1
        if flags & os.O_CREAT:
            seen.append("create")
            if seen.count("create") <= refusals:
                if left is not None:
                    lock.write_bytes(left)
                raise PermissionError(13, "Permission denied")
        return opened(path, flags, *args, **kwargs)

    def sleep(seconds):
        seen.append("sleep")
        now[0] += seconds

    clock = SimpleNamespace(time=time.time, monotonic=lambda: now[0], sleep=sleep)
    for name, value in (("IS_WINDOWS", windows), ("kernel_file_locks_enforced", lambda path: False),
                        ("file_unlock", lambda fd: None), ("pid_is_alive", lambda pid: pid != 424242),
                        ("pid_provably_gone", lambda pid: pid == 424242), ("time", clock)):
        monkeypatch.setattr(platform, name, value)
    monkeypatch.setattr(os, "open", refusing)
    return seen


def refuse_evictions(monkeypatch, lock, refusals):
    """Refuse the first evictions of a stale ``lock``, one per ``(errno, winerror)`` of ``refusals``. Errno 2 is another
    reclaimer that was first: the file is really gone. Patches ``Path.unlink``, which on Python 3.10 does not see a
    patched ``os.unlink``."""
    left, unlink = list(refusals), pathlib.Path.unlink

    def refusing(path, missing_ok=False):
        if path != lock or not left:
            return unlink(path, missing_ok)
        code, winerror = left.pop(0)
        if code == 2:
            unlink(path)
            return unlink(path, missing_ok)
        error = OSError(code, os.strerror(code))
        error.winerror = winerror
        raise error

    monkeypatch.setattr(pathlib.Path, "unlink", refusing)
