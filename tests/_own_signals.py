"""A test's signal reaches only what its own run started (#6548).

Tests give a worker a made-up process number, and a replacement that misses one caller lets the product's real stop
signal it. The number can be anyone's: another program on a developer's machine, the runner itself in CI. So while
pytest runs, ``os.kill``, ``os.killpg`` and ``taskkill`` answer for a process older than this one as the system does
when nobody has the number. Whatever a test starts is younger, and the real signal ends it.

Not held back: a stranger born during the run, a group whose leader has ended, a kill through a handle opened by number
(``pidfd_open``, ``OpenProcess``), and what a child process of a test signals by itself.
"""
import errno
import functools
import os
import pathlib
import sys

_WINDOWS = os.name == "nt"
_REAL = {name: getattr(os, name) for name in ("kill", "killpg") if hasattr(os, name)}
_own_pid, _own_start, _read = os.getpid(), None, None  # taken before the first test: one that replaces a reader changes nothing here

if _WINDOWS:
    from _winapi import CloseHandle, OpenProcess
    from ctypes import WinDLL, byref, c_void_p
    from ctypes.wintypes import FILETIME

    _times_of = WinDLL("kernel32").GetProcessTimes


def _start_of(pid):
    """When this number's holder started, as its system counts; None: nobody holds it; 0: somebody whose start is unreadable."""
    if _WINDOWS:
        try:
            handle = OpenProcess(0x1000, False, pid)  # as a kill would: Windows opens 4240 for 4242 too
        except OSError as refused:
            return None if refused.winerror == 87 else 0
        times = [FILETIME() for _ in range(4)]
        known = _times_of(c_void_p(handle), *map(byref, times))
        CloseHandle(handle)
        return times[0].dwHighDateTime << 32 | times[0].dwLowDateTime if known else 0
    if start := _read(pid):
        return start if isinstance(start, int) else start[0] * 10**6 + start[1]  # Linux ticks; macOS seconds and microseconds
    try:
        _REAL["kill"](pid, 0)
    except ProcessLookupError:
        return None
    except OSError:
        pass
    return 0


def _ours(number):
    """A group answers by its leader, 0 is the test's own group, and -1, everyone, by the first process of the system."""
    pid = abs(number) or (0 if _WINDOWS else os.getpgrp())
    if not _own_start or pid == _own_pid:  # not put on yet, or a system whose starts it cannot read
        return True
    start = _start_of(pid)
    return start is None or start > _own_start  # a Linux tick is 10 ms, and no test starts anything in this process's first one


def _nobody():
    if _WINDOWS:
        return OSError(0, "The parameter is incorrect", None, 87)
    return ProcessLookupError(errno.ESRCH, "No such process among those this test run started (tests/_own_signals.py)")


def _only_to_ours(real):
    @functools.wraps(real)
    def send(number, signum, /):
        asks = signum == 0 and not _WINDOWS  # there signal 0 is Ctrl-C for a whole console
        if not asks and isinstance(number, int) and not _ours(number):
            raise _nobody()
        return real(number, signum)
    return send


def command(argv):
    """``argv``, or for a ``taskkill`` of a stranger a command that ends as taskkill does when nobody has the number."""
    if _WINDOWS and isinstance(argv, (list, tuple)) and argv and pathlib.PurePath(str(argv[0])).stem.lower() == "taskkill":
        words = [str(word) for word in argv]
        if any(word.upper() == "/PID" and number.isdigit() and not _ours(int(number)) for word, number in zip(words, words[1:])):
            return ["cmd", "/d", "/c", "exit 128"]
    return argv


def install():
    global _read, _own_start
    if sys.platform == "darwin":
        from ouroboros.platform_darwin_abi import kernel_birth as _read
    elif not _WINDOWS:
        from ouroboros.platform_process_target import proc_start_ticks as _read
    _own_start = _start_of(_own_pid)
    for name, real in _REAL.items():
        setattr(os, name, _only_to_ours(real))


def remove():
    for name, real in _REAL.items():
        setattr(os, name, real)
