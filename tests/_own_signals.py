"""A test's signal reaches only what its own run started (#6548).

Tests give a worker a made-up process number, and a replacement that misses one caller lets the product's real stop
signal it. The number can be anyone's: another program on a developer's machine, the runner itself in CI. So while
pytest runs, ``os.kill``, ``os.killpg``, ``taskkill`` and Linux's ``pidfd_open``, whose descriptor takes a signal too,
answer for a process older than this one as the system does when nobody has the number. Whatever a test starts is
younger, and the real signal ends it.

Not held back: a stranger born during the run, a group whose leader has ended, a kill through a Windows handle opened by
number (``OpenProcess``), what a child process of a test signals by itself, and ``taskkill`` in a run against live data,
where conftest wraps no child. Held back by mistake: the signal to a child born after macOS or Windows set its
clock back by more than this process had lived. Such a child stays, and the test that ends it turns red.
"""
import errno
import functools
import os
import pathlib
import sys
import types

_WINDOWS = os.name == "nt"
_REAL = {(os, name): getattr(os, name) for name in ("kill", "killpg", "pidfd_open") if hasattr(os, name)}
_open, _get, _close = os.open, os.read, os.close  # taken now: a test that replaces one keeps no signal from its own child
_group = getattr(os, "getpgrp", lambda: 4)  # Windows has none: 0 is a whole console there, and process 4, the system's, answers
_own_pid, _own_start, _read = os.getpid(), None, None

if _WINDOWS:
    from _winapi import CloseHandle, OpenProcess
    from ctypes import WinDLL, byref, c_void_p
    from ctypes.wintypes import FILETIME

    _times_of = WinDLL("kernel32").GetProcessTimes


def _linux_start(pid):
    """Field 22 of ``/proc/<pid>/stat``, in ticks since the boot; 0 if it is not there to be read."""
    try:
        stat = _open(f"/proc/{pid}/stat", os.O_RDONLY)
    except OSError:
        return 0
    try:
        return int(_get(stat, 4096).rpartition(b")")[2].split()[19])
    except (OSError, IndexError, ValueError):
        return 0
    finally:
        _close(stat)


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
        _REAL[os, "kill"](pid, 0)
    except ProcessLookupError:
        return None
    except OSError:
        pass
    return 0


def _ours(number):
    """A group answers by its leader, 0 by that of the test's own group, and -1, everyone, by the system's first process."""
    pid = abs(number) or _group()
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


def _only_ours_opened(real):
    @functools.wraps(real)
    def opened(pid, flags=0):
        if isinstance(pid, int) and not _ours(pid):
            raise _nobody()
        return real(pid, flags)
    return opened


def _only_ours_called(real):
    """The product's door to a system call by its number: 434 is ``pidfd_open``, for a Python that has none."""
    @functools.wraps(real)
    def call(number, *args):
        if number == 434 and not _ours(args[0]):
            raise _nobody()
        return real(number, *args)
    return call


_GUARDS = {"pidfd_open": _only_ours_opened, "_call": _only_ours_called}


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
        from ouroboros import platform_darwin_abi as darwin

        # The product's reader over a copy of its module: a test that plays another system there blinds nobody here.
        _read = types.FunctionType(darwin.kernel_birth.__code__, dict(vars(darwin)))
    elif not _WINDOWS:
        from ouroboros import platform_linux_abi as linux

        _read = _linux_start
        _REAL.setdefault((linux, "_call"), linux._call)
    _own_start = _start_of(_own_pid)
    for (module, name), real in _REAL.items():
        setattr(module, name, _GUARDS.get(name, _only_to_ours)(real))


def remove():
    global _own_start
    _own_start = None
    for (module, name), real in _REAL.items():
        setattr(module, name, real)
