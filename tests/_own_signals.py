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
_read = _own_start = None  # taken at the start of the session, so a test that replaces the product's readers changes nothing here


def _start_of(pid):
    """When this number's holder started, as its system counts; None: nobody holds it; 0: somebody whose start is unreadable."""
    if _WINDOWS:
        import psutil

        try:
            return _read(pid & ~3).create_time()  # Windows opens 4240 for 4242: it does not look at the last two bits
        except psutil.NoSuchProcess:
            return None
        except psutil.Error:
            return 0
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
    if not _own_start:
        return True  # not put on yet, or a system whose starts it cannot read
    start = _start_of(abs(number) or (0 if _WINDOWS else os.getpgrp()))
    return start is None or start >= _own_start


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
    if _WINDOWS:
        from psutil import Process as _read
    elif sys.platform == "darwin":
        from ouroboros.platform_darwin_abi import kernel_birth as _read
    else:
        from ouroboros.platform_process_target import proc_start_ticks as _read
    _own_start = _start_of(os.getpid())
    for name, real in _REAL.items():
        setattr(os, name, _only_to_ours(real))


def remove():
    for name, real in _REAL.items():
        setattr(os, name, real)
