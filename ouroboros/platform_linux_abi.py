"""Private Linux process handles: pidfds and the launcher's direct child.

A Linux number passes on once its process is reaped, while the descriptor stays that process's own. CPython wraps
the two calls only where it was built against new enough headers: the desktop packages up to 7.7 carry a 3.10
without them and keep it across Updates. There the kernel is asked by the calls' numbers, which are the same on
x86-64 and arm64. A kernel before 5.3, or a sandbox, may refuse descriptors altogether: that is an OSError.
"""

from __future__ import annotations

import contextlib
import errno
import os
import select
import signal
import subprocess
import sys
import threading
import time

_PIDFD_SEND_SIGNAL, _PIDFD_OPEN = 424, 434

_syscall = None  # libc's door to a call by its number, found while this module loads: no stop has to look for it
if sys.platform.startswith("linux") and sys.maxsize > 2**32 and os.uname().machine in {"x86_64", "aarch64"}:
    with contextlib.suppress(Exception):  # a Python without ctypes, or no libc to ask
        import ctypes

        _syscall = ctypes.CDLL(None, use_errno=True).syscall
        _syscall.restype = ctypes.c_long


def _call(number: int, *args: int) -> int:
    if _syscall is None:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))
    if (answer := _syscall(*map(ctypes.c_long, (number, *args)))) < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return answer


def open_pidfd(pid: int) -> int:
    """The descriptor of whoever has this number now, to be closed by the caller; no child inherits it."""
    native = getattr(os, "pidfd_open", None)
    return native(pid) if native else _call(_PIDFD_OPEN, pid, 0)


def signal_process(held: int, sig: int) -> None:
    """Signal the process of this descriptor, whoever has its number by now. ProcessLookupError: it is over."""
    native = getattr(signal, "pidfd_send_signal", None)
    native(held, sig) if native else _call(_PIDFD_SEND_SIGNAL, held, sig, 0, 0)


class HeldPid(int):
    """A POSIX number that ``platform_layer.deliver_signal`` takes, held while its bearer is measured: ``with
    HeldPid(pid) as target:``, read who it is, signal ``target``. On Linux a descriptor is opened first and the signal
    goes through it alone, so whoever gets the number after that read is not asked, nor is anybody where none can be
    had. macOS has no such descriptor: there this is the bare number."""

    held: int | None = None
    send_error: int | None = None

    def __enter__(self) -> int:
        from ouroboros import platform_layer as platform

        return self.acquire() if platform.IS_LINUX else int(self)

    def acquire(self) -> HeldPid:
        """Linux only, including a launcher's Panic. Close with __exit__ after the last request."""
        with contextlib.suppress(OSError):  # nobody has the number, or this system gives no descriptor
            self.held = open_pidfd(int(self))
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.held is not None:
            os.close(self.held)
            self.held = None

    def runs(self) -> bool:
        return self.held is not None and _ready(self.held) is False

    def ask(self, sig: int) -> None:
        self.send_error = None
        if self.held is None:
            raise OSError(f"no descriptor holds process {int(self)}: its number alone is not asked")
        try:
            signal_process(self.held, sig)
        except OSError as exc:
            self.send_error = exc.errno
            raise

    def send_unavailable(self) -> bool:
        """An unavailable syscall permits a retained group request. A denial on this target alone does not."""
        unavailable = (errno.ENOSYS, errno.EOPNOTSUPP)
        denied = (errno.EPERM, errno.EACCES)
        if self.send_error in unavailable:
            return True
        if self.send_error in denied:
            # Some containers allow pidfd_open but refuse pidfd_send_signal, even a probe of ourselves.
            with HeldPid(os.getpid()) as own:
                if own.held is not None:
                    try:
                        signal_process(own.held, 0)
                    except OSError as exc:
                        return exc.errno in unavailable + denied
        return False


def _ready(fd: int, timeout: float = 0.0) -> bool | None:
    """Whether a descriptor can be read, as a process's own can from its end on. None: everybody who could write there
    is gone and left nothing. A wait is cut at a minute; whoever has longer asks again."""
    poller = select.poll()  # select.select() refuses the high descriptors of a busy server
    poller.register(fd, select.POLLIN)
    events = poller.poll(min(max(timeout, 0.0), 60.0) * 1000)
    return (bool(events[0][1] & select.POLLIN) or None) if events else False


def _signalled(held: int, sig: int = getattr(signal, "SIGKILL", 9)) -> bool:
    """Signal a process through its own descriptor; one that is over needs none. False: this system refuses that."""
    try:
        with contextlib.suppress(ProcessLookupError):
            signal_process(held, sig)
    except OSError:
        return False
    return True


class LinuxChild:
    """The launcher's direct child. Only this owner polls (and so reaps) its private Popen.

    A signal and a nonblocking poll take turns. A sender that meets a poll leaves its request
    for that poll to service if the child is still ours. Neither a wait nor a tree walk owns
    the turn. This needs neither a pidfd nor WNOWAIT, and wait returns only after the reap.
    """

    def __init__(self, proc):
        from ouroboros import platform_layer

        self._proc, self._platform = proc, platform_layer
        self.pid, self.stdin, self.stdout = proc.pid, proc.stdin, proc.stdout
        self._turn, self._requests = threading.Lock(), []

    @property
    def returncode(self):
        return self._proc.returncode

    def owns_pid(self):
        """Check after sampling the number. A poll may be between waitpid and storing its result."""
        return not self._turn.locked() and self.returncode is None

    def _service(self, poll=False):
        # Check for a racing request *after* releasing the turn. Either we see it or its sender
        # can take the turn itself. A later sender cannot revive the authority of a reaped child.
        while (poll or self._requests) and self._turn.acquire(False):
            try:
                if poll:
                    self._proc.poll()
                    poll = False
                while self._requests:
                    graceful, receipt = self._requests.pop()
                    if self.returncode is None:
                        result = self._platform.deliver_signal(self.pid, graceful=graceful)
                        receipt.append(result in (self._platform.SIGNAL_SENT, self._platform.SIGNAL_ABSENT))
            finally:
                self._turn.release()

    def request(self, *, graceful=False) -> bool | None:
        """None if already reaped or another thread owns the reply. Panic never waits for it."""
        receipt = []
        self._requests.append((graceful, receipt))
        self._service()
        return receipt[0] if receipt else None

    def terminate(self):
        self.request(graceful=True)

    def kill(self):
        self.request()

    def poll(self):
        self._service(poll=True)
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is not None:
            return self.returncode
        deadline = time.monotonic() + timeout if timeout is not None else None
        with HeldPid(self.pid) as target:  # only a wakeup for the waiter, never needed by a sender
            while self.poll() is None:
                left = float("inf") if deadline is None else deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(self._proc.args, timeout)
                if target.held is None or not self.owns_pid() or _ready(target.held, left) is None:
                    time.sleep(min(0.05, left))
        return self.returncode
