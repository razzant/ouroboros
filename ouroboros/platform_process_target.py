"""Native process observations and retained targets behind the public platform layer.

Capture pins an authorized process for later requests. A tracked POSIX child
also retains its waitable status so its group number cannot be recycled. A
retiring Windows Job's members, and a Windows tree that is being ended, stay
held until each process has signalled. A pool worker on Linux is held from its
launch (``hold_child``).
Signals by number stay in platform_layer; these witnesses own their lifetime.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import re
import signal
import socket
import subprocess
import threading
from pathlib import Path
from time import monotonic, sleep
from typing import Any

from ouroboros.platform_linux_abi import HeldPid, _ready, _signalled, open_pidfd, signal_process


_TREE_SIGNALS = contextvars.ContextVar("tree_signals", default=None)


@contextlib.contextmanager
def capture_tree_signals(roots):
    """Which measured processes actually took this caller's force signal, by tree root and birth.

    A stop's outstanding targets include processes it never asked. Keep delivery separate, in memory
    only for the requested roots. The caller must still prove exit.
    """
    signals = {pid: {} for pid in roots}
    token = _TREE_SIGNALS.set(signals)
    try:
        yield signals
    finally:
        _TREE_SIGNALS.reset(token)


def linux_process_stat(pid: int) -> tuple[int, list[bytes]]:
    """Start ticks (field 22) and the suffix from state onward, read from one Linux stat record."""
    pid = int(pid)
    path = Path("/proc") / str(pid) / "stat"
    head, separator, suffix = path.read_bytes().rpartition(b")")  # comm can contain ')'
    if not separator or not head.startswith(f"{pid} (".encode("ascii")):
        raise ValueError("invalid /proc stat header")
    fields = suffix.split()
    return int(fields[19]), fields


def proc_start_ticks(pid: int) -> int:
    """Boot-relative start time (``/proc/<pid>/stat`` field 22), or 0 when it cannot be read."""
    try:
        return linux_process_stat(pid)[0]
    except (OSError, ValueError, IndexError):
        return 0


def linux_process_children() -> dict[int, list[int]] | None:
    """Parent to children from ``/proc``, for a Linux image without ``ps``. A process that ended during the walk is
    skipped; one that is there and cannot be read makes the whole answer unknown, as a failed ``ps`` does."""
    children: dict[int, list[int]] = {}
    try:
        for name in filter(str.isdigit, os.listdir("/proc")):
            with contextlib.suppress(FileNotFoundError, ProcessLookupError):
                children.setdefault(int(linux_process_stat(int(name))[1][1]), []).append(int(name))
    except (OSError, ValueError, IndexError):
        return None
    return children or None


def windows_process_table(among: Any = None) -> dict[int, tuple[int, float | None]] | None:
    """Each Windows process with its parent's number and its own start; None when the table cannot be read. All parents
    come from one snapshot, the one ``psutil.Process.children`` walks: a process asked for its own costs a snapshot each.
    ``among``: only these numbers and what leads down from them, since a start another account hides costs a query of the
    whole system. A start is None where it could not be read, and where a second snapshot no longer shows the number
    under that parent: it may be another process's start, and nothing else would tell."""
    try:
        import psutil

        parents, starts = psutil._ppid_map(), {}
        if os.getpid() not in parents:
            return None  # an empty snapshot is a failed one
        below = set(parents if among is None else among)
        while further := {pid for pid, parent in parents.items() if parent in below} - below:
            below |= further
        for pid in below & parents.keys():
            with contextlib.suppress(Exception):
                starts[pid] = psutil.Process(pid).create_time()
        again = psutil._ppid_map()
        return {pid: (parents[pid], starts.get(pid) if again.get(pid) == parents[pid] else None)
                for pid in below & parents.keys()}
    except Exception:
        return None


def windows_process_children() -> dict[int, list[int]] | None:
    """Parent to children on Windows. A child keeps its parent's number after that parent ended, and the number passes
    on, so a child older than whoever holds it now is not that process's own. A start nobody could read refutes nothing
    here; what ends a tree asks for proof (``windows_end_tree``)."""
    if (table := windows_process_table()) is None:
        return None
    children: dict[int, list[int]] = {}
    for pid, (parent, born) in table.items():
        older = table.get(parent, (0, None))[1]
        if not (born and older and born < older):
            children.setdefault(parent, []).append(pid)
    return children


def windows_end_process(pid: int, birth: str) -> str:
    """Force the end of the one Windows process that bears ``birth``, read from the very handle that ends it: between
    two opens the number can pass to another process. Answers like ``platform_layer.deliver_signal``."""
    from ouroboros import platform_layer as platform

    if pid <= 0 or pid == os.getpid() or not birth:
        return platform.SIGNAL_FAILED
    try:
        import _winapi

        handle = _winapi.OpenProcess(0x1001, False, int(pid))  # PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION
        try:
            if (held := platform._windows_handle_birth(handle)) != birth:
                return platform.SIGNAL_ABSENT if held else platform.SIGNAL_FAILED
            _winapi.TerminateProcess(handle, 1)
        finally:
            _winapi.CloseHandle(handle)
    except OSError as exc:  # ERROR_INVALID_PARAMETER: no such pid. An exited process refuses its end too: not denied
        code = getattr(exc, "winerror", None)
        return (platform.SIGNAL_ABSENT if code == 87 or platform.pid_provably_gone(pid) else
                platform.SIGNAL_DENIED if code == 5 else platform.SIGNAL_FAILED)
    return platform.SIGNAL_SENT


_START_SLACK = 1e-5  # seconds: more than psutil's floating point loses of a FILETIME, less than any number passes on in


class _WindowsTree:
    """One Windows process and what it started, each held by an open handle once proven. Windows gives a number away
    only after the last handle to its process closed, so every number in here is still its own while this looks, ends
    and waits, whatever has exited meanwhile. ``taskkill /T`` holds nothing and follows a number to its next owner.
    What may be of this tree and is not proven is never signalled and never forgotten: ``unheld`` keeps it, exited or
    not, since only its number still tells whose the processes it started are."""

    def __init__(self, pid: int) -> None:
        self.pid, self.birth, self.turn, self.whole = pid, "", threading.Lock(), False  # ``birth``: as its handle showed it
        self.own: Any = None  # the Popen or Process of a child of ours: while it is kept here, its handle stays open
        self.asked: set[int] = set()  # whose end the latest attempt requested
        self.held: dict[int, tuple[Any, int, int]] = {}  # pid -> handle, FILETIME, parent; the root first, then each after its parent
        self.unheld: dict[tuple[int, float | None], int] = {}  # (pid, start or None) -> parent
        self.adrift = False  # the latest table still showed one of ``unheld``: it could start more before it ends
        self.before: Any = None  # what has to be on record before anybody here is asked; None once it is, or if nothing

    @staticmethod
    def born(handle: Any) -> tuple[str, int]:
        """The birth an open handle shows, and its exact FILETIME; ("", 0) when it cannot be read."""
        from ouroboros import platform_layer as platform
        from ouroboros.process_identity import birth_identity

        kind, *filetime = birth_identity(read := platform._windows_handle_birth(handle)) or ("",)
        return (read, int(filetime[0])) if kind == "windows" else ("", 0)

    def since(self, pid: int) -> float:
        """A held one's start in the table's seconds."""
        return (self.held[pid][1] - 116_444_736_000_000_000) / 10_000_000  # FILETIME counts from 1601

    def adopt(self, own: Any) -> bool:
        """Hold the root by the handle its starter keeps: proof of its own, whether its birth can be read or not."""
        handle = getattr(own, "_handle", None) or getattr(own, "sentinel", None)  # a Popen's; a multiprocessing.Process's
        if handle:
            self.own, self.held[self.pid] = own, (handle, 0, 0)
        return bool(handle)

    def bears(self, birth: str) -> bool:
        """Whether the held root is the process of ``birth`` ("": whoever this holds). An unread start is tried again."""
        handle, began, parent = self.held[self.pid]
        if not began:
            self.birth, began = self.born(handle)
            self.held[self.pid] = (handle, began, parent)
        return birth in ("", self.birth)

    def hold(self, pid: int, parent: int, *, birth: str = "", start: float = 0.0) -> bool | None:
        """Open ``pid`` and keep it, if the handle itself shows the ``birth``, or the table's ``start`` and no earlier a
        birth than its parent's. False: that very process is older than its parent, so never its child. None: unproven."""
        import _winapi

        try:
            handle = _winapi.OpenProcess(0x101001, False, int(pid))  # SYNCHRONIZE | TERMINATE | QUERY_LIMITED_INFORMATION
        except OSError:
            return None
        read, began = self.born(handle)
        older = not birth and began < self.held[parent][1]  # exact, both from handles
        self.held[pid] = (handle, began, parent)
        same = bool(began) and (read == birth if birth else abs(self.since(pid) - start) <= _START_SLACK)
        if same and not older:
            if pid == self.pid:
                self.birth = read
            return True
        del self.held[pid]
        _winapi.CloseHandle(handle)
        return False if same else None

    def runs(self, pid: int) -> bool:
        import _winapi

        return _winapi.WaitForSingleObject(self.held[pid][0], 0) != 0  # only its signal proves an exit

    def spared(self, exclude: set) -> set[int]:
        """The ``exclude`` roots with their held branches."""
        spared = set(exclude)
        for pid, (_handle, _birth, parent) in self.held.items():
            if parent in spared:
                spared.add(pid)
        return spared

    def running(self, exclude: set) -> list[int]:
        """The held ones that still run, children first, without the branch of an ``exclude`` root."""
        spared = self.spared(exclude)
        return [pid for pid in reversed(self.held) if pid not in spared and self.runs(pid)]

    def descends(self, table: dict, parent: int, start: float | None) -> bool | None:
        """What a row's parent number says of it: True, a held process's child (its handle has the last word); None, it
        may be of this tree; False, it is not. A start nobody could read, its own or the root's, neither proves nor
        refutes."""
        if start is not None and start < self.since(self.pid) - _START_SLACK:
            return False  # older than the root
        if parent in self.held and (start is None or not self.held[parent][1]):
            return None
        if parent in self.held and start >= self.since(parent) - _START_SLACK:
            return True
        heir_parent, heir = table.get(parent, (0, None))
        for (pid, began), above in self.unheld.items():
            if pid != parent:
                continue
            if start is None or heir is None:
                passed = False
            else:  # the number has gone on to another process, and that one started this row's
                passed = start > heir and (heir_parent != above if began is None else heir > began + _START_SLACK)
            if not passed and (start is None or began is None or start >= began - _START_SLACK):
                return None
        return False

    def judge(self, table: dict, pid: int, parent: int, start: float | None) -> None:
        """Hold a row's process once it is proven ours, keep it in ``unheld`` while it may be, drop what it refutes."""
        ours = self.descends(table, parent, start)
        if ours:
            ours = self.hold(pid, parent, start=start)
        if ours is None:
            self.unheld[pid, start] = parent
            return
        self.unheld.pop((pid, start), None)
        if start is not None and start < self.since(parent if parent in self.held else self.pid) - _START_SLACK:
            self.unheld.pop((pid, None), None)  # its start can be read now: it was there before its parent, or the root

    def look(self, exclude: set) -> bool:
        """Hold whatever the table shows to be ours. False: something may be ours that could not be held, or the table
        could not be read. While the root's own start is unread no row can be told from a child of its number's earlier
        owner: each stays in ``unheld`` with all below it, for once one between them has exited nothing else shows them."""
        if (table := windows_process_table({*self.held, *(pid for pid, _start in self.unheld)})) is None:
            return False
        self.bears("")  # an unread start of the root is tried again
        oldest = self.since(self.pid) - _START_SLACK
        self.unheld = {key: parent for key, parent in self.unheld.items() if key[1] is None or key[1] >= oldest}
        spared, settled = self.spared(exclude), False
        rows = [(pid, *row) for pid, row in table.items() if pid not in spared and row[0] not in spared]
        for _depth in range(len(rows) + 1):  # each pass reaches one step further down, or drops one that hung on a refuted one
            before = len(self.held), set(self.unheld)
            for pid, parent, start in rows:
                if pid not in self.held:
                    self.judge(table, pid, parent, start)
            numbers = {*self.held, *(pid for pid, _start in self.unheld)}
            self.unheld = {key: parent for key, parent in self.unheld.items() if parent in numbers}
            if settled := before == (len(self.held), set(self.unheld)):
                break
        self.adrift = not settled or any(
            pid not in self.held and (pid, start) in self.unheld for pid, _parent, start in rows)
        return not self.adrift

    def ask(self, pid: int) -> bool:
        import _winapi

        try:
            _winapi.TerminateProcess(self.held[pid][0], 1)
        except OSError:
            return not self.runs(pid)
        if (signals := _TREE_SIGNALS.get()) and self.pid in signals:
            signals[self.pid][pid] = f"win-filetime:{self.held[pid][1]}"
        return True

    def cleared(self) -> bool:
        """Whether anybody here may be asked: what this stop, or an earlier one, wants on record first is there."""
        if self.before is not None and self.before():
            self.before = None
        return self.before is None

    def end(self, exclude: set, deadline: float, force: bool) -> bool:
        self.asked = set()
        if force and self.runs(self.pid) and not self.cleared():
            return False
        if force and self.ask(self.pid):
            self.asked.add(self.pid)
        while True:
            quiet, known = not self.adrift and not self.running(exclude), len(self.held)
            sure = self.look(exclude)
            if quiet and sure and known == len(self.held):
                return True  # a table read after the last of them, proven or not, had exited shows nobody more
            due = [pid for pid in self.running(exclude) if pid not in self.asked] if sure or force else []
            if due and not self.cleared():
                return False
            for pid in due:
                if self.ask(pid):
                    self.asked.add(pid)
                elif not force:
                    return False
            if monotonic() >= deadline:
                return False
            sleep(0.05)

    def close(self) -> None:
        while self.held:
            import _winapi

            pid, (handle, *_rest) = self.held.popitem()
            if pid != self.pid or self.own is None:  # the starter's own handle is the starter's to close
                _winapi.CloseHandle(handle)
        self.own = None


# The trees a stop of this process asked for and has not seen end whole, by root: while its handle is open that number
# is nobody else's. The handles are all that still proves what an exited root started; the durable rows stay with their
# own owners.
_OWED_TREES: dict[int, _WindowsTree] = {}


def windows_end_tree(pid: int, birth: str, exclude: Any = (), *, wait: float = 2.0, force: bool = False,
                     own: Any = None, before: Any = None) -> bool:
    """End the Windows process that bears ``birth`` and all it started, each through the handle that proved it. True only
    once a table read after the last exit shows nothing more. Without ``force`` nobody ends while anything is in doubt,
    and the root goes last, so a refused branch keeps it running. ``force`` asks the root at once, before any table is
    read, then whatever is proven. ``exclude`` roots keep their own branches. ``own``: the Popen or Process by which its
    caller holds the root; its handle proves the root without a ``birth``, and while that birth stays unread ``force``
    ends the root alone. ``before`` is called once, right before the first request, and answers whether it may be made:
    a caller puts on record there that this tree may stay unfinished. It stays with the tree until then, for whichever
    attempt asks first. A tree not seen to end whole stays held for the next attempt (``windows_tree_owed``), its root
    exited or not."""
    spared, deadline = {*map(int, exclude), os.getpid()}, monotonic() + wait
    if pid <= 0 or pid in spared or not (birth or own is not None or windows_tree_owed(pid)):
        return False
    while True:
        tree = _OWED_TREES.setdefault(pid, _WindowsTree(pid))
        if not tree.turn.acquire(timeout=max(0.0, deadline - monotonic())):
            return False  # another stop is on it
        if tree.whole or _OWED_TREES.get(pid) is tree:
            break
        tree.turn.release()  # that stop could not hold it and let it go: a newer attempt may be on record by now
    try:
        if not tree.whole and (tree.held or own is not None and tree.adopt(own) or birth and tree.hold(pid, 0, birth=birth)):
            tree.before = tree.before if before is None else before
            tree.whole = tree.bears(birth) and tree.end(spared, deadline, force)
        return tree.whole and birth in ("", tree.birth)
    finally:
        if tree.whole or not tree.held:
            if _OWED_TREES.get(pid) is tree:
                del _OWED_TREES[pid]
            tree.close()
        tree.turn.release()


def windows_tree_owed(pid: int) -> bool:
    """Whether a stop of this process asked for the tree of ``pid`` and has not seen it end whole; never on POSIX."""
    return pid in _OWED_TREES


def windows_boot_id() -> int:
    """Which start of this computer runs now, as Windows counts them; 0 where it does not say. The kernel shows the count
    to every process read-only (``KUSER_SHARED_DATA.BootId``) and sets it once a start, whatever the clock does later. It
    is compared for equality alone: under another number nothing that ran under this one is left."""
    if os.name != "nt":
        return 0
    from ouroboros import platform_layer as platform

    kernel, boot = platform._kernel32, platform.ctypes.c_uint32()
    read = kernel.ReadProcessMemory(kernel.GetCurrentProcess(), 0x7FFE02C4, platform.ctypes.byref(boot), 4, None)
    return int(boot.value) if read else 0


def windows_tree_asked(pid: int) -> bool:
    """Whether the latest attempt on such a tree requested anybody's end: only its exit is unconfirmed, then."""
    return (tree := _OWED_TREES.get(pid)) is not None and bool(tree.asked)


def windows_end_owed(exclude: Any = (), *, wait: float = 2.0, force: bool = False) -> list[int]:
    """Try every such tree once more, all within one ``wait``; the roots still owed. An ``exclude`` root is neither tried
    nor named, and its tree stays held for a call that does not spare it."""
    spared, deadline = set(map(int, exclude)), monotonic() + wait
    return [pid for pid in list(_OWED_TREES) if pid not in spared
            and not windows_end_tree(pid, "", exclude, wait=max(0.0, deadline - monotonic()), force=force)]


def windows_end_held(proc, *, force: bool, wait: float = 2.0, before: Any = None) -> bool:
    """End a child whose open handle keeps its PID its own, exited or not, and all it started: by the Job it was really
    assigned to, else by ``windows_end_tree`` through that handle. False: its tree did not end whole; ``force`` still ends
    the child itself. ``before``: as there, and False from it spares the child too; asked again, it answers at once."""
    from ouroboros import platform_layer as platform

    if (job := vars(proc).get("_ouroboros_job")) is not None and not platform.terminate_job(job, 1):
        if not windows_tree_owed(proc.pid):  # an earlier refusal of the Job may have left its tree to the pass below
            return True
    if force and before is not None and proc.poll() is None and not before():
        return False
    whole = windows_end_tree(proc.pid, "", wait=wait, force=force, own=proc, before=before)
    if force and not whole and proc.poll() is None:
        platform.request_process_tree_kill(proc)
    return whole


def end_held_now(proc) -> bool:
    """A stop that waits for nothing and writes nothing first: one forced request for a held child and what it started. On
    Windows an exited one is asked about too, since a request that ended only the child leaves its handle the last proof
    of the rest. False: a Windows tree is still owed (``windows_tree_owed``); a POSIX request says nothing about its own
    end."""
    from ouroboros import platform_layer as platform

    if platform.IS_WINDOWS:
        return windows_end_held(proc, force=True, wait=0.0, before=lambda: True)
    if proc.poll() is None:
        platform.kill_process_tree(proc)
    return True


def _has_open(pid: int, link: str) -> bool:
    """Whether a Linux process has the file of this ``/proc/<pid>/fd`` link open."""
    for name in os.listdir(f"/proc/{pid}/fd"):
        with contextlib.suppress(OSError):  # closed meanwhile
            if os.readlink(f"/proc/{pid}/fd/{name}") == link:
                return True
    return False


def can_hold_children() -> bool:
    """Whether this Linux lets a forkserver's child be stopped by its own descriptor (``HeldChild``), tried on this very
    process. It is asked before the launch, while a child that needs none can still be started instead."""
    try:
        with HeldPid(os.getpid()) as own:
            own.ask(0)
    except OSError:
        return False
    return bool(proc_start_ticks(os.getpid()))


class HeldChild:
    """Hold a Linux worker across a late exit report or the loss of its forkserver.
    A forkserver frees the number before reporting exit, so only a proven descriptor can stop its worker.
    A direct child's number stays reserved until we reap. Each sender registers before checking for exit.
    A reaper marks the exit before checking for senders. Neither waits for the other."""

    held: int | None = None  # the child's own descriptor (pidfd), open for as long as anybody keeps this object
    began = 0  # its start ticks, read while the number was surely its own; 0: nothing proved that
    over = False  # its end was seen, and nobody signals its number from then on; never taken back
    sending: list  # the signals to its number that are on their way
    channel: Any = None  # our end of the child's private channel: a child that finds it shut ends itself
    refused = 0.0  # when it was last asked that way, because no signal could go

    def hold(self, link: str, channel: Any) -> None:
        """Still private. Drop a forkserver descriptor unless this very child holds the witness."""
        from multiprocessing import util
        from ouroboros import platform_layer

        self.platform, self.deliver = platform_layer, platform_layer.deliver_signal  # bind before Panic
        self.channel, self.sending = channel, []
        with contextlib.suppress(OSError):  # an old kernel, or a container that refuses it
            self.held = open_pidfd(self.pid)
        if self.method != "forkserver":
            self.began = proc_start_ticks(self.pid)
        else:
            self.began = self._proven_start(link)
            if not self.began and self.held is not None:
                os.close(self.held)
                self.held = None
        if self.held is not None:
            util.Finalize(self, os.close, (self.held,))

    def _proven_start(self, link: str) -> int:
        """The start ticks of whoever has the number, once seen to be the child of this launch: started by the
        forkserver, with the private channel ``link`` open, and there from before that look until after it; else 0."""
        from multiprocessing import forkserver

        self.reader = [forkserver.read_signed]  # only one poller consumes the status
        try:
            began, fields = linux_process_stat(self.pid)
            ours = int(fields[1]) == forkserver._forkserver._forkserver_pid and _has_open(self.pid, link)
            stayed = proc_start_ticks(self.pid) == began if self.held is None else _ready(self.held) is False
        except (OSError, ValueError, IndexError, AttributeError):  # the last: another Python's private name
            return 0
        return began if ours and stayed else 0

    def runs(self) -> bool | None:
        """Whether the child itself still runs, its exit told or not. None: nothing here can tell. ``/proc`` can hide a
        process that runs (hidepid), so its silence is no end."""
        if self.returncode is not None or self.over:
            return False
        if self.held is not None:
            return _ready(self.held) is False
        if self.method != "forkserver":
            self.poll()
            return not self.over
        if told := _ready(self.sentinel):
            return False
        try:
            ticks, fields = linux_process_stat(self.pid)
            # a first thread that ended alone (Z) leaves the others running
            ended = ticks != self.began or fields[0] == b"Z" and int(fields[17]) <= 1 if self.began else None
        except (OSError, ValueError, IndexError):
            ended = told is None and self.platform.pid_provably_gone(self.pid) or None
        if ended:
            self.over = True
        return None if ended is None else not ended

    def poll(self, flag: int = getattr(os, "WNOHANG", 1)) -> int | None:
        """Panic lists every child here. Never wait on another reader or import a module.
        Forkserver EOF says 255 only once the child itself is known to have ended."""
        if self.returncode is not None:
            return self.returncode
        if self.method == "forkserver":
            told = _ready(self.sentinel)
            if told is False or told is None and self.runs() is not False:
                return None
            try:
                read = self.reader.pop()
            except IndexError:  # another reader is storing the answer
                return self.returncode
            try:
                self.returncode = read(self.sentinel)
            except (EOFError, OSError):
                self.returncode = 255
            return self.returncode
        try:
            if not self.over and os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOWAIT | flag) is not None:
                self.over = True
        except ChildProcessError:
            self.over = True
        except (AttributeError, OSError, NotImplementedError):  # no waitid: wait for the pidfd or private exit pipe
            fd = self.sentinel if self.held is None else self.held
            while not self.over and _ready(fd, 0 if flag else 60) is False:
                if flag:
                    return None
            self.over = True
        return super().poll(flag) if self.over and not self.sending else None

    def wait(self, timeout: float | None = None) -> int | None:
        """Bound multiprocessing's final join after refusal. A lost broker's pipe can no longer tell the exit."""
        if timeout is None and self.refused:
            timeout = max(0.0, self.refused + 5.0 - monotonic())
        if self.method != "forkserver":
            return super().wait(timeout)
        deadline = float("inf") if timeout is None else monotonic() + timeout
        while (code := self.poll()) is None and (left := deadline - monotonic()) > 0:
            if _ready(self.sentinel, left) is None:
                if self.held is not None:
                    _ready(self.held, left)
                elif self.runs() is not False:
                    sleep(min(left, 0.02))
        return code

    def launch_birth(self, platform) -> str:
        boot = platform._proc_boot_id() if self.began else ""
        return f"{self.began}.{boot}" if boot else ""

    def _send_signal(self, sig: int) -> None:
        """No wait or lookup even in Panic. Only an unreaped direct child can be reached by number."""
        if self.returncode is not None or self.held is not None and _signalled(self.held, sig):
            return
        if self.method != "forkserver":
            self.sending.append(sig)  # before the look at ``over``: whoever reads the status looks the other way round
            try:
                capture = _TREE_SIGNALS.get()
                delivered = capture.get(self.pid) if capture and sig == getattr(signal, "SIGKILL", 9) else None
                birth = self.launch_birth(self.platform) if delivered is not None and not self.over else ""
                live = birth and _live_target(self.pid, birth)
                if not self.over:
                    result = self.deliver(self.pid, graceful=sig == getattr(signal, "SIGTERM", 15))
                    if live and result == self.platform.SIGNAL_SENT:
                        delivered[self.pid] = birth
                    if result == self.platform.SIGNAL_DENIED:
                        raise PermissionError(f"signal to child {self.pid} denied")
                    if result not in (self.platform.SIGNAL_SENT, self.platform.SIGNAL_ABSENT):
                        raise OSError(f"signal to child {self.pid} failed")
            finally:
                self.sending.pop()
            return
        if _ready(self.sentinel if self.held is None else self.held):
            return
        self.refused = monotonic()
        with contextlib.suppress(OSError):  # shut already
            self.channel.shutdown(socket.SHUT_WR)  # unlike a close, it reaches the child whoever inherited this end
        raise OSError(f"no descriptor takes a signal to process {self.pid}: it was only asked, on its channel, to end")

    def admit(self) -> bool:
        """Prove the actual child's descriptor takes signals before releasing its entry point."""
        if self.method != "forkserver":
            return True
        try:
            if self.held is not None:
                signal_process(self.held, 0)
                return self.channel.send(b"+") == 1
        except OSError:
            pass
        return False

    def terminate(self) -> None:
        """multiprocessing asks its children so when this process exits, one after another: one refusal must not keep
        it from the next. Whoever has to know calls ``kill``."""
        with contextlib.suppress(OSError):
            super().terminate()


def _admitted(channel, target, *args, **kwargs):
    """A refused launch sees EOF. It never registers, publishes readiness or takes work from the shared queue."""
    if channel.recv(1) == b"+":
        target(*args, **kwargs)


def hold_child(process: Any, witness: Any, channel: Any) -> None:
    """Pin the Linux child at launch. Its private channel proves a forkserver child before admission."""
    from multiprocessing import get_start_method
    from multiprocessing.process import BaseProcess
    from ouroboros import platform_layer as platform

    if not platform.IS_LINUX or not isinstance(process, BaseProcess):
        return
    if (process._start_method or get_start_method()) == "forkserver":
        from functools import partial

        process._target = partial(_admitted, witness, process._target)
    native, link = process._Popen, ""
    if witness is not None:  # the directly spawned queue manager needs no channel
        with contextlib.suppress(OSError):
            link = os.readlink(f"/proc/self/fd/{witness.fileno()}")

    def launch(starting):
        del starting._Popen  # the child is sent this whole object, and a function of this process cannot go with it
        popen = native(starting)
        popen.__class__ = type("Popen", (HeldChild, type(popen)), {})
        popen.hold(link, channel)
        return popen

    process._Popen = launch


def held_child(process: Any) -> HeldChild | None:
    """The launch witness, absent outside Linux or for a Process started without ``hold_child``."""
    popen = getattr(process, "_popen", None)
    return popen if isinstance(popen, HeldChild) else None


def child_runs(process: Any) -> bool | None:
    """The hold or exit sentinel sees death even before a concurrent poller stores its status."""
    from multiprocessing.connection import wait
    from multiprocessing.process import BaseProcess

    if (child := held_child(process)) is not None:
        return child.runs()
    return process.is_alive() and not (isinstance(process, BaseProcess) and wait([process.sentinel], 0))


def child_births(process: Any) -> tuple[str, str]:
    """The birth and the kernel birth of a child of this process; both empty where nothing shows them to be its own.
    A held child's come from its launch, never from a later look at its number. Of another they are read between two
    answers that it runs (``child_runs``), and never of a forkserver's: that one frees the number before it tells."""
    from ouroboros import platform_layer as platform
    from ouroboros.process_identity import process_kernel_birth

    if (child := held_child(process)) is not None:
        return (child.launch_birth(platform),) * 2
    if getattr(getattr(process, "_popen", None), "method", "") == "forkserver" or not child_runs(process):
        return "", ""
    births = platform.process_start_time(process.pid), process_kernel_birth(process.pid) or ""
    return births if child_runs(process) else ("", "")


def _ps(pid: int, field: str, env: dict | None = None) -> str:
    try:
        out = subprocess.run(["ps", "-o", field, "-p", str(pid)], capture_output=True, text=True, timeout=5, env=env)
    except Exception:
        return ""
    return (out.stdout or "").strip() if out.returncode == 0 else ""


def process_name(pid: int) -> str:
    """The program a POSIX process runs, to be named to a person: never its arguments, which can hold a key."""
    return os.path.basename(_ps(pid, "comm="))


def set_apart(proc) -> dict[int, str]:
    """PID and birth of what a held child's POSIX group started outside that group, each still under its starter: once
    the starter has ended, nothing tells whose it was. Empty where nothing vouches for the group's number, before the
    look or after it. A Windows Job holds them all."""
    from ouroboros import platform_layer as platform

    if "_ouroboros_group_held" not in vars(proc) or not retained_child_group(proc, wait=1.0):
        return {}
    children, leader = platform._process_children() or {}, proc.pid
    members = {leader} | {pid for pids in children.values() for pid in pids if platform.process_group_id(pid) == leader}
    below = {pid for member in members for pid in platform._snapshot_descendants(member, children)}
    births = {pid: birth for pid in below - members if (birth := platform.process_start_time(pid))}
    return births if retained_child_group(proc, wait=1.0) else {}


def still_running(births: dict[int, str]) -> dict[int, str]:
    """Those of ``births`` whose PID still bears its birth."""
    from ouroboros import platform_layer as platform

    return {pid: birth for pid, birth in births.items() if platform.process_start_time(pid) == birth}


def end_measured(births: dict[int, str], *, force: bool = False) -> list[dict]:
    """Report the request for each measured process. Only a subsequent observation can confirm exit."""
    from ouroboros import platform_layer as platform

    receipts = []
    for pid, birth in births.items():
        with HeldPid(pid) as target:
            result = "identity_unconfirmed"
            if birth and platform.process_start_time(pid) == birth:
                result = platform.deliver_signal(target, graceful=not force, birth=birth)
            receipts.append({"pid": pid, "requested": result == platform.SIGNAL_SENT,
                             "confirmation": "unconfirmed", "result": result})
    return receipts


def seen_ended(pid: int, birth: str) -> bool:
    """Whether the POSIX process that bore ``birth`` under this number is seen to be over: nobody has the number, only a
    zombie does, or somebody of another birth. A birth unread then or now shows nothing."""
    from ouroboros import platform_layer as platform
    from ouroboros.process_containment import pid_is_zombie
    from ouroboros.process_identity import different_birth

    return (different_birth(platform.process_start_time(pid), birth) or platform.pid_provably_gone(pid)
            or pid_is_zombie(pid))


def kill_measured_tree(pid: int, birth: str, exclude_pids: Any = None, *, group: bool = False,
                       left: dict[int, str] | None = None, force: bool = True, child: HeldChild | None = None) -> bool:
    """Stop a matching root and its descendants, the root last. A listed group may go first if nobody is spared in
    it. True means the root or its group took the signal. Linux workers have a launch hold (``child``) or, on
    recovery, a descriptor opened before rechecking the recorded birth. Open descendants before the last look
    and require their descriptors and the root's still to be live. Without a root descriptor only the caller's
    direct-child backstop can signal.

    ``left`` gains, with the birth last read, whoever was seen below the root, asked or not and shown by the last look or
    not: a signal is no end, nor is leaving the tree, since an exited starter gives up its children even while its number
    stays. The caller forgets each when it is ``seen_ended``. It gains the root itself while the last look could not read
    the process table and others may be missing: the first such mark stays, and only a whole look at the process of that
    very birth takes it back, never one at the number's next bearer. For ``left`` the looks repeat until one shows
    nobody new, a second at most; without it there are two, and births are read after the first only. Without ``force``
    nobody is asked while somebody below the root is unproven or the table unread, and a refusal stops the pass, so the
    root runs on as the proof of what it started."""
    held: dict[int, int] = {}
    try:
        return _kill_measured_tree(pid, birth, exclude_pids, group, left, force, child, held)
    finally:
        for descriptor in held.values():
            os.close(descriptor)


def _kill_measured_tree(pid: int, birth: str, exclude_pids: Any, group: bool, left: dict[int, str] | None, force: bool,
                        child: HeldChild | HeldPid | None, held: dict[int, int]) -> bool:
    from ouroboros import platform_layer as platform

    if platform.IS_LINUX and child is None and not group:
        child = HeldPid(pid).acquire()  # the ledger's root, held through both looks just like its descendants
        if child.held is not None:
            held[pid] = child.held
    lost, births, deadline = {}, {}, monotonic() + (0.0 if left is None else 1.0)
    while True:
        seen, unread = births, None if left is None else []
        for target in () if child is None else seen.keys() - held.keys() - {pid}:
            with contextlib.suppress(OSError):  # whoever stays without one is not asked
                held[target] = open_pidfd(target)
        targets, spared = platform._tree_kill_targets(pid, exclude_pids, unread)
        births = {target: seen.get(target, "") if seen and left is None else platform.process_start_time(target)
                  for target in targets}
        lost.update({target: born for target, born in seen.items() if target not in births})
        if births.get(pid) != birth or births.items() <= seen.items() or seen and monotonic() >= deadline:
            break
    rooted = (bool(birth) and births.get(pid) == birth == platform.process_start_time(pid)
              and (child is None or child.runs() is True))
    proven = {target for target, born in births.items() if rooted and born and seen.get(target) == born and (
        child is None or target == pid or target in held and _ready(held[target]) is False)}
    if left is not None:
        left.update({target: born for target, born in {**lost, **births}.items() if target != pid})
        if unread:
            left.setdefault(pid, birth)
        elif rooted and left.get(pid) == birth:
            del left[pid]
    if not rooted or child is not None and child.held is None or not force and (unread or any(
            not seen_ended(target, born) for target, born in births.items() if target not in proven)):
        return False
    asked = bool(group and child is None
                 and platform.process_group_id(pid) == pid != platform.current_process_group_id()
                 and not any(platform.process_group_id(kept) == pid for kept in spared)
                 and platform.kill_process_group_id(pid))
    delivered = (_TREE_SIGNALS.get() or {}).get(pid)
    for target in targets:  # the root last
        if target not in proven:  # seen to end meanwhile or not: whoever bears that number now is not asked
            continue
        # Delivery and exit are separate: even a zombie may accept a POSIX signal.
        live = delivered is not None and _live_target(target, births[target])
        if child is not None:
            try:
                signal_process(child.held if target == pid else held[target], getattr(signal, "SIGKILL", 9))
                sent = True
            except ProcessLookupError:
                sent = None  # already gone; not a delivery by this caller
            except OSError:
                sent = False
        else:
            sent = platform.process_start_time(target) == births[target] and platform.force_kill_pid(target)
        if live and sent is True:
            delivered[target] = births[target]
        if target == pid:
            asked = asked or sent is not False
        elif sent is False and not force and not seen_ended(target, births[target]):
            return False
    return asked


def _live_target(pid, birth):
    try:
        from ouroboros.process_identity import observe_process

        return observe_process(pid) == (birth, True)
    except Exception:
        return False  # a missing observation never changes whom the stop asks


def port_listeners(port: int, among: Any = ()) -> dict[int, str]:
    """Who listens on a TCP port, PID and program name, to be named to a person and never stopped by it: a port says
    who holds it, not who started that program. ``among`` asks these PIDs alone, at once; every process of a busy Mac
    can take it more than five seconds. Empty where the system does not tell."""
    from ouroboros import platform_layer as platform

    try:
        if platform.IS_WINDOWS:
            # psutil's socket table, not netstat's text, whose state words and code page are localized.
            import psutil

            named = {conn.pid: "" for conn in psutil.net_connections(kind="tcp")
                     if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port and conn.pid}
            for pid in named:
                with contextlib.suppress(psutil.Error):  # another account's program may keep its name to itself
                    named[pid] = psutil.Process(pid).name()
            return named
        # LISTEN only: a bare port also names its connected clients. -nP: no slow resolver.
        only = ["-a", "-p", ",".join(map(str, among))] if among else []
        res = subprocess.run(["lsof", "-nP", "+c0", *only, f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpc"],
                             capture_output=True, text=True, timeout=20)
        return {int(pid): name for pid, name in re.findall(r"^p(\d+)\nc(.*)$", res.stdout, re.M)}
    except Exception:
        return {}


def process_start_date(pid: int) -> str:
    """``ps``'s own date of a start, asked in the C locale without ``TZ``: one text whoever asks."""
    return _ps(pid, "lstart=", {**{key: value for key, value in os.environ.items() if key != "TZ"}, "LC_ALL": "C"})


def process_start_time_legacy(pid: int) -> str:
    """The start as an older release records it here: ``ps``'s date in this process's own language and zone (bare ticks
    without ``ps``, Windows FILETIME). Written for a rollback, read only against a row an older release wrote."""
    from ouroboros import platform_layer as platform

    if pid <= 0:
        return ""
    if platform.IS_WINDOWS:
        return platform.process_start_time(pid)
    return _ps(pid, "lstart=") or str(proc_start_ticks(pid) or "")


def windows_process_observation(pid: int) -> tuple[str | None, bool | None]:
    """Read one already range-checked Windows PID; the query handle lasts only for the sample.

    Creation time and the zero-time wait describe the same object even when a PID is reused.
    Termination is asynchronous; an exit code can be set before the process signals.
    """
    from ouroboros import platform_layer as platform

    def read(handle):
        birth = platform._windows_handle_birth(handle)
        wait = platform._kernel32.WaitForSingleObject(handle, 0)
        # A signalled process has exited even without a birth. If waiting fails,
        # a different birth can still exclude the recorded process.
        return birth or None, {0: False, 0x102: True}.get(wait)  # WAIT_OBJECT_0, WAIT_TIMEOUT

    try:
        error, result = platform._windows_query(pid, read, synchronize=True)
    except (OSError, ValueError):
        return None, None
    if error:
        return None, False if error == 87 else None  # ERROR_INVALID_PARAMETER for a valid positive PID: absent
    return result


def capture_process_stop_target(pid: int) -> dict:
    """Pin an already authorized process for a later wait-free stop request. The caller proves custody before
    AND after capture; a PID is not authority. Handles own their lifetime; Darwin has none that signals, so the
    ``birth`` read here stands for one and the request reads it once more. No attached-daemon Job is created:
    ordinary client close must preserve it."""
    from ouroboros import platform_layer as platform

    if pid <= 0 or pid == os.getpid():
        raise ValueError("invalid stop target")
    handle, birth = None, platform.start_token(pid) if platform.IS_MACOS else ""
    if platform.IS_WINDOWS:
        import _winapi
        handle = subprocess.Handle(_winapi.OpenProcess(0x1001, False, pid))
    elif platform.IS_MACOS:
        if not birth:
            raise ProcessLookupError("the target has no readable start")
    else:
        import io
        handle = io.FileIO(open_pidfd(pid), mode="rb", closefd=True)
    return {"pid": pid, "handle": handle, "pgid": platform.process_group_id(pid), "birth": birth}


def observe_child_exit(pid: int, flags: int = 0) -> tuple[int, int]:
    """waitpid-shaped status without reaping: keep the child's PID reserved.

    A tracked session leader stays waitable until its entire group is empty.
    ECHILD means that ownership witness was lost, never authority for killpg.
    """
    from ouroboros import platform_layer as platform

    if platform.IS_MACOS:
        from ouroboros.platform_darwin_abi import wait_child_status
        return wait_child_status(pid, nohang=bool(flags & os.WNOHANG))
    result = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | (flags & os.WNOHANG))
    if result is None:
        return 0, 0
    return result.si_pid, (result.si_status << 8 if result.si_code == os.CLD_EXITED else result.si_status)


def retained_child_group(proc, *, release: bool = False, kill: bool = False, term: bool = False, wait: float = 0.0,
                         measured: bool = False, busy: list | None = None,
                         kill_before: float | None = None) -> bool:
    """Use a retained, waitable session leader, never a saved numeric group alone.

    Nobody waits for the handle's lock unless it brings ``wait`` seconds of its
    own, as only the ordinary stop does inside its deadline: the child's own
    starter can be on the same handle, for a few syscalls. Request-only callers
    never wait. A lock refused, or still held when the wait ran out, answers
    False like every other unknown. Only this owner consumes status; an
    unexpected external reap invalidates the witness. A successful kill is a
    request, and a successful release consumes custody.
    ``measured`` is the releasing owner's word that it has just measured the
    tree empty (``retire_tracked``, ``settle_held_launch``): only then does the consumed
    witness read None, the proof of that measurement, which ``_tree_remains``
    answers as an ended tree. Any other release (a handle's finalizer measures
    nothing) leaves False, the same as a witness that was lost: unknown.
    ``busy`` (a list) is told when the answer False is the lock's alone, another
    owner being on the handle: every other False was given inside the lock.
    An ordinary caller retrying a busy kill supplies its absolute ``kill_before``:
    both its requested ``wait`` and the identity check spend that same budget.
    Once the bound has passed this call sends no signal, even if the lock opened.
    """
    from ouroboros import platform_layer as platform

    if kill_before is not None:
        if (left := kill_before - monotonic()) <= 0:
            return False
        wait = min(wait, left)
    lock = proc._ouroboros_group_lock
    if not (lock.acquire(timeout=wait) if wait > 0 else lock.acquire(blocking=False)):
        if busy is not None:
            busy.append(True)
        return False
    try:
        if not proc._ouroboros_group_held:
            return False
        try:
            from ouroboros.process_identity import process_kernel_birth
            birth = proc._ouroboros_group_birth
            # Request-only: no ps fallback on an unreadable Linux /proc row.
            matches = (process_kernel_birth(proc.pid) == birth if platform.IS_MACOS else
                       str(platform._proc_start_ticks(proc.pid)) == str(birth).split(".", 1)[0])
            if not birth or not matches:
                return False  # external reaping/identity read failure never grants a new group
            pid, _ = platform.observe_child_exit(proc.pid, os.WNOHANG)
            if release:
                if pid != proc.pid:
                    return False
                os.waitpid(proc.pid, os.WNOHANG)
                # Consumed, under this lock: a reader beside a measured retirement meets its proof, never a gap.
                proc._ouroboros_group_held = None if measured else False
            elif kill:
                return (kill_before is None or monotonic() < kill_before) and platform.kill_process_group_id(proc.pid)
            elif term:
                return platform.terminate_process_group_id(proc.pid)
            return True
        except ChildProcessError:
            proc._ouroboros_group_held = False
            return False
        except OSError:
            return False
    finally:
        lock.release()


def job_members_running(job_handle, held: dict) -> bool | None:
    """Windows: whether a member of the Job has not exited yet; None when the Job or a listed member is unreadable,
    even beside a held member still running: another member's state never answers for one this read could not hold.

    Each process the Job lists stays open in ``held`` (pid -> handle, closed by ``release_job_members``) once
    ``IsProcessInJob`` proves its PID still names a member, and runs until its process object signals: termination is
    asynchronous and only that signal proves its end (TerminateProcess's contract), never an exit code or the Job's
    list. So the caller reads once before terminating the Job (``QuitEngineStop``): every member held then is
    awaited, and one it could not hold stays unconfirmed however the others end."""
    from ouroboros import platform_layer as platform

    ctypes, kernel = platform.ctypes, platform._kernel32
    listed = platform._JOBOBJECT_BASIC_PROCESS_ID_LIST()
    if not kernel.QueryInformationJobObject(job_handle, platform._JOBOBJECTINFOCLASS_PROCESS_ID_LIST,
                                            ctypes.byref(listed), ctypes.sizeof(listed), None):
        return None
    unknown = False
    for pid in map(int, listed.ProcessIdList[:listed.NumberOfProcessIdsInList]):
        if pid in held:
            continue
        if not (handle := kernel.OpenProcess(0x00101000, False, pid)):  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFO
            unknown |= ctypes.get_last_error() != 87  # 87: the PID is already gone, nothing left to await
            continue
        member = ctypes.wintypes.BOOL()
        if (read := kernel.IsProcessInJob(handle, job_handle, ctypes.byref(member))) and member.value:
            held[pid] = handle
        else:  # unreadable, or the PID now names a process outside the Job: the member it named is gone
            unknown |= not read
            kernel.CloseHandle(handle)
    waits = {kernel.WaitForSingleObject(handle, 0) for handle in held.values()}  # 0: signalled; 0x102: timeout
    return None if unknown else True if 0x102 in waits else None if waits - {0} else False


def release_job_members(held: dict) -> None:
    """Close every handle ``job_members_running`` keeps in ``held`` (nothing held: no native call)."""
    if held:
        from ouroboros import platform_layer as platform

        while held:
            platform._kernel32.CloseHandle(held.popitem()[1])
