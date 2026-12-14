"""Process-local ownership of SQLite connections and POSIX raw descriptors.

The pool lock orders lease registration, a subtree's move fence and idle-handle handoff;
neither a disk close for handoff nor the guarded move holds it. The caller still owns
cross-process quiescence and its filesystem move. The inode guard orders native opens and
raw closes even through aliases. No disk open or ordinary physical close holds that guard.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import sqlite3
import threading
import time
import weakref
from typing import Callable, Dict, Iterator, Optional


class StoreError(RuntimeError):
    """The current-facts store cannot serve; the subclass says why."""


class StoreBusy(StoreError):
    """Contention or exhausted process resources: retry; never a new store."""

    def __init__(self, message: str, *, reason: str = "unknown", lock_name: Optional[str] = None) -> None:
        super().__init__(message)
        self.reason, self.lock_name = reason, lock_name


class _Inode:
    """SQLite connections (including their opens), raw readers and the files they share."""

    __slots__ = ("conns", "readers", "files")

    def __init__(self) -> None:
        self.conns, self.readers, self.files = 0, 0, []


_INODES: Dict[tuple[int, int], _Inode] = {}
_INODE_GUARD = threading.Condition(threading.RLock())  # GC can return a borrow reentrantly
_INODE_LOCAL = threading.local()
_INODE_CLOSING: set[tuple[int, int]] = set()


@contextlib.contextmanager
def _inode_access() -> Iterator[None]:
    """A finalizer can detach handles here, but only the outermost access may close them."""
    if hasattr(_INODE_LOCAL, "closes"):
        with _INODE_GUARD:
            yield
        return
    _INODE_LOCAL.closes = closes = []
    try:
        with _INODE_GUARD:
            yield
    finally:
        failure = None
        try:
            while closes:
                key, entry, files = closes.pop()
                for handle in files:
                    try:
                        handle.close()
                    except OSError:
                        pass  # FileIO invalidates the descriptor even when close reports an OS error.
                    except BaseException as exc:
                        failure = exc  # unwind the reservations even if disposal was interrupted
                remaining = [handle for handle in files if not handle.closed]
                with _INODE_GUARD:
                    _INODE_CLOSING.remove(key)
                    if remaining:
                        entry.files.extend(remaining)
                    else:
                        _settle(key, entry)
                    _INODE_GUARD.notify_all()
            if failure is not None:
                raise failure
        finally:
            del _INODE_LOCAL.closes


def _settle(key: tuple[int, int], entry: _Inode) -> None:
    if entry.conns or entry.readers or key in _INODE_CLOSING:
        return
    if entry.files:
        _INODE_CLOSING.add(key)
        _INODE_LOCAL.closes.append((key, entry, entry.files))
        entry.files = []
    else:
        _INODES.pop(key, None)


def reserve_sqlite_inode(key: tuple[int, int], deadline: float) -> None:
    """Exclude raw closes before opening SQLite; wait only on this inode, never on our own deferred closes."""
    reentrant = hasattr(_INODE_LOCAL, "closes")
    with _inode_access():
        # Count the prospective opener now, so another raw batch cannot overtake it.
        _INODES.setdefault(key, _Inode()).conns += 1
        try:
            if key in _INODE_CLOSING and (reentrant or (left := remaining_wait(deadline)) <= 0
                    or not _INODE_GUARD.wait_for(lambda: key not in _INODE_CLOSING, timeout=left)):
                exc = sqlite3.OperationalError("database is locked: a raw descriptor is closing")
                exc.rollback_confirmed = True  # no statement ran for this open
                raise exc
        except BaseException:
            release_inode(key, sqlite=True)
            raise


def release_inode(key: tuple[int, int], *, sqlite: bool = False) -> None:
    with _inode_access():
        if (entry := _INODES.get(key)) is not None:
            if sqlite:
                entry.conns -= 1
            else:
                entry.readers -= 1
            _settle(key, entry)


def remaining_wait(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic()) if deadline else 0.0


def set_busy_timeout(conn: sqlite3.Connection, deadline: float) -> None:
    conn.execute(f"PRAGMA busy_timeout = {int(remaining_wait(deadline) * 1000)}")


class _CachedConnection:
    def __init__(self, path: pathlib.Path, tier: str, identity: Optional[tuple]) -> None:
        self.path, self.tier, self.conn, self.identity, self.active = path, tier, None, identity, True
        self.closing = False


_THREAD_POOL_LIMIT = 8  # idle LRU: hot files stay cached without holding one handle per drive forever


class _Pool:
    def __init__(self) -> None:
        self.entries: Dict[str, _CachedConnection] = {}  # insertion order = least recently leased first


class _ThreadConnections:
    def __init__(self) -> None:
        self.pool = _Pool()
        _CONNECTION_POOLS.add(self.pool)

    def __del__(self) -> None:
        # Only the thread-local owner runs this. A snapshot of the registry must
        # not become the last owner and close these handles inside the pool lock.
        if self.pool.entries:
            _close_cached(lambda _: True, idle_only=True, local_pool=self.pool)


_LOCAL_CONNECTIONS = threading.local()
_CONNECTION_POOLS: weakref.WeakSet = weakref.WeakSet()
_CONNECTION_GUARD = threading.Condition(threading.RLock())


class _Subtree:
    def __init__(self, root: pathlib.Path) -> None:
        self.root = pathlib.Path(os.path.realpath(root))
        try:
            self.identity = self.root.stat()
        except FileNotFoundError:
            self.identity = None  # a worker may release a directory already gone

    def contains(self, path: pathlib.Path) -> bool:
        depth = len(self.root.parts)
        if len(path.parts) <= depth:
            return False
        ancestor = pathlib.Path(*path.parts[:depth])
        if str(ancestor) == str(self.root):
            return True
        # realpath resolves links. On a case-insensitive volume it need not respell case;
        # compare the directory identity rather than folding distinct POSIX names together.
        try:
            return self.identity is not None and os.path.samestat(ancestor.stat(), self.identity)
        except (FileNotFoundError, NotADirectoryError):
            return False


_MOVING: tuple[_Subtree, ...] = ()  # an immutable snapshot, replaced under the pool lock
_CREATING: Dict[str, int] = {}  # first-touch imports that precede an ordinary lease


@contextlib.contextmanager
def _admitting(name: str) -> Iterator[None]:
    """Register the lease under the same lock that installs a move fence. Resolve aliases
    only while a fence stands, outside the lock; retry the decision if the fences changed."""
    seen, blocked = (), False
    while True:
        with _CONNECTION_GUARD:
            if not _MOVING or seen is _MOVING:
                if _MOVING and blocked:
                    error = StoreBusy("store directory is being moved", reason="contention")
                    error.rollback_confirmed = True  # This admission never entered, even for a nested lease.
                    raise error
                yield
                return
            seen = _MOVING
        path = pathlib.Path(os.path.realpath(name))
        blocked = any(subtree.contains(path) for subtree in seen)


@contextlib.contextmanager
def first_touch(path: pathlib.Path) -> Iterator[None]:
    name = os.path.abspath(path)
    with _admitting(name):
        _CREATING[name] = _CREATING.get(name, 0) + 1
    try:
        yield
    finally:
        with _CONNECTION_GUARD:
            _CREATING[name] -= 1
            if not _CREATING[name]:
                del _CREATING[name]


@contextlib.contextmanager
def lease(path: pathlib.Path, tier: str, *, deadline: float, timeout_ms: int, identity: Optional[tuple],
          opener: Callable[..., sqlite3.Connection]) -> Iterator[sqlite3.Connection]:
    key = str(path)
    with _admitting(key):
        if not (owner := getattr(_LOCAL_CONNECTIONS, "owner", None)):
            owner = _LOCAL_CONNECTIONS.owner = _ThreadConnections()
        pool = owner.pool
        entry = pool.entries.get(key)
        if entry is not None and entry.closing:
            error = StoreBusy("store connection is closing at handoff", reason="contention")
            error.rollback_confirmed = True  # No connection was yielded to this caller.
            raise error
        nested = entry is not None and entry.active
        if not nested:
            entry = pool.entries.pop(key, None) or _CachedConnection(path, tier, identity)
            # Reserve the already probed target before closing anything, including its old handle.
            pool.entries[key] = entry
            entry.active = True
            excess = len(pool.entries) - _THREAD_POOL_LIMIT
            closing = [] if excess <= 0 else [(pool, name, held) for name, held in pool.entries.items()
                                               if not (held.active or held.closing)][:excess]
            for _, _, held in closing:
                held.closing = True
    if nested:
        with contextlib.closing(opener(path, tier, _deadline=deadline)) as conn:
            set_busy_timeout(conn, deadline if timeout_ms else 0.0)
            yield conn
        return
    try:
        if closing:
            _close_marked(closing)
        if entry.conn is not None and (entry.identity != identity or entry.tier != tier):
            entry.conn.close()
            entry.conn = None
        if entry.conn is None:
            entry.identity, entry.tier = identity, tier
            entry.conn = opener(path, tier, _deadline=deadline, shared=True)
            set_busy_timeout(entry.conn, deadline if timeout_ms else 0.0)
        else:
            entry.conn.execute(f"PRAGMA busy_timeout = {timeout_ms}")
        yield entry.conn
    finally:
        try:
            if entry.conn is not None and entry.conn.in_transaction:
                entry.conn.execute("ROLLBACK")
        except sqlite3.Error:
            entry.conn.close()
            entry.conn = None
        finally:
            with _CONNECTION_GUARD:
                if entry.conn is None:
                    pool.entries.pop(key, None)
                entry.active = False
                _CONNECTION_GUARD.notify_all()


def _close_cached(selected: Callable[[str], bool], *, idle_only: bool = False, skip_closing: bool = False,
                  local_pool: Optional[_Pool] = None) -> None:
    """Active leases refuse handoff; ``idle_only`` leaves them with their thread. Keep
    each selected entry registered but unleaseable until the physical close returns."""
    with _CONNECTION_GUARD:
        pools = list(_CONNECTION_POOLS) if local_pool is None else (local_pool,)
        entries = [(pool, name, entry) for pool in pools
                   for name, entry in pool.entries.items() if selected(name) and not (skip_closing and entry.closing)]
        idle = [(pool, name, entry) for pool, name, entry in entries if not (entry.active or entry.closing)]
        if len(idle) != len(entries) and not idle_only:
            raise StoreBusy("store connection still in use at handoff", reason="contention")
        for _, _, entry in idle:
            entry.closing = True
    _close_marked(idle)


def _close_marked(entries: list[tuple[_Pool, str, _CachedConnection]]) -> None:
    """Close outside the guard; keep the reservation visible to a concurrent drain or fork."""
    try:
        for pool, name, entry in entries:
            entry.conn.close()  # can checkpoint WAL; never stall unrelated leases on the pool lock
            with _CONNECTION_GUARD:
                del pool.entries[name]
    finally:
        with _CONNECTION_GUARD:
            for _, _, entry in entries:
                entry.closing = False  # a failed or unattempted close stays in the pool
            _CONNECTION_GUARD.notify_all()


def close_connections(path: Optional[pathlib.Path] = None, *, skip_closing: bool = False) -> None:
    """Release cached handles. An absence probe can leave a close in progress with its owner."""
    key = os.path.abspath(path) if path is not None else None
    _close_cached(lambda name: key is None or name == key, skip_closing=skip_closing)


@contextlib.contextmanager
def thread_read_connections() -> Iterator[None]:
    """At a child build's boundary, release its thread's handles, including other drives."""
    try:
        yield
    finally:
        if owner := getattr(_LOCAL_CONNECTIONS, "owner", None):
            _close_cached(lambda _: True, local_pool=owner.pool, idle_only=True)


def _close_under(subtree: _Subtree, *, idle_only: bool = False) -> None:
    with _CONNECTION_GUARD:
        names = {name for pool in list(_CONNECTION_POOLS) for name in pool.entries}
    inside = {name for name in names if subtree.contains(pathlib.Path(os.path.realpath(name)))}
    _close_cached(inside.__contains__, idle_only=idle_only)


def close_connections_under(root: pathlib.Path, *, idle_only: bool = False) -> None:
    """Release cached handles under ROOT; workers can leave active leases alone."""
    _close_under(_Subtree(root), idle_only=idle_only)


@contextlib.contextmanager
def drained_connections_under(root: pathlib.Path) -> Iterator[None]:
    """Close ROOT's cached handles, then keep new leases out until its move or refusal.
    The fence and every lease register under the pool lock. An existing active or closing
    lease makes the move retry, not an exception to the no-open-handles requirement."""
    global _MOVING

    subtree = _Subtree(root)
    with _CONNECTION_GUARD:
        _MOVING = (*_MOVING, subtree)
        creating = tuple(_CREATING)
    try:
        if any(subtree.contains(pathlib.Path(os.path.realpath(name))) for name in creating):
            raise StoreBusy("store directory still has a first-touch import", reason="contention")
        _close_under(subtree)
        yield
    finally:
        with _CONNECTION_GUARD:
            _MOVING = tuple(moving for moving in _MOVING if moving is not subtree)


def before_fork() -> None:
    # Fork callers are outside transactions. Only the fork seam needs exclusive native quiescence.
    _CONNECTION_GUARD.acquire()
    while any(entry.active or entry.closing for pool in list(_CONNECTION_POOLS) for entry in pool.entries.values()):
        _CONNECTION_GUARD.wait()
    for pool in list(_CONNECTION_POOLS):
        for entry in pool.entries.values():
            entry.conn.close()
        pool.entries.clear()
    _INODE_GUARD.acquire()
    while _INODE_CLOSING:
        _INODE_GUARD.wait()  # FileIO can detach its fd before the close syscall ends.


def after_fork_parent() -> None:
    _INODE_GUARD.release()
    _CONNECTION_GUARD.release()


def after_fork_child() -> threading.Condition:
    global _CONNECTION_GUARD, _INODE_GUARD, _MOVING
    for entry in _INODES.values():
        for handle in entry.files:
            handle.close()
    _INODES.clear()
    _INODE_GUARD = threading.Condition(threading.RLock())
    _MOVING = ()  # these are the parent's in-process fences, not a cross-process lease
    _CREATING.clear()
    _CONNECTION_GUARD = threading.Condition(threading.RLock())
    return _CONNECTION_GUARD
