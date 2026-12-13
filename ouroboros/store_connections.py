"""Process-local leases of SQLite connections, including quiescence for a directory move.

The pool lock orders lease registration, a subtree's move fence and idle-handle handoff;
neither a disk close for handoff nor the guarded move holds it. The caller still owns
cross-process quiescence and its filesystem move. Journal and inode rules live in ``store``.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import sqlite3
import threading
import weakref
from typing import Callable, Dict, Iterator, Optional


class StoreError(RuntimeError):
    """The current-facts store cannot serve; the subclass says why."""


class StoreBusy(StoreError):
    """Contention or exhausted process resources: retry; never a new store."""

    def __init__(self, message: str, *, reason: str = "unknown") -> None:
        super().__init__(message)
        self.reason = reason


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
def lease(path: pathlib.Path, tier: str, *, wait_sec: float, timeout_ms: int, identity: Optional[tuple],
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
        with contextlib.closing(opener(path, tier, wait_sec=wait_sec)) as conn:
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
            entry.conn = opener(path, tier, wait_sec=wait_sec, shared=True)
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


def after_fork_parent() -> None:
    _CONNECTION_GUARD.release()


def after_fork_child() -> threading.Condition:
    global _CONNECTION_GUARD, _MOVING
    _MOVING = ()  # these are the parent's in-process fences, not a cross-process lease
    _CREATING.clear()
    _CONNECTION_GUARD = threading.Condition(threading.RLock())
    return _CONNECTION_GUARD
