"""Best-effort dialogue write attempts and one process's bounded retry buffer, never a required outbox.

The delivery duty drains a finite FIFO snapshot; workers also drain before an
append and at exit. The physical write holds its place, even during overflow.
Legacy retries keep their content address and, for progress, the same
predecessor order as supervisor offers. A supervisor offer keeps its own
position and retries proven storage refusals. Neither path resends progress live.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import logging
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field

from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
from ouroboros.utils import json_dumps_utf8

log = logging.getLogger(__name__)
MAX_ROWS = 2048
MAX_BYTES = 4 * 1024 * 1024
ProgressTicket = tuple[tuple, int]  # content/offer key and the exact lifetime of its retained row


@dataclass(frozen=True, slots=True)
class DialogueRoot:
    """A process-local key and its physical path; only the path is used for I/O."""

    key: str
    path: str = field(compare=False)

    def __fspath__(self) -> str:
        return self.path

    __str__ = __fspath__


def dialogue_root(root) -> DialogueRoot:
    """Resolve a selected root before locking, or reuse the caller's bound root."""
    if isinstance(root, DialogueRoot):
        return root
    path = os.path.realpath(root)
    return DialogueRoot(os.path.normcase(path), path)


@dataclass(frozen=True, slots=True)
class _Held:
    payload: bytes
    seq: int  # process-local offer order, not a dialogue position
    ids: frozenset[str]  # the stored task columns, including legacy progress
    dependencies: frozenset[str] | None
    distinct: bool  # each writer offer is a new row; legacy append is idempotent


_rows: OrderedDict[tuple, _Held] = OrderedDict()
_lock = threading.Lock()
_draining = threading.Lock()
_in_flight: tuple | None = None
_offer_seq = 0
_bytes = 0
_counts = dict(appended=0, retried_ok=0, evicted=0, lost_at_exit=0, retry_refused=0, retry_unknown=0)
_eviction_burst = False
_wake = None
_requested = threading.Event()
_retry_after = 0.0


def _wake_if_due() -> None:
    wake = _wake
    if wake is not None:
        with _lock:
            due = _requested.is_set() or (_rows and not _draining.locked() and time.monotonic() >= _retry_after)
        if due:
            wake()


def bind_wake(wake) -> None:
    """Bind the existing delivery duty; its tick sees debt again after an acquisition slice."""
    global _wake
    _wake = wake
    _wake_if_due()


def request_drain() -> None:
    """A required outbox wake does not wait for the buffer's next acquisition slice."""
    _requested.set()
    if _wake is not None:
        _wake()


def _discard(key) -> None:
    global _bytes
    _bytes -= len(_rows.pop(key).payload)


def _remember(key, payload: bytes, *, ids=frozenset(), dependencies=None, distinct=False) -> int:
    global _bytes, _eviction_burst, _offer_seq, _retry_after
    with _lock:
        if key in _rows:
            return 0  # legacy content identity; ordered offers always get distinct keys
        seq = 0
        _counts["appended"] += 1
        pinned = _rows.get(_in_flight) if _in_flight is not None else None
        removed = 0
        pinned_bytes = len(pinned.payload) if pinned is not None else 0
        if len(payload) + pinned_bytes > MAX_BYTES or 1 + int(pinned is not None) > MAX_ROWS:
            removed = 1  # this row cannot fit even if all unpinned rows were evicted
        else:
            if not _rows:
                _retry_after = 0.0
            _offer_seq += 1
            seq = _offer_seq
            if distinct:
                key = (*key, seq)
            _rows[key] = _Held(payload, seq, ids, dependencies, distinct)
            _bytes += len(payload)
            while len(_rows) > MAX_ROWS or _bytes > MAX_BYTES:
                # Progress goes first, but a writer keeps its charged bytes and its visible debt.
                victim = next((k for k in _rows if k[1] == "progress" and k != _in_flight), None)
                _discard(victim if victim is not None else next(k for k in _rows if k != _in_flight))
                removed += 1
            if key not in _rows:
                seq = 0
        announce = bool(removed) and not _eviction_burst
        if removed:
            _counts["evicted"] += removed
            _eviction_burst = True
    if announce:
        log.info("Dialogue retry capacity exceeded; progress lost first, counts in dialogue_retry.snapshot")
    _wake_if_due()
    return seq


def _payload(root, stream, row, feed=False, shown=None) -> bytes:
    return json_dumps_utf8([root, stream, row, bool(feed), shown or {}], ensure_ascii=False).encode("utf-8")


def retain(root, stream, row, *, feed=False, **shown) -> None:
    """Keep a legacy row's content identity, feed flag and appearance facts for idempotent replay."""
    from ouroboros.chat_chain import row_address

    name = dialogue_root(root)
    address = row_address(row)
    ids = _progress_ids(row) if stream == "progress" else frozenset()
    key = (name, stream, address["chat_id"], address["ts"], address["row_sha256"])
    _remember(key, _payload(name.path, stream, row, feed, shown), ids=ids, dependencies=ids)


def _progress_ids(row) -> frozenset[str]:
    from ouroboros.dialogue_store import _TASK_KEYS, facts

    columns = facts(row)
    return frozenset(columns[key] for key in _TASK_KEYS if columns[key])


def retain_progress(root, row: dict, *, lineage: Iterable[str] | None = ()) -> int:
    """Keep one frozen, addressed offer after a proven refusal, returning its barrier position or zero on loss.

    ``lineage`` is the extra known ancestry for send ordering (None if unproved); SSE uses the row's own ids.
    The caller owns the live frame, including when this bounded buffer refuses the row.
    """
    name = dialogue_root(root)
    try:
        payload = _payload(name.path, "progress", row)
        ids = _progress_ids(row)
        dependencies = None if lineage is None else ids.union(lineage)
    except (TypeError, ValueError, OverflowError) as exc:
        _count_refusal("retry_refused", "progress", exc)
        return 0
    return _remember((name, "progress"), payload, ids=ids, dependencies=dependencies, distinct=True)


def _pending(roots, wanted, through, *, exact, in_flight_only=False) -> ProgressTicket | None:
    if not roots or through == 0 or (exact and not wanted):
        return None
    with _lock:
        if in_flight_only:
            active = _rows.get(_in_flight)
            rows = () if active is None else ((_in_flight, active),)
        else:
            rows = reversed(_rows.items())
        for key, held in rows:
            if key[1] != "progress" or key[0].key not in roots or (through is not None and held.seq > through):
                continue
            ids = held.ids if exact else held.dependencies
            if wanted is None or (not exact and not ids) or (ids and not ids.isdisjoint(wanted)):
                return key, held.seq
    return None


def progress_predecessor(root, task_ids: Iterable[str] | None, *, through: int | None = None) -> ProgressTicket | None:
    """Latest owed progress, including unknown sources that may precede this delivery, through the optional cut."""
    return _pending({dialogue_root(root).key}, None if task_ids is None else frozenset(task_ids), through, exact=False)


def predecessor_still_retained(ticket: ProgressTicket) -> bool:
    """A withdrawn or evicted legacy content key can be reused, but its sequence cannot."""
    key, seq = ticket
    with _lock:
        return (held := _rows.get(key)) is not None and held.seq == seq


def pending_progress(root, task_ids: Iterable[str] | None, *, through: int | None = None) -> int:
    """The sequence of the latest owed predecessor, or zero."""
    ticket = progress_predecessor(root, task_ids, through=through)
    return ticket[1] if ticket is not None else 0


def pending_across(canonical_roots: frozenset[str], ids: frozenset[str], *,
                   through: int | None = None, in_flight_only: bool = False) -> int:
    """Latest exact progress ticket in the selected roots and cut; zero for none. No path or store reads.

    A claimed row remains visible until its write attempt settles. At a watch deadline the caller can
    inspect just that claim instead of waiting for storage debt without an active attempt.
    """
    ticket = _pending(canonical_roots, ids, through, exact=True, in_flight_only=in_flight_only)
    return ticket[1] if ticket is not None else 0


_SQLITE_ROW_ERRORS = (sqlite3.IntegrityError, sqlite3.DataError, sqlite3.InterfaceError, sqlite3.ProgrammingError)
_ROW_ERRORS = (ValueError, TypeError, OverflowError, *_SQLITE_ROW_ERRORS)


def retryable_progress_error(exc: BaseException) -> bool:
    """Retry proven no-effect storage failures from ``append_progress``, never bad rows or ambiguous writes."""
    from ouroboros import store

    proof = getattr(exc, "rollback_confirmed", None)
    if isinstance(exc, OSError):
        return proof is None or proof is True  # raw OSError from append_progress precedes placement
    if proof is not True or not isinstance(exc, store.StoreError):
        return False
    cause = exc.__cause__
    if isinstance(cause, _SQLITE_ROW_ERRORS):
        return False  # the dialogue store can also type a bad row (e.g. DataError) as StoreLost
    if isinstance(exc, (store.StoreBusy, store.StoreLost, store.StoreMigrating, store.StoreRetired)):
        return True
    return cause is None or isinstance(cause, (sqlite3.DatabaseError, OSError))


def append_progress(root, row):
    """One attempt at a progress row for its writer thread, which emits the live frame: no idempotent match, no retry
    buffer. ``ValueError``/``OSError`` before COMMIT propagate; else ``StoreError`` with ``rollback_confirmed`` (True: not
    stored, False: unknown) and ``store_phase`` (``acquire``, ``body``, ``commit``), a ``StoreBusy`` naming
    ``contention`` only for SQLite's exact lock refusal. An unconfirmed COMMIT is read back once at its coordinate,
    never written again: the exact whole row there is the receipt, another or none no effect."""
    from ouroboros import dialogue_store as ds, store

    placed: list[ds.Receipt] = []
    try:
        return ds.append(root, "progress", row, emit_live=False, _placed=placed)
    except Exception as exc:
        if not placed and isinstance(exc, (ValueError, OSError)):
            raise
        raw = exc.__cause__ if isinstance(exc, store.StoreError) else exc
        error = exc if isinstance(exc, store.StoreError) else store.StoreError(f"dialogue progress append failed: {exc!r}")
        if isinstance(error, store.StoreBusy) and isinstance(raw, sqlite3.Error) and not store.busy(raw, exact=True):
            error.reason = "unknown"  # only its words name a lock: no proven contention
        confirmed = not placed or getattr(exc, "rollback_confirmed", getattr(raw, "rollback_confirmed", None)) is True
        if not confirmed:  # a read, expansion or close that fails leaves the outcome unknown
            with contextlib.suppress(Exception):
                if ds._progress_placement_matches(root, placed[0]):
                    return placed[0]
                confirmed = True
        error.rollback_confirmed = confirmed  # before COMMIT: a lease ends an open transaction without one
        error.store_phase = "commit" if placed else getattr(error, "store_phase", None) or "body"
        if error is exc:
            raise
        raise error from exc


def append_quietly(root, stream, row, **kwargs):
    """Best-effort append. Legacy progress waits behind already-owed related progress."""
    from ouroboros import dialogue_store as ds, store

    before_append()
    bound = dialogue_root(root) if stream == "progress" and _rows else None
    if bound is None or not pending_progress(bound, _progress_ids(row) or None):
        try:
            with store.acquisition_budget(0):
                return ds.append(os.fspath(root) if isinstance(root, DialogueRoot) else root, stream, row, **kwargs)
        except (store.StoreError, OSError, ValueError):
            pass
    if stream == "progress":
        ds._stream_live(row)
    retain(bound or root, stream, row, feed=kwargs.get("feed", False), **{
        key: list(kwargs[key]) if key != "room_revisions" and kwargs[key] is not None else kwargs[key]
        for key in ("also_feed", "room_revisions", "appearances", "shown_in") if key in kwargs})
    return None


def snapshot() -> dict:
    with _lock:
        return {**_counts, "rows": len(_rows), "bytes": _bytes, "max_rows": MAX_ROWS, "max_bytes": MAX_BYTES}


def held_rows(root, stream) -> list:
    """Rows still held for this stream, including the in-flight row, oldest first (``unanswered_owner_mail``)."""
    name = dialogue_root(root)
    with _lock:
        payloads = [held.payload for key, held in _rows.items()
                    if key[0] == name and key[1] == stream]
    return [json.loads(payload)[2] for payload in payloads]


def _count_refusal(outcome: str, stream: str, exc: Exception) -> None:
    with _lock:
        _counts[outcome] = _counts.get(outcome, 0) + 1
    log.warning("Dialogue retry retired %s row: %s (%s)", stream, outcome, type(exc).__name__)


def _append_held(root: DialogueRoot, held: _Held, wait_sec: float, can_start) -> str:
    from ouroboros import dialogue_store as ds, store, task_activity_facts

    ordered = held.distinct
    stream = "progress" if ordered else "legacy"
    legacy_appending = False
    try:
        path, stream, row, feed, shown = json.loads(held.payload)
        with store.acquisition_budget(wait_sec):
            if ordered:
                receipt = ds.append_progress(path, row)
            else:
                legacy_appending = True
                ds.append(path, stream, row, feed=feed, idempotent=True, emit_live=False, **shown)
                legacy_appending = False
                if stream == "chat":
                    if not can_start():
                        return "wait"  # retain the owed notice receipt; the chat append is idempotent
                    from ouroboros.notice_receipts import record
                    record(path, row)
    except Exception as exc:
        if ordered:
            if retryable_progress_error(exc):
                return "wait"
            proof = getattr(exc, "rollback_confirmed", None)
            no_write = proof is True or (proof is None and isinstance(exc, _ROW_ERRORS))
            _count_refusal("retry_refused" if no_write else "retry_unknown", stream, exc)
        else:
            # The row classification applies to append, not to a subsequent notice receipt.
            row_errors = _SQLITE_ROW_ERRORS if legacy_appending else sqlite3.IntegrityError
            if isinstance(exc, (store.StoreError, OSError)) and not isinstance(exc.__cause__, row_errors):
                return "wait"  # legacy replay is idempotent, even if the earlier write might have landed
            _count_refusal("retry_refused", stream, exc)
        return "retire"
    if stream == "progress":
        try:
            if ordered:
                task_activity_facts.record_narration(root, receipt.row, seq=receipt.seq, defer=True)
            else:
                task_activity_facts.owe_late_narration(root, row)
        except Exception:
            log.warning("Dialogue retry saved progress but could not owe its card line", exc_info=True)
    return "written"


def drain(*, wait_sec=ACQUISITION_SLICE_SEC, deadline=None, may_continue=None, after_progress=None) -> int:
    """Try a finite FIFO snapshot, then owed card lines. Only shutdown supplies a monotonic deadline.

    A retryable refusal keeps the head; a settled failure releases it. The row
    stays charged and visible throughout the attempt. The serving duty may take
    newly eligible deliveries after a progress release, before the next write.
    """
    from ouroboros import task_activity_facts

    global _in_flight, _eviction_burst, _retry_after
    acquire_until = time.monotonic() + wait_sec
    if deadline is not None:
        acquire_until = min(acquire_until, deadline)

    def can_start():
        return (deadline is None or time.monotonic() < deadline) and (may_continue is None or may_continue())

    if not _draining.acquire(blocking=False):
        return 0
    done = 0
    try:
        with _lock:
            batch = [(key, held.seq) for key, held in _rows.items()]
        for key, seq in batch:
            if not can_start():
                break
            if deadline is not None:
                if not os.path.isdir(key[0]):
                    continue  # a gone drive stays owed, not recreated
                if not can_start():  # the observation of a drive can itself wait on storage
                    break
            with _lock:
                held = _rows.get(key)
                if held is None or held.seq != seq:  # a reinserted legacy content key is a later offer
                    continue
                _in_flight = key
            outcome = "retire" if held.distinct else "wait"
            try:
                outcome = _append_held(key[0], held, max(0, acquire_until - time.monotonic()), can_start)
            finally:
                with _lock:
                    _in_flight = None
                    if outcome == "wait":
                        _retry_after = time.monotonic() + ACQUISITION_SLICE_SEC
                    else:
                        _discard(key)
                        _retry_after = 0.0
                        if not _rows:
                            _eviction_burst = False
                        if outcome == "written":
                            _counts["retried_ok"] += 1
                            done += 1
            if outcome == "wait":
                break
            if key[1] == "progress" and after_progress is not None and can_start():
                after_progress()
    finally:
        try:
            if can_start():
                task_activity_facts.write_owed(deadline=deadline, may_continue=may_continue)
        finally:
            _draining.release()
    return done


def before_append() -> None:
    """Workers have no delivery duty: try prior rows without delaying this live row."""
    from ouroboros.utils import in_worker_process
    if in_worker_process():
        drain(wait_sec=0)


def finish() -> None:
    """One exit attempt; discard unclaimed leftovers, leaving any active write's outcome unknown."""
    # The serving duty already has a bounded close. Only a process without that duty gets a finalizer pass.
    if _wake is None:
        drain(deadline=time.monotonic() + ACQUISITION_SLICE_SEC)
    with _lock:
        leftovers = [key for key in _rows if key != _in_flight]
        _counts["lost_at_exit"] += len(leftovers)
        for key in leftovers:
            _discard(key)
        active = _in_flight is not None
    if leftovers:
        log.info("Dialogue retry process exit lost %d retained rows", len(leftovers))
    if active:
        log.info("Dialogue retry process exit has an unconfirmed in-flight write")


atexit.register(finish)
# multiprocessing workers run their own finalizers even when bypassing atexit.
from multiprocessing.util import Finalize
_finalizer = Finalize(None, finish, exitpriority=10)
