"""Reads who still holds a task before the queue is changed. A changed or unreadable record gives no right to change
the queue.

Addressed result reads shared by ownership checks before queue mutation.

A pass reads each body once, signed by the store in the same transaction. A reuse
re-checks that signature — UNCHANGED, CHANGED or BUSY — without waiting under the
queue RLock: a changed or unreadable row means unknown ownership, never permission
to mutate, and a busy store is neither a change nor proof of sameness. Locked
callers supply the reads they prepared before acquiring the lock. A drive's move
brings its own signed rows and compares them all once, at its barrier. A diagnostic
caller can check the exact store error on a fresh preparation even when the
ownership predicate conservatively reports a holder.
"""
from __future__ import annotations

import copy
import logging
import pathlib
import threading

log = logging.getLogger(__name__)

UNCHANGED, CHANGED, BUSY = "unchanged", "changed", "busy"


class OwnershipChanged(ValueError):
    """A prepared durable task-result row changed mid-pass; retry on a fresh read without faulting or acking."""

    def __init__(self, message: str, *, task_id: str = "", state: str = CHANGED) -> None:
        super().__init__(message)
        self.task_id = task_id
        self.state = state
_SETTLEMENT_READS = threading.local()
# A hard memory bound on unconsumed preparations per thread (each holds parsed result bodies);
# a multi-occupant settlement prepares one per occupant, far below it. An evicted one is
# reported unknown by its locked follow-up, which retains the drive (never a wrong settle).
_PREPARED_READS_MAX = 64


def settlement_control_fields(row):
    """Ownership's non-lineage fields, beside status and retry pointers in an addressed drive proof."""
    from ouroboros.review_operation import OPERATIONS_FIELD

    fields = {key: row[key] for key in ("owner_pause", "execution_owner", OPERATIONS_FIELD) if key in row}
    if isinstance(pause := row.get("budget_pause"), dict):  # queue_kept needs no saved working state
        fields["budget_pause"] = {key: pause[key] for key in ("state", "source_ref") if key in pause}
    return fields


def without_stack(exc):
    """The same refusal as a value to keep and raise again. The caught one holds its traceback, whose frames hold this
    reader and every body it has read: a circle only a full collection opens, in a server a pass of bodies each time."""
    try:
        kept = copy.copy(exc)
    except Exception:  # its class takes other arguments than it keeps
        kept = type(exc).__new__(type(exc), *exc.args)
        kept.__dict__.update(exc.__dict__)
    if exc.__cause__ is not None:  # a busy store is told from damage by what lies under the error, named or not
        kept.__cause__ = without_stack(exc.__cause__)
    elif exc.__context__ is not None:
        kept.__context__ = without_stack(exc.__context__)
    return kept.with_traceback(None)


class TaskOwnershipRead:
    def __init__(self, root, *, signed_result=None):
        self.root = pathlib.Path(root)
        # A drive move's own signed reads (``drive_use.DriveUse.for_move``, their one caller): its barrier compares every
        # stamp kept here, with its family's, in the transaction it moves under (``DriveUse.recheck``), so a reuse on the
        # way there re-checks nothing. A caller that acts without such a barrier must not pass them.
        self.signed_result = signed_result
        self.rows = {}
        self.stamps = {}
        self.errors = {}
        self.store_error = None  # a fault observed by this preparation, not a liveness verdict

    def _stamp(self, task_id):
        from ouroboros.task_store import signature

        return signature(self.root, task_id)

    def load(self, task_id):
        from ouroboros.store import StoreError
        from ouroboros.task_results import load_task_result
        from supervisor import queue

        if task_id in self.errors:
            raise without_stack(self.errors[task_id])
        if task_id in self.rows:
            state = self.recheck((task_id,))  # a drive move's: at its barrier
            if state == BUSY:  # unknown, not a change: the cause names the contention a sweep waits out
                from ouroboros.store import StoreBusy
                raise ValueError('ownership result busy during this pass') from StoreBusy(
                    'ownership re-check found the store busy', reason='contention')
            if state != UNCHANGED:
                raise OwnershipChanged(f'ownership result {state} during this pass',
                                       task_id=str(task_id), state=state)
            return self.rows[task_id]
        if queue._queue_lock._is_owned():
            raise RuntimeError('prepare durable ownership before taking the queue lock')
        try:
            row, stamp = (self.signed_result(task_id) if self.signed_result is not None else
                          load_task_result(self.root, task_id, strict=True, signed=True))
            self.rows[task_id] = row or {}
            if stamp is None:
                from ouroboros.owner_pause import read_fence
                read_fence(self.root, task_id)  # Preserve missing/quarantined fence authority.
        except Exception as exc:
            kept = self.errors[task_id] = without_stack(exc)
            if self.store_error is None and isinstance(exc, StoreError):
                self.store_error = kept
            raise
        self.stamps[task_id] = stamp
        return self.rows[task_id]

    def prepared(self, task_id):
        """The row as read before the queue lock, with no re-check: a task without a retry
        pointer is addressed by its physical id, and its live worker rewriting the row
        between preparation and the lock changes nothing about who owns it."""
        if task_id in self.rows:
            return self.rows[task_id]
        return self.load(task_id)

    def recheck(self, task_ids):
        """UNCHANGED, CHANGED or BUSY for prepared rows (a drive move's: UNCHANGED, its barrier
        compares them). Under the queue lock the signature probe never waits (``acquisition_budget(0)``): a busy store is unknown."""
        from contextlib import nullcontext
        from ouroboros.store import StoreBusy, StoreError, acquisition_budget
        from supervisor import queue

        if self.signed_result is not None:
            return UNCHANGED
        budget = acquisition_budget(0) if queue._queue_lock._is_owned() else nullcontext()
        try:
            with budget:
                return UNCHANGED if all(self.stamps[tid] == self._stamp(tid) for tid in task_ids) else CHANGED
        except StoreError as exc:
            if self.store_error is None:
                self.store_error = without_stack(exc)
            if isinstance(exc, StoreBusy):
                return BUSY
            raise

    def unchanged(self, task_ids):
        """True only for a proven-unchanged set; busy or changed cannot authorize a mutation. A read of rows the mover signed
        proves nothing here: its barrier does (``recheck``)."""
        return self.recheck(task_ids) == UNCHANGED



def prepare_retry_chain(q, task_id, read):
    """Read each reciprocal-chain candidate once; the locked resolver validates it."""
    seen = set()
    while task_id and task_id not in seen:
        seen.add(task_id)
        row = read(task_id)
        successor = str(row.get('superseded_by') or '').strip()
        if not successor or successor != str(row.get('retry_task_id') or '').strip():
            break
        if len(seen) > max(0, int(getattr(q, 'QUEUE_MAX_RETRIES', 0) or 0)):
            break  # The resolver reports the existing retry-authority violation.
        task_id = successor


def settlement_reads(root, task_id, *, locked, prepared=None):
    """Carry only the pre-interlock probe into its locked mutation check.

    No locked parse or unlock/relock gap in a multi-occupant drive settlement.
    A locked caller without a preparation receives unknown liveness.
    """
    pending = getattr(_SETTLEMENT_READS, 'pending', None)
    if pending is None:
        pending = _SETTLEMENT_READS.pending = {}
    key = str(root), task_id
    if prepared is not None:
        pending.pop(key, None)
        pending[key] = prepared
        while len(pending) > _PREPARED_READS_MAX:  # memory bound: the oldest unconsumed preparation goes
            pending.pop(next(iter(pending)))
        return prepared
    if locked:
        return pending.pop(key, None)
    return TaskOwnershipRead(root)


def observe_cancel_retry(q, task_id):
    """Read the physical retry witness off Q and revalidate under the same lock as admission.

    A top-level timeout retry has a new physical id while the old id stays the logical/status handle. If
    admission won the race, cancellation follows the host-written lineage; if not, ordinary custody settles
    the old attempt and the reaper's final terminal check suppresses the clone."""
    from supervisor.queue_transitions import _live_retry_target_locked

    try:
        reads = TaskOwnershipRead(q.DRIVE_ROOT)
        prepare_retry_chain(q, task_id, reads.load)
        with q._queue_lock:
            retry_target, settled_retry_status = _live_retry_target_locked(q, task_id, results=reads)
    except Exception as exc:
        # A busy store or a changed chain row under the lock is UNKNOWN: nothing
        # was claimed or touched, the intent stays open, the watchdog retries.
        log.error(
            "Cancellation retry-lineage authority is indeterminate for %s (%s)",
            task_id,
            exc,
            exc_info=True,
        )
        return None
    return reads, retry_target, settled_retry_status


def cascade_retry_leaf(root, task_id):
    """Read the admitted retry leaf off Q in the same snapshot as its bounded lineage."""
    from ouroboros.cancel_retry_lineage import cancel_target_document, validated_retry_chain
    from ouroboros.store import open_store

    with open_store(root, write=False) as txn:
        pointers = txn.row(task_id, "superseded_by", "retry_task_id")
        if pointers is None or (not pointers[0] and pointers[1] in (None, "", task_id)):
            return None  # no retry chain: ordinary custody already handles the exact id
        leaf, _ = validated_retry_chain(root, task_id, txn=txn, legacy_pair=True)
        return cancel_target_document(root, leaf, txn=txn)
