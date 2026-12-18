"""Collect changed plan candidates at zero spend; a pending seat remains the debt.

Task writes and durable producer publications queue the candidate's own signature.
Missed wakes coalesce per root/task in RAM until a dispatch check commits them, or
process exit. Boot rechecks the plan index for that crash window. Stop or contention
keeps the pass due even if another read failed. That failure stays recorded until
a successful pass; by itself it rests until boot or a new change. Neither a failed
read nor an examined wake settles a plan seat.
"""
import json
import logging
import pathlib
import threading
from time import time as _now

from ouroboros import maintenance_jobs, store

JOB = "ended_plan_asks"
SOURCE = "plan_collection_source"  # obsolete install-wide publication marker
CHANGED = "plan_collection_changed"
# A missed exact engine lookup has no producer to nudge us. Its next chance rides the existing
# reconcile cadence, never today's repeated producer wakes or the history discovery branch.
CREDIT_RECHECK_SEC = 300
_DUE = "set_name=? AND COALESCE(CASE WHEN json_valid(facts) THEN json_extract(facts,'$.retry_at') END, 0)<=?"
_owed = {}
_owed_lock = threading.Lock()


def task_written(txn, task_id, columns):
    if not columns:
        return
    if columns.get("plan_collection_pending") != 0:
        txn.put_row(CHANGED, task_id, {"signature": [columns.get("write_seq"), columns.get("updated_at")]})
    else:
        txn.delete_row(CHANGED, task_id)


def producer_published(root, token):
    """Nonblocking publication after durability; dispatch replays any missed store write."""
    try:
        root = pathlib.Path(root).resolve()
        with _owed_lock:
            _owed.setdefault(root, {})[str(token[0])] = {"producer": token}
        _flush(root)
    except Exception:
        logging.getLogger(__name__).debug("Plan publication awaits dispatch or startup", exc_info=True)
    try:
        from ouroboros.maintenance import child
        child.request()
    except Exception:
        logging.getLogger(__name__).debug("Plan dispatch awaits reconcile", exc_info=True)


def _flush(root):
    """Transfer this root's owed wakes; retire only the exact snapshots committed."""
    root = pathlib.Path(root).resolve()
    with _owed_lock:
        if not _owed.get(root):
            return
    with store.acquisition_budget(0), store.open_store(root, write=True) as txn:
        # Snapshot under the store's write gate: an older flush cannot overwrite a newer one.
        with _owed_lock:
            owed = dict(_owed.get(root, {}))
        for task_id, facts in owed.items():
            if txn.row(task_id, "plan_collection_pending") != 0:
                txn.put_row(CHANGED, task_id, facts)
    with _owed_lock:
        current = _owed.get(root, {})
        for task_id, facts in owed.items():
            if current.get(task_id) is facts:
                del current[task_id]
        if not current:
            _owed.pop(root, None)


def recover_startup(txn):
    """One indexed existence check covers death between a retained reply and its wake; a failed discovery runs again."""
    if (txn.meta(maintenance_jobs.PREFIX + JOB) or {}).get("state") == "failed" or txn.conn.execute(
            "SELECT 1 FROM tasks WHERE plan_collection_pending IS NULL OR plan_collection_pending=1 LIMIT 1").fetchone():
        maintenance_jobs.record_in(txn, JOB, state="pending")


def due(root, row, facts, child):
    _flush(root)  # before spawning: the child reads durable tokens, never the server's RAM
    if row.get("state") == "pending" or not row.get("addressed"):
        return True
    with store.open_store(root, write=False) as txn:
        return txn.conn.execute(f"SELECT 1 FROM obligations WHERE {_DUE} LIMIT 1", (CHANGED, _now())).fetchone() is not None


def run(root, should_stop):
    from ouroboros.late_review_marks import _collect_ended_plan_asks
    from ouroboros.maintenance import _contention
    from ouroboros.task_store import plan_collection_candidates

    row = maintenance_jobs.job(root, JOB) or {}
    with store.open_store(root, write=False) as txn:
        queued = txn.conn.execute(f"SELECT id, facts FROM obligations WHERE {_DUE} ORDER BY id", (CHANGED, _now())).fetchall()
    changes = dict(queued)  # retain the opaque SQL value for CAS; a damaged wake still names a candidate
    discover = row.get("state") in ("pending", "failed") or not row.get("addressed")
    operations = {} if discover else {
        task: set(ops) for task, facts in changes.items() if (ops := _timed_operations(facts))}
    retry, error, acknowledged, rechecks = False, "", [], {}

    def unavailable(exc):
        nonlocal retry, error
        if _contention(exc):
            retry = True
            return True
        error = error or type(exc).__name__
        return False

    def selected():
        if discover:
            try:
                yield from plan_collection_candidates(root, stop=should_stop, on_unavailable=unavailable)
            except (store.StoreError, OSError, ValueError) as exc:
                unavailable(exc)
        yield from changes  # an interrupted index scan does not hide queued candidates

    def checked(task_id, failure, contention, external):
        nonlocal retry
        if failure is not None:
            contention |= unavailable(failure)
        if contention:
            retry = True
            return  # also retry a contended candidate that has no wake left
        if external:
            rechecks[task_id] = sorted(external)
            return
        if task_id in changes:
            acknowledged.append((CHANGED, task_id, changes[task_id]))

    settled = _collect_ended_plan_asks(root, should_stop, candidates=selected(), on_check=checked, retry_operations=operations)
    state = "pending" if retry or should_stop() else "failed" if error else "done"
    # Record failed examination and retire exactly the observed wake together. Queue I/O failures
    # reach maintenance's own exception boundary; a replacement token survives the compare-and-delete.
    with store.open_store(root, write=True) as txn:
        txn.conn.executemany("DELETE FROM obligations WHERE set_name=? AND id=? AND facts=?", acknowledged)
        retry_at = _now() + CREDIT_RECHECK_SEC
        for task_id, ops in rechecks.items():
            # Don't replace a fresh writer signal or resurrect a task whose collector already settled it.
            seen = txn.conn.execute("SELECT facts FROM obligations WHERE set_name=? AND id=?", (CHANGED, task_id)).fetchone()
            if (seen[0] if seen else None) == changes.get(task_id) and txn.row(task_id, "plan_collection_pending") == 1:
                txn.put_row(CHANGED, task_id, {"retry_at": retry_at, "credit_operations": ops})
        maintenance_jobs.forget_in(txn, JOB, "inputs", *(("error",) if state == "done" else ()))
        maintenance_jobs.record_in(txn, JOB, state=state, addressed=True,
                                   **({"error": error} if error else {}))
        txn.conn.execute("DELETE FROM meta WHERE key=?", (SOURCE,))
    return {"state": state, "items": settled}


def _timed_operations(raw):
    try:
        ops = json.loads(raw).get("credit_operations")
        return ops if isinstance(ops, list) and all(isinstance(op, str) and op for op in ops) else ()
    except (ValueError, TypeError, AttributeError):
        return ()
