"""Background maintenance: named jobs in separate lanes, never on a server thread.

Work whose cost grows with accumulated history (the history imports, the retirers, and the other
named jobs in ``JOBS``) runs in a child process at background priority: under one GIL a server
thread doing it turns every request's I/O into waiting. Each job keeps its facts in its
``maintenance_jobs`` row of ``state/current.sqlite``, so "once" is a fact of the installation,
a restart of either process resumes from the recorded facts, and a second run over unchanged
inputs decodes no history body, copies nothing and commits nothing.

Server half: ``child`` (``MaintenanceChildren``, one dispatch slot per lane). The supervisor calls
``tick`` after reconciliation and when a look is owed (the first tick or a producer's ``request``).
The dispatcher reserves the slot; the lane thread reads the due facts and spawns only for due work.
The trash lane retries unchanged holds on the reconcile cadence (``request(retry=True)``), looks
only at its own facts, and requests an ordinary look for retirement after its child runs. The
checkpoint lane looks when the server's 20 s duty asks it by name (``request(lane="checkpoint")``) and
again after each child that left its job done (``_look_again``); the look reads the WAL logs' headers
before its job's row (``FACT_FIRST``, ``store_checkpoint``), and a clean child run of it writes no
``maintenance`` row (``_unclean_only``): each pass is a row of the store-timing journal.
Providerless boot uses the ordinary slot for dialogue alone, retrying contention until the job rests.
The spawn is the existing custodied one (``startup_historical_audit.
spawn_maintenance_job``: session custody, its own process group, a parent lifeline; ``stop`` and
``live_children`` serve the Panic and exit census). Queue-owned work (orphan recovery) stays in the
server: a fresh child owns no queue. The drives lane's child settles finished works' drives and asks the
server for the liveness probe and the queue lock while it works (``drive_pass``); the server's reconcile
sweep asks for its look. After an ordinary child run not ended by Stop or Panic the server tells the owner
once what each one-time walk did, when it is over (``delegate_result_taken``/``historical_retirement.deliver_receipt``).

The update door (``gateway/control._stop_repo_writers``) is the one stop that can be taken back. While the
serving root's writer gate is closed (``bind_hold``) no lane reserves an ordinary look or starts a child, and the
door asks the lanes to yield before it interrupts any author (``settle``): published children end, a launch in
flight is waited for, and a lane that cannot be settled declines the request. A pass the door refused or
interrupted keeps that fact itself (the door may reopen before the lane reads why its child ended): it stays owed,
the boot's one dialogue call included, and a child the door ended is journaled ``yielded`` and delivers no receipt
(a refusal before any child writes no row); ``stop`` remains the terminal, one-way door of Close, Restart, Quit,
Panic and Fault.

Lanes: trash, WAL checkpoint, child-ref promotion, the body's Git store, finished drives and finished tasks' call records
each have one child of their own (``OWN_LANES``); a long backlog there cannot hold the ordinary jobs, and they cannot hold it. Only
manual runs without a lane use the whole catalog. The promotion lane reads the promotion inventory, the other own
lanes no store facts.

Child half: ``main`` (``python -m ouroboros.maintenance [--lane LANE]``) lowers its priority (the drives lane's excepted:
the server's queue lock waits for it) and runs its lane's ``JOBS`` in order, each asking its own facts again, and prints one bounded JSON report.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import json
import logging
import os
import pathlib
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from ouroboros import (body_git_store, call_record_fold, delegate_capture_job, delegate_pending, delegate_result_taken,
                       dialogue_conversation_index, dialogue_word_index, drive_pass, evidence_index_retry,
                       historical_retirement, maintenance_jobs, maintenance_retirement, plan_collection_job,
                       place_arrivals, record_compression, room_appearances, room_messages, store, store_checkpoint,
                       subagent_metrics, store_bindings, task_store)
from ouroboros.held_launches import end_held_launches, settle_held_launch, still_ending
from ouroboros.startup_historical_audit import _REPORT_BYTES, finish_maintenance_job, read_job_report, spawn_maintenance_job

log = logging.getLogger(__name__)
PURPOSE = "maintenance"  # the custody purpose and the module the child runs


def _plain(value: Any) -> Any:
    """The JSON form a job row stores, so a fresh reading compares equal to a recorded one."""
    return json.loads(json.dumps(value, default=str))


def _store_facts(root: pathlib.Path) -> Dict[str, Any]:
    """The dispatcher's store reading, one read transaction: the revision and each pending
    promotion member's row signature (indexed flag column; no body)."""
    from ouroboros.obligations import members_in

    with store.open_store(root, write=False) as txn:
        return {"revision": txn.revision(),
                "promotions": {task_id: _plain(txn.row(task_id, "write_seq", "updated_at"))
                               for task_id in members_in(txn, "promotions")}}


def _now() -> str:
    from ouroboros.utils import utc_now_iso

    return utc_now_iso()


# ---- jobs ------------------------------------------------------------------------------------

def _promotion_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Select by row signature and body epoch. The walk rechecks watched facts
    (``child_promotion_retry.unchanged_unavailable_retry``)."""
    from ouroboros.source_retention import memo_epoch

    observed, epoch = row.get("observed") or {}, memo_epoch()
    return any((observed.get(task_id) or {}).get("signature") != signature
               or (observed.get(task_id) or {}).get("epoch") != epoch
               for task_id, signature in facts["promotions"].items())


def _promotion_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """The pending child-ref promotion retry (copies a settled child's call history and sources
    into the canonical store under the task's custody file lock); its durable observations are
    this job's row, its state is written only when it changes."""
    from ouroboros.observability import retry_pending_child_ref_promotions

    report = retry_pending_child_ref_promotions(root, stop=should_stop)
    row = maintenance_jobs.job(root, "child_ref_promotion") or {}
    state = "pending" if _promotion_due(root, row, _store_facts(root), True) else "done"
    if row.get("state") != state:
        maintenance_jobs.record(root, "child_ref_promotion", state=state)
    return {"state": state, "items": len(report["retried"])}


def _legacy_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Scheduled (``pending``) by the boot detector or the explicit command (``store_import``);
    an interrupted run (``running``) resumes at its cursor; a failed one waits to be scheduled."""
    return row.get("state") in {"pending", "running"}


def _legacy_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """``store_import.run_legacy_reconcile``: the reconcile of the files a store-unaware body wrote,
    root and every descendant drive, with its own durable cursor in this job's row."""
    from ouroboros import store_import

    reconcile = getattr(store_import, "run_legacy_reconcile", None)
    if reconcile is None:  # a body without the job: the row waits for one that has it
        return {"state": "pending", "items": 0}
    row = reconcile(root, should_stop=should_stop) or {}
    return {"state": str(row.get("state") or "unknown"), "items": int(row.get("done") or 0)}


def _trash_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Drives a settlement moved aside (``state/custody_trash``) wait for their deletion. An entry
    the last run could not remove is no reason to spawn the child until its identity changes, and
    the child retries it whenever it runs for another job: a released handle (Windows, a scanner)
    changes neither its inode nor its time. The trash lane's retry look (``child``: the reconcile
    cadence) tries unchanged entries again. An unreadable identity does not prove absence. A recorded
    ``retire_owed`` or a name missing from a whole listing may still owe its retirement wake.
    An unreadable listing cannot settle that debt and does not itself spawn a retry."""
    from ouroboros.task_custody import custody_trash_scan

    observed = {**(row.get("stuck") or {}), **(row.get("held") or {})}
    try:
        entries, complete = custody_trash_scan(root)
    except OSError:
        return False  # a denied or partial listing is neither work nor provable absence
    if row.get("retire_owed"):
        return complete
    listed = dict(entries)
    gone = complete and any(name not in listed for name in observed)
    if child:
        return bool(entries) or gone
    return gone or any(name not in observed or (identity is not None and observed[name] != identity)
                       for name, identity in listed.items())


def _trash_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """Delete the moved drives (each was custodied under the queue lock before its move; nothing
    serves or references it), so a child drive's tree is removed off the serving process. The row is
    written only when something changed: a retry that leaves the same entries stuck commits nothing.
    Stop leaves the old status and aggregate holds; it does not invalidate the earlier enumeration
    or confirmed removals. Drop only those confirmed-gone names when scheduling their retirement.
    ``retire_owed`` is set before the first unlink attempt (except an unchanged stuck entry's retry)
    and cleared in the transaction that schedules retirement. An unreadable enumeration cannot settle
    that debt. The same nonblocking lock excludes the compatible manual CLI; run owns contention."""
    from ouroboros.task_custody import remove_custody_trash

    with store.name_lock(root, "custody_trash.lock", timeout_sec=0):
        row = maintenance_jobs.job(root, "custody_trash") or {}
        observed = {**(row.get("stuck") or {}), **(row.get("held") or {})}
        owed, stopped = [bool(row.get("retire_owed"))], []

        def before_unlink(entry: pathlib.Path) -> None:
            if owed[0]:
                return
            with contextlib.suppress(OSError):
                info = entry.lstat()
                if observed.get(entry.name) == [info.st_ino, info.st_mtime_ns]:
                    return  # an unchanged stuck entry's retry commits nothing before its attempt
            maintenance_jobs.record(root, "custody_trash", retire_owed=True)
            owed[0] = True

        def stop() -> bool:
            if should_stop():
                stopped.append(True)
            return bool(stopped)

        listing: Dict[str, List[str]] = {}  # populated only after the initial enumeration succeeds
        report = remove_custody_trash(root, stop=stop, before_unlink=before_unlink,
                                      notify_retirement=False, listing=listing)
        complete = not stopped and not report.get("incomplete")
        removed, held = report["removed"], report.get("held") or {}
        state = "failed" if report["stuck"] else "done"
        gone = set(listing.get("gone", ()))
        enumerated = "initial" in listing
        if enumerated:
            gone |= set(observed) - set(listing["initial"])
        book = bool(gone) or (enumerated and owed[0])
        facts: Dict[str, Any] = {"removed": removed}
        if complete:
            facts.update(state=state, stuck=report["stuck"], held=held, holds=report["holds"])
        elif gone:
            for key in ("stuck", "held"):
                facts[key] = {name: ident for name, ident in (row.get(key) or {}).items() if name not in gone}
        changed = complete and (row.get("state"), row.get("stuck") or {}, row.get("held") or {}, row.get("holds") or []) != (
            state, report["stuck"], held, report["holds"])  # a changed hold set is evidence; an unchanged one is silent
        if book or changed:
            with store.open_store(root, write=True) as txn:
                maintenance_jobs.record_in(txn, "custody_trash", **facts)
                if book:
                    maintenance_retirement.schedule_in(txn, time.time())
                    if enumerated and owed[0]:
                        maintenance_jobs.forget_in(txn, "custody_trash", "retire_owed")
        return {"state": state if complete else "pending", "items": removed}


def _release() -> str:
    from ouroboros import __version__

    return str(__version__)


def _temp_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Once per installed release: a hard kill's orphaned atomic temps are reaped by the next
    release's first child run. Never by itself a reason to spawn the child."""
    return child and row.get("release") != _release()


def _temp_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """The atomic writers' directories only (``temp_sweep.ATOMIC_TEMP_DIRS``), never the whole root or
    ``observability/``; the age guard keeps any in-flight write's temp. The startup sweep of the
    ``tmp_scripts`` fallback (no script can be live then) stays the server's."""
    from ouroboros.temp_sweep import sweep_stale_temp_files

    removed = sweep_stale_temp_files(root, scripts=False)
    maintenance_jobs.record(root, "temp_sweep", state="done", release=_release(), removed=removed)
    return {"state": "done", "items": removed}


def _task_rows(root: pathlib.Path) -> int:
    with store.open_store(root, write=False) as txn:
        return int(txn.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])


# The planner statistics every store keeps, on every SQLite build: row counts (``sqlite_stat1``), as the app's own
# SQLite keeps. A build with ENABLE_STAT4 (Homebrew's Python, for one) also samples each index into ``sqlite_stat4``,
# and every new connection loads those samples with the schema, a cost that grows with the history
# (tests/test_cost_contract.py B7). The job's row names the policy, so a store analyzed under another moves once.
STATISTICS = "stat1"


def _stale(row: Dict[str, Any], tasks: int) -> bool:
    """Planner statistics once per store file (this row lives in it), and again once the task
    table grew tenfold since: statistics describe the data's magnitude, so a fresh install's
    would mislead the planner as it grows."""
    return row.get("state") != "done" or tasks >= 10 * max(1, int(row.get("tasks") or 0))


def _sampled(root: pathlib.Path) -> bool:
    """Whether ``sqlite_stat4`` holds a sample: its schema row, then at most one of its rows."""
    with store.open_store(root, write=False) as txn:
        table = txn.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_stat4'").fetchone()
        return bool(table and txn.conn.execute("SELECT 1 FROM sqlite_stat4 LIMIT 1").fetchone())


def _analyze_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Stale statistics, a row that does not name today's ``STATISTICS``, or samples beside one that does:
    an older body's job (a plain ``ANALYZE``, then a merge into this row) rebuilds them on a STAT4 build and
    keeps the row's word. Never by itself a reason to spawn the child: a store analyzed before moves when
    the child next runs."""
    if not child:
        return False
    return row.get("statistics") != STATISTICS or _sampled(root) or _stale(row, _task_rows(root))


def _analyze_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """``ANALYZE`` when the statistics are stale; then the samples go and this connection's planner
    reloads what stays (``ANALYZE sqlite_master``), in the transaction that writes the row: a store
    analyzed before keeps its ``sqlite_stat1`` and its tenfold base, an interrupted run changes nothing."""
    row = maintenance_jobs.job(root, "sqlite_analyze") or {}
    with store.open_store(root, write=True) as txn:
        tasks = int(txn.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
        stale = _stale(row, tasks)
        if stale:
            txn.conn.execute("ANALYZE")
        if txn.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sqlite_stat4'").fetchone():
            txn.conn.execute("DELETE FROM sqlite_stat4")
            txn.conn.execute("ANALYZE sqlite_master")
        maintenance_jobs.record_in(txn, "sqlite_analyze", state="done", statistics=STATISTICS,
                                   **({"tasks": tasks} if stale else {}))
    return {"state": "done", "items": tasks if stale else 0}


def _dialogue_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Archive segments the cutover planned and the import has not read (``import_ledger`` pending), or chain
    files no cutover has planned yet: the runner opens with the cutover, so a legacy profile reaches its
    store through this job even on a boot whose provider-gated dialogue step never ran. A failed segment
    waits on its own input, which the runner compares, so it is no reason to spawn."""
    from ouroboros import dialogue_import, dialogue_store

    if row.get("state") == "failed":
        return child
    if not dialogue_store.present(root):
        return dialogue_store.holds_dialogue_files(root)
    with dialogue_store.transaction(root, write=False) as conn:
        if not dialogue_store._planned(conn, root):
            return True
    return dialogue_import.import_owed(root)


def _dialogue_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    from ouroboros.dialogue_import import run_dialogue_import

    row = run_dialogue_import(root, should_stop=should_stop) or {}
    return {"state": str(row.get("state") or "unknown"), "items": int(row.get("done") or 0)}


def _tail_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """The chronicle owes tail facts for its current source or heads for stored rows (``memory_inventory.tail_owed``).
    The due check reads state and the tail anchor, not history pages. A failed fill waits for the
    child to run for another reason; an unreadable fact defers to the next look, never blocking the other jobs."""
    from ouroboros.memory_inventory import tail_owed

    if row.get("state") == "failed":
        return child
    try:
        return tail_owed(root)
    except Exception:
        log.debug("Memory tail facts unreadable; the next look asks again", exc_info=True)
        return False


def _resumable(name: str, module: str, function: str = "run") -> Callable[..., Dict[str, Any]]:
    """``module.function(root, should_stop)``, resumable at its own stored facts; the job's row keeps its state,
    ``failed`` on a fault other than contention (its ``due`` then waits for the child to run for another reason)."""
    def run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
        try:
            report = getattr(importlib.import_module(module), function)(root, should_stop)
        except Exception as exc:
            if not _contention(exc):
                maintenance_jobs.record(root, name, state="failed")
            raise
        if (maintenance_jobs.job(root, name) or {}).get("state") != report["state"]:
            maintenance_jobs.record(root, name, state=report["state"])
        return report
    return run


def _hot_facts_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """Rows written before the hot-fact columns (or by an older writer since) wait for a classification
    pass (``store_hot_facts.run_hot_facts``); a root without such rows has nothing to do, and neither has
    one whose only such rows are the damaged input its last pass named, unchanged (``hot_facts_due``)."""
    from ouroboros.store_hot_facts import hot_facts_due

    return hot_facts_due(root, row, child)


def _hot_facts_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    from ouroboros.store_hot_facts import run_hot_facts

    row = run_hot_facts(root, should_stop=should_stop) or {}
    return {"state": str(row.get("state") or "unknown"), "items": int(row.get("done") or 0)}


# In child order, each job supplies due(root, row, facts, child) and run(root, should_stop).
# When child=False a job can defer to the next child launched for another reason.
JOBS: Dict[str, tuple] = {
    # Captures already addressed by the server must not queue behind a history import.
    "delegate_capture": (delegate_capture_job.due, delegate_capture_job.run),
    "subagent_metrics": (subagent_metrics.job_due, subagent_metrics.run_job),
    "pending_invocations": (delegate_pending.backfill_due, delegate_pending.backfill),
    # Before the archive import: the drives it reconciles can leave dialogue work, which the import
    # then finishes in the same pass (the next pass rests; tests/test_cost_contract.py B6).
    "legacy_reconcile": (_legacy_due, _legacy_run),
    "dialogue_import": (_dialogue_due, _dialogue_run),  # the owner's history: newest segments first
    "memory_tail": (_tail_due, _resumable("memory_tail", "ouroboros.memory_inventory", "fill_tail")),  # after the import
    "room_appearances": (room_appearances.due, _resumable("room_appearances", "ouroboros.room_appearances")),  # likewise
    "room_messages": (room_messages.due, _resumable("room_messages", "ouroboros.room_messages")),  # dates the history
    "dialogue_words": (dialogue_word_index.due, _resumable("dialogue_words", "ouroboros.dialogue_word_index")),
    "dialogue_conversations": (dialogue_conversation_index.due,
                               _resumable("dialogue_conversations", "ouroboros.dialogue_conversation_index")),
    # The addressed citations' two indexes: a large store builds them here, never inside its first citation's write
    # lock (#6221); a small store already built them inside its citation, so this rests there.
    "dialogue_place_indexes": (place_arrivals.address_indexes_due,
                               _resumable("dialogue_place_indexes", "ouroboros.place_arrivals", "build_address_indexes_job")),
    "hot_facts": (_hot_facts_due, _hot_facts_run),
    "binding_keys": (store_bindings.index_due, _resumable("binding_keys", "ouroboros.store_bindings", "fill_index")),
    "list_order": (task_store.list_order_due, _resumable("list_order", "ouroboros.task_store", "settle_list_order")),
    "ended_plan_asks": (plan_collection_job.due, plan_collection_job.run),
    "custody_trash": (_trash_due, _trash_run),  # before retirement: a removed drive's bytecode goes in the same pass
    "child_ref_promotion": (_promotion_due, _promotion_run),  # own lane; settlement keeps a drive it owes
    "runtime_retirement": (maintenance_retirement.due, maintenance_retirement.run),
    "temp_sweep": (_temp_due, _temp_run),
    "sqlite_analyze": (_analyze_due, _analyze_run),
    "record_compression": (record_compression.due, record_compression.run),
    # The frozen evidence archives' owed index, on the root and its recorded retained drives (markers, never a walk).
    "evidence_index": (evidence_index_retry.due, evidence_index_retry.run),
    "wal_checkpoint": (store_checkpoint.due, store_checkpoint.run),  # the WAL logs' backlog (its own lane)
    "body_git": (body_git_store.due, body_git_store.run),  # the managed checkout's object store (its own lane)
    drive_pass.NAME: (drive_pass.due, drive_pass.run),  # finished works' drives (its own lane, which asks the server)
    call_record_fold.NAME: (call_record_fold.due, call_record_fold.run),  # finished tasks' call records, dense (its own lane)
}
JOB_NAMES = tuple(JOBS)
# The lanes beside the ordinary one, each with a child of its own; only the promotion lane reads store facts (the
# promotion inventory, ``_store_facts``).
OWN_LANES = {"trash": ("custody_trash",), "checkpoint": (store_checkpoint.NAME,), "promotion": ("child_ref_promotion",),
             "body_git": (body_git_store.NAME,), drive_pass.LANE: (drive_pass.NAME,),
             call_record_fold.LANE: (call_record_fold.NAME,)}
LANES = ("ordinary", *OWN_LANES)
# A job whose physical fact can show, before its row is read, that it has no work: while that fact says so, the
# dispatcher's look reads no row for it, so a quiet install, or one whose stores keep no WAL log, opens no store.
FACT_FIRST = {store_checkpoint.NAME: store_checkpoint.backlog, body_git_store.NAME: body_git_store.backlog}


def lane_of(name: str) -> str:
    """The lane whose child runs job NAME."""
    return next((lane for lane, names in OWN_LANES.items() if name in names), "ordinary")


def lane_jobs(lane: Optional[str] = None) -> tuple:
    """The jobs of LANE in ``JOBS`` order; every job for ``None`` (a child started without ``--lane``)."""
    if lane not in (None, *LANES):
        raise ValueError(f"unknown maintenance lane: {lane}")
    return tuple(name for name in JOBS if lane in (None, lane_of(name)))


def _lane_facts(root: pathlib.Path, lane: Optional[str]) -> Dict[str, Any]:
    """The store facts a look at LANE reads: none for the trash, checkpoint and body-Git lanes, the promotion inventory
    and revision (``_store_facts``) for the promotion lane and every other."""
    return {} if lane in OWN_LANES and lane != "promotion" else _store_facts(root)


def due(root: Any, *, lane: Optional[str] = None, child: bool = False) -> List[str]:
    """Read job facts, replaying owed producer wakes before dispatch; no history walk. LANE limits the look to
    its jobs; CHILD looks as the child does (only the trash lane's cadence retry asks it); the trash and checkpoint
    lanes read none of the ordinary jobs' store facts, so their looks replay no ordinary producer's owed wake. A
    ``FACT_FIRST`` job is looked at by its physical fact first: its row is read only past it."""
    root = pathlib.Path(root)
    names = [name for name in lane_jobs(lane) if name not in FACT_FIRST or FACT_FIRST[name](root)]
    rows = maintenance_jobs.jobs(root, names)  # no names: no store opened
    facts = _lane_facts(root, lane)
    return [name for name in names if JOBS[name][0](root, rows.get(name) or {}, facts, child)]


_contention = maintenance_jobs.contention


def _job_lock(name: str, outcome: Dict[str, Any]) -> Dict[str, str]:
    fact = maintenance_jobs.lock_fact(outcome.get("lock"), outcome.get("reason"))
    if not fact or outcome.get("state") == "pending":
        return fact
    lock, state = fact.get("lock"), outcome.get("state")
    store_locks = (store.LOCK_NAME, store.IMPORT_LOCK_NAME)
    if name == evidence_index_retry.NAME and state == "done":
        from ouroboros.evidence_packs import INDEX_LOCK_NAME

        if lock in (*store_locks, INDEX_LOCK_NAME):
            return fact
    if name == maintenance_retirement.JOB and state in {"done", "failed"} and lock in store_locks:
        return fact
    return {}


def run_job(root: Any, name: str, *, should_stop: Optional[Callable[[], bool]] = None) -> Optional[Dict[str, Any]]:
    """Run one named job in THIS process when its own facts say work may wait (the child's step;
    tests and the cost contract call it); ``None`` when the job is at rest: only its facts were read. A job of the
    trash or checkpoint lane reads its facts alone, so its child replays no ordinary producer's owed wake."""
    root = pathlib.Path(root)
    is_due, run_one = JOBS[name]
    if not is_due(root, maintenance_jobs.job(root, name) or {}, _lane_facts(root, lane_of(name)), True):
        return None
    return run_one(root, should_stop or (lambda: False))


def _last_error(root: pathlib.Path, name: str, exc: Optional[BaseException]) -> None:
    """A job that threw keeps its ``state`` (several due rules read it: a transient exception must not
    park a resumable job) and gains ``last_error`` ``{class, at}`` until its next normal return."""
    try:
        if exc is not None:
            maintenance_jobs.record(root, name, last_error={"class": type(exc).__name__, "at": _now()})
        elif "last_error" in (maintenance_jobs.job(root, name) or {}):
            with store.open_store(root, write=True) as txn:
                maintenance_jobs.forget_in(txn, name, "last_error")
    except Exception:
        log.debug("Maintenance job %s outcome not recorded", name, exc_info=True)


def run(root: Any, *, should_stop: Optional[Callable[[], bool]] = None, lane: Optional[str] = None,
        dialogue_only: bool = False) -> Dict[str, Any]:
    """Run due jobs in lane order, or only dialogue import for providerless boot; failures are per job."""
    root, stop = pathlib.Path(root), should_stop or (lambda: False)
    report: Dict[str, Any] = {"status": "completed", "jobs": {}}
    for name in (("dialogue_import",) if dialogue_only else lane_jobs(lane)):
        if stop():
            break
        with maintenance_jobs.lock_observation() as held:
            try:
                outcome = run_job(root, name, should_stop=stop)
            except Exception as exc:
                pending = _contention(exc)
                if pending:
                    maintenance_jobs.observe_refusal(exc)
                else:
                    log.warning("Maintenance job %s failed", name, exc_info=True)
                    report["status"] = "failed"
                    _last_error(root, name, exc)
                outcome = {"state": "pending" if pending else "failed", "items": 0}
            else:
                if outcome is not None:
                    _last_error(root, name, None)
                elif held:
                    outcome = {"state": "pending", "items": 0}  # due was refused, not run
        if outcome is not None:
            report["jobs"][name] = {"state": str(outcome.get("state") or "unknown"),
                                    "items": int(outcome.get("items") or 0), **_job_lock(name, {**outcome, **held})}
    return report


# ---- the server half -------------------------------------------------------------------------

def _record(data_root: Any, phase: str, **facts: Any) -> None:
    from ouroboros.utils import append_jsonl

    append_jsonl(pathlib.Path(data_root) / "logs" / "supervisor.jsonl",
                 {"ts": _now(), "type": "maintenance", "phase": phase, **facts})


def _report_fields(raw: bytes) -> Dict[str, Any]:
    """The child's report under a closed schema; anything else is ``{}`` (phase unknown). A pass can
    report a lock refusal independently of whether it finished (``_job_lock``)."""
    try:
        value = json.loads(raw) if len(raw) <= _REPORT_BYTES else None
        if not isinstance(value, dict) or value.get("status") not in {"completed", "unknown", "failed"}:
            return {}
        jobs = value.get("jobs")
        if not isinstance(jobs, dict) or set(jobs) - set(JOB_NAMES):
            return {}
        fields: Dict[str, Any] = {"status": value["status"], "jobs": {}}
        for name, outcome in jobs.items():
            state, items = (outcome or {}).get("state"), (outcome or {}).get("items")
            if state not in {*maintenance_jobs.STATES, "unknown"} or type(items) is not int or items < 0:
                return {}
            held = _job_lock(name, outcome)
            fields["jobs"][name] = {"state": state, "items": items, **held}
        return fields
    except (ValueError, UnicodeError, TypeError, AttributeError):
        return {}


def _look_again(lane: Optional[str], fields: Any) -> bool:
    """The checkpoint lane looks again at once after a child whose report says its job is done: logs a busy install
    fills while the child copies them would otherwise wait for the server's next 20 s look, which a stalled supervisor
    loop never asks for. After contention (``pending``), a failure or no report it waits for that look instead, so a
    held store never turns the lane into a spawn loop; the look spawns again only while the job is due."""
    jobs = (fields or {}).get("jobs") or {}
    return lane == "checkpoint" and (jobs.get(store_checkpoint.NAME) or {}).get("state") == "done"


def _unclean_only(record: Callable[..., None]) -> Callable[..., None]:
    """The checkpoint and drives lanes' child rows: a clean run (one to three a minute on a busy install) writes none, its
    pass being a row of the store-timing journal (``store_checkpoint``) or, when it moved or holds something, an event
    of its own (``drive_pass``); an unclean end (failed, unknown, stopped) writes its one row, with the ``pid`` its ``started`` row would have carried. A run's facts end with it: a later spawn
    that fails before a child exists names no earlier child."""
    began: Dict[str, Any] = {}

    def write(root: Any, phase: str, **facts: Any) -> None:
        if phase == "started":
            began.clear()
            began.update(facts)
            return
        facts = {**began, **facts}
        began.clear()
        if phase != "completed":
            record(root, phase, **facts)
    return write


class MaintenanceChild:
    """One lane's maintenance child of this server process (module docstring); no lane runs every job."""

    def __init__(self, lane: Optional[str] = None) -> None:
        lane_jobs(lane)  # a known lane
        self._lane = lane
        self.sibling: Optional["MaintenanceChild"] = None  # the other lane, told when the trash lane ran
        self._retry = False  # the trash lane's next look is the reconcile cadence's retry window
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        # The first maintenance tick of a process looks at the job facts once; the drive pass keeps to its own cadence,
        # since until the start's import of inherited records ends it could move nothing.
        self._owed = lane != drive_pass.LANE
        self._process, self._data_root = None, None
        self._thread: Optional[threading.Thread] = None
        self._look_refusal: Dict[str, str] = {}
        self._launching = False  # an admitted launch until its spawn returns: publication, then custody registration
        self._yield = False  # the update door refused or interrupted this pass (lane lock; ``_release`` consumes it)
        self._held: Callable[[], bool] = lambda: False  # the serving root's update door (``MaintenanceChildren.bind_hold``)

    def request(self, *, retry: bool = False, lane: Optional[str] = None) -> None:
        """Ask the next supervisor maintenance tick to look at the job facts (a job was scheduled);
        RETRY rechecks unchanged trash entries. A look
        asked for LANE reaches only that lane's child, or a child that runs every job."""
        if lane is not None and self._lane not in (None, lane):
            return
        with self._lock:  # the same lane lock tick reserves the flags under
            self._retry = self._retry or (retry and self._lane == "trash")
            self._owed = True

    def retry_look(self) -> None:
        """Keep a cadence lane's unspent retry window without owing a new look; other lanes ignore it."""
        if self._lane == "trash":
            with self._lock:
                self._retry = True

    def owed(self) -> bool:
        return self._owed and not self._stopped.is_set()

    def tick(self, data_root: Any, repo_dir: Any, *, owed_only: bool = False,
             after_dialogue: Optional[Callable[[], None]] = None) -> bool:
        """Reserve the one slot; True means the dispatch thread started (it spawns the child only
        when a job is due). No filesystem or store access on the caller's thread. OWED_ONLY (the
        supervisor tick's event-driven look) reserves nothing for a lane no producer asked for, so a
        long child of one lane never starts a fresh fact-reading thread of the other on every tick. Providerless boot leaves the ordinary first look owed.
        While the update door holds launches an ordinary look is not reserved and stays owed; the boot's one
        ``after_dialogue`` call is, and waits in its own loop."""
        with self._lock:
            if self._stopped.is_set() or (owed_only and not self._owed) or (
                    self._thread is not None and self._thread.is_alive()) or (
                    after_dialogue is None and self._held()):
                return False
            name = "maintenance-child" if self._lane in (None, "ordinary") else f"maintenance-{self._lane}"
            args = (pathlib.Path(data_root), pathlib.Path(repo_dir))
            if after_dialogue is None:
                self._owed, (retry, self._retry) = False, (self._retry, False)
                target, args = self._run, (*args, retry)
            else:
                target, args = self._recover_dialogue, (*args, after_dialogue)
            self._thread = threading.Thread(target=target, args=args, name=name, daemon=True)
            self._thread.start()
        return True

    def stop(self) -> None:
        self._stopped.set()
        process = self._process
        if process is not None:
            self._signal(process)

    def live_children(self) -> list:
        """Exit census after Stop: include an unfinished spawn until its owner returns."""
        process, thread = self._process, self._thread
        if process is not None and process.poll() is None:
            return [process]
        return [thread] if thread is not None and thread.is_alive() else []

    @staticmethod
    def _signal(process) -> None:
        with contextlib.suppress(OSError):
            process.kill()  # its own process group: the signal reaches only our child

    def _interrupt(self, process) -> None:
        """End a child that must not go on: after Stop at once, else by one measured pass while it still runs, since
        what it started in a session of its own is found only through it."""
        if self._stopped.is_set():
            return self._signal(process)
        end_held_launches([(self._data_root, process)])

    def _ending(self) -> bool:
        """This pass's child must not go on: the terminal Stop, or the update door's refusal or interruption of
        this pass. The door's part is the fact kept with the pass, never the gate read a second time."""
        return self._stopped.is_set() or self._yield

    def _admit_launch(self) -> bool:
        """Decide one launch under the lane lock, so the update door, which closes its gate before it reads the
        slots, either sees this launch in flight or is seen by it. Refused after Stop and while the door holds."""
        with self._lock:
            self._yield = self._yield or self._held()
            self._launching = not self._ending()
            return self._launching

    def _spawn(self, data_root: pathlib.Path, repo_dir: pathlib.Path, **args: Any):
        """An admitted launch of the interpreter itself, so its handle's exit is the helper's. The child reaches
        this slot before any custody I/O (``spawn_supervised``'s ``on_spawn``), where a Stop or a hold that
        arrived meanwhile ends it; the launch is over when the spawn returns or raises."""
        def publish(process) -> None:
            with self._lock:
                self._process, self._data_root = process, data_root
                self._yield = self._yield or (self._held() and process.poll() is None)  # an exit of its own is no yield
            if self._stopped.is_set():  # a hold's child enters custody first: its reader ends it (``_interrupt``)
                self._signal(process)
        try:
            return spawn_maintenance_job(
                data_root, repo_dir, PURPOSE, direct_interpreter=True, on_spawn=publish, **args)
        finally:
            with self._lock:
                self._launching = False

    def _release(self, retry: bool = False) -> None:
        """The end of a lane pass. A child still alive here lost its reader (a failed record, read or registration): it is
        ended with what is left of its launch (``settle_held_launch``) or its Windows tree, asked ever more rarely, and the
        lane launches nothing until then. A look the update door refused or cut short is owed again, its retry window too."""
        process, pause, stopped = self._process, 0.5, self._stopped
        unread = process is not None and process.poll() is None

        def owed() -> bool:
            return process is not None and still_ending(process) and (process.poll() is None or not stopped.is_set())

        while owed():
            final = stopped.is_set()  # a Stop during the wait ends it at once; then only the child itself is waited for
            self._interrupt(process)
            again = time.monotonic() + pause  # requested, or its table could not be read
            while owed() and time.monotonic() < again and stopped.is_set() is final:
                time.sleep(0.25) if final else stopped.wait(0.25)
            pause = min(2 * pause, 30.0)
        if unread:
            with contextlib.suppress(Exception):
                process.stdout.close()
        while process is not None and settle_held_launch(
                self._data_root, process, interrupted=self._ending(), final=self._stopped.is_set()) is False:
            if self._stopped.wait(pause):
                break  # the process that holds that number is going itself
            pause = min(2 * pause, 30.0)
        with self._lock:
            self._process, self._launching = None, False
            yielded, self._yield = self._yield, False
        if yielded:
            self.request(retry=retry)

    def end_for_update(self) -> None:
        """The update door ends this lane's published child, its group and descendants included, in one pass, and
        leaves that fact with the pass (``_ending``)."""
        _end_for_update([self])

    def _yield_child(self) -> Optional[tuple]:
        """The published child the update door is about to end, that fact left with the pass (``_ending``)."""
        with self._lock:
            process = self._process
            if process is None or not still_ending(process):
                return None
            self._yield = True
            return self._data_root, process

    def unsettled(self) -> bool:
        """Something of this lane can still run or launch: a published child that is ``still_ending``, or whose handle
        still holds its launch (``settle_held_launch``), or a launch in flight. A lane thread reading job facts, a
        report or a log row is neither; the drives lane's answers its child, writes receipts for it and can hold the
        queue lock for it: it has settled once it lets go of the child."""
        with self._lock:
            process, launching = self._process, self._launching
        return launching or (process is not None and (
            still_ending(process) or bool(vars(process).get("_ouroboros_group_held")) or self._lane == drive_pass.LANE))

    def bind_hold(self, held: Callable[[], bool]) -> None:
        """One lane takes the binding like the collection (``MaintenanceChildren.bind_hold``)."""
        self._held = held

    def _report_refusal(self, root, held, record, previous):
        if held and held != previous and not self._stopped.is_set():
            with contextlib.suppress(OSError):  # diagnostic log availability cannot decide whether boot retries
                record(root, phase="deferred", **held)
                return dict(held)
        return previous

    def _recover_dialogue(self, root: pathlib.Path, repo: pathlib.Path, reconcile: Callable[[], None]) -> None:
        """Boot-only bounded probe, then the usual named child job; only contention repeats this pass."""
        from ouroboros import dialogue_store

        work_refusal = {}  # A successful look ends its own episode, not ongoing contention in the work it enables.
        while not self._stopped.is_set():
            if self._held():  # the update door holds launches: this boot's one call waits for the release, reading nothing
                self._stopped.wait(0.25)
                continue
            started = time.monotonic()
            looked = False
            try:
                if not (dialogue_store.present(root) or dialogue_store.holds_dialogue_files(root)):
                    self._look_refusal = {}
                    return  # a fresh root did not cut over; the ordinary projects step owns it
                with store.acquisition_budget(0):
                    due_now = _dialogue_due(root, maintenance_jobs.job(root, "dialogue_import") or {}, {}, True)
                looked = True
                self._look_refusal = {}
                if self._stopped.is_set():
                    return
                if due_now:
                    fields = None
                    if self._admit_launch():
                        process = self._spawn(root, repo, args=("--dialogue-only",))
                        fields = finish_maintenance_job(self, process, root, started, _report_fields, _record, self._ending)
                    if self._yield:  # refused or ended by the update door, not failed: wait above, then look again
                        continue
                    if not fields or process.returncode:
                        return  # failed/unknown exit: do not loop on it
                    state = fields.get("jobs", {}).get("dialogue_import", {}).get("state")
                    if state == "pending":
                        work_refusal = {}  # this separate refusal is in the child report
                        if self._stopped.wait(0.25):
                            return
                        continue
                    if state not in (None, "done"):
                        return
                if not self._stopped.is_set():
                    reconcile()
                return
            except Exception as exc:
                if not _contention(exc):
                    log.warning("Providerless dialogue recovery did not complete", exc_info=True)
                    return
                held = maintenance_jobs.observe_refusal(exc)
                if looked:
                    work_refusal = self._report_refusal(root, held, _record, work_refusal)
                else:
                    work_refusal = {}
                    self._look_refusal = self._report_refusal(root, held, _record, self._look_refusal)
                self._stopped.wait(0.25)
            finally:
                self._release()

    def _run(self, data_root: pathlib.Path, repo_dir: pathlib.Path, retry: bool = False) -> None:
        started = time.monotonic()
        lane = self._lane
        select = {} if lane is None else {"lane": lane, "child": retry and lane == "trash"}  # no lane: the whole catalog
        record = _record if lane in (None, "ordinary") else (
            lambda root, phase, **facts: _record(root, phase, lane=lane, **facts))
        if lane in ("checkpoint", drive_pass.LANE):
            record = _unclean_only(record)
        try:
            while True:  # one look; the checkpoint lane looks again after a pass that left its job done (_look_again)
                try:
                    with maintenance_jobs.lock_observation() as observed, store.acquisition_budget(0):
                        names = due(data_root, **select)
                except Exception as exc:
                    if lane == drive_pass.LANE and not _contention(exc):
                        maintenance_jobs.record_threw(data_root, drive_pass.NAME, exc)
                    if retry:  # a look the store refused keeps its retry window
                        self.retry_look()
                    held = maintenance_jobs.observe_refusal(exc) or observed
                    self._look_refusal = self._report_refusal(data_root, held, record, self._look_refusal)
                    log.debug("Maintenance job facts unavailable; the next look retries", exc_info=True)
                    return
                self._look_refusal = self._report_refusal(data_root, observed, record, self._look_refusal) if observed else {}
                if not names or not self._admit_launch():
                    return
                args: Dict[str, Any] = {} if lane is None else {"args": ("--lane", lane)}
                if lane == body_git_store.NAME:
                    args["extra_env"] = body_git_store.child_env()
                read = read_job_report
                if lane == drive_pass.LANE:  # this child asks the queue's process while it works
                    from ouroboros.retention import get_gc_retention_days

                    days = get_gc_retention_days()  # one reading: what the child is given is what its server watches
                    args.update(stdin=subprocess.PIPE, extra_env={"OUROBOROS_GC_RETENTION_DAYS": str(days)})
                    read = functools.partial(drive_pass.serve, root=data_root, closing=self._stopped.is_set,
                                             interrupted=self._ending, days=days)
                process = self._spawn(data_root, repo_dir, **args)
                fields = finish_maintenance_job(self, process, data_root, started, _report_fields, record, self._ending, read)
                if self._stopped.is_set():  # nothing more after Stop or Panic
                    return
                if self.sibling is not None and lane in ("trash", drive_pass.LANE):  # a removal owes the ordinary lane a
                    # look (retirement of the removed tree's bytecode), a drive pass every lane that finishes its work (the
                    self.sibling.request()  # trash, the promotions it armed), also when the door then ended this child
                if self._yield:  # ended by the update door: no receipt, no second look; ``_release`` owes it again
                    return
                if lane in (None, "ordinary"):  # the one-time walks' receipts
                    delegate_result_taken.deliver_receipt(data_root)
                    historical_retirement.deliver_receipt(data_root)
                if not _look_again(lane, fields):
                    return
                started = time.monotonic()
        except Exception as exc:
            if lane == drive_pass.LANE:  # its row is what Storage shows of the drives' removal: a launch that failed too
                maintenance_jobs.record_threw(data_root, drive_pass.NAME, exc)
            with contextlib.suppress(Exception):
                record(data_root, phase="failed", exception_class=type(exc).__name__,
                       duration_seconds=time.monotonic() - started)
        finally:
            self._release(retry)


def _end_for_update(lanes: Any) -> None:
    """One request for the children of LANES, all of them in one pass. One it could not end stays with its lane
    (``unsettled``), so the door declines."""
    if children := [child for lane in lanes if (child := lane._yield_child()) is not None]:
        end_held_launches(children)


class MaintenanceChildren:
    """The server's one maintenance door over its lanes (module docstring): each call reaches every lane, but a
    request with no lane every lane but the checkpoint's."""

    def __init__(self) -> None:
        self._lanes = tuple(MaintenanceChild(lane) for lane in LANES)
        self.__dict__.update(zip(LANES, self._lanes))  # each lane under its own name
        self.ordinary.sibling, self.trash.sibling, self.drives.sibling = self.trash, self.ordinary, self

    def request(self, *, retry: bool = False, lane: Optional[str] = None) -> None:
        """Ask every lane but the checkpoint's and the drives' to look (RETRY also rechecks trash), or LANE's alone:
        the checkpoint lane looks when the server's 20 s duty names it (``store_checkpoint``), the drives lane when the
        reconcile sweep does."""
        for unit in (self._lanes if lane is not None else
                     [unit for unit in self._lanes if unit not in (self.checkpoint, self.drives)]):
            unit.request(retry=retry, lane=lane)

    def owed(self) -> bool:
        return any(lane.owed() for lane in self._lanes)

    def tick(self, data_root: Any, repo_dir: Any, *, owed_only: bool = False,
             after_dialogue: Optional[Callable[[], None]] = None) -> bool:
        if after_dialogue is not None:
            return self.ordinary.tick(data_root, repo_dir, owed_only=owed_only, after_dialogue=after_dialogue)
        return any([lane.tick(data_root, repo_dir, owed_only=owed_only) for lane in self._lanes])  # a list: every lane is asked

    def stop(self) -> None:
        for lane in self._lanes:
            lane.stop()

    def bind_hold(self, held: Callable[[], bool]) -> None:
        """The serving root's update door: while HELD answers true (the server's writer gate, its process-local
        fact), no lane reserves an ordinary look or starts a child. Unbound, nothing is ever held: the child
        interpreter, a manual run and a lane built for another root keep their behaviour."""
        for lane in self._lanes:
            lane.bind_hold(held)

    def settle(self, window_sec: float) -> List[str]:
        """The update door's handoff, called with the hold already in force and before any author is interrupted.
        Every published child is asked to end, all of them in one pass, and again each second while it runs; one
        window for all lanes waits for exactly what can still run or launch (``MaintenanceChild.unsettled``), never
        for a lane thread that only reads a report or writes a log row. Returns the lanes still unsettled, [] on a
        quiet install without waiting. Nothing here latches: the terminal ``stop`` stays the only one-way door."""
        deadline, again = time.monotonic() + max(0.0, float(window_sec)), 0.0
        while True:
            if time.monotonic() >= again:  # a table that could not be read may be readable a second later
                _end_for_update(self._lanes)
                again = time.monotonic() + 1.0
            unsettled = [lane._lane or "ordinary" for lane in self._lanes if lane.unsettled()]
            if not unsettled or time.monotonic() >= deadline:
                return unsettled
            time.sleep(0.05)

    def live_children(self) -> list:
        return [unit for lane in self._lanes for unit in lane.live_children()]


child = MaintenanceChildren()


# ---- the child half --------------------------------------------------------------------------

def _lower_priority() -> None:
    """Background priority: POSIX nice (no smaller share on macOS), the Windows below-normal class; best effort.
    The disk tier stays each job's own (``record_compression`` lowers its thread's around its run)."""
    try:
        if os.name == "nt":
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(10)
    except (OSError, AttributeError):
        log.debug("Maintenance priority unchanged", exc_info=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--custody-session", default="")
    parser.add_argument("--lane", choices=LANES, default=None)  # no lane: every job (a manual run)
    parser.add_argument("--dialogue-only", action="store_true")
    args = parser.parse_args(argv)
    root = pathlib.Path(args.data_root)  # the drives lane compares recorded paths with it, as its server spells it
    os.environ["OUROBOROS_DATA_DIR"] = str(root if args.lane == drive_pass.LANE else root.resolve())
    # Roots are bound before importing readers that capture config globals.
    from ouroboros.process_custody import adopt_session_id, start_parent_lifeline

    adopt_session_id(args.custody_session)
    start_parent_lifeline(label=PURPOSE)
    say = functools.partial(print, flush=True)
    if args.lane == drive_pass.LANE:
        say = drive_pass.attach().report  # never lowered: the server's queue lock waits for this child's last checks
    else:
        _lower_priority()
    try:
        report = run(pathlib.Path(args.data_root), lane=args.lane, dialogue_only=args.dialogue_only)
    except Exception as exc:
        report = {"status": "failed", "jobs": {}, "exception_class": type(exc).__name__}
    line = json.dumps({key: report[key] for key in ("status", "jobs")}, separators=(",", ":"))
    if len(line) + len(os.linesep) > _REPORT_BYTES:  # line and newline fit the parent's read; lock names go first
        jobs = {name: {key: job[key] for key in ("state", "items")} for name, job in report["jobs"].items()}
        line = json.dumps({"status": report["status"], "jobs": jobs}, separators=(",", ":"))
    say(line)
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
