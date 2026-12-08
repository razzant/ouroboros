"""Background maintenance: named jobs in separate lanes, never on a server thread.

Work whose cost grows with accumulated history (evidence discovery and packing, and the other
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
``live_children`` serve the Panic and exit census). Queue-owned work (orphan recovery, drive
settlement under the queue lock and the supervisor's liveness probe) stays in the server: a
fresh child owns no queue. After an ordinary child run not ended by Stop or Panic the server tells the owner
once what each one-time walk did, when it is over (``delegate_result_taken``/``historical_retirement.deliver_receipt``).

Lanes: trash, WAL checkpoint and evidence packing each have one child of their own (``OWN_LANES``);
ordinary jobs cannot starve a census, and a slow census cannot hold them. Only manual runs without a lane
use the whole catalog. The packing lane reads its own revision, not the promotion inventory.

Child half: ``main`` (``python -m ouroboros.maintenance [--lane LANE]``) lowers its priority and runs its lane's ``JOBS``
in order, each asking its own facts again, and prints one bounded JSON report.
"""
from __future__ import annotations

import argparse
import contextlib
import contextvars
import importlib
import json
import logging
import os
import pathlib
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from ouroboros import (delegate_capture_job, delegate_pending, delegate_result_taken, dialogue_word_index,
                       historical_retirement, maintenance_jobs, maintenance_retirement, plan_collection_job,
                       record_compression, room_appearances, room_messages, store, store_checkpoint, subagent_metrics)
from ouroboros.startup_historical_audit import _REPORT_BYTES, finish_maintenance_job, spawn_maintenance_job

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


def _revision(root: pathlib.Path) -> int:
    """The store revision now (one meta read): what a pass beginning here has seen."""
    with store.open_store(root, write=False) as txn:
        return txn.revision()


# ---- jobs ------------------------------------------------------------------------------------

def _promotion_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """A pending promotion member with no remembered refusal at its current row and body: a new
    member, a transient failure, or a row that changed since (``source_retention.RetentionMemo``)."""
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


def _any_entry(directory: pathlib.Path) -> bool:
    """Whether DIRECTORY holds anything (one scandir that stops at the first entry)."""
    try:
        with os.scandir(directory) as entries:
            return next(entries, None) is not None
    except OSError:
        return False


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


def _packing_inputs(root: pathlib.Path) -> Dict[str, Any]:
    """The facts the packing rule reads, cheaply: the store's terminal-write counter (a task closing
    or a closed task written again moves it; a live task's writes do not; one meta row, never a read
    over the rows), whether archived usage segments wait (``None``: unknown), whether the evidence index awaits its rebuild
    (``evidence_packs.index_owed``: stats, nothing of the packs opened) and whether any loose evidence exists."""
    from ouroboros import evidence_packer, evidence_packs

    return {"terminal": _plain(evidence_packer.terminal_revision(root)),
            "archive_pending": evidence_packer.archive_pending(root), "index_owed": evidence_packs.index_owed(root),
            "publication_pending": evidence_packer.publication_pending(root),
            "loose": any(_any_entry(root / rel) for rel in ("observability/calls", "task_results/artifacts"))}


def _packing_due(root: pathlib.Path, row: Dict[str, Any], facts: Dict[str, Any], child: bool) -> bool:
    """A blocked index does not hold independent work. Ended runners, changed witnesses, addressed
    reader outcomes and completed legacy backfill can wake a pass; unchanged faults use the retry look."""
    from ouroboros import evidence_index_retry as index_retry, evidence_pack_publication as publication
    from ouroboros import evidence_packer, evidence_packs

    alive = maintenance_jobs.runner_alive(row) if row.get("state") == "running" else None
    if alive is True and (root / "state" / "packs_sweep.lock").exists():
        return False  # this owner has the pass, even if more evidence is already loose
    ended = row.get("state") == "running" and alive is False
    inputs, look = _packing_inputs(root), child or facts.get("retry_child_fault", False)
    archive = inputs["archive_pending"]  # None: its listing refused, a fault the retry look asks again, never each look
    if archive or archive is None and look or evidence_packer.child_index_due(root, retry_fault=look):
        return True
    if evidence_packs.index_retry_blocked(root, row.get("publication_retry")):
        return ended
    retry, directory = bool(facts.get("retry_child_fault")), evidence_packs.packs_dir(root)
    receipts = inputs["publication_pending"] and (retry or row.get("publication_faults") != publication.snapshot(directory))
    if evidence_packs.index_retry_blocked(root, row.get("index_retry")):
        return ended or (receipts and row["index_retry"]["kind"] == "space")
    if ended or inputs["index_owed"] or index_retry.sidecars_changed(directory, row.get("sidecar_retry")):
        return True
    if receipts or retry and index_retry.sidecars_read(directory, row.get("sidecar_retry"), evidence_packs.read_sidecar):
        return True  # what a finished pass left as it was waits for the retry look: receipts, a sidecar that reads now
    if inputs["loose"] and (after := evidence_packer.backfill_position(row)) is not None:
        with store.open_store(root, write=False) as txn:
            if evidence_packer.pending_plan_backfill(txn, check=True, after=after):
                return True
    unfinished = bool(row.get("pending")) and (child or facts["revision"] != row.get("revision"))
    if unfinished and row.get("legacy_backfill"):
        from ouroboros.store_hot_facts import legacy_plan_reader_backfill

        with store.open_store(root, write=False) as txn:
            unfinished = not legacy_plan_reader_backfill(txn)[0]
    return inputs["loose"] and bool(
        row.get("state") == "running" or row.get("cursor") or row.get("terminal") != inputs["terminal"]
        or not row.get("quiet") or unfinished or not evidence_packer.census_body_matches(
            row.get("body"), evidence_packer.store_body(root)) or evidence_packer.moved_holds(root, row.get("held"), retry=retry))


def _packing_run(root: pathlib.Path, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """Publish the parent archive, then repair retained drives outside its claim, even after failure (never nested
    sweep locks). Record the parent's error under its claim. Storage stays running until this runner finishes."""
    from ouroboros import evidence_packer
    from ouroboros.process_identity import process_kernel_birth

    if should_stop():
        return {"state": "pending", "items": 0}
    runner, claimed, failure = {"pid": os.getpid(), "birth": process_kernel_birth(os.getpid())}, False, None
    result: Dict[str, Any] = {"state": "pending", "items": 0}
    try:
        with evidence_packer.claim_sweep(root) as sweep:
            claimed = True
            try:
                result = _packing_pass(root, should_stop, sweep, runner)
            except Exception as exc:  # its error, written while the claim keeps any later runner from the row
                failure = exc
                if not _contention(exc):
                    _last_error(root, "evidence_packing", exc)
    except Exception as exc:  # the claim's own acquisition or release
        failure = failure or exc
    if claimed:  # a contender's claim is its own run's, with its own repairs
        try:
            if not should_stop():
                evidence_packer.repair_children(root, should_stop)
        except Exception as exc:
            failure = failure or exc
        try:
            if failure or (result["state"] == "done" and evidence_packer.child_index_pending(root)):
                result["state"] = "pending"
            maintenance_jobs.finish_runner(root, "evidence_packing", runner, result["state"])
        except (store.StoreError, sqlite3.Error):  # its ended runner is due again
            log.warning("The packing run's end was not recorded", exc_info=True)
    if failure is not None:
        raise failure
    return result


def _serve_blocked_index(root: pathlib.Path, row: dict, sweep, held: Optional[dict], should_stop) -> Optional[int]:
    """Under a rebuild hold, work independent of that rebuild can still finish. The receipt may in turn wait for an
    index lock: releasing it makes the *receipt* due even if the disk is still too full for a rebuild, so only receipts
    left by their own faults are recorded as they are (``publication_faults``) for the retry look. A usage segment the
    full disk refuses stays, its fault row written last: neither holds back a sealed pair or the row's witness."""
    from ouroboros import evidence_pack_publication as publication, evidence_packer, evidence_packs as packs

    retry, receipt = row.get("index_retry"), row.get("publication_retry")
    locked = packs.index_retry_blocked(root, receipt)
    blocked = packs.index_retry_blocked(root, retry)
    if not locked and not blocked:
        return None
    archived, fault = evidence_packer.try_usage_archive(root, should_stop)
    left = None
    if not locked and not should_stop():
        receipt = None
        if retry["kind"] == "space" and evidence_packer.publication_pending(root):
            try:
                evidence_packer.finish_publication(root, sweep=sweep, held=held)
            except packs.IndexRebuildBlocked as exc:
                receipt = exc.retry
            left = None if receipt else publication.snapshot(packs.packs_dir(root)) or None
    maintenance_jobs.record(root, "evidence_packing", index_retry=retry if blocked else None,
                            publication_retry=receipt, publication_faults=left)
    if isinstance(fault, Exception):
        packs.record_storage_pack(root, phase="fault", task_id="", exception_class=type(fault).__name__)
    return archived


def _packing_pass(root: pathlib.Path, should_stop: Callable[[], bool], sweep, runner: Dict[str, Any]) -> Dict[str, Any]:
    """Under the runner's claim, prepare once and run one census. The index witness blocks only dependent work.
    Save each page of a whole census (cursor, done and addressed reader holds); an interrupted search cannot
    advance the finished frontier. The usage archive gets one turn even when index preparation fails."""
    from ouroboros import evidence_pack_publication as publication, evidence_packer, evidence_packs as packs

    name = "evidence_packing"
    row = maintenance_jobs.job(root, name) or {}  # under the claim: the row a finished owner left, read fresh
    waits = row.get("held") if isinstance(row.get("held"), dict) else {}
    moved = evidence_packer.moved_holds(root, waits, retry=_RETRY_LOOK.get())  # before the store's write
    waits = {task: folders for task, folders in waits.items() if task not in moved}
    with store.open_store(root, write=True) as txn:
        owed, after = (*evidence_packer.owed_ids(row), *moved), evidence_packer.backfill_position(row)
        if after is not None:  # one page per pass, its place saved with it: the pass's pending carries the page
            page = evidence_packer.pending_plan_backfill(txn, after=after)
            owed = (*owed, *page)
            after = page[-1] if len(page) == evidence_packer.CENSUS_PAGE else True
        owed = tuple(dict.fromkeys(owed))
        if "last_error" in row:
            maintenance_jobs.forget_in(txn, name, "last_error")
        maintenance_jobs.record_in(txn, name, state="running", pending=list(owed), runner=runner,
                                   sidecar_retry=evidence_packer.UNSETTLED, **({} if after is None else {"packet_reader_backfill": after}))
    try:
        held = None if _RETRY_LOOK.get() else row.get("publication_faults")  # unchanged receipts: the retry look's
        blocked_items = _serve_blocked_index(root, row, sweep, held, should_stop)
        if blocked_items is not None:
            return {"state": "pending", "items": blocked_items}
        try:
            evidence_packer.prepare_sweep(root, sweep, held=held)
        except Exception:
            archived, fault = evidence_packer.try_usage_archive(root, should_stop)
            if archived or isinstance(fault, Exception):
                with contextlib.suppress(Exception):  # a diagnostic failure must not replace the index failure
                    packs.record_storage_pack(root, phase="usage_archive", archived=archived,
                                              exception_class=type(fault).__name__ if fault else None)
            raise
        if row.get("index_retry") is not None or row.get("publication_retry") is not None:
            maintenance_jobs.record(root, name, index_retry=None, publication_retry=None)
        seen = _revision(root)  # after our own receipts, before the census: then only our own writes move it
        inputs = _packing_inputs(root)
        body = evidence_packer.store_body(root)
        walk = evidence_packer.saved_walk(row, inputs["terminal"], body)
        since = None if walk else evidence_packer.census_since(row, inputs["terminal"], body)
        done = int(row.get("done") or 0) if walk else 0

        def own(txn: store.Txn) -> int:
            return txn.revision() + 1 if txn.revision() == seen else seen

        def saved(place: int, report: Dict[str, Any]) -> None:
            nonlocal done, seen
            done += evidence_packer.CENSUS_PAGE
            packs.record_storage_pack(root, phase="portion", done=done,
                                      **{key: report[key] for key in evidence_packer.COUNTERS if report[key]})
            with contextlib.suppress(store.StoreBusy):  # the next place covers this one's
                with store.open_store(root, write=True) as txn:
                    ours = own(txn)
                    maintenance_jobs.record_in(  # every owed name came before any page: it is in ``unfinished`` or done
                        txn, name, done=done, pending=sorted(report["unfinished"]), held=report["held"] or None,
                        cursor={"terminal": inputs["terminal"], "body": body, "before": place})
                seen = ours

        report = evidence_packer.run_pass(root, sweep=sweep, since=since, owed=owed, stop=should_stop, walk=walk,
                                          saved=saved, through=inputs["terminal"], held=waits)
        packs.record_storage_pack(root, phase=report["status"], **{key: report[key] for key in evidence_packer.COUNTERS})
        missing = evidence_packer.sidecar_retry(root)  # what the next pass waits for, read outside the store's write
        left = publication.snapshot(packs.packs_dir(root))
        if report["status"] == "interrupted" or should_stop():
            # An interrupted pass keeps what it left owed: the next pass is told what to continue
            # instead of re-deriving it from the whole history.
            owed_now = sorted(set(owed) | set(report.get("unfinished") or ()))
            maintenance_jobs.record(root, name, pending=owed_now, held=report["held"] or None)
            return {"state": "pending", "items": report["examined"]}
        with store.open_store(root, write=True) as txn:  # the census's facts; its runner's run ends the row
            maintenance_jobs.record_in(txn, name, terminal=inputs["terminal"], census=inputs["terminal"], body=body,
                                       quiet=not report["unlinked"], pending=report["unfinished"], revision=own(txn),
                                       packed=report["packed"], examined=report["examined"], index_retry=None,
                                       cursor=None, done=None, sidecar_retry=missing, publication_faults=left or None,
                                       held=report["held"] or None, legacy_backfill=sweep.legacy_backfill)
        pending = report.get("usage_pending") or (sweep.legacy_backfill and report["unfinished"])
        return {"state": "pending" if pending else "done", "items": report["examined"]}
    except packs.IndexRebuildBlocked as exc:
        maintenance_jobs.record(root, name, index_retry=exc.retry)
        return {"state": "pending", "items": 0}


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
    """The chronicle index's stored tail facts are absent, unfinished or of another dialogue store or frontier
    (``memory_inventory.tail_owed``: an update, a rebuilt index, a replaced store). A failed fill waits for the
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


# name -> (due(root, row, store facts, child), run(root, should_stop)); the child runs them in this
# order. ``child`` is False for the server's look: a job may then decline to be a reason to spawn
# (it still runs whenever the child runs for another reason).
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
    "hot_facts": (_hot_facts_due, _hot_facts_run),
    "ended_plan_asks": (plan_collection_job.due, plan_collection_job.run),
    "custody_trash": (_trash_due, _trash_run),  # before retirement: a removed drive's bytecode goes in the same pass
    "child_ref_promotion": (_promotion_due, _promotion_run),  # promote child refs before retirement checks drives
    "runtime_retirement": (maintenance_retirement.due, maintenance_retirement.run),
    "temp_sweep": (_temp_due, _temp_run),
    "sqlite_analyze": (_analyze_due, _analyze_run),
    "record_compression": (record_compression.due, record_compression.run),
    "wal_checkpoint": (store_checkpoint.due, store_checkpoint.run),  # the WAL logs' backlog (its own lane)
    "evidence_packing": (_packing_due, _packing_run),  # last for a manual all-jobs run
}
JOB_NAMES = tuple(JOBS)
# The lanes beside the ordinary one, each with a child of its own; none reads the ordinary jobs' store facts (packing
# reads the store's revision).
OWN_LANES = {"trash": ("custody_trash",), "checkpoint": (store_checkpoint.NAME,), "packing": ("evidence_packing",)}
LANES = ("ordinary", *OWN_LANES)
# A job whose physical fact can show, before its row is read, that it has no work: while that fact says so, the
# dispatcher's look reads no row for it, so a quiet install, or one whose stores keep no WAL log, opens no store.
FACT_FIRST = {store_checkpoint.NAME: store_checkpoint.backlog}


def lane_of(name: str) -> str:
    """The lane whose child runs job NAME."""
    return next((lane for lane, names in OWN_LANES.items() if name in names), "ordinary")


def lane_jobs(lane: Optional[str] = None) -> tuple:
    """The jobs of LANE in ``JOBS`` order; every job for ``None`` (a child started without ``--lane``)."""
    if lane not in (None, *LANES):
        raise ValueError(f"unknown maintenance lane: {lane}")
    return tuple(name for name in JOBS if lane in (None, lane_of(name)))


def due(root: Any, *, lane: Optional[str] = None, child: bool = False, retry_child_fault: bool = False) -> List[str]:
    """Read job facts, replaying owed producer wakes before dispatch; no history walk. LANE limits the look to
    its jobs; CHILD looks as the child does (only the trash lane's cadence retry asks it); a lane of its own reads
    none of the ordinary jobs' store facts (packing the revision alone), so its look replays no ordinary producer's
    owed wake. A ``FACT_FIRST`` job is looked at by its physical fact first: its row is read only past it."""
    root = pathlib.Path(root)
    names = [name for name in lane_jobs(lane) if name not in FACT_FIRST or FACT_FIRST[name](root)]
    rows = maintenance_jobs.jobs(root, names)  # no names: no store opened
    facts = {"revision": _revision(root)} if lane == "packing" else {} if lane in OWN_LANES else _store_facts(root)
    facts["retry_child_fault"] = retry_child_fault
    return [name for name in names if JOBS[name][0](root, rows.get(name) or {}, facts, child)]


def _contention(exc: BaseException) -> bool:
    """A held store or lock (current facts, packs index, money): the job stays due, nothing failed."""
    return isinstance(exc, store.StoreBusy) or getattr(exc, "reason", None) == "contention"


_RETRY_LOOK = contextvars.ContextVar("maintenance_retry_look", default=False)  # run_job's RETRY, for the job it runs


def run_job(root: Any, name: str, *, should_stop: Optional[Callable[[], bool]] = None,
            retry: bool = False) -> Optional[Dict[str, Any]]:
    """Run one named job in THIS process when its own facts say work may wait (the child's step;
    tests and the cost contract call it); ``None`` when the job is at rest: only its facts were read. A job of a
    lane of its own reads those facts alone (packing the revision too), so its child replays no ordinary producer's
    owed wake. RETRY: the supervisor's look that started this child was the reconcile cadence's retry look
    (``--retry``), so the job's due rule and its run see what only that look retries."""
    root = pathlib.Path(root)
    is_due, run_one = JOBS[name]
    lane = lane_of(name)
    facts = {"revision": _revision(root)} if lane == "packing" else {} if lane in OWN_LANES else _store_facts(root)
    facts["retry_child_fault"] = retry
    if not is_due(root, maintenance_jobs.job(root, name) or {}, facts, True):
        return None
    token = _RETRY_LOOK.set(retry)
    try:
        return run_one(root, should_stop or (lambda: False))
    finally:
        _RETRY_LOOK.reset(token)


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
        dialogue_only: bool = False, retry: bool = False) -> Dict[str, Any]:
    """Run due jobs in lane order, or only dialogue import for providerless boot; failures are per job."""
    root, stop = pathlib.Path(root), should_stop or (lambda: False)
    report: Dict[str, Any] = {"status": "completed", "jobs": {}}
    for name in (("dialogue_import",) if dialogue_only else lane_jobs(lane)):
        if stop():
            break
        try:
            outcome = run_job(root, name, should_stop=stop, retry=retry)
        except Exception as exc:
            if not _contention(exc):
                log.warning("Maintenance job %s failed", name, exc_info=True)
                report["status"] = "failed"
                if name != "evidence_packing":
                    _last_error(root, name, exc)
            outcome = {"state": "pending" if _contention(exc) else "failed", "items": 0}
        else:
            if outcome is not None and name != "evidence_packing":
                _last_error(root, name, None)
        if outcome is not None:
            report["jobs"][name] = {"state": str(outcome.get("state") or "unknown"),
                                    "items": int(outcome.get("items") or 0)}
    return report


# ---- the server half -------------------------------------------------------------------------

def _record(data_root: Any, phase: str, **facts: Any) -> None:
    from ouroboros.utils import append_jsonl

    append_jsonl(pathlib.Path(data_root) / "logs" / "supervisor.jsonl",
                 {"ts": _now(), "type": "maintenance", "phase": phase, **facts})


def _report_fields(raw: bytes) -> Dict[str, Any]:
    """The child's report under a closed schema; anything else is ``{}`` (phase unknown)."""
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
            fields["jobs"][name] = {"state": state, "items": items}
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
    """The checkpoint lane's child rows: a clean run (one to three a minute on a busy install) writes none, its pass
    being a row of the store-timing journal (``store_checkpoint``); an unclean end (failed, unknown, stopped) writes
    its one row, with the ``pid`` its ``started`` row would have carried. A run's facts end with it: a later spawn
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
        self._owed = True  # the first maintenance tick of a process looks at the job facts once
        self._process = None
        self._thread: Optional[threading.Thread] = None

    def request(self, *, retry: bool = False, lane: Optional[str] = None) -> None:
        """Ask the next supervisor maintenance tick to look at the job facts (a job was scheduled);
        RETRY rechecks unchanged trash entries and transient child-index failures. A look
        asked for LANE reaches only that lane's child, or a child that runs every job."""
        if lane is not None and self._lane not in (None, lane):
            return
        with self._lock:  # the same lane lock tick reserves the flags under
            self._retry = self._retry or (retry and self._lane in {"trash", "packing"})
            self._owed = True

    def retry_look(self) -> None:
        """Keep a cadence lane's unspent retry window without owing a new look; other lanes ignore it."""
        if self._lane in {"trash", "packing"}:
            with self._lock:
                self._retry = True

    def owed(self) -> bool:
        return self._owed and not self._stopped.is_set()

    def tick(self, data_root: Any, repo_dir: Any, *, owed_only: bool = False,
             after_dialogue: Optional[Callable[[], None]] = None) -> bool:
        """Reserve the one slot; True means the dispatch thread started (it spawns the child only
        when a job is due). No filesystem or store access on the caller's thread. OWED_ONLY (the
        supervisor tick's event-driven look) reserves nothing for a lane no producer asked for, so a
        long child of one lane never starts a fresh fact-reading thread of the other on every tick. Providerless boot leaves the ordinary first look owed."""
        with self._lock:
            if self._stopped.is_set() or (owed_only and not self._owed) or (
                    self._thread is not None and self._thread.is_alive()):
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

    def _recover_dialogue(self, root: pathlib.Path, repo: pathlib.Path, reconcile: Callable[[], None]) -> None:
        """Boot-only bounded probe, then the usual named child job; only contention repeats this pass."""
        from ouroboros import dialogue_store

        while not self._stopped.is_set():
            started = time.monotonic()
            try:
                if not (dialogue_store.present(root) or dialogue_store.holds_dialogue_files(root)):
                    return  # a fresh root did not cut over; the ordinary projects step owns it
                with store.acquisition_budget(0):
                    due_now = _dialogue_due(root, maintenance_jobs.job(root, "dialogue_import") or {}, {}, True)
                if self._stopped.is_set():
                    return
                if due_now:
                    process = spawn_maintenance_job(root, repo, PURPOSE, args=("--dialogue-only",))
                    fields = finish_maintenance_job(self, process, root, started, _report_fields, _record)
                    if not fields or process.returncode:
                        return  # failed/unknown exit: do not loop on it
                    state = fields.get("jobs", {}).get("dialogue_import", {}).get("state")
                    if state == "pending":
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
                self._stopped.wait(0.25)
            finally:
                with self._lock:
                    self._process = None

    def _run(self, data_root: pathlib.Path, repo_dir: pathlib.Path, retry: bool = False) -> None:
        started = time.monotonic()
        lane = self._lane
        select = {} if lane is None else {"lane": lane, "child": retry and lane == "trash"}  # no lane: the whole catalog
        if retry and lane == "packing":
            select["retry_child_fault"] = True
        record = _record if lane in (None, "ordinary") else (
            lambda root, phase, **facts: _record(root, phase, lane=lane, **facts))
        if lane == "checkpoint":
            record = _unclean_only(record)
        try:
            while True:  # one look; the checkpoint lane looks again after a pass that left its job done (_look_again)
                try:
                    with store.acquisition_budget(0):  # contention defers to the next look, never waits
                        names = due(data_root, **select)
                except Exception:
                    if retry:  # a look the store refused keeps its retry window
                        self.retry_look()
                    log.debug("Maintenance job facts unavailable; the next look retries", exc_info=True)
                    return
                if not names or self._stopped.is_set():
                    return
                retrying = ("--retry",) if select.get("retry_child_fault") else ()  # the job sees this look's retry
                args = {} if lane is None else {"args": ("--lane", lane, *retrying)}
                process = spawn_maintenance_job(data_root, repo_dir, PURPOSE, **args)
                fields = finish_maintenance_job(self, process, data_root, started, _report_fields, record)
                if self._stopped.is_set():  # nothing more after Stop or Panic
                    return
                if lane == "trash":  # a removal owes the ordinary lane a look (retirement of the removed tree's bytecode)
                    if self.sibling is not None:
                        self.sibling.request()
                elif lane in (None, "ordinary"):  # the one-time walks' receipts
                    delegate_result_taken.deliver_receipt(data_root)
                    historical_retirement.deliver_receipt(data_root)
                if not _look_again(lane, fields):
                    return
                started = time.monotonic()
        except Exception as exc:
            with contextlib.suppress(Exception):
                record(data_root, phase="failed", exception_class=type(exc).__name__,
                       duration_seconds=time.monotonic() - started)
        finally:
            with self._lock:
                self._process = None


class MaintenanceChildren:
    """The server's one maintenance door over its lanes (module docstring): each call reaches every lane, but a
    request with no lane every lane but the checkpoint's."""

    def __init__(self) -> None:
        self.ordinary, self.trash = MaintenanceChild("ordinary"), MaintenanceChild("trash")
        self.checkpoint = MaintenanceChild("checkpoint")
        self.ordinary.sibling, self.trash.sibling = self.trash, self.ordinary
        self.packing = MaintenanceChild("packing")
        self._lanes = (self.ordinary, self.trash, self.checkpoint, self.packing)

    def request(self, *, retry: bool = False, lane: Optional[str] = None) -> None:
        """Ask the ordinary, trash and packing lanes to look (RETRY also rechecks trash and child-index faults), or LANE's alone:
        the checkpoint lane looks when the server's 20 s duty names it (``store_checkpoint``)."""
        for unit in (self._lanes if lane is not None else (self.ordinary, self.trash, self.packing)):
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

    def live_children(self) -> list:
        return [unit for lane in self._lanes for unit in lane.live_children()]


child = MaintenanceChildren()


# ---- the child half --------------------------------------------------------------------------

def _lower_priority() -> None:
    """Background priority: POSIX nice, the Windows below-normal class; best effort. The disk tier stays
    each job's own (``record_compression`` lowers its thread's around its run)."""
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
    parser.add_argument("--retry", action="store_true")  # the supervisor's retry look started this child
    args = parser.parse_args(argv)
    os.environ["OUROBOROS_DATA_DIR"] = str(pathlib.Path(args.data_root).resolve())
    # Roots are bound before importing readers that capture config globals.
    from ouroboros.process_custody import adopt_session_id, start_parent_lifeline

    adopt_session_id(args.custody_session)
    start_parent_lifeline(label=PURPOSE)
    _lower_priority()
    try:
        report = run(pathlib.Path(args.data_root), lane=args.lane, dialogue_only=args.dialogue_only, retry=args.retry)
    except Exception as exc:
        report = {"status": "failed", "jobs": {}, "exception_class": type(exc).__name__}
    print(json.dumps({key: report[key] for key in ("status", "jobs")}, separators=(",", ":")), flush=True)
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
