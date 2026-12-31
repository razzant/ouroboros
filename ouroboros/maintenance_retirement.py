"""Deletes generated files past their term, such as task folders and media.

Prunes report their earliest retained item's age eligibility. Producers schedule
new artifacts; startup and explicit repair discover legacy ones. Directory times
and unrelated completions never wake a sweep. Age grants no deletion authority.
Source removers (a retired copy, snapshot or drive) schedule the ``bytecode`` step
at once; a step that stops at its unlink budget owes the rest through ``next_due``.
``review_threads`` retains an export before releasing an engine thread, handles managed imports, and
publishes new observations once (``review_thread_retention``). ``release_opened`` sets an import's first
cursor; its owner's terminal write schedules release even without local bytes. Waiting threads, unfinished
one-time walks and addressed wire waits take only an already running child, yielding to new captures.
Task trees and service logs require a readable, gap-free recovery gate. Its closed hold and cause reach Storage.
"""
from __future__ import annotations

import contextlib
import errno
import json
import logging
import math
import os
import pathlib
import re
import stat
import sys
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros import force_remove, maintenance_jobs, store
from ouroboros.record_compression import WIRE_JOURNAL
from ouroboros.retention import age_cutoff, get_gc_retention_days, time
from ouroboros.unindexed import BYTECODE, LEGACY_BYTECODE

log = logging.getLogger(__name__)
JOB = "runtime_retirement"
STARTUP = "startup_recovery"
RECOVERY_HOLD = "source_recovery_pending"  # the class ``headless.prune_task_trees`` gives a tree kept for recovery
BYTECODE_UNLINKS_PER_RUN = 20_000  # removals of one run; the rest is owed to the next (FSEvents pacing)
WIRE_WAITING = "call_wire_waiting"  # the job row's task ids whose aged call wire journal waits for the task's end
_WIRE_ERRORS = "call_wire_errors"  # named hard errors, with "" reserved for incomplete family discovery
_CPYTHON_VERSION = r"[1-9](?:0|[1-9][0-9]*)"  # major then unpadded minor
_CPYTHON_TAG = re.compile(rf"cpython-({_CPYTHON_VERSION})")  # excludes pytest rewrite and free-threaded tags
_TAGGED = re.compile(rf".+\.cpython-({_CPYTHON_VERSION})(?:\.opt-[12])?\.pyc")
_NS = 1_000_000_000
_ARTIFACTS = pathlib.Path("task_results") / "artifacts"
_WIRE_HEADER = re.compile(rb'\{"at":\d+(?:\.\d+)?,"connection":\d+,"direction":"[a-z_]+","raw":"')
_WIRE_FIRST_RECORD_BYTES = 4 * 1024 * 1024  # including LF; not a journal size limit
_STAGING_DIR = pathlib.Path("state") / "custody_staging"
RELEASED_COPY = "review-copy-"  # a released reviewer's copy, set aside there while its own process deletes it
_TRASH_DIR = pathlib.Path("state") / "custody_trash"


def record_startup(root, *, gaps, report=None):
    """Publish the recovery gate before a child may retire task sources. Missing means unknown.
    A gap also publishes how many records the recovery ``report`` left unresolved (its error lines
    when it names none, one without a report), a trace for the operator that no pass reads, and its
    first error, cut to a hold example's bound: the example of the pass's hold (``_startup_hold``),
    which carries no count. Every start also publishes
    ``workers_unconfirmed``, which ``record_compression``'s log plane reads beside the generation:
    true unless the recovery report says the previous generation's workers ended
    (``prior_workers_ended``, set only once each of them is proven gone; one that is not may still hold a
    log by inode). No report, a recovery skipped or one that returned before that check confirms
    nothing. A start reads no history for it: the record costs the same on any install."""
    from ouroboros.plan_collection_job import recover_startup

    errors = [str(error) for error in (report or {}).get("errors") or ()]
    fact = {"generation": uuid.uuid4().hex, "gaps": bool(gaps),
            "workers_unconfirmed": (report or {}).get("prior_workers_ended") is not True}
    if gaps:
        unresolved = {item for item in (report or {}).get("unresolved") or () if item != "*"}
        example = errors[0] if errors else "startup recovery report missing" if report is None else ""
        fact.update(count=len(unresolved) or len(errors) or 1, example=example[:maintenance_jobs.HOLD_EXAMPLE_CHARS])
    with store.open_store(root, write=True) as txn:
        txn.set_meta(STARTUP, fact)
        recover_startup(txn)


def _startup_hold(startup):
    """The hold a pass reports while the recorded startup keeps the recovery gate closed, ``None``
    once a startup recorded no gap. No record is unknown, held like a gap. Its ``count`` is ``None``:
    the gate keeps every task tree and service log without listing them, so how many it holds is
    not known, and the recovery's own count is of records, not of what is held."""
    if not isinstance(startup, dict):
        return {"class": RECOVERY_HOLD, "count": None, "example": "no startup recovery record"}
    if startup.get("gaps") is False:
        return None
    return {"class": RECOVERY_HOLD, "count": None, "example": str(startup.get("example") or "")}


def _inputs(root):
    with store.open_store(root, write=False) as txn:
        return {"startup": txn.meta(STARTUP), "retention": get_gc_retention_days()}


def schedule_in(txn, eligible_at):
    """A producer's own artifact, never a polling interval or an install-wide counter."""
    row = txn.meta(maintenance_jobs.PREFIX + JOB) or {}
    due = min(row.get("next_due") or eligible_at, eligible_at)
    maintenance_jobs.record_in(txn, JOB, next_due=due, arrival=uuid.uuid4().hex)


def artifact_changed(root, *, timestamp=None, immediate=False):
    """Call after publishing disposable bytes, or (``immediate``) after removing a source tree whose
    bytecode mirror is owed now. A missed notification waits for startup/repair."""
    try:
        stamp = time.time() if timestamp is None else float(timestamp)
        with store.acquisition_budget(0), store.open_store(root, write=True) as txn:
            schedule_in(txn, stamp + (0 if immediate else get_gc_retention_days() * 86400))
    except Exception:
        log.debug("Retirement publication awaits startup discovery", exc_info=True)


def release_opened(txn, *, restored_tasks=()):
    """A managed document import opened its release obligation in this custody transaction
    (``delegate_documents.opens_release``). Until the ``review_threads`` step's first pass, keep the
    terminal-write position this transaction stands at as that pass's ``floor`` (the lowest wins), so
    its first pin goes no later and the owner's terminal write, always after this point, is read. An
    active step's cursor already reads every later write: nothing is written then. A floor written
    after the first pass read the job row is at or above its pin, so that race loses nothing.
    Explicit store import/fold instead supplies the restored owners: their terminal positions
    were rebuilt, so keep the owners in this step's waiting set and schedule its existing job."""
    from ouroboros.review_thread_retention import JOB_FIELD

    row = txn.meta(maintenance_jobs.PREFIX + JOB) or {}
    state = row.get(JOB_FIELD) if isinstance(row.get(JOB_FIELD), dict) else {}
    if restored_tasks:
        # A store rebuild writes task rows before it restores custody. Their new terminal
        # positions cannot be reconstructed from an old cursor: re-offer the actual owners.
        waiting = sorted(set(state.get("waiting") or ()) | set(restored_tasks))
        maintenance_jobs.record_in(txn, JOB, **{JOB_FIELD: {**state, "waiting": waiting}})
        schedule_in(txn, time.time())
        return
    position = int(txn.meta(store.TERMINAL_WRITES) or 0)
    if not state.get("activated_at") and not (type(state.get("floor")) is int and state["floor"] <= position):
        maintenance_jobs.record_in(txn, JOB, **{JOB_FIELD: {**state, "floor": position}})


def task_written(txn, task_id, columns, *, current=None, document=None):
    """A task can wake retirement only for its own physical inputs or managed import obligations; its saved states
    for exact return are ``saved_state_retirement``'s to owe, a running work's too (``current``, ``document``)."""
    from ouroboros.saved_state_retirement import task_written as saved_states_written
    from ouroboros.task_status import SETTLED_STATUSES
    if txn.root is None:
        return
    saved_states_written(txn, task_id, columns, current, document)
    if columns.get("status") not in SETTLED_STATUSES:
        return
    if (txn.get_row("custody_marks", task_id) or {}).get("managed_imports"):
        # An import can end before START and leave no filesystem retirement input. Its terminal
        # write still owes this pass, including one racing the first activation's cursor read.
        schedule_in(txn, time.time())
    names = (f"task_trees/{task_id}", f"services/{task_id}",
             f"state/delegate_recovery/{task_id}.json", f"state/delegate_supervision/{task_id}.json")
    deadlines = []
    for name in names:
        try:
            stamp = (txn.root / name).stat().st_mtime
            if name.startswith("task_trees/") and columns.get("drive_retention_at"):
                stamp = float(columns["drive_retention_at"])
        except (OSError, TypeError, ValueError):
            continue
        deadlines.append(stamp - age_cutoff(get_gc_retention_days(), 0))
    # The first terminal write can race a pass that still saw the task running. Only a repeat may defer
    # to its aged journal's waiting entry; younger journals and the other sources keep their deadlines.
    if _call_task(document):
        try:
            wire = (txn.root / _ARTIFACTS / task_id / WIRE_JOURNAL).lstat()
        except OSError:
            pass  # producer notification is best effort; startup/repair discovers missed inputs
        else:
            if _plain_kind(wire, stat.S_ISREG):
                deadline = _wire_deadline(wire, get_gc_retention_days())
                if ((current or {}).get("status") not in SETTLED_STATUSES or deadline > time.time()
                        or task_id not in _wire_waiting(txn.meta(maintenance_jobs.PREFIX + JOB) or {})):
                    deadlines.append(deadline)
    if deadlines:
        schedule_in(txn, min(deadlines))


def _owed(row, inputs):
    """The history-sized steps' own facts: a stopped pass, other inputs (``inputs()``, read only then), or a deadline
    reached. Reached includes its own instant: a step that stops at its budget owes the rest at ``time.time()``, and on a
    coarse clock (Windows, Python 3.10: 15.6 ms) the next read can return that same value."""
    return (row.get("state") == "pending" or row.get("inputs") != inputs()
            or row.get("next_due") is not None and time.time() >= row["next_due"])


def due(root, row, facts, child):
    """The history-sized steps are owed; or, in a child already running for another job, the ``review_threads``
    step left tasks waiting (``review_thread_retention.owed``), its one-time ``taken`` walk is open
    (``delegate_result_taken.walk_open``), its historical walk is open or waits (``historical_retirement.owed``)
    or a call wire journal waits (``WIRE_WAITING``), never by itself a reason to spawn one."""
    history_sized = _owed(row, lambda: _inputs(root))
    if history_sized or not child:
        return history_sized
    return bool(_wire_waiting(row)) or _review_owed(row)


def _review_owed(row):
    from ouroboros import historical_retirement
    from ouroboros.delegate_result_taken import walk_open
    from ouroboros.review_thread_retention import owed

    return owed(row) or walk_open(row) or historical_retirement.owed(row)


def _consume_reached(root):
    """An owed pass first takes the reached deadline it answers, in one write: the row says ``pending`` until the pass
    ends, so a pass that dies stays owed, and a producer scheduling meanwhile changes ``arrival`` with a deadline of its
    own, never this one again. A deadline still ahead stays; the steps report what they keep."""
    with store.open_store(root, write=True) as txn:
        row = txn.meta(maintenance_jobs.PREFIX + JOB) or {}
        if row.get("next_due") is not None and time.time() >= row["next_due"]:
            row = maintenance_jobs.record_in(txn, JOB, state="pending", next_due=None)
    return row


def _capture_arrived(root):
    """``arrived()``: is a delegate capture ready that this child's own capture pass was never offered
    (``delegate_capture_job.offered``)? An unread fact is no arrival: the capture job reads it itself."""
    from ouroboros.delegate_capture_job import offered, ready_requests

    had = offered(root)

    def arrived():
        try:
            return bool(ready_requests(root) - had)
        except Exception as exc:
            maintenance_jobs.observe_refusal(exc)
            return False

    return arrived


def run(root, should_stop):
    from ouroboros.code_intelligence import prune_stale_code_intel_roots
    from ouroboros.delegate_state_sweep import sweep_settled_delegate_state
    from ouroboros.desktop_files import prune_unchanged_copies
    from ouroboros.extension_reconcile_queue import prune_failed_reconcile_markers
    from ouroboros.headless import prune_task_trees
    from ouroboros.review_thread_retention import retire_finished_review_threads
    from ouroboros.saved_state_retirement import prune_worked_copies
    from ouroboros.skill_uninstall_state import sweep_uninstalled_skill_state
    from ouroboros.startup_task_files import startup_tree_exclusions
    from ouroboros.tools.services import prune_service_logs
    from ouroboros.utils import append_jsonl, utc_now_iso

    inputs, reports = _inputs(root), {}
    before = maintenance_jobs.job(root, JOB) or {}
    owed = _owed(before, lambda: inputs)
    if owed:
        # Claim the fresh deadline, even if the initial read owed the pass for a different input.
        before = _consume_reached(root)
    arrived = _capture_arrived(root)  # the child's capture pass ran first: only a request it never had yields
    judged, hold = False, None  # the recovery gate as this pass read it: its hold while closed, None once open
    # Finished reviewer threads: exported and verified here first, then released by the engine. Between operations a
    # capture that arrived ends the step, its rest waiting for the child's next run. Alone when only its own work is
    # owed (``due``), with the call wire journals left waiting retried by name: the history-sized steps neither run
    # nor change their facts.
    review = ("review_threads", lambda root: retire_finished_review_threads(
        root, should_stop=lambda: should_stop() or arrived()))
    wire_notes = {}
    wire_waiting = _wire_waiting(before)
    if owed:
        steps = [("delegate_state", sweep_settled_delegate_state),
                 ("skill_state", sweep_uninstalled_skill_state), ("code_intel", prune_stale_code_intel_roots),
                 ("failed_reconcile", prune_failed_reconcile_markers), ("agent_media", prune_agent_media_uploads),
                 ("opened_files", prune_unchanged_copies),
                 ("call_wire", lambda root: prune_call_wire_journals(
                     root, should_stop=should_stop, notes=wire_notes, previous=wire_waiting)),
                 ("worked_copies", lambda root: prune_worked_copies(root, should_stop=should_stop)),
                 review, ("bytecode", prune_stale_bytecode)]
        # Read the durable gate again immediately before source retirement. A fresh child
        # must never substitute its empty memory for the server's recovery result.
        with store.open_store(root, write=False) as txn:
            startup = txn.meta(STARTUP)
        if not should_stop():
            judged, hold = True, _startup_hold(startup)
            exclusions, link = (None, "") if hold else startup_tree_exclusions(root)
            if exclusions is not None:
                steps[:0] = [("task_trees", lambda root: prune_task_trees(root, exclude_root_ids=exclusions)),
                             ("services", prune_service_logs)]
            elif hold is None:
                hold = {"class": RECOVERY_HOLD, "count": None,
                        "example": f"recovery links unreadable: {link}"[:maintenance_jobs.HOLD_EXAMPLE_CHARS]}
    else:
        steps = [review] if not wire_waiting or _review_owed(before) else []
        if wire_waiting:
            steps.insert(0, ("call_wire", lambda root: _retry_wire(root, before, wire_notes, lambda: should_stop() or arrived())))
    errors, changed_errors = before.get("errors") or [], False
    try:
        for name, retire in steps:
            if should_stop():
                break
            try:
                reports[name] = retire(root) or {}
            except Exception as exc:
                if maintenance_jobs.contention(exc):
                    raise  # leave the pass owed and report the actual refusal to maintenance.run
                reports[name] = {"exception_class": type(exc).__name__}
        stopped = should_stop()
        if owed or _new_facts(before, changes := _retirement_facts(before, reports, wire_notes, stopped=stopped)):
            with store.open_store(root, write=True) as txn:
                current = txn.meta(maintenance_jobs.PREFIX + JOB) or {}
                changes = _retirement_facts(current, reports, wire_notes, owed=owed, stopped=stopped)
                if owed:
                    changes["inputs"] = inputs
                if hold:
                    changes["holds"] = maintenance_jobs._with_since([hold], current.get("holds"), utc_now_iso())
                _save_facts(txn, current, changes, drop_hold=judged and not hold)
            errors = changes["errors"]
            changed_errors = errors != (current.get("errors") or []) or changes[_WIRE_ERRORS] != (current.get(_WIRE_ERRORS) or {})
        return {"state": "pending" if stopped else changes["state"], "items": len(reports)}
    finally:
        # A later refusal, including the facts write, cannot put back an earlier unlink.
        if changed_errors or any(report.get(key) for report in reports.values() for key in (
                "removed", "pruned", "unlinked", "swept", "restored", "deleted_dirs", "deleted_files", "observed")):
            try:
                append_jsonl(pathlib.Path(root) / "logs/events.jsonl",
                             {"ts": utc_now_iso(), "type": "runtime_retirement", "reports": reports, "errors": errors})
            except OSError:
                log.warning("Runtime retirement event could not be recorded", exc_info=True)


def _retirement_facts(row, reports, notes, *, owed=False, stopped=False):
    """Only judged work clears an error. A still-held name or incomplete discovery cannot clear a hard fault."""
    failed = {name for name, result in reports.items()
              if result.get("exception_class") or (name != "call_wire" and result.get("errors"))}
    judged = {name for name, result in reports.items() if not (result.get("stopped") or result.get("incomplete"))}
    complete = owed and "call_wire" in judged and "call_wire" not in failed
    waiting = set() if complete else set(_wire_waiting(row))
    old_faults = row.get(_WIRE_ERRORS) or {}
    faults = {} if complete else dict(old_faults)
    for name, verdict in notes.items():
        if name and verdict is not False:
            waiting.add(name)
        else:
            waiting.discard(name)
        if isinstance(verdict, str):
            faults[name] = verdict
        elif verdict is False and name:
            faults.pop(name, None)
        elif name in old_faults:
            faults[name] = old_faults[name]  # transient/liveness hold is no new verdict on its prior failure
    errors = (set(row.get("errors") or ()) - (judged - {"call_wire"})) | failed
    if faults:
        errors.add("call_wire")
    elif "call_wire" not in failed and (complete or old_faults):
        errors.discard("call_wire")
    deadlines = [stamp for stamp in (row.get("next_due"), *(r.get("next_due") for r in reports.values()))
                 if stamp is not None]
    pending = stopped if owed else row.get("state") == "pending"
    state = "pending" if pending else "failed" if errors else "done"
    return {"state": state, "errors": sorted(errors), "next_due": min(deadlines, default=None),
            WIRE_WAITING: sorted(waiting), _WIRE_ERRORS: faults}


def _save_facts(txn, current, facts, *, drop_hold=False):
    empty = {key for key in (WIRE_WAITING, _WIRE_ERRORS) if not facts.get(key)}
    changed = {key: value for key, value in facts.items() if key not in empty and current.get(key) != value}
    drop = (empty | ({"holds"} if drop_hold else set())) & current.keys()
    if changed:
        maintenance_jobs.record_in(txn, JOB, **changed)
    if drop:
        maintenance_jobs.forget_in(txn, JOB, *drop)


def _new_facts(row, facts):
    return any(row.get(key, value if not value else None) != value for key, value in facts.items())


def prune_agent_media_uploads(
    drive_root: pathlib.Path,
    retention_days: "int | None" = None,
    *,
    now: "float | None" = None,
) -> dict:
    """Age-prune AGENT-generated media under uploads/ (CPL4-C21, owner 6A).

    Only ``uploads/screenshots/`` (browser tool) and ``uploads/views/``
    (view_image durable copies) follow GC retention — owner attachments live
    in the uploads/ ROOT and are owner-explicit-delete only, untouched here.
    Readers already skip missing files (the eviction placeholder only formats
    a re-view hint), so a pruned screenshot degrades to a stale hint, never
    an error. Fail-soft per file.

    CONTAINED (audit #15-13): the sweep deletes only REGULAR FILES that live
    inside the real family directory. ``is_file()``/``stat()`` follow symlinks,
    so a symlinked ``uploads/screenshots`` — or a single symlink inside it —
    made an age sweep of the drive unlink old files anywhere on the host. Both
    shapes are now skipped by ``lstat`` and counted, never followed.
    """
    from ouroboros.retention import keep_until

    if retention_days is None:
        retention_days = get_gc_retention_days()
    cutoff = age_cutoff(retention_days, now)
    report: dict = {"removed": 0, "kept": 0, "skipped": 0, "errors": 0}
    for family in ("screenshots", "views"):
        family_dir = pathlib.Path(drive_root) / "uploads" / family
        try:
            if family_dir.is_symlink():
                report["skipped"] += 1  # the whole family points out of the drive
                continue
            entries = sorted(family_dir.iterdir())
        except OSError:
            continue
        for path in entries:
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    report["skipped"] += 1  # symlink, directory or special file
                    continue
                if info.st_mtime >= cutoff:
                    keep_until(report, info.st_mtime, retention_days)
                    report["kept"] += 1
                    continue
                path.unlink()
                report["removed"] += 1
            except OSError:
                report["errors"] += 1
    return report


def prune_call_wire_journals(root, retention_days=None, *, now=None, notes=None, previous=(), should_stop=lambda: False) -> dict:
    """Discover exact journals on a whole pass; an incomplete listing cannot discharge earlier names."""
    root = pathlib.Path(root)
    days = get_gc_retention_days() if retention_days is None else retention_days
    clock = time.time() if now is None else float(now)
    report = {"removed": 0, "kept": 0, "skipped": 0, "errors": 0}
    notes = {} if notes is None else notes
    proofs, reconsider, base = _wire_probes(root), set(previous), root / _ARTIFACTS
    try:
        if not all(_plain_kind(folder.lstat(), stat.S_ISDIR) for folder in (base.parent, base)):
            raise OSError("artifact family is not a plain directory")
        with os.scandir(base) as listing:
            for entry in listing:
                if should_stop():
                    report["incomplete"] = True
                    break
                _check_wire(root, entry.name, days, clock, report, notes, proofs,
                            family_checked=True, remember_clear=entry.name in reconsider)
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError as exc:
        _wire_error(report, "artifacts", type(exc).__name__)
        notes[""] = type(exc).__name__
        report["incomplete"] = True
    return report


def _wire_deadline(info, days):
    """First representable clock instant at or after the file's nanosecond deadline."""
    stamp = info.st_mtime_ns - int(age_cutoff(days, 0)) * _NS
    due = stamp / _NS
    num, den = due.as_integer_ratio()
    return math.nextafter(due, math.inf) if num * _NS < stamp * den else due


def _wire_info(path, *, family_checked=False):
    """Check the family and task directory without following redirections below the supplied data root."""
    task, family, top = path.parents[:3]
    if (family_checked or (_real_folder(top) and _real_folder(family))) and _real_folder(task):
        try:
            info = path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        return info if _plain_kind(info, stat.S_ISREG) else None
    return None


def _wire_identity(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _wire_error(report, task_id, reason):
    report["errors"] += 1
    report.setdefault("error_example", f"{task_id}: {reason}"[:maintenance_jobs.HOLD_EXAMPLE_CHARS])


def _check_wire(root, task_id, days, now, report, notes, proofs, *, family_checked=False, remember_clear=True):
    """Keep unfinished names for a running child; only a real failure earns a durable error."""
    from ouroboros.task_results import TaskResultSetAside, validate_task_id

    try:
        exact = validate_task_id(task_id) == task_id
    except ValueError:
        exact = False
    try:
        with store.observe_name_lock_refusals(maintenance_jobs.observe_refusal):
            verdict = (_retire_wire(root, task_id, days, now, report, proofs, family_checked=family_checked)
                       if exact else "skipped")
    except TaskResultSetAside:
        verdict = "kept"  # only a later admissible import can change this; no age or retry
    except store.StoreBusy as exc:
        maintenance_jobs.observe_refusal(exc)
        verdict = "waiting"
    except (OSError, store.StoreError, ValueError) as exc:
        notes[task_id] = reason = type(exc).__name__
        _wire_error(report, task_id, reason)
        return
    verdict = "skipped" if verdict is None and not family_checked else verdict  # count absent addressed names
    if verdict is not None:
        report["kept" if verdict == "waiting" else verdict] += 1
    if verdict == "waiting" or remember_clear:
        notes[task_id] = None if verdict == "waiting" else False


def _call_task(document):
    metadata = document.get("metadata") if isinstance(document, dict) else None
    transport = metadata.get("execution_transport") if isinstance(metadata, dict) else None
    return (isinstance(transport, dict) and transport.get("kind") == "live_conversation"
            and isinstance(transport.get("call_id"), str) and bool(transport["call_id"].strip()))


def _wire_header_matches(root, path, info):
    """Check the writer's first record and final LF without reading the whole journal."""
    from ouroboros.confined_files import confined_directory

    try:
        with confined_directory(root, path.parent.relative_to(root).parts) as directory, \
                directory.open_for_read(path.name)[0] as handle:
            # Compare handle to name with one primitive on both platforms (not Windows CRT fstat).
            if directory.identity(name=path.name) != directory.identity(held=handle):
                return False
            limit = min(info.st_size, _WIRE_FIRST_RECORD_BYTES)
            head = handle.read(min(128, limit))
            if not _WIRE_HEADER.match(head):
                return False
            handle.seek(info.st_size - 1)
            if handle.read(1) != b"\n":
                return False
            first, newline, _ = head.partition(b"\n")
            if not newline:
                handle.seek(len(head))
                first = bytearray(first)
                remaining = limit - len(head)  # never chase a growing file or read past the record budget
                while remaining > 0 and (chunk := handle.read(min(64 * 1024, remaining))):
                    part, newline, _ = chunk.partition(b"\n")
                    first.extend(part)
                    if newline:
                        break
                    remaining -= len(chunk)
        if newline:
            record = json.loads(first.decode("utf-8"))
            return record.keys() == {"at", "connection", "direction", "raw"} and isinstance(record["raw"], str)
    except (FileNotFoundError, ValueError, RecursionError):
        return False
    return False


def _retire_wire(root, task_id, days, now, report, proofs, *, family_checked=False):
    """Keep complete wire evidence until age and ownership allow unlinking the same file under the publication lock."""
    from ouroboros.artifacts import registered_task_artifact
    from ouroboros.owner_keep import OWNER_KEEP, gate
    from ouroboros.subagent_worktrees import _task_proven_over
    from ouroboros.task_results import load_task_result
    from ouroboros.task_status import SETTLED_STATUSES, task_has_live_queue_ownership

    lineage_hold, capture_owed = proofs
    path = root / _ARTIFACTS / task_id / WIRE_JOURNAL
    info = _wire_info(path, family_checked=family_checked)
    if info is None:
        return None
    row, stamp = load_task_result(root, task_id, strict=True, signed=True)
    if (row or {}).get("status") not in SETTLED_STATUSES or not _call_task(row):
        return "kept"
    deadline = _wire_deadline(info, days)
    if deadline > now:
        report["next_due"] = min(report.get("next_due", deadline), deadline)
        return "kept"
    # The lineage probe can consult process backends. Keep it outside the file lock; inside, recheck the
    # same recorded owner and a fresh worker-side queue snapshot (not the supervisor's queue lock).
    if not _task_proven_over(task_id, root, lambda task: task_has_live_queue_ownership(root, task), lineage_hold=lineage_hold):
        return "waiting"
    owed = capture_owed(path)  # read outside the gate, before the manifest that succeeds the declaration
    with store.acquisition_budget(0), gate(root, task_id, timeout_sec=0) as why:
        if why == "busy":
            return "waiting"
        row, current_stamp = load_task_result(root, task_id, strict=True, signed=True)
        if why == OWNER_KEEP:  # Keep's release schedules a pass; never override an earlier unavailable read
            return "kept" if isinstance((row or {}).get(OWNER_KEEP), dict) else "waiting"
        if not _call_task(row) or registered_task_artifact(root, task_id, WIRE_JOURNAL, strict=True) is not None:
            return "kept"
        owner_unchanged = (not why and current_stamp == stamp and (row or {}).get("status") in SETTLED_STATUSES
                           and not task_has_live_queue_ownership(root, task_id))
        again = _wire_info(path)
        if again is None:
            return "skipped"
        deadline = _wire_deadline(again, days)
        if deadline > now:
            report["next_due"] = min(report.get("next_due", deadline), deadline)
            return "kept"
        if owed or not owner_unchanged or _wire_identity(again) != _wire_identity(info):
            return "waiting"
        wire_header = _wire_header_matches(root, path, again)
        # The bounded header read is not the final identity check.
        final = _wire_info(path)
        if final is None or _wire_identity(final) != _wire_identity(again):
            return "waiting"
        if not wire_header:
            return "kept"
        try:
            path.unlink()
        except (FileNotFoundError, NotADirectoryError):
            return "skipped"
    return "removed"


def _retry_wire(root, row, notes, should_stop) -> dict:
    """In a child already running, judge again only the journals a whole pass left waiting, each by its exact name;
    the artifact family is never listed. Young replacements schedule their age; unreadable names stay waiting.
    An unchanged wait writes nothing."""
    root = pathlib.Path(root)
    report = {"removed": 0, "kept": 0, "skipped": 0, "errors": 0}
    days, now, proofs = get_gc_retention_days(), time.time(), _wire_probes(root)
    with store.acquisition_budget(0):  # both the capture look and each addressed read, not just the unlink gate
        for name in _wire_waiting(row):
            if should_stop():
                break
            _check_wire(root, name, days, now, report, notes, proofs)
    return report


def _wire_probes(root):
    from ouroboros.body_candidate import lineage_hold_probe
    from ouroboros.tools.kept_service_outputs import owed_file_probe

    return lineage_hold_probe(root), owed_file_probe(root)


def _wire_waiting(row) -> list:
    """Exact names left waiting for custody, capture or a readable source."""
    names = row.get(WIRE_WAITING)
    return [name for name in names if isinstance(name, str)] if isinstance(names, list) else []


def _real_folder(path) -> bool:
    """An actual directory; absence and refusal to inspect it are different facts."""
    try:
        return _plain_kind(os.lstat(path), stat.S_ISDIR)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _reparse(info) -> bool:
    return bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _plain_kind(info, kind) -> bool:
    return kind(info.st_mode) and not _reparse(info)


def prune_stale_bytecode(root, retention_days=None, *, budget=None, sources=None) -> dict:
    """Retire bytecode mirrors whose source directory is gone (``state/pycache.noindex``, the
    ``PYTHONPYCACHEPREFIX`` pool workers write; ``state/python-userbase`` holds real installs and
    is never read here). Under a prefix CPython writes ``<prefix>/<source directory without its
    root>/<name>.<tag>.pyc`` (``importlib`` ``cache_from_source``), so a mirror directory names its
    source: ``"/" + relative`` on POSIX; on Windows the drive is stripped, so a mirror is stale only
    when that path is missing on every drive present now (``_source_roots``). Top-down: a stale
    mirror goes whole and is never descended; an unreadable source (access denied, a drive not
    answering) keeps its mirror; links are neither followed nor removed. Inside a present mirror a
    regular ``<name>.cpython-<N>[.opt-1|.opt-2].pyc`` of an earlier CPython goes once older
    than the retention term (another interpreter may share the prefix, a rollback may return): its
    name is read first, only such a name is stat'ed, and a young one waits for a later pass, no
    deadline of its own. The legacy ``state/pycache`` an older body or host writes again goes whole
    first, unless it is this process's own prefix.
    At most ``budget`` unlinks a run; spending it leaves the rest ``incomplete`` and owed through ``next_due``.
    A read refusal or unknown source means ``incomplete`` without a deadline. A wrong removal only costs a recompile."""
    state = pathlib.Path(root) / "state"
    prefix, legacy = state / BYTECODE, state / LEGACY_BYTECODE
    report = {"removed": 0, "unlinked": 0, "unknown": 0, "errors": 0}
    left = [BYTECODE_UNLINKS_PER_RUN if budget is None else int(budget)]
    own = getattr(sys, "pycache_prefix", None) or ""
    own = os.path.normcase(os.path.abspath(own)) if own else ""
    try:
        state_is_plain = _plain_kind(os.lstat(state), stat.S_ISDIR)
    except (FileNotFoundError, NotADirectoryError):
        return report
    except OSError:
        return {**report, "unknown": 1, "incomplete": True}
    if not state_is_plain:
        report["unknown"] += 1
        return report
    if os.path.normcase(os.path.abspath(legacy)) != own and _cache_folder(legacy, report):
        removed = _remove_mirror(legacy, left, report)
        if removed is None:
            return {**report, "next_due": time.time(), "incomplete": True}
        report["removed"] += removed
    if not _cache_folder(prefix, report):
        return report
    roots = _source_roots() if sources is None else [os.fspath(path) for path in sources]
    tag = getattr(getattr(sys, "implementation", None), "cache_tag", None)
    live = _CPYTHON_TAG.fullmatch(tag) if isinstance(tag, str) else None
    version = _cache_version(live[1]) if live else None
    cutoff = age_cutoff(get_gc_retention_days() if retention_days is None else retention_days, time.time())

    def source(parts) -> str:
        """``present``, ``gone`` or ``unknown`` over every root; any root that has it keeps it."""
        unknown = False
        for base in roots:
            try:
                if stat.S_ISDIR(os.stat(os.path.join(base, *parts)).st_mode):
                    return "present"
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                unknown = True
        return "unknown" if unknown or not roots else "gone"

    def walk(directory, parts) -> bool:
        """False once the budget is spent."""
        try:
            with os.scandir(directory) as listing:
                for entry in listing:
                    if not _plain_directory(entry, report):
                        if parts and version and not _retire_old_tag(entry, version, cutoff, left, report):
                            return False
                        continue
                    here = (*parts, entry.name)
                    verdict = source(here)
                    if verdict == "present":
                        if not walk(entry.path, here):
                            return False
                    elif verdict == "unknown":
                        report["unknown"] += 1
                        report["incomplete"] = True
                    else:
                        removed = _remove_mirror(entry.path, left, report)
                        if removed is None:
                            return False
                        report["removed"] += removed
        except (FileNotFoundError, NotADirectoryError):
            pass  # a mirror replaced or removed while we were walking it
        except OSError:
            report["unknown"] += 1
            report["incomplete"] = True
        return True

    return report if walk(prefix, ()) else {**report, "next_due": time.time(), "incomplete": True}


def _cache_folder(path, report) -> bool:
    try:
        return _real_folder(path)
    except OSError:
        report["errors"] += 1
        return False


def _link(entry) -> bool:
    """A symlink or a Windows junction (a reparse point): never followed, never removed."""
    return entry.is_symlink() or (os.name == "nt" and _reparse(entry.stat(follow_symlinks=False)))


def _plain_directory(entry, report) -> bool:
    try:
        return entry.is_dir(follow_symlinks=False) and not _link(entry)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        report["unknown"] += 1
        report["incomplete"] = True
        return False


def _cache_version(digits):
    return int(digits[0]), int(digits[1:])


def _retire_old_tag(entry, live: tuple, cutoff: float, left: list, report: dict) -> bool:
    """Unlink ENTRY when its name carries an earlier CPython's numeric cache tag (``.opt-1``/``.opt-2``
    included) and it is a regular file older than CUTOFF; any other name is never stat'ed. False once the
    budget LEFT is spent: the walk stops, its rest owed."""
    tagged = _TAGGED.fullmatch(entry.name)
    if tagged is None or _cache_version(tagged[1]) >= live:
        return True
    try:
        info = entry.stat(follow_symlinks=False)
        if not _plain_kind(info, stat.S_ISREG) or info.st_mtime >= cutoff:
            return True
        if left[0] <= 0:
            return False
        os.unlink(entry.path)
    except FileNotFoundError:
        return True
    except OSError:
        report["errors"] += 1
        return True
    left[0] -= 1
    report["unlinked"] += 1
    return True


def _remove_mirror(path, left: list, report: dict):
    """Unlink PATH bottom-up within the budget LEFT: True once it is gone, False when something stays
    (a link inside, a refusal, a recompile landing meanwhile), None when the budget ran out."""
    whole = True
    try:
        with os.scandir(path) as listing:
            entries = list(listing)
    except FileNotFoundError:
        return True
    except OSError:
        report["errors"] += 1
        return False
    for entry in entries:
        if left[0] <= 0:
            return None
        if _plain_directory(entry, report):
            outcome = _remove_mirror(entry.path, left, report)
            if outcome is None:
                return None
            whole = whole and outcome
            continue
        try:
            if _link(entry):
                whole = False
                continue
            os.unlink(entry.path)
            left[0] -= 1
            report["unlinked"] += 1
        except FileNotFoundError:
            continue
        except OSError:
            whole = False
            report["errors"] += 1
    if not whole:
        return False
    if left[0] <= 0:
        return None
    try:
        os.rmdir(path)
    except FileNotFoundError:
        return True
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):  # not a recompile that landed meanwhile
            report["errors"] += 1
        return False
    left[0] -= 1
    report["unlinked"] += 1
    return True


def _source_roots() -> list:
    """Where a mirror's source can be: ``/`` on POSIX; on Windows every drive present now
    (``os.listdrives`` on 3.12+, else the ``GetLogicalDrives`` bitmask, never a probe of each
    letter). An absent root is dropped; a refusal does not prove it absent."""
    if sys.platform != "win32":
        return [os.sep]
    from ouroboros.platform_drives import windows_drive_roots

    return [drive for drive in windows_drive_roots() if _answers(drive)]


def _answers(path) -> bool:
    """A root without media or a lost share is dropped; denial keeps it in the per-mirror lookup."""
    try:
        os.stat(path)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _remove_entry(entry: pathlib.Path) -> None:
    """A moved drive or a crashed settlement's staging goes whole: the removal grants owner write and
    list bits inside the tree (never through a link), so read-only folders do not strand it."""
    if entry.is_dir() and not entry.is_symlink():
        force_remove.force_rmtree(entry)
    else:
        entry.unlink(missing_ok=True)


def sweep_custody_leftovers(canonical_root: Any, *, min_age_sec: float = 3600.0) -> None:
    """Remove the staging a crashed settlement left behind (older than ``min_age_sec``, so a
    running settlement keeps its own); staging is a private copy, unserved and unreferenced. A release's
    entry ('+' in its name: a scratch record, the only one, or files the owner released, the only originals)
    is never swept: the next release pass publishes it (``payload_release.recover``) instead. A reviewer's copy
    (``RELEASED_COPY``, thousands of files) goes to the trash, which the maintenance child empties off the server."""
    root = pathlib.Path(canonical_root) / _STAGING_DIR
    if not root.is_dir() or root.is_symlink():
        return
    for entry in root.iterdir():
        with contextlib.suppress(OSError):
            if "+" not in entry.name and time.time() - entry.lstat().st_mtime >= min_age_sec:
                if entry.name.startswith(RELEASED_COPY):
                    (trash := pathlib.Path(canonical_root) / _TRASH_DIR).mkdir(parents=True, exist_ok=True)
                    entry.rename(trash / entry.name)
                else:
                    _remove_entry(entry)


def custody_trash_scan(canonical_root: Any) -> Tuple[List[Tuple[str, Optional[List[int]]]], bool]:
    """``(entries, complete)``: each listed name with its identity, and whether enumeration proved the
    names whole. An unreadable identity is ``None``: its name is still present. Only complete
    enumeration proves that a name not in the listing is gone."""
    root = pathlib.Path(canonical_root) / _TRASH_DIR
    entries: List[Tuple[str, Optional[List[int]]]] = []
    if root.is_symlink():
        return entries, False  # a denied listing is not a proved-empty one
    try:
        listing = os.scandir(root)
    except FileNotFoundError:
        return entries, True
    except NotADirectoryError:
        return entries, False
    with listing:
        for entry in listing:
            try:
                stat = os.lstat(entry.path)  # preserve the remover's identity, including on Windows
            except OSError:
                entries.append((entry.name, None))
            else:
                entries.append((entry.name, [stat.st_ino, stat.st_mtime_ns]))
    return entries, True


def custody_trash_entries(canonical_root: Any) -> List[Tuple[str, List[int]]]:
    """Readable ``(name, identity)`` pairs; callers that need absence evidence use the scan."""
    return [(name, identity) for name, identity in custody_trash_scan(canonical_root)[0] if identity is not None]


def remove_custody_trash(canonical_root: Any, *, stop: Optional[Callable[[], bool]] = None,
                         before_unlink: Optional[Callable[[pathlib.Path], None]] = None,
                         notify_retirement: bool = True,
                         listing: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    """Delete the drives settlements moved aside: each was fully custodied before its move, and
    nothing serves or references it, so no age or liveness applies. The maintenance child runs this,
    off the serving process. Returns the count removed, stuck and held entries that survived
    (``name -> identity``; the child retries it at its next run, a changed identity makes the job due)
    and ``holds``. An entry goes only once its scratch is released and each record a producer's retention
    marker keeps (#2708) has moved into its own ``<id>+scratch-<token>/`` entry, held, re-read every run,
    as ``producer_retained`` (the marker's words, since it was written) until the marker is gone
    (``session_scratch.release_trash_entry``). A failed release or handoff, or a removal it survived, keeps
    the entry whole, its records included, as the hold ``removal_failed`` (its name and the failure).
    BEFORE_UNLINK(entry) is the caller's debt record: it runs before each unlink attempt, and a failure of it
    unlinks nothing more. NOTIFY_RETIREMENT (the default) schedules the removed sources' retirement here; the
    trash lane passes False because it books that same fact in the transaction that writes its row — one owner
    for one fact, while a direct caller keeps its own notification. LISTING, when given, is filled by this
    pass with ``initial`` (the whole enumeration before processing) and ``gone`` (the names already counted
    removed by this pass). A Stop ends processing, not the earlier enumeration. The report is unchanged."""
    from ouroboros.session_scratch import _trash_read_view, aggregate_holds, release_trash_entry
    from ouroboros.tools.kept_service_outputs import owed_declarations

    report: Dict[str, Any] = {"removed": 0, "stuck": {}, "holds": []}
    held: List[Any] = []
    root = pathlib.Path(canonical_root) / _TRASH_DIR
    owed = owed_declarations(canonical_root)  # one selection for the whole pass: every entry reads the same debts
    reads, members, live = _trash_read_view(canonical_root)
    try:
        if root.is_symlink():
            raise OSError(f"custody trash listing denied: {root} is a symlink")
        entries = list(root.iterdir())
    except FileNotFoundError:
        entries = []
    except NotADirectoryError:
        return report if notify_retirement else {**report, "incomplete": True}
    except OSError:
        if notify_retirement:
            raise
        log.warning("Custody trash listing incomplete", exc_info=True)
        return {**report, "incomplete": True}
    if listing is not None:
        listing.update(initial=[entry.name for entry in entries], gone=[])
    for entry in entries:
        if stop is not None and stop():
            break
        holding, failed = False, ""
        try:  # the scratch release and every retained record's handoff are the conditions of the removal
            holding, retained = release_trash_entry(canonical_root, entry, owed=owed, reads=reads, live=live, members=members)
        except Exception as exc:  # whatever failed, the entry and every record still in it wait
            failed = f"{entry.name}: {type(exc).__name__}"
            held += [(row["class"], row["example"], row["since"]) for row in getattr(exc, "retained", ())]
            log.warning("Custody trash entry %s kept: its scratch release did not complete", entry.name, exc_info=True)
        else:
            held += [(row["class"], row["example"], row["since"]) for row in retained]
            if not holding:
                if before_unlink is not None:
                    before_unlink(entry)  # outside the suppress: a failed debt record unlinks nothing
                with contextlib.suppress(OSError):
                    _remove_entry(entry)
        try:
            stat = entry.lstat()
            report.setdefault("held" if holding else "stuck", {})[entry.name] = [stat.st_ino, stat.st_mtime_ns]
            if not holding:
                held.append(("removal_failed", failed or f"{entry.name}: survived its removal", stat.st_mtime))
        except FileNotFoundError:
            report["removed"] += 1
            if listing is not None:
                listing["gone"].append(entry.name)
        except OSError as exc:
            report["stuck"][entry.name] = [type(exc).__name__]
            held.append(("removal_failed", f"{entry.name}: {type(exc).__name__}", None))
    report["holds"] = aggregate_holds(held)
    if report["removed"] and notify_retirement:  # the bytecode the removed sources left is owed to retirement now
        artifact_changed(canonical_root, immediate=True)
    return report
