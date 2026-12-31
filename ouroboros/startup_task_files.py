"""Addressed startup file recovery; historical drive discovery belongs to import."""
from pathlib import Path


def startup_tree_exclusions(root):
    """Follow only current recovery candidates and their own child-result stores.

    Returns ``(ids, "")``, or ``(None, link)`` naming the first link that could not be
    followed: an unreadable/missing link leaves destructive housekeeping owed. Completed
    results outside this closure are never enumerated to construct exclusions.
    An identity the import set aside (``task_results.set_aside``: no row, its file
    refused or quarantined) has no canonical record to read: it is held by its own
    id, and its own child stores, its only links, are followed: one that is there
    and cannot be opened is an unreadable link, never an empty one.
    """
    from ouroboros.obligations import members
    from ouroboros.task_custody import own_child_drives
    from ouroboros.task_results import list_task_results, load_task_result, set_aside

    protected, task_id = set(), "recovery sets"
    try:
        aside = set_aside(root)
        pending = set(members(root, "nonterminal")) | set(members(root, "pending_drives"))
        for identity, facts in members(root, "unknowns").items():
            if not facts.get("task_id"):
                return None, f"{identity}: no task id"
            pending.add(str(facts["task_id"]))
        while pending:
            task_id = min(pending)  # one order: the link a closed gate names is the same from pass to pass
            pending.discard(task_id)
            if task_id in protected:
                continue
            protected.add(task_id)
            canonical = None if task_id in aside else load_task_result(root, task_id, strict=True)
            rows = [canonical] if canonical else []
            for child in own_child_drives(root, task_id, strict=task_id in aside):
                rows.extend(list_task_results(child, strict=True))
            if not rows and task_id not in aside:
                return None, f"{task_id}: no record"
            for row in rows:
                metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                for field in ("task_id", "parent_task_id", "root_task_id", "retry_task_id", "superseded_by",
                              "original_task_id", "timeout_retry_from"):
                    linked = str(row.get(field) or metadata.get(field) or "")
                    if linked and linked not in protected:
                        pending.add(linked)
    except Exception as exc:
        return None, f"{task_id}: {type(exc).__name__}"
    return protected, ""


def _drive_stamps(root, task_id):
    """Each own child drive of TASK_ID with its store's identity (the database file and the commits
    its WAL log still holds, ``store.log_identity``): what a resting recovery waits on."""
    from ouroboros.store import log_identity
    from ouroboros.task_custody import own_child_drives

    stamps = []
    for drive in own_child_drives(root, task_id, strict=True):
        database = drive / "state" / "current.sqlite"
        try:
            info = database.stat()
            stamps.append([str(drive), info.st_ino, info.st_size, info.st_mtime_ns, log_identity(database)])
        except FileNotFoundError:
            stamps.append([str(drive)])
    return stamps


def _capture_stamps(root, task_id):
    """Fixed publication landmarks; no bundle walk."""
    from ouroboros.headless import task_artifacts_dir

    base = task_artifacts_dir(root, task_id, create=False)
    publications = []
    for name in ("workspace_patch.json", "workspace.patch", "captures"):
        try:
            info = (base / name).lstat()
        except FileNotFoundError:
            publications.append(None)
        else:
            publications.append([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns])
    return publications


def child_drive_absent(root, child, task_id):
    """Only ENOENT in a confined layout proves absence; a locator is not an arbitrary path to open."""
    from ouroboros.confined_files import confined_directory, physical_path
    from ouroboros.task_custody import child_layout_owner
    from ouroboros.workspace_capture_result import restored_store_spellings

    spellings = restored_store_spellings(root)
    parts = physical_path(spellings, child).relative_to(spellings[0]).parts
    if not child_layout_owner(parts):
        raise ValueError(f"unconfined startup execution drive for {task_id}")
    try:
        with confined_directory(spellings[0], parts):
            return False
    except FileNotFoundError:
        return True


def unplaced_capture_has_child_result(root, task_id):
    """Recheck only this task's own layouts under publication custody; a read fault is not absence."""
    from ouroboros.store_import import legacy_child_result_present
    from ouroboros.task_custody import own_child_drives
    from ouroboros.task_results import load_task_result

    for drive in own_child_drives(root, task_id, strict=True):
        if load_task_result(drive, task_id, strict=True) is not None:
            return True
        if legacy_child_result_present(root, drive, task_id):
            raise ValueError("unplaced child has a legacy result not established by the strict store read")
    return False


def retired_first_capture(root, task_id, row, debt):
    """Copyback's own ending can still owe a first save after its execution data is retired."""
    from ouroboros.headless import _CAPTURE_KINDS, _workspace_capture_mode
    from ouroboros.terminal_time import same_attempt_witness, task_attempt_witness

    if (row.get("status") not in {"completed", "failed"} or row.get("child_status") != row["status"]
            or "result" not in row or row.get("late_attempt_results")):
        return False  # the copy-back locator is also used for a rejected late answer
    _, surface, binding = _workspace_capture_mode(row)
    return (surface in {"self_worktree", "genesis"} or bool(binding)
            or ((debt or {}).get("capture_started") is True
                and same_attempt_witness(task_attempt_witness(row), debt.get("capture_attempt")))
            or (not any(_capture_stamps(root, task_id))
                and not any(item.get("kind") in _CAPTURE_KINDS for item in row.get("artifacts") or [])))


def recover_terminal_task_files(drive_root, protected, *, defer_terminal_files=False):
    """Recover terminal files of addressed ``pending_drives``. A settled member whose last pass found only
    facts a restart cannot change -- no own drive left, or a child whose result never settled -- rests
    (``obligations.DutyRest``) on its row and its drives' store identities, reported as it was found.
    So does a member whose identity the import set aside (``task_results.set_aside``): it has no result
    this recovery could complete from, which is neither an error nor a gap of this start. That fact is
    one of the rest's own inputs, so an identity no longer set aside is examined again; a rest the store
    could not take changes nothing of that."""
    from ouroboros import obligations as o, store
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.confined_files import physical_path
    from ouroboros.headless import (
        _startup_child_drive,
        prepare_terminal_task_files,
        task_requires_workspace_capture,
        terminal_task_files_ready,
    )
    from ouroboros.observability import _has_pending_ref_promotion
    from ouroboros.task_custody import copied_child_drive, own_child_drives
    from ouroboros.task_results import load_task_result, set_aside, validate_task_id, write_task_result
    from ouroboros.task_status import SETTLED_STATUSES, effective_task_result
    from ouroboros.workspace_capture_result import restored_store_spellings

    root = Path(drive_root)
    report = {"recovered": [], "unresolved": [], "protected": sorted(protected), "errors": []}
    if defer_terminal_files:
        report["deferred"] = []  # #6350: only a deferring pass names what the off-loop duty owes
    try:
        with store.open_store(root, write=False) as txn:
            debts = dict(txn.set_rows("pending_drives"))
            candidates = o.members_in(txn, "pending_drives", explicit=debts)
    except Exception as exc:
        report["errors"].append(str(exc))
        report["unresolved"].append("*")
        return report
    try:
        aside = set_aside(root)
    except Exception:
        aside = {}  # unknown: each member is read below, which reports why
    stamps = {}
    for task_id in candidates:
        try:
            # Include the existing old key with a new shape: old negative observations are rechecked once.
            stamps[task_id] = {"drives": {"stores": _drive_stamps(root, validate_task_id(task_id)),
                                         "publication": _capture_stamps(root, task_id), "debt": debts.get(task_id)},
                               **({"set_aside": aside[task_id]} if task_id in aside else {})}
        except (OSError, ValueError):
            continue  # examined below, which reports why
    rest = o.DutyRest(root, "drive_recovery", stamps)
    for task_id in sorted(candidates.keys() - protected):
        acted, waits, unresolved = False, set(), len(report["unresolved"])
        try:
            validate_task_id(task_id)
            debt = debts.get(task_id)
            rested = rest.resting.get(task_id)
            if rested:
                if (rested.get("report") or {}).get("unresolved"):
                    report["unresolved"].append(task_id)
                continue
            if task_id in aside:
                rest.wait(task_id, "result_set_aside", absent=True, report={"unresolved": False})
                continue
            current = load_task_result(root, task_id, strict=True) or {}
            if o.capture_gap_owes_debt(current, debt):
                rest.wait(task_id, "historical_gap_not_current_receipt", report={"unresolved": True})
                report["unresolved"].append(task_id)
                continue
            selected = _startup_child_drive(root, current, debt)
            canonical_drive = root.resolve(strict=False)
            drives = [] if selected == canonical_drive else own_child_drives(root, task_id, strict=True)
            if selected is None and len(drives) > 1:
                task = {**current, "id": task_id}
                if (current.get("status") not in {"completed", "failed"} or "result" not in current
                        or not task_requires_workspace_capture(task) or terminal_task_files_ready(root, task, current)):
                    raise ValueError("no selected startup execution drive among two own layouts")
                drives = []  # only the locked preparation may prove the canonical producer; choose neither layout
            for child_root in (drive for drive in drives if selected is None or selected == drive):
                task = {**current, "id": task_id, "drive_root": str(child_root)}
                ready = terminal_task_files_ready(root, task, current)
                pending = _has_pending_ref_promotion(current.get("child_ref_promotion"))
                if ready:
                    if not o.drive_finished(root, task, current, recheck=True, expected_debt=debt):
                        report["unresolved"].append(task_id)
                    acted = True
                    break
                source = load_task_result(child_root, task_id, strict=True) or {}
                if source.get("status") not in SETTLED_STATUSES:
                    if not source and selected is None and current.get("status") in SETTLED_STATUSES and "result" in current:
                        continue  # a known empty discovered fork cannot displace the canonical answer
                    waits.add("child_result_unsettled")
                    if (current.get("status") == "scheduled" and source.get("status") == "running"
                            and source.get("started_at") and not source.get("_is_direct_chat")
                            and not cancel_pending(root, task_id, strict=True)):
                        observed = effective_task_result(root, {**current, "child_drive_root": str(child_root)},
                                                         materialize_artifacts=False, _boot=True)
                        if observed.get("reason_code") == "orphaned_running_after_worker_restart":
                            write_task_result(root, task_id, "running", child_drive_root=str(child_root),
                                budget_drive_root=str(root), started_at=source["started_at"],
                                ts=source.get("ts") or source["started_at"])
                            report.setdefault("rebound", []).append(task_id)
                            acted = True
                    if pending or current.get("status") == "completed":
                        report["unresolved"].append(task_id)
                    continue
                task = {**source, **current, "id": task_id, "drive_root": str(child_root)}
                if defer_terminal_files:
                    # #6350: the capture never stands on the caller's loop. The task is named
                    # unresolved -- the prune and the orphan reconcile already spare it -- and
                    # ``complete_deferred_terminal_files`` finishes it off the loop.
                    report["unresolved"].append(task_id)
                    report["deferred"].append({"task_id": task_id, "drive_root": str(child_root),
                                               "child_source": True})
                    acted = True
                    break
                else:
                    acted = True
                    prepared = prepare_terminal_task_files(root, task, startup_result=current, startup_debt=debt)
                    settled = prepared.get("result")
                    if prepared["error"] or not terminal_task_files_ready(root, task, settled):
                        report["unresolved"].append(task_id)
                    else:
                        report["recovered"].append(task_id)
                        break  # this pass already paid the current receipt, not a sibling drive's
            task = {**current, "id": task_id, **({"drive_root": str(selected)} if selected is not None else {})}
            if current and terminal_task_files_ready(root, task, current):
                if not acted and not o.drive_finished(root, task, current, recheck=True, expected_debt=debt):
                    report["unresolved"].append(task_id)
            elif not acted and current.get("status") in SETTLED_STATUSES:
                copied = copied_child_drive(current)
                retired = (copied is not None and selected is not None
                           and physical_path(restored_store_spellings(root), copied) == selected)
                if (not waits and task_requires_workspace_capture(current) and (
                        retired or selected is None or selected == canonical_drive)):
                    if defer_terminal_files:
                        # #6350: the workspace capture leaves the caller's loop like the child
                        # drive's above; the off-loop duty finishes it and the task stays
                        # unresolved until then, which the prune already spares.
                        report["unresolved"].append(task_id)
                        report["deferred"].append({"task_id": task_id,
                                                   "drive_root": str(selected) if selected is not None else "",
                                                   "child_source": False})
                    else:
                        # No split producer, or an adoption that can disclose a historical gap
                        # without that producer. An interrupted first save is still owed.
                        prepared = prepare_terminal_task_files(root, task, startup_result=current, startup_debt=debt)
                        if prepared["error"] or not terminal_task_files_ready(root, task, prepared.get("result")):
                            report["unresolved"].append(task_id)
                            if prepared.get("reason_code") == "retired_capture_source_unproven":
                                rest.wait(task_id, "retired_capture_source_unproven", report={"unresolved": True})
                        else:
                            report["recovered"].append(task_id)
                else:
                    rest.wait(task_id, *(waits or {"child_drive_absent"}),
                              report={"unresolved": len(report["unresolved"]) > unresolved})
            elif not acted and not current:
                rest.wait(task_id, *(waits or {"child_drive_absent"}), absent=True,
                          report={"unresolved": len(report["unresolved"]) > unresolved})
        except Exception as exc:
            report["unresolved"].append(task_id)
            report["errors"].append(f"{task_id}: {type(exc).__name__}: {exc}")
    rest.commit()
    return report


def complete_deferred_terminal_files(drive_root, deferred, *, log):
    """Finish the captures a start deferred off its loop (#6350). One entry per task the
    startup recovery named unresolved for a workspace capture it would not run inline: the
    duty re-reads the current row, its debt and the execution drive recovery examined, then
    runs the same locked preparation the loop would have run. A state that moved on since
    the deferral -- files ready, a row adopted, a debt changed -- is the answer, not a
    failure: the entry is logged and left to the mechanisms that own it. Nothing here waits
    on the supervisor loop, and no entry can end a task: the preparation preserves the
    CURRENT lifecycle like every other publication."""
    from ouroboros import store
    from ouroboros.headless import prepare_terminal_task_files, terminal_task_files_ready
    from ouroboros.task_results import load_task_result

    root = Path(drive_root)
    for entry in deferred or ():
        task_id = str((entry or {}).get("task_id") or "")
        try:
            if not task_id:
                continue
            current = load_task_result(root, task_id, strict=True) or {}
            drive = str(entry.get("drive_root") or "")
            task = {**current, "id": task_id}
            if drive:
                task["drive_root"] = drive
                if entry.get("child_source"):
                    source = load_task_result(Path(drive), task_id, strict=True) or {}
                    task = {**source, **current, "id": task_id, "drive_root": drive}
            if current and terminal_task_files_ready(root, task, current):
                continue  # finished meanwhile: nothing is owed
            with store.open_store(root, write=False) as txn:
                debt = txn.get_row("pending_drives", task_id)
            prepared = prepare_terminal_task_files(root, task, startup_result=current, startup_debt=debt)
            if prepared["error"] or not terminal_task_files_ready(root, task, prepared.get("result")):
                log.warning("Deferred startup files for %s remain owed: %s", task_id,
                            prepared["error"] or "not ready")
            else:
                log.info("Deferred startup files recovered off the loop for %s", task_id)
        except Exception as exc:
            log.warning("Deferred startup files for %s were not completed: %s: %s",
                        task_id, type(exc).__name__, exc)


def recheck_recovery_gaps(drive_root, report, *, log):
    """Amend the boot report with held obligations after task reconciliation.

    A proven address-only question hold remains unresolved but does not hold
    the fallback-script sweep. An unreadable census defers destructive pruning.
    """
    from ouroboros import obligations
    from ouroboros.startup_migrations import recheck_question_gaps, settled_question_address_gaps

    try:
        gaps = obligations.members(drive_root, "unknowns")
        if gaps:
            for repair in (obligations.recover_result_gaps, recheck_question_gaps):
                try:
                    repair(drive_root, gaps)
                except Exception:
                    log.warning("Startup %s deferred; re-reading the held obligations", repair.__name__, exc_info=True)
            gaps = obligations.members(drive_root, "unknowns")
        try:
            address_only = settled_question_address_gaps(drive_root, gaps)
        except Exception:
            address_only = set()  # still know the held addresses, but cannot exempt any from the script gate
            log.warning("Startup question holds could not be classified", exc_info=True)
        blocking = list(report["unresolved"])
        for identity, facts in gaps.items():
            name = facts.get("task_id", identity)
            report["unresolved"].append(name)
            if identity not in address_only:
                blocking.append(name)  # another cause on the same task still blocks
        report["script_blockers"] = blocking
    except Exception:
        report["unresolved"].append("*")
        report["errors"].append("unknown_obligations_unavailable")
        log.warning("Startup repair gaps unavailable; destructive pruning remains deferred", exc_info=True)
