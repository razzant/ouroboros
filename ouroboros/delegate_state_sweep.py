"""Terminal+age sweep for delegated-run recovery/supervision state (CPL4-C13).

``state/delegate_recovery/``, ``state/delegate_recovery_transactions/`` and
``state/delegate_supervision/`` accumulated one file per crashed/restarted
task forever — nothing ever unlinked them. This startup sweep, run beside
the existing custody sweep, removes only what is PROVEN dead and old:

- a terminal recovery row past GC retention. An adopted one stays while its task
  has not settled: a later return of that attempt proves the runs it took over
  by it, and a pending one still holds its wait sources. Reserved/pre-adopted
  rows are never touched, whatever their age;
- a restart transaction not referenced by any surviving recovery row, past
  GC retention (``active.json`` never; and if ANY recovery row was
  unreadable, the transaction pass is skipped — references are unknowable);
- a supervision file whose task has a SETTLED durable result, past GC
  retention; no result or a non-terminal result keeps the file (fail-closed,
  the C18/C13 doctrine).

Fail-closed throughout: an unreadable custody event log skips the whole
sweep (the ``_prune_delegated_snapshots`` idiom), an unreadable row or a
refused unlink keeps the file and reports.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

_TERMINAL_RECOVERY_STATUSES = frozenset({"vetoed", "adopted"})


def _entries(directory: pathlib.Path) -> List[pathlib.Path]:
    try:
        return sorted(p for p in directory.glob("*.json") if p.is_file())
    except OSError:
        return []


def _task_settled(root: pathlib.Path, task_id: str) -> bool:
    try:
        from ouroboros.task_results import load_task_result
        from ouroboros.task_status import SETTLED_STATUSES

        result = load_task_result(root, task_id) or {}
        return str(result.get("status") or "") in SETTLED_STATUSES
    except Exception:
        return False


def _task_open(root: pathlib.Path, task_id: str) -> bool:
    """A recorded task that has not settled, or whose record cannot be read; one with no record has no return."""
    from ouroboros.task_results import load_task_result

    try:
        return load_task_result(root, task_id, strict=True) is not None and not _task_settled(root, task_id)
    except Exception:
        return True


def sweep_settled_delegate_state(
    drive_root: Any,
    retention_days: Optional[int] = None,
    *,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """Remove terminal+aged delegate state files; report what moved and why not."""
    from ouroboros.delegate_custody import custody_log_unreadable
    from ouroboros.delegate_restart_records import carried_id, pending_transactions
    from ouroboros.retention import age_cutoff, get_gc_retention_days, keep_until
    from ouroboros.utils import read_json_dict

    report: Dict[str, Any] = {"removed": [], "errors": [], "skipped": ""}
    root = pathlib.Path(drive_root)
    if custody_log_unreadable(root):
        report["skipped"] = "custody_log_unreadable"
        return report
    if retention_days is None:
        retention_days = get_gc_retention_days()
    cutoff = age_cutoff(retention_days, now)

    def _aged(path: pathlib.Path) -> bool:
        try:
            stamp = path.stat().st_mtime
            if stamp >= cutoff:
                keep_until(report, stamp, retention_days)
            return stamp < cutoff
        except OSError:
            return False

    def _remove(path: pathlib.Path, family: str) -> None:
        try:
            path.unlink()
            report["removed"].append(f"{family}/{path.name}")
        except OSError:
            report["errors"].append({"entry": f"{family}/{path.name}", "error": "unlink_failed"})

    surviving_transactions: set[str] = set()
    references_unknowable = False
    for path in _entries(root / "state" / "delegate_recovery"):
        row = read_json_dict(path)
        if not isinstance(row, dict) or not row:
            # Fail-closed: never delete what cannot be read — and its
            # transaction reference is unknowable, so that pass is skipped.
            report["errors"].append({"entry": f"delegate_recovery/{path.name}",
                                     "error": "unreadable_row"})
            references_unknowable = True
            continue
        pending_wait = any(holder.get("status") in {"adopted", "deferred", "reserved", "pre_adopted"}
                           and holder.get("pending_invocation_id") and not holder.get("run_id")
                           for holder in row.get("holders", [row])) and not _task_settled(root, path.stem)
        status = str(row.get("status") or "")
        if (status in _TERMINAL_RECOVERY_STATUSES and not pending_wait and _aged(path)
                and not (status == "adopted" and _task_open(root, path.stem))):
            _remove(path, "delegate_recovery")
            continue
        transaction_id = str(row.get("restart_transaction_id") or "")
        if transaction_id:
            surviving_transactions.add(transaction_id)

    transactions = _entries(root / "state" / "delegate_recovery_transactions")
    for path in transactions:
        if path.name != "active.json":
            continue
        active = read_json_dict(path) or {}
        row = {}
        if isinstance(active_id := active.get("transaction_id"), str) and active_id:
            surviving_transactions.add(active_id)
            row = read_json_dict(path.with_name(f"{active_id}.json")) or {}
            if isinstance(displaced := row.get("restore_previous"), str) and displaced:
                surviving_transactions.add(displaced)  # the pointer a proven pre-effect refusal restores
                previous = read_json_dict(path.with_name(f"{displaced}.json")) or {}
                references_unknowable |= not previous
            else:
                previous = {}
            receipts = [row, previous]
            for receipt in (row, previous):
                if receipt.get("status") == "prepared" and (incoming_id := carried_id(receipt, "received_from")):
                    surviving_transactions.add(incoming_id)
                    received = read_json_dict(path.with_name(f"{incoming_id}.json")) or {}
                    references_unknowable |= not received
                    receipts.append(received)  # its basis while it prepares: what that carried still renews (#5136)
            for receipt in receipts:
                selections = [receipt]
                if isinstance(owner_id := receipt.get("carried_owner_restart"), str) and owner_id:
                    surviving_transactions.add(owner_id)
                # A spent selection already contains its effective names. Its ancestors are no longer read.
                followed = set()
                while (not receipt.get("returns_restored_at") and (source_id := carried_id(receipt))
                       and source_id not in followed):
                    followed.add(source_id)
                    surviving_transactions.add(source_id)
                    carried = read_json_dict(path.with_name(f"{source_id}.json")) or {}
                    references_unknowable |= not carried
                    selections.append(carried)
                    if carried.get("returns_restored_at"):
                        break
                    if not ("queue_return_seen" in receipt or "queue_return_seen" in carried):
                        if prior_id := carried_id(carried):
                            surviving_transactions.add(prior_id)  # forwarded() may read it for exclusion only
                        break
                    receipt = carried  # overlapping cuts can still read a chain of unspent selections
                try:
                    for selection in selections:
                        surviving_transactions.update(pending_transactions(selection))
                except ValueError:
                    references_unknowable = True
        if not active or (active_id and not row):
            references_unknowable = True
    if references_unknowable:
        report["skipped"] = "transactions_kept_unreadable_recovery_row"
    else:
        for path in transactions:
            if path.name == "active.json" or path.stem in surviving_transactions:
                continue
            if _aged(path):
                _remove(path, "delegate_recovery_transactions")

    for path in _entries(root / "state" / "delegate_supervision"):
        if _task_settled(root, path.stem) and _aged(path):
            _remove(path, "delegate_supervision")
    return report


__all__ = ["sweep_settled_delegate_state"]
