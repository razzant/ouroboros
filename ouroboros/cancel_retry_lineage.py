"""Prove cancellation ancestry and reciprocal timeout-retry identity."""
from __future__ import annotations

from typing import Any, Callable


class CancelIntentLineageIndeterminate(RuntimeError):
    """Task lineage cannot be established from its parent or timeout-retry links."""


def strict_parent_reader(drive_root):
    """Legacy parent links, one strict result read per visited task; store contention propagates."""
    from ouroboros.task_results import load_task_result

    def parent_of(current):
        if (row := load_task_result(drive_root, current, strict=True)) is None:
            raise CancelIntentLineageIndeterminate(f"the lineage row of {current} is absent")
        return str(row.get("parent_task_id") or "").strip()

    return parent_of


def first_stop_ancestor(task_id: str, tree_root_id: str, candidates: set[str],
                        parent_of: Callable[[str], str]) -> str | None:
    """Match the bound tree root first, then parents up to that root; a missing link must raise in the reader."""
    ancestor = tree_root_id if tree_root_id != task_id else ""
    current, seen = task_id, {task_id}
    while ancestor not in candidates:
        ancestor = current = parent_of(current)
        if not ancestor or ancestor == tree_root_id:
            return None
        if ancestor in seen:
            raise CancelIntentLineageIndeterminate(f"the parent chain of {task_id} returns to {ancestor}")
        seen.add(ancestor)
    return ancestor


# Integrity bound, not a retry policy. Even damaged stored chains cannot scan history.
RETRY_LINEAGE_MAX_HOPS = 32


def retry_latch_candidate(status, superseded_by, retry_task_id):
    """The indexed facts that warrant checking a predecessor for the discharge stamp."""
    from ouroboros.task_results import STATUS_INTERRUPTED

    return status == STATUS_INTERRUPTED and bool(superseded_by) and superseded_by == retry_task_id


def discharged_retry_latch(row):
    """The boot writer's replaced physical attempt: no pending Stop and no right to relaunch it."""
    from ouroboros.task_results import STATUS_CANCEL_REQUESTED

    return (row.get("status_reconciled_from") == STATUS_CANCEL_REQUESTED
            and retry_latch_candidate(row.get("status"), row.get("superseded_by"), row.get("retry_task_id")))


def cancel_target_document(root, tid, *, txn=None):
    """The same strict target authority inside the legacy latch barrier or on the ordinary path."""
    from ouroboros.task_results import _admit_stored, load_task_result

    try:
        if txn is None:
            return load_task_result(root, tid, strict=True)
        row = txn.load(tid)
        if row is not None:
            _admit_stored(row, tid, strict=True, noun="task result authority")
        return row
    except Exception as exc:
        raise CancelIntentLineageIndeterminate(f"task-result authority is unreadable for {tid}") from exc


def retry_root_shape(tid, row):
    from ouroboros.task_results import resolve_task_lineage

    return resolve_task_lineage(
        tid, metadata=row.get("metadata"), root_task_id=row.get("root_task_id"),
        parent_task_id=row.get("parent_task_id"), delegation_role=row.get("delegation_role"),
        original_task_id=row.get("original_task_id"), timeout_retry_from=row.get("timeout_retry_from"),
    )


def retry_successor_id(task_id: str, row: dict) -> str:
    """The agreed forward address of a new-id retry; the successor must still prove its own backlink."""
    superseded_by = str(row.get("superseded_by") or "").strip()
    retry_task_id = str(row.get("retry_task_id") or "").strip()
    if not superseded_by and retry_task_id in ("", task_id):
        return ""
    if not superseded_by or superseded_by != retry_task_id:
        raise CancelIntentLineageIndeterminate(f"timeout retry lineage from {task_id} is not reciprocal")
    return superseded_by


def retry_successor_matches(task_id: str, successor_id: str, successor: dict, logical_root: str) -> bool:
    """Whether a read successor independently confirms the same physical edge and logical root."""
    lineage = retry_root_shape(successor_id, successor)
    return (str(successor.get("supersedes_task_id") or "") == task_id
            and str(successor.get("original_task_id") or "") == task_id
            and str(successor.get("timeout_retry_from") or "") == task_id
            and lineage["is_retry_root_attempt"]
            and lineage["root_task_id"] == logical_root)


def validated_retry_chain(drive_root: Any, task_id: str, *, txn=None, legacy_pair=False) -> tuple[str, set[str]]:
    """Follow reciprocal stored retry links and return the leaf and checked IDs. Same-id retries stay exact.

    The legacy timeout writer allowed one new-id retry (see 4fffefb16c438).
    Latch recovery needs that pair's admitted bodies and statuses in one transaction.
    The ordinary control reader keeps its existing integrity bound.
    """
    from ouroboros.task_result_schema import task_result_schema_refusal
    from ouroboros.task_results import (
        STATUS_CANCEL_REQUESTED, STATUS_INTERRUPTED, task_result_ended, validate_task_id,
    )

    def _read(tid):
        row = cancel_target_document(drive_root, tid, txn=txn)
        if legacy_pair and (task_result_schema_refusal(row) or txn.row(tid, "status") != row.get("status")):
            raise CancelIntentLineageIndeterminate(f"retry chain has no admitted result: {tid}")
        return row

    current_id = validate_task_id(task_id)
    seen = {current_id}
    current = _read(current_id) or {}
    logical_root = str(current.get("root_task_id") or current_id)
    if legacy_pair:
        lineage = retry_root_shape(current_id, current)
        if lineage["root_task_id"] != current_id or not lineage["is_root_task"]:
            raise CancelIntentLineageIndeterminate(f"retry pair does not begin at its logical root: {current_id}")
    max_hops = 1 if legacy_pair else RETRY_LINEAGE_MAX_HOPS
    for hop in range(max_hops + 1):
        superseded_by = retry_successor_id(current_id, current)
        if not superseded_by:
            return current_id, seen
        if (legacy_pair and not task_result_ended(current)
                and current["status"] not in {STATUS_INTERRUPTED, STATUS_CANCEL_REQUESTED}):
            raise CancelIntentLineageIndeterminate(f"retry predecessor not ended or latched: {current_id}")
        successor_id = validate_task_id(superseded_by)
        if successor_id in seen:
            raise CancelIntentLineageIndeterminate(f"timeout retry lineage from {task_id} contains a cycle")
        if hop >= max_hops:
            break
        successor = _read(successor_id)
        if not isinstance(successor, dict):
            raise CancelIntentLineageIndeterminate(f"timeout retry successor {successor_id} has no durable result")
        if not retry_successor_matches(current_id, successor_id, successor, logical_root):
            raise CancelIntentLineageIndeterminate(f"timeout retry lineage {current_id} -> {successor_id} is incomplete")
        seen.add(successor_id)
        current_id, current = successor_id, successor
    bound = "the legacy retry pair" if legacy_pair else "the integrity bound"
    raise CancelIntentLineageIndeterminate(f"timeout retry lineage from {task_id} exceeds {bound}")


def settled_retry_status(root, txn, tid, intents):
    """Observe the settled leaf; another member's control is never paid by this result."""
    from ouroboros.task_status import SETTLED_STATUSES

    leaf, attempts = validated_retry_chain(root, tid, txn=txn, legacy_pair=True)
    status = txn.row(leaf, "status")
    return status if tid != leaf and status in SETTLED_STATUSES and attempts.isdisjoint(intents) else ""


def validated_retry_root(drive_root, task_id, *, task_hint=None, txn=None, legacy_pair=False):
    """Resolve a new-id root retry only for the exact physical leaf."""
    from ouroboros.task_results import validate_task_id

    tid = validate_task_id(task_id)
    row = cancel_target_document(drive_root, tid, txn=txn)
    if row is None:
        # During spawn→first-result, only a first/same-id attempt may lack a durable alias.
        if retry_root_shape(tid, task_hint if isinstance(task_hint, dict) else {})["is_retry_root_attempt"]:
            raise CancelIntentLineageIndeterminate(f"task-result authority has no durable row for retry leaf {tid}")
        return "", None
    lineage = retry_root_shape(tid, row)
    if not lineage["is_retry_root_attempt"]:
        return "", None
    logical = validate_task_id(lineage["root_task_id"])
    leaf, attempts = validated_retry_chain(drive_root, logical, txn=txn, legacy_pair=legacy_pair)
    if leaf != tid:
        raise CancelIntentLineageIndeterminate(f"logical retry root {logical} does not resolve to {tid}")
    return logical, attempts
