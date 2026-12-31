"""The one ending a Project restore refusal owes (#6742).

A saved task whose Project is no longer the one it was admitted into — deleted,
missing from the registry, or rebuilt under another routing incarnation — is
refused when its snapshot row returns. The refusal is right; its end used to be
recorded twice and differently: the readable-registry door wrote a bare failed
row (no axes, no folder collection, no announcement, so the task read as running
forever and nobody was told), and the unreadable-registry door held a
terminalization marker whose settle lost the cause (``worker_terminal_failure``)
and never collected the folder at all.

One ending now serves both doors: the Project's cause stays in the result and
its axes, a ``task_done`` goes out once with the cause so the chat the task came
from gets its line, and the task's folder is collected — or its absence
recorded — off the queue lock. The collection runs in the restore sweep (the
boot's own refused rows) or the assignment pass (settled terminalization
markers), never under Q, and files nobody looked at are never declared saved:
a failed collection leaves the artifact axis terminal-but-failed, never ready.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

# The Project causes a restore may refuse a saved row with: the registry was
# readable and the Project no longer accepts it, or the row's own admission
# evidence no longer matches the Project it was admitted into.
RESTORAL_REFUSAL_CAUSES = frozenset({"project_routing_fence", "project_routing_fence_changed"})


def refusal_cause(trigger: str) -> str:
    """The Project cause a terminalization trigger names; "" for any other trigger."""
    trigger = str(trigger or "")
    return trigger if trigger in RESTORAL_REFUSAL_CAUSES else ""


def refusal_end_fields(reason: str, detail: str) -> Dict[str, Any]:
    """The durable fields of a refusal's end: the Project's cause in the result and its axes."""
    from ouroboros.outcomes import EXECUTION_INFRA_FAILED, terminal_outcome_axes
    from ouroboros.task_results import STATUS_FAILED

    return {
        "result": detail,
        "reason_code": reason,
        "outcome_axes": terminal_outcome_axes(
            lifecycle=STATUS_FAILED, execution=EXECUTION_INFRA_FAILED,
            reason_code=reason, review_trigger="restore_refusal",
        ),
    }


def finish_refusal_terminal(
    ended: Optional[List[Dict[str, Any]]], task: Dict[str, Any], task_id: str, reason: str,
) -> None:
    """A confirmed refusal terminal's two owes: the folder look (the caller sweeps
    ``ended`` off Q) and the one ``task_done`` that carries the cause to the chat.
    """
    if ended is not None:
        ended.append(task)
    announce_refusal_end(task, task_id, reason)


def retain_refusal_retry(
    task: Dict[str, Any], reason: str, detail: str, pending: list, queue_seq_counter_ref: Optional[Dict[str, Any]],
) -> None:
    """Hold a refused row for the terminalization marker settle when its terminal write did not land.

    The retry's trigger names the Project's cause, so the settle (Door 2) keeps it
    instead of the generic worker failure (#6742). The caller holds Q here.
    """
    from ouroboros.task_results import STATUS_FAILED
    from supervisor import queue, task_admission

    retained = {**task, "_terminalization_retry": {
        "status": STATUS_FAILED, "reason": detail, "trigger": reason,
        "reconcile_delegate_custody": False,
    }}
    task_admission.restore_terminalization_retry(
        retained, pending=pending, running=queue.RUNNING,
        queue_seq_counter_ref=queue_seq_counter_ref or queue.QUEUE_SEQ_COUNTER_REF,
        sort_pending=queue.sort_pending)


def announce_refusal_end(task: Dict[str, Any], task_id: str, cause: str) -> bool:
    """Publish the refusal's one ``task_done``, carrying the Project's cause to the chat."""
    from supervisor import workers

    return workers._emit_task_done_terminal(task, str(task_id), "failed", reason_code=cause)


def collect_refusal_files(row: Dict[str, Any]) -> None:
    """Collect one restore-refused task's folder, or record its absence. Off Q; never raises.

    The look reads the stored row: a folder the task still names with a
    non-terminal artifact axis is collected through the completion machinery
    (files nobody looked at are not declared saved; a collection that cannot
    complete lands terminal-but-failed, never ready), and a row that owes no
    look is left exactly as settled.
    """
    from ouroboros.headless import finalize_task_artifacts, task_requires_workspace_capture
    from ouroboros.headless_status import ARTIFACT_TERMINAL_STATUSES
    from ouroboros.task_results import load_task_result
    from supervisor import queue

    task_id = str((row or {}).get("id") or "").strip()
    if not task_id:
        return
    try:
        root = pathlib.Path(str((row or {}).get("budget_drive_root") or "").strip() or str(queue.DRIVE_ROOT or ""))
        stored = load_task_result(root, task_id) or {}
        merged = {**row, **stored}
        if not task_requires_workspace_capture(merged):
            return
        if str(stored.get("artifact_status") or "").strip().lower() in ARTIFACT_TERMINAL_STATUSES:
            return  # an earlier look (or the completion path) already landed the verdict
        finalize_task_artifacts(root, merged)
    except Exception:
        log.warning("Restore-refusal file collection failed for %s", task_id, exc_info=True)


_OWED_REFUSAL_FILE_ENDS: List[Dict[str, Any]] = []


def stash_owed_refusal_file_end(row: Dict[str, Any]) -> None:
    """Hold one settled refusal's row for the next off-Q sweep (a marker settle may run under Q)."""
    if isinstance(row, dict) and str(row.get("id") or "").strip():
        _OWED_REFUSAL_FILE_ENDS.append(row)


def take_owed_refusal_file_ends() -> List[Dict[str, Any]]:
    """Drain the stowed rows for the caller to sweep off Q."""
    owed = list(_OWED_REFUSAL_FILE_ENDS)
    del _OWED_REFUSAL_FILE_ENDS[:]
    return owed


def settle_refusal_file_ends(ends: Optional[List[Dict[str, Any]]]) -> None:
    """Sweep the folder looks a restore refusal owes. Off Q; one row's failure never stops the rest."""
    for row in ends or []:
        collect_refusal_files(row)
