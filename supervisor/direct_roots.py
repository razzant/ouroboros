"""The retired direct-roots fragment: the boot fold of a previous generation's file, nothing else.

Direct turns once lived only in the server process's actor registry, so the main
loop published ``state/direct_roots.json`` beside the queue snapshot by trying each
actor's lock. Every focus now owns a RUNNING row (the conversation lane's carriers
and the two inline executors alike), so the queue snapshot is the one roster and
nothing writes or reads this fragment any more. Queue init still takes a RESIDUAL
file over — a previous generation of the body may have left live rows in it — so
snapshot restore learns which direct roots the stop caught, including the durable
ones of an ended process that the roster never listed, and removes the bytes it took
once what it decided is on disk: a stale process's turns never outlive a decided start,
while a fragment init could not read, a stop, a failed write or an unread turn keeps it
for the next boot (#5136). An older body's publisher recreates the file on its first
tick after a rollback.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any, Dict

from ouroboros.task_carrier import execution_kind, execution_owner
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

FRAGMENT_NAME = pathlib.Path("state") / "direct_roots.json"


def _fragment_path(drive_root: Any) -> pathlib.Path:
    return pathlib.Path(drive_root) / FRAGMENT_NAME


def take_direct_roots(drive_root: Any) -> Dict[str, Any]:
    """Hand the PREVIOUS process's rows over; the fragment stays until a restore decides (``release_direct_roots``).

    Queue init is the moment the roster stops describing anything live; snapshot
    restore learns from this handover which direct roots the stop caught.  An
    ``incomplete`` roster skipped a turn that was mid-admission: the rows it DOES
    list are real and are handed over, the skipped turn keeps the projection it
    has today, and the flag rides along so the restore record discloses that gap.
    ``read`` carries the bytes taken over, the only ones a release removes: a
    fragment init could not read hands nothing over and stays. Never raises.
    """
    try:
        read = _fragment_path(drive_root).read_bytes()
    except OSError as exc:
        if not isinstance(exc, FileNotFoundError):
            log.warning("direct roots fragment unreadable at queue init; kept for a later boot", exc_info=True)
        return {"task_ids": [], "incomplete": False}
    try:
        payload = json.loads(read.decode("utf-8"))
    except ValueError:
        log.warning("direct roots fragment is no JSON object; it hands nothing over", exc_info=True)
        payload = None
    payload = payload if isinstance(payload, dict) else {}
    rows = payload.get("roots")
    task_ids = [] if not isinstance(rows, list) else [
        str(row.get("task_id") or "")
        for row in rows
        if isinstance(row, dict) and str(row.get("task_id") or "")
    ]
    return {"task_ids": task_ids, "incomplete": bool(payload.get("incomplete")), "read": read}


def release_direct_roots(drive_root: Any, read: bytes | None) -> None:
    """Remove the fragment a decided restore was handed over beside, only as it was ``read``. Never raises."""
    path = _fragment_path(drive_root)
    try:
        if read is not None and path.read_bytes() == read:
            path.unlink()
    except OSError:
        log.debug("direct roots fragment removal failed", exc_info=True)


def owner_process_ended(drive_root: Any, result: Dict[str, Any]) -> bool:
    """Whether a durable direct row's own server process has positively ended.

    An inline turn runs only inside the server process that holds the data root's
    admission until it exits (``server_entrypoint.admit_data_root``), and its
    execution owner names that process generation (``execution_owner_record``); a
    lane carrier adopts the same generation id, so its row reads alike. While
    THIS process holds the admission, a bound direct owner stamped by another
    generation names a turn whose process is gone. Nothing weaker is this fact:
    absence from the roster or registry, row age, a worker boot, or an in-process
    supervisor revival (the same generation, so the same stamp). An unstamped
    legacy row, an owner bound elsewhere and any positive live observation stay unknown.
    """
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.server_entrypoint import admission_held
    from ouroboros.task_status import task_execution_observation

    owner = result.get("execution_owner") if isinstance(result.get("execution_owner"), dict) else {}
    stamp = str(owner.get("process") or "")
    if not stamp or stamp == current_custody_session_id() or not admission_held(pathlib.Path(drive_root)):
        return False
    observed = task_execution_observation(drive_root, result)
    return (observed["kind"], observed["state"], observed["reason"]) == ("direct", "unknown", "live_execution_unobserved")


def stopped_direct_wait_hold(result: dict) -> dict:
    """A stopped warm direct wait can become scheduled before its queue write. Keep its exact existing stop."""
    from supervisor.events_budget import HOLD_OWNER_RESTART, HOLD_PANIC
    from supervisor.restart_retention import HOLD_SAVED_SLEEP_RECOVERY

    wait, hold, pause = (result[key] if isinstance(result.get(key), dict) else {}
                         for key in ("owner_wait", "resource_limit", "budget_pause"))
    if (result.get("status") == "scheduled" and execution_kind(result) == "direct"
            and hold.get("status") == "budget_hold" and hold.get("root_task_id") == result.get("task_id")
            and hold.get("reason") in {HOLD_SAVED_SLEEP_RECOVERY, HOLD_OWNER_RESTART, HOLD_PANIC}
            and wait.get("reason") in {"sleep", "owner_pause"} and wait.get("source_ref") and wait.get("wait_id")
            and wait.get("task_attempt") == (result.get("task_attempt") or 1)
            and (wait.get("state") == "waiting" or (wait.get("state") == "retained"
                and pause.get("state") == "paused" and pause.get("source_ref")
                and pause.get("task_attempt") == wait["task_attempt"]
                and pause.get("retained_owner_wait_id") == wait["wait_id"]))):
        return {key: value for key, value in hold.items()
                if key in {"reason", "release", "by", "held_at", "detail", "root_task_id"}}
    return {}


def caught_restore_rows(root: pathlib.Path, task_ids, transaction: dict, *, owner_restart: bool, undecided) -> tuple:
    """Supply the queue restore with old direct turns and the warm waits already observed for this attempt.

    Only the classified wait travels with this pass (not its decoded cognition or a new right to Resume).
    Missing/stale waits take the ordinary interrupted path; unreadable records keep the original handover.
    """
    from ouroboros.budget_pause import budget_pause_row
    from ouroboros.owner_wait import saved_sleep_checkpoint
    from ouroboros.project_admission import carried_basis
    from ouroboros.task_results import load_task_result
    from supervisor.restart_retention import RETAIN_OWNER_PAUSE, RETAIN_SLEEP, owner_pause_park

    direct_pauses, interrupted, handoffs, warm_waits = [], [], [], {}
    tx_id = str(transaction.get("transaction_id") or "")
    tx_task_ids = {str(tid) for tid in (transaction.get("task_ids") or [])}
    for task_id in (str(tid) for tid in task_ids if tid):
        try:
            stored = load_task_result(root, task_id, strict=True) or {}
            pause = budget_pause_row(root, task_id)
            wait = stored.get("owner_wait") if isinstance(stored.get("owner_wait"), dict) else {}
            attempt = int(stored.get("task_attempt") or pause.get("task_attempt") or wait.get("task_attempt") or 1)
            waiting = not pause and wait.get("state") == "waiting" and bool(wait.get("source_ref"))
            saved_wait = waiting and wait.get("reason") in {"owner", "review", "sleep"}
            handoff = (saved_wait and int(wait.get("task_attempt") or 0) == attempt and tx_id
                       and task_id in tx_task_ids and not (owner_restart and wait.get("reason") == "sleep"))
            warm = ""
            if waiting and wait.get("reason") == "owner_pause" and owner_pause_park(root, task_id, attempt, stored=stored):
                pause, warm = wait, RETAIN_OWNER_PAUSE
            elif saved_wait and not handoff and wait.get("reason") == "sleep":
                if saved_sleep := saved_sleep_checkpoint(root, task_id, attempt)[0]:
                    pause, warm = saved_sleep, RETAIN_SLEEP
        except Exception:
            log.warning("Caught direct turn %s left for the next boot: unreadable records", task_id, exc_info=True)
            if undecided is not None:
                undecided.add(task_id)
            continue
        direct = execution_kind(stored) == "direct"
        retained_direct = (not execution_owner(stored).get("kind") and wait.get("is_direct_chat") is True
                           and wait.get("wait_id") and pause.get("retained_owner_wait_id") == wait["wait_id"])
        saved_pause = bool(warm or (pause.get("source_ref") and (direct or retained_direct or pause.get("is_direct_chat"))))
        if not stored or not (saved_pause or saved_wait or direct):
            continue
        record = {"id": task_id, "type": "task", "chat_id": stored.get("chat_id"), "_is_direct_chat": True,
                  "root_task_id": task_id, "depth": 0, **(stored.get("park_task") or pause.get("park_task") or {}),
                  **carried_basis(stored), "_attempt": attempt}
        if hold := stopped_direct_wait_hold(stored):
            record["_budget_pause_hold"] = hold
        for key in ("origin_message_ref", "origin_message_text", "metadata", "project_id", "tool_profile", "detached_at",
                    "detached_by", "task_contract", "title", "suggested_name", "text", "budget_drive_root"):
            if stored.get(key) not in (None, ""):
                record[key] = stored[key]
        if handoff:
            record["_owner_wait_resume"] = {**wait, "restart_transaction_id": tx_id}
            handoffs.append(record)
        else:
            (direct_pauses if saved_pause else interrupted).append({"task": record, "attempt": attempt})
            if warm:
                warm_waits[root, task_id, attempt] = warm
    return direct_pauses, interrupted, handoffs, warm_waits


def adopt_orphaned_direct_results(drive_root: Any, taken: Dict[str, Any]) -> Dict[str, Any]:
    """Add the direct turns a crash left durable but unlisted to the roster's handover.

    The roster is a projection: a machine that died mid-turn may never have
    rewritten it, so it can miss a turn whose durable result still says
    ``running``. Queue init adds every such row whose own process positively
    ended (``owner_process_ended``) to the ids the roster handed over, and
    snapshot restore treats it as any direct root the stop caught: saved work
    and pauses wait for Resume, the rest is fenced for the one cancellation
    custody, which keeps an answer the host already holds. The roster's ids stay
    first and untouched; a failed read adds nothing, leaving every row exactly
    as unknown as it was. A warm wait a failed publication left at ``scheduled``
    is discoverable by its existing stop and the same ended-process proof. Never raises.
    """
    from ouroboros.store_hot_facts import stopped_warm_wait_candidates
    from ouroboros.task_results import STATUS_RUNNING, list_task_results

    handed_over = [str(task_id) for task_id in taken.get("task_ids") or [] if str(task_id)]
    known, adopted = set(handed_over), []
    try:
        for row in list_task_results(drive_root, statuses=[STATUS_RUNNING]):
            task_id = str(row.get("task_id") or "")
            if task_id and task_id not in known and owner_process_ended(drive_root, row):
                known.add(task_id)
                adopted.append(task_id)
    except Exception:
        log.debug("direct-result adoption sweep failed", exc_info=True)
    try:
        for row in stopped_warm_wait_candidates(drive_root):
            task_id = row["task_id"]
            if task_id not in known and stopped_direct_wait_hold(row) and owner_process_ended(drive_root, row):
                known.add(task_id)
                adopted.append(task_id)
    except Exception:
        log.debug("stopped direct wait adoption unreadable", exc_info=True)
    if adopted:
        try:
            append_jsonl(
                pathlib.Path(drive_root) / "logs" / "supervisor.jsonl",
                {"ts": utc_now_iso(), "type": "direct_roots_adopted_orphans",
                 "task_ids": adopted},
            )
        except Exception:
            log.debug("direct-result adoption event append failed", exc_info=True)
    return {**taken, "task_ids": handed_over + adopted, "incomplete": bool(taken.get("incomplete"))}
