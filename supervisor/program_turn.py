"""Admission of program-initiated turns: check the source, bound contention recovery and record the failing step.

The conversation carrier owns the refusal shown to the person. This reader never starts work, sends a note or
reopens a room. Its only retry is a fresh source check or a rolled-back bind under the same admission basis.
"""
from __future__ import annotations

import logging
import pathlib
import sqlite3
from concurrent.futures import CancelledError
from typing import Any, Callable

from ouroboros.utils import utc_now_iso
from supervisor.state import append_jsonl

log = logging.getLogger(__name__)


def carry_note_binding(meta: dict | None, attempt: int, target: dict, *sources: Any) -> None:
    """Under Q, before replacing this RUNNING row. The pause event, row and reaper copy can learn
    the binding at different times. Only this note's queue attempt may fill a missing or provisional one."""
    if not target.get("admission_author"):
        return
    from supervisor.conversation_lane import conversation_row

    if conversation_row(meta):
        for source in sources:
            _carry_note_task(target, source, attempt)


def _carry_note_task(target: dict, source: Any, attempt: int) -> None:
    from ouroboros.project_admission import returned_basis

    if (isinstance(source, dict) and not source.get("_project_scope_none")
            and source.get("admission_author") == target["admission_author"]):
        target.update(returned_basis(target, {
            "task_id": source.get("id"), "task_attempt": source.get("_attempt", 1),
            "project_id": source.get("project_id"), "chat_id": source.get("chat_id"),
            "_project_admission": source.get("_project_admission"),
        }, attempt))


def recover_note_binding(task: dict, stored: dict, attempt: int, *, physical_attempt: int | None = None) -> None:
    """Reuse the result read at restore, worker death or Resume. Its pause may hold the only binding."""
    from ouroboros.budget_pause import death_returns_to_pause
    from ouroboros.project_admission import returned_basis

    if (not task.get("admission_author") or stored.get("task_id") != task.get("id")
            or type(attempt) is not int or attempt < 1):
        return
    if physical_attempt is None or stored.get("task_attempt") == physical_attempt:
        task.update(returned_basis(task, stored, attempt))
    pause = stored.get("budget_pause")
    if (isinstance(pause, dict) and pause.get("pause_id") and type(pause.get("task_attempt")) is int
            and death_returns_to_pause(pause, attempt)):
        marker = task.get("_budget_pause")
        if isinstance(marker, dict) and marker.get("exact_continuation"):
            locator = marker.get("checkpoint")
            if not isinstance(locator, dict) or locator.get("pause_id") != pause["pause_id"]:
                return
        _carry_note_task(task, stored.get("park_task"), attempt)


def verify_late_turn(root: pathlib.Path, task: dict, report_ref: str, *, admit: bool = False, settling=()) -> None:
    """Verify the actual local note and the source allowance before publishing/taking this turn."""
    from ouroboros.dialogue_provenance import agent_note_text, declared_author
    from ouroboros.extension_late_result import (LateResultUnavailable, _return_source_scopes, preview_return_execution,
                                                return_time_owned)
    from supervisor.message_ingress import accepted_chat_message

    binding, source, scopes = _return_source_scopes(root, task, report_ref, settling=settling)
    row = accepted_chat_message(root, binding["chat_id"], report_ref) or {}
    if (not row.get("late_report_sha256") or agent_note_text(row) != task.get("text")
            or declared_author(row) != (task.get("admission_author") or {}).get("author")):
        raise LateResultUnavailable("the retained letter did not match")
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    if admit:
        if (left := preview_return_execution(root, source, scopes, settling=settling)) is not None:
            task["execution_timeout_sec"] = metadata["execution_timeout_sec"] = left
        elif task.get("execution_timeout_sec") is not None or metadata.get("execution_timeout_sec") is not None:
            raise LateResultUnavailable("source execution window changed")
        return
    bound, meta_bound = task.get("execution_timeout_sec"), metadata.get("execution_timeout_sec")
    if isinstance(bound, bool) or isinstance(meta_bound, bool) or bound != meta_bound:
        raise LateResultUnavailable("the original execution window changed")
    if not return_time_owned(source, scopes, task["id"], report_ref, bound):
        if not scopes or preview_return_execution(root, source, scopes) != bound:
            raise LateResultUnavailable("the original execution window was not reserved for this turn")


def interrupted(error: Exception) -> bool:
    return isinstance(error, CancelledError) or bool(getattr(error, "control_reason", "") or getattr(error, "stopped", False))


def _store_contention(error: Exception) -> bool:
    """A SQLite exception whose path happens to contain 'locked' is insufficient."""
    from ouroboros import store

    return (isinstance(error, store.StoreBusy) and error.reason == "contention"
            and (not isinstance(error.__cause__, sqlite3.Error) or store.busy(error.__cause__, exact=True)))


def program_issue(root: pathlib.Path, task: dict, stage: str, error: Exception, outcome: str) -> None:
    """Only host categories and the turn id. Even a program's label or an exception name can carry private text."""
    from ouroboros import store
    from ouroboros.extension_late_result import LateResultUnavailable, LateResultWaiting, restricted_return
    from ouroboros.project_admission import ProjectAdmissionError

    kinds = (store.StoreBusy, store.StoreMigrating, store.StoreLost, store.StoreRetired, store.StoreError,
             ProjectAdmissionError, LateResultUnavailable, LateResultWaiting, FileNotFoundError, PermissionError,
             TimeoutError, OSError, ValueError, RuntimeError, Exception)
    try:
        rollback = getattr(error, "rollback_confirmed", None)
        phase = getattr(error, "store_phase", None) or getattr(error.__cause__, "store_phase", None)
        append_jsonl(root / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(), "type": "program_turn_admission", "task_id": task["id"],
            "source": "late_result" if restricted_return(task) else "agent_note" if task.get("admission_author") else "act_refused",
            "stage": stage, "outcome": outcome, "error_type": next(k.__name__ for k in kinds if isinstance(error, k)),
            "contention": _store_contention(error),
            "rollback_confirmed": rollback if type(rollback) is bool else None,
            "store_phase": phase if phase in ("acquire", "body", "commit") else None,
        }, lock_timeout_sec=0)
    except Exception:
        log.warning("Could not record program turn admission")


def run_step(root: pathlib.Path, task: dict, stage: str, perform: Callable[[], Any],
             refusal_for: Callable[[dict, str], Any]) -> Any:
    """One immediate probe after contention. Only a read or a proven nonwrite can be repeated."""
    from ouroboros import store
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.installation_stop import installation_panic
    from ouroboros.server_control import panic_termination_requested

    report = (task.get("admission_author") or {}).get("late_report_ref")
    try:
        try:
            return perform()
        except store.StoreBusy as exc:
            reading = stage == "late_result_source"
            rollback = getattr(exc, "rollback_confirmed", None)
            eligible = rollback is not False if reading else stage == "project_bind" and rollback is True
            if not eligible or interrupted(exc) or not _store_contention(exc):
                raise
            with store.acquisition_budget(0):
                if panic_termination_requested() or installation_panic(root) or cancel_pending(root, task["id"], strict=True):
                    raise
                program_issue(root, task, stage, exc, "retry_probe")
                if report and stage != "late_result_source":
                    original, stage = stage, "late_result_source"
                    verify_late_turn(root, task, report)
                    stage = original
                if reading:
                    return perform()
                # The registry writer has its own wait outside the store budget. Borrow its reentrant lock once.
                from ouroboros.projects_registry import _file_write_lock, _registry_path, project_binding_for_task

                with _file_write_lock(_registry_path(root), timeout_sec=0):
                    if project_binding_for_task(root, task["id"], strict=True) is not None:
                        stage = "binding_present"
                        raise  # a rollback of some later transaction cannot authorize repeating a committed bind
                    return perform()
    except Exception as exc:
        if interrupted(exc):
            raise
        refusal = refusal_for(task, stage)
        program_issue(root, task, stage, exc, refusal.code)
        raise refusal from None
