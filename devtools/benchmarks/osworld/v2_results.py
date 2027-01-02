"""The official OSWorld 2.1 result tree read into one row per REQUESTED task.

The official readers average only folders that hold a ``result.txt``: a run that times out leaves their denominator.
``show_result.py`` also indexes the application domains of version 1 and stops with ``KeyError`` on a version 2 tree.
The files are the official ones; only the counting is ours."""

from __future__ import annotations

import collections
import json
import math
import pathlib
import shutil
from typing import Any, Iterable

from devtools.benchmarks.common.result_index import task_result_row

BENCHMARK = "osworld_v2"
# Failures around an agent, which an operator may name for another attempt. Everything else (time, money or rounds used up, no
# answer, a context that overflowed, an installation it damaged) is the agent's own result: a second attempt would be a gift.
RETRYABLE_ERRORS = frozenset({
    "unexpected", "user_simulator",  # the official runner: a VM, a setup or an evaluation that failed; the task's user
    "ssh", "guest", "server_start", "server_profile", "server_unreachable", "task_submit", "task_read", "pause",
    "provider_outage", "provider_unavailable", "provider_failure", "model_mismatch", "unpriced", "accounting_unavailable",
    # official Codex, by its own names
    "configuration", "codex_health", "codex_setup", "mcp_verify", "config_verify", "codex_ask", "incomplete_stream",
    "authentication_error", "rate_limit", "request_timeout", "codex_error"})


def task_folder(result_dir: pathlib.Path, label: str, task: str) -> pathlib.Path:
    """Where the official runner keeps one task (``run_multienv_codex._task_dir``)."""
    return result_dir / "pyautogui" / "screenshot" / label / "tasks" / task


def _document(path: pathlib.Path) -> Any:
    """A record, or ``None`` when it is absent or unfinished. One that cannot be read right now stops the launch: taken
    for absent, it would move an attempt aside."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def _failure(folder: pathlib.Path) -> dict[str, Any] | None:
    """An error file is a terminal decision. Only an absent file can mean an interruption."""
    try:
        error = json.loads((folder / "error.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError:
        error = None
    return error if isinstance(error, dict) and error.get("error_kind") else {"error_kind": "unreadable_error"}


def _score(folder: pathlib.Path) -> float | None:
    """The official score as written; ``None`` when none was. The runner opens result.txt before writing the number, so
    a stop in that gap leaves an empty file. Evaluators add weights without rounding: a full score can read 1.0000000000000002."""
    try:
        value = float((folder / "result.txt").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):  # as in ``_document``
        return None
    return value if math.isfinite(value) else None


def task_row(folder: pathlib.Path, task: str) -> dict[str, Any]:
    """One task's ledger row. A written score stands even when the runner failed later, while closing the VM.

    ``official_eval_status`` says ``not_run`` only of a task nobody started: an attempt without a score may have been
    evaluated in between, or have failed inside its evaluation."""
    error = _failure(folder) or {}
    details: dict[str, Any] = {
        "score": None, "checkpoints": _document(folder / "checkpoint_results.json") or [],
        "episodes": [_document(path) for path in sorted(folder.glob("ouroboros/*/run.json"))]}
    status, reason, evaluated = ("not_run", "interrupted", "unreported") if folder.is_dir() else ("not_run", "", "not_run")
    if (score := _score(folder)) is not None:
        details["score"] = score
        status, reason, evaluated = "scored", "", "evaluated"
    elif error:
        status, reason = "error", str(error.get("error_kind") or "unexpected")
    elif (folder / "result.txt").exists():
        status, reason = "error", "incomplete_score"
    runtime = [_document(path) for path in sorted(folder.glob("ouroboros/*/task.json"))]
    return task_result_row(
        benchmark=BENCHMARK, instance_id=task, status=status, reason_code=reason, official_eval_status=evaluated,
        error=str(error.get("message") or ""), runtime_result=runtime[-1] if runtime else None,
        output_paths={"task": str(folder)}, details=details)


def summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The headline divides by every requested task; an error or a missing task is a zero and is also counted."""
    rows = list(rows)
    scores = [row["details"]["score"] for row in rows if row["status"] == "scored"]
    return {
        "requested": len(rows), "scored": len(scores),
        "errors": dict(sorted(collections.Counter(row["reason_code"] for row in rows if row["status"] == "error").items())),
        "not_run": sum(row["status"] == "not_run" for row in rows),
        "mean_score_over_requested": round(sum(scores) / len(rows), 6) if rows else None,
        "mean_score_over_scored_only": round(sum(scores) / len(scores), 6) if scores else None,
        "full_scores": sum(score > 1 - 1e-9 for score in scores),
    }


def set_aside(result_dir: pathlib.Path, label: str, tasks: Iterable[str], retry: frozenset[str],
              archive: pathlib.Path) -> list[str]:
    """Move attempts that must run again out of the official tree, whole; returns their tasks.

    The official runner deletes a folder that holds neither a score nor an error. Such an interrupted attempt, and an
    error whose kind the operator named, are kept in ``archive`` instead. A scored task never runs twice."""
    moved = []
    for task in tasks:
        folder = task_folder(result_dir, label, task)
        if not folder.is_dir() or _score(folder) is not None:
            continue
        error = _failure(folder)
        if error is None or str(error.get("error_kind")) in retry:
            archive.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(archive / task))
            moved.append(task)
    return moved
