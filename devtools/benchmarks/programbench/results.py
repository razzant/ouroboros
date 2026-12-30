"""From Harbor's trials to official numbers: which trial answers a task, its archive, the report, the gate.

Every launch of a run is a Harbor job of its own, so no trial is ever deleted, moved or resumed. A task is answered
by its newest finished trial, whatever that trial scores. The official ``programbench`` CLI is the only scorer: it
works in ``<run>/official/<instance id>/`` on the archive the trial's own container packed. Harbor's reward is read
for comparison only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pathlib
import shutil
import tarfile
import zlib
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Iterable, Mapping

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.programbench.tasks import GATE_20

LAUNCHES, JOB = "launches", "harbor"
ANSWER = "submission.tar.gz"
TRIAL_ANSWER = pathlib.PurePosixPath("artifacts/logs/artifacts") / ANSWER
ORIGIN = "answer.json"  # beside the official CLI's files: which trial this archive came from
REPORT_SCHEMA = "ouroboros.benchmark.programbench.report.v1"
PAIR_CONDITIONS = ("model", "effort", "task_budget_usd", "cpus", "memory_mb", "eval_cpus", "pins")
FINISHED, INTERRUPTED, NOT_STARTED = "finished", "interrupted", "agent_not_started"
# What Harbor's own verifier may differ by before the report lists the task (METHODOLOGY "Two scores").
DIAGNOSTIC_TOLERANCE = 0.05
# Published fractions are rounded to 14 decimal places. Accept the same fraction in either representation.
SCORE_TOLERANCE = 1e-14


class ResultsError(RuntimeError):
    """The run folder cannot say which answer belongs to a task."""


@dataclass(frozen=True)
class Trial:
    launch: str
    folder: pathlib.Path
    state: str
    result: Mapping[str, Any]
    job_number: int = 0

    @property
    def name(self) -> str:
        return f"{self.launch}/{self.folder.name}"

    @property
    def exception(self) -> str:
        return _exception(self.result, self.folder)

    @cached_property
    def cost(self) -> dict[str, Any]:
        """Keep the product's root-tree subtotal and its coverage together. An estimate can have no Harbor bill."""
        agent = (self.result.get("agent_info") or {}).get("name")
        if not self.result:
            agent = (_object(self.folder / "config.json").get("agent") or {}).get("name")
        if agent == "oracle":
            return {"cost_usd": 0.0, "has_unpriced": False, "cost_final": True}
        money = _object(self.folder / "agent" / "ouroboros-task-result.json").get("cost_presentation") or {}
        if money.get("scope") == "root_tree":
            return {"cost_usd": _number(money.get("tracked_amount")), "has_unpriced": money.get("has_unpriced"),
                    "cost_final": money.get("tracked_final") is True and not money.get("accounting_open")
                    and not money.get("has_unpriced")}
        spent = self.result.get("agent_result") or {}
        cost = _number(spent.get("cost_usd"))
        trajectory = self.folder / "agent" / "mini-swe-agent.trajectory.json"
        if agent == "mini-swe-agent" or trajectory.is_file():
            return _mini_cost(_object(trajectory), cost)
        # A harness's token estimate (including LiteLLM's) is not a provider receipt.
        return {"cost_usd": cost or None, "has_unpriced": not cost, "cost_final": False}

    @property
    def runtime(self) -> dict[str, Any]:
        """How Ouroboros itself says the task ended; empty for another harness."""
        summary = _summary(self.result, self.folder / "agent")
        return {key: summary[key] for key in ("status", "reason_code", "infra_failed", "truncated", "degraded_reason")
                if summary.get(key)}


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _object(path: pathlib.Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _mini_cost(trajectory: Mapping[str, Any], harbor_cost: float | None) -> dict[str, Any]:
    """Mini 2.4.7 records an unpriced call as zero. Check its message prices against its call count."""
    stats = (trajectory.get("info") or {}).get("model_stats") or {}
    prices = []
    for message in trajectory.get("messages") or ():
        extra = message.get("extra") or {}
        if "cost" in extra:
            prices.append(_number(extra["cost"]) or 0.0)
    subtotal = _number(stats.get("instance_cost")) or harbor_cost or math.fsum(prices) or None
    covered = bool(prices) and len(prices) == stats.get("api_calls") and all(p > 0 for p in prices)
    return {"cost_usd": subtotal, "has_unpriced": not covered, "cost_final": False}


def _summary(result: Mapping[str, Any], logs: pathlib.Path) -> Mapping[str, Any]:
    metadata = (result.get("agent_result") or {}).get("metadata") or {}
    return metadata.get("summary") or _object(logs / "ouroboros-run-summary.json")


def _exception(result: Mapping[str, Any], folder: pathlib.Path) -> str:
    """Harbor 0.32 records the first exception immediately and publishes its type in result.json at the end.

    The deadline belongs to Harbor. If the job dies before publication, only the terminal exception class
    of Harbor's own traceback proves that the deadline ended the solve. Ignore nested exceptions and messages.
    """
    if result:
        return (result.get("exception_info") or {}).get("exception_type") or ""
    try:
        trace = (folder / "exception.txt").read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    terminal = trace.rstrip().rpartition("\n")[2].partition(":")[0]
    return "AgentTimeoutError" if terminal == "harbor.trial.errors.AgentTimeoutError" else ""


def _state(result: Mapping[str, Any], logs: pathlib.Path) -> str:
    """Harbor times network setup as execution, and starts verification only after log and archive collection.

    On an error within that interval use the harness's own records to distinguish a failed setup, an interrupted
    solve and a finished answer. A time-limited solve still counts, as does a model failure after submission.
    """
    exception = _exception(result, logs.parent)
    if exception == "AgentTimeoutError":
        return FINISHED
    # Harbor writes result.json only after the diagnostic. A hard stop can leave just the harness logs.
    # The archive alone proves nothing, as Harbor also collects it from failed and interrupted solves.
    if not result or exception == "CancelledError":
        if (result.get("verifier") or {}).get("started_at"):
            return FINISHED
        summary = _summary(result, logs)
        if summary.get("status") in ("completed", "failed") and not summary.get("captured_after_cancellation"):
            return FINISHED
        mini = _object(logs / "mini-swe-agent.trajectory.json").get("info") or {}
        return FINISHED if mini.get("exit_status") else INTERRUPTED
    if not (result.get("agent_execution") or {}).get("started_at") or exception == "HealthcheckError":
        return NOT_STARTED
    if not exception or (result.get("agent_info") or {}).get("name") == "oracle":
        return FINISHED
    context = result.get("agent_result") or {}
    metadata = context.get("metadata") or {}
    summary = _summary(result, logs)
    began = (summary.get("task_id") or (metadata.get("task_receipt") or {}).get("available")
             or context.get("n_input_tokens") or context.get("n_output_tokens") or context.get("cost_usd")
             or (logs / "ouroboros-current-task-id.txt").is_file() or (logs / "mini-swe-agent.txt").is_file()
             or (logs / "mini-swe-agent.trajectory.json").is_file())
    return FINISHED if began else NOT_STARTED


def read_trials(run: pathlib.Path, folder_of: Mapping[str, str]) -> dict[str, list[Trial]]:
    """``{instance id: its trials, oldest first}`` over all launches; ``folder_of`` names each task's folder."""
    trials: dict[str, list[Trial]] = {instance_id: [] for instance_id in folder_of}
    owner = {folder: instance_id for instance_id, folder in folder_of.items()}
    for job in (run / LAUNCHES).glob(f"*/{JOB}"):
        launch = job.parent
        number = _object(launch / "run_manifest.json").get("extra", {}).get("job_number", 0)
        for config in job.glob("*/config.json"):
            folder = config.parent
            task = pathlib.PurePath(str((_object(config).get("task") or {}).get("path") or "")).name
            if task not in owner:
                raise ResultsError(f"{config} is unreadable or belongs to no task of this run")
            result = _object(folder / "result.json")
            trials[owner[task]].append(Trial(launch.name, folder, _state(result, folder / "agent"), result, number))
    for attempts in trials.values():
        attempts.sort(key=lambda t: t.job_number)
    return trials


def answering(trials: Iterable[Trial]) -> Trial | None:
    """One job runs at a time, with at most one trial of a task. The launch lock orders retries, even after a crash."""
    finished = [trial for trial in trials if trial.state == FINISHED]
    if len(finished) > 1:
        numbers = {trial.job_number for trial in finished}
        if len(numbers) != len(finished):
            raise ResultsError("cannot order finished attempts: " + ", ".join(t.name for t in finished))
    return max(finished, key=lambda trial: trial.job_number, default=None)


def archive_problem(path: pathlib.Path) -> str:
    """Why the archive cannot be graded; read to its end, so a truncated one is not taken for an answer."""
    if not path.is_file():
        return "no_archive"
    try:
        with gzip.open(path) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for _member in archive:
                    pass
            # tar stops at the end marker. The gzip checksum and size are after it.
            while stream.read(1 << 20):
                pass
    except (OSError, EOFError, tarfile.TarError, zlib.error):
        return "unreadable_archive"
    return ""


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def place_answer(trial: Trial, home: pathlib.Path, superseded: pathlib.Path) -> tuple[str, str]:
    """Put a trial's archive where the official CLI looks; returns ``(sha256, problem)``.

    The CLI skips a task it has judged, going by file names alone. So the folder changes hands as a whole: an
    earlier trial's archive leaves for ``superseded`` together with its verdict, before the new one arrives."""
    if home.exists():
        placed = _object(home / ORIGIN)
        if not placed.get("trial"):
            raise ResultsError(f"{home} holds files of unknown origin")
        if placed["trial"] == trial.name:
            if file_sha256(home / ANSWER) != placed["sha256"]:
                raise ResultsError(f"{home / ANSWER} is not the archive that {trial.name} left")
            return placed["sha256"], ""
        away = superseded / home.name / placed["trial"].replace("/", "__")
        away.parent.mkdir(parents=True, exist_ok=True)
        os.replace(home, away)
    source = trial.folder / TRIAL_ANSWER
    if problem := archive_problem(source):
        return "", problem
    digest = file_sha256(source)
    staged = home.with_name(f".{home.name}.partial")
    shutil.rmtree(staged, ignore_errors=True)
    staged.mkdir(parents=True)
    shutil.copyfile(source, staged / ANSWER)
    write_json(staged / ORIGIN, {"trial": trial.name, "sha256": digest})
    os.replace(staged, home)
    return digest, ""


def task_rows(trials: Mapping[str, list[Trial]], placed: Mapping[str, tuple[str, str]],
              official: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """One row per assigned task, answered or not."""
    rows = {}
    for instance_id, attempts in trials.items():
        answer = answering(attempts)
        shown = answer or (attempts[-1] if attempts else None)
        digest, problem = placed.get(instance_id, ("", shown.state if shown else "not_attempted"))
        verdict = official.get(instance_id) if digest else None
        rewards = (answer.result.get("verifier_result") or {}).get("rewards") if answer else None
        rows[instance_id] = {
            "state": "evaluated" if verdict else "not_evaluated" if digest else "no_answer",
            "problem": problem,
            "score": verdict["score"] if verdict else None,
            **{key: verdict[key] if verdict else None for key in ("passed", "tests", "error_code", "branch_errors")},
            "harbor_reward": _number((rewards or {}).get("reward")),
            "trial": shown.name if shown else "",
            "recovered_without_harbor_result": bool(answer and not answer.result),
            "exception": shown.exception if shown else "",
            "runtime": shown.runtime if shown else {},
            **(shown.cost if shown else {"cost_usd": None, "has_unpriced": None, "cost_final": False}),
            "answer_sha256": digest,
            "task_checksum": shown.result.get("task_checksum") if shown else None,
            # More than one finished trial means somebody asked for a repeat after seeing the first.
            "earlier_answers": [trial.name for trial in attempts if trial.state == FINISHED and trial is not answer],
            "interrupted": sum(trial.state == INTERRUPTED for trial in attempts),
        }
    return rows


def build_report(rows: Mapping[str, Mapping[str, Any]], headline: Mapping[str, Any], *, about: Mapping[str, Any],
                 benchmark_size: int, costs: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The leaderboard's three numbers over the whole assignment, with what stands behind them.

    A task without an official verdict counts as zero and makes the report incomplete: a lower bound.
    ``costs`` is what every trial of the run cost, repeated and interrupted ones included."""
    unscored = [iid for iid, row in rows.items() if row["state"] != "evaluated"]
    compared = {iid: row["harbor_reward"] - row["score"] for iid, row in rows.items()
                if row["score"] is not None and row["harbor_reward"] is not None}
    spent = list(costs)
    amounts = [row["cost_usd"] for row in spent if row["cost_usd"] is not None]
    unknown = sum(bool(row["has_unpriced"]) or row["cost_usd"] is None for row in spent)
    return {
        "schema": REPORT_SCHEMA, **about,
        "assigned": len(rows), "evaluated": len(rows) - len(unscored), "complete": not unscored, "unscored": unscored,
        "resolved_pct": headline["resolved_pct"], "near_resolved_pct": headline["near_resolved_pct"],
        "mean_score": headline["mean_score"],
        "leaderboard_scale": not unscored and len(rows) == benchmark_size,
        "repeated": [iid for iid, row in rows.items() if row["earlier_answers"]],
        "trial_errors": [iid for iid, row in rows.items() if row["runtime"].get("infra_failed") or row["exception"]],
        "harbor_diagnostic": {
            "compared": len(compared),
            "mean_difference": round(sum(compared.values()) / len(compared), 4) if compared else None,
            "differs": {iid: round(delta, 4) for iid, delta in sorted(compared.items())
                        if abs(delta) > DIAGNOSTIC_TOLERANCE},
        },
        "trials": len(spent), "cost_usd": round(sum(amounts), 10) if amounts else None,
        "trials_without_known_cost": unknown,
        "cost_final": bool(spent) and not unknown and all(row["cost_final"] for row in spent),
        "tasks": dict(rows),
    }


def summary(report: Mapping[str, Any]) -> str:
    """The report as a person reads it."""
    amount = report["cost_usd"]
    cost = f"${amount:.8g}" if amount is not None else "unknown"
    if amount is not None and not report["cost_final"]:
        cost += " (not final)"
    lines = [
        f"{report['harness']} / {report['model'] or 'no model'}: the official CLI judged {report['evaluated']} of "
        f"{report['assigned']} assigned tasks",
        f"  resolved {report['resolved_pct']:.1f}%   almost resolved {report['near_resolved_pct']:.1f}%   "
        f"average pass rate {100 * report['mean_score']:.1f}%   tracked cost {cost}",
    ]
    if report["trials_without_known_cost"]:
        lines.append(f"  cost incomplete for {report['trials_without_known_cost']} trial(s)")
    for name in ("paired", "codex"):
        if comparison := report.get(name):
            lines.append(f"  {name} ({comparison['tasks']} tasks): {comparison['mean']:.4f} against "
                         f"{comparison['reference_mean']:.4f}, difference {comparison['difference']:+.4f}")
            if different := comparison["unequal_conditions"]:
                lines.append(f"  conditions differ: {different}")
    if "gate_passed" in report:
        lines.append("  gate-20: " + ("PASS" if report["gate_passed"] else "FAIL"))
    elif "paired" in report:
        lines.append("  no gate-20 decision: see METHODOLOGY.md for the required tasks, pair and Codex baseline")
    if not report["complete"]:
        lines.append(f"  INCOMPLETE, a lower bound: {len(report['unscored'])} tasks without a verdict count as zero")
    if not report["leaderboard_scale"]:
        lines.append("  not on the leaderboard's scale: that one is all 200 tasks")
    if report["repeated"]:
        lines.append(f"  answered more than once, the last answer counts: {', '.join(report['repeated'])}")
    if report["trial_errors"]:
        lines.append(f"  trials with errors: {', '.join(report['trial_errors'])}")
    for iid, row in report["tasks"].items():
        official = f"{row['score']:.3f}" if row["score"] is not None else row["problem"] or row["state"]
        harbor = f"{row['harbor_reward']:.3f}" if row["harbor_reward"] is not None else "-"
        note = " ".join(filter(None, [row["error_code"], row["exception"], row["runtime"].get("reason_code")]))
        lines.append(f"  {iid:<48} official {official:<20} Harbor {harbor:<6} {note}".rstrip())
    return "\n".join(lines)


def read_reference(path: pathlib.Path, ids: Iterable[str]) -> tuple[dict[str, float], dict[str, Any]]:
    """Per-task scores of another run's report, or of a leaderboard entry's ``_stats/score.json``.

    The second value is that report itself; a leaderboard entry says nothing about its conditions."""
    if not (document := _object(path)):
        raise ResultsError(f"{path} is no report and no leaderboard score file")
    if document.get("schema") == REPORT_SCHEMA:
        if not document.get("complete"):
            raise ResultsError("the reference report is incomplete")
        rows = document["tasks"]
        scores = {iid: row["score"] for iid, row in rows.items()}
        made_with = document
    else:
        # An entry gives a number per task or a map of per-test booleans.
        scores, made_with = {}, {}
        for iid, value in document.items():
            if isinstance(value, dict) and all(isinstance(passed, bool) for passed in value.values()):
                value = sum(value.values()) / len(value) if value else 0.0
            scores[iid] = value
    if not set(ids).intersection(scores):
        raise ResultsError(f"{path} has no task in common with this run")
    if any(_number(value) is None or not 0 <= value <= 1 for value in scores.values()):
        raise ResultsError(f"{path} contains an invalid task score")
    return scores, made_with


def paired_gate(report: Mapping[str, Any], reference: Mapping[str, float],
                made_with: Mapping[str, Any], *, shared_only: bool = False) -> dict[str, Any]:
    """Our mean against the reference's on exactly the report's tasks. A task the reference lacks counts as its zero,
    as on the leaderboard. The Codex baseline uses only the shared tasks."""
    if not report["complete"]:
        raise ResultsError("the gate needs an official verdict for every assigned task")
    pairs = {iid: (float(row["score"]), float(reference.get(iid, 0.0))) for iid, row in report["tasks"].items()
             if not shared_only or iid in reference}
    ours, theirs = (math.fsum(column) / len(pairs) for column in zip(*pairs.values()))

    def difference(a: float, b: float) -> float:
        return 0.0 if abs(a - b) <= SCORE_TOLERANCE else a - b

    unequal = [key for key in PAIR_CONDITIONS if report.get(key) != made_with.get(key)]
    if made_with and not report.get("effort") and "effort" not in unequal:
        unequal.append("effort")
    theirs_by_id = made_with.get("tasks", {})
    unequal += [f"task files of {iid}" for iid, row in report["tasks"].items()
                if iid in theirs_by_id and (not row["task_checksum"] or row["task_checksum"] != theirs_by_id[iid]["task_checksum"])]
    return {
        "harness": made_with.get("harness", "leaderboard"),
        "tasks": len(pairs), "mean": round(ours, 4), "reference_mean": round(theirs, 4),
        "difference": round(difference(ours, theirs), 4), "passed": difference(ours, theirs) >= 0,
        "better": sum(difference(a, b) > 0 for a, b in pairs.values()),
        "worse": sum(difference(a, b) < 0 for a, b in pairs.values()),
        "reference_missing": sorted(set(report["tasks"]) - set(reference)),
        "unequal_conditions": unequal if made_with else "unknown: a leaderboard entry does not state them",
        "pairs": {iid: {"score": round(a, 4), "reference": round(b, 4)} for iid, (a, b) in pairs.items()},
    }


def is_gate_pair(report: Mapping[str, Any]) -> bool:
    """Only the fixed twenty can decide a gate. The original leaderboard comparison has no run settings.

    With a control run instead, every task must have an answer under the same conditions in mini-SWE-agent.
    """
    if report["harness"] != "ouroboros" or set(report["tasks"]) != set(GATE_20):
        return False
    pair = report["paired"]
    return pair["harness"] == "leaderboard" or (
        pair["harness"] == "mini-swe-agent" and not pair["unequal_conditions"] and not pair["reference_missing"])
