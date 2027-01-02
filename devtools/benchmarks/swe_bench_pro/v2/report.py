"""Both numbers of one run, over every task the run was asked to solve.

Harbor keeps a folder per trial. A ``solve`` job holds the agent's attempts and the verdicts given in the
agent's own sandbox; a ``regrade`` job holds the verdicts on the same patches in clean images, which make
the number V2 reports. Every launch starts jobs of its own for what is missing, and none is ever resumed,
moved or deleted: the last finished attempt at a task counts. There is no second ledger: every status below
is read from those folders and from the task list in ``run_configuration.json``.

``python -m devtools.benchmarks.swe_bench_pro.v2.report <run root>`` prints a run's present state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.result_index import task_result_row, write_result_index

BENCHMARK = "swe_bench_pro_v2"
JOBS, SOLVE, REGRADE = "jobs", "solve", "regrade"
CAPTURE = "capture.json"  # beside model.patch: what our own agent says about its attempt
USAGE = ("cost_usd", "provisional_cost_usd", "n_input_tokens", "n_cache_tokens", "n_output_tokens")
# A conversation that outgrew the model's window, as Codex, OpenAI's error code and Harbor's own table of errors say it.
_WINDOW_IS_FULL = re.compile(r"context[ _](window|length)|prompt is too long|input token count exceeds", re.I)


def read_object(path: pathlib.Path) -> dict[str, Any]:
    """The JSON object in a file, or ``{}`` where there is none that can be read."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class Trial:
    folder: pathlib.Path
    result: Mapping[str, Any]  # Harbor's result.json; empty while the trial has not finished

    @property
    def done(self) -> bool:
        """A trial that was stopped with its job is not: Harbor files it as cancelled. Where the agent had failed
        before, Harbor keeps that error: the answer stands and only the first verdict is missing."""
        return bool(self.result) and (self.result.get("exception_info") or {}).get("exception_type") != "CancelledError"

    @property
    def instance_id(self) -> str:
        return str(self.result.get("task_name") or "").rsplit("/", 1)[-1]

    @property
    def job(self) -> str:
        return self.folder.parent.name

    @property
    def replayed_job(self) -> str:
        """Of a regrade: the solving job whose patch it applied."""
        agent = (self.result.get("config") or {}).get("agent") or {}
        return pathlib.PurePath((agent.get("kwargs") or {}).get("source_job") or "").name

    @property
    def reward(self) -> float | None:
        """The verifier's reward, or None where it did not finish. Harbor's ``reward_valid`` would add nothing but its name
        for a failed agent command, which is a guess where Codex ran out of time (``codex_failure``)."""
        rewards = (self.result.get("verifier_result") or {}).get("rewards") or {}
        return float(rewards["reward"]) if "reward" in rewards else None

    @property
    def patch(self) -> dict[str, Any] | None:
        """Size and digest of the agent's patch, or None: ``model.patch`` is one only when it is known to be whole.

        Either agent logs how long its patch is once it has taken it. Without that line the time ran out first, and the
        file can be half of the patch. Harbor copies the files to the host only afterwards and goes on when that breaks
        off, on a full disk for one: then the length differs. Such a file is neither graded nor counted."""
        try:
            data = (self.folder / "agent" / "model.patch").read_bytes()
            log = (self.folder / "trial.log").read_text("utf-8", "replace")
        except OSError:
            return None
        # Docker may put a warning before the number. Where nothing follows the colon, nobody said a length.
        taken = re.findall(r"model\.patch bytes: (?=\S)(?:.*\n)*?\s*(\d+)$", log, re.M)
        return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} if taken[-1:] == [str(len(data))] else None

    @property
    def capture(self) -> dict[str, Any]:
        return read_object(self.folder / "agent" / CAPTURE)

    @property
    def task_result(self) -> dict[str, Any]:
        return read_object(self.folder / "agent" / "ouroboros-task-result.json")

    @property
    def is_codex(self) -> bool:
        return (self.result.get("agent_info") or {}).get("name") == "codex-locked"

    def usage(self, task_result: Mapping[str, Any]) -> dict[str, Any]:
        """``cost_usd`` is a closed account. Harbor leaves it null while the product's account is open. For Codex, which
        reports no money, it puts its own estimate from a price list there."""
        agent = self.result.get("agent_result") or {}
        usage = {key: agent.get(key) for key in USAGE}
        cost = task_result.get("cost_presentation")
        if self.is_codex:
            usage.update(cost_usd=None, provisional_cost_usd=usage["cost_usd"])
        elif usage["cost_usd"] is None and isinstance(cost, dict) and cost.get("has_rows"):
            usage["provisional_cost_usd"] = cost.get("tracked_amount")
        return usage


def _moment(text: str) -> datetime:
    """Harbor writes UTC as ``Z``, which ``fromisoformat`` reads only from Python 3.11 on."""
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def trials(run_root: pathlib.Path, step: str) -> list[Trial]:
    """Every trial of one step, from the jobs of all launches."""
    folders = sorted(path for path in (run_root / JOBS).glob(f"{step}*/instance_*") if path.is_dir())
    return [Trial(folder, read_object(folder / "result.json")) for folder in folders]


def _last_finished(found: Iterable[Trial]) -> list[Trial]:
    """Finished trials, the latest last, so that a dictionary built from them keeps it."""
    return sorted((trial for trial in found if trial.done), key=lambda trial: _moment(trial.result["started_at"]))


def attempts(run_root: pathlib.Path) -> dict[str, Trial]:
    """``{instance_id: the attempt that counts}``: the last one that finished, whatever its verdict."""
    return {trial.instance_id: trial for trial in _last_finished(trials(run_root, SOLVE))}


def regrades(run_root: pathlib.Path) -> dict[tuple[str, str], Trial]:
    """``{(solving job, instance_id): its last finished regrade}``. A solving job tries each of its tasks once, so the
    pair names one attempt, also one that left an empty patch, for which the release's replay names no file."""
    return {(trial.replayed_job, trial.instance_id): trial for trial in _last_finished(trials(run_root, REGRADE))}


def codex_failure(trial: Trial) -> str:
    """Why Codex's work is no answer. Never copy a provider's error text into the public index.

    Only Codex's event log can tell. The release's agent puts Codex in ``timeout ... bash -c`` around a pipe, which loses
    its exit status: an outage or a refused key reaches Harbor as a normal end with nothing done. And when the time runs
    out, Harbor names the failure after the last error in that log, a reconnect that Codex got over included."""
    turn: dict[str, Any] = {}
    try:
        with open(trial.folder / "agent" / "codex.txt", encoding="utf-8", errors="replace") as log:
            for line in log:
                if line.startswith('{"type":"turn.'):
                    turn = json.loads(line)
    except (OSError, ValueError):  # no log at all, or one cut off when the time ran out
        pass
    if not turn:
        return "agent_never_started"
    # A full window is the agent's own doing. Every other failed turn is the provider's, and one that nobody can explain
    # has to be seen, not counted as Codex's answer.
    said = str((turn.get("error") or {}).get("message") or "")
    return "provider_failure" if turn["type"] == "turn.failed" and not _WINDOW_IS_FULL.search(said) else ""


def ouroboros_failure(trial: Trial) -> str:
    """Why the work of Ouroboros is no answer: Harbor's own table (``error_policy.py``) says which failures void an attempt,
    and the task's record has the provider's failures that Harbor does not see. An error of the verifier comes after
    the agent's work and voids only the in-sandbox verdict, which the clean image replaces."""
    failure = trial.result.get("exception_info") or {}
    checked = (trial.result.get("verifier") or {}).get("started_at")
    agent_failed = failure and not (checked and _moment(failure["occurred_at"]) > _moment(checked))
    if agent_failed and not failure["policy"]["has_valid_reward"]:
        return str(failure["exception_type"])
    ours = (trial.result.get("agent_result") or {}).get("metadata") or {}
    if (cause := (ours.get("task_receipt") or {}).get("provider_failure")) not in (None, "", "unknown"):
        return str(cause)
    # A refused key, or no money on it: the task waits and has no end of its own.
    return "provider_unavailable" if (ours.get("summary") or {}).get("owner_wait") else ""


def broken(trial: Trial) -> str:
    """Why an attempt is no answer of the agent's, or ``""``. It never looks at a verdict, so doing these
    attempts again cannot pick the better of two results."""
    if not trial.result.get("agent_execution"):
        return str((trial.result.get("exception_info") or {}).get("exception_type") or "agent_never_started")
    if cause := codex_failure(trial) if trial.is_codex else ouroboros_failure(trial):
        return cause
    # Either agent takes its patch after any end of its work, so without one the work never began or was lost.
    return "patch_not_captured" if trial.patch is None else ""


def clean_verdict(attempt: Trial, regrade: Trial | None) -> float | None:
    """The clean image's reward for this attempt's patch, or None while its ``regrade`` has given none.

    ``patch_replay`` says whether it found a patch to apply. That has to agree with what the attempt left."""
    replay, patch = read_object(regrade.folder / "agent" / "replay.json") if regrade else {}, attempt.patch
    if patch is None or "patch" not in replay or bool(replay["patch"]) != bool(patch["bytes"]):
        return None
    return regrade.reward if regrade else None


def without_verdict(run_root: pathlib.Path) -> dict[str, list[str]]:
    """``{solving job: its counted tasks whose patch no clean image has judged yet}``. A broken attempt that left nothing is
    not among them: the verdict on nothing is known, and a retry replaces it."""
    judged, missing = regrades(run_root), defaultdict(list)
    for instance_id, attempt in attempts(run_root).items():
        patch = attempt.patch
        if patch is None or not patch["bytes"] and broken(attempt):
            continue
        if clean_verdict(attempt, judged.get((attempt.job, instance_id))) is None:
            missing[attempt.job].append(instance_id)
    return {job: sorted(tasks) for job, tasks in sorted(missing.items())}


def _row(run_root: pathlib.Path, instance_id: str, attempt: Trial | None, regrade: Trial | None) -> dict[str, Any]:
    if attempt is None:
        return task_result_row(benchmark=BENCHMARK, instance_id=instance_id, status="not_run", reason_code="not_run",
                               official_eval_status="not_run", details={"in_sandbox_reward": None, "clean_reward": None})
    reason, clean, patch = broken(attempt), clean_verdict(attempt, regrade), attempt.patch
    status = ("resolved" if clean == 1 else "broken" if reason else "not_regraded" if clean is None
              else "unresolved" if (patch or {}).get("bytes") else "no_patch")
    task_result = attempt.task_result
    replay = read_object(regrade.folder / "agent" / "replay.json") if regrade else {}
    return task_result_row(
        benchmark=BENCHMARK, instance_id=instance_id, status=status, reason_code=reason or status,
        prediction_written=bool((patch or {}).get("bytes")),
        official_eval_status=("not_run" if regrade is None else "failed" if clean is None
                              else "resolved" if clean == 1 else "unresolved"),
        runtime_result=task_result,
        output_paths={job: str(trial.folder.relative_to(run_root))
                      for job, trial in ((SOLVE, attempt), (REGRADE, regrade)) if trial},
        details={"in_sandbox_reward": attempt.reward, "clean_reward": clean, "broken": reason, "patch": patch,
                 "patch_applied": None if clean is None or not replay.get("patch") else replay.get("apply_rc") == 0,
                 "capture": attempt.capture,
                 "exception": str((attempt.result.get("exception_info") or {}).get("exception_type") or ""),
                 **attempt.usage(task_result)})


def _spend(usages: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    usages = list(usages)
    known = {key: [usage[key] for usage in usages if usage[key] is not None] for key in USAGE}
    provisional = len(known["provisional_cost_usd"])
    return {"attempts": len(usages), "attempts_with_provisional_cost": provisional,
            "attempts_without_cost": len(usages) - len(known["cost_usd"]) - provisional,
            **{key: round(sum(values), 6) if values else None for key, values in known.items()}}


def build_report(run_root: pathlib.Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(report, one row per assigned task)``. The denominator of both numbers is the assigned list."""
    configuration = read_object(run_root / "run_configuration.json")
    counted, judged = attempts(run_root), regrades(run_root)
    rows = [_row(run_root, iid, counted.get(iid), judged.get((counted[iid].job, iid)) if iid in counted else None)
            for iid in configuration["tasks"]]
    details = [row["details"] for row in rows]

    def number(key: str) -> dict[str, Any]:
        resolved = sum(detail[key] == 1 for detail in details)
        return {"resolved": resolved, "assigned": len(rows), "pct": round(100 * resolved / len(rows), 2),
                "without_verdict": sum(detail[key] is None for detail in details)}

    voided = Counter(detail["broken"] for detail in details if detail.get("broken"))
    report = {
        "schema": "ouroboros.swe_bench_pro.v2.report.v1",
        "configuration": configuration,
        "clean_image": number("clean_reward"),   # the number V2 reports
        "agent_sandbox": number("in_sandbox_reward"),
        "complete": not voided and not any(detail["clean_reward"] is None for detail in details),
        "statuses": dict(sorted(Counter(row["status"] for row in rows).items())),
        "broken_attempts": dict(sorted(voided.items())),
        "verdicts_differ": [row["instance_id"] for row in rows if None not in (
            row["details"]["clean_reward"], row["details"]["in_sandbox_reward"])
            and row["details"]["clean_reward"] != row["details"]["in_sandbox_reward"]],
        "patch_did_not_apply": sum(detail.get("patch_applied") is False for detail in details),
        "agent_moved_head": sum((detail.get("capture") or {}).get("head_moved") is True for detail in details),
        "agent_not_stopped": sum((detail.get("capture") or {}).get("server_stopped") is False for detail in details),
        "spend": _spend(row["details"] for row in rows if row["instance_id"] in counted),
        "superseded": _spend(trial.usage(trial.task_result) for trial in trials(run_root, SOLVE)
                             if counted.get(trial.instance_id) != trial),
    }
    return report, rows


def write_report(run_root: pathlib.Path) -> dict[str, Any]:
    report, rows = build_report(run_root)
    write_json(run_root / "report.json", report)
    write_result_index(run_root / "result_index.jsonl", rows)
    return report


def describe(report: Mapping[str, Any]) -> str:
    config, clean, own = report["configuration"], report["clean_image"], report["agent_sandbox"]
    text = [f"SWE-bench Pro V2: {config['agent']}, {config['model']}, effort {config['effort']}",
            f"  clean image (reported):  {clean['resolved']} of {clean['assigned']} assigned tasks, {clean['pct']}%",
            f"  agent's own sandbox:     {own['resolved']} of {own['assigned']} assigned tasks, {own['pct']}%"
            + (f" ({own['without_verdict']} without a verdict)" if own["without_verdict"] else ""),
            "  tasks: " + ", ".join(f"{status} {count}" for status, count in report["statuses"].items())]
    if not report["complete"]:
        causes = ", ".join(f"{cause} {count}" for cause, count in report["broken_attempts"].items()) or "none"
        text.append(f"  NOT COMPLETE: these numbers can still change. Broken attempts: {causes}; "
                    f"tasks without a clean verdict: {clean['without_verdict']}")
    for label in ("spend", "superseded"):
        spend = report[label]
        if spend["attempts"]:
            parts = [f"${spend[key]} {kind}" for key, kind in (("cost_usd", "final"), ("provisional_cost_usd", "provisional"))
                     if spend[key] is not None]
            if spend["attempts_without_cost"]:
                parts.append(f"{spend['attempts_without_cost']} without a cost")
            text.append(f"  {label} (attempts: {spend['attempts']}): " + ", ".join(parts))
    return "\n".join(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print where a SWE-bench Pro V2 run stands. Writes nothing.")
    parser.add_argument("run_root", type=pathlib.Path)
    run_root = parser.parse_args(argv).run_root
    if not (run_root / "run_configuration.json").is_file():
        parser.error(f"no agent has started in {run_root}")
    print(describe(build_report(run_root)[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["BENCHMARK", "CAPTURE", "JOBS", "REGRADE", "SOLVE", "Trial", "attempts", "broken", "build_report",
           "clean_verdict", "describe", "read_object", "regrades", "trials", "without_verdict", "write_report"]
