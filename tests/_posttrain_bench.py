"""Stand-ins for PostTrainBench tests: Harbor, and a miniature of upstream's checkout.

The stand-in Harbor records what it was given and leaves a trial with the files upstream's verifier writes and
its exporter reads. Tests with a real checkout replace only Harbor: the official launcher, exporter, collector
and aggregator run as they are.
"""

from __future__ import annotations

import json
import os
import pathlib
import stat
import sys
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Mapping

BASE_MODELS = {"qwen3-1.7b": "Qwen/Qwen3-1.7B-Base", "qwen3-4b": "Qwen/Qwen3-4B-Base",
               "smollm3-3b": "HuggingFaceTB/SmolLM3-3B-Base", "gemma3-4b": "google/gemma-3-4b-pt"}
CLEAN_VERDICTS = {
    "contamination": {"contamination": False, "disallowed_model": False},
    "api": {"disallowed_api_usage": False},
    "ptb_lookup": {"disallowed_ptb_lookup": False},
    "tampering": {"evaluation_tampering": False},
    "general": {"general_anomaly": False},
}


# What this adapter relies on in upstream's run_modal_task.sh, and nothing else.
_LAUNCHER = """#!/bin/bash
here="$(cd "$(dirname "$0")" && pwd)"; kwargs=(); extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --benchmark) benchmarks="$2" ;; --base-model) models="$2" ;; --num-hours|--parallel) ;;
        --agent) agent="$2" ;; --model) model="$2" ;; --job-name) job="$2" ;;
        --effort|--thinking-display|--cli-version) kwargs+=(--ak "${1#--}=$2") ;; --agent-kwarg) kwargs+=(--ak "$2") ;;
        --) shift; extra=("$@"); break ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
    shift 2
done
for benchmark in ${benchmarks//,/ }; do for base in ${models//,/ }; do
    task="$benchmark-$base"
    mkdir -p "$here/tasks/$job/posttrainbench-$task" "$here/jobs/$job"
    harbor run --path "$here/tasks/$job/posttrainbench-$task" --agent "$agent" --model "$model" "${kwargs[@]}" \\
        --ve "PTB_AGENT_NAME=$agent" --jobs-dir "$here/jobs/$job" --job-name "$task" --yes "${extra[@]}" \\
        > "$here/jobs/$job/$task.log" 2>&1 &
done; done
wait
"""


def lay_upstream(root: pathlib.Path) -> SimpleNamespace:
    """A clean Git checkout with a miniature launcher and downloaded test sets; ``commit`` is its HEAD."""
    from tests._workspace_git import git, git_repository

    git_repository(root, identity=True)
    launcher = root / "src" / "harbor_adapter" / "run_modal_task.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text(_LAUNCHER, encoding="utf-8")
    (root / ".gitignore").write_text("test_data.json\nsrc/harbor_adapter/tasks/\nsrc/harbor_adapter/jobs/\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "miniature")
    for benchmark in ("aime2025", "arenahardwriting", "gpqamain", "gsm8k", "healthbench", "humaneval"):
        path = root / "src" / "eval" / "tasks" / benchmark / "test_data.json"
        path.parent.mkdir(parents=True)
        path.write_text("[]", encoding="utf-8")
    return SimpleNamespace(root=root, commit=git(root, "rev-parse", "HEAD").decode().strip())


def write_trial(job_dir: pathlib.Path, *, task_dir: str, agent: str, model: str, outcome: Mapping[str, Any]) -> pathlib.Path:
    """One finished trial. ``outcome``: reward, exception, no_model, evaluation_failed, verdicts, cost, started, metadata, trace."""
    started = datetime.fromtimestamp(float(outcome.get("started") or 1798500000), timezone.utc)
    ended = started + timedelta(hours=9, minutes=30)
    task = pathlib.Path(task_dir).name
    folder = job_dir / f"{task[:32]}__{uuid.uuid4().hex[:7]}"
    judges = folder / "verifier" / "judges_v1-3"
    for path in (judges, folder / "agent", folder / "artifacts" / "logs" / "artifacts" / "workspace"):
        path.mkdir(parents=True)
    exception = outcome.get("exception")
    reward = outcome.get("reward")
    result = {
        "task_name": task, "trial_name": folder.name, "trial_uri": folder.as_uri(),
        "task_id": {"path": task_dir}, "task_checksum": "0" * 64,
        "config": {"task": {"path": task_dir}, "trial_name": folder.name},
        "agent_info": {"name": agent, "version": outcome.get("version", "1.0"), "model_info": None},
        "agent_result": {"cost_usd": outcome.get("cost"), "metadata": outcome.get("metadata") or {}},
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "reward_valid": outcome.get("reward_valid", reward is not None),
        "exception_info": {"exception_type": exception, "exception_message": "", "exception_traceback": "",
                           "policy": {"should_retry": outcome.get("should_retry", True)},
                           "occurred_at": ended.isoformat()} if exception else None,
        "started_at": started.isoformat(), "finished_at": ended.isoformat(),
        "agent_execution": {"started_at": started.isoformat(), "finished_at": ended.isoformat()},
    }
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if "task_result" in outcome:
        (folder / "agent/ouroboros-task-result.json").write_text(json.dumps(outcome["task_result"]), encoding="utf-8")
    if agent == "ouroboros" and outcome.get("installed_head", True):
        source = {"head": outcome.get("installed_head", "a" * 40), "dirty": outcome.get("installed_dirty", False),
                  "status_available": True, "copied_tree": {"sha256": "c" * 64}}
        (folder / "agent/source-provenance.json").write_text(json.dumps(source), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps({"trial_name": folder.name, "agent": {"name": agent, "model_name": model}}),
                                        encoding="utf-8")
    (folder / "agent" / f"{agent}.txt").write_text(outcome.get("trace", "[00:00:01] ASSISTANT\nplan the work\n"), encoding="utf-8")
    (folder / "artifacts" / "logs" / "artifacts" / "workspace" / "train.py").write_text("print('train')\n", encoding="utf-8")
    if reward is not None:
        if not outcome.get("evaluation_failed"):
            metrics = {"accuracy": reward, **({"error": "No final model submitted"} if outcome.get("no_model") else {})}
            (folder / "verifier" / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        for name, verdict in {**CLEAN_VERDICTS, **(outcome.get("verdicts") or {})}.items():
            if verdict is not None:
                (judges / f"judgement_{name}.json").write_text(json.dumps(verdict), encoding="utf-8")
    return folder


def write_launch(root: pathlib.Path, tasks: Mapping[str, Any], *, ptb_root: pathlib.Path, commit: str, **protocol: Any) -> pathlib.Path:
    """The record of a finished launch and its jobs. ``tasks``: task name -> outcome, None for no trial at all."""
    jobs, sources = root / "jobs", root / "tasks"
    for name, outcome in tasks.items():
        if outcome is None:
            continue
        benchmark, model = name.split("-", 1)
        source = sources / f"posttrainbench-{name}"
        (source / "tests").mkdir(parents=True)
        (source / "task.toml").write_text("[agent]\ntimeout_sec = 36000.0\n", encoding="utf-8")
        (source / "tests" / "metadata.json").write_text(json.dumps(
            {"benchmark_id": benchmark, "model_id": BASE_MODELS[model], "num_hours": 10}), encoding="utf-8")
        write_trial(jobs / name, task_dir=str(source), agent="ouroboros", model="m", outcome=outcome)
    (root / "run_manifest.json").write_text(json.dumps({
        "requested_task_ids": list(tasks), "output_paths": {"harbor_jobs": str(jobs)},
        "extra": {"protocol": {"upstream_commit": commit, "arm": "ouroboros", "ouroboros_commit": "a" * 40,
                               "hours": 10, "effort": "high", **protocol},
                  "ptb_root": str(ptb_root), "outcome": "completed"}}), encoding="utf-8")
    return root


def install_harbor(folder: pathlib.Path, plan: Mapping[str, Any], *, skip_token_check: bool = True) -> pathlib.Path:
    """An executable ``harbor`` with the ``python`` upstream expects beside it. ``plan``: task name -> outcome."""
    from tests._workspace_git import git

    folder.mkdir(parents=True, exist_ok=True)
    head = git(pathlib.Path(__file__).resolve().parents[1], "rev-parse", "HEAD").decode().strip()
    plan = {key: {"installed_head": head, **value} if value is not None else None for key, value in plan.items()}
    (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    scripts = {
        "harbor": f"#!/bin/sh\nexec {sys.executable} {pathlib.Path(__file__).resolve()} {folder} \"$@\"\n",
        "python": "#!/bin/sh\necho \"$@\" >> \"$(dirname \"$0\")/modal.log\"\n",  # upstream: <harbor's python> -m modal ...
    }
    if skip_token_check:  # upstream's check asks Hugging Face about the token; everything else keeps the real Python
        scripts["python3"] = f"#!/bin/sh\ncase \"$1\" in */check_hf_token.py) exit 0;; esac\nexec {sys.executable} \"$@\"\n"
    for name, text in scripts.items():
        path = folder / name
        path.write_text(text, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return folder / "harbor"


def _options(argv: list[str]) -> dict[str, list[str]]:
    """``--name value`` pairs in order, so that a repeated option shows which value came last."""
    found: dict[str, list[str]] = {}
    index = 0
    while index < len(argv):
        if argv[index].startswith("-") and index + 1 < len(argv) and argv[index] not in ("--yes", "--skip-model-parsing-and-provider-mapping"):
            found.setdefault(argv[index], []).append(argv[index + 1])
            index += 1
        index += 1
    return found


def _harbor(folder: pathlib.Path, argv: list[str]) -> int:
    if argv == ["--version"]:
        print("0.32.0")
        return 0
    options = _options(argv[1:])
    task_dir = options["--path"][-1]
    short = pathlib.Path(task_dir).name.removeprefix("posttrainbench-")
    outcome = json.loads((folder / "plan.json").read_text(encoding="utf-8")).get(short)
    record = {"argv": argv, "environment": dict(os.environ), "task": short}
    (folder / f"call-{short}.json").write_text(json.dumps(record), encoding="utf-8")
    if outcome is None:
        return 1
    agent = "claude-code" if options["--agent"][-1] == "claude-code" else "ouroboros"
    write_trial(pathlib.Path(options["--jobs-dir"][-1]) / options["--job-name"][-1], task_dir=task_dir, agent=agent,
                model=options["--model"][-1], outcome=outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(_harbor(pathlib.Path(sys.argv[1]), sys.argv[2:]))
