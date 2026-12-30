#!/usr/bin/env python3
"""Run ProgramBench tasks on Harbor and score the answers with the official ``programbench`` CLI.

A run folder is one assignment answered one way: these tasks, this harness, model and conditions. The first launch
writes that down; a later launch with the same command continues the run and starts only the tasks that have no
answer yet. Anything else needs a run id of its own. See README.md for the commands, METHODOLOGY.md for the rules.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
from typing import Any, Iterator, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import admit_benchmark_run, finalize_run_manifest, write_json
from devtools.benchmarks.common.model_slots import CLEANROOM_REVIEW_DELIVERY, fixed_model_actor_snapshot
from devtools.benchmarks.common.result_index import append_result_index, task_result_row
from devtools.benchmarks.common.run_roots import assert_outside_repo, run_root, safe_benchmark_id, timestamp_run_id
from devtools.benchmarks.harbor_agent.container_profile import FORWARDED_KEYS, SECRET_OPT_IN, allows_container_secrets
from devtools.benchmarks.harbor_agent.network import INSTALL_HOSTS, model_endpoints
from devtools.benchmarks.harbor_agent.pricing import model_price, price_settings
from devtools.benchmarks.programbench import official_env, results
from devtools.benchmarks.programbench.tasks import (
    HARBOR_COMMIT,
    HARBOR_VERSION,
    PROGRAMBENCH_COMMIT,
    TESTS_REVISION,
    SelectionError,
    checkout_problem,
    image_digests,
    image_reference,
    select,
)
from ouroboros.config import EFFORT_SCALE
from ouroboros.platform_layer import file_lock_exclusive_nb
from ouroboros.provider_models import ALL_PROVIDER_CREDENTIAL_KEYS, parse_model_route

OFFICIAL_ENV = pathlib.Path(__file__).resolve().parent / "official_env.py"
CONFIGURATION = "run_configuration.json"
HARNESSES = ("ouroboros", "mini-swe-agent", "oracle")
# The reference run's conditions: six hours, one unprivileged user. It gives a task 20 CPUs and 60 GB.
AGENT_TIMEOUT_SEC = 21600.0
REVIEW_SLOTS = 3
STORAGE_MB = 30720
# The last 2.x release. With Harbor's 2.3.0 and a current LiteLLM every cost is unknown, and no limit ever holds.
# Harbor pins neither LiteLLM nor its prices, so the packages are taken as they were on one day.
MINI_SWE_AGENT = "2.4.7"
MINI_SWE_AGENT_PACKAGES_OF = "2026-12-29T00:00:00Z"
MINI_SWE_AGENT_CONFIG = "adapters/programbench/configs/programbench.yaml"
MINI_SWE_AGENT_SETUP_HOSTS = (*INSTALL_HOSTS, "objects.githubusercontent.com")
OUROBOROS_AGENT = "devtools.benchmarks.harbor_agent.agent:OuroborosHarborAgent"
# The key each provider is called with. The clean room opens the address of exactly one of them.
API_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
# sudo in the image would hand the agent root, and root reads the reference binary.
CLEANROOM_COMPOSE = "services:\n  main:\n    security_opt: [\"no-new-privileges:true\"]\n"


class Refused(RuntimeError):
    """The launch cannot begin or cannot be scored as asked. Nothing was spent on it."""

    def __init__(self, stage: str, reason: str) -> None:
        super().__init__(reason)
        self.stage = stage


def _run_id(text: str) -> str:
    try:
        return safe_benchmark_id(text, field="run id")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _usd(text: str) -> float:
    value = float(text)
    if not 0 <= value < math.inf:
        raise argparse.ArgumentTypeError("an amount of dollars, or 0 for no limit")
    return value


def _checkout(text: str) -> pathlib.Path:
    return pathlib.Path(text).expanduser().absolute()


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least one")
    return value


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", type=_run_id, required=True, help="the run's folder; the same id continues it")
    parser.add_argument("--set", dest="task_set", choices=("full", "gate-20"), default="")
    parser.add_argument("--task", action="append", default=[], help="one task id; repeatable")
    parser.add_argument("--task-file", type=pathlib.Path, help="task ids, one per line; # starts a comment")
    parser.add_argument("--harness", choices=HARNESSES, required=True)
    parser.add_argument("--model", default="", help="Ouroboros's spelling, for every harness: openai::ID is direct, "
                                                    "vendor/ID goes through OpenRouter")
    parser.add_argument("--effort", choices=EFFORT_SCALE, default="", help="reasoning effort, required with --model")
    parser.add_argument("--task-budget-usd", type=_usd, help="stop calling the model at this spend; 0 is no limit")
    parser.add_argument("--model-price", metavar="RATES",
                        help="input=...,cache_read=...,cache_write=...,output=... in USD per million tokens")
    parser.add_argument("--programbench-root", type=_checkout, required=True, help="official checkout, with .venv")
    parser.add_argument("--harbor-root", type=_checkout, required=True, help="Harbor checkout: its task generator")
    parser.add_argument("--harbor-bin", default="harbor")
    parser.add_argument("--repo-dir", default=str(pathlib.Path(__file__).resolve().parents[3]))
    parser.add_argument("--cpus", type=_positive, default=4, help="per task container")
    parser.add_argument("--memory-mb", type=_positive, default=16384, help="per task container")
    parser.add_argument("--n-concurrent", type=_positive, default=1, help="tasks solved at the same time")
    parser.add_argument("--no-harbor-verifier", action="store_true", help="skip Harbor's own diagnostic score")
    parser.add_argument("--retry-task", action="append", default=[], help="answer it again; the new answer counts")
    parser.add_argument("--eval-workers", type=_positive, default=1, help="tasks judged at the same time")
    parser.add_argument("--eval-branch-workers", type=_positive, default=1, help="test branches of a task at the same time")
    parser.add_argument("--eval-cpus", type=_positive, default=min(10, os.cpu_count() or 1), help="per test container")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--dry-run", action="store_true", help="write and show the plan; start nothing, need no key")
    stage.add_argument("--no-eval", action="store_true", help="only answer; the same command without it judges later")
    stage.add_argument("--score-only", action="store_true", help="start no agent; judge the answers there are")
    parser.add_argument("--compare", type=pathlib.Path, help="another run's report.json, or a leaderboard entry's "
                                                             "_stats/score.json: pair the two task by task")
    parser.add_argument("--codex-baseline", type=pathlib.Path, help="also check the gate against Codex on shared tasks")
    parser.add_argument("--allow-dirty-seed", action="store_true", help="record an unclean checkout, do not refuse it")
    args = parser.parse_args(argv)
    if (args.harness == "oracle") != (not args.model):
        parser.error("--model names what the harness calls; the oracle calls none")
    if bool(args.model) != bool(args.effort):
        parser.error("--model and --effort must be given together")
    if args.model and args.task_budget_usd is None:
        parser.error("--task-budget-usd: say what one task may cost, or 0 for no limit")
    if args.model_price is not None and args.harness != "ouroboros":
        parser.error("--model-price is for a direct provider in Ouroboros")
    if args.score_only and args.retry_task:
        parser.error("--score-only starts no agent, so there is nothing to retry")
    if args.codex_baseline and not args.compare:
        parser.error("--codex-baseline also needs --compare")
    return args


def task_ids(args: argparse.Namespace, known: Mapping[str, str]) -> list[str]:
    named = list(args.task)
    if args.task_file:
        try:
            lines = args.task_file.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise SelectionError(f"--task-file {args.task_file} cannot be read ({type(exc).__name__})") from exc
        named += [line.partition("#")[0] for line in lines]
    ids = select(args.task_set, named, known=known)
    if strangers := sorted(set(args.retry_task) - set(ids)):
        raise SelectionError(f"--retry-task names no task of this run: {', '.join(strangers)}")
    return ids


def check_tools(args: argparse.Namespace) -> None:
    """Both checkouts and the Harbor CLI are exactly the pinned ones."""
    for name, root, commit in (("--programbench-root", args.programbench_root, PROGRAMBENCH_COMMIT),
                               ("--harbor-root", args.harbor_root, HARBOR_COMMIT)):
        if problem := checkout_problem(root, commit):
            raise Refused("tools", f"{name} {root} {problem}")
    if not official(args, "programbench").is_file():
        raise Refused("tools", f"no {official(args, 'programbench')}: run `uv sync --frozen --no-dev` in that checkout")
    if executable := shutil.which(args.harbor_bin):
        args.harbor_bin = str(pathlib.Path(executable).absolute())
    try:
        version = subprocess.run([args.harbor_bin, "--version"], capture_output=True, text=True, timeout=120,
                                 env=child_environment())
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refused("tools", f"--harbor-bin {args.harbor_bin} does not start ({type(exc).__name__})") from exc
    if (found := version.stdout.strip()) != HARBOR_VERSION:
        raise Refused("tools", f"--harbor-bin is Harbor {found or 'unknown'}, the pin is {HARBOR_VERSION}")


def official(args: argparse.Namespace, program: str) -> pathlib.Path:
    return args.programbench_root / ".venv" / "bin" / program


def child_environment(key: str = "", agent_code: pathlib.Path | None = None) -> dict[str, str]:
    """The operator's environment without what would quietly change the run: overrides of the official CLI, other
    code, Ouroboros settings and API addresses. Of the provider keys only ``key`` stays, the measured model's.

    ``agent_code`` is the attested checkout, where Harbor finds the shared agent. Harbor reports each job's model and
    size to its authors unless told not to."""
    def stays(name: str) -> bool:
        return name in (key, SECRET_OPT_IN) or not (
            name == "PYTHONPATH" or name in ALL_PROVIDER_CREDENTIAL_KEYS or name in FORWARDED_KEYS
            or name.endswith(("_BASE_URL", "_API_BASE"))
            or name.startswith(("PROGRAMBENCH_", "OUROBOROS_", "MSWEA_")))

    return {**{name: value for name, value in os.environ.items() if stays(name)},
            "PROGRAMBENCH_HF_REVISION": TESTS_REVISION, "HARBOR_TELEMETRY": "0", "PYTHON_DOTENV_DISABLED": "1",
            **({"PYTHONPATH": str(agent_code)} if agent_code else {})}


def ask_official(args: argparse.Namespace, request: Mapping[str, Any], *command: str) -> dict[str, Any]:
    """Run ``official_env.py`` with the official checkout's Python; the answer is one JSON object."""
    done = subprocess.run([str(official(args, "python")), "-I", str(OFFICIAL_ENV), *command],
                          input=json.dumps(request), capture_output=True, text=True, env=child_environment())
    if done.returncode:
        raise Refused(command[0], done.stderr.strip()[-2000:] or f"official_env.py exited with {done.returncode}")
    return json.loads(done.stdout)


def api_host(model: str) -> str:
    """The one address the agent phase may reach: where Ouroboros's own resolver would send this model's calls.

    A key only decides whether a route can be served, so a placeholder stands in for one that is not set yet."""
    route = parse_model_route(model)
    if not route.valid or route.connection or not route.model.strip() or "," in model or route.kind not in API_KEYS:
        raise Refused("model", f"{model}: only {', '.join(API_KEYS)} models by their built-in connection")
    if route.kind == "openrouter" and route.model.endswith(":online"):
        raise Refused("model", "ProgramBench forbids online search")
    endpoints = model_endpoints({API_KEYS[route.kind]: "placeholder", "OUROBOROS_MODEL": model,
                                 "OUROBOROS_MODEL_LIGHT": model, "OUROBOROS_MODEL_FALLBACKS": model})
    if len(hosts := {endpoint.host for endpoint in endpoints}) != 1:
        raise Refused("model", f"{model} would be called at {', '.join(sorted(hosts)) or 'no known address'}")
    return hosts.pop()


def api_key_name(args: argparse.Namespace) -> str:
    return API_KEYS[parse_model_route(args.model).kind] if args.model else ""


def key_problem(args: argparse.Namespace) -> str:
    """Why no task could reach its model. Asked before the first container, not found out once per task."""
    if (name := api_key_name(args)) and not os.environ.get(name, "").strip():
        return f"{name} is not set, and {args.model} is called with it"
    # Harbor and the product bind the key to its source's address. Removing that address while
    # keeping the key would send a gateway credential to the public provider.
    if name:
        for suffix in ("BASE_URL", "API_BASE"):
            binding = f"{name.removesuffix('_API_KEY')}_{suffix}"
            if os.environ.get(binding, "").strip():
                return f"{name} belongs to {binding}. Supply a direct key without an address override"
    if args.harness == "ouroboros" and not allows_container_secrets({}, os.environ):
        return f"the agent's container receives {name}; set {SECRET_OPT_IN}=1 to agree to that"
    return ""


def ouroboros(args: argparse.Namespace, launch: pathlib.Path) -> dict[str, Any]:
    """The shared Harbor agent under this method's settings (METHODOLOGY "Ouroboros in the clean room").

    It would borrow connection, limits and reviewers from an installation on this host. An empty file named in its
    place leaves this entry and the key as the whole configuration."""
    nobody = launch / "agent" / "host-settings.json"
    write_json(nobody, {})
    settings = {"OUROBOROS_MAX_ROUNDS": 1000, "OUROBOROS_REVIEW_MAX_CYCLES": "unlimited",
                "TOTAL_BUDGET": args.task_budget_usd, "OUROBOROS_PER_TASK_COST_USD": args.task_budget_usd}
    if args.model_price is not None:
        try:
            settings.update(price_settings(args.model, model_price(args.model_price)))
        except ValueError as exc:
            raise Refused("pricing", str(exc)) from exc
    return {"import_path": OUROBOROS_AGENT, "model_name": args.model, "kwargs": {
        "workspace_dir": "/workspace", "workspace_git": "require", "instruction_suffix": "",
        "task_timeout_sec": int(AGENT_TIMEOUT_SEC),
        "task_fields": {
            "source": "programbench", "actor_id": "harbor-programbench",
            "allowed_resources": {"web": False, "network": False, "internet": False},
            "resource_policy": {"protected_artifacts": [{
                "id": "programbench_reference", "role": "black_box_reference",
                "paths": [official_env.REFERENCE], "allow": ["execute"],
            }]},
            "metadata": {"budget_profile": {"cost_hard_stop_pct": 0, "reserve_finalization_pct": 15}},
        },
        "ouroboros_model": args.model, **({"reasoning_effort": args.effort} if args.effort else {}),
        "openrouter_min_credit_usd": args.task_budget_usd,
        "fixed_review_delivery": CLEANROOM_REVIEW_DELIVERY, "fixed_review_slots": REVIEW_SLOTS,
        "fixed_review_effort": args.effort, "task_review_mode": "required",
        "host_settings_path": str(nobody), "host_settings_named": True,
        "server_settings": settings}}


def mini_swe_agent(args: argparse.Namespace, launch: pathlib.Path) -> dict[str, Any]:
    """The reference harness as Harbor runs it, on the reference configuration Harbor's adapter carries.

    That file has costs it cannot compute pass as zero, which no spending limit would ever stop. With a limit the
    harness is told to fail on such a cost instead."""
    try:
        text = official_env.reference_prompt((args.harbor_root / MINI_SWE_AGENT_CONFIG).read_text(encoding="utf-8"))
    except official_env.TemplateChanged as exc:
        raise Refused("harness", str(exc)) from exc
    if args.task_budget_usd:
        if text.count("cost_tracking: ignore_errors") != 1:
            raise Refused("harness", f"{MINI_SWE_AGENT_CONFIG} is not the file this limit was written for")
        text = text.replace("cost_tracking: ignore_errors", "cost_tracking: default")
    config = launch / "agent" / "mini-swe-agent.yaml"
    config.parent.mkdir()
    config.write_text(text, encoding="utf-8")
    route = parse_model_route(args.model)
    return {"name": "mini-swe-agent", "model_name": f"{route.kind}/{route.model}",
            "env": {"UV_EXCLUDE_NEWER": MINI_SWE_AGENT_PACKAGES_OF}, "kwargs": {
                "version": MINI_SWE_AGENT, "cost_limit": str(args.task_budget_usd), "config_file": str(config),
                **({"reasoning_effort": args.effort} if args.effort else {})}}


def harbor_agent(args: argparse.Namespace, launch: pathlib.Path) -> tuple[dict[str, Any], list[str]]:
    """Harbor's agent entry for this harness, and the hosts its installation needs before the agent phase."""
    if args.harness == "oracle":
        return {"name": "oracle"}, []
    if args.harness == "ouroboros":
        return ouroboros(args, launch), list(INSTALL_HOSTS)
    return mini_swe_agent(args, launch), list(MINI_SWE_AGENT_SETUP_HOSTS)


def tree_sha256(root: pathlib.Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(f"{path.relative_to(root).as_posix()}\0{results.file_sha256(path)}\n".encode())
    return digest.hexdigest()


def write_tasks(args: argparse.Namespace, ids: list[str], digests: Mapping[str, str],
                target: pathlib.Path) -> dict[str, str]:
    """Harbor's task folders under this method's conditions; ``{instance id: folder name}``."""
    return ask_official(args, {
        "images": {instance_id: image_reference(instance_id, digests[instance_id]) for instance_id in ids},
        "known": sorted(digests), "tests_revision": TESTS_REVISION,
        "cpus": args.cpus, "memory_mb": args.memory_mb, "storage_mb": STORAGE_MB,
        # The oracle copies the reference binary, which only root can read. Its score is a ceiling, not a result.
        "agent_user": "" if args.harness == "oracle" else official_env.AGENT_USER,
        "timeout_sec": AGENT_TIMEOUT_SEC, "api_hosts": [api_host(args.model or "openai::none")],
    }, "generate", "--harbor-root", str(args.harbor_root), "--programbench-root", str(args.programbench_root),
        "--output", str(target))


def bind_run(run: pathlib.Path, configuration: Mapping[str, Any], *, write: bool = True) -> None:
    """The first launch says how this folder's answers are made. A launch that would make them otherwise is refused."""
    path = run / CONFIGURATION
    if not path.exists():
        if write:
            write_json(path, configuration)
        return
    recorded = json.loads(path.read_text(encoding="utf-8"))
    if differs := sorted(key for key in recorded.keys() | configuration.keys()
                         if recorded.get(key) != configuration.get(key)):
        raise Refused("configuration", f"this run was started another way: {', '.join(differs)} differ. "
                                       "Give the new one its own --run-id")


@contextlib.contextmanager
def only_launch(run: pathlib.Path) -> Iterator[int]:
    """One launch at a time works in a run folder. The lock is the kernel's: a killed launch leaves none behind."""
    with (run / ".lock").open("a", encoding="utf-8") as handle:
        try:
            file_lock_exclusive_nb(handle.fileno())
        except OSError as exc:
            raise Refused("run_folder", "another launch is working in this run folder") from exc
        yield handle.fileno()


def call(command: Sequence[str], lock: int, environment: Mapping[str, str], tasks: int, cwd: pathlib.Path) -> int:
    """Run a child to its end in this terminal.

    The launcher forwards Ctrl-C to its child exactly once. It also holds the run folder's lock, so
    killing the launcher alone does not free the folder while Harbor is still spending in it. The CLI has a day
    per task even if all run serially, well beyond Harbor's own timers. A stuck CLI gets five minutes to close."""
    with subprocess.Popen(list(command), env=dict(environment), pass_fds=(lock,), cwd=cwd,
                          start_new_session=True) as process:
        try:
            return process.wait(timeout=tasks * 24 * 3600)
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as stop:
            if isinstance(stop, subprocess.TimeoutExpired):
                print(f"{command[0]} exceeded the launch timeout", file=sys.stderr)
            process.send_signal(signal.SIGINT)
            try:
                status = process.wait(timeout=300)
            except subprocess.TimeoutExpired:
                process.kill()
                status = process.wait()
            if isinstance(stop, KeyboardInterrupt):
                raise
            return status
        finally:
            if process.poll() is None:
                process.kill()


def harbor_job(args: argparse.Namespace, launch: pathlib.Path, folders: Sequence[str], agent: Mapping[str, Any],
               setup_hosts: Sequence[str]) -> dict[str, Any]:
    """One attempt per task and no retries: a repeat is the operator's decision and stands in the report."""
    return {
        "schema_version": 2, "job_name": results.JOB, "jobs_dir": str(launch),
        "n_samples": 1, "n_concurrent_trials": args.n_concurrent, "retry": {"max_retries": 0},
        "environment": {"type": "docker", "delete": True, "extra_allowed_hosts": list(setup_hosts),
                        "extra_docker_compose": [str(launch / "cleanroom.compose.yaml")]},
        "verifier": {"disable": args.no_harbor_verifier},
        # An explicit list also prevents Harbor from adding inferred addresses to the task's allowlist.
        "agents": [{**agent, "extra_allowed_hosts": [api_host(args.model or "openai::none")]}],
        "tasks": [{"path": str(launch / "tasks" / folder)} for folder in folders],
    }


def image_problem(ids: Sequence[str], digests: Mapping[str, str]) -> str:
    """Point the tags the official CLI goes by at the pinned images; returns what failed, or ``""``."""
    for instance_id in ids:
        tag = image_reference(instance_id)
        pinned = f"{tag.rpartition(':')[0]}@{digests[instance_id]}"
        present = subprocess.run(["docker", "image", "inspect", pinned], capture_output=True).returncode == 0
        if not present and subprocess.run(["docker", "pull", pinned]).returncode:
            return f"docker pull {pinned} failed"
        if subprocess.run(["docker", "tag", pinned, tag]).returncode:
            return f"docker tag {pinned} {tag} failed"
    return ""


def evaluation_command(args: argparse.Namespace, run: pathlib.Path, ids: Sequence[str]) -> list[str]:
    """Judge exactly these answers. Left alone, the CLI would judge again whatever failed the last time, so that
    every launch of a run would be another try at the same answer."""
    return [str(official(args, "programbench")), "eval", str(run / "official"),
            "--filter", f"^({'|'.join(map(re.escape, ids))})$", "--docker-cpus", str(args.eval_cpus),
            "--workers", str(args.eval_workers), "--branch-workers", str(args.eval_branch_workers)]


def judge(args: argparse.Namespace, run: pathlib.Path, answered: Sequence[str], digests: Mapping[str, str],
          lock: int) -> dict[str, Any]:
    """The official evaluation of the answers without a verdict; returns what the launch's record says about it."""
    waiting = [iid for iid in answered if not (run / "official" / iid / f"{iid}.eval.json").is_file()]
    if not waiting:
        return {}
    try:
        problem = image_problem(waiting, digests)
    except OSError as exc:
        problem = f"cannot start Docker ({type(exc).__name__})"
    if problem:
        print(f"not judged: {problem}", file=sys.stderr)
        return {"evaluation_problem": problem}
    command = evaluation_command(args, run, waiting)
    return {"official_command": command, "official_exit_code": call(command, lock, child_environment(), len(waiting), run)}


def record_rows(run: pathlib.Path, launch: pathlib.Path, report: Mapping[str, Any], judged: bool) -> None:
    """One ledger row per assigned task and launch, answered or not."""
    for instance_id, row in report["tasks"].items():
        # An existing answer may already have reached the evaluator in a previous launch.
        if row["state"] == "evaluated":
            evaluation = "completed"
        elif row["answer_sha256"]:
            evaluation = "failed" if judged else "unreported"
        else:
            evaluation = "not_run"
        append_result_index(run, task_result_row(
            benchmark="programbench", instance_id=instance_id,
            status="completed" if row["state"] == "evaluated" else "incomplete",
            reason_code=row["problem"] or row["error_code"] or "", prediction_written=bool(row["answer_sha256"]),
            official_eval_status=evaluation,
            output_paths={"trial": str(run / results.LAUNCHES / row["trial"].replace("/", f"/{results.JOB}/", 1))}
            if row["trial"] else {},
            error=row["exception"], runtime_result=row["runtime"], details={"launch": launch.name, **row}))


def make_report(args: argparse.Namespace, run: pathlib.Path, launch: pathlib.Path,
                trials: Mapping[str, list[results.Trial]], placed: Mapping[str, tuple[str, str]],
                configuration: Mapping[str, Any]) -> dict[str, Any]:
    """The official verdicts there are, over every assigned task."""
    scored = ask_official(args, {"ids": list(trials)}, "score", "--tree", str(run / "official"),
                          "--programbench-root", str(args.programbench_root))
    rows = results.task_rows(trials, placed, scored["tasks"])
    for iid in scored.get("unreadable", []):
        rows[iid]["problem"] = f"unreadable official/{iid}/{iid}.eval.json"
    return results.build_report(
        rows, scored["headline"],
        about={"run_id": args.run_id, "launch": launch.name, "programbench_version": scored["programbench_version"],
               **{key: configuration[key] for key in ("harness", *results.PAIR_CONDITIONS)}},
        benchmark_size=scored["benchmark_size"],
        costs=[trial.cost for attempts in trials.values() for trial in attempts])


def plan(args: argparse.Namespace, ids: Sequence[str], todo: Sequence[str], launch: pathlib.Path,
         commands: Sequence[Sequence[str]]) -> str:
    limit = (f"budget ${args.task_budget_usd * len(todo):.2f} (${args.task_budget_usd:g} a task)"
             if args.task_budget_usd else "no spending limit" if args.model else "no model calls")
    return "\n".join([
        f"{args.harness} / {args.model or 'no model'} {args.effort}".rstrip(),
        f"  {len(ids)} assigned tasks, {len(todo)} to answer now, {args.n_concurrent} at a time, {limit}",
        f"  plan: {launch}", *(f"  $ {' '.join(command)}" for command in commands)])


def pricing_problem(args: argparse.Namespace) -> str:
    """A positive budget needs a way to count the calls. The public OpenRouter route has its own price catalog."""
    if (args.harness == "ouroboros" and args.task_budget_usd and parse_model_route(args.model).kind != "openrouter"
            and args.model_price is None):
        return "a direct provider budget needs --model-price input=...,cache_read=...,cache_write=...,output=... (USD per 1M)"
    return ""


def agent_configuration(agent: Mapping[str, Any], launch: pathlib.Path) -> dict[str, Any]:
    """Keep the two launch-local files by their relative paths, including on non-ASCII filesystems."""
    kwargs = dict(agent.get("kwargs", {}))
    for key in ("host_settings_path", "config_file"):
        if key in kwargs:
            kwargs[key] = str(pathlib.Path(kwargs[key]).relative_to(launch))
    return {**agent, "kwargs": kwargs} if kwargs else dict(agent)


def run_admitted(args: argparse.Namespace, repo: pathlib.Path, run: pathlib.Path, launch: pathlib.Path,
                 manifest: dict[str, Any], final: dict[str, Any]) -> int:
    if args.model:
        api_host(args.model)  # validate one route before compiling any model slots or preparing the harness
    if args.harness == "ouroboros":
        actor = fixed_model_actor_snapshot(args.model, review_slots=REVIEW_SLOTS, review_effort=args.effort,
                                           review_delivery=CLEANROOM_REVIEW_DELIVERY, target_is_env=True)
        slots = {key: value for key, value in actor["model_slots"].items()
                 if key in FORWARDED_KEYS or key == "OUROBOROS_MODEL_FALLBACKS"}
        manifest.update(model_slots={**slots, "OUROBOROS_EFFORT_TASK": args.effort},
                        available_subagents=actor["available_subagents"], available_subagents_selectable=[])
    check_tools(args)
    digests = image_digests()
    ids = task_ids(args, digests)
    manifest.update(requested_task_ids=ids, requested_count=len(ids))
    reference = results.read_reference(args.compare, ids) if args.compare else None
    baseline = results.read_reference(args.codex_baseline, ids) if args.codex_baseline else None
    agent, setup_hosts = harbor_agent(args, launch)
    folder_of = write_tasks(args, ids, digests, launch / "tasks")
    configuration = {
        "schema": "ouroboros.benchmark.programbench.configuration.v1", "tasks": ids,
        "harness": args.harness, "model": args.model, "effort": args.effort,
        "task_budget_usd": args.task_budget_usd, "cpus": args.cpus, "memory_mb": args.memory_mb,
        # Every launch writes these files anew, so they count by content and the entry without its folder.
        "agent": agent_configuration(agent, launch), "setup_hosts": setup_hosts,
        "agent_files_sha256": tree_sha256(launch / "agent"), "task_files_sha256": tree_sha256(launch / "tasks"),
        "eval_cpus": args.eval_cpus,  # also the number of tests that run at once, so it can decide a slow test
        "pins": {"programbench": PROGRAMBENCH_COMMIT, "harbor": HARBOR_COMMIT, "hidden_tests": TESTS_REVISION},
        **({"source_commit": manifest["source"].get("head") or "", "source_edits_sha256":
            manifest["source"].get("tracked_diff_sha256") or ""} if args.harness == "ouroboros" else {}),
    }
    manifest["extra"]["configuration"] = configuration
    final.checkpoint("planned")
    (launch / "cleanroom.compose.yaml").write_text(CLEANROOM_COMPOSE, encoding="utf-8")
    job_path = launch / "harbor_job.json"
    solve = [args.harbor_bin, "run", "-c", str(job_path), "-y"]

    def left(trials: Mapping[str, list[results.Trial]]) -> list[str]:
        return [iid for iid in ids if iid in args.retry_task or not results.answering(trials[iid])]

    def place(trials: Mapping[str, list[results.Trial]]) -> dict[str, tuple[str, str]]:
        return {iid: results.place_answer(answer, run / "official" / iid, run / "superseded")
                for iid, attempts in trials.items() if (answer := results.answering(attempts))}

    if args.dry_run:
        bind_run(run, configuration, write=False)
        todo = left(results.read_trials(run, folder_of))
        write_json(job_path, harbor_job(args, launch, [folder_of[iid] for iid in todo], agent, setup_hosts))
        print(plan(args, ids, todo, launch, [solve, evaluation_command(args, run, ids)[:3]]))
        if todo and (problem := pricing_problem(args)):
            print(f"  before starting: {problem}")
        final["outcome"] = "dry_run"
        return 0
    with only_launch(run) as lock:
        bind_run(run, configuration, write=False)
        if args.score_only and not (run / CONFIGURATION).is_file():
            raise Refused("configuration", "--score-only needs an existing run")
        trials = results.read_trials(run, folder_of)
        todo = [] if args.score_only else left(trials)
        if todo and (problem := key_problem(args)):
            raise Refused("key", problem)
        if todo and (problem := pricing_problem(args)):
            raise Refused("pricing", problem)
        bind_run(run, configuration)
        placed = place(trials)  # also shows that the folder can take answers, before anything is spent
        if todo:
            # Serialize jobs under the run lock. Harbor can die after the answer and before its finished_at.
            previous = (trial.job_number for attempts in trials.values() for trial in attempts)
            manifest["extra"]["job_number"] = max(previous, default=0) + 1
            final.checkpoint("solving")
            write_json(job_path, harbor_job(args, launch, [folder_of[iid] for iid in todo], agent, setup_hosts))
            print(plan(args, ids, todo, launch, [solve]), flush=True)
            final["harbor_exit_code"] = call(solve, lock, child_environment(
                api_key_name(args), repo if args.harness == "ouroboros" else None), len(todo), launch)
            trials = results.read_trials(run, folder_of)
            placed = place(trials)
        if not args.no_eval:
            final.update(judge(args, run, [iid for iid, (digest, _) in placed.items() if digest], digests, lock))
        report = make_report(args, run, launch, trials, placed, configuration)
        if reference and report["complete"]:
            report["paired"] = {"reference": str(args.compare), **results.paired_gate(report, *reference)}
            if baseline:
                report["codex"] = {"reference": str(args.codex_baseline),
                                   **results.paired_gate(report, *baseline, shared_only=True)}
                if results.is_gate_pair(report):
                    report["gate_passed"] = report["paired"]["passed"] and report["codex"]["passed"]
        write_json(launch / "report.json", report)
        write_json(run / "report.json", report)
        record_rows(run, launch, report, judged="official_exit_code" in final)
    print(results.summary(report))
    missing = [iid for iid, row in report["tasks"].items() if row["state"] in ("no_answer", "not_evaluated")
               and not (args.no_eval and row["answer_sha256"])]
    final.update(outcome="incomplete" if missing else "answered" if args.no_eval else "completed",
                 exit_code=1 if missing else 0, report=str(launch / "report.json"))
    return final["exit_code"]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_arguments(argv)
    repo = pathlib.Path(args.repo_dir).expanduser().resolve(strict=False)
    run = assert_outside_repo(run_root("programbench", args.run_id), repo)
    launch = claim_launch_folder(run / results.LAUNCHES / timestamp_run_id("launch"), exact=True)
    manifest_path = launch / "run_manifest.json"
    manifest = admit_benchmark_run(
        manifest_path, benchmark="programbench", run_root=run, repo_dir=repo, requested_task_ids=list(args.task),
        require_clean=not args.allow_dirty_seed, argv=[sys.argv[0], *(sys.argv[1:] if argv is None else argv)],
        dataset=f"programbench@{PROGRAMBENCH_COMMIT}", timeout_sec=AGENT_TIMEOUT_SEC,
        settings_authoritative_env=True, include_claude_sdk_defaults=False,
        harness={"name": args.harness, "model": args.model, "effort": args.effort, "harbor": HARBOR_VERSION},
        official_command=evaluation_command(args, run, [])[:3],
        output_paths={"launch": str(launch), "report": str(run / "report.json"),
                      "ledger": str(run / "result_index.jsonl")},
        extra={"outcome": "started", "launch": launch.name, "task_set": args.task_set,
               "n_concurrent": args.n_concurrent, "task_budget_usd": args.task_budget_usd,
               "retry_tasks": list(args.retry_task), "dry_run": args.dry_run})
    with finalize_run_manifest(manifest_path, manifest) as final:
        try:
            return run_admitted(args, repo, run, launch, manifest, final)
        except (Refused, SelectionError, results.ResultsError) as refused:
            stage = getattr(refused, "stage", "selection" if isinstance(refused, SelectionError) else "results")
            if "harbor_exit_code" in final or "official_exit_code" in final:
                final.update(outcome="incomplete", exit_code=1, reporting_problem=str(refused))
                print(f"report unavailable ({stage}): {refused}", file=sys.stderr)
                return 1
            final.update(outcome="refused", exit_code=2,
                         refusal={"stage": stage, "reason": str(refused), "exit_code": 2})
            print(f"refused ({stage}): {refused}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            final.update(outcome="interrupted", exit_code=130)
            print("interrupted: resume without --retry-task to avoid repeating finished attempts", file=sys.stderr)
            return 130


if __name__ == "__main__":
    # Forward supported stop requests through Ctrl-C cleanup, respecting inherited ignores such as nohup.
    for stop_signal in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if stop_signal is not None and signal.getsignal(stop_signal) != signal.SIG_IGN:
            signal.signal(stop_signal, signal.default_int_handler)
    raise SystemExit(main())
