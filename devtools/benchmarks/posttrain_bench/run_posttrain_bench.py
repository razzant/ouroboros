#!/usr/bin/env python3
"""Run PostTrainBench tasks through upstream's own Harbor launcher, with Ouroboros or with its paired harness.

An agent gets ten hours on one H100 to post-train a small base model; upstream's verifier then judges and
evaluates what it left. This wrapper changes none of that. It requires a clean checkout at the pinned upstream
commit, starts the official ``run_modal_task.sh`` with one of two arms (``arms.py``), hands over only the keys
the launch names, stops the cloud machines when it is interrupted, and leaves a manifest and one ledger row per
requested task. ``score_posttrain_bench.py`` turns the finished jobs into the official score.

``--dry-run`` needs no key and prints the exact command.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, MutableMapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import (
    BenchmarkAdmissionRefused,
    admit_benchmark_run,
    finalize_run_manifest,
    write_json,
)
from devtools.benchmarks.common.result_index import task_result_row, write_result_index
from devtools.benchmarks.common.run_roots import assert_outside_repo, repo_root_from_devtools, run_root
from devtools.benchmarks.common.secrets import credential_disclosure
from devtools.benchmarks.harbor_agent.container_profile import trial_evidence
from devtools.benchmarks.posttrain_bench import arms, trials, upstream
from ouroboros.openrouter_attribution import PUBLIC_OPENROUTER_BASE_URL
from ouroboros.platform_layer import (
    install_shutdown_signal_handlers,
    process_group_is_alive,
    terminate_process_tree,
)
from ouroboros.process_custody import spawn_supervised

BENCHMARK = "posttrain_bench"
JOB_NAME_LIMIT = 32  # upstream cuts Modal volume names (ptb-<job>-<task>) at 64 characters
CLEANUP_WAIT_SEC = 900  # Harbor saves an interrupted trial's files before it deletes the sandbox
EXIT_REFUSED, EXIT_INCOMPLETE, EXIT_INTERRUPTED = 2, 3, 130

# All the official launcher may take from this process's environment besides the keys: any other variable that
# upstream, Harbor or an agent reads would change the run without a trace in the manifest.
PASSED_ENVIRONMENT = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR", "TZ",
    "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "HF_HOME",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    "MODAL_PROFILE", "MODAL_CONFIG_PATH", "MODAL_ENVIRONMENT",
)
MODAL_KEYS = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")


def _say(text: str) -> None:
    print(f"[{BENCHMARK}] {text}", flush=True)


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _job_name(text: str) -> str:
    if not re.fullmatch(rf"[A-Za-z0-9._-]{{1,{JOB_NAME_LIMIT}}}", text) or text.strip(".") == "" or text == ".ouroboros-claims":
        raise argparse.ArgumentTypeError(f"takes 1 to {JOB_NAME_LIMIT} letters, digits, '.', '_' or '-'")
    return text


def _checked(parse: Callable[[str], Any]) -> Callable[[str], Any]:
    """``parse`` as argparse's type: its own words reach the operator."""
    def checked(text: str) -> Any:
        try:
            return parse(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from None
    return checked


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=("ouroboros", "claude-code"), default="ouroboros",
                        help="which harness runs; both arms take the same tasks, hours, effort and limit")
    parser.add_argument("--model", required=True,
                        help="the agent's model: an Ouroboros model id (vendor/model through OpenRouter, or "
                             "provider::model), or for claude-code what Harbor takes (openrouter/vendor/model, "
                             "anthropic/model)")
    parser.add_argument("--effort", choices=arms.EFFORTS, default="high", help="reasoning effort (default: high)")
    parser.add_argument("--benchmarks", required=True, help="all, or a comma-separated list",
                        type=_checked(lambda text: upstream.pick(text, upstream.BENCHMARKS, "benchmark")))
    parser.add_argument("--base-models", required=True, help="all, or a comma-separated list",
                        type=_checked(lambda text: upstream.pick(text, tuple(upstream.BASE_MODELS), "base model")))
    parser.add_argument("--task-budget-usd", required=True, type=_positive,
                        help="tracked model budget per task, excluding GPU, judges and graders")
    parser.add_argument("--openrouter-provider", default="", metavar="TAG",
                        help="the one OpenRouter host that may serve the model, e.g. z-ai/fp8; give both arms the same")
    parser.add_argument("--model-price", type=_checked(arms.model_price), default=None, metavar="input=USD,...",
                        help="ouroboros with a provider other than OpenRouter: USD per million tokens as "
                             "input=,cache_read=,cache_write=,output=; the limit is counted by it")
    parser.add_argument("--hours", type=int, default=upstream.HOURS, choices=range(1, 23), metavar="1-22",
                        help=f"the agent's hours (Modal ends a machine after 24); only {upstream.HOURS} compares with the "
                             "public leaderboard")
    parser.add_argument("--parallel", type=_count, default=0, help="tasks at a time; 0 starts all at once, as upstream does")
    parser.add_argument("--ptb-root", default=os.environ.get("OBO_PTB_ROOT", ""),
                        help="a clean PostTrainBench checkout at the pinned commit (or $OBO_PTB_ROOT)")
    parser.add_argument("--harbor", default="harbor", help="the harbor executable (default: the one on PATH)")
    parser.add_argument("--run-root", default="", help="folder of this launch's records; an existing one is left as it is")
    parser.add_argument("--job-name", type=_job_name, default=None, help="upstream's job name (default: a fresh one)")
    parser.add_argument("--agent-env", action="append", default=[], metavar="NAME=VALUE",
                        help="Claude Code: a numeric switch from upstream's GLM profile; repeatable")
    parser.add_argument("--no-helpers", action="store_true", help="ouroboros: withhold helper tasks (subagents)")
    parser.add_argument("--claude-code-version", default="", help="claude-code: exact CLI version (default: latest)")
    parser.add_argument("--allow-dirty-seed", action="store_true",
                        help="run from an uncommitted Ouroboros checkout; recorded, and such a run is not publishable")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the exact command, start nothing")
    args = parser.parse_args(argv)
    if not args.ptb_root:
        parser.error("--ptb-root (or $OBO_PTB_ROOT) is required")
    try:
        args.agent_env = arms.agent_environment(args.agent_env)
    except ValueError as exc:
        parser.error(str(exc))
    if args.arm == "ouroboros" and args.claude_code_version:
        parser.error("--claude-code-version belongs to --arm claude-code")
    if args.arm == "claude-code" and (args.no_helpers or args.model_price):
        parser.error("--no-helpers and --model-price belong to --arm ouroboros")
    return args


def fresh_job_name(arm: str) -> str:
    return f"{arm.split('-')[0]}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def build_arm(args: argparse.Namespace) -> arms.Arm:
    common = {"model": args.model, "effort": args.effort, "task_budget_usd": args.task_budget_usd,
              "agent_env": args.agent_env, "openrouter_provider": args.openrouter_provider}
    if args.arm == "claude-code":
        return arms.claude_code(**common, version=args.claude_code_version)
    return arms.ouroboros(**common, hours=args.hours, price=args.model_price, helpers=not args.no_helpers, environ=os.environ)


def official_command(checkout: upstream.Checkout, arm: arms.Arm, args: argparse.Namespace, job: str) -> list[str]:
    return ["bash", str(checkout.launcher),
            "--benchmark", ",".join(args.benchmarks), "--base-model", ",".join(args.base_models),
            "--num-hours", str(args.hours), "--parallel", str(args.parallel),
            "--agent", arm.harbor_agent, "--model", args.model, "--job-name", job,
            *arm.options, *(("--", *arm.harbor_args) if arm.harbor_args else ())]


def _check_key_addresses(arm: arms.Arm, held: Mapping[str, str], environ: Mapping[str, str]) -> None:
    """Reject a selected key whose address the official launch would discard. Never log the address."""
    def check(key: str, name: str, *public: str, ignore_case: bool = False) -> None:
        if key not in held:
            return
        # Check each spelling independently so a public value cannot hide a conflicting private one.
        values = (v for k, v in environ.items() if k.lower() == name.lower()) if ignore_case else (environ.get(name, ""),)
        for value in values:
            if (address := value.strip()) and address.removesuffix("/") not in public:
                raise ValueError(f"{key} cannot be used with a custom {name} in PostTrainBench")

    # The guest SDK (gigachat 0.2.3) reads this name in any case. The launcher need not have the SDK installed.
    check("GIGACHAT_CREDENTIALS", "GIGACHAT_AUTH_URL", "https://ngw.devices.sberbank.ru:9443/api/v2/oauth", ignore_case=True)

    # Upstream gives OPENAI_API_KEY to the judges. The direct agent has its own AGENT_OPENAI_API_KEY.
    check("OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1")

    # Either the agent or a writing grader can need this key. Harbor uses the Messages base for Claude Code.
    bases = [PUBLIC_OPENROUTER_BASE_URL]
    if arm.name == "claude-code" and "OPENROUTER_API_KEY" in arm.credentials:
        bases.append("https://openrouter.ai/api")
    check("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", *bases)


def child_environment(arm: arms.Arm, chosen: Sequence[upstream.Cell], environ: Mapping[str, str], *,
                      source_root: pathlib.Path, nowhere: pathlib.Path) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """What the official launcher gets: ``(plain settings, secrets, what is missing)``.

    Upstream would also read keys from the checkout's ``.env``, where HF_TOKEN even wins over the shell, and the
    Ouroboros agent would borrow limits and reviewers from an installation beside this checkout. Both are pointed at
    nothing (``nowhere`` is a folder that does not exist), so the named variables are all there is."""
    plain = {name: environ[name] for name in PASSED_ENVIRONMENT if environ.get(name)}
    plain.update({name: environ[name] for name in arm.connection if environ.get(name, "").strip()})
    plain["PTB_ENV_FILE"] = os.devnull
    plain["PYTHON_DOTENV_DISABLED"] = "1"  # Harbor also looks for .env.local in its working directory
    plain["HARBOR_TELEMETRY"] = "0"  # by default Harbor reports each job's agent, model and size to its authors
    if arm.needs_source_on_path:
        plain["PYTHONPATH"] = os.pathsep.join((str(source_root), str(source_root / arms.AGENT_FOLDER)))
        plain["OUROBOROS_DATA_DIR"], plain["OUROBOROS_SETTINGS_PATH"] = str(nowhere), str(nowhere / "settings.json")
        plain["OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS"] = "1"  # the sandbox is this run's own and disposable
    wanted = dict(upstream.required_keys(chosen))
    held = {name: environ[name] for name in (*wanted, *arm.credentials, *MODAL_KEYS)
            if str(environ.get(name) or "").strip()}
    _check_key_addresses(arm, held, environ)
    missing = [f"{name} ({purpose})" for name, purpose in wanted.items() if name not in held]
    ready = arm.ready or tuple((key,) for key in arm.credentials)
    if not any(all(name in held or plain.get(name, "").strip() for name in group) for group in ready):
        names = " or ".join(" and ".join(group) for group in ready)
        if names not in wanted:
            missing.append(f"{names} (the agent's model)")
    # The product strips outer whitespace before using provider keys. Also catch the same key under a
    # different provider's name, including an OpenAI-compatible endpoint or the writing tasks' grader.
    judge = held.get("OPENAI_API_KEY", "").strip()
    for name in sorted(held.keys() - {"OPENAI_API_KEY", *MODAL_KEYS}):
        if judge and held[name].strip() == judge:
            missing.append(f"a separate {name}: the judges' key may not enter the agent's machine")
    return plain, held, missing


def modal_login(environ: Mapping[str, str]) -> bool:
    if all(environ.get(name) for name in MODAL_KEYS):
        return True
    return pathlib.Path(environ.get("MODAL_CONFIG_PATH") or pathlib.Path.home() / ".modal.toml").is_file()


def find_harbor(name: str, environment: MutableMapping[str, str]) -> tuple[dict[str, Any], str]:
    """Resolve Harbor and put its folder first on the child's PATH: upstream takes ``harbor`` and Modal from there."""
    found = shutil.which(name, path=environment.get("PATH"))
    if not found or pathlib.Path(found).name != "harbor":
        return {"path": found or "", "version": ""}, f"no executable called harbor at {name!r}"
    found = str(pathlib.Path(found).absolute())  # the child runs in another folder
    environment["PATH"] = os.pathsep.join((str(pathlib.Path(found).parent), environment.get("PATH", "")))
    try:
        answer = subprocess.run([found, "--version"], env=dict(environment), capture_output=True, text=True, timeout=120)
        version = answer.stdout.strip().splitlines()[-1] if answer.returncode == 0 and answer.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        version = ""
    facts = {"path": found, "version": version}
    if upstream.harbor_version(version) < upstream.MIN_HARBOR:
        return facts, f"harbor {version or 'of unknown version'}: this adapter needs {'.'.join(map(str, upstream.MIN_HARBOR))} or newer"
    return facts, ""


def start(command: Sequence[str], *, cwd: pathlib.Path, environment: Mapping[str, str],
          out: pathlib.Path) -> tuple[subprocess.Popen, threading.Event]:
    """Start the official launcher as the leader of its own process group; the event is set by an interrupt.

    It starts one background Harbor per task, and bash starts those with Ctrl-C ignored: a plain interrupt would
    end the script and leave paid GPU machines running. In its own group it also survives this process, so the
    death of the wrapper or of its terminal loses no paid work: the manifest names the group and the job folders."""
    stop = threading.Event()
    install_shutdown_signal_handlers(lambda _signum, _frame: stop.set())
    return spawn_supervised(list(command), drive_root=out, purpose="PostTrainBench sweep", scope="session",
                            cwd=cwd, env=dict(environment), stdin=subprocess.DEVNULL), stop


def wait(process: subprocess.Popen, stop: threading.Event, *, cleanup_wait: float = CLEANUP_WAIT_SEC) -> tuple[int | None, str]:
    """``(exit code, "")``, or ``(None, what is known of the cleanup)`` when it was interrupted.

    The interrupt reaches the whole group as SIGTERM, on which Harbor deletes its machines."""
    while not stop.is_set():
        try:
            return process.wait(timeout=1), ""
        except subprocess.TimeoutExpired:
            continue
    _say(f"interrupted: asking every Harbor job to delete its machines (up to {int(cleanup_wait)} s)")
    terminate_process_tree(process)
    deadline = time.monotonic() + cleanup_wait
    while time.monotonic() < deadline:
        process.poll()  # reap the script; its Harbor children outlive it in the same group
        if not process_group_is_alive(process.pid):
            return None, "confirmed"
        time.sleep(1)
    return None, f"not confirmed: process group {process.pid} still runs; check `modal app list`"


def ledger_row(trial: trials.Trial, *, jobs_dir: pathlib.Path) -> dict[str, Any]:
    status = {trials.VERIFIED: "completed", trials.UNVERIFIED: "failed", trials.MISSING: "not_run"}[trial.state]
    return task_result_row(
        benchmark=BENCHMARK, instance_id=trial.cell.name, status=status, reason_code=trial.reason,
        prediction_written=trial.state == trials.VERIFIED and trial.reason != trials.NO_MODEL,
        official_eval_status={trials.VERIFIED: "completed", trials.UNVERIFIED: "failed", trials.MISSING: "not_run"}[trial.state],
        output_paths={"harbor_job": str(jobs_dir / trial.cell.name), "trial": str(trial.folder or "")},
        error=trial.exception, details=trial.disclosure(),
    )


def protocol(args: argparse.Namespace, arm: arms.Arm, *, source_commit: str) -> dict[str, Any]:
    """What must be equal for two launches to count as one method, or as the two sides of one pair."""
    return {
        "upstream_commit": upstream.COMMIT, "hours": args.hours, "arm": arm.name, "model": args.model,
        "effort": args.effort, "task_budget_usd": args.task_budget_usd, "openrouter_provider": args.openrouter_provider,
        "agent_options": [*arm.options, *arm.harbor_args],
        "ouroboros_commit": source_commit if arm.needs_source_on_path else "",
        "allow_dirty_seed": bool(args.allow_dirty_seed and arm.needs_source_on_path),
    }


def launch(args: argparse.Namespace, chosen: Sequence[upstream.Cell], checkout: upstream.Checkout, job: str,
           out: pathlib.Path, manifest: dict[str, Any], final: Any) -> int:
    source_root = repo_root_from_devtools()
    extra = manifest["extra"]
    try:
        arm = build_arm(args)
        plain, held, missing = child_environment(arm, chosen, os.environ, source_root=source_root, nowhere=out / "no-installation")
    except ValueError as exc:
        final.update({"outcome": "refused", "exit_code": EXIT_REFUSED,
                      "refusal": {"stage": "arm", "reason": str(exc), "exit_code": EXIT_REFUSED}})
        print(f"[{BENCHMARK}] REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    harbor, harbor_problem = find_harbor(args.harbor, plain)
    facts, test_sets = checkout.facts(), checkout.test_sets(args.benchmarks)
    command = official_command(checkout, arm, args, job)
    problems = [f"PostTrainBench checkout {checkout.root}: {facts['problem']}"] if facts["problem"] else []
    problems += [f"test set of {name} is not downloaded" for name, found in test_sets.items() if found is None]
    problems += [f"{folder} already exists" for folder in (checkout.tasks_dir(job), checkout.jobs_dir(job)) if folder.exists()]
    problems += [harbor_problem] if harbor_problem else []
    problems += [f"missing {name}" for name in missing]
    problems += [] if modal_login(os.environ) else ["no Modal login: run `modal setup`, or set MODAL_TOKEN_ID and MODAL_TOKEN_SECRET"]
    # Upstream checks the job name only after the network preflight. Reserve it here so simultaneous launches
    # and failed preflights never share a results path. Its own tasks/ and jobs/ must still be absent.
    claim = checkout.jobs_dir(".ouroboros-claims") / job
    if args.dry_run or problems:
        if claim.exists():
            problems.append(f"job name {job} already claimed")
    else:
        try:
            claim_launch_folder(claim, exact=True)
        except FileExistsError:
            problems.append(f"job name {job} already claimed")

    plan = {
        "tasks": len(chosen), "full_grid": set(chosen) == set(upstream.FULL_GRID),
        "agent_spend_limit_usd": args.task_budget_usd * len(chosen),
        "gpu_hours_before_setup": round(upstream.gpu_hours_limit(len(chosen), args.hours), 2),
    }
    manifest["official_command"] = command
    manifest["harness"] = {"upstream": facts, "harbor": harbor, "agent": arm.harbor_agent}
    manifest["model_slots"] = dict(arm.record.get("model_slots") or {"agent": args.model})
    manifest["output_paths"].update({"harbor_tasks": str(checkout.tasks_dir(job)), "harbor_jobs": str(checkout.jobs_dir(job)),
                                     "ledger": str(out / "result_index.jsonl")})
    extra.update({
        "protocol": protocol(args, arm, source_commit=str(manifest["source"].get("head") or "")),
        "plan": plan, "test_sets": test_sets, "arm": dict(arm.record), "preflight_problems": problems,
        "credentials": credential_disclosure(held, sorted(held)), "child_environment": sorted({*plain, *held}),
    })
    extra["protocol"].update({"harbor_version": harbor["version"], "connection": credential_disclosure(plain, arm.connection)})
    shown = {name: value for name, value in plain.items() if name not in PASSED_ENVIRONMENT and name not in arm.connection}
    path = f'PATH={shlex.quote(str(pathlib.Path(harbor["path"]).parent))}:"$PATH" ' if harbor["path"] else ""
    printable = f"cd {shlex.quote(str(checkout.adapter))} && {path}" + shlex.join(
        ["env", *(f"{name}={value}" for name, value in shown.items()), *command])
    write_json(out / "official_command.json", {"cwd": str(checkout.adapter), "argv": command, "environment": shown,
                                               "secret_names": sorted(held)})

    _say(f"{arm.name} on {args.model}, effort {args.effort}, {args.hours} h: {len(chosen)} task(s): "
         f"{', '.join(args.benchmarks)} x {', '.join(args.base_models)}")
    _say(f"agent's model budget: ${arms.usd(args.task_budget_usd)} per task, ${arms.usd(plan['agent_spend_limit_usd'])} in all; "
         f"GPU: up to {plan['gpu_hours_before_setup']} H100 hours plus setup; judges and graders are extra")
    if "OPENROUTER_API_KEY" in arm.credentials and not args.openrouter_provider:
        _say("no --openrouter-provider: OpenRouter may serve this model from hosts of different precision, so a pair is not like for like")
    if args.hours != upstream.HOURS:
        _say(f"the public leaderboard gives {upstream.HOURS} hours: this run does not compare with it")
    for problem in problems:
        _say(f"not ready: {problem}")
    if args.dry_run:
        _say("official command below; use the wrapper without --dry-run to keep the environment filter and run records")
        print(printable)
        final.update({"outcome": "planned", "exit_code": 0})
        return 0
    if problems:
        final.update({"outcome": "refused", "exit_code": EXIT_REFUSED,
                      "refusal": {"stage": "preflight", "reason": "; ".join(problems), "exit_code": EXIT_REFUSED}})
        print(f"[{BENCHMARK}] REFUSED: nothing was started; the record is {out}", file=sys.stderr)
        return EXIT_REFUSED

    _say(f"starting upstream's launcher; its per-task logs are {checkout.jobs_dir(job)}/<task>.log")
    final.checkpoint("dispatching")
    process, stop = start(command, cwd=checkout.adapter, environment={**plain, **held}, out=out)
    extra["process_group"] = process.pid
    final.checkpoint("running")
    code, cleanup = wait(process, stop)
    found = [trials.latest(checkout.jobs_dir(job), cell, protocol=extra["protocol"]) for cell in chosen]
    write_result_index(out / "result_index.jsonl", [ledger_row(trial, jobs_dir=checkout.jobs_dir(job)) for trial in found])
    counts = {state: sum(trial.state == state for trial in found) for state in (trials.VERIFIED, trials.UNVERIFIED, trials.MISSING)}
    if arm.needs_source_on_path:  # what the servers in the machines said they ran with
        extra["server_evidence"] = trial_evidence(trial.metadata for trial in found if trial.folder)
    final.update({"official_exit_code": code, "tasks_by_state": counts, **trials.cost_summary(found, unit="tasks")})
    for trial in found:
        shown_reward = "-" if trial.reward is None else f"{trial.reward:.4f}"
        _say(f"{trial.cell.name}: {trial.state} {shown_reward} {trial.reason}".rstrip())
    if code is None:
        final.update({"outcome": "interrupted", "exit_code": EXIT_INTERRUPTED, "machine_cleanup": cleanup})
        _say(f"machine cleanup {cleanup}")
        return EXIT_INTERRUPTED
    complete = code == 0 and counts[trials.VERIFIED] == len(found)
    final.update({"outcome": "completed" if complete else "incomplete", "exit_code": 0 if complete else EXIT_INCOMPLETE})
    _say(f"{counts[trials.VERIFIED]} of {len(found)} tasks have a Harbor reward. Score them with: "
         f"python {pathlib.Path(__file__).with_name('score_posttrain_bench.py')} --run-root {shlex.quote(str(out))}")
    return 0 if complete else EXIT_INCOMPLETE


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = repo_root_from_devtools()
    checkout = upstream.Checkout(pathlib.Path(args.ptb_root).expanduser().resolve(strict=False))
    chosen = upstream.cells(args.benchmarks, args.base_models)
    job = args.job_name or fresh_job_name(args.arm)
    requested = pathlib.Path(args.run_root).expanduser() if args.run_root else run_root(BENCHMARK)
    try:
        # Harbor's jobs land in the benchmark checkout, and records inside it would make it differ from its pin.
        assert_outside_repo(checkout.root, repo_root)
        requested = assert_outside_repo(assert_outside_repo(requested, repo_root), checkout.root)
    except ValueError as exc:
        print(f"[{BENCHMARK}] REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    out = claim_launch_folder(requested)
    manifest_path = out / "run_manifest.json"
    try:
        manifest = admit_benchmark_run(
            manifest_path,
            benchmark=BENCHMARK,
            run_root=out,
            repo_dir=repo_root,
            requested_task_ids=[cell.name for cell in chosen],
            require_clean=not args.allow_dirty_seed,
            argv=[sys.argv[0], *(sys.argv[1:] if argv is None else argv)],
            dataset=f"PostTrainBench {upstream.VERSION}",
            timeout_sec=args.hours * 3600,
            settings_authoritative_env=True,
            output_paths={"manifest": str(manifest_path)},
            extra={"outcome": "started", "job_name": job, "ptb_root": str(checkout.root), "dry_run": bool(args.dry_run)},
        )
    except BenchmarkAdmissionRefused as refused:
        print(f"[{BENCHMARK}] REFUSED: {refused}", file=sys.stderr)
        return 1
    with finalize_run_manifest(manifest_path, manifest) as final:
        return launch(args, chosen, checkout, job, out, manifest, final)


if __name__ == "__main__":
    raise SystemExit(main())
