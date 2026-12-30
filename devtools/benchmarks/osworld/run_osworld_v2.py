#!/usr/bin/env python3
"""OSWorld 2.1 with Ouroboros living inside each task's VM, or its pair: official Codex on the same tasks and limits.

This launcher owns what surrounds the official code: admission, the one-release check, the guest's profile, the
command and environment, and a ledger with every requested task. Task setup, VMs, evaluation and result files belong to
the official runner (``v2_official/run_multienv_ouroboros.py``), which runs in OSWorld-V2's own Python environment.

One ``--run-root`` is one provenance and one task list. Launching it again continues it: scored tasks are kept."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import pathlib
import queue
import re
import signal
import subprocess
import sys
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import (
    BenchmarkAdmissionRefused,
    admit_benchmark_run,
    finalize_run_manifest,
    write_json,
)
from devtools.benchmarks.common.result_index import append_result_index
from devtools.benchmarks.common.run_roots import (
    assert_outside_repo,
    repo_root_from_devtools,
    safe_benchmark_id,
    timestamp_run_id,
)
from devtools.benchmarks.common.secrets import credential_disclosure
from devtools.benchmarks.osworld import v2_profile, v2_release, v2_results
from ouroboros.install_identity import acting_as
from ouroboros.platform_layer import SHUTDOWN_SIGNALS, file_lock_exclusive_nb, install_shutdown_signal_handlers
from ouroboros.process_custody import spawn_supervised
from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS

TASKS = tuple(f"{number:03d}" for number in range(1, 109))
REPO = repo_root_from_devtools()  # one checkout: this launcher, the runner it starts and the Ouroboros in the VM image
INSTALL = "/opt/osworld/ouroboros"  # where provision_v2_vm.sh puts this repository inside the VM image
RUNNER = REPO / "devtools" / "benchmarks" / "osworld" / "v2_official" / "run_multienv_ouroboros.py"
CLIENT_PASSWORD = "osworld-public-evaluation"  # the release's published VM password
OPENAI_API = "https://api.openai.com/v1"  # where Codex goes unless told otherwise

# What official code of this release may read from the operator's environment, by what a record may say about it.
# Settings can shape a result: their values are recorded and stay the same in every launch of one run root.
_SETTINGS = frozenset({
    *(f"OSWORLD_EVAL_MODEL_{name}" for name in (
        "PROVIDER", "NAME", "API_KEY_ENV", "BASE_URL", "TEMPERATURE", "MAX_OUTPUT_TOKENS", "RETRY_ATTEMPTS", "RETRY_DELAY",
        "IMAGE_DETAIL", "REASONING_EFFORT", "DEBUG")),
    *(f"OSWORLD_USER_SIM_{name}" for name in ("PROVIDER", "MODEL", "API_KEY_ENV", "BASE_URL", "TEMPERATURE", "MAX_TOKENS", "DEBUG")),
    "OPENAI_BASE_URL", "GITLAB_URL", "WEBSITE_HOST_SUFFIX",
    "OSWORLD_WEBSITE_TLS_VERIFY", "OSWORLD_STRICT_SETUP_TRANSPORT", "AWS_DEFAULT_REGION", "ENABLE_TTL", "DEFAULT_TTL_MINUTES"})
# Where the process runs and which account pays: the values are recorded and may differ between launches.
_PLACE = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
    "OSWORLD_FILE_BASE_URL", "PROXY_CONFIG_FILE", "OSWORLD_AWS_SSH_PRIVATE_KEY", "AWS_PROFILE", "AWS_REGION",
    "AWS_SUBNET_ID", "AWS_SECURITY_GROUP_ID", "AWS_KEY_NAME", "AWS_INSTANCE_NAME", "AWS_SCHEDULER_ROLE_ARN",
    "AWS_SCHEDULER_ROLE_NAME"})
# Anything else, every other AWS_* name included, may hold a credential: only its name and a fingerprint are recorded.
_CREDENTIALS = frozenset({
    "OSWORLD_EVAL_MODEL_API_KEY", "OSWORLD_USER_SIM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
    "CODEX_API_KEY", "GITLAB_PRIVATE_TOKEN"})
# Who sets each host-side model; the simulator takes from the judge what is not set for itself.
_HOST_MODELS = {"judge": ("OSWORLD_EVAL_MODEL",), "user simulator": ("OSWORLD_USER_SIM", "OSWORLD_EVAL_MODEL")}


def _address(value: str) -> str:
    """The command line is stored whole, so each address on it is checked, one that a later flag overrides too."""
    try:
        check_endpoints({"CODEX_BASE_URL": value})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--osworld-root", type=pathlib.Path, required=True, help="OSWorld-V2 checkout at tag osworld-v2.1")
    parser.add_argument("--osworld-python", type=pathlib.Path, help="its interpreter (default: <osworld-root>/.venv/bin/python)")
    parser.add_argument("--run-root", type=pathlib.Path, required=True, help="results of one provenance, outside this repository")
    parser.add_argument("--harness", choices=("ouroboros", "codex"), default="ouroboros")
    parser.add_argument("--model", required=True, help="Ouroboros: a priced route such as openai-compatible::gpt-6-luna "
                        "(gateway must report usage.cost). Codex: the id its endpoint expects, such as openai/gpt-6-luna")
    parser.add_argument("--base-url", type=_address, default="", help="Codex only: its Responses API endpoint (default: "
                        "CODEX_BASE_URL, as in the official runner, or https://api.openai.com/v1)")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="high")
    parser.add_argument("--ami", default="", help="VM image built with provision_v2_vm.sh")
    parser.add_argument("--website-checkout", default="", help="OSWorld-web checkout your website deployment was built from")
    parser.add_argument("--tasks", default="all", help="comma list of task ids; the default is all 108")
    parser.add_argument("--num-envs", type=int, default=1, help="VMs in parallel")
    parser.add_argument("--timeout-sec", type=int, default=7200, help="wall clock of one agent session (official Codex default)")
    parser.add_argument("--checkpoint-steps", default="", help="Ouroboros only: intermediate evaluations, e.g. 150,300. Each one "
                        "pauses the agent, so these runs are a series of their own")
    parser.add_argument("--per-task-cost-usd", type=float, default=50.0, help="Ouroboros only: spending cap of one task")
    parser.add_argument("--no-proxy", action="store_true", help="run without the residential proxy the official guide recommends")
    parser.add_argument("--retry-errors", default="", help="comma list of error kinds whose tasks run again. Only failures around "
                        "the agent: " + ", ".join(sorted(v2_results.RETRYABLE_ERRORS)))
    parser.add_argument("--dry-run", action="store_true", help="show what would run and what is missing; no key, no VM, no spend")
    return parser


def official_command(args: argparse.Namespace, *, plan: pathlib.Path) -> list[str]:
    """The official runner's own flags; no secret is among them."""
    codex = args.harness == "codex"
    return [
        str(args.osworld_python), str(RUNNER), str(plan),
        "--headless", "--provider_name", "aws", "--region", v2_release.REGION, "--snapshot_name", args.ami,
        "--aws_key_name", os.environ.get("AWS_KEY_NAME", ""), "--ssh_user", "user",
        "--ssh_private_key", os.path.abspath(os.path.expanduser(key)) if (key := os.environ.get("OSWORLD_AWS_SSH_PRIVATE_KEY")) else "",
        "--codex_transport", "ssh" if codex else "direct", "--client_password", CLIENT_PASSWORD,
        "--model", result_label(args), "--reasoning_effort", args.effort, "--base_url", args.base_url if codex else "unused",
        "--codex_timeout", str(args.timeout_sec), "--num_envs", str(args.num_envs),
        "--test_all_meta_path", str(args.run_root / "tasks.json"), "--eval_version", "v2",
        # Official code takes any file it finds in its cache, a half-written one of a stopped launch too: each launch has its own.
        "--result_dir", str(args.run_root / "official"), "--cache_dir", str(plan.parent / "cache"),
        "--save_model_eval_raw_info", "--trace_print", "off", "--no-enable_proxy" if args.no_proxy else "--enable_proxy",
    ]


def result_label(args: argparse.Namespace) -> str:
    """The model's folder in the official tree. Codex needs its real model id there, so ``vendor/model`` is two folders."""
    return args.model if args.harness == "codex" else "ouroboros-" + re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)


def official_environment(args: argparse.Namespace, environ: Mapping[str, str]) -> dict[str, str]:
    """What official code gets of the operator's environment, beside the key of the measured route. The judge and the simulated
    user find a key that the operator keeps in some variable under names that nobody else reads. Its own name would not do:
    Anthropic's client sends ANTHROPIC_AUTH_TOKEN along with every request, whoever it is for, and CODEX_API_KEY is the agent's."""
    passed = _SETTINGS | _PLACE | _CREDENTIALS
    env = {key: value.strip() if key in _CREDENTIALS else value
           for key, value in environ.items() if key in passed or key.startswith("AWS_")}
    for model in _HOST_MODELS["user simulator"]:
        if name := env.get(f"{model}_API_KEY_ENV"):
            env.update({f"{model}_API_KEY_ENV": f"{model}_NAMED_KEY", f"{model}_NAMED_KEY": environ.get(name, "").strip()})
    settle_simulated_user(env)
    # The official process changes working directory. Use the same files at preflight and at execution.
    for key in ("OSWORLD_FILE_BASE_URL", "PROXY_CONFIG_FILE", "OSWORLD_AWS_SSH_PRIVATE_KEY"):
        if env.get(key) and "://" not in env[key]:
            env[key] = str(pathlib.Path(env[key]).expanduser().resolve())
    # A termination schedule bounds the bill of a VM whose launcher died. Without a role of the operator's own for it,
    # official code creates or rewrites one in their AWS account.
    role = env.get("AWS_SCHEDULER_ROLE_ARN", "").strip()
    if "AWS_SCHEDULER_ROLE_ARN" in env:
        env["AWS_SCHEDULER_ROLE_ARN"] = role
    env["ENABLE_TTL"] = env.get("ENABLE_TTL", "true" if role else "false").strip().lower()
    env.setdefault("DEFAULT_TTL_MINUTES", str(120 + 5 * args.timeout_sec // 60))  # setup, up to five phases, evaluation
    return {**env, "AWS_REGION": v2_release.REGION, "AWS_INSTANCE_NAME": f"osworld21-{args.harness}-{args.run_root.name}",
            "OSWORLD_PRESERVE_VM_CLOCK": "true", "OSWORLD_BENCHMARK_RELEASE": v2_release.RELEASE, "PYTHONUNBUFFERED": "1",
            "OSWORLD_CLIENT_PASSWORD": CLIENT_PASSWORD,  # the official guide exports it: a task may read it there
            **({} if args.harness == "codex" else {"CODEX_API_KEY": "unused"})}  # the official runner insists on a value


def settle_simulated_user(env: dict[str, str]) -> None:
    """Write down whose key the simulated user has. Official code looks for its provider, key and address one by one: in its own
    settings, in the config of a task, which may name a provider and a key variable, in the judge's and in ``OPENAI_*``. So a
    task could send the judge's key elsewhere, and the judge's own key goes before a variable that the simulator names."""
    user, judge = _HOST_MODELS["user simulator"]
    provider = env[f"{user}_PROVIDER"] = env.get(f"{user}_PROVIDER") or env.get(f"{judge}_PROVIDER") or "openai"
    held = {place: env.get(f"{place}_API_KEY") or env.get(env.get(f"{place}_API_KEY_ENV", "")) for place in (user, judge, "OPENAI")}
    if held[user]:
        env[f"{user}_API_KEY"] = held[user]
    elif provider != "bedrock" and not any(env.get(f"{user}_{part}") for part in ("API_KEY_ENV", "BASE_URL")):
        giver = judge if held[judge] or env.get(f"{judge}_BASE_URL") else "OPENAI"
        if held[giver] and _kin(provider) == _kin(env.get(f"{giver}_PROVIDER") or "openai"):  # with the address that goes with it
            env.update({f"{user}_API_KEY": held[giver], **({f"{user}_BASE_URL": at} if (at := env.get(f"{giver}_BASE_URL")) else {})})


def _kin(provider: str) -> str:
    """Providers whose keys are the same thing to official code."""
    return {"openai_compatible": "openai", "claude": "anthropic", "google": "gemini"}.get(provider, provider)


def host_model_gap(env: Mapping[str, str], role: str, environ: Mapping[str, str]) -> str:
    """What must still be set before official code may hold the key of the judge or the simulated user; "" when nothing.

    Official code (``desktop_env/evaluators/model_client._build_config``) looks for the provider, the key and the address one
    by one: among the model's own settings, then the judge's, then OPENAI_*, and without an address the client of a provider takes
    one of its own accord. So a key could go to an address it was not given for. Here it must stand beside the address that gets
    it, or go to its provider's own. In that case no variable of the operator's ``environ`` may hold an address under the name of
    the provider or of the key's own variable: nobody could tell which of the two is meant. MINIMAX_* is not passed on: that
    provider is set up like any other."""
    places = (*_HOST_MODELS[role], "OPENAI")
    own = places[0]
    provider = next((env[f"{place}_PROVIDER"] for place in places if env.get(f"{place}_PROVIDER")), "openai")
    kind = _kin(provider)
    if kind in ("gemini", "bedrock") and env.get(f"{own}_BASE_URL"):
        return f"no {own}_BASE_URL: the official {provider} client takes no address"
    if kind == "bedrock":
        return ""  # it uses the AWS login
    key = next((place for place in places if env.get(f"{place}_API_KEY") or env.get(f"{place}_API_KEY_ENV")), "")
    issuer = provider if key == own else env.get(f"{key}_PROVIDER") or "openai"
    if not key or _kin(issuer) != kind:
        return f"{own}_API_KEY, a key of {provider}"
    held_by = "" if environ.get(f"{key}_API_KEY", "").strip() else environ.get(f"{key}_API_KEY_ENV", "")
    if held_by and not env.get(f"{key}_NAMED_KEY"):  # what the operator had there; the name itself may be a pasted key
        return f"the variable that {key}_API_KEY_ENV names: it is not set"
    address = next((place for place in places if env.get(f"{place}_BASE_URL")), "")
    if provider == "openai_compatible" and not address:
        return f"{own}_BASE_URL, the address of its gateway"
    itself = {"openai": OPENAI_API, "anthropic": "https://api.anthropic.com"}.get(kind)  # where its client goes anyway: no other address
    names = {provider.upper(), kind.upper(), held_by.removesuffix("_API_KEY")} - {"", "OPENAI"}  # OPENAI is a dialect too
    other = next((variable for variable, value in sorted(environ.items())
                  if value and value.rstrip("/") != itself and (variable.endswith("_BASE_URL") or variable == "GITLAB_URL") and (
                      held_by.startswith(variable.removesuffix("URL").removesuffix("BASE_"))  # X_BASE_URL beside X_API_KEY or X_TOKEN
                      or variable not in _SETTINGS | _PLACE and any(f"_{name}_" in f"_{variable}" for name in names))), "")
    if kind == "gemini":
        return f"no {other} beside its key: the official {provider} client takes no address" if other else ""
    if other and not address:
        return f"{own}_BASE_URL: {other} holds an address too, so say whether {key}_API_KEY belongs there or to {provider} itself"
    if address in (key, ""):
        return ""
    return f"{own}_{'API_KEY' if address == own else 'BASE_URL'}: official code would send {key}_API_KEY to {address}_BASE_URL"


def check_endpoints(values: Mapping[str, str]) -> None:
    """Endpoint addresses become arguments, provenance and HTTP logs. Credentials belong in separate variables."""
    for key, value in values.items():
        if not value or not (key.endswith("_URL") or key.startswith("AWS_ENDPOINT_URL_")):
            continue
        if key == "OSWORLD_FILE_BASE_URL" and "://" not in value:  # local mirror
            continue
        try:
            url = urlsplit(value)
            if url.scheme in {"http", "https"} and url.hostname and url.username is None and not url.query and not url.fragment:
                continue
        except ValueError:
            pass
        raise ValueError(f"{key} must be an HTTP(S) endpoint without a login, query or fragment")


def public_values(env: Mapping[str, str], names: Iterable[str]) -> dict[str, str]:
    return {key: env[key] for key in sorted(env.keys() & set(names))}


def public_environment(env: Mapping[str, str]) -> dict[str, Any]:
    """The passed environment for the record: known public values as they are, everything else as a fingerprint."""
    values = public_values(env, _SETTINGS | _PLACE)
    return {"values": values, "secrets": credential_disclosure(dict(env), sorted(env.keys() - values.keys()))}


def missing_requirements(args: argparse.Namespace, env: Mapping[str, str], connection: Mapping[str, str],
                         release: Mapping[str, Any]) -> list[str]:
    """What a real run still needs. A dry run prints it; a real run refuses."""
    missing = [f"release {name}: {part['problem']}" for name, part in release["parts"].items() if part["problem"]]
    if env["ENABLE_TTL"] == "true" and not env.get("AWS_SCHEDULER_ROLE_ARN"):
        missing.append("ENABLE_TTL=true requires an explicit AWS_SCHEDULER_ROLE_ARN")
    if env["ENABLE_TTL"] not in {"true", "false"} or not env["DEFAULT_TTL_MINUTES"].isdecimal() or int(env["DEFAULT_TTL_MINUTES"]) < 1:
        missing.append("ENABLE_TTL must be true or false and DEFAULT_TTL_MINUTES a positive integer")
    missing += [f"environment variable {name}" for name in (
        "AWS_SUBNET_ID", "AWS_SECURITY_GROUP_ID", "AWS_KEY_NAME", "OSWORLD_AWS_SSH_PRIVATE_KEY",
        *(("GITLAB_URL", "GITLAB_PRIVATE_TOKEN") if args.tasks == "all" or env.get("GITLAB_PRIVATE_TOKEN") else ()),
        *(("CODEX_API_KEY",) if args.harness == "codex" else ())) if not env.get(name)]
    if env.get("OSWORLD_AWS_SSH_PRIVATE_KEY") and not pathlib.Path(env["OSWORLD_AWS_SSH_PRIVATE_KEY"]).expanduser().is_file():
        missing.append("OSWORLD_AWS_SSH_PRIVATE_KEY must name an existing private key file")
    if args.harness == "ouroboros" and not connection:
        missing.append(f"a provider key for {args.model}. A gateway is openai-compatible:: with OPENAI_COMPATIBLE_API_KEY and "
                       "OPENAI_COMPATIBLE_BASE_URL. For any other route X_API_KEY does not count while an X_..._BASE_URL is set")
    environ = {**os.environ, **({"CODEX_BASE_URL": args.base_url} if args.base_url else {})}  # where the key CODEX_API_KEY goes
    missing += [f"for the {role}: {gap}" for role in _HOST_MODELS if (gap := host_model_gap(env, role, environ))]
    if not args.ami:
        missing.append("--ami: a VM image built with provision_v2_vm.sh")
    if not args.osworld_python.is_file():
        missing.append(f"{args.osworld_python}: run `uv sync --frozen` in the OSWorld-V2 checkout")
    if not args.no_proxy:
        proxies = pathlib.Path(env.get("PROXY_CONFIG_FILE", "")).resolve()
        if (not proxies.is_file() or proxies.is_relative_to(args.osworld_root)
                or "your_username" in proxies.read_text(encoding="utf-8", errors="replace")):
            missing.append("PROXY_CONFIG_FILE: your proxy list, kept outside the OSWorld-V2 checkout; or --no-proxy")
    return missing


def provenance(args: argparse.Namespace, tasks: list[str], env: Mapping[str, str], release: Mapping[str, Any],
               source_commit: str) -> dict[str, Any]:
    """Everything that may not change between two launches of one run root."""
    ouroboros = args.harness == "ouroboros"
    proxy = pathlib.Path(env.get("PROXY_CONFIG_FILE", ""))
    return {
        "release": {**release, "parts": {name: part["expected"] for name, part in release["parts"].items()}},
        "tasks": tasks, "harness": args.harness, "model": args.model, "base_url": "" if ouroboros else args.base_url,
        "effort": args.effort, "timeout_sec": args.timeout_sec, "ami": args.ami, "proxy": not args.no_proxy,
        "checkpoint_steps": args.checkpoint_steps, "per_task_cost_usd": args.per_task_cost_usd if ouroboros else None,
        "launcher_and_ouroboros_commit": source_commit,
        "proxy_config_sha256": hashlib.sha256(proxy.read_bytes()).hexdigest() if not args.no_proxy and proxy.is_file() else "",
        "environment": public_values(env, _SETTINGS),  # the judge, the simulated user, GitLab and how they are reached
    }


def spending(args: argparse.Namespace, tasks: list[str], env: Mapping[str, str]) -> dict[str, Any]:
    """What bounds the bill, said before the start."""
    capped = args.harness == "ouroboros"
    return {
        "agent": (f"Ouroboros budget {args.per_task_cost_usd:g} USD per task at runtime prices, shared across phases. "
                  "Allow for in-flight calls and retries. Set a hard limit on the key.") if capped
        else f"NO cost cap: Codex is bounded only by {args.timeout_sec} s per phase; set a limit on its key",
        "judge_and_user_simulator": "NO cost cap: set a limit on their keys",
        "cloud": f"{args.num_envs} VMs at a time (t3.2xlarge unless a task names a type), named {env['AWS_INSTANCE_NAME']}; " + (
            f"termination requested after {env['DEFAULT_TTL_MINUTES']} min. Check AWS for any remaining VMs"
            if env["ENABLE_TTL"].lower() == "true" and env.get("AWS_SCHEDULER_ROLE_ARN")
            else "nothing here assures their end if this launcher is killed: set AWS_SCHEDULER_ROLE_ARN, or check for VMs of that name"),
    }


def tell(text: str, stream: Any = None) -> None:
    """Say it if somebody still listens. After Ctrl+C ``tee`` is gone, and a terminal can be closed. Neither may cost a stop or
    spoil a record, and the records hold all of this anyway."""
    with contextlib.suppress(Exception):
        print(text, file=stream or sys.stdout, flush=True)


def run_official(command: list[str], *, cwd: pathlib.Path, env: Mapping[str, str], log: pathlib.Path, lock: int) -> int:
    """Run the official code to its end. Its own handler closes every VM, so a stop is passed on and waited for.

    The handler only notes the stop, from before the child exists. The note wakes this loop at once, which passes it on: nothing
    can get in between, and a second one does not interrupt the closing of the VMs. The child shares the run root's ``lock``:
    even if this launcher is killed, no second launch joins its VMs."""
    stops: queue.SimpleQueue[int] = queue.SimpleQueue()  # made for this: its ``put`` may interrupt its own ``get``
    previous = {name: signal.getsignal(name) for name in SHUTDOWN_SIGNALS}
    install_shutdown_signal_handlers(lambda number, _frame: stops.put(number))
    try:
        with log.open("wb") as output, acting_as(log.parent):
            process = spawn_supervised(command, drive_root=log.parent, purpose="osworld-official-runner", scope="session",
                                       cwd=cwd, env=dict(env), stdout=output, stderr=subprocess.STDOUT, pass_fds=(lock,))
            passed_on = False
            while process.poll() is None:
                try:
                    stops.get(timeout=1)
                except queue.Empty:
                    continue
                if not passed_on:
                    process.terminate()
                    passed_on = True
                    tell("stopping: the VMs are closed first. Killing this launcher instead would leave them running.", sys.stderr)
            return process.returncode
    finally:
        for name, handler in previous.items():
            signal.signal(name, handler)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.osworld_root = args.osworld_root.expanduser().resolve(strict=False)
    args.osworld_python = (args.osworld_python or args.osworld_root / ".venv" / "bin" / "python").expanduser().absolute()
    args.run_root = assert_outside_repo(args.run_root, REPO)
    assert_outside_repo(args.run_root, args.osworld_root)
    if args.website_checkout:
        assert_outside_repo(args.run_root, pathlib.Path(args.website_checkout))
    tasks = list(TASKS) if args.tasks == "all" else sorted({task.strip() for task in args.tasks.split(",")})
    retry = frozenset(filter(None, args.retry_errors.split(",")))
    if unknown := set(tasks) - set(TASKS):
        parser.error(f"unknown tasks: {', '.join(sorted(unknown))}")
    if len(tasks) == len(TASKS):
        args.tasks = "all"
    if args.num_envs < 1 or args.timeout_sec < 1 or not (math.isfinite(args.per_task_cost_usd) and args.per_task_cost_usd > 0):
        parser.error("workers, time limit and spending cap must be finite and positive")
    if args.harness == "codex":
        try:
            for part in args.model.split("/"):  # a gateway's vendor/model; the official tree nests it
                safe_benchmark_id(part, field="each part of the Codex model id")
        except ValueError as exc:
            parser.error(str(exc))
    if args.checkpoint_steps:
        steps = args.checkpoint_steps.split(",")
        if not all(item.strip().isdecimal() and 0 < int(item) < 500 for item in steps):
            parser.error("--checkpoint-steps must name steps between 1 and 499")
        args.checkpoint_steps = ",".join(map(str, sorted(set(map(int, steps)))))
    if refused := retry - v2_results.RETRYABLE_ERRORS:
        parser.error(f"--retry-errors: {', '.join(sorted(refused))} is the agent's own result or no known failure around it; "
                     f"choose from {', '.join(sorted(v2_results.RETRYABLE_ERRORS))}")
    if args.checkpoint_steps and args.harness == "codex":
        parser.error("--checkpoint-steps: the official Codex agent cannot be paused for an evaluation")

    if args.harness == "codex":
        try:
            args.base_url = args.base_url or _address(os.environ.get("CODEX_BASE_URL", "")) or OPENAI_API
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    launch = claim_launch_folder(args.run_root / "launches" / timestamp_run_id("launch"), exact=True)
    command = official_command(args, plan=launch / "plan.json")
    try:
        manifest = admit_benchmark_run(
            launch / "run_manifest.json", benchmark=v2_results.BENCHMARK, run_root=args.run_root, repo_dir=REPO,
            requested_task_ids=tasks, dataset=f"{v2_release.REPOSITORY}@{v2_release.CODE_COMMIT}", timeout_sec=args.timeout_sec,
            harness={"name": args.harness, "runner": RUNNER.name, "model": args.model, "effort": args.effort},
            official_command=command, settings_authoritative_env=True, extra={"outcome": "started"},
            output_paths={"official": str(args.run_root / "official"), "ledger": str(launch / "result_index.jsonl")})
    except BenchmarkAdmissionRefused as refused:
        tell(f"refused: {refused}", sys.stderr)
        return 1
    with finalize_run_manifest(launch / "run_manifest.json", manifest) as final:
        return _run_admitted(args, tasks, retry, launch, command, manifest, final)


def _run_admitted(args: argparse.Namespace, tasks: list[str], retry: frozenset[str], launch: pathlib.Path,
                  command: list[str], manifest: dict[str, Any], final: dict[str, Any]) -> int:
    release_file = v2_release.load_release(args.osworld_root)
    env = official_environment(args, os.environ)
    named_keys = {os.environ.get(f"{model}_API_KEY_ENV", "") for model in _HOST_MODELS["user simulator"]}
    if not all(re.fullmatch(r"[A-Z][A-Z0-9_]*|", name) for name in named_keys):
        return _refuse(final, "OSWORLD_*_API_KEY_ENV must hold the NAME of a variable, in capital letters, not a key")
    if named_keys & (_SETTINGS | _PLACE):
        return _refuse(final, "a model credential cannot also be a public setting")
    try:
        check_endpoints({name: value for name, value in env.items() if name in _SETTINGS | _PLACE or name.startswith("AWS_ENDPOINT_URL")})
    except ValueError as exc:
        return _refuse(final, str(exc))
    release = v2_release.verify_release(args.osworld_root, release_file, environment=env, region=v2_release.REGION,
                                        website_checkout=args.website_checkout)
    source_commit = str(manifest["source"]["head"])
    plan: dict[str, Any] = {
        "harness": args.harness, "install": INSTALL, "source_commit": source_commit, "secret_names": ["CODEX_API_KEY"],
        "base_ami": v2_release.base_ami(release_file),
        "driver": v2_profile.DRIVER, "driver_version": v2_profile.DRIVER_VERSION, "codex": v2_profile.CODEX,
        "image_record": str(args.run_root / "image.json")}
    connection: dict[str, str] = {}
    manifest["model_slots"] = {}  # Codex: the model is in ``harness``; no Ouroboros setting takes part
    if args.harness == "ouroboros":
        settings, manifest["settings_source"], actor = v2_profile.guest_profile(args.model, args.effort, args.per_task_cost_usd)
        manifest["model_slots"], manifest["available_subagents"] = actor["model_slots"], actor["available_subagents"]
        manifest["server_observation"] = {"read_by": "v2_guest.start, before each task",
                                          "recorded_in": "ouroboros/<n>/run.json of each task"}
        connection = v2_profile.guest_connection(args.model, settings, os.environ)
        try:
            check_endpoints(connection)
        except ValueError as exc:
            return _refuse(final, str(exc))
        withheld = v2_profile.withheld_tools(args.checkpoint_steps)
        plan.update({
            "model": args.model, "settings": settings, "withheld_tools": withheld,
            "task_body": v2_profile.task_body(args.effort, args.timeout_sec, withheld), "timeout_sec": args.timeout_sec,
            "checkpoint_steps": args.checkpoint_steps, "connection_names": sorted(connection),
            "secret_names": sorted(connection.keys() & MODEL_PROVIDER_CREDENTIAL_KEYS), "desktop": v2_profile.SESSION})
    # These names are for host redaction only. The guest receives just its measured route.
    plan["redact_names"] = sorted(set(plan["secret_names"]) | (
        env.keys() & (_CREDENTIALS - {"CODEX_API_KEY"} | {f"{model}_NAMED_KEY" for model in _HOST_MODELS["user simulator"]})))
    declared = provenance(args, tasks, env, release, source_commit)
    missing = missing_requirements(args, env, connection, release)
    if args.harness == "ouroboros":
        source = v2_profile.pricing_source(args.model, settings, connection)
        declared["pricing"] = source
        declared["agent_connection"] = public_values(connection, connection.keys() - MODEL_PROVIDER_CREDENTIAL_KEYS)
        if source not in ("reported", "catalog"):
            missing.append(f"no screenshot pricing for {args.model}: use a priced route or an openai-compatible "
                           "gateway that reports usage.cost in USD for every request")
    manifest.update({"release": release, "provenance": declared, "missing": missing, "spending": spending(args, tasks, env),
                     "official_environment": public_environment({**env, **connection})})
    tell(json.dumps({"command": command, "tasks": len(tasks), "model": args.model, "checkpoints": args.checkpoint_steps,
                     "release": release, "spending": manifest["spending"], "pricing": declared.get("pricing"),
                     "missing": missing}, indent=2, ensure_ascii=False))
    if args.dry_run:
        final["outcome"] = "dry_run"
        return 0
    if missing:
        return _refuse(final, "requirements are missing")
    with (args.run_root / "lock").open("w") as lock:
        try:
            file_lock_exclusive_nb(lock.fileno())
        except OSError:
            return _refuse(final, f"another launch is running in {args.run_root}")
        recorded = args.run_root / "provenance.json"
        if not recorded.exists() and any((args.run_root / name).exists() for name in ("official", "tasks.json")):
            return _refuse(final, "existing results without provenance; use a new --run-root")
        if recorded.is_file() and json.loads(recorded.read_text(encoding="utf-8")) != declared:
            return _refuse(final, f"{args.run_root} belongs to another provenance; use a new --run-root")
        if not recorded.exists():
            write_json(recorded, declared)
        write_json(args.run_root / "tasks.json", {"tasks": tasks})
        write_json(launch / "plan.json", plan)
        official, label = args.run_root / "official", result_label(args)
        manifest["ran_again"] = v2_results.set_aside(official, label, tasks, retry, launch / "set_aside")
        folders = {task: v2_results.task_folder(official, label, task) for task in tasks}
        # A plain resume of a finished run needs no judge/simulator probes and no rewrite of official files.
        pending = any(not (path / "result.txt").is_file() and not (path / "error.json").is_file() for path in folders.values())
        code = 0
        if pending:
            final.checkpoint("official_runner")  # everything above is on record before the first VM, even if this process dies
            code = run_official(command, cwd=args.osworld_root, env={**env, **connection}, log=launch / "official.log",
                                lock=lock.fileno())
            if code < 0:
                code = 128 - code
        rows = [v2_results.task_row(path, task) for task, path in folders.items()]
    try:
        manifest["image"] = json.loads((args.run_root / "image.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass  # no VM passed
    except (OSError, ValueError) as exc:
        manifest["image_read_error"] = type(exc).__name__  # supplementary evidence must never suppress the ledger
    for row in rows:
        append_result_index(launch, row)
    final["summary"] = v2_results.summary(rows)
    final.update({"outcome": "completed" if code == 0 else "official_runner_failed", "exit_code": code})
    tell(json.dumps(final["summary"], indent=2))
    return code


def _refuse(final: dict[str, Any], reason: str) -> int:
    final.update({"outcome": "refused", "exit_code": 2, "refusal": {"stage": "preflight", "reason": reason, "exit_code": 2}})
    tell(f"refused: {reason}", sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
