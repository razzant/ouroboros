#!/usr/bin/env python3
"""Run SWE-bench Pro V2 under its locked protocol: probe, solve, grade again on clean images, report.

A run folder is one measurement: one agent, model, effort and task list. The same command again does what
is still missing, and a command that asks for something else is refused. Every step is an ordinary Harbor
job printed before it starts, so a run can be compared with the release's README line by line. A launch
starts jobs of its own and never resumes one: what it needs of the earlier ones is their finished trials.

``--agent codex`` runs the release's own ``locked_codex`` on the same tasks, model, effort and endpoint:
the pair without which a number says nothing about the harness.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))

from devtools.benchmarks.common.manifests import admit_benchmark_run, finalize_run_manifest, write_json
from devtools.benchmarks.common.model_slots import fixed_model_actor_snapshot
from devtools.benchmarks.common.run_roots import assert_outside_repo, timestamp_run_id
from devtools.benchmarks.harbor_agent.container_profile import CONNECTION_INPUTS
from devtools.benchmarks.harbor_agent.pricing import price_settings
from devtools.benchmarks.harbor_agent.source_copy import copy_product, tree_digest
from devtools.benchmarks.swe_bench_pro.run_records import CONFIGURATION, ResultsFromAnotherRun, check_configuration
from devtools.benchmarks.swe_bench_pro.v2 import dataset, probe, report
from devtools.benchmarks.swe_bench_pro.v2.agent import EXPECTED_SOURCE, source_id
from devtools.benchmarks.swe_bench_pro.v2.dataset import RunRefused
from devtools.benchmarks.swe_bench_pro.v2.report import BENCHMARK, JOBS, REGRADE, SOLVE
from ouroboros.config import EFFORT_SCALE
from ouroboros.llm_attempt import ConnectionUnavailable
from ouroboros.llm_routing import resolve_target
from ouroboros.manual_pricing import SETTING_KEY, owner_prices
from ouroboros.platform_layer import file_lock_exclusive_nb, subprocess_new_group_kwargs
from ouroboros.pricing_catalog import catalog_entry
from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS

REPO = pathlib.Path(__file__).resolve().parents[4]
PROBE = "probe"
AGENTS = {"ouroboros": "devtools.benchmarks.swe_bench_pro.v2.agent:SweBenchProAgent", "codex": "locked_codex:LockedCodex"}
MIN_HARBOR = (0, 31, 0)  # before it a process in the task container can pass Harbor's egress filter on Docker (METHODOLOGY.md)
KEY_IN_CONTAINER = "OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS"
SHORTEST_KEY = 20
# What Harbor gets of the operator's shell: what programs, Git and a container engine need on this machine.
_OF_THE_SHELL = re.compile(
    r"PATH|LD_LIBRARY_PATH|HOME|USER|LOGNAME|SHELL|TMPDIR|TZ|LANG(UAGE)?|LC_\w+|TERM|COLUMNS|NO_COLOR|XDG_\w+|DBUS_SESSION_BUS_ADDRESS|"
    r"GIT_\w+|SSH_\w+|WSL\w+|NIX_LD\w*|NIX_SSL_CERT_FILE|SSL_CERT_(FILE|DIR)|REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE|"
    r"(HTTPS?|ALL|NO)_PROXY|(https?|all|no)_proxy|HARBOR_TELEMETRY")
_CATALOG_RATES = {"input": "input_cost_per_token", "cache_read": "cache_read_input_token_cost",
                  "cache_write": "cache_creation_input_token_cost", "output": "output_cost_per_token"}


class Unfinished(RuntimeError):
    """A Harbor job ended with tasks it did not finish. The same command does the rest."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SWE-bench Pro V2 under its locked protocol.",
                                     epilog="Protocol, limits and what each number means: METHODOLOGY.md beside this package.")
    parser.add_argument("--v2-root", type=pathlib.Path, required=True, help=f"the v2/ folder of {dataset.REPOSITORY} at {dataset.RELEASE}")
    parser.add_argument("--run-root", type=pathlib.Path, required=True, help="folder of this one measurement, outside the checkout")
    parser.add_argument("--agent", choices=sorted(AGENTS), required=True)
    parser.add_argument("--model", required=True, help="Ouroboros route, for either agent: openai::<model>, openai-compatible::<model>, ...")
    parser.add_argument("--effort", choices=EFFORT_SCALE, required=True)
    tasks = parser.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--set", choices=("full", "hard51"), default="", help="all 642 tasks, or HARD-51")
    tasks.add_argument("--task", action="append", default=[], metavar="INSTANCE_ID", help="one task; repeat for more")
    tasks.add_argument("--tasks-file", type=pathlib.Path, help="file with one instance id per line")
    parser.add_argument("--per-task-usd", type=float, help="spending limit of one task; required for ouroboros, codex has none")
    parser.add_argument("--tariff", type=json.loads, help='USD per 1M tokens where the public catalog has no price: '
                                                          '{"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 5}')
    parser.add_argument("--n-concurrent", type=int, default=1, help="trials at once; each may use 1 CPU and 4 GB")
    parser.add_argument("--harbor-bin", default="harbor")
    parser.add_argument("--harbor-env", default="docker", help="Harbor environment the tasks run in")
    parser.add_argument("--retry-broken", action="store_true",
                        help="do every attempt again that infrastructure or the provider ended, whatever its verdict")
    parser.add_argument("--dry-run", action="store_true", help="needs no key: check release, tasks, route and price, print what would run")
    parser.add_argument("--allow-dirty-seed", action="store_true", help="record an uncommitted checkout instead of refusing it")
    args = parser.parse_args(argv)
    if args.agent == "ouroboros" and not 0 < (args.per_task_usd or 0) < math.inf:
        parser.error("--agent ouroboros needs a finite --per-task-usd above zero")
    if args.agent == "codex" and (args.per_task_usd is not None or args.tariff is not None):
        parser.error("the official Codex agent cannot hold a spending limit; its only bound is the task's 50 minutes")
    if args.n_concurrent < 1:
        parser.error("--n-concurrent must be at least 1")
    try:
        args.run_root = assert_outside_repo(args.run_root, REPO)
    except ValueError as inside:
        parser.error(str(inside))
    args.v2_root = args.v2_root.expanduser().resolve()
    return args


# What this command would run


@dataclass(frozen=True)
class Plan:
    args: argparse.Namespace
    root: pathlib.Path
    launch: str
    source: dict[str, Any]  # the checkout this launch was admitted from, and the product tree its trials install
    tasks: list[str]
    target: dict[str, Any]  # the model's route as the product resolves it
    connection: dict[str, str]  # the provider's options that go through the environment
    settings: dict[str, Any]  # product settings this run chooses
    harbor: str  # Harbor's version, "" when it does not answer
    checkpoint: Callable[[str], None]  # writes the manifest as it stands
    executed: list[dict[str, Any]] = field(default_factory=list)  # what this launch really ran, for its manifest

    @property
    def tooling(self) -> pathlib.Path:
        return self.args.v2_root / "tooling"

    def job(self, step: str) -> str:
        return f"{step}_{self.launch}"

    def _run(self, job: str, *flags: str, tasks: list[str], folder: pathlib.Path | None = None) -> list[str]:
        every = folder or self.args.set == "full" and tasks == self.tasks
        return [self.args.harbor_bin, "run", "-p", str(folder or self.args.v2_root / "tasks"),
                *(() if every else (word for iid in tasks for word in ("-i", iid))),
                "-e", self.args.harbor_env, "-n", str(self.args.n_concurrent), "-k", "1",
                "--job-name", job, "-o", str(self.root / JOBS), "--yes", *flags]

    @property
    def endpoint(self) -> str:
        """The model's address as the official probe wants it: it appends ``/v1/models`` itself."""
        return str(self.target["base_url"]).rstrip("/").removesuffix("/v1")

    @property
    def allow(self) -> list[str]:
        return ["--allow-agent-host", str(urlsplit(self.target["base_url"]).hostname)]

    def probe(self) -> list[str]:
        return self._run(self.job(PROBE), "-a", "oracle", "--disable-verification", *self.allow,
                         "--ae", f"LLM_ENDPOINT={self.endpoint}", tasks=self.tasks[:1], folder=self.root / "probes" / self.launch)

    def solve(self, tasks: list[str]) -> list[str]:
        if self.args.agent == "codex":
            model = ["-m", f"openai/{self.target['resolved_model']}", "--ak", f"config={self.root / 'codex_config.toml'}"]
        else:
            model = ["-m", self.args.model, "--ak", f"ouroboros_model={self.args.model}",
                     "--ak", f"server_settings={json.dumps(self.settings)}",
                     # An OpenRouter key has to hold the money of one more task, not the shared agent's usual 5 USD.
                     "--ak", f"openrouter_min_credit_usd={self.args.per_task_usd}"]
        return self._run(self.job(SOLVE), "-a", AGENTS[self.args.agent], *model, "--ak", f"reasoning_effort={self.args.effort}",
                         *self.allow, tasks=tasks)

    def regrade(self, solved: str, tasks: list[str], number: int = 1) -> list[str]:
        """Judge the patches of the job ``solved``, which the release's replay looks for with ``glob``."""
        return self._run(f"{self.job(REGRADE)}.{number}", "-a", "patch_replay:PatchReplayAgent", "-m", "replay",
                         "--ak", f"source_job={glob.escape(str(self.root / JOBS / solved))}", tasks=tasks)

    def environment(self, step: str) -> dict[str, str]:
        """What one Harbor process gets. The solving job gets the connection of the measured model, the others get none."""
        env = harbor_environment(self.args.harbor_env)
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(self.tooling))
        env.setdefault("HARBOR_TELEMETRY", "0")
        if step == SOLVE and self.args.agent == "codex":
            env["OPENAI_API_KEY"] = str(self.target["api_key"])
        elif step == SOLVE:
            kind = PROVIDER_KINDS[self.target["provider"]]
            env.update({key: os.environ[key] for _, key, secret in kind.fields if secret and os.environ.get(key)})
            env.update(self.connection)
            if address := kind.flat_key("base_url"):  # also where the older OPENAI_BASE_URL pair named this endpoint
                env.update({address: self.target["base_url"], kind.flat_key("api_key"): self.target["api_key"]})
            env.update(PYTHONPATH=str(REPO), OUROBOROS_SETTINGS_PATH=str(self.root / "no_host_settings.json"))
            env.update({KEY_IN_CONTAINER: "1", EXPECTED_SOURCE: source_id(self.source)})
            fixed_model_actor_snapshot(self.args.model, target=env, target_is_env=True)
        return env

    def configuration(self) -> dict[str, Any]:
        """Everything that shapes an answer in this folder."""
        return {
            "schema": "ouroboros.swe_bench_pro.v2.run_configuration.v1",
            "release": dataset.RELEASE, "release_sums_sha256": dataset.SUMS_SHA256, "tasks": self.tasks,
            "agent": self.args.agent, "model": self.args.model, "effort": self.args.effort, "base_url": self.target["base_url"],
            "harbor": self.harbor, "harbor_env": self.args.harbor_env, "n_concurrent": self.args.n_concurrent,
            "settings": self.settings, "connection": self.connection,
            **({"source_commit": self.source.get("head"), "source_edits_sha256": self.source.get("tracked_diff_sha256") or "",
                "source_tree_sha256": self.source["copied_tree"]["sha256"]} if self.args.agent == "ouroboros" else {}),
        }


def resolve_route(args: argparse.Namespace) -> dict[str, Any]:
    try:  # without the operator's saved connections, which the shared agent could not pass on to a container
        target = resolve_target(args.model, {**os.environ, CONNECTIONS_KEY: ""})
        address = urlsplit(target["base_url"])
    except (ConnectionUnavailable, ValueError) as wrong:
        raise RunRefused("no_model_address", f"{args.model}: {wrong}") from None
    if not address.hostname or not target["resolved_model"] or target["provider"] not in PROVIDER_KINDS:
        raise RunRefused("no_model_address", f"{args.model!r} names no model at an API address that a task container could be let through to")
    if not PROVIDER_KINDS[target["provider"]].flat_key("api_key"):
        raise RunRefused("signs_in_elsewhere", f"{args.model} gets its token from another host, and the closed network lets "
                         "through the model's address alone")
    if address.username is not None or address.query or address.fragment:
        raise RunRefused("private_address", "the API base URL goes into commands and reports. Use an address without "
                         "credentials, a query or a fragment and put the key in the provider's environment variable")
    if target["provider"] == "openai" and os.environ.get("OPENAI_BASE_URL"):
        raise RunRefused("key_of_another_endpoint", "OPENAI_BASE_URL is set, so OPENAI_API_KEY belongs to that address and "
                         "not to api.openai.com. Name the model openai-compatible::<model>, or unset the address")
    if args.agent == "codex" and target["provider"] not in ("openai", "openai-compatible"):
        raise RunRefused("no_codex_route", "the Codex arm needs an endpoint that serves the Responses API: "
                         "openai::<model> or openai-compatible::<model>")
    # The product calls OpenRouter's models at OpenRouter alone. The shared agent keeps the key away from there when the shell
    # names another address, but that address never reaches it: it is no setting of the provider's (``provider_options``).
    router = os.environ.get("OPENROUTER_BASE_URL", "").strip().rstrip("/")
    if target["provider"] == "openrouter" and router not in ("", target["base_url"].rstrip("/")):
        raise RunRefused("key_of_another_endpoint", "OPENROUTER_BASE_URL is set to an address that is not OpenRouter's, so "
                         "OPENROUTER_API_KEY belongs there. Unset the address and use a key of OpenRouter, or name the router's "
                         "model openai-compatible::<model> with OPENAI_COMPATIBLE_BASE_URL and OPENAI_COMPATIBLE_API_KEY")
    return target


def provider_options(args: argparse.Namespace, target: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """What the operator's shell chooses for the model's provider, beside the key: ``(for the environment, for the
    product's settings)``. The shared agent takes an address, a region or a plan from its environment and drops the
    rest, such as OpenAI's API surface. The Codex arm reads none of it."""
    if args.agent == "codex":
        return {}, {}
    chosen = {key: os.environ[key] for _, key, secret in PROVIDER_KINDS[target["provider"]].fields
              if not secret and os.environ.get(key)}
    return ({key: value for key, value in chosen.items() if key in CONNECTION_INPUTS},
            {key: value for key, value in chosen.items() if key not in CONNECTION_INPUTS})


def price(args: argparse.Namespace, target: dict[str, Any], root: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(settings that hold a task to its money, where the price came from)``.

    The container reaches the model's host and nothing else. OpenRouter publishes its prices there. Any other
    route has to bring its price along: to Ouroboros a call without one costs nothing it could hold a limit to."""
    if args.agent == "codex":
        return {}, {}
    limits: dict[str, Any] = {"OUROBOROS_PER_TASK_COST_USD": args.per_task_usd, "TOTAL_BUDGET": args.per_task_usd}
    if target["provider"] == "openrouter" and not owner_prices(target) and args.tariff is None:
        return limits, {"from": "the provider's own list, read in the container"}
    earlier = json.loads(report.read_object(root / CONFIGURATION).get("settings", {}).get(SETTING_KEY, "{}"))
    if args.tariff is not None:
        rates, origin = args.tariff, {"from": "--tariff"}
    elif args.model in earlier:  # a run keeps the price it began with
        rates, origin = earlier[args.model], {"from": CONFIGURATION}
    else:
        entry, snapshot = catalog_entry(target["resolved_model"], target["provider"], drive_root=root / "pricing")
        rates = {name: round(1e6 * entry[key], 9) for name, key in _CATALOG_RATES.items() if entry.get(key) is not None}
        origin = {"from": snapshot.get("url"), "sha256": snapshot.get("sha256"), "fetched_at": snapshot.get("fetched_at")}
    try:
        table = price_settings(args.model, rates, settings=dict(os.environ))[SETTING_KEY]
    except ValueError:
        raise RunRefused("no_price", f"no usable price for {args.model}, so --per-task-usd could not be kept. "
                         "Pass --tariff with input, cache_read, cache_write and output if this route takes one, or use another route") from None
    return {**limits, SETTING_KEY: json.dumps(table)}, origin


def product_tree() -> dict[str, Any]:
    """The digest of the product as the shared agent copies it out of this checkout for each trial."""
    with tempfile.TemporaryDirectory(prefix="ouroboros-src-") as folder:
        copy = pathlib.Path(folder) / "repo"
        copy_product(REPO, copy)
        return tree_digest(copy)


def harbor_environment(kind: str) -> dict[str, str]:
    """What every Harbor process gets, a version check included: the names above, and the settings of the Harbor
    environment ``kind``, such as ``DOCKER_HOST``. Nothing else passes by itself. A setting would change the measurement
    without a trace, and a provider's key can have any name."""
    return {key: value for key, value in os.environ.items()
            if _OF_THE_SHELL.fullmatch(key) or key.startswith(f"{kind.upper()}_")}


def harbor_version(args: argparse.Namespace) -> str:
    try:
        answer = subprocess.run([args.harbor_bin, "--version"], env=harbor_environment(args.harbor_env), capture_output=True,
                                text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return found.group() if (found := re.search(r"\d+\.\d+\.\d+\S*", answer)) else ""


def make_plan(args: argparse.Namespace, root: pathlib.Path, launch: str, source: dict[str, Any],
              checkpoint: Callable[[str], None]) -> tuple[Plan, dict[str, Any]]:
    if found := shutil.which(args.harbor_bin):
        args.harbor_bin = os.path.abspath(found)  # Harbor is started in the run folder
    release = dataset.verify_release(args.v2_root)
    try:
        named = args.tasks_file.read_text(encoding="utf-8").splitlines() if args.tasks_file else args.task
    except (OSError, UnicodeError) as unreadable:
        raise RunRefused("no_task_list", f"cannot read {args.tasks_file} as UTF-8 text: {unreadable}") from None
    tasks = dataset.select_tasks(args.v2_root, subset=args.set, ids=named)
    target = resolve_route(args)
    connection, options = provider_options(args, target)
    settings, origin = price(args, target, root)
    if args.agent == "ouroboros":
        source = {**source, "copied_tree": product_tree()}
    return (Plan(args, root, launch, source, tasks, target, connection, {**options, **settings},
                 harbor_version(args), checkpoint), {"release": release, "price": origin})


# Running it


@contextlib.contextmanager
def only_launch(root: pathlib.Path) -> Iterator[int]:
    """Hold the run folder. Harbor inherits the lock, so a job that outlives its launcher still holds it:
    a second launch would pay for the tasks the first is working on."""
    with open(root / ".launch.lock", "w", encoding="utf-8") as handle:
        try:
            file_lock_exclusive_nb(handle.fileno())
        except OSError:
            raise RunRefused("already_running", f"another launch is working in {root}") from None
        yield handle.fileno()


def call(plan: Plan, step: str, command: list[str], tasks: list[str], lock: int) -> int:
    print("\n$ " + shlex.join(command) + "\n", flush=True)
    # Bound a stuck Harbor process even if it never reaches a trial. Per trial the release and the agent allow
    # 30 min each for build and setup, then 50 each for solve and verify. Leave room for transfers and cleanup.
    timeout = 4 * 3600 * len(tasks)
    record: dict[str, Any] = {"step": step, "command": command, "status": None, "timeout_sec": timeout}
    plan.executed.append(record)
    plan.checkpoint(step)  # a launcher that is killed leaves the job it was running in the manifest
    # Harbor reads ``.env.local`` of the folder it is started in, so it is not started in the operator's.
    child = subprocess.Popen(command, env=plan.environment(step), cwd=plan.root, stdin=subprocess.DEVNULL, pass_fds=[lock],
                             **subprocess_new_group_kwargs())
    try:
        record["status"] = child.wait(timeout=timeout)
        return record["status"]
    except BaseException as exc:
        # Harbor removes its containers itself when it is interrupted, but only once: hence its own group, out of
        # reach of the terminal's Ctrl-C.
        child.send_signal(signal.SIGINT)
        try:
            record["status"] = child.wait(timeout=600)  # an interrupted trial may take its patch first
        except subprocess.TimeoutExpired:
            child.kill()
            record["status"] = child.wait(timeout=10)
        if isinstance(exc, subprocess.TimeoutExpired):
            raise Unfinished(f"the {step} job did not finish in {timeout} seconds") from None
        raise


def run_job(plan: Plan, step: str, command: list[str], tasks: list[str], lock: int) -> None:
    """Run one Harbor job and see that each of its tasks has a finished trial there."""
    code = call(plan, step, command, tasks, lock)
    job = command[command.index("--job-name") + 1]
    done = {trial.instance_id for trial in report.trials(plan.root, step) if trial.job == job and trial.done}
    if left := set(tasks) - done:
        raise Unfinished(f"the {step} job ended with status {code} and {len(left)} task(s) without a finished trial")


def check_sandbox(plan: Plan, record: dict[str, Any], lock: int) -> None:
    """Refuse a sandbox that lets the agent out, or that cannot show it does not."""
    probe.write_probe_task(plan.args.v2_root, plan.tasks[0], plan.root / "probes" / plan.launch)
    code = call(plan, PROBE, plan.probe(), plan.tasks[:1], lock)
    logs = sorted((plan.root / JOBS / plan.job(PROBE)).glob("*/agent/oracle.txt"))
    seen = probe.read_probe("\n".join(log.read_text(encoding="utf-8", errors="replace") for log in logs), plan.endpoint)
    record["sandbox"] = seen
    if code or seen["problems"]:
        raise RunRefused("sandbox_not_isolated", f"the probe job (status {code}) does not show an isolated sandbox: "
                         + ("; ".join(seen["problems"]) or "Harbor did not finish normally"))


def refuse_unready(plan: Plan, configuration: dict[str, Any]) -> bool:
    """Refuse what would fail or mislead later. True when the folder already belongs to this configuration."""
    if not plan.harbor or tuple(map(int, re.findall(r"\d+", plan.harbor)[:3])) < MIN_HARBOR:
        raise RunRefused("harbor_too_old", f"Harbor {'.'.join(map(str, MIN_HARBOR))} or later is needed, "
                         f"{plan.args.harbor_bin} is {plan.harbor or 'missing'}")
    if not plan.target["api_key"]:
        raise RunRefused("no_key", f"the environment holds no API key for {plan.args.model}")
    if len(plan.target["api_key"]) < SHORTEST_KEY:
        raise RunRefused("short_key", "Harbor cuts the text of the key out of every file of a trial, the agent's patch included, "
                         f"and a short word also stands in code. Use a key of at least {SHORTEST_KEY} characters. A server that "
                         "checks none takes any, for example the output of: openssl rand -hex 20")
    if os.environ.get(KEY_IN_CONTAINER) != "1":
        raise RunRefused("key_in_container", "either agent calls the model from inside the task container, so the API key goes "
                         f"there too. Set {KEY_IN_CONTAINER}=1 to accept that, with a key made for this run")
    return check_configuration(plan.root, configuration)


def bind(plan: Plan, configuration: dict[str, Any]) -> None:
    """Give the folder to this configuration. The first launch whose sandbox is trusted does it."""
    if plan.args.agent == "codex":
        template = (plan.tooling / "configs" / "codex_config.toml").read_text(encoding="utf-8")
        filled, effort = re.subn(r'(?m)^model_reasoning_effort = .*$', f'model_reasoning_effort = "{plan.args.effort}"', template)
        filled, url = re.subn(r'(?m)^base_url = .*$', f"base_url = {json.dumps(plan.target['base_url'])}", filled)
        if (effort, url) != (1, 1):
            raise RunRefused("codex_config", "the release's codex_config.toml has another shape than expected")
        (plan.root / "codex_config.toml").write_text(filled, encoding="utf-8")
    write_json(plan.root / "images.json", dataset.image_digests(plan.tasks))
    write_json(plan.root / CONFIGURATION, configuration)


def measure(plan: Plan, record: dict[str, Any], final: Any) -> dict[str, Any]:
    with only_launch(plan.root) as lock:
        bound = refuse_unready(plan, record["configuration"])
        attempts = report.attempts(plan.root)
        todo = [iid for iid in plan.tasks
                if iid not in attempts or plan.args.retry_broken and report.broken(attempts[iid])]
        if todo:
            check_sandbox(plan, record, lock)
        if not bound:
            bind(plan, record["configuration"])
        try:
            if todo:
                run_job(plan, SOLVE, plan.solve(todo), todo, lock)
            for number, (solved, tasks) in enumerate(report.without_verdict(plan.root).items(), 1):
                run_job(plan, REGRADE, plan.regrade(solved, tasks, number), tasks, lock)
        finally:
            result = report.write_report(plan.root)
            final["report"] = {key: value for key, value in result.items() if key != "configuration"}
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root, launch = args.run_root, timestamp_run_id("launch")
    manifest_path = root / f"run_manifest.{launch}.json"  # one per launch: a run may take several
    manifest = admit_benchmark_run(
        manifest_path, benchmark=BENCHMARK, run_root=root, repo_dir=REPO, requested_task_ids=args.task,
        require_clean=not args.allow_dirty_seed, dataset=f"{dataset.REPOSITORY}/tree/{dataset.COMMIT}/v2",
        timeout_sec=3000, settings_authoritative_env=True,
        output_paths={"jobs": str(root / JOBS), "report": str(root / "report.json"), "tasks": str(root / "result_index.jsonl")},
        argv=list(sys.argv) if argv is None else ["run_v2.py", *argv])
    with finalize_run_manifest(manifest_path, manifest) as final:
        try:
            plan, facts = make_plan(args, root, launch, manifest["source"], final.checkpoint)
            commands = {PROBE: plan.probe(), SOLVE: plan.solve(plan.tasks), REGRADE: plan.regrade(plan.job(SOLVE), plan.tasks)}
            actor = fixed_model_actor_snapshot(args.model) if args.agent == "ouroboros" else {}
            manifest.update(requested_task_ids=plan.tasks, requested_count=len(plan.tasks), official_command=commands,
                            harness={"name": "harbor", "version": plan.harbor, "agent": AGENTS[args.agent]},
                            **{key: actor.get(key, {}) for key in ("model_slots", "available_subagents")})
            manifest["extra"].update(facts, configuration=plan.configuration(), executed=plan.executed)
            limit = (f"spending limit ${args.per_task_usd * len(plan.tasks):.2f} for one pass" if args.per_task_usd
                     else "no spending limit exists for this agent")
            print(f"{args.agent} on {len(plan.tasks)} task(s), {args.model}, effort {args.effort}: {limit}")
            if args.dry_run:
                final["outcome"] = "dry_run"
                print(f"Harbor: {plan.harbor or 'not found'}\n" + "\n".join(
                    f"\n# {step}\n{shlex.join(command)}" for step, command in commands.items()))
                return 0
            final.checkpoint("planned")
            result = measure(plan, manifest["extra"], final)
        except (RunRefused, ResultsFromAnotherRun) as refused:
            refusal = getattr(refused, "refusal", None) or {"stage": "run_v2", "reason": refused.reason}
            final.update(outcome="refused", exit_code=2, refusal={**refusal, "exit_code": 2})
            print(f"refused: {refused}", file=sys.stderr)
            return 2
        except Unfinished as cut:
            final.update(outcome="unfinished", exit_code=1, error={"type": "Unfinished", "message": str(cut)})
            if (root / CONFIGURATION).is_file():
                print(report.describe(report.build_report(root)[0]), file=sys.stderr)
            print(f"{cut}. The same command does the rest.", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            final.update(outcome="interrupted", exit_code=130)
            print("\nstopped. The same command does the rest.", file=sys.stderr)
            return 130
        print(report.describe(result))
        if not result["complete"]:
            final.update(outcome="incomplete", exit_code=1)
        return int(final["exit_code"])


if __name__ == "__main__":
    for number in (signal.SIGINT, signal.SIGTERM):  # either one ends a run in order, also one started in the background
        signal.signal(number, signal.default_int_handler)
    raise SystemExit(main())
