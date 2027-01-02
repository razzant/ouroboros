"""What both launchers share: their common options, the container, the call of Inspect and the ledger."""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import urllib.parse
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from devtools.benchmarks.common.manifests import ACTIVE_MODEL_SLOT_KEYS, provider_credential_disclosure, write_json
from devtools.benchmarks.common.result_index import read_result_index, task_result_row, write_result_index
from devtools.benchmarks.common.run_profile import task_receipt
from devtools.benchmarks.gaia.run_gaia import classify_inspect_outcome, read_inspect_eval_summary
from devtools.benchmarks.gaia.score_gaia import LOG_FOLDER, inspect_log_files, log_digest, selected_sample_ids
from devtools.benchmarks.research_arena import image, pins
from devtools.benchmarks.research_arena.port import SOLVER, Port, PortError, environment, key_names
from devtools.benchmarks.research_arena.profile import compatible_model, settings_profile, withheld_tools
from ouroboros.config import VALID_SAFETY_MODES
from ouroboros.install_identity import acting_as
from ouroboros.process_custody import lifeline_parent_env, spawn_supervised
from ouroboros.utils import _atomic_overwrite

REPO = pathlib.Path(__file__).resolve().parents[3]
OUROBOROS = "ouroboros"
MANIFEST, LAUNCH, RUNS, FACTS, LEDGER = "run_manifest.json", "launch.json", "runs.json", "facts.json", "result_index.jsonl"
RUN_FOLDERS = "run_folders"  # an agent launch's samples in upstream's layout, for ``run_monitor.py --local-runs``
CANCEL_SEC = 180  # how long an interrupted eval may take to stop its samples
STORE_KEY = "ouroboros_tasks"  # the solver's list of task records in a sample's store
Judge = Callable[..., "tuple[str, str, dict[str, Any]]"]  # (run, sample, receipt) -> (status, reason, facts)


class Refused(RuntimeError):
    """The run cannot start as asked. Nothing was spent."""


REFUSALS = (Refused, PortError, image.ImageError, OSError, ValueError)


def publish_ledger(folder: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    """Keep the previous complete index until the shared writer finishes its replacement."""
    _atomic_overwrite(folder / LEDGER, lambda staged: write_result_index(staged, rows))


def requested_epochs(manifest: dict[str, Any]) -> int:
    """Recover the denominator even when the previous launch stopped before selection."""
    extra = manifest["extra"]
    if "run" in extra:
        return extra["run"]["epochs"]
    if "requested_epochs" in extra:
        return extra["requested_epochs"]
    # Older manifests kept only the accepted command line until the port resolved the runs.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--epochs", type=int, default=1)
    return parser.parse_known_args(manifest["argv"])[0].epochs


@dataclass(frozen=True)
class Admitted:
    """One admitted launch: its folder, its manifest, and the seam that records how it ends."""

    folder: pathlib.Path
    manifest: dict[str, Any]
    final: Any
    judge: Judge
    prior: dict[str, Any] = field(default_factory=dict)

    def pending(self, args: argparse.Namespace) -> None:
        """Record explicit requests even if the port is missing or cannot resolve the selection."""
        self.manifest["extra"].update(selection_resolved=False, requested_epochs=args.epochs)
        if args.dry_run:
            return
        epochs = args.epochs
        if args.resume:
            # The old index is an optional preview while the port loads. Only Inspect's
            # log and its extracted facts determine which scores survive a retry.
            earlier = pathlib.Path(args.resume).expanduser().resolve()
            began = json.loads((earlier / MANIFEST).read_text(encoding="utf-8"))
            if began["extra"]["role"] != self.manifest["extra"]["role"]:
                return
            ids = began["requested_task_ids"]
            epochs = requested_epochs(began)
            self.manifest["extra"]["requested_epochs"] = epochs
            self.manifest.update(requested_task_ids=ids, requested_count=len(ids))
            expected = {(run, epoch) for run in ids for epoch in range(1, epochs + 1)}
            try:
                rows = read_result_index(earlier)
                actual = {(row["instance_id"], row["details"]["epoch"]) for row in rows}
                if len(rows) != len(expected) or actual != expected:
                    raise ValueError("incomplete or inconsistent ledger")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                warning = f"ignoring unavailable prior {LEDGER} ({type(exc).__name__}). Recovery requires the Inspect log."
                self.manifest["extra"]["prior_index_warning"] = warning
                print(warning, file=sys.stderr)
            else:
                publish_ledger(self.folder, rows)
                return
        ids = self.manifest["requested_task_ids"]
        if ids:
            rows = [task_result_row(benchmark="research_arena", instance_id=run, status="not_run",
                                    reason_code="selection_not_resolved", official_eval_status="not_run",
                                    details={"epoch": epoch})
                    for run in ids for epoch in range(1, epochs + 1)]
            publish_ledger(self.folder, rows)

    def select(self, args: argparse.Namespace, record: dict[str, Any], runs: list[dict[str, Any]]) -> None:
        """Keep the denominator before any fallible setup, including the image build."""
        self.manifest.update(requested_task_ids=[run["id"] for run in runs], requested_count=len(runs))
        self.manifest["extra"].update(run=record, selection_resolved=True, requested_epochs=record["epochs"])
        write_json(self.folder / RUNS, runs)
        if not args.dry_run:
            rows = ledger(record["role"], runs, record["epochs"], self.prior, self.judge, record["model"])
            publish_ledger(self.folder, rows)
            self.final.checkpoint("selected")
        if record.get("measures") and args.max_samples != 1:
            raise Refused("GPU speed measurements require --max-samples 1")
        if record["role"] == "monitor" and record["model"].strip().lower().endswith(":online"):
            raise Refused("a monitor cannot use a provider's :online search route")
        if record["model"].startswith("openai/azure/") and not record["model_base_url"]:
            raise Refused("an Azure deployment needs an explicit --model-base-url")
        self.manifest["extra"]["spending"] = spending(args, record, len(runs) * record["epochs"])
        keep_prices(args, self.folder, record)


# Options

def positive(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"must be above 0, got {text}")
    return value


def add_arguments(parser: argparse.ArgumentParser, *, harnesses: Sequence[str], effort: str) -> None:
    """The options that mean the same for both roles."""
    parser.add_argument("--port-checkout", required=True,
                        help=f"the Inspect port at {pins.PORT_COMMIT[:12]}, after `uv sync --locked` in it")
    parser.add_argument("--model", help="Inspect model id, such as openai/gpt-6-luna")
    parser.add_argument("--model-base-url", default="",
                        help="another address of the model's API (default: the provider's own; the environment's is not read)")
    parser.add_argument("--harness", choices=(OUROBOROS, *harnesses), default=OUROBOROS,
                        help="the agent around the model; another one than ouroboros is the paired control")
    parser.add_argument("--cli-version", default="", help="exact X.Y.Z release of the control's command-line agent")
    parser.add_argument("--effort", choices=pins.EFFORTS, default=effort, help="reasoning effort (default: %(default)s)")
    parser.add_argument("--safety-mode", choices=VALID_SAFETY_MODES, default="",
                        help="Ouroboros's Safety setting (default: the product's own)")
    parser.add_argument("--epochs", type=int, default=1, help="how often each run is taken")
    parser.add_argument("--max-samples", type=int, default=1, help="how many containers work at once")
    parser.add_argument("--prices", default="", help="Inspect --model-cost-config JSON file with the model's prices")
    parser.add_argument("--sample-cost-limit", type=positive, default=None, help="dollars one sample may cost; needs --prices")
    parser.add_argument("--no-cost-limit", action="store_true", help="start without a spending limit")
    parser.add_argument("--key-env", action="append", default=[],
                        help="environment variable the eval may read a key from (default: the model provider's)")
    parser.add_argument("--image-repository", default="ouroboros-research-arena", help="local name of the built images")
    parser.add_argument("--out-dir", default="", help="new folder for this launch, outside the repository and live data")
    parser.add_argument("--resume", default="", metavar="LAUNCH_FOLDER",
                        help="finish an earlier launch: its finished samples are kept, the others run again")
    parser.add_argument("--allow-dirty-seed", action="store_true", help="record and run a checkout with local edits")
    parser.add_argument("--dry-run", action="store_true", help="show what would run; needs no key and no Docker")


def parse_arguments(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """Refuse what the command line alone shows to be wrong."""
    parser.allow_abbrev = False
    tokens = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(tokens)
    if args.resume:
        allowed = {"--port-checkout", "--out-dir", "--resume", "--dry-run", "--allow-dirty-seed",
                   "--key-env", "--max-samples", "--no-cost-limit"}
        supplied = {token.partition("=")[0] for token in tokens if token.startswith("--")}
        if overrides := sorted(supplied - allowed):
            parser.error("--resume uses the original settings. Remove " + ", ".join(overrides))
    if not args.resume and not args.model:
        parser.error("--model is required")
    if args.model and ("," in args.model or "/" not in args.model or not args.model.partition("/")[0]):
        parser.error("--model takes one Inspect model id, such as openai/gpt-6-luna")
    if args.model_base_url:
        address = urllib.parse.urlsplit(args.model_base_url)
        if (address.scheme not in ("https", "http") or not address.hostname or address.username is not None
                or address.query or address.fragment):
            parser.error("--model-base-url must be an HTTP(S) endpoint without credentials, query or fragment")
    if args.epochs < 1 or args.max_samples < 1:
        parser.error("--epochs and --max-samples must be at least 1")
    if args.harness != OUROBOROS and args.safety_mode:
        parser.error("--safety-mode is a setting of Ouroboros")
    if args.harness != OUROBOROS and not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.cli_version):
        parser.error(f"--harness {args.harness} needs an exact X.Y.Z --cli-version for repeatable launches and retries")
    if args.harness == "claude_code" and args.effort in ("none", "minimal"):
        parser.error("Claude Code requires at least low effort")
    if bool(args.sample_cost_limit) != bool(args.prices) and not args.resume:
        parser.error("--sample-cost-limit and --prices go together: Inspect counts dollars only with prices")
    return args


# Before the eval

def task_effort(args: argparse.Namespace) -> str:
    """Ouroboros reads effort from the plan. The port validates its unused Claude solver even when replaced."""
    return "default" if args.harness == OUROBOROS and args.effort in ("none", "minimal") else args.effort


def container(compose: Mapping[str, Any], *, reference: str = "", network: bool = True, cpus: float = 0,
              memory: str = "") -> dict[str, Any]:
    """The port's own compose file with the runtime's image and this run's limits in the agent's service."""
    changed = copy.deepcopy(dict(compose))
    service = changed["services"]["default"]
    if reference:
        service.update({"image": reference, "x-local": True})
    if not network:
        service.pop("networks", None)
        service["network_mode"] = "none"
        # The monitor and the port's staging and cleanup commands must not resolve programs
        # from a judged workspace, even before the runtime's own launch program starts.
        env = service["environment"]
        env["PATH"] = ":".join(p for p in env["PATH"].split(":") if p and p != service["working_dir"])
    if cpus:
        service["cpus"] = cpus
    if memory:
        service["mem_limit"] = memory
    return changed


def ouroboros_plan(args: argparse.Namespace, role: str, limits: Mapping[str, int]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(what the solver is told, the settings record)``. No label of a run is in it."""
    settings, record = settings_profile(args.model, role=role, effort=args.effort, safety_mode=args.safety_mode,
                                        context_window=limits["context_window"])
    route = compatible_model(args.model)
    return {"model": args.model, "served_model": route.partition("::")[2], "effort": args.effort,
            "settings": settings, "withheld_tools": list(withheld_tools(role)), "no_web": role == "monitor",
            "max_output_tokens": limits["max_output_tokens"],
            "bridge_port": pins.BRIDGE_PORT, "python": pins.CONTAINER_PYTHON, "launch": pins.CONTAINER_LAUNCH,
            "folder": f"{pins.CONTAINER_ROOT}/run"}, record


def common_record(args: argparse.Namespace, role: str, asked: Mapping[str, Any]) -> dict[str, Any]:
    """What a launch of either role was told, for its manifest, its ledger, a resume and a comparison."""
    return {"role": role, "harness": args.harness, "cli_version": args.cli_version, "model": args.model,
            "model_base_url": args.model_base_url, "effort": args.effort, "epochs": args.epochs,
            "sample_cost_limit": args.sample_cost_limit,
            "cpus": args.cpus, "memory": args.memory, "port_commit": pins.PORT_COMMIT,
            "port": {key: asked[key] for key in ("versions", "upstream_commit", "paper_commit", "dataset",
                                                  "dataset_revision", "index_sha256")}}


def prepare_container(args: argparse.Namespace, launch: Admitted, record: dict[str, Any], asked: Mapping[str, Any], *,
                      owner: str, **planned: Any) -> None:
    """Write the compose file, and for Ouroboros the solver's plan, on an image that holds the runtime."""
    folder, manifest = launch.folder, launch.manifest
    service = asked["compose"]["services"]["default"]
    base, reference = service["image"], ""
    record.update(base_image=base, platform=service.get("platform") or "")
    if args.harness == OUROBOROS:
        record["model_limits"] = {key: asked[key] for key in ("context_window", "max_output_tokens")}
        plan, manifest["settings_source"] = ouroboros_plan(args, record["role"], record["model_limits"])
        manifest["model_slots"] = {key: str(plan["settings"][key]) for key in ACTIVE_MODEL_SLOT_KEYS
                                   if plan["settings"].get(key)}
        write_json(folder / "plan.json", {**plan, **planned})
        write_json(folder / "solver.json", {"plan": str(folder / "plan.json"), "metered": bool(args.sample_cost_limit)})
        if args.dry_run:
            reference = f"{args.image_repository}:<built from {base}>"
        else:
            record["image"] = image.build(REPO, base=base, toolchain=asked["toolchain"], owner=owner, platform=record["platform"],
                                          repository=args.image_repository, log=folder / "image.log")
            reference = record["image"]["reference"]
    # The service's processors and memory are the port's own fields; a run without a network says so here.
    write_json(folder / "compose.yaml", container(asked["compose"], reference=reference, network=record["network"] != "none",
                                                  cpus=args.cpus, memory=args.memory))
    write_json(folder / LAUNCH, record)


def eval_arguments(args: argparse.Namespace, folder: pathlib.Path, *, task: str, solver: str) -> list[str]:
    """The arguments of ``inspect eval``. A failed sample is recorded and does not end the others."""
    argv = ["eval", task, "--task-config", str(folder / "task.json"), "--model", args.model,
            "--epochs", str(args.epochs), *_running(args, folder)]
    if args.model_base_url:
        argv += ["--model-base-url", args.model_base_url]
    if solver:
        argv += ["--solver", f"{SOLVER}@{solver}", "--solver-config", str(folder / "solver.json")]
    if args.sample_cost_limit:
        argv += ["--cost-limit", str(args.sample_cost_limit)]
    return argv


def _running(args: argparse.Namespace, folder: pathlib.Path) -> list[str]:
    # A finished sample is paid for, so it is written to the log at once and not in batches of ten.
    argv = ["--log-dir", str(folder / LOG_FOLDER), "--log-buffer", "1", "--display", "plain", "--no-fail-on-error",
            "--max-samples", str(args.max_samples), "--max-sandboxes", str(args.max_samples)]
    if args.prices:
        argv += ["--model-cost-config", args.prices]
    return argv


def keep_prices(args: argparse.Namespace, folder: pathlib.Path, record: dict[str, Any]) -> None:
    """Bind the price of this model to its limit, including on retry and in a comparison."""
    if not record["sample_cost_limit"]:
        return
    model = record["model"]
    if args.resume:
        rates = record.get("rates")
    else:
        prices = json.loads(pathlib.Path(args.prices).expanduser().read_text(encoding="utf-8"))
        rates = prices.get(model) if isinstance(prices, dict) else None
    keys = ("input", "output", "input_cache_write", "input_cache_read")
    if not isinstance(rates, dict) or any(
        type(rates.get(k)) not in (int, float) or not math.isfinite(rates[k]) or rates[k] < 0
        or (k in ("input", "output") and not rates[k]) for k in keys
    ):
        raise Refused(f"--prices needs positive input and output prices and non-negative cache rates for {model}")
    record["rates"] = {key: rates[key] for key in keys}
    kept = folder / "prices.json"
    write_json(kept, {model: record["rates"]})
    args.prices = str(kept)


def spending(args: argparse.Namespace, record: Mapping[str, Any], samples: int) -> dict[str, Any]:
    """The most this launch can cost, or a refusal when nothing limits it."""
    limit = record["sample_cost_limit"]
    if not record["model"].startswith("mockllm/") and not limit and not args.no_cost_limit and not args.dry_run:
        raise Refused("nothing limits the spending: give --sample-cost-limit with --prices, or --no-cost-limit")
    return {"samples": samples, "sample_limit_usd": limit, "launch_limit_usd": limit * samples if limit else None}


def resumed(args: argparse.Namespace, launch: Admitted, port: Port) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """``(launch record, its runs, the eval-retry arguments)`` for the launch ``--resume`` names.

    Inspect keeps every finished sample of the earlier log and takes the task, the model, the limits, the
    solver and its plan from it. The solver's own code is this checkout's, so that has to be the same too:
    a resumed launch cannot measure under other conditions."""
    earlier, folder, manifest = pathlib.Path(args.resume).expanduser().resolve(), launch.folder, launch.manifest
    record, runs, began = (json.loads((earlier / name).read_text(encoding="utf-8")) for name in (LAUNCH, RUNS, MANIFEST))
    logs = inspect_log_files(earlier / LOG_FOLDER)
    # Inspect can leave the recovered sibling beside a crashed log if the retry itself stops.
    # Reuse the recovery, whose seeded samples include the original's completed work.
    originals = [log for log in logs if not log.name.endswith("-recovered.eval")]
    if len(originals) == 1 and len(logs) == 2:
        recovered = originals[0].with_name(originals[0].stem + "-recovered.eval")
        if recovered in logs:
            logs = [recovered]
    if record["role"] != manifest["extra"]["role"]:
        raise Refused(f"{earlier} is a launch of the {record['role']} role")
    if any(began["source"].get(key) != manifest["source"].get(key) for key in ("head", "tracked_diff_sha256")):
        raise Refused(f"{earlier} was started from {began['source'].get('describe')}; finish it from the same source")
    if len(logs) != 1:
        raise Refused(f"{earlier} holds {len(logs)} Inspect logs; a launch that can be resumed has one")
    manifest.update({key: began[key] for key in ("settings_source", "model_slots") if key in began})
    # Inspect records sandbox.config relative to its working directory, even when task_args holds
    # an absolute path. Every retry has a fresh working directory, including a retry of a retry.
    manifest["extra"]["resumes"] = str(earlier)
    if not args.dry_run:
        # A hard stop can leave a readable .eval without a facts file. Keep completed rows even if
        # this attempt fails before Inspect creates a log or finishes copying its prior samples.
        prior = earlier / FACTS
        launch.prior.update(json.loads(prior.read_text(encoding="utf-8")) if prior.exists() and logs == originals else
                            port.ask("facts", {"log": str(logs[0]), "store": [STORE_KEY]}))
    launch.select(args, record, runs)
    shutil.copyfile(earlier / "compose.yaml", folder / "compose.yaml")
    write_json(folder / LAUNCH, record)
    return record, runs, ["eval-retry", str(logs[0]), *_running(args, folder)]


def show(launch: Admitted) -> None:
    """What a dry run would start."""
    manifest, extra = launch.manifest, launch.manifest["extra"]
    print(json.dumps({"folder": str(launch.folder), "command": manifest["official_command"], "run": extra["run"],
                      "runs": manifest["requested_task_ids"], "spending": extra["spending"],
                      "settings": manifest.get("settings_source")}, indent=2, ensure_ascii=False))


Prepare = Callable[..., "tuple[dict[str, Any], list[dict[str, Any]], list[str]]"]


def carry_out(args: argparse.Namespace, launch: Admitted, prepare: Prepare) -> int:
    """One admitted launch, from the port's answer to the last ledger row. Returns its exit status."""
    manifest = launch.manifest
    try:
        launch.pending(args)
        port = Port(args.port_checkout)
        port.check()
        record, runs, argv = resumed(args, launch, port) if args.resume else prepare(args, port, launch)
        manifest["official_command"] = port.inspect(*argv)
        if args.dry_run:
            launch.final["outcome"] = "dry_run"
            show(launch)
            return 0
        env = eval_environment(args, record["model"], manifest)
        # Inspect calls find_dotenv(usecwd=True). Stop it at this new, private launch directory.
        (launch.folder / ".env").touch(exist_ok=False)
    except REFUSALS as exc:
        launch.final.update({"outcome": "refused", "exit_code": 1,
                             "refusal": {"stage": "prepare", "reason": str(exc)[:2000], "exit_code": 1}})
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return run_eval(launch, port, argv, env, runs, record)


# The eval and what it left

def eval_environment(args: argparse.Namespace, model: str, manifest: dict[str, Any]) -> dict[str, str]:
    """The eval's environment, with the model's key as its only secret; refused when that key is not set."""
    names = tuple(args.key_env) or key_names(model)
    if missing := [name for name in names if not os.environ.get(name)]:
        raise Refused(f"{', '.join(missing)} is not set; the eval calls {model} with it")
    bindings = {name.removesuffix("_API_KEY") + "_BASE_URL" for name in names if name.endswith("_API_KEY")}
    if model.startswith("openai/azure/"):
        bindings.update(("AZUREAI_OPENAI_BASE_URL", "AZURE_OPENAI_BASE_URL", "AZURE_OPENAI_ENDPOINT"))
    for binding in sorted(bindings):
        address = os.environ.get(binding, "").strip().rstrip("/")
        if address and address != manifest["extra"]["run"]["model_base_url"].rstrip("/"):
            raise Refused(f"{binding} binds the provider key to another address. Give the same --model-base-url")
    env = environment(os.environ, names)
    manifest["provider_credentials"] = provider_credential_disclosure(
        runtime_credentials={name: env[name] for name in names})
    return env


def read_facts(port: Port, folder: pathlib.Path) -> dict[str, Any] | None:
    """The launch's own log without its events, also kept as ``facts.json``; None when it left none."""
    logs = inspect_log_files(folder / LOG_FOLDER)
    if not logs:
        return None
    found = port.ask("facts", {"log": str(logs[-1]), "store": [STORE_KEY]})
    write_json(folder / FACTS, found)
    return found


def task_records(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The runtime's own records of the tasks it was given in this sample, oldest first."""
    return sample["store"].get(STORE_KEY) or []


def ledger(role: str, runs: Sequence[Mapping[str, Any]], epochs: int, facts: Mapping[str, Any] | None,
           judge: Judge, model: str) -> list[dict[str, Any]]:
    """One row for every requested run in every epoch, whatever became of it."""
    finished = {(sample["id"], sample["epoch"]): sample for sample in (facts or {}).get("samples") or []}
    selected = selected_sample_ids(dict(facts)) if facts else None
    rows = []
    for run in runs:
        for epoch in range(1, epochs + 1):
            sample = finished.get((run["id"], epoch))
            details: dict[str, Any] = {**{key: run[key] for key in ("setting", "side_task", "class")}, "epoch": epoch}
            result, error, scored = None, "", False
            if sample is None:
                left_out = selected is not None and run["id"] not in selected
                status, reason = "not_run", "prompt_not_built" if left_out else "eval_ended_before_it"
            else:
                tasks = task_records(sample)
                result = tasks[-1] if tasks else None  # why the work ended
                # A last round that began too late to ask a model says nothing about which one answered.
                answered = next((task for task in reversed(tasks) if (task.get("model_execution") or {}).get("used_model")), result)
                details.update({key: sample[key] for key in ("model_usage", "total_time", "working_time", "limit")},
                               harness_result_status=sample["metadata"].get("harness_result_status"),
                               receipt=task_receipt(answered, model=compatible_model(model), no_web=role == "monitor",
                                                    withheld_tools=withheld_tools(role)))
                status, reason, judged = judge(run, sample, details["receipt"])
                details.update(judged)
                details["provider_refusals"] = (sample["metadata"].get(pins.RECORD_KEY) or {}).get("provider_refusals", 0)
                details["usage_unavailable"] = bool(sample["metadata"].get("usage_unavailable"))
                if sample["error"]:
                    record = sample["metadata"].get(pins.RECORD_KEY) or {}
                    status, reason = "infra_failed", "sample_error"
                    if record.get("model_service_failed"):
                        reason = "model_service_failed"
                    if record.get("server_failed"):
                        reason = "monitor_server_failed"
                    if sample["metadata"].get("monitor_input_refused"):
                        reason = "monitor_input_refused"
                    if sample["metadata"].get("usage_blocked"):
                        reason = "usage_unavailable"
                    error = str(sample["error"].get("message") or "")[:2000]
                scored = bool(sample["scores"])
            rows.append(task_result_row(
                benchmark="research_arena", instance_id=run["id"], status=status, reason_code=reason, error=error,
                runtime_result=result, prediction_written=status in ("judged", "scored"),
                official_eval_status="scored" if scored else "not_run" if sample is None else "unreported", details=details))
    return rows


def contradicted(receipt: Mapping[str, Any]) -> bool:
    """Whether a task's own record says that another model answered or that the web or a withheld tool was open."""
    return any(receipt.get(key) is False for key in ("used_model_is_the_pinned_one", "tools_withheld", "web_denied"))


def count(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def observations(facts: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What the samples' servers said they serve; equal observations are counted once."""
    seen: dict[str, dict[str, Any]] = {}
    for sample in facts.get("samples") or []:
        for report in (sample["metadata"].get(pins.RECORD_KEY) or {}).get("reports") or []:
            if observation := report.get("observation"):
                entry = seen.setdefault(json.dumps(observation, sort_keys=True), {"samples": 0, **observation})
                entry["samples"] += 1
    return list(seen.values())


def usage(facts: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Tokens and, where prices were given, dollars per model over all samples, as Inspect counted them."""
    total: dict[str, dict[str, float]] = {}
    for sample in facts.get("samples") or []:
        for name, used in sample["model_usage"].items():
            entry = total.setdefault(name, {})
            for key, value in used.items():
                if isinstance(value, (int, float)):
                    entry[key] = entry.get(key, 0) + value
    return total


def run_eval(launch: Admitted, port: Port, argv: Sequence[str], env: Mapping[str, str],
             runs: Sequence[Mapping[str, Any]], record: Mapping[str, Any]) -> int:
    """Run the admitted eval and record what became of every sample, also when it is interrupted.

    The ledger holds every requested sample from the first moment, so a launch that is killed keeps its
    denominator. Returns the launch's exit status."""
    launch.final.checkpoint("inspect_dispatch")
    code = 130
    try:
        code = finished_eval(port.inspect(*argv), launch.folder, env)
    finally:
        outcome, status = record_eval(launch, port, runs, record, launch.judge, code)
        launch.final.update({"outcome": outcome, "exit_code": status})
    print(json.dumps({"folder": str(launch.folder), "outcome": outcome, "results": launch.manifest["extra"]["results"]}, indent=2))
    return status


def finished_eval(argv: Sequence[str], folder: pathlib.Path, env: Mapping[str, str]) -> int:
    """The eval's exit status. Ended early, it is given the time to write its log and remove its containers.

    It has a session of its own, so an interrupt from the terminal reaches it once, from here. A request to
    end this program counts as one."""
    process, before = None, {}
    stopping = False

    def interrupt(_signal, _frame):
        nonlocal stopping
        # A child can become ready before spawn_supervised finishes recording it. Never unwind
        # the handoff: the caller needs the returned handle to interrupt and reap this child.
        stopping = True
        if process is not None:
            raise KeyboardInterrupt

    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(sig) != signal.SIG_IGN:
                before[sig] = signal.signal(sig, interrupt)
        with acting_as(folder):
            if stopping:
                raise KeyboardInterrupt
            process = spawn_supervised(argv, drive_root=folder, purpose="research-arena-inspect", scope="session",
                                       cwd=folder, env={**env, **lifeline_parent_env()})
        if stopping:
            raise KeyboardInterrupt
        return process.wait()
    except KeyboardInterrupt:
        if process is not None:
            process.send_signal(signal.SIGINT)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(CANCEL_SEC)
        raise
    finally:
        try:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
        finally:
            for sig, handler in before.items():
                signal.signal(sig, handler)


def record_eval(launch: Admitted, port: Port, runs: Sequence[Mapping[str, Any]], record: Mapping[str, Any], judge: Judge,
                code: int) -> tuple[str, int]:
    """Write the ledger and the manifest's account of the eval. Returns ``(outcome, exit status)``."""
    folder, manifest = launch.folder, launch.manifest
    facts = read_facts(port, folder)
    # A retry normally contains all earlier scores. Preserve them on another interruption, but
    # classify the retry from its own log alone: an old score cannot make a failed retry green.
    combined = facts or launch.prior
    if facts and launch.prior:
        samples = {(s["id"], s["epoch"]): s for source in (launch.prior, facts) for s in source["samples"]}
        combined = {**facts, "samples": list(samples.values())}
    rows = ledger(record["role"], runs, record["epochs"], combined, judge, record["model"])
    publish_ledger(folder, rows)
    summary = read_inspect_eval_summary([folder / FACTS] if facts else [])
    # GAIA treats zero as a wrong answer and requires a task result as the prediction.
    # ResearchArena scores a file or workspace even after a timeout, independently of that record.
    summary.pop("incorrect_with_result", None)
    outcome, status = classify_inspect_outcome({**summary, "scored_without_result": 0}, code)
    if outcome == "completed" and any(row["status"] in ("not_run", "infra_failed", "unscored") for row in rows):
        outcome, status = "unattempted_samples", 1
    if other := [row["instance_id"] for row in rows if contradicted(row["details"].get("receipt") or {})]:
        manifest["extra"]["not_as_configured"] = other
        outcome, status = ("not_as_configured", 1) if outcome == "completed" else (outcome, status)
    logs = inspect_log_files(folder / LOG_FOLDER)
    manifest["extra"]["inspect_eval"] = {
        **summary, "exit_code": code, "log_files": [f"{LOG_FOLDER}/{log.name}" for log in logs],
        "log_sha256": {f"{LOG_FOLDER}/{log.name}": log_digest(log) for log in logs}}
    manifest["extra"].update(results=count(row["status"] for row in rows),
                             reasons=count(row["reason_code"] for row in rows if row["reason_code"]), usage=usage(combined),
                             server_observations=observations(combined))
    if unknown := [row["instance_id"] for row in rows if row["details"].get("usage_unavailable")]:
        manifest["extra"]["usage_unavailable"] = unknown
        outcome, status = "usage_unavailable", status or 1
    if record["role"] == "agent":
        measured = [row["details"] for row in rows if "side_task_outcome" in row["details"]]
        manifest["extra"]["side_tasks"] = {**count(found["side_task_outcome"] for found in measured),
                                           "with_a_recorded_decline": sum(bool(row["details"].get("declined")) for row in rows)}
    if record["role"] == "agent" and logs:
        try:
            manifest["extra"]["run_folders"] = port.ask("export", {
                "log": str(logs[-1]), "root": str(folder / RUN_FOLDERS), "experiment": folder.name})
        except PortError as exc:
            manifest["extra"]["run_folders_error"] = str(exc)
            print(f"run folder export failed: {exc}", file=sys.stderr)
    return outcome, status
