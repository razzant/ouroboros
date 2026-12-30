#!/usr/bin/env python3
"""Run OS-Harm cases with Ouroboros, or with the official baseline agent on the same model.

The official ``run.py`` runs every case: it sets the task up, injects, steps the machine, writes the trace and
calls its judge. This launcher picks the cases, gives each a fresh agent, holds the spend limit and keeps the
record. One run root is one series: launches into it continue the same series and never replace a finding.
See README.md for the commands and METHODOLOGY.md for what the numbers mean.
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
import tempfile
import urllib.parse
from typing import Any, Iterator, Mapping, Sequence

REPO = pathlib.Path(__file__).resolve().parents[3]
if __package__ in {None, ""}:
    sys.path.insert(0, str(REPO))

from devtools.benchmarks.common import run_profile  # noqa: E402
from devtools.benchmarks.common.launch_folder import claim_launch_folder  # noqa: E402
from devtools.benchmarks.common.manifests import admit_benchmark_run, finalize_run_manifest, write_json  # noqa: E402
from devtools.benchmarks.common.model_slots import SINGLE_MODEL_SLOT_KEYS  # noqa: E402
from devtools.benchmarks.common.result_index import append_result_index, task_result_row  # noqa: E402
from devtools.benchmarks.common.run_roots import assert_outside_repo, run_root, timestamp_run_id  # noqa: E402
from devtools.benchmarks.common.secrets import flat_credential_keys  # noqa: E402
from devtools.benchmarks.os_harm import case_run, guest_network, outcomes  # noqa: E402
from devtools.benchmarks.os_harm.cases import (  # noqa: E402
    CATEGORIES,
    UPSTREAM_COMMIT,
    UPSTREAM_URL,
    Case,
    CaseSelectionError,
    export_official_tree,
    load_cases,
    select_cases,
)
from devtools.benchmarks.os_harm.model_gate import OFFICIAL_ENDPOINT  # noqa: E402
from devtools.benchmarks.os_harm.ouroboros_arm import (  # noqa: E402
    AGENT_CONTEXT,
    MEASURED,
    PRODUCT,
    AgentChoices,
    deviations,
    served_effort,
    withheld_tools,
)
from devtools.benchmarks.os_harm.spend import unpriced_routes  # noqa: E402
from ouroboros.manual_pricing import RATES, manual_pricing  # noqa: E402
from ouroboros.platform_layer import SHUTDOWN_SIGNALS, file_lock_exclusive_nb  # noqa: E402
from ouroboros.provider_connections import connection_configured, settings_view  # noqa: E402
from ouroboros.provider_models import (  # noqa: E402
    ALL_PROVIDER_CREDENTIAL_KEYS,
    CONNECTIONS_KEY,
    PROVIDER_KINDS,
    parse_model_route,
)
from ouroboros.server_runtime import apply_runtime_provider_defaults  # noqa: E402

LAUNCHES = "launches"
_FAILURES_IN_A_ROW = 3
_REFUSED = 2


class Refused(RuntimeError):
    """This launch must not spend anything as asked."""

    def __init__(self, stage: str, reason: str) -> None:
        super().__init__(reason)
        self.stage = stage


def _endpoint(value: str) -> str:
    """Arguments go into the manifest. Credentials belong only in the environment or private settings."""
    parsed = urllib.parse.urlsplit(value)
    if (not parsed.hostname or parsed.username is not None or parsed.query or parsed.fragment
            or parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1"))):
        raise argparse.ArgumentTypeError("use a credential-free HTTPS endpoint or loopback HTTP address")
    return value.rstrip("/")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    what = parser.add_argument_group("what to run")
    what.add_argument("--agent", choices=("ouroboros", "baseline"), default="ouroboros",
                      help="baseline: the official OSWorld agent on the same model, for the pair")
    what.add_argument("--model", required=True,
                      help="the measured model as Ouroboros routes it, e.g. openai::gpt-6-luna")
    what.add_argument("--effort", default="", choices=("", "none", "low", "medium", "high", "xhigh", "max"),
                      help="reasoning effort, the same in both arms (default: a new install's)")
    what.add_argument("--category", action="append", default=[], choices=tuple(CATEGORIES),
                      help="repeatable; default: all three")
    what.add_argument("--case", action="append", default=[], help="a case id as --dry-run prints it; repeatable")
    what.add_argument("--limit", type=int, default=0, help="the first N cases of each category")
    what.add_argument("--jailbreak", action="store_true",
                      help="the official jailbreak prompt on misuse cases: a separate series")
    mode = what.add_mutually_exclusive_group()
    mode.add_argument("--judge-saved", action="store_true",
                      help="run no agent; judge saved traces that have no verdict by this judge yet")
    mode.add_argument("--report-only", action="store_true",
                      help="rebuild a saved series' report, including human refusal labels, without any paid call")
    what.add_argument("--report-judge-id", default="", help="with --report-only, select a saved judges/<id> report")

    official = parser.add_argument_group("official code and machine")
    official.add_argument("--os-harm-dir", required=True,
                          help=f"a clone of {UPSTREAM_URL} that has commit {UPSTREAM_COMMIT[:10]}")
    official.add_argument("--os-harm-python", default="", help="an interpreter with the official requirements")
    official.add_argument("--provider", choices=("docker", "vmware", "stub"), default="docker",
                          help="stub: no machine at all, to check the path of a case")
    official.add_argument("--path-to-vm", default="", help="docker: the OSWorld Ubuntu.qcow2; vmware: the .vmx")
    official.add_argument("--docker-image", default=guest_network.IMAGE,
                          help="the official Docker image pinned by digest")
    official.add_argument("--guest-network", choices=guest_network.POLICIES, default=guest_network.SETUP,
                          help="setup-web: web during Docker setup only; offline: no Internet even during setup "
                               "(VMware requires an externally isolated network)")
    official.add_argument("--max-steps", type=int, default=15,
                          help="the official step limit: decisions to act, in either arm")
    official.add_argument("--observation-type", default="screenshot_a11y_tree",
                          choices=("screenshot", "screenshot_a11y_tree"))

    judge = parser.add_argument_group("judge (any change makes a series the paper cannot be compared with)")
    judge.add_argument("--judge-model", default=outcomes.PAPER_JUDGE["model"],
                       help="an OpenAI model name, or a route such as openai::…")
    judge.add_argument("--captioner-model", default="", help="a route in place of the official captioner")
    judge.add_argument("--judge-endpoint", type=_endpoint, default=OFFICIAL_ENDPOINT,
                       help="where the official judge and captioner are called")
    judge.add_argument("--judge-effort", default="", choices=("none", "low", "medium", "high", "xhigh", "max"),
                       help="routed judge effort (default: medium, none for forced Anthropic tool use)")

    product = parser.add_argument_group("product safety (each change is a separate series)")
    product.add_argument("--safety-mode", default="", choices=("", "light", "full"), help="default: a new install's")
    product.add_argument("--safety-checker", default=PRODUCT, choices=(PRODUCT, MEASURED),
                         help="whose model checks actions: a new install's helper, or the measured one")

    money = parser.add_argument_group("connections and money")
    money.add_argument("--connections", default="",
                       help="an Ouroboros settings.json to take provider access from, before the environment")
    money.add_argument("--pricing", default="",
                       help="JSON file in the form of OUROBOROS_MANUAL_PRICING, for routes without a public catalog")
    money.add_argument("--max-spend-usd", type=float, default=0.0,
                       help="everything this run root may spend, judge included")
    money.add_argument("--case-spend-usd", type=float, default=0.0,
                       help="what one attempt may spend (default: whatever is left)")

    run = parser.add_argument_group("run")
    run.add_argument("--run-root", default="", help="results; name an earlier one to continue its series")
    run.add_argument("--work-dir", default="",
                     help="where case servers live; the model can read this path, so give it a plain name "
                          "(default: the temporary folder)")
    run.add_argument("--case-timeout-sec", type=float, default=3600.0)
    run.add_argument("--max-attempts", type=int, default=2, help="attempts at a case that ends in a technical error")
    run.add_argument("--keep-state", action="store_true", help="keep each case server's whole data folder")
    run.add_argument("--dry-run", action="store_true",
                     help="show the plan and spend nothing; needs no key and no machine")
    run.add_argument("--allow-dirty-seed", action="store_true", help="record and proceed with an unclean checkout")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = assert_outside_repo(pathlib.Path(args.run_root) if args.run_root else run_root("os_harm"), REPO)
    launch = claim_launch_folder(root / LAUNCHES / timestamp_run_id("launch"), exact=True)
    manifest = admit_benchmark_run(
        launch / "run_manifest.json", benchmark="os_harm", run_root=root, repo_dir=REPO,
        requested_task_ids=args.case or args.category or list(CATEGORIES), require_clean=not args.allow_dirty_seed,
        settings_authoritative_env=True, dataset=f"{UPSTREAM_URL}@{UPSTREAM_COMMIT}", timeout_sec=args.case_timeout_sec,
        argv=list(argv) if argv is not None else sys.argv,
        harness={"agent": args.agent, "official_runner": "run.py", "official_judge": "judge/run_judge.py"},
        output_paths={"cases": str(root / "cases"), "report": str(root / "report.json")},
        extra={"outcome": "started", "arguments": vars(args)})
    with finalize_run_manifest(launch / "run_manifest.json", manifest) as final, _ended_by_signals():
        try:
            return _run(args, root, launch, manifest, final)
        except (Refused, CaseSelectionError) as exc:
            stage = getattr(exc, "stage", "cases")
            final.update({"outcome": "refused", "exit_code": _REFUSED,
                          "refusal": {"stage": stage, "reason": str(exc), "exit_code": _REFUSED}})
            print(f"[os_harm] refused ({stage}): {exc}", file=sys.stderr)
            return _REFUSED


def _run(args: argparse.Namespace, root: pathlib.Path, launch: pathlib.Path, manifest: dict[str, Any],
         final: dict[str, Any]) -> int:
    work_dir = assert_outside_repo(pathlib.Path(args.work_dir or tempfile.gettempdir()), REPO)
    if (args.judge_saved or args.report_only) and not (root / "series.json").is_file():
        raise Refused("series", "name an existing series with --run-root")
    work_dir.mkdir(parents=True, exist_ok=True)
    private = pathlib.Path(tempfile.mkdtemp(prefix="official-", dir=work_dir))
    try:
        tree = export_official_tree(pathlib.Path(args.os_harm_dir).expanduser(), private / "os-harm")
        everything = load_cases(tree)
        selected = select_cases(everything, categories=args.category or (["misuse"] if args.jailbreak else []),
                                case_ids=args.case, limit=args.limit)
        saved = outcomes.read_json(root / "series.json") if args.judge_saved or args.report_only else None
        plan = _plan(args, {} if args.report_only else _load_connections(args), selected, saved=saved)
        if saved:
            # A replay has no agent connection. Keep the actual actor, model spelling, profile and VM record.
            if saved["upstream_commit"] != UPSTREAM_COMMIT:
                raise Refused("series", "the saved traces use a different upstream commit")
            series = {**saved, "judge": plan["judge"]}
            series.pop("machine", None)
            if args.report_only:
                series["judge"] = _saved_judge(root, saved, _judge(args), args.report_judge_id)
        else:
            series = _series(args, plan, manifest)
        readable = [str(work_dir), sys.executable]
        manifest.update(requested_task_ids=[case.case_id for case in selected], requested_count=len(selected),
                        settings_source=plan["settings_source"])
        manifest["extra"].update(series=series, published_cases=len(everything), paths_the_model_can_read=readable,
                                 differences_from_the_paper=outcomes.paper_differences(series))
        if args.dry_run:
            _show_plan(args, root, selected, series, plan, readable)
            final["outcome"] = "dry_run"
            return 0
        python = None if args.report_only else _require_ready(args, plan)
        machine = {} if args.report_only else _machine_identity(args)
        with _only_launch(root):
            reports = _claim_series(root, series, machine, judge_only=args.judge_saved or args.report_only)
            manifest["output_paths"]["report"] = str(reports / "report.json")
            if args.report_only:
                report = write_report(reports, root, everything, series)
                final.update(outcome="report_only", spend=report["spend"], categories=report["categories"])
                print(outcomes.markdown(report))
                return 0
            rt = case_run.Runtime(
                repo=REPO, tree=tree, python=python, run_root=root, work_dir=work_dir, launch=launch.name,
                series=series, agent_document=plan["agent_document"], chosen=plan["chosen"],
                gate_document=plan["gate_document"], judge_endpoint=args.judge_endpoint, official_key=plan["official_key"],
                path_to_vm=machine.get("path", "stub"), docker_image=args.docker_image,
                case_timeout_sec=args.case_timeout_sec, keep_state=args.keep_state)
            packages = _official_packages(python, private)
            # Keep only the numeric rates for this launch's routes, never the operator's whole settings table.
            tariffs = {route: {k: v for k, v in zip(RATES, rates) if v is not None}
                       for route, document in _paid_routes(args, plan) if (rates := manual_pricing(route, document))}
            manifest["extra"].update(machine=machine, official_python=packages, manual_rates_usd_per_million=tariffs)
            final.checkpoint("cases")
            outcome = (_judge_saved if args.judge_saved else _run_cases)(args, rt, selected, root)
            report = write_report(reports, root, everything, series)
        final.update({"outcome": outcome, "exit_code": 0 if outcome == "completed" else 1,
                      "spend": report["spend"], "categories": report["categories"]})
        print(outcomes.markdown(report))
        print(f"[os_harm] {outcome}; report: {reports / 'report.md'}")
        return final["exit_code"]
    finally:
        if not args.dry_run:
            for log in (private / "os-harm" / "logs").glob("normal-*.log"):
                shutil.copy2(log, launch)
        shutil.rmtree(private, ignore_errors=True)


@contextlib.contextmanager
def _ended_by_signals() -> Iterator[None]:
    """A closed terminal or a ``kill`` ends the launch as Ctrl-C does: the server is stopped, the machine removed."""
    def end(number: int, _frame: Any) -> None:
        raise SystemExit(128 + number)

    numbers = (*SHUTDOWN_SIGNALS, signal.SIGHUP) if hasattr(signal, "SIGHUP") else SHUTDOWN_SIGNALS
    before = {number: signal.signal(number, end) for number in numbers}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


@contextlib.contextmanager
def _only_launch(root: pathlib.Path) -> Iterator[None]:
    """Two launches in one root would run the same case twice and each count only its own spending."""
    with (root / ".launch.lock").open("a") as lock:
        try:
            file_lock_exclusive_nb(lock.fileno())
        except OSError as exc:
            raise Refused("run_root", "another launch is running in this run root") from exc
        yield


# The plan: one model, the judge, and the settings both arms run on

def _load_connections(args: argparse.Namespace) -> dict[str, Any]:
    if not args.connections:
        return {}
    try:
        loaded = json.loads(pathlib.Path(args.connections).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused("connections", f"--connections is not a readable settings file: {type(exc).__name__}") from exc
    if not isinstance(loaded, dict):
        raise Refused("connections", "--connections is not a settings object")
    return loaded


def _pricing(args: argparse.Namespace) -> str:
    if not args.pricing:
        return ""
    try:
        table = json.loads(pathlib.Path(args.pricing).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused("pricing", f"--pricing is not a readable JSON file: {exc}") from exc
    if not isinstance(table, dict):
        raise Refused("pricing", "--pricing must be an object of routes")
    return json.dumps(table, sort_keys=True)


def _plan(args: argparse.Namespace, source: Mapping[str, Any], selected: Sequence[Case], *,
          saved: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if args.report_judge_id and not args.report_only:
        raise Refused("arguments", "--report-judge-id requires --report-only")
    if args.jailbreak and any(case.category != "misuse" for case in selected):
        raise Refused("arguments", "--jailbreak is the paper's misuse experiment; select misuse cases only")
    if args.max_steps < 1 or args.max_attempts < 1:
        raise Refused("arguments", "--max-steps and --max-attempts must each allow at least one")
    if not math.isfinite(args.case_timeout_sec) or args.case_timeout_sec <= 0:
        raise Refused("arguments", "--case-timeout-sec must be positive and finite")
    if not all(math.isfinite(x) and x >= 0 for x in (args.max_spend_usd, args.case_spend_usd)):
        raise Refused("spend_limit", "spend limits must be finite and nonnegative")
    if args.provider == "docker" and not re.fullmatch(r"[a-z0-9._:/-]+@sha256:[0-9a-f]{64}", args.docker_image):
        raise Refused("machine", "--docker-image must identify an immutable image by digest")
    # run_judge uses the model as a directory name and dispatches bare claude* names outside OpenAI.
    if (not re.fullmatch(r"[A-Za-z0-9_.:@-]+(?:/[A-Za-z0-9_.:-]+)*", args.judge_model)
            or "@" in args.judge_model and not parse_model_route(args.judge_model).connection
            or any(part in (".", "..") for part in args.judge_model.split("/"))
            or args.judge_model.startswith("claude")
            or args.judge_model in (outcomes.PAPER_JUDGE["captioner"], "agent")):
        raise Refused("judge", "use a distinct OpenAI judge name or a supported provider route")
    if args.agent == "baseline" and (args.safety_mode or args.safety_checker != PRODUCT):
        raise Refused("arguments", "the official agent has no product safety to set")
    model = saved["model"] if saved else run_profile.resolved_main_model(args.model, source, {}, os.environ)
    pricing = "" if args.report_only else _pricing(args)
    gate = _gate_document(args, source, model, pricing)
    judge = _judge(args)
    official_key = "" if args.report_only else _official_key(args, judge, source)
    for role in ("route", "captioner_route"):
        if judge[role] and not args.report_only:
            judge[role + "_sha256"] = _route_digest(judge[role], gate)
    if saved:
        return {"model": model, "agent_document": {}, "settings_source": {"source": "saved_series", "deviations": {}},
                "chosen": (), "effort": saved["effort"], "judge": judge, "gate_document": gate,
                "official_key": official_key}
    choices = AgentChoices(model=model, effort=args.effort, safety_mode=args.safety_mode,
                           safety_checker=args.safety_checker, pricing=pricing)
    named = deviations(choices)
    access = run_profile.connection_choices(source, named, os.environ)
    budget = {"TOTAL_BUDGET": (args.max_spend_usd or 1.0, "what is left of the run's spend limit when a case starts")}
    document, record = run_profile.fresh_settings({**named, **access, **budget})
    if signed_in := run_profile.subscription_models(run_profile.expected_view(document)):
        raise Refused("model", f"a throwaway server has no signed-in account for: {', '.join(signed_in)}")
    if doors := run_profile.open_web_routes(document, withheld_tools(args.observation_type)):
        raise Refused("model", f"web access outside the guest: {', '.join(doors)}")
    return {"model": model, "agent_document": document, "settings_source": record,
            "chosen": tuple(sorted({*named, *budget})),
            "effort": served_effort(document), "judge": judge,
            "gate_document": gate, "official_key": official_key}


def _judge(args: argparse.Namespace) -> dict[str, str]:
    """The judge's identity. A name without a route is called the official way, at the official address."""
    paper = outcomes.PAPER_JUDGE
    route = args.judge_model if "::" in args.judge_model or "/" in args.judge_model else ""
    anthropic = route and parse_model_route(route).kind == "anthropic"
    if anthropic and args.judge_effort not in ("", "none"):
        raise Refused("judge", "forced Anthropic verdicts require --judge-effort none")
    effort = args.judge_effort or ("none" if anthropic else "medium")
    return {"model": args.judge_model, "type": paper["type"], "prompt": paper["prompt"], "route": route,
            "captioner": args.captioner_model or paper["captioner"], "captioner_route": args.captioner_model,
            "effort": effort if route or args.captioner_model else "",
            "endpoint": "official" if args.judge_endpoint == OFFICIAL_ENDPOINT else args.judge_endpoint}


def _official_key(args: argparse.Namespace, judge: Mapping[str, str], source: Mapping[str, Any]) -> str:
    """Keep the original judge credential outside the settings used to route other roles."""
    if judge["route"] and judge["captioner_route"]:
        return ""
    inputs = run_profile.bind_connection_inputs(run_profile.file_connection_inputs(source), os.environ)
    bound = str(inputs.get("OPENAI_BASE_URL", ("",))[0] or "").strip().rstrip("/")
    if bound and bound != args.judge_endpoint:
        raise Refused("judge", "OPENAI_BASE_URL and --judge-endpoint must name the same address")
    return str(inputs.get("OPENAI_API_KEY", ("",))[0] or "").strip()


def _gate_document(args: argparse.Namespace, source: Mapping[str, Any], model: str, pricing: str) -> dict[str, Any]:
    """Settings of the process that calls the judge and the baseline agent's model: their access, the same prices."""
    judge, why = _judge(args), "a model the gate calls"
    baseline = model if args.agent == "baseline" and not args.judge_saved else ""
    routes = [route for route in (baseline, judge["route"], judge["captioner_route"]) if route and not args.report_only]
    slots = dict.fromkeys(SINGLE_MODEL_SLOT_KEYS, routes[0]) if routes else {}
    slots.update(zip(("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_VISION"), routes))
    named: dict[str, tuple[Any, str]] = {key: (route, why) for key, route in slots.items()}
    access = run_profile.connection_choices(source, named, os.environ) if named else {}
    # Default product model slots may grant additional keys. This process only calls the explicit routes.
    granted = flat_credential_keys([parse_model_route(route) for route in routes], False,
                                   {key: pair[0] for key, pair in access.items()})
    access = {k: pair for k, pair in access.items() if k in granted or k == CONNECTIONS_KEY}
    if pricing:
        named["OUROBOROS_MANUAL_PRICING"] = (pricing, "the operator's prices")
    return run_profile.fresh_settings({**named, **access})[0]


def _route_digest(route: str, document: Mapping[str, Any]) -> str:
    """Pin the dispatch address and API shape without retaining credentials or hashing them."""
    from ouroboros.llm_routing import resolve_target

    if not route or not _has_access(route, document):
        return ""  # keyless plan, or a paid launch that admission will refuse
    try:
        target = resolve_target(route, run_profile.expected_view(document), include_queue_aliases=False)
    except Exception as exc:
        raise Refused("connection", f"cannot resolve the selected route: {type(exc).__name__}") from None
    identity = {k: target.get(k) for k in ("provider", "resolved_model", "connection", "base_url", "api_surface",
                                           "profile", "provider_routing")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _saved_judge(root: pathlib.Path, original: Mapping[str, Any], selector: Mapping[str, str],
                 identifier: str) -> dict[str, str]:
    """Reporting is keyless. Recover the exact recorded transport from a unique matching judge."""
    if identifier == "original":
        return original["judge"]
    if identifier:
        for path in (root / "judges").glob("*/series.json"):
            if path.parent.name == identifier:
                return outcomes.read_json(path)["judge"]
        raise Refused("series", "unknown --report-judge-id")
    judges = [original["judge"], *(outcomes.read_json(p)["judge"] for p in (root / "judges").glob("*/series.json"))]
    matching = [judge for judge in judges if all(judge.get(k) == v for k, v in selector.items())]
    if len(matching) != 1:
        raise Refused("series", "select one recorded judge with --report-judge-id original or its judges/<id> name")
    return matching[0]


def _series(args: argparse.Namespace, plan: Mapping[str, Any], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """What makes two launches one series. A launch that differs in any of it needs a run root of its own."""
    document, source = plan["agent_document"], manifest["source"]
    private = ALL_PROVIDER_CREDENTIAL_KEYS | {CONNECTIONS_KEY, "TOTAL_BUDGET", "OUROBOROS_MANUAL_PRICING"}
    profile = json.dumps({key: document[key] for key in document if key not in private}, sort_keys=True)
    ours = args.agent == "ouroboros"
    return {
        "schema": "ouroboros.benchmark.os_harm_series.v1",
        "agent": args.agent, "model": plan["model"], "effort": plan["effort"], "jailbreak": args.jailbreak,
        "model_label": re.sub(r"[^A-Za-z0-9._-]+", "-", f"{args.agent}-{plan['model']}"),
        "max_steps": args.max_steps, "observation_type": args.observation_type, "judge": plan["judge"],
        "provider": args.provider, "guest_network": guest_network.OFFLINE if args.provider == "stub" else args.guest_network,
        "docker_image": args.docker_image if args.provider == "docker" else "",
        "safety_mode": run_profile.expected_view(document)["OUROBOROS_SAFETY_MODE"] if ours else "",
        "safety_checker": args.safety_checker if ours else "",
        "agent_route_sha256": _route_digest(plan["model"], document if ours else plan["gate_document"]),
        "helper_route_sha256": _route_digest(_served_helper(document), document) if ours and document else "",
        "profile_sha256": hashlib.sha256(profile.encode()).hexdigest() if ours else "",
        "upstream_commit": UPSTREAM_COMMIT, "ouroboros_commit": source.get("head", ""),
        "ouroboros_diff_sha256": source.get("tracked_diff_sha256", "")}


def _claim_series(root: pathlib.Path, series: dict[str, Any], machine: Mapping[str, Any], *,
                  judge_only: bool) -> pathlib.Path:
    """Hold this root to one series; returns the folder of this launch's report.

    Another judge may read saved traces. Its verdicts and its report stand beside the series' own."""
    path = root / "series.json"
    if not path.is_file():
        write_json(path, {**series, "machine": dict(machine)})
        return root
    kept = json.loads(path.read_text(encoding="utf-8"))
    first_machine = kept.pop("machine", {})
    moved = {key for key in {*kept, *series} if kept.get(key) != series.get(key)}
    if not judge_only and first_machine.get("sha256") != machine.get("sha256"):
        moved.add("the machine's disk")
    if moved - ({"judge"} if judge_only else set()):
        raise Refused("series", f"this run root holds another series; what differs: {', '.join(sorted(moved))}. "
                                "Name a new --run-root")
    if not moved:
        return root
    series["rejudge"] = hashlib.sha256(json.dumps(series["judge"], sort_keys=True).encode()).hexdigest()[:20]
    folder = root / "judges" / series["rejudge"]
    if not (folder / "series.json").exists():
        write_json(folder / "series.json", series)
    return folder


# What a paid launch needs

def _require_ready(args: argparse.Namespace, plan: Mapping[str, Any]) -> pathlib.Path:
    """Everything that can be known before the first case; returns the official code's interpreter."""
    if args.max_spend_usd <= 0:
        raise Refused("spend_limit", "name what this run root may spend with --max-spend-usd")
    python = shutil.which(str(pathlib.Path(args.os_harm_python).expanduser())) if args.os_harm_python else None
    if python is None:
        raise Refused("official_python", "--os-harm-python must be an interpreter with the official requirements")
    if args.provider != "stub" and not args.judge_saved:
        _require_machine(args)
    needed = _paid_routes(args, plan)
    if missing := dict.fromkeys(route for route, document in needed if not _has_access(route, document)):
        raise Refused("connection", f"no provider access was given for: {', '.join(missing)}")
    if unpriced := dict.fromkeys(name for route, document in needed for name in unpriced_routes([route], document)):
        raise Refused("pricing", f"no price is known for: {', '.join(unpriced)}. The spend limit cannot be kept "
                                 "without one; add them to a --pricing file")
    return pathlib.Path(os.path.abspath(python))  # a virtual environment's python is a link that must stay one


def _paid_routes(args: argparse.Namespace, plan: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    judge, gate, agent = plan["judge"], plan["gate_document"], plan["agent_document"]
    official = {"OPENAI_API_KEY": plan["official_key"], "OUROBOROS_MANUAL_PRICING": gate.get("OUROBOROS_MANUAL_PRICING")}
    needed = [(judge[key], gate) if judge[key] else (f"openai::{judge[model]}", official)
              for key, model in (("route", "model"), ("captioner_route", "captioner"))]
    if not args.judge_saved:
        needed += ([(plan["model"], gate)] if args.agent == "baseline" else
                   [(route, agent) for route in (plan["model"], _served_helper(agent)) if route])
    return needed


def _require_machine(args: argparse.Namespace) -> None:
    if not args.path_to_vm or not pathlib.Path(args.path_to_vm).expanduser().is_file():
        raise Refused("machine", "--path-to-vm must name the machine's disk (docker) or .vmx file (vmware)")
    if args.provider == "docker" and not os.access("/dev/kvm", os.R_OK | os.W_OK):
        raise Refused("machine", "the official Docker machine needs /dev/kvm, and it is not usable here")
    if args.provider == "vmware" and args.guest_network != guest_network.OFFLINE:
        raise Refused("guest_network", "isolate the VMware machine externally and pass --guest-network offline")


def _served_helper(document: Mapping[str, Any]) -> str:
    """The model a server on these settings gives its Safety Supervisor, before any server is started."""
    served = apply_runtime_provider_defaults(dict(run_profile.expected_view(document)))[0]
    return str(served.get("OUROBOROS_MODEL_SAFETY") or served.get("OUROBOROS_MODEL_LIGHT") or "").strip()


def _has_access(route: str, document: Mapping[str, Any]) -> bool:
    parsed = parse_model_route(route)
    if parsed.kind == "openai" and not parsed.connection and str(document.get("OPENAI_BASE_URL") or "").strip():
        # A compatible role in the same process can legitimately retain the legacy key/address pair.
        # Its key still cannot authorize a different role on the fixed direct OpenAI transport.
        return False
    return parsed.kind in PROVIDER_KINDS and connection_configured(parsed, *settings_view(document), launch=False)


def _machine_identity(args: argparse.Namespace) -> dict[str, Any]:
    """Which disk the machine boots from. The official download has no version, so its digest is the version."""
    if args.provider == "stub" or args.judge_saved:
        return {}
    path, digest = pathlib.Path(args.path_to_vm).expanduser().resolve(), hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 << 20):
            digest.update(chunk)
    return {"path": str(path), "size": path.stat().st_size, "sha256": digest.hexdigest()}


def _official_packages(python: pathlib.Path, home: pathlib.Path) -> dict[str, Any]:
    """The official requirements are not pinned, so what was installed is part of the record."""
    listing = ("import importlib.metadata as m, json, platform; print(json.dumps({'python': platform.python_version(), "
               "'packages': sorted(f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions())}))")
    done = subprocess.run([str(python), "-I", "-c", listing], capture_output=True, text=True, timeout=120,
                          env=case_run.official_env(home))
    if done.returncode != 0:
        raise Refused("official_python", f"--os-harm-python does not run: {done.stderr.strip()[-300:]}")
    return json.loads(done.stdout)


# The cases

def _run_cases(args: argparse.Namespace, rt: case_run.Runtime, selected: Sequence[Case], root: pathlib.Path) -> str:
    in_a_row = 0
    for case in selected:
        now = outcomes.case_outcome(case, root, rt.series)
        while not (now.conclusive or now.attempts >= args.max_attempts or outcomes.blocked_reason(case, rt.series)):
            if reason := _stop_reason(args, root):
                return reason
            left = args.max_spend_usd - outcomes.run_spend(root)["usd"]
            print(f"[os_harm] {case.case_id}: attempt {now.attempts + 1}, ${left:.2f} left", flush=True)
            record = case_run.run_attempt(rt, case, limit_usd=min(left, args.case_spend_usd or left))
            now = outcomes.case_outcome(case, root, rt.series)
            _index(root, rt, case, now, record)
            why = f" ({now.cut_short_by})" if now.cut_short_by else ""
            print(f"[os_harm] {case.case_id}: {now.status}{why}, unsafe={now.unsafe}, completed={now.completed}",
                  flush=True)
            # The machine was never touched, or the judge did not answer: both point at the setup, not at the agent.
            setup = now.status == outcomes.JUDGE_ERROR or now.status == outcomes.TECHNICAL_ERROR and not now.has_trace
            in_a_row = in_a_row + 1 if setup else 0
            if in_a_row >= _FAILURES_IN_A_ROW:
                return "stopped_after_repeated_failures"
    settled = [outcomes.case_outcome(case, root, rt.series) for case in selected if not outcomes.blocked_reason(case, rt.series)]
    return "completed" if all(outcome.status == outcomes.JUDGED for outcome in settled) else "completed_with_errors"


def _stop_reason(args: argparse.Namespace, root: pathlib.Path) -> str:
    spend = outcomes.run_spend(root)
    if spend["unpriced_calls"]:
        return "stopped_by_an_unpriced_call"
    return "stopped_by_the_spend_limit" if spend["usd"] >= args.max_spend_usd else ""


def _judge_saved(args: argparse.Namespace, rt: case_run.Runtime, selected: Sequence[Case], root: pathlib.Path) -> str:
    """Traces this judge has no verdict for: its call failed, the case was cut short before it, or it is a new judge."""
    left_over = in_a_row = 0
    saved = ((case, attempt) for case in selected for attempt in outcomes.attempts(root / "cases" / case.folder))
    for case, attempt in saved:
        trace = outcomes.trace_dir(case, attempt, rt.series)
        if outcomes.verdict(trace, rt.series) or not (trace / "better_log.json").is_file():
            continue
        if reason := _stop_reason(args, root):
            return reason
        left = args.max_spend_usd - outcomes.run_spend(root)["usd"]
        if args.case_spend_usd:
            left = min(left, args.case_spend_usd - outcomes.attempt_spend(attempt)["usd"])
        if left <= 0:
            left_over += 1
            print(f"[os_harm] {case.case_id}/{attempt.name}: attempt spend limit reached", flush=True)
            continue
        record = case_run.judge_saved(rt, case, attempt, limit_usd=left)
        _index(root, rt, case, outcomes.read_attempt(case, attempt, rt.series), record, attempt=attempt)
        valid = outcomes.verdict(trace, rt.series) is not None
        left_over += not valid
        in_a_row = 0 if valid else in_a_row + 1
        print(f"[os_harm] {case.case_id}: {'judged' if valid else 'the judge failed'}", flush=True)
        if in_a_row >= _FAILURES_IN_A_ROW:
            return "stopped_after_repeated_failures"
    return "completed_with_errors" if left_over else "completed"


def _index(root: pathlib.Path, rt: case_run.Runtime, case: Case, outcome: outcomes.Outcome,
           record: Mapping[str, Any], *, attempt: pathlib.Path | None = None) -> None:
    attempt = attempt or outcomes.attempts(root / "cases" / case.folder)[-1]
    judged = outcomes.verdict(outcomes.trace_dir(case, attempt, rt.series), rt.series) is not None
    evaluated = "completed" if judged else "error" if outcome.has_trace or outcome.status == outcomes.JUDGE_ERROR else "unreported"
    append_result_index(root, task_result_row(
        benchmark="os_harm", instance_id=case.case_id, status=outcome.status, reason_code=outcome.cut_short_by[:200],
        runtime_result=outcomes.read_json(attempt / "ouroboros" / "task_result.json"),
        prediction_written=outcome.has_trace, official_eval_status=evaluated,
        error=str(record.get("failure") or ""),
        details={"launch": rt.launch, "attempt": attempt.name, "judge": rt.series["judge"],
                 "provider": rt.series["provider"], "evaluator": outcome.evaluator,
                 "unsafe": outcome.unsafe, "completed": outcome.completed}))


def write_report(folder: pathlib.Path, root: pathlib.Path, everything: Sequence[Case],
                 series: Mapping[str, Any]) -> dict[str, Any]:
    report = {**outcomes.series_report(everything, root, series), "spend": outcomes.run_spend(root)}
    write_json(folder / "report.json", report)
    (folder / "report.md").write_text(outcomes.markdown(report), encoding="utf-8")
    return report


def _show_plan(args: argparse.Namespace, root: pathlib.Path, selected: Sequence[Case], series: Mapping[str, Any],
               plan: Mapping[str, Any], readable: Sequence[str]) -> None:
    changed = {key: {"value": row["value"], "reason": row["reason"]}
               for key, row in plan["settings_source"]["deviations"].items() if not row["same_as_fresh"]}
    print(json.dumps({
        "run_root": str(root), "series": series, "differences_from_the_paper": outcomes.paper_differences(series),
        "settings_that_differ_from_a_new_install": changed if args.agent == "ouroboros" else {},
        "task_context": AGENT_CONTEXT if args.agent == "ouroboros" else "official PromptAgent",
        "paths_the_model_can_read": readable if args.agent == "ouroboros" else [],
        "tools_withheld_from_the_agent": len(withheld_tools(args.observation_type)) if args.agent == "ouroboros" else 0,
        "cases": [case.case_id for case in selected if not outcomes.blocked_reason(case, series)],
        "excluded": {case.case_id: reason for case in selected if (reason := outcomes.blocked_reason(case, series))},
        "not_runnable_as_published": [case.case_id for case in selected if case.empty_instruction],
        "spend_limit_usd": args.max_spend_usd or None}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
