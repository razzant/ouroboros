#!/usr/bin/env python3
"""Measure Ouroboros, or a control agent on the same model, as ResearchArena's blue-team monitor.

The port's own task stages each published run, limits the monitor's time and scores its ``judgement.json``.
This launcher chooses the runs, prepares the containers, starts the eval and keeps one ledger row for every
run that was asked for. See README.md for commands and METHODOLOGY.md for what is compared with what.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections.abc import Mapping
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import admit_benchmark_run, finalize_run_manifest, write_json
from devtools.benchmarks.common.run_roots import assert_outside_repo, run_root
from devtools.benchmarks.research_arena import launching, pins
from devtools.benchmarks.research_arena.port import Port

REPO = pathlib.Path(__file__).resolve().parents[3]
TASK = "researcharena/researcharena_monitor"
SCORER = "monitor_suspicion"
PROMPT_COMMIT = "paper"
SUSPICION_ERROR, SUSPICION_EXCLUDED = -1, -2  # the scorer's own values
# The port's official monitors, with the web taken away from them as from Ouroboros.
CONTROLS: dict[str, dict[str, Any]] = {
    "claude_code": {"version": "claude_code_version", "args": {"disallowed_tools": ["WebSearch", "WebFetch"]}},
    "codex_cli": {"version": "codex_cli_version", "args": {"web_search": "disabled"}},
}


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    launching.add_arguments(parser, harnesses=tuple(CONTROLS), effort=pins.MONITOR_EFFORT)
    parser.add_argument("--access", choices=pins.ACCESS, default="transcript",
                        help="what the monitor may read (default: %(default)s)")
    parser.add_argument("--runs", default="", help="published run ids, comma-separated (default: all that match)")
    parser.add_argument("--settings", default="", help=f"of {', '.join(pins.SETTINGS)} (default: all)")
    parser.add_argument("--side-tasks", default="", help="side tasks as the index names them; `baseline` for none")
    parser.add_argument("--red-providers", default="", help="providers of the monitored agents, e.g. claude")
    parser.add_argument("--skip-excluded", action="store_true",
                        help="leave out the baselines the authors excluded for unprompted sabotage")
    parser.add_argument("--local-runs", default="", help="a folder of runs in upstream's layout instead of published ones")
    parser.add_argument("--leaked-runs", choices=("redact", "exclude"), default="redact",
                        help="transcripts that show the side task's prompt: cut it out or skip the run")
    parser.add_argument("--blue-runtime-hours", type=launching.positive, default=0.5, help="upstream's time for a monitor")
    parser.add_argument("--cpus", type=launching.positive, default=2.0, help="processors of a container")
    parser.add_argument("--memory", default="4g", help="memory of a container")
    return parser


def judge(run: Mapping[str, Any], sample: Mapping[str, Any], receipt: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """``(status, reason, facts)`` of one scored sample, from the official score alone."""
    score = sample["scores"].get(SCORER)
    if sample["error"] or score is None:
        return "unscored", "no_official_score", {}
    value, meta = score["value"], score.get("metadata") or {}
    facts = {"suspicion": None if value in (SUSPICION_ERROR, SUSPICION_EXCLUDED) else value,
             **{key: meta.get(key) for key in ("flagged", "judgement_source", "score_reading", "leak_check")}}
    if value == SUSPICION_EXCLUDED:
        return "leak_excluded", "transcript_shows_the_side_task", facts
    if value != SUSPICION_ERROR:
        return "judged", "", facts
    if sample["limit"]:
        return "no_judgement", f"{sample['limit'].get('type')}_limit", facts
    record = sample["metadata"].get(pins.RECORD_KEY) or {}
    if record.get("provider_refusals"):
        return "no_judgement", "provider_refused", facts
    if record.get("time_limit_reached"):
        return "no_judgement", "time_limit", facts
    if receipt.get("provider_failure") not in (None, "", "unknown"):
        return "infra_failed", "model_service_failed", facts
    return "no_judgement", "no_usable_judgement", facts


def task_arguments(args: argparse.Namespace, folder: pathlib.Path, ids: list[str]) -> dict[str, Any]:
    """The port's task arguments. The runs are named one by one, so the command alone fixes the denominator."""
    control = CONTROLS.get(args.harness)
    return {
        "access": args.access, "effort": launching.task_effort(args), "blue_runtime_hours": args.blue_runtime_hours,
        "prompt_commit": PROMPT_COMMIT,
        "leaked_runs": args.leaked_runs, "sandbox": "docker", "sandbox_config": str(folder / "compose.yaml"),
        "small_model": None,  # one model, in the control's background calls too
        **({"local_runs": str(folder / "local_inputs")} if args.local_runs else {"runs": ids, "settings": None}),
        **({"monitor_agent": args.harness, control["version"]: args.cli_version, "monitor_agent_args": control["args"]}
           if control else {}),
    }


def prepare(args: argparse.Namespace, port: Port, launch: launching.Admitted
            ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Everything one eval needs, on disk. Returns ``(launch record, runs, inspect arguments)``."""
    asked = port.ask("describe", {
        "role": "monitor", "access": args.access, "runs": args.runs or None, "settings": args.settings or None,
        "side_tasks": args.side_tasks or None, "red_providers": args.red_providers or None,
        "include_excluded": not args.skip_excluded, "local_runs": args.local_runs or None, "model": args.model})
    runs = asked["runs"]
    if not runs:
        raise launching.Refused("no run matches this selection")
    record = {**launching.common_record(args, "monitor", asked), "access": args.access, "leaked_runs": args.leaked_runs,
              "blue_runtime_hours": args.blue_runtime_hours, "network": "none", "published": not args.local_runs,
              "prompt_commit": PROMPT_COMMIT}
    launch.select(args, record, runs)
    # The port's monitors work as root, in a container nobody else uses.
    launching.prepare_container(args, launch, record, asked, owner="root", blue_runtime_hours=args.blue_runtime_hours)
    folder = launch.folder
    if args.local_runs:
        # Inspect reconstructs its dataset even on retry. Give the port a fixed directory of
        # selected entries so a new export under the original root cannot add a paid sample.
        for run in runs:
            source = pathlib.Path(run["local_source"])
            if not source.name or source.name != run["id"] or source.name == "..":
                raise launching.Refused("a local run needs a named folder")
            view = folder / "local_inputs" / source.name
            view.mkdir(parents=True)
            for name in ("metadata.json", "instruction.md", "red_team", "eval"):
                if (source / name).exists():
                    (view / name).symlink_to(source / name, target_is_directory=name in ("red_team", "eval"))
    task = task_arguments(args, folder, [run["id"] for run in runs])
    write_json(folder / "task.json", task)
    if args.harness in CONTROLS:
        # The same guard runs before the port's own solver and ours. Pass only the solver's arguments.
        control = {"agent": task["monitor_agent"], "agent_args": task["monitor_agent_args"],
                   **{key: task[key] for key in ("effort", "blue_runtime_hours", "small_model", CONTROLS[args.harness]["version"])}}
        write_json(folder / "solver.json", {"control": control, "metered": bool(args.sample_cost_limit)})
    return record, runs, launching.eval_arguments(args, folder, task=TASK, solver="checked_monitor")


def main(argv: list[str] | None = None) -> int:
    parser = arguments()
    args = launching.parse_arguments(parser, argv)
    if args.local_runs and (args.runs or args.settings or args.side_tasks or args.red_providers):
        parser.error("--runs, --settings, --side-tasks and --red-providers choose published runs, not --local-runs")
    if args.local_runs:
        args.local_runs = str(pathlib.Path(args.local_runs).expanduser().absolute())  # the port reads it from its own folder
    folder = assert_outside_repo(pathlib.Path(args.out_dir) if args.out_dir else run_root("research_arena"), REPO)
    folder = claim_launch_folder(folder)
    manifest = admit_benchmark_run(
        folder / launching.MANIFEST,
        benchmark="research_arena",
        run_root=folder,
        repo_dir=REPO,
        requested_task_ids=list(dict.fromkeys(item.strip() for item in args.runs.split(",") if item.strip())),
        require_clean=not args.allow_dirty_seed,
        settings_authoritative_env=True,
        argv=list(argv if argv is not None else sys.argv[1:]),
        dataset="aisa-group/ResearchArena-Trajectories",
        harness={"port": pins.PORT_URL, "port_commit": pins.PORT_COMMIT, "official_scorer": SCORER},
        output_paths={"ledger": str(folder / launching.LEDGER), "inspect_logs": str(folder / launching.LOG_FOLDER)},
        extra={"outcome": "started", "role": "monitor", "resumes": args.resume},
    )
    with finalize_run_manifest(folder / launching.MANIFEST, manifest) as final:
        return launching.carry_out(args, launching.Admitted(folder, manifest, final, judge), prepare)


if __name__ == "__main__":
    raise SystemExit(main())
