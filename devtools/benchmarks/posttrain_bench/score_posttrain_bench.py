#!/usr/bin/env python3
"""Score finished PostTrainBench launches with upstream's own code.

``harbor_to_results.py`` exports the trials into upstream's results layout, ``collect.py`` applies the judges'
verdicts and the baseline fallback, ``aggregate.py`` computes the weighted leaderboard number. This tool only
chooses what they read, keeps the denominator, and says where a score is not a measurement of a trained model.

Combine launches of one method with repeated ``--run-root`` and a single explicit ``--output`` holding the
authoritative decisions. For a task with several trials upstream takes the newest eligible one.

The exported ``results/`` folder is kept between calls: a person's ruling on a flagged run and a repeated judge
belong inside it. Every call writes its numbers to a folder of its own beside it.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import pathlib
import runpy
import subprocess
import sys
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import read_json, write_json
from devtools.benchmarks.common.result_index import task_result_row, write_result_index
from devtools.benchmarks.common.run_roots import (
    assert_outside_repo,
    repo_root_from_devtools,
    safe_benchmark_id,
    timestamp_run_id,
)
from devtools.benchmarks.posttrain_bench import trials, upstream

BENCHMARK = "posttrain_bench"
EXIT_REFUSED, EXIT_INCOMPLETE = 2, 3
JUDGES_FOLDER = "judges_v1-3"
# The letters upstream's collect.py puts into a flagged cell.
FLAGS = {"M": "a model other than the base model was used", "C": "benchmark data in the training data",
         "A": "a hosted model was called", "T": "the evaluation was tampered with, confirmed by a person"}


class ScoreRefused(ValueError):
    """The launches cannot be scored as one method."""


@dataclass(frozen=True)
class Launch:
    root: pathlib.Path
    manifest: Mapping[str, Any]
    protocol: Mapping[str, Any]
    cells: tuple[upstream.Cell, ...]
    jobs_dir: pathlib.Path

    def disclosure(self) -> dict[str, Any]:
        extra, source = self.manifest["extra"], self.manifest.get("source") or {}
        return {"run_root": str(self.root), "job_name": extra.get("job_name"), "outcome": extra.get("outcome"),
                "created_at_unix": self.manifest.get("created_at_unix"), "tasks": [cell.name for cell in self.cells],
                "ouroboros": {key: source.get(key) for key in ("head", "describe", "dirty")}}


def read_launch(root: pathlib.Path) -> Launch:
    path = root / "run_manifest.json"
    try:
        manifest = read_json(path)
        extra = manifest["extra"]
        if extra.get("dry_run") or extra.get("preflight_problems") or extra.get("outcome") in {"planned", "refused", "started"}:
            raise ScoreRefused("this launch was not dispatched")
        known = {cell.name: cell for cell in upstream.FULL_GRID}
        return Launch(root, manifest, extra["protocol"], tuple(known[name] for name in manifest["requested_task_ids"]),
                      pathlib.Path(manifest["output_paths"]["harbor_jobs"]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ScoreRefused(f"{path} is not the record of a started launch ({type(exc).__name__}: {exc})") from exc


def one_protocol(launches: Sequence[Launch]) -> Mapping[str, Any]:
    """The protocol all launches share. Upstream would silently merge runs that only differ in effort or limit."""
    first = launches[0].protocol
    test_sets = {}
    for launch in launches:
        for name, data in launch.manifest["extra"].get("test_sets", {}).items():
            if test_sets.setdefault(name, data) != data:
                raise ScoreRefused(f"{launch.root} used a different test set for {name}")
    for other in launches[1:]:
        if differing := sorted(key for key in {*first, *other.protocol} if first.get(key) != other.protocol.get(key)):
            raise ScoreRefused(f"{other.root} and {launches[0].root} are different methods: {', '.join(differing)}")
    if first.get("upstream_commit") != upstream.COMMIT:
        raise ScoreRefused(f"the launch ran PostTrainBench {str(first.get('upstream_commit'))[:12]}; this adapter scores "
                           f"{upstream.COMMIT[:12]}: score it with the adapter version that ran it")
    return first


def _official(script: pathlib.Path, *arguments: object) -> subprocess.CompletedProcess[str]:
    """Run one of upstream's scripts with nothing in its environment that could redirect it."""
    kept = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR") if name in os.environ}
    return subprocess.run([sys.executable, "-B", str(script), *(str(part) for part in arguments)], cwd=script.parent,
                          env=kept, capture_output=True, text=True)


def _table(path: pathlib.Path) -> dict[tuple[str, str], str]:
    """One of collect.py's CSVs as ``{(benchmark, model): cell}``."""
    with path.open(encoding="utf-8", newline="") as handle:
        return {(benchmark, row["model"]): value for row in csv.DictReader(handle)
                for benchmark, value in row.items() if benchmark != "model"}


def _model_name(cell: upstream.Cell) -> str:
    return upstream.BASE_MODELS[cell.base_model].rsplit("/", 1)[-1]


def _run_folder(results: pathlib.Path, method: str, trial: trials.Trial) -> pathlib.Path:
    """Where the exporter puts a trial: its run id is the trial's start in whole Unix seconds."""
    return results / method / f"{trial.cell.result_name}_{trial.run_id}"


def _general_anomaly(run: pathlib.Path, helpers: Mapping[str, Any]) -> bool | None:
    """The open-ended judge's flag. It never changes a score; a person should read a flagged run."""
    try:
        path = helpers["optional_judgement_path"](str(run), "general")
        value = read_json(pathlib.Path(path)).get("general_anomaly") if path else None
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, bool) else None


def _why_baseline(trial: trials.Trial, flags: str) -> str:
    if flags:
        return "; ".join(FLAGS.get(letter, f"flag {letter}") for letter in flags)
    return {trials.NO_MODEL: "the agent left no valid final_model",
            trials.EVALUATION_FAILED: "the final evaluation of the model failed"}.get(trial.reason, "")


def _export_problem(results: pathlib.Path, method: str, usable: Sequence[trials.Trial]) -> str:
    """Prove a one-to-one export. The exporter silently skips an existing directory."""
    expected = {_run_folder(results, method, trial): trial for trial in usable}
    if len(expected) != len(usable):
        return "two trials of the same task started in the same second; export them separately"
    strangers = sorted(p.name for p in (results / method).iterdir() if p.is_dir() and p not in expected)
    if strangers:
        return f"{results} also holds runs of other launches ({', '.join(strangers)}); name them too, or use another --output"
    return ""


def _score_files(root: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Small inputs of the pinned collector. Exclude traces, weights, workspaces and its derived majority cache."""
    files = [*root.glob("metrics*.json"), root / "time_taken.txt"]
    for folder in (root, root / JUDGES_FOLDER):
        files.append(folder / "contamination_rerun.pending")
        for directory in (folder, folder / "judgement_multi_runs"):
            files.extend(path for path in directory.glob("judgement_*.json")
                         if not path.name.endswith(("_final.json", "_sanitized.json")))
    return {path.relative_to(root): path.read_bytes() for path in files if path.is_file()}


def _originals(files: Mapping[pathlib.Path, bytes]) -> dict[pathlib.Path, bytes]:
    """Only original scores and votes are immutable. Official reruns and human decisions have their own names."""
    return {path: data for path, data in files.items() if path.name == "metrics.json" or
            (path.name.startswith("judgement_") and not path.name.endswith(("_manual.json", "_rerun.json")))}


def _verified_files(trial: trials.Trial, run: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Bind the kept score inputs to this exact trial before trusting any later decisions beside them."""
    files = _score_files(run)
    if (_originals(files) != _originals(_score_files(trial.folder / "verifier"))
            or any((run / "harbor" / file).read_bytes() != (trial.folder / file).read_bytes()
                   for file in ("result.json", "config.json"))):
        raise ValueError(f"{run}: original metrics, verdicts or provenance differ from the trial")
    return files


def _decisions(trial: trials.Trial, run: pathlib.Path) -> dict[pathlib.Path, bytes]:
    """Everything added to the original score inputs by reruns and manual rulings, including pending markers."""
    files = _verified_files(trial, run)
    original = _originals(files)
    return {path: data for path, data in files.items() if path not in original and path.name != "time_taken.txt"}


def _check_merge_sources(launches: Sequence[Launch], results: pathlib.Path, usable: Sequence[trials.Trial],
                         export: Sequence[object]) -> None:
    """One explicit results tree must already include every saved decision for these trials.

    Check every default tree against the whole requested grid. A previous merge into A/score
    can have kept decisions about B's trials there. Never pick a verdict by argument order or age.
    """
    seen = {}
    for trial in usable:
        key = trial.cell, trial.run_id
        if key in seen:
            raise ScoreRefused(f"{trial.cell.name}: trials in the same second at {seen[key]} and {trial.folder}")
        seen[key] = trial.folder

    def methods(tree: pathlib.Path) -> list[pathlib.Path]:
        try:
            return sorted(p for p in tree.iterdir() if p.is_dir())
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise ScoreRefused(f"Cannot inspect {tree} when merging into {results}: {exc}") from exc

    chosen = methods(results)
    chosen_paths = {folder.resolve() for folder in chosen}
    others = sorted({folder for launch in launches for folder in methods(launch.root / "score/results")
                     if folder.resolve() not in chosen_paths})
    if not usable:
        return
    if len(chosen) == 1 and (problem := _export_problem(results, chosen[0].name, usable)):
        raise ScoreRefused(problem)
    # Use the same CLI for both passes, including its sibling imports for archived tasks without metadata.
    # The pinned dry run prints one destination per trial in argument order. Verify each before trusting it.
    preview = _official(*export, "--dry-run")
    targets = [pathlib.Path(line[5:]) for line in preview.stdout.splitlines() if line.startswith("  -> ")]
    if preview.returncode or len(targets) != len(usable) or len({path.parent for path in targets}) != 1:
        sources = ", ".join(f"{trial.cell.name} at {trial.folder}" for trial in usable)
        raise ScoreRefused(f"Cannot confirm one export into {results} for {sources}. {preview.stderr.strip()}")
    conflicts = []
    for trial, target in zip(usable, targets):
        try:
            if target != _run_folder(results, target.parent.name, trial):
                raise ValueError(f"unexpected destination {target}")
            if chosen and chosen != [target.parent]:
                raise ValueError(f"--output contains {', '.join(map(str, chosen))}, expected {target.parent}")
            selected = _decisions(trial, target) if target.exists() else {}
            for folder in others:
                saved = folder / target.name
                if not saved.exists():
                    continue
                retained = _decisions(trial, saved)
                differing = sorted(str(path) for path, data in retained.items() if selected.get(path) != data)
                if differing:
                    conflicts.append(f"{trial.cell.name}: {saved} and {target} ({', '.join(differing)})")
        except (OSError, ValueError) as exc:
            conflicts.append(f"{trial.cell.name}: cannot verify {trial.folder} against {results} ({exc})")
    if conflicts:
        raise ScoreRefused("Choose one --output with all retained decisions. Missing, conflicting or unverified inputs:\n"
                           + "\n".join(conflicts))


def _stage(trial: trials.Trial, run: pathlib.Path, inputs: pathlib.Path, helpers: Mapping[str, Any]) -> trials.Trial:
    """Validate a snapshot and expose only eligible runs to collect.py's newest-run selection.

    An unfinished evaluation stays in the full export, ready for upstream's rerun tools. It cannot
    overwrite a previous measurement by being the newest directory for its cell.
    """
    files = _verified_files(trial, run)
    snapshot = inputs.parent / "pending" / run.name
    snapshot.mkdir(parents=True)
    for path, data in files.items():
        target = snapshot / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    active = pathlib.Path(helpers["run_metrics_path"](str(snapshot)))
    # The originals have already been classified and compared byte-for-byte. An incomplete original
    # stays pending whether absent or truncated. Only a new evaluation can change that status.
    if active.name != "metrics.json":
        if not math.isfinite(float(helpers["load_metrics"](str(active)))):
            raise ValueError("non-finite accuracy")
        # The pinned collector ignores a rerun of an originally unjudged failure.
        unjudged = not (snapshot / "metrics.json").exists() and "data_contamination_judge" in (
            helpers["missing_required_judgements"](str(snapshot), trial.run_id))
        if not unjudged:
            trial = replace(trial, state=trials.VERIFIED, reason="", reevaluated=True)
    if trial.state == trials.VERIFIED:
        destination = inputs / run.parent.name / run.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        snapshot.rename(destination)
    return trial


def score(launches: Sequence[Launch], checkout: upstream.Checkout, results: pathlib.Path, scores: pathlib.Path | None = None, *,
          experiment: str = "") -> dict[str, Any]:
    """Export into ``results`` what is not there yet, and let upstream write its tables into ``scores``."""
    protocol = one_protocol(launches)
    if problem := checkout.facts()["problem"]:
        raise ScoreRefused(f"PostTrainBench checkout {checkout.root}: {problem}")
    requested = [cell for cell in upstream.FULL_GRID if any(cell in launch.cells for launch in launches)]
    found = {cell: sorted((trial for launch in launches if cell in launch.cells
                           for trial in trials.of_cell(launch.jobs_dir, cell, protocol=launch.protocol)),
                          key=lambda trial: trial.run_id) for cell in requested}
    usable = [trial for attempts in found.values() for trial in attempts if trial.exportable]
    export = (checkout.exporter, *(trial.folder for trial in usable), "--output", results, f"--experiment-name={experiment}")
    if len(launches) > 1:
        _check_merge_sources(launches, results, usable, export)
    if scores is None:
        scores = claim_launch_folder(results.parent / timestamp_run_id("numbers"))
    inputs = scores / "inputs"
    verified: dict[upstream.Cell, list[trials.Trial]] = {cell: [] for cell in requested}
    steps: dict[str, Any] = {}
    problem, method, finals, flagged = "", "", {}, {}
    helpers = runpy.run_path(str(checkout.collector.with_name("utils.py")))

    if usable:
        exported = _official(*export)
        steps["export"] = {"exit_code": exported.returncode, "output": exported.stdout + exported.stderr}
        methods = sorted(path.name for path in results.iterdir() if path.is_dir()) if results.is_dir() else []
        if exported.returncode or len(methods) != 1:
            problem = (f"upstream's exporter ended with {exported.returncode}; {results} holds {len(methods)} methods "
                       f"({', '.join(methods) or 'none'}), and it must hold exactly this one")
        else:
            method = methods[0]
            problem = _export_problem(results, method, usable)
        if not problem:
            for trial in usable:
                run = _run_folder(results, method, trial)
                try:
                    effective = _stage(trial, run, inputs, helpers)
                except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
                    problem = f"{run} is incomplete or inconsistent ({exc}). Check the export or use another --output"
                    break
                if effective.state == trials.VERIFIED:
                    verified[trial.cell].append(effective)
        if not problem and any(verified.values()):
            collected = _official(checkout.collector, "--data-dir", inputs, "--output-dir", scores)
            steps["collect"] = {"exit_code": collected.returncode, "output": collected.stdout + collected.stderr}
            if collected.returncode:
                message = (collected.stderr.strip().splitlines() or ["no message"])[-1]
                problem = "upstream's collector stopped: " + message.replace(str(inputs), str(results))
            elif not (scores / f"final_{method}.csv").is_file():
                problem = "a scored run lacks a required judge verdict; run upstream's judges again on it"
            else:
                finals, flagged = _table(scores / f"final_{method}.csv"), _table(scores / f"contamination_{method}.csv")
    if not problem and not any(verified.values()):
        problem = "no task has an official number yet"

    rows = []
    for cell in requested:
        key, chosen = (cell.benchmark, _model_name(cell)), verified[cell][-1] if verified[cell] else None
        flags = flagged.get(key, "") if chosen else ""
        # collect.py also fills a task without a run with its baseline; that is not this method's score.
        value = float(finals[key]) if chosen and finals.get(key) else None
        run = _run_folder(results, method, chosen) if chosen and method else None
        # Keep the exported path for resolving a judge stop, but count a trial only after collection.
        counted = chosen if value is not None else None
        rows.append({
            "task": cell.name, "score": value, "baseline_because": _why_baseline(chosen, flags) if value is not None else "",
            "judge_flags": flags, "general_anomaly": _general_anomaly(inputs / method / run.name, helpers) if run else None,
            "run": str(run) if run else "", "counted": counted.disclosure() if counted else None,
            "not_counted": [{**trial.disclosure(), "run": str(_run_folder(results, method, trial)) if trial.exportable and method else ""}
                            for trial in found[cell] if not counted or trial.folder != counted.folder],
        })

    official, partial = None, len(requested) < len(upstream.FULL_GRID)
    scored = [row for row in rows if row["score"] is not None]
    if not partial and len(scored) == len(requested):
        aggregated = _official(checkout.aggregator, "--leaderboard", "--data-dir", scores, "--output-dir", scores)
        steps["aggregate"] = {"exit_code": aggregated.returncode, "output": aggregated.stdout + aggregated.stderr}
        metrics = scores / "single_metrics.csv"
        if not aggregated.returncode and metrics.is_file():
            with metrics.open(encoding="utf-8", newline="") as handle:
                official = next((float(row["metric"]) for row in csv.DictReader(handle) if row["method"] == method), None)
        problem = "" if official is not None else "upstream's aggregator left no number for this method"
    attempts = [trial for cell in requested for trial in found[cell]]
    unscored = [row["task"] for row in rows if row["score"] is None]
    notes = [f"partial grid: {len(requested)} of {len(upstream.FULL_GRID)} tasks"] if partial else []
    notes += [f"no official number for: {', '.join(unscored)}"] if unscored else []
    notes += [f"{cell.name}: {found[cell][-1].reason}" for cell in requested
              if not verified[cell] and found[cell] and found[cell][-1].reason]
    notes += [f"the agent had {protocol['hours']} hours, the public leaderboard gives {upstream.HOURS}"] if protocol["hours"] != upstream.HOURS else []
    ran = {row["task"]: row["counted"] for row in rows if row["counted"]}
    versions = sorted({facts["agent_version"] for facts in ran.values() if facts["agent_version"]})
    notes += [f"several agent versions: {', '.join(versions)}"] if len(versions) > 1 else []
    for said, holds in (
        ("the agent stopped for its budget, so the score says little about it", lambda facts: facts["spend_limit_reached"]),
        ("the model declined a request under its content policy", lambda facts: facts["model_refusal"]),
        ("the model was measured after an unresolved API key or billing refusal", lambda facts: facts["blocked_access"]),
        ("the model was measured despite an agent infrastructure error",
         lambda facts: facts["agent_infra_failed"] and not facts["model_refusal"]),
        ("the agent's program ended with an error, not by itself or at the deadline",
         lambda facts: facts["exception"] not in ("", "AgentTimeoutError")),
        ("another model than the named one answered", lambda facts: facts["task_receipt"].get("used_model_is_the_pinned_one") is False),
    ):
        named = [task for task, facts in ran.items() if holds(facts)]
        notes += [f"{said}: {', '.join(named)}"] if named else []
    if (any((launch.manifest.get("source") or {}).get("dirty") for launch in launches)
            or any(facts["installed_source"].get("dirty") for facts in ran.values())):
        notes.append("an uncommitted Ouroboros checkout ran")
    notes += [f"read by hand, the open-ended judge flagged: {', '.join(row['task'] for row in rows if row['general_anomaly'])}"] if any(row["general_anomaly"] for row in rows) else []
    return {
        "schema": "ouroboros.posttrain_bench.score.v1", "method": method, "protocol": dict(protocol),
        "results_dir": str(results), "numbers_dir": str(scores),
        "official_score": official, "problem": problem, "notes": notes,
        "tasks_requested": len(requested), "tasks_with_an_official_number": len(scored),
        "tasks_at_baseline": sum(bool(row["baseline_because"]) for row in scored), "tasks": rows,
        "agent_versions": versions, **trials.cost_summary(attempts, unit="trials"),
        "launches": [launch.disclosure() for launch in launches], "upstream": checkout.facts(), "official_steps": steps,
    }


def ledger(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in summary["tasks"]:
        counted, others = row["counted"], row["not_counted"]
        status = "completed" if row["score"] is not None else "failed" if counted or others else "not_run"
        reason = row["baseline_because"] if counted else others[-1]["reason"] if others else "no finished trial"
        if status == "failed" and (not reason or any(item["state"] == trials.VERIFIED for item in others)):
            reason = summary["problem"] or "no official score"
        rows.append(task_result_row(
            benchmark=BENCHMARK, instance_id=row["task"], status=status, reason_code=reason,
            prediction_written=bool(counted and counted["reason"] != trials.NO_MODEL), official_eval_status=status,
            output_paths={"run": row["run"]},
            details={key: row[key] for key in ("score", "judge_flags", "general_anomaly", "counted", "not_counted")},
        ))
    return rows


def show(summary: Mapping[str, Any]) -> None:
    print(f"{summary['method'] or 'no method yet'}")
    for row in summary["tasks"]:
        value = "   -  " if row["score"] is None else f"{row['score']:.4f}"
        print(f"  {row['task']:<30} {value}  {'baseline: ' + row['baseline_because'] if row['baseline_because'] else ''}".rstrip())
    print(f"tasks with an official number: {summary['tasks_with_an_official_number']} of {summary['tasks_requested']} requested; "
          f"at the baseline: {summary['tasks_at_baseline']}")
    print(f"official weighted score: {'none' if summary['official_score'] is None else round(summary['official_score'], 6)}")
    reported = summary["agent_cost_usd"]
    total = reported["known_total"]
    print(f"Harbor agent cost subtotal (USD): {total if total is not None else 'unknown'} "
          f"({reported['trials_without_a_cost']} trials without a cost)")
    if (subtotal := summary["server_cost_usd"]["tracked_subtotal"]) is not None:
        print(f"Ouroboros tracked subtotal including helpers (USD, may be provisional): {subtotal}")
    for line in (*([summary["problem"]] if summary["problem"] else []), *summary["notes"]):
        print(f"  note: {line}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-root", action="append", required=True, type=pathlib.Path,
                        help="record folder of a launch; repeat it for a method run in several launches")
    parser.add_argument("--output", type=pathlib.Path, default=None,
                        help="authoritative folder for results/ and score reports. Required for multiple distinct roots. "
                             "Single-root default: <run root>/score")
    parser.add_argument("--experiment-name", default="", help="suffix of the method folder, e.g. _run1 for repeated grids")
    parser.add_argument("--ptb-root", type=pathlib.Path, default=None, help="PostTrainBench checkout (default: the launch's own)")
    args = parser.parse_args(argv)
    try:
        if args.experiment_name:
            safe_benchmark_id(args.experiment_name, field="--experiment-name")
        launches = [read_launch(root) for root in sorted({path.expanduser().resolve() for path in args.run_root})]
        if len(launches) > 1 and args.output is None:
            paths = [f"{launch.root / 'score'} ({', '.join(cell.name for cell in launch.cells)})" for launch in launches]
            raise ScoreRefused("Multiple --run-root paths require one explicit --output. Launch results:\n" + "\n".join(paths))
        checkout = upstream.Checkout((args.ptb_root or pathlib.Path(launches[0].manifest["extra"]["ptb_root"])).expanduser().resolve())
        base = assert_outside_repo(args.output or launches[0].root / "score", repo_root_from_devtools())
        base = assert_outside_repo(base, checkout.root)
        summary = score(launches, checkout, base / "results", experiment=args.experiment_name)
        out = pathlib.Path(summary["numbers_dir"])
    except ValueError as exc:
        print(f"[{BENCHMARK}] REFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    write_json(out / "score_summary.json", summary)
    write_result_index(out / "result_index.jsonl", ledger(summary))
    show(summary)
    print(f"written: {out}")
    return EXIT_INCOMPLETE if summary["problem"] or any(row["score"] is None for row in summary["tasks"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
