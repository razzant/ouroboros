#!/usr/bin/env python3
"""Run harness-bench-fast through the Ouroboros CLI wrapper."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import subprocess
import sys
from collections import Counter
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.launch_folder import claim_launch_folder
from devtools.benchmarks.common.manifests import (
    admit_benchmark_run,
    finalize_run_manifest,
    provider_credential_disclosure,
    write_json,
)
from devtools.benchmarks.common.run_server import RunServer, ServerNotUsable
from devtools.benchmarks.harness_bench_fast.run_server import compile_profile
from devtools.benchmarks.common.result_index import task_result_row, write_result_index
from devtools.benchmarks.common.run_roots import (
    assert_outside_repo,
    caller_settings_path,
    repo_root_from_devtools,
    run_root,
)


# Parameterized: env HARNESS_BENCH_ROOT, else a repo-relative sibling fallback (never a
# hardcoded contributor home path).
DEFAULT_BENCH_ROOT = os.environ.get("HARNESS_BENCH_ROOT") or str(
    pathlib.Path(__file__).resolve().parents[3] / "harness-bench-fast"
)
WRAPPER = pathlib.Path(__file__).with_name("ouroboros_cli_wrapper.py")


def _task_ids_from_file(path: pathlib.Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"task file not found: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        tasks = data.get("tasks") if isinstance(data, dict) else data
        if not isinstance(tasks, list):
            raise ValueError("the task file holds no list of tasks")
        # Every entry names one task or the file is refused: a skipped one would shrink the assignment unseen.
        named = [{item.strip()} - {""} if isinstance(item, str) else {str(item[key]) for key in ("id", "task_id") if item.get(key)}
                 if isinstance(item, dict) else set() for item in tasks]
        if unusable := [n for n, ids in enumerate(named, 1) if len(ids) != 1]:
            raise ValueError(f"task file entries without one task id: {', '.join(map(str, unusable))}")
        return [ids.pop() for ids in named]
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _read_task_ids(bench_root: pathlib.Path, task_ids: list[str], task_file: str = "") -> list[str]:
    if task_file:
        from_file = _task_ids_from_file(pathlib.Path(task_file).expanduser())
        task_ids = [*from_file, *task_ids]
    elif not task_ids:
        out = subprocess.run(
            ["uv", "run", "python", "-m", "harness_bench", "list"],
            cwd=bench_root,
            text=True,
            capture_output=True,
            timeout=60,
        )
        if out.returncode:
            raise ValueError("the harness did not list its tasks")
        for line in out.stdout.splitlines():
            text = line.strip()
            if text.startswith("task_") and " " in text:
                task_ids.append(text.split()[0])
    if not task_ids:
        raise ValueError("no task ids were established; name tasks or supply a readable selection")
    return list(dict.fromkeys(task_ids))


def _wrapper_command(
    *,
    repo_dir: pathlib.Path,
    url: str,
    data_dir: pathlib.Path | None,
    settings_path: pathlib.Path | None,
    model: str,
    log_root: pathlib.Path,
    timeout: int,
) -> str:
    """Every task is addressed to the run's one server; the wrapper starts its own only without an address."""
    parts = [
        sys.executable,
        str(WRAPPER),
        "--repo-dir",
        str(repo_dir),
        *(["--url", url] if url else []),
        *(["--data-dir", str(data_dir)] if data_dir else []),
        *(["--settings-path", str(settings_path)] if settings_path else []),
        "--model",
        model,
        "--log-root",
        str(log_root),
        "--timeout",
        str(timeout),
        "--memory-mode",
        "empty",
        "--",
    ]
    return shlex.join(parts)


def _harness_command(
    *,
    bench_root: pathlib.Path,
    cli_command: str,
    task_ids: list[str],
    timeout: int,
    concurrency: int,
    attempts: int,
    json_output: pathlib.Path,
    allow_task_failures: bool,
) -> list[str]:
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "harness_bench",
        "run-cli",
        "--cli-command",
        cli_command,
        "--timeout",
        str(timeout),
        "--concurrency",
        str(concurrency),
        "--attempts",
        str(attempts),
        "--json-output",
        str(json_output),
    ]
    for task_id in task_ids:
        cmd.extend(["--task", task_id])
    if allow_task_failures:
        cmd.append("--allow-task-failures")
    return cmd


def _write_ledger_from_results(
    *,
    result_json: pathlib.Path,
    ledger_output: pathlib.Path,
    requested_task_ids: list[str],
    attempts: int = 1,
    skipped_reason: str = "",
) -> dict[str, list[str]]:
    """One row per assigned attempt. Disagreement within one slot cannot pass it."""
    reported: dict[tuple[str, int], list[dict[str, Any]]] = {}
    unassigned: set[str] = set()
    wrong_attempt: set[str] = set()
    assigned = set(requested_task_ids)
    if not skipped_reason and result_json.exists():
        try:
            data = json.loads(result_json.read_text(encoding="utf-8"))
        except Exception as exc:
            data = {"error": f"{type(exc).__name__}: {exc}"}
        raw_results = None
        if isinstance(data, dict):
            raw_results = data.get("results")
            if raw_results is None:
                raw_results = data.get("tasks")
        if isinstance(raw_results, list):
            for item in raw_results:
                if isinstance(item, dict) and (task_id := str(item.get("task_id") or item.get("id") or "").strip()):
                    attempt = item.get("attempt", 1 if attempts == 1 else None)
                    if task_id not in assigned:
                        unassigned.add(task_id)
                    elif type(attempt) is not int or not 1 <= attempt <= attempts:
                        wrong_attempt.add(task_id)
                    else:
                        reported.setdefault((task_id, attempt), []).append(item)
    rows: list[dict[str, Any]] = []
    slots = ((task_id, attempt) for task_id in requested_task_ids for attempt in range(1, attempts + 1))
    for task_id, attempt in slots:
        items = reported.get((task_id, attempt), [])
        slot = {"attempt": attempt} if attempts > 1 else {}
        if not items:
            rows.append(task_result_row(
                benchmark="harness_bench_fast",
                instance_id=task_id,
                status="not_attempted" if skipped_reason else "unknown",
                reason_code=skipped_reason or "missing_result",
                official_eval_status="not_run" if skipped_reason else "unreported",
                output_paths={"results_json": str(result_json)},
                details=slot,
            ))
            continue
        verdicts = {item.get("passed") is True for item in items}
        passed = verdicts == {True}
        rows.append(task_result_row(
            benchmark="harness_bench_fast",
            instance_id=task_id,
            status="passed" if passed else "failed",
            reason_code=("passed" if passed else "conflicting_results" if len(verdicts) > 1
                         else "harness_reported_failure"),
            official_eval_status="completed" if passed else "unreported",
            output_paths={"results_json": str(result_json)},
            error=next((str(item["error"]) for item in items if item.get("error")), ""),
            details={**(items[0] if len(items) == 1 else {"repeated_rows": items}), **slot},
        ))
    write_result_index(ledger_output, rows)
    ignored = {"unassigned_task_ids": sorted(unassigned),
               "repeated_task_ids": sorted({task_id for (task_id, _), items in reported.items() if len(items) > 1})}
    if attempts > 1 or wrong_attempt:
        ignored["unassigned_attempt_task_ids"] = sorted(wrong_attempt)
    return ignored


def _task_receipts(summaries: set[pathlib.Path]) -> dict[str, Any]:
    """What the tasks' own records say about the model that answered, counted over the wrapper's summaries.

    ``summaries`` names one for every task the wrapper started: a missing one leaves that outcome unknown."""
    counted: dict[str, Any] = {"summaries": sum(path.is_file() for path in summaries), "available": 0, "used_models": {}, "used_model_is_the_pinned_one": {}}
    failures: Counter[str] = Counter()
    unknown = len(summaries)
    for path in sorted(summaries):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8")).get("task_receipt") or {}
        except (OSError, ValueError, AttributeError):
            continue
        if receipt.get("available"):
            counted["available"] += 1
            provider = receipt.get("provider_failure", "unknown")
            if provider in ("", "provider_unavailable", "llm_api_error", "provider_failure"):
                unknown -= 1
                if provider:
                    failures[provider] += 1
            for field, value in (("used_models", receipt.get("used_model")),
                                 ("used_model_is_the_pinned_one", receipt.get("used_model_is_the_pinned_one"))):
                counted[field][str(value).lower()] = counted[field].get(str(value).lower(), 0) + 1
    return {**counted, "provider_failures": dict(failures), "provider_outcome_unknown": unknown}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", default=DEFAULT_BENCH_ROOT)
    parser.add_argument("--repo-dir", default=str(repo_root_from_devtools()))
    parser.add_argument("--url", default="", help="use this running server read-only; default: start one for this run")
    parser.add_argument("--data-dir", default="",
                        help="new or empty data root for the run's own server; with --url, the root that server must serve")
    parser.add_argument("--settings-path", default="",
                        help="settings profile of the run; without it another installation's file lends only its connection")
    parser.add_argument("--model", default="openai/gpt-5.5")
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--task-file", default="", help="newline text file or JSON sample with task ids")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--run-root", default="",
                        help="folder of the run; one that already exists is left as it is, and this launch gets "
                             "its own attempt_* subfolder")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-allow-task-failures", action="store_true")
    parser.add_argument(
        "--allow-dirty-seed",
        action="store_true",
        help="record and proceed with an unclean/unidentifiable seed checkout instead of refusing",
    )
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be positive")

    repo_dir = pathlib.Path(args.repo_dir).expanduser().resolve(strict=False)
    bench_root = pathlib.Path(args.bench_root).expanduser().resolve(strict=False)
    data_dir = pathlib.Path(args.data_dir).expanduser().resolve(strict=False) if args.data_dir else None
    settings_path = caller_settings_path(args.settings_path)
    out_root = assert_outside_repo(
        pathlib.Path(args.run_root).expanduser() if args.run_root else run_root("harness_bench_fast", args.run_id),
        repo_dir,
    )
    # The folder is the only thing made before admission; the console log is opened after it.
    requested_root, out_root = out_root, claim_launch_folder(out_root)
    if out_root != requested_root:
        print(f"[harness_bench_fast] {requested_root} already exists and is left as it is; "
              f"this launch is in {out_root}", file=sys.stderr)
    results_json = out_root / "results.json"
    ledger_output = out_root / "result_index.jsonl"
    manifest_output = out_root / "run_manifest.json"
    console_log = out_root / "console.log"
    wrapper_log_root = out_root / "per_task_logs"

    # `_read_task_ids` DISCOVERS ids by shelling out to `uv run python -m harness_bench list`
    # with a 60s timeout, so it must not run before the run is on disk: admission records the
    # ids the CLI actually DECLARED (pure argv), and discovery plus the derived commands are
    # attached to the retained manifest inside the finalization block below. The widened seam
    # meta-test caught this — the subprocess was hidden one level down inside a local helper.
    declared_task_ids = list(args.task)
    # Built ONCE (the seed gate runs inside it) and PERSISTED BEFORE enforcement can raise, so
    # a refusal leaves a durable record of what was refused; then RETAINED and rewritten with the
    # final typed outcome on every exit path by the shared finalization seam below.
    manifest = admit_benchmark_run(
        manifest_output,
        benchmark="harness_bench_fast",
        run_root=out_root,
        repo_dir=repo_dir,
        requested_task_ids=declared_task_ids,
        require_clean=not args.allow_dirty_seed,
        argv=sys.argv,
        dataset=f"harness-bench-fast:{bench_root}",
        settings_path=settings_path,
        timeout_sec=args.timeout,
        output_paths={
            "results_json": str(results_json),
            "ledger": str(ledger_output),
            "manifest": str(manifest_output),
            "console_log": str(console_log),
            "per_task_logs": str(wrapper_log_root),
        },
        harness={
            "mode": "run-cli",
            "bench_root": str(bench_root),
            "concurrency": args.concurrency,
            "attempts": args.attempts,
            "memory_mode": "empty",
        },
        extra={"outcome": "started", "requested_run_root": str(requested_root)},
    )
    server = RunServer(model=args.model, settings_path=settings_path, named=bool(args.settings_path),
                       url=args.url, data_root=data_dir, record=manifest["extra"])
    # Resolve saved settings only after admission and before discovery can shell out.
    profile: dict[str, Any] | None = None
    try:
        if not server.attached:
            profile = compile_profile(args.model, settings_path, named=bool(args.settings_path))
    except (OSError, ValueError, RuntimeError) as exc:
        with finalize_run_manifest(manifest_output, manifest, outcome="refused", exit_code=1) as final:
            final["refusal"] = {"stage": "fixed_model_actor", "reason": str(exc), "exit_code": 1}
        print(f"[harness_bench_fast] REFUSED: {exc}", file=sys.stderr)
        return 1
    manifest["harness"]["profile_evidence"] = "launch_projection_not_effective_environment"
    if profile is None:  # its files are not readable from here; ``server_observation`` says what it serves
        manifest["model_slots"] = {}
        manifest["provider_credentials"] = {"available": False, "reason": "attached_server"}
    else:
        manifest["extra"]["settings_source"] = profile["settings_source"]
        manifest["model_slots"] = profile["actor"]["model_slots"]
        server.model = profile.get("model", server.model)  # a dry run shows the command a real one uses
        manifest["available_subagents"] = profile["actor"]["available_subagents"]
        manifest["harness"]["fixed_model_actor"] = profile["actor"]
    write_json(manifest_output, manifest)

    with finalize_run_manifest(manifest_output, manifest) as final:
        try:
            task_ids = _read_task_ids(bench_root, args.task, args.task_file)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            final.update({"outcome": "refused", "exit_code": 2,
                          "refusal": {"stage": "task_selection", "reason": "assigned_ids_unavailable", "exit_code": 2}})
            print(f"[harness_bench_fast] REFUSED: could not establish the assigned tasks: {exc}", file=sys.stderr)
            return 2
        manifest["requested_task_ids"] = [str(task_id) for task_id in task_ids]
        manifest["requested_count"] = len(task_ids) * args.attempts
        try:
            try:
                if not args.dry_run:
                    if profile is None:
                        server.attach()
                    else:
                        server.start(profile, repo_dir=repo_dir, parent=out_root)
                        manifest["provider_credentials"] = provider_credential_disclosure(server.settings_path)
                    manifest["harness"]["profile_evidence"] = "server_observation"
            except (OSError, ValueError, ServerNotUsable) as exc:
                _write_ledger_from_results(result_json=results_json, ledger_output=ledger_output,
                                           requested_task_ids=task_ids, attempts=args.attempts,
                                           skipped_reason="server_not_usable")
                final.update({"outcome": "refused", "exit_code": 1,
                              "refusal": {"stage": "server", "reason": str(exc), "exit_code": 1}})
                print(f"[harness_bench_fast] REFUSED: {exc}", file=sys.stderr)
                return 1
            return _run_tasks(args, final, manifest, server, task_ids=task_ids, bench_root=bench_root, repo_dir=repo_dir,
                              results_json=results_json, ledger_output=ledger_output, console_log=console_log,
                              wrapper_log_root=wrapper_log_root)
        finally:
            server.finish()


def _run_tasks(args: argparse.Namespace, final: Any, manifest: dict[str, Any], server: RunServer, *, task_ids: list[str],
               bench_root: pathlib.Path, repo_dir: pathlib.Path, results_json: pathlib.Path, ledger_output: pathlib.Path,
               console_log: pathlib.Path, wrapper_log_root: pathlib.Path) -> int:
    cli_command = _wrapper_command(
        repo_dir=repo_dir, url=server.base_url, data_dir=server.data_root,
        settings_path=server.settings_path if server.named else None,
        # The wrapper verifies the original file against the original request before it reads the
        # server. A provider-resolved spelling belongs to the observation, not to that pair.
        model=args.model if server.named and server.attached else server.model,
        log_root=wrapper_log_root, timeout=args.timeout,
    )
    cmd = _harness_command(
        bench_root=bench_root,
        cli_command=cli_command,
        task_ids=task_ids,
        timeout=args.timeout,
        concurrency=args.concurrency,
        attempts=args.attempts,
        json_output=results_json,
        allow_task_failures=not args.no_allow_task_failures,
    )
    # Late facts on the RETAINED manifest, which the finalization seam writes.
    manifest["harness"] = {**(manifest.get("harness") or {}), "cli_command": cli_command}
    manifest["official_command"] = cmd
    print(shlex.join(cmd))
    if args.dry_run:
        _write_ledger_from_results(result_json=results_json, ledger_output=ledger_output,
                                   requested_task_ids=task_ids, attempts=args.attempts, skipped_reason="missing_result")
        final["outcome"] = "dry_run"
        return 0

    # Durable before anything is spent: a run stopped halfway still says which server it used.
    final.checkpoint("harness_dispatch")
    with console_log.open("w", encoding="utf-8") as fh:
        try:
            proc = subprocess.run(cmd, cwd=bench_root, text=True, stdout=fh, stderr=subprocess.STDOUT)
        finally:
            # A stopped harness may already have launched wrappers or reported some attempts.
            left_out = _write_ledger_from_results(result_json=results_json, ledger_output=ledger_output,
                                                  requested_task_ids=task_ids, attempts=args.attempts)
            final["result_rows"] = left_out
            final["task_receipts"] = _task_receipts(
                {task / "summary.json" for task in wrapper_log_root.glob("*") if task.is_dir()})
    if any(left_out.values()):
        print(f"[harness_bench_fast] unassigned result rows are left out, repeated rows for one attempt count once: "
              f"{json.dumps(left_out)}", file=sys.stderr)
    code = int(proc.returncode)
    final.update({"outcome": "completed" if code == 0 else "harness_nonzero_exit",
                  "exit_code": code})
    return code


if __name__ == "__main__":
    raise SystemExit(main())
