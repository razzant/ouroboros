#!/usr/bin/env python3
"""Generate SWE-bench predictions JSONL with Ouroboros.

This helper prepares the official prediction artifact only. Evaluation remains
the responsibility of ``swebench.harness.run_evaluation``.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, TextIO

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.manifests import (
    admit_benchmark_run, finalize_run_manifest, model_slot_snapshot, provider_credential_disclosure,
)
from devtools.benchmarks.common.result_index import task_result_row, write_result_index
from devtools.benchmarks.common.model_slots import SUBAGENTS_SETTING, pin_single_model
from devtools.benchmarks.common.run_server import RunServer, ServerNotUsable
from devtools.benchmarks.common.run_roots import (
    assert_file_output_outside_repo,
    assert_outside_repo,
    caller_settings_path,
    repo_root_from_devtools,
    safe_benchmark_id,
    timestamp_run_id,
)
from devtools.benchmarks.common.official_commands import swebench_eval_cmd
from devtools.benchmarks.swe_bench.presets import resolve_preset
from ouroboros.config import get_finalization_grace_sec


REPO_ROOT = repo_root_from_devtools()


def _profile():
    """Loaded on first use: it reads the product's settings code, which ``--help`` and a refused run do not need."""
    from devtools.benchmarks.common import run_profile

    return run_profile


class PredictionServer(RunServer):
    """Start on the first runnable row. A run whose rows are all refused starts nothing."""

    def __init__(self, args: argparse.Namespace, *, instance_root: Path, settings_source: Path, manifest: dict[str, Any]) -> None:
        super().__init__(model=args.model, settings_path=settings_source, named=bool(args.settings_path),
                         url=args.url, data_root=Path(args.isolated_data_root) if args.isolated_data_root else None,
                         record=manifest.setdefault("extra", {}))
        self.args, self.root, self.manifest = args, instance_root, manifest

    def ensure(self) -> str:
        if self.asked is None:
            if self.attached:
                self._describe(None)
                self.attach()
            else:
                self.start(self._compile(), repo_dir=REPO_ROOT, parent=self.root,
                           ready_timeout=float(self.args.server_ready_timeout))
                self._describe(self.settings_path)
            self.record["server_url"] = self.base_url  # only in the private run manifest
        return self.base_url

    def _describe(self, settings_path: Path | None) -> None:
        """The manifest was admitted before any server existed; its slot and credential sections now
        describe the settings this run's server was started on. An attached server's are not readable."""
        if settings_path is None:
            self.manifest["model_slots"] = {}
            self.manifest["provider_credentials"] = {"available": False, "reason": "attached_server"}
        else:
            self.manifest["model_slots"] = model_slot_snapshot(settings_path, env_overrides=False)
            self.manifest["provider_credentials"] = provider_credential_disclosure(settings_path)
        self.record["model_slots_basis"] = "own_server_settings_file" if settings_path else "attached_server_not_read"

    def _compile(self) -> dict[str, Any]:
        profile, source = _profile(), self.read_source()
        # An unnamed settings file only lends its connection: another installation's saved
        # choices are not a fresh install's. A named one is the profile the caller asked for.
        choices, withheld = (profile.profile_choices(source, "named by --settings-path")
                             if self.args.settings_path else ({}, []))
        if self.model:
            self.model = profile.resolved_main_model(self.model, source, choices)
            recheck, _reason = choices.get("OUROBOROS_MODEL_SAFETY_RECHECK", ("", ""))
            if recheck and not profile.model_routes_match(recheck, self.model):
                raise ServerNotUsable("the configured Safety recheck must use --model in a fixed-model run")
            pinned: dict[str, Any] = {}
            pin_single_model(self.model, target=pinned)
            # A named roster, even an empty or disabled one, is an explicit choice.
            if SUBAGENTS_SETTING in choices:
                pinned.pop(SUBAGENTS_SETTING)
            choices.update({key: (value, "measured model selected by --model") for key, value in pinned.items()})
        document, settings_record = profile.fresh_settings({**choices, **profile.connection_choices(source, choices)})
        if profile.subscription_models(document):
            raise ServerNotUsable("a subscription model runs only on the installation that holds its accounts; "
                                  "name that server with --url")
        return {"document": document, "settings_source": {**settings_record, "withheld_from_profile": withheld}}


def _records(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        item = json.loads(raw)
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _resolve_workspace(item: dict[str, Any], workspaces_root: str) -> str:
    workspace = str(item.get("workspace_root") or "").strip()
    if workspace or not workspaces_root:
        return workspace
    root = Path(workspaces_root).expanduser()
    instance_id = str(item.get("instance_id") or "")
    repo = str(item.get("repo") or "").strip()
    candidates = [root / instance_id]
    if repo:
        candidates.extend([root / repo.replace("/", "__"), root / repo.split("/")[-1]])
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate)
    return ""


def _git_stdout(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=10)


def _record_error(errors: list[dict[str, Any]], row: dict[str, Any], continue_on_error: bool) -> None:
    errors.append(row)
    if not continue_on_error:
        raise RuntimeError(str(row.get("error") or row))


def _record_instance_failure(
    failure_context: dict[str, Any],
    *,
    instance_id: str,
    status: str,
    reason_code: str,
    error: str,
    details: dict[str, Any] | None = None,
    error_payload: dict[str, Any] | None = None,
) -> None:
    ledger_rows = failure_context["ledger_rows"]
    errors = failure_context["errors"]
    continue_on_error = bool(failure_context.get("continue_on_error"))
    ledger_rows.append(
        task_result_row(
            benchmark="swe_bench",
            instance_id=instance_id,
            status=status,
            reason_code=reason_code,
            error=error,
            details=details,
        )
    )
    payload = {"instance_id": instance_id, "error": error, "reason_code": reason_code}
    if error_payload:
        payload.update(error_payload)
    _record_error(errors, payload, continue_on_error)


def _append_not_attempted_rows(
    ledger_rows: list[dict[str, Any]],
    input_rows: list[dict[str, Any]],
    *,
    benchmark: str,
    reason_code: str = "aborted_after_prior_error",
) -> None:
    for item in input_rows[len(ledger_rows):]:
        ledger_rows.append(
            task_result_row(
                benchmark=benchmark,
                instance_id=str(item.get("instance_id") or ""),
                status="not_attempted",
                reason_code=reason_code,
                official_eval_status="not_run",
                error="not attempted because the run stopped before this instance",
            )
        )


def _write_logs(logs_dir: str, instance_id: str, stdout: str, stderr: str, summary: dict[str, Any]) -> None:
    if not logs_dir:
        return
    log_dir = Path(logs_dir).expanduser() / safe_benchmark_id(instance_id)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "ouroboros.stdout").write_text(stdout, encoding="utf-8")
    (log_dir / "ouroboros.stderr").write_text(stderr, encoding="utf-8")
    (log_dir / "ouroboros-agent-result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _build_ouroboros_cmd(args: argparse.Namespace, workspace: Path, result_json_path: Path, prompt: str,
                         base_url: str) -> list[str]:
    cli_prefix = shlex.split(args.cli) if args.cli else [sys.executable, "-m", "ouroboros.cli"]
    # E2BIG hygiene (C5): the prompt travels as a FILE, never as an argv tail —
    # a benchmark prompt with a long issue body can exceed the kernel's per-arg
    # limit. Written beside the result json so it survives as a run artifact.
    prompt_path = result_json_path.parent / (result_json_path.stem + ".prompt.txt")
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_path.write_text(prompt, encoding="utf-8")
    return [
        *cli_prefix,
        "--url",
        base_url,
        "run",
        "--workspace",
        str(workspace),
        "--memory-mode",
        "empty",
        "--timeout",
        str(int(args.timeout)),
        "--patch",
        "--patch-out",
        str(result_json_path.with_name("workspace.patch")),
        "--result-json-out",
        str(result_json_path),
        "--prompt-file",
        str(prompt_path),
    ]


def _attempt_dir(root: Path, instance_id: str) -> Path:
    """A directory no earlier attempt wrote to, so a result found in it is this attempt's."""
    parent = root / instance_id
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="attempt-", dir=parent))


def _load_task_result(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _run_prediction_rows(
    args: argparse.Namespace,
    input_rows: list[dict[str, Any]],
    *,
    output_path: Path,
    prediction_stream: TextIO,
    logs_dir: str,
    server: PredictionServer,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[dict[str, Any]], Exception | None]:
    predictions: list[dict[str, str]] = []
    errors: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    failure_context = {"ledger_rows": ledger_rows, "errors": errors, "continue_on_error": args.continue_on_error}
    first_error: Exception | None = None
    try:
        for item in input_rows:
            instance_id = str(item.get("instance_id") or "")
            try:
                safe_instance_id = safe_benchmark_id(instance_id)
            except ValueError as exc:
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="failed",
                    reason_code="invalid_instance_id",
                    error=str(exc),
                )
                continue
            workspace = _resolve_workspace(item, args.workspaces_root)
            prompt = str(item.get("problem_statement") or item.get("prompt") or "")
            if not instance_id or not workspace or not prompt:
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="failed",
                    reason_code="invalid_instance",
                    error="missing instance_id, workspace, or prompt",
                    error_payload={
                        "error": "each row must include instance_id, workspace_root or --workspaces-root, and problem_statement/prompt"
                    },
                )
                continue

            workspace_path = Path(workspace).expanduser().resolve(strict=False)
            if not workspace_path.is_dir():
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="failed",
                    reason_code="invalid_workspace",
                    error=f"workspace_root is not a directory: {workspace}",
                    error_payload={"error": f"workspace_root is not a directory for {instance_id}: {workspace}"},
                )
                continue
            head = _git_stdout(["git", "rev-parse", "HEAD"], workspace_path)
            if head.returncode != 0:
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="failed",
                    reason_code="not_git_checkout",
                    error=f"workspace_root is not a git checkout: {workspace_path}",
                    error_payload={"error": f"workspace_root is not a git checkout for {instance_id}: {workspace_path}"},
                )
                continue
            base_commit = str(item.get("base_commit") or "").strip()
            if base_commit and head.stdout.strip() != base_commit:
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="failed",
                    reason_code="wrong_base_commit",
                    error=f"workspace HEAD is {head.stdout.strip()}, expected {base_commit}",
                    details={"actual_head": head.stdout.strip(), "expected_base_commit": base_commit},
                    error_payload={
                        "error": f"workspace HEAD for {instance_id} is {head.stdout.strip()}, expected base_commit {base_commit}"
                    },
                )
                continue
            status = _git_stdout(["git", "status", "--porcelain=v1", "--untracked-files=all"], workspace_path)
            if status.returncode != 0 or status.stdout.strip():
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="failed",
                    reason_code="dirty_workspace",
                    error=f"workspace must be clean before SWE-bench run for {instance_id}",
                    details={"status_entries": len([line for line in status.stdout.splitlines() if line.strip()])},
                )
                continue

            base_url = server.ensure()
            attempts_root = Path(logs_dir) if logs_dir else Path(str(output_path) + ".attempts")
            attempt_dir = _attempt_dir(attempts_root, safe_instance_id)
            result_json_path = attempt_dir / "task_result.json"
            cmd = _build_ouroboros_cmd(args, workspace_path, result_json_path, prompt, base_url)
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    encoding="utf-8", errors="replace",  # `run --patch` prints the files' own bytes, in any encoding
                    timeout=int(args.timeout) + get_finalization_grace_sec() + 60,
                    env=server.cli_env(REPO_ROOT),
                    # `python -m` imports from the working directory first, so neither the task
                    # checkout nor the caller's folder may be it. A custom --cli keeps the caller's.
                    cwd=None if args.cli else attempt_dir,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
                stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", errors="replace")
                _write_logs(
                    logs_dir,
                    instance_id,
                    stdout,
                    stderr,
                    {
                        "instance_id": instance_id,
                        "returncode": 124,
                        "stdout_chars": len(stdout),
                        "stderr_chars": len(stderr),
                        "timeout_sec": int(args.timeout),
                        "attempt_dir": str(attempt_dir),
                        "failure_mode": "timeout",
                    },
                )
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="timeout",
                    reason_code="timeout",
                    error=f"ouroboros run timed out after {int(args.timeout)}s",
                    details={"timeout_sec": int(args.timeout), "stdout_chars": len(stdout), "stderr_chars": len(stderr),
                             "attempt_dir": str(attempt_dir),
                             "task_receipt": _profile().task_receipt(_load_task_result(result_json_path), model=server.model)},
                    error_payload={"returncode": 124, "timeout": True},
                )
                continue

            task_result = _load_task_result(result_json_path)
            receipt = _profile().task_receipt(task_result, model=server.model)
            patch_path = result_json_path.with_name("workspace.patch")
            patch = patch_path.read_bytes().decode("utf-8", errors="replace") if patch_path.is_file() else ""
            if not patch.startswith("diff --git "):
                patch = ""
            summary = {
                "instance_id": instance_id,
                "returncode": result.returncode,
                "stdout_chars": len(result.stdout or ""),
                "stderr_chars": len(result.stderr or ""),
                "patch_empty": not bool(patch),
                "timeout_sec": int(args.timeout),
                "attempt_dir": str(attempt_dir),
                "task_receipt": receipt,
                "outcome_axes": task_result.get("outcome_axes"),
                "reason_code": task_result.get("reason_code"),
                "artifact_bundle": task_result.get("artifact_bundle"),
            }
            _write_logs(logs_dir, instance_id, result.stdout or "", result.stderr or "", summary)
            axes = task_result.get("outcome_axes")
            execution = axes.get("execution") if isinstance(axes, dict) else None
            provider_failure = receipt.get("provider_failure")
            provider_failed = provider_failure not in (None, "", "unknown")
            # The product CLI verifies the current capture before it writes --patch-out.
            best_effort = (result.returncode == 1 and task_result.get("status") in ("completed", "degraded")
                           and isinstance(execution, dict) and execution.get("status") == "best_effort"
                           and receipt.get("task_id") not in (None, "unknown", "withheld") and bool(patch))
            if provider_failed or (result.returncode != 0 and not best_effort):
                details = (result.stderr or result.stdout or "").strip()
                if len(details) > 4000:
                    details = details[:4000] + "\n...[truncated]"
                reason_code = provider_failure if provider_failed else str(task_result.get("reason_code") or "cli_failed")
                error = details or f"ouroboros run exited {result.returncode}"
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="provider_failure" if provider_failed else "failed",
                    reason_code=reason_code,
                    error=error,
                    details={
                        "returncode": result.returncode,
                        "attempt_dir": str(attempt_dir),
                        "task_receipt": receipt,
                        "outcome_axes": task_result.get("outcome_axes"),
                        "artifact_bundle": task_result.get("artifact_bundle"),
                    },
                    error_payload={
                        "returncode": result.returncode,
                        "outcome_axes": task_result.get("outcome_axes"),
                        "runtime_reason_code": task_result.get("reason_code"),
                        "artifact_bundle": task_result.get("artifact_bundle"),
                        "trace_refs": task_result.get("trace_refs"),
                    },
                )
                continue
            if not patch.strip():
                _record_instance_failure(
                    failure_context,
                    instance_id=instance_id,
                    status="empty_patch",
                    reason_code=str(task_result.get("reason_code") or "no_patch"),
                    error="ouroboros run produced no patch",
                    details={
                        "task_receipt": receipt,
                        "outcome_axes": task_result.get("outcome_axes"),
                        "artifact_bundle": task_result.get("artifact_bundle"),
                    },
                    error_payload={
                        "returncode": 0,
                        "outcome_axes": task_result.get("outcome_axes"),
                        "reason_code": task_result.get("reason_code") or "no_patch",
                        "artifact_bundle": task_result.get("artifact_bundle"),
                        "trace_refs": task_result.get("trace_refs"),
                    },
                )
                continue
            prediction = {"instance_id": instance_id, "model_name_or_path": args.model_name, "model_patch": patch}
            prediction_stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            prediction_stream.flush()
            predictions.append(prediction)
            ledger_rows.append(
                task_result_row(
                    benchmark="swe_bench",
                    instance_id=instance_id,
                    status="completed",
                    reason_code="patch_generated",
                    # A patch produced under `budget_exhausted` used to be indistinguishable
                    # from a clean completion: the failure branches above already publish the
                    # runtime `reason_code`, the SUCCESS branch dropped it for a hard-coded
                    # adapter-stage literal. The patch is still real and still scored — this
                    # only says how the runtime stopped producing it.
                    runtime_result=task_result,
                    prediction_written=True,
                    official_eval_status="pending",
                    output_paths={"prediction_jsonl": str(output_path),
                                  "task_result": str(result_json_path)},
                    details={"patch_bytes": len(patch.encode("utf-8", errors="replace")),
                             "task_receipt": receipt, "returncode": result.returncode,
                             "objective": axes.get("objective") if isinstance(axes, dict) else None},
                )
            )
    except Exception as exc:
        first_error = exc
    return predictions, errors, ledger_rows, first_error


def _write_public_report(path: Path, manifest: dict[str, Any]) -> None:
    """Opt-in report: select projected facts, never transform or republish the private manifest."""
    from devtools.benchmarks.common.manifests import write_json

    extra = manifest.get("extra", {})
    outcome = extra.get("outcome")
    report = {name: extra[name] for name in ("settings_source", "server_observation", "server_observation_at_end",
             "prediction_count", "error_count", "provider_failure_count", "server_stop_unconfirmed") if name in extra}
    write_json(path, {"schema": "ouroboros.benchmark.swe_run_report.v1", "benchmark": "swe_bench",
                     "requested_count": manifest.get("requested_count", 0),
                     "outcome": outcome if outcome in {"completed", "crashed", "refused", "stopped_instance_error"}
                     else "unknown", **report})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL instances")
    parser.add_argument("--output", required=True, help="SWE-bench predictions JSONL")
    parser.add_argument("--model-name", default="ouroboros-cli")
    parser.add_argument("--cli", default="", help="optional Ouroboros CLI command prefix")
    parser.add_argument("--timeout", type=int, default=7200, help="per-instance Ouroboros timeout seconds")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--errors-output", default="")
    parser.add_argument("--ledger-output", default="", help="denominator-preserving JSONL result ledger")
    parser.add_argument("--manifest-output", default="", help="run manifest JSON")
    parser.add_argument("--report-output", default="", help="optional shareable settings and counts JSON")
    parser.add_argument("--logs-dir", default="")
    parser.add_argument("--workspaces-root", default="")
    parser.add_argument("--url", default="",
                        help="use this running server, read-only, instead of starting an own one; it keeps its settings")
    parser.add_argument("--settings-path", default="",
                        help="settings profile of the run's own server; with --url, the settings that server must run. "
                             "Default: a fresh install's settings with the default file's connection")
    parser.add_argument("--isolated-data-root", default="",
                        help="new or empty data root for the run's own server; with --url, the root that server must serve")
    parser.add_argument("--model", default="", help="pin the run's own model roles, preserving any named subagent roster")
    parser.add_argument("--server-ready-timeout", type=float, default=300.0)
    parser.add_argument("--print-eval-command", default="", help="optional preset/dataset for official eval command")
    parser.add_argument(
        "--allow-dirty-seed",
        action="store_true",
        help="record and proceed with an unclean/unidentifiable seed checkout instead of refusing",
    )
    args = parser.parse_args()
    if args.url and args.model:
        parser.error("--model configures the run's own server; a server named by --url keeps its models")
    if any(word == "--url" or word.startswith("--url=") for word in shlex.split(args.cli)):
        parser.error("name the server with this helper's --url, not inside --cli")
    # Bound to the caller's directory here, once: the server and the CLI run in other ones.
    settings_path = caller_settings_path(args.settings_path)
    if args.isolated_data_root:
        # An attached server's root is only compared, so the own-run boundary does not apply to it.
        named = caller_settings_path(args.isolated_data_root)
        args.isolated_data_root = str(named if args.url else assert_outside_repo(named, REPO_ROOT))

    input_path = Path(args.input).expanduser()
    output_path = assert_file_output_outside_repo(Path(args.output), REPO_ROOT)
    errors_output_path = (
        assert_file_output_outside_repo(Path(args.errors_output), REPO_ROOT)
        if args.errors_output
        else Path(str(output_path) + ".errors.jsonl")
    )
    ledger_output_path = (
        assert_file_output_outside_repo(Path(args.ledger_output), REPO_ROOT)
        if args.ledger_output
        else Path(str(output_path) + ".ledger.jsonl")
    )
    manifest_output_path = (
        assert_file_output_outside_repo(Path(args.manifest_output), REPO_ROOT)
        if args.manifest_output
        else Path(str(output_path) + ".run_manifest.json")
    )
    logs_dir = str(assert_outside_repo(Path(args.logs_dir), REPO_ROOT)) if args.logs_dir else ""
    report_path = assert_file_output_outside_repo(Path(args.report_output), REPO_ROOT) if args.report_output else None
    outputs = [output_path, errors_output_path, ledger_output_path, manifest_output_path]
    if report_path is not None:
        outputs.append(report_path)
    if len(set(outputs)) != len(outputs) or {input_path.resolve(), settings_path.resolve()}.intersection(outputs):
        parser.error("prediction, sidecar and report files must be separate from each other and from inputs")

    eval_command = (
        swebench_eval_cmd(resolve_preset(args.print_eval_command), output_path, "ouroboros", 1)
        if args.print_eval_command
        else []
    )
    # Manifest FIRST (seed-provenance gate before any paid agent run): `admit_benchmark_run`
    # persists the complete gate/refusal payload BEFORE enforcement raises, and the retained dict
    # is augmented with the outcome counts and finalized with a typed outcome on every exit path.
    from devtools.benchmarks.common.manifests import BenchmarkAdmissionRefused

    manifest_args = dict(
        settings_authoritative_env=True,
        include_claude_sdk_defaults=False,
        benchmark="swe_bench",
        run_root=output_path.parent,
        repo_dir=REPO_ROOT,
        # The DECLARED input path, not the ids inside it: `_records` reads and JSON-parses
        # `--input`, and a missing or malformed instance file used to kill the process before
        # any manifest existed. Reading it is now the first thing the ADMITTED run does, and
        # `requested_task_ids` is amended below with what it actually contained.
        requested_task_ids=[],
        require_clean=not args.allow_dirty_seed,
        output_paths={
            "predictions": str(output_path),
            "errors": str(errors_output_path),
            "ledger": str(ledger_output_path),
        },
        dataset=resolve_preset(args.print_eval_command) if args.print_eval_command else "",
        official_command=eval_command,
        timeout_sec=int(args.timeout),
        isolated_data_root=str(args.isolated_data_root or ""),
        extra={"model_name_or_path": args.model_name, "input": str(input_path),
               "model_slots_basis": "no_server_observed",
               # Replaced by what the selected server serves, once it has been read.
               "server_observation": {"available": False, "reason": "no_task_reached_a_server"}},
    )
    # Admit a repeated launch under its own name. Until the old predictions are out of the way,
    # even an interrupted launch must not pair a fresh run manifest with an old answer.
    previous = [path for path in outputs if path.is_file()]
    stamp = timestamp_run_id("previous")
    admission = manifest_output_path.with_suffix(f".{stamp}.admission.json") if previous else manifest_output_path
    try:
        manifest = admit_benchmark_run(admission, **manifest_args)
    except BenchmarkAdmissionRefused as exc:
        if report_path is not None and report_path not in previous:
            _write_public_report(report_path, exc.manifest)
        raise
    if previous:
        for path in previous:
            path.rename(path.with_name(f"{path.name}.{stamp}"))
        admission.replace(manifest_output_path)
    try:
        return _run(args, manifest, settings_path, input_path, output_path, errors_output_path, ledger_output_path,
                    manifest_output_path, logs_dir, eval_command)
    finally:
        if report_path is not None:
            _write_public_report(report_path, manifest)


def _run(args, manifest, settings_path, input_path, output_path, errors_output_path, ledger_output_path,
         manifest_output_path, logs_dir, eval_command) -> int:
    with finalize_run_manifest(manifest_output_path, manifest, outcome="completed") as final:
        input_rows = _records(input_path)
        manifest["requested_task_ids"] = [str(item.get("instance_id") or "") for item in input_rows]
        manifest["requested_count"] = len(input_rows)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        server = PredictionServer(args, instance_root=Path(str(output_path) + ".server"),
                                  settings_source=settings_path, manifest=manifest)
        try:
            with output_path.open("w", encoding="utf-8") as prediction_stream:
                predictions, errors, ledger_rows, first_error = _run_prediction_rows(
                    args, input_rows, output_path=output_path, prediction_stream=prediction_stream,
                    logs_dir=logs_dir, server=server,
                )
        finally:
            server.finish()

        if first_error is not None:
            _append_not_attempted_rows(
                ledger_rows, input_rows, benchmark="swe_bench",
                reason_code="server_not_usable" if isinstance(first_error, ServerNotUsable) else "aborted_after_prior_error")

        write_result_index(ledger_output_path, ledger_rows)
        if errors or errors_output_path.is_file():
            errors_output_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in errors),
                encoding="utf-8",
            )
        manifest["extra"].update({"prediction_count": len(predictions), "error_count": len(errors),
                                  "provider_failure_count": sum(row["status"] == "provider_failure" for row in ledger_rows)})
        if args.print_eval_command:
            print(" ".join(shlex.quote(part) for part in eval_command))
        if first_error is not None:
            # A named terminal outcome BEFORE the re-raise: the run stopped on an instance
            # error, which the shared seam then annotates with the typed exception.
            final.update({"outcome": "stopped_instance_error", "exit_code": 1})
            if isinstance(first_error, ServerNotUsable):
                final.update({"outcome": "refused", "refusal": {"stage": "server", "exit_code": 1,
                                                                "reason": "server_not_usable"}})
            raise first_error
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
