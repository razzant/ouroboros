#!/usr/bin/env python3
"""End-to-end ProgramBench runner for Ouroboros.

Orchestrates docker cleanroom setup, Ouroboros task submission via the gateway API,
submission packaging, and optional official ``programbench eval``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import sys
import traceback
import urllib.parse
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.common.manifests import (
    ACTIVE_MODEL_SLOT_KEYS,
    MODEL_ROUTE_OPTION_KEYS,
    admit_benchmark_run,
    finalize_run_manifest,
    runtime_attestation,
    write_json,
)
from devtools.benchmarks.common.model_slots import (
    CLEANROOM_REVIEW_DELIVERY,
    runtime_actor_snapshot,
    fixed_model_roster_mismatches,
)
from devtools.benchmarks.common.official_commands import programbench_command_for_manifest
from devtools.benchmarks.common.result_index import append_result_index, task_result_row
from devtools.benchmarks.common.run_roots import (
    default_settings_path,
    assert_outside_repo,
    run_root,
    safe_join_under,
    timestamp_run_id,
)
from devtools.benchmarks.common.secrets import declared_settings_view
from devtools.benchmarks.programbench.programbench_adapter import (
    AdmissionUnconfirmed,
    REDO_PENDING,
    SUBMISSION_BASENAME,
    TaskNotFound,
    _checkpoint_task_id,
    _read_checkpoint,
    build_instruction,
    build_ouroboros_task_body,
    classify_infra_failure,
    cleanroom_conditions,
    container_name_for_instance,
    create_submission_tarball,
    default_protected_backend_paths,
    ouroboros_api_request,
    pull_cleanroom_image,
    run_official_eval,
    seed_workspace_from_image,
    set_aside_evaluation,
    set_aside_submission,
    start_cleanroom_container,
    stop_cleanroom_container,
    submission_path,
    submit_and_wait,
    terminal_task_status,
)
from devtools.benchmarks.programbench.schemas import PROGRAMBENCH_TIMEOUT_SEC, task_body
from devtools.benchmarks.swe_bench_pro import run_records
from ouroboros.configured_subagents import normalize_configured_subagents
from ouroboros.provider_models import migrate_model_value
from ouroboros.utils import write_owner_only_bytes

# Text-model slots only. Image generation uses the engine's separate image-operation
# route, not the chat provider-ID migration that this preflight checks.
_MODEL_ID_SLOT_KEYS = tuple(
    key for key in ACTIVE_MODEL_SLOT_KEYS if not key.startswith("OUROBOROS_EFFORT_")
    and key not in MODEL_ROUTE_OPTION_KEYS
)

TASK_CHECKPOINT_BASENAME = "ouroboros_task_checkpoint.json"

# A resume-skipped instance (prior submission already on disk) is successful
# prior work, not a failure — the run exit code and failed_count agree on this.
_SUCCESS_STATUSES = ("completed", "skipped")


def _row_successful(row: dict[str, Any]) -> bool:
    return row.get("status") in _SUCCESS_STATUSES


def _ensure_docker_host() -> None:
    if os.environ.get("DOCKER_HOST"):
        return
    colima_sock = pathlib.Path.home() / ".colima" / "default" / "docker.sock"
    if colima_sock.exists():
        os.environ["DOCKER_HOST"] = f"unix://{colima_sock}"


def _active_direct_provider(settings: dict[str, Any]) -> str:
    """The direct kind the server respells saved ids onto (``server_runtime.apply_runtime_provider_defaults``),
    decided over settings+env: the one direct-only kind (``exclusive_direct_kind``) whose built-in connection
    serves (``proposal_connection``). Only presence is read; nothing is granted.

    '' means the OpenRouter-style route (or an ambiguous key set, or a kind reached only through
    named connections), where ``provider/model`` ids are canonical and must NOT be rewritten.
    """
    from ouroboros.provider_models import exclusive_direct_kind, proposal_connection

    kind = exclusive_direct_kind(settings)
    return kind if kind and proposal_connection(kind, settings) == "" else ""


def preflight_model_slots(settings_path: pathlib.Path, *, solve_model: str = "") -> dict[str, str]:
    """Validate configured model ids the way the runtime routes them.

    Direct-provider routes reject legacy ``provider/model`` ids (they need
    ``provider::model``); a prior debug run burned 5/5 tasks on exactly that
    400. The runner cannot patch the externally started server's environment, so
    a legacy-form id (or a --solve-model that disagrees with settings) is a
    launch blocker, not a warning. Returns the normalized slot snapshot.
    """
    try:
        settings = _read_declared_settings(settings_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"model slot preflight failed: unable to read --settings-path ({type(exc).__name__})") from exc
    settings = declared_settings_view(settings, os.environ)
    provider = _active_direct_provider(settings)
    problems: list[str] = []
    slots: dict[str, str] = {}
    for key in _MODEL_ID_SLOT_KEYS:
        raw = str(settings.get(key) or "").strip()
        if not raw:
            continue
        parts = [part.strip() for part in raw.split(",") if part.strip()]
        migrated = [migrate_model_value(provider, part) if provider else part for part in parts]
        if migrated != parts:
            problems.append(f"{key}: {raw!r} -> {','.join(migrated)!r}")
        slots[key] = ",".join(migrated)
    expected_solve = ""
    if solve_model:
        expected_solve = migrate_model_value(provider, solve_model) if provider else solve_model
        if expected_solve != solve_model:
            problems.append(f"--solve-model: {solve_model!r} -> {expected_solve!r}")
        configured = slots.get("OUROBOROS_MODEL", "")
        if configured and configured != expected_solve:
            problems.append(
                f"--solve-model {expected_solve!r} does not match settings OUROBOROS_MODEL "
                f"{configured!r}; the server would solve on the wrong model"
            )
    measured_model = expected_solve or slots.get("OUROBOROS_MODEL", "")
    if not measured_model:
        problems.append(
            "a measured model must be declared through --solve-model or settings "
            "OUROBOROS_MODEL"
        )
    else:
        try:
            config, _normalized_subagents = normalize_configured_subagents(
                settings.get("OUROBOROS_SUBAGENTS")
            )
        except ValueError as exc:
            problems.append(f"OUROBOROS_SUBAGENTS: {exc}")
        else:
            # The roster carries the actor AND the review pool (its marked
            # rows): the exact one-model actor plus review seats on the
            # measured model, any seat count.
            if errors := fixed_model_roster_mismatches(config, measured_model, CLEANROOM_REVIEW_DELIVERY):
                problems.append(
                    "OUROBOROS_SUBAGENTS does not contain the exact one-model "
                    f"ProgramBench actor for {measured_model!r}: " + "; ".join(errors)
                )
    if problems:
        raise SystemExit(
            "model slot preflight failed for the "
            + (f"direct {provider!r}" if provider else "configured")
            + " route — fix the settings the server was started with (see "
            f"{settings_path}):\n  " + "\n  ".join(problems)
        )
    return slots


def _read_declared_settings(path: pathlib.Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("ProgramBench settings must be a JSON object")
    document.pop("_why", None)
    return document


def served_profile(url: str, settings_path: pathlib.Path, data_root: pathlib.Path | None = None, *,
                   raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the operator's server at ``url`` serves, held to the settings file it was started on.

    The runner checks the observed profile against the file from ``run_profile render``.
    Any remaining web route refuses the cleanroom run. ``data_root`` (the
    server's own) also proves the address serves that installation and that no skill with network
    access is installed there. Only typed public values come back: no response body, path or key."""
    try:
        document = _read_declared_settings(settings_path)
    except (OSError, ValueError):
        return {"available": False, "refuse": ["declared_settings_unreadable"], "mismatches": []}
    expected = run_profile.expected_values(document)
    withheld = task_body(description="", workspace_root="", executor_ref={}, protected_paths=[])["disabled_tools"]
    if raw is not None and data_root is not None:
        raw["_server_data_root"] = str(data_root.resolve())
    return run_profile.observe_server(
        url, expected=expected, chosen=[key for key in expected if key in document],
        data_root=data_root, attached=True, no_web=withheld, raw=raw, raw_routing=True)


def _run_configuration(manifest: dict[str, Any], *, solve_model: str, timeout_sec: float,
                       cleanroom: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """What shapes this run's answers. The money cap stays out: raising it continues the same run.

    Kept in the run folder for comparison; a refusal names the fields that differ, never their values."""
    source = manifest.get("source") or {}
    observation = manifest["extra"]["server_observation"]
    attested = manifest["extra"].get("runtime_attestation") or {}
    version = observation.get("runtime_version")
    if version and version != "unknown" and attested.get("runtime_version", version) != version:
        raise run_records.ResultsFromAnotherRun("runtime_changed_during_preflight")
    served = observation.get("settings") or {}
    known = {key: value for key, value in raw.items() if key != "TOTAL_BUDGET" and key not in observation.get("unknown", ())}
    private_digest = hashlib.sha256(json.dumps(known, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "schema": "ouroboros.programbench.run_configuration.v4",
        "server": str(manifest.get("harness", {}).get("ouroboros_url") or "").rstrip("/"),
        "runtime_version": attested.get("runtime_version") or version,
        "solve_model": solve_model,
        "settings": {key: value for key, value in sorted(served.items()) if key != "TOTAL_BUDGET"},
        "served_settings_sha256": private_digest,
        "solve_timeout_sec": timeout_sec,
        **cleanroom,
        "source_commit": str(source.get("head") or "unknown"),
        "source_edits_sha256": str(source.get("tracked_diff_sha256") or ""),
    }


def _has_run_results(out_root: pathlib.Path) -> bool:
    """Only a folder without a ledger may need a search for work left before its first row."""
    if any((out_root / name).exists() for name in ("result_index.jsonl", REDO_PENDING, "export_manifest.json")):
        return True
    try:
        return _has_task_files(out_root, TASK_CHECKPOINT_BASENAME, SUBMISSION_BASENAME)
    except OSError as exc:
        raise run_records.ResultsFromAnotherRun("unreadable_run_folder") from exc


def _has_task_files(out_root: pathlib.Path, *names: str) -> bool:
    """Task ids may have several components, including tasks outside today's selection."""
    def unreadable(exc: OSError) -> None:
        raise exc

    for _, directories, files in os.walk(out_root, onerror=unreadable):
        if any(name in files for name in names):
            return True
        # A prepared task's cleanroom (including a dry run's) contains input files.
        if "ouroboros_task_body.json" in files and "workspace" in directories:
            directories.remove("workspace")
    return False


def _claim_run_folder(out_root: pathlib.Path, configuration: dict[str, Any],
                      selected_ids: list[str]) -> dict[str, pathlib.Path]:
    """Record how this folder's answers are made, or raise before anything in it changes.

    A resume skips finished submissions and re-attaches running tasks, so the results already
    here must come from this same configuration.
    A folder without results takes the configuration of whichever launch starts it."""
    recorded = out_root / run_records.CONFIGURATION
    try:
        submissions = {iid: submission_path(out_root, iid) for iid in selected_ids}
    except ValueError as exc:
        raise run_records.ResultsFromAnotherRun("unverified_submission_path") from exc
    if _has_run_results(out_root):
        if not run_records.check_configuration(out_root, configuration):
            raise run_records.ResultsFromAnotherRun("results_without_configuration")
    else:
        write_owner_only_bytes(recorded, (json.dumps(configuration, indent=2) + "\n").encode("utf-8"))
    return submissions


def _load_instances(
    *,
    difficulty: str,
    filter_spec: str,
    slice_spec: str,
    instance_id: str,
    shuffle: bool,
) -> list[dict[str, Any]]:
    from programbench.utils.instance_filters import filter_instances
    from programbench.utils.load_data import load_all_instances

    instances = load_all_instances(include_tests=False)
    if difficulty:
        instances = [item for item in instances if str(item.get("difficulty") or "") == difficulty]
    if instance_id:
        instances = [item for item in instances if str(item.get("instance_id") or "") == instance_id]
    return filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)


@dataclasses.dataclass(frozen=True)
class InstanceRunConfig:
    """Per-run knobs shared by every instance (keeps `_process_instance` within
    the DEVELOPMENT.md parameter budget)."""

    out_root: pathlib.Path
    ouroboros_url: str
    timeout_sec: float
    cpus: str
    memory: str
    protected_paths: list[str]
    dry_run: bool
    skip_pull: bool
    redo_existing: bool
    measured_model: str = ""


def _start_over(instance_dir: pathlib.Path, cfg: InstanceRunConfig) -> None:
    """Set the earlier attempt aside once its task can no longer write a new answer."""
    checkpoint_path = instance_dir / TASK_CHECKPOINT_BASENAME
    stale_task_id, status = _read_checkpoint(checkpoint_path)
    if not stale_task_id and checkpoint_path.exists():
        raise RuntimeError("the previous task checkpoint is unreadable")
    if stale_task_id:
        path = f"/api/tasks/{urllib.parse.quote(stale_task_id)}"
        try:
            old = ouroboros_api_request(cfg.ouroboros_url, "GET", path, timeout=60)
            if not terminal_task_status(old):
                ouroboros_api_request(cfg.ouroboros_url, "POST", path + "/cancel", timeout=30)
                if not terminal_task_status(ouroboros_api_request(cfg.ouroboros_url, "GET", path, timeout=60)):
                    raise RuntimeError(f"previous task {stale_task_id} has not settled; resume after cancellation")
        except TaskNotFound:
            if status == "unconfirmed":
                raise
    set_aside_submission(instance_dir)
    checkpoint_path.unlink(missing_ok=True)


def _prepare_redo(instance_ids: list[str], cfg: InstanceRunConfig) -> None:
    marker = cfg.out_root / REDO_PENDING
    if marker.exists():
        if cfg.dry_run or json.loads(marker.read_text(encoding="utf-8")) != instance_ids:
            raise RuntimeError("resume the interrupted redo with its original selection and without --dry-run")
    elif cfg.redo_existing:
        write_json(marker, instance_ids)
    else:
        return
    set_aside_evaluation(cfg.out_root)
    for instance_id in instance_ids:
        _start_over(safe_join_under(cfg.out_root, instance_id), cfg)
    marker.unlink()


def _reattachable(instance_id: str, checkpoint_path: pathlib.Path, reason: str) -> dict[str, Any]:
    return task_result_row(
        benchmark="programbench", instance_id=instance_id, status="failed", reason_code=reason,
        official_eval_status="not_run", output_paths={"task_checkpoint": str(checkpoint_path)},
        details={"container_left_running": True, "reattach_checkpoint": str(checkpoint_path)},
    )


def _process_instance(instance: dict[str, Any], cfg: InstanceRunConfig) -> dict[str, Any]:
    instance_id = str(instance["instance_id"])
    image_name = str(instance["image_name"])
    instance_dir = safe_join_under(cfg.out_root, instance_id)
    workspace = instance_dir / "workspace"
    container_name = container_name_for_instance(instance_id, cfg.out_root)
    instruction = build_instruction(instance)
    instruction_path = instance_dir / "instruction.txt"
    checkpoint_path = instance_dir / TASK_CHECKPOINT_BASENAME

    harness: dict[str, Any] = {"container_name": container_name, "image_name": image_name}
    output_paths: dict[str, str] = {"instruction": str(instruction_path)}
    # Only an absent or settled unsuccessful task allows a new cleanroom; a failed read does not.
    reattach_task_id, checkpoint_status = _read_checkpoint(checkpoint_path)
    if not reattach_task_id and checkpoint_path.exists():
        return _reattachable(instance_id, checkpoint_path, "checkpoint_unreadable_reattachable")
    if reattach_task_id:
        try:
            _reattach_payload = ouroboros_api_request(
                cfg.ouroboros_url, "GET",
                f"/api/tasks/{urllib.parse.quote(reattach_task_id)}", timeout=60,
            )
            settled = terminal_task_status(_reattach_payload)
        except TaskNotFound:
            # The gateway may have queued the task without persisting its record.
            if checkpoint_status == "unconfirmed":
                return _reattachable(instance_id, checkpoint_path, "admission_unconfirmed_reattachable")
            settled = "absent"
        except (OSError, ValueError, RuntimeError):
            return _reattachable(instance_id, checkpoint_path, "client_poll_error_reattachable")
        if settled and settled != "completed":
            reattach_task_id = ""
            checkpoint_path.unlink(missing_ok=True)
    instance_dir.mkdir(parents=True, exist_ok=True)
    if not reattach_task_id:
        instruction_path.write_text(instruction, encoding="utf-8")
    harness["reattached_task_id"] = reattach_task_id
    # While a reattachable task is live, NOTHING may stop its container — not a
    # dry-run early return, not a mid-poll transport error. Only a settled
    # terminal result (below) re-arms the normal teardown.
    keep_container_for_reattach = bool(reattach_task_id)
    try:
        if not reattach_task_id:
            if not cfg.skip_pull:
                harness["image"] = pull_cleanroom_image(image_name)
            harness["seed"] = seed_workspace_from_image(image_name, workspace)
            harness["container"] = start_cleanroom_container(
                container_name,
                image_name,
                workspace,
                cpus=cfg.cpus,
                memory=cfg.memory,
            )
        body = build_ouroboros_task_body(
            instruction=instruction,
            workspace_host_path=workspace,
            container_name=container_name,
            protected_backend_paths=cfg.protected_paths,
        )
        body.setdefault("metadata", {})["programbench_instance_id"] = instance_id
        body.setdefault("metadata", {})["cleanroom_preflight"] = (harness.get("container") or {}).get("preflight") or {}
        body["timeout_sec"] = float(cfg.timeout_sec)
        write_json(instance_dir / "ouroboros_task_body.json", body)
        output_paths["task_body"] = str(instance_dir / "ouroboros_task_body.json")
        output_paths["workspace"] = str(workspace)

        if cfg.dry_run:
            return task_result_row(
                benchmark="programbench",
                instance_id=instance_id,
                status="completed",
                reason_code="dry_run",
                official_eval_status="not_run",
                output_paths=output_paths,
                details=harness,
            )

        output_paths["task_checkpoint"] = str(checkpoint_path)
        try:
            task_result = submit_and_wait(
                cfg.ouroboros_url,
                body,
                timeout_sec=cfg.timeout_sec,
                checkpoint_path=checkpoint_path,
            )
        except AdmissionUnconfirmed:
            keep_container_for_reattach = True
            return _reattachable(instance_id, checkpoint_path, "admission_unconfirmed_reattachable")
        except KeyboardInterrupt:
            keep_container_for_reattach = keep_container_for_reattach or bool(_checkpoint_task_id(checkpoint_path))
            raise
        except Exception as exc:
            # A client-side poll failure (timeout OR a transient mid-poll transport
            # error) after a task was submitted leaves it RUNNING server-side with
            # its task_id in the checkpoint. Tearing the container down here would
            # make the next run reattach to a task whose Docker backend is gone —
            # keep the executor alive for reattach (r1 #10, generalized from the
            # timeout-only guard). If NO task_id was ever recorded (creation itself
            # failed), there is nothing to reattach: re-raise to the normal
            # teardown+failed-row path.
            if not _checkpoint_task_id(checkpoint_path):
                raise
            keep_container_for_reattach = True
            reason = "client_poll_timeout_reattachable" if isinstance(exc, TimeoutError) else "client_poll_error_reattachable"
            return task_result_row(
                benchmark="programbench",
                instance_id=instance_id,
                status="failed",
                reason_code=reason,
                official_eval_status="not_run",
                output_paths=output_paths,
                error=str(exc),
                details={"harness": harness, "container_left_running": True,
                         "reattach_checkpoint": str(checkpoint_path)},
            )
        keep_container_for_reattach = False  # settled: normal teardown applies
        write_json(instance_dir / "ouroboros_task_result.json", task_result)
        output_paths["task_result"] = str(instance_dir / "ouroboros_task_result.json")

        # Classification comes from the payload's EXPLICIT terminal status; a
        # stale provider reason_code on a completed task must never demote it.
        status = terminal_task_status(task_result)
        infra_failed = classify_infra_failure(task_result)
        # The task's own record: which model answered, and that the web tools were withheld from it.
        receipt = run_profile.task_receipt(
            task_result, model=cfg.measured_model, withheld_tools=body.get("disabled_tools") or (), no_web=True)
        if status != "completed":
            # A non-completed settled task produces NO submission tarball — else the
            # resume gate would see submission.tar.gz and skip a FAILED instance as a
            # skipped-success, never retrying it (r1 #12). Denominator stays honest
            # via the failed row below.
            return task_result_row(
                benchmark="programbench",
                instance_id=instance_id,
                status="failed",
                reason_code=str(task_result.get("reason_code") or "") or "task_not_completed",
                runtime_result=task_result,
                prediction_written=False,
                official_eval_status="not_run",
                output_paths=output_paths,
                error=str(task_result.get("result") or task_result.get("error") or status),
                details={"harness": harness, "task_status": status, "infra_failed": infra_failed,
                         "task_receipt": receipt},
            )
        # Only a COMPLETED task produces the source submission — its presence is
        # what the resume gate keys on, so it must mean "solved", not "attempted".
        submission = create_submission_tarball(
            workspace,
            instance_dir / SUBMISSION_BASENAME,
            protected_paths=cfg.protected_paths,
        )
        output_paths["submission"] = str(submission)
        return task_result_row(
            benchmark="programbench",
            instance_id=instance_id,
            status="completed",
            reason_code="submission_prepared",
            # The non-completed branch above already publishes the runtime `reason_code`; the
            # success branch dropped it, so a submission prepared by a cost-truncated run read
            # exactly like one from a run that finished. `infra_failed` collapses the runtime's
            # terminal reason to one bool and cannot carry `budget_exhausted` at all.
            runtime_result=task_result,
            prediction_written=True,
            official_eval_status="not_run",
            output_paths=output_paths,
            details={"harness": harness, "task_status": status, "infra_failed": infra_failed,
                     "task_receipt": receipt},
        )
    except Exception as exc:
        return task_result_row(
            benchmark="programbench",
            instance_id=instance_id,
            status="failed",
            reason_code=type(exc).__name__,
            official_eval_status="not_run",
            output_paths=output_paths,
            error=str(exc),
            details={"harness": harness, "traceback": traceback.format_exc()},
        )
    finally:
        if not keep_container_for_reattach:
            stop_cleanroom_container(container_name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ProgramBench instances through Ouroboros")
    parser.add_argument("--repo-dir", default=str(pathlib.Path(__file__).resolve().parents[3]))
    parser.add_argument("--ouroboros-url", default="http://127.0.0.1:8770", help="Ouroboros source server URL (desktop sandbox on 8765 cannot see bench_runs)")
    parser.add_argument("--solve-model", default="", help="expected OUROBOROS_MODEL; validated/normalized against --settings-path before any task burns")
    parser.add_argument("--difficulty", default="", help="filter by task.yaml difficulty (default: all)")
    parser.add_argument("--filter", default="", dest="filter_spec", help="regex filter on instance_id")
    parser.add_argument("--slice", default="", dest="slice_spec", help="slice spec, e.g. 0:3 (default: all)")
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="shuffle instances (programbench uses seed 42 after sorting by instance_id)",
    )
    parser.add_argument("--instance-id", default="", help="run a single instance id")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--timeout-sec", type=float, default=PROGRAMBENCH_TIMEOUT_SEC)
    parser.add_argument("--cpus", default="4")
    parser.add_argument("--memory", default="16g")
    parser.add_argument("--protected-path", action="append", default=[])
    parser.add_argument("--settings-path", default="",
                        help="the settings file the server at --ouroboros-url was started on "
                             "(rendered from settings_base.json); the served settings are held to it")
    parser.add_argument("--server-data-root", default="",
                        help="that server's data root: also proves the address serves it and that no "
                             "skill with network access is installed there")
    parser.add_argument("--redo-existing", action="store_true",
                        help="Solve the selected tasks again; their earlier submissions are renamed first and kept.")
    parser.add_argument("--skip-pull", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="docker setup + task body only")
    parser.add_argument("--eval", action="store_true", help="run official programbench eval/info after all instances")
    parser.add_argument("--no-eval", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-dirty-seed",
        action="store_true",
        help="record and proceed with an unclean/unidentifiable seed checkout instead of refusing",
    )
    args = parser.parse_args()
    if args.dry_run and args.redo_existing:
        parser.error("--dry-run and --redo-existing cannot be combined")
    if args.no_eval:
        args.eval = False

    _ensure_docker_host()
    repo_dir = pathlib.Path(args.repo_dir).expanduser().resolve(strict=False)
    settings_path = pathlib.Path(args.settings_path).expanduser() if args.settings_path else default_settings_path()
    out_root = assert_outside_repo(run_root("programbench", args.run_id), repo_dir)
    if args.dry_run:
        # A preview owns its workspace and ledger. It cannot claim a real run's configuration
        # or reattach to its checkpoints when the operator reuses the same --run-id.
        out_root = out_root / timestamp_run_id("dry_run")
    protected_paths = args.protected_path or default_protected_backend_paths()

    # The DECLARED selector, which is pure argv, is what admission can honestly record: the
    # RESOLVED ids require loading the ProgramBench dataset, and that load (plus the model-slot
    # preflight's settings read) can fail on the state of the world — a failure that used to
    # take the process down before any manifest existed, leaving the run invisible rather than
    # merely footprint-free. Both moved behind admission; `requested_task_ids` is amended with
    # the resolved ids there, and the selector below records what was ASKED FOR either way.
    selector = {
        "difficulty": str(args.difficulty or ""),
        "filter_spec": str(args.filter_spec or ""),
        "slice_spec": str(args.slice_spec or ""),
        "instance_id": str(args.instance_id or ""),
        "shuffle": bool(args.shuffle),
    }
    declared_ids = [str(args.instance_id)] if args.instance_id else []
    manifest_path = out_root / "run_manifest.json"
    latest_manifest = manifest_path
    if latest_manifest.is_symlink():
        parser.error("run_manifest.json cannot be a symbolic link")
    if latest_manifest.exists():
        # The folder was used before. run_manifest.json stays the record of the last launch that was
        # let in; this one keeps its own file until it has shown that it continues the same run.
        manifest_path = out_root / f"{timestamp_run_id('run_manifest')}.json"
    ledger_path = out_root / "result_index.jsonl"
    # ADMISSION, before the first instance burns anything: the seed-provenance gate (built into
    # the manifest) plus the runtime identity of the server we are about to submit to. Until
    # v6.75.0 this manifest was written at the very END of the run — after every instance and
    # the official eval — so the gate physically could not stop an unreproducible run.
    # `admit_benchmark_run` persists the complete gate/refusal payload BEFORE enforcement raises.
    manifest = admit_benchmark_run(
        manifest_path,
        benchmark="programbench",
        run_root=out_root,
        repo_dir=repo_dir,
        requested_task_ids=declared_ids,
        require_clean=not args.allow_dirty_seed,
        argv=sys.argv,
        output_paths={
            "run_root": str(out_root),
            "ledger": str(ledger_path),
            "manifest": str(manifest_path),
        },
        dataset="programbench",
        harness={
            "ouroboros_url": str(args.ouroboros_url),
            "difficulty": str(args.difficulty or ""),
            "dry_run": bool(args.dry_run),
            "solve_model": str(args.solve_model or ""),
            "selector": selector,
            "model_slots_normalized": {"pending": "preflight_runs_after_admission"},
        },
        official_command=programbench_command_for_manifest(out_root, eval_requested=bool(args.eval)),
        isolated_data_root="",
        settings_path=settings_path,
        extra={
            "launch_id": timestamp_run_id("launch"),
            "eval_requested": bool(args.eval),
            "official_eval_status": "not_run",
            "protected_paths": protected_paths,
            "shuffle": bool(args.shuffle),
            "shuffle_seed": 42 if args.shuffle else None,
            "instance_order": str(out_root / "instance_order.json"),
            "runtime_attestation": {"pending": "not_attested_yet"},
        },
    )

    # TARGET PREFLIGHT, after durable admission but before the long-lived finalization seam. A
    # successful bind is checkpointed below before discovery or the first paid task. Keeping the
    # checkpoint OUTSIDE an active finalizer preserves invariant C: no pre-merge terminal record
    # can be published while that seam owns the manifest path.
    try:
        model_slots = preflight_model_slots(settings_path, solve_model=str(args.solve_model or ""))
    except SystemExit as exc:
        with finalize_run_manifest(manifest_path, manifest, outcome="refused", exit_code=2) as final:
            final["refusal"] = {"stage": "model_slot_preflight", "reason": "declared_profile_unusable",
                                "exit_code": 2}
        print(f"[pb-e2e] FATAL: {exc}", file=sys.stderr)
        return 2
    except BaseException:
        with finalize_run_manifest(manifest_path, manifest, outcome="completed"):
            raise
    manifest["harness"]["model_slots_normalized"] = model_slots
    measured_model = str(args.solve_model or model_slots.get("OUROBOROS_MODEL") or "").strip()
    # The local settings declaration is not proof of what an already-running target
    # server will execute. Fetch its effective settings, bind the top-level manifest
    # projection to THAT actor, and refuse any mismatch before dataset work/tasks.
    try:
        target_settings = ouroboros_api_request(
            str(args.ouroboros_url), "GET", "/api/settings", timeout=30
        )
        target_actor = runtime_actor_snapshot(
            target_settings,
            expected_model=measured_model,
            review_delivery=CLEANROOM_REVIEW_DELIVERY,
        )
    except Exception as exc:
        manifest["available_subagents"] = {}
        manifest["harness"]["target_runtime_actor"] = {
            "error": f"{type(exc).__name__}: {exc}"
        }
        with finalize_run_manifest(
            manifest_path, manifest, outcome="refused", exit_code=2
        ) as final:
            final["refusal"] = {
                "stage": "target_actor_preflight",
                "reason": "target_settings_unavailable",
                "exit_code": 2,
            }
        print(f"[pb-e2e] FATAL: target actor preflight failed: {exc}", file=sys.stderr)
        return 2
    except BaseException:
        with finalize_run_manifest(manifest_path, manifest, outcome="completed"):
            raise
    manifest["available_subagents"] = target_actor["available_subagents"]
    manifest["harness"]["target_runtime_actor"] = target_actor
    if target_actor["mismatches"]:
        with finalize_run_manifest(
            manifest_path, manifest, outcome="refused", exit_code=2
        ) as final:
            final["refusal"] = {
                "stage": "target_actor_preflight",
                "reason": "target_actor_mismatch",
                "exit_code": 2,
                "mismatches": list(target_actor["mismatches"]),
            }
        print(
            "[pb-e2e] FATAL: target runtime does not match the declared measured actor: "
            + "; ".join(target_actor["mismatches"]),
            file=sys.stderr,
        )
        return 2

    # Check the observed settings, running mode and remaining web routes before discovery.
    # The public observation and the private values used for resume come from this same read.
    raw: dict[str, Any] = {}
    seen = manifest["extra"]["server_observation"] = served_profile(
        str(args.ouroboros_url), settings_path,
        pathlib.Path(args.server_data_root).expanduser() if args.server_data_root else None, raw=raw)
    if seen["refuse"]:
        with finalize_run_manifest(manifest_path, manifest, outcome="refused", exit_code=2) as final:
            final["refusal"] = {"stage": "server_observation", "reason": "served_settings_mismatch",
                                "exit_code": 2, "refuse": list(seen["refuse"])}
        print("[pb-e2e] FATAL: the server does not serve the declared profile: " + ", ".join(seen["refuse"]),
              file=sys.stderr)
        return 2

    # Keep the binding durable before discovery, still in this launch's own file. Selection
    # and attestation may both refuse a resume, leaving the last accepted launch intact.
    write_json(manifest_path, manifest)
    try:
        instances = _load_instances(**selector)
        selected_ids = [str(item["instance_id"]) for item in instances]
    except BaseException:
        with finalize_run_manifest(manifest_path, manifest, outcome="completed"):
            raise
    if not selected_ids:
        with finalize_run_manifest(manifest_path, manifest, outcome="refused", exit_code=1) as final:
            final["refusal"] = {"stage": "instance_selection", "exit_code": 1, "reason": "no_instances_matched"}
            raise SystemExit("no ProgramBench instances matched the selection")
    manifest["requested_task_ids"] = selected_ids
    manifest["requested_count"] = len(selected_ids)
    if args.dry_run:
        manifest["extra"]["runtime_attestation"] = {"skipped": "dry_run"}
    else:
        try:
            manifest["extra"]["runtime_attestation"] = runtime_attestation(str(args.ouroboros_url), repo_dir)
        except Exception as exc:
            with finalize_run_manifest(manifest_path, manifest, outcome="refused", exit_code=3) as final:
                refused = getattr(exc, "attestation", None)
                if isinstance(refused, dict):
                    manifest["extra"]["runtime_attestation"] = refused
                final["refusal"] = {
                    "stage": "runtime_attestation", "exit_code": 3,
                    "reason": str((refused or {}).get("reason") or "") or "runtime_attestation_failed",
                }
            print(f"[pb-e2e] FATAL: {exc}", file=sys.stderr)
            return 3
        except BaseException:
            with finalize_run_manifest(manifest_path, manifest, outcome="completed"):
                raise

    # Whose results lie in this folder is settled before anything is added to them.
    try:
        configuration = _run_configuration(
            manifest, solve_model=measured_model, timeout_sec=float(args.timeout_sec), raw=raw,
            cleanroom=cleanroom_conditions(protected_paths=protected_paths, cpus=args.cpus, memory=args.memory))
        submissions = _claim_run_folder(out_root, configuration, selected_ids)
    except run_records.ResultsFromAnotherRun as another:
        with finalize_run_manifest(manifest_path, manifest, outcome="refused", exit_code=2) as final:
            final["refusal"] = {**another.refusal, "exit_code": 2}
        print(f"[pb-e2e] FATAL: the results in this folder were made another way: {another}. "
              "They were not changed; choose a new --run-id.", file=sys.stderr)
        return 2
    cfg = InstanceRunConfig(
        out_root=out_root, ouroboros_url=str(args.ouroboros_url), timeout_sec=float(args.timeout_sec),
        cpus=str(args.cpus), memory=str(args.memory), protected_paths=protected_paths,
        dry_run=bool(args.dry_run), skip_pull=bool(args.skip_pull), redo_existing=bool(args.redo_existing),
        measured_model=measured_model,
    )
    try:
        if cfg.redo_existing or (out_root / REDO_PENDING).exists():
            # Record which selection is about to displace earlier answers before any move.
            write_json(manifest_path, manifest)
        _prepare_redo(selected_ids, cfg)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"[pb-e2e] STOP: redo preparation incomplete: {exc}", file=sys.stderr)
        with finalize_run_manifest(manifest_path, manifest, outcome="refused", exit_code=2) as final:
            final["refusal"] = {"stage": "redo_preparation", "reason": "redo_incomplete", "exit_code": 2}
        return 2
    except BaseException:
        with finalize_run_manifest(manifest_path, manifest, outcome="completed"):
            raise
    if manifest_path != latest_manifest:
        # Stage the full selection, then keep the previous bytes under a separate
        # name before atomically promoting the admission to run_manifest.json.
        archive = out_root / f"{timestamp_run_id('run_manifest')}.json"
        if latest_manifest.is_symlink() or not latest_manifest.is_file():
            raise OSError("expected a regular run_manifest.json")
        with open(latest_manifest, "rb", opener=lambda path, flags: os.open(
                path, flags | getattr(os, "O_NOFOLLOW", 0))) as previous:
            write_owner_only_bytes(archive, previous.read())
        try:
            manifest["output_paths"]["manifest"] = str(latest_manifest)
            write_json(manifest_path, manifest)
            os.replace(manifest_path, latest_manifest)
        except OSError:
            if manifest_path.exists():
                archive.unlink()
                manifest["output_paths"]["manifest"] = str(manifest_path)
                write_json(manifest_path, manifest)
            raise
        manifest_path = latest_manifest

    with finalize_run_manifest(manifest_path, manifest, outcome="completed") as final:
        final.checkpoint("selection")
        write_json(out_root / "instance_order.json", {
            "count": len(selected_ids), "shuffle": bool(args.shuffle),
            "shuffle_seed": 42 if args.shuffle else None, "instance_ids": selected_ids,
        })
        skipped_rows: list[dict[str, Any]] = []
        if not args.redo_existing:
            # Resume narrows the WORK, never the ledger denominator: instances with a
            # prior submission are recorded as explicit skipped rows, not dropped.
            pending = []
            for instance in instances:
                submission = submissions[str(instance["instance_id"])]
                if submission.is_file() and submission.stat().st_size > 0:
                    skipped_rows.append(task_result_row(
                        benchmark="programbench",
                        instance_id=str(instance["instance_id"]),
                        status="skipped",
                        reason_code="skipped_existing_submission",
                        prediction_written=True,
                        official_eval_status="not_run",
                        output_paths={"submission": str(submission)},
                    ))
                    continue
                pending.append(instance)
            instances = pending

        rows: list[dict[str, Any]] = []

        def record(row: dict[str, Any]) -> None:
            # A redo may stop before emitting a row for every previously completed task.
            row["details"]["launch_id"] = manifest["extra"]["launch_id"]
            rows.append(row)
            append_result_index(safe_join_under(out_root, str(row["instance_id"])), row)
            append_result_index(out_root, row)

        for row in skipped_rows:
            record(row)
        for instance in instances:
            record(_process_instance(instance, cfg))

        eval_result = None
        official_eval_status = "not_run"
        if args.eval and not args.dry_run:
            try:
                eval_result = run_official_eval(out_root, selected_ids)
                manifest["official_command"] = eval_result["eval"]["cmd"]
                manifest["extra"]["evaluation_coverage"] = eval_result["coverage"]
                # returncode != 0 = the eval RAN and reported test failures (a valid
                # partial-pass benchmark result, not a run error).
                official_eval_status = "completed" if eval_result.get("eval", {}).get("returncode") == 0 else "failed"
            except Exception as exc:
                # The eval could not RUN at all (harness/infra error) — distinct from a
                # ran-but-some-tests-failed result; this is a run error (r2 fable #3).
                official_eval_status = "error"
                write_json(
                    out_root / "programbench_eval_result.json",
                    {"error": str(exc), "traceback": traceback.format_exc()},
                )

        manifest["extra"].update(
            {
                "official_eval_status": official_eval_status,
                "completed_count": sum(1 for row in rows if row.get("status") == "completed"),
                "failed_count": sum(1 for row in rows if not _row_successful(row)),
            }
        )
        print(out_root)
        rows_ok = all(_row_successful(row) for row in rows)
        # A REQUESTED official eval that could NOT run (harness error) is a run failure
        # even when every solve completed — otherwise `run_...e2e --eval && ...` reads a
        # broken eval as success. A "failed" eval that merely reported test failures is
        # a valid partial-pass result and does NOT fail the run (r2 fable #3).
        eval_errored = bool(args.eval) and not args.dry_run and official_eval_status == "error"
        code = 0 if (rows_ok and not eval_errored) else 1
        if code:
            # A typed terminal outcome, not a bare exit code: the two reasons a completed run
            # still fails are distinguishable in its own record.
            final["outcome"] = "official_eval_error" if eval_errored else "instances_failed"
        final["exit_code"] = code
        return code


if __name__ == "__main__":
    raise SystemExit(main())
