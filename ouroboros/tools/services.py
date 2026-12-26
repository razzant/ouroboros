"""Task-scoped long-running service manager.

``service_execution_facts`` is the only source of the sleep ``services`` selector:
the real Popen return code for host and local-executor services; a Docker service
reports no return code (its in-container leader observation is not the service's)
and an inconclusive probe reads ``unknown``. The park loop polls it about every
second as host work, never a model round.
"""

from __future__ import annotations

import json
import pathlib
import re
import stat
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple

from ouroboros.owner_pause import OwnerPauseRefused
from ouroboros.tools.tool_result import launch_refusal_result
from ouroboros.artifacts import persist_exact_text_source
from ouroboros.observability import read_blob_ref, redact_projection, write_blob
from ouroboros.secret_masking import redact_known_values
from ouroboros.platform_layer import (
    bootstrap_process_path,
    end_held_now,
    kill_process_group_id,
    process_group_id,
    request_process_tree_kill,
)
from ouroboros.process_interpreters import (
    active_node_resolution,
    apply_env_path_prepend,
    interpreter_path_overlay,
)
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.config import load_settings, selection_settings
from ouroboros.tools.tool_result import (
    ToolResult,
    _publish_tool_result,
    safety_refusal,
)
from ouroboros.tool_access import (
    ResolvedResourceBinding,
    active_tool_profile,
    build_resolved_resource_binding,
    canonical_data_root,
    shell_cwd_block_message,
)
from ouroboros.tool_access_roots import refuse_unusable_launch_folder
from ouroboros.launch_custody import (
    _ordinary,
    local_service_log_stamp as _log_stamp,
    open_local_service_log,
    service_log_directory as _directory,
    service_log_origin,
)
from ouroboros.utils import append_jsonl, file_identity, json_dumps_utf8, utc_now_iso
from ouroboros.process_census import launch_id
from ouroboros.tools.service_stop import output_facts, publish_stop
from ouroboros.tools.kept_service_outputs import (
    KEPT_DECLARATION, KEPT_DIRECTORY, consume_own_declaration, declare_kept, executor_launch, retire_kept_declaration,
    retire_kept_declarations,
)
from ouroboros.workspace_admission import package_git_env
from ouroboros.workspace_executor import executor_ref_from_ctx
from ouroboros.workspace_executor import overlay_env, resolve_process_env, service_env
from ouroboros.workspace_executor import kill_all_services as executor_kill_all_services
from ouroboros.workspace_executor import _read_local_service_marker
from ouroboros.workspace_executor import service_execution_facts as executor_service_execution_facts
from ouroboros.workspace_executor import service_logs as executor_service_logs
from ouroboros.workspace_executor import service_status as executor_service_status
from ouroboros.workspace_executor import start_service as executor_start_service
from ouroboros.workspace_executor import stop_service as executor_stop_service
from ouroboros.workspace_executor import stop_task_services as executor_stop_task_services


@dataclass
class ServiceRecord:
    name: str
    service_id: str
    task_id: str
    cmd: List[str]
    cwd: str
    log_path: pathlib.Path
    proc: subprocess.Popen
    pgid: int = 0
    started_at: float = field(default_factory=time.time)
    readiness: Dict[str, Any] = field(default_factory=dict)
    ready: bool = False
    ready_observed_at: str = ""
    readiness_log_offset: int = 0
    readiness_log_carry: bytes = b""
    readiness_log_identity: tuple[int, int] | None = None
    outputs: List[str] = field(default_factory=list)
    cwd_root: str = ""
    cwd_base: str = ""
    cwd_source: str = ""
    skill_name: str = ""
    before_outputs: Dict[str, tuple[bool, int, str]] = field(default_factory=dict)
    keep_alive: bool = False
    env: Dict[str, str] = field(default_factory=dict, repr=False)
    secret_values: tuple[str, ...] = field(default=(), repr=False)
    leader_birth: str = ""  # measured: its task group row's, else read by the stop while the Popen holds the pid
    scope_marker: str = ""  # this launch's own scope marker: its stop's reach, never a task's
    drive_root: str = ""
    # An unconfirmed stop keeps this record: its typed facts and the identities still owed.
    known_members: List[Dict[str, Any]] = field(default_factory=list)
    cleanup: Dict[str, Any] = field(default_factory=dict)
    finalizing: bool = False  # a confirmed stop won this object: it holds the name until its log and outputs are done


_LOCK = threading.Lock()
_panic_requested = False
_SERVICES: Dict[str, ServiceRecord] = {}
_SERVICE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_MAX_SERVICE_LOG_BLOB_BYTES = 5_000_000
_MAX_SERVICE_LOG_TAIL_CHARS = 80_000


from ouroboros.workspace_executor import service_key as _service_key


def task_service_teardown(ctx: ToolContext) -> str:
    """Task-level service teardown policy: ``stop`` (default) or ``keep``.

    ``keep`` means services started by this task survive task finalization so
    an external party (benchmark verifier, the owner's own shell) can still
    reach them. They remain custody-ledgered and die with the server session.
    """
    meta = getattr(ctx, "task_metadata", None)
    if isinstance(meta, dict) and str(meta.get("service_teardown") or "").strip().lower() == "keep":
        return "keep"
    return "stop"


def _service_output_binding(
    ctx: ToolContext,
    *,
    cwd_root: str,
    cwd_base: str,
    cwd: str,
    cwd_source: str,
    skill_name: str,
) -> ResolvedResourceBinding | None:
    """Rehydrate the exact stored target identity without resolving it again."""

    if not str(cwd_base or "").strip() or not str(cwd or "").strip():
        return None
    return ResolvedResourceBinding(
        profile=active_tool_profile(ctx),
        root=str(cwd_root or "active_workspace"),
        operation="service",
        base_path=pathlib.Path(cwd_base).resolve(strict=False),
        target_path=pathlib.Path(cwd).resolve(strict=False),
        source=str(cwd_source or cwd_root or "active_workspace"),
        skill_name=str(skill_name or ""),
        state_drive_root=canonical_data_root(ctx),
    )


def _baseline_gap_note(outputs, before_outputs) -> str:
    """The start baseline holds every admitted output, absent ones included; none at all
    means it could not be taken (disclosed at start), so the stop result says so too."""
    if not outputs or before_outputs:
        return ""
    return "\n- output baseline was unavailable at start: a registered output may predate this service"


def _working_tree_changes(cwd: str) -> set[str]:
    """What Git lists as changed at stop, the fact run_command uses to accept a generated repo output."""
    from ouroboros.tools.shell import _resolve_git_root, _status_snapshot

    _status_snapshot(_resolve_git_root(pathlib.Path(cwd)), listed := set())  # an unread file or no list proves nothing
    return listed


def _executor_can_run_cwd(ctx: ToolContext, workdir: pathlib.Path) -> bool:
    # Keep the service keyword spelling while sharing shell's reachability rule.
    from ouroboros.tools.shell_process import _executor_can_run_cwd as reachable

    return reachable(ctx, workdir)


def _tail(path: pathlib.Path, chars: int) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    limit = max(0, int(chars))
    with path.open("rb") as fh:
        fh.seek(max(0, size - limit))
        data = fh.read(limit)
    return data.decode("utf-8", errors="replace")


def _sanitize_service_name(name: str) -> tuple[str, str]:
    service_name = str(name or "service").strip() or "service"
    if not _SERVICE_NAME_RE.fullmatch(service_name):
        return "", "⚠️ TOOL_ARG_ERROR (start_service): name must match [A-Za-z0-9_.-]{1,80}."
    return service_name, ""


def _readiness_timeout(readiness: Dict[str, Any] | None) -> tuple[float, str]:
    raw = (readiness or {}).get("timeout_sec", 5)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0, "⚠️ TOOL_ARG_ERROR (start_service): readiness.timeout_sec must be numeric."
    if value < 0:
        return 0.0, "⚠️ TOOL_ARG_ERROR (start_service): readiness.timeout_sec must be non-negative."
    return min(value, 25.0), ""


def _service_env() -> Dict[str, str]:
    return service_env()


def _service_diagnostic(record: ServiceRecord, value: Any) -> Any:
    return redact_projection(redact_known_values(value, getattr(record, "secret_values", ()))).value


def _request_stop(record: ServiceRecord) -> None:
    """Emergency Stop's settle step: one native kill of the recorded group, no table read and no wait. A held handle
    answers for that group's number; one given up may be another program's. A Windows tree this does not see end stays
    owed to the next stop (``windows_tree_owed``)."""
    if "_ouroboros_group_held" in vars(record.proc):
        request_process_tree_kill(record.proc)
    elif record.pgid:
        kill_process_group_id(record.pgid)
    else:
        end_held_now(record.proc)


def _stop_host_record(record: ServiceRecord, *, graceful: bool = True,
                      ended: Dict[str, Any] | None = None) -> tuple[Dict[str, Any] | None, bool]:
    """Stop one host service record: ``(payload, confirmed)``, ``(None, False)`` when another stop retired it.

    The reach is the launch's own identity (``process_scope.end_held_processes``): its group, its
    descendants and every process that kept its launch marker. That pass reconciles with the launch's
    custody: only its confirmed answer lets the caller finalize the record's log and outputs, and it
    then frees the name (``_release_name``), since a new start reuses that log path; of stops that
    overlap, the first to confirm this object does that, and a late one touches nothing. An unconfirmed
    one keeps the record, its log and its output inputs, with the identities still owed for the next
    attempt (also on the launch's ledger row, the custody a later generation reads), and reports the
    leader's exit facts beside ``process_cleanup``. ``ended``: that answer from a combined pass."""
    from ouroboros.process_scope import end_held_processes, held_item

    with _LOCK:
        if _SERVICES.get(record.service_id) is not record or record.finalizing:
            return None, False
    answer = ended or end_held_processes([held_item(record, record.proc)], graceful=graceful)[record.service_id]
    facts, record.leader_birth, known = answer["facts"], answer["birth"], answer["known"]
    payload = _status_payload(record)
    payload["process_cleanup"] = facts
    if facts.get("exit_confirmed") and payload["state"] == "exited":
        with _LOCK:
            if _SERVICES.get(record.service_id) is not record or record.finalizing:
                return None, False  # a parallel stop won it first: that one finalizes its log and outputs
            record.finalizing = True
        record.known_members, record.cleanup = [], {}
        return payload, True
    record.known_members, record.cleanup = known, facts
    payload.update(stop_failed=True, cleanup_dispatched=False, stop_error=_stop_error(facts, payload))
    return payload, False


def _release_name(record: ServiceRecord) -> None:
    """The winning stop finalized this object: its name is free for a new start."""
    with _LOCK:
        if _SERVICES.get(record.service_id) is record:
            _SERVICES.pop(record.service_id)


def _stop_error(facts: Dict[str, Any], payload: Dict[str, Any]) -> str:
    if facts.get("census_failed"):
        return "the process table could not be read: no member of this service is confirmed ended"
    if facts.get("custody") == "owed":
        return "another stop of this launch still owes processes; its record and live log are kept until that is resolved"
    if facts.get("custody") == "unavailable":
        return "its custody could not be read or written: its record and live log are kept, nothing is claimed ended"
    parts = [f"{len(facts[key])} {label}" for key, label in (("survivors", "still alive"), ("unverified", "unverified"))
             if facts.get(key)]
    if payload.get("state") != "exited":
        parts.insert(0, "its leader is still running")
    return "service processes are not confirmed ended: " + (", ".join(parts) or "no exit was observed")


def _finalize_service_log_for_drive(
    drive_root: pathlib.Path, record: ServiceRecord, *, log_path: pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Capture a service log's tail and full blob, then delete the live log.

    Secrets known to ``record`` are masked in both. The live log is deleted only
    once its blob is stored (or it is already gone); an oversized log
    (``full_log_omitted``) or a failed capture (``errors``) leaves it in place and
    reports ``retained_live_log_path``. The executor stop path calls this before it
    forgets the record's secret values, and only after termination is confirmed; an
    unconfirmed stop keeps the record for a later cleanup.
    """
    result: Dict[str, Any] = {"deleted_live_log": False, "full_log_ref": {}, "tail": "", "errors": []}
    target = log_path if log_path is not None else getattr(record, "log_path", None)
    if target is None:
        result["errors"].append("capture: ValueError")
        return result
    log_path = pathlib.Path(target)
    missing = False
    mtime: float | None = None
    try:
        try:
            st = log_path.stat()
            size, mtime = st.st_size, st.st_mtime
        except FileNotFoundError:
            missing, size = True, 0
        if not missing:
            tail = _service_diagnostic(record, _tail(log_path, _MAX_SERVICE_LOG_TAIL_CHARS))
            if size <= _MAX_SERVICE_LOG_BLOB_BYTES:
                masked = _service_diagnostic(record, log_path.read_text(encoding="utf-8", errors="replace"))
                result["tail"] = tail
                result["full_log_ref"] = write_blob(pathlib.Path(drive_root), masked, kind="txt")
            else:
                result["tail"] = tail
                result["full_log_omitted"] = f"log exceeds {_MAX_SERVICE_LOG_BLOB_BYTES} byte blob cap"
    except Exception as exc:
        result["errors"].append(f"capture: {type(exc).__name__}")
    should_delete = bool((result.get("full_log_ref") or {}).get("sha256")) or missing
    if should_delete:
        try:
            log_path.unlink(missing_ok=True)
            result["deleted_live_log"] = True
            parent = log_path.parent
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
        except Exception as exc:
            result["errors"].append(f"delete: {type(exc).__name__}")
    if not result["deleted_live_log"] and not missing:
        result["retained_live_log_path"] = str(log_path)
        try:
            from ouroboros.maintenance_retirement import artifact_changed

            artifact_changed(drive_root, timestamp=mtime)
        except Exception:
            pass
    return result


def _without_log_tail(finalization: Dict[str, Any]) -> Dict[str, Any]:
    """The compact log shape: the display tail becomes its ``tail_chars`` size."""
    compact = dict(finalization)
    tail = compact.pop("tail", "")
    if tail:
        compact["tail_chars"] = len(str(tail))
    return compact


def retained_log_display(service: Dict[str, Any], *, drive_root: Any = None, task_id: str = "") -> Dict[str, Any]:
    """A service row whose tail gives way to a readable copy of its complete masked log.

    ``full_log_ref`` is gzip, which ``read_file`` does not open, so the verified
    blob text also becomes this task's exact text source (``source_ref``). Only
    then does the tail become ``tail_chars``. Without a readable source (no blob,
    ``full_log_omitted``, capture ``errors``, no task store) the tail stays; an
    unreadable blob keeps its digest marked ``unavailable``, with no path a review
    closure would have to fetch. A blob that cannot be located now keeps the row as
    it is, address included. Errors, gaps and sizes are never dropped.
    """
    from ouroboros.evidence_packs import EvidenceUnavailable

    finalization = service.get("log_finalization")
    ref = finalization.get("full_log_ref") if isinstance(finalization, dict) else None
    if not (drive_root and task_id and isinstance(ref, dict) and ref.get("sha256")):
        return service
    try:
        text = read_blob_ref(pathlib.Path(drive_root), ref, expected_kind="txt", task_id=task_id)
    except EvidenceUnavailable:
        return service
    except Exception as exc:
        unavailable = {key: ref[key] for key in ("kind", "sha256", "size", "encoding") if key in ref}
        return {**service, "log_finalization": {**finalization, "full_log_ref": {
            **unavailable, "availability": "unavailable", "reason": type(exc).__name__}}}
    _exact, source, failure = persist_exact_text_source(
        drive_root, task_id, source_id=f"service-log-{ref['sha256'][:16]}", text=text)
    if failure:
        return service
    return {**service, "log_finalization": {**_without_log_tail(finalization), "source_ref": source}}


def _log_paths(folder: pathlib.Path):
    # Unlike glob, a failed listing is not evidence that there is nothing to keep.
    return (path for path in folder.iterdir() if path.name.lower().endswith(".log"))


def _preserve_service_log(owner, path, stamp, *, event_type) -> tuple[pathlib.Path, tuple]:
    """Copy a closed log whole and verify its placement; never unlink a source here.

    The raw bytes cannot be masked after recovery. This private placement is not a history blob or a result ref.
    """
    from ouroboros.artifacts import copy_artifact_file, stream_artifact_file
    from ouroboros.observability import _observability_root
    from ouroboros.task_custody import fence_publication

    if _log_stamp(path) != stamp:
        raise OSError("live service log changed before transfer")
    measured = stream_artifact_file(path)
    fence_publication()
    _directory(owner / "observability")
    copy = _observability_root(owner) / "service_logs" / f"{measured['sha256']}.log"
    if not _directory(copy.parent):
        copy.parent.mkdir(mode=0o700, exist_ok=True)
    try:
        copied = _log_stamp(copy)
    except FileNotFoundError:
        copy_artifact_file(path, copy, expected=measured, mode=0o600)
        copied = _log_stamp(copy)
    stream_artifact_file(copy, expected=measured)
    if _log_stamp(copy) != copied or _log_stamp(path) != stamp:
        raise OSError("service log source or copy changed during transfer")
    fence_publication()
    name, launch_id = service_log_origin(path)
    if not append_jsonl(owner / "logs" / "events.jsonl", {
        "ts": utc_now_iso(), "type": event_type, "task_id": path.parent.name,
        "name": name, "launch_id": launch_id, "private_log": measured,
    }, ensure_record_boundary=True, require_lock=True, record_integrity=True):
        raise OSError("service log transfer receipt could not be confirmed")
    return copy, copied


def _archive_stale_service_log(owner, path, stamp, report, *, event_type="service_log_pruned") -> None:
    """The explicit archive and age prune still remove their own verified sources."""
    from ouroboros.task_custody import fence_publication

    try:
        _preserve_service_log(owner, path, stamp, event_type=event_type)
        report["archived_files"] += 1
        fence_publication()
        if _log_stamp(path) != stamp:
            raise OSError("live service log changed before unlink")
        path.unlink()
        report["deleted_files"] += 1
    except Exception as exc:
        report["retained_files"] += 1
        report["errors"].append(f"{path}: {type(exc).__name__}")


def _drive_service_logs(drive, occupants) -> dict:
    root = drive / "services"
    logs = {}
    if _directory(root):
        for folder in root.iterdir():
            if folder.name not in occupants or not _directory(folder):
                raise OSError("service log's drive occupant is not established")
            logs.update((path, _log_stamp(path)) for path in _log_paths(folder))
    return logs


def _service_writers(owner, drive, tasks) -> bool:
    from ouroboros.body_candidate import live_lineage_processes
    from ouroboros.launch_custody import unsettled_rows

    return any(live_lineage_processes(owner, task_id) for task_id in tasks) or bool(
        tasks and drive != owner and unsettled_rows(drive, tasks))


def preserve_drive_service_logs(owner, drive, occupants) -> tuple[dict, dict] | None:
    """Phase A: verify closed sources and their private copies without removing either.

    Canonical process custody may lag a launch registered only in this drive's ledger.
    An unreadable store, live writer or unknown log owner supplies no proof.
    """
    try:
        logs = _drive_service_logs(drive, occupants)
        if _service_writers(owner, drive, {path.parent.name for path in logs}):
            return None
        return logs, dict(_preserve_service_log(owner, path, stamp, event_type="service_log_preserved")
                          for path, stamp in logs.items())
    except (OSError, ValueError):
        return None


def drive_service_logs_current(drive, occupants, proof) -> bool:
    """Phase B: protection against changed sources/copies; no hashing under the queue guard."""
    logs, copies = proof
    try:
        return _drive_service_logs(drive, occupants) == logs and all(
            _directory(path.parent) and _log_stamp(path) == stamp for path, stamp in copies.items())
    except OSError:
        return False


def archive_task_service_logs(
    drive_root: pathlib.Path,
    task_id: str,
    task: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Archive and remove a terminal task's closed logs; drive settlement uses the copy-only seam instead."""

    task_text = str(task_id or "").strip()
    if isinstance(task, dict):
        roots = list(dict.fromkeys(pathlib.Path(candidate).resolve(strict=False) for candidate in (
            drive_root, task.get("drive_root"), task.get("child_drive_root"), task.get("headless_child_drive_root"),
        ) if candidate))
        reports = [archive_task_service_logs(root, task_text) for root in roots]
        return {
            "task_id": task_text,
            "roots": [str(root) for root in roots],
            **{key: sum(report[key] for report in reports)
               for key in ("archived_files", "deleted_files", "deleted_dirs", "retained_files")},
            "errors": [err for report in reports for err in report["errors"]],
        }
    report = {
        "task_id": task_text,
        "archived_files": 0,
        "deleted_files": 0,
        "deleted_dirs": 0,
        "retained_files": 0,
        "errors": [],
    }
    if not task_text or pathlib.Path(task_text).name != task_text:
        report["errors"].append("invalid task_id")
        return report
    task_dir = pathlib.Path(drive_root) / "services" / task_text
    from ouroboros.task_custody import canonical_owner_root

    # A kept service outlives its task, and a killed worker's processes may not be settled yet: while anything of
    # this task may still write here, its live logs stay for retention (``prune_service_logs``), which has the proof.
    # That custody is the canonical root's, a child drive's too; it is read once a log is found.
    try:
        if not _directory(task_dir.parent) or not _directory(task_dir):
            return report
        owner = canonical_owner_root(drive_root)
        logs = {path: _log_stamp(path) for path in _log_paths(task_dir)}
        if logs and _service_writers(owner, pathlib.Path(drive_root), {task_text}):
            report["retained_files"] = len(logs)
            return report
        for child, stamp in logs.items():
            _archive_stale_service_log(owner, child, stamp, report, event_type="service_log_archived")
        if not any(task_dir.iterdir()):
            task_dir.rmdir()
            report["deleted_dirs"] += 1
    except Exception as exc:
        report["errors"].append(f"{task_dir}: {type(exc).__name__}")
    return report


def _refresh_ready(record: ServiceRecord) -> bool:
    with _LOCK:
        if record.proc.poll() is not None:
            record.ready = False
            return False
        if record.ready:
            return True
        readiness = record.readiness or {}
        contains = str(readiness.get("stdout_contains") or readiness.get("log_contains") or "").strip()
        if not contains:
            record.ready = True
            record.ready_observed_at = record.ready_observed_at or utc_now_iso()
            return True
        record.ready = _readiness_marker_observed(record, contains)
        if record.ready:
            record.ready_observed_at = record.ready_observed_at or utc_now_iso()
        return record.ready


def _readiness_marker_observed(record: ServiceRecord, marker: str) -> bool:
    """Scan only unseen service-log bytes without turning the display tail into truth."""

    return _read_local_service_marker(record, record.log_path, marker)


def _refused_before_start(ctx: ToolContext, refusal: str) -> str:
    """Producer fact: this start_service call refused during preparation, before
    any process, service record or executor submission existed. Errors after
    that point never carry it."""
    from ouroboros.tools.shell import _pre_spawn_refusal

    return _pre_spawn_refusal(ctx, refusal, tool="start_service")


def start_service_command_refusal(cmd: Any) -> ToolResult | None:
    """The one owner of the command shape ``start_service`` accepts: ``None`` when it is valid, else the typed
    pre-spawn refusal (no process, record or executor submission exists).

    Registry dispatch asks this on the original ``cmd`` of a launch it has not refused on admission, before
    interpreter resolution can stringify an element, and ``_start_service`` asks it again for direct callers. Only
    the program name must be non-blank: later arguments reach the child unchanged, an empty or whitespace-only
    one included (``redis-server --save ""``)."""
    if not isinstance(cmd, list) or not cmd or not all(isinstance(part, str) for part in cmd):
        text = "⚠️ TOOL_ARG_ERROR (start_service): cmd must be a non-empty array of strings."
    elif not cmd[0].strip():
        text = "⚠️ TOOL_ARG_ERROR (start_service): cmd[0], the program to run, must not be blank."
    else:
        return None
    return ToolResult(status="error", code="TOOL_ARG_ERROR", text=text,
                      meta={"operation_outcome": "completed_no_effect"})


def _start_service(
    ctx: ToolContext,
    cmd: List[str],
    name: str = "service",
    cwd: str = "",
    readiness: Dict[str, Any] | None = None,
    outputs: List[str] | None = None,
    keep_alive: bool = False,
    env: Dict[str, str] | None = None,
    env_from_settings: Dict[str, str] | None = None,
    _resolved_binding: ResolvedResourceBinding | None = None,
) -> str:
    if refusal := start_service_command_refusal(cmd):
        return _publish_tool_result(ctx, refusal)
    proposed_env = dict(env or {})
    from ouroboros.tools.process_facts import settings_reference_refusal

    if (refusal := settings_reference_refusal(ctx, "start_service", {"env_from_settings": env_from_settings})) is not None:
        return _publish_tool_result(ctx, refusal)
    refs = dict(env_from_settings or {})
    try:
        env, secret_values = resolve_process_env(env, refs, settings=selection_settings(settings_reader=load_settings) if refs else None)
    except ValueError as exc:
        return _refused_before_start(ctx, f"⚠️ TOOL_ARG_ERROR (start_service): {exc}")
    service_name, name_error = _sanitize_service_name(name)
    if name_error:
        return _refused_before_start(ctx, name_error)
    readiness_timeout, readiness_error = _readiness_timeout(readiness)
    if readiness_error:
        return _refused_before_start(ctx, readiness_error)
    if _panic_requested:
        return _refused_before_start(ctx, "⚠️ SERVICE_START_ERROR: Emergency Stop has retired service admission")
    key = _service_key(ctx, service_name)
    with _LOCK:
        existing = _SERVICES.get(key)
        if existing and existing.proc.poll() is None:
            return _refused_before_start(ctx, f"⚠️ SERVICE_ALREADY_RUNNING: {service_name} pid={existing.proc.pid}")
    try:
        binding = _resolved_binding or build_resolved_resource_binding(
            ctx,
            operation="service",
            process_cwd=cwd,
        )
        workdir = pathlib.Path(binding.target_path)
        cwd_root = binding.root
    except Exception as exc:
        # One failure class, one message (v6.54.3 SSOT): the canonical cwd block
        # names every allowed root as label=path instead of a bare rootless
        # ValueError echo; the SHELL_CWD_BLOCKED status is a typed policy denial.
        return _refused_before_start(ctx, shell_cwd_block_message(ctx, cwd, operation="service", error=exc))
    if _resolved_binding is None:
        # Registry dispatch has already checked this exact prepared binding.
        # A direct handler caller uses the same Supervisor before the first
        # process effect, rather than a second black-box text detector.
        from ouroboros.safety import check_safety

        allowed, advice = check_safety("start_service", {
            "cmd": cmd, "cwd": str(workdir), "name": service_name,
            "env": proposed_env, "env_from_settings": refs,
        }, messages=getattr(ctx, "messages", None), ctx=ctx, resolved_binding=binding)
        if not allowed:
            return _publish_tool_result(ctx, ToolResult(
                *safety_refusal(advice), text=advice, meta={"operation_outcome": "completed_no_effect"},
            ))
        if advice:
            ctx.emit_progress_fn(advice)
    declared_outputs = [str(item) for item in (outputs or []) if str(item or "").strip()]
    from ouroboros.tools.shell_outputs import _declared_output_baseline, _declared_output_refusal, _prepare_declared_output_context

    if declared_outputs:  # Output preflight may inspect the selected cwd before the executor sees it.
        try:
            refuse_unusable_launch_folder(ctx, workdir)
        except (OSError, ValueError) as exc:
            return _refused_before_start(ctx, shell_cwd_block_message(ctx, cwd, operation="service", error=exc))
    # A known refusal stops the start; only a baseline that could not be taken lets it proceed, disclosed.
    output_context, output_error = _prepare_declared_output_context(ctx, declared_outputs, workdir)
    if output_error is not None:
        return _publish_tool_result(ctx, output_error)
    output_refusal = _declared_output_refusal(ctx, declared_outputs, workdir, cwd_root=cwd_root, binding=binding,
                                             output_context=output_context)
    if output_refusal:
        return _refused_before_start(ctx, output_refusal)
    before_outputs, baseline_problem = _declared_output_baseline(
        ctx, declared_outputs, workdir, cwd_root=cwd_root, binding=binding, output_context=output_context)
    if baseline_problem:
        before_outputs = {}  # whole or none: by an empty one the stop knows and says it (``_baseline_gap_note``)
    baseline_note = {"output_baseline_unavailable": baseline_problem} if baseline_problem else {}
    # Resolve the effective keep BEFORE choosing a backend: a task-level
    # service_teardown='keep' must reach the executor path too, else an
    # executor-backed service is recorded task-scoped and the custody reaper
    # kills it once the task ends — breaking the keep contract for a service a
    # verifier still needs (triad review r1, gpt-5.5 critical).
    keep_alive = bool(keep_alive) or task_service_teardown(ctx) == "keep"
    kept = dict(name=service_name, cwd=str(workdir), cwd_root=cwd_root, cwd_base=str(binding.base_path),
                cwd_source=binding.source, skill_name=binding.skill_name, outputs=declared_outputs,
                before_outputs=before_outputs) if keep_alive else None
    if existing is not None:
        # Retire the exited host record before a new process can append to its log with a
        # different environment (or switch to an executor backend); never start beside its
        # processes while their end is unconfirmed, nor over a log another stop is finalizing.
        retired = _stop_service_launch(ctx, service_name)
        if retired.payload is not None:
            publish_stop(ctx, retired.payload, confirmed=retired.outcome == STOP_CONFIRMED)
        owed = retired.outcome == STOP_UNCONFIRMED  # the stop's own answer about its processes, not its text
        with _LOCK:
            taken = _SERVICES.get(key) is not None
        if owed or taken:
            cause = ("processes of its previous start are not confirmed ended, so nothing new starts beside them; "
                     "stop_service retries their stop" if owed
                     else "another call still holds this name (a stop finishing its log and outputs, or a newer start)")
            # No new start proves nothing about signals the retire already sent.
            outcome = "unknown" if owed else "completed" if retired.outcome == STOP_CONFIRMED else "completed_no_effect"
            detail = json.dumps(retired.payload, ensure_ascii=False, indent=2) if retired.payload is not None else ""
            return _publish_tool_result(ctx, ToolResult(
                status="blocked", code="LEGACY_BLOCKED", meta={"process_not_started": True, "operation_outcome": outcome},
                text=f"⚠️ SERVICE_ALREADY_RUNNING: {service_name}: {cause}.\n\n{detail}"))
    from ouroboros import body_candidate

    if output_context is not None or _executor_can_run_cwd(ctx, workdir):
        try:
            payload = executor_start_service(
                ctx,
                name=service_name,
                cmd=[str(part) for part in cmd],
                host_cwd=workdir,
                cwd_root=cwd_root,
                cwd_base=str(binding.base_path),
                cwd_source=binding.source,
                skill_name=binding.skill_name,
                readiness={**readiness, "timeout_sec": readiness_timeout} if readiness else {},
                outputs=declared_outputs,
                before_outputs=before_outputs,
                keep_alive=keep_alive,
                env_overlay=interpreter_path_overlay(active_node_resolution(ctx)),
                env=env,
                secret_values=secret_values,
                output_context=output_context,
            )
            # A start answered by the launch already running starts nothing: that launch's declaration stands.
            declared = declare_kept(ctx, None if payload.get("note") == "already_running" else kept, executor_key=key)
            return json.dumps({**payload, **baseline_note, **declared}, ensure_ascii=False, indent=2)
        except OwnerPauseRefused as exc:
            return _publish_tool_result(ctx, launch_refusal_result(exc))
        except body_candidate.CandidateRefused:
            raise
        except Exception as exc:
            text = redact_known_values(f"⚠️ SERVICE_START_ERROR: executor backend failed: {type(exc).__name__}: {exc}", secret_values)
            if getattr(exc, "process_not_started", False) is True:
                return _publish_tool_result(ctx, ToolResult(status="error", code="LEGACY_TOOL_ERROR",
                    text=text, meta={"process_not_started": True,
                                     **({"previous_service_retired": True} if existing is not None else {})}))
            return text
    task_id = str(getattr(ctx, "task_id", "") or "manual")

    from ouroboros.owner_pause import _member_coordinates
    from ouroboros.process_scope import record_task_group, scoped_child_env, task_launch_target
    from ouroboros.tool_custody import invocation_binding

    # A task-scoped service belongs to the task (task marker, group recorded); a keep /
    # session service is handed to the installation and sheds every task marker.
    scope_root, _, scope_task = _member_coordinates(ctx)
    scope_target = None if keep_alive else task_launch_target(
        invocation_binding(), drive_root=scope_root, task_id=scope_task)
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX, SCOPE_VALUE, mint_marker

    scope_marker = mint_marker(LAUNCH_SCOPE_PREFIX)  # this launch's own, kept or not: its stop's reach
    published: List[ServiceRecord] = []

    def publish_process(proc):
        group = record_task_group(*scope_target, proc.pid) if scope_target is not None else None
        record = ServiceRecord(
            name=service_name,
            service_id=key,
            task_id=task_id,
            cmd=[str(part) for part in cmd],
            cwd=str(workdir),
            log_path=log_path,
            proc=proc,
            pgid=process_group_id(proc.pid),
            readiness=dict(readiness or {}),
            outputs=declared_outputs,
            cwd_root=cwd_root,
            cwd_base=str(binding.base_path),
            cwd_source=binding.source,
            skill_name=binding.skill_name,
            before_outputs=before_outputs,
            keep_alive=False,  # kept only once custody holds its launch (below, after spawn_supervised returns)
            env=env,
            secret_values=secret_values,
            drive_root=str(ctx.drive_root),
            leader_birth=str((group or {}).get("leader_birth") or ""),
            scope_marker=scope_marker,
        )
        published.append(record)
        with _LOCK:
            _SERVICES[key] = record
        if _panic_requested:
            raise RuntimeError(f"Emergency Stop during service spawn: {request_process_tree_kill(proc)}")

    # Inside the bound candidate a failure to isolate refuses the start on either backend
    # (the registry types CandidateRefused); it never falls back to the serving environment.
    candidate_env = body_candidate.process_environment(ctx, workdir)
    service_base_env = candidate_env if candidate_env is not None else package_git_env(workdir, _service_env())

    log_path, log_fh = open_local_service_log(pathlib.Path(ctx.drive_root), task_id, service_name, scope_marker,
                                              keep_alive=keep_alive)
    from ouroboros.maintenance_retirement import artifact_changed
    artifact_changed(ctx.drive_root)
    try:
        bootstrap_process_path()
        # Supervised spawn: the durable custody record means a SIGKILLed worker
        # can no longer orphan this service invisibly — the reaper finds it in
        # the ledger on the next server generation. keep_alive services use
        # session scope: they outlive their task on purpose, but a later server
        # generation still reaps them (no permanent orphans).
        from ouroboros.process_custody import spawn_supervised
        from ouroboros.tools.shell_process import contained_popen

        proc = spawn_supervised(
            [str(part) for part in cmd],
            drive_root=pathlib.Path(ctx.drive_root),
            purpose=f"service:{service_name}",
            scope="session" if keep_alive else "task",
            owner_task_id=task_id,
            on_spawn=publish_process,
            cwd=str(workdir),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            # The attested emergency bundled-node PATH prepend (post-gates
            # node resolver) applies on top of the allowlisted service env;
            # a healthy resolution leaves the env byte-identical.
            env={**scoped_child_env(
                overlay_env(apply_env_path_prepend(service_base_env, active_node_resolution(ctx)), env), scope_target),
                scope_marker: SCOPE_VALUE},
            scope_marker=scope_marker, contain=contained_popen,
        )
        log_fh.close()
    except OwnerPauseRefused as exc:
        log_fh.close()
        return _publish_tool_result(ctx, launch_refusal_result(exc))
    except Exception as exc:
        log_fh.close()
        return redact_known_values(f"⚠️ SERVICE_START_ERROR: {type(exc).__name__}: {exc}", secret_values)
    record = published[0]  # a stop during its registration may already have retired it
    record.keep_alive = keep_alive  # handed over: its ledger row and the installation's ownership set name it
    kept_note = declare_kept(ctx, kept, launch=(ctx.drive_root, task_id, proc.pid, scope_marker))
    try:
        system_root = pathlib.Path(
            getattr(ctx, "system_repo_dir", None) or getattr(ctx, "repo_dir")
        ).resolve(strict=False)
        mutates_system_repo = (
            binding.root == "system_repo"
            or pathlib.Path(binding.base_path).resolve(strict=False) == system_root
        )
        if mutates_system_repo:
            from ouroboros.tools.commit_gate import _invalidate_advisory

            _invalidate_advisory(
                ctx,
                changed_paths=[f"<service:{service_name}>"],
                mutation_root=workdir,
                source_tool="start_service",
            )
    except Exception:
        pass
    deadline = time.time() + readiness_timeout
    while time.time() < deadline:
        if _refresh_ready(record):
            break
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    return json.dumps({**_status_payload(record), **baseline_note, **kept_note}, ensure_ascii=False, indent=2)


def _status_payload(record: ServiceRecord) -> Dict[str, Any]:
    _refresh_ready(record)
    rc = record.proc.poll()
    # The process can settle in the small window between the readiness poll
    # above and this state read.  Terminal state is never currently ready,
    # while the observation timestamp remains useful historical evidence.
    if rc is not None:
        record.ready = False
    state = "running" if rc is None else "exited"
    return {
        "service_id": record.service_id,
        "name": record.name,
        "task_id": record.task_id,
        "pid": record.proc.pid,
        "pgid": record.pgid,
        "launch_id": launch_id(getattr(record, "scope_marker", "")),
        "state": state,
        "ready": bool(record.ready),
        "ready_observed_at": record.ready_observed_at or None,
        "returncode": rc,
        "uptime_sec": round(max(0.0, time.time() - record.started_at), 3),
        "cwd": record.cwd,
        "cwd_root": record.cwd_root,
        "cwd_base": record.cwd_base,
        "cwd_source": record.cwd_source,
        "skill_name": record.skill_name,
        "cmd": _service_diagnostic(record, record.cmd),
        "outputs": list(record.outputs),
        "keep_alive": bool(record.keep_alive),
        "log_path": str(record.log_path),
        "ts": utc_now_iso(),
        **({"process_cleanup": dict(record.cleanup)} if record.cleanup else {}),  # an earlier stop left work owed
    }


def service_execution_facts(service_id: str) -> Dict[str, Any] | None:
    """One task service's start identity and execution state, for a sleep selector.

    Execution facts only: no readiness refresh, no log read. ``service_id`` is the
    ``task_id:name`` lookup key a stop/start reuses, so ``started_at`` with the
    process identity pins ONE start. ``returncode`` is the real exit status where
    this process holds the child, else ``None``. ``None`` = no record in this
    process: never started, stopped, or a registry a restart did not carry.
    """
    with _LOCK:
        record = _SERVICES.get(service_id)
    if record is None:
        return executor_service_execution_facts(service_id)
    rc = record.proc.poll()
    return {"service_id": service_id, "started_at": record.started_at, "pid": record.proc.pid,
            "pgid": record.pgid, "state": "running" if rc is None else "exited", "returncode": rc}


def _service_status(ctx: ToolContext, name: str = "service") -> str:
    service_name, name_error = _sanitize_service_name(name)
    if name_error:
        return name_error
    key = _service_key(ctx, service_name)
    with _LOCK:
        record = _SERVICES.get(key)
    if record:
        return json.dumps(_status_payload(record), ensure_ascii=False, indent=2)
    if executor_ref_from_ctx(ctx) is not None:
        payload = executor_service_status(ctx, service_name)
        if payload is None:
            return f"⚠️ SERVICE_NOT_FOUND: {name}"
        return json.dumps(payload, ensure_ascii=False, indent=2)
    return f"⚠️ SERVICE_NOT_FOUND: {name}"


def _service_logs(ctx: ToolContext, name: str = "service", tail: int = 8000) -> str:
    service_name, name_error = _sanitize_service_name(name)
    if name_error:
        return name_error
    key = _service_key(ctx, service_name)
    with _LOCK:
        record = _SERVICES.get(key)
    if record:
        try:
            tail_chars = int(tail or 8000)
        except (TypeError, ValueError):
            return "⚠️ TOOL_ARG_ERROR (service_logs): tail must be an integer."
        tail_chars = min(max(1, tail_chars), _MAX_SERVICE_LOG_TAIL_CHARS)
        text = _service_diagnostic(record, _tail(record.log_path, tail_chars))
        ref = {}
        omitted_reason = ""
        try:
            size = record.log_path.stat().st_size if record.log_path.exists() else 0
            if size <= _MAX_SERVICE_LOG_BLOB_BYTES:
                full = record.log_path.read_text(encoding="utf-8", errors="replace") if record.log_path.exists() else ""
                ref = write_blob(pathlib.Path(ctx.drive_root), _service_diagnostic(record, full), kind="txt")
            else:
                omitted_reason = f"log exceeds {_MAX_SERVICE_LOG_BLOB_BYTES} byte blob cap"
        except Exception:
            ref = {}
        return json.dumps({
            "service_id": record.service_id,
            "name": record.name,
            "tail": text,
            "full_log_ref": ref,
            "full_log_omitted": omitted_reason,
        }, ensure_ascii=False, indent=2)
    if executor_ref_from_ctx(ctx) is not None:
        try:
            tail_chars = int(tail or 8000)
        except (TypeError, ValueError):
            return "⚠️ TOOL_ARG_ERROR (service_logs): tail must be an integer."
        payload = executor_service_logs(ctx, service_name, tail_chars)
        if payload is None:
            return _publish_tool_result(ctx, ToolResult(
                status="unavailable", code="LEGACY_UNAVAILABLE",
                text=f"⚠️ SERVICE_NOT_FOUND: {name}"))
        return json.dumps(payload, ensure_ascii=False, indent=2)
    # Status discovery and idempotent stop use this same marker as a warning.
    # A logs request has no requested payload to return; type only this branch.
    return _publish_tool_result(ctx, ToolResult(
        status="unavailable", code="LEGACY_UNAVAILABLE",
        text=f"⚠️ SERVICE_NOT_FOUND: {name}"))


STOP_CONFIRMED = "confirmed"
STOP_UNCONFIRMED = "unconfirmed"
STOP_NOT_FOUND = "not_found"


class ServiceStop(NamedTuple):
    """One stop's structured answer: the finalized payload, the typed outcome, and whether this
    stop created or repaired a canonical artifact record. The ``stop_service`` tool boundary
    renders and publishes it; task teardown and a same-name restart read the payload and the
    outcome directly, never the rendered text."""

    payload: Dict[str, Any] | None
    outcome: str
    registered: bool = False


def _stop_service_launch(ctx: ToolContext, service_name: str) -> ServiceStop:
    """Stop one named service launch, then finalize its log and declared outputs.

    The structured core every internal caller shares. ``STOP_NOT_FOUND``: nothing held the
    name at this stop's read — another stop retired the launch, or no such service exists;
    whatever took its name since (an executor too) is not it. ``STOP_UNCONFIRMED``: not every
    process of this service is confirmed ended; its record, log and output inputs stay kept
    for the next attempt.
    """
    key = _service_key(ctx, service_name)
    with _LOCK:
        record = _SERVICES.get(key)
    payload, confirmed = _stop_host_record(record) if record else (None, False)
    if record is not None and payload is None:
        return ServiceStop(None, STOP_NOT_FOUND)
    if payload is not None and not confirmed:
        return ServiceStop(payload, STOP_UNCONFIRMED)
    if payload is not None:
        try:
            return ServiceStop(payload, STOP_CONFIRMED, _finalize_host_stop_payload(ctx, record, payload))
        finally:
            _release_name(record)
    registered: List[bool] = []  # the winning stop registers its outputs while it still holds the name
    try:  # a kept executor service's declaration, consumed below once its own capture is complete
        from ouroboros.workspace_executor import _services_snapshot

        kept = any(item.service_id == key and item.keep_alive for item in _services_snapshot())
        kept_launch = executor_launch(key) if kept else None
    except Exception:  # noqa: BLE001 — none known: nothing is consumed, an owed declaration stays owed
        kept_launch = None
    payload = executor_stop_service(
        ctx, service_name, lambda done: registered.append(_finalize_executor_service_outputs(ctx, done)))
    if payload is None:
        return ServiceStop(None, STOP_NOT_FOUND)
    if kept_launch is not None and not payload.get("stop_failed") and payload.get("cleanup_dispatched") is not False \
            and not payload.get("artifact_output_failed"):
        consume_own_declaration(kept_launch)
    if payload.get("stop_failed") or payload.get("cleanup_dispatched") is False:
        return ServiceStop(payload, STOP_UNCONFIRMED, any(registered))
    return ServiceStop(payload, STOP_CONFIRMED, any(registered))


def _stop_kept_service(ctx: ToolContext, service_id: str, reason: str) -> str:
    """A root task's stop of ONE kept service a FINISHED task left running, by its durable launch id (the owner's
    choice, quiz f4023bf9): the owner's Activity Stop and this land on ``launch_custody.stop_kept_service``, this one
    refusing while the starting task is live or not proven finished. A delegated or Presence-bounded task never
    reaches another task's service."""
    from ouroboros.launch_custody import stop_kept_service
    from ouroboros.presence_authority import presence_ceiling_from_context
    from ouroboros.tool_access_types import _TOP_LEVEL_PRINCIPAL_PROFILES

    if str(active_tool_profile(ctx)) not in _TOP_LEVEL_PRINCIPAL_PROFILES or presence_ceiling_from_context(ctx) is not None:
        return _publish_tool_result(ctx, ToolResult(
            status="blocked", code="ACCESS_BLOCKED", meta={"operation_outcome": "completed_no_effect"},
            text="⚠️ SERVICE_STOP_BLOCKED: only a root task stops a service another task kept; stop_service(name=...) "
                 "still stops this task's own services."))
    receipt = stop_kept_service(canonical_data_root(ctx), service_id, reason=reason,
                                actor=f"agent:{getattr(ctx, 'task_id', '') or 'unknown'}", finished_producer=True)
    rendered = json.dumps(receipt, ensure_ascii=False, indent=2)
    if receipt.get("ok"):  # ended, and its declared outputs are kept (a not_found one: by this call's capture)
        return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=rendered))
    if receipt.get("outcome") == "stopped" or "outputs" in receipt and receipt.get("outcome") == "not_found":
        # ended, but its declared outputs are not all captured: typed, not done
        return _publish_tool_result(ctx, ToolResult(status="error", code="ARTIFACT_OUTPUT_ERROR", text=(
            "⚠️ ARTIFACT_OUTPUT_ERROR (stop_service): the service has ended; its declared outputs are "
            f"{receipt.get('outputs', {}).get('state', 'unknown')}.\n\n{rendered}")))
    if receipt.get("outcome") in ("refused", "not_found"):
        refused = receipt["outcome"] == "refused"  # each identifier spelled whole, so the producer harvest reads it
        return _publish_tool_result(ctx, ToolResult(
            status="error" if refused else "unavailable",
            code="TOOL_ARG_ERROR" if refused else "LEGACY_UNAVAILABLE",
            meta={"operation_outcome": "completed_no_effect"},
            text=("⚠️ SERVICE_STOP_REFUSED" if refused else "⚠️ SERVICE_STOP_NOT_FOUND")
            + f": {receipt.get('detail', '')}\n\n{rendered}"))
    return f"⚠️ SERVICE_STOP_ERROR (stop_service): {receipt.get('detail', '')}\n\n{rendered}"


def _stop_service(ctx: ToolContext, name: str = "service", service_id: str = "", reason: str = "") -> str:
    if str(service_id or "").strip():
        return _stop_kept_service(ctx, str(service_id), str(reason or ""))
    service_name, name_error = _sanitize_service_name(name)
    if name_error:
        return name_error
    stop = _stop_service_launch(ctx, service_name)
    if stop.outcome == STOP_NOT_FOUND:
        return f"⚠️ SERVICE_NOT_FOUND: {name}"
    publish_stop(ctx, stop.payload, confirmed=stop.outcome == STOP_CONFIRMED)
    rendered = json_dumps_utf8(stop.payload, ensure_ascii=False, indent=2)
    if stop.outcome == STOP_UNCONFIRMED:
        return (
            "⚠️ SERVICE_STOP_ERROR (stop_service): not every process of this service is confirmed ended; "
            "its record, log and declared outputs are kept, and stop_service retries the identities still owed.\n\n"
            + rendered)
    registered_meta = {"artifact_registered": True} if stop.registered else {}
    if stop.payload.get("artifact_output_failed"):
        return _publish_tool_result(
            ctx,
            ToolResult(
                status="error",
                code="ARTIFACT_OUTPUT_ERROR",
                text="⚠️ ARTIFACT_OUTPUT_ERROR (stop_service): declared service outputs were not finalized.\n\n" + rendered,
                # Another output this stop did register stays observed production beside the failure.
                meta=registered_meta,
            ),
        )
    return _publish_tool_result(
        ctx,
        ToolResult(
            status="ok",
            code="OK",
            text=rendered,
            meta=registered_meta,
        ),
    )


def _finalize_host_stop_payload(ctx: ToolContext, record: ServiceRecord, payload: Dict[str, Any]) -> bool:
    """The winning stop's log and declared outputs, with the name still held.

    Returns whether this stop created or repaired a canonical artifact record;
    the tool boundary renders the payload, this stays the shared fact core.
    """
    payload["log_finalization"] = _finalize_service_log_for_drive(pathlib.Path(ctx.drive_root), record)
    artifact_note = ""
    artifact_failed = False
    artifact_registered = False
    reports = []
    if record.outputs:
        try:
            from ouroboros.tools.shell import _register_process_outputs

            output_binding = _service_output_binding(
                ctx,
                cwd_root=record.cwd_root,
                cwd_base=record.cwd_base,
                cwd=record.cwd,
                cwd_source=record.cwd_source,
                skill_name=record.skill_name,
            )
            artifact_note, artifact_failed, artifact_registered = _register_process_outputs(
                ctx,
                record.outputs,
                pathlib.Path(record.cwd),
                cwd_root=record.cwd_root,
                changed_paths=_working_tree_changes(record.cwd),
                before_outputs=record.before_outputs,
                binding=output_binding,
                reports=reports,
            )
            artifact_note += _baseline_gap_note(record.outputs, record.before_outputs)
        except Exception as exc:
            artifact_note = f"\n\n⚠️ ARTIFACT_OUTPUT_ERROR:\n- service output finalization failed: {type(exc).__name__}: {exc}"
            artifact_failed = True
    elif record.cwd_root == "user_files":
        from ouroboros.tools.shell_audit import REGISTER_OUTPUT_ADVICE

        payload["artifact_audit_gap"] = (
            "⚠️ ARTIFACT_AUDIT_GAP: the service ran in this user_files cwd and declared no outputs=[...]. "
            f"{REGISTER_OUTPUT_ADVICE}"
        )
    if artifact_note:
        payload["artifact_outputs"] = artifact_note.strip()
    payload["_output_facts"] = output_facts(ctx, record.outputs, reports, confirmed=True)
    payload["artifact_output_failed"] = bool(artifact_failed)
    if record.keep_alive and not artifact_failed:  # its own stop captured them: its kept declaration owes nothing
        from ouroboros.process_custody import custody_record_id

        consume_own_declaration((record.drive_root or ctx.drive_root, record.task_id, custody_record_id(
            {"pid": record.proc.pid, "scope_marker": record.scope_marker})))
    return bool(artifact_registered)


def _finalize_executor_service_outputs(ctx: ToolContext, payload: Dict[str, Any]) -> bool:
    """Finalize a confirmed stop with its start context; return registration status.

    Shared by explicit stop and normal task completion. Kept services and Panic
    bypass this; an unconfirmed stop retains custody and its output inputs.
    """
    if payload.get("stop_failed") or payload.get("cleanup_dispatched") is False:
        return False
    artifact_note = ""
    artifact_failed = False
    artifact_registered = False
    before_outputs = payload.pop("_before_outputs", {})
    output_context = payload.pop("_output_context", None)
    declarations = payload.get("outputs") or []
    reports = []
    if declarations:
        try:
            from ouroboros.tools.shell import _register_process_outputs

            output_binding = _service_output_binding(
                ctx,
                cwd_root=str(payload.get("cwd_root") or ""),
                cwd_base=str(payload.get("cwd_base") or ""),
                cwd=str(payload.get("host_cwd") or ""),
                cwd_source=str(payload.get("cwd_source") or ""),
                skill_name=str(payload.get("skill_name") or ""),
            )
            artifact_note, artifact_failed, artifact_registered = _register_process_outputs(
                ctx,
                declarations,
                pathlib.Path(str(payload.get("host_cwd") or ".")),
                cwd_root=str(payload.get("cwd_root") or ""),
                changed_paths=_working_tree_changes(str(payload.get("host_cwd") or ".")),
                before_outputs=before_outputs if isinstance(before_outputs, dict) else None,
                binding=output_binding,
                output_context=output_context,
                reports=reports,
            )
            artifact_note += _baseline_gap_note(payload.get("outputs"), before_outputs)
        except Exception as exc:
            artifact_note = f"\n\n⚠️ ARTIFACT_OUTPUT_ERROR:\n- executor service output finalization failed: {type(exc).__name__}: {exc}"
            artifact_failed = True
    if artifact_note:
        payload["artifact_outputs"] = artifact_note.strip()
    payload["_output_facts"] = output_facts(ctx, declarations, reports, confirmed=True)
    payload["artifact_output_failed"] = bool(artifact_failed)
    return bool(artifact_registered)


def stop_task_services(ctx: ToolContext) -> List[Dict[str, Any]]:
    """Finalize this task's services; returns payloads tagged with ``lifecycle``.

    Services marked ``keep_alive`` (per-service flag or task-level
    ``service_teardown=keep``) are NOT stopped: they are reported with
    ``lifecycle="kept"`` so the caller can surface pid/port metadata to
    whoever inherits responsibility for them (benchmark verifier, the owner).
    A launch custody never took over (``spawn_supervised`` raised) is no kept
    service: its own stop ends what is left of it.
    """
    task_id = str(getattr(ctx, "task_id", "") or "manual")
    keep_all = task_service_teardown(ctx) == "keep"
    results: List[Dict[str, Any]] = []
    with _LOCK:
        keys = [
            key for key, record in _SERVICES.items()
            if record.task_id == task_id
        ]
    for key in keys:
        name = key.split(":", 1)[1]
        with _LOCK:
            record = _SERVICES.get(key)
        if record is not None and (record.keep_alive or (keep_all and hasattr(record.proc, "_ouroboros_custody"))):
            payload = _status_payload(record)
            payload["lifecycle"] = "kept"
            results.append(payload)
            continue
        try:
            stop = _stop_service_launch(ctx, name)
            if stop.outcome == STOP_NOT_FOUND:
                continue  # another stop retired this launch mid-teardown: that stop owns its result
            payload = dict(stop.payload)
            payload["lifecycle"] = "cleanup_pending" if stop.outcome == STOP_UNCONFIRMED else "stopped"
            publish_stop(ctx, payload, confirmed=stop.outcome == STOP_CONFIRMED)
            results.append(payload)
        except Exception:
            pass
    try:
        if keep_all:
            # Executor-backed services have no detach path of their own; under a
            # task-level keep they are simply left running (their container is
            # the harness's cleanup responsibility).
            from ouroboros.workspace_executor import _services_snapshot as _executor_snapshot

            for record in _executor_snapshot():
                local = getattr(record, "local_proc", None)  # a local launch is kept once custody holds it
                if str(getattr(record, "task_id", "")) == task_id and (
                        local is None or hasattr(local, "_ouroboros_custody")):
                    results.append({
                        "service_id": getattr(record, "service_id", ""),
                        "name": getattr(record, "name", ""),
                        "task_id": task_id,
                        "lifecycle": "kept",
                        "backend": "executor",
                    })
        else:
            for payload in executor_stop_task_services(ctx):
                payload = dict(payload)
                if (payload.get("stop_failed") or payload.get("cleanup_dispatched") is False
                        or payload.get("state") == "cleanup_pending"):
                    payload["lifecycle"] = "cleanup_pending"
                else:
                    payload.setdefault("lifecycle", "stopped")
                if payload["lifecycle"] != "kept":
                    publish_stop(ctx, payload, confirmed=payload["lifecycle"] == "stopped")
                results.append(payload)
    except Exception:
        pass
    return results


def kill_all_services(
    drive_root: pathlib.Path | None = None,
    *,
    wait: bool = True,
    include_keep_alive: bool = True,
    request_only: bool = False,
    durable: bool = True,
) -> List[Dict[str, Any]]:
    """Stop every tracked service for panic/shutdown paths.

    ``wait=True`` (shutdown, update) ends each service's processes by measured identity with
    KILL at once and keeps any record whose end is unconfirmed (``stop_failed``); ``wait=False``
    and ``request_only`` (Emergency Stop) only request the native kill, with no table read.
    ``include_keep_alive=False`` (graceful shutdown/restart) leaves keep_alive
    services running: they are session-scoped in the process custody ledger,
    so the next server generation's reaper still collects them. Panic and
    emergency cleanup keep the default and kill everything. ``durable=False``
    stops only this process's in-memory services: the exit stop
    (``owned_shutdown.stop_owned_work``) settles the durable records itself.
    """

    global _panic_requested
    if request_only:
        _panic_requested = True
        # A shallow builtin copy keeps the existing owner table readable even
        # when cleanup holds _LOCK; leave custody/log settlement to that owner.
        requested = [
            {"service_id": record.service_id, **request_process_tree_kill(record.proc)}
            for record in _SERVICES.copy().values()
            if include_keep_alive or not record.keep_alive
        ]
        requested.extend(executor_kill_all_services(drive_root, request_only=True))
        return requested
    with _LOCK:
        records = [record for record in _SERVICES.values() if include_keep_alive or not record.keep_alive]
        if not wait:  # Emergency Stop's settle step owns them from here: one native request each, no wait
            for record in records:
                _SERVICES.pop(record.service_id, None)
    stopped: List[Dict[str, Any]] = []
    together: Dict[str, Any] = {}
    if wait and records:
        # The shutdown's own grace bounds this: KILL at once, no per-service TERM grace, and ONE
        # census and wait for every service, each answer attributed to its own launch.
        from ouroboros.process_scope import end_held_processes, held_item

        together = end_held_processes([held_item(record, record.proc) for record in records], graceful=False)
    for record in records:
        if not wait:
            _request_stop(record)
            stopped.append(_status_payload(record))
            continue
        payload, confirmed = _stop_host_record(record, graceful=False, ended=together.get(record.service_id))
        if payload is None:
            continue  # another stop retired it meanwhile
        if confirmed:
            try:
                if drive_root is not None:
                    payload["log_finalization"] = _finalize_service_log_for_drive(pathlib.Path(drive_root), record)
            finally:
                _release_name(record)
        stopped.append(payload)
    try:
        stopped.extend(executor_kill_all_services(drive_root, wait=wait, durable=durable))
    except Exception:
        pass
    if not wait:
        from ouroboros.held_launches import note_asked_trees

        note_asked_trees([(record.drive_root, record.proc) for record in records])
    if wait and drive_root is not None and stopped:
        try:
            append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl", {
                "ts": utc_now_iso(),
                "type": "services_shutdown_cleanup",
                "services": [{**payload, "log_finalization": _without_log_tail(payload.get("log_finalization") or {})}
                             for payload in stopped],
            })
        except Exception:
            pass
    return stopped


def prune_service_logs(
    drive_root: pathlib.Path,
    retention_days: int | None = None,
    *,
    now: float | None = None,
) -> Dict[str, Any]:
    """Archive old logs, and retire a kept declaration naming no outputs (beside its log) with them, only after process
    custody releases their writers; an owed declaration waits for its capture (``retire_kept_declarations``)."""
    from ouroboros.retention import age_cutoff, get_gc_retention_days, keep_until
    from ouroboros.task_custody import canonical_owner_root

    # Explicit overrides are honored as-is (age_cutoff floors at 0 => explicit 0
    # prunes everything before `now`), uniform with the worktree/task prunes; only
    # the default (None) path reads the clamped owner knob.
    if retention_days is None:
        retention_days = get_gc_retention_days()
    cutoff = age_cutoff(retention_days, now)
    services_root = pathlib.Path(drive_root) / "services"
    report = {
        "enabled": True,
        "retention_days": retention_days,
        "deleted_dirs": 0,
        "deleted_files": 0,
        "archived_files": 0,
        "retained_files": 0,
        "errors": [],
    }
    if not _directory(services_root):
        return report
    owner = canonical_owner_root(drive_root)
    retire_kept_declarations(pathlib.Path(drive_root), cutoff, report)
    for task_dir in services_root.iterdir():
        try:
            if task_dir.name == KEPT_DIRECTORY or not _ordinary(task_dir.lstat(), stat.S_ISDIR):
                continue
            for declaration in task_dir.glob(f"*{KEPT_DECLARATION}"):
                retire_kept_declaration(pathlib.Path(drive_root), task_dir.name, declaration, cutoff, report)
            live_writers = None
            for child in _log_paths(task_dir):
                info = child.lstat()
                if not _ordinary(info, stat.S_ISREG):
                    continue
                if info.st_mtime >= cutoff:
                    keep_until(report, info.st_mtime, retention_days)
                    continue
                # A live name may conservatively hold a legacy file, but never establishes its origin.
                name, launch = service_log_origin(child)
                facts = None if launch else service_execution_facts(f"{task_dir.name}:{name}")
                if facts is None and not launch and name.endswith(".executor"):
                    facts = service_execution_facts(f"{task_dir.name}:{name.removesuffix('.executor')}")
                if live_writers is None:
                    live_writers = _service_writers(owner, pathlib.Path(drive_root), {task_dir.name})
                if live_writers or (facts is not None and facts.get("state") != "exited"):
                    report["retained_files"] += 1
                    continue
                _archive_stale_service_log(owner, child, file_identity(info), report)
            if not any(task_dir.iterdir()):
                task_dir.rmdir()
                report["deleted_dirs"] += 1
        except Exception as exc:
            report["errors"].append(f"{task_dir}: {type(exc).__name__}")
    return report


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry("start_service", {
            "name": "start_service",
            "description": "Start a long-running process owned by this task (dev server, watcher) and return pid/readiness/state; it is stopped when the task ends unless kept alive (keep_alive). In runtime_mode=light a service whose cwd is the Ouroboros repository is refused (LIGHT_MODE_BLOCKED): pass an explicit external/task/artifact cwd.",
            "parameters": {"type": "object", "properties": {
                "cmd": {"type": "array", "items": {"type": "string"}},
                "cwd": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "Omit for active_workspace; use system_repo[/subdir] for Ouroboros. "
                        "Docker backend aliases inside active_workspace are accepted; skill payload services are not supported."
                    ),
                },
                "name": {"type": "string", "default": "service"},
                "env": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Ordinary literal environment overrides, passed unchanged on local and Docker executors over the minimal host baseline. Use env_from_settings for secrets."},
                "env_from_settings": {"type": "object", "additionalProperties": {"type": "string"}, "description": "Root tasks and Cyber acting tasks: environment name to saved setting key. References override literal env; Settings-classified secrets are masked in diagnostics. Explicit read-only tasks retain their existing limits."},
                "readiness": {"type": "object", "default": {}, "description": "Optional {log_contains|stdout_contains, timeout_sec} readiness probe."},
                "outputs": {"type": "array", "items": {"type": "string"}, "default": [], "description": "Paths captured into the task artifact store when the service stops. An eligible path is captured even if the service left it unchanged; outside Cyber Pro a system_repo file is eligible only while it has uncommitted changes. A declaration whose location is refused stops the start before the service launches. Only outputs accept a relative '../' spelling, judged by its resolved location like an absolute one; cwd and file-tool path rules are unchanged."},
                "keep_alive": {"type": "boolean", "default": False, "description": "Leave this service running after the task ends (e.g. a dev server the user or an external verifier still needs). It stays custody-ledgered and dies with the server session or panic."},
            }, "required": ["cmd"]},
        }, _start_service, is_code_tool=True, timeout_sec=30, mutates_worktree=True),
        ToolEntry("service_status", {
            "name": "service_status",
            "description": "Return pid/state/readiness/uptime for a task-scoped service.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "default": "service"},
            }, "required": []},
        }, _service_status),
        ToolEntry("service_logs", {
            "name": "service_logs",
            "description": "Return bounded service log tail plus a private full-log blob ref.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "default": "service"},
                "tail": {"type": "integer", "default": 8000},
            }, "required": []},
        }, _service_logs),
        ToolEntry("stop_service", {
            "name": "stop_service",
            "description": "Stop a service and the processes still traceable to it, then capture its declared outputs into the task artifact store.",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string", "default": "service"},
                "service_id": {"type": "string", "default": "", "description": "Root tasks only: the launch_id of a service a finished task kept running (Runtime kept_services); refused while that task or its helpers may still run. Stops that one launch; its log stays and its declared outputs go to the task that started it (repeat the call to retry an incomplete capture); name is then ignored."},
                "reason": {"type": "string", "default": "", "description": "Required with service_id: why it is stopped (at most 1000 characters), recorded with the outcome."},
            }, "required": []},
        }, _stop_service, is_code_tool=True, timeout_sec=30, mutates_worktree=True),
    ]
