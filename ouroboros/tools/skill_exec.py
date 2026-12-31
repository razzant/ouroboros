"""Registers `list_skills`, `skill_review`, `skill_exec`, `toggle_skill` and `skill_owner_action`, and runs a skill's
scripts."""
from __future__ import annotations

import json
import logging
import os
import pathlib
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import ExitStack, suppress
from subprocess import Popen
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.config import get_skills_repo_path, load_settings
from ouroboros.settings_scales import saved_number
from ouroboros.settings_integrity import skill_settings
from ouroboros.contracts.plugin_api import FORBIDDEN_SKILL_SETTINGS
from ouroboros.platform_layer import merge_hidden_kwargs, subprocess_new_group_kwargs
from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS
from ouroboros.skill_catalogue import LIST_SKILLS_SCHEMA as _LIST_SCHEMA
from ouroboros.skill_catalogue import list_skills_payload
from ouroboros.skill_dependencies import skill_deps_not_ready as _skill_deps_not_ready, unusable_python_env
from ouroboros.skill_loader import (
    SkillPayloadUnreadable,
    compute_content_hash,
    discover_skills,
    find_skill,
    grant_status_for_skill,
    skill_conflict_status,
    skill_review_gate,
    summarize_skills,
)
from ouroboros.execution_domain import build_dir, current as current_execution_domain, skill_state_dir
from ouroboros.work_skill_payloads import launch as work_launch  # managed: the reviewed payload's verified work copy
from ouroboros.skill_readiness import grant_gap_sentence
from ouroboros.skill_grant_follow import pending_fact
from ouroboros.skill_review import publish_skill_review_refusal as _skill_review_refusal
from ouroboros.skill_review import review_skill as _review_skill_impl
from ouroboros.review_continuation import CONTINUE_SEATS_SCHEMA
from ouroboros.review_waiting import begin_review_wait, review_invocation
from ouroboros.skill_review_status import executable_review_requirement, normalize_skill_review_status
from ouroboros.tool_access import (
    ResolvedResourceBinding,
    build_resolved_resource_binding,
    canonical_data_root,
    load_bound_skill,
)
from ouroboros.tools.process_facts import publish_process_facts as _publish_process_facts
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.skill_owner_actions import (
    _handle_skill_owner_action, _handle_toggle_skill, _OWNER_ACTION_SCHEMA, _TOGGLE_SCHEMA,
)
from ouroboros.tools.shell import _kill_process_group
from ouroboros.tools.shell_process import (
    CommandStopped, _stream_text, contained_popen, retire_tracked, tracked_start, turn_stop_reader,
)
from ouroboros.skill_candidate import CANDIDATE_SCHEMA, is_candidate_review
from ouroboros.skill_review import SKILL_REVIEW_REFERENCE_SCHEMA, skill_review_reference_only
from ouroboros.tools.tool_resolution import BindingRefused
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read
from ouroboros.usage_accounting import current_usage_scope, record_unmetered_external_dispatch
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

_HARD_TIMEOUT_CEILING_SEC = 300
_SKILL_REVIEW_TOOL_TIMEOUT_SEC = saved_number(os.environ.get("OUROBOROS_SKILL_REVIEW_TOOL_TIMEOUT_SEC")) or 1800
_DEFAULT_TIMEOUT_SEC = 60
_MAX_STDOUT_BYTES = 256 * 1024
_MAX_STDERR_BYTES = 128 * 1024
PYTHON_STDIO_ENCODING = "utf-8:backslashreplace"

_ALLOWED_RUNTIMES = {
    "python": ("python", "python3"),
    "python3": ("python3", "python"),
    "bash": ("bash",),
    "node": ("node",),
    "deno": ("deno",),
    "ruby": ("ruby",),
    "go": ("go",),
}

_ALWAYS_FORWARDED_ENV = frozenset({
    "PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT", "TMPDIR", "TMP", "TEMP",
    # Preserve the signed bundle's bytecode policy for the embedded-interpreter fallback (WA6).
    "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX",
    # Login identity for CLI keychain lookups (parity with workspace_executor.service_env), not arbitrary siblings.
    "USER", "LOGNAME", "USERNAME",
})

_FORBIDDEN_ENV_FORWARD_KEYS = FORBIDDEN_SKILL_SETTINGS


def _resolve_runtime_binary(runtime: str) -> Tuple[Optional[str], str]:
    """Resolve a skill runtime binary: ``(path, "")`` or ``(None, reason)``.

    The reason keeps the node health verdicts verbatim, explaining why no runtime was usable.
    """
    import sys
    if runtime == "node":
        # Skill-family node precedence is owned by platform_layer.select_skill_node_runtime: the pin's reviewed Node
        # where the pin governs this host (a skill waits while it is unprepared; only a run asks for it, never this
        # lookup, which availability and skill lists read too), else bundled-first with a health ROLLBACK to a working
        # PATH node. A provably dead candidate is never selected.
        try:
            from ouroboros.platform_layer import select_skill_node_runtime
            selected, info = select_skill_node_runtime()
            return (selected, "") if selected else (None, info)
        except Exception as exc:
            # An unexpected selector failure must not be invisible: the PATH
            # scan below still runs, but the operator sees WHY the skill-family
            # precedence was skipped (T16).
            log.warning(
                "select_skill_node_runtime failed (%s: %s); falling back to a plain PATH scan",
                type(exc).__name__, exc, exc_info=True,
            )
    candidates = _ALLOWED_RUNTIMES.get(runtime or "", ())
    for candidate in candidates:
        resolved = shutil.which(candidate)
        if resolved:
            return resolved, ""
    if runtime in ("python", "python3") and sys.executable:
        resolved = pathlib.Path(sys.executable)
        if resolved.is_file():
            return str(resolved), ""
    return None, ""


def _payload_hash(loaded: Any) -> str:
    """The loader's review-staleness digest of an installed skill's payload (``compute_content_hash``)."""
    return compute_content_hash(loaded.skill_dir, manifest_entry=loaded.manifest.entry,
                                manifest_scripts=loaded.manifest.scripts)


def _scrub_env(
    manifest_env_keys: List[str],
    skill_state_dir_path: pathlib.Path,
    skill_name: str,
    granted_keys: List[str] | None = None,
    settings: Dict[str, Any] | None = None, drive_root: Any = None,  # the reader's data root, for hand_settings
) -> Dict[str, str]:
    env: Dict[str, str] = {}
    for key in _ALWAYS_FORWARDED_ENV:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    if manifest_env_keys:
        # What the skill's PluginAPI reads now: a key saved or cleared mid-task reaches the next
        # script or companion; grants still filter it.
        # ``settings``: one strict read a caller already holds (a companion refresh compares and spawns from it).
        # The values and the custom secrets among them both come from this one read.
        settings = skill_settings(load_settings) if settings is None else settings
        from ouroboros.telegram_owner_bot import hand_settings  # one bot, one local reader, also for a script/companion
        settings = hand_settings(skill_name, settings, drive_root)
        from ouroboros.skill_loader import requested_core_setting_keys
        protected_upper = {k.upper() for k in _FORBIDDEN_ENV_FORWARD_KEYS}
        protected_upper.update(requested_core_setting_keys(list(manifest_env_keys or []), settings))
        granted_upper = {str(k).strip().upper() for k in (granted_keys or []) if str(k).strip()}
        allow = {str(k).strip() for k in manifest_env_keys if str(k).strip()}
        for key in allow:
            canonical = key.upper()
            if canonical in protected_upper and canonical not in granted_upper:
                log.warning(
                    "Skill %s asked env_from_settings for %s; refusing without explicit grant.",
                    skill_name, key,
                )
                continue
            val = settings.get(canonical) if canonical in protected_upper else settings.get(key)
            if val is None or val == "":
                continue
            env[canonical if canonical in protected_upper else key] = str(val)
    from ouroboros.node_runtime import forward_playwright_node
    from ouroboros.process_scope import installation_scope_entries

    env.update(installation_scope_entries())
    if current_execution_domain() is None:  # a managed work domain supplies its own runtime, never a host path
        forward_playwright_node(env)
    env["OUROBOROS_SKILL_NAME"] = skill_name
    env["OUROBOROS_SKILL_STATE_DIR"] = str(skill_state_dir_path)
    return env


def _drain_pipe_with_cap(pipe, cap: int, buf: bytearray, overflow_flag: Dict[str, bool], label: str) -> None:
    """Keep the first ``cap`` bytes, taken as they come: a full block may never come from a script that left a helper
    behind. The rest is read and dropped, or that helper would hang on a full pipe. The pipe closes with its last writer."""
    with suppress(OSError, ValueError), pipe:
        while chunk := pipe.read1(4096):
            room = cap - len(buf)
            buf.extend(chunk[:room])
            if len(chunk) > room:
                overflow_flag[label] = True


def _attached(cmd: List[str], cwd: str, env: Dict[str, str]) -> Any:
    """A managed deployment's launch of a skill process (``execution_domain.attached_launch``); its refusal before
    any start is this tool's pre-exec cause, as a vanished runtime's is, and carries its own words."""
    from ouroboros.execution_domain import attached_launch

    try:
        launch = attached_launch(cmd, cwd, env)
    except (ValueError, RuntimeError) as refused:  # a path or network contract refused: nothing started anywhere
        _publish_process_facts(started_ts=time.monotonic(), pre_exec_failure=type(refused).__name__)
        raise PermissionError(str(refused)) from refused
    if launch is not None:
        launch.adopt()  # the executor's foreground record before the start, as its own launches write it
    return launch


def _close_pipes(proc, readers=(None, None)) -> None:
    """Close each pipe nobody reads any more. One still read is held open by a helper the script left behind, and a close
    would wait for that helper: its reader keeps it."""
    for pipe, reader in zip((proc.stdout, proc.stderr), readers):
        if pipe and (reader is None or not reader.is_alive()):
            with suppress(OSError):
                pipe.close()


def _stop_failed_skill_start(proc, launch, confirmed, *, stop_by=None, readers=(None, None)):
    """Stop a spawned child, or settle the interruption whose original kill and wait already ran."""
    if stop_by is None:
        try:
            stop_by = time.monotonic() + 2
            _kill_process_group(proc, deadline=stop_by)
            proc.wait(timeout=max(0.0, stop_by - time.monotonic()))
        except Exception:
            pass
    if proc.poll() is not None:
        confirmed()
    retire_tracked(proc, deadline=stop_by)
    _close_pipes(proc, readers)
    if launch is not None and not launch.settle():
        from ouroboros.work_domain import WorkDomainUnsettled
        raise WorkDomainUnsettled("Script startup failed after spawn; its backend group is unconfirmed and custody "
                                  "is retained. Do not repeat blindly.", (proc.returncode, b"", b"", False))


class _ScriptPayloadLease:
    """One shared lock, owned by the handler and each published local child until its whole tree retires."""

    def __init__(self, stack: ExitStack) -> None:
        self._stack = stack
        self._lock = threading.Lock()
        self._owners = 1

    def retain(self) -> Callable[[], None]:
        with self._lock:
            self._owners += 1
        return self.release

    def release(self) -> None:
        with self._lock:
            self._owners -= 1
            last = self._owners == 0
        if last:
            try:
                self._stack.close()  # release the kernel lease, never wait for a process here
            except OSError:
                log.warning("Could not cleanly release a retired script payload lease", exc_info=True)


def _run_skill_subprocess(
    cmd: List[str],
    *,
    cwd: str,
    env: Dict[str, str],
    timeout_sec: float,
    stdout_cap: int,
    stderr_cap: int,
    on_spawn: Optional[Callable[[], None]] = None,
    payload_lease: _ScriptPayloadLease | None = None,
    stop: Optional[Callable[[], Optional[bool]]] = None,
) -> Tuple[int, bytes, bytes, bool]:
    """Run one script to its end, its time limit, its output cap or ``stop`` (``turn_stop_reader``: an in-process turn's
    Stop now, which no worker kill reaches; ``CommandStopped`` then keeps what the script wrote)."""
    from ouroboros import config
    from ouroboros.process_scope import record_task_group, scoped_child_env, task_launch_target
    from ouroboros.tool_custody import invocation_binding

    launch = _attached(cmd, cwd, env)  # a managed domain runs it in its pinned executor, never on the service
    if launch is not None:
        cmd, cwd, env = launch.argv, None, launch.env
    target = task_launch_target(invocation_binding())
    popen_kwargs: Dict[str, Any] = {
        "cwd": cwd,
        "env": scoped_child_env(env, target),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "stdin": subprocess.DEVNULL,
    }
    popen_kwargs.update(subprocess_new_group_kwargs())
    popen_kwargs = merge_hidden_kwargs(popen_kwargs)
    _child_started_ts = time.monotonic()
    from ouroboros.tool_custody import external_handoff
    from ouroboros.owner_pause import operation_start
    confirmed = external_handoff("skill_process")
    proc = None
    try:
        with tracked_start() as publish, operation_start():
            proc = contained_popen(Popen, cmd, **popen_kwargs)  # noqa: S603 — cmd is a vetted list, not shell
            if payload_lease is not None and launch is None:  # managed launches use the reviewed work copy
                proc._ouroboros_release_payload = payload_lease.retain()
            publish(proc)
    except BaseException as exc:
        if proc is None:
            confirmed()  # the final gate or a closed admission refused before Popen returned
            if launch is not None:
                launch.abandon()
            if isinstance(exc, OSError):
                _publish_process_facts(started_ts=_child_started_ts, pre_exec_failure=type(exc).__name__)
        else:
            _stop_failed_skill_start(proc, launch, confirmed)
        raise
    try:
        if target is not None:
            record_task_group(*target, proc.pid)
        if on_spawn is not None:
            on_spawn()
    except BaseException:
        _stop_failed_skill_start(proc, launch, confirmed)
        raise

    stdout_buf = bytearray()
    stderr_buf = bytearray()
    overflow_flag = {"stdout": False, "stderr": False}

    stdout_thread = threading.Thread(
        target=_drain_pipe_with_cap,
        args=(proc.stdout, stdout_cap, stdout_buf, overflow_flag, "stdout"),
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_drain_pipe_with_cap,
        args=(proc.stderr, stderr_cap, stderr_buf, overflow_flag, "stderr"),
        daemon=True,
    )
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    overflowed = timed_out = stopped = exited = False
    stop_by, requested, asked = None, None, float("-inf")
    from ouroboros.process_containment import seconds_left

    try:
        stdout_thread.start()
        stderr_thread.start()
        while True:
            overflowed = overflow_flag["stdout"] or overflow_flag["stderr"]
            if proc.poll() is not None and not overflowed:
                break
            if stop is not None and time.monotonic() - asked >= config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC:
                stopped, asked = stop() is True, time.monotonic()
            timed_out = not (overflowed or stopped) and time.monotonic() >= deadline
            if overflowed or timed_out or stopped:
                stop_by = time.monotonic() + 5
                requested = _kill_process_group(proc, deadline=stop_by)
                break
            time.sleep(0.05)
        try:
            proc.wait(timeout=5 if stop_by is None else seconds_left(stop_by))
        except subprocess.TimeoutExpired:
            if stop_by is None:
                stop_by = time.monotonic() + 2
                requested = _kill_process_group(proc, deadline=stop_by)
                proc.wait(timeout=seconds_left(stop_by))
            elif not stopped:
                raise  # its kill and wait used this command's allowance; a Stop says below that no end was seen
        for reader in (stdout_thread, stderr_thread):
            reader.join(timeout=2 if stop_by is None else min(2, seconds_left(stop_by)))
        lost = overflow_flag["stdout"] or overflow_flag["stderr"]  # also what the last block brought after the exit
    except BaseException:
        _stop_failed_skill_start(proc, launch, confirmed, stop_by=stop_by, readers=(stdout_thread, stderr_thread))
        raise
    else:
        if proc.poll() is not None:
            confirmed()
        exited = retire_tracked(proc, deadline=stop_by)  # a live or unknown tree stays named
        backend_settled = launch is None or launch.settle()  # CLI exit does not prove its container group ended
        _close_pipes(proc, (stdout_thread, stderr_thread))

    # D02: exact observed child exit (negative included); a deadline/output-cap kill has no exit code of its own.
    _publish_process_facts(
        returncode=proc.returncode if not (timed_out or overflowed or stopped) else None,
        started_ts=_child_started_ts,
        timed_out=timed_out,
        killed_by_host=requested is True and (timed_out or overflowed or stopped),
    )
    if not backend_settled:
        from ouroboros.work_domain import WorkDomainUnsettled

        raise WorkDomainUnsettled("The script's container process group has not been confirmed ended; its executor "
                                  "record is kept. Effects may have happened; do not repeat the operation blindly.",
                                  (proc.returncode, bytes(stdout_buf), bytes(stderr_buf), lost))
    if stopped:
        raise CommandStopped(cmd, _stream_text(stdout_buf), _stream_text(stderr_buf), exit_observed=exited)
    if timed_out:
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=timeout_sec,
            output=bytes(stdout_buf),
            stderr=bytes(stderr_buf),
        )
    return proc.returncode or 0, bytes(stdout_buf), bytes(stderr_buf), lost


def _deno_permission_args(ctx: ToolContext, permissions: List[str], state_dir: pathlib.Path,
                          env: Dict[str, str]) -> List[str]:
    """Translate existing reviewed script effects to Deno's invocation flags."""
    from ouroboros.tools.registry_guards import _resource_allowed

    # Script fs declares writes outside state; ordinary reads need no new
    # grant. Env authority is only the names actually passed after grants.
    flags = ["run", "--no-prompt", "--allow-read"]
    if env:
        flags.append("--allow-env=" + ",".join(key.replace(",", ",,") for key in sorted(env)))
    state_arg = str(state_dir).replace(",", ",,")
    flags.append("--allow-write" if "fs" in permissions else f"--allow-write={state_arg}")
    if "net" in permissions and _resource_allowed(ctx, "network"):
        flags.append("--allow-net")
    if not _resource_allowed(ctx, "network"):
        flags.append("--cached-only")  # Static imports must not fetch either.
    if "subprocess" in permissions:
        flags.append("--allow-run")
    return flags


def _run_go_skill(cmd: List[str], *, state_dir: pathlib.Path, **kwargs: Any) -> Tuple[int, bytes, bytes, bool, str]:
    """Compile then execute through the same bounded process owner.

    go run consumes .go-looking arguments and does not return the program's
    exit status. A private executable preserves both. Compilation and execution
    share the original timeout, and cleanup follows both owned child waits.
    """
    deadline = time.monotonic() + kwargs["timeout_sec"]
    env = dict(kwargs["env"])
    env.setdefault("GOCACHE", str(state_dir / "go-cache"))
    env.setdefault("GOPATH", str(state_dir / "go"))
    with build_dir(state_dir, "go-exec-") as directory:  # in the work domain when managed (``execution_domain``)
        executable = str(pathlib.Path(directory) / ("skill.exe" if os.name == "nt" else "skill"))
        compiled = _run_skill_subprocess(
            [cmd[0], "build", "-o", executable, cmd[1]], **{**kwargs, "env": env},
        )
        if compiled[0] != 0 or compiled[3]:
            return (*compiled, "compile")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout_sec"])
        executed = _run_skill_subprocess(
            [executable, *cmd[2:]],
            **{**kwargs, "timeout_sec": remaining, "on_spawn": None},
        )
        return (*executed, "execute")


def _record_skill_exec_dispatch(
    ctx: ToolContext,
    *,
    dispatch_id: str,
    skill_name: str,
    script_rel: str,
) -> str:
    """Disclose one successfully spawned script skill outside core metering."""

    bound = current_usage_scope()
    meta = getattr(ctx, "task_metadata", {})
    meta = meta if isinstance(meta, dict) else {}
    task_id = str(
        getattr(ctx, "task_id", "")
        or meta.get("task_id")
        or meta.get("subagent_task_id")
        or (bound.task_id if bound is not None else "")
        or ""
    )
    root_task_id = str(
        meta.get("root_task_id")
        or getattr(ctx, "root_task_id", "")
        or (bound.root_task_id if bound is not None else "")
        or task_id
        or ""
    )
    parent_task_id = str(
        meta.get("parent_task_id")
        or getattr(ctx, "parent_task_id", "")
        or (bound.parent_task_id if bound is not None else "")
        or ""
    )
    non_task_operation = not (task_id or root_task_id or parent_task_id)
    root_task_id = root_task_id or f"skill_exec:{skill_name}"
    task_id = task_id or root_task_id
    drive_root = pathlib.Path(
        str(
            meta.get("budget_drive_root")
            or getattr(ctx, "budget_drive_root", "")
            or (bound.drive_root if bound is not None else "")
            or getattr(ctx, "drive_root", "")
            or "."
        )
    ).resolve(strict=False)
    return record_unmetered_external_dispatch(
        dispatch_id,
        drive_root=drive_root,
        provider="external-skill",
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        category="external_skill",
        source=f"skill_exec:{skill_name}:{script_rel}",
        non_task_operation=non_task_operation,
    )


def _bound_timeout(requested_sec: Any) -> int:
    try:
        timeout = int(requested_sec)
    except (TypeError, ValueError):
        timeout = _DEFAULT_TIMEOUT_SEC
    if timeout <= 0:
        timeout = _DEFAULT_TIMEOUT_SEC
    return min(timeout, _HARD_TIMEOUT_CEILING_SEC)


def _cap(data: bytes, limit: int, label: str) -> str:
    text = data.decode("utf-8", errors="replace")
    if len(data) <= limit:
        return text
    return (
        text[:limit]
        + f"\n\n⚠️ OMISSION NOTE: skill_exec truncated {label} at "
        f"{limit} bytes (total {len(data)})."
    )


def _emit_skill_lifecycle_event(
    ctx: ToolContext,
    *,
    event_type: str,
    skill: str,
    script: str,
    exit_code: int | None = None,
    error: str = "",
) -> None:
    event = {
        "type": event_type,
        "ts": utc_now_iso(),
        "task_id": getattr(ctx, "task_id", "") or "",
        "skill": skill,
        "script": script,
    }
    if exit_code is not None:
        event["exit_code"] = int(exit_code)
    if error:
        event["error"] = str(error)
    event_queue = getattr(ctx, "event_queue", None)
    if event_queue is not None:
        try:
            event_queue.put_nowait(event)
            return
        except Exception:
            log.debug("Could not queue skill lifecycle event", exc_info=True)
    try:
        append_jsonl(pathlib.Path(ctx.drive_root) / "logs" / "events.jsonl", event)
    except Exception:
        log.debug("Could not append skill lifecycle event", exc_info=True)
    try:
        from ouroboros.event_bus import SKILL_LIFECYCLE, publish_event

        publish_event(SKILL_LIFECYCLE, event)
    except Exception:
        log.debug("Could not publish skill lifecycle event", exc_info=True)


def _render_skill_exec_result(
    ctx: ToolContext,
    *,
    payload: Dict[str, Any],
    stdout_bytes: bytes,
    stderr_bytes: bytes,
    overflowed: bool,
) -> str:
    skill_name = str(payload.get("skill") or "")
    script_rel = str(payload.get("script") or "")
    returncode = int(payload.get("exit_code") or 0)
    payload = {
        **payload,
        "output_overflow": overflowed,
        "stdout": _cap(stdout_bytes, _MAX_STDOUT_BYTES, "stdout"),
        "stderr": _cap(stderr_bytes, _MAX_STDERR_BYTES, "stderr"),
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if overflowed or returncode != 0:
        error = (
            "stdout/stderr byte cap exceeded"
            if overflowed
            else f"exited with code {returncode}"
        )
        _emit_skill_lifecycle_event(
            ctx,
            event_type="skill_exec_failed",
            skill=skill_name,
            script=script_rel,
            exit_code=int(returncode),
            error=error,
        )
        if overflowed:
            header = (
                f"⚠️ SKILL_EXEC_OVERFLOW: skill {skill_name!r} script {script_rel!r} "
                f"exceeded stdout/stderr byte caps (stdout<={_MAX_STDOUT_BYTES}B, "
                f"stderr<={_MAX_STDERR_BYTES}B). The output past them is lost, and a script still at work then was stopped."
            )
        else:
            header = (
                f"⚠️ SKILL_EXEC_FAILED: skill {skill_name!r} script "
                f"{script_rel!r} exited with code {returncode}."
            )
        return f"{header}\n\n{rendered}"
    _emit_skill_lifecycle_event(
        ctx,
        event_type="skill_exec_finished",
        skill=skill_name,
        script=script_rel,
        exit_code=0,
    )
    return rendered


def _resolve_script_path(
    skill_dir: pathlib.Path,
    script_rel: str,
    *,
    reviewed_paths: Optional[List[pathlib.Path]] = None,
) -> Optional[pathlib.Path]:
    rel = (script_rel or "").strip()
    if not rel or rel.startswith("/") or rel.startswith("~"):
        return None
    if ".." in pathlib.PurePosixPath(rel).parts:
        return None
    candidate = (skill_dir / rel).resolve()
    try:
        candidate.relative_to(skill_dir.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    if reviewed_paths is not None:
        reviewed = {p.resolve() for p in reviewed_paths}
        if candidate not in reviewed:
            return None
    return candidate


def _skill_tool_preflight(
    ctx: ToolContext,
    binding: ResolvedResourceBinding | None = None,
) -> Optional[str]:
    if binding is not None:
        return None
    repo_path = get_skills_repo_path()
    if repo_path:
        return None
    if discover_skills(canonical_data_root(ctx), repo_path=""):
        return None
    return (
        "⚠️ SKILLS_UNAVAILABLE: No skills are installed. skill_search finds one in the connected sources and "
        "skill_install installs it by its id; a local folder is connected in Extensions → Sources."
    )


@completed_local_read
def _handle_list_skills(ctx: ToolContext, *, name: str = "", offset: int = 0,
                        snapshot: str = "") -> str:
    try:
        root = canonical_data_root(ctx)
        payload = list_skills_payload(summarize_skills(root), name=name, offset=offset, snapshot=snapshot, drive_root=root)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (list_skills): {exc}"
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if payload.get("found") is False:  # a completed lookup, not a failed read
        return _publish_tool_result(ctx, ToolResult(status="ok", code="LEGACY_WARNING", text=text))
    return text


def _record_rules_out_unavailability(drive_root: pathlib.Path, record_id: str) -> bool:
    from ouroboros import review_ledger as ledger

    if not record_id:
        return False
    try:
        record = ledger.load_record(drive_root, record_id)
    except ValueError:
        return True
    return bool(record) and (record.get("state") != "settled"
                             or (record.get("verdict") or {}).get("aggregate") in ("PASS", "FAIL"))


def _earlier_feedback(drive_root: pathlib.Path, skill_name: str, review_state: Any, content_hash: str,
                      review_reference: Any) -> tuple[bool, Dict[str, Any], str]:
    """Prefer a validated terminal result for these files; keep the earlier-feedback fallback."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_custody import _row_is_pending
    from ouroboros.skill_review_runner import _read_review_job, review_job_state_path
    from ouroboros.tools.review_skill import settled_skill_records, skill_record_rows

    basis = {"surface": "skill", "basis": "reviewed", "content_hash": review_state.reviewed_content_hash or review_state.content_hash}
    refusal = ("SKILL_REVIEW_ERROR: author finish needs prior reviewer feedback or the exact review_reference "
               "returned by a terminal review that formed no verdict (quorum failed, nothing dispatched) or gave "
               "partial feedback. A review still running is not unavailable.")

    def earlier() -> tuple[bool, Dict[str, Any], str]:
        prior = (review_state.status != "pending" and review_state.review_profile != "owner_attested"
                 and bool(review_state.findings or review_state.raw_actor_records or review_state.raw_result))
        return (True, basis, "") if prior or settled_skill_records(drive_root, skill_name, limit=1) else (False, basis, refusal)

    supplied = review_reference if isinstance(review_reference, dict) else {}
    reference = str(supplied.get("record_id") or supplied.get("job_id") or "")
    supplied_hash = str(supplied.get("content_hash") or "")
    previous = earlier() if not reference or supplied_hash != content_hash else None
    if not reference or not supplied_hash or (previous and previous[0]):
        return previous or earlier()
    job = _read_review_job(review_job_state_path(drive_root, skill_name))
    if (reference in (str(job.get("job_id") or ""), str(job.get("record_id") or "")) and job.get("finished_at")
            and job.get("skill") == skill_name and str(job.get("content_hash") or "") == supplied_hash
            and job.get("status") in {"completed", "succeeded", "failed", "interrupted", "cancelled", "timeout"}
            and job.get("review_status") in {"pending", "failed", "interrupted", "cancelled", "timeout"}):
        record_id = str(job.get("record_id") or "")
        if _record_rules_out_unavailability(drive_root, record_id):
            return previous or earlier()
        actors = ([actor for actor in (review_state.raw_actor_records or []) if isinstance(actor, dict)]
                  if review_state.status == "pending" and review_state.content_hash == supplied_hash
                  and (not record_id or review_state.record_id == record_id) else [])
        feedback = [item for actor in actors for item in (actor.get("parsed_items") or [])
                    if isinstance(item, dict) and item.get("verdict") in {"PASS", "FAIL"}]
        if not feedback and any(_row_is_pending(actor) for actor in actors):
            return previous or earlier()
        found = {"surface": "skill", "basis": "partial_feedback" if feedback else "unavailable",
                 **{key: job[key] for key in ("job_id", "content_hash", "status", "review_status", "finished_at")},
                 **({"record_id": record_id} if record_id else {})}
        if feedback:
            found["feedback"] = feedback
        return True, found, ""
    for row in skill_record_rows(drive_root, skill_name, limit=50):
        try:
            record = ledger.load_record(drive_root, str(row.get("record_id") or "")) or {}
        except ValueError:
            continue
        job_id = str(((record.get("brief") or {}).get("skill") or {}).get("job_id") or "")
        if reference not in (str(record.get("record_id") or ""), job_id):
            continue
        aggregate = str((record.get("verdict") or {}).get("aggregate") or "")
        if (record.get("state") != "settled" or aggregate in ("PASS", "FAIL")
                or record.get("surface") != "skill" or (record.get("subject") or {}).get("skill") != skill_name
                or str((record.get("subject") or {}).get("tree_sha") or "") != supplied_hash):
            continue
        return True, {"surface": "skill", "basis": "unavailable", "record_id": str(record.get("record_id") or ""),
                      "job_id": job_id, "content_hash": supplied_hash, "status": "completed",
                      "review_status": "pending", "finished_at": str(record.get("ts") or "")}, ""
    return previous or earlier()


def _author_finish_existing_skill_review(
    ctx: ToolContext,
    binding: ResolvedResourceBinding,
    skill_name: str,
    *,
    disposition: str,
    rationale: str,
    review_reference: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Record author finish without buying a new panel.

    Outside Cyber Pro it needs earlier feedback (a verdict in review.json or a settled skill record with findings)
    or a returned terminal reference of a review that formed no verdict, plus a passing current preflight;
    Cyber may continue with either missing or failed. Critic facts stay intact; only the author record
    binds the newly accepted bytes.
    """
    from ouroboros.review_records import RECORDED_REVIEW_AUTHORITY, build_author_disposition
    from ouroboros.skill_install_record import ACTIVATION_UNSETTLED, activation_blocks_setup
    from ouroboros.skill_loader import load_review_state, save_review_state
    from ouroboros.skill_review import _run_deterministic_preflight
    from ouroboros.skill_review_output import saved_skill_review_display
    from ouroboros.tools.review_helpers import cyber_review_authority

    drive_root = binding.state_drive_root
    if activation_blocks_setup(drive_root, skill_name):
        return {"ok": False, "error": _skill_review_refusal(ctx, "LEGACY_BLOCKED", ACTIVATION_UNSETTLED)}
    cyber = cyber_review_authority()
    loaded = load_bound_skill(binding)
    if loaded is None:
        return {"error": _skill_review_refusal(ctx, "LEGACY_UNAVAILABLE", "SKILL_REVIEW_ERROR: selected skill is unavailable for author finish.")}
    current_hash = _payload_hash(loaded)
    review_state = load_review_state(drive_root, skill_name, skill_type=loaded.manifest.type, skill_dir=loaded.skill_dir)
    feedback, basis, refusal = _earlier_feedback(drive_root, skill_name, review_state, current_hash, review_reference)
    if not feedback and not cyber:
        return {"error": _skill_review_refusal(ctx, "TOOL_ARG_ERROR", refusal)}
    try:
        author_record = build_author_disposition(
            disposition=disposition,
            rationale=rationale,
            subject_hash=current_hash,
            reviewer_signal=review_state.status,
            enforcement=RECORDED_REVIEW_AUTHORITY,
        )
    except ValueError as exc:
        return {"error": _skill_review_refusal(ctx, "TOOL_ARG_ERROR", f"SKILL_REVIEW_ERROR: {exc}")}
    previous_hash = str(review_state.reviewed_content_hash or review_state.content_hash or "")
    preflight_facts = None
    # Current preflight is independent evidence; Cyber may continue with its failure, nothing else may.
    preflight = _run_deterministic_preflight(
        ctx, drive_root, loaded, current_hash, persist=False, binding=binding,
    )
    if preflight is not None and not cyber:
        return {"error": _skill_review_refusal(ctx, "TOOL_ERROR", "SKILL_REVIEW_ERROR: deterministic preflight did not pass for the current payload.")}
    if preflight is not None:
        preflight_facts = {"content_hash": current_hash, "status": preflight.status,
                           "findings": list(preflight.findings or []), "error": preflight.error}
        append_jsonl(ctx.drive_logs() / "events.jsonl", {
            "ts": utc_now_iso(), "type": "skill_review_author_preflight",
            "skill_name": skill_name, "decision_authority": "cyber_pro", **preflight_facts,
        })
    basis["preflight"] = {"content_hash": current_hash, "status": "failed" if preflight_facts is not None else "pass"}
    author_record["review_reference"] = basis
    review_state.author_disposition = author_record
    save_review_state(drive_root, skill_name, review_state)
    from ouroboros.review_overrides import note_skill_over_review
    from ouroboros.skill_dependencies import ensure_skill_dependencies
    from ouroboros.skill_lifecycle_actions import grant_consent_on_admission  # the secret form's waiting allow
    from ouroboros.skill_loader import auto_grant_if_enabled
    from ouroboros.skill_review_runner import _reconcile_extension_payload

    loaded.review = review_state
    auto_grant_if_enabled(drive_root, loaded)
    deps_status, deps_error = ensure_skill_dependencies(drive_root, loaded)
    def setup():  # the ordinary reload, unless the waiting allow just turned it on (one setup)
        return _reconcile_extension_payload(ctx, skill_name, drive_root=drive_root, repo_path=None, binding=binding) if loaded.manifest.is_extension() else {}
    extension = grant_consent_on_admission(drive_root, skill_name, expected_skill=loaded, deps_result=(deps_status, deps_error), normal_setup=setup)
    extension = setup() if extension is None else extension
    if (load_bound_skill(binding) or loaded).enabled:  # on now, and accepted by its author without a passed review: named on the work's card
        note_skill_over_review(ctx, skill_name, review_state.gate_for(current_hash), "author_finish")
    return saved_skill_review_display(drive_root, {
        "skill_name": skill_name,
        "status": review_state.status,
        "content_hash": current_hash,
        "findings": list(review_state.findings or []),
        "reviewer_models": list(review_state.reviewer_models or []),
        "raw_actor_records": list(review_state.raw_actor_records or []),
        "raw_result": review_state.raw_result,
        "advisory_result": dict(review_state.advisory_result or {}),
        "author_disposition": author_record,
        "reviewed_content_hash": previous_hash,
        "record_id": review_state.record_id,
        "deps_status": deps_status, "deps_error": deps_error, "extension": extension,
        "review_stale": review_state.is_stale_for(current_hash),
        "review_gate": review_state.gate_for(current_hash),
        **({"author_preflight": preflight_facts} if preflight_facts is not None else {}),
    })


def _review_attempt_index(drive_root: pathlib.Path, skill_name: str, content_hash: str) -> int:
    """How many reviews this exact snapshot has had (the rendered block's attempt ordinal): the skill's
    ledger records at this hash plus the rows an earlier version appended."""
    from ouroboros.skill_review_history import load_history
    from ouroboros.tools.review_skill import skill_record_rows

    if not content_hash:
        return 1
    rows = skill_record_rows(drive_root, skill_name, limit=200)
    legacy = load_history(drive_root, skill_name, limit=0)
    count = sum(1 for row in rows if str((row.get("subject") or {}).get("tree_sha") or "") == content_hash)
    count += sum(1 for row in legacy if str(row.get("content_hash") or "") == content_hash)
    return max(1, count)


def _handle_review_skill(
    ctx: ToolContext,
    skill: str = "",
    review_rebuttal: str | None = None,
    author_disposition: str = "",
    author_rationale: str = "",
    review_reference: Optional[Dict[str, Any]] = None,
    reviewers: Optional[List[str]] = None, reason: str | None = None,
    _resolved_binding: ResolvedResourceBinding | None = None,
    continue_seats: Optional[List[Dict[str, Any]]] = None,
    candidate: Optional[Dict[str, Any]] = None,
    **_kwargs: Any,
) -> str:
    skill_name = str(skill or "").strip()
    if not skill_name:
        return _skill_review_refusal(ctx, "TOOL_ARG_ERROR", "⚠️ SKILL_REVIEW_ERROR: 'skill' argument is required.")
    try:
        read_only = skill_review_reference_only(
            review_reference=review_reference, continue_seats=continue_seats, author_disposition=author_disposition,
            author_rationale=author_rationale, review_rebuttal=review_rebuttal, reviewers=reviewers, reason=reason,
            candidate=candidate)
        if candidate is not None:
            from ouroboros.skill_review import review_candidate_tool

            return review_candidate_tool(ctx, skill_name, candidate, source_binding=_resolved_binding, reviewers=reviewers,
                                         reason=reason, review_rebuttal=review_rebuttal or "")
        binding = _resolved_binding or build_resolved_resource_binding(
            ctx, root="skill_payload", operation="review", path=".",
            skill_name=skill_name, review_reference_only=read_only,
        )
    except BindingRefused as exc:
        return _publish_tool_result(ctx, exc.result)
    except Exception as exc:
        return f"⚠️ SKILL_REVIEW_ERROR: {exc}"
    err = _skill_tool_preflight(ctx, binding)
    if err:
        return err
    author_value = str(author_disposition or "").strip().lower()
    author_reason = " ".join(str(author_rationale or "").split()).strip()
    ref_id = (review_reference.get("record_id") or review_reference.get("job_id")) if isinstance(review_reference, dict) else None
    if isinstance(ref_id, str) and ref_id and not read_only:
        from ouroboros.review_ledger import ledger_root, load_record

        try:
            detached = is_candidate_review(load_record(ledger_root(ctx), ref_id))
        except (ValueError, OSError) as exc:
            return _skill_review_refusal(ctx, "TOOL_ARG_ERROR", f"The supplied review reference cannot be resolved: {exc}")
        if detached:
            return _skill_review_refusal(ctx, "TOOL_ARG_ERROR", "A candidate reference only supports free readback or separate activation.")
    if author_value or author_reason:
        from ouroboros.skill_review import render_skill_review_block

        if author_value not in {"accepted", "rejected", "partial", "deferred"} or not author_reason:
            return _skill_review_refusal(ctx, "TOOL_ARG_ERROR", "⚠️ SKILL_REVIEW_ERROR: explicit author finish requires a valid disposition and rationale.")
        from ouroboros.skill_source_install import run_in_lane
        # Re-load and qualify the binding AFTER waiting for the lane, before any author-state write.
        finished = run_in_lane(binding.state_drive_root, "review", skill_name, lambda: _author_finish_existing_skill_review(
            ctx, binding, skill_name, disposition=author_value, rationale=author_reason, review_reference=review_reference))
        if finished is None:
            return _skill_review_refusal(ctx, "LEGACY_UNAVAILABLE", "⚠️ SKILL_REVIEW_ERROR: author finish could not bind the selected skill revision.")
        if finished.get("error"):
            return str(finished["error"])
        markdown = render_skill_review_block(
            finished, attempt_idx=_review_attempt_index(binding.state_drive_root, skill_name, str(finished.get("content_hash") or "")),
            ledger=binding.state_drive_root)
        return markdown + (
            f"\n\nReviewer hash: {finished['reviewed_content_hash']}; author hash: {finished['content_hash']}."
            f"\n{finished['review_gate']['summary']} Dependencies: {finished['deps_status']} {finished['deps_error']}"
            "\nAuthor finish recorded for the current hash; raw reviewer findings and "
            "the prior reviewer signal remain unchanged. No reviewer PASS was fabricated."
        )
    if read_only:
        from ouroboros.skill_review import read_skill_review

        return read_skill_review(ctx, skill_name, review_reference, binding=binding)
    return _review_installed_skill(ctx, skill_name, binding, review_reference, continue_seats, review_rebuttal,
                                   reviewers, reason)


@review_invocation
def _review_installed_skill(ctx, skill_name, binding, review_reference, continue_seats, review_rebuttal, reviewers, reason):
    from ouroboros import review_pause
    from ouroboros.skill_review import render_skill_review_block
    from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking

    def _review_with_optional_rebuttal(review_ctx: ToolContext, review_name: str):
        if continue_seats is not None:  # the exact recorded review's chosen stopped seats, never today's bytes
            from ouroboros.skill_review import continue_skill_review
            return continue_skill_review(review_ctx, review_name, reference=review_reference,
                                         continue_seats=continue_seats, _resolved_binding=binding)
        return _review_skill_impl(review_ctx, review_name, review_rebuttal=str(review_rebuttal or ""), _resolved_binding=binding)

    # The tool's interactive author may leave the wave on an addressed message (owner, 13.10: it waits but
    # hears): the reviewers continue, the lifecycle settles later, and the same call collects at $0.
    requested_record = review_reference if isinstance(review_reference, dict) else {}
    with review_pause.receptive_author(review_pause.receptive_binding(ctx, report_running=True)):
        payload = run_skill_review_lifecycle_blocking(
            ctx,
            skill_name,
            source="tool", reviewers=reviewers, reason=reason or "",
            review_impl=_review_with_optional_rebuttal,
            requested_reference=requested_record if continue_seats is not None else None,
            _resolved_binding=binding,
        )
    drive_root = binding.state_drive_root
    content_hash = str(payload.get("content_hash") or "")
    if payload.get("rejoin_record") and not review_rebuttal and continue_seats is None:
        from ouroboros.skill_review import read_skill_review

        ref = {key: payload[key] for key in ("record_id", "job_id", "content_hash")}
        return read_skill_review(ctx, skill_name, ref, binding=binding, rejoin=True)
    if not (ctx._left_review_wait or payload.get("paid") or payload.get("reused")):
        begin_review_wait(ctx)  # a refusal or another author's job chose no wait
    markdown = render_skill_review_block(payload, attempt_idx=_review_attempt_index(drive_root, skill_name, content_hash),
                                         ledger=drive_root)
    # The rendered block above already contains every finding (items x reviewers, full reasons, fix
    # suggestions) — that is what the agent needs; forensic records stay on disk in review.json and the
    # review ledger (Skills page + on-demand reads).
    if payload.get("pending"):
        from ouroboros.skill_review_runner import _iso_age_sec

        progress = payload.get("progress") or {}
        rounds = progress.get("rounds")
        elapsed = f", started {int(_iso_age_sec(payload['started_at']))}s ago" if payload.get("started_at") else ""
        rounds_text = f"{rounds} round{'s' if rounds != 1 else ''}" if rounds is not None else "round count unavailable"
        markdown += f"\n\nThe review is still running ({rounds_text}{elapsed}). "
        if payload.get("other_author"):
            return markdown + "The task that started it can collect its result for free."
        markdown += ("To read this version at $0, pass its Review reference to skill_review as review_reference. "
                     "Setup resumes automatically if this job finishes and the installed files pass the review gate. "
                     "Only the original task can retry a continuation with the same review_reference and continue_seats. "
                     "A manual review in Skills may start a new paid review. "
                     "Repeating the original call can buy a new review if the files changed or the last review had no verdict. "
                     "If the review settles while this task runs, you may get a notice. The outcome stays in its record.")
    if payload.get("awaiting_checkpoint"):
        return markdown + "\n\nCheck again after the review starts for its reference."
    if payload.get("job_id") and payload.get("content_hash"):
        # A continuation job collects the original author's record. Its new job ID
        # identifies this lifecycle invocation, while the exact record remains readable.
        keys = ("content_hash", "record_id") if continue_seats is not None and payload.get("record_id") else (
            "job_id", "content_hash", "record_id")
        reference = {key: payload[key] for key in keys if payload.get(key)}
        markdown += "\n\nReview reference: " + json.dumps(reference, sort_keys=True)
        if payload.get("record_id") and payload.get("continuable_seats"):  # a stopped seat continues only by this choice
            markdown += ("\n\nContinuable stopped seats (skill_review(skill, review_reference=that reference, continue_seats="
                         "[{seat_id, operation_id}])): " + json.dumps(payload["continuable_seats"], sort_keys=True))
    if gaps := payload.get("continuation_unavailable"):
        markdown += "\n\nUnavailable stopped seats: " + json.dumps(gaps, sort_keys=True)
    if refusal_code := payload.get("dispatch_refusal_code"):
        return _skill_review_refusal(ctx, refusal_code, markdown)
    return markdown


def _skill_deps_exec_block(drive_root: pathlib.Path, loaded: Any) -> str:
    deps_status, reason = _skill_deps_not_ready(drive_root, loaded)
    if not reason:  # ready, yet never another interpreter without its packages; a failed check runs nothing
        python = str(getattr(loaded.manifest, "runtime", "") or "").strip().lower() in {"python", "python3"}
        unusable = python and unusable_python_env(drive_root, loaded)
        return (f"⚠️ SKILL_EXEC_BLOCKED: skill {loaded.name!r} declares Python packages, but their environment does not "
                f"run on this host's Python ({unusable}); toggle_skill enabled=true re-points or reinstalls it.") if unusable else ""
    return (
        f"⚠️ SKILL_EXEC_BLOCKED: skill {loaded.name!r} isolated "
        f"dependencies are not ready (status={deps_status!r}). "
        "toggle_skill enabled=true installs them (no review is needed for packages); then execute."
    )


def _non_executable_review_message(prefix: str, skill_name: str, status: str, *, stale: bool = False,
                                   gate: Dict[str, Any] | None = None, strict_review: bool = False) -> str:
    gate = gate or skill_review_gate(status, stale=stale)
    normalized_status = normalize_skill_review_status(status)
    stale_note = f", stale={stale}" if stale else ""
    return (
        f"⚠️ {prefix}: skill {skill_name!r} review status is {normalized_status!r}{stale_note}, "
        f"not executable ({gate['blocking_reason']}). "
        f"Execution needs {executable_review_requirement(gate, strict_review=strict_review)}. "
        f"{gate['summary']}"
    )


def _non_text_script_refusal(script_path: pathlib.Path, script_rel: str) -> str:
    """Execution-seam guard (#447 X4): review admission carries non-UTF-8
    payload files as DESCRIPTORS instead of hard-blocking them, so the exec
    layer independently refuses to hand a non-text blob (a zipapp/PK archive
    renamed to a declared script name) to an interpreter. A declared script is
    a reviewed TEXT artifact by contract. Returns the typed refusal or ""."""
    try:
        # Decode the WHOLE file: a 64 KiB prefix check would pass a script with
        # a binary tail (and falsely refuse a multibyte char straddling the
        # boundary). The file is about to be executed anyway — one full read
        # here is not the expensive part.
        script_path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return (
            f"⚠️ SKILL_EXEC_ERROR: script {script_rel!r} is not valid UTF-8 "
            "text; declared skill scripts are reviewed text artifacts and a "
            "binary blob cannot be executed through skill_exec."
        )
    return ""


def _extension_not_executable_message(loaded: Any, drive_root: pathlib.Path) -> str:
    """Name this process's registration, not an unobserved server start."""
    try:
        from ouroboros.extension_loader import runtime_state_for_loaded_skill

        live = runtime_state_for_loaded_skill(loaded, drive_root)
    except Exception:
        log.debug("skill_exec extension liveness lookup failed", exc_info=True)
        live = {}
    process = str(live.get("process") or "unknown")
    facts = (
        f"live_loaded={bool(live.get('live_loaded'))}, "
        f"desired_live={bool(live.get('desired_live'))}, "
        f"reason={str(live.get('reason') or 'unknown')!r}, "
        f"process={process!r}"
    ) if live else "unavailable"
    if live.get("load_error"):
        facts += f", load_error={str(live.get('load_error'))!r}"
    server_note = ("This worker does not observe the server's background companion state; ``list_skills`` "
                   "shows the companion failures the server last recorded. " if process == "worker" else "")
    return (
        f"⚠️ SKILL_EXEC_EXTENSION: skill {loaded.name!r} is a "
        "type=extension plugin and does not execute through the "
        f"subprocess substrate. Runtime state in this process: {facts}. {server_note}"
        "Inspect local registrations via ``ouroboros.extension_loader.snapshot()``. Use its "
        "provider-safe ``ext_<len>_<token>_*`` tools, "
        "``/api/extensions/<skill>/...`` routes, or provider-safe "
        "extension WebSocket handlers instead."
    )


def _grant_refusal(skill_name: str, grants: Dict[str, Any]) -> str:
    """The refusal while the owner has not granted what blocks these bytes, with the cause when the grant is an earlier
    version's (``grant_gap_sentence``); pending custom keys alone do not block."""
    from ouroboros.skill_grant_follow import blocking_lists

    missing_core, missing_permissions = blocking_lists(grants)
    if not (missing_core or missing_permissions):
        return ""
    requested = []
    if missing_core:
        requested.append(f"Settings keys {missing_core}")
    if missing_permissions:
        requested.append(f"permissions {missing_permissions}")
    cause = grant_gap_sentence(grants)
    return (
        "⚠️ SKILL_EXEC_GRANT_REQUIRED: skill "
        f"{skill_name!r} requests {' and '.join(requested)}. "
        "Its review gate already permits these bytes; grant them on its card in Extensions → Skills before execution."
        + (f" {cause}" if cause else "")
    )


def _handle_skill_exec(
    ctx: ToolContext,
    skill: str = "",
    script: str = "",
    args: Optional[List[str]] = None,
    **_kwargs: Any,
) -> str:
    skill_name = str(skill or "").strip()
    script_rel = str(script or "").strip()
    if not skill_name or not script_rel:
        return "⚠️ SKILL_EXEC_ERROR: both 'skill' and 'script' are required."
    from ouroboros.extension_registry_state import skill_use_lease

    drive_root = canonical_data_root(ctx)
    with ExitStack() as stack:
        refusal = stack.enter_context(skill_use_lease(drive_root, skill_name))
        if refusal:
            detail = ("Replacement is in progress; retry after it finishes."
                      if refusal == "skill_replacement_in_progress" else "Could not coordinate access to its payload.")
            return _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED",
                text=f"⚠️ SKILL_EXEC_BLOCKED: skill {skill_name!r}: {detail} ({refusal})",
                meta={"reason_code": refusal, "operation_outcome": "completed_no_effect"}))
        lease = _ScriptPayloadLease(stack.pop_all())
        try:
            return _execute_skill_script(ctx, drive_root, skill_name, script_rel, args, lease)
        finally:
            lease.release()


def _execute_skill_script(ctx: ToolContext, drive_root: pathlib.Path, skill_name: str, script_rel: str,
                          args: Optional[List[str]], payload_lease: _ScriptPayloadLease) -> str:
    err = _skill_tool_preflight(ctx)
    if err:
        return err

    from ouroboros.skill_install_record import ACTIVATION_UNSETTLED, activation_blocks_setup

    if activation_blocks_setup(drive_root, skill_name):
        return f"⚠️ SKILL_EXEC_BLOCKED: {ACTIVATION_UNSETTLED}"
    loaded = find_skill(drive_root, skill_name)
    if loaded is None:
        return f"⚠️ SKILL_EXEC_ERROR: no installed skill is named {skill_name!r}; list_skills shows them."
    if loaded.load_error:
        return (
            f"⚠️ SKILL_EXEC_ERROR: skill {skill_name!r} manifest is broken "
            f"({loaded.load_error}). Fix the skill package and re-review."
        )
    if loaded.manifest.is_extension():
        return _extension_not_executable_message(loaded, drive_root)
    if not loaded.manifest.is_script():
        return (
            f"⚠️ SKILL_EXEC_ERROR: skill {skill_name!r} has type "
            f"{loaded.manifest.type!r}. Only 'script' skills run through skill_exec."
        )
    if not loaded.enabled:
        return (
            f"⚠️ SKILL_EXEC_BLOCKED: skill {skill_name!r} is disabled. "
            "Enable it after review in Extensions → Skills or via "
            "the dedicated enable tool."
        )
    conflict = skill_conflict_status(loaded, discover_skills(drive_root), drive_root=drive_root)
    if conflict:
        names = list(conflict.get("skills") or [])
        return (
            f"⚠️ SKILL_EXEC_BLOCKED: skill {skill_name!r} conflicts with "
            f"enabled skills {names}. Disable the conflicting skill first."
        )
    try:
        current_hash = _payload_hash(loaded)
    except SkillPayloadUnreadable as exc:
        return (
            f"⚠️ SKILL_EXEC_ERROR: skill {skill_name!r} payload became unreadable "
            f"({exc}). Fix the skill package and re-run skill_review before "
            "executing."
        )
    stale = loaded.review.is_stale_for(current_hash)
    gate = loaded.review.gate_for(current_hash)
    strict_review = bool((getattr(loaded.review, "acceptance", None) or {}).get("strict_review"))
    if stale and not gate["executable_review"]:
        return (
            f"⚠️ SKILL_EXEC_BLOCKED: skill {skill_name!r} was edited since "
            f"the last review. Execution needs {executable_review_requirement(gate, strict_review=strict_review)}."
        )
    if not gate["executable_review"]:
        return _non_executable_review_message("SKILL_EXEC_BLOCKED", skill_name, loaded.review.status, stale=stale,
                                              gate=gate, strict_review=strict_review)
    deps_block = _skill_deps_exec_block(drive_root, loaded)
    if deps_block:
        return deps_block

    runtime = (loaded.manifest.runtime or "").strip().lower()
    runtime_binary, runtime_unavailable_reason = _resolve_runtime_binary(runtime)
    try:
        from ouroboros.marketplace.isolated_deps import python_runtime_binary
        if runtime in {"python", "python3"}:
            isolated = python_runtime_binary(loaded.skill_dir)
            runtime_binary = str(isolated) if isolated is not None else runtime_binary
    except Exception:
        log.debug("Could not resolve isolated Python runtime", exc_info=True)
    runtime_unavailable = ""
    if runtime_binary is None:
        reason = (f"is not in the allowlist {sorted(_ALLOWED_RUNTIMES)}" if runtime not in _ALLOWED_RUNTIMES
                  else "has no available binary on PATH")
        runtime_unavailable = (
            f"⚠️ SKILL_EXEC_ERROR: skill {skill_name!r} declared runtime {runtime!r} {reason}."
            + (f" ({runtime_unavailable_reason})" if runtime_unavailable_reason else "")
        )
        from ouroboros.node_runtime import pinned_node_wait

        if runtime != "node" or not pinned_node_wait()[1]:  # waiting for the pin's Node: refused after the checks below
            return runtime_unavailable

    def _canonical_declared_path(name: str) -> Optional[pathlib.Path]:
        if "/" in name or name.startswith("."):
            return _resolve_script_path(loaded.skill_dir, name)
        return _resolve_script_path(loaded.skill_dir, f"scripts/{name}")

    declared_scripts: List[pathlib.Path] = []
    declared_by_name: Dict[str, pathlib.Path] = {}
    for entry in loaded.manifest.scripts or []:
        if not isinstance(entry, dict):
            continue
        declared_name = str(entry.get("name") or "").strip()
        if not declared_name:
            continue
        canonical = _canonical_declared_path(declared_name)
        if canonical is None:
            continue
        if canonical not in declared_scripts:
            declared_scripts.append(canonical)
        declared_by_name[declared_name] = canonical
        if "/" not in declared_name:
            declared_by_name[f"scripts/{declared_name}"] = canonical

    script_path: Optional[pathlib.Path] = declared_by_name.get(script_rel.strip())
    if script_path is None:
        script_path = _resolve_script_path(
            loaded.skill_dir, script_rel, reviewed_paths=declared_scripts
        )
    if script_path is None:
        return (
            f"⚠️ SKILL_EXEC_ERROR: script {script_rel!r} is not a declared "
            "script for this skill. Only names listed under the manifest's "
            "``scripts:`` array can execute via skill_exec (assets/* and "
            "SKILL.md body are reviewed content but not executable payload). "
            "Add the script to the manifest and re-run skill_review."
        )

    if (non_text := _non_text_script_refusal(script_path, script_rel)):
        return non_text
    cmd = [runtime_binary, str(script_path)]
    if args is None:
        extra_args: List[Any] = []
    elif isinstance(args, str):
        return (
            "⚠️ SKILL_EXEC_ERROR: 'args' must be a list of scalar "
            "strings/numbers, not a single string. Wrap as ['alpha'] "
            "for a one-element argv."
        )
    elif isinstance(args, (list, tuple)):
        extra_args = list(args)
    else:
        return (
            "⚠️ SKILL_EXEC_ERROR: 'args' must be a list of scalar "
            f"strings/numbers. Got {type(args).__name__}={args!r}."
        )
    for arg in extra_args:
        if not isinstance(arg, (str, int, float)) or isinstance(arg, bool):
            return (
                "⚠️ SKILL_EXEC_ERROR: args must be a list of scalar "
                f"strings/numbers. Element {arg!r} ({type(arg).__name__}) "
                "is not allowed."
            )
        cmd.append(str(arg))

    timeout = _bound_timeout(loaded.manifest.timeout_sec)

    state_dir = skill_state_dir(drive_root, loaded.name)
    grants = grant_status_for_skill(drive_root, loaded)
    refusal = _grant_refusal(loaded.name, grants)
    if refusal:
        return refusal
    if runtime_unavailable:  # only a call that would run asks for the pin's Node (single-flight), then waits for it
        from ouroboros.server_boot import request_pinned_node

        request_pinned_node()
        return runtime_unavailable
    env = _scrub_env(
        manifest_env_keys=list(loaded.manifest.env_from_settings or []),
        skill_state_dir_path=state_dir,
        skill_name=loaded.name, drive_root=drive_root,
        granted_keys=list(grants.get("granted_keys") or []),
    )
    try:
        from ouroboros.marketplace.isolated_deps import augment_env_for_skill_deps

        env = augment_env_for_skill_deps(env, loaded.skill_dir)
    except Exception:
        log.debug("Could not augment skill env with isolated dependencies", exc_info=True)
    if runtime in {"python", "python3"}:
        env["PYTHONIOENCODING"] = PYTHON_STDIO_ENCODING

    if runtime == "deno":
        cmd = [runtime_binary, *_deno_permission_args(ctx, loaded.manifest.permissions, state_dir, env), *cmd[1:]]

    # E2BIG hygiene (C5): byte-accurate argv+env budget against the REAL exec
    # environment, checked before spawn (type validation above only proves the
    # args are scalars). No automatic file/stdin fallback — a skill accepts
    # bulk input via files only when its own manifest says so — so an
    # over-budget call is a typed refusal pointing at the skill's file inputs.
    from ouroboros.argv_budget import argv_budget_excess

    _argv_excess = argv_budget_excess(cmd, env=env)
    if _argv_excess:
        return (
            f"⚠️ SKILL_EXEC_ARGV_TOO_LARGE: refusing to spawn {loaded.name!r}: "
            f"{_argv_excess} Write bulk payloads to a file the skill reads "
            "instead of passing them as args."
        )

    # TOCTOU narrowing: re-hash the payload immediately before spawn. The
    # gate-time hash above ran before grants/env/deps resolution — a write
    # landing in that window would execute unreviewed code under a PASS verdict.
    try:
        spawn_hash = _payload_hash(loaded)
    except SkillPayloadUnreadable as exc:
        return (
            f"⚠️ SKILL_EXEC_ERROR: skill {skill_name!r} payload became unreadable "
            f"right before execution ({exc})."
        )
    if spawn_hash != current_hash:
        return (
            f"⚠️ SKILL_EXEC_BLOCKED: skill {skill_name!r} payload changed between "
            "the review-freshness check and execution. Re-run skill_review."
        )

    dispatch_id = f"skill_exec:{uuid.uuid4().hex}"
    model_capable = any(str(env.get(key) or "").strip() for key in MODEL_PROVIDER_CREDENTIAL_KEYS)
    if activation_blocks_setup(drive_root, loaded.name):
        return f"⚠️ SKILL_EXEC_BLOCKED: {ACTIVATION_UNSETTLED}"
    try:
        cmd, launch_dir, env = work_launch(drive_root, loaded, spawn_hash, cmd, env, runtime)
        process_options = dict(
            cwd=launch_dir, env=env, timeout_sec=timeout,
            stdout_cap=_MAX_STDOUT_BYTES, stderr_cap=_MAX_STDERR_BYTES,
            payload_lease=payload_lease, stop=turn_stop_reader(ctx),
            on_spawn=((
                lambda: _record_skill_exec_dispatch(
                    ctx,
                    dispatch_id=dispatch_id,
                    skill_name=loaded.name,
                    script_rel=script_rel,
                )
            ) if model_capable else None),
        )
        if runtime == "go":
            returncode, stdout_bytes, stderr_bytes, overflowed, phase = _run_go_skill(
                cmd, state_dir=state_dir, **process_options,
            )
        else:
            returncode, stdout_bytes, stderr_bytes, overflowed = _run_skill_subprocess(cmd, **process_options)
            phase = "execute"
    except (subprocess.TimeoutExpired, CommandStopped, OSError) as exc:
        return _skill_execution_failure(ctx, loaded.name, script_rel, runtime_binary, timeout, exc)

    return _render_skill_exec_result(ctx, payload={
            "skill": loaded.name,
            "script": script_rel,
            "runtime": runtime,
            "runtime_phase": phase,
            "content_hash": spawn_hash,
            "exit_code": int(returncode),
            "timeout_sec": timeout, **({"not_passed": fact} if (fact := pending_fact(grants)) else {}),
        },
        stdout_bytes=stdout_bytes, stderr_bytes=stderr_bytes, overflowed=overflowed,
    )


def _skill_execution_failure(ctx, skill_name, script_rel, runtime_binary, timeout, exc):
    """Publish the execution failure and retain any observed output, including uncertain group cleanup."""
    from ouroboros.work_domain import WorkDomainUnsettled

    if isinstance(exc, subprocess.TimeoutExpired):
        error = f"timeout after {timeout}s"
        answer = (
            f"⚠️ SKILL_EXEC_TIMEOUT: skill {skill_name!r} script {script_rel!r} exceeded {timeout}s limit.\n"
            f"stdout_partial:\n{_cap(exc.stdout or b'', _MAX_STDOUT_BYTES, 'stdout')}\n"
            f"stderr_partial:\n{_cap(exc.stderr or b'', _MAX_STDERR_BYTES, 'stderr')}"
        )
    elif isinstance(exc, CommandStopped):
        error = "Stop now ended this turn while the script ran; " + (
            "its exit was observed" if exc.exit_observed else "its exit was NOT observed, so whether it still runs is unknown")
        answer = (f"⚠️ SKILL_EXEC_ERROR: skill {skill_name!r} script {script_rel!r}: {error}.\n"
                  f"stdout_partial:\n{_cap(exc.output.encode(), _MAX_STDOUT_BYTES, 'stdout')}\n"
                  f"stderr_partial:\n{_cap(exc.stderr.encode(), _MAX_STDERR_BYTES, 'stderr')}")
    elif isinstance(exc, FileNotFoundError):
        error = f"runtime binary {runtime_binary!r} unavailable"
        answer = f"⚠️ SKILL_EXEC_ERROR: runtime binary {runtime_binary!r} is no longer available."
    else:
        error = f"OS error running skill: {exc}"
        partial = (f"\nexit_code: {exc.result[0]}\nstdout:\n{_cap(exc.result[1], _MAX_STDOUT_BYTES, 'stdout')}"
                   f"\nstderr:\n{_cap(exc.result[2], _MAX_STDERR_BYTES, 'stderr')}"
                   if isinstance(exc, WorkDomainUnsettled) and exc.result is not None else "")
        answer = f"⚠️ SKILL_EXEC_ERROR: {error}{partial}"
    _emit_skill_lifecycle_event(ctx, event_type="skill_exec_failed", skill=skill_name, script=script_rel, error=error)
    return answer


_REVIEW_SCHEMA = {
    "name": "skill_review",
    "description": (
        "Run skill review by the review panel using the review pool configuration and Skill Review Checklist. "
        "By default, save the verdict for the installed hash. With candidate, check a local replacement without "
        "changing the installation; activate separately. The same subject, panel, contract and round replay "
        "a verdict at $0. A settled "
        "wave without a verdict may be bought again; running or unknown waves are collected. Paid reviews "
        "share OUROBOROS_REVIEW_MAX_CYCLES per root task (per content version for manual reviews). "
        "The skill's review_gate states execution admission; in Cyber Pro judgment is separate from the verdict."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "skill": {
                "type": "string",
                "description": "Installed skill slug (directory name).",
            },
            "candidate": CANDIDATE_SCHEMA,
            "reviewers": {"type": "array", "items": {"type": "string"}, "description": "Enabled row ids/handles; omitted means the whole pool. Outside Cyber Pro name at least one ticked reviewer, with a reason when you name fewer than all. Unticked advisers are heard, not counted. Cyber Pro composes freely."},
            "reason": {"type": "string", "description": "Why these reviewers; required for a narrowed panel outside Cyber Pro, including a re-review after blockers."},
            "review_rebuttal": {
                "type": "string",
                "description": (
                    "Optional rebuttal to prior review findings. Use only when "
                    "you have code-grounded evidence that a previous finding was "
                    "a false positive or already addressed. The rebuttal is "
                    "identified by CONTENT: its sha256 buys exactly ONE paid "
                    "panel wave when new to the current snapshot's streak; "
                    "repeating an already-adjudicated rebuttal replays the "
                    "recorded verdict free, and no rebuttal buys past the "
                    "paid-cycle ceiling."
                ),
            },
            "author_disposition": {
                "type": "string",
                "enum": ["accepted", "rejected", "partial", "deferred"],
                "description": "Optional author finish for the current content hash. Keeps original critic evidence; changed or unavailable-review cases require current deterministic preflight. For terminal partial-feedback or unavailable outcomes, pass the returned review_reference.",
            },
            "review_reference": {
                **SKILL_REVIEW_REFERENCE_SCHEMA,
                "description": "Copy the returned reference (record_id or job_id and content_hash) to read it alone at $0. Keep any job_id that came with it to read a reused wave. With author_disposition or continue_seats it selects an installed review for that action. Omit it to request a new review.",
            },
            "continue_seats": {**CONTINUE_SEATS_SCHEMA, "description": "With review_reference naming its record_id and content_hash: "
                               + CONTINUE_SEATS_SCHEMA["description"] + " The record's own bytes are collected; changed bytes gain nothing."},
            "author_rationale": {
                "type": "string",
                "description": "Required when author_disposition is supplied; explain why the author accepts, rejects, partially accepts, or defers the raw findings.",
            },
        },
        "required": ["skill"],
    },
}

_EXEC_SCHEMA = {
    "name": "skill_exec",
    "description": (
        "Run one manifest-declared script of a type=script skill. The skill must be "
        "enabled and its review_gate must permit the current bytes: outside "
        "Cyber Pro, a current executable reviewer verdict or a qualified "
        "author acceptance of these exact bytes (the reviewer status "
        "may then still be pending or stale); Cyber Pro leaves it to "
        "Ouroboros's judgment. Blocking grants and isolated "
        "dependencies still apply. Only type=script "
        "skills execute via this substrate — type=instruction skills are "
        "catalogued + reviewable but have no executable payload by "
        "design; type=extension skills expose their own tools, routes and "
        "handlers instead (calling skill_exec on an extension returns "
        "SKILL_EXEC_EXTENSION pointing at that surface). The ``script`` "
        "argument must match a "
        "``name`` entry in the manifest's ``scripts:`` array (SKILL.md "
        "body and assets/* are reviewed content but not executable). "
        "Runtime allowlist: python/python3/bash/node/deno/ruby/go. The subprocess "
        "runs with cwd=skill_dir, a scrubbed env (env_from_settings "
        "keys only), panic-kill tracking, and a timeout from the "
        "manifest (capped at 300s). OUROBOROS_RUNTIME_MODE does not gate "
        "execution — light, advanced, and pro all let "
        "reviewed + enabled skills run. Light still blocks repo "
        "self-modification and the runtime_mode elevation ratchet."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "skill": {
                "type": "string",
                "description": "The name of an installed skill (list_skills).",
            },
            "script": {
                "type": "string",
                "description": (
                    "Relative path of the script inside the skill directory "
                    "(e.g. 'scripts/fetch.py'). Absolute paths and '..' "
                    "traversal are rejected."
                ),
            },
            "args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional argv for the script.",
            },
        },
        "required": ["skill", "script"],
    },
}

def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry(
            name="list_skills",
            schema=_LIST_SCHEMA,
            handler=_handle_list_skills,
            is_code_tool=False,
            timeout_sec=30,
        ),
        ToolEntry(
            name="skill_review",
            schema={**_REVIEW_SCHEMA, "name": "skill_review"},
            handler=_handle_review_skill,
            is_code_tool=False,
            timeout_sec=_SKILL_REVIEW_TOOL_TIMEOUT_SEC,
        ),
        ToolEntry(
            name="skill_exec",
            schema=_EXEC_SCHEMA,
            handler=_handle_skill_exec,
            is_code_tool=False,
            timeout_sec=_HARD_TIMEOUT_CEILING_SEC,
        ),
        ToolEntry(
            name="toggle_skill",
            schema=_TOGGLE_SCHEMA,
            handler=_handle_toggle_skill,
            is_code_tool=False,
            timeout_sec=_SKILL_REVIEW_TOOL_TIMEOUT_SEC,
        ),
        ToolEntry(
            name="skill_owner_action", schema=_OWNER_ACTION_SCHEMA,
            handler=_handle_skill_owner_action, is_code_tool=False,
            timeout_sec=_SKILL_REVIEW_TOOL_TIMEOUT_SEC,
        ),
    ]

__all__ = [
    "get_tools",
    "_ALLOWED_RUNTIMES",
    "_HARD_TIMEOUT_CEILING_SEC",
    "_SKILL_REVIEW_TOOL_TIMEOUT_SEC",
]
