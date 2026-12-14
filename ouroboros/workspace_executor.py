"""Host-owned external workspace execution behind semantic task executor_ref.

Completion belongs to the backend, not its host CLI. Its unique pidfile keeps
wrapper wait evidence, not absence of detached descendants. Failed readback
retains task-attributed executor custody.
Stop also requires a backend receipt. Live children survive exception unwind
in these records independently of the closed tool invocation. Root join proves
nothing about escaped descendants; pre-spawn failure starts nothing.
"""

from __future__ import annotations

import json
import hashlib
import os
import pathlib
import shlex
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ouroboros.docker_process_observer import proc_observer_function as _docker_proc_observer_function
from ouroboros.execution_domain import _network_none, managed_executor_ref
from ouroboros.observability import redact_projection
from ouroboros.platform_layer import (
    IS_WINDOWS,
    bootstrap_process_path,
    kill_pid_tree, kill_process_group_id, kill_process_tree,
    pid_is_signalable, pid_provably_gone,
    process_command, process_group_id,
    request_process_tree_kill,
    scrub_repo_from_pythonpath, subprocess_new_group_kwargs,
)
from ouroboros.tool_custody import invocation_binding
from ouroboros.utils import atomic_write_json, utc_now_iso
from ouroboros.workspace_executor_paths import (  # noqa: F401 — public compatibility surface
    BackendPathNoMatch, ExecutorRef, PathMapping, normalize_executor_ref,
    map_host_path, map_backend_path, map_backend_path_lexical,
)

@dataclass
class ExecutorResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""
    backend_trace: dict[str, Any] = field(default_factory=dict)
    args: list[str] = field(default_factory=list)
    operation_outcome: str = "unknown"

@dataclass
class _ExecutorService:
    service_id: str
    task_id: str
    name: str
    executor: ExecutorRef
    cmd: list[str]
    host_cwd: pathlib.Path
    backend_cwd: str
    cwd_root: str
    outputs: list[str]
    before_outputs: dict[str, tuple[bool, int, str]]
    cwd_base: str = ""
    cwd_source: str = ""
    skill_name: str = ""
    keep_alive: bool = False
    started_at: float = field(default_factory=time.time)
    local_proc: subprocess.Popen | None = None
    backend_pid: str = ""
    backend_log_path: str = ""
    readiness: dict[str, Any] = field(default_factory=dict)
    ready_observed_at: str = ""
    readiness_log_offset: int = 0
    readiness_log_carry: bytes = b""
    readiness_log_identity: tuple[int, int] | None = None
    readiness_lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    durable_record_path: pathlib.Path | None = None
    env: dict[str, str] = field(default_factory=dict, repr=False)
    secret_values: tuple[str, ...] = field(default=(), repr=False)
    drive_root: pathlib.Path | None = None
    output_context: Any = None
    leader_birth: str = ""  # local: measured while the Popen held its pid
    scope_marker: str = ""  # local: this launch's own scope marker (process_scope.end_held_processes)
    known_members: list[dict[str, Any]] = field(default_factory=list)  # owed by an unconfirmed stop
    finalizing: bool = False  # a confirmed stop won this object: it holds the name until its log and outputs are done


_SERVICES: dict[str, _ExecutorService] = {}
_FOREGROUND: dict[subprocess.Popen, tuple[pathlib.Path | None, str]] = {}
_STATE_LOCK = threading.RLock()
_panic_requested = False
_MAX_SERVICE_LOG_TAIL_CHARS = 80_000
_READINESS_SCAN_CHUNK_BYTES = 64 * 1024
_PROCESS_STATE_DIR = "workspace_executor_processes"
_PROCESS_RECORD_OWNER = "ouroboros_workspace_executor"
_PROCESS_RECORD_SCHEMA_VERSION = 1


def executor_ref_from_ctx(ctx: Any) -> ExecutorRef | None:
    """A managed deployment's pinned executor (``execution_domain``), else the ToolContext/task metadata's ref."""
    if (pinned := managed_executor_ref()) is not None:
        return pinned
    accessor = getattr(ctx, "workspace_executor_ref", None)
    if callable(accessor):
        raw = accessor()
    else:
        raw = getattr(ctx, "executor_ref", None)
        if not isinstance(raw, dict) or not raw:
            metadata = getattr(ctx, "task_metadata", {})
            if isinstance(metadata, dict):
                raw = metadata.get("executor_ref")
    if not isinstance(raw, dict):
        return None
    return normalize_executor_ref(raw)


def execute(
    ctx: Any,
    cmd: list[str],
    cwd: pathlib.Path,
    timeout_sec: int,
    *,
    env_overlay: "dict[str, str] | None" = None,
    target_env: "dict[str, str] | None" = None,
    executor: ExecutorRef | None = None,
    stop: Any = None, memory: bool = False,
) -> ExecutorResult:
    """Run in the configured backend. Host/interpreter ``env_overlay`` applies
    only locally: host paths/PATH must not leak into Docker. Explicit target_env
    is separate and reaches either backend, through inert aliases in Docker.
    In a body candidate or system copy, Docker must map the source copy and its sibling ``.env`` directory (else refused).
    ``stop`` is an in-process turn's Stop-now reader (``shell_process.communicate_or_stop``): each backend ends
    through its own timeout kill, the container command through its owned pidfile, never the container."""
    started = time.monotonic() if memory else None
    executor = executor or executor_ref_from_ctx(ctx)
    if executor is None:
        raise ValueError("no executor_ref configured")
    drive_root = _custody_drive_root(getattr(ctx, "drive_root", None))
    bootstrap_process_path()
    cwd_path = pathlib.Path(cwd).resolve(strict=False)
    backend_cwd = map_host_path(executor, cwd_path)
    from ouroboros.body_candidate import executor_environment
    candidate_env = executor_environment(ctx, cwd_path, executor=executor, map_path=map_host_path)
    if executor.kind == "local":
        return _execute_local(
            executor, cmd, cwd_path, timeout_sec,
            drive_root=drive_root, local_env=candidate_env, stop=stop, memory=memory,
            env_overlay=env_overlay, started=started, **({"target_env": target_env} if target_env else {}),
        )
    return _execute_docker(executor, cmd, backend_cwd, timeout_sec, drive_root=drive_root, stop=stop,
                           **({"target_env": overlay_env(candidate_env or {}, target_env), "replace_env": True}
                              if candidate_env is not None else {"target_env": target_env} if target_env else {}))


def _system_repo_dir() -> str | None:
    """Resolve the Ouroboros system repo dir for PYTHONPATH scrubbing. Executor
    backends always run EXTERNAL-workspace commands, so this repo entry is the
    one to strip (R2). Env first (set at server startup), then config."""
    repo = (os.environ.get("OUROBOROS_REPO_DIR") or "").strip()
    if repo:
        return repo
    try:
        from ouroboros import config

        return str(config.REPO_DIR)
    except Exception:
        return None


def overlay_env(base: "dict[str, str]", env_overlay: "dict[str, str] | None") -> dict[str, str]:
    """Overlay executor/companion environments: Windows keys ignore case, POSIX do not.
    Replace existing casing instead of duplicating Path/PATH. Plain-host PATH
    dedupe remains in ``process_interpreters.apply_env_path_prepend``.
    """
    env = dict(base)
    for key, value in (env_overlay or {}).items():
        if IS_WINDOWS:
            for existing in [k for k in env if k.upper() == key.upper() and k != key]:
                del env[existing]
        env[key] = str(value)
    return env


def _handed_off_popen(kind: str, cmd: list[str], *, admit: Any = None, **kwargs: Any) -> "tuple[subprocess.Popen, Any]":
    """Start ``cmd`` under the Pause gate after its external duty is retained (``tool_custody``); ``admit()``, when
    given, is the caller's last word inside that gate, just before the Popen (a command's absolute deadline).

    Returns ``(proc, confirmed)``: only the caller's later receipt discharges the duty. A start refused before its
    Popen, or one its Popen refused (an OS refusal is ``process_not_started``), discharges it at once; any other
    failure, a creation boundary's own word that a process exists among them, may have left one: its duty stays owed."""
    from ouroboros.owner_pause import operation_start
    from ouroboros.tool_custody import external_handoff, start_unborn

    confirmed = external_handoff(kind)
    proc, attempted = None, False
    try:
        with operation_start():
            admit is not None and admit()
            attempted = True
            try:
                proc = subprocess.Popen(cmd, **kwargs)
            except (OSError, ValueError) as exc:
                if getattr(exc, "process_not_started", None) is None:
                    exc.process_not_started = True
                raise
    except BaseException as exc:
        if proc is None and (not attempted or start_unborn(exc, subprocess.Popen)):
            confirmed()
        raise
    return proc, confirmed


def _execute_local(
    executor: ExecutorRef,
    cmd: list[str],
    cwd: pathlib.Path,
    timeout_sec: int,
    *,
    drive_root: pathlib.Path | None,
    env_overlay: "dict[str, str] | None" = None,
    target_env: "dict[str, str] | None" = None,
    local_env: "dict[str, str] | None" = None,
    stop: Any = None, memory: bool = False, started: float | None = None,
) -> ExecutorResult:
    from ouroboros.tools.shell_process import communicate_or_stop, execute_local_gated

    drive_root = _custody_drive_root(drive_root)
    if _panic_requested:
        raise RuntimeError("Emergency Stop has retired executor admission")
    started = time.monotonic() if started is None else started
    from ouroboros.settings_integrity import runtime_environ

    from ouroboros.process_scope import scoped_child_env, task_launch_target

    base_env = local_env if local_env is not None else scrub_repo_from_pythonpath(runtime_environ(), _system_repo_dir())
    if local_env is None:
        from ouroboros.node_runtime import forward_playwright_node

        forward_playwright_node(base_env)  # Playwright's driver in a child runs on the pinned Node
    process_env = overlay_env(overlay_env(base_env, target_env), env_overlay)
    target = task_launch_target(invocation_binding())
    if target is not None:  # after every overlay: the task marker is the last word on a task launch
        process_env = scoped_child_env(process_env, target)
    deadline = None if timeout_sec is None or not memory else started + timeout_sec  # one absolute bound from entry
    if memory and (gated := execute_local_gated(executor, cmd, cwd, deadline, env=process_env, target=target, drive_root=drive_root, stop=stop, started=started)) is not None:
        return gated  # the memory leaf's gate (command_memory); None: no support here, the old start follows
    from ouroboros.command_memory import check_deadline

    proc, confirmed = _handed_off_popen(
        "workspace_process",
        [str(part) for part in cmd], admit=(lambda: check_deadline(deadline)) if memory else None,
        cwd=str(cwd),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, errors="replace",
        env=process_env, **subprocess_new_group_kwargs(),
    )
    record_path = _hold_foreground(proc, executor, confirmed, drive_root, {"cwd": str(cwd), "cmd": _redacted_cmd(cmd)}, target)
    timeout_sec = timeout_sec if deadline is None else max(0.0, deadline - time.monotonic())  # what registration left
    try:
        stdout, stderr = communicate_or_stop(proc, timeout_sec, stop, lambda: kill_process_tree(proc))
        return ExecutorResult(
            proc.returncode,
            stdout or "",
            stderr or "",
            _trace(executor, str(cwd), cmd, proc.returncode, started),
            [str(part) for part in cmd],
            operation_outcome="completed",
        )
    finally:
        _FOREGROUND.pop(proc, None)
        if proc.poll() is not None:
            _forget_process(record_path)  # Exceptions cannot discard a live child.


def _hold_foreground(proc: subprocess.Popen, executor: ExecutorRef, confirmed: Any, drive_root: pathlib.Path | None,
                     extra: dict[str, Any], target: Any = None) -> pathlib.Path | None:
    """Name a just-started foreground child to Stop (Panic's request reaches it at once), then write its durable record."""
    _FOREGROUND[proc] = (None, executor.kind)
    if _panic_requested:
        request_process_tree_kill(proc)
    if target is not None:
        from ouroboros.process_scope import record_task_group

        record_task_group(*target, proc.pid)
    record_path = _register_process(drive_root, {"record_type": "foreground", "executor_type": executor.kind,
                                                 "executor_id": executor.executor_id, "host_pid": proc.pid, **extra})
    if record_path is not None:
        confirmed()
    _FOREGROUND[proc] = (record_path, executor.kind)
    return record_path


def _execute_docker(
    executor: ExecutorRef,
    cmd: list[str],
    backend_cwd: str,
    timeout_sec: int,
    *,
    drive_root: pathlib.Path | None,
    target_env: "dict[str, str] | None" = None,
    replace_env: bool = False,
    stop: Any = None,
) -> ExecutorResult:
    from ouroboros.tools.shell_process import communicate_or_stop

    drive_root = _custody_drive_root(drive_root)
    if _panic_requested:
        raise RuntimeError("Emergency Stop has retired executor admission")
    if executor.network == "none":  # the attached starts' one refusal: unanswered, like a network, starts nothing
        _network_none(executor)
    pidfile = f"/tmp/ouroboros-exec-{uuid.uuid4().hex}.pid"
    prefix = f"OUROBOROS_PROCESS_ENV_{uuid.uuid4().hex}_"
    aliases = {key: f"{prefix}{index}" for index, key in enumerate(target_env or {})}
    command = _docker_env_command(shlex.join(str(part) for part in cmd), aliases, replace_env=replace_env)
    wrapper = _docker_exec_wrapper(command, pidfile)
    docker_cmd = [
        "docker",
        "exec",
        *[part for alias in aliases.values() for part in ("--env", alias)],
        "--workdir",
        backend_cwd,
        executor.container_name,
        "sh",
        "-lc",
        wrapper,
    ]
    started = time.monotonic()
    proc, confirmed = _handed_off_popen(
        "workspace_process",
        docker_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        stdin=subprocess.DEVNULL,
        **({"env": {**os.environ, **{aliases[key]: value for key, value in target_env.items()}}} if target_env else {}),
        **subprocess_new_group_kwargs(),
    )
    record_path = _hold_foreground(proc, executor, confirmed, drive_root, {
        "container_name": executor.container_name, "backend_pidfile": pidfile, "backend_cwd": backend_cwd, "cmd": _redacted_cmd(cmd)})
    cleanup_confirmed = False

    def stop_backend() -> bool:  # the deadline and Stop now: the owned pidfile's group stop, then the host CLI
        nonlocal cleanup_confirmed
        cleanup_confirmed = _cleanup_docker_exec_timeout(executor.container_name, pidfile)
        kill_process_tree(proc)
        return cleanup_confirmed

    try:
        stdout, stderr = communicate_or_stop(proc, timeout_sec, stop, stop_backend)
        cleanup_confirmed = _docker_exec_completed(executor.container_name, pidfile)
    finally:
        _FOREGROUND.pop(proc, None)
        if cleanup_confirmed:
            _retire_docker_completion(record_path)
    return ExecutorResult(proc.returncode, stdout or "", stderr or "", _trace(executor, backend_cwd, cmd, proc.returncode, started), [str(part) for part in cmd],
                          operation_outcome="completed" if cleanup_confirmed else "unknown")


def _docker_exec_completed(container_name: str, pidfile: str) -> bool:
    """The backend wrapper's wait fact, never the CLI's exit: ``completed:<pid>`` (the leader ended) settles its group
    as an attached launch's does (observed, else stopped and confirmed quiescent); a leader still running stays."""
    guard = f'case "$(cat {shlex.quote(pidfile)} 2>/dev/null)" in completed|completed:*) ;; *) exit 1;; esac; '
    return _cleanup_docker_exec_timeout(container_name, pidfile, guard=guard)


def _retire_docker_completion(record_path: pathlib.Path | None) -> bool:
    """Persist the observed fact before deleting its backend receipt.

    An ambiguous deletion is retried from this same record without signaling
    a potentially reused host PID. Missing host authority retains the marker.
    """
    record = _load_process_record(record_path) if record_path else None
    if not record:
        return False
    try:
        if record.get("backend_completed") is not True:
            record["backend_completed"] = True
            atomic_write_json(record_path, record, trailing_newline=True)
        if not pid_provably_gone(int(record.get("host_pid") or 0)):
            return False  # Backend completion does not join a still-live CLI.
        proc = subprocess.run(["docker", "exec", record["container_name"], "sh", "-lc",
            "rm -f -- " + shlex.quote(record["backend_pidfile"])],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
        if proc.returncode != 0:
            return False
        record_path.unlink(missing_ok=True)
        from ouroboros.owned_shutdown import forget_executor_process

        forget_executor_process(record_path)
        return True
    except Exception:
        return False


def _cleanup_docker_exec_timeout(container_name: str, pidfile: str, *, guard: str = "") -> bool:
    shell = guard + _docker_exec_pidfile_stop_shell(pidfile)
    try:
        bootstrap_process_path()
        proc = subprocess.run(
            ["docker", "exec", container_name, "sh", "-lc", shell],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=5,
        )
        return proc.returncode == 0 and proc.stdout == "completed"
    except Exception:
        return False

def _docker_exec_pidfile_stop_shell(pidfile: str) -> str:
    """``completed:<pid>``: an attached leader ended; its group is observed first, else stopped like a running pid."""
    quoted_pidfile = shlex.quote(pidfile)
    return (
        f"{_docker_proc_observer_function()}; pid=$(cat {quoted_pidfile} 2>/dev/null || true); "
        'case "$pid" in completed) printf completed; exit $?;; completed:*) pid=${pid#completed:}; '
        'if [ "$(_ouroboros_proc_observe "$pid" group 2>/dev/null)" = exited ]; then '
        f"printf completed > {quoted_pidfile} && printf completed; exit $?; fi;; esac; "
        'case "$pid" in \'\'|0|*[!0-9]*) exit 1;; esac; ' + _docker_stop_group_shell() + "; "
        f"printf completed > {quoted_pidfile} && printf completed"
    )

def _docker_record_stop_shell(record: dict[str, Any]) -> str:
    pidfile = str(record.get("backend_pidfile") or "").strip()
    if pidfile:
        return _docker_exec_pidfile_stop_shell(pidfile)
    backend_pid = str(record.get("backend_pid") or "").strip()
    return _docker_service_stop_shell(backend_pid) if backend_pid else ""

def _kill_docker_record(record: dict[str, Any], *, wait: bool = True) -> bool:
    """Both wait modes require the same bounded backend stop and confirmation."""
    container = str(record.get("container_name") or "").strip()
    shell = _docker_record_stop_shell(record)
    if not container or not shell:
        return True
    try:
        bootstrap_process_path()
        proc = subprocess.run(
            ["docker", "exec", container, "sh", "-lc", shell],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=5,
        )
        if proc.returncode != 0:
            return False
        # The bounded shell dispatch is only an attempt.  Service records carry
        # a backend PID, so panic/``wait=False`` cleanup performs the same
        # explicit terminal probe before allowing the durable record to go.
        backend_pid = str(record.get("backend_pid") or "").strip()
        if backend_pid:
            return _docker_pid_state(container, backend_pid) == "exited"
        return proc.stdout == "completed"
    except Exception:
        return False

def _custody_drive_root(drive_root: Any) -> pathlib.Path | None:
    from ouroboros.install_identity import require_owned_root

    root = invocation_binding().get("drive_root") or drive_root
    return require_owned_root(root) if root not in (None, "") else None

def _state_dir(drive_root: pathlib.Path | None) -> pathlib.Path | None:
    drive_root = _custody_drive_root(drive_root)
    if drive_root is None:
        return None
    try:
        path = drive_root / "state" / _PROCESS_STATE_DIR
        path.mkdir(parents=True, exist_ok=True)
        return path
    except Exception:
        return None

def _safe_record_id(prefix: str) -> str:
    text = f"{prefix}-{uuid.uuid4().hex}"
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)


def _services_snapshot() -> list[_ExecutorService]:
    with _STATE_LOCK:
        return list(_SERVICES.values())


def _register_process(drive_root: pathlib.Path | None, payload: dict[str, Any], *, already_started: bool = True) -> pathlib.Path | None:
    """Write a process's durable record and publish it to the ownership index; the path only once both exist.
    ``already_started=False`` is a gated command whose argv is still held: a failure leaves no unindexed record,
    latches no ``host_unconfirmed`` itself and returns None; the gate then latches the ordinary ``host_unconfirmed``
    fact and releases the placed command (it may run), so ``rm`` and ``du`` still work on a full disk."""
    from ouroboros.tool_custody import retain_unconfirmed_host_operation

    def failed(reason: str, path: pathlib.Path | None = None) -> pathlib.Path | None:
        if already_started:
            retain_unconfirmed_host_operation(reason)
            return path
        if path is not None:
            _forget_process(path)
        return None

    binding = invocation_binding()
    payload = {**{key: value for key, value in binding.items() if key != "drive_root"}, **payload}
    state_dir = _state_dir(drive_root)
    if state_dir is None:
        return failed("executor_custody_unavailable") if binding.get("task_id") else None
    record_id = _safe_record_id(str(payload.get("record_type") or "process"))
    host_command_sha256 = ""
    try:
        host_pid = int(payload.get("host_pid") or 0)
    except (TypeError, ValueError):
        host_pid = 0
    if host_pid > 0:
        host_command_sha256 = _process_command_sha256(host_pid)
    path = state_dir / f"{record_id}.json"
    record = {
        "schema_version": _PROCESS_RECORD_SCHEMA_VERSION,
        "owner": _PROCESS_RECORD_OWNER,
        "id": record_id,
        "created_at": utc_now_iso(),
        **payload,
    }
    if host_command_sha256:
        record["host_command_sha256"] = host_command_sha256
    try:
        atomic_write_json(path, record, trailing_newline=True)
    except Exception:
        return failed("executor_custody_write_failed")
    from ouroboros.owned_shutdown import record_executor_process

    if not record_executor_process(path, record):  # the exit reads the ownership set, never a walk
        return failed("executor_custody_write_failed", path)
    return path


def _register_service_process(drive_root: pathlib.Path | None, record: _ExecutorService) -> pathlib.Path | None:
    return _register_process(
        drive_root,
        {
            "record_type": "service",
            "service_id": record.service_id,
            "task_id": record.task_id,
            "name": record.name,
            "executor_type": record.executor.kind,
            "executor_id": record.executor.executor_id,
            "host_pid": int(record.backend_pid) if record.executor.kind == "local" and str(record.backend_pid).isdigit() else 0,
            "container_name": record.executor.container_name,
            "backend_pid": record.backend_pid,
            "backend_log_path": record.backend_log_path,
            "backend_cwd": record.backend_cwd,
            "host_cwd": str(record.host_cwd),
            "cwd_root": record.cwd_root,
            "cwd_base": record.cwd_base,
            "cwd_source": record.cwd_source,
            "skill_name": record.skill_name,
            "cmd": _redacted_cmd(record.cmd, record.secret_values),
            "keep_alive": bool(record.keep_alive),
            **({"scope_marker": record.scope_marker} if record.scope_marker and record.executor.kind == "local" else {}),
            **({"host_birth": record.leader_birth} if record.scope_marker and record.leader_birth else {}),
        },
    )


def _forget_process(record_path: pathlib.Path | None) -> None:
    if record_path is None:
        return
    try:
        record_path.unlink(missing_ok=True)
    except Exception:
        return  # still on disk, so the ownership set keeps naming it
    from ouroboros.owned_shutdown import forget_executor_process

    forget_executor_process(record_path)


def _load_process_record(path: pathlib.Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _process_command_sha256(pid: int) -> str:
    try:
        command = process_command(int(pid))
    except Exception:
        command = ""
    if not command:
        return ""
    return hashlib.sha256(command.encode("utf-8", errors="replace")).hexdigest()


def _host_pid_matches_record(record: dict[str, Any]) -> bool:
    try:
        host_pid = int(record.get("host_pid") or 0)
    except (TypeError, ValueError):
        return False
    if host_pid <= 0:
        return False
    if IS_WINDOWS:
        from ouroboros.process_identity import process_kernel_birth, same_birth

        return same_birth(process_kernel_birth(host_pid), record.get("host_birth")) is True
    if _recorded_launch(record) and record.get("host_birth"):  # services too; a gated command exec'd past its hash
        from ouroboros.process_custody import record_birth_matches

        return record_birth_matches(record)
    expected = str(record.get("host_command_sha256") or "").strip()
    if not expected:
        # Legacy POSIX: a missing ps stamp leaves the established signalability check.
        return pid_is_signalable(host_pid)
    return _process_command_sha256(host_pid) == expected


def _valid_process_record(path: pathlib.Path, record: dict[str, Any], *, check_identity: bool = True) -> bool:
    if record.get("owner") != _PROCESS_RECORD_OWNER:
        return False
    try:
        if int(record.get("schema_version") or 0) != _PROCESS_RECORD_SCHEMA_VERSION:
            return False
    except (TypeError, ValueError):
        return False
    record_id = str(record.get("id") or "").strip()
    if record_id != path.stem:
        return False
    record_type = str(record.get("record_type") or "")
    executor_type = str(record.get("executor_type") or "")
    if record_type not in {"foreground", "service"} or executor_type not in {"local", "docker_exec"}:
        return False
    if executor_type == "docker_exec":
        container_name = str(record.get("container_name") or "").strip()
        if not container_name:
            return False
        pidfile = str(record.get("backend_pidfile") or "").strip()
        backend_pid = str(record.get("backend_pid") or "").strip()
        if record_type == "foreground":
            if not pidfile.startswith("/tmp/ouroboros-exec-") or not pidfile.endswith(".pid"):
                return False
        elif not backend_pid.isdigit():
            return False
    else:
        if check_identity and not _host_pid_matches_record(record):
            return False
    return True


def _owned_process_records(drive_root: pathlib.Path | None, record_type: str, *,
                           launches: bool = False) -> list[tuple[pathlib.Path, dict[str, Any]]]:
    """Records the ownership set names, plus this process's in-memory foreground records: no tree walk.
    ``launches`` includes records whose writer may remain after leader exit. Windows passes each unheld local
    record to its custody owner instead of filtering unmeasurable writers out of the Update fence."""
    from ouroboros.owned_shutdown import executor_record_paths

    paths = executor_record_paths(drive_root, record_type) if drive_root is not None else []
    with _STATE_LOCK:
        paths += [path for path, _kind in _FOREGROUND.copy().values() if path is not None]
    records: list[tuple[pathlib.Path, dict[str, Any]]] = []
    for path in dict.fromkeys(paths):
        record = _load_process_record(path)
        if record is not None and record.get("record_type") == record_type and _valid_process_record(
                path, record, check_identity=not (launches and (IS_WINDOWS or _recorded_launch(record)))):
            records.append((path, record))
    return records


def _stop_record_process(path: pathlib.Path, record: dict[str, Any], *, wait: bool = True,
                         deadline: float | None = None) -> bool:
    """Stop a durable record by its backend proof. On Windows a bare record never authorizes a PID signal."""
    if record.get("executor_type") != "docker_exec":
        if IS_WINDOWS:
            from ouroboros.launch_custody import stop_windows_kept
            from ouroboros.process_custody import custody_key

            if record.get("keep_alive"):
                if not wait or custody_key(row := _launch_row(record))[0] != "launch":  # no PID-key proof
                    return False
                until = deadline if deadline is not None else time.monotonic() + 5.0
                return stop_windows_kept(path.parents[2], row, until) is not None
            # An ordinary command/service lives under its worker's stop. A live or unmeasurable unheld record
            # does not prove it belongs to the process at that PID, including an old record with only a command.
            pid = int(record.get("host_pid") or 0)
            return pid > 0 and pid_provably_gone(pid)
        _kill_host_pid(record.get("host_pid"))
        return True
    if record.get("record_type") == "foreground" and record.get("backend_completed") is True:
        return _retire_docker_completion(path)
    dispatched = _kill_docker_record(record, wait=wait)
    if dispatched and record.get("record_type") == "foreground" and record.get("backend_pidfile"):
        dispatched = _retire_docker_completion(path)
    return dispatched


def _settle_durable_record(path: pathlib.Path, record: dict[str, Any], *, wait: bool,
                           ended: dict[str, Any] | None = None) -> dict[str, Any]:
    """``ended``: the outcome a combined pass already measured for this record (a launch record's)."""
    dispatched = ended["exit_confirmed"] if ended else _stop_record_process(path, record, wait=wait)
    if dispatched:
        _forget_process(path)
    state = "stopped" if dispatched else "cleanup_pending"
    if record.get("record_type") == "foreground":
        return {"record_type": "foreground", "id": record.get("id"), "executor_type": record.get("executor_type"),
                "cleanup_dispatched": dispatched, "state": state}
    return {"record_type": "service", "service_id": record.get("service_id"), "name": record.get("name"),
            "task_id": record.get("task_id"), "state": state,
            "executor": {"id": record.get("executor_id"), "type": record.get("executor_type")},
            "cleanup_dispatched": dispatched, "durable_cleanup": True}


def _kill_host_pid(host_pid: Any) -> None:
    try:
        pid = int(host_pid)
    except (TypeError, ValueError):
        return
    if pid <= 0:
        return
    if not IS_WINDOWS:
        pgid = process_group_id(pid)
        if pgid:
            kill_process_group_id(pgid)
    kill_pid_tree(pid)


def _recorded_launch(record: dict[str, Any]) -> bool:
    """A local service or memory-gated foreground record that kept its launch marker (POSIX); ``host_birth`` only when it could be read."""
    from ouroboros.process_census import is_launch_marker

    return (not IS_WINDOWS and record.get("executor_type") == "local"
            and is_launch_marker(str(record.get("scope_marker") or "")))


def _launch_row(record: dict[str, Any]) -> dict[str, Any]:
    """The row of this record's launch as the record itself names it, for when the ledger no longer holds one; custody
    is the launch's (``process_custody.latest_launch_row``). No birth is no refutation: a command-only difference after
    an ``exec`` cannot prove the leader ended (``process_custody._launch_target``)."""
    from ouroboros.process_custody import record_launch_purpose

    return {"pid": int(record.get("host_pid") or 0), "scope_marker": str(record.get("scope_marker") or ""),
            "scope_birth": str(record.get("host_birth") or ""), "purpose": record_launch_purpose(record),
            "scope": "session" if record.get("keep_alive") else "task", "owner_task": str(record.get("task_id") or "")}


def _record_targets(records: list[tuple[pathlib.Path, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Stop targets of durable launch records no process holds: one ledger read per drive, one set read."""
    from ouroboros.process_custody import _copy_names, _launch_target, _owned_copies, latest_launch_row

    ledgers: dict[str, Any] = {}
    rows = [latest_launch_row(path.parents[2], _launch_row(record), ledgers) for path, record in records]
    copies = (_owned_copies(records[0][0].parents[2], rows) or {}) if records else {}
    return [{**_launch_target(row, _copy_names(copies.get(id(row)))), "key": str(path), "custody": (path.parents[2], row)}
            for (path, _record), row in zip(records, rows)]


def _docker_pid_state(container_name: str, backend_pid: str) -> str:
    """Probe the backend process group and preserve ``unknown`` when inconclusive."""
    return _docker_observe_state(container_name, backend_pid, scope="group", timeout=5)


def _docker_proc_observer_shell(backend_pid: str, *, scope: str) -> str:
    pid = shlex.quote(str(backend_pid or "").strip())
    return f"{_docker_proc_observer_function()}; _ouroboros_proc_observe {pid} {shlex.quote(scope)}"


def _docker_observe_state(container_name: str, backend_pid: str, *, scope: str, timeout: int) -> str:
    pid = str(backend_pid or "").strip()
    if not pid:
        return "unknown"
    try:
        bootstrap_process_path()
        proc = subprocess.run(
            ["docker", "exec", str(container_name), "sh", "-lc",
             _docker_proc_observer_shell(pid, scope=scope)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout,
        )
    except Exception:
        return "unknown"
    if proc.returncode != 0:
        return "unknown"
    output = str(proc.stdout or "").strip()
    return output if output in {"running", "exited"} else "unknown"


def kill_all_foreground(drive_root: pathlib.Path | None = None, *, wait: bool = True, request_only: bool = False) -> list[dict[str, Any]]:
    """Kill durable executor foreground processes for panic/shutdown paths."""
    global _panic_requested
    if request_only:
        _panic_requested = True
        requested = []
        for proc, (_path, kind) in _FOREGROUND.copy().items():
            requested.append({"executor_type": kind, **request_process_tree_kill(proc)})
            if kind == "docker_exec":
                requested.append({"requested": False, "scope": "backend",
                                  "error": "container process requires executor settlement"})
        return requested
    from ouroboros.process_custody import settle_foreground_records

    return settle_foreground_records(drive_root, wait=wait)


def _assert_docker_network_none(container_name: str) -> None:
    proc = subprocess.run(
        ["docker", "inspect", "-f", "{{.HostConfig.NetworkMode}}", container_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"docker inspect failed for executor container {container_name}: {proc.stderr.strip()}")
    mode = (proc.stdout or "").strip().strip('"').lower()
    if mode != "none":
        raise RuntimeError(f"executor_ref.network=none requires Docker NetworkMode=none, got {mode!r}")


def _trace(executor: ExecutorRef, cwd: str, cmd: list[str], returncode: int | None, started: float) -> dict[str, Any]:
    return {
        "executor_id": executor.executor_id,
        "executor_type": executor.kind,
        "network": executor.network,
        **({"container_name": executor.container_name} if executor.kind == "docker_exec" else {}),
        "cwd": cwd,
        "cmd": _redacted_cmd(cmd),
        "returncode": returncode,
        "elapsed_sec": round(max(0.0, time.monotonic() - started), 3),
        "ts": utc_now_iso(),
    }


def _redacted_cmd(cmd: list[str], secret_values: tuple[str, ...] = ()) -> list[str]:
    redacted = redact_projection(_service_diagnostic([str(part) for part in cmd], secret_values)).value
    return [str(part) for part in redacted] if isinstance(redacted, list) else []


def _service_diagnostic(value: Any, secret_values: tuple[str, ...]) -> Any:
    if not secret_values:
        return value
    # Explicit selections need exact-value masking in addition to the normal
    # executor projection. Keep this dependency with that optional capability.
    from ouroboros.secret_masking import redact_known_values

    return redact_known_values(value, secret_values)


def service_key(ctx: Any, name: str) -> str:
    task_id = str(getattr(ctx, "task_id", "") or "manual")
    return f"{task_id}:{name}"


def start_service(
    ctx: Any,
    *,
    name: str,
    cmd: list[str],
    host_cwd: pathlib.Path,
    cwd_root: str,
    readiness: dict[str, Any],
    outputs: list[str],
    before_outputs: dict[str, tuple[bool, int, str]],
    cwd_base: str = "",
    cwd_source: str = "",
    skill_name: str = "",
    keep_alive: bool = False,
    env_overlay: "dict[str, str] | None" = None,
    env: dict[str, str] | None = None,
    secret_values: tuple[str, ...] = (),
    output_context: Any = None,
) -> dict[str, Any]:
    if _panic_requested:
        raise RuntimeError("Emergency Stop has retired executor admission")
    drive_root = _custody_drive_root(getattr(ctx, "drive_root", None))
    env = validate_process_env(env)
    executor = output_context.executor if output_context else executor_ref_from_ctx(ctx)
    if executor is None:
        raise ValueError("no executor_ref configured")
    bootstrap_process_path()
    key = service_key(ctx, name)
    with _STATE_LOCK:
        existing = _SERVICES.get(key)
    if existing is not None:
        if _service_state(existing) == "running":
            return _service_payload(existing, state="running", note="already_running")
        stopped = _stop_service_record(existing)
        if stopped is not None and stopped.get("stop_failed"):
            raise RuntimeError("previous service termination is not confirmed: " + str(stopped.get("stop_error") or "unknown"))
        with _STATE_LOCK:
            if _SERVICES.get(key) is not None:  # a stop finishing its log and outputs, or a newer start
                raise RuntimeError("another call still holds this service name")
    backend_cwd = map_host_path(executor, host_cwd)
    from ouroboros.body_candidate import executor_environment
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX, SCOPE_VALUE, birth_text, mint_marker
    candidate_env = executor_environment(ctx, host_cwd, executor=executor, map_path=map_host_path)
    record = _ExecutorService(
        service_id=key,
        task_id=str(getattr(ctx, "task_id", "") or "manual"),
        name=name,
        executor=executor,
        output_context=output_context,
        cmd=[str(part) for part in cmd],
        host_cwd=host_cwd,
        backend_cwd=backend_cwd,
        cwd_root=cwd_root,
        cwd_base=str(cwd_base),
        cwd_source=str(cwd_source),
        skill_name=str(skill_name),
        outputs=list(outputs),
        before_outputs=before_outputs,
        keep_alive=bool(keep_alive),
        readiness=dict(readiness or {}),
        env=env,
        secret_values=secret_values,
        drive_root=drive_root,
        scope_marker=mint_marker(LAUNCH_SCOPE_PREFIX),
    )
    if executor.kind == "local":
        from ouroboros.launch_custody import open_local_service_log
        from ouroboros.maintenance_retirement import artifact_changed
        from ouroboros.process_custody import spawn_supervised
        # A service inside the bound body candidate runs isolated; a refusal precedes any log.
        base_env = candidate_env if candidate_env is not None else _executor_service_env()
        log_path, log_fh = open_local_service_log(drive_root, record.task_id, name, record.scope_marker,
                                                  keep_alive=record.keep_alive, executor=True)
        artifact_changed(drive_root)

        from ouroboros.owner_pause import _member_coordinates
        from ouroboros.process_scope import record_task_group, scoped_child_env, task_launch_target

        # A task-scoped service is the task's: its launch carries the task marker and its
        # group is recorded; a keep/session service is handed to the installation and sheds
        # every task marker (inheritance is not a lifetime transfer).
        scope_root, _, scope_task = _member_coordinates(ctx)
        scope_target = None if record.keep_alive else task_launch_target(
            invocation_binding(), drive_root=scope_root, task_id=scope_task)
        def publish_process(proc):
            record.local_proc = proc
            record.backend_pid = str(proc.pid)
            record.backend_log_path = str(log_path)
            with _STATE_LOCK:
                _SERVICES[key] = record
            if scope_target is not None:
                record.leader_birth = str((record_task_group(*scope_target, proc.pid) or {}).get("leader_birth") or "")
            if _panic_requested:
                raise RuntimeError(f"Emergency Stop during service spawn: {request_process_tree_kill(proc)}")

        try:
            spawn_supervised(
                record.cmd, drive_root=drive_root,
                purpose=f"workspace_service:{name}", scope="session" if record.keep_alive else "task",
                owner_task_id=record.task_id, on_spawn=publish_process, cwd=str(host_cwd),
                stdout=log_fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, scope_marker=record.scope_marker,
                # Host interpreter overlay applies only to the local executor; the scope
                # marker (or its shedding) is the last word, after every overlay.
                env={**scoped_child_env(overlay_env(overlay_env(base_env, env_overlay), env), scope_target),
                     record.scope_marker: SCOPE_VALUE},
            )
        finally:
            log_fh.close()
        if not record.leader_birth and getattr(record.local_proc, "returncode", 0) is None:  # an unreaped Popen
            record.leader_birth = birth_text(record.local_proc.pid)  # unreaped: still this child's pid
    else:
        if executor.network == "none":
            _assert_docker_network_none(executor.container_name)
        log_path = f"/tmp/ouroboros-service-{record.task_id}-{name}.log"
        prefix = f"OUROBOROS_SERVICE_ENV_{uuid.uuid4().hex}_"
        target_env = overlay_env(candidate_env or {}, env)
        aliases = {key: f"{prefix}{index}" for index, key in enumerate(target_env)}
        shell = _docker_service_start_shell(record, log_path, aliases, replace_env=candidate_env is not None)
        proc = _submit_service_command(
            ["docker", "exec", *[part for alias in aliases.values() for part in ("--env", alias)],
             executor.container_name, "sh", "-lc", shell],
            # Target PATH/DOCKER_HOST/LD_PRELOAD must not reconfigure the host
            # CLI. Only inert aliases cross this hop; values stay out of argv.
            **({"env": {**os.environ, **{aliases[key]: value for key, value in target_env.items()}}} if target_env else {}),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0:
            from ouroboros.tool_custody import retain_unconfirmed_host_operation
            retain_unconfirmed_host_operation("backend_service_start_unconfirmed")
            raise RuntimeError(_service_diagnostic(
                proc.stderr.strip() or proc.stdout.strip() or "docker service start failed", secret_values,
            ))
        lines = (proc.stdout or "").strip().splitlines()
        record.backend_pid = lines[-1].strip() if lines else ""
        if not record.backend_pid.isdigit():
            from ouroboros.tool_custody import retain_unconfirmed_host_operation
            retain_unconfirmed_host_operation("backend_service_identity_unconfirmed")
            raise RuntimeError("backend service identity was not confirmed")
        record.backend_log_path = log_path
        with _STATE_LOCK:
            _SERVICES[key] = record
    if record.local_proc is None or "_ouroboros_launch_stop" not in vars(record.local_proc):
        # A server-held Job service already has the exact indexed launch row from spawn_supervised.
        record.durable_record_path = _register_service_process(drive_root, record)
    if executor.kind != "local" and record.durable_record_path is not None:
        proc._invocation_confirm()
    _wait_readiness(record)
    return _service_payload(record)


def _submit_service_command(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Start the Docker CLI under the Pause gate; wait outside it."""
    proc, confirmed = _handed_off_popen("backend_service", cmd, **kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=20)
    except Exception as exc:
        from ouroboros.tool_custody import retain_unconfirmed_host_operation
        retain_unconfirmed_host_operation("backend_service_start_unconfirmed")
        if isinstance(exc, subprocess.TimeoutExpired):
            proc.kill()
            proc.communicate()
        # The host CLI ended; no backend service receipt was obtained.
        raise
    result = subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
    result._invocation_confirm = confirmed  # only the backend receipt, never CLI exit, discharges it
    return result


def service_status(ctx: Any, name: str) -> dict[str, Any] | None:
    with _STATE_LOCK:
        record = _SERVICES.get(service_key(ctx, name))
    if record is None:
        return None
    return _service_payload(record)


def service_execution_facts(service_id: str) -> dict[str, Any] | None:
    """One executor service's start identity and execution state, without readiness work.

    The local backend's Popen gives the real return code. Docker gives state only:
    its leader probe's own exit status is not the service's, so ``returncode``
    stays ``None`` and an inconclusive probe reads ``unknown``. ``None`` = no record.
    """
    with _STATE_LOCK:
        record = _SERVICES.get(service_id)
    if record is None:
        return None
    if record.executor.kind == "local" and record.local_proc is not None:
        rc = record.local_proc.poll()
        state = "running" if rc is None else "exited"
    else:
        rc, state = None, _safe_service_state(record)
    return {"service_id": service_id, "started_at": record.started_at, "backend_pid": record.backend_pid,
            "state": state, "returncode": rc}


def service_logs(ctx: Any, name: str, tail: int) -> dict[str, Any] | None:
    with _STATE_LOCK:
        record = _SERVICES.get(service_key(ctx, name))
    if record is None:
        return None
    return {
        **_service_payload(record),
        "tail": redact_projection(_service_diagnostic(
            _read_service_tail(record, tail), record.secret_values,
        )).value,
    }


def _stop_service_record(record: _ExecutorService, *, wait: bool = True, graceful: bool = True,
                         ended: dict[str, Any] | None = None, finish: Any = None) -> dict[str, Any] | None:
    """Stop one owned process and finalize its local log before forgetting env.
    Unconfirmed termination keeps the record (a waited local stop: every process its launch identity
    reaches, ``process_scope.end_held_processes``, which reconciles with the launch's custody; owed
    identities are kept here and on the launch's ledger row); Docker cleanup confirms group
    quiescence. ``ended``: that answer from a combined pass. Of stops that overlap, the first to
    confirm this object finalizes it, with ``finish(payload)`` (its outputs), and only then frees the
    name, since a new start reuses the log path; any other returns ``None`` and touches nothing."""
    cleanup: dict[str, Any] = {}

    def failed(message: str, **facts: Any) -> dict[str, Any]:
        payload = _service_payload(record)
        payload.update(stop_failed=True, cleanup_dispatched=False,
                       stop_error=_service_diagnostic(message, record.secret_values),
                       **({"process_cleanup": cleanup} if cleanup else {}), **facts)
        return payload

    def lost() -> bool:
        return _SERVICES.get(record.service_id) is not record or record.finalizing

    with _STATE_LOCK:
        if lost():
            return None
    try:
        if record.executor.kind == "local":
            if wait and record.local_proc is not None:
                from ouroboros.process_scope import end_held_processes, held_item

                answer = ended or end_held_processes([held_item(record, record.local_proc)],
                                                     graceful=graceful)[record.service_id]
                cleanup, record.leader_birth, record.known_members = answer["facts"], answer["birth"], answer["known"]
                if not cleanup.get("exit_confirmed"):
                    return failed("local service processes are not confirmed ended")
            elif record.local_proc is not None:
                if "_ouroboros_launch_stop" in vars(record.local_proc):
                    request_process_tree_kill(record.local_proc)
                    return failed("the kept Job's exit is not confirmed by a request")
                if record.local_proc.poll() is None:
                    kill_process_tree(record.local_proc)
            if _safe_service_state(record) != "exited":
                return failed("local service termination is not confirmed")
        else:
            proc = subprocess.run(
                ["docker", "exec", record.executor.container_name, "sh", "-lc", _docker_service_stop_shell(record.backend_pid)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                timeout=10 if wait else 5,
            )
            if proc.returncode != 0:
                return failed(proc.stderr.strip() or proc.stdout.strip() or "docker service stop failed")
            # Stop confirmation is a group-quiescence fact.  Service status
            # remains leader-scoped, but cleanup/fence custody must retain any
            # live member left behind by a zombie or exited leader.
            probe_state = _docker_observe_state(
                record.executor.container_name, record.backend_pid, scope="group", timeout=10,
            )
            if probe_state != "exited":
                return failed(f"docker service stop returned success but process-group confirmation is {probe_state}")
    except Exception as exc:
        return failed(f"{type(exc).__name__}: {exc}")
    with _STATE_LOCK:
        if lost():
            return None  # a parallel stop won it first: that one finalizes its log and outputs
        record.finalizing = True
    try:
        payload = _service_payload(record, state="stopped")
        if cleanup:
            payload["process_cleanup"] = cleanup
        if record.executor.kind == "docker_exec":
            payload["cleanup_dispatched"] = True
        elif record.drive_root is not None:
            from ouroboros.tools.services import _finalize_service_log_for_drive

            payload["log_finalization"] = _finalize_service_log_for_drive(
                record.drive_root, record, log_path=pathlib.Path(record.backend_log_path),
            )
        if finish is not None:
            finish(payload)
        return payload
    finally:
        _forget_process(record.durable_record_path)
        with _STATE_LOCK:
            if _SERVICES.get(record.service_id) is record:
                _SERVICES.pop(record.service_id)


def stop_service(ctx: Any, name: str, finish: Any = None) -> dict[str, Any] | None:
    """``finish(payload)``: what a confirmed stop still does with the name held (its declared outputs). ``None``: no
    such service, or another stop of it is the one finishing."""
    with _STATE_LOCK:
        record = _SERVICES.get(service_key(ctx, name))
    if record is None:
        return None

    def outputs(payload: dict[str, Any]) -> None:
        payload["_before_outputs"] = record.before_outputs
        payload["_output_context"] = record.output_context
        if finish is not None:
            finish(payload)

    return _stop_service_record(record, finish=outputs)


def stop_task_services(ctx: Any) -> list[dict[str, Any]]:
    task_id = str(getattr(ctx, "task_id", "") or "manual")
    kept, stopped = [], []
    for record in _services_snapshot():
        if record.task_id != task_id:
            continue
        if record.keep_alive and (record.local_proc is None or hasattr(record.local_proc, "_ouroboros_custody")):
            kept.append({**_service_payload(record, note="keep_alive"), "lifecycle": "kept"})  # custody took it
            continue
        try:
            from ouroboros.tools.services import _finalize_executor_service_outputs

            payload = stop_service(ctx, record.name, lambda done: _finalize_executor_service_outputs(ctx, done))
            if payload is not None:
                payload["lifecycle"] = (
                    "cleanup_pending"
                    if payload.get("stop_failed") or payload.get("cleanup_dispatched") is False
                    else "stopped"
                )
                stopped.append(payload)
        except Exception:
            pass
    return [*kept, *stopped]


def kill_all_services(
    drive_root: pathlib.Path | None = None,
    *,
    wait: bool = True,
    request_only: bool = False,
    durable: bool = True,
) -> list[dict[str, Any]]:
    """``durable=False``: in-memory services only (the exit stop settles durable records itself)."""
    global _panic_requested
    if request_only:
        _panic_requested = True
        return [
            {"service_id": record.service_id, **(
                request_process_tree_kill(record.local_proc) if record.local_proc is not None
                else {"requested": False, "scope": "backend", "error": "backend-only process requires executor settlement"}
            )}
            for record in _SERVICES.copy().values()
        ]
    records = _services_snapshot()
    if not wait:  # Emergency Stop's settle step: what a Popen identifies first, no census, no durable read before it
        stopped = [payload for payload in (_stop_service_record(record, wait=False) for record in records) if payload]
        if durable:
            stopped.extend(_kill_durable_service_records(drive_root, wait=False))
        return stopped
    from ouroboros.process_custody import spared_daemon_roots
    from ouroboros.process_scope import end_held_processes, held_item

    memory_paths = {record.durable_record_path for record in records if record.durable_record_path is not None}
    leftover = [(path, record) for path, record in _owned_process_records(drive_root, "service", launches=True)
                if path not in memory_paths] if durable else []
    held = [held_item(record, record.local_proc) for record in records
            if record.executor.kind == "local" and record.local_proc]
    others = _record_targets([(path, record) for path, record in leftover if _recorded_launch(record)])
    together = end_held_processes(held, others=others, others_spared=spared_daemon_roots(drive_root) if others else (),
                                  graceful=False) if held or others else {}  # every local service: one census, one wait
    stopped = [payload for payload in (_stop_service_record(record, graceful=False, ended=together.get(record.service_id))
                                       for record in records) if payload]
    stopped.extend(_settle_durable_record(path, record, wait=True, ended=together.get(str(path)))
                   for path, record in leftover)
    return stopped


def _kill_durable_service_records(drive_root: pathlib.Path | None, *, wait: bool = True) -> list[dict[str, Any]]:
    memory_paths = {record.durable_record_path for record in _services_snapshot() if record.durable_record_path is not None}
    return [_settle_durable_record(path, record, wait=wait)
            for path, record in _owned_process_records(drive_root, "service", launches=IS_WINDOWS) if path not in memory_paths]


def validate_process_env(value: Any) -> dict[str, str]:
    """Validate an explicit env map without coercing or exposing its values."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("env must be an object of string names and string values")
    for key, item in value.items():
        if not isinstance(key, str) or not key or "=" in key or "\x00" in key:
            raise ValueError("env names must be nonempty strings without '=' or NUL")
        if not isinstance(item, str) or "\x00" in item:
            raise ValueError("env values must be strings without NUL")
    return dict(value)


def resolve_process_env(
    env: Any = None, env_from_settings: Any = None, *, settings: dict[str, Any] | None = None,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Resolve admitted references over literal env, retaining Settings secrecy.

    The caller owns authority to supply settings. Ordinary literal values and
    ordinary Settings fields are not secrets merely because they are selected.
    """
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.secret_masking import MASKED_SECRET_SETTING_KEYS, is_custom_secret_setting_key

    literal, refs = validate_process_env(env), validate_process_env(env_from_settings)
    selected, secrets = {}, {}
    for name, reference in refs.items():
        if not reference or settings is None or reference not in settings:
            raise ValueError(f"env_from_settings: setting for {name!r} is missing")
        value = settings[reference]
        if not isinstance(value, str) or "\x00" in value:
            raise ValueError(f"env_from_settings: setting for {name!r} must be a string without NUL")
        key = name.upper() if IS_WINDOWS else name
        selected[key] = value
        secrets[key] = (reference in MASKED_SECRET_SETTING_KEYS
                        or is_custom_secret_setting_key(reference, known_setting_keys=SETTINGS_DEFAULTS))
    return overlay_env(literal, selected), tuple(value for key, value in selected.items() if secrets[key] and value)


def service_env() -> dict[str, str]:
    """Compatible minimal host environment; redaction belongs to diagnostics."""
    allowed_exact = {
        "PATH",
        "HOME",
        "USERPROFILE",
        # Login name, not a secret: keychain/identity lookups need it (a CLI
        # whose credentials are keyed by account name finds nothing without it).
        "USER",
        "LOGNAME",
        "USERNAME",
        "APPDATA",
        "LOCALAPPDATA",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "NODE_PATH",
        "SystemRoot",
        "SYSTEMROOT",
        "WINDIR",
        "windir",
        "COMSPEC",
        "ComSpec",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
        "PROGRAMDATA",
        "ProgramData",
        "ProgramFiles",
        "PROGRAMFILES",
        "ProgramFiles(x86)",
        "PROGRAMFILES(X86)",
    }
    allowed_casefold = {key.casefold() for key in allowed_exact}
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        if key.casefold() not in allowed_casefold and not key.startswith("LC_"):
            continue
        env[key] = str(value)
    from ouroboros.process_scope import installation_scope_entries
    from ouroboros.node_runtime import forward_playwright_node

    env.update(installation_scope_entries(os.environ))  # a service stays in the installation's scope
    forward_playwright_node(env)  # both local service doors use this baseline; caller overrides still win
    return env


def _executor_service_env() -> dict[str, str]:
    # External-workspace service: strip the Ouroboros repo from PYTHONPATH so the
    # target project cannot shadow-import Ouroboros's own modules (R2).
    return scrub_repo_from_pythonpath(service_env(), _system_repo_dir())


def _docker_env_command(command: str, aliases: dict[str, str] | None, *, replace_env: bool = False) -> str:
    """Expand selected values only in the target, never in host argv or shell code."""
    if not aliases:
        return command
    unset = "-i" if replace_env else shlex.join([part for alias in aliases.values() for part in ("-u", alias)])
    assignments = " ".join(f'{shlex.quote(key)}="${{{alias}}}"' for key, alias in aliases.items())
    if replace_env:
        assignments = 'PATH="$PATH" ' + assignments  # backend executable search, never the host PATH
    return f"env {unset} -- {assignments} {command}"


def _docker_group_requirement(pidfile: str = "") -> str:
    # No inherited-group fallback: cleanup owns only a group whose id is the recorded leader. The empty launch
    # may be settled positively, but a missing/unreadable receipt after a launch never proves absence.
    empty = f"printf completed > {shlex.quote(pidfile)}; " if pidfile else ""
    return ("command -v setsid >/dev/null 2>&1 || { " + empty +
            "printf 'Container requires setsid for process isolation; command not started.\\n' >&2; exit 127; }; ")


def _docker_exec_wrapper(command: str, pidfile: str) -> str:
    """One group and wait receipt for foreground/attached calls. Save stdin before POSIX backgrounding replaces
    it with /dev/null; a completed leader still names its group until bounded settlement confirms it ended."""
    quoted = shlex.quote(pidfile)
    return (f"rm -f {quoted}; " + _docker_group_requirement(pidfile) + "exec 3<&0; " +
            f"setsid sh -c {shlex.quote('exec ' + command)} <&3 3<&- & pid=$!; exec 3<&-; "
            f"echo $pid > {quoted}; wait $pid; rc=$?; echo completed:$pid > {quoted}; exit $rc")


def _docker_service_start_shell(record: _ExecutorService, log_path: str, aliases: dict[str, str] | None = None,
                                *, replace_env: bool = False) -> str:
    command = _docker_env_command(shlex.join(record.cmd), aliases, replace_env=replace_env)
    exec_payload = shlex.quote(f"exec {command}")
    quoted_cwd = shlex.quote(record.backend_cwd)
    quoted_log = shlex.quote(log_path)
    return (
        _docker_group_requirement() + f"cd {quoted_cwd} || exit $?; "
        f"nohup setsid sh -c {exec_payload} > {quoted_log} 2>&1 & echo $!"
    )


def _docker_service_stop_shell(backend_pid: str) -> str:
    pid = str(backend_pid or "").strip()
    if pid.isdigit() and int(pid) > 0:
        return f"pid={pid}; " + _docker_stop_group_shell()
    quoted_pid = shlex.quote(pid)
    return (
        f"printf 'invalid backend service pid: %s\\n' {quoted_pid} >&2; exit 1"
    )


def _docker_stop_group_shell() -> str:
    """Signal the recorded $pid/group, then require quiescence, not a reap."""
    return (
        "kill -TERM -$pid 2>/dev/null || kill -TERM $pid 2>/dev/null || true; "
        "sleep 0.5; "
        "kill -KILL -$pid 2>/dev/null || kill -KILL $pid 2>/dev/null || true; "
        f"{_docker_proc_observer_function()}; "
        '_probe=$(_ouroboros_proc_observe "$pid" group); _probe_rc=$?; '
        'if [ "$_probe" != exited ] || [ "$_probe_rc" -ne 0 ]; then '
        'printf "backend process group is %s\\n" "$_probe" >&2; exit 1; fi'
    )


def _service_payload(record: _ExecutorService, *, state: str | None = None, note: str = "") -> dict[str, Any]:
    from ouroboros.process_census import launch_id
    actual_state = state if state is not None else _safe_service_state(record)
    if actual_state == "running":
        _refresh_executor_service_readiness(record)
        # Readiness scanning and the state probe are separate operations.  A
        # process can settle during the scan, so re-poll before serializing a
        # running+ready claim (for both local and Docker backends).
        actual_state = _safe_service_state(record)
    observed_at = record.ready_observed_at
    payload = {
        "service_id": record.service_id,
        "name": record.name,
        "task_id": record.task_id,
        "state": actual_state,
        "ready": actual_state == "running" and bool(observed_at),
        "ready_observed_at": observed_at or None,
        "executor": {
            "id": record.executor.executor_id,
            "type": record.executor.kind,
            "network": record.executor.network,
            **({"container_name": record.executor.container_name} if record.executor.kind == "docker_exec" else {}),
        },
        "backend_pid": record.backend_pid,
        "backend_cwd": record.backend_cwd,
        "host_cwd": str(record.host_cwd),
        "launch_id": launch_id(getattr(record, "scope_marker", "")),
        "returncode": getattr(getattr(record, "local_proc", None), "returncode", None),
        "cwd_root": record.cwd_root,
        "cwd_base": record.cwd_base,
        "cwd_source": record.cwd_source,
        "skill_name": record.skill_name,
        "cmd": _redacted_cmd(record.cmd, getattr(record, "secret_values", ())),
        "outputs": list(record.outputs),
        "keep_alive": bool(record.keep_alive),
        "backend_log_path": record.backend_log_path,
        "uptime_sec": round(max(0.0, time.time() - record.started_at), 3),
        "ts": utc_now_iso(),
    }
    if note:
        payload["note"] = _service_diagnostic(note, getattr(record, "secret_values", ()))
    return payload


def _service_state(record: _ExecutorService) -> str:
    if record.executor.kind == "local":
        proc = record.local_proc
        if proc is None:
            return "exited"
        try:
            return "running" if proc.poll() is None else "exited"
        except Exception:
            return "unknown"
    return _docker_observe_state(record.executor.container_name, record.backend_pid,
                                 scope="leader", timeout=10)


def _safe_service_state(record: _ExecutorService) -> str:
    """Never let an inconclusive state probe discard cleanup custody."""

    try:
        state = _service_state(record)
    except Exception:
        return "unknown"
    return state if state in {"running", "exited", "unknown"} else "unknown"


def _read_service_tail(record: _ExecutorService, chars: int) -> str:
    limit = max(1, min(int(chars or 8000), _MAX_SERVICE_LOG_TAIL_CHARS))
    if record.executor.kind == "local":
        path = pathlib.Path(record.backend_log_path)
        if not path.exists():
            return ""
        with path.open("rb") as fh:
            fh.seek(max(0, path.stat().st_size - limit))
            return fh.read(limit).decode("utf-8", errors="replace")
    proc = subprocess.run(
        ["docker", "exec", record.executor.container_name, "sh", "-lc", f"tail -c {limit} {shlex.quote(record.backend_log_path)} 2>/dev/null || true"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=10,
    )
    return proc.stdout or ""


def _wait_readiness(record: _ExecutorService) -> None:
    timeout = min(max(float(record.readiness.get("timeout_sec") or 0), 0.0), 25.0)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _refresh_executor_service_readiness(record) or _safe_service_state(record) != "running":
            return
        time.sleep(0.2)


def _refresh_executor_service_readiness(record: _ExecutorService) -> str:
    """The first observer advances the cursor and latches its timestamp in the same critical section."""
    with record.readiness_lock:
        if not record.ready_observed_at:
            rule = record.readiness
            marker = str(rule.get("log_contains") or rule.get("stdout_contains") or "").strip()
            if not marker or (
                _read_local_service_marker(record, pathlib.Path(record.backend_log_path), marker)
                if record.executor.kind == "local" else _read_docker_service_marker(record, marker)
            ):
                record.ready_observed_at = utc_now_iso()
        return record.ready_observed_at


def _read_docker_service_marker(record: _ExecutorService, marker: str) -> bool:
    """Read one bounded unseen remote-log chunk and scan it with carry bytes."""

    needle = str(marker).encode("utf-8")
    if not needle:
        return True
    offset = int(getattr(record, "readiness_log_offset", 0) or 0)
    identity = getattr(record, "readiness_log_identity", None)
    carry = bytes(getattr(record, "readiness_log_carry", b"") or b"")
    for attempt in range(2):
        path = shlex.quote(record.backend_log_path)
        shell = (
            f"meta=$(stat -c '%d:%i:%s' {path} 2>/dev/null) || exit 2; "
            "printf '%s\\n' \"$meta\"; "
            f"tail -c +{offset + 1} {path} 2>/dev/null | head -c {_READINESS_SCAN_CHUNK_BYTES}"
        )
        try:
            proc = subprocess.run(
                ["docker", "exec", record.executor.container_name, "sh", "-lc", shell],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
            )
        except Exception:
            return False
        if proc.returncode != 0:
            return False
        output = bytes(proc.stdout or b"")
        header, sep, chunk = output.partition(b"\n")
        if not sep:
            return False
        try:
            dev_text, ino_text, size_text = header.decode("ascii").split(":", 2)
            remote_identity = (int(dev_text), int(ino_text))
            remote_size = int(size_text)
        except (ValueError, UnicodeDecodeError):
            return False
        if identity != remote_identity or remote_size < offset:
            # Rotation/truncation is a new stream.  Same-inode same-size rewrites
            # remain advisory, as they are not distinguishable from ordinary
            # append-only logs without imposing a second state machine.
            identity = remote_identity
            offset = 0
            carry = b""
            record.readiness_log_identity = identity
            record.readiness_log_offset = 0
            record.readiness_log_carry = b""
            if attempt == 0:
                continue
        record.readiness_log_identity = remote_identity
        record.readiness_log_offset = offset + len(chunk)
        window = carry + chunk
        carry_size = max(0, len(needle) - 1)
        record.readiness_log_carry = window[-carry_size:] if carry_size else b""
        return needle in window
    return False


def _read_local_service_marker(record: Any, path: pathlib.Path, marker: str) -> bool:
    """Incrementally scan a local service log, preserving marker-boundary bytes."""

    needle = str(marker).encode("utf-8")
    if not needle:
        return True
    try:
        file_stat = path.stat()
        identity = (int(file_stat.st_dev), int(file_stat.st_ino))
        offset = int(getattr(record, "readiness_log_offset", 0) or 0)
        if getattr(record, "readiness_log_identity", None) != identity or file_stat.st_size < offset:
            record.readiness_log_identity = identity
            record.readiness_log_offset = 0
            record.readiness_log_carry = b""
        with path.open("rb") as fh:
            position = int(getattr(record, "readiness_log_offset", 0) or 0)
            fh.seek(position)
            carry = bytes(getattr(record, "readiness_log_carry", b"") or b"")
            carry_size = max(0, len(needle) - 1)
            while position < file_stat.st_size:
                chunk = fh.read(min(64 * 1024, file_stat.st_size - position))
                if not chunk:
                    break
                position += len(chunk)
                record.readiness_log_offset = position
                window = carry + chunk
                if needle in window:
                    record.readiness_log_carry = window[-carry_size:] if carry_size else b""
                    return True
                carry = window[-carry_size:] if carry_size else b""
            record.readiness_log_carry = carry
    except OSError:
        return False
    return False
