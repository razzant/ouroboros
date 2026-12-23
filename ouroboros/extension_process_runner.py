"""Out-of-process execution for native-risk extension skills.

The host process may safely catalog and dispatch extensions whose isolated
dependencies include native wheels: plugin import and handler execution happen
in a per-call child process, so Rust/C aborts cannot take down server.py.
HTTP response children live through streaming and cleanup; one-shot calls keep
their existing timeout and result-size contracts. A tool call's child binds
that one call for its Stop (``get_stop_state``) and returns a refusal it handed
out beside the extension's result (``step_stop``); the host joins it to its own
invocation before typing the result.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, suppress

import asyncio
import base64
import contextvars
import functools
import inspect
import json
import logging
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import uuid
import weakref
from types import SimpleNamespace
from typing import Any, Callable, Dict, List

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ouroboros.config import EXTENSION_CHILD_CLEANUP_GRACE_SEC
from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS
from ouroboros.platform_layer import (
    merge_hidden_kwargs, posix_signal_name, subprocess_new_group_kwargs,
)
from ouroboros.process_containment import seconds_left
from ouroboros.skill_loader import find_skill, grant_status_for_skill, skill_state_dir
from ouroboros.skill_token import (
    WatchSettings, WatchSettingsChanged, check_watch_dispatch, in_watch_dispatch, watch_settings_scope,
)
from ouroboros.tool_effects import bound_tool_installation
from ouroboros.tools.process_facts import publish_process_facts
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.shell_process import _kill_process_group, contained_popen, retire_tracked, tracked_start
from ouroboros.tools.skill_exec import PYTHON_STDIO_ENCODING, _scrub_env
from ouroboros.usage_accounting import current_usage_scope, record_unmetered_external_dispatch
from ouroboros.utils import sanitize_tool_result_for_log

log = logging.getLogger(__name__)

_NATIVE_SUFFIXES = {".so", ".pyd", ".dylib", ".dll"}
_STDOUT_CAP = 512 * 1024
_STDERR_CAP = 128 * 1024
_INPUT_CAP = 1024 * 1024
_RESULT_CAP = 512 * 1024
_STEP_STOP_CAP = 512  # extra wire bytes for the host's refusal on a tool call
_RESULT_SIZE_ERROR = "extension child protocol result exceeded safety cap"
_CATALOG_TIMEOUT_SEC = 30
_RUNTIME_MODE_ENV_KEYS = ("OUROBOROS_BOOT_RUNTIME_MODE", "OUROBOROS_RUNTIME_MODE")
_POSIX_SIGABRT = 6


class ExtensionProcessError(RuntimeError):
    """A child extension process failed without crashing the host."""

    def __init__(self, message: str, *, failure_kind: str = "error") -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


# The call found another reviewed payload or installation than the one its host bound; no handler ran.
PAYLOAD_REPLACED = "payload_replaced"
_BOUND_INTERACTIONS = {"route", "ws"}
_INTERACTION_REFUSALS = (PAYLOAD_REPLACED, "activation_unsettled", "skill_replacement_in_progress",
                         "live_coordination_unavailable")
# Call-boundary argument mismatch before the extension handler body executes (classified as TOOL_ARG_ERROR).
ARG_ERROR = "arg_error"
WATCH_SETTINGS_CHANGED = "watch_settings_changed"


def _require_bound_payload(skill_name: str, expected: str, found: Any) -> None:
    if expected and str(found or "") != expected:
        raise ExtensionProcessError(
            f"extension {skill_name!r} payload changed after this call was bound "
            f"(bound {expected[:12]}, found {str(found or '')[:12] or 'none'}); call it again",
            failure_kind=PAYLOAD_REPLACED)


def _format_child_returncode(returncode: int) -> str:
    """Render child deaths in operator-readable form without trusting stderr."""

    try:
        code = int(returncode)
    except (TypeError, ValueError):
        return f"returncode={returncode}"
    if code < 0:
        signum = -code
        sig_name = posix_signal_name(signum)
        return f"signal={sig_name}({signum}), returncode={code}"
    if code >= 128:
        signum = code - 128
        sig_name = posix_signal_name(signum)
        if sig_name:
            return f"signal={sig_name}({signum}), returncode={code}"
    return f"returncode={code}"


def _quiet_python_abort() -> None:
    """Terminate a macOS extension child without asking CrashReporter for a dialog."""

    try:
        sys.stderr.write("Ouroboros extension child intercepted os.abort(); exiting quietly with code 134.\n")
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(134)


def _quiet_sigabrt(signum, _frame) -> None:
    """Exit from child SIGABRT handlers instead of letting macOS show a crash dialog."""

    try:
        raw_signum = int(signum or signal.SIGABRT)
    except Exception:
        raw_signum = _POSIX_SIGABRT
    exit_signum = _POSIX_SIGABRT if raw_signum == int(signal.SIGABRT) else raw_signum
    try:
        sys.stderr.write(f"Ouroboros extension child intercepted SIGABRT({raw_signum}); exiting quietly.\n")
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(128 + exit_signum)


def _bootstrap_quiet_child_crash_reporting() -> Dict[str, Any]:
    """Best-effort macOS child-only crash UX guard before plugin import."""

    status: Dict[str, Any] = {"enabled": False, "platform": sys.platform, "actions": [], "warnings": []}
    if sys.platform != "darwin" or os.environ.get("OUROBOROS_EXTENSION_PROCESS_CHILD") != "1":
        return status
    status["enabled"] = True
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        status["actions"].append("disable_core_dumps")
    except Exception as exc:
        status["warnings"].append(f"core_dump_limit_failed:{type(exc).__name__}")
    try:
        signal.signal(signal.SIGABRT, _quiet_sigabrt)
        status["actions"].append("quiet_sigabrt_handler")
    except Exception as exc:
        status["warnings"].append(f"sigabrt_handler_failed:{type(exc).__name__}")
    try:
        os.abort = _quiet_python_abort  # type: ignore[method-assign]
        status["actions"].append("quiet_python_os_abort")
    except Exception as exc:
        status["warnings"].append(f"os_abort_patch_failed:{type(exc).__name__}")
    if status["warnings"]:
        try:
            sys.stderr.write(
                "Ouroboros extension child quiet-crash bootstrap warning: "
                + ", ".join(status["warnings"])
                + "\n"
            )
            sys.stderr.flush()
        except Exception:
            pass
    return status


def extension_has_native_deps(skill_dir: pathlib.Path) -> bool:
    """Return True if a skill payload or isolated env contains native modules."""

    root = pathlib.Path(skill_dir)
    try:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _NATIVE_SUFFIXES:
                return True
    except OSError:
        return False
    return False


def extension_requires_process_isolation(skill_dir: pathlib.Path, dependency_site_dirs_enabled: bool) -> bool:
    """Policy hook for native-risk extension isolation."""

    return bool(dependency_site_dirs_enabled) or extension_has_native_deps(skill_dir)


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(k): _json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [_json_safe(v) for v in value]
        return str(value)


def answer_data(value: Any) -> Any:
    """A skill's answer as it is now: its words, or its data as JSON carries it (a handler may change its own later).
    Data that contains itself is JSON to nobody, and the action already happened: its Python text is shown."""
    if isinstance(value, str):
        return str.__str__(value)
    try:
        return json.loads(json.dumps(_json_safe(value)))
    except (ValueError, RecursionError):
        return str(value)


def answer_text(value: Any) -> str:
    """A skill's answer as the text the mind and the host's readers get: its own words as they are, data as JSON.
    Python's repr of the same data reads as no JSON, so a returned ``{"ok": False}`` was recorded as a success."""
    data = "" if value is None else answer_data(value)
    if isinstance(data, str):
        return data
    # Half an emoji in a remote answer is no UTF-8: it stays the escape JSON itself writes.
    return json.dumps(data, ensure_ascii=False).encode("utf-8", "backslashreplace").decode("utf-8")


def _protocol_json(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _write_child_result(payload: Dict[str, Any], result: Dict[str, Any], *,
                        step_stop: Dict[str, Any] | None = None) -> None:
    from ouroboros.extension_plugin_api import STEP_STOP

    raw_result_path = str(payload.get("result_path") or "")
    if not raw_result_path:
        return
    data = _protocol_json(result)
    if len(data) > _RESULT_CAP:
        result = {"ok": False, "error": _RESULT_SIZE_ERROR}
        data = _protocol_json(result)
    if step_stop is not None:
        envelope = _protocol_json({**result, STEP_STOP: step_stop})
        if len(envelope) - len(data) > _STEP_STOP_CAP:
            raise ExtensionProcessError("extension child Stop record exceeded safety cap")
        data = envelope
    _write_private_bytes(pathlib.Path(raw_result_path), data)


def _read_child_result(path: pathlib.Path, *, tool_call: bool) -> Dict[str, Any]:
    from ouroboros.extension_plugin_api import STEP_STOP

    limit = _RESULT_CAP + (_STEP_STOP_CAP if tool_call else 0)
    with path.open("rb") as fh:
        data = fh.read(limit + 1)
    if len(data) > limit:
        raise ExtensionProcessError(_RESULT_SIZE_ERROR)
    try:
        result = json.loads(data.decode("utf-8") or "{}")
    except json.JSONDecodeError as exc:
        raise ExtensionProcessError(f"extension child returned invalid JSON: {exc}") from exc
    if not isinstance(result, dict):
        raise ExtensionProcessError("extension child returned invalid protocol shape")
    if tool_call and STEP_STOP in result:
        stop = result[STEP_STOP]
        # Only the canonical transport envelope may spend the reserve. Count every other field,
        # including the opaque producer report, against the original byte limit.
        if not isinstance(stop, dict) or data != _protocol_json(result):
            raise ExtensionProcessError(_RESULT_SIZE_ERROR)
        ordinary = _protocol_json({key: value for key, value in result.items() if key != STEP_STOP})
        if len(data) - len(ordinary) > _STEP_STOP_CAP:
            raise ExtensionProcessError(_RESULT_SIZE_ERROR)
        if len(ordinary) > _RESULT_CAP:
            return {"ok": False, "error": _RESULT_SIZE_ERROR, STEP_STOP: stop}
    elif len(data) > _RESULT_CAP:
        raise ExtensionProcessError(_RESULT_SIZE_ERROR)
    return result


def _ensure_private_dir(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        path.chmod(0o700)
    except OSError:
        pass


def _write_private_bytes(path: pathlib.Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
    finally:
        if fd >= 0:
            os.close(fd)


def _tool_context_payload(ctx: ToolContext) -> Dict[str, Any]:
    callback = getattr(ctx, "call_ref", "")
    owner_dm = getattr(ctx, "owner_dm_condition", None)
    return {
        "task_id": str(ctx.task_id or ""),
        "current_chat_id": ctx.current_chat_id,
        "current_task_type": str(ctx.current_task_type or ""),
        "drive_root": str(ctx.drive_root or ""),
        "workspace_root": str(ctx.workspace_root or ""),
        "workspace_mode": str(ctx.workspace_mode or ""),
        "memory_mode": str(ctx.memory_mode or ""),
        "budget_drive_root": str(getattr(ctx, "budget_drive_root", "") or ""),
        "project_id": str(getattr(ctx, "project_id", "") or ""),
        "task_depth": int(ctx.task_depth or 0),
        # A managed task's call whose row cannot be read has unknown Stop; a standalone call has no task.
        "task_lifecycle_bound": getattr(ctx, "task_lifecycle_bound", False) is True,
        **({"call_ref": callback} if callback else {}),
        **({"owner_dm_condition": owner_dm} if owner_dm is not None else {}),
        "task_metadata": _json_safe(dict(ctx.task_metadata or {})),
        "task_contract": _json_safe(dict(getattr(ctx, "task_contract", {}) or {})),
    }


def _apply_tool_context_payload(ctx: ToolContext, payload: Dict[str, Any]) -> ToolContext:
    ctx._child_call_ref = str(payload.get("call_ref") or "")
    if "owner_dm_condition" in payload:
        condition = payload["owner_dm_condition"]
        if not isinstance(condition, dict) or not condition:
            raise ExtensionProcessError("Invalid owner DM condition in the tool invocation")
        ctx._child_owner_dm_condition = json.dumps(condition, separators=(",", ":"), sort_keys=True)
    ctx.task_id = str(payload.get("task_id") or "") or None
    raw_chat_id = payload.get("current_chat_id")
    ctx.current_chat_id = raw_chat_id if isinstance(raw_chat_id, int) else None
    ctx.current_task_type = str(payload.get("current_task_type") or "") or None
    raw_drive_root = str(payload.get("drive_root") or "")
    if raw_drive_root:
        ctx.drive_root = pathlib.Path(raw_drive_root)
    workspace_root = str(payload.get("workspace_root") or "")
    ctx.workspace_root = pathlib.Path(workspace_root) if workspace_root else None
    ctx.workspace_mode = str(payload.get("workspace_mode") or "")
    ctx.memory_mode = str(payload.get("memory_mode") or "")
    ctx.budget_drive_root = str(payload.get("budget_drive_root") or "")
    ctx.project_id = str(payload.get("project_id") or "")
    try:
        ctx.task_depth = int(payload.get("task_depth") or 0)
    except (TypeError, ValueError):
        ctx.task_depth = 0
    ctx.task_lifecycle_bound = payload.get("task_lifecycle_bound") is True
    task_metadata = payload.get("task_metadata")
    ctx.task_metadata = dict(task_metadata) if isinstance(task_metadata, dict) else {}
    task_contract = payload.get("task_contract")
    ctx.task_contract = dict(task_contract) if isinstance(task_contract, dict) else {}
    return ctx


def _child_python() -> str:
    return sys.executable


def _child_env(
    *,
    drive_root: pathlib.Path,
    repo_dir: pathlib.Path,
    skill_name: str,
    skill_dir: pathlib.Path,
    env_allowlist: List[str],
    granted_keys: List[str],
    host_access: bool = True,
) -> Dict[str, str]:
    env = _scrub_env(env_allowlist, skill_state_dir(drive_root, skill_name), skill_name, granted_keys=granted_keys,
                     drive_root=drive_root)
    from ouroboros.config import resolve_app_root, resolve_data_dir
    from ouroboros.launch_roots import BASIS_ENV, same_location
    from ouroboros.node_runtime import forward_playwright_node
    from ouroboros.platform_layer import interpreter_is_embedded

    forward_playwright_node(env)  # this child runs here even beside a work domain (a trusted extension), as companions do
    # The host interpreter's own packages: none from a user site when the host reads none, else only the userbase the
    # managed launcher gives the embedded runtime (launcher_bootstrap.embedded_python_env), where an Update installs
    # with --user (a newer Playwright); never another one. The skill's own environment still comes first in the child.
    userbase = os.environ.get("PYTHONUSERBASE", "")
    if sys.flags.no_user_site or os.environ.get("PYTHONNOUSERSITE"):
        env["PYTHONNOUSERSITE"] = "1"
    elif userbase and interpreter_is_embedded(_child_python()):
        managed = (resolve_data_dir() / "state" / "python-userbase").absolute()
        if same_location(userbase, managed):
            env["PYTHONUSERBASE"] = str(managed)  # the child runs in repo_dir, not the parent's cwd

    env["OUROBOROS_APP_ROOT"] = str(resolve_app_root())  # the host's, never inferred from the drive's parent
    env["OUROBOROS_SETTINGS_PATH"] = str(pathlib.Path(drive_root) / "settings.json")
    env["OUROBOROS_DATA_DIR"] = str(drive_root)
    env["OUROBOROS_REPO_DIR"] = str(repo_dir)
    for key in ("OUROBOROS_PORT_FILE", BASIS_ENV):  # the host's relocated endpoint and work-root basis
        if os.environ.get(key):
            env[key] = os.environ[key]
    env["OUROBOROS_EXTENSION_PROCESS_CHILD"] = "1"
    for key in _RUNTIME_MODE_ENV_KEYS:
        if os.environ.get(key):
            env[key] = str(os.environ[key])
    from ouroboros.deployment_policy import child_policy_env

    env.update(child_policy_env())  # its settings reads see this generation's policy; a changed file refuses there
    # WA6: carry bytecode suppression into the scrubbed child env so an extension
    # subprocess running the embedded python never writes __pycache__/*.pyc into a
    # signed+notarized macOS .app bundle (which would break the codesign seal).
    for key in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX"):
        if os.environ.get(key):
            env[key] = str(os.environ[key])
    pythonpath = str(repo_dir)
    if env.get("PYTHONPATH"):
        pythonpath = os.pathsep.join([pythonpath, env["PYTHONPATH"]])
    env["PYTHONPATH"] = pythonpath
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = PYTHON_STDIO_ENCODING
    return {**env, **_host_service_access(drive_root, skill_name, skill_dir)} if host_access else env


def _host_service_access(drive_root: pathlib.Path, skill_name: str, skill_dir: pathlib.Path) -> Dict[str, str]:
    """Host Service loopback access so an out-of-process child/companion can relay WS progress
    (send_ws_message) and subscribe to host events: reserved, non-overridable by the skill; the token is
    per-skill and bound to the content hash. Empty when no token can be minted."""
    try:
        from ouroboros.extension_loader import mint_skill_token
        from ouroboros.gateway.host_service import DEFAULT_HOST_SERVICE_HOST, host_service_port

        token = mint_skill_token(skill_state_dir(drive_root, skill_name), skill_name, skill_dir)
        if token:
            return {"HOST_SERVICE_TOKEN": token,
                    "HOST_SERVICE_URL": f"http://{DEFAULT_HOST_SERVICE_HOST}:{host_service_port()}"}
    except Exception:
        pass
    return {}


def _drain(pipe: Any, cap: int, out: bytearray, overflow: Dict[str, bool], label: str, *, discard_excess: bool = False) -> None:
    try:
        while True:
            chunk = pipe.read(4096)
            if not chunk:
                return
            remaining = cap - len(out)
            if remaining <= 0:
                overflow[label] = True
                if discard_excess:
                    continue
                return
            out.extend(chunk[:remaining])
            if len(chunk) > remaining:
                overflow[label] = True
                if not discard_excess:
                    return
    except (OSError, ValueError):
        return


_CHILD_SPAWNED_ATTR = "_ouroboros_extension_child_spawned"

# Fallback registry for exception objects that refuse the attribute (e.g. an
# overriding __setattr__): the spawn fact must be recorded once the child
# exists, so the marker read consults this side-table too. The table is keyed
# by id() with a weakref finalizer purging the entry, so it is IDENTITY-safe
# and never depends on the exception being hashable or well-behaved under
# __eq__ (a WeakSet would TypeError on an unhashable exception — on add AND
# on the membership check — and could false-positive an equal-but-distinct
# one), and marked exceptions never leak (the entry dies with the object,
# before its id can be reused). An object that ALSO refuses weak references
# cannot carry the fact at all — that theoretical residue is logged, never
# silently dropped.
_spawned_marker_fallback: Dict[int, "weakref.ref[BaseException]"] = {}
_spawned_marker_lock = threading.Lock()


def extension_child_was_spawned(exc: BaseException) -> bool:
    """ABI-9 typed post-Popen fact: True only when the extension child process
    was actually started before ``exc`` was raised. ``_run_child`` stamps the
    marker on every exception that crosses the spawn boundary; a pre-spawn
    failure — payload staging, dispatch resolve/load/env, the ``Popen`` call
    itself — carries no marker, so dispatch provenance never records a
    ``physical_dispatch`` for a child that never existed.

    FAIL-CLOSED read: this is called from ``except`` handlers, so a broken
    marker check (a hostile ``__getattr__``, whatever else the exception
    object does) must never raise — it would REPLACE the original in-flight
    error — and must never claim a physical dispatch it cannot prove."""
    try:
        try:
            if bool(getattr(exc, _CHILD_SPAWNED_ATTR, False)):
                return True
        except Exception:
            # A hostile __getattr__ only fires when the attribute was never
            # SET (a set attribute is found by normal lookup first), so the
            # probe failure falls through to exactly where the marker would
            # then live: the identity side-table.
            pass
        with _spawned_marker_lock:
            ref = _spawned_marker_fallback.get(id(exc))
        # The referent identity check makes a stale or colliding id entry
        # (impossible for live objects, cheap to rule out anyway) inert.
        return ref is not None and ref() is exc
    except Exception:
        return False


def _fallback_mark_spawned(exc: BaseException) -> None:
    key = id(exc)

    def _purge(_ref: "weakref.ref[BaseException]", *, _key: int = key) -> None:
        with _spawned_marker_lock:
            _spawned_marker_fallback.pop(_key, None)

    ref = weakref.ref(exc, _purge)
    with _spawned_marker_lock:
        _spawned_marker_fallback[key] = ref


def _mark_child_spawned(exc: BaseException) -> BaseException:
    try:
        setattr(exc, _CHILD_SPAWNED_ATTR, True)
    except Exception:  # attribute refused: use the identity side-table
        try:
            _fallback_mark_spawned(exc)
        except Exception:
            log.warning(
                "extension spawn marker could not be attached to %s",
                type(exc).__name__,
            )
    return exc


def _publish_child_facts(
    proc: Any, started_ts: float, *, timed_out: bool = False,
    killed_by_host: bool = False, ws_relay_failures=None, skill_name: str = "",
) -> None:
    """Publish the extension child's typed process facts to the call's channel.

    The out-of-process extension child is a child of the tool call exactly like
    a ``run_command`` subprocess, and the loop merges this thread's publication
    into that call's ``result_meta``. Before this, an extension child's death
    was legible only as prose in the error text — the dispatcher stamped typed
    CODES (EXTENSION_TIMEOUT / EXTENSION_ERROR) but never an exit code or a
    signal. The host bit records an acknowledged termination request; the root's
    exit code is a separate observation and may still be absent.
    """
    try:
        facts = publish_process_facts(
            returncode=proc.poll(),
            started_ts=started_ts,
            timed_out=timed_out,
            killed_by_host=killed_by_host,
            ws_relay_failures=ws_relay_failures,
        )
        if facts.get("ws_relay_failures"):
            log.warning("extension child WS relay failures for %s (best effort): %s", skill_name, facts["ws_relay_failures"])
    except Exception:  # never replace an in-flight child failure
        log.debug("extension child process facts could not be published", exc_info=True)


@contextmanager
def _child_process(
    payload: Dict[str, Any], *, skill_dir: pathlib.Path, drive_root: pathlib.Path,
    repo_dir: pathlib.Path, env: Dict[str, str],
    on_spawn: Callable[[], None] | None = None, stream: bool = False, host_calls: bool = False,
):
    """Own staging, spawn, registration and cleanup for every child mode.

    The input limit bounds the call envelope, not the host-carried tool context:
    both context dictionaries must reach handlers whole, whatever their size.
    Only a tool's top-level ``ctx`` (and a model router's host-composed ``request``)
    is excluded; ``args.ctx`` and other modes remain bounded. One private file
    carries both, with O(ctx) serialization, disk and child memory costs, not a
    second transport or an authority source. ``host_calls`` opens the child's stdin
    for the host's answers (``extension_routing``).
    """
    calls_dir = skill_state_dir(drive_root, str(payload.get("skill_name") or "")) / "extension_calls"
    _ensure_private_dir(calls_dir)
    input_path = calls_dir / f"{uuid.uuid4().hex}.json"
    result_path = calls_dir / f"{uuid.uuid4().hex}.result.json"
    payload = dict(payload)
    payload["result_path"] = str(result_path)
    uncapped = {"tool": "ctx", "router": "request"}.get(str(payload.get("mode")))
    call_input = {key: value for key, value in payload.items() if key != uncapped}
    if len(_protocol_json(call_input)) > _INPUT_CAP:
        raise ExtensionProcessError("extension child protocol input exceeded safety cap; nothing was launched")
    from ouroboros.process_custody import lifeline_parent_env
    env = {**env, **lifeline_parent_env()}
    cmd = [_child_python(), "-m", "ouroboros.extension_process_runner", str(input_path)]
    kwargs: Dict[str, Any] = {
        "cwd": str(repo_dir),
        "env": env,
        "stdin": subprocess.PIPE if stream or host_calls else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    kwargs.update(subprocess_new_group_kwargs())
    kwargs = merge_hidden_kwargs(kwargs)
    from ouroboros.tool_custody import external_handoff
    confirmed = lambda: None
    proc = after_spawn = None
    try:
        # Staging can fail after writing private bytes (for example, a full disk).
        # The existing pre-spawn cleanup owns that partial file too.
        _write_private_bytes(input_path, _protocol_json(payload))
        from ouroboros.owner_pause import operation_start
        if payload.get("mode") in _BOUND_INTERACTIONS and "extension_generation" in payload:
            _interaction_publication(str(payload["skill_name"]), str(payload["extension_generation"]))
        confirmed = external_handoff("extension_process")
        with tracked_start() as publish, operation_start():
            check_watch_dispatch()
            proc = contained_popen(subprocess.Popen, cmd, **kwargs)  # noqa: S603 - argv is host-constructed
            publish(proc)
    except BaseException as exc:
        if proc is not None:
            after_spawn = exc  # its publication or start gate failed: raised in the marked span below
        else:
            confirmed()
            try:
                input_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    child_started_ts = time.monotonic()
    requested = stop_by = None

    def stop_child() -> bool:
        nonlocal requested, stop_by
        if requested is None:
            stop_by = time.monotonic() + EXTENSION_CHILD_CLEANUP_GRACE_SEC
            requested = False  # a request that raised must not open another grace in finally
            requested = _kill_process_group(proc, deadline=stop_by) is True
            with suppress(Exception):
                proc.wait(timeout=seconds_left(stop_by))
        return requested

    # ABI-9 spawn boundary: from here on the child EXISTS. Every exception
    # leaving this function — process registration, the on_spawn durable
    # disclosure, the drain/poll/result protocol, even a cleanup failure in
    # the finally block — must carry the spawned marker, or dispatch
    # provenance would record no physical_dispatch for a child that ran.
    try:
        if after_spawn is not None:
            raise after_spawn
        if stream:
            from ouroboros.process_custody import record_process
            record_process(drive_root, pid=proc.pid, cmd=cmd,
                           purpose=f"extension_route:{payload.get('skill_name')}", scope="session")
            confirmed()
        if on_spawn is not None:
            # Popen has already dispatched the child.  A failed durable
            # disclosure must stop it rather than leave an untracked external
            # execution: the finally block below kills and reaps the child.
            on_spawn()
        yield SimpleNamespace(proc=proc, result_path=result_path, started_ts=child_started_ts, stop=stop_child)
    except BaseException as exc:
        # Everything in this block runs AFTER Popen: the typed marker lets the
        # dispatcher stamp physical_dispatch on real post-spawn failures only.
        raise _mark_child_spawned(exc)
    finally:
        try:
            try:
                if proc.poll() is None:
                    stop_child()  # the same force/wait window, including after an overflow or stream disconnect
            except Exception:
                pass
            if proc.poll() is not None:
                confirmed()
            retire_tracked(proc, deadline=stop_by)  # a live or unknown tree stays named
            try:
                input_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                result_path.unlink(missing_ok=True)
            except OSError:
                pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if pipe:
                        pipe.close()
                except OSError:
                    pass
        except BaseException as cleanup_exc:
            # A cleanup failure must never REPLACE a marked in-flight
            # exception with an unmarked one (nor itself escape unmarked on
            # the success path): the replacing exception carries the marker
            # too — the child really did run.
            raise _mark_child_spawned(cleanup_exc)


def _run_child(
    payload: Dict[str, Any], *, skill_dir: pathlib.Path, drive_root: pathlib.Path,
    repo_dir: pathlib.Path, env: Dict[str, str], timeout_sec: int,
    on_spawn: Callable[[], None] | None = None,
    on_result: Callable[[Dict[str, Any]], None] | None = None,
    host_calls: Callable[..., None] | None = None,
    interrupt: Callable[[], bool] | None = None,
    ends_at: float | None = None,
) -> Dict[str, Any]:
    """``host_calls(stdout, stdin, overflow, deadline)`` serves the child's host calls on its stdout, in this
    dispatch's context (``extension_routing.serve_child_host_calls``); ``interrupt()`` true stops the child.
    ``ends_at`` (``time.monotonic()``) is the call's one end in place of ``timeout_sec`` counted from the spawn:
    nothing spawns once it has passed, and the child and its host calls end at it."""
    if ends_at is not None and time.monotonic() >= ends_at:
        raise ExtensionProcessError("the extension call ended before its child started", failure_kind="timeout")
    with _child_process(payload, skill_dir=skill_dir, drive_root=drive_root,
                        repo_dir=repo_dir, env=env, on_spawn=on_spawn, host_calls=host_calls is not None) as child:
        proc, result_path = child.proc, child.result_path
        child_started_ts = child.started_ts
        stdout = bytearray()
        stderr = bytearray()
        overflow = {"stdout": False, "stderr": False}
        deadline = ends_at if ends_at is not None else time.monotonic() + max(1, int(timeout_sec))
        out_thread = (threading.Thread(target=contextvars.copy_context().run, daemon=True,
                                       args=(host_calls, proc.stdout, proc.stdin, overflow, deadline))
                      if host_calls is not None else threading.Thread(
                          target=_drain, args=(proc.stdout, _STDOUT_CAP, stdout, overflow, "stdout"), daemon=True))
        err_thread = threading.Thread(target=_drain, args=(proc.stderr, _STDERR_CAP, stderr, overflow, "stderr"), daemon=True)
        out_thread.start()
        err_thread.start()
        while proc.poll() is None:
            if interrupt is not None and interrupt():
                _publish_child_facts(proc, child_started_ts, killed_by_host=child.stop())
                raise ExtensionProcessError("extension child was stopped", failure_kind="stopped")
            if overflow["stdout"] or overflow["stderr"]:
                _publish_child_facts(proc, child_started_ts, killed_by_host=child.stop())
                raise ExtensionProcessError("extension child output exceeded safety cap")
            if time.monotonic() >= deadline:
                _publish_child_facts(
                    proc, child_started_ts, timed_out=True, killed_by_host=child.stop(),
                )
                raise ExtensionProcessError(
                    f"extension child timed out after {timeout_sec}s" if ends_at is None
                    else "extension child ran past its call's end",
                    failure_kind="timeout",
                )
            time.sleep(0.05)
        out_thread.join(timeout=EXTENSION_CHILD_CLEANUP_GRACE_SEC)
        err_thread.join(timeout=EXTENSION_CHILD_CLEANUP_GRACE_SEC)
        _publish_child_facts(proc, child_started_ts)
        if out_thread.is_alive() or err_thread.is_alive():
            raise ExtensionProcessError("extension child output drain did not finish")
        if overflow["stdout"] or overflow["stderr"]:
            raise ExtensionProcessError("extension child output exceeded safety cap")
        if proc.returncode != 0:
            from ouroboros.deployment_extensions import discloses_failure, WITHHELD

            stderr_text = stderr.decode("utf-8", errors="replace").strip()
            safe_stderr = (sanitize_tool_result_for_log(stderr_text)[-2000:] if stderr_text else ""
                           ) if not in_watch_dispatch() and discloses_failure(payload.get("skill_name")) else WITHHELD
            code_detail = _format_child_returncode(int(proc.returncode or 0))
            detail = f"{code_detail}; {safe_stderr}" if safe_stderr else code_detail
            raise ExtensionProcessError(f"extension child exited abnormally: {detail}")
        if not result_path.exists():
            raise ExtensionProcessError("extension child did not write protocol result")
        result = _read_child_result(result_path, tool_call=payload.get("mode") == "tool")
        if on_result is not None:
            on_result(result)  # its transport facts reach the host before an ``ok: false`` turns into a raise
        _publish_child_facts(proc, child_started_ts, ws_relay_failures=result.get("ws_relay_failures"),
                             skill_name=str(payload.get("skill_name") or ""))
        if result.get("ok") is not True:
            raw_kind = result.get("failure_kind")
            if raw_kind == WATCH_SETTINGS_CHANGED and payload.get("watch_settings") is not None:
                raise WatchSettingsChanged("Watch extension settings changed during the read.")
            kind = raw_kind if raw_kind == ARG_ERROR or raw_kind in _INTERACTION_REFUSALS else "error"
            raise ExtensionProcessError(str(result.get("error") or "extension child failed"), failure_kind=kind)
        return dict(result)


def _record_extension_dispatch(
    *,
    dispatch_id: str,
    drive_root: pathlib.Path,
    skill_name: str,
    surface_kind: str,
    surface: str,
    ctx: ToolContext | None = None,
) -> str:
    """Disclose one spawned extension child outside core model metering."""

    bound = current_usage_scope()
    meta = getattr(ctx, "task_metadata", {}) if ctx is not None else {}
    meta = meta if isinstance(meta, dict) else {}
    task_id = str(
        (getattr(ctx, "task_id", "") if ctx is not None else "")
        or meta.get("task_id")
        or meta.get("subagent_task_id")
        or (bound.task_id if bound is not None else "")
        or ""
    )
    system_root = f"extension:{skill_name}"
    root_task_id = str(
        meta.get("root_task_id")
        or (getattr(ctx, "root_task_id", "") if ctx is not None else "")
        or (bound.root_task_id if bound is not None else "")
        or task_id
        or system_root
    )
    if not task_id:
        task_id = root_task_id
    parent_task_id = str(
        meta.get("parent_task_id")
        or (getattr(ctx, "parent_task_id", "") if ctx is not None else "")
        or (bound.parent_task_id if bound is not None else "")
        or ""
    )
    return record_unmetered_external_dispatch(
        dispatch_id,
        drive_root=pathlib.Path(drive_root).resolve(strict=False),
        provider="external-extension",
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        category="external_skill",
        source=f"extension_{surface_kind}:{skill_name}:{surface}",
        non_task_operation=root_task_id == system_root,  # no task lineage was bound: a host dispatch
    )


def disclose_inprocess_extension_dispatch(
    spec: Dict[str, Any],
    *,
    drive_root: pathlib.Path,
    surface_kind: str,
    surface: str,
    ctx: ToolContext | None = None,
) -> str:
    """Record one admitted in-process handler that can bypass core metering."""
    probe = spec.get("_model_credential_probe")
    if not callable(probe) or not probe():
        return ""
    return _record_extension_dispatch(
        dispatch_id=f"extension:{surface_kind}:{uuid.uuid4().hex}",
        drive_root=pathlib.Path(drive_root),
        skill_name=str(spec.get("skill") or "unknown"),
        surface_kind=surface_kind,
        surface=surface,
        ctx=ctx,
    )


def _base_env_for_skill(skill: Any, drive_root: pathlib.Path, repo_dir: pathlib.Path, *,
                        host_access: bool = True) -> Dict[str, str]:
    return _child_env(drive_root=drive_root, repo_dir=repo_dir, skill_name=skill.name, skill_dir=skill.skill_dir,
                      env_allowlist=[], granted_keys=[], host_access=host_access)


def _readable_settings(skill: Any, drive_root: pathlib.Path, settings: Dict[str, Any], grants: Dict[str, Any],
                       *, claim: bool = True) -> dict:
    """What the skill's PluginAPI lets it read of ``settings``: its allowlist, under its grants and ``read_settings``.
    ``drive_root`` reaches the one-reader arbitration; ``claim`` false for a passive discovery read."""
    from ouroboros.extension_plugin_api import PluginAPIImpl, _PluginAPIConfig

    api = PluginAPIImpl(_PluginAPIConfig(
        skill_name=skill.name, permissions=skill.manifest.permissions, env_allowlist=skill.manifest.env_from_settings,
        state_dir=skill_state_dir(drive_root, skill.name), settings_reader=lambda: settings,
        granted_keys=grants.get("granted_keys") or [], drive_root=drive_root, claim_bot_on_read=claim,
    ))
    return api.get_settings(skill.manifest.env_from_settings)


def _operator_settings_for_child(skill: Any, drive_root: pathlib.Path, *, watch: bool = False) -> dict | None:
    """Inside a task, the operator's own variables for the skill's permitted settings keys (``skill_environ``),
    forwarded in the existing private call payload: the child's environment is scrubbed, so they would not reach
    it otherwise. Never a document value: the child reads the document itself on every read, so a save during a
    long call reaches its next read. Grants filter here and in the child.
    Outside a task the same forward belongs to a watch read alone: a watch pins the effective document
    (``skill_settings`` — the task's own variables inside a task, the operator's outside one), so without this
    payload an isolated watch would lose a permitted operator-only input that an ordinary task read still
    delivers; unrelated taskless callers keep nothing. A watch projects its payload without the PluginAPI read
    below: inside a watch that read pins its scope against this partial operator mapping and would refuse the
    dispatch before the child spawns, and its one-reader claim is not ours to make on a mapping that is not a
    document; the shared ``readable_settings_keys`` selection on the effective document keeps the same
    allowlist, grant and document-held-secret rule the child's own read applies."""
    from ouroboros.config import SETTINGS_DEFAULTS
    from ouroboros.settings_integrity import _TASK_SETTINGS, skill_environ

    if _TASK_SETTINGS.get() is None and not watch:
        return None
    environ = {key: value for key, value in skill_environ().items() if key in SETTINGS_DEFAULTS}
    if watch:
        from ouroboros.extension_plugin_api import readable_settings_keys
        from ouroboros.settings_integrity import skill_settings

        declared = list(skill.manifest.env_from_settings or [])
        if "read_settings" not in {str(item).strip() for item in skill.manifest.permissions or []}:
            return {}
        grants = grant_status_for_skill(drive_root, skill)
        document = skill_settings(strict=True)
        keys = readable_settings_keys(declared, document, env_allow=declared,
                                      granted_upper=grants.get("granted_keys") or [])
        return WatchSettings.readable(keys, environ)  # the operator's GITHUB_REPO for a declared github_repo too
    return _readable_settings(skill, drive_root, environ, grant_status_for_skill(drive_root, skill))


def _extension_has_model_credentials(skill: Any, drive_root: pathlib.Path) -> bool:
    """Whether an OOP extension can actually read a funded model credential."""
    grants = grant_status_for_skill(pathlib.Path(drive_root), skill)
    granted = {str(key).strip().upper() for key in (grants.get("granted_keys") or [])}
    manifest = getattr(skill, "manifest", None)
    permissions = {str(item).strip() for item in (getattr(manifest, "permissions", None) or [])}
    allowed = {
        str(item).strip().upper()
        for item in (getattr(manifest, "env_from_settings", None) or [])
        if str(item).strip()
    }
    candidates = granted & allowed & MODEL_PROVIDER_CREDENTIAL_KEYS
    if "read_settings" not in permissions or not candidates:
        return False
    from ouroboros.settings_integrity import skill_settings

    # What the child's PluginAPI reads, so this disclosure and the in-process one answer alike.
    settings = skill_settings()
    return any(str(settings.get(key) or "").strip() for key in candidates)


def _catalog_context(skill, drive_root, repo_dir, settings_reader=None):
    """A catalog child's inputs and their identity (``extension_import_staging.catalog_identity``): its environment
    without the Host Service access a run adds (a credential bound to the content hash the key holds, not a
    registration input) and the fixed settings it reads: the declared keys, else all its PluginAPI may read."""
    from ouroboros.extension_import_staging import catalog_identity, declared_catalog_inputs
    from ouroboros.settings_integrity import skill_settings
    from ouroboros.skill_grant_follow import declared_catalog_settings, registration_view

    env = _base_env_for_skill(skill, pathlib.Path(drive_root), pathlib.Path(repo_dir), host_access=False)
    declaration, current = declared_catalog_inputs(skill), skill_settings(settings_reader)
    grants = grant_status_for_skill(drive_root, skill)
    settings = (declared_catalog_settings(declaration["settings"], current, grants) if declaration is not None
                else registration_view(_readable_settings(skill, pathlib.Path(drive_root), current, grants, claim=False)))
    return catalog_identity(skill, settings, env, grants), env, settings


def extension_catalog_identity(skill, drive_root, settings_reader=None):
    return _catalog_context(skill, drive_root, pathlib.Path(__file__).resolve().parents[1], settings_reader)[0]


def catalog_extension_surfaces(skill: Any, *, drive_root: pathlib.Path, repo_dir: pathlib.Path,
                               skills_repo_path: pathlib.Path | None = None, settings_reader=None) -> Dict[str, Any]:
    """The skill's surfaces. ``extension_catalog.json`` keeps the last dry run's result with its identity, and only a
    worker with the same identity takes it instead of running the child: every other load (the server's boot,
    reconcile, enable, reload) runs the child and replaces the record, which is how a registration reading past the key
    is run anew. Concurrent loads share one run. A run is recorded only when it loaded the key's bytes with Host Service
    access; a failed run leaves no earlier result to take, and a busy record or a load without identity runs its own."""

    from ouroboros.context_timing import counted
    from ouroboros.extension_import_staging import extension_cache_lock
    from ouroboros.utils import atomic_write_json, in_worker_process, read_json_dict

    identity, env, settings = _catalog_context(skill, drive_root, repo_dir, settings_reader)
    state_dir = skill_state_dir(drive_root, skill.name)
    path, recorded = state_dir / "extension_catalog.json", identity is not None
    with ExitStack() as held:
        try:
            if recorded:
                held.enter_context(extension_cache_lock(state_dir, "catalog"))
        except RuntimeError:  # another load holds the record past the wait
            recorded = False
        cached = (read_json_dict(path) or {}) if recorded else {}
        if recorded and in_worker_process() and cached.get("identity") == identity and isinstance(cached.get("catalog"), dict):
            counted("catalog_reused", key=skill.name)
            return {**cached["catalog"], "_cache_identity": identity}
        access = _host_service_access(pathlib.Path(drive_root), skill.name, skill.skill_dir)
        counted("catalog_child", key=skill.name)
        if recorded:
            with suppress(OSError):  # a file in use (a Windows share violation): the write below replaces it
                path.unlink(missing_ok=True)
        catalog = _catalog_child(skill, drive_root, repo_dir, skills_repo_path, {**env, **access}, settings)
        if recorded and access and catalog.get("content_hash") == skill.content_hash:
            atomic_write_json(path, {"identity": identity, "catalog": catalog})
        return {**catalog, "_cache_identity": identity}


def _catalog_child(skill, drive_root, repo_dir, skills_repo_path, env, settings):
    model_capable = _extension_has_model_credentials(skill, pathlib.Path(drive_root))
    dispatch_id = f"extension:catalog:{uuid.uuid4().hex}"
    return _run_child(
        {
            "mode": "catalog",
            "operator_settings": _operator_settings_for_child(skill, pathlib.Path(drive_root)),
            "catalog_settings": settings,
            "skill_name": skill.name,
            "drive_root": str(drive_root),
            "repo_dir": str(repo_dir),
            "skills_repo_path": str(skills_repo_path or skill.skill_dir.parent),
        },
        skill_dir=skill.skill_dir,
        drive_root=pathlib.Path(drive_root),
        repo_dir=pathlib.Path(repo_dir),
        env=env,
        timeout_sec=_CATALOG_TIMEOUT_SEC,
        on_spawn=(
            lambda: _record_extension_dispatch(
                dispatch_id=dispatch_id,
                drive_root=pathlib.Path(drive_root),
                skill_name=skill.name,
                surface_kind="catalog",
                surface="register",
            )
        ) if model_capable else None,
    )


def dispatch_extension_tool_subprocess(ext_tool: Dict[str, Any], ctx: ToolContext, args: Dict[str, Any]) -> str:
    from ouroboros.extension_plugin_api import STEP_STOP, adopt_child_stop

    meta = getattr(ctx, "task_metadata", {})
    bound = current_usage_scope()
    dispatch_drive_root = pathlib.Path(
        (meta.get("budget_drive_root") if isinstance(meta, dict) else "")
        or getattr(ctx, "budget_drive_root", "")
        or (bound.drive_root if bound is not None else "")
        or getattr(ctx, "drive_root", "")
        or "."
    ).resolve(strict=False)
    # An extension is a capability of the RUNNING body, also for a task that authors a candidate.
    repo_dir = pathlib.Path(getattr(ctx, "serving_repo_dir", None) or ctx.repo_dir)
    skill = _skill_for_dispatch(
        str(ext_tool.get("skill") or ""),
        dispatch_drive_root,
        pathlib.Path(str(ext_tool.get("skills_repo_path") or repo_dir)),
    )
    env = _base_env_for_skill(skill, dispatch_drive_root, repo_dir)
    model_capable = _extension_has_model_credentials(skill, dispatch_drive_root)
    dispatch_id = f"extension:tool:{uuid.uuid4().hex}"
    from ouroboros.extension_routing import HOST_CALL_PERMISSIONS, serve_child_host_calls
    permissions = frozenset(skill.manifest.permissions or ())
    host_calls = bool(permissions & HOST_CALL_PERMISSIONS)  # ask_model / read_source reach the host from the child
    watched = watch_settings_scope(skill_state_dir(dispatch_drive_root, skill.name), skill.name)
    result = _run_child(
        {
            "mode": "tool",
            "operator_settings": _operator_settings_for_child(skill, dispatch_drive_root, watch=watched is not None),
            "skill_name": skill.name,
            "surface": str(ext_tool.get("name") or ""),
            "args": dict(args or {}),
            "ctx": _tool_context_payload(ctx),
            "drive_root": str(dispatch_drive_root),
            "repo_dir": str(repo_dir),
            "skills_repo_path": str(ext_tool.get("skills_repo_path") or repo_dir),
            "content_hash": str(ext_tool.get("content_hash") or ""),
            "installation": bound_tool_installation(ext_tool),
            **({"watch_settings": (watched.keys, watched.digest)} if watched is not None else {}),
            **({"host_calls": True} if host_calls else {}),
        },
        skill_dir=skill.skill_dir,
        drive_root=dispatch_drive_root,
        repo_dir=repo_dir,
        env=env,
        timeout_sec=max(1, int(ext_tool.get("timeout_sec") or 60)),
        on_spawn=((
            lambda: _record_extension_dispatch(
                dispatch_id=dispatch_id,
                drive_root=dispatch_drive_root,
                skill_name=skill.name,
                surface_kind="tool",
                surface=str(ext_tool.get("name") or ""),
                ctx=ctx,
            )
        ) if model_capable else None),
        # The child's refused further action (``get_stop_state``) joins this host invocation before its typing.
        on_result=lambda answer: adopt_child_stop(ctx, answer.get(STEP_STOP)),
        host_calls=(functools.partial(serve_child_host_calls, skill=skill.name, permissions=permissions)
                    if host_calls else None),
    )
    if "result" not in result:
        raise _mark_child_spawned(ExtensionProcessError("extension child omitted tool result"))
    return answer_text(result["result"])


def _interaction_publication(name: str, generation: str) -> Dict[str, str]:
    from ouroboros.extension_registry_state import live_publication

    live = live_publication(name)
    if not live or not generation or live["generation"] != generation:
        raise ExtensionProcessError(f"extension {name!r} changed after this call was bound; call it again",
                                    failure_kind=PAYLOAD_REPLACED)
    return live


def _require_settled_interaction(drive_root: pathlib.Path, name: str) -> None:
    from ouroboros.skill_install_record import activation_blocks_setup

    if activation_blocks_setup(drive_root, name):
        raise ExtensionProcessError(f"extension {name!r} activation is still settling; try again after it settles",
                                    failure_kind="activation_unsettled")


def _interaction_target(spec: Dict[str, Any], drive_root: pathlib.Path, repo_dir: pathlib.Path):
    """Only the publication that supplied the descriptor may name the child's target."""
    name, generation = str(spec.get("skill") or ""), str(spec.get("extension_generation") or "")
    live = _interaction_publication(name, generation)
    content_hash, installation = live["content_hash"], live["installation"]
    runtime_identity = live["runtime_identity"] if not installation else ""
    if not content_hash or not (installation or runtime_identity):
        raise ExtensionProcessError(f"extension {name!r} publication has no proven payload and installation",
                                    failure_kind=PAYLOAD_REPLACED)
    _require_bound_payload(name, content_hash, spec.get("content_hash"))
    _require_settled_interaction(drive_root, name)
    skills_repo_path = pathlib.Path(str(spec.get("skills_repo_path") or repo_dir))
    skill = _skill_for_dispatch(name, drive_root, skills_repo_path)
    _require_bound_installation(skill, drive_root, content_hash, installation, runtime_identity)
    return skill, skills_repo_path, {"content_hash": content_hash, "installation": installation,
                                    "runtime_identity": runtime_identity, "extension_generation": generation}


def _interaction_refusal(name: str, exc: ExtensionProcessError) -> JSONResponse:
    from ouroboros.deployment_extensions import failure_words

    return JSONResponse({"error": failure_words(name, exc, typed=False), "code": exc.failure_kind}, status_code=409)


def dispatch_extension_route_subprocess(spec: Dict[str, Any], request_payload: Dict[str, Any], *, drive_root: pathlib.Path, repo_dir: pathlib.Path) -> Response:
    try:
        skill, skills_repo_path, binding = _interaction_target(spec, pathlib.Path(drive_root), repo_dir)
    except ExtensionProcessError as exc:
        if exc.failure_kind not in _INTERACTION_REFUSALS:
            raise
        return _interaction_refusal(str(spec.get("skill") or ""), exc)
    env = _base_env_for_skill(skill, pathlib.Path(drive_root), pathlib.Path(repo_dir))
    model_capable = _extension_has_model_credentials(skill, pathlib.Path(drive_root))
    dispatch_id = f"extension:route:{uuid.uuid4().hex}"
    from functools import partial
    from ouroboros.extension_route_stream import RouteStreamResponse

    child_factory = partial(_child_process,
        {
            "mode": "route",
            "operator_settings": _operator_settings_for_child(skill, pathlib.Path(drive_root)),
            "skill_name": skill.name,
            "surface": str(spec.get("path") or ""),
            "request": request_payload,
            "drive_root": str(drive_root),
            "repo_dir": str(repo_dir),
            "skills_repo_path": str(skills_repo_path),
            **binding,
        },
        skill_dir=skill.skill_dir,
        drive_root=pathlib.Path(drive_root),
        repo_dir=pathlib.Path(repo_dir),
        env=env,
        stream=True,
        on_spawn=((
            lambda: _record_extension_dispatch(
                dispatch_id=dispatch_id,
                drive_root=pathlib.Path(drive_root),
                skill_name=skill.name,
                surface_kind="route",
                surface=str(spec.get("path") or ""),
            )
        ) if model_capable else None),
    )

    return RouteStreamResponse(spec, child_factory)


def dispatch_extension_ws_subprocess(spec: Dict[str, Any], msg: Dict[str, Any], *, drive_root: pathlib.Path, repo_dir: pathlib.Path) -> Any:
    skill, skills_repo_path, binding = _interaction_target(spec, pathlib.Path(drive_root), repo_dir)
    env = _base_env_for_skill(skill, pathlib.Path(drive_root), pathlib.Path(repo_dir))
    model_capable = _extension_has_model_credentials(skill, pathlib.Path(drive_root))
    dispatch_id = f"extension:ws:{uuid.uuid4().hex}"
    result = _run_child(
        {
            "mode": "ws",
            "operator_settings": _operator_settings_for_child(skill, pathlib.Path(drive_root)),
            "skill_name": skill.name,
            "surface": str(spec.get("type") or ""),
            "message": dict(msg or {}),
            "drive_root": str(drive_root),
            "repo_dir": str(repo_dir),
            "skills_repo_path": str(skills_repo_path),
            **binding,
        },
        skill_dir=skill.skill_dir,
        drive_root=pathlib.Path(drive_root),
        repo_dir=pathlib.Path(repo_dir),
        env=env,
        timeout_sec=max(1, int(spec.get("timeout_sec") or 60)),
        on_spawn=((
            lambda: _record_extension_dispatch(
                dispatch_id=dispatch_id,
                drive_root=pathlib.Path(drive_root),
                skill_name=skill.name,
                surface_kind="ws",
                surface=str(spec.get("type") or ""),
            )
        ) if model_capable else None),
    )
    return result.get("result")


def _skill_for_dispatch(skill_name: str, drive_root: pathlib.Path, skills_repo_path: pathlib.Path) -> Any:
    skill = find_skill(drive_root, skill_name, repo_path=str(skills_repo_path))
    if skill is None:
        raise ExtensionProcessError(f"extension skill {skill_name!r} is missing")
    return skill


def _require_bound_installation(skill, drive_root, content_hash, installation, runtime_identity):
    _require_bound_payload(skill.name, content_hash, skill.content_hash)
    if installation:
        from ouroboros.skill_grant_follow import installation_token

        _require_bound_payload(skill.name, installation, installation_token(drive_root, skill.name, skill.skill_dir))
    if runtime_identity:
        from ouroboros.extension_import_staging import extension_import_identity

        _require_bound_payload(skill.name, runtime_identity, extension_import_identity(skill))


@contextmanager
def _child_import_lease(drive_root, name, payload, *, bound_interaction):
    """Shared lease from discovery until the call, its response and unload end; lazy imports read this folder."""
    from ouroboros.extension_registry_state import skill_use_lease

    if bound_interaction and (not payload.get("extension_generation") or not payload.get("content_hash")
                              or not (payload.get("installation") or payload.get("runtime_identity"))):
        raise ExtensionProcessError(f"extension {name!r} call has no bound payload and installation",
                                    failure_kind=PAYLOAD_REPLACED)
    with skill_use_lease(drive_root, name) as refusal:
        if refusal:
            raise ExtensionProcessError(f"extension {name!r} could not acquire its installation for dispatch",
                                        failure_kind=refusal)
        _require_settled_interaction(drive_root, name)
        yield


def _load_child_extension(skill_name: str, drive_root: pathlib.Path, repo_dir: pathlib.Path, skills_repo_path: pathlib.Path, *,
                          operator_settings: dict | None = None, catalog_settings: dict | None = None,
                          expected_content_hash: str = "", expected_installation: str = "",
                          expected_runtime_identity: str = "", watch_settings: WatchSettings | None = None) -> Any:
    """A bound call loads the reviewed bytes from the same installation."""
    from ouroboros.config import load_settings
    from ouroboros.extension_loader import load_extension
    from ouroboros.settings_integrity import settings_read_environ
    from ouroboros.skill_loader import discover_skill_identity

    def settings_reader(*, strict: bool = False):
        # A catalog runs against the exact settings its key names; ordinary dispatch reads current settings.
        if catalog_settings is not None:
            return catalog_settings
        # The document as it reads now; the dispatching task's operator variables stand in where it is unset.
        # ``strict`` (``get_settings_state``): a present document that cannot be read is unknown, never defaults.
        with settings_read_environ({**os.environ, **(operator_settings or {})}):
            document = load_settings(strict=True) if strict or watch_settings is not None else load_settings()
        if watch_settings is not None:
            watch_settings.require(document)
        return document

    skills = discover_skill_identity(drive_root, skill_name, repo_path=str(skills_repo_path))
    skill = next((item for item in skills if item.name == skill_name), None)
    if skill is None:
        raise ExtensionProcessError(f"extension skill {skill_name!r} is missing")
    # Nothing of a replacement is imported before these checks.
    _require_bound_installation(skill, drive_root, expected_content_hash, expected_installation,
                                expected_runtime_identity)
    err = load_extension(
        skill,
        settings_reader,
        drive_root=drive_root,
        repo_path=str(skills_repo_path),
        _force_in_process=True,
    )
    if err:
        raise ExtensionProcessError(err)
    if expected_content_hash or expected_installation or expected_runtime_identity:
        from ouroboros.extension_registry_state import live_publication

        published = live_publication(skill_name) or {}
        _require_bound_payload(skill_name, expected_content_hash, published.get("content_hash"))
        _require_bound_payload(skill_name, expected_installation, published.get("installation"))
        _require_bound_payload(skill_name, expected_runtime_identity, published.get("runtime_identity"))
    return skill


def _loaded_content_hash(skill_name: str) -> str:
    """The content hash this process's load of ``skill_name`` computed and published, or ``""``."""
    from ouroboros.extension_registry_state import _extensions, _lock

    with _lock:
        bundle = _extensions.get(skill_name)
        return str(bundle.content_hash or "") if bundle is not None else ""


def _surface_catalog(skill_name: str) -> Dict[str, Any]:
    from ouroboros.extension_loader import get_tool, list_companion_names, list_routes, list_ws_handlers, snapshot
    from ouroboros.extension_registry_state import _search_adapters
    from ouroboros.extension_routing import registered_routers

    snap = snapshot()
    return {
        "content_hash": _loaded_content_hash(skill_name),  # the bytes this catalog describes
        "companions": list_companion_names(),
        "tools": [
            {
                key: _json_safe(value)
                for key, value in (get_tool(name) or {}).items()
                if key != "handler"
            }
            for name in snap.get("tools", [])
        ],
        "search_adapters": [
            {key: _json_safe(value) for key, value in spec.items() if key != "handler"} for spec in _search_adapters.values()
        ],
        "routes": [
            {
                key: _json_safe(value)
                for key, value in spec.items()
                if key != "handler"
            }
            for spec in list_routes().values()
        ],
        "ws_handlers": [
            {
                key: _json_safe(value)
                for key, value in spec.items()
                if key != "handler"
            }
            for spec in list_ws_handlers().values()
        ],
        "ui_tabs": snap.get("ui_tabs", []),
        "settings_sections": snap.get("settings_sections", []),
        "model_routers": registered_routers(),
    }


async def _run_maybe_async(value: Any) -> Any:
    if inspect.iscoroutine(value):
        return await value
    return value


async def _call_tool(surface: str, args: Dict[str, Any], ctx: ToolContext) -> Any:
    from ouroboros.extension_loader import get_tool

    tool = get_tool(surface)
    if not tool or not callable(tool.get("handler")):
        raise ExtensionProcessError(f"extension tool {surface!r} is not registered")
    handler = tool["handler"]
    # ctx calling-convention from the descriptor (decided on the RAW handler at
    # register time); fall back to inspecting the unwrapped handler for legacy
    # tools registered before the flag existed.
    _wants = tool.get("wants_ctx")
    raw_handler = _unwrap_host_runtime_wrapper(handler)
    if _wants is None:
        _wants = _handler_wants_ctx(raw_handler)
    if ctx.owner_dm_condition is not None and _wants is not True:
        raise ExtensionProcessError("The bound owner DM condition requires a context-aware handler")
    call_kwargs = dict(args or {})
    try:
        inspect.signature(raw_handler, follow_wrapped=False).bind(*((ctx,) if _wants else ()), **call_kwargs)
    except TypeError as exc:
        raise ExtensionProcessError(f"invalid arguments: {exc}", failure_kind=ARG_ERROR) from exc
    except ValueError:
        pass
    result = (
        handler(ctx, **call_kwargs)
        if _wants
        else handler(**call_kwargs)
    )
    return await _run_maybe_async(result)


def _unwrap_host_runtime_wrapper(handler: Any) -> Any:
    """Strip only host runtime wrappers, never author decorators (which may inject/consume kwargs)."""
    fn = handler
    while getattr(fn, "_ouroboros_runtime_wrapper", False) and hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def _handler_wants_ctx(handler: Any) -> bool:
    """True when the handler's first parameter is a ctx slot (canonical form).

    Extension tool handlers are either ``fn(ctx, **args)`` (canonical) or
    ``fn(**args)`` / ``fn(named=...)`` (ctx-less). Dispatch on the first
    parameter's name so the args dict can still bind named parameters.
    """
    import inspect

    try:
        params = list(inspect.signature(handler).parameters.values())
    except (TypeError, ValueError):
        return True  # builtins/C callables: keep the historical ctx-first call
    if not params:
        return False
    first = params[0]
    if first.kind == first.VAR_POSITIONAL:
        return True
    if first.kind in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD):
        return first.name in {"ctx", "context", "_ctx", "tool_context"}
    return False


async def _request_from_payload(payload: Dict[str, Any], drive_root: pathlib.Path, repo_dir: pathlib.Path, disconnect=None) -> Request:
    body = base64.b64decode(str(payload.get("body_b64") or ""))
    sent = False

    async def receive() -> Dict[str, Any]:
        nonlocal sent
        if sent:
            if disconnect is not None:
                return await disconnect()
            return {"type": "http.request", "body": b"", "more_body": False}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    headers = [
        (str(k).lower().encode("latin-1", errors="ignore"), str(v).encode("latin-1", errors="ignore"))
        for k, v in (payload.get("headers") or [])
    ]
    scope = {
        "type": "http",
        "method": str(payload.get("method") or "GET").upper(),
        "path": str(payload.get("path") or "/"),
        "query_string": str(payload.get("query_string") or "").encode("utf-8"),
        "headers": headers,
        "path_params": dict(payload.get("path_params") or {}),
        "app": SimpleNamespace(state=SimpleNamespace(drive_root=drive_root, repo_dir=repo_dir)),
        "scheme": "http",
        "server": ("127.0.0.1", 0),
        "client": ("127.0.0.1", 0),
    }
    return Request(scope, receive)


async def _call_route(surface: str, request_payload: Dict[str, Any], drive_root: pathlib.Path,
                      repo_dir: pathlib.Path, skill: Any, channel: Any) -> None:
    from ouroboros.extension_loader import list_routes
    from ouroboros.extension_isolated_deps import async_isolated_site_dirs_scope
    from ouroboros.extension_registry_state import route_methods
    from ouroboros.skill_dependencies import auto_install_specs_for_skill

    channel.bind()
    spec = list_routes().get(surface)
    if not spec or not callable(spec.get("handler")):
        raise ExtensionProcessError(f"extension route {surface!r} is not registered")
    request = await _request_from_payload(request_payload, drive_root, repo_dir, channel.receive)
    if request.method not in (allowed := route_methods(spec)):
        await JSONResponse({"error": f"method {request.method} not allowed; allowed={sorted(allowed)}"},
                           status_code=405)(request.scope, request.receive, channel.send)
        return
    result = await _run_maybe_async(spec["handler"](request))
    if not isinstance(result, Response):
        result = JSONResponse(_json_safe(result)) if isinstance(result, (dict, list)) else Response(str(result))
    # Handler scope ended before its lazy body/background runs. The child owns
    # this skill's response scope too, so delayed dependency imports still work.
    async with async_isolated_site_dirs_scope(skill.skill_dir,
            enabled=bool(auto_install_specs_for_skill(drive_root, skill))):
        await result(request.scope, request.receive, channel.send)


async def _call_ws(surface: str, msg: Dict[str, Any]) -> Any:
    from ouroboros.extension_loader import list_ws_handlers

    spec = list_ws_handlers().get(surface)
    if not spec or not callable(spec.get("handler")):
        raise ExtensionProcessError(f"extension WS handler {surface!r} is not registered")
    return await _run_maybe_async(spec["handler"](dict(msg or {})))


def _child_failure(skill_name: str, exc: BaseException) -> Dict[str, Any]:
    from ouroboros.deployment_extensions import failure_words

    return {"ok": False, "error": sanitize_tool_result_for_log(failure_words(skill_name, exc)),
            **({"failure_kind": exc.failure_kind} if isinstance(exc, ExtensionProcessError) else {})}


async def _send_route_load_refusal(channel, skill_name: str, exc: ExtensionProcessError) -> None:
    channel.bind()
    await _interaction_refusal(skill_name, exc)({"type": "http"}, channel.receive, channel.send)


def _child_main(input_path: str) -> None:
    from ouroboros.extension_plugin_api import (
        await_stop_bound_call,
        bind_child_tool_call,
        release_child_tool_call,
        take_child_ws_relay_failures,
    )

    payload = json.loads(pathlib.Path(input_path).read_text(encoding="utf-8"))
    drive_root = pathlib.Path(payload["drive_root"])
    repo_dir = pathlib.Path(payload["repo_dir"])
    skills_repo_path = pathlib.Path(payload.get("skills_repo_path") or repo_dir)
    skill_name = str(payload["skill_name"])
    take_child_ws_relay_failures()
    mode = str(payload.get("mode") or "")
    scoped_settings = payload.get("watch_settings") if mode == "tool" else None
    watch_settings = WatchSettings(*scoped_settings) if scoped_settings is not None else None
    channel = call = outcome = None
    if mode == "route":
        from ouroboros import starlette_backport
        from ouroboros.extension_route_stream import ChildResponseChannel
        starlette_backport.enable()  # before the skill loads (Python 3.10's Starlette 1.6.0)
        channel = ChildResponseChannel(skill_name)
    if payload.get("host_calls") and mode in {"tool", "router"}:
        from ouroboros.extension_routing import install_child_host_calls
        install_child_host_calls(mode)  # before the skill loads: stdout carries host calls, its prints go to stderr
    _bootstrap_quiet_child_crash_reporting()
    # A catalog runs under its parent's lease (an activation writer's exclusive one); the rest hold their own.
    lease = ExitStack()
    try:
        try:
            bound_interaction = mode in _BOUND_INTERACTIONS
            if bound_interaction or mode in {"tool", "router"}:
                lease.enter_context(_child_import_lease(drive_root, skill_name, payload,
                                                        bound_interaction=bound_interaction))
            skill = _load_child_extension(
                skill_name, drive_root, repo_dir, skills_repo_path,
                operator_settings=payload.get("operator_settings"),
                catalog_settings=payload.get("catalog_settings") if mode == "catalog" else None,
                watch_settings=watch_settings,
                expected_content_hash=str(payload.get("content_hash") or ""),
                expected_installation=str(payload.get("installation") or ""),
                expected_runtime_identity=str(payload.get("runtime_identity") or ""))
        except ExtensionProcessError as exc:
            if channel is None or exc.failure_kind not in _INTERACTION_REFUSALS:
                raise
            asyncio.run(_send_route_load_refusal(channel, skill_name, exc))
            return
        if mode == "catalog":
            result = _surface_catalog(skill_name)
        elif mode == "tool":
            ctx = _apply_tool_context_payload(ToolContext(repo_dir=repo_dir, drive_root=drive_root),
                                              dict(payload.get("ctx") or {}))
            call = bind_child_tool_call(skill_name, ctx)  # this call's Stop, for every thread of the child
            from ouroboros.extension_routing import child_host_calls_open

            async def invoke():
                nonlocal outcome
                try:
                    with child_host_calls_open():
                        tool = _call_tool(str(payload.get("surface") or ""), dict(payload.get("args") or {}), ctx)
                        value = await await_stop_bound_call(tool, ctx, call)
                    # The wire snapshot owns even a mutable report while the loop finishes cleanup.
                    outcome = {"ok": True, "result": answer_data(value)}
                except BaseException as exc:
                    outcome = _child_failure(skill_name, exc)

            asyncio.run(invoke())
        elif mode == "route":
            asyncio.run(_call_route(str(payload.get("surface") or ""), dict(payload.get("request") or {}), drive_root, repo_dir, skill, channel))
        elif mode == "router":
            from ouroboros.extension_routing import run_child_router
            result = run_child_router(skill_name, str(payload.get("surface") or ""), dict(payload.get("request") or {}))
        elif mode == "ws":
            result = {"result": _json_safe(asyncio.run(_call_ws(str(payload.get("surface") or ""), dict(payload.get("message") or {}))))}
        else:
            raise ExtensionProcessError(f"unknown extension child mode {mode!r}")
        if channel is None and outcome is None:
            outcome = {"ok": True, **result}
    except BaseException as exc:
        if channel is not None:
            try:
                channel.error(exc)
            except OSError:
                pass
        elif outcome is None:
            outcome = _child_failure(skill_name, exc)
    finally:
        # Ended before unload (an on_unload callback is no step of the call); a refusal survives the call's raise.
        step_stop = release_child_tool_call(call)
        if watch_settings is not None and watch_settings.changed.is_set():
            outcome = {"ok": False, "failure_kind": WATCH_SETTINGS_CHANGED}
        try:
            from ouroboros.extension_loader import unload_extension
            unload_extension(skill_name)
        except Exception as exc:
            if channel is not None:
                try:
                    channel.error(exc)
                except OSError:
                    pass
        # Released before the end is reported, so a finished call never refuses the next activation.
        with suppress(OSError):  # an unlock failure still closes the descriptor
            lease.close()
        failures = take_child_ws_relay_failures()
        if channel is not None:
            try:
                channel.finish(failures)
            except OSError:
                pass
        else:
            if failures:
                outcome["ws_relay_failures"] = failures
            _write_child_result(payload, outcome, step_stop=step_stop)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m ouroboros.extension_process_runner <payload.json>")
    try:
        from ouroboros.process_custody import start_parent_lifeline

        start_parent_lifeline(label="extension-runner")
    except Exception:
        pass
    _child_main(sys.argv[1])
