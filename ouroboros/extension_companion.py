"""Supervision for long-lived extension companion processes."""

from __future__ import annotations

import errno
import hmac
import logging
import os
import pathlib
import socket
import subprocess
import threading
import time
import uuid
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from ouroboros.platform_layer import (
    IS_WINDOWS,
    end_measured,
    kill_pid_tree,
    kill_process_tree,
    merge_hidden_kwargs,
    port_listeners,
    process_group_id,
    process_name,
    request_process_tree_kill,
    set_apart,
    still_running,
    subprocess_new_group_kwargs,
    terminate_process_tree,
)
from ouroboros.platform_layer import direct_python_command as _interpreter_command
from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS
from ouroboros.tools.shell_process import _kill_process_group, _tree_remains, contained_popen, retire_tracked
from ouroboros.usage_accounting import record_unmetered_external_dispatch
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

_SERVER_PROCESS_PID = int(os.environ.get("OUROBOROS_SERVER_PROCESS_PID") or "-1")
_GLOBAL_SUPERVISOR: Optional["CompanionSupervisor"] = None
_LINGER_LOOK_SEC = 30.0  # each look at a group lists the system's processes on a Mac
# The login identity rides along: CLIs a companion may call (gh, claude, codex,
# cursor-agent) key their keychain/credential lookups on it (parity with
# workspace_executor.service_env()).
_COMPANION_BASE_ENV_KEYS = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "HOME", "USERPROFILE",
                            "USER", "LOGNAME", "USERNAME"}


def _companion_base_env(descriptor_env=None) -> Dict[str, str]:
    from ouroboros.node_runtime import forward_playwright_node
    from ouroboros.process_scope import installation_scope_entries

    env = {**{key: value for key, value in os.environ.items() if key.upper() in _COMPANION_BASE_ENV_KEYS},
           **installation_scope_entries()}
    from ouroboros.workspace_executor import overlay_env

    env = overlay_env(env, descriptor_env)
    forward_playwright_node(env)  # refresh a saved automatic selection after the manifest's case-aware overlay
    return env


@dataclass
class CompanionDescriptor:
    skill_name: str
    name: str
    command: List[str]
    cwd: pathlib.Path
    env: Dict[str, str]
    ports: List[int] = field(default_factory=list)
    restart_policy: str = "on_failure"
    max_restarts: int = 5
    restart_window_sec: float = 300.0
    skill_dir: Optional[str] = None  # installed payload, independent of the staged cwd
    launch_scope: Optional[Callable[[], AbstractContextManager[Dict[str, str]]]] = field(default=None, repr=False)
    exited_cleanly: bool = field(default=False, init=False, repr=False, compare=False)  # this start only
    started_utc: str = field(default="", init=False, repr=False, compare=False)


@dataclass
class CompanionRuntime:
    descriptor: CompanionDescriptor
    process: subprocess.Popen
    # Non-empty once a failed start, or a stop or refresh while it still runs, retires this exact runtime:
    # it is never restarted or replaced, and stays owned until its death is observed.
    retiring: str = ""
    # Set by its monitor once that death is observed; its entry may stay until the failure it left is recorded.
    exited: bool = False
    lingers: bool = False  # it exited cleanly and left its work to a child: it runs on while that child does
    stop_unconfirmed: bool = False  # a completed stop attempt already found this process still alive
    serving: Dict[int, str] = field(default_factory=dict)  # its own server in a session of its own, by birth, once a stop saw it

    @property
    def started_utc(self) -> str:
        return self.descriptor.started_utc

    @property
    def running(self) -> bool:
        """Its root lives, or ended cleanly and left its work to a child: its monitor's word, or a look where it has none yet."""
        code = self.process.poll()
        return code is None or self.lingers or (code == 0 and not self.exited and not self.retiring and self.left_work())

    def left_work(self) -> bool:
        """Whether its group or Job still runs something after its root; a look that could not tell, where one can, is no end of it."""
        remains, held = _tree_remains(self.process, wait=1.0), vars(self.process)
        return bool(remains or remains is None and (held.get("_ouroboros_group_held") or held.get("_ouroboros_job")))

    @property
    def death_known(self) -> bool:
        """Its monitor observed its death, or an earlier poll (a snapshot's, before any monitor ran) already cached
        the exit code: read, never polled. Such a runtime counts as missing, not as running or awaiting exit; a
        stand-in without ``returncode`` answers through its monitor alone."""
        return not self.lingers and (self.exited or getattr(self.process, "returncode", None) is not None)


def init_server_process_pid(pid: Optional[int] = None) -> None:
    global _SERVER_PROCESS_PID
    _SERVER_PROCESS_PID = int(pid or os.getpid())
    os.environ["OUROBOROS_SERVER_PROCESS_PID"] = str(_SERVER_PROCESS_PID)


def is_server_process() -> bool:
    return os.getpid() == _SERVER_PROCESS_PID


def _await_exit(proc: subprocess.Popen, deadline: float) -> bool:
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    return proc.poll() is not None


def _force_tree(proc: subprocess.Popen) -> None:
    """End a helper's whole tree now: its group or Job, its root dead or alive, and what a live root started outside them
    (on Windows only where no Job could hold it). The root is this server's own child, held unreaped, so none of these
    can be a stranger's."""
    if (not IS_WINDOWS or getattr(proc, "_ouroboros_job", None) is None) and proc.poll() is None:
        kill_pid_tree(proc.pid, include_process_group=True)
    kill_process_tree(proc, wait=1.0)


def _port_error(port: int) -> Optional[OSError]:
    """Why 127.0.0.1:``port`` can't be opened now; None when it can."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if not IS_WINDOWS:  # there the same option would share a port another program listens on
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as exc:
            return exc
    return None


class CompanionRefused(RuntimeError):
    """A companion cannot start now for a reason outside its skill's files; the message is the whole sentence its card shows."""


def _setting_text(value: Any) -> bytes:
    return ("" if value is None else str(value)).strip().encode("utf-8")


def _carries(env: Mapping[str, str], expected: Mapping[str, Any]) -> bool:
    """Whether ``env`` holds each value the caller read (``expected``).

    Surrounding blanks aside, an empty value is an absent one, as ``get_settings_state`` reports it missing; the
    values compare in constant time and nothing here names them."""
    return all(hmac.compare_digest(_setting_text(env.get(key)), _setting_text(value))
               for key, value in expected.items())


def _as_read(outcome: str, env: Dict[str, str], expected: Optional[Mapping[str, Any]]) -> str:
    """``outcome``, or ``settings_changed`` when ``env`` lacks a value the caller read (``expected``)."""
    return outcome if expected is None or _carries(env, expected) else "settings_changed"


class CompanionLaunchDeferred(RuntimeError):
    """No process was started; ordinary reconciliation owns any next publication."""


class CompanionSupervisor:
    """Owns process lifecycle for extension companions in the server process."""

    def __init__(self, data_dir: pathlib.Path):
        self.data_dir = pathlib.Path(data_dir)
        self._lock = threading.RLock()
        self._runtimes: Dict[str, CompanionRuntime] = {}
        self._restart_history: Dict[str, List[float]] = {}
        # The descriptor each companion last started with, kept past a crash so a settings refresh can compare
        # against it; an explicit stop or Panic forgets it, so nothing stopped by a lifecycle control is revived.
        # Each start owns a descriptor copy. Only the current one may open a terminal failure.
        self._last_descriptors: Dict[str, CompanionDescriptor] = {}
        # Membership is a settings refresh's replacement claim; its value is the observed start time of
        # a running predecessor, or empty if refresh only found an absence.
        # A successful start or lifecycle stop clears the claim and its cause together.
        self._unreplaced: dict[str, str] = {}
        self._left_apart: dict[str, dict[int, str]] = {}  # by skill, PID and birth: what an ordinary stop left running
        self._panic_requested = False
        self.earlier: Optional[threading.Thread] = None  # at a server's start: ends what an earlier server's helpers left

    def _key(self, skill_name: str, name: str) -> str:
        return f"{skill_name}:{name}"

    def start(self, descriptor: CompanionDescriptor, only_if: Optional[Callable[[], bool]] = None) -> bool:
        """Start a companion process if this is the main server process. ``only_if``, asked under this supervisor's
        lock together with the start, may decline it: False then, as for Panic."""
        if not is_server_process():
            log.debug("Skipping companion start outside server process: %s/%s", descriptor.skill_name, descriptor.name)
            return False
        if self._panic_requested:
            return False
        if self.earlier is not None:  # its port is free again, whatever skill that helper served
            self.earlier.join()
        while True:  # again only once a port that refused it came free
            try:
                if descriptor.launch_scope is not None:
                    with descriptor.launch_scope() as env:
                        return self._start(replace(descriptor, env=env), only_if)
                return self._start(descriptor, only_if)
            except CompanionRefused as refused:  # who holds a port is asked outside the lock: every other helper's too
                [why] = refused.args
                if said := why if isinstance(why, str) else self._port_refusal(why):
                    raise CompanionRefused(said) from None

    def _start(self, descriptor: CompanionDescriptor, only_if: Optional[Callable[[], bool]]) -> bool:
        key = self._key(descriptor.skill_name, descriptor.name)
        with self._lock:
            if self._panic_requested or (only_if is not None and not only_if()):
                return False
            existing = self._runtimes.get(key)
            if existing is not None and existing.running and (  # a child whose stop is under way gives way to the new start
                    not existing.lingers or not existing.retiring and existing.left_work()):
                if existing.retiring:
                    raise CompanionRefused(f"The process {descriptor.name} that this skill started before had not ended yet. "
                                           "Turn the skill on again once it has.")
                return True
            if existing is not None:
                self._settle_runtime(key, existing)
            from ouroboros.process_custody import lifeline_parent_env, record_process

            for port in filter(None, descriptor.ports):
                if _port_error(port):
                    raise CompanionRefused(port)

            argv, launcher_env = _interpreter_command(list(descriptor.command))
            popen_kwargs: Dict[str, Any] = {
                "cwd": str(descriptor.cwd),
                "env": {**_companion_base_env(descriptor.env), **lifeline_parent_env(), **launcher_env},
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                **({} if IS_WINDOWS else subprocess_new_group_kwargs()),
            }
            # Its group, or its own Job, stays this supervisor's until measured empty, its root's exit included; the Job
            # is there under the launcher too, whose own reaches the whole generation and no single companion.
            proc = contained_popen(subprocess.Popen, argv, kill_on_close=True, **merge_hidden_kwargs(popen_kwargs))
            # The existing runtime owner publishes the positive identity before
            # accounting, custody or snapshot writes can block this lock.
            runtime = CompanionRuntime(replace(descriptor), proc)  # its own copy names this start
            runtime.descriptor.started_utc = utc_now_iso()
            self._runtimes[key] = runtime
            if self._panic_requested:
                request_process_tree_kill(proc)
                return False
            if any(str(descriptor.env.get(name) or "").strip() for name in MODEL_PROVIDER_CREDENTIAL_KEYS):
                try:
                    system_task = f"extension:{descriptor.skill_name}"
                    record_unmetered_external_dispatch(
                        f"extension:companion:{uuid.uuid4().hex}",
                        drive_root=self.data_dir,
                        provider="external-extension",
                        task_id=system_task,
                        root_task_id=system_task,
                        category="external_skill",
                        source=f"extension_companion:{descriptor.skill_name}:{descriptor.name}",
                        non_task_operation=True,  # a host companion: no task lineage to read
                    )
                except Exception:
                    self._retire_failed_start(key, runtime, "cost disclosure failed")
                    raise
            # The one record a later server or the launcher can prove this process by, once this server is gone.
            try:
                record_process(self.data_dir, pid=proc.pid, cmd=list(descriptor.command),
                               purpose=f"companion:{descriptor.skill_name}:{descriptor.name}", scope="daemon")
            except Exception:
                log.warning("Companion %s has no custody record", key, exc_info=True)
            # Now the companion's last start, named before its close: a late monitor of any earlier runtime (one a
            # failed start settled included) records nothing over it or over its later death.
            prior = self._last_descriptors.get(key)
            replacing = key in self._unreplaced or (prior is not None and not prior.exited_cleanly)
            self._last_descriptors[key] = runtime.descriptor
            self._unreplaced.pop(key, None)
        # Close the preceding failure as of this successful start, before its own monitor can publish a new one.
        # Waiting for the health writer must not hold the supervisor's lock.
        if not self._close_failure(runtime, "start") and replacing:
            self._notify_health_changed()
        self._start_monitor(key, runtime)
        return True

    def _port_refusal(self, port: int, *, died: bool = False, wait: float = 2.0) -> str:
        """Why a companion cannot have ``port``, or "". Whoever holds it is named and never stopped: what this installation
        proved its own has ended by now, and Windows frees its port a moment later (``wait``). ``died``: the companion that
        declared it is gone: a listener there is the likely cause; a Mac lets one start beside one on every address."""
        deadline = time.monotonic() + (0 if died else wait)
        while (error := _port_error(port)) and time.monotonic() < deadline:
            time.sleep(0.05)
        holders = port_listeners(port) if error or died else {}
        if not holders and (error is None or error.errno != errno.EADDRINUSE):
            return f"Port {port} can't be opened: {error.strerror or error}." if error else ""
        groups = {process_group_id(pid) for pid in holders} | set(holders)  # a companion's root leads its group
        for runtime in self._runtimes.copy().values():
            if not runtime.death_known and (port in runtime.descriptor.ports or runtime.process.pid in groups):
                return f"Port {port} is in use by the skill {runtime.descriptor.skill_name}. Turn one of the two off."
        named = " and ".join(f"{name or 'a program'} (process {pid})" for pid, name in holders.items()) or "another program"
        return (f"Port {port} is in use by {named}. Ouroboros can't tell whether it started that program, so it left it "
                "running. Close it or ask Ouroboros in chat, then start this skill again.")

    def refresh_blocker(self, skill_name: str, name: str, expected: Optional[Mapping[str, Any]] = None) -> str:
        """The answer a refresh gives from what this supervisor holds, or "" when it must read settings.

        ``panic``, ``not_started``, ``retained``; with ``expected`` (the caller's read of every compared key) also
        ``unchanged`` while the running companion carries it and ``not_running`` while one a crash left carries
        it (restarting that is the monitor's). A companion a refresh stopped and has not replaced never answers
        here."""
        key = self._key(skill_name, name)
        with self._lock:
            if self._panic_requested:
                return "panic"
            runtime = self._runtimes.get(key)
            if runtime is None and key not in self._last_descriptors:
                return "not_started"
            if runtime is not None and runtime.retiring and runtime.process.poll() is None:
                return "retained"
            if expected is None:
                return ""
            if runtime is not None:
                alive = not runtime.retiring and runtime.running
                return "unchanged" if alive and _carries(runtime.descriptor.env, expected) else ""
            if key in self._unreplaced:
                return ""
            return "not_running" if _carries(self._last_descriptors[key].env, expected) else ""

    def repair_host_service_bindings(self, drive, skill, names):
        """A failed worker catalog may rotate the still-running companion's token before rollback."""
        from ouroboros.extension_plugin_api import mint_skill_token
        from ouroboros.gateway.host_service import AUTH_TOKEN_FILENAME
        from ouroboros.skill_loader import skill_state_dir_path
        from ouroboros.utils import read_json_dict

        if not names:
            return
        state_dir = skill_state_dir_path(drive, skill.name)
        record = read_json_dict(state_dir / AUTH_TOKEN_FILENAME) or {}
        token = record.get("token")
        if not isinstance(token, str) or not token:
            return  # no positive observation of a rotated binding
        key = "HOST_SERVICE_TOKEN"
        for name in names:
            with self._lock:
                rt = self._runtimes.get(self._key(skill.name, name))
                if (rt is None or rt.retiring or rt.death_known or rt.descriptor.launch_scope is None
                        or _carries(rt.descriptor.env, {key: token})):
                    continue
            token = mint_skill_token(state_dir, skill.name, skill.skill_dir, verified_hash=skill.content_hash)
            self.refresh(skill.name, name, lambda: {key: token}, compare_keys=(key,), still_valid=lambda: True)

    def refresh(
        self,
        skill_name: str,
        name: str,
        build_env: Callable[[], Dict[str, str]],
        *,
        compare_keys: Iterable[str],
        still_valid: Callable[[], bool],
        admission: AbstractContextManager[Any] = nullcontext(),
        expected: Optional[Mapping[str, Any]] = None,
        timeout_sec: float = 5.0,
        _attempts: int = 2,
    ) -> str:
        """Respawn one companion whose settings-derived environment changed; otherwise do nothing.

        Only ``compare_keys`` decide a change: ordinary settings refresh passes manifest keys, never the
        Host Service token, PATH, or PYTHONPATH. A retained or unconfirmed
        runtime is never replaced. The old process's death is observed before the environment is built
        again from the settings as they read then and the new one starts, so a save made while it stopped
        is the one applied. ``still_valid``, that environment, Panic and the start are one step inside
        ``admission`` (the caller's lock its owner-state writers take), never the stop: an Off saved during
        the stop is read there, one saved later finds a process to stop. Nothing here holds the supervisor's
        lock while waiting. ``expected`` holds the values its caller read: when the environment this refresh kept or
        started carries others, Settings moved after that read and the outcome is ``settings_changed`` (the newer
        read is the one applied; read again). Once refresh takes over replacement, a later refresh can finish it
        even when Settings read as the stopped companion carried them; a monitor cannot use that old environment.
        Outcomes: ``unchanged``, ``not_running``, ``not_started``, ``restarted``, ``started``, ``settings_changed``,
        ``retained``, ``stop_unconfirmed``, ``refused``, ``not_desired`` (launch deferred), ``panic``.
        """
        key = self._key(skill_name, name)
        keys = tuple(dict.fromkeys(str(item) for item in compare_keys))
        with self._lock:
            if self._panic_requested:
                return "panic"
            runtime = self._runtimes.get(key)
            baseline = self._last_descriptors.get(key)
            retrying = key in self._unreplaced
        if runtime is not None and runtime.retiring:
            if not self._settle_runtime(key, runtime):
                return "retained"
            runtime = None
        if baseline is None:
            return "not_started"
        # An absent runtime with a claim already needs replacement even on the same settings. Read them only
        # inside final admission so a failed read cannot bypass the replacement failure path on retry.
        env = None if runtime is None and retrying else build_env()
        with self._lock:
            if self._panic_requested:
                return "panic"
            current = self._runtimes.get(key)
            owns_baseline = self._last_descriptors.get(key) is baseline and (current is None or current is runtime)
            if owns_baseline:
                if current is not None and current.retiring:
                    return "retained"
                running = current is not None and current.running
                if (env is not None and (running or key not in self._unreplaced)
                        and [env.get(k) for k in keys] == [baseline.env.get(k) for k in keys]
                ):
                    return _as_read("unchanged" if running else "not_running", env, expected)
                if running:  # only an intended stop, never a death the refresh merely found
                    current.retiring = "settings refresh"
                replaced_start = self._unreplaced.setdefault(key, current.started_utc if running else "")
        if not owns_baseline:
            # A different start (possibly a crash monitor) or a Stop won while settings were read.
            return (self.refresh(skill_name, name, build_env, compare_keys=keys, still_valid=still_valid,
                                 admission=admission, expected=expected, timeout_sec=timeout_sec,
                                 _attempts=_attempts - 1) if _attempts > 1 else "not_started")
        if current is not None:
            try:
                self._terminate_runtime(current, timeout_sec=timeout_sec)
            finally:
                settled = self._finish_stop(key, current)
            if not settled:
                return "stop_unconfirmed"

        def owns_replacement() -> bool:
            return (not self._panic_requested and key in self._unreplaced
                    and self._last_descriptors.get(key) is baseline)

        replacing = False
        try:
            with admission:
                if not still_valid():
                    return "refused"
                replacing = True
                env = build_env()
                started = self.start(replace(baseline, env=dict(env)), only_if=owns_replacement)
                replacing = False
                if not started and self._panic_requested:
                    return "panic"
        except CompanionLaunchDeferred:
            return "not_desired"
        except Exception:
            # The start this replacement stands in for: one it stopped, or one whose clean exit it found (no
            # monitor tells of that). A death it merely found stays its monitor's to tell.
            replaced = replaced_start or (baseline.started_utc if baseline.exited_cleanly else "")
            if replacing and replaced:
                # Journal this failed replacement even if a later start won. The health writer rechecks ownership.
                from ouroboros.extension_health import record_companion_refresh_failure

                record_companion_refresh_failure(
                    self.data_dir, skill_name, name, still_current=owns_replacement, replaced_start=replaced,
                    retained=lambda: self.retained_companions(skill_name, baseline.skill_dir),
                )
            raise
        with self._lock:
            current = self._runtimes.get(key)
        if not started or (current is not None and [current.descriptor.env.get(k) for k in keys] !=
                           [env.get(k) for k in keys]):
            # A reconcile or another refresh can still win admission. Re-read what that start carries.
            if _attempts > 1:
                return self.refresh(skill_name, name, build_env, compare_keys=keys, still_valid=still_valid,
                                    admission=admission, expected=expected, timeout_sec=timeout_sec,
                                    _attempts=_attempts - 1)
            return "stop_unconfirmed" if started else "not_started"
        return _as_read("restarted" if running else "started", env, expected)

    def close_recovered_failures(self, skill_name: str, names: Iterable[str], by: str = "reconcile") -> None:
        """Close, as of its start, the recorded terminal failure of each named companion whose current runtime has
        no known death: that start's own close may have been lost (a health write that timed out). Without a runtime
        nothing closes."""
        for name in names:
            with self._lock:
                runtime = self._runtimes.get(self._key(skill_name, name))
            if runtime is not None:
                self._close_failure(runtime, by)

    def _close_failure(self, runtime: CompanionRuntime, by: str) -> bool:
        """A successful start closes the preceding failure even if the new process already exited cleanly. Its
        monitor has not started yet. A later reconcile can repair a missed close only with a still-live runtime.
        Both recheck identity inside the health writer, without polling or holding the supervisor's lock."""
        descriptor = runtime.descriptor
        try:
            from ouroboros.extension_health import clear_companion_restart_exhausted

            return clear_companion_restart_exhausted(
                self.data_dir, descriptor.skill_name, descriptor.name, by=by, closed_at=runtime.started_utc,
                retained=lambda: self.retained_companions(descriptor.skill_name, descriptor.skill_dir),
                still_current=lambda: (
                    not self._panic_requested and not runtime.retiring and (by == "start" or not runtime.death_known)
                    and self._last_descriptors.get(self._key(descriptor.skill_name, descriptor.name)) is descriptor
                ),
            )
        except Exception:
            log.debug("Failed to clear companion terminal health", exc_info=True)
            return False

    def _start_monitor(self, key: str, runtime: CompanionRuntime) -> None:
        threading.Thread(target=self._monitor_runtime, args=(key, runtime), daemon=True,
                         name=f"companion-monitor-{runtime.descriptor.skill_name}-{runtime.descriptor.name}").start()

    def _retire_failed_start(self, key: str, runtime: CompanionRuntime, reason: str) -> None:
        """Kill a published runtime whose start failed; keep it owned until death.

        A process may outlive the kill request. Its exact runtime stays visible to
        stop and Panic, refuses replacement, and the monitor settles it once death is observed.
        """
        runtime.retiring = reason
        try:
            _force_tree(runtime.process)
        except Exception:
            log.exception("Companion kill after failed start failed: %s", key)
        if not self._finish_stop(key, runtime):
            try:
                self._start_monitor(key, runtime)
            except Exception:
                log.exception("Companion %s is retained without a death monitor", key)

    def _finish_stop(self, key: str, runtime: CompanionRuntime) -> bool:
        """Publish the stop outcome. A page with no pending exits needs a hint to discover its first."""
        settled = self._settle_runtime(key, runtime)
        if not settled and is_server_process():
            with self._lock:
                if runtime.stop_unconfirmed or runtime.death_known or self._runtimes.get(key) is not runtime:
                    return settled
                runtime.stop_unconfirmed = True
            self._notify_health_changed()
        return settled

    @staticmethod
    def _notify_health_changed() -> None:
        from ouroboros.extension_health import _notify_health_changed

        _notify_health_changed()

    @staticmethod
    def _end_leftovers(runtime: CompanionRuntime) -> None:
        """After the root's observed death: once its group or Job is measured empty its number is let go; what it left
        there, and its own server elsewhere, is forced first and seen to end."""
        proc, deadline = runtime.process, time.monotonic() + 1.0
        end_measured(runtime.serving, force=True)
        if not retire_tracked(proc, notify=False) and _tree_remains(proc, wait=1.0):
            _kill_process_group(proc, deadline=deadline)
            retire_tracked(proc, deadline=deadline, notify=False)
        while (left := still_running(runtime.serving)) and time.monotonic() < deadline:
            time.sleep(0.05)
        if left or _tree_remains(proc):
            log.warning("Companion %s/%s: what its exited root left was asked to end and still runs",
                        runtime.descriptor.skill_name, runtime.descriptor.name)

    def _settle_runtime(self, key: str, runtime: CompanionRuntime) -> bool:
        """After its root's observed death, end what the exact runtime left, then drop its entry."""
        if runtime.process.poll() is None:
            return False
        self._end_leftovers(runtime)
        with self._lock:
            if self._runtimes.get(key) is runtime:
                self._runtimes.pop(key, None)
        return True

    def _monitor_runtime(self, key: str, runtime: CompanionRuntime) -> None:
        returncode = runtime.process.wait()
        # Intent at observation determines whether this was a crash. A later stop can withdraw the restart,
        # not turn an already observed crash into a clean or intentional exit.
        unexpected = returncode != 0 and not runtime.retiring and not self._panic_requested
        observed_at = utc_now_iso()
        runtime.lingers = returncode == 0 and not runtime.retiring and runtime.left_work()
        # A stop under way still gives what the root left its grace: it ends that itself and drops the entry after it,
        # so the server's end or a Panic meanwhile finds the tree here.
        stopping = bool(runtime.retiring) and not runtime.stop_unconfirmed
        if not runtime.lingers and not stopping:
            self._end_leftovers(runtime)  # a crash's leftovers would hold the port of the start that replaces it
        descriptor = runtime.descriptor
        restart_times, terminal, exhausted = None, False, False
        with self._lock:
            runtime.exited = True
            current = self._runtimes.get(key)
            descriptor.exited_cleanly = returncode == 0 and not runtime.retiring
            if unexpected and not self._panic_requested and self._last_descriptors.get(key) is descriptor:
                if descriptor.restart_policy == "on_failure":
                    now = time.monotonic()
                    history = [ts for ts in self._restart_history.get(key, [])
                               if now - ts <= descriptor.restart_window_sec]
                    exhausted = len(history) >= descriptor.max_restarts
                    if not exhausted and key not in self._unreplaced:
                        restart_times = [*history, now]
                terminal = restart_times is None
            if current is runtime and not (terminal or runtime.lingers or stopping):
                self._runtimes.pop(key)
        if terminal:
            if exhausted:
                log.warning("companion %s exceeded restart limit", key)
            self._record_failure(key, runtime, returncode, observed_at, exhausted=exhausted)
        if runtime.stop_unconfirmed and key in self._unreplaced and self._last_descriptors.get(key) is descriptor:
            self._notify_health_changed()  # pending exit became pending replacement
        if restart_times is not None:
            def admit_restart() -> bool:
                # The window was measured at the exit. Charge it under start's lock after backoff.
                if (self._panic_requested or key in self._unreplaced
                        or self._last_descriptors.get(key) is not descriptor):
                    return False
                self._restart_history[key] = restart_times
                return True

            time.sleep(0.5)
            attempted_at = utc_now_iso()
            try:
                started = self.start(descriptor, only_if=admit_restart)
            except CompanionLaunchDeferred:
                started = False  # the exit happened; no restart was attempted or charged
            except Exception:
                log.warning("failed to restart companion %s/%s", descriptor.skill_name, descriptor.name, exc_info=True)
                self._record_failure(key, runtime, returncode, observed_at, restart_attempted_at=attempted_at)
                return
            if not started:
                self._record_failure(key, runtime, returncode, observed_at)
                return
        if unexpected and not terminal:
            try:
                from ouroboros.extension_health import record_companion_exit

                record_companion_exit(self.data_dir, descriptor.skill_name, descriptor.name, returncode=returncode,
                                      observed_at=observed_at)
            except Exception:
                log.debug("Failed to journal a companion exit", exc_info=True)
        while runtime.lingers:  # once the work it left behind ends too, this was an ordinary clean exit
            time.sleep(_LINGER_LOOK_SEC)
            if self._runtimes.get(key) is not runtime or not runtime.left_work():
                runtime.lingers = not self._settle_runtime(key, runtime)

    def _record_failure(self, key: str, runtime: CompanionRuntime, returncode: int, observed_at: str,
                        *, exhausted: bool = False, restart_attempted_at: str = "") -> None:
        """Journal this death; only an unreplaced, still-registered start can leave a current failure."""
        descriptor = runtime.descriptor
        try:
            from ouroboros.extension_health import record_companion_exit, record_companion_restart_exhausted

            facts = dict(
                returncode=returncode,
                observed_at=observed_at,
                started_at=runtime.started_utc,  # this start closed any earlier failure, recorded or not
                retained=lambda: self.retained_companions(descriptor.skill_name, descriptor.skill_dir),
                # Refresh can take restart ownership without changing the fact of the death. Stop or a successful
                # replacement, in contrast, removes this start's authority to change current health.
                still_current=lambda: (not self._panic_requested and not runtime.retiring
                                       and self._last_descriptors.get(key) is descriptor),
            )
            args = (self.data_dir, descriptor.skill_name, descriptor.name)
            taken = (self._port_refusal(port, died=True) for port in descriptor.ports if port)
            facts["cause"] = next(filter(None, taken), "")
            if exhausted or restart_attempted_at:
                record_companion_restart_exhausted(*args, **facts, restart_failed=bool(restart_attempted_at),
                                                   restart_attempted_at=restart_attempted_at)
            else:
                record_companion_exit(*args, **facts)
        except Exception:
            log.debug("Failed to persist companion terminal health", exc_info=True)
        finally:
            # Publish before removing the slot if the monitor still owns it. A refresh may already have settled it.
            with self._lock:
                if self._runtimes.get(key) is runtime:
                    self._runtimes.pop(key, None)

    def stop(self, skill_name: str, name: str, timeout_sec: float = 5.0) -> None:
        """Terminate the exact runtime; its owner is removed only after observed death."""
        key = self._key(skill_name, name)
        with self._lock:
            self._last_descriptors.pop(key, None)
            self._unreplaced.pop(key, None)
            runtime = self._runtimes.get(key)
            if runtime is None:
                return
            if runtime.running:  # a stop intent; a death found here stays its monitor's to tell
                runtime.retiring = runtime.retiring or "stop requested"
        try:
            self._terminate_runtime(runtime, timeout_sec=timeout_sec)
        finally:
            if not self._finish_stop(key, runtime):
                log.warning("Companion %s is retained: its death was not observed after stop", key)

    def stop_skill(self, skill_name: str, timeout_sec: float = 5.0) -> None:
        with self._lock:
            for key, descriptor in list(self._last_descriptors.items()):
                if descriptor.skill_name == skill_name:
                    self._last_descriptors.pop(key, None)
                    self._unreplaced.pop(key, None)
        for runtime in list(self.snapshot().values()):
            if runtime.get("skill_name") == skill_name:
                self.stop(skill_name, str(runtime.get("name") or ""), timeout_sec=timeout_sec)

    def stop_all(self, timeout_sec: float = 5.0) -> None:
        """Every companion at once: the server's end waits for the slowest one's grace, never for their sum."""
        with self._lock:
            self._last_descriptors.clear()
            self._unreplaced.clear()
        stops = [threading.Thread(target=self.stop, args=(str(row["skill_name"]), str(row["name"]), timeout_sec), daemon=True)
                 for row in self.snapshot().values()]
        for stop in stops:
            stop.start()
        for stop in stops:
            stop.join()

    def panic_kill_all(self, *, request_only: bool = False) -> list[dict[str, Any]] | None:
        self._panic_requested = True
        self._last_descriptors.clear()
        self._unreplaced.clear()
        if request_only:
            runtimes = self._runtimes.copy().values()
            receipts = [request_process_tree_kill(runtime.process) for runtime in runtimes]
            end_measured({pid: birth for runtime in runtimes for pid, birth in runtime.serving.items()}, force=True)
            return receipts
        with self._lock:
            runtimes = list(self._runtimes.values())
            self._runtimes.clear()
        for runtime in runtimes:
            _force_tree(runtime.process)
            end_measured(runtime.serving, force=True)

    def _terminate_runtime(self, runtime: CompanionRuntime, *, timeout_sec: float) -> None:
        """Ask the root and all it started to end within one grace. A root that stays is forced with all under it; what
        outlives it is forced as the runtime settles (``_end_leftovers``), so a child still finishing keeps that grace.
        What it had set apart in a session of its own is left running, except what serves a port it declared: that is
        the helper's own server, wherever it put it, and would keep the port from its next start."""
        proc, apart = runtime.process, set_apart(runtime.process)
        runtime.serving.update({pid: apart.pop(pid) for port in filter(None, runtime.descriptor.ports) if apart
                                for pid in port_listeners(port, apart) if pid in apart})
        deadline = time.monotonic() + max(0.1, timeout_sec)  # only now: naming a listener can take seconds of its own
        (_force_tree if IS_WINDOWS else terminate_process_tree)(proc)  # a Windows Job has no gentler request
        end_measured(runtime.serving)
        if not _await_exit(proc, deadline):
            _force_tree(proc)
            _await_exit(proc, time.monotonic() + 1.0)  # observe the forced death instead of assuming it
        while time.monotonic() < deadline and (runtime.left_work() or still_running(runtime.serving)):
            time.sleep(0.25)
        if left := still_running(apart):
            self._left_apart.setdefault(runtime.descriptor.skill_name, {}).update(left)
            log.warning("Companion %s/%s ended; processes it had set apart from itself were left running: %s",
                        runtime.descriptor.skill_name, runtime.descriptor.name, self.left_running(runtime.descriptor.skill_name))

    def left_running(self, skill_name: str) -> Dict[str, str]:
        """PID and program of what the skill's helpers had set apart and a stop left running, while it still runs."""
        left = self._left_apart.get(skill_name, {})
        seen = left.copy()
        live = still_running(seen)
        for pid in seen.keys() - live.keys():
            left.pop(pid, None)  # an ended one is not asked about again
        return {str(pid): process_name(pid) for pid in live}

    def companion_ownership(self, skill_name: str, names: Iterable[str]) -> tuple[List[str], Dict[str, str]]:
        """Missing registrations and retained reasons, from this skill's entries without polling processes: one
        whose death is known is missing, even while its entry waits for its monitor or that failure's record."""
        missing, retained = [], {}
        with self._lock:
            for name in names:
                runtime = self._runtimes.get(self._key(skill_name, name))
                if runtime is None or runtime.death_known:
                    missing.append(name)
                elif runtime.retiring:
                    retained[name] = runtime.retiring
        return missing, retained

    def companions_allow_known_good(self, skill_name: str, names: Iterable[str]) -> bool:
        """Already-observed starts only: a clean exit is valid start history, an unknown absence is not.

        Like retained custody, this is a passive sample. Never poll or wait for the supervisor lock
        while the health writer holds its lock. An incompletely published replacement is not a good start.
        """
        for name in names:
            key = self._key(skill_name, name)
            started = self._last_descriptors.get(key)
            runtime = self._runtimes.get(key)
            if started is None or key in self._unreplaced:
                return False
            if runtime is None:
                if not started.exited_cleanly:
                    return False
            elif (runtime.descriptor is not started or runtime.retiring
                  or (runtime.death_known and not started.exited_cleanly
                      and getattr(runtime.process, "returncode", None) != 0)):
                return False
            if self._last_descriptors.get(key) is not started:
                return False
        return not self._panic_requested

    def retained_companions(self, skill_name: str, skill_dir: Optional[str]) -> Dict[str, str]:
        """Owned registrations awaiting exit for these installed files, even after their bundle was disposed."""
        # A passive observation, not a spawn decision: an unrelated slow start must not block listing.
        return {
            rt.descriptor.name: rt.retiring for rt in self._runtimes.copy().values()
            if rt.retiring and not rt.death_known
            and rt.descriptor.skill_name == skill_name and rt.descriptor.skill_dir == skill_dir
        }

    def observed_companion_starts(
        self, skill_name: str, skill_dir: str, names: Iterable[str],
    ) -> tuple[dict[str, str], bool, bool]:
        """Last successful starts, unsettled replacements and unconfirmed readiness for this publication.

        Borrow only already-observed facts, without waiting for the supervisor lock or querying a process. No start
        of these files (published before its spawn, a declined start), or one a Stop forgot or a newer start replaced
        during this read, confirms nothing. Only the last start's own runtime is its process: ``start`` names a new
        one last after its custody write, so until then a replacement stays pending. Panic revokes every start.
        """
        starts, pending, unconfirmed = {}, False, False
        for name in names:
            key = self._key(skill_name, name)
            started = self._last_descriptors.get(key)
            runtime = self._runtimes.get(key)
            replacing = key in self._unreplaced
            if self._panic_requested:
                continue
            if started is None or started.skill_dir != skill_dir or self._last_descriptors.get(key) is not started:
                unconfirmed |= not self._panic_requested  # Panic's clear is no observation
                continue
            own = runtime is not None and runtime.descriptor is started
            awaiting_exit = own and not runtime.death_known
            if replacing:
                starts[name] = started.started_utc
                pending |= not awaiting_exit
            elif awaiting_exit:
                starts[name] = started.started_utc
            else:
                # The start stays a fact once its process ended: a clean exit revives no failure that start closed.
                starts[name] = started.started_utc
                unconfirmed |= not (started.exited_cleanly or (
                    own and not runtime.retiring and getattr(runtime.process, "returncode", None) == 0))
        return starts, pending, unconfirmed

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {key: self._runtime_snapshot(rt) for key, rt in self._runtimes.items()}

    @staticmethod
    def _runtime_snapshot(rt: CompanionRuntime) -> Dict[str, Any]:
        return {
            "skill_name": rt.descriptor.skill_name,
            "name": rt.descriptor.name,
            "pid": rt.process.pid,
            "returncode": rt.process.poll(),
            "ports": list(rt.descriptor.ports),
            # Non-empty: a retained failed start or unconfirmed stop, not a running companion.
            "retiring": rt.retiring,
        }


def init_global_supervisor(data_dir: pathlib.Path) -> CompanionSupervisor:
    global _GLOBAL_SUPERVISOR
    from ouroboros.process_custody import stop_recorded_companions

    init_server_process_pid()
    supervisor = _GLOBAL_SUPERVISOR = CompanionSupervisor(data_dir)
    snapshot = supervisor.data_dir / "state" / "extension_companions.json"
    try:  # an older launcher, in memory until the app itself restarts, still kills by the numbers and ports of this file
        snapshot.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("%s of an older release stays (%s): until the app itself restarts, closing it can end processes that "
                    "took over the numbers and ports written there", snapshot, exc)
    supervisor.earlier = threading.Thread(target=stop_recorded_companions, args=(supervisor.data_dir, log), daemon=True,
                                          kwargs={"earlier": True}, name="companions-earlier")
    supervisor.earlier.start()
    return supervisor


def get_global_supervisor() -> Optional[CompanionSupervisor]:
    return _GLOBAL_SUPERVISOR


def snapshot_processes() -> Dict[str, Dict[str, Any]]:
    return _GLOBAL_SUPERVISOR.snapshot() if _GLOBAL_SUPERVISOR is not None else {}


def panic_kill_all(*, request_only: bool = False) -> list[dict[str, Any]] | None:
    if _GLOBAL_SUPERVISOR is not None:
        return _GLOBAL_SUPERVISOR.panic_kill_all(request_only=request_only)
    return [] if request_only else None


__all__ = ["CompanionDescriptor", "CompanionSupervisor", "init_global_supervisor", "init_server_process_pid",
           "is_server_process", "panic_kill_all", "snapshot_processes"]


def companion_launch_scope(api, bundle, build_env, repo_path):
    """Bind a registered command to the serving payload and grants for every physical spawn."""
    from ouroboros.extension_import_staging import extension_import_identity
    from ouroboros.extension_liveness import runtime_state_for_skill_name
    from ouroboros.extension_reconcile_queue import request_extension_reconcile
    from ouroboros.extension_registry_state import _lifecycle_lock_for, skill_use_lease
    from ouroboros.skill_grant_follow import installation_token
    from ouroboros.skill_install_record import activation_blocks_setup
    from ouroboros.skill_loader import find_skill

    drive, name = api._drive_root, api._skill
    path, digest, installation = bundle.skill_dir, bundle.content_hash, bundle.installation
    try:
        runtime = bundle.runtime_identity or (pathlib.Path(bundle.import_root).name if bundle.import_root
                                              else extension_import_identity(api._loaded_skill))
    except OSError:
        runtime = None  # the installation moved before we could bind the launch

    def defer(reason):
        try:
            request_extension_reconcile(drive, name, reason=reason, source="companion")
        except OSError:
            log.warning("Could not defer companion launch for %s", name, exc_info=True)
        raise CompanionLaunchDeferred(reason)

    @contextmanager
    def hold():
        # Lifecycle before the supervisor lock, never while stopping a process. The lease also orders worker swaps.
        with _lifecycle_lock_for(name), skill_use_lease(drive, name, reuse_owned_replacement=True) as refusal:
            if not api._published_and_open():
                raise CompanionLaunchDeferred("access_closed")
            if refusal or activation_blocks_setup(drive, name):
                defer(refusal or "activation_unsettled")
            try:
                skill = find_skill(drive, name, repo_path=repo_path)
                # Compare the old publication (including one's original OOP registration), never just the name.
                current = (str(skill.skill_dir.resolve()), skill.content_hash) if skill is not None else None
                matches = (current == (path, digest) and api._loaded_skill.content_hash == digest
                           and str(api._loaded_skill.skill_dir.resolve()) == path
                           and (not installation or installation_token(drive, name, path) == installation)
                           and runtime and extension_import_identity(skill) == runtime)
            except OSError:
                matches = False
            if not matches:
                defer("companion_publication_changed")
            state = runtime_state_for_skill_name(name, drive, repo_path=repo_path, selected_skill=skill)
            granted = frozenset(str(key).strip().upper()
                                for key in (state.get("grant_status") or {}).get("granted_keys") or [])
            if not state.get("desired_live") or granted != api._granted_upper:
                defer("companion_authority_changed")
            yield build_env(granted)

    return hold


def companion_spawn_env(
    spec: Dict[str, Any], token: str, *, env_allow: Any, granted_upper: Any,
    skill: str, skill_dir: Optional[pathlib.Path], state_dir: pathlib.Path,
    settings: Optional[Dict[str, Any]] = None, drive_root: Optional[pathlib.Path] = None,
) -> Dict[str, str]:
    """Resolve settings, manifest overlay, bridge credentials and isolated dependency paths for one launch.

    Descriptor registration stays computational. The post-publication start calls this under its skill lease;
    settings refresh can compare an environment with no token or spawn before taking over the old process.
    """
    from ouroboros.contracts.plugin_api import FORBIDDEN_SKILL_SETTINGS
    from ouroboros.deployment_policy import child_policy_env, fixed_settings
    from ouroboros.extension_isolated_deps import _isolated_python_site_dirs
    from ouroboros.gateway.host_service import DEFAULT_HOST_SERVICE_HOST, host_service_port
    from ouroboros.node_runtime import keep_explicit_driver_node, prepend_skill_node_emergency_path, skill_manifest_owns_path
    from ouroboros.process_custody import PARENT_PID_ENV
    from ouroboros.tools.skill_exec import _scrub_env

    # Case-aware merge (delta finding D2-8): a manifest "Path" must REPLACE
    # the allowlisted "PATH" on Windows, never sit next to it — duplicate
    # case-variant env keys make CreateProcess-era spawns fail or pick an
    # undefined winner. Same contract as the executor-local service lane.
    from ouroboros.workspace_executor import overlay_env

    # Under a deployment policy, a manifest's env never stands in for a value it fixes, or for its file and pin.
    reserved = set(FORBIDDEN_SKILL_SETTINGS) | {"HOST_SERVICE_TOKEN", "HOST_SERVICE_URL", PARENT_PID_ENV,
                                                *child_policy_env(), *fixed_settings()}
    manifest_env = {str(key): str(value) for key, value in (spec.get("env") or {}).items()
                    if str(key).upper() not in reserved}
    env = overlay_env(_scrub_env(list(env_allow), state_dir, skill, granted_keys=list(granted_upper),
                                 settings=settings, drive_root=drive_root), manifest_env)
    keep_explicit_driver_node(env, manifest_env)  # the manifest's driver Node is its own, even one equal to ours
    env["HOST_SERVICE_URL"] = f"http://{DEFAULT_HOST_SERVICE_HOST}:{host_service_port()}"
    env["HOST_SERVICE_TOKEN"] = token
    site_dirs = [] if skill_dir is None else [
        str(path) for path in _isolated_python_site_dirs(skill_dir)
    ]
    if site_dirs:
        inherited = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join([*site_dirs, inherited] if inherited else site_dirs)
    if str(spec.get("runtime") or "").strip() in {"node", "npm"} and not skill_manifest_owns_path(spec):
        # T14 PATH prepend (the pin's Node first, else an emergency only), the
        # other half of the argv rewrite in register_companion_process: an npm
        # launcher's shebang finds the reviewed Node. Descriptor env keys win
        # over the supervisor's `_companion_base_env` merge, so the prepend
        # reaches the child and survives supervisor restarts.
        prepend_skill_node_emergency_path(env, fallback_path=os.environ.get("PATH", ""))
    return env
