"""Supervised OpenSSH session holder for a cross-machine Ouroboros letter channel.

Opens one foreground ``ControlMaster`` per peer link using the owner's SSH host alias,
clears config forwardings, attaches exclusively the two Unix-socket letter forwards via
``ssh -F /dev/null -O forward``, probes the ``-L`` end before declaring ``up``, classifies
exit-255 ``stderr``, detects machine sleep, and terminates under Stop and Panic.

The holder knows nothing of a place's Pause: the manager starts, keeps or retires it, and one
running through a Pause reconnects after a network drop like any other.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
import pathlib
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ouroboros import peer_ssh_exec as _exec
from ouroboros.peer_ssh_argv import (
    build_master_argv,
    build_mux_command_argv,
    validate_ssh_alias,
)
from ouroboros.peer_ssh_exec import (
    _DETAIL_MAX_CHARS,
    CUSTODY_PURPOSE_PREFIX,
    REASON_AUTH_REQUIRED,
    REASON_FORWARDING_REFUSED,
    REASON_HOST_KEY_FAILED,
    REASON_INVALID_CONFIG,
    REASON_PLATFORM_UNSUPPORTED,
    REASON_REMOTE_DOOR_UNREACHABLE,
    REASON_SESSION_CLOSED,
    REASON_SESSION_NOT_UP,
    REASON_SOCKET_PATH_TOO_LONG,
    REASON_SSH_NOT_FOUND,
    STATE_FAILED,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_UP,
    STATE_WAITING_OWNER,
    PeerSshCommandResult,
    PeerSshFailure,
    PeerSshSession,
    PeerSshStatus,
    _format_remote_command,
    _is_owned_unix_socket,
    _prepare_owned_local_dir,
    _safe_unlink,
    check_socket_path_lengths,
    classify_ssh_failure,
    derive_link16,
    select_control_socket_path,
    validate_remote_door_dir,
    validate_session12,
)
from ouroboros.peer_ssh_exec import (
    REASON_SESSION_HUNG as REASON_SESSION_HUNG,
)
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

_HOLDERS_LOCK = threading.Lock()
_ACTIVE_HOLDERS: frozenset[PeerSshHolder] = frozenset()
_MODULE_PANIC_REQUESTED = False


def _host_shutdown_begun() -> bool:
    try:
        from ouroboros.owned_shutdown import stop_begun
        from ouroboros.server_control import panic_termination_requested

        return bool(stop_begun() or panic_termination_requested())
    except Exception:
        return False


def _utc_iso_after(seconds: float) -> str:
    return (_dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(seconds=max(0.0, seconds))).isoformat()


def _helper_shutdown_begun(closing: bool) -> bool:
    return _MODULE_PANIC_REQUESTED or (_host_shutdown_begun() and not closing)


def run_ssh_command(
    alias: str,
    command: Sequence[str] | str,
    *,
    drive_root: pathlib.Path,
    timeout_sec: float = 30.0,
    connect_timeout_sec: float = 10.0,
    ssh_executable: Optional[str] = None,
    allow_identity_agent: bool = True,
) -> PeerSshCommandResult:
    """Execute one standalone SSH command without agent or port/socket forwardings."""
    client_version = None
    if IS_WINDOWS:  # Win32 OpenSSH only, resolved and contained like the channel's own ssh.exe
        from ouroboros.peer_win_ssh import resolve_windows_ssh_for_command

        ssh_executable, client_version, refused = resolve_windows_ssh_for_command(
            pathlib.Path(drive_root), ssh_executable, _helper_shutdown_begun)
        if refused is not None:
            return refused
    return _exec.run_oneshot_command(
        alias,
        command,
        drive_root=drive_root,
        timeout_sec=timeout_sec,
        connect_timeout_sec=connect_timeout_sec,
        ssh_executable=ssh_executable,
        allow_identity_agent=allow_identity_agent,
        shutdown_begun=_helper_shutdown_begun,
        client_version=client_version,
    )


class PeerSshHolder:
    """Supervises one SSH ``ControlMaster`` and its two Unix-socket letter forwards."""

    WINDOWS_CAPABLE = False  # the Windows opener is ``peer_win_ssh.WindowsPeerSshHolder``

    def __init__(
        self,
        *,
        link_id: str,
        alias: str,
        local_dir: pathlib.Path | str,
        remote_door_dir: str,
        next_session: Callable[[], str],
        drive_root: pathlib.Path | str,
        probe: Optional[Callable[[pathlib.Path], Any]] = None,
        check_link: Optional[Callable[[PeerSshSession], Optional[PeerSshFailure]]] = None,
        on_up: Optional[Callable[[PeerSshSession, bool], Any]] = None,
        on_down: Optional[Callable[[PeerSshFailure], Any]] = None,
        on_status_change: Optional[Callable[[], None]] = None,
        on_check_completed: Optional[Callable[[], None]] = None,
        ssh_executable: Optional[str] = None,
        control_socket: Optional[pathlib.Path | str] = None,
        allow_identity_agent: bool = True,
        connect_timeout_sec: float = 10.0,
        server_alive_interval_sec: float = 15.0,
        server_alive_count_max: int = 3,
        check_interval_sec: float = 15.0,
        check_timeout_sec: float = 5.0,
        forward_timeout_sec: float = 10.0,
        probe_timeout_sec: float = 5.0,
        initial_backoff_sec: float = 1.0,
        max_backoff_sec: float = 60.0,
        sleep_drift_threshold_sec: float = 15.0,
        clock_fn: Optional[Callable[[], Tuple[float, float]]] = None,
    ) -> None:
        self._raw_link_id, self._raw_alias = link_id, alias
        self._local_dir, self._raw_remote_door_dir = pathlib.Path(local_dir), remote_door_dir
        self._next_session_fn, self._drive_root = next_session, pathlib.Path(drive_root)
        self._probe_fn, self._on_up, self._on_down, self._ssh_executable = probe, on_up, on_down, ssh_executable
        self._check_link = check_link
        self._on_status_change = on_status_change
        self._on_check_completed = on_check_completed
        self._last_check = ""
        self._explicit_control_socket = pathlib.Path(control_socket) if control_socket is not None else None
        self._allow_identity_agent = bool(allow_identity_agent)
        self._connect_timeout_sec, self._server_alive_interval_sec = (
            max(0.2, float(connect_timeout_sec)),
            max(1.0, float(server_alive_interval_sec)),
        )
        self._server_alive_count_max = max(1, int(server_alive_count_max))
        self._check_interval_sec, self._check_timeout_sec = (
            max(0.05, float(check_interval_sec)),
            max(0.1, float(check_timeout_sec)),
        )
        self._forward_timeout_sec, self._probe_timeout_sec = (
            max(0.2, float(forward_timeout_sec)),
            max(0.1, float(probe_timeout_sec)),
        )
        self._initial_backoff_sec = max(0.05, float(initial_backoff_sec))
        self._max_backoff_sec = max(self._initial_backoff_sec, float(max_backoff_sec))
        self._sleep_drift_threshold_sec, self._clock_fn = (
            max(0.5, float(sleep_drift_threshold_sec)),
            clock_fn or (lambda: (time.time(), time.monotonic())),
        )
        self._lock = threading.Lock()
        self._state_cond = threading.Condition(self._lock)
        self._kick_requested = self._kick_handled = self._check_done = 0
        self._up_subreason = self._up_detail = ""
        self._remote_code_check = ""
        self._stop_event, self._wake_event = threading.Event(), threading.Event()
        self._panic_requested = False
        self._thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._mux_inflight = 0
        self._master_retiring, self._rise_contained = False, "-"  # Windows: the last rise's Job verdict
        self._current_proc: Optional[subprocess.Popen] = None
        self._control_socket: Optional[pathlib.Path] = None
        self._last_issued_session = self._reusable_session = self._link16 = self._remote_door_dir = ""
        self._state, self._since = STATE_STOPPED, utc_now_iso()
        self._reason = self._subreason = self._detail = ""
        self._current_session: Optional[PeerSshSession] = None
        self._consecutive_failures = 0
        self._next_retry_at: Optional[str] = None

    def status(self) -> PeerSshStatus:
        """Return a thread-safe status snapshot for UI and diagnostics."""
        with self._lock:
            sess, proc = self._current_session, self._current_proc
            return PeerSshStatus(
                state=self._state,
                since=self._since,
                reason=self._reason,
                subreason=self._subreason,
                detail=self._detail,
                session=sess.session if sess else "",
                master_pid=proc.pid if proc is not None and proc.poll() is None else None,
                local_end=sess.local_end if sess else "",
                remote_end=sess.remote_end if sess else "",
                consecutive_failures=self._consecutive_failures,
                next_retry_at=self._next_retry_at,
                remote_code_check=self._remote_code_check if self._state == STATE_UP else "",
                last_check=self._last_check,
            )

    def _checked_remote_door(self) -> str:
        """The host's letters door directory; ``""`` from a v3 holder (``peer_ssh_tls``), whose host has a port."""
        return validate_remote_door_dir(self._raw_remote_door_dir)

    def _validate_configuration(self) -> Optional[PeerSshFailure]:
        try:
            self._link16 = derive_link16(self._raw_link_id)
            validate_ssh_alias(self._raw_alias)
            self._remote_door_dir = self._checked_remote_door()
        except ValueError as exc:
            return PeerSshFailure(REASON_INVALID_CONFIG, "invalid_parameter", str(exc), occurred_at=utc_now_iso())
        if not callable(self._next_session_fn):
            return PeerSshFailure(
                REASON_INVALID_CONFIG, "invalid_session", "next_session must be callable", occurred_at=utc_now_iso()
            )
        dir_err = _prepare_owned_local_dir(self._local_dir)
        if dir_err is not None:
            return dir_err
        self._control_socket = self._explicit_control_socket or select_control_socket_path(
            self._local_dir, self._link16
        )
        return check_socket_path_lengths(
            local_dir=self._local_dir,
            remote_door_dir=self._remote_door_dir,
            link16=self._link16,
            session="0" * 12,
            control_socket=self._control_socket,
        )

    def start(self) -> bool:
        """Start supervising the SSH session. Returns False on immediate preflight refusal."""
        global _ACTIVE_HOLDERS
        if IS_WINDOWS and not self.WINDOWS_CAPABLE:
            self._set_terminal_failure(
                PeerSshFailure(
                    REASON_PLATFORM_UNSUPPORTED,
                    "",
                    "SSH session holder is not supported on Windows",
                    occurred_at=utc_now_iso(),
                )
            )
            return False
        if self._panic_requested or _MODULE_PANIC_REQUESTED or _host_shutdown_begun():
            self._set_terminal_failure(
                PeerSshFailure(
                    REASON_SESSION_CLOSED, "shutdown", "Shutdown or Panic is active", occurred_at=utc_now_iso()
                )
            )
            return False
        preflight_err = self._validate_configuration()
        if preflight_err is not None:
            self._set_terminal_failure(preflight_err)
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return not self._stop_event.is_set()
            if self._current_proc is not None:
                return False
            self._stop_event.clear()
            self._wake_event.clear()
            self._check_done = self._kick_handled = self._kick_requested
            self._transition_locked(STATE_STARTING, reason="", subreason="", detail="", next_retry_at=None)
            thread = threading.Thread(target=self._supervise_loop, name=f"peer-ssh-{self._link16}", daemon=True)
            self._thread = thread
        with _HOLDERS_LOCK:
            _ACTIVE_HOLDERS = _ACTIVE_HOLDERS | {self}
        thread.start()
        return True

    def set_on_up(self, callback: Optional[Callable[[PeerSshSession, bool], Any]]) -> None:
        with self._lock:
            self._on_up = callback

    def promote_on_up(self, callback: Optional[Callable[[PeerSshSession, bool], Any]]) -> bool:
        """Atomically attach ``on_up`` and wake the holder so promotion never races rise-to-UP."""
        with self._lock:
            self._on_up = callback
            if (
                self._stop_event.is_set()
                or self._panic_requested
                or _MODULE_PANIC_REQUESTED
                or self._thread is None
                or not self._thread.is_alive()
            ):
                return False
            self._queue_kick_locked()
            return True

    def set_last_check(self, value: str) -> None:
        """Record the latest authenticated link check's outcome ("" healthy, "failed" unreadable).

        The holder, its process and its last successful observation stay; the next successful check
        clears the mark. A change re-publishes the place view so Circles stops showing stale
        Connected while the channel is being checked.
        """
        value = value if value in ("", "failed") else "failed"
        with self._state_cond:
            if self._last_check == value:
                return
            self._last_check = value
            if self._state == STATE_UP and self._on_status_change is not None:
                self._on_status_change()

    def set_up_note(self, subreason: str, detail: str = "", *, remote_code_check: str | None = None) -> None:
        trimmed = (detail or "")[:_DETAIL_MAX_CHARS]
        with self._state_cond:
            code_only_change = (remote_code_check is not None and remote_code_check != self._remote_code_check
                                and subreason == self._subreason)
            if remote_code_check is not None:
                self._remote_code_check = remote_code_check
            self._up_subreason, self._up_detail = subreason, trimmed
            if self._state == STATE_UP:
                self._transition_locked(
                    STATE_UP,
                    reason=self._reason,
                    subreason=subreason,
                    detail=trimmed,
                    next_retry_at=self._next_retry_at,
                )
                if code_only_change and self._on_status_change is not None:
                    self._on_status_change()

    def _owned_helpers(self) -> tuple[subprocess.Popen, ...]:
        return tuple(proc for proc in _exec.active_helpers() if getattr(proc, "_peer_ssh_holder", None) is self)

    def request_stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if (proc := self._current_proc) is not None:
            _exec.request_owned_ssh_stop(proc, graceful=True)
        for helper in self._owned_helpers():
            _exec.request_owned_ssh_stop(helper)

    def wait_for_state(self, states: Sequence[str], timeout_sec: float = 5.0) -> PeerSshStatus:
        wanted, deadline = set(states), time.monotonic() + max(0.0, float(timeout_sec))
        with self._state_cond:
            while self._state not in wanted and (rem := deadline - time.monotonic()) > 0:
                self._state_cond.wait(timeout=rem)
        return self.status()

    def kick(self) -> bool:
        """Wake the holder immediately to reconnect or re-verify a live session."""
        with self._lock:
            if (
                self._stop_event.is_set()
                or self._panic_requested
                or _MODULE_PANIC_REQUESTED
                or self._thread is None
                or not self._thread.is_alive()
            ):
                return False
            self._queue_kick_locked()
            return True

    def _queue_kick_locked(self) -> int:
        self._kick_requested += 1
        self._wake_event.set()
        return self._kick_requested

    def kick_and_wait(self, timeout_sec: float = 5.0) -> tuple[PeerSshStatus, bool]:
        """Observe the requested check, independently of the last published channel status."""
        completed = False
        with self._state_cond:
            if self._thread is not None and self._thread.is_alive() and not self._should_exit():
                ticket = self._queue_kick_locked()
                completed = self._state_cond.wait_for(
                    lambda: self._check_done >= ticket or self._state == STATE_STOPPED,
                    timeout=max(0.0, float(timeout_sec)),
                )
        return self.status(), completed

    @property
    def stopping(self) -> bool:
        return self._stop_event.is_set()

    def is_stopped(self) -> bool:
        with self._lock:
            return self._thread is None or not self._thread.is_alive()

    def wait_for_stop(self, timeout_sec: Optional[float] = None) -> None:
        """Used by the retirement watcher, never the server's control or Panic thread.

        ``timeout_sec`` bounds the join (``None`` waits as long as the thread lives);
        a bounded wait that expires leaves the thread running — the caller decides."""
        with self._lock:
            worker = self._thread
        if worker is not None and worker is not threading.current_thread():
            if timeout_sec is None:
                worker.join()
            else:
                worker.join(timeout=max(0.0, float(timeout_sec)))

    def stop(self, timeout_sec: float = 5.0) -> None:
        """Request stop now; the supervising thread owns all settlement and socket cleanup."""
        self.request_stop()
        self.wait_for_stop(timeout_sec=timeout_sec)

    def panic_stop(self, *, request_only: bool = False) -> Dict[str, Any]:
        """Signal the held master without taking holder or registry locks."""
        self._panic_requested = True
        proc = self._current_proc
        if proc is None:
            return {"requested": False, "pid": None}
        outcome = _exec.panic_child(proc, request_only=request_only, timeout_sec=1.0)
        if not request_only:
            _exec.retire_custody_row(self._drive_root, proc)
        # Supervision still owns socket cleanup and removing itself from the active set.
        return outcome

    def run_command(self, command: Sequence[str] | str, *, timeout_sec: float = 30.0) -> PeerSshCommandResult:
        """Run one non-interactive command on the remote host through the active master."""
        if IS_WINDOWS:
            return _exec.unsupported_command()
        try:
            remote_cmd = _format_remote_command(command)
        except ValueError as exc:
            return PeerSshCommandResult(255, "", str(exc), False, REASON_INVALID_CONFIG)
        with self._lock:
            state, proc, ctl = self._state, self._current_proc, self._control_socket
        ssh_bin = self._resolve_ssh_executable()
        if not ssh_bin:
            return PeerSshCommandResult(255, "", "ssh executable not found", False, REASON_SSH_NOT_FOUND)
        if (
            state != STATE_UP
            or proc is None
            or proc.poll() is not None
            or ctl is None
            or not _is_owned_unix_socket(ctl)
        ):
            return PeerSshCommandResult(255, "", "SSH master session is not up", False, REASON_SESSION_NOT_UP)
        argv = build_mux_command_argv(ssh_bin, control_socket=ctl, alias=self._raw_alias, remote_command=remote_cmd)
        with self._lock:
            if self._master_retiring or self._current_proc is not proc or self._should_exit():
                return PeerSshCommandResult(255, "", "SSH master session is closing", False, REASON_SESSION_CLOSED)
            self._mux_inflight += 1
        try:
            result = _exec.run_bounded_command(
                argv, drive_root=self._drive_root, timeout_sec=timeout_sec, was_up=True,
                owner=self, shutdown_begun=self._helper_stopping,
            )
        finally:
            with self._lock:
                self._mux_inflight -= 1
        if (
            result.returncode == 255
            and not result.timed_out
            and not result.overflow
            and (
                proc.poll() is not None
                or not _is_owned_unix_socket(ctl)
                or "control socket connect(" in result.stderr.lower()
            )
        ):
            return PeerSshCommandResult(255, result.stdout, result.stderr, False, REASON_SESSION_CLOSED)
        return result

    def _resolve_ssh_executable(self) -> Optional[str]:
        if self._ssh_executable is not None:
            return self._ssh_executable if pathlib.Path(self._ssh_executable).exists() else None
        return shutil.which("ssh")

    def _should_exit(self) -> bool:
        return bool(
            self._stop_event.is_set() or self._panic_requested or _MODULE_PANIC_REQUESTED or _host_shutdown_begun()
        )

    def _helper_stopping(self, _closing: bool) -> bool:
        return self._master_retiring or self._should_exit()

    def _consume_kick(self) -> bool:
        with self._lock:
            was_kicked = self._kick_handled != self._kick_requested
            self._kick_handled = self._kick_requested
            self._wake_event.clear()
            return was_kicked

    def _complete_kick_locked(self) -> None:
        if self._check_done != self._kick_handled:
            self._check_done = self._kick_handled
            self._state_cond.notify_all()
            if self._on_check_completed is not None:
                # Enqueue only under this lock; the place publisher reads and broadcasts separately.
                # The requested check settled even when the observation tuple did not change.
                self._on_check_completed()

    def _set_terminal_failure(self, failure: PeerSshFailure) -> None:
        target = STATE_WAITING_OWNER if failure.reason == REASON_AUTH_REQUIRED else STATE_FAILED
        with self._lock:
            self._current_session = None
            self._consecutive_failures += 1
            self._transition_locked(
                target, reason=failure.reason, subreason=failure.subreason, detail=failure.detail, next_retry_at=None
            )

    def _transition_locked(
        self, new_state: str, *, reason: str, subreason: str, detail: str, next_retry_at: Optional[str]
    ) -> None:
        changed = (self._state, self._reason, self._subreason) != (new_state, reason, subreason)
        if changed:
            self._since = utc_now_iso()
            log.info("peer-ssh %s: %s -> %s reason=%s subreason=%s next_retry_at=%s non_retryable=%s",
                     self._link16 or "-", self._state, new_state, reason or "-", subreason or "-", next_retry_at or "-",
                     "yes" if new_state in (STATE_FAILED, STATE_WAITING_OWNER) and next_retry_at is None else "no")
        self._state, self._reason, self._subreason, self._detail, self._next_retry_at = (
            new_state,
            reason,
            subreason,
            detail,
            next_retry_at,
        )
        self._state_cond.notify_all()
        if changed and self._on_status_change is not None:
            # Enqueue only under this lock; the place publisher reads and broadcasts separately.
            self._on_status_change()

    def _spawn_master(self, argv: List[str], env: Dict[str, str]) -> subprocess.Popen:
        from ouroboros.process_custody import spawn_supervised
        from ouroboros.process_scope import installation_marker

        purpose = f"{CUSTODY_PURPOSE_PREFIX}{self._link16}"

        def on_spawn(proc: subprocess.Popen) -> None:
            self._current_proc = proc
            self._contain_spawned(proc)
            if self._should_exit():
                _exec.request_owned_ssh_stop(proc)

        if self._should_exit():
            raise OSError("SSH master refused during shutdown")
        return spawn_supervised(
            argv,
            drive_root=self._drive_root,
            purpose=purpose,
            scope="session",
            owner_task_id=purpose,
            scope_marker=installation_marker(self._drive_root),
            on_spawn=on_spawn,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
            **self._spawn_kwargs(),
        )

    def _spawn_kwargs(self) -> Dict[str, Any]:
        return {}

    def _contain_spawned(self, proc: subprocess.Popen) -> None:
        """Hook run on the new master before custody I/O (the Windows holder's Job containment)."""

    def _cleanup_local_sockets(self) -> None:
        if self._link16:
            _safe_unlink(self._local_dir / f"l-{self._link16}.sock")
        if self._control_socket is not None:
            _safe_unlink(self._control_socket)

    def _teardown_master(self, proc: subprocess.Popen, *, graceful: bool) -> bool:
        with self._lock:
            self._master_retiring = True
        for helper in self._owned_helpers():
            _exec.request_owned_ssh_stop(helper)
            _exec.retire_custody_row(self._drive_root, helper)
            _exec._forget_ssh_subproc(helper)
        exited = _exec.teardown_master(
            proc, graceful=graceful, timeout_sec=0.5,
            drive_root=self._drive_root, err_thread=self._stderr_thread,
        )
        with self._lock:
            if not exited or self._mux_inflight or self._owned_helpers():
                return False
            self._cleanup_local_sockets()
            self._current_proc = None
            self._stderr_thread = None
            return True

    def _start_stderr_drain(self, proc: subprocess.Popen) -> Tuple[Callable[[], str], threading.Thread]:
        snapshot, reader = _exec.start_master_stderr_drain(proc, self._wake_event.set)
        self._stderr_thread = reader
        return snapshot, reader

    def _run_control_check(self, ssh_bin: str, control_socket: pathlib.Path) -> Tuple[bool, str]:
        return _exec.run_control_check(
            ssh_bin,
            control_socket,
            self._raw_alias,
            self._drive_root,
            self._check_timeout_sec,
            owner=self,
            shutdown_begun=self._helper_stopping,
        )

    def _run_probe(self, local_end: pathlib.Path) -> Tuple[bool, str]:
        return _exec.run_door_probe(local_end, self._probe_timeout_sec, self._probe_fn, self._link16)

    def _wait_master_ready(
        self,
        proc: subprocess.Popen,
        ssh_bin: str,
        control_socket: pathlib.Path,
        stderr_snapshot: Callable[[], str],
        stderr_thread: threading.Thread,
    ) -> Optional[PeerSshFailure]:
        failure = _exec.wait_master_ready(
            proc,
            control_socket,
            stderr_snapshot,
            stderr_thread,
            connect_timeout_sec=self._connect_timeout_sec,
            should_exit=self._should_exit,
            wait=self._stop_event.wait,
            control_ok=lambda: self._run_control_check(ssh_bin, control_socket)[0],
        )
        if failure is not None and failure.subreason == "master_startup_timeout":
            return classify_ssh_failure(
                stderr_snapshot(), returncode=proc.poll(), was_up=False, stage="startup_timeout"
            )
        return failure

    def _forward_endpoints(self, session: str) -> Tuple[pathlib.Path, pathlib.Path | str, str, str]:
        """``(-L listener here, this door, -R listener there, the host's door)`` of one session."""
        return _exec.tunnel_endpoints(self._local_dir, self._remote_door_dir, self._link16, session)

    def _run_forward(self, argv: List[str]) -> PeerSshCommandResult:
        return _exec._run_ssh_subproc(argv, self._drive_root, self._forward_timeout_sec, owner=self,
                                      shutdown_begun=self._helper_stopping)

    def _attach_and_probe_forwards(
        self,
        *,
        ssh_bin: str,
        proc: subprocess.Popen,
        session: str,
        stderr_snapshot: Callable[[], str],
        stderr_thread: threading.Thread,
    ) -> Tuple[Optional[PeerSshSession], Optional[PeerSshFailure]]:
        assert self._control_socket is not None
        failure = _exec.attach_and_probe_forwards(
            endpoints := self._forward_endpoints(session),
            proc,
            ssh_bin=ssh_bin,
            control_socket=self._control_socket,
            alias=self._raw_alias,
            run=self._run_forward,
            probe=self._run_probe,
            stderr_snapshot=stderr_snapshot,
            stderr_thread=stderr_thread,
        )
        if failure:
            return None, failure
        local_end, local_door, remote_end, remote_door = endpoints
        return PeerSshSession(
            self._raw_link_id,
            self._link16,
            session,
            self._raw_alias,
            str(local_end),
            remote_end,
            str(local_door),
            remote_door,
            str(self._control_socket),
            proc.pid,
            utc_now_iso(),
        ), None

    def _establish_rise(
        self,
    ) -> Tuple[
        Optional[PeerSshSession],
        Optional[subprocess.Popen],
        Optional[Callable[[], str]],
        Optional[threading.Thread],
        Optional[PeerSshFailure],
    ]:
        ssh_bin = self._resolve_ssh_executable()
        if not ssh_bin:
            return (
                None,
                None,
                None,
                None,
                PeerSshFailure(REASON_SSH_NOT_FOUND, "", "ssh executable not found", occurred_at=utc_now_iso()),
            )
        dir_err = _prepare_owned_local_dir(self._local_dir)
        if dir_err is not None:
            return None, None, None, None, dir_err
        try:
            session = self._reusable_session or validate_session12(
                self._next_session_fn(), previous=self._last_issued_session
            )
        except Exception as exc:
            return (
                None,
                None,
                None,
                None,
                PeerSshFailure(
                    REASON_INVALID_CONFIG, getattr(exc, "code", "invalid_session"), str(exc), occurred_at=utc_now_iso()
                ),
            )
        assert self._control_socket is not None
        len_err = check_socket_path_lengths(
            local_dir=self._local_dir,
            remote_door_dir=self._remote_door_dir,
            link16=self._link16,
            session=session,
            control_socket=self._control_socket,
        )
        if len_err is not None:
            return None, None, None, None, len_err
        if (previous := self._current_proc) is not None and not self._teardown_master(previous, graceful=False):
            return None, None, None, None, _unsettled_master()
        if (_settle_prior_generation_masters(self._drive_root, link16=self._link16)
                or not _exec.stale_control_path(self._control_socket)):
            return None, None, None, None, _unsettled_master()
        self._last_issued_session, self._reusable_session = session, ""
        self._cleanup_local_sockets()
        self._master_retiring = False
        master_argv = build_master_argv(
            ssh_bin,
            control_socket=self._control_socket,
            alias=self._raw_alias,
            allow_identity_agent=self._allow_identity_agent,
            connect_timeout_sec=self._connect_timeout_sec,
            server_alive_interval_sec=self._server_alive_interval_sec,
            server_alive_count_max=self._server_alive_count_max,
        )
        try:
            proc = self._spawn_master(master_argv, _exec._build_ssh_env(self._drive_root))
        except FileNotFoundError:
            return (
                None,
                None,
                None,
                None,
                PeerSshFailure(REASON_SSH_NOT_FOUND, "", "ssh executable not found", occurred_at=utc_now_iso()),
            )
        except Exception as exc:
            return (
                None,
                None,
                None,
                None,
                PeerSshFailure(REASON_SESSION_CLOSED, "spawn_failed", str(exc), occurred_at=utc_now_iso()),
            )
        stderr_snapshot, stderr_thread = self._start_stderr_drain(proc)
        ready_err = self._wait_master_ready(proc, ssh_bin, self._control_socket, stderr_snapshot, stderr_thread)
        if ready_err is not None:
            self._teardown_master(proc, graceful=False)
            return None, None, None, None, ready_err
        session_obj, fwd_err = self._attach_and_probe_forwards(
            ssh_bin=ssh_bin, proc=proc, session=session, stderr_snapshot=stderr_snapshot, stderr_thread=stderr_thread
        )
        if fwd_err is not None or session_obj is None:
            if fwd_err is not None and fwd_err.reason == REASON_REMOTE_DOOR_UNREACHABLE:
                self._reusable_session = session
            self._teardown_master(proc, graceful=False)
            return None, None, None, None, fwd_err
        return session_obj, proc, stderr_snapshot, stderr_thread, None

    def _monitor_up_session(
        self,
        session_obj: PeerSshSession,
        proc: subprocess.Popen,
        stderr_snapshot: Callable[[], str],
        stderr_thread: threading.Thread,
    ) -> Tuple[PeerSshFailure, bool]:
        """Watch an established session; return ``(failure, immediate_retry)`` on drop."""
        local_end = pathlib.Path(session_obj.local_end)
        prev_wall, prev_mono = self._clock_fn()
        next_check_mono = prev_mono + self._check_interval_sec
        while not self._should_exit():
            _, now_mono = self._clock_fn()
            self._wake_event.wait(timeout=max(0.01, next_check_mono - now_mono))
            if self._should_exit():
                break
            cur_wall, cur_mono = self._clock_fn()
            sleep_drift = (cur_wall - prev_wall) - (cur_mono - prev_mono)
            prev_wall, prev_mono = cur_wall, cur_mono
            was_kicked = self._consume_kick() or (sleep_drift >= self._sleep_drift_threshold_sec)
            rc = proc.poll()
            if rc is not None:
                stderr_thread.join(timeout=0.5)
                return classify_ssh_failure(stderr_snapshot(), returncode=rc, was_up=True, stage="master"), was_kicked
            if not was_kicked and cur_mono < next_check_mono:
                continue
            next_check_mono = cur_mono + self._check_interval_sec
            # The master keepalive and forwarded-door probe need no idle SSH helpers.
            linked = self._on_up is not None and self._check_link is not None
            if linked:
                observed = (self._invoke_on_up(session_obj, fresh=False) if was_kicked
                            else self._check_link(session_obj))
            else:
                ok, detail = self._run_probe(local_end)
                rc = proc.poll()
                if rc is not None or not ok:
                    stderr_thread.join(timeout=0.1)
                    return classify_ssh_failure(
                        f"{detail}\n{stderr_snapshot()}".strip(), returncode=rc, was_up=True,
                        stage="master" if rc is not None else "probe",
                    ), was_kicked
                observed = self._invoke_on_up(session_obj, fresh=False) if was_kicked else None
            if observed is not None:
                return observed, was_kicked
            if was_kicked:
                with self._state_cond:
                    self._complete_kick_locked()
        return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", proc.poll(), utc_now_iso()), False

    def _invoke_on_up(self, session_obj: PeerSshSession, *, fresh: bool) -> Optional[PeerSshFailure]:
        with self._lock:
            cb = self._on_up
            if cb is not None and fresh:
                # This announcement can answer kicks already queued. Kicks arriving during it are still owed.
                self._kick_handled = self._kick_requested
        if cb is None or self._should_exit():
            return None
        try:
            res = cb(session_obj, fresh)
        except Exception as exc:
            log.warning("PeerSshHolder on_up callback failed for %s", self._link16, exc_info=True)
            return PeerSshFailure(
                REASON_SESSION_CLOSED, "on_up_failed", f"{type(exc).__name__}: {exc}", occurred_at=utc_now_iso()
            )
        return res if isinstance(res, PeerSshFailure) else None

    def _invoke_on_down(self, failure: PeerSshFailure) -> None:
        if self._on_down is not None:
            try:
                self._on_down(failure)
            except Exception:
                log.warning("PeerSshHolder on_down callback failed for %s", self._link16, exc_info=True)

    def _log_rise(self, session: str, proc: Optional[subprocess.Popen], outcome: str) -> None:
        """One INFO line per rise attempt (Windows) and per session end, no key material: session, SSH process, its
        exit code, its Job verdict and the outcome."""
        rc = None if proc is None else proc.poll()
        log.info("peer-ssh %s: rise session=%s pid=%s exit=%s contained=%s outcome=%s", self._link16 or "-",
                 session or "-", getattr(proc, "pid", "-"),
                 "-" if proc is None else "running" if rc is None else rc, self._rise_contained, outcome)

    def _wait_after_failure(self, failure: PeerSshFailure, *, immediate: bool) -> None:
        non_retryable = failure.reason in (
            REASON_AUTH_REQUIRED,
            REASON_HOST_KEY_FAILED,
            REASON_SSH_NOT_FOUND,
            REASON_INVALID_CONFIG,
            REASON_SOCKET_PATH_TOO_LONG,
            REASON_PLATFORM_UNSUPPORTED,
            _exec.REASON_SSH_CONFIG_FORWARDS,
            _exec.REASON_SSH_CONTAINMENT_FAILED, _exec.REASON_PEER_DOOR_UNSHAREABLE,
            _exec.REASON_PEER_CERT_MISMATCH,
            _exec.REASON_SSH_TOO_OLD,
        ) or (failure.reason == REASON_FORWARDING_REFUSED and failure.subreason == "disabled")
        state = STATE_WAITING_OWNER if failure.reason == REASON_AUTH_REQUIRED else STATE_FAILED
        with self._lock:
            self._current_session = None
            self._consecutive_failures += 1
            power = self._consecutive_failures - 1
            ceiling = math.frexp(self._max_backoff_sec)[1] - math.frexp(self._initial_backoff_sec)[1]
            delay = (
                None
                if non_retryable
                else 0.0
                if immediate
                else (
                    self._max_backoff_sec
                    if power > ceiling
                    else min(self._max_backoff_sec, math.ldexp(self._initial_backoff_sec, power))
                )
            )
            next_state = STATE_STARTING if delay == 0.0 else state
            self._transition_locked(
                next_state,
                reason=failure.reason,
                subreason=failure.subreason,
                detail=failure.detail,
                next_retry_at=None if delay is None else _utc_iso_after(delay),
            )
            if delay != 0.0:
                self._complete_kick_locked()
        if delay == 0.0:
            return
        prev_wall, prev_mono = self._clock_fn()
        deadline = None if delay is None else (prev_mono + delay)
        while not self._should_exit():
            _, now_mono = self._clock_fn()
            if deadline is not None and now_mono >= deadline:
                return
            slice_sec = (
                self._check_interval_sec
                if deadline is None
                else min(self._check_interval_sec, max(0.01, deadline - now_mono))
            )
            self._wake_event.wait(timeout=slice_sec)
            cur_wall, cur_mono = self._clock_fn()
            sleep_drift = (cur_wall - prev_wall) - (cur_mono - prev_mono)
            prev_wall, prev_mono = cur_wall, cur_mono
            if self._consume_kick() or (not non_retryable and sleep_drift >= self._sleep_drift_threshold_sec):
                return

    def _supervise_loop(self) -> None:
        global _ACTIVE_HOLDERS
        try:
            while not self._should_exit():
                self._consume_kick()
                with self._lock:
                    if self._state != STATE_STARTING:
                        self._transition_locked(
                            STATE_STARTING,
                            reason=self._reason,
                            subreason=self._subreason,
                            detail=self._detail,
                            next_retry_at=None,
                        )
                session_obj, proc, stderr_snapshot, stderr_thread, rise_err = self._establish_rise()
                if self._should_exit():
                    if proc is not None:
                        self._teardown_master(proc, graceful=True)
                    break
                if (
                    rise_err is not None
                    or session_obj is None
                    or proc is None
                    or stderr_snapshot is None
                    or stderr_thread is None
                ):
                    self._wait_after_failure(
                        rise_err or PeerSshFailure(REASON_SESSION_CLOSED, "", "Rise failed", occurred_at=utc_now_iso()),
                        immediate=False,
                    )
                    continue
                with self._lock:
                    self._current_session = session_obj
                    self._up_subreason = self._up_detail = self._remote_code_check = ""
                on_up_err = self._invoke_on_up(session_obj, fresh=True)
                if self._should_exit():
                    self._teardown_master(proc, graceful=True)
                    break
                if on_up_err is not None:
                    self._teardown_master(proc, graceful=False)
                    self._invoke_on_down(on_up_err)
                    self._wait_after_failure(on_up_err, immediate=False)
                    continue
                with self._lock:
                    self._consecutive_failures = 0
                    self._transition_locked(
                        STATE_UP, reason="", subreason=self._up_subreason, detail=self._up_detail, next_retry_at=None
                    )
                    self._complete_kick_locked()
                drop_failure, immediate_retry = self._monitor_up_session(
                    session_obj, proc, stderr_snapshot, stderr_thread
                )
                self._teardown_master(proc, graceful=self._should_exit())
                self._log_rise(session_obj.session, proc, f"ended {drop_failure.reason}/{drop_failure.subreason}")
                if self._should_exit():
                    break
                self._invoke_on_down(drop_failure)
                self._wait_after_failure(drop_failure, immediate=immediate_retry)
        finally:
            while (proc := self._current_proc) is not None and not self._teardown_master(proc, graceful=False):
                if self._panic_requested or _MODULE_PANIC_REQUESTED or _host_shutdown_begun():
                    break  # global shutdown owes any unresolved handle/ledger; never wait here for it
                failure = _unsettled_master()
                with self._lock:
                    self._transition_locked(STATE_FAILED, reason=failure.reason, subreason=failure.subreason,
                                            detail=failure.detail, next_retry_at=None)
                time.sleep(self._initial_backoff_sec)
            with self._lock:
                self._current_session = None
                settled = self._current_proc is None
                if settled and self._should_exit():
                    self._transition_locked(STATE_STOPPED, reason="", subreason="", detail="", next_retry_at=None)
            if settled:
                with _HOLDERS_LOCK:
                    _ACTIVE_HOLDERS = _ACTIVE_HOLDERS - {self}


def active_peer_ssh_pids(*, helpers: bool = True) -> List[int]:
    """Return live ``ControlMaster`` (Windows: tunnel) PIDs owned by ``peer_ssh``, and its foreground helpers'."""
    with _HOLDERS_LOCK:
        holders, subprocs = list(_ACTIVE_HOLDERS), list(_exec.active_helpers()) if helpers else []
    pids = [pid for h in holders for pid in (h.status().master_pid,) if isinstance(pid, int) and pid > 0]
    pids.extend(p.pid for p in subprocs if p.poll() is None and p.pid > 0)
    return list(dict.fromkeys(pids))


def _unsettled_master() -> PeerSshFailure:
    return PeerSshFailure(REASON_SESSION_CLOSED, "prior_master_alive",
                          "The previous SSH channel's stop is unconfirmed; its sockets were kept.",
                          occurred_at=utc_now_iso())


def _settle_prior_generation_masters(drive_root: pathlib.Path, *, link16: str | None = None) -> List[str]:
    """Stop only adopted ledger identities. An unreadable row does not license socket reuse."""
    from ouroboros import process_custody as custody
    from ouroboros.launch_custody import read_custody
    from ouroboros.platform_layer import pid_provably_gone

    try:
        observed = read_custody(drive_root)
        if not observed.readable or observed.blind:
            return ["SSH custody unreadable"]
        session = custody.current_custody_session_id()
        purpose = f"{CUSTODY_PURPOSE_PREFIX}{link16}"
        prior = [row for row in observed.rows if row.get("session_id") != session and (
            row.get("purpose") in {purpose, f"{purpose}:helper"} if link16 is not None else
            str(row.get("purpose") or "").startswith(CUSTODY_PURPOSE_PREFIX)
        )]
        def gone(pid: int) -> bool:
            return pid_provably_gone(pid) or custody.pid_is_zombie(pid)

        pending = []
        for row in prior:
            pid = int(row["pid"])
            if pid <= 0:
                return ["SSH process identity unreadable"]
            if not (gone(pid) or custody.measured_identity_mismatch(row)):
                pending.append(row)
        live = [row for row in pending if custody.process_fingerprint_matches(row, require_measured=True)]
        stopped = set(custody.stop_ledgered_processes(
            drive_root, {row["purpose"] for row in live}, timeout_sec=1.5, expected_entries=live,
        )) if live else set()
        return [f"{row['purpose']} (pid {row['pid']})" for row in pending
                if int(row["pid"]) not in stopped or not gone(int(row["pid"]))]
    except (OSError, KeyError, TypeError, ValueError):
        log.warning("SSH custody could not be resolved", exc_info=True)
        return ["SSH custody unconfirmed"]


def stop_all_peer_ssh(timeout_sec: float = 5.0) -> None:
    """Stop every active in-process ``PeerSshHolder`` and foreground ``ssh`` helper cleanly."""
    holders, helpers = _ACTIVE_HOLDERS, _exec.active_helpers()
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    for holder in holders:
        holder.request_stop()
    _exec.stop_helpers(helpers, deadline)
    for holder in holders:
        holder.wait_for_stop(timeout_sec=max(0.0, deadline - time.monotonic()))


def panic_stop_peer_ssh(
    drive_root: Optional[pathlib.Path | str] = None, *, request_only: bool = False
) -> Dict[str, Any]:
    """Panic door for all ``PeerSshHolder`` instances, active helpers, and ledgered ``peer_ssh:*`` processes."""
    global _MODULE_PANIC_REQUESTED
    _MODULE_PANIC_REQUESTED = True
    # Both snapshots precede callbacks. A callback may retire another process; the captured
    # handle remains safe to signal through the custody API and no writer lock is needed.
    holders, helpers = _ACTIVE_HOLDERS, _exec.active_helpers()
    holder_outcomes = [holder.panic_stop(request_only=request_only) for holder in holders]
    subproc_outcomes = _exec.panic_helpers(helpers, request_only=request_only)
    ledger_stopped = [] if request_only else _exec.settle_ssh_ledger(drive_root)
    return {"holders": holder_outcomes, "subprocs": subproc_outcomes, "ledger_stopped": ledger_stopped}
