"""Windows opener SSH channel: one contained ``ssh.exe`` carrying both letter forwards.

Win32 OpenSSH has no ControlMaster and Python on Windows has no ``AF_UNIX``, so a Windows
Ouroboros opens its channel as one foreground ``ssh.exe -N`` whose command line carries
``-L 127.0.0.1:<P1>:<peer door.sock>`` and ``-R <peer r-<link16>-<session>.sock>:127.0.0.1:<door>``.
``ssh.exe`` starts suspended, enters a kill-on-close Job (no breakaway) and only then runs;
if it cannot be contained it never runs. The Job dies with this process, so a crashed server
leaves no SSH behind. Every rise uses a fresh session (a dead ``ssh.exe`` leaves its remote
``-R`` socket bound). Forwards from the owner's SSH config are refused before spawn (``ssh -G``)
and audited from ``-v`` output after it. Once the ``-L`` listener is proven to belong to this
``ssh.exe`` and the peer's door answers, the holder publishes the owner-only descriptor
(``peer_win_endpoint``) through which every sender reaches the channel.

Gate 0 (windows-2022/2025, Win32 OpenSSH 9.5p2) measured the environment ``ssh.exe`` needs
(``PROGRAMDATA`` and ``SYSTEMROOT`` are mandatory) and showed that another local account can
co-bind the ``-L`` listener, so senders prove the accepting end before the first byte and the
door accepts only connections whose client is one of our ``ssh.exe`` processes.
"""

from __future__ import annotations

import logging
import os
import pathlib
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple

from ouroboros import peer_ssh_exec as _exec
from ouroboros import peer_win_endpoint
from ouroboros.peer_ssh import PeerSshHolder, _settle_prior_generation_masters, _unsettled_master
from ouroboros.peer_ssh_argv import build_ssh_config_dump_argv, build_windows_tunnel_argv, validate_ssh_alias
from ouroboros.peer_ssh_exec import (
    REASON_COMMAND_TIMEOUT,
    REASON_INVALID_CONFIG,
    REASON_REMOTE_IS_WINDOWS,
    REASON_SESSION_CLOSED,
    REASON_SESSION_HUNG,
    REASON_SESSION_NOT_UP,
    REASON_SSH_CONFIG_FORWARDS,
    REASON_SSH_CONTAINMENT_FAILED,
    REASON_SSH_NOT_FOUND,
    PeerSshCommandResult,
    PeerSshFailure,
    PeerSshSession,
    check_socket_path_lengths,
    classify_ssh_failure,
    derive_link16,
    validate_remote_door_dir,
    validate_session12,
)
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

# Gate 0 G0-i: the measured allowlist (with -F NUL and the default config); the agent works through
# its named pipe without SSH_AUTH_SOCK, which is still passed for a non-default agent.
_WIN_ENV_ALLOW = frozenset((
    "APPDATA", "COMSPEC", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "PATH", "PROGRAMDATA", "SSH_AUTH_SOCK",
    "SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "TMP", "USERNAME", "USERPROFILE",
))
_CONFIG_FORWARD_KEYS = ("localforward", "remoteforward", "dynamicforward")
_LOCAL_PORT_TAKEN = ("cannot listen to port", "could not request local forwarding", "bind [127.0.0.1]")
_R_SUCCESS, _R_FAILURE = "remote forward success for: listen", ("remote forward failure for: listen",
                                                                "remote port forwarding failed for listen")
_REMOTE_WINDOWS_MARKERS = ("is not recognized as an internal or external command", "the term '/bin/sh' is not",
                           "the syntax of the command is incorrect", "'/bin/sh' is not recognized")
_PORT_ATTEMPTS = 3
_VERSION_CACHE: dict[tuple[str, float], bool] = {}


class WindowsSshContainmentError(RuntimeError):
    """``ssh.exe`` could not be placed in its kill-on-close Job; it was never resumed."""


def _platform() -> Any:
    from ouroboros import platform_layer

    return platform_layer


def build_windows_ssh_env(drive_root: pathlib.Path) -> dict[str, str]:
    """The ``ssh.exe`` environment: the measured case-insensitive allowlist, scopes shed."""
    from ouroboros.process_scope import SCOPE_VALUE, installation_marker, shed_scopes

    in_pytest = "OUROBOROS_PYTEST_ACTIVE" in os.environ or "PYTEST_CURRENT_TEST" in os.environ
    base = {k: v for k, v in os.environ.items()
            if k.upper() in _WIN_ENV_ALLOW
            or (in_pytest and (k.upper().startswith("FAKE_") or k.upper() in ("PYTHONPATH", "OUROBOROS_PYTEST_ACTIVE")))}
    env = shed_scopes(base)
    if marker := installation_marker(drive_root):
        env[marker] = SCOPE_VALUE
    env["SSH_ASKPASS_REQUIRE"], env["DISPLAY"] = "never", ""
    return env


def windows_suspended_spawn_kwargs() -> dict[str, Any]:
    """Popen kwargs for a hidden, suspended ``ssh.exe`` in its own console process group."""
    layer = _platform()
    return layer.merge_hidden_kwargs(layer.subprocess_new_group_kwargs(suspended=True))


def contain_suspended_ssh(proc: subprocess.Popen, should_exit: Callable[[], bool]) -> None:
    """Job first, run second: assign the suspended child to a kill-on-close Job, then resume it.

    Raises ``WindowsSshContainmentError``; the caller's custody path then terminates the child through its
    Job (or its process handle), so an uncontained ``ssh.exe`` never executes a single instruction.
    """
    layer = _platform()
    proc._ouroboros_containment_attempted = True
    job = layer.create_kill_on_close_job(allow_breakaway=False)
    if job is None or not layer.assign_pid_to_job(job, proc.pid):
        if job is not None:
            layer.close_job(job)
        raise WindowsSshContainmentError("ssh.exe could not be placed in a kill-on-close Job; it was not started")
    proc._ouroboros_job = job
    if should_exit():
        raise WindowsSshContainmentError("shutdown began before ssh.exe was resumed")
    if not layer.resume_process(proc.pid):
        raise WindowsSshContainmentError("ssh.exe could not be resumed inside its Job")


def release_windows_job(proc: subprocess.Popen) -> None:
    """Close an exited child's Job handle once (kill-on-close has nothing left to kill)."""
    if proc.poll() is not None and (job := vars(proc).pop("_ouroboros_job", None)) is not None:
        _platform().close_job(job)


def request_windows_ssh_stop(proc: subprocess.Popen) -> dict[str, Any]:
    """Windows ``request_owned_ssh_stop``: terminate the child's Job (never ``WNOHANG`` or process groups)."""
    row: dict[str, Any] = {"pid": proc.pid, "requested": False}
    if proc.poll() is not None:
        release_windows_job(proc)
        return {**row, "exited": True}
    job = vars(proc).get("_ouroboros_job")
    if job is None:
        outcome = _platform().request_process_tree_kill(proc)  # an uncontained handle: stop the known root
        return {**row, "requested": bool(outcome.get("requested")),
                **({"error": f"SSH child stop unconfirmed: {outcome['error']}"} if outcome.get("error") else {})}
    if problem := _platform().terminate_job(job):
        return {**row, "error": f"SSH child stop unconfirmed: {problem}"}
    return {**row, "requested": True}


def read_bounded_windows_output(proc: subprocess.Popen, argv: Sequence[str], timeout_sec: float, *,
                                stopping: Callable[[], bool], stdout_max: int, stderr_max: int) -> PeerSshCommandResult:
    """Threaded twin of the POSIX ``selectors`` reader (Windows pipes cannot be selected)."""
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    lock, out, err = threading.Lock(), bytearray(), bytearray()
    counts = {"stdout": 0, "stderr": 0}

    def pump(name: str, stream: Any, buf: bytearray, cap: int) -> None:
        try:
            for chunk in iter(lambda: stream.read1(16384), b""):
                with lock:
                    counts[name] += len(chunk)
                    buf.extend(chunk[: max(0, cap - len(buf))])
        except (OSError, ValueError):
            pass

    readers = [threading.Thread(target=pump, args=(name, stream, buf, cap), daemon=True, name=f"peer-ssh-{name}")
               for name, stream, buf, cap in (("stdout", proc.stdout, out, stdout_max),
                                              ("stderr", proc.stderr, err, stderr_max))]
    for reader in readers:
        reader.start()
    while True:
        with lock:
            overflow = counts["stdout"] > stdout_max or counts["stderr"] > stderr_max
        if overflow:
            return PeerSshCommandResult(255, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"),
                                        overflow=True)
        if stopping():
            return PeerSshCommandResult(255, "", "SSH command stopped", reason=REASON_SESSION_CLOSED)
        if proc.poll() is not None and not any(r.is_alive() for r in readers):
            break
        if time.monotonic() >= deadline:
            return PeerSshCommandResult(255, out.decode("utf-8", "replace"),
                                        err.decode("utf-8", "replace") or "SSH command timed out",
                                        timed_out=True, reason=REASON_COMMAND_TIMEOUT)
        time.sleep(0.02)
    return PeerSshCommandResult(int(proc.returncode), out.decode("utf-8", "replace"), err.decode("utf-8", "replace"))


def _run_helper(argv: list[str], drive_root: pathlib.Path, timeout_sec: float, *, owner: Any = None,
                shutdown_begun: Callable[[bool], bool]) -> PeerSshCommandResult:
    try:
        return _exec._run_ssh_subproc(argv, drive_root, timeout_sec, owner=owner, shutdown_begun=shutdown_begun)
    except FileNotFoundError:
        return PeerSshCommandResult(255, "", "ssh executable not found", reason=REASON_SSH_NOT_FOUND)
    except OSError as exc:
        return PeerSshCommandResult(255, "", str(exc), reason=REASON_SESSION_CLOSED)


def _is_win32_openssh(ssh_bin: str, drive_root: pathlib.Path, shutdown_begun: Callable[[bool], bool]) -> bool:
    try:
        key = (os.path.normcase(os.path.realpath(ssh_bin)), os.path.getmtime(ssh_bin))
    except OSError:
        return False
    if key not in _VERSION_CACHE:
        done = _run_helper([ssh_bin, "-V"], drive_root, 5.0, shutdown_begun=shutdown_begun)
        _VERSION_CACHE[key] = "openssh_for_windows" in f"{done.stdout}\n{done.stderr}".lower()
    return _VERSION_CACHE[key]


def resolve_windows_ssh(drive_root: pathlib.Path, *, explicit: Optional[str] = None,
                        shutdown_begun: Callable[[bool], bool] = lambda _closing: False) -> Optional[str]:
    """Win32 OpenSSH: ``%SystemRoot%\\System32\\OpenSSH\\ssh.exe`` first, then ``ssh`` on PATH only when it
    also reports ``OpenSSH_for_Windows`` (an MSYS/Git ``ssh.exe`` resolves keys and agents differently)."""
    if explicit is not None:
        return explicit if pathlib.Path(explicit).exists() else None
    system_root = os.environ.get("SystemRoot") or os.environ.get("SYSTEMROOT") or r"C:\Windows"
    candidates = [os.path.join(system_root, "System32", "OpenSSH", "ssh.exe"), shutil.which("ssh")]
    for candidate in dict.fromkeys(c for c in candidates if c):
        if pathlib.Path(candidate).is_file() and _is_win32_openssh(candidate, drive_root, shutdown_begun):
            return candidate
    return None


def parse_config_forwards(dump: str) -> list[str]:
    """Forward lines of an ``ssh -G`` dump (``localforward``/``remoteforward``/``dynamicforward``)."""
    return [line.strip() for line in (dump or "").splitlines()
            if line.strip().split(" ", 1)[0].lower() in _CONFIG_FORWARD_KEYS]


def audit_windows_ssh_stderr_forwards(stderr: str, *, local_port: int, remote_return_sock: str) -> str:
    """The first ``-v`` forward line other than our two, or ``""`` (config forwards that ``ssh -G`` missed)."""
    for line in (stderr or "").splitlines():
        text = line.strip()
        if "local connections to " in text.lower():
            if f"127.0.0.1:{local_port} forwarded" not in text:
                return text
        elif "remote connections from " in text.lower():
            if remote_return_sock not in text:
                return text
    return ""


def classify_windows_ssh_failure(stderr: str, *, returncode: Optional[int] = None, was_up: bool = False,
                                 stage: str = "master") -> PeerSshFailure:
    """Win32 OpenSSH wording first, then the shared classification."""
    low = (stderr or "").lower()
    if any(marker in low for marker in _REMOTE_WINDOWS_MARKERS):
        return PeerSshFailure(REASON_REMOTE_IS_WINDOWS, "", _exec._compact_stderr_detail(stderr), returncode,
                              utc_now_iso())
    if "error connecting to agent" in low or "communication with agent failed" in low:
        return PeerSshFailure(_exec.REASON_AUTH_REQUIRED, "agent_unavailable", _exec._compact_stderr_detail(stderr),
                              returncode, utc_now_iso())
    return classify_ssh_failure(stderr, returncode=returncode, was_up=was_up, stage=stage)


def active_windows_ssh_owners() -> list[tuple[int, str]]:
    """``(pid, birth)`` of every live ``ssh.exe`` this installation owns (holders and helpers)."""
    from ouroboros.peer_ssh import active_peer_ssh_pids

    birth = _platform().process_start_time
    return [(pid, born) for pid in active_peer_ssh_pids() if (born := birth(pid))]


def door_client_verifier(door_port: int) -> Callable[[int], Tuple[bool, str]]:
    """The door's inbound attribution check: the client end must belong to one of our live ``ssh.exe``."""
    tcp = _platform().windows_tcp_owner

    def verify(client_port: int) -> Tuple[bool, str]:
        return tcp.verify_windows_inbound_tcp_client(client_port=int(client_port), door_port=int(door_port),
                                                     allowed_owners=active_windows_ssh_owners)

    return verify


def _free_loopback_port(exclude: Iterable[int]) -> int:
    banned = {int(p) for p in exclude if p}
    for _ in range(16):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        if port not in banned:
            return port
    raise OSError("no free loopback port")


def probe_windows_channel(endpoint: peer_win_endpoint.WindowsChannelEndpoint, timeout_sec: float) -> Tuple[bool, str]:
    """``HEAD /`` over the verified ``-L`` end: proves the peer's letters door answers through this ``ssh.exe``."""
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    try:
        with socket.create_connection(("127.0.0.1", endpoint.port), timeout=max(0.1, timeout_sec)) as sock:
            peer_win_endpoint.verify_endpoint_socket(endpoint, sock)
            sock.sendall(b"HEAD / HTTP/1.1\r\nHost: peer\r\nConnection: close\r\n\r\n")
            buf = b""
            while len(buf) < 7 and (remaining := deadline - time.monotonic()) > 0:
                sock.settimeout(remaining)
                chunk = sock.recv(64)
                if not chunk:
                    break
                buf += chunk
    except (OSError, Exception) as exc:  # noqa: BLE001 - httpcore.ConnectError and socket errors alike
        return False, f"{type(exc).__name__}: {exc}"
    if buf.startswith(b"HTTP/1."):
        return True, ""
    return False, ("remote peer door closed connection without HTTP response" if not buf
                   else f"unexpected probe response: {buf[:24]!r}")


class WindowsPeerSshHolder(PeerSshHolder):
    """``PeerSshHolder`` for a Windows opener: same supervision, Win32 transport and endpoint."""

    WINDOWS_CAPABLE = True

    def __init__(self, *args: Any, door_port: Callable[[], int] | None = None,
                 main_port: Callable[[], Optional[int]] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._door_port_fn = door_port or self._registered_door_port
        self._main_port_fn = main_port or self._published_main_port
        self._endpoint: Optional[peer_win_endpoint.WindowsChannelEndpoint] = None
        self._ssh_bin: Optional[str] = None

    def _registered_door_port(self) -> int:
        from ouroboros import peer_channel

        return int(peer_channel.door_status(self._drive_root).get("port") or 0)

    def _published_main_port(self) -> Optional[int]:
        from ouroboros.peer_door import main_server_port

        return main_server_port(self._drive_root)

    def _validate_configuration(self) -> Optional[PeerSshFailure]:
        from ouroboros.peer_links import PeerLinkError

        try:
            self._link16 = derive_link16(self._raw_link_id)
            validate_ssh_alias(self._raw_alias)
            self._remote_door_dir = validate_remote_door_dir(self._raw_remote_door_dir)
        except ValueError as exc:
            return PeerSshFailure(REASON_INVALID_CONFIG, "invalid_parameter", str(exc), occurred_at=utc_now_iso())
        if not callable(self._next_session_fn):
            return PeerSshFailure(REASON_INVALID_CONFIG, "invalid_session", "next_session must be callable",
                                  occurred_at=utc_now_iso())
        try:
            self._local_dir = peer_win_endpoint.ensure_descriptor_dir(self._drive_root)
        except PeerLinkError as exc:
            return PeerSshFailure(REASON_INVALID_CONFIG, "unsafe_local_dir", str(exc), occurred_at=utc_now_iso())
        self._control_socket = None
        return check_socket_path_lengths(local_dir=self._local_dir, remote_door_dir=self._remote_door_dir,
                                         link16=self._link16, session="0" * 12, control_socket=None)

    def run_command(self, command: Sequence[str] | str, *, timeout_sec: float = 30.0) -> PeerSshCommandResult:
        """No ControlMaster to multiplex on Windows: callers fall back to a one-shot contained ``ssh.exe``."""
        return PeerSshCommandResult(255, "", "SSH commands run one-shot on Windows", False, REASON_SESSION_NOT_UP)

    def _resolve_ssh_executable(self) -> Optional[str]:
        self._ssh_bin = resolve_windows_ssh(self._drive_root, explicit=self._ssh_executable,
                                            shutdown_begun=self._helper_stopping)
        return self._ssh_bin

    def _spawn_kwargs(self) -> dict[str, Any]:
        return windows_suspended_spawn_kwargs()

    def _contain_spawned(self, proc: subprocess.Popen) -> None:
        contain_suspended_ssh(proc, self._should_exit)

    def _cleanup_local_sockets(self) -> None:
        if self._endpoint is not None:
            peer_win_endpoint.remove_descriptor(self._drive_root, self._raw_link_id,
                                                generation=self._endpoint.generation)
            self._endpoint = None

    def _run_probe(self, _local_end: pathlib.Path) -> Tuple[bool, str]:
        endpoint = self._endpoint
        if endpoint is None or peer_win_endpoint.live_endpoint(self._drive_root, self._raw_link_id) != endpoint:
            return False, "the channel descriptor no longer names this SSH process"
        return probe_windows_channel(endpoint, self._probe_timeout_sec)

    def _fail(self, reason: str, subreason: str = "", detail: str = "") -> Tuple[None, None, None, None, PeerSshFailure]:
        return None, None, None, None, PeerSshFailure(reason, subreason, detail, occurred_at=utc_now_iso())

    def _config_forwards_failure(self, ssh_bin: str) -> Optional[PeerSshFailure]:
        done = _run_helper(build_ssh_config_dump_argv(ssh_bin, alias=self._raw_alias), self._drive_root,
                           self._check_timeout_sec, owner=self, shutdown_begun=self._helper_stopping)
        if not done.ok:
            return PeerSshFailure(done.reason or REASON_INVALID_CONFIG, "ssh_config_unreadable",
                                  _exec._compact_stderr_detail(done.stderr), done.returncode, utc_now_iso())
        if forwards := parse_config_forwards(done.stdout):
            return PeerSshFailure(REASON_SSH_CONFIG_FORWARDS, "config", "; ".join(forwards)[:400],
                                  occurred_at=utc_now_iso())
        return None

    def _establish_rise(self) -> Tuple[Any, Any, Any, Any, Optional[PeerSshFailure]]:
        ssh_bin = self._resolve_ssh_executable()
        if not ssh_bin:
            return self._fail(REASON_SSH_NOT_FOUND, "", "Windows OpenSSH Client (ssh.exe) was not found")
        if (previous := self._current_proc) is not None and not self._teardown_master(previous, graceful=False):
            return None, None, None, None, _unsettled_master()
        if _settle_prior_generation_masters(self._drive_root, link16=self._link16):
            return None, None, None, None, _unsettled_master()
        peer_win_endpoint.sweep_dead_descriptors(self._drive_root, link16=self._link16)
        if failure := self._config_forwards_failure(ssh_bin):
            return None, None, None, None, failure
        door_port, main_port = int(self._door_port_fn() or 0), self._main_port_fn()
        if not door_port or door_port == main_port:
            return self._fail(REASON_SESSION_CLOSED, "door_not_ready", "the letters door of this installation is not running")
        failure: Optional[PeerSshFailure] = None
        for _ in range(_PORT_ATTEMPTS):
            try:
                session = validate_session12(self._next_session_fn(), previous=self._last_issued_session)
            except Exception as exc:  # noqa: BLE001 - a typed session refusal from the allocator
                return self._fail(REASON_INVALID_CONFIG, getattr(exc, "code", "invalid_session"), str(exc))
            self._last_issued_session, self._reusable_session = session, ""  # never reuse a Windows session
            rise = self._rise_once(ssh_bin, session, door_port, main_port)
            failure = rise[4]
            if failure is None or failure.subreason != "local_port_taken":
                return rise
        return None, None, None, None, failure

    def _rise_once(self, ssh_bin: str, session: str, door_port: int,
                   main_port: Optional[int]) -> Tuple[Any, Any, Any, Any, Optional[PeerSshFailure]]:
        try:
            local_port = _free_loopback_port((door_port, main_port))
        except OSError as exc:
            return self._fail(REASON_SESSION_CLOSED, "local_port_taken", str(exc))
        remote_end = f"{self._remote_door_dir}/r-{self._link16}-{session}.sock"
        remote_door = f"{self._remote_door_dir}/door.sock"
        argv = build_windows_tunnel_argv(
            ssh_bin, alias=self._raw_alias, local_port=local_port, remote_door_sock=remote_door,
            remote_return_sock=remote_end, local_door_port=door_port,
            allow_identity_agent=self._allow_identity_agent, connect_timeout_sec=self._connect_timeout_sec,
            server_alive_interval_sec=self._server_alive_interval_sec,
            server_alive_count_max=self._server_alive_count_max,
        )
        self._master_retiring = False
        try:
            proc = self._spawn_master(argv, _exec._build_ssh_env(self._drive_root))
        except FileNotFoundError:
            return self._fail(REASON_SSH_NOT_FOUND, "", "Windows OpenSSH Client (ssh.exe) was not found")
        except Exception as exc:  # noqa: BLE001 - custody wraps a containment refusal in RuntimeError
            if isinstance(exc, WindowsSshContainmentError) or isinstance(exc.__cause__, WindowsSshContainmentError):
                return self._fail(REASON_SSH_CONTAINMENT_FAILED, "", str(exc))
            return self._fail(REASON_SESSION_CLOSED, "spawn_failed", str(exc))
        snapshot, reader = self._start_stderr_drain(proc)
        failure = self._await_tunnel(proc, snapshot, reader, local_port=local_port, remote_end=remote_end)
        if failure is not None:
            self._teardown_master(proc, graceful=False)
            return None, None, None, None, failure
        endpoint = peer_win_endpoint.WindowsChannelEndpoint(
            self._raw_link_id, session, session, local_port, proc.pid,
            str(_platform().process_start_time(proc.pid) or ""),
        )
        probe_ok, probe_err = (probe_windows_channel(endpoint, self._probe_timeout_sec) if endpoint.ssh_birth
                               else (False, "the SSH process identity is unreadable"))
        if not probe_ok or proc.poll() is not None:
            reader.join(timeout=0.1)
            rc = proc.poll()
            self._teardown_master(proc, graceful=False)
            return None, None, None, None, classify_windows_ssh_failure(
                f"{probe_err}\n{snapshot()}".strip(), returncode=rc if rc is not None else 255, was_up=False,
                stage="master" if rc is not None else "probe")
        # Like the POSIX order: the reverse socket only counts once the peer's letters door answered.
        if failure := self._await_reverse(proc, snapshot):
            self._teardown_master(proc, graceful=False)
            return None, None, None, None, failure
        self._endpoint = endpoint  # before publishing: a partial publish is still removed by its generation
        try:
            peer_win_endpoint.write_descriptor(self._drive_root, endpoint)
        except Exception as exc:  # noqa: BLE001 - PeerLinkError or OSError while publishing
            self._teardown_master(proc, graceful=False)
            return self._fail(REASON_INVALID_CONFIG, "descriptor_unwritable", str(exc))
        session_obj = PeerSshSession(self._raw_link_id, self._link16, session, self._raw_alias, endpoint.name,
                                     remote_end, f"127.0.0.1:{door_port}", remote_door, "", proc.pid, utc_now_iso())
        return session_obj, proc, snapshot, reader, None

    def _await_tunnel(self, proc: subprocess.Popen, snapshot: Callable[[], str], reader: threading.Thread, *,
                      local_port: int, remote_end: str) -> Optional[PeerSshFailure]:
        """Wait until ``127.0.0.1:local_port`` is listened on by exactly this ``ssh.exe``; audit its forwards."""
        tcp = _platform().windows_tcp_owner
        deadline = time.monotonic() + self._connect_timeout_sec + self._forward_timeout_sec
        while time.monotonic() < deadline:
            if self._should_exit():
                return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", occurred_at=utc_now_iso())
            if (rc := proc.poll()) is not None:
                reader.join(timeout=0.5)
                return classify_windows_ssh_failure(snapshot(), returncode=rc, was_up=False, stage="master")
            text = snapshot()
            if stray := audit_windows_ssh_stderr_forwards(text, local_port=local_port, remote_return_sock=remote_end):
                return PeerSshFailure(REASON_SSH_CONFIG_FORWARDS, "verbose_audit", stray[:400], occurred_at=utc_now_iso())
            if any(marker in text.lower() for marker in _LOCAL_PORT_TAKEN):
                return PeerSshFailure(REASON_SESSION_CLOSED, "local_port_taken",
                                      _exec._compact_stderr_detail(text), occurred_at=utc_now_iso())
            try:
                owners = tcp.loopback_listener_owners(local_port)
            except OSError:
                owners = set()
            if owners == {proc.pid}:
                return None
            if owners - {proc.pid}:
                return PeerSshFailure(REASON_SESSION_CLOSED, "local_port_taken",
                                      f"port {local_port} is also held by {sorted(owners - {proc.pid})}",
                                      occurred_at=utc_now_iso())
            self._stop_event.wait(0.05)
        return classify_windows_ssh_failure(snapshot(), returncode=proc.poll(), was_up=False, stage="startup_timeout")

    def _await_reverse(self, proc: subprocess.Popen, snapshot: Callable[[], str]) -> Optional[PeerSshFailure]:
        """The ``-R`` reply (``ExitOnForwardFailure=no`` keeps ssh alive to report it)."""
        deadline = time.monotonic() + self._forward_timeout_sec
        while time.monotonic() < deadline and not self._should_exit():
            low = snapshot().lower()
            if any(marker in low for marker in _R_FAILURE):
                return classify_windows_ssh_failure(snapshot(), returncode=proc.poll(), was_up=False, stage="forward")
            if _R_SUCCESS in low:
                return None
            if proc.poll() is not None:
                return classify_windows_ssh_failure(snapshot(), returncode=proc.poll(), was_up=False, stage="master")
            self._stop_event.wait(0.05)
        if self._should_exit():
            return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", occurred_at=utc_now_iso())
        return PeerSshFailure(REASON_SESSION_HUNG, "forward_timeout", "the reverse letter forward was not confirmed",
                              occurred_at=utc_now_iso())

