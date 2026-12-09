"""OpenSSH path validation, failure classification, and bounded I/O for peer holders."""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import pathlib
import posixpath
import re
import selectors
import shlex
import shutil
import socket
import stat
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ouroboros.peer_ssh_argv import (
    build_control_argv,
    build_forward_argv,
    build_oneshot_command_argv,
    validate_ssh_alias,
)
from ouroboros.platform_layer import (
    IS_WINDOWS,
    kill_process_group_id,
    observe_child_exit,
    process_group_id,
    terminate_process_group_id,
)
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

# macOS OpenSSH checks both -L and -R Unix socket paths against 104-byte sun_path (103 + NUL).
MAX_UNIX_SOCKET_PATH_BYTES = 103
CONTROL_SOCKET_TEMP_SUFFIX_BYTES = 17  # ControlMaster binds "<ControlPath>.<16-char-mktemp>" first

STATE_STOPPED, STATE_STARTING, STATE_UP, STATE_WAITING_OWNER, STATE_FAILED = (
    "stopped",
    "starting",
    "up",
    "waiting_owner",
    "failed",
)
REASON_PLATFORM_UNSUPPORTED, REASON_SSH_NOT_FOUND, REASON_AUTH_REQUIRED = (
    "platform_unsupported",
    "ssh_not_found",
    "auth_required",
)
REASON_HOST_KEY_FAILED, REASON_FORWARDING_REFUSED, REASON_REMOTE_DOOR_UNREACHABLE = (
    "host_key_failed",
    "forwarding_refused",
    "remote_door_unreachable",
)
REASON_HOST_UNREACHABLE, REASON_SESSION_CLOSED, REASON_SESSION_HUNG = (
    "host_unreachable",
    "session_closed",
    "session_hung",
)
REASON_SOCKET_PATH_TOO_LONG, REASON_INVALID_CONFIG, REASON_SESSION_NOT_UP, REASON_COMMAND_TIMEOUT = (
    "socket_path_too_long",
    "invalid_config",
    "session_not_up",
    "command_timeout",
)
REASON_SSH_CONFIG_FORWARDS, REASON_SSH_CONTAINMENT_FAILED, REASON_PEER_CERT_MISMATCH, REASON_SSH_TOO_OLD = (
    "ssh_config_forwards", "ssh_containment_failed", "peer_cert_mismatch", "ssh_too_old")
REASON_PEER_DOOR_UNSHAREABLE = "peer_door_unshareable"  # Windows: the provider will not lend ssh.exe the door listener

_SESSION12_RE = re.compile(r"^[0-9a-f]{12}$")
_LINK_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")
_STDERR_BUFFER_MAX_BYTES = 32768
_DETAIL_MAX_CHARS = 400
_SSH_ENV_ALLOW = frozenset(
    (
        "HOME",
        "USER",
        "LOGNAME",
        "PATH",
        "SSH_AUTH_SOCK",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TZ",
        "KRB5CCNAME",
    )
)


@dataclass(frozen=True)
class PeerSshSession:
    """Active SSH tunnel endpoints and process metadata for one session rise."""

    link_id: str
    link16: str
    session: str
    alias: str
    local_end: str
    remote_end: str
    local_door: str
    remote_door: str
    control_socket: str
    master_pid: int
    up_since: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PeerSshFailure:
    """Typed classification of an SSH startup, forwarding or runtime failure."""

    reason: str
    subreason: str = ""
    detail: str = ""
    returncode: Optional[int] = None
    occurred_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PeerSshStatus:
    """UI-ready state snapshot of a ``PeerSshHolder``."""

    state: str
    since: str
    reason: str = ""
    subreason: str = ""
    detail: str = ""
    session: str = ""
    master_pid: Optional[int] = None
    local_end: str = ""
    remote_end: str = ""
    consecutive_failures: int = 0
    next_retry_at: Optional[str] = None
    remote_code_check: str = ""  # empty until a peer observation, never implies confirmation
    last_check: str = ""  # "" healthy or unobserved; "failed": latest authenticated check was unreadable

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PeerSshCommandResult:
    """Outcome of a single bounded remote command executed over SSH."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    reason: str = ""
    overflow: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.reason and not self.overflow

    def __iter__(self) -> Iterator[Any]:
        return iter((self.returncode, self.stdout, self.stderr))

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "ok": self.ok}


def derive_link16(link_id: str) -> str:
    """Return the 16-hex SHA-256 prefix of a validated ``link_id``."""
    if not isinstance(link_id, str) or not _LINK_ID_RE.fullmatch(link_id):
        raise ValueError("link_id must be 1..128 ASCII identifier characters")
    return hashlib.sha256(link_id.encode("utf-8")).hexdigest()[:16]


def validate_session12(session: str, *, previous: str = "") -> str:
    """Validate a 12-lowercase-hex session token and optional strict monotonicity."""
    if not isinstance(session, str) or not _SESSION12_RE.fullmatch(session):
        raise ValueError("session must be exactly 12 lowercase hex characters")
    if previous and int(session, 16) <= int(previous, 16):
        raise ValueError(f"session {session} must be strictly greater than {previous}")
    return session


def validate_remote_door_dir(remote_door_dir: str) -> str:
    """Validate the remote POSIX directory path holding ``door.sock``."""
    if not isinstance(remote_door_dir, str) or not remote_door_dir.startswith("/"):
        raise ValueError("remote_door_dir must be an absolute POSIX path")
    trimmed = remote_door_dir.rstrip("/")
    if (
        not trimmed
        or trimmed.startswith("//")
        or posixpath.normpath(trimmed) != trimmed
        or any((ch.isspace() and ch != " ") or ord(ch) < 32 or ord(ch) == 127 or ch in ":%$\"#\\" for ch in trimmed)
    ):
        raise ValueError("remote_door_dir contains unsupported characters")
    return trimmed


def select_control_socket_path(local_dir: pathlib.Path, link16: str) -> pathlib.Path:
    """The full link tag fits wherever the longest derived door socket fits."""
    return local_dir / f"c-{link16}"


def check_socket_path_lengths(
    *, local_dir: pathlib.Path, remote_door_dir: str, link16: str, session: str,
    control_socket: Optional[pathlib.Path],
) -> Optional[PeerSshFailure]:
    """Verify every Unix socket path fits OpenSSH's 103-byte macOS limit before spawn.

    Without ``control_socket`` (a Windows opener: loopback TCP locally) only the remote paths are checked."""
    local = control_socket is not None
    for label, raw in ((("local_dir", str(local_dir)),) if local else ()) + (("remote_door_dir", remote_door_dir),):
        if any(bad in raw for bad in (":", "\x00", "\n", "\r")):
            return PeerSshFailure(
                REASON_INVALID_CONFIG, "invalid_socket_dir", f"invalid {label}", occurred_at=utc_now_iso()
            )
    local_end, local_door = str(local_dir / f"l-{link16}.sock"), str(local_dir / "door.sock")
    remote_end, remote_door = f"{remote_door_dir}/r-{link16}-{session}.sock", f"{remote_door_dir}/door.sock"
    ctl_str = str(control_socket)
    for label, byte_len, path_text in ((
        ("local_end", len(os.fsencode(local_end)), local_end),
        ("local_door", len(os.fsencode(local_door)), local_door),
        ("control_socket_temp", len(os.fsencode(ctl_str)) + CONTROL_SOCKET_TEMP_SUFFIX_BYTES, ctl_str),
    ) if local else ()) + (
        ("remote_end", len(remote_end.encode("utf-8")), remote_end),
        ("remote_door", len(remote_door.encode("utf-8")), remote_door),
    ):
        if byte_len > MAX_UNIX_SOCKET_PATH_BYTES:
            return PeerSshFailure(
                REASON_SOCKET_PATH_TOO_LONG,
                label,
                f"{label} exceeds {MAX_UNIX_SOCKET_PATH_BYTES} bytes ({byte_len}B): {path_text}",
                occurred_at=utc_now_iso(),
            )
    return None


_SSHD_DISABLED = ("disabled streamlocal forwarding", "disabled port forwarding")  # sshd's words, sent only at debug1


def _compact_stderr_detail(stderr: str) -> str:
    lines = [line.strip() for line in (stderr or "").splitlines() if line.strip()]
    important = [ln for ln in lines if not ln.startswith("debug1:") or any(w in ln.lower() for w in _SSHD_DISABLED)]
    return " | ".join((important or lines)[-6:])[:_DETAIL_MAX_CHARS]


def _failing_phase(stderr: str) -> Tuple[str, str]:
    """``(cause, sign-in cause)``, lowercase: ``-v`` debug lines narrate the attempt (sshd's offered sign-in methods
    too) except sshd's refusal to forward, sent only so; sign-in words count after the last sign-in (a hop's first)."""
    lines = [ln.strip().lower() for ln in stderr.splitlines()]
    signed = ("authenticated to ", "debug1: authentication succeeded (")  # 7.7 reports the sign-in at debug1
    last = max((i for i, ln in enumerate(lines) if ln.startswith(signed)), default=-1)
    kept = [(i, ln) for i, ln in enumerate(lines) if not ln.startswith(("debug1:", "debug2:", "debug3:"))
            or "streamlocal forwarding" in ln or "disabled port forwarding" in ln]
    return "\n".join(ln for _, ln in kept), "\n".join(ln for i, ln in kept if i > last)


def classify_ssh_failure(
    stderr: str, *, returncode: Optional[int] = None, was_up: bool = False, stage: str = "master"
) -> PeerSshFailure:
    """Classify OpenSSH stderr into a canonical owner-facing failure reason, read from :func:`_failing_phase`."""
    now, raw = utc_now_iso(), stderr or ""
    (low, auth), detail = _failing_phase(raw), _compact_stderr_detail(raw)
    if (
        "remote host identification has changed" in low
        or ("host key for " in low and "has changed" in low)
        or "offending " in low
    ):
        return PeerSshFailure(REASON_HOST_KEY_FAILED, "changed", detail, returncode, now)
    if "host key verification failed" in low or ("host key is known for" in low and "no " in low):
        return PeerSshFailure(REASON_HOST_KEY_FAILED, "unknown", detail, returncode, now)
    if any(
        tok in low
        for tok in (
            "server has disabled streamlocal forwarding",
            "server has disabled port forwarding",
            "streamlocal forwarding is disabled",
            "administratively prohibited",
        )
    ):
        return PeerSshFailure(REASON_FORWARDING_REFUSED, "disabled", detail, returncode, now)
    if any(
        tok in low
        for tok in (
            "remote port forwarding failed",
            "forwarding request failed",
            "forwarding port failed",
            "could not request local forwarding",
            "cannot bind to path",
            "address already in use",
            "bad local forwarding specification",
            "bad remote forwarding specification",
        )
    ):
        sub = "return_port_refused" if "failed for listen port 0" in low else "path_occupied"  # v3: sshd picks the port
        return PeerSshFailure(REASON_FORWARDING_REFUSED, sub, detail, returncode, now)
    if any(tok in auth for tok in ("permission denied (", "authentication failed", "enter passphrase",
                                   "passphrase for key", "verification code", "keyboard-interactive",
                                   "too many authentication failures")):  # sshd's MaxAuthTries: the same keys fail
        sub = ("password_or_code" if any(k in auth for k in ("password", "keyboard-interactive", "code"))
               else "publickey")
        return PeerSshFailure(REASON_AUTH_REQUIRED, sub, detail, returncode, now)
    # A successful mux/forward only establishes the path to the remote SSH server.
    if stage == "probe":
        sub = ("peer_cert_mismatch" if "peercertmismatch" in low else  # v3: the type name a failed pin leaves
               "open_failed" if "open failed" in low else "probe_failed")
        return PeerSshFailure(REASON_REMOTE_DOOR_UNREACHABLE, sub, detail, returncode, now)
    if was_up and ("not responding" in low or stage == "check"):
        return PeerSshFailure(REASON_SESSION_HUNG, "keepalive_timeout", detail, returncode, now)
    if any(
        tok in low
        for tok in (
            "could not resolve hostname",
            "name or service not known",
            "nodename nor servname provided",
            "temporary failure in name resolution",
        )
    ):
        return PeerSshFailure(REASON_HOST_UNREACHABLE, "dns", detail, returncode, now)
    if "connection refused" in low:
        return PeerSshFailure(REASON_HOST_UNREACHABLE, "refused", detail, returncode, now)
    if any(tok in low for tok in ("connection timed out", "operation timed out", "connect timeout")):
        return PeerSshFailure(REASON_HOST_UNREACHABLE, "timeout", detail, returncode, now)
    if any(
        tok in low
        for tok in (
            "no route to host",
            "network is unreachable",
            "connection reset by peer",
            "kex_exchange_identification",
            "banner exchange",
        )
    ):
        return PeerSshFailure(REASON_HOST_UNREACHABLE, "network", detail, returncode, now)
    if stage == "forward":
        return PeerSshFailure(REASON_FORWARDING_REFUSED, "path_occupied", detail, returncode, now)
    if not was_up and stage == "startup_timeout":
        return PeerSshFailure(
            REASON_HOST_UNREACHABLE, "timeout", detail or "SSH master startup timed out", returncode, now
        )
    return PeerSshFailure(REASON_SESSION_CLOSED, "", detail or "SSH session closed", returncode, now)


def _format_remote_command(command: Sequence[str] | str) -> str:
    if isinstance(command, str):
        text = command.strip()
        if not text or "\x00" in text:
            raise ValueError("remote command must be a non-empty string without NUL bytes")
        return text
    if (
        not isinstance(command, Sequence)
        or not command
        or any(not isinstance(x, str) or not x or "\x00" in x for x in command)
    ):
        raise ValueError("remote command sequence must contain non-empty strings without NUL bytes")
    return shlex.join(list(command))


def _prepare_owned_local_dir(local_dir: pathlib.Path) -> Optional[PeerSshFailure]:
    try:
        if not local_dir.exists() and not local_dir.is_symlink():
            local_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        st = os.lstat(local_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return PeerSshFailure(
                REASON_INVALID_CONFIG,
                "unsafe_local_dir",
                f"local_dir must be a real directory: {local_dir}",
                occurred_at=utc_now_iso(),
            )
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return PeerSshFailure(
                REASON_INVALID_CONFIG,
                "unsafe_local_dir",
                f"local_dir uid {st.st_uid} != {os.getuid()}",
                occurred_at=utc_now_iso(),
            )
        if (st.st_mode & 0o777) != 0o700:
            os.chmod(local_dir, 0o700)
            if (os.lstat(local_dir).st_mode & 0o777) != 0o700:
                return PeerSshFailure(
                    REASON_INVALID_CONFIG,
                    "unsafe_local_dir",
                    "local_dir must have mode 0700",
                    occurred_at=utc_now_iso(),
                )
    except OSError as exc:
        return PeerSshFailure(REASON_INVALID_CONFIG, "unsafe_local_dir", str(exc), occurred_at=utc_now_iso())
    return None


def _is_owned_unix_socket(path: pathlib.Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (
        not stat.S_ISLNK(st.st_mode)
        and stat.S_ISSOCK(st.st_mode)
        and (not hasattr(os, "getuid") or st.st_uid == os.getuid())
    )


def _safe_unlink(path: pathlib.Path) -> None:
    try:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        log.debug("Failed to unlink stale socket %s", path, exc_info=True)


def stale_control_path(path: pathlib.Path) -> bool:
    """Only absent or refusing private sockets are reusable after ledger settlement."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not _is_owned_unix_socket(path):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.1)
            return sock.connect_ex(str(path)) in {errno.ENOENT, errno.ECONNREFUSED}
    except OSError:
        return False


def _quiet_wait(proc: subprocess.Popen, timeout_sec: float) -> None:
    deadline = time.monotonic() + max(0.0, timeout_sec)
    while proc.poll() is None and (remaining := deadline - time.monotonic()) > 0:
        time.sleep(min(0.02, remaining))


def _default_uds_probe(local_end: pathlib.Path, timeout_sec: float) -> Tuple[bool, str]:
    if not _is_owned_unix_socket(local_end):
        return False, f"local end is not an owned Unix socket: {local_end}"
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(max(0.1, deadline - time.monotonic()))
            sock.connect(str(local_end))
            sock.sendall(b"HEAD / HTTP/1.1\r\nHost: peer\r\nConnection: close\r\n\r\n")
            buf = b""
            while len(buf) < 7 and (rem := deadline - time.monotonic()) > 0:
                sock.settimeout(rem)
                chunk = sock.recv(64)
                if not chunk:
                    break
                buf += chunk
            if len(buf) < 7 and deadline - time.monotonic() <= 0:
                return False, f"probe timed out after {timeout_sec}s"
    except (socket.timeout, TimeoutError):
        return False, f"probe timed out after {timeout_sec}s"
    return (
        (True, "")
        if buf.startswith(b"HTTP/1.")
        else (
            False,
            "remote peer door closed connection without HTTP response"
            if not buf
            else f"unexpected probe response: {buf[:24]!r}",
        )
    )


def _win() -> Any:
    from ouroboros import peer_win_ssh  # the Windows twins (that module imports this one)

    return peer_win_ssh


def _build_ssh_env(drive_root: pathlib.Path) -> Dict[str, str]:
    from ouroboros.process_scope import SCOPE_VALUE, installation_marker, shed_scopes

    if IS_WINDOWS:
        return _win().build_windows_ssh_env(drive_root)

    in_pytest = "OUROBOROS_PYTEST_ACTIVE" in os.environ or "PYTEST_CURRENT_TEST" in os.environ
    base = {
        k: v
        for k, v in os.environ.items()
        if k in _SSH_ENV_ALLOW
        or (in_pytest and (k.startswith("FAKE_") or k in ("PYTHONPATH", "OUROBOROS_PYTEST_ACTIVE")))
    }
    env = shed_scopes(base)
    if marker := installation_marker(drive_root):
        env[marker] = SCOPE_VALUE
    env["SSH_ASKPASS_REQUIRE"], env["DISPLAY"] = "never", ""
    return env


# Limits count raw bytes from the remote process, before UTF-8 decoding.
_STDOUT_MAX_BYTES = 1024 * 1024
_STDERR_MAX_BYTES = 64 * 1024
_PIPE_CHUNK_BYTES = 16 * 1024


def _append_tail(tail: bytearray, chunk: bytes, limit: int) -> None:
    tail.extend(chunk)
    del tail[: max(0, len(tail) - limit)]


def _read_bounded_command_output(
    proc: subprocess.Popen,
    argv: Sequence[str],
    timeout_sec: float,
    *,
    stopping: Callable[[], bool],
) -> PeerSshCommandResult:
    """Drain both pipes while the bounded command still belongs to a running channel."""
    if IS_WINDOWS:
        return _win().read_bounded_windows_output(proc, argv, timeout_sec, stopping=stopping,
                                                  stdout_max=_STDOUT_MAX_BYTES, stderr_max=_STDERR_MAX_BYTES)
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    out, err = bytearray(), bytearray()
    err_bytes = 0
    outcome = 255
    overflow = False
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ, "stdout")
            selector.register(proc.stderr, selectors.EVENT_READ, "stderr")
            while selector.get_map() and not overflow:
                if stopping():
                    return PeerSshCommandResult(255, "", "SSH command stopped", reason=REASON_SESSION_CLOSED)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout_sec)
                for key, _ in selector.select(min(remaining, 0.1)):
                    chunk = os.read(key.fd, _PIPE_CHUNK_BYTES)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    if key.data == "stdout":
                        room = _STDOUT_MAX_BYTES - len(out)
                        out.extend(chunk[:room])
                        overflow = overflow or len(chunk) > room
                    else:
                        err_bytes += len(chunk)
                        _append_tail(err, chunk, _STDERR_MAX_BYTES)
                        overflow = overflow or err_bytes > _STDERR_MAX_BYTES
            if not overflow:
                _quiet_wait(proc, deadline - time.monotonic())
                outcome = proc.poll()
                if outcome is None:
                    raise subprocess.TimeoutExpired(argv, timeout_sec)
    except subprocess.TimeoutExpired:
        return PeerSshCommandResult(
            255,
            out.decode("utf-8", "replace"),
            err.decode("utf-8", "replace") or "SSH command timed out",
            timed_out=True,
            reason=REASON_COMMAND_TIMEOUT,
        )
    return PeerSshCommandResult(
        outcome, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), overflow=overflow
    )


# Immutable snapshots let Panic inspect handles without waiting for writers.
CUSTODY_PURPOSE_PREFIX = "peer_ssh:"
_SUBPROCS_LOCK = threading.Lock()
_ACTIVE_SUBPROCS: frozenset[subprocess.Popen] = frozenset()


def active_helpers() -> frozenset[subprocess.Popen]:
    return _ACTIVE_SUBPROCS


def request_owned_ssh_stop(proc: subprocess.Popen, *, graceful: bool = False) -> dict[str, Any]:
    """Hold Popen's reap lock across non-reaping observation and group signal.

    SSH callers poll rather than hold the lock across a blocking wait. If a
    concurrent poll owns it, do not wait on the Panic path or signal a number
    without its witness; leave settlement to the holder and durable stop.
    """
    if IS_WINDOWS:  # Job-contained children: TerminateJobObject, no waitpid/process-group witness
        return _win().request_windows_ssh_stop(proc)
    row = {"pid": proc.pid, "requested": False}
    if proc.returncode is not None:
        return {**row, "exited": True}
    lock = getattr(proc, "_waitpid_lock", None)
    if lock is None or not lock.acquire(blocking=False):
        return {**row, "error": "SSH child stop unconfirmed: waitable identity not held"}
    try:
        if proc.returncode is not None or observe_child_exit(proc.pid, os.WNOHANG)[0] == proc.pid:
            return {**row, "exited": True}
        if proc.pid <= 0 or process_group_id(proc.pid) != proc.pid:
            return {**row, "error": "SSH child no longer owns a verified process group"}
        request_signal = terminate_process_group_id if graceful else kill_process_group_id
        if not request_signal(proc.pid):
            return {**row, "error": "SSH child stop unconfirmed: process group signal failed"}
        return {**row, "requested": True}
    except OSError as exc:
        return {**row, "error": f"SSH child stop unconfirmed: {type(exc).__name__}"}
    finally:
        lock.release()


def panic_child(proc: subprocess.Popen, *, request_only: bool, timeout_sec: float = 0.5) -> dict[str, Any]:
    row = request_owned_ssh_stop(proc)
    if not request_only and not row.get("exited"):
        _quiet_wait(proc, timeout_sec)
        row["exited"] = proc.poll() is not None
    return row


def stop_helpers(helpers: frozenset[subprocess.Popen], deadline: float) -> None:
    for proc in helpers:
        request_owned_ssh_stop(proc)
    for proc in helpers:
        _quiet_wait(proc, min(0.5, deadline - time.monotonic()))


def panic_helpers(helpers: frozenset[subprocess.Popen], *, request_only: bool) -> List[Dict[str, Any]]:
    return [panic_child(proc, request_only=request_only) for proc in helpers]


def unsupported_command() -> PeerSshCommandResult:
    return PeerSshCommandResult(255, "", "SSH channel is not supported on Windows", reason=REASON_PLATFORM_UNSUPPORTED)


def retire_custody_row(drive_root: pathlib.Path, proc: subprocess.Popen) -> None:
    row = getattr(proc, "_ouroboros_custody", None)
    if IS_WINDOWS and proc.poll() is not None:
        _win().release_windows_job(proc)
    if proc.poll() is not None and isinstance(row, dict):
        try:
            from ouroboros.owned_shutdown import forget_ledgered_rows

            forget_ledgered_rows(drive_root, [row], timeout_sec=1.0)
        except Exception:
            log.debug("Could not retire owned-process row for pid %s", proc.pid, exc_info=True)


def _run_ssh_subproc(
    argv: List[str],
    drive_root: pathlib.Path,
    timeout_sec: float,
    *,
    owner: Any = None,
    shutdown_begun: Callable[[bool], bool],
) -> PeerSshCommandResult:
    from ouroboros.process_custody import spawn_supervised
    from ouroboros.process_scope import installation_marker

    if shutdown_begun(False):
        raise OSError("SSH subprocess refused during shutdown")
    spawned = None

    def on_spawn(child: subprocess.Popen) -> None:
        global _ACTIVE_SUBPROCS
        nonlocal spawned
        spawned = child
        child._peer_ssh_holder = owner
        if IS_WINDOWS:  # suspended → kill-on-close Job → resumed, or never run
            _win().contain_suspended_ssh(child, lambda: shutdown_begun(False))
        # Panic may have snapped its registries while Popen was in flight.
        if shutdown_begun(False):
            request_owned_ssh_stop(child)
        with _SUBPROCS_LOCK:
            _ACTIVE_SUBPROCS = _ACTIVE_SUBPROCS | {child}
        if shutdown_begun(False):
            request_owned_ssh_stop(child)

    purpose = (f"{CUSTODY_PURPOSE_PREFIX}{owner._link16}:helper" if owner is not None
               else f"{CUSTODY_PURPOSE_PREFIX}helper")
    try:
        proc = spawn_supervised(
            argv,
            drive_root=drive_root,
            purpose=purpose,
            scope="session",
            owner_task_id=purpose,
            scope_marker=installation_marker(drive_root),
            on_spawn=on_spawn,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_build_ssh_env(drive_root),
            **(_win().windows_suspended_spawn_kwargs() if IS_WINDOWS else {}),
        )
    except RuntimeError as exc:  # typed on Windows: containment refused (non-retryable) or stopped while suspended
        refusal = _win().windows_spawn_refusal(exc, spawned) if IS_WINDOWS else OSError(str(exc))
        if spawned is not None:
            _forget_ssh_subproc(spawned)
        raise refusal from exc
    result = None
    try:
        result = _read_bounded_command_output(proc, argv, timeout_sec, stopping=lambda: shutdown_begun(False))
        return result
    finally:
        if result is None or result.timed_out or result.overflow or shutdown_begun(False):
            request_owned_ssh_stop(proc)
        _quiet_wait(proc, 0.5)
        proc.stdout.close()
        proc.stderr.close()
        retire_custody_row(drive_root, proc)
        _forget_ssh_subproc(proc)


def _forget_ssh_subproc(proc: subprocess.Popen) -> None:
    global _ACTIVE_SUBPROCS
    if proc.poll() is not None:
        with _SUBPROCS_LOCK:
            _ACTIVE_SUBPROCS = _ACTIVE_SUBPROCS - {proc}


def run_control_check(
    ssh_bin: str,
    control_socket: pathlib.Path,
    alias: str,
    drive_root: pathlib.Path,
    timeout_sec: float,
    *,
    shutdown_begun: Callable[[bool], bool],
    owner: Any = None,
) -> Tuple[bool, str]:
    """Check mux readiness at startup, with the same custody as other helpers."""
    try:
        done = _run_ssh_subproc(
            build_control_argv(ssh_bin, control_socket=control_socket, action="check", alias=alias),
            drive_root, timeout_sec, owner=owner, shutdown_begun=shutdown_begun,
        )
    except OSError as exc:
        return False, str(exc)
    return done.ok, done.stderr


def run_bounded_command(
    argv: List[str],
    *,
    drive_root: pathlib.Path,
    timeout_sec: float,
    was_up: bool,
    shutdown_begun: Callable[[bool], bool],
    owner: Any = None,
) -> PeerSshCommandResult:
    try:
        done = _run_ssh_subproc(argv, drive_root, timeout_sec, owner=owner, shutdown_begun=shutdown_begun)
    except FileNotFoundError:
        return PeerSshCommandResult(255, "", "ssh executable not found", False, REASON_SSH_NOT_FOUND)
    except OSError as exc:
        return PeerSshCommandResult(255, "", str(exc), reason=getattr(exc, "peer_ssh_reason", REASON_SESSION_CLOSED))
    if done.returncode == 255 and not done.overflow and not done.timed_out:
        return replace(done, reason=classify_ssh_failure(done.stderr, returncode=255, was_up=was_up).reason)
    return done


def run_oneshot_command(
    alias: str,
    command: Sequence[str] | str,
    *,
    drive_root: pathlib.Path,
    timeout_sec: float = 30.0,
    connect_timeout_sec: float = 10.0,
    ssh_executable: Optional[str] = None,
    allow_identity_agent: bool = True,
    shutdown_begun: Callable[[bool], bool],
    client_version: Optional[Tuple[int, int]] = None,
) -> PeerSshCommandResult:
    """Execute one standalone SSH command without agent or port/socket forwardings (``client_version``: Windows)."""
    try:
        validate_ssh_alias(alias)
        remote_cmd = _format_remote_command(command)
    except ValueError as exc:
        return PeerSshCommandResult(255, "", str(exc), False, REASON_INVALID_CONFIG)
    ssh_bin = ssh_executable or shutil.which("ssh")
    if not ssh_bin or not pathlib.Path(ssh_bin).exists():
        return PeerSshCommandResult(255, "", "ssh executable not found", False, REASON_SSH_NOT_FOUND)
    argv = build_oneshot_command_argv(
        ssh_bin,
        alias=alias,
        remote_command=remote_cmd,
        allow_identity_agent=allow_identity_agent,
        connect_timeout_sec=connect_timeout_sec,
        client_version=client_version,
    )
    return run_bounded_command(
        argv, drive_root=pathlib.Path(drive_root), timeout_sec=timeout_sec, was_up=False, shutdown_begun=shutdown_begun
    )


def start_master_stderr_drain(
    proc: subprocess.Popen, on_end: Callable[[], None]
) -> Tuple[Callable[[], str], threading.Thread]:
    tail = bytearray()
    buf_lock = threading.Lock()

    def _drain() -> None:
        stream = proc.stderr
        if stream is not None:
            try:
                for chunk in iter(lambda: stream.read1(_PIPE_CHUNK_BYTES), b""):
                    with buf_lock:
                        _append_tail(tail, chunk, _STDERR_BUFFER_MAX_BYTES)
            except OSError:
                pass
            finally:
                stream.close()
        _quiet_wait(proc, 0.2)
        on_end()

    def _snapshot() -> str:
        with buf_lock:
            return tail.decode("utf-8", "replace")

    reader = threading.Thread(target=_drain, name=f"peer-ssh-stderr-{proc.pid}", daemon=True)
    reader.start()
    return _snapshot, reader


def run_door_probe(
    local_end: pathlib.Path,
    timeout_sec: float,
    probe_fn: Optional[Callable[[pathlib.Path], Any]],
    link16: str,
) -> Tuple[bool, str]:
    if not _is_owned_unix_socket(local_end):
        return False, f"local end is not an owned Unix socket: {local_end}"
    if probe_fn is None:
        try:
            return _default_uds_probe(local_end, timeout_sec)
        except OSError as exc:
            return False, str(exc)
    outcome: Dict[str, Any] = {"ok": False, "err": "probe timed out"}

    def _invoke() -> None:
        try:
            res = probe_fn(local_end)
            outcome["ok"] = res is not False
            outcome["err"] = "" if outcome["ok"] else "probe returned False"
        except Exception as exc:
            outcome["ok"], outcome["err"] = False, f"{type(exc).__name__}: {exc}"

    worker = threading.Thread(target=_invoke, name=f"peer-ssh-probe-{link16}", daemon=True)
    worker.start()
    worker.join(timeout=timeout_sec)
    return (
        (False, f"probe timed out after {timeout_sec}s")
        if worker.is_alive()
        else (bool(outcome["ok"]), str(outcome["err"]))
    )


def wait_master_ready(
    proc: subprocess.Popen,
    control_socket: pathlib.Path,
    stderr_snapshot: Callable[[], str],
    stderr_thread: threading.Thread,
    *,
    connect_timeout_sec: float,
    should_exit: Callable[[], bool],
    wait: Callable[[float], Any],
    control_ok: Callable[[], bool],
) -> Optional[PeerSshFailure]:
    deadline = time.monotonic() + connect_timeout_sec + 1.5
    while time.monotonic() < deadline:
        if should_exit():
            return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", occurred_at=utc_now_iso())
        if (rc := proc.poll()) is not None:
            stderr_thread.join(timeout=0.5)
            return classify_ssh_failure(stderr_snapshot(), returncode=rc, was_up=False, stage="master")
        if _is_owned_unix_socket(control_socket) and control_ok() and proc.poll() is None:
            return None
        wait(0.03)
    return PeerSshFailure(REASON_HOST_UNREACHABLE, "master_startup_timeout", occurred_at=utc_now_iso())


def tunnel_endpoints(
    local_dir: pathlib.Path,
    remote_door_dir: str,
    link16: str,
    session: str,
) -> tuple[pathlib.Path, pathlib.Path, str, str]:
    return (
        local_dir / f"l-{link16}.sock",
        local_dir / "door.sock",
        f"{remote_door_dir}/r-{link16}-{session}.sock",
        f"{remote_door_dir}/door.sock",
    )


def attach_and_probe_forwards(
    endpoints: tuple[pathlib.Path, pathlib.Path, str, str],
    proc: subprocess.Popen,
    *,
    ssh_bin: str,
    control_socket: pathlib.Path,
    alias: str,
    run: Callable[[List[str]], PeerSshCommandResult],
    probe: Callable[[pathlib.Path], Tuple[bool, str]],
    stderr_snapshot: Callable[[], str],
    stderr_thread: threading.Thread,
) -> Optional[PeerSshFailure]:
    """Install both forwards, withholding the reverse until the remote door responds."""
    local_end, local_door, remote_end, remote_door = endpoints
    _safe_unlink(local_end)

    def forward(direction: str, listener: pathlib.Path | str, target: pathlib.Path | str) -> Optional[PeerSshFailure]:
        argv = build_forward_argv(
            ssh_bin,
            control_socket=control_socket,
            alias=alias,
            direction=direction,
            listener=listener,
            target=target,
        )
        try:
            done = run(argv)
        except OSError as exc:
            return PeerSshFailure(REASON_SESSION_CLOSED, "forward_not_started", str(exc), occurred_at=utc_now_iso())
        if done.timed_out:
            return PeerSshFailure(
                REASON_SESSION_HUNG, "forward_timeout", "ssh -O forward timed out", occurred_at=utc_now_iso()
            )
        if not done.ok or proc.poll() is not None:
            stderr_thread.join(timeout=0.1)
            return classify_ssh_failure(
                f"{done.stderr}\n{stderr_snapshot()}",
                returncode=done.returncode or proc.poll(),
                was_up=False,
                stage="forward",
            )
        return None

    if failure := forward("-L", local_end, remote_door):
        return failure
    probe_ok, probe_err = probe(local_end)
    if not probe_ok or proc.poll() is not None:
        stderr_thread.join(timeout=0.1)
        rc = proc.poll()
        return classify_ssh_failure(
            f"{probe_err}\n{stderr_snapshot()}".strip(),
            returncode=rc if rc is not None else 255,
            was_up=False,
            stage="master" if rc is not None else "probe",
        )
    # No reverse socket is bound until the peer's letters door can speak HTTP.
    if failure := forward("-R", remote_end, local_door):
        return failure
    return None


def settle_ssh_ledger(drive_root: Optional[pathlib.Path | str]) -> List[int]:
    ledger_stopped: List[int] = []
    if drive_root is not None:
        try:
            from ouroboros.process_custody import _read_ledger_records, stop_ledgered_processes

            _, entries, _ = _read_ledger_records(pathlib.Path(drive_root), strict=False)
            purposes = {
                str(e.get("purpose") or "")
                for e in entries
                if str(e.get("purpose") or "").startswith(CUSTODY_PURPOSE_PREFIX)
            }
            if purposes:
                ledger_stopped = stop_ledgered_processes(pathlib.Path(drive_root), purposes, timeout_sec=1.5)
        except Exception:
            log.warning("Failed to settle ledgered peer_ssh processes on Panic", exc_info=True)
    return ledger_stopped


def teardown_master(
    proc: subprocess.Popen,
    *,
    graceful: bool,
    timeout_sec: float,
    drive_root: pathlib.Path,
    err_thread: Optional[threading.Thread],
) -> bool:
    """Close one owned master. Only an observed exit releases custody."""
    if proc.poll() is None and graceful:
        request_owned_ssh_stop(proc, graceful=True)
        _quiet_wait(proc, max(0.2, timeout_sec))
    if proc.poll() is None:
        request_owned_ssh_stop(proc)
    _quiet_wait(proc, 0.5)
    if proc.poll() is None:
        return False
    if err_thread is not None and err_thread is not threading.current_thread():
        err_thread.join(timeout=0.5)
    retire_custody_row(drive_root, proc)
    return True
