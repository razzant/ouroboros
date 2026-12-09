"""Windows opener SSH channel: one contained ``ssh.exe`` carrying both letter forwards.

Win32 OpenSSH has no ControlMaster and Python on Windows has no ``AF_UNIX``, so a Windows
Ouroboros opens its channel as one foreground ``ssh.exe -N`` whose command line carries
``-L 127.0.0.1:<P1>:<peer door.sock>`` and ``-R <peer r-<link16>-<session>.sock>:127.0.0.1:<door>``
(to a v3 host two TCP forwards: ``peer_ssh_tls.WindowsTlsHolder``).
``ssh.exe`` is created suspended inheriting its own handle to the letters door's exclusive listener (the
door's address stays bound until this ``ssh.exe`` is gone, even after this process ended), enters a
kill-on-close Job (no breakaway) and only then runs; if any step fails it never runs. The Job dies with this
process, so a crashed server leaves no SSH behind. Every rise uses a fresh session (a dead ``ssh.exe`` leaves its remote
``-R`` socket bound). Forwards from the owner's SSH config are refused before spawn (``ssh -G``
with the tunnel's own options) and every ``-v`` forward line is audited until the descriptor is
published, each line as the drain reads it: only our two forwards and the exact ``-R`` reply for
our return socket pass. Once the ``-L`` listener is proven to belong to this ``ssh.exe`` and the
peer's door answers, the holder publishes the owner-only descriptor (``peer_win_endpoint``) through
which every sender reaches the channel. ``ssh.exe`` runs only from a fixed admin-controlled location
(never PATH), from OpenSSH for Windows 7.7 on, with only the options its version knows.

Sleep and resume: Windows ``time.monotonic()`` counts suspended time, so the shared wall/monotonic
drift check stays near zero there; the periodic channel check and ``ServerAlive`` (``ssh.exe``
exits after three missed replies and the holder rises again) carry the recovery instead.

Gate 0 (windows-2022/2025, Win32 OpenSSH 9.5p2) measured the environment ``ssh.exe`` needs
(``PROGRAMDATA`` and ``SYSTEMROOT`` are mandatory) and showed that another local account can
co-bind the ``-L`` listener, so senders prove the accepting end before the first byte and the
door accepts only connections whose client is one of our ``ssh.exe`` processes.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Iterable, NamedTuple, Optional, Sequence, Tuple

from ouroboros import peer_ssh_exec as _exec
from ouroboros import peer_win_endpoint
from ouroboros.peer_ssh import PeerSshHolder, _settle_prior_generation_masters, _unsettled_master
from ouroboros.peer_ssh_argv import build_ssh_config_dump_argv, build_windows_tunnel_argv, validate_ssh_alias
from ouroboros.peer_ssh_exec import (
    REASON_COMMAND_TIMEOUT,
    REASON_INVALID_CONFIG,
    REASON_PEER_DOOR_UNSHAREABLE,
    REASON_SESSION_CLOSED,
    REASON_SESSION_HUNG,
    REASON_SESSION_NOT_UP,
    REASON_SSH_CONFIG_FORWARDS,
    REASON_SSH_CONTAINMENT_FAILED,
    REASON_SSH_NOT_FOUND,
    REASON_SSH_TOO_OLD,
    PeerSshCommandResult,
    PeerSshFailure,
    PeerSshSession,
    check_socket_path_lengths,
    classify_ssh_failure,
    derive_link16,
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
# Every stderr line that sets up, reports or allocates a forward, by its exact form: these format strings of
# ssh.c and channels.c are identical in Win32-OpenSSH v7.7.2.0 to v10.4.0.0 and OpenSSH V_9_5_P1 and V_10_2_P1.
# Whole lines only: a server banner (printed raw to stderr) that mentions a forward is not one. A debug1 line that
# starts like one in another form still counts, as a line this audit cannot confirm.
_FORWARD_LINE_STARTS = ("debug1: Local connections to ", "debug1: Remote connections from ",
                        "debug1: Local forwarding listening on ", "debug1: remote forward success for: ",
                        "debug1: remote forward failure for: ")
_PLAIN_FORWARD_STARTS = ("Allocated port ", "Warning: remote port forwarding failed for ")
_PLAIN_FORWARD_FORMS = re.compile(r"Allocated port \d+ for remote forward to .+:-?\d+"
                                  r"|Warning: remote port forwarding failed for listen (?:path .+|port -?\d+)")
_FORWARD_FORMS = re.compile(
    r"debug1: Local connections to .+:-?\d+ forwarded to remote address .+:-?\d+"
    r"|debug1: Remote connections from .+:-?\d+ forwarded to local address .+:-?\d+"
    r"|debug1: Local forwarding listening on (?:path .+|\S+ port \d+)\."
    r"|debug1: remote forward (?:success|failure) for: listen (?:.+:)?-?\d+, connect .+:-?\d+|"
    + _PLAIN_FORWARD_FORMS.pattern)
# An owner LogVerbose pattern puts a tag between the level prefix and the message (log.c sshlogv, tag[128]): v8.6.0.0
# "file:func():line: ", V8.9.1.0 to v9.8.3.0 "... (pid=N): ", v10.x "... (bin=argv0, pid=N): ". The file part follows
# the last "/" of __FILE__, so in an MSVC build it is the whole Windows source path cut to 48 bytes: any character but
# ":" (save a drive's "C:\"), spaces and parentheses included. After the line number log.c writes only ": " or " (",
# so a banner naming a source location and going on otherwise stays ordinary text. The tunnel passes LogVerbose=none
# and clients before 8.5 have none, so only a ProxyJump hop prints a tag here. One exact tag at the start of a message
# is removed before the line is classified; a forward word behind anything else tag-shaped there is a line this audit
# cannot confirm. Both patterns are anchored and bounded (linear); a tag is never looked for mid-line. Every log line
# fits log.c's 1024-byte buffer (CRLF included); a longer line is judged by its start.
_LEVEL = re.compile(r"debug[123]: ")
_TAG_FILE = r"(?:[^:]|:(?=\\))"
_TAG_CORE = r":[A-Za-z_][A-Za-z0-9_]{0,47}\(\):\d{1,10}"
# bin= is what the 127-byte tag leaves after its 17 fixed characters and four one-character fields: at most 106.
_EXACT_TAG = re.compile(_TAG_FILE + r"{1,48}?" + _TAG_CORE + r"(?: \((?:bin=.{0,106}?, )?pid=\d{1,10}\))?: ")
_TAG_SHAPED = re.compile(_TAG_FILE + r"{1,200}?" + _TAG_CORE + r"(?:: | \()")
_FORWARD_MARKERS = ("Local connections to ", "Remote connections from ", "Local forwarding listening on ",
                    "remote forward success for: ", "remote forward failure for: ", *_PLAIN_FORWARD_STARTS)
_LOG_LINE_MAX = 1024
_PENDING_LINE_SEC = 0.5  # how long the publication decision waits for a line's end, or for stderr to pause
_ENDING_SEC = 2.0  # how long an audit cut short waits for ssh.exe's exit (Windows closes its pipes before it signals)
_VIS_ESCAPES = re.compile(rb"\\(\\|[0-3][0-7]{2})")
_PORT_ATTEMPTS = 3
# The oldest Win32-OpenSSH source tag (v7.7.2.0) whose forward lines, log framing and options this channel was checked
# against; the version comes from ``ssh -V``. version.h writes SSH_RELEASE as ``OpenSSH_for_Windows_X.YpZ``, then
# ``, `` and the crypto library (from v9.8.3.0 `` Win32-OpenSSH-GitHub`` first). Only that whole token, starting the
# line and ending at a separator or the line's end, is a version and is cached. A whole release of another OpenSSH
# (``OpenSSH_9.6p1``) says this is no Win32-OpenSSH. Anything else (``_9.``, ``_7.6p``, the bare name,
# ``OpenSSH_for_Windows, LibreSSL``, ``NotOpenSSH_for_Windows_9.5p2``, no release at all) is no answer, asked again.
_MIN_WINDOWS_SSH = (7, 7)
_WINDOWS_SSH_RELEASE = re.compile(r"OpenSSH_for_Windows_(\d+)\.(\d+)p\d+(?=[, ]|$)", re.IGNORECASE)
_OTHER_SSH_RELEASE = re.compile(r"OpenSSH_\d+\.\d+(?:p\d+)?(?=[, ]|$)", re.IGNORECASE)
_VERSION_CACHE: dict[tuple[str, float], str] = {}


class WindowsSshContainmentError(RuntimeError):
    """``ssh.exe`` could not be placed in its kill-on-close Job; it was never resumed."""


class WindowsSshSpawnStopped(RuntimeError):
    """Stop or shutdown began while ``ssh.exe`` was still suspended; it was never resumed."""


class WindowsSshTooOld(RuntimeError):
    """The Win32-OpenSSH found is older than 7.7; the message says what to do."""


class WindowsSshVersionUnread(RuntimeError):
    """``ssh.exe -V`` did not complete (timeout, failed exit or read, overflow) or printed no whole release: no
    version was read, nothing is cached, and the next attempt asks again (a retryable refusal, never ``ssh_too_old``)."""


class WindowsDoorNotHeld(RuntimeError):
    """The letters door's listener was not there to lend (the door stopped or is restarting, or resources ran short):
    no tunnel ``ssh.exe`` was created, and the next attempt tries again."""


class WindowsDoorUnshareable(RuntimeError):
    """The network provider will not let a child inherit the door's listener (a layered or non-IFS provider): no
    tunnel ``ssh.exe`` was created, and retrying cannot help until the computer's network stack changes."""


_PROBE_REFUSALS = (WindowsSshContainmentError, WindowsSshSpawnStopped, WindowsSshTooOld, WindowsSshVersionUnread)


def windows_spawn_failure(exc: BaseException) -> Optional[Tuple[str, str]]:
    """``(reason, subreason)`` of a typed contained-spawn refusal in ``exc`` or its cause, else ``None``."""
    for err in (exc, exc.__cause__):
        if isinstance(err, WindowsSshContainmentError):
            return REASON_SSH_CONTAINMENT_FAILED, "job"
        if isinstance(err, WindowsSshSpawnStopped):
            return REASON_SESSION_CLOSED, "stopped"
        if isinstance(err, WindowsSshTooOld):
            return REASON_SSH_TOO_OLD, ""
        if isinstance(err, WindowsSshVersionUnread):
            return REASON_SESSION_CLOSED, "ssh_version_unread"
        if isinstance(err, WindowsDoorNotHeld):
            return REASON_SESSION_CLOSED, "door_not_ready"
        if isinstance(err, WindowsDoorUnshareable):
            return REASON_PEER_DOOR_UNSHAREABLE, "provider"
    return None


def windows_spawn_refusal(exc: BaseException, proc: Optional[subprocess.Popen]) -> OSError:
    """The typed ``OSError`` (``peer_ssh_reason``/``peer_ssh_subreason``) of a failed contained spawn.

    The child's Job handle is closed whatever its state: kill-on-close ends anything still inside it, and a
    child that custody could not record leaves no Job handle behind. Its pipes are never read again."""
    if proc is not None and (job := vars(proc).pop("_ouroboros_job", None)) is not None:
        _platform().close_job(job)
    for stream in ((proc.stdin, proc.stdout, proc.stderr) if proc is not None else ()):
        if stream is not None:
            stream.close()
    err = OSError(str(exc))
    err.peer_ssh_reason, err.peer_ssh_subreason = windows_spawn_failure(exc) or (REASON_SESSION_CLOSED, "spawn_failed")
    return err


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
    """Job first, run second: assign the suspended child to a kill-on-close Job, then resume it. Raises
    ``WindowsSshContainmentError`` (or ``WindowsSshSpawnStopped``); the caller's custody path then terminates the
    child through its Job (or its process handle), so such an ``ssh.exe`` never executes a single instruction.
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
        raise WindowsSshSpawnStopped("stopped before ssh.exe was resumed")
    if not layer.resume_process(proc.pid):
        raise WindowsSshContainmentError("ssh.exe could not be resumed inside its Job")


def _lend_door(door_port: int) -> Any:
    """A loan of the letters door's listener on ``door_port`` for the one tunnel ``ssh.exe`` about to be created:
    it inherits its own handle, so the door's address stays bound while it lives, after this process too. Raises
    ``WindowsDoorNotHeld`` (retryable) or ``WindowsDoorUnshareable`` (lasting); then no ``ssh.exe`` is created."""
    from ouroboros.peer_door import lend_door_listener
    from ouroboros.platform_tcp_owner import ListenerNotInheritable

    try:
        return lend_door_listener(door_port)
    except ListenerNotInheritable as exc:
        raise WindowsDoorUnshareable(f"the letters door listener on port {door_port} cannot be lent to ssh.exe "
                                     f"({exc}); it was not started") from exc
    except (OSError, MemoryError) as exc:  # the door stopped or is restarting, or memory or resources ran short
        raise WindowsDoorNotHeld(f"the letters door listener on port {door_port} could not be handed to ssh.exe "
                                 f"({exc}); it was not started") from exc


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
    """Threaded twin of the POSIX ``selectors`` reader (Windows pipes cannot be selected). A pipe that could not be
    read to its end makes the result a retryable failure (``session_closed``, the error named first in its stderr),
    as an ``OSError`` from the POSIX reader does: what was read before it is no complete answer. The end is seen
    before the size check that lets it stand, so a last block read after an earlier check is never accepted."""
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    lock, out, err, errors = threading.Lock(), bytearray(), bytearray(), []
    counts = {"stdout": 0, "stderr": 0}

    def pump(name: str, stream: Any, buf: bytearray, cap: int) -> None:
        try:
            for chunk in iter(lambda: stream.read1(16384), b""):
                with lock:
                    counts[name] += len(chunk)
                    buf.extend(chunk[: max(0, cap - len(buf))])
        except (OSError, ValueError) as exc:
            with lock:
                errors.append(f"reading ssh's {name} failed: {type(exc).__name__}: {exc}")

    readers = [threading.Thread(target=pump, args=(name, stream, buf, cap), daemon=True, name=f"peer-ssh-{name}")
               for name, stream, buf, cap in (("stdout", proc.stdout, out, stdout_max),
                                              ("stderr", proc.stderr, err, stderr_max))]
    for reader in readers:
        reader.start()
    while True:
        ended = proc.poll() is not None and not any(r.is_alive() for r in readers)  # then every block is counted
        with lock:
            overflow = counts["stdout"] > stdout_max or counts["stderr"] > stderr_max
        if overflow:
            return PeerSshCommandResult(255, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"),
                                        overflow=True)
        if stopping():
            return PeerSshCommandResult(255, "", "SSH command stopped", reason=REASON_SESSION_CLOSED)
        if ended:
            break
        if time.monotonic() >= deadline:
            return PeerSshCommandResult(255, out.decode("utf-8", "replace"),
                                        err.decode("utf-8", "replace") or "SSH command timed out",
                                        timed_out=True, reason=REASON_COMMAND_TIMEOUT)
        time.sleep(0.02)
    if errors:
        return PeerSshCommandResult(int(proc.returncode), out.decode("utf-8", "replace"),
                                    "".join(f"{why}\n" for why in errors) + err.decode("utf-8", "replace"),
                                    reason=REASON_SESSION_CLOSED)
    return PeerSshCommandResult(int(proc.returncode), out.decode("utf-8", "replace"), err.decode("utf-8", "replace"))


def _run_helper(argv: list[str], drive_root: pathlib.Path, timeout_sec: float, *, owner: Any = None,
                shutdown_begun: Callable[[bool], bool]) -> PeerSshCommandResult:
    try:
        return _exec._run_ssh_subproc(argv, drive_root, timeout_sec, owner=owner, shutdown_begun=shutdown_begun)
    except FileNotFoundError:
        return PeerSshCommandResult(255, "", "ssh executable not found", reason=REASON_SSH_NOT_FOUND)
    except OSError as exc:
        return PeerSshCommandResult(255, "", str(exc), reason=getattr(exc, "peer_ssh_reason", REASON_SESSION_CLOSED))


def _windows_ssh_banner(ssh_bin: str, drive_root: pathlib.Path, shutdown_begun: Callable[[bool], bool]) -> str:
    """The ``OpenSSH_for_Windows`` line of a completed ``ssh_bin -V`` (exit 0, both pipes read to their end) starting
    with a whole release, the only answer cached; ``""`` when it names a whole release of another OpenSSH. A probe
    that did not complete (a read error included) or printed neither raises ``WindowsSshVersionUnread``; a
    containment failure or a stop raises its own refusal. None of them is a version."""
    try:
        key = (os.path.normcase(os.path.realpath(ssh_bin)), os.path.getmtime(ssh_bin))
    except OSError:
        return ""
    if key in _VERSION_CACHE:
        return _VERSION_CACHE[key]
    done = _run_helper([ssh_bin, "-V"], drive_root, 5.0, shutdown_begun=shutdown_begun)
    if done.reason == REASON_SSH_CONTAINMENT_FAILED:
        raise WindowsSshContainmentError(done.stderr or "ssh.exe could not be contained")
    if shutdown_begun(False):
        raise WindowsSshSpawnStopped("stopped while checking ssh.exe")
    if done.timed_out or done.overflow or done.reason or done.returncode != 0:
        why = done.reason or ("too much output" if done.overflow else f"exit {done.returncode}")
        raise WindowsSshVersionUnread(f"ssh.exe -V ({ssh_bin}) did not complete ({why}); it is asked again next time")
    lines = [line.strip() for line in f"{done.stdout}\n{done.stderr}".splitlines()]
    banner = next((line for line in lines if "openssh_for_windows" in line.lower()), "")
    if banner and _WINDOWS_SSH_RELEASE.match(banner):  # the line was stripped: the release must start it
        _VERSION_CACHE[key] = banner
        return banner
    if not banner and any(_OTHER_SSH_RELEASE.match(line) for line in lines):
        return ""  # not Win32-OpenSSH; asked again next time, in case it was a passing state
    raise WindowsSshVersionUnread(f"ssh.exe -V ({ssh_bin}) printed no whole release "
                                  f"({(banner or ' '.join(lines).strip())[:80]!r}); it is asked again next time")


def windows_ssh_version(banner: str) -> Optional[Tuple[int, int]]:
    """``(major, minor)`` of the whole ``OpenSSH_for_Windows_X.YpZ`` release that starts ``banner``, else ``None``."""
    found = _WINDOWS_SSH_RELEASE.match((banner or "").strip())
    return (int(found[1]), int(found[2])) if found else None


def windows_ssh_too_old(banner: str) -> str:
    """The owner's words for a Win32-OpenSSH older than 7.7: found, needed, how to update."""
    found = (banner or "").split(",", 1)[0].strip() or "no version"
    return (f"This computer's OpenSSH Client reports {found}; Ouroboros needs OpenSSH for Windows 7.7 or later. Update "
            "Windows (Windows Update) or install the current Win32-OpenSSH release from "
            "https://github.com/PowerShell/Win32-OpenSSH/releases, then try again.")


def windows_ssh_candidates() -> list[str]:
    """Admin-controlled locations only, never PATH: the Windows optional feature, then the official
    Win32-OpenSSH MSI. An MSYS/Git ``ssh.exe`` resolves keys and agents differently and is not used."""
    system_root = os.environ.get("SystemRoot") or os.environ.get("SYSTEMROOT") or r"C:\Windows"
    program_files = os.environ.get("ProgramFiles") or os.environ.get("PROGRAMFILES") or r"C:\Program Files"
    return [os.path.join(system_root, "System32", "OpenSSH", "ssh.exe"),
            os.path.join(program_files, "OpenSSH", "ssh.exe")]


def resolve_windows_ssh_client(drive_root: pathlib.Path, *, explicit: Optional[str] = None,
                               shutdown_begun: Callable[[bool], bool] = lambda _closing: False
                               ) -> Optional[Tuple[str, Tuple[int, int]]]:
    """``(path, version)`` of the first candidate whose completed ``-V`` reports ``OpenSSH_for_Windows`` 7.7 or later;
    an ``explicit`` path (tests, qualification) passes the same check. When none does, raises
    ``WindowsSshVersionUnread`` if a probe gave no answer (retryable), else ``WindowsSshTooOld`` if only an older
    one answered; ``WindowsSshContainmentError``/``WindowsSshSpawnStopped`` come from the probe."""
    too_old, unread = "", None
    for candidate in ([explicit] if explicit is not None else windows_ssh_candidates()):
        if not pathlib.Path(candidate).is_file():
            continue
        try:
            banner = _windows_ssh_banner(candidate, drive_root, shutdown_begun)
        except WindowsSshVersionUnread as exc:
            unread = unread or exc
            continue
        if not banner:
            continue
        if (version := windows_ssh_version(banner)) is not None and version >= _MIN_WINDOWS_SSH:
            return candidate, version
        too_old = too_old or banner
    if unread is not None:
        raise unread
    if too_old:
        raise WindowsSshTooOld(windows_ssh_too_old(too_old))
    return None


def resolve_windows_ssh(drive_root: pathlib.Path, *, explicit: Optional[str] = None,
                        shutdown_begun: Callable[[bool], bool] = lambda _closing: False) -> Optional[str]:
    """The path :func:`resolve_windows_ssh_client` chooses."""
    found = resolve_windows_ssh_client(drive_root, explicit=explicit, shutdown_begun=shutdown_begun)
    return found[0] if found else None


def resolve_windows_ssh_for_command(drive_root: pathlib.Path, explicit: Optional[str],
                                    shutdown_begun: Callable[[bool], bool]
                                    ) -> Tuple[Optional[str], Optional[Tuple[int, int]], Optional[PeerSshCommandResult]]:
    """:func:`resolve_windows_ssh_client` for a one-shot command: ``(ssh_bin, version, None)`` or a typed refusal."""
    try:
        if found := resolve_windows_ssh_client(drive_root, explicit=explicit, shutdown_begun=shutdown_begun):
            return found[0], found[1], None
    except _PROBE_REFUSALS as exc:
        return None, None, PeerSshCommandResult(255, "", str(exc), reason=windows_spawn_failure(exc)[0])
    return None, None, PeerSshCommandResult(255, "", "Windows OpenSSH Client (ssh.exe) was not found", False,
                                            REASON_SSH_NOT_FOUND)


def parse_config_forwards(dump: str) -> list[str]:
    """Forward lines of an ``ssh -G`` dump (``localforward``/``remoteforward``/``dynamicforward``)."""
    return [line.strip() for line in (dump or "").splitlines()
            if line.strip().split(" ", 1)[0].lower() in _CONFIG_FORWARD_KEYS]


def windows_forward_lines(*, local_port: int, remote_door_sock: str, remote_return_sock: str,
                          door_port: int) -> dict[str, str]:
    """The exact ``-v`` lines of our own two forwards, case kept (``-2``: a socket path)."""
    reply = f"listen {remote_return_sock}:-2, connect 127.0.0.1:{door_port}"
    return {"local": f"debug1: Local connections to 127.0.0.1:{local_port} forwarded to remote address "
                     f"{remote_door_sock}:-2",
            "remote": f"debug1: Remote connections from {remote_return_sock}:-2 forwarded to local address "
                      f"127.0.0.1:{door_port}",
            "listening": f"debug1: Local forwarding listening on 127.0.0.1 port {local_port}.",
            "success": f"debug1: remote forward success for: {reply}",
            "failure": f"debug1: remote forward failure for: {reply}",
            "refused": f"Warning: remote port forwarding failed for listen path {remote_return_sock}"}


def _readable(stderr: str) -> str:
    """The audit's byte-faithful stderr text (``surrogateescape``) as message text."""
    return stderr.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def _unvis(line: str) -> str:
    """A log line as OpenSSH meant it. Its stderr log escapes ``\\`` and unprintable bytes (``strnvis``,
    VIS_SAFE|VIS_OCTAL), and ``ssh.exe`` judges a non-ASCII byte printable by the Windows code page, so a
    non-ASCII path arrives raw, as ``\\ooo`` or mixed; undone here, it compares byte for byte."""
    raw = _VIS_ESCAPES.sub(lambda m: b"\\" if m[1] == b"\\" else bytes([int(m[1], 8)]),
                           line.encode("utf-8", "surrogateescape"))
    return raw.decode("utf-8", "surrogateescape")


def _classify_line(line: str, *, over: bool = False) -> Tuple[str, str]:
    """One complete stderr line as ``(kind, message)``. ``message`` is the line as OpenSSH meant it (:func:`_unvis`)
    with one exact LogVerbose tag at the start of its message removed, level kept; ``kind`` is ``"forward"`` for a
    line that sets up, reports or allocates a forward, ``"odd"`` for a forward line this audit cannot read, else
    ``""``. Linear: a tag is matched only at the start of a message, within log.c's bounds, and a line longer than any
    log line (``over``, only its start given) is a forward line it cannot read if it starts like one."""
    text = _unvis(line)
    level = _LEVEL.match(text)
    head, body = (level[0], text[level.end():]) if level else ("", text)
    if over:
        return ("odd" if text.startswith(_FORWARD_LINE_STARTS) or body.startswith(_PLAIN_FORWARD_STARTS)
                or _TAG_SHAPED.match(body) else ""), text
    if tag := _EXACT_TAG.match(body):
        rest = body[tag.end():]
        if _LEVEL.match(rest) or _TAG_SHAPED.match(rest):  # a second level or tag: no form log.c writes
            return ("odd" if any(word in rest for word in _FORWARD_MARKERS) else ""), text
        text = head + rest
    elif _TAG_SHAPED.match(body):  # tag-shaped in no exact form (e.g. cut at log.c's 128-byte tag)
        return ("odd" if any(word in body for word in _FORWARD_MARKERS) else ""), text
    return ("forward" if text.startswith(_FORWARD_LINE_STARTS) or _PLAIN_FORWARD_FORMS.fullmatch(text) else ""), text


def _port_line(message: str, local_port: int) -> bool:
    """ssh.exe could not listen on ``127.0.0.1:local_port`` (channels.c and ssh.c, whole lines only; a tagged
    ``error_f`` line carries its function inside the tag)."""
    return (message.startswith(f"bind [127.0.0.1]:{local_port}: ") or message == "Could not request local forwarding."
            or message.removeprefix("channel_setup_fwd_listener_tcpip: ") == f"cannot listen to port: {local_port}")


class _AuditState(NamedTuple):
    stray: Optional[Tuple[str, bool]]  # the first forward line not ours, and whether it is well-formed
    lost: str  # why a line could not be judged
    requested: bool  # ssh's line requesting our -R
    confirmed: bool  # sshd's exact reply after that request, with the port it chose when that was asked for
    unrequested: bool  # that reply, or a chosen port, before any request
    refusal: str  # sshd refused our -R
    port_taken: bool
    ended: bool  # the drain stopped reading (recorded before it closes the stream or waits for ssh.exe)
    allocated: int = 0  # the port sshd chose for our -R (v3)
    replied: bool = False  # sshd's exact reply, whether or not its port was read yet


class ForwardAudit:
    """One rise attempt's verdict on ``ssh.exe``'s stderr, judged line by line as it is read (never re-read from the
    drain's 32 KiB tail, so nothing scrolls out unjudged): every forward line must be one of ours, ssh must request
    our ``-R`` before sshd confirms it. ``allocated_to`` (v3, the door our ``-R`` delivers to) also awaits the one port
    sshd chose for it; without it any allocated port is a stray. Each fact is sticky; a fault while judging refuses the
    attempt.

    Until the publication decision, stderr leaves its pipe only through :meth:`pull`, under this audit's lock: the
    bytes are judged before the drain's tail or anything else sees them. So the decision (:meth:`settle`, the same
    lock) covers every byte read before it, and it first takes what the pipe already holds. Later lines are no
    longer judged."""

    def __init__(self, expected: dict[str, str], local_port: int, allocated_to: str = "") -> None:
        self._expected, self._allowed, self._port = expected, frozenset(expected.values()), local_port
        self._allocated = re.compile(rf"Allocated port ([1-9]\d{{0,4}}) for remote forward to {re.escape(allocated_to)}"
                                     ) if allocated_to else None
        self._lock = threading.Lock()
        self._line, self._over, self._retired = bytearray(), False, False
        self._take: Optional[Callable[[], Optional[bytes]]] = None
        self._store: Callable[[bytes], None] = lambda _chunk: None
        self._state = _AuditState(None, "", False, False, False, "", False, False)

    def attach(self, take: Callable[[], Optional[bytes]], store: Callable[[bytes], None]) -> None:
        """The drain's reader: ``take`` returns what the pipe holds now without waiting (``b""``: nothing yet,
        ``None``: its end), ``store`` keeps a chunk once it has been judged."""
        with self._lock:
            self._take, self._store = take, store

    def pull(self) -> Optional[bool]:
        """One read under this lock, judged before it is kept: ``True`` when bytes were read, ``False`` when none
        were ready, ``None`` once the decision was taken, reading ended or nothing is attached (the drain then reads
        on its own). A failed read ends the audited reading, kept as a line that could not be judged."""
        with self._lock:
            return self._pull()

    def _pull(self) -> Optional[bool]:
        if self._retired or self._state.ended or self._take is None:
            return None
        try:
            chunk = self._take()
        except Exception as exc:  # noqa: BLE001 - a read that failed is never a pass
            self._end(f"{type(exc).__name__}: {exc}")
            return None
        if chunk is None:
            self._end("")
            return None
        if chunk:
            self._feed(chunk)
            self._store(chunk)
        return bool(chunk)

    def feed(self, chunk: bytes, why: str = "") -> None:
        """A chunk read elsewhere, or ``(b"", why)`` once reading ended (``why``: the read error, kept as a line that
        could not be judged). The end is recorded even after :meth:`settle`. Never raises."""
        with self._lock:
            if chunk:
                self._feed(chunk)
            else:
                self._end(why)

    def _feed(self, chunk: bytes) -> None:
        if self._retired:
            return
        try:
            start = 0
            while (end := chunk.find(b"\n", start)) != -1:
                self._keep(chunk[start:end])
                self._judge()
                start = end + 1
            self._keep(chunk[start:])
        except Exception as exc:  # noqa: BLE001 - a line that could not be judged refuses, never passes
            self._state = self._state._replace(lost=self._state.lost or f"{type(exc).__name__}: {exc}")

    def _end(self, why: str) -> None:
        if not self._retired and (self._line or self._over):  # a line the end cut short is never judged:
            why = why or "stderr ended inside a line"  # whatever it began as, it refuses this attempt only
        self._line.clear()
        self._over = False
        self._state = self._state._replace(ended=True, lost=self._state.lost or why)

    def _keep(self, piece: bytes) -> None:
        room = _LOG_LINE_MAX - len(self._line)
        if len(piece) > room:
            self._over, piece = True, piece[:max(room, 0)]
        self._line += piece

    def _judge(self) -> None:
        line, over = bytes(self._line).decode("utf-8", "surrogateescape").rstrip("\r"), self._over
        self._line.clear()
        self._over = False
        kind, message = _classify_line(line, over=over)
        state, ours = self._state, self._expected
        if not over and _port_line(message, self._port):
            state = state._replace(port_taken=True)
        chosen = self._allocated.fullmatch(message) if kind == "forward" and self._allocated else None
        port = int(chosen[1]) if chosen else 0
        if 0 < port < 65536 and state.allocated in (0, port):  # one port per session; a second one is a stray
            state = state._replace(allocated=port, unrequested=state.unrequested or not state.requested)
        elif kind == "odd" or (kind and message not in self._allowed):
            if state.stray is None:
                state = state._replace(stray=(message, kind == "forward" and bool(_FORWARD_FORMS.fullmatch(message))))
        elif kind and message == ours["remote"]:
            state = state._replace(requested=True)
        elif kind and message == ours["success"]:
            state = state._replace(replied=True) if state.requested else state._replace(unrequested=True)
        elif kind and message in (ours["failure"], ours["refused"]):
            state = state._replace(refusal=state.refusal or message)
        self._state = state._replace(confirmed=state.replied and bool(state.allocated or self._allocated is None))

    def state(self) -> _AuditState:
        with self._lock:
            return self._state

    def retire(self) -> None:
        """The attempt was given up: no later stderr is judged and the drain reads on its own."""
        with self._lock:
            self._retired = True

    def settle(self) -> Optional[_AuditState]:
        """The final state for the publication decision. It first takes what the pipe holds now (up to 64 reads),
        so it covers every byte read before it and every byte already written; later stderr is no longer audited.
        ``None`` (nothing settled, nothing dropped) before the drain is attached, while bytes keep arriving or while
        part of a line has no end yet."""
        with self._lock:
            if self._take is None and not self._state.ended:
                return None  # no reader yet: what the pipe holds cannot be taken
            got: Optional[bool] = False
            for _ in range(64):
                if not (got := self._pull()):
                    break
            if got or self._line or self._over:
                return None
            self._retired = True
            return self._state


class TunnelPlan(NamedTuple):
    """One attempt's ``ssh.exe`` command line, the audit of what it says, and the two ends at the host."""

    argv: list[str]
    audit: ForwardAudit
    remote_end: str  # "": a port of the host's sshd, known once it answered (v3)
    remote_door: str


def _read_ready(stream: Any) -> Optional[bytes]:
    """What ``stream``'s pipe holds now, without waiting: ``b""`` when nothing is ready, ``None`` at its end. Windows
    peeks (``PeekNamedPipe``) and reads at most what is there; the descriptor is binary, so no byte is translated."""
    fd = stream.fileno()
    if os.name != "nt":  # the same contract over POSIX pipes, for the portable tests
        import select

        return (os.read(fd, _exec._PIPE_CHUNK_BYTES) or None) if select.select([fd], [], [], 0)[0] else b""
    import _winapi
    import msvcrt

    try:
        ready = _winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd), 0)[0]
    except OSError as exc:
        if isinstance(exc, BrokenPipeError) or getattr(exc, "winerror", None) == 109:  # ERROR_BROKEN_PIPE: its end
            return None
        raise
    return (os.read(fd, min(int(ready), _exec._PIPE_CHUNK_BYTES)) or None) if ready else b""


def start_audited_stderr_drain(proc: subprocess.Popen, on_end: Callable[[], None], audit: Optional[ForwardAudit]
                               ) -> Tuple[Callable[[], str], threading.Thread]:
    """Keep the last 32 KiB of ``ssh.exe``'s stderr byte for byte (``surrogateescape``). With ``audit``, every byte is
    read through :meth:`ForwardAudit.pull` (judged, then kept) until the publication decision, polling the pipe every
    20 ms; then the drain reads on its own. The end of reading and its error are recorded in ``audit`` before the
    stream is closed or ``proc`` awaited. The POSIX master's drain (``peer_ssh_exec``) is not this one."""
    tail, lock = bytearray(), threading.Lock()

    def keep(chunk: bytes) -> None:
        with lock:
            _exec._append_tail(tail, chunk, _exec._STDERR_BUFFER_MAX_BYTES)

    def drain() -> None:
        stream, why = proc.stderr, ""
        try:
            if stream is not None and audit is not None:
                audit.attach(lambda: _read_ready(stream), keep)
                while (got := audit.pull()) is not None:
                    if not got:
                        time.sleep(0.02)
            for chunk in (iter(lambda: stream.read1(_exec._PIPE_CHUNK_BYTES), b"") if stream is not None else ()):
                keep(chunk)
        except Exception as exc:  # noqa: BLE001 - any failed read ends reading and is recorded, never a pass
            why = f"{type(exc).__name__}: {exc}"
        finally:
            if audit is not None:
                audit.feed(b"", why)
            if stream is not None:
                stream.close()
        _exec._quiet_wait(proc, 0.2)
        on_end()

    def snapshot() -> str:
        with lock:
            return tail.decode("utf-8", "surrogateescape")

    reader = threading.Thread(target=drain, name=f"peer-ssh-stderr-{proc.pid}", daemon=True)
    reader.start()
    return snapshot, reader


def classify_windows_ssh_failure(stderr: str, *, returncode: Optional[int] = None, was_up: bool = False,
                                 stage: str = "master") -> PeerSshFailure:
    """Win32 OpenSSH wording first, then the shared classification; both read the attempt's failing phase only (``-v``
    narrates every step; an agent explains only a refusal after the last successful sign-in)."""
    _, auth = _exec._failing_phase(stderr or "")
    agent = "error connecting to agent" in auth or "communication with agent failed" in auth
    if agent and "permission denied (" in auth:
        return PeerSshFailure(_exec.REASON_AUTH_REQUIRED, "agent_unavailable", _exec._compact_stderr_detail(stderr),
                              returncode, utc_now_iso())
    return classify_ssh_failure(stderr, returncode=returncode, was_up=was_up, stage=stage)


def active_windows_ssh_owners() -> list[tuple[int, str]]:
    """``(pid, birth)`` of every live tunnel ``ssh.exe`` this installation owns (one-shot helpers carry no ``-R``)."""
    from ouroboros.peer_ssh import active_peer_ssh_pids

    birth = _platform().process_start_time
    return [(pid, born) for pid in active_peer_ssh_pids(helpers=False) if (born := birth(pid))]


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
            sock.sendall(b"HEAD / HTTP/1.1\r\nHost: peer.localhost\r\nConnection: close\r\n\r\n")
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
        self._ssh_version: Optional[Tuple[int, int]] = None
        self._spawn_door_port: Optional[int] = None  # the letters door the tunnel being spawned delivers to
        self._door_loan: Any = None  # that door's listener, lent to the ssh.exe being created until it exists

    def _registered_door_port(self) -> int:
        from ouroboros import peer_channel

        return int(peer_channel.door_status(self._drive_root).get("port") or 0)

    def _published_main_port(self) -> Optional[int]:
        from ouroboros.peer_door import main_server_port

        return main_server_port(self._drive_root)

    def _validate_configuration(self) -> Optional[PeerSshFailure]:
        from ouroboros.peer_link_store import PeerLinkError

        try:
            self._link16 = derive_link16(self._raw_link_id)
            validate_ssh_alias(self._raw_alias)
            self._remote_door_dir = self._checked_remote_door()
        except ValueError as exc:
            return PeerSshFailure(REASON_INVALID_CONFIG, "invalid_parameter", str(exc), occurred_at=utc_now_iso())
        if not callable(self._next_session_fn):
            return PeerSshFailure(REASON_INVALID_CONFIG, "invalid_session", "next_session must be callable",
                                  occurred_at=utc_now_iso())
        try:
            self._local_dir = peer_win_endpoint.verify_descriptor_dir(self._drive_root)
        except PeerLinkError as exc:  # a verified violation: the owner repairs the directory
            return PeerSshFailure(REASON_INVALID_CONFIG, "unsafe_local_dir", str(exc), occurred_at=utc_now_iso())
        except OSError:  # the check could not finish; each attempt repeats it before removing or publishing anything
            self._local_dir = peer_win_endpoint.descriptor_dir(self._drive_root)
        self._control_socket = None
        return check_socket_path_lengths(local_dir=self._local_dir, remote_door_dir=self._remote_door_dir,
                                         link16=self._link16, session="0" * 12, control_socket=None)

    def run_command(self, command: Sequence[str] | str, *, timeout_sec: float = 30.0) -> PeerSshCommandResult:
        """No ControlMaster to multiplex on Windows: callers fall back to a one-shot contained ``ssh.exe``."""
        return PeerSshCommandResult(255, "", "SSH commands run one-shot on Windows", False, REASON_SESSION_NOT_UP)

    def _resolve_ssh_executable(self) -> Optional[str]:
        found = resolve_windows_ssh_client(self._drive_root, explicit=self._ssh_executable,
                                           shutdown_begun=self._helper_stopping)
        self._ssh_bin, self._ssh_version = found or (None, None)
        return self._ssh_bin

    def _spawn_master(self, argv: list[str], env: dict[str, str]) -> subprocess.Popen:
        """A tunnel ``ssh.exe`` inherits its own handle to the letters door's listener when it is created: a loan
        listed alone (besides its std handles) in its ``PROC_THREAD_ATTRIBUTE_HANDLE_LIST``, released as soon as
        ``CreateProcess`` returned, before the Job and the resume. Without a loan no ``ssh.exe`` is created."""
        self._door_loan = _lend_door(int(self._spawn_door_port or 0))
        try:
            return super()._spawn_master(argv, env)
        finally:
            self._release_door_loan()

    def _release_door_loan(self) -> None:
        loan, self._door_loan = self._door_loan, None
        if loan is not None:
            loan.release()

    def _spawn_kwargs(self) -> dict[str, Any]:
        return {**windows_suspended_spawn_kwargs(), **(self._door_loan.popen_kwargs() if self._door_loan else {})}

    def _contain_spawned(self, proc: subprocess.Popen) -> None:
        self._release_door_loan()  # CreateProcess has returned: no later process can inherit the door from here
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
        return self._probe_channel(endpoint)

    def _probe_channel(self, endpoint: peer_win_endpoint.WindowsChannelEndpoint) -> Tuple[bool, str]:
        return probe_windows_channel(endpoint, self._probe_timeout_sec)

    def _fail(self, reason: str, subreason: str = "", detail: str = "") -> Tuple[None, None, None, None, PeerSshFailure]:
        return None, None, None, None, PeerSshFailure(reason, subreason, detail, occurred_at=utc_now_iso())

    def _abandon(self, proc: subprocess.Popen, failure: PeerSshFailure,
                 audit: Optional[ForwardAudit] = None) -> Tuple[None, None, None, None, Any]:
        """Stop this rise's ``ssh.exe`` (its audit retired: the drain reads on its own). While its exit is unconfirmed
        it stays the current process and the rise reports ``prior_master_alive``: no new spawn or port until it is
        gone (Revoke/Quit/Panic still see it)."""
        if audit is not None:
            audit.retire()
        if not self._teardown_master(proc, graceful=False):
            return None, None, None, None, _unsettled_master()
        return None, None, None, None, failure

    def _tunnel_options(self) -> dict[str, Any]:
        return {"allow_identity_agent": self._allow_identity_agent, "connect_timeout_sec": self._connect_timeout_sec,
                "server_alive_interval_sec": self._server_alive_interval_sec,
                "server_alive_count_max": self._server_alive_count_max, "client_version": self._ssh_version}

    def _config_forwards_failure(self, ssh_bin: str) -> Optional[PeerSshFailure]:
        # The tunnel's own options (ClearAllForwardings=no among them): a configured "yes" hides no forward.
        done = _run_helper(build_ssh_config_dump_argv(ssh_bin, alias=self._raw_alias, **self._tunnel_options()),
                           self._drive_root, self._check_timeout_sec, owner=self, shutdown_begun=self._helper_stopping)
        if not done.ok:
            return PeerSshFailure(done.reason or REASON_INVALID_CONFIG, "ssh_config_unreadable",
                                  _exec._compact_stderr_detail(done.stderr), done.returncode, utc_now_iso())
        if forwards := parse_config_forwards(done.stdout):
            return PeerSshFailure(REASON_SSH_CONFIG_FORWARDS, "config", "; ".join(forwards)[:400],
                                  occurred_at=utc_now_iso())
        return None

    def _establish_rise(self) -> Tuple[Any, Any, Any, Any, Optional[PeerSshFailure]]:
        if (previous := self._current_proc) is not None and not self._teardown_master(previous, graceful=False):
            return None, None, None, None, _unsettled_master()
        if _settle_prior_generation_masters(self._drive_root, link16=self._link16):
            return None, None, None, None, _unsettled_master()
        # As POSIX: the previous ssh.exe is settled, so this rise's own -V and -G helpers may run.
        self._master_retiring = False
        try:
            ssh_bin = self._resolve_ssh_executable()
        except _PROBE_REFUSALS as exc:
            return self._fail(*windows_spawn_failure(exc), str(exc))
        if not ssh_bin:
            return self._fail(REASON_SSH_NOT_FOUND, "", "Windows OpenSSH Client (ssh.exe) was not found")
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
                code = getattr(exc, "code", "invalid_session")  # a registry still unreadable refuses this attempt
                return self._fail(REASON_SESSION_CLOSED if code == "peer_links_unreadable" else REASON_INVALID_CONFIG,
                                  code, str(exc))
            self._last_issued_session, self._reusable_session = session, ""  # never reuse a Windows session
            self._rise_proc, self._rise_contained = None, "-"
            rise = self._rise_once(ssh_bin, session, door_port, main_port)
            failure = rise[4]
            self._log_rise(session, self._rise_proc,
                           "up" if failure is None else f"{failure.reason}/{failure.subreason}")
            if failure is None or failure.subreason != "local_port_taken":
                return rise
        return None, None, None, None, failure

    def _tunnel_plan(self, ssh_bin: str, session: str, local_port: int, door_port: int) -> TunnelPlan:
        remote_end = f"{self._remote_door_dir}/r-{self._link16}-{session}.sock"
        remote_door = f"{self._remote_door_dir}/door.sock"
        argv = build_windows_tunnel_argv(ssh_bin, alias=self._raw_alias, local_port=local_port,
                                         remote_door_sock=remote_door, remote_return_sock=remote_end,
                                         local_door_port=door_port, **self._tunnel_options())
        ours = windows_forward_lines(local_port=local_port, remote_door_sock=remote_door,
                                     remote_return_sock=remote_end, door_port=door_port)
        return TunnelPlan(argv, ForwardAudit(ours, local_port), remote_end, remote_door)

    def _rise_once(self, ssh_bin: str, session: str, door_port: int,
                   main_port: Optional[int]) -> Tuple[Any, Any, Any, Any, Optional[PeerSshFailure]]:
        try:
            local_port = _free_loopback_port((door_port, main_port))
        except OSError as exc:
            return self._fail(REASON_SESSION_CLOSED, "local_port_taken", str(exc))
        plan = self._tunnel_plan(ssh_bin, session, local_port, door_port)
        self._master_retiring, self._spawn_door_port = False, door_port  # the tunnel inherits this door's listener
        try:
            proc = self._spawn_master(plan.argv, _exec._build_ssh_env(self._drive_root))
        except FileNotFoundError:
            return self._fail(REASON_SSH_NOT_FOUND, "", "Windows OpenSSH Client (ssh.exe) was not found")
        except Exception as exc:  # noqa: BLE001 - custody wraps a typed spawn refusal in RuntimeError
            refusal = windows_spawn_refusal(exc, failed := self._current_proc)
            if failed is not None and failed.poll() is not None:  # its end is confirmed: it is no longer current
                self._current_proc = None
            return self._fail(refusal.peer_ssh_reason, refusal.peer_ssh_subreason, str(exc))
        self._rise_proc = proc
        self._rise_contained = "none" if getattr(proc, "_ouroboros_job", None) is None else "job"
        audit = plan.audit  # this attempt's own: every stderr line, judged as it is read
        raw, reader = self._start_stderr_drain(proc, audit)

        def snapshot() -> str:
            return _readable(raw())

        failure = self._await_tunnel(proc, raw, reader, local_port=local_port, audit=audit)
        if failure is not None:
            return self._abandon(proc, failure, audit)
        endpoint = peer_win_endpoint.WindowsChannelEndpoint(
            self._raw_link_id, session, session, local_port, proc.pid,
            str(_platform().process_start_time(proc.pid) or ""),
        )
        probe_ok, probe_err = (self._probe_channel(endpoint) if endpoint.ssh_birth
                               else (False, "the SSH process identity is unreadable"))
        if not probe_ok or proc.poll() is not None:
            reader.join(timeout=0.1)
            rc = proc.poll()
            return self._abandon(proc, classify_windows_ssh_failure(
                f"{probe_err}\n{snapshot()}".strip(), returncode=rc if rc is not None else 255, was_up=False,
                stage="master" if rc is not None else "probe"), audit)
        # Like the POSIX order: the return end only counts once the peer's letters door answered.
        if failure := self._await_reverse(proc, raw, audit) or self._publish_verdict(proc, raw, audit):
            return self._abandon(proc, failure, audit)
        self._endpoint = endpoint  # before publishing: a partial publish is still removed by its generation
        try:
            peer_win_endpoint.write_descriptor(self._drive_root, endpoint)
        except Exception as exc:  # noqa: BLE001 - PeerLinkError (lasting) or OSError (retried) while publishing
            return self._abandon(proc, PeerSshFailure(REASON_SESSION_CLOSED if isinstance(exc, OSError)
                                                      else REASON_INVALID_CONFIG, "descriptor_unwritable", str(exc),
                                                      occurred_at=utc_now_iso()))
        remote_end = plan.remote_end or f"127.0.0.1:{audit.state().allocated}"
        session_obj = PeerSshSession(self._raw_link_id, self._link16, session, self._raw_alias, endpoint.name,
                                     remote_end, f"127.0.0.1:{door_port}", plan.remote_door, "", proc.pid, utc_now_iso())
        return session_obj, proc, snapshot, reader, None

    def _start_stderr_drain(self, proc: subprocess.Popen, audit: Optional[ForwardAudit] = None
                            ) -> Tuple[Callable[[], str], threading.Thread]:
        """:func:`start_audited_stderr_drain`: byte-faithful for the forward audit; messages pass :func:`_readable`."""
        raw, reader = start_audited_stderr_drain(proc, self._wake_event.set, audit)
        self._stderr_thread = reader
        return raw, reader

    @staticmethod
    def _unconfirmed(why: str) -> PeerSshFailure:
        return PeerSshFailure(REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed",
                              f"could not confirm the forward list: {why}"[:400], occurred_at=utc_now_iso())

    @staticmethod
    def _unaudited(why: str) -> PeerSshFailure:
        """A failed attempt, retried with a new ``ssh.exe`` under the backoff: its audit could not finish."""
        return PeerSshFailure(REASON_SESSION_CLOSED, "audit_incomplete",
                              f"the forward audit could not finish: {why}"[:400], occurred_at=utc_now_iso())

    def _audit_failure(self, state: _AuditState, proc: subprocess.Popen) -> Optional[PeerSshFailure]:
        """A forward line not ours (well-formed: the config's own) or one it cannot read, or sshd's reply without
        ssh's request, refuse until the owner acts. An audit cut short (a line it could not judge, a read error,
        stderr ended) refuses only this attempt: ``None`` once ``ssh.exe`` exits within :data:`_ENDING_SEC`, for
        the caller to read its exit, else :meth:`_unaudited`."""
        if state.stray is not None:
            line, readable = state.stray
            if readable:
                return PeerSshFailure(REASON_SSH_CONFIG_FORWARDS, "verbose_audit", _readable(line)[:400],
                                      occurred_at=utc_now_iso())
            return self._unconfirmed(_readable(line))
        if state.unrequested:
            return self._unconfirmed("sshd answered for our return end without ssh's line requesting it")
        if not (state.lost or state.ended):
            return None
        deadline = time.monotonic() + _ENDING_SEC
        while proc.poll() is None and time.monotonic() < deadline:
            if self._should_exit():
                return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", occurred_at=utc_now_iso())
            self._stop_event.wait(0.02)
        if proc.poll() is not None:
            return None
        return self._unaudited(f"a stderr line could not be judged ({state.lost})" if state.lost
                               else "ssh.exe's stderr ended while it still runs")

    def _await_tunnel(self, proc: subprocess.Popen, snapshot: Callable[[], str], reader: threading.Thread, *,
                      local_port: int, audit: ForwardAudit) -> Optional[PeerSshFailure]:
        """Wait until ``127.0.0.1:local_port`` is listened on by exactly this ``ssh.exe`` while ``audit`` judges its
        stderr (``snapshot``, the drain's tail, only explains a failure)."""
        tcp = _platform().windows_tcp_owner
        deadline = time.monotonic() + self._connect_timeout_sec + self._forward_timeout_sec
        while time.monotonic() < deadline:
            if self._should_exit():
                return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", occurred_at=utc_now_iso())
            if (rc := proc.poll()) is not None:
                reader.join(timeout=0.5)
                return classify_windows_ssh_failure(_readable(snapshot()), returncode=rc, was_up=False, stage="master")
            state = audit.state()
            if failure := self._audit_failure(state, proc):
                return failure
            if state.port_taken:
                return PeerSshFailure(REASON_SESSION_CLOSED, "local_port_taken",
                                      _exec._compact_stderr_detail(_readable(snapshot())), occurred_at=utc_now_iso())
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
        return classify_windows_ssh_failure(_readable(snapshot()), returncode=proc.poll(), was_up=False,
                                            stage="startup_timeout")

    def _await_reverse(self, proc: subprocess.Popen, snapshot: Callable[[], str],
                       audit: ForwardAudit) -> Optional[PeerSshFailure]:
        """Wait for sshd's exact ``-R`` reply for our return socket after ssh's own line requesting it, both case kept
        (``ExitOnForwardFailure=no`` keeps ssh alive to report a refusal), read anywhere in this attempt. Each pass
        reads a snapshot of the audit and stops early on a refusal; :meth:`_publish_verdict` decides."""
        deadline = time.monotonic() + self._forward_timeout_sec
        while time.monotonic() < deadline and not self._should_exit():
            state = audit.state()
            if failure := self._audit_failure(state, proc):
                return failure
            if state.refusal:
                return classify_windows_ssh_failure(_readable(f"{state.refusal}\n{snapshot()}"), returncode=proc.poll(),
                                                    was_up=False, stage="forward")
            if proc.poll() is not None:
                return classify_windows_ssh_failure(_readable(snapshot()), returncode=proc.poll(), was_up=False,
                                                    stage="master")
            if state.confirmed:
                return None
            self._stop_event.wait(0.05)
        if self._should_exit():
            return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", occurred_at=utc_now_iso())
        return PeerSshFailure(REASON_SESSION_HUNG, "forward_timeout", "the reverse letter forward was not confirmed",
                              occurred_at=utc_now_iso())

    def _publish_verdict(self, proc: subprocess.Popen, snapshot: Callable[[], str],
                         audit: ForwardAudit) -> Optional[PeerSshFailure]:
        """The one decision that lets the descriptor out, over the audit's final state (:meth:`ForwardAudit.settle`):
        every byte read so far and every byte already in the pipe judged; a line read in part, or stderr still
        arriving, is awaited briefly, else refused. Any recorded fault, the end of stderr or a dead ``ssh.exe``
        refuses; the caller then tears the attempt down."""
        deadline = time.monotonic() + _PENDING_LINE_SEC
        while (state := audit.settle()) is None:
            if self._should_exit():
                return PeerSshFailure(REASON_SESSION_CLOSED, "stopped", "Stopped", occurred_at=utc_now_iso())
            if time.monotonic() >= deadline:
                return self._unaudited("a stderr line was still incomplete, or stderr still arriving, when the "
                                       "forward list was decided")
            self._stop_event.wait(0.02)
        if failure := self._audit_failure(state, proc):
            return failure
        if state.refusal:
            return classify_windows_ssh_failure(_readable(f"{state.refusal}\n{snapshot()}"), returncode=proc.poll(),
                                                was_up=False, stage="forward")
        if proc.poll() is not None:
            return classify_windows_ssh_failure(_readable(snapshot()), returncode=proc.poll(), was_up=False,
                                                stage="master")
        if not state.confirmed:  # sticky, so only a caller that skipped _await_reverse gets here
            return PeerSshFailure(REASON_SESSION_HUNG, "forward_timeout", "the reverse letter forward was not "
                                  "confirmed", occurred_at=utc_now_iso())
        return None

