"""Cross-platform process, locking, path, and runtime helpers."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import pathlib
import platform
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, List, Optional
from ouroboros import platform_lock_stamp
from ouroboros.platform_linux_abi import LinuxChild  # noqa: F401 — platform facade
from ouroboros.git_selection import keep_reached_git
from ouroboros.platform_darwin_abi import (  # noqa: F401 — platform facade
    app_location_labels, is_unstable_macos_app_path, local_boot_witness, start_token,
)
from ouroboros.platform_peer import local_connection_peer  # noqa: F401 — platform facade
from ouroboros.platform_win32_abi import windows_recovery_fixed_drive, windows_recovery_host  # noqa: F401 — platform facade
from ouroboros import platform_tcp_owner as windows_tcp_owner  # noqa: F401 — loopback TCP owner / owner-only paths
from ouroboros.platform_process_target import (  # noqa: F401 — platform facade
    capture_process_stop_target, observe_child_exit, retained_child_group, job_members_running, release_job_members,
    linux_process_stat, proc_start_ticks as _proc_start_ticks, windows_process_observation, signal_process,
    process_name, process_start_date, process_start_time_legacy, set_apart, still_running, end_measured,
    port_listeners, linux_process_children, windows_process_children, windows_end_process, windows_end_tree,
    windows_boot_id, windows_end_held, windows_end_owed, windows_tree_asked, windows_tree_owed, end_held_now,
    capture_tree_signals, kill_measured_tree, seen_ended, can_hold_children, hold_child, held_child, child_runs, child_births, HeldPid,
)

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

PATH_SEP = ";" if IS_WINDOWS else ":"
SHUTDOWN_SIGNALS = (signal.SIGINT, signal.SIGTERM)
WINDOWS_CREATE_SUSPENDED = getattr(subprocess, "CREATE_SUSPENDED", 0x4)
_PATH_BOOTSTRAPPED = False

# POSIX signal numbers -> names, the same on every platform. ``signal.Signals``
# knows only the host's own signals, so a child that died of SIGKILL would be
# named "SIG9" wherever the reader lacks that signal (Windows).
_POSIX_SIGNAL_NAMES = {1: "SIGHUP", 2: "SIGINT", 3: "SIGQUIT", 6: "SIGABRT", 9: "SIGKILL",
                       11: "SIGSEGV", 13: "SIGPIPE", 14: "SIGALRM", 15: "SIGTERM"}


def posix_signal_name(signum: int) -> str:
    """Name of a POSIX signal number (``SIGKILL``); ``SIG<n>`` when unknown."""
    number = int(signum)
    try:
        name = signal.Signals(number).name
    except ValueError:
        name = ""
    if not name or re.fullmatch(r"SIG\d+", name):
        name = _POSIX_SIGNAL_NAMES.get(number, name or f"SIG{number}")
    return name


def executable_name_candidates(name: str) -> List[str]:
    """Platform spellings for an executable stored in a known directory."""
    base = str(name or "").strip()
    return ([f"{base}.cmd", f"{base}.exe", f"{base}.bat", base] if IS_WINDOWS else [base]) if base else []


def local_zoneinfo():
    """Best-effort DST-aware local timezone: the IANA zone from ``TZ`` or
    ``/etc/localtime``, else the fixed offset (which drifts across DST)."""
    import datetime
    from zoneinfo import ZoneInfo

    tz_env = os.environ.get("TZ", "").strip()
    if tz_env:
        try:
            return ZoneInfo(tz_env)
        except Exception:
            log.debug("Invalid TZ env %r for local timezone", tz_env)
    try:
        link = os.readlink("/etc/localtime")
        if "zoneinfo/" in link:
            return ZoneInfo(link.split("zoneinfo/", 1)[1])
    except (OSError, ValueError):
        pass
    return datetime.datetime.now().astimezone().tzinfo or datetime.timezone.utc


def is_mount_point(path: pathlib.Path | str) -> bool:
    """Include Linux same-device bind/volume mounts that stat-based ismount misses.

    Linux's mountinfo names mounts in this process's namespace. An unreadable
    table raises OSError: callers about to move a directory must not guess."""
    target = pathlib.Path(path).resolve()
    if os.path.ismount(target):
        return True
    if not IS_LINUX:
        return False
    with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as mounts:
        return any(len(fields) >= 6 and re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]) == str(target)
                   for fields in map(str.split, mounts))


def is_container_env() -> bool:
    """Return whether explicit env or Docker sentinel indicates a container."""
    # /.dockerenv is Docker's Linux sentinel.
    return os.environ.get("OUROBOROS_CONTAINER") == "1" or (IS_LINUX and pathlib.Path("/.dockerenv").exists())


def bootstrap_process_path() -> list[str]:
    """Add existing common user tool directories to this process PATH once, ahead of it but not of a chosen Git."""
    global _PATH_BOOTSTRAPPED
    if _PATH_BOOTSTRAPPED:
        return []
    _PATH_BOOTSTRAPPED = True
    path = os.environ.get("PATH", "")
    if added := common_tool_directories(path):
        os.environ["PATH"] = PATH_SEP.join(keep_reached_git(added, [part for part in path.split(PATH_SEP) if part]))
    return added


def common_tool_directories(search_path: str) -> list[str]:
    """The existing common user tool directories (package managers, per-user installs) that the PATH value
    ``search_path`` lacks, in policy order: a GUI launch can inherit a system PATH without them. Changes nothing."""
    candidates: list[pathlib.Path] = []
    home = pathlib.Path.home()
    if IS_MACOS or IS_LINUX:
        candidates.extend(pathlib.Path(p) for p in (
            "/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin",
            "/usr/local/sbin", "/opt/local/bin",
        ))
        candidates.extend((
            home / ".local" / "bin", home / ".cargo" / "bin",
            home / ".npm-global" / "bin", home / "go" / "bin",
        ))
    if IS_WINDOWS:
        for name, default, *suffixes in (
            ("ProgramFiles", r"C:\Program Files", ("Git", "cmd"), ("nodejs",)),
            ("LOCALAPPDATA", "", ("Programs", "Git", "cmd")),
            ("APPDATA", "", ("npm",)),
            ("USERPROFILE", "", (".cargo", "bin")),
        ):
            if (text := os.environ.get(name, default)) and (base := pathlib.Path(text)).is_absolute():
                candidates.extend(base.joinpath(*parts) for parts in suffixes)

    existing = [part for part in search_path.split(PATH_SEP) if part]
    existing_norm = {str(pathlib.Path(part)).lower() if IS_WINDOWS else str(pathlib.Path(part)) for part in existing}
    added: list[str] = []
    for candidate in candidates:
        try:
            if not candidate.is_dir():
                continue
            text = str(candidate)
            norm = text.lower() if IS_WINDOWS else text
            if norm in existing_norm:
                continue
            existing_norm.add(norm)
            added.append(text)
        except OSError:
            continue
    return added


def request_native_attention(
    show_window: Optional[Callable[[], None]] = None, *, sound: bool = True,
) -> dict[str, object]:
    """Legacy attention bridge. macOS has no separate sound: notifications own it."""
    window_attention = ""
    if show_window is not None:
        try:
            show_window()
            window_attention = "launcher"
        except Exception as exc:
            log.debug("Native window attention failed: %s", exc)
    if not sound or IS_MACOS:
        if window_attention:
            return {"ok": True, "status": "window_only", "sound_played": False,
                    "window_attention": window_attention}
        return {"ok": False, "status": "unsupported", "reason": "no_window_attention"}
    try:
        if IS_WINDOWS:
            import winsound
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        elif IS_LINUX and (command := shutil.which("canberra-gtk-play")):
            proc = subprocess.run([command, "-i", "message-new-instant"], check=False,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
            if proc.returncode:
                raise RuntimeError(f"sound_exit_{proc.returncode}")
        elif not window_attention:
            return {"ok": False, "status": "unsupported", "reason": "no_system_attention_backend"}
        else:
            raise RuntimeError("no_system_sound_backend")
        result: dict[str, object] = {"ok": True, "status": "native_sound", "sound_played": True}
        if window_attention:
            result["window_attention"] = window_attention
        return result
    except Exception as exc:
        log.debug("Native attention sound failed: %s", exc)
        if window_attention:
            return {"ok": True, "status": "window_only", "sound_played": False,
                    "window_attention": window_attention, "sound_reason": type(exc).__name__}
        return {"ok": False, "status": "unavailable", "reason": type(exc).__name__}


def scrub_repo_from_pythonpath(env: dict[str, str], repo_dir: "str | pathlib.Path | None") -> dict[str, str]:
    """Copy of *env* without ``PYTHONPATH`` entries resolving to the system repo. An EXTERNAL-workspace command
    inheriting that entry resolves its own ``import web``/``server``/``ouroboros`` to OUROBOROS's modules;
    dropping ONLY the repo entry isolates the target (no-op without one)."""
    out = dict(env)
    raw = out.get("PYTHONPATH", "")
    if not raw or not repo_dir:
        return out
    try:
        repo_resolved = pathlib.Path(repo_dir).resolve(strict=False)
    except Exception:
        return out
    kept: list[str] = []
    for part in raw.split(os.pathsep):
        if not part:
            continue
        try:
            if pathlib.Path(part).resolve(strict=False) == repo_resolved:
                continue
        except Exception:
            pass
        kept.append(part)
    if kept:
        out["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        out.pop("PYTHONPATH", None)
    return out


def _lock_identity(target: "int | pathlib.Path") -> tuple:
    """``(ino, dev, mtime_ns)`` of a lock file by descriptor or path; ``()`` if gone."""
    try:
        info = os.fstat(target) if isinstance(target, int) else os.stat(str(target))
    except OSError:
        return ()
    return (info.st_ino, info.st_dev, info.st_mtime_ns)


# Contention retries; unsupported locks/ENOLCK select the recorded name tier.
# Other errors fail closed (ARCHITECTURE §1 "Platform substrate").
_LOCK_HELD_ERRNOS = frozenset({errno.EAGAIN, errno.EWOULDBLOCK})
_LOCK_UNSUPPORTED_ERRNOS = frozenset({errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS})
_WIN32_LOCK_ERRNOS = {33: errno.EAGAIN, 1: errno.ENOSYS, 50: errno.EOPNOTSUPP}  # violation = held; invalid function / not supported = no byte-range locks here
_KERNEL_LOCK_TIER: dict = {}  # lock directory -> (kernel locks enforced there, the errno that selected the name tier or None)
_KERNEL_LOCK_TIER_LOCK = threading.Lock()  # one probe per directory, one verdict for every thread


def kernel_file_locks_enforced(lock_path: pathlib.Path, *, known: Optional[tuple] = None, probe: bool = True) -> bool:
    """Probe/cache per directory. Restore a ``known=(tier, errno)`` after mount validation; clear with ``(None, None)``.
    ``probe=False`` skips the scratch write for readers ordered by SQLite; unsupported/ENOLCK uses name locking."""
    directory = os.path.realpath(str(pathlib.Path(lock_path).parent))
    with _KERNEL_LOCK_TIER_LOCK:
        if known is not None:
            _KERNEL_LOCK_TIER[directory] = known
        tier, refused = _KERNEL_LOCK_TIER.get(directory, (None, None))
        if tier is None and probe:
            probe_path = os.path.join(directory, f".kernel-lock-probe.{os.getpid()}.{time.time_ns()}")
            try:
                fd = os.open(probe_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            except OSError:
                log.debug("Cannot probe kernel lock support under %s", directory, exc_info=True)
                return True  # undecided: enforced now, probed again next time
            try:
                file_lock_exclusive_nb(fd)
                file_unlock(fd)
                tier, refused = True, None
            except OSError as exc:
                refused, tier = exc.errno, exc.errno not in _LOCK_UNSUPPORTED_ERRNOS and exc.errno != errno.ENOLCK
            finally:
                os.close(fd)
                try:
                    os.unlink(probe_path)
                except OSError:
                    log.debug("Kernel-lock probe %s left behind", probe_path, exc_info=True)
            if not tier:
                log.warning("Name-only locks under %s (errno %s)", directory, refused)
            _KERNEL_LOCK_TIER[directory] = (tier, refused)
    return tier is not False


_BIRTH_IN_STAMP = not sys.platform.startswith("linux")  # there each container numbers its processes for itself


def _birth(pid: int) -> str:
    from ouroboros.process_identity import own_kernel_birth, process_kernel_birth

    return own_kernel_birth() if pid == os.getpid() else process_kernel_birth(pid) or ""


def _owner_gone(pid: int, born: str) -> bool:
    """Only confirmed death or a different measured birth disproves a stamped owner."""
    from ouroboros.process_identity import different_birth

    return pid_provably_gone(pid) or (bool(born) and different_birth(_birth(pid), born))


def lock_owner_may_hold(path: pathlib.Path, fd: int) -> bool:
    """Display only. Read a newly opened sidecar without creating a probe file or reclaiming the lock."""
    pid, born, completed = platform_lock_stamp.read(os.read(fd, 512), windows=IS_WINDOWS)
    if pid and completed and kernel_file_locks_enforced(path, probe=False):
        with contextlib.suppress(OSError):
            file_lock_shared(fd, blocking=False)
            file_unlock(fd)
            return False
    return not pid or not _owner_gone(pid, born)


class _ClearPidOnRelease(int):
    __slots__ = ()  # Keep the acquisition policy without rechecking a path or tracking reusable fd numbers.


def acquire_exclusive_file_lock(
    lock_path: pathlib.Path,
    *,
    timeout_sec: float = 4.0,
    stale_sec: float = 90.0,
    metadata: str = "",
    poll_sec: float = 0.05,
    owner_aware_stale: bool = False,
    recover_released: bool = False,
    refuse_name_tier_errnos: frozenset = frozenset(),
    writable_stale_probe: bool = False,
    confirm_contention: bool = False,
    outcome: Optional[dict] = None,
) -> Optional[int]:
    """Both options recover completed, released kernel holds. Otherwise recover_released keeps age expiry
    and owner_aware_stale protects a stamped PID until proven gone. No recorded outcome means unknown.
    confirm_contention spaces the four Windows zero-time probes so a pending deletion can finish."""
    def report(reason, error=None):
        if outcome is not None:
            outcome.update(reason=reason, errno=getattr(error, "errno", None))
    report("unknown")
    lock_path = pathlib.Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    enforced = kernel_file_locks_enforced(lock_path)
    if not enforced and _KERNEL_LOCK_TIER.get(os.path.realpath(str(lock_path.parent)), (False, None))[1] in refuse_name_tier_errnos:
        log.warning("Name-tier lock refused by caller policy at %s: no lock taken", lock_path)
        return report("name_tier_refused")
    mark_owner = enforced and (owner_aware_stale or recover_released)
    stamp_birth = owner_aware_stale and (IS_WINDOWS or not enforced) and _BIRTH_IN_STAMP
    binary = getattr(os, "O_BINARY", 0)
    stamp = (metadata or f"pid={os.getpid()} ts={time.time()}\n").encode("utf-8", "backslashreplace")
    stamp, mark_slot = platform_lock_stamp.prepare(
        stamp, birth=_birth(os.getpid()) if stamp_birth else "", mark=mark_owner, windows=IS_WINDOWS)
    deadline = time.monotonic() + timeout_sec
    repeats = 4 if IS_WINDOWS and timeout_sec <= 0 else 0  # of an ambiguous refusal; a call that waits polls anyway
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY | binary, 0o644)
            try:  # Publish the PID before flock so a reclaimer need not judge a fresh file empty.
                written = platform_lock_stamp.write_all(fd, stamp)
            except Exception:
                written = False
                log.debug("Failed to write lock metadata to %s", lock_path, exc_info=True)
            try:
                if enforced:
                    file_lock_exclusive_nb(fd)
            except OSError as exc:
                if IS_WINDOWS and owner_aware_stale:
                    platform_lock_stamp.retire(fd)  # no hold, but a reader can keep the file alive
                if exc.errno not in _LOCK_HELD_ERRNOS:
                    release_exclusive_file_lock(lock_path, fd)  # ours, yet never a hold
                    log.warning("Kernel lock refused at %s (errno %s): no lock taken", lock_path, exc.errno)
                    return report("kernel_refused", exc)
            else:
                marked = mark_slot and written and platform_lock_stamp.complete(fd, mark_slot, windows=IS_WINDOWS)
                won, named = _lock_identity(fd)[:2], _lock_identity(lock_path)[:2]
                blind_creator = not enforced and (not won or not named)
                if owner_aware_stale and not marked and (IS_WINDOWS or blind_creator):
                    fd = _ClearPidOnRelease(fd)  # a Windows reader or failed admission can leave the name behind
                if won and won == named:
                    report("acquired")
                    return fd
                if not won or not named:
                    release_exclusive_file_lock(lock_path, fd)
                    log.warning("Lock identity unreadable at %s: no lock taken", lock_path.name)
                    return report("identity_unreadable")
            if IS_WINDOWS:  # a lock goes before its handle (see _win32_unlock)
                file_unlock(fd)
            os.close(fd)
            report("contention")  # A racing evictor locked or removed the new name.
        except (FileExistsError, PermissionError) as creation_error:
            permission_refused = isinstance(creation_error, PermissionError)
            report("permission" if permission_refused else "contention", creation_error if permission_refused else None)
            probe = evicting = winerror = None
            try:
                if (mark_owner and not IS_WINDOWS) or (enforced and writable_stale_probe):
                    with contextlib.suppress(PermissionError, IsADirectoryError):
                        probe = os.open(str(lock_path), os.O_RDWR | binary)  # NFS may require this for LOCK_EX.
                if probe is None:
                    probe = os.open(str(lock_path), os.O_RDONLY | binary)
                with contextlib.ExitStack() as probe_hold:
                    probe_hold.callback(os.close, probe)
                    if IS_WINDOWS:
                        probe_hold.callback(file_unlock, probe)
                    judged = _lock_identity(probe)
                    if not judged:
                        return report("identity_unreadable")
                    owner_pid, born, completed = platform_lock_stamp.read(os.read(probe, 512), windows=IS_WINDOWS)
                    stale = (time.time() - judged[2] / 1e9) > stale_sec
                    if owner_pid > 0 and mark_owner and completed:
                        stale = True  # still needs the same-file kernel lock below
                    elif owner_pid > 0 and owner_aware_stale:
                        stale = _owner_gone(owner_pid, born)
                    if stale and enforced:
                        try:
                            file_lock_exclusive_nb(probe)
                        except OSError as exc:  # never evict without the hold
                            if exc.errno not in _LOCK_HELD_ERRNOS:
                                log.warning("Kernel lock refused on stale %s (%s): no lock taken", lock_path, exc)
                                return report("kernel_refused", exc)
                            stale = False  # another live kernel hold
                    if stale:
                        if IS_WINDOWS:  # Windows cannot delete this open file; unlock before close.
                            probe_hold.close()
                        if evicting := (_lock_identity(lock_path) == judged):
                            lock_path.unlink()
                            continue  # only our own eviction outlives the deadline
            except Exception as exc:
                # A Windows delete can deny opens. A caller retrying only known holds needs a sharing violation
                # or a fresh create after that denial; ordinary callers keep polling through delete-pending.
                name_gone = isinstance(exc, FileNotFoundError) and (evicting or probe is None)  # not inside the probe
                deleting = probe is None and IS_WINDOWS and isinstance(exc, PermissionError)
                winerror = getattr(exc, "winerror", None) if evicting else None  # the deletion's; 32: open elsewhere
                permission_refused = permission_refused and name_gone and not evicting  # else the failure answers
                if deleting and confirm_contention and getattr(exc, "winerror", None) not in (32, 33):
                    permission_refused = True
                    report("permission", exc)
                elif deleting or winerror == 32 or (name_gone and not permission_refused):
                    report("contention", exc)
                elif not (IS_WINDOWS and permission_refused):  # there the create's own refusal stands
                    report("permission" if isinstance(exc, PermissionError) else "unknown", exc)
                    log.debug("Failed to inspect/remove stale lock %s", lock_path, exc_info=True)
            if (permission_refused or winerror == 5) and repeats:  # a deletion or a denial: only a new create tells
                repeats -= 1
                if confirm_contention:
                    time.sleep(0.02)  # leave a scheduler tick for the last handle to close, at most 80 ms in all
                continue
        except Exception as exc:
            log.warning("Failed to acquire lock at %s", lock_path, exc_info=True)
            return report("unknown", exc)
        if (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(poll_sec, remaining))
        if not time.monotonic() < deadline:  # contention polls only inside the deadline
            return None


def refresh_exclusive_file_lock(lock_path: pathlib.Path, lock_fd: Optional[int]) -> bool:
    """Extend only our inode's stale-age clock. False requires abandoning protected work."""
    if lock_fd is None:
        return False
    held = _lock_identity(lock_fd)
    if not held or held[:2] != _lock_identity(lock_path)[:2]:
        return False
    try:
        os.utime(lock_fd if os.utime in getattr(os, "supports_fd", ()) else str(lock_path))
    except OSError:
        log.debug("Failed to refresh lock %s", lock_path, exc_info=True)
        return False
    return True


def _unlink_lock_path(lock_path: pathlib.Path, held: Optional[tuple]) -> None:
    """Retry Windows sharing refusals, rechecking identity each time (None means path-only cleanup)."""
    deadline = time.monotonic() + 2.0
    while True:
        operation = "stat"
        try:
            if held is not None:
                named = lock_path.stat()
                if not held:
                    log.warning("Could not identify lock %s on release", lock_path.name)
                    return
                if (named.st_ino, named.st_dev) != held:
                    return
            operation = "unlink"
            os.unlink(str(lock_path))
            return
        except Exception as exc:
            if IS_WINDOWS and isinstance(exc, PermissionError) and time.monotonic() < deadline:
                time.sleep(0.005)
                continue
            if not isinstance(exc, FileNotFoundError):
                log.warning("Failed to %s lock file %s (winerror %s, errno %s)", operation, lock_path.name,
                            getattr(exc, "winerror", None), getattr(exc, "errno", None))
            return


def release_exclusive_file_lock(lock_path: pathlib.Path, lock_fd: Optional[int]) -> None:
    """Unlink our file under the POSIX hold or after unlock and close on Windows (ARCHITECTURE §1)."""
    lock_path = pathlib.Path(lock_path)
    if lock_fd is None:
        return
    held = _lock_identity(lock_fd)[:2]
    if isinstance(lock_fd, _ClearPidOnRelease):
        platform_lock_stamp.retire(lock_fd)
    if IS_WINDOWS:
        file_unlock(lock_fd)
    else:
        _unlink_lock_path(lock_path, held)
    try:
        os.close(lock_fd)
    except Exception as exc:
        log.warning("Failed to close lock file %s (errno %s)", lock_path.name, getattr(exc, "errno", None))
    if IS_WINDOWS:
        _unlink_lock_path(lock_path, held)


def unlink_lockfile(lock_path: pathlib.Path) -> None:
    """Best-effort cleanup for path-only locks whose fd was closed after acquire."""
    _unlink_lock_path(pathlib.Path(lock_path), None)


def open_path_external(path: pathlib.Path) -> "subprocess.Popen | None":
    """Open a local path with the platform default application; the started helper's exit says whether there was one."""

    target = pathlib.Path(path)
    if IS_MACOS:
        return subprocess.Popen(["open", str(target)])
    if IS_WINDOWS:
        return os.startfile(str(target))  # type: ignore[attr-defined]  # raises when nothing opens it
    from ouroboros.desktop_media import host_environment

    return subprocess.Popen(["xdg-open", str(target)], env=host_environment())


def windows_process_search_paths() -> tuple[str, str, str, str, str | None] | None:
    """Current Windows process's executable path, cwd, system and Windows directories, and native PATH.

    Callers select this only for Windows. A failed observation returns None, not an empty directory set.
    """
    with contextlib.suppress(ImportError, OSError):
        import win32api
        with contextlib.suppress(win32api.error):
            return (win32api.GetModuleFileName(0), os.getcwd(), win32api.GetSystemDirectory(),
                    win32api.GetWindowsDirectory(), win32api.GetEnvironmentVariable("PATH"))
    return None


def ensure_windows_user_path(path: pathlib.Path) -> None:
    """Add a directory to the current Windows user's PATH and notify shells."""
    if not IS_WINDOWS:
        return
    import winreg  # type: ignore[import-not-found]

    path_text = str(path)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
        try:
            current, value_type = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current, value_type = "", winreg.REG_EXPAND_SZ
        parts = [p for p in str(current).split(";") if p]
        if any(p.lower() == path_text.lower() for p in parts):
            return
        updated = ";".join(parts + [path_text])
        winreg.SetValueEx(key, "Path", 0, value_type, updated)
    _broadcast_windows_environment_change()


def _broadcast_windows_environment_change() -> None:
    if not IS_WINDOWS:
        return
    try:
        result = ctypes.c_ulong()
        # HWND_BROADCAST, WM_SETTINGCHANGE, SMTO_ABORTIFHUNG
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 5000, ctypes.byref(result))
    except Exception:
        pass


def _hidden_run(command: list[str], **kwargs):
    return subprocess.run(command, **merge_hidden_kwargs(kwargs))


# PID file locking.
_lock_fd: Any = None


def pid_lock_acquire(path: str) -> bool:
    """Exclusive PID lock; a loser closes its fd and never truncates the holder's PID (second-launch signal)."""
    global _lock_fd
    fd_obj = None
    try:
        fd_obj = open(path, "a")
        file_lock_exclusive_nb(fd_obj.fileno())
        fd_obj.truncate(0)
        fd_obj.write(str(os.getpid()))
        fd_obj.flush()
        # Promote to global only after lock and PID write both succeed.
        _lock_fd = fd_obj
        return True
    except OSError:
        if fd_obj is not None:
            with contextlib.suppress(Exception):
                fd_obj.close()
        return False


def pid_lock_release(path: str) -> None:
    """Release the PID lock."""
    global _lock_fd
    if _lock_fd is None:
        return  # already released, or another launcher owns the new PID file
    with contextlib.suppress(Exception):
        file_unlock(_lock_fd.fileno())
    with contextlib.suppress(Exception):
        _lock_fd.close()
    _lock_fd = None
    with contextlib.suppress(Exception):
        os.unlink(path)


# File locking.

def file_lock_exclusive(fd: int) -> None:
    """Acquire an exclusive (write) lock on a file descriptor. Blocks."""
    _file_lock(fd, exclusive=True, blocking=True)


def file_lock_shared(fd: int, *, blocking: bool = True) -> None:
    """Acquire a shared (read) lock; a non-blocking attempt raises OSError if unavailable."""
    _file_lock(fd, exclusive=False, blocking=blocking)


def file_lock_exclusive_nb(fd: int) -> None:
    """Try to acquire an exclusive lock, non-blocking. Raises OSError on failure."""
    _file_lock(fd, exclusive=True, blocking=False)


def _file_lock(fd: int, *, exclusive: bool, blocking: bool) -> None:
    if IS_WINDOWS:
        _win32_lock(fd, exclusive=exclusive, blocking=blocking)
    else:
        import fcntl
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | (0 if blocking else fcntl.LOCK_NB))


def file_unlock(fd: int) -> None:
    """Release a file lock."""
    if IS_WINDOWS:
        _win32_unlock(fd)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


def pid_is_alive(pid: int) -> bool:
    """Observe process presence; access denial remains alive, not signal authority. Windows probes
    OpenProcess/GetExitCodeProcess, never os.kill(pid, 0): there signal 0 is CTRL_C_EVENT, delivered to the pid's
    whole console group. An unexplained Windows open failure reads as dead here, never as provably gone."""
    if pid <= 0:
        return False
    if IS_WINDOWS:
        return _windows_process_state(pid) in {"running", "denied", "unreadable"}
    return not pid_provably_gone(pid)  # EPERM: it exists and refuses us


def signal_pid(pid: int, signum: int = 0) -> bool:
    """POSIX: deliver ``signum`` (0 only probes); False when it cannot. Delivery proves no identity."""
    try:
        os.kill(pid, signum)
    except OSError:
        return False
    return True


# Typed ``deliver_signal`` outcomes: delivery proves no identity and no exit; only ``absent`` (ESRCH) means gone.
SIGNAL_SENT, SIGNAL_ABSENT, SIGNAL_DENIED = "sent", "absent", "denied"
SIGNAL_FAILED, SIGNAL_UNSUPPORTED = "failed", "unsupported"


def deliver_signal(pid: int, *, graceful: bool, birth: str = "") -> str:
    """Send TERM (``graceful``) or KILL to ONE POSIX pid, never to a group; to a ``HeldPid`` by its descriptor alone.
    ``denied`` (EPERM: it exists and refuses us) and ``failed`` (any other OSError) are unknowns the scope reaper
    discloses, never counts as ended. Windows only forces the end of who bears ``birth``; else ``unsupported``."""
    if IS_WINDOWS:
        return windows_end_process(pid, birth) if birth and not graceful else SIGNAL_UNSUPPORTED
    if pid <= 1 or pid == os.getpid():
        return SIGNAL_FAILED
    sig = signal.SIGTERM if graceful else signal.SIGKILL
    try:
        pid.ask(sig) if isinstance(pid, HeldPid) else os.kill(int(pid), sig)
    except OSError as exc:
        return {errno.ESRCH: SIGNAL_ABSENT, errno.EPERM: SIGNAL_DENIED}.get(exc.errno, SIGNAL_FAILED)
    return SIGNAL_SENT


def pid_provably_gone(pid: int) -> bool:
    """Positive absence only (#1554): POSIX ESRCH; Windows no such pid (ERROR_INVALID_PARAMETER) or a readable
    exit code. Access denial, EPERM and every unexplained error are not death; a zombie is the caller's question."""
    if pid <= 0:
        return True
    if IS_WINDOWS:
        return _windows_process_state(pid) in {"no_such_pid", "exited"}
    try:
        os.kill(pid, 0)
        return False
    except OSError as exc:
        return isinstance(exc, ProcessLookupError)


# Windows locking via LockFileEx: unlike msvcrt.locking(), works on empty files.

# Keep mandatory LockFileEx bytes beyond the readable owner stamp.
# Range/release rationale: ARCHITECTURE §1 "Platform substrate".
_WIN32_LOCK_OFFSET = 0x7FFFFFFF00000000
_WIN32_LOCK_LENGTH = 1


def _win32_lock(fd: int, *, exclusive: bool = True, blocking: bool = True) -> None:
    """Lock the fixed out-of-stamp byte range with LockFileEx (including empty files)."""
    import ctypes
    import msvcrt as _msvcrt

    _LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
    _LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

    hfile = _msvcrt.get_osfhandle(fd)
    flags = (_LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0) | (0 if blocking else _LOCKFILE_FAIL_IMMEDIATELY)

    ov = _OVERLAPPED()
    ov.Offset, ov.OffsetHigh = _WIN32_LOCK_OFFSET & 0xFFFFFFFF, _WIN32_LOCK_OFFSET >> 32
    if not _kernel32.LockFileEx(hfile, flags, 0, _WIN32_LOCK_LENGTH, 0, ctypes.byref(ov)):
        raise _win32_lock_error(ctypes.get_last_error())


def _win32_lock_error(err: int) -> OSError:
    """Map contention/unsupported Win32 codes explicitly; preserve all other errors.

    Four-argument OSError derives errno from winerror, hence the explicit mapping."""
    code = _WIN32_LOCK_ERRNOS.get(err)
    if code is None:
        return OSError(0, f"LockFileEx failed (error {err})", None, err)
    refused = OSError(code, f"LockFileEx refused (error {err})")
    refused.winerror = err  # kept for diagnostics; the errno carries the verdict
    return refused


def _win32_unlock(fd: int) -> None:
    """Release the fixed range best-effort before closing the handle.

    Rebuild OVERLAPPED; no recycled-fd map. ERROR_NOT_LOCKED needs no recovery."""
    import ctypes
    import msvcrt as _msvcrt

    ov = _OVERLAPPED()
    ov.Offset, ov.OffsetHigh = _WIN32_LOCK_OFFSET & 0xFFFFFFFF, _WIN32_LOCK_OFFSET >> 32
    with contextlib.suppress(Exception):
        _kernel32.UnlockFileEx(_msvcrt.get_osfhandle(fd), 0, _WIN32_LOCK_LENGTH, 0, ctypes.byref(ov))


# Process management.

def request_process_tree_kill(proc, *, job_handle=None, exit_code: int = 1) -> dict:
    """Issue native termination now, to a live owner's Popen or a custody-validated target: no wait, descendant scan or
    disk. ``exit_code``: what Windows ends the Job or held root HANDLE with. The receipt proves a request, no exit."""
    pinned = isinstance(proc, dict)
    pid = int(proc["pid"] if pinned else proc.pid)
    result = {"pid": pid, "requested": False, "scope": "process"}
    try:
        if pid <= 0 or pid == os.getpid():
            raise ValueError("refusing current/invalid process")
        if not pinned and getattr(proc, "_ouroboros_stop_socket", None) is not None:
            return proc._ouroboros_stop_request()
        if not pinned and "_ouroboros_group_held" in vars(proc):
            return {**result, "scope": "group", "requested": retained_child_group(proc, kill=True)}
        if IS_WINDOWS:
            if (job_handle := job_handle if pinned or job_handle is not None
                    else vars(proc).get("_ouroboros_job")) is not None:  # a tracked child's own Job
                result["scope"] = "job"
                if not (problem := terminate_job(job_handle, exit_code)):
                    return {**result, "requested": True}
                result.update(scope="process", error=problem)  # still request the known root
            import _winapi
            handle = proc["handle"] if pinned else getattr(proc, "_handle", None)
            _winapi.TerminateProcess(handle if handle is not None else proc._popen._handle, exit_code)
        elif pinned and IS_MACOS:  # no handle signals here: the captured birth, read again now, stands for one
            if not proc["birth"] or start_token(pid) != proc["birth"]:
                raise ProcessLookupError("the captured process no longer holds this PID")
            os.kill(pid, signal.SIGKILL)
        elif pinned:
            signal_process(proc["handle"].fileno(), signal.SIGKILL)
        elif (child := held_child(proc)) is not None:  # Panic can see a worker before its stop socket is attached
            child.kill()
        else:
            if (proc.poll() if hasattr(proc, "poll") else proc.exitcode) is not None:
                raise ProcessLookupError("owned child already exited")
            pgid = os.getpgid(pid)
            if pgid == pid and pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
                result["scope"] = "group"
            else:
                os.kill(pid, signal.SIGKILL)
        result["requested"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def kill_process_tree(proc: subprocess.Popen, *, exclude_pids: "set[int] | None" = None, wait: float = 0.0) -> None:
    """Capture then kill; retain caller-selected branches (selective PIDs on Windows). ``wait``: seconds for a held
    child's handle that another thread is reading, which refuses the kill otherwise."""
    held = vars(proc)
    if "_ouroboros_group_held" in held:
        if not exclude_pids and proc.pid > 0:
            retained_child_group(proc, kill=True, wait=wait)  # an absent/unknown witness never falls back to a numeric PID/group
    elif IS_WINDOWS and not exclude_pids and (held.get("_ouroboros_job") is not None
                                             or held.get("_ouroboros_containment_attempted")):
        request_process_tree_kill(proc)  # Job failure falls back only to the owned process HANDLE
    else:
        kill_pid_tree(proc.pid, exclude_pids=exclude_pids, include_process_group=True)


def terminate_process_tree(proc: subprocess.Popen) -> None:
    """Gracefully terminate a subprocess and its process tree, a held child's group even after its root's exit; a child
    in the caller's own group gets SIGTERM alone."""
    if "_ouroboros_group_held" in vars(proc):
        if not retained_child_group(proc, term=True, wait=1.0) and proc.poll() is None:
            proc.terminate()  # nothing vouches for its group now; the live root itself is this process's own child
    elif IS_WINDOWS or (pgid := process_group_id(proc.pid)) == current_process_group_id():
        proc.terminate()
    elif pgid:
        terminate_process_group_id(pgid)


def terminate_process_group_id(pgid: int, *, exclude_pids: "set[int] | None" = None) -> bool:
    """Request graceful Unix group termination; True confirms the signal request, never exit."""
    return _signal_process_group(pgid, "SIGTERM", exclude_pids)


def kill_process_group_id(pgid: int, *, exclude_pids: "set[int] | None" = None) -> bool:
    """Request a Unix group kill; True confirms the signal request, never exit."""
    return _signal_process_group(pgid, "SIGKILL", exclude_pids)


def _signal_process_group(pgid: int, signal_name: str, exclude_pids: "set[int] | None") -> bool:
    if IS_WINDOWS or _group_has_spared_process(pgid, exclude_pids):
        return False
    try:
        os.killpg(int(pgid), getattr(signal, signal_name))  # by name: Windows has no SIGKILL
        return True
    except (ProcessLookupError, PermissionError, OSError, ValueError):
        return False


def process_group_id(pid: int, *, gone: Any = 0, denied: Any = 0) -> Any:
    """Return Unix process group id for ``pid`` or ``gone``/``denied`` when unavailable."""
    if IS_WINDOWS:
        return gone
    try:
        return int(os.getpgid(int(pid)))
    except (OSError, ValueError) as exc:
        return denied if isinstance(exc, PermissionError) else gone


def process_group_is_alive(pgid: int) -> bool:
    """Return whether a Unix process group still has at least one member."""
    if IS_WINDOWS or int(pgid or 0) <= 0:
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except OSError:
        return True  # denial or another read failure does not prove the group empty


def current_process_group_id() -> int:
    """Return the current Unix process group id or 0 when unavailable."""
    if IS_WINDOWS:
        return 0
    try:
        return int(os.getpgrp())
    except (PermissionError, OSError, ValueError):
        return 0


def _group_has_spared_process(pgid: int, roots: "set[int] | None") -> bool:
    return any(process_group_id(p) == pgid for root in roots or ()
               for p in [root, *collect_descendant_pids(root)])


_BOOT_ID = ""  # Full hex once read; retry transient failures, never downgrade.


def _proc_boot_id() -> str:
    global _BOOT_ID
    if not _BOOT_ID:
        try:
            _BOOT_ID = pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip().replace("-", "")
        except (OSError, ValueError):
            pass  # A transient failure must not abort a custody sweep; retry next time.
    return _BOOT_ID


def process_start_time(pid: int) -> str:
    """Birth token: Linux boot-qualified ticks, the macOS kernel's own start, Windows FILETIME; ``ps``'s date only where
    none of them answers. What each can prove, and the downgrade field: ARCHITECTURE §1 "Platform substrate"."""
    if pid <= 0:
        return ""
    if IS_WINDOWS:
        return _windows_process_start_time(pid)
    if not (ticks := _proc_start_ticks(pid)):  # no /proc here (macOS, BSD)
        return start_token(pid) or process_start_date(pid)
    if boot := _proc_boot_id():
        return f"{ticks}.{boot}"
    return process_start_date(pid) or f"{ticks}."  # ps failed too


def process_command(pid: int) -> str:
    """Return the live command line, canonically quoting native Windows argv."""
    if IS_WINDOWS:
        try:
            import psutil

            return subprocess.list2cmdline(psutil.Process(int(pid)).cmdline())
        except Exception:
            return ""
    try:
        # BSD ps needs -ww to retain long packaged interpreter/script argv.
        result = subprocess.run(["ps", "-ww", "-p", str(int(pid)), "-o", "command="],
                                capture_output=True, text=True, timeout=3)
        return result.stdout.strip()
    except Exception:
        return ""


def force_kill_pid(pid: int) -> bool | None:
    """Force-kill a single process by positive PID; ignore nonpositive targets. False: POSIX did not deliver it."""
    if pid <= 0:
        return None
    if IS_WINDOWS:
        with contextlib.suppress(Exception):
            _hidden_run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=10)
        return None
    return signal_pid(pid, getattr(signal, "SIGKILL", 9))  # spelled portably: a test may drive this branch on Windows


def kill_pid_tree(pid: int, exclude_pids: "set[int] | None" = None, *,
                  include_process_group: bool = False, birth: "str | None" = None,
                  left: "dict[int, str] | None" = None, force: bool = True, child=None) -> bool | None:
    """Ignore nonpositive roots; PID callers kill selectively, Popen also uses unspared groups. The answer is the root's
    own (``force_kill_pid``). On Windows ``taskkill /T`` follows a dead parent's number to whoever has it now: one of
    known birth ends by ``windows_end_tree``. A recorded POSIX root (``birth``, "" unread): ``kill_measured_tree``."""
    if pid <= 0:
        return None
    if birth is not None and not IS_WINDOWS:
        return kill_measured_tree(pid, birth, exclude_pids, group=include_process_group, left=left, force=force,
                                  child=child)
    if IS_WINDOWS and not exclude_pids:
        with contextlib.suppress(Exception):
            _hidden_run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, timeout=10)
        return None

    targets, spared = _tree_kill_targets(pid, exclude_pids)
    if include_process_group and not IS_WINDOWS:
        pgid = process_group_id(pid)
        # A child left in the caller's own group dies by PID below: a killpg there would kill the caller (#2353).
        if pgid > 0 and pgid != current_process_group_id() and not any(process_group_id(p) == pgid for p in spared):
            kill_process_group_id(pgid)
    delivered = None
    for dpid in targets:  # the root last
        delivered = force_kill_pid(dpid)
    return delivered


def _tree_kill_targets(pid: int, exclude_pids: "set[int] | None",
                       unread: "list[int] | None" = None) -> tuple[list[int], set[int]]:
    """Capture before signalling; a spared root keeps its entire branch alive. ``unread`` gains the root when the table
    could not be read: whoever is named then was found one by one, and others may be missing."""
    exclude = {int(p) for p in (exclude_pids or ())}
    children = _process_children()
    if children is None and unread is not None:
        unread.append(pid)
    descendants = _snapshot_descendants(pid, children)
    spared = exclude | {p for root in exclude for p in _snapshot_descendants(root, children)}
    return [p for p in [*descendants, pid] if p not in spared], spared


def _process_children() -> dict[int, list[int]] | None:
    """One PID/PPID snapshot per walk; unavailable POSIX snapshots retain pgrep. A Linux without ``ps`` has ``/proc``."""
    if IS_WINDOWS:
        return windows_process_children()
    children: dict[int, list[int]] = {}
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid="],
                             capture_output=True, text=True, timeout=3, check=True)
        for line in out.stdout.splitlines():
            pid, parent = map(int, line.split())
            if pid <= 0 or parent < 0:
                return None
            children.setdefault(parent, []).append(pid)
        return children or None
    except Exception:
        return linux_process_children() if IS_LINUX else None


def _snapshot_descendants(pid: int, children: dict[int, list[int]] | None) -> list[int]:
    """Children before parents, excluding the root itself."""
    result: list[int] = []
    if children is None:
        _collect_descendants(pid, result)
        return result
    seen = {pid}

    def visit(parent: int) -> None:
        for child in children.get(parent, ()):
            if child not in seen:
                seen.add(child)
                visit(child)
                result.append(child)

    visit(pid)
    return result


def _collect_descendants(pid: int, result: list[int]) -> None:
    """Recursively collect all descendant PIDs via pgrep."""
    try:
        out = subprocess.run(["pgrep", "-P", str(pid)],
                             capture_output=True, text=True, timeout=3)
        for child_pid in map(int, out.stdout.split()):
            _collect_descendants(child_pid, result)
            result.append(child_pid)
    except Exception:
        pass


def collect_descendant_pids(pid: int, *, exclude_pids: "set[int] | None" = None) -> List[int]:
    """Descendant PIDs in postorder, excluding retained branches when requested."""
    if exclude_pids:
        targets, _ = _tree_kill_targets(int(pid), exclude_pids)
        return [target for target in targets if target != int(pid)]
    try:
        return _snapshot_descendants(int(pid), _process_children())
    except (TypeError, ValueError):
        if IS_WINDOWS:
            raise
        return []


def tcp_keepalive_socket_options() -> List[tuple]:
    """Platform-guarded TCP keepalive options from config; unknown options are omitted.

    Dead-socket rationale and per-platform fallback: ARCHITECTURE §6 transport."""
    import socket

    from ouroboros.config import TCP_KEEPALIVE_IDLE_SEC, TCP_KEEPALIVE_INTERVAL_SEC, TCP_KEEPALIVE_PROBE_COUNT

    options: List[tuple] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    idle_name = "TCP_KEEPIDLE" if IS_LINUX else ("TCP_KEEPALIVE" if IS_MACOS else "")
    if not idle_name:
        return options
    for name, value in ((idle_name, TCP_KEEPALIVE_IDLE_SEC), ("TCP_KEEPINTVL", TCP_KEEPALIVE_INTERVAL_SEC),
                        ("TCP_KEEPCNT", TCP_KEEPALIVE_PROBE_COUNT)):
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return options


# Embedded Python paths.

def direct_python_command(command: List[str], *, windows: bool = IS_WINDOWS, executable: str = sys.executable,
                          base: str = getattr(sys, "_base_executable", "") or sys.executable,
                          ) -> tuple[list[str], dict[str, str]]:
    """Start the interpreter itself when its PID owns the session. A Windows venv
    redirector adds a child; launch the base with the venv marker as in CPython's
    multiprocessing (bpo-35797), preserving the venv and the measured PID."""
    if (windows and command and os.path.normcase(command[0]) == os.path.normcase(executable)
            and os.path.normcase(base) != os.path.normcase(executable)):
        return [base, *command[1:]], {"__PYVENV_LAUNCHER__": executable}
    return list(command), {}


def embedded_python_candidates(base_dir: pathlib.Path) -> List[pathlib.Path]:
    """Return candidate embedded python-build-standalone paths."""
    root = base_dir / "python-standalone"
    if IS_WINDOWS:
        return [root / "python.exe", root / "python3.exe"]
    return [root / "bin" / "python3", root / "bin" / "python"]


EMBEDDED_PYTHON_DIR_NAME = "python-standalone"


def interpreter_is_embedded(interpreter: str) -> bool:
    """True when ``interpreter`` is the packaged ``python-standalone`` runtime."""
    try:
        return EMBEDDED_PYTHON_DIR_NAME in pathlib.Path(interpreter).resolve().parts
    except (OSError, ValueError):
        return False


def pip_install_target_args(interpreter: str) -> List[str]:
    """Use the embedded interpreter's userbase; never add --user for a dev venv.

    Bundle-signature and target policy: ARCHITECTURE §1 CLI / Headless Boundary."""
    invocation = pathlib.Path(interpreter)
    if invocation.parent.name.lower() in {"bin", "scripts"} and (
        invocation.parent.parent / "pyvenv.cfg"
    ).is_file():
        return []  # Resolve only after Python's lexical venv selection is known.
    return ["--user"] if interpreter_is_embedded(interpreter) else []


def project_venv_python(project_root: pathlib.Path) -> str:
    """Return the executable for a valid project ``.venv`` on this platform. Keep the lexical venv path (rather
    than resolving its symlink) so Python discovers the adjacent ``pyvenv.cfg`` and activates the environment."""
    env_root = pathlib.Path(project_root) / ".venv"
    if not (env_root / "pyvenv.cfg").is_file():
        return ""
    candidates = ((env_root / "Scripts" / "python.exe",) if IS_WINDOWS
                  else (env_root / "bin" / "python", env_root / "bin" / "python3"))
    for candidate in candidates:
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return os.path.abspath(os.fspath(candidate))
        except OSError:
            continue
    return ""


def embedded_node_candidates(base_dir: pathlib.Path) -> List[pathlib.Path]:
    """Return candidate bundled Node.js runtime paths."""
    if IS_WINDOWS:
        return [base_dir / "node-standalone" / "node.exe"]
    return [base_dir / "node-standalone" / "bin" / "node"]


def node_distribution_platform() -> str:
    """Return the Node.js archive platform key supported by Ouroboros."""
    machine = platform.machine().strip().lower()
    architecture = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine, "")
    if IS_WINDOWS:
        return "win32-x64" if architecture == "x64" else ""
    if IS_MACOS and architecture:
        return f"darwin-{architecture}"
    if IS_LINUX and architecture:
        return f"linux-{architecture}"
    return ""


def embedded_ripgrep_candidates(base_dir: pathlib.Path) -> List[pathlib.Path]:
    """Return candidate bundled ripgrep paths."""
    if IS_WINDOWS:
        return [base_dir / "ripgrep-standalone" / "rg.exe"]
    return [base_dir / "ripgrep-standalone" / "bin" / "rg"]


BUNDLE_DIR_ENV = "OUROBOROS_BUNDLE_DIR"


def bundled_resource_ancestor_bases(executable: "str | pathlib.Path | None" = None) -> List[pathlib.Path]:
    """Recover bundle roots from embedded-interpreter ancestors for older launchers.

    Search Resources/_internal too; managed checkout is not the packaged root."""
    try:
        start = pathlib.Path(executable or sys.executable).resolve()
    except (OSError, ValueError):
        return []
    found: List[pathlib.Path] = []
    chain = [start.parent, *start.parents]
    for ancestor in chain:
        if ancestor.name == EMBEDDED_PYTHON_DIR_NAME:
            found.append(ancestor.parent)
        for child_name in ("Resources", "_internal"):
            candidate = ancestor / child_name
            try:
                if any(path.is_file() for path in embedded_python_candidates(candidate)):
                    found.append(candidate)
            except OSError:
                continue
    return found


def bundled_resource_bases() -> List[pathlib.Path]:
    """Resource lookup SSOT: explicit bundle root, frozen root, ancestors, source.

    Managed child and old-launcher rationale: ARCHITECTURE §1 CLI / Headless Boundary."""
    bases: List[pathlib.Path] = []
    env_base = str(os.environ.get(BUNDLE_DIR_ENV) or "").strip()
    if env_base:
        bases.append(pathlib.Path(env_base))
    frozen_base = getattr(sys, "_MEIPASS", None)
    if frozen_base:
        bases.append(pathlib.Path(frozen_base))
    bases.extend(bundled_resource_ancestor_bases())
    bases.append(pathlib.Path(__file__).resolve().parent.parent)
    unique: List[pathlib.Path] = []
    seen = set()
    for base in bases:
        try:
            key = base.resolve()
        except OSError:
            key = base
        if key in seen:
            continue
        seen.add(key)
        unique.append(base)
    return unique


def _resolve_bundled_payload(candidates_for: Callable[[pathlib.Path], List[pathlib.Path]]) -> Optional[str]:
    """First existing candidate across the bundle bases, or None."""
    for base in bundled_resource_bases():
        for candidate in candidates_for(base):
            try:
                if candidate.is_file():
                    return str(candidate)
            except OSError:
                continue
    return None


def resolve_bundled_node() -> Optional[str]:
    """The pin's Node (shipped, prepared, or exact at any base), else None (``node_runtime.reviewed_host_node``)."""
    from ouroboros.node_runtime import reviewed_host_node
    return reviewed_host_node(_resolve_bundled_payload(embedded_node_candidates))


def resolve_bundled_ripgrep() -> Optional[str]:
    """Return the bundled rg path if present."""
    return _resolve_bundled_payload(embedded_ripgrep_candidates)


def get_system_memory() -> str:
    """Return total system memory as a human-readable string."""
    from ouroboros.process_logging import check_output_with_relayed_stderr
    try:
        if (os_name := platform.system()) == "Darwin":
            mem_bytes = int(check_output_with_relayed_stderr(["sysctl", "-n", "hw.memsize"]).strip())
            return f"{mem_bytes / (1024**3):.1f} GB"
        elif os_name == "Linux":
            return check_output_with_relayed_stderr(
                ["awk", '/MemTotal/ {print $2/1024/1024 " GB"}', "/proc/meminfo"]).strip().decode()
        elif os_name == "Windows":
            mem_bytes = int(_wmic_value_line("ComputerSystem", "get", "TotalPhysicalMemory").split("=")[1])
            return f"{mem_bytes / (1024**3):.1f} GB"
    except Exception:
        pass
    return "Unknown"


def _wmic_value_line(*query: str) -> str:
    """First ``key=value`` line of a Windows ``wmic ... /value`` query, or ''."""
    out = _hidden_run(["wmic", *query, "/value"], capture_output=True, text=True, timeout=10, check=True).stdout
    return next((line for line in out.strip().splitlines() if "=" in line), "")


def get_cpu_info() -> str:
    """Return CPU model string."""
    from ouroboros.process_logging import check_output_with_relayed_stderr
    os_name = platform.system()
    try:
        if os_name == "Darwin":
            return check_output_with_relayed_stderr(["sysctl", "-n", "machdep.cpu.brand_string"]).strip().decode()
        elif os_name == "Windows" and (line := _wmic_value_line("cpu", "get", "Name")):
            return line.split("=", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


# Process session isolation.

def create_new_session() -> None:
    """Create a new process session (Unix: setsid). No-op on Windows."""
    if not IS_WINDOWS:
        os.setsid()


def subprocess_new_group_kwargs(*, breakaway_from_job: bool = False, suspended: bool = False,
                                background: bool = False) -> dict:
    """Return subprocess kwargs for killable process-group/session isolation; ``background`` (Windows) starts
    the tree in the below-normal priority class (POSIX: ``lower_tree_priority`` once the root exists)."""
    if IS_WINDOWS:
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        if breakaway_from_job:
            flags |= _windows_breakaway_flags()
        if suspended:
            flags |= WINDOWS_CREATE_SUSPENDED
        if background:
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000)
        return {"creationflags": flags}
    return {"start_new_session": True}


def lower_tree_priority(pid: int, pgid: int = 0) -> bool:
    """POSIX: nice a root that is still starting (its whole group when it leads one) ten steps below the caller,
    capped at 19, so all it forks inherits it. False on Windows (the creation flag did it) or for a root gone."""
    if IS_WINDOWS or not hasattr(os, "setpriority"):
        return False
    try:
        os.setpriority(os.PRIO_PGRP if pgid else os.PRIO_PROCESS, pgid or pid,
                       min(os.getpriority(os.PRIO_PROCESS, 0) + 10, 19))
    except OSError:
        return False
    return True


def install_shutdown_signal_handlers(handler) -> None:
    """Install SIGINT and POSIX SIGTERM handlers that only set a flag/event.

    The caller's main thread owns teardown, never the signal frame."""
    for signum in SHUTDOWN_SIGNALS[:1] if IS_WINDOWS else SHUTDOWN_SIGNALS:
        signal.signal(signum, handler)


def subprocess_hidden_kwargs() -> dict:
    """Return kwargs to suppress Windows console windows."""
    return merge_hidden_kwargs({})


def merge_hidden_kwargs(kwargs: dict) -> dict:
    """Merge Windows hidden-window flags without dropping caller flags."""
    result = dict(kwargs)
    if IS_WINDOWS:
        result["creationflags"] = result.get("creationflags", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return result


def inherited_console_kwargs() -> dict:
    """A successor keeps this process's console (a terminal run); Windows hides it only when there is none (GUI)."""
    attached = not IS_WINDOWS or _kernel32.GetConsoleProcessList((ctypes.wintypes.DWORD * 1)(), 1)
    return {} if attached else subprocess_hidden_kwargs()


# Git installation hint.

def git_install_hint() -> str:
    """Return platform-appropriate instructions for installing Git."""
    if IS_MACOS:
        return "Install Git via Xcode CLI Tools: xcode-select --install"
    elif IS_WINDOWS:
        return "Download Git from https://git-scm.com/download/win or run: winget install Git.Git"
    else:
        return "Install Git via your package manager, e.g.: sudo apt install git"


# Windows Job Object helpers.

if IS_WINDOWS:
    import ctypes
    import ctypes.wintypes

    from ouroboros.platform_win32_abi import (  # noqa: F401 — preserve native symbol exports
        _kernel32, _OVERLAPPED, _INVALID_HANDLE_VALUE, _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        _JOB_OBJECT_LIMIT_BREAKAWAY_OK, _JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK, _JOBOBJECTINFOCLASS_EXTENDED,
        _JOBOBJECTINFOCLASS_PROCESS_ID_LIST, _JOBOBJECT_BASIC_PROCESS_ID_LIST, _PROCESS_SET_QUOTA, _PROCESS_TERMINATE,
        _PROCESS_SUSPEND_RESUME, _CREATE_SUSPENDED, _JOBOBJECT_BASIC_LIMIT_INFORMATION, _IO_COUNTERS,
        _ExtendedLimitInfo, _ntdll, restrict_to_owner, _advapi32, _iphlpapi, _ws2_32, hold_idle_sleep, on_mains,
    )


def _windows_query(pid: int, read: Callable[[Any], Any], *, synchronize: bool = False) -> tuple:
    """``(error, read(handle))`` under one limited-query handle. Wait callers add
    SYNCHRONIZE and receive an unknown error if closing the handle fails."""
    access = 0x101000 if synchronize else 0x1000  # PROCESS_QUERY_LIMITED_INFORMATION, optionally SYNCHRONIZE
    if not (handle := _kernel32.OpenProcess(access, False, int(pid))):
        return ctypes.get_last_error() or -1, None
    try:
        result = read(handle)
    finally:
        closed = _kernel32.CloseHandle(handle)
    return (-1, None) if synchronize and not closed else (0, result)


def _windows_handle_birth(handle: Any) -> str:
    """Creation FILETIME of the process behind an open handle: the runtime's birth token."""
    times = [ctypes.wintypes.FILETIME() for _ in range(4)]
    return (f"win-filetime:{(times[0].dwHighDateTime << 32) | times[0].dwLowDateTime}"
            if _kernel32.GetProcessTimes(handle, *(ctypes.byref(item) for item in times)) else "")


def _windows_process_start_time(pid: int) -> str:
    return _windows_query(pid, _windows_handle_birth)[1] or ""


def _windows_process_state(pid: int) -> str:
    """``running``/``exited``/``unreadable`` once opened; else ``denied``, ``no_such_pid`` or ``error``."""
    def exit_code(handle: Any) -> Optional[int]:
        code = ctypes.wintypes.DWORD()
        return int(code.value) if _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) else None
    error, code = _windows_query(pid, exit_code)
    return (("denied" if error == 5 else "no_such_pid" if error == 87 else "error") if error
            else "unreadable" if code is None else "running" if code == 259 else "exited")


@contextlib.contextmanager
def inheritable_self_handle():
    """Windows restart handle and exact stdio, owned until Popen has inherited them.

    With all three Popen stream arguments omitted, its STARTUPINFO stays intact.
    Passing even one fd instead makes Popen replace absent streams with pipes.
    Duplicate present handles so no shared handle's inheritability is changed.
    """
    import _winapi
    import msvcrt

    with contextlib.ExitStack() as resources:
        handle = subprocess.Handle(_winapi.OpenProcess(0x101000, True, os.getpid()))  # SYNCHRONIZE | QUERY_LIMITED
        resources.callback(handle.Close)
        startupinfo = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESTDHANDLES,
                                            lpAttributeList={"handle_list": [handle]})
        current = _winapi.GetCurrentProcess()
        for name, field in (("stdin", "hStdInput"), ("stdout", "hStdOutput"), ("stderr", "hStdError")):
            try:
                raw = msvcrt.get_osfhandle(getattr(sys, f"__{name}__").fileno())
            except (AttributeError, OSError, ValueError):
                raw = 0
            duplicate = 0
            if raw not in (0, -1, -2):
                duplicate = subprocess.Handle(_winapi.DuplicateHandle(
                    current, raw, current, 0, True, _winapi.DUPLICATE_SAME_ACCESS))
                resources.callback(duplicate.Close)
                startupinfo.lpAttributeList["handle_list"].append(duplicate)
            setattr(startupinfo, field, duplicate)
        yield handle, {"startupinfo": startupinfo, "close_fds": True}


def await_restart_binding(handle: int) -> None:
    """Wait for a cold-bootstrap helper to finish its binding attempt, then close the pipe.

    Only its read end was inherited. EOF also releases us if that helper died;
    it says nothing about success, which the restart transaction must prove.
    """
    import _winapi

    try:
        try:
            _winapi.ReadFile(handle, 1)
        except BrokenPipeError:
            pass
    finally:
        _winapi.CloseHandle(handle)


def await_process_handle(handle: int) -> dict:
    """Windows: block until an inherited process handle signals, then close it; that process's identity and exit."""
    import _winapi
    if not (pid := _kernel32.GetProcessId(handle)):  # an older generation passes the number on without the handle
        raise OSError(f"Restart parent handle {handle} names no process here; it is neither awaited nor closed")
    try:
        if (result := _winapi.WaitForSingleObject(handle, _winapi.INFINITE)) != _winapi.WAIT_OBJECT_0:
            raise OSError(f"Restart parent handle did not signal (wait result {result})")
        return {"pid": int(pid), "birth": _windows_handle_birth(handle),
                "exit_code": int(_winapi.GetExitCodeProcess(handle))}
    finally:
        _winapi.CloseHandle(handle)


def _windows_breakaway_flags() -> int:
    """Request breakaway from an immediate Job that permits it, silently or on request; retain old-launcher spawn.

    Silence alone (a venv redirector's Job) frees the child only up to the first Job that is not silent, there the
    launcher's generation Job that recycle ends; the request also leaves each Job permitting it, never one that
    refuses (Microsoft "Nested Jobs"). This reads Job capability, never psutil/stop readiness (ARCHITECTURE §1/§9)."""
    in_job = ctypes.wintypes.BOOL()
    if _kernel32.IsProcessInJob(_kernel32.GetCurrentProcess(), None, ctypes.byref(in_job)):
        if not in_job.value:
            return 0
        info = _ExtendedLimitInfo()
        if _kernel32.QueryInformationJobObject(None, _JOBOBJECTINFOCLASS_EXTENDED, ctypes.byref(info),
                                               ctypes.sizeof(info), None):
            if info.BasicLimitInformation.LimitFlags & (_JOB_OBJECT_LIMIT_BREAKAWAY_OK
                                                        | _JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK):
                return getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
    log.warning("The current Windows Job does not confirm breakaway; shared daemon survival "
                "after launcher close requires an updated launcher or a permitting Job")
    return 0


def create_kill_on_close_job(*, allow_breakaway: bool = False, kill_on_close: bool = True) -> Optional[Any]:
    """Create a Windows Job Object, kill-on-close unless declined, refusing breakaway unless allowed; or None."""
    if not IS_WINDOWS:
        return None
    try:
        handle = _kernel32.CreateJobObjectW(None, None)
        if not handle or handle == _INVALID_HANDLE_VALUE:
            log.warning("CreateJobObjectW failed")
            return None
        info = _ExtendedLimitInfo()
        info.BasicLimitInformation.LimitFlags = ((_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE if kill_on_close else 0)
                                                 | (_JOB_OBJECT_LIMIT_BREAKAWAY_OK if allow_breakaway else 0))
        if not _kernel32.SetInformationJobObject(handle, _JOBOBJECTINFOCLASS_EXTENDED, ctypes.byref(info),
                                                 ctypes.sizeof(info)):
            log.warning("SetInformationJobObject failed")
            _kernel32.CloseHandle(handle)
            return None
        return handle
    except Exception as exc:
        log.warning("Job Object creation failed: %s", exc)
        return None


def assign_pid_to_job(job_handle: Any, pid: int) -> bool:
    """Assign a running process (by PID) to a Job Object. Windows only."""
    if not IS_WINDOWS or job_handle is None:
        return False
    try:
        if not (proc_handle := _kernel32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)):
            log.warning("OpenProcess(%d) failed for Job Object assignment", pid)
            return False
        ok = _kernel32.AssignProcessToJobObject(job_handle, proc_handle)
        _kernel32.CloseHandle(proc_handle)
        if not ok:
            log.warning("AssignProcessToJobObject failed for pid %d", pid)
        return bool(ok)
    except Exception as exc:
        log.warning("Job Object assign failed: %s", exc)
        return False


def terminate_job(job_handle: Any, exit_code: int = 1) -> str:
    """Terminate Job members; a false Win32 BOOL or exception is an unconfirmed stop."""
    if not IS_WINDOWS or job_handle is None:
        return ""
    try:
        if not _kernel32.TerminateJobObject(job_handle, exit_code):
            return (f"TerminateJobObject returned false (Win32 error {ctypes.get_last_error()}), "
                    "so the processes held by the job cannot be assumed dead")
    except Exception as exc:
        return f"TerminateJobObject failed ({exc}), so the job's processes are unaccounted for"
    return ""


def job_has_running_member(job_handle: Any) -> Optional[bool]:
    """Whether a process the Job names still runs; None when the Job or a member is unreadable. Each listed
    member is read by exit code, so an exited one a handle still references (its owner's Popen) never runs."""
    listed = _JOBOBJECT_BASIC_PROCESS_ID_LIST()
    if not _kernel32.QueryInformationJobObject(job_handle, _JOBOBJECTINFOCLASS_PROCESS_ID_LIST, ctypes.byref(listed),
                                               ctypes.sizeof(listed), None):
        return None
    states = {_windows_process_state(int(pid)) for pid in listed.ProcessIdList[:listed.NumberOfProcessIdsInList]}
    return True if "running" in states else None if states - {"exited", "no_such_pid"} else False


def close_job(job_handle: Any) -> str:
    """Close the Job handle; return a reason when kill-on-close remains unconfirmed."""
    if not IS_WINDOWS or job_handle is None:
        return ""
    try:
        if not _kernel32.CloseHandle(job_handle):
            return (f"CloseHandle on the Job Object returned false (Win32 error "
                    f"{ctypes.get_last_error()}), so kill-on-close never fired")
    except Exception as exc:
        return f"CloseHandle on the Job Object failed ({exc}), so kill-on-close never fired"
    return ""


def resume_process(pid: int) -> bool:
    """Resume all threads of a suspended process. Windows only."""
    if not IS_WINDOWS:
        return False
    try:
        handle = _kernel32.OpenProcess(_PROCESS_SUSPEND_RESUME, False, pid)
        if not handle:
            log.warning("OpenProcess(%d) failed for resume", pid)
            return False
        status = _ntdll.NtResumeProcess(handle)
        _kernel32.CloseHandle(handle)
        if status != 0:
            log.warning("NtResumeProcess(%d) returned NTSTATUS 0x%08x", pid, status)
            return False
        return True
    except Exception as exc:
        log.warning("resume_process failed: %s", exc)
        return False


# Lazy PEP 562 compatibility exports avoid node_runtime's eager cycle (ARCHITECTURE §1 "Platform substrate").
_NODE_RUNTIME_REEXPORTS = (
    "NodeRuntimeHealth",
    "node_runtime_health",
    "probe_node_version",
    "prepend_skill_node_emergency_path",
    "select_skill_node_runtime",
    "skill_manifest_owns_path",
    "skill_node_argv",
    "skill_node_emergency_path_dir",
)


def __getattr__(name: str):
    if name in _NODE_RUNTIME_REEXPORTS:
        from ouroboros import node_runtime

        return getattr(node_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
