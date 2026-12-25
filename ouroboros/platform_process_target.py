"""Native process observations and retained targets behind the public platform layer.

Capture pins an authorized process for later requests. A tracked POSIX child
also retains its waitable status so its group number cannot be recycled. A
retiring Windows Job's members stay held until each process has signalled.
Signal operations stay in platform_layer; these witnesses own their lifetime.
"""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from time import monotonic


def linux_process_stat(pid: int) -> tuple[int, list[bytes]]:
    """Start ticks (field 22) and the suffix from state onward, read from one Linux stat record."""
    pid = int(pid)
    path = Path("/proc") / str(pid) / "stat"
    head, separator, suffix = path.read_bytes().rpartition(b")")  # comm can contain ')'
    if not separator or not head.startswith(f"{pid} (".encode("ascii")):
        raise ValueError("invalid /proc stat header")
    fields = suffix.split()
    return int(fields[19]), fields


def proc_start_ticks(pid: int) -> int:
    """Boot-relative start time (``/proc/<pid>/stat`` field 22), or 0 when it cannot be read."""
    try:
        return linux_process_stat(pid)[0]
    except (OSError, ValueError, IndexError):
        return 0


def _ps(pid: int, field: str, env: dict | None = None) -> str:
    try:
        out = subprocess.run(["ps", "-o", field, "-p", str(pid)], capture_output=True, text=True, timeout=5, env=env)
    except Exception:
        return ""
    return (out.stdout or "").strip() if out.returncode == 0 else ""


def process_name(pid: int) -> str:
    """The program a POSIX process runs, to be named to a person: never its arguments, which can hold a key."""
    return os.path.basename(_ps(pid, "comm="))


def set_apart(proc) -> dict[int, str]:
    """PID and birth of what a held child's POSIX group started outside that group, each still under its starter: once
    the starter has ended, nothing tells whose it was. Empty where nothing vouches for the group's number, before the
    look or after it. A Windows Job holds them all."""
    from ouroboros import platform_layer as platform

    if "_ouroboros_group_held" not in vars(proc) or not retained_child_group(proc, wait=1.0):
        return {}
    children, leader = platform._process_children() or {}, proc.pid
    members = {leader} | {pid for pids in children.values() for pid in pids if platform.process_group_id(pid) == leader}
    below = {pid for member in members for pid in platform._snapshot_descendants(member, children)}
    births = {pid: birth for pid in below - members if (birth := platform.process_start_time(pid))}
    return births if retained_child_group(proc, wait=1.0) else {}


def still_running(births: dict[int, str]) -> dict[int, str]:
    """Those of ``births`` whose PID still bears its birth."""
    from ouroboros import platform_layer as platform

    return {pid: birth for pid, birth in births.items() if platform.process_start_time(pid) == birth}


def end_measured(births: dict[int, str], *, force: bool = False) -> None:
    """Ask, or ``force``, the end of each process that still bears its birth."""
    from ouroboros import platform_layer as platform

    for pid in still_running(births):
        platform.force_kill_pid(pid) if force else platform.signal_pid(pid, signal.SIGTERM)


def process_start_date(pid: int) -> str:
    """``ps``'s own date of a start, asked in the C locale without ``TZ``: one text whoever asks."""
    return _ps(pid, "lstart=", {**{key: value for key, value in os.environ.items() if key != "TZ"}, "LC_ALL": "C"})


def process_start_time_legacy(pid: int) -> str:
    """The start as an older release records it here: ``ps``'s date in this process's own language and zone (bare ticks
    without ``ps``, Windows FILETIME). Written for a rollback, read only against a row an older release wrote."""
    from ouroboros import platform_layer as platform

    if pid <= 0:
        return ""
    if platform.IS_WINDOWS:
        return platform.process_start_time(pid)
    return _ps(pid, "lstart=") or str(proc_start_ticks(pid) or "")


def windows_process_observation(pid: int) -> tuple[str | None, bool | None]:
    """Read one already range-checked Windows PID; the query handle lasts only for the sample.

    Creation time and the zero-time wait describe the same object even when a PID is reused.
    Termination is asynchronous; an exit code can be set before the process signals.
    """
    from ouroboros import platform_layer as platform

    def read(handle):
        birth = platform._windows_handle_birth(handle)
        wait = platform._kernel32.WaitForSingleObject(handle, 0)
        # A signalled process has exited even without a birth. If waiting fails,
        # a different birth can still exclude the recorded process.
        return birth or None, {0: False, 0x102: True}.get(wait)  # WAIT_OBJECT_0, WAIT_TIMEOUT

    try:
        error, result = platform._windows_query(pid, read, synchronize=True)
    except (OSError, ValueError):
        return None, None
    if error:
        return None, False if error == 87 else None  # ERROR_INVALID_PARAMETER for a valid positive PID: absent
    return result


def capture_process_stop_target(pid: int) -> dict:
    """Pin an already authorized process for a later wait-free stop request. The caller proves custody before
    AND after capture; a PID is not authority. Handles own their lifetime; Darwin has none that signals, so the
    ``birth`` read here stands for one and the request reads it once more. No attached-daemon Job is created:
    ordinary client close must preserve it."""
    from ouroboros import platform_layer as platform

    if pid <= 0 or pid == os.getpid():
        raise ValueError("invalid stop target")
    handle, birth = None, platform.start_token(pid) if platform.IS_MACOS else ""
    if platform.IS_WINDOWS:
        import _winapi
        handle = subprocess.Handle(_winapi.OpenProcess(0x1001, False, pid))
    elif platform.IS_MACOS:
        if not birth:
            raise ProcessLookupError("the target has no readable start")
    else:
        import io
        handle = io.FileIO(os.pidfd_open(pid), mode="rb", closefd=True)
    return {"pid": pid, "handle": handle, "pgid": platform.process_group_id(pid), "birth": birth}


def observe_child_exit(pid: int, flags: int = 0) -> tuple[int, int]:
    """waitpid-shaped status without reaping: keep the child's PID reserved.

    A tracked session leader stays waitable until its entire group is empty.
    ECHILD means that ownership witness was lost, never authority for killpg.
    """
    from ouroboros import platform_layer as platform

    if platform.IS_MACOS:
        from ouroboros.platform_darwin_abi import wait_child_status
        return wait_child_status(pid, nohang=bool(flags & os.WNOHANG))
    result = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | (flags & os.WNOHANG))
    if result is None:
        return 0, 0
    return result.si_pid, (result.si_status << 8 if result.si_code == os.CLD_EXITED else result.si_status)


def retained_child_group(proc, *, release: bool = False, kill: bool = False, term: bool = False, wait: float = 0.0,
                         measured: bool = False, busy: list | None = None,
                         kill_before: float | None = None) -> bool:
    """Use a retained, waitable session leader, never a saved numeric group alone.

    Nobody waits for the handle's lock unless it brings ``wait`` seconds of its
    own, as only the ordinary stop does inside its deadline: the child's own
    starter can be on the same handle, for a few syscalls. Request-only callers
    never wait. A lock refused, or still held when the wait ran out, answers
    False like every other unknown. Only this owner consumes status; an
    unexpected external reap invalidates the witness. A successful kill is a
    request, and a successful release consumes custody.
    ``measured`` is the releasing owner's word that it has just measured the
    tree empty (``retire_tracked`` alone gives it): only then does the consumed
    witness read None, the proof of that measurement, which ``_tree_remains``
    answers as an ended tree. Any other release (a handle's finalizer measures
    nothing) leaves False, the same as a witness that was lost: unknown.
    ``busy`` (a list) is told when the answer False is the lock's alone, another
    owner being on the handle: every other False was given inside the lock.
    An ordinary caller retrying a busy kill supplies its absolute ``kill_before``:
    both its requested ``wait`` and the identity check spend that same budget.
    Once the bound has passed this call sends no signal, even if the lock opened.
    """
    from ouroboros import platform_layer as platform

    if kill_before is not None:
        if (left := kill_before - monotonic()) <= 0:
            return False
        wait = min(wait, left)
    lock = proc._ouroboros_group_lock
    if not (lock.acquire(timeout=wait) if wait > 0 else lock.acquire(blocking=False)):
        if busy is not None:
            busy.append(True)
        return False
    try:
        if not proc._ouroboros_group_held:
            return False
        try:
            from ouroboros.process_identity import process_kernel_birth
            birth = proc._ouroboros_group_birth
            # Request-only: no ps fallback on an unreadable Linux /proc row.
            matches = (process_kernel_birth(proc.pid) == birth if platform.IS_MACOS else
                       str(platform._proc_start_ticks(proc.pid)) == str(birth).split(".", 1)[0])
            if not birth or not matches:
                return False  # external reaping/identity read failure never grants a new group
            pid, _ = platform.observe_child_exit(proc.pid, os.WNOHANG)
            if release:
                if pid != proc.pid:
                    return False
                os.waitpid(proc.pid, os.WNOHANG)
                # Consumed, under this lock: a reader beside a measured retirement meets its proof, never a gap.
                proc._ouroboros_group_held = None if measured else False
            elif kill:
                return (kill_before is None or monotonic() < kill_before) and platform.kill_process_group_id(proc.pid)
            elif term:
                return platform.terminate_process_group_id(proc.pid)
            return True
        except ChildProcessError:
            proc._ouroboros_group_held = False
            return False
        except OSError:
            return False
    finally:
        lock.release()


def job_members_running(job_handle, held: dict) -> bool | None:
    """Windows: whether a member of the Job has not exited yet; None when the Job or a listed member is unreadable,
    even beside a held member still running: another member's state never answers for one this read could not hold.

    Each process the Job lists stays open in ``held`` (pid -> handle, closed by ``release_job_members``) once
    ``IsProcessInJob`` proves its PID still names a member, and runs until its process object signals: termination is
    asynchronous and only that signal proves its end (TerminateProcess's contract), never an exit code or the Job's
    list. So the caller reads once before terminating the Job (``QuitEngineStop``): every member held then is
    awaited, and one it could not hold stays unconfirmed however the others end."""
    from ouroboros import platform_layer as platform

    ctypes, kernel = platform.ctypes, platform._kernel32
    listed = platform._JOBOBJECT_BASIC_PROCESS_ID_LIST()
    if not kernel.QueryInformationJobObject(job_handle, platform._JOBOBJECTINFOCLASS_PROCESS_ID_LIST,
                                            ctypes.byref(listed), ctypes.sizeof(listed), None):
        return None
    unknown = False
    for pid in map(int, listed.ProcessIdList[:listed.NumberOfProcessIdsInList]):
        if pid in held:
            continue
        if not (handle := kernel.OpenProcess(0x00101000, False, pid)):  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFO
            unknown |= ctypes.get_last_error() != 87  # 87: the PID is already gone, nothing left to await
            continue
        member = ctypes.wintypes.BOOL()
        if (read := kernel.IsProcessInJob(handle, job_handle, ctypes.byref(member))) and member.value:
            held[pid] = handle
        else:  # unreadable, or the PID now names a process outside the Job: the member it named is gone
            unknown |= not read
            kernel.CloseHandle(handle)
    waits = {kernel.WaitForSingleObject(handle, 0) for handle in held.values()}  # 0: signalled; 0x102: timeout
    return None if unknown else True if 0x102 in waits else None if waits - {0} else False


def release_job_members(held: dict) -> None:
    """Close every handle ``job_members_running`` keeps in ``held`` (nothing held: no native call)."""
    if held:
        from ouroboros import platform_layer as platform

        while held:
            platform._kernel32.CloseHandle(held.popitem()[1])
