"""Native process targets retained by the public platform layer.

Capture pins an authorized process for later requests. A tracked POSIX child
also retains its waitable status so its group number cannot be recycled. A
retiring Windows Job's members stay held until each process has signalled; a
gated pool worker's Job and the server's kept-services Job (``WorkerJob``) are
retired exactly once, and a kept launch's own Job ends it alone (``stop_launch``).
Signal operations stay in platform_layer; these witnesses own their lifetime.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
import warnings

_PANIC: list = []  # Panic's latch, set before any WorkerJob handle is read (``WorkerJob.panic_request``)
_UNSETTLED: dict = {}  # id -> WorkerJob not yet settled, a dead root's included (``panic_stop_worker_jobs``)
_KEPT: list = []  # the server's kept-services Job (``kept_job``)
_KEPT_LOCK = threading.Lock()
_ENTERED: list = []  # inside a gated worker: [its private start pipe to its server] (``enter_worker_job``)
_LAUNCHES: dict = {}  # server: launch id -> its kept ``_KeptPopen``, whose own Job a stop ends (``stop_launch``)
# Windows, from its launcher (``QuitEngineStop.server_env``), popped so no child inherits them: that launcher's name for
# the Job holding this server, and the earlier ones it proved empty (``launch_custody._generation_ended``).
SERVER_JOB_ENV, ENDED_JOBS_ENV = "OUROBOROS_SERVER_JOB", "OUROBOROS_ENDED_SERVER_JOBS"
_SERVER_JOB = os.environ.pop(SERVER_JOB_ENV, "")
_ENDED_JOBS = frozenset(os.environ.pop(ENDED_JOBS_ENV, "").split())


class JobExitProof:
    """Shared Windows Job evidence; its launcher or server owner serializes reads and decides when to close.

    Pin before the first terminate. An unread first census or a later birth leaves exit unknown even at zero;
    after a good census, an unread settling observation can be retried without losing the handles or total.
    """

    def __init__(self):
        self.held = {}
        self.total = None
        self.gap = ""

    def hold(self, handle) -> str:
        """Take the first census only; return a new gap, if any. The accounting read precedes the list so a birth
        omitted by that list cannot be hidden by the next zero. Do not rebase the total even if the member list grew."""
        from ouroboros import platform_layer as p

        if self.total is not None or self.gap:
            return ""
        counts = p.job_process_counts(handle)
        # Even when accounting is unavailable, pin all readable members for the terminal owner's best-effort drain.
        running = self._read_members(handle)
        if counts is None:
            self.gap = "the Job's process count was unreadable before its terminate"
        elif running is None:
            self.gap = "a Job member was unreadable before its terminate"
        else:
            self.total = counts[0]
        return self.gap

    def observe(self, handle) -> tuple[int, str]:
        """One read: 0 only with proof, -1 if unreadable, positive while a member may still be running."""
        from ouroboros import platform_layer as p

        running = self._read_members(handle)
        if running is None:
            if self.total is None and not self.gap:
                self.gap = "a Job member was unreadable before its exit was proved"
            return -1, "a Job member did not confirm its exit"
        if running:
            return 1, "a Job member did not confirm its exit"
        if self.gap:
            return -1, self.gap
        if (counts := p.job_process_counts(handle)) is None:
            return -1, "the Job's process count was unreadable"
        if self.total is not None and counts[0] != self.total:
            self.gap = "a process joined the Job after its first census"
            return -1, self.gap
        return counts[1], "the Job still counts an active process" if counts[1] else ""

    def _read_members(self, handle) -> bool | None:
        from ouroboros.platform_layer import job_members_running

        try:
            return job_members_running(handle, self.held)
        except Exception:  # a native read may fail after pinning some members; keep the partial witness
            return None

    def release(self) -> None:
        from ouroboros.platform_layer import release_job_members

        release_job_members(self.held)


class _JobWitness:
    """A server's retained Job. Its lock spans calls, never a sleep. A kept launch and its containing Job
    share that lock so no launch can take its first census across the enclosing Job's first terminate."""

    def __init__(self, handle: int, *, containing=None):
        self._handle, self._proof, self._containing = handle, JobExitProof(), containing
        self._lock = containing._lock if containing is not None else threading.Lock()
        self.ending = False  # its end was requested, so no kept start is born into it

    @property
    def settled(self) -> bool:
        return self._handle is None

    @property
    def unknowable(self) -> bool:
        """A lost first census or post-census birth cannot be repaired by a later zero."""
        return bool(self._proof.gap)

    def request(self, *, timeout: float | None = None) -> str:
        """Hold the first census, then ask the Job to end (asynchronous): "" or why its end is unconfirmed.
        Later requests reuse the held census: accounting counts births after it, even after they leave the list."""
        if not self._lock.acquire(timeout=-1 if timeout is None else max(0.0, timeout)):
            return "another operation holds the Job"
        try:
            return self._request_locked()
        finally:
            self._lock.release()

    def _request_locked(self) -> str:
        from ouroboros.platform_layer import terminate_job

        if self.settled:
            return ""
        self.ending = True
        gap = self._hold()
        return "; ".join(filter(None, (gap, terminate_job(self._handle))))

    def _hold(self) -> str:
        if self.settled or self.unknowable:
            return ""
        if _PANIC:
            return "Panic bypasses exit proof"
        if self._missed_outer_census():
            return self._proof.gap
        return self._proof.hold(self._handle)

    def _missed_outer_census(self) -> bool:
        if self._proof.total is None and self._containing is not None and self._containing.ending:
            self._proof.gap = "the enclosing kept-services Job started stopping before this launch's census"
            return True
        return False

    def settle(self, timeout: float) -> bool:
        """Settled (sticky), waiting inside ``timeout`` in short reads; never terminates anything."""
        deadline = time.monotonic() + timeout
        while True:
            wait = deadline - time.monotonic()
            if not (self._lock.acquire(timeout=wait) if wait > 0 else self._lock.acquire(blocking=False)):
                return False
            try:
                if self.settled:
                    return True
                if self.unknowable or _PANIC:
                    return False
                if self._observe() == 0:
                    return True
                if self.unknowable:
                    return False
            finally:
                self._lock.release()
            if (wait := deadline - time.monotonic()) <= 0:
                return False
            time.sleep(min(0.05, wait))

    def _observe(self) -> int:
        """One observation under the Job lock: -1 for unknown, never 0 until settlement."""
        if self._missed_outer_census():
            return -1
        count, _ = self._proof.observe(self._handle)
        if _PANIC:  # Panic may have initiated termination during that observation without taking the lock.
            return -1
        if count == 0:
            self._close()
        return count

    def members(self) -> int:
        """Read liveness without waiting on a stop. On a live Job, don't accumulate handles until needed, nor take its
        census: natural births before a stop are no gap."""
        from ouroboros.platform_layer import job_process_counts as counts_for

        if not self._lock.acquire(blocking=False):
            return -1
        try:
            if self.settled:
                return 0
            if self.unknowable or _PANIC or self._missed_outer_census():
                return -1
            ending = self.ending or (self._containing is not None and self._containing.ending)
            counts = None if ending else counts_for(self._handle)
            count = 0 if ending else -1 if counts is None else counts[1]
            return self._observe() if count == 0 else count
        finally:
            self._lock.release()

    def panic_request(self) -> str:
        """Panic's wait-free request: no lock, wait or PID."""
        from ouroboros.platform_layer import terminate_job

        _PANIC.append(True)
        return terminate_job(handle) if (handle := self._handle) is not None else ""

    def _close(self) -> None:
        from ouroboros.platform_layer import close_job

        handle, self._handle = self._handle, None
        self._proof.release()
        if not _PANIC:
            close_job(handle)


class WorkerJob(_JobWitness):
    """The worker's or generation's strict kill-on-close Job. Its request is in the Panic set until settlement;
    a worker explicitly deferred to a stop channel has its own backstop. Panic latches before reading a handle;
    closing clears it before checking that latch, so Panic can never meet a closed, reusable handle value."""

    def __init__(self, process_handle: int | None):
        from ouroboros import platform_layer as p

        if (handle := p.create_kill_on_close_job()) is None:
            raise OSError("Windows worker Job creation failed")
        if process_handle is not None and not p._kernel32.AssignProcessToJobObject(handle, process_handle):
            error = p.ctypes.WinError(p.ctypes.get_last_error())
            p.close_job(handle)
            raise error
        super().__init__(handle)
        self.panic_deferred = False
        _UNSETTLED[id(self)] = self
        if _PANIC:
            self.panic_request()

    def _close(self) -> None:
        super()._close()
        _UNSETTLED.pop(id(self), None)


def panic_stop_worker_jobs() -> dict:
    """Panic's request for every unsettled Job no worker stop channel defers to its backstop: a root that
    ``active_children`` no longer names (its members may run) and the kept-services Job. No lock, wait or PID.
    Panic latches before it reads any handle, even with none to read: a kept birth after it ends at birth by its
    own Job, and no kept-services Job is created after it (``kept_job``)."""
    _PANIC.append(True)
    jobs = [job for job in _UNSETTLED.copy().values() if not job.panic_deferred]
    errors = [problem for job in jobs if (problem := job.panic_request())]
    return {"requested": not errors, "scope": "worker_jobs", "jobs": len(jobs), **({"error": "; ".join(errors)}
                                                                                 if errors else {})}


def kept_job(*, create: bool = True) -> WorkerJob | None:
    """The server's one kept-services Job: kill-on-close and refusing breakaway, held by this process alone, so a kept
    local service and its descendants outlive the worker that asked for them and end with this generation. A settled
    one (an Update's fence, ``worker_starts.fence_kept_starts``) is replaced by the next start, never after Panic.
    None when absent, or when its replacement failed or Panic forbids it: never the settled one."""
    with _KEPT_LOCK:
        if create and (not _KEPT or _KEPT[0].settled):
            _KEPT.clear()
            try:
                _KEPT.extend(() if _PANIC else [WorkerJob(None)])
            except OSError:
                pass
        return _KEPT[0] if _KEPT else None


def stop_kept_job(deadline: float, *, within_deadline: bool = False) -> dict | None:
    """The generation's own end of its kept-services Job, before any adoption (``owned_shutdown``): requested, then
    awaited until the monotonic ``deadline``; None only when the group and each retained launch have settled.
    Update must not request an ordinary stop once its pre-signal census budget is gone. Shutdown still asks at its
    deadline and leaves unobserved exits unconfirmed. Panic uses its separate wait-free request."""
    job = kept_job(create=False)
    if job is not None and not job.settled:
        if not job._lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return {"state": "unconfirmed", "error": "another operation holds the kept-services Job"}
        fresh_proofs = []
        try:
            if not job.ending and not job.settled:
                for proc in _LAUNCHES.copy().values():
                    if _PANIC or time.monotonic() >= deadline:
                        break
                    if proc._generation_job is job:
                        witness = proc._launch_job
                        if within_deadline and witness._proof.total is None and not witness.unknowable:
                            fresh_proofs.append(witness)
                        witness._hold()
                if within_deadline and time.monotonic() < deadline and not _PANIC:
                    fresh_proofs.append(job)  # count the outer census against the same budget
                    job._hold()
                if within_deadline and (time.monotonic() >= deadline or _PANIC):
                    if not _PANIC:
                        for witness in fresh_proofs:  # no signal was issued; later births may legitimately join
                            witness._proof.release()
                            witness._proof = JobExitProof()
                    return {"state": "unconfirmed", "error": "the kept-services census did not finish before the stop"}
            problem = "" if within_deadline and job.ending and time.monotonic() >= deadline else job._request_locked()
        finally:
            job._lock.release()
        if not job.settle(max(0.0, deadline - time.monotonic())):
            return {"state": "unconfirmed", "error": problem or "a member of the kept-services Job has not exited"}
    # Check each launch even if it has delisted from the outer Job. A late outer census cannot discharge a gap in
    # the launch's own evidence, or answer for a process handle that the launch is still waiting on.
    unverified = [launch for launch, proc in _LAUNCHES.copy().items()
                  if (proc._generation_job is not None and
                      (proc._generation_job is job or proc._generation_job.settled))
                  and not proc._launch_job.settle(max(0.0, deadline - time.monotonic()))]
    return {"state": "unconfirmed", "error": f"kept launch exit unconfirmed: {', '.join(unverified)}"} if unverified else None


def enter_worker_job(channel) -> None:
    """In a gated worker, once its handshake proved its own Job: what must outlive it, its server starts
    (``worker_starts``) over ``channel``, its private pipe."""
    _ENTERED[:] = [channel]


def inside_worker_job() -> bool:
    return bool(_ENTERED)


def worker_channel():
    return _ENTERED[0] if _ENTERED else None


def kept_popen(scope_marker: str):
    """A kept service's start in this (server) process, born at once in the generation's Job and its own
    (``_KeptPopen``), its window hidden. Never a plain start: refused unborn when no generation Job can exist here,
    or while the one asked to end (``stop_kept_job``) has not settled; once it settles, the next one is created."""
    from ouroboros import platform_layer as p
    from ouroboros.process_census import launch_id

    def popen(cmd, **kwargs):
        launch = launch_id(scope_marker)
        if not launch:
            refused = OSError("a kept service requires a fresh launch identity")
            refused.process_not_started = True
            raise refused
        if (generation := kept_job()) is not None and generation.ending and generation.settle(0.0):
            generation = kept_job()
        if generation is None or generation.ending:
            refused = OSError("no kept-services Job can be created here" if generation is None else
                              "the kept-services Job asked to end has not settled; kept starts resume once it "
                              "settles or this server restarts")
            refused.process_not_started = True
            raise refused
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | p.subprocess_hidden_kwargs()["creationflags"]
        return _KeptPopen(cmd, generation_job=generation, launch=launch, **kwargs)

    return popen


def held_launch(launch: str):
    """The kept launch of that id this server holds (``_KeptPopen``; its ledger row: ``_ouroboros_custody``) or None."""
    return _LAUNCHES.get(launch)


def held_launches() -> tuple:
    """A snapshot of this generation's kept launch holders, not its historical launches."""
    return tuple(_LAUNCHES.copy().items())


def launch_members(launch: str) -> int:
    """How many processes a held kept launch's own Job still counts, its leader gone or not (-1: unreadable); 0 when
    none is held here."""
    return 0 if (proc := held_launch(launch)) is None else proc._launch_job.members()


def stop_launch(launch: str, timeout: float) -> bool | None:
    """End ONE kept launch this server holds by its own Job, leader gone or not, its peers untouched: True once every
    member that Job listed has signalled and the kernel counts none of them; None when no launch of that id is held."""
    if (proc := _LAUNCHES.get(launch)) is None:
        return None
    return proc.stop_launch(timeout)


def release_settled_launch(launch: str, *, published: bool = False) -> None:
    """A completed birth needn't keep its witness once durable custody took exit proof and no worker can use it.
    Read-only inventory never drops an entry; stop/compaction can hand over proof, then reuse this on later ACKs."""
    proc = held_launch(launch)
    if proc is None or proc._publication_pending or not proc._launch_job.settled:
        return
    if published:
        proc._settlement_published = True
    consumer = proc._consumer
    if proc._settlement_published and (consumer is None or not consumer()):
        _LAUNCHES.pop(launch, None)


def kept_job_birth(scope_marker: str) -> dict:
    """What a kept launch born here records of its generation (``launch_custody._generation_ended``): its launcher's
    name for the Job holding this server and this boot's tick count now. Nothing for a launch not born here."""
    from ouroboros.process_census import launch_id

    if launch_id(scope_marker) not in _LAUNCHES:
        return {}
    ticks = uptime_ms()
    return {**({"server_job": _SERVER_JOB} if _SERVER_JOB else {}), **({} if ticks is None else {"uptime_ms": ticks})}


def uptime_ms() -> int | None:
    """Milliseconds since this Windows boot (``GetTickCount64``, never the wall clock); None elsewhere or unread."""
    if sys.platform != "win32":
        return None
    try:
        from ouroboros.platform_layer import _kernel32

        return int(_kernel32.GetTickCount64())
    except Exception:
        return None


def stop_held_child(proc, timeout: float = 5.0, *, kill, session: bool = False) -> bool:
    """Shared by the service owners and a failed spawn publication: use a kept Job, not its leader. A POSIX leader of
    its own session (``session``) is ended only while its unreaped status still reserves its pid and its group's
    number (``observe_child_exit`` under Popen's own wait lock, as ``peer_ssh_exec`` stops): ``kill`` is then that
    session's one pass (``process_custody._end_session``), True only once everything it reached ended, the leader
    alive at it included, and only then is the leader reaped; any other is polled, never waited for. Without that
    witness, or while another poll holds that lock, nothing is signalled and its end stays unconfirmed."""
    if "_ouroboros_launch_stop" in vars(proc):
        return proc.stop_launch(timeout) is True
    from ouroboros import platform_layer as p

    if session and not p.IS_WINDOWS:
        lock = getattr(proc, "_waitpid_lock", None)
        if lock is None or not lock.acquire(blocking=False):
            return False
        try:
            if proc.returncode is not None:
                return False  # Popen reaped it: its pid and group number are no longer reserved
            p.observe_child_exit(proc.pid, os.WNOHANG)
            ended = kill(proc) is True
        except ChildProcessError:
            return False
        finally:
            lock.release()
        if not ended:
            proc.poll()  # an unconfirmed pass is never waited for; a corpse it left is reaped
            return False
        return proc.wait(timeout=timeout) is not None
    if proc.poll() is None:
        kill(proc)
    return proc.wait(timeout=timeout) is not None


# What crosses a gated worker's start pipe (``worker_starts``): handles, each with the access its holder needs.
_LIMITED = 0x00101000  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION: wait and read an exit, never terminate


def log_handle(fd: int) -> dict:
    """An open log's handle and that file's identity (volume, file id): its server writes to that very file or refuses
    (``open_log``), so a handle value this worker closed and reused for another object never receives output."""
    import msvcrt

    info = os.fstat(fd)
    return {"log": msvcrt.get_osfhandle(fd), "log_id": [info.st_dev, info.st_ino]}


def open_log(process, value: int, identity: list) -> int:
    """A worker's open log (``value`` in ``process``, a handle to that worker), duplicated into a descriptor here: only
    the regular file whose identity it named with it, so a handle value it closed and reused names nothing else."""
    import _winapi
    import msvcrt
    import stat

    handle = _winapi.DuplicateHandle(process, value, _winapi.GetCurrentProcess(), 0, False,
                                     _winapi.DUPLICATE_SAME_ACCESS)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_WRONLY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or [info.st_dev, info.st_ino] != identity:
            raise ValueError("its log is not the regular file its worker named")
    except BaseException:
        os.close(fd)
        raise
    return fd


def lend_handle(process, handle: int) -> int:
    """A handle in ``process`` that waits on ``handle``'s process and reads its exit; it cannot end it."""
    import _winapi

    return _winapi.DuplicateHandle(_winapi.GetCurrentProcess(), handle, process, _LIMITED, False, 0)


def close_handle(value: int, process=None) -> None:
    """Close the handle ``value`` of this process, or of ``process`` (a handle to it) from here; one already gone
    stays so."""
    import _winapi

    try:
        if process is not None:
            value = _winapi.DuplicateHandle(process, value, _winapi.GetCurrentProcess(), 0, False,
                                            _winapi.DUPLICATE_CLOSE_SOURCE | _winapi.DUPLICATE_SAME_ACCESS)
        _winapi.CloseHandle(value)
    except OSError:
        pass


def _windows_environment_block(env):
    """Native Unicode environment block; None asks Windows to inherit the caller's environment."""
    if env is None:
        return None
    from ctypes import WinError, create_unicode_buffer, get_last_error
    from functools import cmp_to_key

    from ouroboros.platform_layer import _kernel32

    def compare(left, right):
        order = _kernel32.CompareStringOrdinal(left[0], -1, right[0], -1, True)
        if not order:
            raise WinError(get_last_error())
        return order - 2  # CSTR_LESS_THAN / CSTR_EQUAL / CSTR_GREATER_THAN are 1 / 2 / 3.

    pairs = list(env.items())
    for key, value in pairs:
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment can only contain strings")
        if "\0" in key or "\0" in value:
            raise ValueError("embedded null character")
        if not key or "=" in key[1:]:  # Windows allows hidden names starting with '=' (e.g. '=C:').
            raise ValueError("illegal environment variable name")
    pairs.sort(key=cmp_to_key(compare))
    # Keep equal names in input order, so their first value wins as with CreateProcess's environment input.
    return create_unicode_buffer("\0".join(f"{key}={value}" for key, value in pairs) + "\0")


def _create_process_in_jobs(executable, command_line, cwd, env, startup, handles, inherit, flags, jobs):
    """Assign outer-to-inner during CreateProcessW, not after a suspended process exists."""
    import ctypes as c
    from ctypes.wintypes import HANDLE

    from ouroboros.platform_layer import _kernel32 as kernel
    from ouroboros.platform_layer import _ProcessInformation, _StartupInfoEx

    # Windows SDK's ProcThreadAttributeValue: input attributes (0x20000), HandleList=2 and JobList=13.
    arrays = [(0x2000D, (HANDLE * len(jobs))(*jobs))]
    if handles:
        arrays.append((0x20002, (HANDLE * len(handles))(*handles)))
    size = c.c_size_t()
    kernel.InitializeProcThreadAttributeList(None, len(arrays), 0, c.byref(size))
    if not size.value:
        raise c.WinError(c.get_last_error())
    attributes = c.create_string_buffer(size.value)
    if not kernel.InitializeProcThreadAttributeList(attributes, len(arrays), 0, c.byref(size)):
        raise c.WinError(c.get_last_error())
    try:
        for attribute, array in arrays:  # values live until the attribute list is deleted
            if not kernel.UpdateProcThreadAttribute(attributes, 0, attribute, array, c.sizeof(array), None, None):
                raise c.WinError(c.get_last_error())
        native = _StartupInfoEx(lpAttributeList=c.addressof(attributes))
        native.StartupInfo.cb = c.sizeof(native)
        for field in ("dwFlags", "wShowWindow", "hStdInput", "hStdOutput", "hStdError"):
            setattr(native.StartupInfo, field, getattr(startup, field))
        result = _ProcessInformation()
        if not kernel.CreateProcessW(executable, c.create_unicode_buffer(command_line), None, None, inherit,
                                     flags | 0x80000 | 0x400,  # EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT
                                     _windows_environment_block(env), cwd, c.byref(native), c.byref(result)):
            raise c.WinError(c.get_last_error())
        return result
    finally:
        kernel.DeleteProcThreadAttributeList(attributes)


class _KeptPopen(subprocess.Popen):
    """Leave stream setup, io, wait and process handles to Popen; change only its Win32 creation boundary.

    CPython's Windows _execute_child feeds only handle_list to _winapi.CreateProcess (3.10–3.12).
    No process-wide replacement of that function: other threads still use the original Popen.
    """

    def __init__(self, cmd, *, generation_job, launch="", **kwargs):
        self._generation_job = generation_job
        self._ouroboros_launch = launch
        self._consumer = None  # set by worker_starts before lending the handle, never from argv or task text
        self._publication_pending = True
        self._settlement_published = False
        try:
            super().__init__(cmd, **kwargs)
        except Exception as exc:  # refused before its creation unless its creation boundary said otherwise
            exc.process_not_started = getattr(exc, "process_not_started", True)
            raise
        self._ouroboros_containment_attempted = self._ouroboros_launch_stop = True
        self._ouroboros_stop_socket = "kept_job"

    @property
    def _ouroboros_job(self):  # native qualification reads membership of a still-live launch
        return self._launch_job._handle

    def _ouroboros_stop_request(self) -> dict:
        error = self._launch_job.panic_request()
        return {"pid": self.pid, "scope": "job", "requested": not error, "error": error}

    def stop_launch(self, timeout: float = 10.0) -> bool:
        """End this launch's own Job: every member, leader gone or not; its generation's peers untouched."""
        witness = self._launch_job
        if witness.settled:
            return True
        deadline = time.monotonic() + timeout
        witness.request(timeout=timeout)
        return witness.settle(max(0.0, deadline - time.monotonic()))

    def _execute_child(self, args, executable, _preexec_fn, close_fds, pass_fds, cwd, env, startup, flags, shell,
                       p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite, *_unused):
        from ouroboros import platform_layer as p

        # The two kept service producers supply argv, not shell=True; batch files, if any, use Win32's usual path.
        if pass_fds or shell or flags & p.WINDOWS_CREATE_SUSPENDED:
            raise ValueError("a kept Windows service requires a direct, non-suspended launch")
        if not isinstance(args, str):
            args = subprocess.list2cmdline([args] if isinstance(args, (bytes, os.PathLike)) else args)
        executable = None if executable is None else os.fsdecode(executable)
        cwd = None if cwd is None else os.fsdecode(cwd)
        if any(value is not None and "\0" in value for value in (executable, args, cwd)):
            raise ValueError("embedded null character")
        startup = subprocess.STARTUPINFO() if startup is None else startup.copy()
        stdio = (p2cread, c2pwrite, errwrite)
        use_std = -1 not in stdio
        if use_std:
            startup.dwFlags |= subprocess.STARTF_USESTDHANDLES
            startup.hStdInput, startup.hStdOutput, startup.hStdError = stdio
        handles = list((startup.lpAttributeList or {}).get("handle_list") or ())
        if handles or (use_std and close_fds):
            handles = self._filter_handle_list(handles + (list(map(int, stdio)) if use_std else []))
            if handles and not close_fds:
                warnings.warn("startupinfo.lpAttributeList['handle_list'] overriding close_fds", RuntimeWarning,
                              stacklevel=2)
        sys.audit("subprocess.Popen", executable, args, cwd, env)
        sys.audit("_winapi.CreateProcess", executable, args, cwd)

        # The generation is the backstop; a separate non-kill-on-close Job refusing breakaway lets a failed
        # publication or one service's stop end its whole tree by exact handle, without ending its peers.
        job = None
        result = None
        try:
            try:
                if (job := p.create_kill_on_close_job(kill_on_close=False)) is None:
                    raise OSError("Windows kept service Job creation failed")
                with self._generation_job._lock:  # never a closed, reusable handle value (``WorkerJob._close``)
                    if (generation := self._generation_job._handle) is None or self._generation_job.ending:
                        raise OSError("the generation's kept-services Job has ended or was asked to end")
                    if self._ouroboros_launch in _LAUNCHES:
                        raise OSError("that kept launch identity is already held")
                    result = _create_process_in_jobs(executable, args, cwd, env, startup, handles,
                                                     bool(handles) or not close_fds, flags, (generation, job))
                    self._launch_job = _JobWitness(job, containing=self._generation_job)
                    _LAUNCHES[self._ouroboros_launch] = self
                self._handle, self.pid = subprocess.Handle(result.hProcess), result.dwProcessId
                self._child_created = True
                p._kernel32.CloseHandle(result.hThread)
                if _PANIC:  # born after Panic's request reached the generation's Job: its own Job ends it below
                    raise OSError("Panic stopped this kept service at its birth")
            finally:
                self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)
        except BaseException as exc:
            if result is None:
                p.close_job(job)
            elif _PANIC:
                self._launch_job.panic_request()
            else:
                # Keep the Job (and any failed member evidence) for the generation's stop. The birth is not durable.
                self._publication_pending = False
                self._settlement_published = True  # no caller could register after this creation boundary failed
                with contextlib.suppress(Exception):
                    self._launch_job.request(timeout=0.0)
            if isinstance(exc, Exception):
                exc.process_not_started = result is None
            raise


def capture_process_stop_target(pid: int) -> dict:
    """Pin an already authorized process for a later wait-free stop request. The caller proves custody before
    AND after capture; a PID is not authority. Handles own their lifetime; Darwin's exit watch rejects a departed
    target. No attached-daemon Job is created: ordinary client close must preserve it."""
    from ouroboros import platform_layer as platform

    if pid <= 0 or pid == os.getpid():
        raise ValueError("invalid stop target")
    if platform.IS_WINDOWS:
        import _winapi
        handle = subprocess.Handle(_winapi.OpenProcess(0x1001, False, pid))
    elif platform.IS_MACOS:
        import select
        handle = select.kqueue()
        handle.control([select.kevent(pid, filter=select.KQ_FILTER_PROC,
                                     flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR,
                                     fflags=select.KQ_NOTE_EXIT | select.KQ_NOTE_EXEC)], 0, 0)
    else:
        import io
        handle = io.FileIO(os.pidfd_open(pid), mode="rb", closefd=True)
    return {"pid": pid, "handle": handle, "pgid": platform.process_group_id(pid)}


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


def retained_child_group(proc, *, release: bool = False, kill: bool = False, wait: float = 0.0,
                         measured: bool = False, busy: list | None = None) -> bool:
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
    """
    from ouroboros import platform_layer as platform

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
                return platform.kill_process_group_id(proc.pid)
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
    unknown = listed.NumberOfProcessIdsInList < listed.NumberOfAssignedProcesses  # a list cut at its capacity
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
    return None if unknown or waits - {0, 0x102} else 0x102 in waits


def release_job_members(held: dict) -> None:
    """Close every handle ``job_members_running`` keeps in ``held`` (nothing held: no native call)."""
    if held:
        from ouroboros import platform_layer as platform

        while held:
            platform._kernel32.CloseHandle(held.popitem()[1])


def job_process_counts(job_handle) -> tuple[int, int] | None:
    """Windows: a Job's own accounting (``QueryInformationJobObject`` class 1) as ``(TotalProcesses,
    ActiveProcesses)``. The first counts every process ever associated with the Job, ended ones too: only a new member
    grows it, one that ended between two reads of the Job's list included (``QuitEngineStop.retire``, ``_JobWitness``).
    None when unread."""
    from ouroboros import platform_layer as platform

    try:
        info = platform._JobAccounting()
        read = platform._kernel32.QueryInformationJobObject(job_handle, 1, platform.ctypes.byref(info),
                                                            platform.ctypes.sizeof(info), None)
    except Exception:
        return None
    return (int(info.TotalProcesses), int(info.ActiveProcesses)) if read else None
