"""Process-execution substrate shared by every command-running tool.

Owns the tracked subprocess registry, the one admission/publication protocol
its producers start/retire children through (``tracked_start``, ``retire_tracked``) and the restart
exit's own finalization scope (``exit_finalization``), its panic-time
request and the ordinary stop's tree kill, the one command wait that also
reads an in-process turn's Stop now (``communicate_or_stop``), the
PYTHONPATH scrubbing that keeps an external workspace from shadow-importing
Ouroboros, the single normalized per-command timeout resolution (which the
loop's outer wait reuses, ``command_timeout_for_call``) with the refusal a spent
task bound gives before any child starts, the return-code and complete
stdout/stderr rendering with the result of a child that never returned
(``unfinished_command_result``), and the probe that decides whether a
resolved cwd is reachable through the workspace executor. The
run_command/run_script handlers and the tool descriptors stay with
``tools/shell.py``.
"""

from __future__ import annotations

import logging
import math
import os
import pathlib
import subprocess
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from typing import Any, Callable, List, Mapping, Optional

from ouroboros.platform_layer import kill_process_tree, request_process_tree_kill, scrub_repo_from_pythonpath, subprocess_new_group_kwargs
from ouroboros.process_identity import process_kernel_birth
from ouroboros.process_containment import awaited_remains, consumed_on_a_fresh_sample, seconds_left, settled_remains
from ouroboros.platform_layer import (
    IS_WINDOWS,
    WINDOWS_CREATE_SUSPENDED,
    assign_pid_to_job,
    close_job,
    create_kill_on_close_job,
    job_has_running_member,
    observe_child_exit,
    retained_child_group,
    resume_process,
    terminate_job,
)
from ouroboros.config import SETTINGS_DEFAULTS, load_settings, runtime_environ
from ouroboros.owned_shutdown import stop_begun
from ouroboros.tools.registry import ToolContext
from ouroboros.deadline_utils import deadline_clamped_timeout_sec, deadline_expired
from ouroboros.workspace_executor import executor_ref_from_ctx
from ouroboros.workspace_executor import map_host_path as executor_map_host_path

log = logging.getLogger(__name__)

# Tracked process groups let panic kill descendant trees too. Publication and the Panic request
# never take a lock: a cleanup holding ``_subprocess_lock`` cannot keep a started child unnamed.
_active_subprocesses: set = set()
_subprocess_lock = threading.Lock()
_panic_requested = False
_spawning_subprocesses = 0  # admitted starts not yet published, or published into a stop not yet handed over
_start_settled = threading.Condition()  # guards only that count and its admission check; never held across I/O
_FINALIZING = threading.local()  # the restart exit's thread inside ``exit_finalization``
_RUN_SHELL_DEFAULT_TIMEOUT_SEC = 360


class CommandAdmissionClosed(RuntimeError):
    """Emergency Stop or this server generation's begun stop refused a tracked start before its Popen."""

    process_not_started = True


class CommandStopped(subprocess.SubprocessError):
    """Stop now ended an in-process turn's command wait (``communicate_or_stop``): neither a result nor a
    timeout. ``exit_observed`` is the observed end only (the child's exit and, where the caller's stop
    confirms the backend, that confirmation); otherwise it is unknown, never a confirmed kill.
    ``output``/``stderr`` keep everything the command wrote, whole."""

    def __init__(self, cmd: Any, output: str, stderr: str, *, exit_observed: bool) -> None:
        super().__init__(f"Stop now ended {cmd!r}; its exit was {'observed' if exit_observed else 'not observed'}")
        self.cmd, self.output, self.stderr, self.exit_observed = cmd, output, stderr, exit_observed


def unfinished_command_result(ctx: Any, ended: subprocess.SubprocessError, timeout_sec: int, tool: Optional[str], *,
                              root: str, cwd: Any) -> str:
    """The result of a run_command/run_script child that never returned, after its handler published the process
    facts: the calling ``tool``'s typed ``TOOL_TIMEOUT`` for its timeout, its ``SHELL_ERROR`` for Stop now
    (``CommandStopped``), never a success. The host killed the command; everything it wrote follows the host's words,
    masked. A timeout whose wait read neither stream says whether the command wrote anything is unknown."""
    from ouroboros.tools.tool_result import _publish_process_result

    if isinstance(ended, CommandStopped):
        seen = ("its exit was observed" if ended.exit_observed
                else "its exit was NOT observed, so whether it still runs is unknown")
        return _publish_process_result(ctx, "SHELL_ERROR", (
            f"⚠️ SHELL_ERROR ({tool or 'run_command'}): Stop now ended this turn while the command ran; the host sent "
            f"its process tree the timeout's own kill and {seen}{_oom_note(ended)} (root={root}, cwd={cwd}).\n\n"
            f"{_format_process_output(ended.output, ended.stderr)}"))
    wrote = ("The interrupted wait returned none of the command's output; whether it wrote any is unknown."
             if ended.output is None and ended.stderr is None
             else _format_process_output(_stream_text(ended.output), _stream_text(ended.stderr)))
    return _publish_process_result(ctx, "TOOL_TIMEOUT", (
        f"⚠️ TOOL_TIMEOUT ({tool or 'run_command'}): command exceeded the per-command timeout of {timeout_sec}s "
        f"and the host killed what it could still reach of its process tree{_oom_note(ended)}; a background child may survive untracked (root={root}, cwd={cwd}). NOTE: this is the per-command "
        f"FOREGROUND timeout, NOT the task deadline. For genuinely long-running compute (training, "
        f"sampling, large builds/downloads), start it with start_service and poll "
        f"service_status/service_logs while you do other work{_service_memory_note()}, or pass an explicit timeout_sec=<seconds> "
        f"(only the task's own deadline or budget narrows it) — and preserve a best-effort deliverable before the task deadline.\n\n{wrote}"))


def _oom_note(ended: Any) -> str:
    """The kernel's OOM count for the command's memory leaf, when one was recorded: a separate observation from the
    host's own kill, never merged into it (``process_facts._memory_reason``)."""
    from ouroboros.tools.process_facts import _memory_reason

    fact = getattr(ended, "memory_oom", None)
    return f"; separately, {_memory_reason(fact)}" if isinstance(fact, dict) else ""


def _service_memory_note() -> str:
    """Where commands get their own memory group, a service does not: say so beside the advice to start one."""
    from ouroboros import command_memory

    return (" (a service has no memory group of its own here: a runaway one can take the room of the whole runtime)"
            if command_memory.isolating() else "")


def turn_stop_reader(ctx: Any) -> Optional[Callable[[], Optional[bool]]]:
    """The Stop-now reader for a runner-owned turn, including pooled Presence. Ordinary pooled work
    keeps the worker kill; no turn has no reader (``owner_stop.in_process_stop_now``)."""
    waiter = getattr(ctx, "model_wait_context", None)
    if waiter is None:
        return None
    from supervisor.owner_stop import in_process_stop_now, runner_reads_stop

    if getattr(waiter, "worker_slot_held", True) and not runner_reads_stop(waiter):
        return None
    return lambda: in_process_stop_now(ctx)


def turn_control_reader(ctx: Any) -> Optional[Callable[[], Optional[bool]]]:
    """``turn_stop_reader`` widened, for a host wait that runs no command (the gate's wait for memory), to every
    control the turn's model wait reads (``TaskModelWait.control_reason``): a finalize control (Wrap up, a carrier's
    cooperative stop at teardown or Update), the task's deadlines. True on a control; None when Stop is unknown or
    the controls are unreadable (it stops nothing); else False. Reads only, by the waiter's private seen copy:
    delivery stays the loop's. Ordinary pooled work keeps the worker kill: no reader."""
    stop = turn_stop_reader(ctx)
    if stop is None:
        return None
    waiter = ctx.model_wait_context

    def read() -> Optional[bool]:
        stopped = stop()
        if stopped:
            return True
        try:
            return True if waiter.control_reason() else stopped
        except Exception:
            return None
    return read


def communicate_or_stop(proc: subprocess.Popen, timeout: Optional[float], stop: Optional[Callable[[], Any]],
                        end: Callable[[], Any]) -> tuple:
    """The one command wait. Without ``stop`` it is one ``proc.communicate(timeout)``. With a reader the same
    requested timeout is waited in slices of the in-flight control cadence (``config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC``)
    and only a reader answering True stops: an unknown read (``None``) stops nothing and claims no absent Stop. The
    deadline and Stop now end the work alike: ``end()`` once, the caller's own kill (False: it could not confirm the
    backend's end), then one read of what the command wrote, bounded at 5 s. ``TimeoutExpired`` carries those streams
    raw (bytes, str or None), ``CommandStopped`` decoded. A stream that read did not return keeps the latest an earlier
    wait carried; a stream no wait returned stays ``None``: unknown, never "no output"."""
    from ouroboros import config

    deadline = None if timeout is None else time.monotonic() + timeout
    seen, stopped, last = (None, None), False, None  # per stream, the latest an expired wait carried (POSIX keeps what it read)
    while not stopped:
        part = timeout if stop is None else config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC
        try:
            return proc.communicate(timeout=part if stop is None or deadline is None
                                    else min(part, max(0.0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired as expired:
            seen = _kept_streams(expired, seen)
            if stop is None or (deadline is not None and time.monotonic() >= deadline):
                last = expired  # only the wait that reaches the deadline keeps its exception: a poll leaves no cycle
                break
        stopped = stop() is True
    confirmed = end()
    try:
        output, stderr = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired as late:  # a descendant outside the group may still hold a pipe
        output, stderr = _kept_streams(late, seen)
    except Exception:  # the read is best effort: what earlier waits carried stays
        log.debug("No output read after the command's end", exc_info=True)
        output, stderr = seen
    exited = proc.poll() is not None  # reaps the killed child also when a detached descendant kept its pipe open
    if not stopped:  # the wait's own exception, re-raised as subprocess.run does, with what the read kept
        last.args, last.timeout, last.output, last.stderr = (proc.args, timeout), timeout, output, stderr
        raise last
    raise CommandStopped(proc.args, _stream_text(output), _stream_text(stderr),
                         exit_observed=exited and confirmed is not False)


def _kept_streams(expired: subprocess.TimeoutExpired, seen: tuple) -> tuple:
    """Per stream, what ``expired`` carried, else what an earlier wait did: one stream never replaces the other."""
    return tuple(now if now is not None else before for now, before in zip((expired.output, expired.stderr), seen))


def _stream_text(value: Any) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, (bytes, bytearray)) else value or ""


@contextmanager
def tracked_start():
    """Admit one tracked child and count it from before its Popen until its start settled.

    The yielded ``publish(proc)`` registers the handle Popen returned; producers call it before any
    durable registration, callback or reader can fail. A child published after Emergency Stop or the
    generation's stop door began is stopped here by its own starter, outside every lock, before the
    count is released, so the ordinary stop's wait (``kill_all_tracked_subprocesses``) never ends while
    that handover is still owed; inside ``exit_finalization`` only Emergency Stop refuses or stops it. A
    refused or failed start always settles. Never wraps a caller's Popen in a lock: the caller keeps its
    own Popen, operation-start gate and error provenance.

    Publication adds the handle, then reads the stop facts; a stop sets its fact, then snapshots. So a
    child is in the stop's snapshot or its publisher saw the stop, with no lock between them; the count
    is admitted under ``_start_settled``, which the stop's wait reads after its door began."""
    global _spawning_subprocesses
    finalizing = getattr(_FINALIZING, "active", False)
    with _start_settled:
        if _panic_requested or (not finalizing and stop_begun()):
            raise CommandAdmissionClosed("Emergency Stop has retired command admission" if _panic_requested else
                                         "this server generation's stop has begun: command admission is closed")
        _spawning_subprocesses += 1
    stopping: list = []

    def publish(proc):
        _record_group(proc)  # before Panic can name it: its request then reaches the whole tree
        _active_subprocesses.add(proc)
        if _panic_requested or (stop_begun() and not finalizing):
            stopping.append(proc)
        return proc

    try:
        # Direct git/skill callers share this boundary; interruption must still
        # settle admission. The census starts no process and holds no start lock.
        try:
            maintain_tracked_children()
        except Exception:
            log.debug("Tracked-child maintenance failed before spawn", exc_info=True)
        yield publish
    finally:
        try:
            for proc in stopping:  # Panic only requests; the ordinary stop's tree kill is synchronous
                if not _panic_requested and _held(proc).get("_ouroboros_stop_exit"):
                    _held(proc)["_ouroboros_kill_requested"] = True
                    _end_tree(proc)
                else:
                    request_process_tree_kill(proc) if _panic_requested else _kill_process_group(proc)
        except Exception:
            log.warning("A child published into a stop was not stopped by its starter; it stays tracked",
                        exc_info=True)
        finally:
            with _start_settled:
                _spawning_subprocesses -= 1
                _start_settled.notify_all()


@contextmanager
def exit_finalization():
    """The restart exit's own finalization (``store_switch.switch_at_restart``), entered after the
    generation's one stop finished: tracked starts on THIS thread pass that stop's closed admission and
    publication under their own timeouts. Emergency Stop still refuses and ends them; other threads, and
    this one after the block, stay refused."""
    previous = getattr(_FINALIZING, "active", False)
    _FINALIZING.active = True
    try:
        yield
    finally:
        _FINALIZING.active = previous


def start_refused_result(ctx: Any, exc: Exception, *, tool: str, where: str, started_ts: float) -> str:
    """The no-effect result of a start refused before any argv ran (memory leaf, admission): ``exc`` only when it is
    that typed refusal. Pause, the store and every other error propagate for their own typed handling."""
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.store import StoreError
    from ouroboros.tools.shell_effects import _pre_spawn_refusal

    if getattr(exc, "process_not_started", False) is not True or isinstance(exc, (OwnerPauseRefused, StoreError)):
        raise exc
    if getattr(exc, "memory_oom", None) is not None:
        _publish_unfinished_process_facts(ctx, started_ts, spawn_error=exc)
    return _pre_spawn_refusal(ctx, f"⚠️ TOOL_ERROR ({tool}): {exc}. The check was not run and no receipt was recorded. {where}.", tool=tool)


def _admit_gate() -> None:
    """The final Stop/Panic word, read inside the operation-start lock just before a gate opens."""
    from ouroboros import workspace_executor as we

    if _panic_requested or we._panic_requested or (stop_begun() and not getattr(_FINALIZING, "active", False)):
        raise CommandAdmissionClosed("Stop retired command admission before the gate opened")


def _tracked_subprocess_run(cmd, **kwargs):
    """subprocess.run replacement with process-tree tracking. When capturing TEXT
    output, decode tolerantly (errors='replace') so binary stdout/stderr (a MIPS
    interpreter, a DOOM framebuffer, raw bytes) surfaces as readable text instead
    of raising UnicodeDecodeError and collapsing the whole call into a
    shell_error. ``stop`` (``turn_stop_reader``) lets an in-process turn's Stop now
    end the wait through the timeout's own group kill (``communicate_or_stop``).
    ``memory`` (default off) runs the command in its own memory leaf where the packaged unit
    supports it (``command_memory.gated_start``): no argv runs unplaced and unregistered; the
    result keeps the original argv. A failed custody write releases the placed command with the
    ordinary ``host_unconfirmed`` fact (it may run). With ``memory`` the timeout is one absolute bound
    from entry: checked in the final admission just before the launch (gated or plain), and only what
    remains after registration is waited for. The leaf's OOM facts ride on the result, a timeout and a
    Stop alike (``memory_oom``)."""
    timeout = kwargs.pop("timeout", None)
    deadline = None if timeout is None else time.monotonic() + timeout
    stop = kwargs.pop("stop", None)
    memory = kwargs.pop("memory", False)
    record_path = None
    if kwargs.get("text") or kwargs.get("universal_newlines"):
        kwargs.setdefault("errors", "replace")
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    kwargs.update(subprocess_new_group_kwargs())
    from ouroboros.process_scope import record_task_group, scoped_child_env, task_launch_target
    from ouroboros.tool_custody import external_handoff, invocation_binding, start_unborn

    binding = invocation_binding()
    target = task_launch_target(binding)
    if target is not None:
        # The task scope marker rides THIS launch's env only (never os.environ): the
        # child and whatever it leaves behind belong to the task until the task ends
        # (DEVELOPMENT "Process Custody Rule"); the command's own process group is
        # recorded below, which is what reaches a platform binary on macOS.
        kwargs["env"] = scoped_child_env(kwargs["env"] if kwargs.get("env") is not None else os.environ, target)
    confirmed = external_handoff("shell_process")
    proc, attempted, lease, original = None, False, None, cmd

    try:
        from ouroboros import command_memory
        from ouroboros.owner_pause import operation_start

        if memory and isinstance(cmd, (list, tuple)) and cmd and not kwargs.get("shell"):
            lease = command_memory.begin(deadline)  # None: unsupported layout, the old path below; a refusal: before any argv
        if lease is not None:
            def spawn(gate_cmd, gate_env, pass_fds):
                nonlocal proc, attempted
                attempted = True
                proc = contained_popen(subprocess.Popen, gate_cmd, **{**kwargs, "env": gate_env, "stdin": subprocess.PIPE,
                                                                     "pass_fds": pass_fds})
                publish(proc)  # before the spawning owner can exit
                return proc

            with tracked_start() as publish:
                proc, record_path = command_memory.gated_start(
                    lease, cmd, dict(kwargs["env"] if kwargs.get("env") is not None else os.environ), kwargs.get("cwd"),
                    spawn=spawn, confirmed=confirmed, owed=bool(binding.get("task_id")), target=target,
                    drive_root=pathlib.Path(binding["drive_root"]) if binding.get("drive_root") else None,
                    extra={"executor_type": "local", "executor_id": "host"}, deadline=deadline, stop=stop)
        if lease is None:
            with tracked_start() as publish, operation_start():
                if memory:  # the bound began at entry: the gate's preparation and the maintenance above used part of it
                    command_memory.check_deadline(deadline)
                attempted = True
                try:
                    proc = contained_popen(subprocess.Popen, cmd, **kwargs)
                except (OSError, ValueError) as exc:
                    if not hasattr(exc, "process_not_started"):
                        exc.process_not_started = True
                    raise
                publish(proc)  # before the spawning owner can exit
            if target is not None:  # task scope only; the foreground receipt keeps its own condition below
                record_task_group(*target, proc.pid)
            if binding.get("drive_root") and binding.get("task_id"):
                from ouroboros.workspace_executor import _register_process
                record_path = _register_process(pathlib.Path(binding["drive_root"]), {
                    "record_type": "foreground", "executor_type": "local", "executor_id": "host", "host_pid": proc.pid})
                if record_path is not None:
                    confirmed()  # root receipt; retained tree custody stays with this process
        if memory and timeout is not None:
            timeout = max(0.0, deadline - time.monotonic())  # the wait gets only what preparation and registration left
    except BaseException as exc:
        if proc is None and (not attempted or start_unborn(exc, subprocess.Popen)):  # a born child stays owed
            confirmed()
        elif proc is not None:
            retire_tracked(proc)
        if lease is not None:
            facts = lease.finish(proc.pid if proc is not None else 0)
            if proc is not None:
                attach_memory_facts(exc, facts, proc)
        raise
    ended = None
    try:
        stdout, stderr = communicate_or_stop(proc, timeout, lease.watch(stop) if lease is not None else stop,
                                             lambda: _kill_process_group(proc))
        ended = subprocess.CompletedProcess(original, proc.returncode, stdout, stderr)
        return ended
    except (subprocess.TimeoutExpired, CommandStopped) as interrupted:
        ended = interrupted
        raise
    finally:  # after this wait's own group kill its members may still be exiting: retirement re-reads briefly
        retire_tracked(proc, killed=isinstance(ended, (subprocess.TimeoutExpired, CommandStopped)) or None)
        if lease is not None:
            attach_memory_facts(ended, lease.finish(proc.pid), proc)  # after retire_tracked: the kernel's counts
        if proc.poll() is not None:
            confirmed()
            from ouroboros.workspace_executor import _forget_process
            _forget_process(record_path)


def attach_memory_facts(ended, facts, proc) -> None:
    """The leaf's OOM facts on whatever ended the wait: the result, a timeout or a Stop (``memory_oom``), so the host's
    interruption and the kernel's OOM count stay two independent observations. Nothing when nothing happened."""
    from ouroboros.command_memory import facts_worth_publishing

    if ended is not None:
        ended.memory_oom = facts_worth_publishing(facts, proc.returncode)


def execute_local_gated(executor, cmd, cwd, deadline, *, env, target, drive_root, stop, started):
    """The local executor's memory-gated start (``workspace_executor._execute_local``): ``command_memory.gated_start``
    with the executor's foreground record, bounded by the caller's absolute ``deadline``. None where the layout has no
    memory support: the caller's old start runs."""
    from ouroboros import command_memory
    from ouroboros import workspace_executor as we
    from ouroboros.tool_custody import external_handoff, invocation_binding, start_unborn

    if (lease := command_memory.begin(deadline)) is None:
        return None
    proc, record_path, confirmed, attempted = None, None, None, False
    try:
        confirmed = external_handoff("workspace_process")

        def spawn(gate_cmd, gate_env, pass_fds):
            nonlocal proc, attempted
            attempted = True
            proc = subprocess.Popen(gate_cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.PIPE,
                                    text=True, errors="replace", env=gate_env, pass_fds=pass_fds, **subprocess_new_group_kwargs())
            we._FOREGROUND[proc] = (None, executor.kind)  # named to Stop at once
            if we._panic_requested:
                request_process_tree_kill(proc)
            return proc

        proc, record_path = command_memory.gated_start(
            lease, cmd, env, cwd, spawn=spawn, confirmed=confirmed, drive_root=drive_root, target=target,
            owed=bool(invocation_binding().get("task_id")),
            extra={"executor_type": executor.kind, "executor_id": executor.executor_id, "cwd": str(cwd), "cmd": we._redacted_cmd(cmd)},
            deadline=deadline, stop=stop)
    except BaseException as exc:
        we._FOREGROUND.pop(proc, None)
        if proc is None and confirmed is not None and (not attempted or start_unborn(exc, subprocess.Popen)):
            confirmed()  # no process exists: the external-handoff duty is discharged here (an exited shim's was, in gated_start)
        facts = lease.finish(proc.pid if proc is not None else 0)
        if proc is not None:
            attach_memory_facts(exc, facts, proc)
        raise
    we._FOREGROUND[proc] = (record_path, executor.kind)
    ended = None
    try:
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        stdout, stderr = communicate_or_stop(proc, remaining, lease.watch(stop), lambda: kill_process_tree(proc))
        ended = we.ExecutorResult(proc.returncode, stdout or "", stderr or "",
                                  we._trace(executor, str(cwd), cmd, proc.returncode, started),
                                  [str(part) for part in cmd], operation_outcome="completed")
        return ended
    except (subprocess.TimeoutExpired, CommandStopped) as interrupted:
        ended = interrupted
        raise
    finally:
        we._FOREGROUND.pop(proc, None)
        attach_memory_facts(ended, lease.finish(proc.pid), proc)
        if proc.poll() is not None:
            confirmed()
            we._forget_process(record_path)


def _held(proc) -> dict:
    return getattr(proc, "__dict__", {})


_GENUINE_POPEN = subprocess.Popen  # the stdlib class itself: a test's patched name, wrapper or subclass is not it


class _RetainedPopen(subprocess.Popen):
    """Return the root's status without relinquishing its POSIX group identity.

    waitid(WNOWAIT) leaves the exited leader waitable: its PID cannot be recycled while this owner retains it. The
    same Popen waits/communicates and returns the same status. Whole-tree retirement consumes it, after measuring
    the tree empty; so does the finalizer of a handle nobody holds, which measures nothing and proves nothing.
    """

    def __init__(self, *args, **kwargs):
        self._ouroboros_group_lock = threading.Lock()
        self._ouroboros_group_held = False
        self._ouroboros_group_birth = ""
        super().__init__(*args, **kwargs)
        self._ouroboros_group_birth = process_kernel_birth(self.pid)
        self._ouroboros_group_held = True  # contained_popen supplied start_new_session
        self._ouroboros_pgid = self.pid

    def _observe(self, pid, flags):
        try:
            return observe_child_exit(pid, flags)
        except ChildProcessError:
            self._ouroboros_group_held = False
            raise

    def _internal_poll(self, _deadstate=None):
        # Keep Popen's nonblocking wait lock and status semantics, using our
        # observer directly. Its private _internal_poll arguments vary between
        # supported CPython versions (3.14 no longer accepts _waitpid).
        if self.returncode is not None or not self._waitpid_lock.acquire(False):
            return self.returncode
        try:
            if self.returncode is None:
                try:
                    pid, status = self._observe(self.pid, os.WNOHANG)
                    if pid == self.pid:
                        self._handle_exitstatus(status)
                except OSError as exc:
                    if _deadstate is not None:
                        self.returncode = _deadstate
                    elif isinstance(exc, ChildProcessError):
                        self.returncode = 0  # same missing-status result as Popen
        finally:
            self._waitpid_lock.release()
        return self.returncode

    def _try_wait(self, wait_flags):
        try:
            return self._observe(self.pid, wait_flags)
        except ChildProcessError:
            return self.pid, 0  # stdlib's missing-status result; tree ownership stays unknown

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Published live/unknown trees have a strong registry reference. This
        # covers an unpublished caller's disposal and failed Popen construction.
        # At interpreter teardown the kernel will consume our waitable children;
        # Python's import machinery may already be gone (including in cyclic GC).
        if _is_finalizing():
            return
        super().__del__()
        if getattr(self, "returncode", None) is not None and self._ouroboros_group_held:
            retained_child_group(self, release=True)  # unmeasured: it leaves no proof that the tree ended


class _ContainedPopen(subprocess.Popen):
    """A Windows tracked child born into its own Job (``contained_popen``): created suspended, assigned to a Job
    that refuses breakaway and does not kill on close, then resumed, so nothing it starts runs outside that Job,
    whatever its parent chain. An MSYS2/Cygwin exec ends the Windows process that started the next program, which
    a ``taskkill /T`` walk cannot pass, and every MSYS2 spawn breaks away from a Job that permits it (ARCHITECTURE
    §1). A child its Job cannot hold still runs, its tree's end unknown (``_tree_remains``); one that cannot be
    resumed never runs: its end is requested (or disclosed unconfirmed) and its start refused."""

    def _execute_child(self, *args, **kwargs):
        super()._execute_child(*args, **kwargs)
        self._ouroboros_containment_attempted = True
        job = create_kill_on_close_job(kill_on_close=False)  # leftovers outlive the command, as a group's do
        if job is not None and assign_pid_to_job(job, self.pid):
            self._ouroboros_job = job
            weakref.finalize(self, close_job, job)
        else:
            close_job(job)
            log.warning("Tracked child %d runs without its own Job; its tree's end stays unknown", self.pid)
        if not resume_process(self.pid):  # it never ran: end it and refuse the start
            # Popen will raise before the caller can publish this already-created child.
            # Keep its handle for Panic/settlement even if the first end request fails.
            _active_subprocesses.add(self)
            receipt = request_process_tree_kill(self)
            end = ("its end was requested before it ran" if receipt.get("requested") else
                   f"its end is unconfirmed ({receipt.get('error', 'no request issued')})")
            log.error("Tracked child %d could not be resumed; %s", self.pid, end)
            error = OSError(f"tracked child {self.pid} could not be resumed; {end}")
            error.process_not_started = False  # Created but never resumed is not a failed CreateProcess.
            raise error


def contained_popen(popen_cls, *args, **kwargs):
    """Start a tracked child: ``popen_cls(*args, **kwargs)``, born contained on Windows (``_ContainedPopen``):
    CREATE_SUSPENDED alone joins the producer's own flags, so no process group or console changes with it. POSIX
    retains the new session leader with WNOWAIT until its tree settles. Both platforms pass patched classes
    through unchanged; test doubles must supply an explicit containment measurement."""
    if popen_cls is not _GENUINE_POPEN:
        return popen_cls(*args, **kwargs)
    if not IS_WINDOWS:
        if not kwargs.get("start_new_session"):
            raise ValueError("tracked POSIX children require their own session")
        return _RetainedPopen(*args, **kwargs)
    return _ContainedPopen(*args, **{**kwargs, "creationflags": kwargs.get("creationflags", 0) | WINDOWS_CREATE_SUSPENDED})


def _record_group(proc) -> None:
    """Publish the containment witness established at birth by ``contained_popen``."""
    # A raw Popen or a numeric PGID is not a retained containment witness.
    # contained_popen establishes the group at birth, including fast exits.
    if _held(proc).get("_ouroboros_group_held"):
        proc._ouroboros_pgid = proc.pid


def _kill_process_group(proc):
    """Kill a subprocess tree through the tree owner (a tracked Windows child: its own Job)."""
    _held(proc)["_ouroboros_kill_requested"] = True  # this owner's own kill: its retirement may settle (retire_tracked)
    kill_process_tree(proc)


def _tree_remains(proc, *, live_groups: Optional[dict[int, bool]] = None, wait: float = 0.0) -> Optional[bool]:
    """After its root's exit: whether what its containment holds still runs (its recorded group, or its Job's
    members). None when nothing measured holds it, so an exited root never stands for its tree."""
    held = _held(proc)
    if held.get("_ouroboros_tree_settled"):
        return False
    if held.get("_ouroboros_pgid"):
        if "_ouroboros_group_held" not in held or not retained_child_group(proc, wait=wait):
            # No witness: an unknown/reaped/recycled leader, or a lock another owner held past ``wait`` (the ordinary
            # stop's own), cannot vouch for this number. One that a measured retirement consumed (None) proved it empty.
            return False if held.get("_ouroboros_group_held", 0) is None else None
        from ouroboros.process_containment import process_group_has_live_members
        if live_groups is not None:
            return live_groups.get(held["_ouroboros_pgid"])
        return process_group_has_live_members(held["_ouroboros_pgid"])
    if held.get("_ouroboros_job") is None:
        return None
    return job_has_running_member(held["_ouroboros_job"])


def retire_tracked(proc, *, live_groups: Optional[dict[int, bool]] = None, killed: Optional[bool] = None,
                   deadline: Optional[float] = None) -> bool:
    """Release only an exited root AND a measured empty tree; otherwise retain it.

    A task-group record is discovery, not transfer of this live OS witness.
    Foreground/external receipts describe the root separately. Idle workers
    keep this registry alive; stop/idle probes and Linux spawn retries retire
    naturally ended trees. Spawn retries wait for the owner's first attempt,
    so publication bookkeeping can still read the retained leader's identity.
    ``deadline`` is the ordinary stop's: only inside it does retirement wait for the handle's other owner.
    """
    held = _held(proc)
    if live_groups is None:
        held["_ouroboros_retirement_pending"] = True
    if proc.poll() is None:
        return False
    own = held.get("_ouroboros_kill_requested") or proc.poll() == -9  # this registry's kill, or a root dead of SIGKILL
    def sample():  # the batch's snapshot, or this moment's read inside what the ordinary stop's deadline still allows
        return (_tree_remains(proc, live_groups=live_groups) if live_groups is not None else settled_remains(
            lambda: _tree_remains(proc, wait=seconds_left(deadline)), held, bool(own if killed is None else killed)))
    if not consumed_on_a_fresh_sample(
            sample, lambda busy: retained_child_group(proc, release=True, measured=True, busy=busy),
            lambda left: retained_child_group(proc, wait=left), held, deadline):
        return False  # not measured empty, its other owner still there, or its release refused: kept, unsettled
    held["_ouroboros_tree_settled"] = True
    _active_subprocesses.discard(proc)
    return True


def _end_tree(proc) -> None:
    """Request a held group/Job's end even after root exit. Unknown Job membership
    is no obstacle to terminating that owned Job; no numeric fallback for lost groups."""
    if "_ouroboros_group_held" in _held(proc):
        _kill_process_group(proc)
    elif (job := _held(proc).get("_ouroboros_job")) is not None:
        if job_has_running_member(job) is not False:  # the handle is authority even when the membership read failed
            terminate_job(job, *_held(proc).get("_ouroboros_stop_exit", ()))  # a writer's own Stop exit code
    elif proc.poll() is None:
        _kill_process_group(proc)


def kill_all_tracked_subprocesses(*, request_only=False, deadline=None):
    """Request owned kills without waiting for a lock (Panic), or stop the tracked children (ordinary cleanup).

    The ordinary stop kills its snapshot through the tree owner (``_end_tree``). With the generation stop's
    ``deadline`` (admission is already closed) it also waits, until then, for starts still in flight and for a
    handle's lock its child's own starter is on (``awaited_remains``, ``retire_tracked``), stops what they published,
    and confirms and retires each exit; without one it adds no wait. An exit is the root's and, measured, its
    contained tree's (``_tree_remains``): a dead root whose descendants may still hold its pipes has not exited. Only
    handles it retired, or found retired, leave the registry: a concurrent publication, an unconfirmed kill or an
    unknown tree keeps its name. Returns ``None`` when every child it addressed exited and was retired, else the
    ``pids`` it could not confirm or retire and the ``unpublished`` starts it could not see, which no record names."""
    global _panic_requested
    if request_only:
        _panic_requested = True
        return [request_process_tree_kill(proc) for proc in _active_subprocesses.copy()]
    procs = list(_active_subprocesses.copy())  # whole-set copies and updates: no publisher waits on this stop
    for proc in procs:
        _end_tree(proc)
    if deadline is not None:
        with _start_settled:
            _start_settled.wait_for(lambda: not _spawning_subprocesses, max(0.0, deadline - time.monotonic()))
        late = [proc for proc in _active_subprocesses.copy() if proc not in procs]
        for proc in late:  # its starter already handed it to the tree kill; this stop confirms the exit
            _end_tree(proc)
        procs += late
    alive = [proc for proc in procs if not (  # killed=False: the stop's deadline is its only wait, no settle window
        _exit_observed(proc, deadline) and retire_tracked(proc, killed=False, deadline=deadline))]
    with _start_settled:
        unpublished = _spawning_subprocesses
    if alive or unpublished:
        return {"state": "unconfirmed", "pids": sorted(proc.pid for proc in alive), "unpublished": unpublished}
    return None


def _exit_observed(proc, deadline) -> bool:
    try:
        if deadline is not None:
            proc.wait(timeout=seconds_left(deadline))
    except subprocess.TimeoutExpired:
        return False
    return proc.poll() is not None and awaited_remains(lambda wait: _tree_remains(proc, wait=wait), deadline) is False


def unsettled_tracked_children() -> Optional[dict]:
    """What a joined stop must still disclose, without a wait: tracked children whose root or contained
    tree may still run, and starts still in flight (a publication after the stop ran is stopped by its
    starter, not confirmed). Linux batches exited held groups into one census; macOS/Windows keep per-handle paths."""
    from ouroboros.process_containment import process_groups_have_live_members

    procs = list(_active_subprocesses.copy())
    batched = [proc for proc in procs
               if _held(proc).get("_ouroboros_pgid") and _held(proc).get("_ouroboros_group_held")
               and not _held(proc).get("_ouroboros_tree_settled") and proc.poll() is not None]
    census = (process_groups_have_live_members({int(_held(p)["_ouroboros_pgid"]) for p in batched})
              if batched else None)
    if census is None and batched and not IS_WINDOWS and os.path.isdir("/proc"):
        census = {}  # unreadable Linux /proc stays unknown in one batch instead of N scalar retries
    batched_ids = {id(proc) for proc in batched} if census is not None else set()
    alive = []
    for proc in procs:
        if id(proc) in batched_ids:
            _held(proc)["_ouroboros_retirement_pending"] = True
            retired = retire_tracked(proc, live_groups=census)
        else:
            retired = retire_tracked(proc, killed=False)  # this probe adds no wait
        if not retired:
            alive.append(proc.pid)
    alive.sort()
    with _start_settled:
        unpublished = _spawning_subprocesses
    return {"state": "unconfirmed", "pids": alive, "unpublished": unpublished} if alive or unpublished else None


def maintain_tracked_children() -> None:
    """Retry exited trees at spawn boundaries; Linux batches a non-spawning census.

    The snapshot belongs to this call, never to the shared process handles. An
    unreadable census retains POSIX groups without falling back to per-group ps.
    Jobs keep owner/idle/stop retirement. No global waitpid consumes others' status.
    """
    from ouroboros.process_containment import process_groups_have_live_members

    candidates = [proc for proc in _active_subprocesses.copy()
                  if _held(proc).get("_ouroboros_retirement_pending")
                  and _held(proc).get("_ouroboros_pgid") and proc.poll() is not None]
    if not candidates:
        return
    pgids = {int(_held(proc).get("_ouroboros_pgid", 0) or 0) for proc in candidates}
    census = process_groups_have_live_members(pgids) or {}
    for proc in candidates:
        pgid = int(_held(proc).get("_ouroboros_pgid", 0) or 0)
        if census.get(pgid) is not False:
            continue  # no identity lock/probe for a live or unknown POSIX group
        retire_tracked(proc, live_groups=census)


def _shell_env_for_cwd(ctx: ToolContext, work_dir: pathlib.Path) -> dict:
    """For a command whose cwd is OUTSIDE the Ouroboros system repo (an external
    workspace / target project, e.g. SWE-bench dig-direct ``/app``), return an
    env copy with the repo dir scrubbed from ``PYTHONPATH`` so the target cannot
    shadow-import Ouroboros's own modules (R2). ``ctx.repo_dir`` stays pinned to
    the Ouroboros repo even in workspace mode, so this is the authoritative
    in-repo test. Every child receives the task environment; in-repo commands
    retain the repository Python path. A cwd inside the bound body candidate gets
    the candidate's own isolated environment instead (``body_candidate``): its
    code must never resolve the serving data root or repository."""
    from ouroboros import body_candidate

    isolated = body_candidate.process_environment(ctx, work_dir)
    if isolated is not None:
        return isolated
    env = runtime_environ()
    from ouroboros.node_runtime import forward_playwright_node

    forward_playwright_node(env)
    try:
        system_repo = pathlib.Path(getattr(ctx, "repo_dir")).resolve(strict=False)
        wd = pathlib.Path(work_dir).resolve(strict=False)
    except Exception:
        return env
    if wd == system_repo or wd.is_relative_to(system_repo):
        return env
    return scrub_repo_from_pythonpath(env, system_repo)


def command_bound_spent(ctx: ToolContext | None) -> bool:
    """Whether the task's real bound is already spent: its owner deadline has passed or its
    explicit execution window (#939) has none left. A command started now would outlive the
    bound by design, so the handlers refuse before any child starts, as ``delegate_start``
    does; a bound still running, however short, is a clamp, not a refusal."""
    if ctx is None:
        return False
    from ouroboros.model_wait import explicit_execution_window_remaining

    execution_left = explicit_execution_window_remaining(ctx)
    return deadline_expired(ctx) or (execution_left is not None and execution_left <= 0)


def _longest_command_wait() -> tuple[int, str]:
    """The longest wait one command can be given here and the wait that sets it: a physical representation, not a
    policy. The loop's outer wait on the call's future takes at most ``threading.TIMEOUT_MAX`` and adds the settlement
    margin; where ``subprocess`` reads the child's pipes with ``selectors.PollSelector`` (POSIX), ``poll(2)`` takes a C
    ``int`` of milliseconds. Past either, the wait raised OverflowError instead of running the command."""
    import selectors

    from ouroboros.config import NESTED_SETTLEMENT_MARGIN_SEC

    bounds = [(int(threading.TIMEOUT_MAX) - NESTED_SETTLEMENT_MARGIN_SEC,
               "the call's outer wait: threading.TIMEOUT_MAX less the settlement margin")]
    if os.name != "nt" and hasattr(selectors, "PollSelector"):
        bounds.append(((2**31 - 1) // 1000, "the child's pipe reader: poll(2) takes a C int of milliseconds"))
    return min(bounds)


def _requested_command_timeout(default_timeout_sec: int, override_sec: Any = None) -> tuple[float, str]:
    """The REQUESTED per-command timeout and where it came from, one precedence chain: per-call ``timeout_sec`` > env
    ``OUROBOROS_TOOL_TIMEOUT_SEC`` > settings.json > config ``SETTINGS_DEFAULTS`` > the in-code last resort. A
    non-finite ``timeout_sec`` (JSON ``1e400``, ``-Infinity``, ``NaN``) stays itself for the refusal to name; a
    non-positive or non-numeric one asks for nothing, as before. An env/settings value equal to the config default is
    honored (the prior ``!= default_setting`` skip fell through to the in-code 360 s)."""
    if isinstance(override_sec, float) and not math.isfinite(override_sec):
        return override_sec, "timeout_sec"
    try:
        requested = int(override_sec) if override_sec is not None else 0
    except (TypeError, ValueError):
        requested = 0
    if requested > 0:
        return requested, "timeout_sec"
    raw = str(os.environ.get("OUROBOROS_TOOL_TIMEOUT_SEC", "") or "").strip()
    try:
        if raw and int(raw) > 0:
            return int(raw), "Tool Timeout (OUROBOROS_TOOL_TIMEOUT_SEC)"
    except ValueError:
        pass
    try:
        settings_val = int(load_settings().get("OUROBOROS_TOOL_TIMEOUT_SEC") or 0)
        if settings_val > 0:
            return settings_val, "Tool Timeout (OUROBOROS_TOOL_TIMEOUT_SEC)"
    except Exception:
        pass
    cfg_default = int(SETTINGS_DEFAULTS.get("OUROBOROS_TOOL_TIMEOUT_SEC") or 0)
    return (cfg_default if cfg_default > 0 else int(default_timeout_sec)), "the default timeout"


def command_start_refusal(ctx: ToolContext | None, tool_name: str, override_sec: Any = None) -> str:
    """Why a command must not start ('' when it may), decided before any child exists: the task's real bound is spent
    (``command_bound_spent``), or its timeout asks for a wait this platform cannot represent
    (``_longest_command_wait``), a non-finite one included. A representable timeout is never narrowed here."""
    if command_bound_spent(ctx):
        return (f"⚠️ TASK_DEADLINE_BLOCKED ({tool_name}): this task's deadline or execution budget is already "
                "spent, so no command was started. Finalize with the verified work so far.")
    requested, source = _requested_command_timeout(_RUN_SHELL_DEFAULT_TIMEOUT_SEC, override_sec)
    longest, bound = _longest_command_wait()
    if 0 < requested <= longest:  # compared as parsed: a JSON integer may lie past any float, NaN compares false
        return ""
    return (f"⚠️ TOOL_ARG_ERROR ({tool_name}): {source}={requested!r} seconds is not a wait this platform can "
            f"represent; one command here waits at most {longest} seconds ({bound}). No command was started: ask for "
            f"at most {longest} seconds, or use start_service for longer work.")


def _resolve_effective_timeout(
    default_timeout_sec: int,
    ctx: ToolContext | None = None,
    override_sec: int | None = None,
) -> int:
    """Resolve the effective per-command timeout as ONE normalized pipeline: the REQUESTED value
    (``_requested_command_timeout``), narrowed only by the task's real bound: the nearer of the owner
    deadline and the explicit execution window, less the finalization reserve
    (``deadline_utils.deadline_clamped_timeout_sec``, the network tools' clamp too).

    A request is honored as written: no separate per-call ceiling (the owner retired
    ``OUROBOROS_PER_CALL_TIMEOUT_CEILING_SEC``), no floor that widens a short request, no
    half of the remainder held back. Inside the reserve the child gets 1 s, a fast typed
    timeout; a spent bound gets 1 s here and the handlers start nothing (``command_start_refusal``,
    checked just before the child starts), so no resolution outlives it. A request this
    platform cannot wait on is refused before any child starts, and the resolution stays within
    that wait. The loop's outer wait (``loop_tool_execution._get_tool_timeout``) also takes a saved
    Tool Timeout of its own: one past ``threading.TIMEOUT_MAX`` still raises there, for every tool.
    """
    requested, _source = _requested_command_timeout(default_timeout_sec, override_sec)
    longest, _bound = _longest_command_wait()
    requested = requested if 0 < requested <= longest else longest
    # Narrow toward the task's real bound; never widen, never past a spent one.
    if ctx is not None:
        if command_bound_spent(ctx):
            return 1
        requested = deadline_clamped_timeout_sec(ctx, requested)
    return max(1, int(requested))


# The handlers that bound their child with ``_resolve_effective_timeout``. The loop's outer
# wait resolves the same value here and adds its settlement margin, so whatever sets the
# bound (override, environment, settings, default, ceiling or task deadline) the child's own
# cleanly reported timeout fires first. The margin covers ordinary settlement, not work after
# the child: verify_and_record's executor probes can outlast it, and that result then settles
# late (``late_tool_results``) (#1376). Only these three are aligned here: skill_exec,
# extensions and MCP keep their own child bounds and outer windows.
COMMAND_TIMEOUT_TOOLS = frozenset({"run_command", "run_script", "verify_and_record"})


def command_timeout_for_call(tool_name: str, args: Mapping[str, Any], ctx: ToolContext | None = None) -> Optional[int]:
    """The child timeout ``tool_name``'s handler will use for dispatched ``args``, or ``None``
    when the tool does not bound a child through this resolution. Dispatch has already folded
    the ``timeout`` alias into ``timeout_sec`` (``tool_resolution._normalize_tool_call_args``)."""
    if tool_name not in COMMAND_TIMEOUT_TOOLS:
        return None
    return _resolve_effective_timeout(_RUN_SHELL_DEFAULT_TIMEOUT_SEC, ctx, override_sec=args.get("timeout_sec"))


def _format_process_output(stdout: str, stderr: str) -> str:
    """The complete labelled output with its diagnostic copies masked, each stream as it was written.

    No bound is applied here: the producer's whole text reaches the exact-source delivery
    (``tool_result_delivery``), which keeps it readable and bounds only what the mind is shown."""
    from ouroboros.tools.process_facts import redact_process_data

    stdout_text = redact_process_data(str(stdout or ""), stream=True)
    stderr_text = redact_process_data(str(stderr or ""), stream=True)
    parts: List[str] = []
    if stdout_text.strip():
        parts.append(f"STDOUT:\n{stdout_text}")
    if stderr_text.strip():
        parts.append(f"STDERR:\n{stderr_text}")
    return "\n\n".join(parts) if parts else "STDOUT:\n(empty)"


def _executor_can_run_cwd(ctx: ToolContext, work_dir: pathlib.Path) -> bool:
    """Whether the command goes to the executor; an unmapped cwd runs on the host only when host fallback is
    permitted (never for managed or docker_exec, whose dispatch refuses via ``ExecutorPathRefused``)."""
    executor_ref = executor_ref_from_ctx(ctx)
    if executor_ref is None:
        return False
    try:
        executor_map_host_path(executor_ref, pathlib.Path(work_dir).resolve(strict=False))
        return True
    except Exception:
        return executor_ref.forbids_host_fallback

def _publish_finished_process_facts(ctx, res, started_ts) -> int:
    """Typed process facts (R5) for a returned child, measured structurally —
    never re-derived from prose. Returns the child's lifetime in ms."""
    from ouroboros.tools.process_facts import (
        active_resolved_runtime,
        publish_process_facts,
    )

    lived_ms = max(0, int((time.monotonic() - started_ts) * 1000))
    publish_process_facts(
        returncode=getattr(res, "returncode", None),
        started_ts=started_ts,
        resolved_runtime=active_resolved_runtime(ctx),
        memory_oom=getattr(res, "memory_oom", None),
    )
    return lived_ms


def _publish_unfinished_process_facts(
    ctx, started_ts, *, timed_out: bool = False, spawn_error: BaseException | None = None, killed: bool = False,
    memory_oom=None,
) -> None:
    """Typed facts for a child with no returncode (timeout / pre-exec failure).

    There is no exit code to publish here — that is exactly the case the typed
    family names instead of leaving silent: ``timed_out`` (with the host kill
    that enforces the deadline) for a child the deadline stopped, and
    ``pre_exec_failure`` carrying the platform's exception class for a child
    that never reached exec. Duration and the attested substituted runtime ride
    along as before.

    An ``OSError`` from the spawn is what a PRE-EXEC failure looks like
    (FileNotFoundError, PermissionError, ...): the command never ran and the
    exception class is the honest typed cause. Any other exception is a
    host-side failure AROUND the run and claims no pre-exec cause. ``memory_oom`` is the
    kernel's OOM count for the command's memory leaf, independent of the host's kill."""
    from ouroboros.tools.process_facts import (
        active_resolved_runtime,
        publish_process_facts,
    )

    publish_process_facts(started_ts=started_ts,
                          resolved_runtime=active_resolved_runtime(ctx),
                          timed_out=timed_out,
                          # The deadline is enforced BY the host killing the
                          # subprocess tree, so a timeout is always also a host
                          # kill — the one fact a Windows kill can still carry. A Stop now kill
                          # (``killed``) is claimed only once its exit was observed.
                          killed_by_host=timed_out or killed,
                          pre_exec_failure=(
                              type(spawn_error).__name__
                              if isinstance(spawn_error, OSError) or getattr(spawn_error, "memory_oom", None) else ""),
                          memory_oom=memory_oom or getattr(spawn_error, "memory_oom", None))
