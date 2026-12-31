"""What runs INSIDE a worker child process, from entry to crash record.

The pool that spawns workers and the code a worker runs are different worlds:
nothing here reads the pool's state, because none of it exists in this process.
The entry point binds the repo and drive roots it was told to serve, installs
the log sink that streams this worker's lines back over the event queue, runs
the task, and records a crash the parent would otherwise never see.

``worker_main`` stays a module-level function so it remains picklable: on
platforms that spawn rather than fork, the child re-imports it by name.
"""

from __future__ import annotations

import logging
import json
import pathlib
import time
from typing import Any
from ouroboros.observability import stamp_finalization_enqueue
from ouroboros.utils import error_fields, utc_now_iso
from supervisor.log_addressing import task_event_queue

log = logging.getLogger(__name__)
WORKER_CUSTODY_FAILED = 74  # boot failed before readiness; the watcher bounds retries just as for a silent start


# Log types the worker sink does NOT forward: each already reaches the dashboard
# live via a dedicated EVENT_Q sibling/handler, so forwarding the worker's
# append_jsonl copy too would double-broadcast. A task_checkpoint producer
# appends its own durable rows and then emits the one live frame explicitly
# (loop_messages._emit_checkpoint_event), so its append copy is exactly the
# frame that must not go out twice.


WORKER_LOG_SINK_SUPPRESSED_TYPES = frozenset({
    # The durable start/wait-ended rows share the live frame's payload (#1316).
    "tool_call", "tool_call_started", "tool_call_timeout",
    "llm_round", "task_checkpoint", "task_done", "llm_usage",
    "provider_incomplete_response", "llm_empty_response", "provider_body_error", "provider_content_refusal",
    "review_cycles_exhausted",
})


def _current_custody_session_id() -> str:
    """Server-side custody session id to hand to spawned workers (best-effort)."""
    try:
        from ouroboros.process_custody import current_custody_session_id
        return current_custody_session_id()
    except Exception:
        return ""


def _bind_worker_repo_root(repo_dir: str, drive_root: str = "") -> None:
    """Point git_ops' roots at the repo and data dir this worker was told to serve.

    ``git_ops.REPO_DIR`` is a module global with no env fallback, and ``git_ops.init()`` is never
    called at boot, so a worker inherits the hardcoded ``~/Ouroboros/repo`` default. Under the
    spawn start method (macOS/Windows) the child re-imports the module and gets that default even
    when it serves a checkout somewhere else — and ``update_merge._update_tx_marker_path()``
    resolves through it, so the worker's managed-update tool gate would read ANOTHER repo's
    transaction. Bind it from the ``repo_dir`` this worker already receives.

    ``DRIVE_ROOT`` moves with it: the same re-import leaves it on the default data dir, so a
    worker serving a custom install would write git_ops' rescue snapshots and logs under an
    unrelated home directory. Both values are handed to this process; the branch names and
    REMOTE_URL are NOT, which is also why this is a direct assignment rather than
    ``git_ops.init()`` — init() would overwrite them with its own defaults, silently retargeting
    an install whose branches differ. They keep whatever the child imported.
    """
    import pathlib as _pl

    from supervisor import git_ops as _git_ops

    _git_ops.REPO_DIR = _pl.Path(repo_dir)
    if drive_root:
        _git_ops.DRIVE_ROOT = _pl.Path(drive_root)


def write_bytecode_to_prefix_only(drive_root: str) -> None:
    """Let this worker cache its bytecode, only into a prefix inside its data dir.

    The launcher points the prefix at ``data/state/pycache.noindex``, and with a prefix Python
    writes bytecode only there, never beside a source and so never into a signed bundle
    (WA6, the reason the launcher sets ``PYTHONDONTWRITEBYTECODE``); the next worker then
    loads its import graph instead of recompiling it on every boot. No prefix, or one
    outside the data dir (a developer's, a test harness's), changes nothing, and the
    inherited environment still keeps every other child this process starts from writing.
    An older launcher's legacy ``state/pycache`` (this prefix, and the one children inherit)
    moves to the unindexed tree before any write (``unindexed.bytecode_prefix``).
    """
    import os
    import sys

    from ouroboros.unindexed import bytecode_prefix

    if not sys.pycache_prefix:
        return
    sys.pycache_prefix = bytecode_prefix(drive_root, sys.pycache_prefix)
    if os.environ.get("PYTHONPYCACHEPREFIX"):
        os.environ["PYTHONPYCACHEPREFIX"] = bytecode_prefix(drive_root, os.environ["PYTHONPYCACHEPREFIX"])
    try:
        inside = pathlib.Path(sys.pycache_prefix).resolve().is_relative_to(pathlib.Path(drive_root).resolve())
    except (OSError, RuntimeError, ValueError):
        return
    if inside:
        sys.dont_write_bytecode = False


def _prepare_worker_task_runtime() -> None:
    """Load the managed-update authorization path before a live merge can conflict."""
    import supervisor.update_merge  # noqa: F401


_CLEAN_BASE_CHECK_SEC = 5.0  # one budget for the three probes; a probe it cuts short adds the runner's collection


def _clean_base_refusal(expected_sha: str, clock=time.monotonic) -> str:
    """Why this child may not warm its code on ``expected_sha`` (#2988), or "" on Git's positive read of that clean
    base: HEAD is exactly it, status lists nothing (untracked files too, whatever ``status.showUntrackedFiles``
    says) and skipped no directory or rule source; no ``MERGE_HEAD`` carrier stands where Git names it, in Git's
    own bytes. Check each tracked probe's rc first, within one short budget for all three. Doubt skips only the
    warm-up; readiness still publishes."""
    import os

    from ouroboros.git_observation import git_scan_env, git_scan_output, git_status_args
    from supervisor import git_ops as _g

    repo, deadline, answers = _g.current_repo_dir(), clock() + _CLEAN_BASE_CHECK_SEC, {}
    env = git_scan_env()
    for probe, args in (("head", ("rev-parse", "--verify", "HEAD")),
                        ("status", git_status_args()),
                        ("merge_head", ("rev-parse", "--git-path", "MERGE_HEAD"))):
        left = deadline - clock()
        if left <= 0:
            return f"{probe}_budget"
        rc, answers[probe], stderr = _g._run_git_process_bounded(["git", *args], timeout=left, cwd=repo,
                                                                env=env, text=False)
        if rc != 0:
            return f"{probe}_rc_{rc}"
        if probe == "head" and answers[probe].rstrip(b"\r\n") != expected_sha.encode():
            return "head"
        if probe == "status":
            out, _, warning = git_scan_output(answers[probe], stderr)
            if warning:
                return f"status_scan_warning: {warning[:240]}"
            if out:
                return "status"
    answer = answers["merge_head"]  # Git prints the path unquoted: a newline before its own end is the path's
    carrier = answer[:-1] if answer.endswith(b"\n") else b""  # only Git's line end goes, LF or CRLF
    carrier = carrier[:-1] if carrier.endswith(b"\r") else carrier
    if os.path.basename(carrier) != b"MERGE_HEAD":
        return "merge_head_answer"  # not one path named exactly MERGE_HEAD
    try:
        os.lstat(os.path.join(repo, os.fsdecode(carrier)))  # a main clone's carrier is relative to its top
    except FileNotFoundError:
        return ""  # the one proof of absence
    except OSError:
        return "merge_head_unreadable"
    return "merge_head"  # a carrier stands, whatever it holds


def _warm_own_code(wid: int, base: str) -> dict:
    """A child told the clean ``base`` of the start an assisted update owns (``workers.spawn_workers``, #2988) checks
    it (``_clean_base_refusal``) and only on that base runs the first-party import walk before its ``worker_ready``,
    so a later function-local import of a module the walk found is already resident. The row tells what came of the
    request: ``preload`` with ``preload_failed`` (what the walk could not import) or ``preload_skipped`` (why not);
    the check and the walk are the birth's ``preload_check`` and ``preload`` sections. Neither withholds readiness."""
    from ouroboros.context_timing import timed

    try:
        skipped = timed("preload_check", _clean_base_refusal, base)
    except Exception as exc:
        log.warning("Worker %s could not check its base", wid, exc_info=True)
        skipped = f"check: {type(exc).__name__}"
    if skipped:
        return {"preload": False, "preload_skipped": skipped}
    try:
        from supervisor.worker_chat_lane import preload_first_party_code

        return {"preload": True, "preload_failed": timed("preload", preload_first_party_code)}
    except Exception as exc:
        log.warning("Worker %s could not warm its own code", wid, exc_info=True)
        return {"preload": True, "preload_failed": [f"preload_first_party_code: {type(exc).__name__}"]}


def local_work_settled() -> bool:
    """The idle probe's one answer: no tool future, review or paid sender of this process is owed.

    Handoffs register the new owner before the old one settles: a tool that starts a review
    registers it (``review_operation._LIVE``) during its own execution, and a review's
    inspection calls are tool futures registered before the review can close. Tools a review
    started cannot start reviews (their allowlist is read-only), so producers, reviews, then
    producers again sees every chain: reviews-then-producers misses a tool that hands off to a
    review between the two reads, producers-then-reviews misses a review that hands off to an
    inspection tool between them (tests/test_worker_local_quiescence.py pins both).
    """
    from ouroboros.review_operation import local_reviews_settled
    from ouroboros.skill_lifecycle_queue import local_skill_reviews_settled
    from ouroboros.tool_custody import local_producers_settled

    return (local_producers_settled() and local_skill_reviews_settled()
            and local_reviews_settled() and local_producers_settled())


def _retained_rows_after_drain() -> int:
    """The best-effort dialogue rows this idle worker still holds after one drain: a retirement kills
    without finalizers, so the server counts them lost (``worker_retired``) only if it really retires
    this worker; a kept one retries them at its next append or task end."""
    try:
        from ouroboros import dialogue_retry

        if dialogue_retry.snapshot()["rows"]:
            dialogue_retry.drain()
        return int(dialogue_retry.snapshot()["rows"])
    except Exception:
        log.debug("Dialogue retry state unreadable at the idle probe", exc_info=True)
        return 0


def _adopt_published_extensions(pool_drive_root: str) -> None:
    """Catch up with the server's extension generation before the task runs.

    A worker loads extensions ONCE, at spawn, so a skill enabled after that was
    invisible to every task this process served until the pool respawned: the
    model calling the fresh tool got "Unknown tool" while /api/extensions
    truthfully reported it live. This is the natural point to notice — the task
    is about to materialize its tool catalog — and the steady state costs one
    small JSON read, with a bounded reload only when the generations differ.

    The root is the POOL's, never the task's: a subagent or headless task
    carries its own forked ``drive_root``, which has no extension registry of
    its own and would read as "nothing published". This process loaded its
    extensions from the pool root at spawn, and the server publishes there, so
    that is the only root the two generations are comparable in.
    """
    try:
        from ouroboros.config import get_skills_repo_path, load_settings
        from ouroboros.extension_reconcile_queue import adopt_published_extension_generation

        adopt_published_extension_generation(
            pathlib.Path(pool_drive_root),
            load_settings,
            repo_path=get_skills_repo_path() or None,
        )
    except Exception:
        log.debug("extension generation adoption failed", exc_info=True)


def spawn_worker_process(ctx, wid, in_q, out_q, repo_dir, drive_root, *, preload_base=""):
    """Bind a private emergency channel to this exact worker before it starts (``preload_base``: ``worker_main``)."""
    import multiprocessing
    import socket
    import weakref
    from functools import partial

    parent, child = socket.socketpair()
    try:
        parent.setblocking(False)
        # Only fork on macOS must avoid native proxy lookup. Tell every child its spawner's policy.
        from ouroboros import platform_layer
        from ouroboros.utils import transport_no_proxy
        from ouroboros.settings_integrity import worker_launch_inputs

        start_method = getattr(ctx, "get_start_method", None)
        method = str(start_method() if callable(start_method) else "")
        if method == "forkserver" and platform_layer.IS_LINUX and not platform_layer.can_hold_children():
            log.warning("This Linux gives no process descriptors: worker %s starts by spawn", wid)
            ctx = multiprocessing.get_context("spawn")
        no_proxy = (method == "fork" and platform_layer.IS_MACOS) or transport_no_proxy()
        args = (wid, in_q, out_q, str(repo_dir), str(drive_root), _current_custody_session_id(), child, no_proxy)
        kwargs = {"launch_inputs": worker_launch_inputs()}
        if preload_base:  # only an assisted update's start names its base
            kwargs["preload_base"] = preload_base
        proc = ctx.Process(target=worker_main, args=args, kwargs=kwargs)
        proc.daemon = True
        platform_layer.hold_child(proc, child, parent)
        proc.start()
        if (launch := platform_layer.held_child(proc)) is not None and not launch.admit():
            # The first child is still outside worker_main. Closing our end refuses admission, even if it
            # hasn't finished importing yet. Only the new child can ever read this slot's queue.
            parent.close()
            child.close()
            from ouroboros.server_control import panic_termination_requested

            if panic_termination_requested():
                raise RuntimeError("worker launch cancelled by Panic")
            log.warning("Worker %s launch could not be held. Retrying by spawn", wid)
            return spawn_worker_process(multiprocessing.get_context("spawn"), wid, in_q, out_q, repo_dir,
                                        drive_root, preload_base=preload_base)
    except BaseException:
        parent.close()
        raise
    finally:
        child.close()
    proc._ouroboros_stop_request = partial(request_worker_stop, weakref.proxy(proc))
    proc._ouroboros_stop_socket = parent  # last: a Panic that already lists this child calls the request once it sees it
    weakref.finalize(proc, parent.close)  # fallback for failed/abandoned pool installation
    return proc


def request_worker_stop(proc):
    """Ask the worker's owners first; force our native child to stop after a bound.

    On Linux the native backstop uses the descriptor proved before admission or the unreaped direct child.
    It works before the lifeline is installed, even if the worker hangs.

    Panic budget: local child owners get 250 ms (``request_worker_owned_stops``),
    the lifeline bounds its callback at 500 ms, and this backstop requests the
    native kill at 750 ms whatever the lifeline did.
    """
    import threading

    native_kill = proc._popen.kill  # retain the owned native child even if the pool drops its Process
    backstop = getattr(proc, "_ouroboros_stop_backstop", None)
    native_request = getattr(proc, "_ouroboros_stop_native_request", None)
    if native_request is None:
        native_request = {"requested": False, "error": "native backstop not completed"}
        proc._ouroboros_stop_native_request = native_request

    def force_stop():
        try:
            native_kill()  # same native operation as Process.kill; no join or application callback
            native_request.update(requested=True, error="")
        except Exception as exc:
            native_request.update(requested=False, error=f"{type(exc).__name__}: {exc}")

    if backstop is None:
        # Give held child owners their bounded request phase before root death.
        # Retain the native child owner until its request; no PID rediscovery.
        backstop = threading.Timer(0.75, force_stop)
        backstop.daemon = True
        proc._ouroboros_stop_backstop = backstop
        try:
            backstop.start()
        except RuntimeError:
            force_stop()  # inability to start a timer cannot remove the native stop
    try:
        proc._ouroboros_stop_socket.send(b"!")
        requested, error = True, ""
    except OSError as exc:
        requested, error = False, type(exc).__name__
    return {"pid": proc.pid, "requested": requested, "scope": "worker_owners",
            "confirmation": "unconfirmed", "error": error,
            "root_backstop": "armed_native_owner", "native_request": native_request,
            "limit": "unpublished spawns/unresponsive child owners unconfirmed"}


def close_worker_stop_channel(proc):
    """Retire parent IPC without cancelling a still-owed native stop request."""
    channel = getattr(proc, "_ouroboros_stop_socket", None)
    if channel is not None:
        channel.close()
    backstop = getattr(proc, "_ouroboros_stop_backstop", None)
    if backstop is not None and proc.exitcode is not None:
        backstop.cancel()
        if backstop.ident is not None:
            backstop.join(timeout=1)
        proc._ouroboros_stop_backstop = None


def request_worker_owned_stops(drive_root):
    """Attempt local owner requests independently within one 250 ms budget.

    Only loaded modules can hold local owners. Do not import an absent owner
    (or wait for an in-flight import) during Emergency Stop. An unpublished
    Popen or an unresponsive owner remains unconfirmed, never a death proof.
    """
    import sys
    import threading
    import time

    deadline = time.monotonic() + 0.25
    results, threads = {}, []

    def request(module_name, method, *, manager=False):
        try:
            module = sys.modules.get(module_name)
            if module is None:
                results[module_name] = {"requested": False, "error": "owner module unavailable"}
                return
            owner = getattr(module, method)
            if manager:
                owner = owner(create=False)
                value = owner.panic_stop(request_only=True) if owner is not None else []
            else:
                value = owner(request_only=True)
                if module_name == "ouroboros.tools.shell_process":
                    # Give returning spawns a bounded chance to publish; already
                    # held children received their requests before this wait.
                    while module._spawning_subprocesses and time.monotonic() < deadline:
                        time.sleep(0.001)
                    value.extend(owner(request_only=True))
                    if module._spawning_subprocesses:
                        value.append({"requested": False, "error": "spawn still unpublished"})
            results[module_name] = value
        except BaseException as exc:
            results[module_name] = {"requested": False, "error": type(exc).__name__}

    for module_name, method, manager in (
        ("ouroboros.tools.shell_process", "kill_all_tracked_subprocesses", False),
        ("ouroboros.workspace_executor", "kill_all_foreground", False),
        ("ouroboros.memory_view_job", "stop_jobs", False),
        ("ouroboros.tools.services", "kill_all_services", False),
        ("ouroboros.extension_companion", "panic_kill_all", False),
        ("ouroboros.claudexor_daemon", "get_owned_daemon", True),
        ("ouroboros.local_model", "get_manager", True),
    ):
        results[module_name] = {"requested": False, "error": "owner request unfinished"}
        thread = threading.Thread(target=request, args=(module_name, method),
                                  kwargs={"manager": manager}, daemon=True)
        try:
            thread.start()
            threads.append(thread)
        except RuntimeError:
            continue
    for thread in threads:
        thread.join(timeout=max(0, deadline - time.monotonic()))
    return results


def _configure_worker_logging() -> None:
    """Give a real pool child its own process logging (stream handler, redaction,
    crash hooks) whatever module the parent ran as ``__main__``; ``worker_main``
    run inside another process leaves logging to that host process."""
    import multiprocessing

    if multiprocessing.parent_process() is not None:
        from ouroboros.process_logging import configure_process_logging

        configure_process_logging(drive_logs=None)


def _register_own_process(wid: int, drive_root: str) -> None:
    """Enter this pool child in the process ledger (``process_custody``) before it does any work.

    It writes its own number while it runs, so the row can name nobody else. Its parent cannot promise that: a
    forkserver frees an ended child's number before it tells the parent, and a ``waitpid`` on another thread hides
    the end, so ``is_alive()`` may still say yes of a number that already belongs to another program. The row names
    no group: the next start ends an orphan by its measured tree. ``worker_main`` run inside another process writes none.
    """
    import multiprocessing
    import os

    if multiprocessing.parent_process() is None:
        return
    from ouroboros.config import WORKER_READY_MAX_ATTEMPTS, WORKER_READY_WINDOW_SEC
    from ouroboros.process_custody import record_process

    # Leave time to boot even if the parent never saw worker_starting and grants no extension.
    record_process(pathlib.Path(drive_root), pid=os.getpid(), cmd=f"ouroboros-worker-{wid}", purpose=f"worker:{wid}",
                   scope="session", reap_process_group=False,
                   lock_timeout_sec=WORKER_READY_WINDOW_SEC / WORKER_READY_MAX_ATTEMPTS)


def worker_main(wid: int, in_q: Any, out_q: Any, repo_dir: str, drive_root: str,
                custody_session_id: str = "", stop_socket=None, transport_no_proxy: Any = None,
                preload_base: str = "", *, launch_inputs: dict[str, str] | None = None) -> None:
    import os as _os
    # Mark this process as a worker BEFORE importing the agent/LLM stack (a process fact:
    # ownership, lifelines, custody), and state the spawner's transport policy beside it
    # (``utils.transport_no_proxy``): a child forked on macOS avoids OS proxy resolution (the
    # fork-safety guard: no _scproxy/SCDynamicStoreCopyProxies on the child side of fork);
    # any other carrier keeps the server's own policy (``spawn_worker_process``
    # states it to every child). An entry called without it keeps the legacy worker default.
    _os.environ["OUROBOROS_IN_WORKER"] = "1"
    if transport_no_proxy is not None:
        _os.environ["OUROBOROS_PROXY_LOOKUP_FORBIDDEN"] = "1" if transport_no_proxy else "0"
    if transport_no_proxy:  # no library here asks the system: Python does so only where the environment names nothing
        for name, other in (("no_proxy", "NO_PROXY"), ("NO_PROXY", "no_proxy")):  # an empty first one hides the second
            _os.environ[name] = _os.environ.get(name) or _os.environ.get(other) or "localhost"
    write_bytecode_to_prefix_only(drive_root)  # before the agent's import graph
    from ouroboros import platform_darwin_abi

    platform_darwin_abi.go_before_ordinary_work(platform_darwin_abi.BEHIND_THE_SERVER)  # its turns are waited for
    # The birth's own receipt on ``worker_ready``: wall and thread CPU of its steps (``import``,
    # ``reload_all``, ``make_agent``) and the work they counted (``context_timing``).
    import contextlib
    import importlib

    from ouroboros.context_timing import measured_sections, section_spans, timed

    birth_window = contextlib.ExitStack()
    birth_window.enter_context(measured_sections())
    # Pin the executing source before this process loads the agent, and so before
    # worker_ready lets an assisted update land another generation (preflight_receipts).
    from ouroboros.preflight_receipts import capture_executing_source_baseline

    capture_executing_source_baseline()
    # Before ANY import that resolves the update-tx marker through git_ops (see
    # _bind_worker_repo_root): a spawned child would otherwise gate on the hardcoded default repo.
    _bind_worker_repo_root(repo_dir, drive_root)
    if launch_inputs is not None:  # only the trusted pool's Process bootstrap passes these, never a task
        from ouroboros.settings_integrity import bind_worker_launch_inputs

        bind_worker_launch_inputs(launch_inputs)
    try:
        _configure_worker_logging()
    except Exception:
        import traceback as _tb_boot  # logging itself failed: stderr is all that is left

        _tb_boot.print_exc()
    # Entry progress precedes extension loading and agent construction. If logging
    # fails, the parent retains the ordinary readiness window rather than losing the child.
    try:
        from ouroboros.utils import append_jsonl, utc_now_iso

        append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl", {
            "ts": utc_now_iso(), "type": "worker_starting",
            "worker_id": wid, "pid": _os.getpid(), "phase": "entry",
        })
    except Exception:
        log.debug("Worker entry progress unavailable", exc_info=True)
    # Adopt the server's custody session id. Under the 'spawn' start method this
    # process re-imported process_custody and minted a fresh _SESSION_ID; without
    # adopting the server's id, every service/process this worker records looks
    # foreign to the server's reaper and gets killed at the next reap tick —
    # even a still-running task's services. Passed as an arg (not env) so it
    # cannot survive a server re-exec. See process_custody.adopt_session_id.
    import traceback as _tb

    try:
        if custody_session_id:
            from ouroboros.process_custody import adopt_session_id
            adopt_session_id(custody_session_id)
        elif stop_socket is not None:
            raise RuntimeError("missing worker custody session")
        # Lifeline: if the supervisor dies abruptly, this worker would keep running
        # LLM rounds invisibly — group-suicide instead. It watches the spawner's
        # parent sentinel, not the ppid: under forkserver the parent is the
        # forkserver, which outlives a dead supervisor while any worker lives.
        try:
            from ouroboros.process_custody import start_parent_lifeline

            start_parent_lifeline(label=f"worker-{wid}", stop_socket=stop_socket,
                                  before_exit=lambda: request_worker_owned_stops(drive_root))
        except Exception:
            pass
        # The ledger must know this child before it leaves the server's group (check_stray_server_processes).
        _register_own_process(wid, drive_root)
    except Exception as _e:
        birth_window.close()
        _log_worker_crash(wid, pathlib.Path(drive_root), "process_custody", _e, _tb.format_exc())
        raise SystemExit(WORKER_CUSTODY_FAILED) from _e
    from ouroboros.platform_layer import create_new_session
    create_new_session()
    # This worker's memory views are captured by short jobs (``memory_view_job``): a read that grows with the
    # installation's history stays in no process that outlives it. A module changed on disk from here on is another source.
    from ouroboros import memory_view_job

    memory_view_job.JOBS_SINCE = time.time()
    # Stream this worker's append_jsonl log lines to the dashboard Logs panel.
    # The WS log sink lives only in the main process, so without this every
    # worker-task log line (queued/evolution/review/subagent) is written to file
    # but never broadcast live — the "not all logs arrive" gap. Forward over the
    # existing EVENT_Q -> _handle_log_event -> push_log path, suppressing
    # WORKER_LOG_SINK_SUPPRESSED_TYPES (see the constant's comment for the
    # exactly-once rationale per group).
    try:
        from ouroboros.utils import emit_log_event, set_log_sink
        from supervisor.log_addressing import stamp_recorded_row

        def _worker_log_sink(obj: Any) -> None:
            if isinstance(obj, dict) and str(obj.get("type") or "") in WORKER_LOG_SINK_SUPPRESSED_TYPES:
                return
            # A row this worker appended names only its task: stamp that task's
            # chat and lineage by value (the task's own endpoint, by task id), so
            # the frame still routes when the supervisor handles it after task_done.
            emit_log_event(out_q, stamp_recorded_row(dict(obj)) if isinstance(obj, dict) else obj,
                           log_label="worker log")

        set_log_sink(_worker_log_sink)
    except Exception:
        pass
    try:
        from supervisor.worker_chat_lane import bind_worker_bus

        bind_worker_bus(out_q)  # a carrier's title broadcasts travel as frames of this bus
    except Exception:
        pass
    try:
        from ouroboros.peer_channel_queue import bind_worker_event_queue

        bind_worker_event_queue(out_q)  # peer link delivery wakes forward to the server coordinator
    except Exception:
        pass
    import sys as _sys
    import pathlib as _pathlib
    if not getattr(_sys, 'frozen', False):
        _sys.path.insert(0, repo_dir)
    _drive = _pathlib.Path(drive_root)
    # Every worker must pin the runtime-mode baseline. Spawn and forkserver do
    # not inherit live parent memory, so the pin travels through the
    # parent-exported OUROBOROS_BOOT_RUNTIME_MODE environment key (config.py
    # _resolve_baseline_from_env). This keeps the elevation ratchet consistent.
    try:
        from ouroboros.config import initialize_runtime_mode_baseline
        initialize_runtime_mode_baseline()
    except Exception as _e:
        # Non-fatal: save_settings still has env-var fallback gating.
        try:
            _log_worker_crash(wid, _drive, "init_baseline", _e, _tb.format_exc())
        except Exception:
            pass
    # Guards BOTH extension entry points below: the spawn-time load and the
    # per-task generation adoption must refuse the same real-data-dir case.
    extensions_owned = True
    try:
        from ouroboros.config import get_skills_repo_path, load_settings as _load_settings

        _reload_extensions = timed("import", importlib.import_module, "ouroboros.extension_loader").reload_all
        pytest_default_real_data_dir = (
            "pytest" in _sys.modules
            and not _os.environ.get("OUROBOROS_DATA_DIR")
            and _drive.resolve(strict=False) == (_pathlib.Path.home() / "Ouroboros" / "data").resolve(strict=False)
        )
        if pytest_default_real_data_dir:
            extensions_owned = False
            try:
                append_jsonl(_drive / "logs" / "supervisor.jsonl", {
                    "ts": utc_now_iso(),
                    "type": "worker_extension_reload_skipped",
                    "worker_id": wid,
                    "reason": "pytest_default_real_data_dir",
                })
            except Exception:
                pass
        else:
            _repo_path = get_skills_repo_path()
            timed("reload_all", lambda: _reload_extensions(_drive, _load_settings, repo_path=_repo_path or None))
    except Exception as _e:
        try:
            _log_worker_crash(wid, _drive, "extension_reload", _e, _tb.format_exc())
        except Exception:
            pass
    try:
        from functools import partial

        make_agent = timed("import", importlib.import_module, "ouroboros.agent").make_agent
        from ouroboros.owner_wait import worker_owner_wait
        agent = timed("make_agent", lambda: make_agent(repo_dir=repo_dir, drive_root=drive_root, event_queue=out_q))
        agent.owner_wait_callback = partial(worker_owner_wait, wid, in_q, out_q)
    except Exception as _e:
        birth_window.close()
        _log_worker_crash(wid, _drive, "make_agent", _e, _tb.format_exc())
        return
    # The births are measured first, in their own try: a failing checkout read must
    # neither leave them unbound for the idle probe nor suppress readiness. An empty
    # birth is honest; the parent then matches this child by its own Process pid.
    birth = kernel_birth = ""
    try:
        from ouroboros.platform_layer import process_start_time
        from ouroboros.process_identity import process_kernel_birth

        kernel_birth = process_kernel_birth(_os.getpid()) or ""  # never raises
        birth = str(process_start_time(_os.getpid()) or "")
    except Exception:
        log.warning("Worker %s could not measure its own process birth", wid, exc_info=True)
    try:
        _prepare_worker_task_runtime()
        warmed = _warm_own_code(wid, preload_base) if preload_base else {}
        from ouroboros.utils import append_jsonl as _append_jsonl
        from ouroboros.utils import get_git_info as _get_git_info
        from ouroboros.utils import utc_now_iso as _utc_now_iso

        from supervisor.conversation_lane import carrier_rss

        _branch, _sha = _get_git_info(_pathlib.Path(repo_dir))  # best-effort, diagnostic only
        _append_jsonl(_drive / "logs" / "events.jsonl", {
            "ts": _utc_now_iso(), "type": "worker_ready", "worker_id": wid,
            "pid": _os.getpid(), "process_birth": birth, "kernel_birth": kernel_birth,
            "git_branch": _branch, "git_sha": _sha,
            **carrier_rss(),  # a fresh worker's own size, on every install (the plan's per-install measurement)
            **section_spans(),  # the birth: sections_ms / sections_cpu_ms of its steps and their counted work
            **warmed,  # a told child only: preload with preload_failed, or preload_skipped
        })
    except Exception as _e:
        _log_worker_crash(wid, _drive, "worker_ready", _e, _tb.format_exc())
    finally:
        birth_window.close()  # a task's own windows are its own
    import queue as _queue
    from ouroboros.budget_pause import _HOLD_POLL_SEC

    from ouroboros import custody_owed

    # A fact owed later (a late tool or review callback on another thread) wakes this wait
    # through its own queue; the last spare worker gets no probe at all.
    custody_owed.bind_wake(lambda: in_q.put({"type": "custody_owed_wake"}))
    probe = None  # an idle-retirement token, answered only once no local producer is owed
    while True:
        task = None  # the wait below holds nothing of the turn before it
        try:
            try:
                # Only an outstanding probe or an owed custody write is rechecked, at the hold
                # cadence: never an idle timer.
                task = in_q.get(timeout=_HOLD_POLL_SEC) if probe or custody_owed.pending() else in_q.get()
                if task is not None and task.get("type") == "custody_owed_wake":
                    raise _queue.Empty  # the owed write is this wake's only duty
            except _queue.Empty:
                custody_owed.drain()
                if probe is None:
                    continue  # nothing to answer: the owed write was this wake's only duty
                task = probe
            if task is None or task.get("type") == "shutdown":
                break
            if task.get("type") == "worker_quiescence":
                try:
                    probe = None if local_work_settled() else task  # the handoff invariant lives there
                except Exception:
                    probe = task  # unknown defers; the bounded recheck retries, never a crash
                    log.warning("Idle probe could not prove local quiescence", exc_info=True)
                if probe is None:
                    out_q.put({"type": "worker_quiescent", "worker_id": wid, "pid": _os.getpid(),
                               "process_birth": birth, "kernel_birth": kernel_birth,
                               "token": str(task.get("token") or ""),
                               "retained_rows": _retained_rows_after_drain()})
                continue
            probe = None
            if extensions_owned:
                _adopt_published_extensions(drive_root)
            run_worker_task(agent, task, wid=wid, out_q=out_q, repo_dir=repo_dir, drive_root=drive_root)
        except Exception as _e:
            _log_worker_crash(wid, _drive, "handle_task", _e, _tb.format_exc())
            return


def run_worker_task(agent: Any, task: dict, *, wid: int, out_q: Any, repo_dir: str, drive_root: str,
                    on_failure: Any = None) -> None:
    """One task's body, in whichever process carries it: a conversation turn's first step
    (``worker_chat_lane.prepare_conversation_task``), the agent's ``handle_task`` and the returned
    frames. The inline executors run this same body on a thread of the server process;
    ``on_failure(runner, error)`` may claim a failure (a live call's own close and refusal) by
    returning True before the ordinary exception terminal is recorded."""
    from ouroboros import store_timing
    from ouroboros.agent import make_agent

    _drive = pathlib.Path(drive_root)
    task_drive_root = str(task.get("drive_root") or drive_root)
    runner = agent
    if task_drive_root != str(drive_root):
        runner = make_agent(
            repo_dir=repo_dir,
            drive_root=task_drive_root,
            event_queue=out_q,
            budget_drive_root=str(task.get("budget_drive_root") or drive_root),
        )
        runner.owner_wait_callback = agent.owner_wait_callback
    # A conversation turn's execution facts: its receipt, its endpoint hooks (the Stop
    # marker, the namer, the phase observer) and this thread's store meter. Any other
    # task's endpoint observes only its start phases (#2862), through the same producer.
    carrier_turn = None
    if task.get("_conversation_prepare"):
        from supervisor.worker_chat_lane import CarrierTurn

        carrier_turn = CarrierTurn(task, task_drive_root, out_q, worker_id=wid)
        hooks = carrier_turn.hooks()
    else:
        from supervisor.worker_chat_lane import pooled_turn_phases

        hooks = {"on_frame": pooled_turn_phases(task, out_q, worker_id=wid).observe}
    # The task's own endpoint (the direct lane's TurnEventQueue shape): every
    # telemetry frame this task emits — live, or from a callback that
    # outlives it — carries its chat and lineage by value, so the
    # supervisor can handle it after task_done without a RUNNING row.
    task_queue = task_event_queue(out_q, task, **hooks)
    pool_queue = getattr(runner, "_event_queue", None)
    runner._event_queue = task_queue
    # The turn binds its context on its own copy of the catalog: a producer that outlives the turn keeps reading the
    # turn's own context, and the process keeps nothing of an ended turn (its plan and memory view go with it).
    catalog = getattr(runner, "tools", None)
    if hasattr(catalog, "copy_for"):
        runner.tools = catalog.copy_for(catalog._ctx)
    from ouroboros import memory_view_job

    memory_view_job.bind_turn(task.get("id"), lambda: runner._emit_task_heartbeat(str(task.get("id") or ""), "running"))
    try:
        try:
            with store_timing.metered() as meter:
                if carrier_turn is not None:
                    carrier_turn.execution.meter = meter
                events = _run_task_body(runner, task, task_drive_root, task_queue, repo_dir, wid)
        except Exception as task_error:
            if on_failure is not None and on_failure(runner, task_error):
                return
            events = None
            if not task.get("_presence_run") and (carrier_turn is not None or _owner_input_refused(task, task_error)):
                # A conversation turn's failure is its own terminal, with the owner's keyed final (the old
                # lane's words); a saved pause or unreadable evidence is left to recovery, as below. The spent
                # budget's refusal before the body is returned like a carrier refusal: the slot stays alive. That
                # refusal of the owner's fresh input ends the same way whatever first step its carrier still owed.
                from supervisor.worker_chat_lane import conversation_exception_terminal

                events = conversation_exception_terminal(runner, task, task_error, task_queue, drive_root,
                                                         quiet=carrier_turn is not None and carrier_turn.quiet)
            else:
                _record_task_exception(runner, task, task_error, drive_root)
            if events is None:
                raise
        finally:
            runner._event_queue = pool_queue
            if carrier_turn is not None:
                carrier_turn.ended()
        for e in events:
            e2 = dict(e)
            e2["worker_id"] = wid
            if (
                e2.get("type") == "task_done"
                and e2.get("task_id") == task.get("id")
                and not task.get("_is_direct_chat")
            ):
                # Earlier frames (including the answer) keep their order.
                # Do not release this slot until its first save attempt ends.
                try:
                    from ouroboros.headless import prepare_terminal_task_files

                    prepared = prepare_terminal_task_files(_drive, task)
                    if prepared.get("error"):
                        log.warning("Terminal file preparation for %s: %s", task.get("id"), prepared["error"])
                except Exception:
                    # File publication must not enter the model's crash-retry rail.
                    log.exception("Terminal file preparation failed for %s", task.get("id"))
                e2["_files_prepared_attempt"] = int(task.get("_attempt") or 1)
            task_queue.put(stamp_finalization_enqueue(e2))
    finally:
        task_queue.end_turn()  # after its returned events are stamped: late rows keep the address, the hooks go
        if hasattr(catalog, "copy_for"):
            runner.tools = catalog
        memory_view_job.release_turn()
    _drain_dialogue_retry()
    if task_drive_root != str(drive_root):
        _release_drive_stores(task_drive_root)


def _owner_input_refused(task: dict, error: BaseException) -> bool:
    """Whether ERROR is the start gate's spent-budget refusal before the body (``agent.handle_task``'s typed
    ``budget_exhausted``) of the owner's own fresh direct input (``usage_admission.start_gate_owns``, never a wake's):
    by that origin and outcome it is the turn's own end, though the row carries no first step of its carrier, as a
    message an older release saved for after Restart does (writers before b7316f35463 removed it, #5062)."""
    from ouroboros.consciousness_authority import is_consciousness_origin
    from ouroboros.usage_admission import start_gate_owns

    refused = getattr(error, "before_task_start", False) and getattr(error, "control_reason", "") == "budget_exhausted"
    return bool(refused) and start_gate_owns(task) and not is_consciousness_origin(task.get("metadata"))


def _run_task_body(runner: Any, task: dict, task_drive_root: str, task_queue: Any, repo_dir: str = "",
                   wid: Any = None) -> list:
    """The carrier's first step for a conversation turn, then the agent's loop; a refusal is the turn's own terminal
    (an exception is too: ``run_worker_task`` routes it to ``conversation_exception_terminal``).

    A Presence turn is its own runner, never the pool's generic ``handle_task``: a Host-admitted one
    (``presence_runner.PRESENCE_RUN_KEY``) re-admits from durable facts, takes the gate, runs and reports its
    settlement as a frame; a moved turn's saved record (a Resume, a restart's return) continues there too.
    Its gate, allowance, autonomy and cost cap are read before its agent starts, so it takes the task start's
    settings here, as ``handle_task`` does: a worker's own environment is the one it was born with (a forkserver
    child keeps the server's from the forkserver's start), and a saved change would never reach a fresh carrier.
    A failed reload is disclosed on the turn's own endpoint, which names its chat (the pooled agent may still
    carry its previous task's)."""
    if task.get("_presence_run") or task.get("_presence_turn"):
        from ouroboros.config import task_settings_scope
        from ouroboros.presence_carrier import carry_presence_turn
        from ouroboros.subagent_runtime import apply_task_start_settings_or_disclose
        from ouroboros.utils import emit_log_event

        task.pop("_conversation_prepare", None)
        start = apply_task_start_settings_or_disclose(str(task.get("id") or ""), lambda kind, **facts: emit_log_event(
            task_queue, {"type": kind, "ts": utc_now_iso(), **facts}, blocking=True, log_label="carrier settings"))
        with task_settings_scope(start):
            return carry_presence_turn(task, task_queue, repo_dir, task_drive_root, worker_id=wid,
                                       owner_wait_callback=getattr(runner, "owner_wait_callback", None)) or []
    from ouroboros.deployment_extensions import HOLD_REASON, hold_reason

    if task.get("_conversation_prepare"):
        from supervisor.worker_chat_lane import ConversationRefusal, prepare_conversation_task, refusal_terminal

        try:
            prepare_conversation_task(runner, task, task_drive_root, broadcast=lambda msg: task_queue.put(dict(msg)))
        except ConversationRefusal as refusal:
            return refusal_terminal(runner, task, refusal, task_queue)
    if hold_reason() == HOLD_REASON:  # a required extension not running in THIS process: the task's own end
        return _held_terminal(runner, task, task_queue)
    return runner.handle_task(task)


def _held_terminal(runner: Any, task: dict, task_queue: Any) -> list:
    """A deployment's hold before any body (``deployment_extensions.hold_reason``): the task's typed host notice,
    returned like a carrier refusal, so the slot stays alive; no model call, no tool, no other task's facts.
    A Presence turn meets the same check in ``handle_task`` inside its own settlement."""
    from ouroboros.agent_task_pipeline import emit_task_results
    from ouroboros.deployment_extensions import HOLD_REASON, hold_text

    events: list = []
    emit_task_results(
        runner.env, runner.memory, runner.llm, events, task, hold_text(),
        {"terminal_origin": "host_notice", "execution_status": "infra_failed", "reason_code": HOLD_REASON},
        {"reasoning_notes": [], "tool_calls": []}, time.time(), runner.env.drive_path("logs"),
        ctx=None, event_queue=task_queue)
    return events


def _drain_dialogue_retry() -> None:
    """The reusable worker's task boundary: best-effort rows it retained land before the next task
    (a retired worker is killed without finalizers, so its exit drain never runs)."""
    try:
        from ouroboros import dialogue_retry

        dialogue_retry.drain()
    except Exception:
        log.debug("Dialogue retry drain at the task boundary failed", exc_info=True)


def _release_drive_stores(drive: Any) -> None:
    """A task's own drive is the server's to settle and move once the task ends. This process
    read its stores through the per-thread cache, and Windows moves no folder with an open
    file below it, so the worker releases its idle handles; the server can only close its
    own, and a late thread still leasing one closes it when that thread ends."""
    from ouroboros.store import close_connections_under

    try:
        close_connections_under(pathlib.Path(drive), idle_only=True)
    except Exception:
        log.warning("Could not release the store handles under %s", drive, exc_info=True)


def _record_task_exception(runner: Any, task: dict, exc: Exception, pool_drive_root: Any) -> None:
    """An exception from ``handle_task`` is that task's own terminal (owner decision 1A, 11.10.2026).

    Written through the env of the agent that ran the task, so a forked task's
    terminal lands on its own drive where copy-back reads it, and never over a
    row that is already terminal. Called inside the ``except`` so the recorded
    traceback is the real one. It never raises: a terminal that could not be
    written leaves today's crash policy (one retry) in charge.

    A live exact pause of this attempt (``budget_pause.death_returns_to_pause``)
    is left to the recovery that parks the same id again (#1196, F4), and so is
    pause evidence that cannot be read. Its row lives in the budget root, which
    is the pool drive unless the task names its own, never a forked task's drive.
    """
    try:
        from ouroboros.budget_pause import budget_pause_row, death_returns_to_pause

        pause = budget_pause_row(task.get("budget_drive_root") or pool_drive_root, str(task.get("id") or ""))
        if death_returns_to_pause(pause, int(task.get("_attempt") or 1)):
            return
    except Exception:
        log.warning("Pause evidence of task %s is unreadable; recovery decides its exception",
                    task.get("id"), exc_info=True)
        return
    from supervisor.worker_chat_lane import attempt_lost

    if attempt_lost(task, exc):
        return
    try:
        from ouroboros.agent import _task_exception_terminal
        from ouroboros.deployment_extensions import HOLD_REASON, hold_text, record_held_task

        if getattr(exc, "before_task_start", False) and getattr(exc, "control_reason", "") == HOLD_REASON:
            record_held_task(runner.env.drive_root, task, hold_text())  # held before its body: typed, no traceback
            return
        _task_exception_terminal(runner.env, task, exc, runner.env.drive_path("logs"), keep_terminal=True)
    except Exception:
        log.warning("Exception terminal of task %s was not recorded", task.get("id"), exc_info=True)


def _log_worker_crash(wid: int, drive_root: pathlib.Path, phase: str, exc: Exception, tb: str) -> None:
    """Record a worker-side crash in this process's log and in ``supervisor.jsonl``.

    The row goes through the shared appender (lock, live sink, test-data guard);
    when that write fails while the process dies, one stderr line is the last
    trace left.
    """
    import os as _os
    import sys as _sys
    entry = {
        "ts": utc_now_iso(),
        "type": "worker_crash",
        "worker_id": wid,
        "pid": _os.getpid(),
        "phase": phase,
        **error_fields(exc, str(tb), 3000),
    }
    try:
        if exc is not None:
            log.error("Worker %s crashed during %s", wid, phase, exc_info=exc)
        else:
            log.error("Worker %s crashed during %s:\n%s", wid, phase, tb)
    except Exception:
        pass
    try:
        from ouroboros.utils import append_jsonl

        if append_jsonl(drive_root / "logs" / "supervisor.jsonl", entry):
            return
    except Exception:
        pass
    try:
        print(json.dumps(entry, ensure_ascii=False), file=_sys.stderr, flush=True)
    except Exception:
        pass
