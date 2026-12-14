"""Process custody: supervised spawn chokepoint, who stops each process kind, ledger, reaper, lifeline."""

import ast
import json
import multiprocessing
import os
import pathlib
import re
import subprocess
import sys
import time

import pytest

from ouroboros import process_custody
from ouroboros.process_custody import (
    ledger_path,
    reap_orphaned_processes,
    record_process,
    spawn_supervised,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Custody process-mechanics are POSIX-first (start_time/cmdline/pgid all
# degrade to liveness on Windows, where Job Objects are the primary kill
# mechanism). The spawn/reap tests deterministically wedge the Windows CI
# runner (suite-level KeyboardInterrupt at the same position on retry), so
# they run on POSIX only; the conformance scan below stays cross-platform.
_POSIX_ONLY = pytest.mark.skipif(
    os.name == "nt", reason="custody spawn/reap mechanics are POSIX-only"
)

# Raw spawn exemptions: waited helpers, cleanup layers and custody hosts.
# Long-lived sites require spawn_supervised/record_process or an explicit justification.
_SPAWN_ALLOWLIST = {
    # The pool's one ``ctx.Process``: the pool's _record_worker_processes ledgers it by measured birth.
    "supervisor/worker_process.py",
    "launcher.py",                        # custody host process (pre-runtime)
    # exec_source_launcher spawns the next custody host and exits.
    "ouroboros/launcher_bootstrap.py",
    # The same one-shot launcher replacement, before package imports/adoption can wait.
    "ouroboros/launcher_windows_runtime.py",
    "ouroboros/process_custody.py",       # the chokepoint itself
    "ouroboros/platform_layer.py",        # primitives (hidden_run helpers)
    # The platform layer's leaf: in the server, spawn_supervised's own Popen for a kept service, born in the
    # generation's kept-services Job and its own (kept_popen); spawn_supervised writes its custody record.
    "ouroboros/platform_process_target.py",
    # ProcessContainer.spawn IS the custody for the hermetic gate's short-lived
    # pytest root: membership is env-token/Job-Object-held and reaped at teardown,
    # so routing it through spawn_supervised would double-custody a bounded child.
    "ouroboros/process_containment.py",
    "ouroboros/packaged_cli.py",          # user-facing CLI wrapper (foreground)
    "ouroboros/cli.py",                   # dev CLI (foreground)
    "ouroboros/server_control.py",        # restart exec path
    "ouroboros/workspace_patch_capture.py",  # waited synchronous child
    # One review delta's blob reader: waited in the call, killed at the same 600 s bound as review Git reads.
    "ouroboros/delegate_named_evidence.py",
    # A capture's first-clone helper (Linux FICLONE): one stdlib-only child per capture, killed at its answer bound,
    # on a failure or at the capture's end, and reaped before the capture removes anything it may write into.
    "ouroboros/artifact_storage.py",
    # One raw-blob fast-import per staging call: reaped before the call returns,
    # killed on any early exit (stage_raw_payload_inventory).
    "ouroboros/subagent_worktrees.py",
    "ouroboros/preflight_runner.py",      # waited hermetic pytest child
    # The warm root (test_bytecode.run) is itself a ProcessContainer child of the gate or of
    # scripts/run_tests.py; its one compileall and its collect-only walkers are waited children
    # of that root, reaped with it at the lane's teardown. Custody is the container's.
    "ouroboros/test_bytecode.py",
    "ouroboros/tools/shell_process.py",   # bounded foreground commands (waited + tracked)
    # GitHub's exact-byte capture starts one bounded foreground CLI: a timer
    # kills it at the deadline, cap overflow kills it, and the call waits in
    # both the normal path and cleanup before returning.
    "ouroboros/tools/github.py",
    # Bounded Git read: waits, kills/reaps on timeout, then joins both pipe readers.
    "ouroboros/tools/vcs_read.py",
    "ouroboros/tools/skill_exec.py",      # bounded skill run (waited + tracked)
    "ouroboros/tools/skill_preflight.py", # waited preflight child
    "ouroboros/marketplace/isolated_deps.py",  # waited installer child
    "ouroboros/extension_process_runner.py",  # waited calls and session-owned response streams
    "ouroboros/workspace_executor.py",    # custody write-through added at spawn
    # One work-domain effect's docker CLI: published through shell_process.tracked_start, its container group
    # under the executor's foreground record (execution_domain.attached_launch), waited and settled before return.
    "ouroboros/work_domain.py",
    # One Mermaid check of a text a task sends: ONE waited Node child published through shell_process.tracked_start
    # (the generation's stop and Panic reach it), killed at its deadline, retire_tracked before its folder goes.
    "ouroboros/mermaid_check.py",
    "ouroboros/local_model.py",           # custody record added at spawn
    # ControlMaster uses spawn_supervised; short-lived mux/oneshot ssh helpers use new process group + _ACTIVE_SUBPROCS panic/stop sweep.
    "ouroboros/peer_ssh.py",
    "ouroboros/peer_ssh_exec.py",
    "ouroboros/extension_companion.py",   # custody write-through added at spawn
    "ouroboros/tools/services.py",        # routed through spawn_supervised
    # A remote engine's short SSH commands: each ONE waited child published through
    # shell_process.tracked_start (Panic and the generation's stop reach it), killed at its
    # transport bound; its long-lived forward goes through spawn_supervised.
    "ouroboros/remote_engines.py",
    "supervisor/update_merge.py",        # bounded pre-restart import/compile smoke
    "supervisor/git_ops.py",             # shared bounded Git/dependency helpers (waited + panic-tracked)
    # v7 G1 split: sync_runtime_dependencies (the waited + panic-tracked pip
    # child) moved into the checkout/reset leaf with its custody unchanged.
    "supervisor/git_ops_reset.py",
    # D34 carrier engine: short-lived bounded git plumbing (waited, own process
    # group, whole-tree kill on timeout); kept self-contained so the standalone
    # operator rebase helper can import the module without the runtime stack.
    "supervisor/update_carriers.py",
    "ouroboros/colab_bootstrap.py",      # bounded Colab clone/fetch helper
    # Stdlib-only switch helper that runs BEFORE any body import (no custody module is
    # importable there): its one Popen is the Windows handover, where this process
    # waits as the parent of the next generation and exits with its code — a
    # foreground wait, not a long-lived child.
    "ouroboros/body_switch.py",
}


def _spawn_service_from_worker_process(drive_root: str, result_queue) -> None:
    proc = spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        drive_root=pathlib.Path(drive_root),
        purpose="service:worker-owned",
        scope="session",
        owner_task_id="worker-task",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    result_queue.put(proc.pid)


# Both doors of a child process, and the tracked start's Popen door (``shell_process.contained_popen``);
# ``psutil.Process(pid)`` only reads one that already exists.
_SPAWN_PATTERN = re.compile(
    r"subprocess\.Popen\(|[^.\w]Popen\(|(?<!psutil)\.Process\(|[^.\w]Process\(|contained_popen\(")


@pytest.mark.parametrize("line, spawns", [
    ("subprocess.Popen(cmd)", True), (" Popen(cmd)", True), ("mp.Process(target=run)", True), (" Process(target=run)", True),
    ("ctx.Process(target=run)", True), ("multiprocessing.Process(target=run)", True),
    ("contained_popen(subprocess.Popen, cmd)", True), ("psutil.Process(pid)", False), ("ChildProcess(x)", False)])
def test_the_spawn_pattern_catches_both_doors(line, spawns):
    assert bool(_SPAWN_PATTERN.search(line)) is spawns


def test_spawn_sites_are_custodied_or_allowlisted():
    paths = [*(REPO_ROOT / "ouroboros").rglob("*.py"), *(REPO_ROOT / "supervisor").rglob("*.py"),
             REPO_ROOT / "server.py", REPO_ROOT / "launcher.py"]
    rels = {path.relative_to(REPO_ROOT).as_posix(): path for path in paths if path.exists()}
    offenders = [rel for rel, path in rels.items() if rel not in _SPAWN_ALLOWLIST
                 and _SPAWN_PATTERN.search(path.read_text(encoding="utf-8", errors="replace"))]
    assert not offenders, (
        "New raw spawn sites (Popen or multiprocessing.Process) outside the custody allowlist: "
        f"{offenders}. Route long-lived spawns through "
        "process_custody.spawn_supervised (or record_process write-through) "
        "or extend the allowlist with a justification comment."
    )


# Who stops each kind of child process at each door (owner, 21.11, «4A»). The gate below finds every function that
# holds a start (a custody launch, a tracked start or a raw birth spelled with a name in _START_CALLS) and fails one
# that names no kind here, a kind no start names any more and a kind left without an entry at a door. It keys by
# function: a second start inside a listed function, a new caller of a listed wrapper (ProcessContainer.spawn, as
# process_lifeline.py's guardian is) and children a library starts (MCP stdio servers, the Playwright driver, the
# forkserver) pass unseen. An entry is "<routine>: <name>", a stop the door's routine calls, hands to Panic's attempt
# or, at worker exit, names as "module.method" in a dispatcher row whose module defines it (checked; that the stop
# works stays with its owner's tests), or "<fate>: <why>" where no door routine stops it:
# survives (a recorded decision keeps it), lifeline (it ends with its parent: a POSIX lifeline, the Windows Job),
# waited (its starter's call or context waits for and ends it), exits (the process ends itself at this door), next
# start (the next start's custody sweep reaps its row), outside (no server generation starts it).
_DOOR_ROUTINES = {
    "teardown": "server.py::lifespan:finally",  # Quit/close, then the start of Restart and Fault
    "cleanup": "server.py::_emergency_process_cleanup",  # Restart (planned, owner) and a direct install's Fault
    "owner restart": "ouroboros/server_restart.py::_stop_owned_work",
    "owned stop": "ouroboros/owned_shutdown.py::_memory_owners",  # what stop_owned_work asks in this process
    "panic": "ouroboros/server_control.py::execute_panic_stop",
    "worker exit": "supervisor/worker_process.py::request_worker_owned_stops",  # a worker's own owners
    "launcher close": "launcher.py::main._on_closing",
    "launcher reaper": "ouroboros/launcher_server_reaper.py::kill_runtime_orphans",
    "quit engine": "ouroboros/launcher_server_reaper.py::QuitEngineStop._stop",
    "launcher panic": "ouroboros/launcher_background.py::Background.request_panic",
}
_DOORS = {
    "quit": {"teardown", "owned stop", "launcher close", "launcher reaper", "quit engine"},
    "restart": {"teardown", "cleanup", "owner restart", "owned stop"},
    "panic": {"panic", "worker exit", "launcher reaper", "launcher panic"},
    "fault": {"teardown", "cleanup", "owned stop"},
}
_FATES = {"survives", "lifeline", "waited", "exits", "next start", "outside"}
_START_CALLS = {"spawn_supervised", "record_process", "spawn_maintenance_job", "tracked_start", "contained_popen",
                "Popen", "create_subprocess_exec", "create_subprocess_shell", "open_process", "posix_spawn",
                "CreateProcessW"}
_LAUNCH_FUNCTIONS = {"ouroboros/process_custody.py::spawn_supervised",  # the shared launches: their callers start
                     "ouroboros/platform_process_target.py::_create_process_in_jobs",  # spawn_supervised's kept Popen
                     "ouroboros/startup_historical_audit.py::spawn_maintenance_job"}
_PROCESS_KINDS = {
    "ouroboros/claudexor_daemon.py::OwnedClaudexorDaemon._spawn": "engine",
    "ouroboros/extension_companion.py::CompanionSupervisor.start": "companion",
    "ouroboros/gateway/history_reader.py::HistoryReader._run": "room history reader",
    "ouroboros/local_model.py::LocalModelManager._spawn": "local model",  # a start and its one processor start
    "ouroboros/local_model.py::LocalModelManager._run_install": "local model",  # no ledger row: no next-start reap
    "ouroboros/maintenance.py::MaintenanceChild._recover_dialogue": "maintenance child",
    "ouroboros/maintenance.py::MaintenanceChild._run": "maintenance child",
    "ouroboros/peer_ssh.py::PeerSshHolder._spawn_master": "peer ssh",
    "ouroboros/peer_ssh_exec.py::_run_ssh_subproc": "peer ssh",
    "ouroboros/storage.py::StorageCounter._run": "storage count",
    "ouroboros/storage_free.py::FreeSpace._sizes": "free space sizing",
    "ouroboros/storage_free.py::FreeSpace._pins_size": "free space sizing",  # one Git read of a result's pins
    "ouroboros/startup_historical_audit.py::HistoricalAudit._run": "historical audit",
    "ouroboros/server_control.py::restart_current_process": "restart successor",
    "supervisor/worker_process.py::spawn_worker_process": "pool worker",
    "supervisor/worker_pool_lifecycle.py::_record_worker_processes": "pool worker",
    "supervisor/workers.py::get_event_q": "event bus",
    "ouroboros/tools/services.py::_start_service": "task service",
    "ouroboros/workspace_executor.py::start_service": "task service",
    "ouroboros/worker_starts.py::_kept_birth": "task service",  # a gated worker's kept service, started by its server
    "ouroboros/workspace_executor.py::_handed_off_popen": "executor process",
    "ouroboros/tools/shell_process.py::execute_local_gated.spawn": "executor process",  # the memory-gated start
    "ouroboros/query_data_sql.py::run_sql": "data query",
    "ouroboros/memory_view_job.py::_from_job": "view job",
    "ouroboros/skill_publish_scanner.py::_run_capture": "publish scanner",
    "ouroboros/skill_publish_scanner.py::_run_detect": "publish scanner",
    "ouroboros/extension_process_runner.py::_child_process": "tracked command",
    "ouroboros/marketplace/isolated_deps.py::_run": "tracked command",
    "ouroboros/mermaid_check.py::run": "tracked command",  # one waited Node check, in the turn that sends the text
    # The gate's one `git worktree add`: published through tracked_start, killed at its bound, retire_tracked measures it.
    "ouroboros/preflight_runner.py::_add_hermetic_worktree": "tracked command",
    "ouroboros/remote_engines.py::run_tracked": "tracked command",  # one waited SSH step on the tunnel's session
    "ouroboros/remote_engines.py::_open_tunnel": "remote SSH master",
    "ouroboros/tools/shell_process.py::_tracked_subprocess_run": "tracked command",
    "ouroboros/tools/shell_process.py::_tracked_subprocess_run.spawn": "tracked command",  # the memory-gated start
    "ouroboros/tools/skill_exec.py::_run_skill_subprocess": "tracked command",
    "ouroboros/tools/skill_preflight.py::_run_check": "tracked command",
    "ouroboros/work_domain.py::run_in_work": "tracked command",
    "supervisor/git_ops.py::_attach_detached_head_locked": "tracked command",
    "supervisor/git_ops.py::_run_git_process_bounded": "tracked command",
    "supervisor/git_ops_reset.py::sync_runtime_dependencies": "tracked command",
    "supervisor/update_merge.py::_run_update_smoke": "tracked command",
    "ouroboros/delegate_named_evidence.py::scan_git_objects_batch": "waited helper",
    "ouroboros/tools/github.py::_capture_stdout": "waited helper",
    "ouroboros/tools/vcs_read.py::_capture_read_git": "waited helper",
    "ouroboros/workspace_patch_capture.py::_append_git_output": "waited helper",
    "supervisor/update_carriers.py::_run_git": "waited helper",
    "ouroboros/subagent_worktrees.py::_RawBlobWriter.write": "fast-import writer",
    "ouroboros/process_containment.py::ProcessContainer.spawn": "contained run",
    "ouroboros/test_bytecode.py::run": "contained run",
    "launcher.py::_hidden_popen": "server generation",
    "ouroboros/launcher_bootstrap.py::exec_source_launcher": "bootstrap command",  # the source launcher successor
    "ouroboros/platform_layer.py::open_path_external": "owner's program",
    "ouroboros/body_switch.py::_windows_handoff": "outside the server",
    "ouroboros/cli.py::_start_local_server": "outside the server",
    "ouroboros/colab_bootstrap.py::_run_colab_git_network": "outside the server",
    "ouroboros/launcher_windows_runtime.py::rehome_legacy_handoff": "outside the server",
    "ouroboros/packaged_cli.py::_launch_desktop_app": "outside the server",
}
_STOPPERS = {
    "engine": {
        "quit": ("quit engine: OwnedClaudexorDaemon().stop_outcome",
                 "survives: a close that keeps running, a crash, launcher EOF or a direct server's signal keep it"),
        "restart": ("survives: Restart keeps the shared engine (owner 3A, 06.11)",
                    "teardown: _stop_owned_daemon_for_new_pin", "cleanup: _stop_owned_daemon_for_new_pin"),
        "panic": ("panic: daemon.panic_stop", "panic: get_owned_daemon().stop_outcome",
                  "panic: stop_ledgered_processes"),
        "fault": ("survives: the installation's engine outlives a fault; the launcher's crash path spares it",),
    },
    "companion": {
        "quit": ("teardown: supervisor.stop_all", "launcher reaper: _pl.force_kill_pid"),
        "restart": ("teardown: supervisor.stop_all", "cleanup: panic_kill_all"),
        "panic": ("panic: panic_kill_all", "launcher reaper: _pl.force_kill_pid"),
        "fault": ("teardown: supervisor.stop_all", "cleanup: panic_kill_all"),
    },
    "local model": {
        "quit": ("teardown: get_manager().stop_server",),
        "restart": ("teardown: get_manager().stop_server", "cleanup: model.panic_stop"),
        "panic": ("panic: model.panic_stop", "panic: model.stop_server"),
        "fault": ("teardown: get_manager().stop_server", "cleanup: model.panic_stop",
                  "next start: a launcher Fault's backstop may exit before the teardown asks; its row is reaped"),
    },
    "maintenance child": {
        "quit": ("teardown: maintenance_child.stop",),
        "restart": ("teardown: maintenance_child.stop", "cleanup: stop_background_children"),
        "panic": ("panic: maintenance_child.stop",),
        "fault": ("teardown: maintenance_child.stop", "cleanup: stop_background_children"),
    },
    "peer ssh": {
        "quit": ("teardown: stop_owned_work",),
        "restart": ("cleanup: stop_owned_work", "owner restart: stop_owned_work"),
        "panic": ("panic: panic_stop_peer_ssh",),
        "fault": ("teardown: stop_owned_work", "cleanup: stop_owned_work"),
    },
    "room history reader": {
        "quit": ("teardown: history_reader.stop",),
        "restart": ("teardown: history_reader.stop", "cleanup: stop_background_children"),
        "panic": ("panic: history_reader.stop",),
        "fault": ("teardown: history_reader.stop", "cleanup: stop_background_children"),
    },
    "storage count": {
        "quit": ("lifeline: not asked; on POSIX its parent lifeline, under a Windows launcher the launcher's Job",
                 "next start: a direct Windows server leaves it to finish; the next start reaps its session row"),
        "restart": ("cleanup: stop_background_children",),
        "panic": ("panic: storage_count.stop",),
        "fault": ("cleanup: stop_background_children", "lifeline: under a launcher, as at Quit"),
    },
    "free space sizing": {
        "quit": ("lifeline: not asked; on POSIX its parent lifeline, under a Windows launcher the launcher's Job",
                 "next start: a direct Windows server leaves it to finish; the next start reaps its session row",
                 "exits: the Git read of a result's pins has no lifeline and ends by itself"),
        "restart": ("cleanup: stop_background_children",),
        "panic": ("panic: storage_free.stop",),
        "fault": ("cleanup: stop_background_children", "lifeline: under a launcher, as at Quit"),
    },
    "historical audit": {  # no product path starts it since 05.10
        "quit": ("lifeline: a started one ends by its parent lifeline",),
        "restart": ("lifeline: under a launcher, as at Quit",
                    "next start: a direct restart execs the same pid, so its lifeline holds until the sweep"),
        "panic": ("panic: audit.stop",),
        "fault": ("lifeline: under a launcher, as at Quit", "next start: a direct fault execs, as at Restart"),
    },
    "restart successor": {
        "quit": ("survives: it is the next server generation (daemon scope), started by a direct restart or fault",),
        "restart": ("survives: it is the handover itself",),
        "panic": ("panic: stop_restart_successor",),
        "fault": ("survives: a direct install's fault hands over to it",),
    },
    "pool worker": {
        "quit": ("teardown: kill_workers",),
        "restart": ("teardown: kill_workers", "cleanup: kill_workers", "cleanup: force_kill_pid",
                    "owner restart: ctx.kill_workers"),
        "panic": ("panic: kill_worker_tree", "panic: panic_stop_worker_jobs"),  # a dead root's Job too
        "fault": ("teardown: kill_workers", "cleanup: kill_workers", "cleanup: force_kill_pid"),
    },
    "event bus": {
        "quit": ("teardown: _shutdown_supervisor_event_bus",),
        "restart": ("teardown: _shutdown_supervisor_event_bus", "cleanup: force_kill_pid"),
        "panic": ("panic: kill_worker_tree",),  # each multiprocessing child, this manager among them
        "fault": ("teardown: _shutdown_supervisor_event_bus", "cleanup: force_kill_pid"),
    },
    "task service": {
        "quit": ("teardown: stop_owned_work", "owned stop: kill_all_services", "owned stop: stop_kept_job"),
        "restart": ("cleanup: stop_owned_work", "owner restart: stop_owned_work"),
        "panic": ("panic: kill_all_services", "panic: panic_stop_kept", "panic: panic_stop_worker_jobs",
                  "worker exit: ouroboros.tools.services.kill_all_services"),
        "fault": ("teardown: stop_owned_work", "cleanup: stop_owned_work"),
    },
    "executor process": {
        "quit": ("teardown: stop_owned_work",),
        "restart": ("cleanup: stop_owned_work", "owner restart: stop_owned_work"),
        "panic": ("panic: kill_all_foreground", "panic: kill_all_services",
                  "worker exit: ouroboros.workspace_executor.kill_all_foreground"),
        "fault": ("teardown: stop_owned_work", "cleanup: stop_owned_work"),
    },
    "data query": {  # a worker's task tool, in its own group; its env keeps no scope marker for the Panic census
        "quit": ("teardown: stop_owned_work", "teardown: kill_workers"),
        "restart": ("cleanup: stop_owned_work", "owner restart: stop_owned_work", "cleanup: kill_workers"),
        "panic": ("panic: kill_worker_tree", "lifeline: on POSIX its parent lifeline ends it once the worker is gone",
                  "exits: a direct Windows server gives it no lifeline; it ends at its query budget (10 s at most) "
                  "or naturally",
                  "lifeline: under a Windows launcher the generation's Job, retired at the server's exit, can end it",
                  "next start: a query still running is a task row the next start reaps"),
        "fault": ("teardown: stop_owned_work", "cleanup: stop_owned_work"),
    },
    "view job": {  # a worker's capture of one memory view, in its own group; it lives for that one read
        "quit": ("teardown: stop_owned_work", "teardown: kill_workers"),
        "restart": ("cleanup: stop_owned_work", "owner restart: stop_owned_work", "cleanup: kill_workers"),
        "panic": ("panic: kill_worker_tree", "worker exit: ouroboros.memory_view_job.stop_jobs",
                  "lifeline: on POSIX its parent lifeline ends it once the worker is gone",
                  "exits: a direct Windows server gives it no lifeline; it ends with its one read, its pipe closed",
                  "lifeline: under a Windows launcher the generation's Job, retired at the server's exit, can end it",
                  "next start: a job still running is a task row the next start reaps"),
        "fault": ("teardown: stop_owned_work", "cleanup: stop_owned_work"),
    },
    "publish scanner": {  # a task scan in its own session (POSIX) or group, or the owner's preflight on a server thread
        "quit": ("waited: each scan waits for its child to a deadline and kills it there",
                 "teardown: stop_owned_work", "teardown: kill_workers",
                 "next start: a preflight scan the server leaves behind is a session row the next start reaps"),
        "restart": ("waited: as at Quit", "cleanup: stop_owned_work", "cleanup: kill_workers",
                    "next start: as at Quit"),
        "panic": ("launcher panic: kill_process_tree",
                  "exits: the worker request misses a scan's own session or group; detect ends at its own --timeout, "
                  "a capture at its natural end",
                  "lifeline: under a Windows launcher the generation's Job, retired at the server's exit, can end it",
                  "next start: a scan still running, task or preflight, is a row the next start reaps"),
        "fault": ("waited: as at Quit", "teardown: stop_owned_work", "next start: as at Quit"),
    },
    "tracked command": {
        "quit": ("teardown: stop_owned_work", "owned stop: kill_all_tracked_subprocesses", "teardown: kill_workers"),
        "restart": ("cleanup: stop_owned_work", "owner restart: stop_owned_work", "cleanup: kill_workers"),
        "panic": ("panic: kill_all_tracked_subprocesses",
                  "worker exit: ouroboros.tools.shell_process.kill_all_tracked_subprocesses"),
        "fault": ("teardown: stop_owned_work", "cleanup: stop_owned_work"),
    },
    "remote SSH master": {
        "quit": ("lifeline: under a Windows launcher the server generation's Job ends the tunnel",
                 "survives: daemon scope outside that Job; Disconnect, retirement or Panic can end it"),
        "restart": ("lifeline: as at Quit, no Windows launcher Job breakaway",
                    "survives: otherwise the compatible generation may reuse it; an incompatible one requests retirement"),
        "fault": ("lifeline: as at Quit under a Windows launcher", "survives: otherwise as at Quit"),
        "panic": ("panic: panic_scope_census", "panic: _remote_panic_step"),
    },
    "waited helper": ("waited: its call waits for it and kills it on a timeout or a failure",),
    "fast-import writer": ("waited: its staging context ends it on finish or error, with no timeout; a dead caller's "
                           "pipe ends it",),
    "contained run": ("lifeline: a gate or test run's container; its guardian ends members whose owner is gone",),
    "server generation": {
        "quit": ("launcher close: stop_agent",),
        "restart": ("exits: it exits 42 and the launcher starts the next generation",),
        "panic": ("exits: it exits 99 from execute_panic_stop", "launcher panic: kill_process_tree"),
        "fault": ("exits: it exits 1 and the launcher starts it again",),
    },
    "bootstrap command": {
        "quit": ("launcher close: stop_bootstrap_commands",),
        "restart": ("outside: the launcher runs it before any server generation",),
        "panic": ("launcher panic: stop_bootstrap_commands",),
        "fault": ("outside: the launcher runs it before any server generation",),
    },
    "owner's program": ("survives: a path the launcher opened in the owner's own application is theirs",),
    "outside the server": ("outside: a CLI's server or app start, a body or launcher handover, Colab's bootstrap",),
}


def _starts_a_process(func) -> bool:
    """A call whose name is in ``_START_CALLS``, or ``*.Process`` but ``psutil.Process``."""
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    return name in _START_CALLS or (name == "Process" and ast.unparse(func) != "psutil.Process")


def _process_starts(root: pathlib.Path) -> set:
    """``file::function`` of every start under the production trees, the shared launches excluded."""
    starts = set()
    for path in [*(root / "ouroboros").rglob("*.py"), *(root / "supervisor").rglob("*.py"),
                 root / "server.py", root / "launcher.py"]:
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if not any(name in text for name in (*_START_CALLS, "Process")):
            continue  # no start can be spelled here: parsing only the files that name one keeps the floor fast
        rel = path.relative_to(root).as_posix()

        def visit(node, scope):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.Call) and _starts_a_process(child.func):
                    starts.add(f"{rel}::{scope or '<module>'}")
                named = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                visit(child, f"{scope}.{child.name}".lstrip(".") if named else scope)

        visit(ast.parse(text), "")
    return starts - _LAUNCH_FUNCTIONS


def _defines(root: pathlib.Path, module: str) -> set:
    """The top-level names (functions, classes, assignments, imports) of a dotted ``module`` under ``root``."""
    base = root / module.replace(".", "/")
    try:
        body = ast.parse((base.with_suffix(".py") if base.with_suffix(".py").is_file() else base / "__init__.py")
                         .read_text(encoding="utf-8")).body
    except OSError:
        return set()
    return ({stmt.name for stmt in body if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            | {alias.asname or alias.name for stmt in body if isinstance(stmt, (ast.Import, ast.ImportFrom))
               for alias in stmt.names}
            | {target.id for stmt in body if isinstance(stmt, ast.Assign) for target in stmt.targets
               if isinstance(target, ast.Name)})


def _door_calls(root: pathlib.Path, ref: str):
    """What a door routine (``file::qualname``; ``:finally``, the finally around a lifespan's ``yield``) calls, the
    callables it hands to Panic's ``attempt`` and, for the worker's dispatcher alone, ``module.method`` of each
    literal (module, method, ...) row whose module defines that method; None when the routine, or that finally,
    is gone."""
    file, _, qualname = ref.partition("::")
    qualname, _, part = qualname.partition(":")
    try:
        node = ast.parse((root / file).read_text(encoding="utf-8"))
        for name in qualname.split("."):
            node = next(child for child in ast.iter_child_nodes(node) if getattr(child, "name", None) == name)
    except (OSError, StopIteration):
        return None
    if part == "finally" and (node := next((ast.Module(body=stmt.finalbody, type_ignores=[]) for stmt in ast.walk(node)
                                            if isinstance(stmt, ast.Try) and stmt.finalbody and any(
                                                isinstance(sub, ast.Yield) for each in stmt.body
                                                for sub in ast.walk(each))), None)) is None:
        return None
    calls, rows = set(), ref == _DOOR_ROUTINES["worker exit"]
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            calls.add(target := ast.unparse(sub.func))
            if target == "attempt" and len(sub.args) > 1:  # Panic's dispatcher calls what it is handed
                calls.add(ast.unparse(sub.args[1]))
        elif rows and isinstance(sub, ast.For) and isinstance(sub.iter, ast.Tuple):  # it looks each pair up, calls it
            for row in sub.iter.elts:
                module, method, *_ = [getattr(item, "value", None) for item in getattr(row, "elts", ())] + [None, None]
                if isinstance(module, str) and isinstance(method, str) and method in _defines(root, module):
                    calls.add(f"{module}.{method}")  # the pair: two owners may share a name
    return calls


def _stopper_problems(root: pathlib.Path, kinds: dict, stoppers: dict) -> list:
    """Where the table disagrees with the tree at ``root``; empty when every start, row and entry holds."""
    starts = _process_starts(root)
    problems = [f"{start}: starts a process; name its kind in _PROCESS_KINDS" for start in sorted(starts - set(kinds))]
    problems += [f"{start}: starts no process any more" for start in sorted(set(kinds) - starts)]
    problems += [f"{kind}: no row in _STOPPERS" for kind in sorted(set(kinds.values()) - set(stoppers))]
    problems += [f"{kind}: no start names this row" for kind in sorted(set(stoppers) - set(kinds.values()))]
    calls = {}  # one parse per door routine, on its first use
    for kind, row in sorted(stoppers.items()):
        cells = row if isinstance(row, dict) else dict.fromkeys(_DOORS, row)
        for door in sorted(set(_DOORS) | set(cells)):
            for entry in cells.get(door) or ("",):
                head, _, rest = entry.partition(": ")
                if head in _FATES and rest:
                    continue
                if door not in _DOORS or head not in _DOORS[door] or not rest:
                    problems.append(f"{kind} at {door}: {entry!r} is no stop of this door's routines and no fate")
                    continue
                if head not in calls:
                    calls[head] = _door_calls(root, _DOOR_ROUTINES[head])
                if calls[head] is None:
                    problems.append(f"{kind} at {door}: {_DOOR_ROUTINES[head]} is gone")
                elif rest not in calls[head]:
                    problems.append(f"{kind} at {door}: {_DOOR_ROUTINES[head]} does not call {rest}")
    return problems


def test_every_process_kind_names_who_stops_it_at_each_door(tmp_path):
    """The real tree agrees with the table, and the gate reports each way a table and a tree part: a start with no
    kind, a start gone, a kind with no row, a row no start names, a door left out, an unknown fate, a routine at a
    door it does not run in, a stop its routine only mentions, logs from a tuple or calls outside the teardown, a
    worker row naming a module without that method or another real owner of the same name, a teardown gone."""
    assert _stopper_problems(REPO_ROOT, _PROCESS_KINDS, _STOPPERS) == []
    (tmp_path / "ouroboros").mkdir()
    (tmp_path / "supervisor").mkdir()
    (tmp_path / "supervisor" / "worker_process.py").write_text(
        "def request_worker_owned_stops():\n    for module_name, method, manager in (\n"
        "            ('ouroboros.owner', 'stop_all', False), ('ouroboros.tool', 'stop_rest', False)):\n"
        "        request(module_name, method)\n", encoding="utf-8")
    (tmp_path / "ouroboros" / "owner.py").write_text("def stop_all():\n    pass\n\n\ndef stop_rest():\n    pass\n",
                                                     encoding="utf-8")  # tool.py defines no stop_rest
    (tmp_path / "ouroboros" / "tool.py").write_text(
        "def start():\n    spawn_supervised(['x'])\n\n\ndef started_raw():\n    subprocess.Popen(['y'])\n\n\n"
        "def start_new():\n    asyncio.create_subprocess_exec('z')\n\n\ndef start_more():\n    tracked_start()\n",
        encoding="utf-8")
    (tmp_path / "ouroboros" / "pool.py").write_text("def start_pool():\n    multiprocessing.Process(target=run)\n",
                                                    encoding="utf-8")  # a file that spells no other start name
    (tmp_path / "server.py").write_text(
        "async def lifespan(app):\n    thing.stop()\n    try:\n        yield\n    finally:\n        thing.halt()\n\n\n"
        "def _emergency_process_cleanup():\n    log.debug('%s', thing.stop)\n"
        "    for module, text in (('local', 'thing.stop'), ('ouroboros.owner', 'stop_all')):\n"
        "        log.info(text)\n", encoding="utf-8")  # a real pair, outside the worker's dispatcher
    kinds = {"ouroboros/tool.py::start": "thing", "ouroboros/gone.py::run": "thing",
             "ouroboros/tool.py::start_new": "rowless", "ouroboros/tool.py::start_more": "half",
             "ouroboros/pool.py::start_pool": "half"}
    stoppers = {"thing": {"quit": ("teardown: thing.halt",),
                          "panic": ("teardown: thing.halt", "worker exit: ouroboros.owner.stop_all",
                                    "worker exit: ouroboros.tool.stop_rest"),
                          "restart": ("teardown: thing.stop", "cleanup: thing.stop",
                                      "cleanup: ouroboros.owner.stop_all"),
                          "fault": ("magic: x",)},
                "half": dict.fromkeys(("quit", "restart", "fault"), ("survives: x",)),
                "spare": ("survives: no start",)}
    assert _stopper_problems(tmp_path, kinds, stoppers) == [
        "ouroboros/tool.py::started_raw: starts a process; name its kind in _PROCESS_KINDS",
        "ouroboros/gone.py::run: starts no process any more",
        "rowless: no row in _STOPPERS",
        "spare: no start names this row",
        "half at panic: '' is no stop of this door's routines and no fate",
        "thing at fault: 'magic: x' is no stop of this door's routines and no fate",
        "thing at panic: 'teardown: thing.halt' is no stop of this door's routines and no fate",
        "thing at panic: supervisor/worker_process.py::request_worker_owned_stops does not call "
        "ouroboros.tool.stop_rest",
        "thing at restart: server.py::lifespan:finally does not call thing.stop",
        "thing at restart: server.py::_emergency_process_cleanup does not call thing.stop",
        "thing at restart: server.py::_emergency_process_cleanup does not call ouroboros.owner.stop_all",
    ]
    (tmp_path / "server.py").write_text("async def lifespan(app):\n    thing.halt()\n    yield\n", encoding="utf-8")
    quit_only = {door: ("teardown: thing.halt",) if door == "quit" else ("survives: x",) for door in _DOORS}
    assert _stopper_problems(tmp_path, dict.fromkeys(_process_starts(tmp_path), "thing"), {"thing": quit_only}) == [
        "thing at quit: server.py::lifespan:finally is gone"]  # never the whole lifespan, boot side included
    worker = (REPO_ROOT / "supervisor" / "worker_process.py").read_text(encoding="utf-8")
    row = '("ouroboros.tools.services", "kill_all_services", False)'  # its own registry and the executor's
    assert worker.count(row) == 1
    for rel in ("ouroboros/tools/services.py", "ouroboros/workspace_executor.py"):
        (tmp_path / "real" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "real" / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "real" / "supervisor").mkdir()
    (tmp_path / "real" / "supervisor" / "worker_process.py").write_text(
        worker.replace(row, row.replace("tools.services", "workspace_executor")), encoding="utf-8")
    calls = _door_calls(tmp_path / "real", _DOOR_ROUTINES["worker exit"])  # the executor's registry alone
    assert "ouroboros.workspace_executor.kill_all_services" in calls
    assert "ouroboros.tools.services.kill_all_services" not in calls, "a same-named owner passed for the task one"


@_POSIX_ONLY
def test_spawn_supervised_records_ledger_entry(tmp_path):
    proc = spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        drive_root=tmp_path,
        purpose="test-sleeper",
        scope="task",
        owner_task_id="t123",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        lines = ledger_path(tmp_path).read_text(encoding="utf-8").strip().splitlines()
        entry = json.loads(lines[-1])
        assert entry["pid"] == proc.pid
        assert entry["purpose"] == "test-sleeper"
        assert entry["scope"] == "task"
        assert entry["owner_task"] == "t123"
        assert entry["session_id"] == process_custody.current_custody_session_id()
        if os.name != "nt":
            assert entry["fingerprint"]["start_time"]
        assert entry["fingerprint"]["cmd_sha256"]
    finally:
        proc.kill()
        proc.wait(timeout=5)


@_POSIX_ONLY
def test_update_quiesce_kills_service_recorded_by_worker_process(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    worker = ctx.Process(
        target=_spawn_service_from_worker_process,
        args=(str(tmp_path), result_queue),
    )
    worker.start()
    service_pid = result_queue.get(timeout=20)
    worker.join(timeout=20)
    assert worker.exitcode == 0
    try:
        assert process_custody.pid_is_alive(service_pid)

        ok, blockers = process_custody.quiesce_custodied_services(tmp_path)

        assert ok is True
        assert blockers == []
        assert not process_custody.pid_is_alive(service_pid)
    finally:
        from ouroboros.platform_layer import kill_pid_tree

        kill_pid_tree(service_pid)


def test_update_quiesce_blocks_on_unreadable_custody_ledger(tmp_path):
    path = ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{broken\n", encoding="utf-8")

    ok, blockers = process_custody.quiesce_custodied_services(tmp_path)

    assert ok is False
    assert blockers == ["custody_ledger:unreadable"]


@_POSIX_ONLY
def test_reaper_kills_stale_session_entry(tmp_path, monkeypatch):
    proc = spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        drive_root=tmp_path,
        purpose="stale-service",
        scope="task",
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Simulate a NEW server generation.
        monkeypatch.setattr(process_custody, "_SESSION_ID", "next-generation")
        reaped = reap_orphaned_processes(tmp_path)
        assert proc.pid in reaped
        _await_dead(proc)
        assert proc.poll() is not None, "stale-session process must be dead"
        events = (tmp_path / "logs" / "supervisor.jsonl").read_text(encoding="utf-8")
        assert "process_reaped" in events
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_spawn_supervised_kills_child_when_custody_record_fails(tmp_path, monkeypatch):
    """A start in its starter's own group (no session of its own) is ended by its tree; a session's start below."""
    killed = []

    class FakeProc:
        pid = 4321
        returncode = None

        def wait(self, timeout=None):
            self.returncode = -9
            return self.returncode

        def poll(self):
            return self.returncode

    proc = FakeProc()
    monkeypatch.setattr(process_custody.subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(
        process_custody,
        "record_process",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("ledger full")),
    )
    monkeypatch.setattr(process_custody, "kill_process_tree", lambda value: killed.append(value))

    with pytest.raises(RuntimeError, match="durable custody"):
        spawn_supervised(
            [sys.executable, "-c", "pass"],
            drive_root=tmp_path,
            purpose="service:test",
            scope="task",
            new_process_group=False,
        )

    assert killed == [proc] and proc.poll() == -9


@_POSIX_ONLY
@pytest.mark.parametrize("case", ["tree-ends", "wrapper-exited", "escaped-survives", "census-failed", "unmeasured",
                                  "witness-lost", "already-reaped", "status-busy", "own-group",
                                  "installation-marker", "task-marker", "unmarked"])
def test_a_failed_registration_ends_its_session_by_measured_identity_while_its_leader_is_unreaped(
        tmp_path, monkeypatch, case):
    """A start in its own session (``start_new_session``, as the call actually passed it) whose custody record failed.
    Under Popen's own wait lock its leader is observed, never reaped (``observe_child_exit``, WNOHANG), so its pid and
    its group's number are still its own; then one pass by measured identity (``process_scope.end_owned_processes``,
    KILL at once) from the leader's birth read now reaches what the live leader started in any group, its group and
    its launch marker. SSH's installation marker and a task marker give no authority to sweep their members;
    like an unmarked session, those starts keep their own measured tree. The pass confirms only when it ended the
    live leader and everything else it reached, then reaps the leader. If the wrapper exited first and left its
    children to another parent, their end stays unknown, as with survivors. With no table or no birth the group alone
    gets the native kill, under that witness and only while the leader still leads it, and stays unknown. While another poll
    holds that lock, or once the witness is lost (another waiter reaped it, or this Popen already did), nothing is
    read or signalled. A caller that kept the start in its own group (``start_new_session=False``) keeps the tree
    stop. Every native seam and the pass itself are recorders: a portable run shares its host, where these pids and
    group numbers are other processes', so no real signal is sent here; a real tree's end belongs to a disposable
    host."""
    import threading

    from ouroboros import platform_layer, process_census, process_scope

    events, born = [], "Mon Dec 14 10:00:00 2026"
    shared_or_unmarked = {"installation-marker": process_census.INSTALL_SCOPE_PREFIX + "a" * 32,
                          "task-marker": process_census.TASK_SCOPE_PREFIX + "b" * 32, "unmarked": ""}
    marker = shared_or_unmarked.get(case, process_census.LAUNCH_SCOPE_PREFIX + "c" * 32)
    tree_ends = case == "tree-ends" or case in shared_or_unmarked

    class Leader:
        pid = 4321

        def __init__(self):
            self.returncode = 0 if case == "already-reaped" else None
            self._waitpid_lock = threading.Lock()
            if case == "status-busy":
                self._waitpid_lock.acquire()  # another poll of this Popen owns its status right now

        def poll(self):
            events.append("poll")  # a poll reaps an exited leader and frees its pid and its group's number
            return self.returncode

        def wait(self, timeout=None):
            events.append("reap")
            self.returncode = 0
            return self.returncode

    def observe(pid, options):
        events.append(("observe", pid, options))
        if case == "witness-lost":
            raise ChildProcessError
        return (pid, 0) if case == "wrapper-exited" else (0, 0)

    def birth(pid):
        assert proc._waitpid_lock.locked(), "the leader's birth is read while it is unreaped"
        events.append(("birth", pid))
        return "" if case == "unmeasured" else born

    judged = {"wrapper-exited": {"ended": [5555], "already_gone": [4321]},
              "escaped-survives": {"ended": [4321, 5555], "survivors": [{"pid": 6666, "birth": born}]},
              "census-failed": {"census_failed": True}}.get(case, {})
    if tree_ends:
        judged["ended"] = [4321, 5555, 6666]  # 6666: a child the leader moved to another group

    def end_pass(targets, **options):
        assert proc._waitpid_lock.locked(), "the pass runs while its leader is unreaped"
        events.append(("pass", list(targets), options))
        outcome = {"ended": [], "already_gone": [], "survivors": [], "unverified": [], "census_failed": False, **judged}
        outcome["exit_confirmed"] = not (outcome["census_failed"] or outcome["survivors"] or outcome["unverified"])
        return {0: outcome}

    def group_of(pid, **_options):
        assert proc._waitpid_lock.locked(), "its group is read while its leader is unreaped"
        events.append(("group", pid))
        return pid if case == "census-failed" else 0  # unmeasured here: its group cannot be shown either

    proc = Leader()
    monkeypatch.setattr(process_custody.subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(process_custody, "record_process",
                        lambda *_a, **_k: (_ for _ in ()).throw(OSError("ledger full")))
    monkeypatch.setattr(process_custody, "kill_process_tree", lambda value: events.append("tree"))
    monkeypatch.setattr(process_custody, "process_group_id", group_of)
    monkeypatch.setattr(process_custody, "kill_process_group_id", lambda pgid, **_k: events.append(("killpg", pgid)))
    monkeypatch.setattr(platform_layer, "kill_process_group_id", lambda pgid, **_k: events.append(("native", pgid)))
    monkeypatch.setattr(platform_layer, "observe_child_exit", observe)
    monkeypatch.setattr(process_census, "birth_text", birth)
    monkeypatch.setattr(process_scope, "end_owned_processes", end_pass)
    own_group = {"start_new_session": False} if case == "own-group" else {}

    with pytest.raises(RuntimeError, match="durable custody") as raised:
        spawn_supervised([sys.executable, "-c", "pass"], drive_root=tmp_path, purpose="service:test", scope="task",
                         scope_marker=marker, **own_group)

    confirmed = "not confirmed" not in str(raised.value)
    assert proc._waitpid_lock.locked() is (case == "status-busy"), "the stop releases only the lock it took"
    if case == "own-group":
        assert events == ["poll", "tree", "reap"] and confirmed
        return
    witness = [] if case in ("already-reaped", "status-busy") else [("observe", 4321, os.WNOHANG)]
    if case in ("witness-lost", "already-reaped", "status-busy"):
        assert events == witness and not confirmed, "without the witness nothing is read, signalled or reaped"
        return
    target = {"key": 0, "pid": 4321, "birth": born, "markers": [] if case in shared_or_unmarked else [marker]}
    measured = [("birth", 4321)] + [("pass", [target], {"graceful": False})] * (case != "unmeasured")
    if tree_ends:
        assert events == [*witness, *measured, "reap"] and confirmed
    else:  # never waited for, never a walk by PID: what the pass could not prove stays owed
        group = {"census-failed": [("group", 4321), ("killpg", 4321)], "unmeasured": [("group", 4321)]}.get(case, [])
        assert events == [*witness, *measured, *group, "poll"] and not confirmed


@_POSIX_ONLY
def test_update_quiesce_kills_service_group_that_outlives_leader(tmp_path):
    """Its leader already exited and was reaped; the member it left in its group is ended by its
    measured identity (born after the row), and the row leaves the ledger only once that is confirmed."""
    from ouroboros.process_census import IDENTITY_ALIVE, measure_birth, read_identities

    leader = spawn_supervised(
        [sys.executable, "-c", "import subprocess, sys; child = subprocess.Popen([sys.executable, '-c', "
         "'import time; time.sleep(60)']); print(child.pid, flush=True)"],
        drive_root=tmp_path, purpose="service:background-child", scope="session", owner_task_id="t",
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
    )
    child = int(leader.stdout.readline())
    birth = measure_birth(child)
    try:
        assert leader.wait(timeout=20) == 0 and birth  # gone and reaped; its group lives on in the child
        assert process_custody.process_group_has_live_members(leader.pid)

        ok, blockers = process_custody.quiesce_custodied_services(tmp_path)

        identity = read_identities([child])[child]
        assert not (identity.state == IDENTITY_ALIVE and identity.birth == birth)
        assert (ok, blockers) == (True, [])
        assert '"service:background-child"' not in ledger_path(tmp_path).read_text(encoding="utf-8")
    finally:
        identity = read_identities([child])[child]
        if identity.state == IDENTITY_ALIVE and identity.birth == birth:
            os.kill(child, 9)


@_POSIX_ONLY
def test_reaper_never_kills_fingerprint_mismatch(tmp_path, monkeypatch):
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        # Ledger entry claims this pid but with a FOREIGN fingerprint —
        # models a recycled pid from another install. Strict rule: never kill.
        record = record_process(
            tmp_path, pid=proc.pid, cmd=["sleep", "60"],
            purpose="foreign", scope="task",
        )
        entries = [dict(record, fingerprint={"start_time": "FOREIGN", "cmd_sha256": "deadbeef"})]
        process_custody._rewrite_ledger(tmp_path, entries)
        monkeypatch.setattr(process_custody, "_SESSION_ID", "next-generation")
        reaped = reap_orphaned_processes(tmp_path)
        assert proc.pid not in reaped
        assert proc.poll() is None, "fingerprint-mismatched process must survive"
    finally:
        proc.kill()
        proc.wait(timeout=5)


def _sleeper(tmp_path, purpose, scope, **kw):
    return spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        drive_root=tmp_path, purpose=purpose, scope=scope,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw,
    )


def _await_dead(proc):
    deadline = time.time() + 5
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.05)


@_POSIX_ONLY
def test_reaper_keeps_genuine_daemon_and_same_session(tmp_path):
    # A genuine launcher daemon (server_restart_fallback, NOT a skill companion)
    # and a live same-session service are both kept — even with no live-owner set.
    proc = _sleeper(tmp_path, "server_restart_fallback", "daemon")
    proc2 = _sleeper(tmp_path, "live-session-service", "session")
    try:
        reaped = reap_orphaned_processes(tmp_path)
        assert proc.pid not in reaped and proc2.pid not in reaped
        assert proc.poll() is None and proc2.poll() is None
    finally:
        for p in (proc, proc2):
            p.kill(); p.wait(timeout=5)


@_POSIX_ONLY
def test_reaper_companion_log_only_does_not_kill(tmp_path):
    # Default (log-only): companion of an uninstalled skill is NOT killed, but a
    # process_would_reap event is recorded for the safe first rollout.
    proc = _sleeper(tmp_path, "companion:gone_skill:worker", "daemon")
    try:
        reaped = reap_orphaned_processes(tmp_path, live_owner_skills={"other_skill"})  # gone_skill not in the installed set
        assert proc.pid not in reaped and proc.poll() is None
        lines = (tmp_path / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
        wr = [json.loads(l) for l in lines if l.strip() and '"process_would_reap"' in l]
        assert wr, "expected a process_would_reap event"
        assert wr[-1]["pid"] == proc.pid
        assert wr[-1]["owner_skill"] == "gone_skill"
        assert wr[-1]["reason"] == "owner_uninstalled"
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_reaper_kills_companion_of_uninstalled_skill_when_enforced(tmp_path):
    proc = _sleeper(tmp_path, "companion:gone_skill:worker", "daemon")
    try:
        reaped = reap_orphaned_processes(tmp_path, live_owner_skills={"other_skill"}, enforce_companion_reap=True)
        assert proc.pid in reaped
        _await_dead(proc)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_reaper_empty_live_owner_skills_is_keep_all(tmp_path):
    # Defense-in-depth: an explicitly EMPTY live_owner_skills is normalized to
    # unknown (keep-all), NOT "every skill uninstalled" — even under enforce an
    # empty install set must never mass-reap companions (it can transiently mean
    # the skills dir was momentarily unreadable).
    proc = _sleeper(tmp_path, "companion:gone_skill:worker", "daemon")
    try:
        reaped = reap_orphaned_processes(tmp_path, live_owner_skills=set(), enforce_companion_reap=True)
        assert proc.pid not in reaped and proc.poll() is None
        sup = tmp_path / "logs" / "supervisor.jsonl"
        assert not sup.exists() or '"process_would_reap"' not in sup.read_text(encoding="utf-8")
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_reaper_keeps_companion_of_installed_skill_same_session(tmp_path):
    # Installed (in live set) + same session → kept even under enforce (the live
    # supervisor owns it; killing would race a wanted process).
    proc = _sleeper(tmp_path, "companion:live_skill:worker", "daemon")
    try:
        reaped = reap_orphaned_processes(tmp_path, live_owner_skills={"live_skill"}, enforce_companion_reap=True)
        assert proc.pid not in reaped and proc.poll() is None
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_reaper_kills_foreign_generation_companion_when_enforced(tmp_path, monkeypatch):
    # Companion of a STILL-installed skill but from a previous generation is a
    # stale duplicate (start() always re-spawns a fresh pid) → killed under enforce.
    proc = _sleeper(tmp_path, "companion:live_skill:worker", "daemon")
    try:
        monkeypatch.setattr(process_custody, "_SESSION_ID", "next-generation")
        reaped = reap_orphaned_processes(tmp_path, live_owner_skills={"live_skill"}, enforce_companion_reap=True)
        assert proc.pid in reaped
        _await_dead(proc)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_reaper_keeps_companion_when_live_set_unknown(tmp_path, monkeypatch):
    # live_owner_skills=None (could not be computed) → keep, never mass-kill —
    # even a foreign-generation companion under enforce.
    proc = _sleeper(tmp_path, "companion:gone_skill:worker", "daemon")
    try:
        monkeypatch.setattr(process_custody, "_SESSION_ID", "next-generation")
        reaped = reap_orphaned_processes(tmp_path, live_owner_skills=None, enforce_companion_reap=True)
        assert proc.pid not in reaped and proc.poll() is None
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_reaper_parses_companion_owner_as_middle_segment(tmp_path, monkeypatch):
    # Owner is the MIDDLE field; a colon in the companion NAME must not corrupt it.
    # Foreign generation + enforce: a CORRECT parse → owner "my_skill" (installed)
    # → reapable as a stale duplicate → KILLED. A wrong parse (empty owner) would
    # gate out (reapable=False) and survive — so killing here proves the owner was
    # parsed as the middle segment, not "job:42"/"42".
    proc = _sleeper(tmp_path, "companion:my_skill:job:42", "daemon")
    try:
        monkeypatch.setattr(process_custody, "_SESSION_ID", "next-generation")
        reaped = reap_orphaned_processes(tmp_path, live_owner_skills={"my_skill"}, enforce_companion_reap=True)
        assert proc.pid in reaped
        _await_dead(proc)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_task_scope_reaped_when_owner_task_gone(tmp_path):
    proc = _sleeper(tmp_path, "task-service", "task", owner_task_id="finished-task")
    try:
        reaped = reap_orphaned_processes(tmp_path, running_task_ids={"some-other-task"})
        assert proc.pid in reaped
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="lifeline is POSIX-only")
def test_lifeline_kills_child_when_parent_dies(tmp_path):
    # Parent spawns a child that starts the lifeline, then the parent exits.
    child_src = (
        "import sys; sys.path.insert(0, %r);"
        "from ouroboros.process_custody import start_parent_lifeline;"
        "start_parent_lifeline(poll_sec=0.2, label='test');"
        "import time; time.sleep(60)"
    ) % str(REPO_ROOT)
    parent_src = (
        "import subprocess, sys, pathlib;"
        f"child = subprocess.Popen([sys.executable, '-c', {child_src!r}]);"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid));"
    )
    pid_file = tmp_path / "child_pid"
    subprocess.run(
        [sys.executable, "-c", parent_src, str(pid_file)],
        check=True, timeout=15,
    )
    child_pid = int(pid_file.read_text())
    deadline = time.time() + 10
    while time.time() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return  # lifeline fired
        time.sleep(0.2)
    try:
        os.kill(child_pid, 9)
    except ProcessLookupError:
        return
    raise AssertionError("child outlived dead parent despite lifeline")


def _process_gone(pid: int) -> bool:
    """True once ``pid`` is dead — an unreaped zombie counts as dead too."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return not state.strip() or state.strip().startswith("Z")


@pytest.mark.skipif(os.name == "nt", reason="lifeline is POSIX-only")
@pytest.mark.parametrize("start_method", ["forkserver", "spawn"])
def test_lifeline_fires_on_supervisor_death_under_every_start_method(tmp_path, start_method):
    """The lifeline watches the SUPERVISOR, not the immediate parent: under forkserver
    the parent is the forkserver process, which outlives a SIGKILLed supervisor for as
    long as any worker holds its alive pipe, so a ppid watch never fires and the orphan
    would keep running LLM rounds until the next boot."""
    from tests._shared import reap_test_process_group

    script = tmp_path / "supervisor.py"
    script.write_text(
        "import multiprocessing as mp, pathlib, sys, time\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "def child(armed):\n"
        "    from ouroboros.process_custody import start_parent_lifeline\n"
        "    start_parent_lifeline(poll_sec=0.2, label='test')\n"
        "    pathlib.Path(armed).write_text('armed')\n"
        "    time.sleep(60)\n"
        "if __name__ == '__main__':\n"
        f"    proc = mp.get_context({start_method!r}).Process(target=child, args=(sys.argv[2],))\n"
        "    proc.start()\n"
        "    pathlib.Path(sys.argv[1]).write_text(str(proc.pid))\n"
        "    time.sleep(60)\n"
    )
    pid_file, armed = tmp_path / "child_pid", tmp_path / "armed"
    # Own session: the lifeline's group-kill can only ever hit this tree, and the
    # cleanup census below also covers the forkserver/resource-tracker helpers.
    supervisor = subprocess.Popen([sys.executable, str(script), str(pid_file), str(armed)], start_new_session=True)
    try:
        deadline = time.time() + 60
        while not armed.exists() and supervisor.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        assert armed.exists(), "child never armed its lifeline"
        child_pid = int(pid_file.read_text())
        supervisor.kill()
        supervisor.wait(timeout=10)
        deadline = time.time() + 15
        while time.time() < deadline and not _process_gone(child_pid):
            time.sleep(0.2)
        assert _process_gone(child_pid), f"{start_method} child outlived the dead supervisor"
    finally:
        reap_test_process_group(supervisor)


# --- NW-10: custody session-id adoption + keep-service sparing ---

@pytest.mark.skipif(os.name == "nt", reason="POSIX session semantics")
def test_adopt_session_id_overrides_generation():
    original = process_custody.current_custody_session_id()
    try:
        process_custody.adopt_session_id("server-generation-xyz")
        assert process_custody.current_custody_session_id() == "server-generation-xyz"
        # Empty / whitespace values are ignored (never blanks the id).
        process_custody.adopt_session_id("")
        assert process_custody.current_custody_session_id() == "server-generation-xyz"
    finally:
        process_custody.adopt_session_id(original)
    assert process_custody.current_custody_session_id() == original


@pytest.mark.skipif(os.name == "nt", reason="POSIX kill semantics")
def test_kill_pid_tree_spares_excluded_pid():
    from ouroboros.platform_layer import kill_pid_tree
    keep = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    doomed = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        # Excluding `keep` must spare it even though we ask to kill its tree.
        kill_pid_tree(keep.pid, exclude_pids={keep.pid})
        time.sleep(0.5)
        assert keep.poll() is None, "excluded pid must survive kill_pid_tree"
        # A normal kill (no exclusion) terminates the process.
        kill_pid_tree(doomed.pid)
        doomed.wait(timeout=5)
        assert doomed.poll() is not None
    finally:
        for p in (keep, doomed):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)


def test_live_kept_service_pids_reports_only_live_session_services(tmp_path):
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    keep = spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        drive_root=tmp_path, purpose="service:web", scope="session",
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    task_svc = spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        drive_root=tmp_path, purpose="service:db", scope="task", owner_task_id="t1",
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # Local-executor keep-services use the workspace_service: prefix + session
    # scope; they must also be spared (NW-10 / review round-2 coverage).
    ws_keep = spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        drive_root=tmp_path, purpose="workspace_service:api", scope="session",
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    ws_task = spawn_supervised(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        drive_root=tmp_path, purpose="workspace_service:cache", scope="task", owner_task_id="t2",
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        pids = process_custody.live_kept_service_pids(tmp_path)
        assert keep.pid in pids, "session-scope service must be reported as kept"
        assert ws_keep.pid in pids, "session-scope workspace_service must be reported as kept"
        assert task_svc.pid not in pids, "task-scope service is not a kept service"
        assert ws_task.pid not in pids, "task-scope workspace_service is not a kept service"
    finally:
        for p in (keep, task_svc, ws_keep, ws_task):
            p.kill()
            p.wait(timeout=5)


_LOOPBACK_PAGE_CODE = (
    "import functools, http.server, os, socketserver, sys, threading\n"
    "h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=sys.argv[1])\n"
    "with socketserver.TCPServer(('127.0.0.1', 0), h) as s:\n"
    "    threading.Timer(float(sys.argv[2]), os._exit, (124,)).start()\n"
    "    print(f'http://127.0.0.1:{s.server_address[1]} READY', flush=True)\n"
    "    s.serve_forever()\n"
)


def _forked_service_worker(root_str: str, fork_str: str, session_id: str, watchdog_sec: float, conn) -> None:
    import threading
    from ouroboros import config as cfg, launch_custody, process_scope, safety
    from ouroboros.tools import registry, services

    os.setsid()
    timer = threading.Timer(watchdog_sec, os._exit, (124,))
    timer.daemon = True
    timer.start()
    root, fork = pathlib.Path(root_str), pathlib.Path(fork_str)
    cfg.DATA_DIR = root
    cfg.reset_runtime_mode_baseline_for_tests()
    process_custody.adopt_session_id(session_id)
    process_scope.plant_installation_scope(root)
    safety.check_safety = lambda *a, **k: (True, "")
    reg = registry.ToolRegistry(repo_dir=root.parent / "repo", drive_root=fork)
    reg._ctx.task_id, reg._ctx.budget_drive_root = "producer", str(root)
    try:
        for name, keep in (("kept-page", True), ("task-page", False)):
            cmd = [sys.executable, "-u", "-c", _LOOPBACK_PAGE_CODE, str(root.parent / "pages" / name), str(watchdog_sec)]
            raw = reg.execute("start_service", {
                "name": name, "cwd": str(fork / "task_drives" / "producer"), "cmd": cmd,
                "keep_alive": keep, "readiness": {"log_contains": "READY", "timeout_sec": 20}})
            assert raw.lstrip().startswith("{"), raw
            row = json.loads(raw)
            conn.send((name, {**row, "address": launch_custody._log_address(row["log_path"])}))
        conn.recv()
        conn.send({i["name"]: (i["lifecycle"], i["state"], i["launch_id"]) for i in services.stop_task_services(reg._ctx)})
    except BaseException:
        services.kill_all_services(fork)
        raise
    while True:
        time.sleep(60)


def _run_panic_stop(root_str: str) -> None:
    import logging
    from ouroboros import config, server_control
    from supervisor import state

    os.setsid()
    root = config.DATA_DIR = pathlib.Path(root_str)
    state.init(root)
    server_control.execute_panic_stop(None, lambda **kw: None, data_dir=root, panic_exit_code=99, log=logging.getLogger("panic-test"))


def _wait_identity_gone(pid: int, birth: str, timeout: float = 10.0) -> bool:
    from ouroboros.process_census import IDENTITY_ABSENT, IDENTITY_ALIVE, IDENTITY_ZOMBIE, read_identities

    deadline = time.monotonic() + timeout
    while True:
        ident = read_identities([pid])[pid]
        if ident.state in (IDENTITY_ABSENT, IDENTITY_ZOMBIE) or (
            ident.state == IDENTITY_ALIVE and birth and ident.birth and ident.birth != birth):
            return True
        if time.monotonic() >= deadline:
            return False  # preserves IDENTITY_UNREADABLE as unknown
        time.sleep(0.05)


@_POSIX_ONLY
@pytest.mark.parametrize("door", ["restart", "panic"])
def test_forked_kept_service_lifetime_across_worker_exit(tmp_path, monkeypatch, door):
    """Secondary-drive ``start_service``: finalization stops task-page, real ``reap_idle_worker``
    spares kept-page at its exact GET URL/body, and Restart or owner Panic then stops it."""
    import contextlib, queue as stdqueue, socket, threading, urllib.request
    from ouroboros import claudexor_daemon, config, launch_custody, owned_shutdown, server_restart
    from ouroboros.process_census import canonical_birth, measure_birth
    from supervisor import queue, task_reaper, workers, worker_pool_lifecycle as lifecycle
    from tests._launch_stop_shared import _end, _same_process_alive
    from tests.test_claudexor_custody_lifetime import _supervisor_rows
    from tests.test_manual_restart_execution import _ctx

    watchdog = 300
    root = tmp_path / "data"
    fork = root / "state" / "headless_tasks" / "producer" / "data"
    (tmp_path / "repo").mkdir()
    (fork / "task_drives" / "producer").mkdir(parents=True)
    for name, body in (("kept-page", "kept-page-ok"), ("task-page", "task-page-ok")):
        (page_dir := tmp_path / "pages" / name).mkdir(parents=True)
        (page_dir / "page.txt").write_text(body, encoding="utf-8")
    for key in ("OUROBOROS_CLAUDEXOR_ATTACH_HOME", "CLAUDEXOR_DAEMON_SOCK", "CLAUDEXOR_CONTROL_PORT", config.BOOT_RUNTIME_MODE_ENV_KEY):
        monkeypatch.delenv(key, raising=False)
    for key, val in (("OUROBOROS_DATA_DIR", root), ("OUROBOROS_APP_ROOT", root), ("CLAUDEXOR_CONFIG_DIR", root / "claudexor"),
                     ("OUROBOROS_SETTINGS_PATH", root / "state" / "settings.json"), ("OUROBOROS_RUNTIME_MODE", "advanced")):
        monkeypatch.setenv(key, str(val))
    for mod, attr, val in ((config, "DATA_DIR", root), (server_restart, "DATA_DIR", root), (claudexor_daemon, "_MANAGER", None),
                           (queue, "DRIVE_ROOT", root), (queue, "RETURNS_NAMED", {}), (workers, "DRIVE_ROOT", root)):
        monkeypatch.setattr(mod, attr, val)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def get_page(url: str) -> bytes:
        with opener.open(url, timeout=5) as resp:
            assert resp.status == 200
            return resp.read()
    def assert_refused(port: int) -> None:
        with pytest.raises(ConnectionRefusedError), socket.create_connection(("127.0.0.1", port), timeout=1):
            pass

    mp = multiprocessing.get_context("spawn")
    parent_conn, child_conn = mp.Pipe()
    started_monotonic = time.monotonic()
    worker = mp.Process(target=_forked_service_worker,
                        args=(str(root), str(fork), process_custody.current_custody_session_id(), watchdog, child_conn))
    worker.start()
    child_conn.close()
    launches: dict[str, tuple[int, str]] = {}
    panic_proc = None
    try:
        worker_birth = measure_birth(worker.pid)
        rows = {}
        for _ in range(2):
            assert parent_conn.poll(30.0), f"worker timed out (exitcode={worker.exitcode})"
            name, row = parent_conn.recv()
            pid, lid = int(row["pid"]), str(row.get("launch_id") or "")
            saved = [e for e in process_custody._read_ledger(fork)
                     if process_custody.custody_record_id(e) == lid and int(e.get("pid") or 0) == pid]
            birth = canonical_birth(saved[0].get("scope_birth") or "") if len(saved) == 1 else ""
            assert birth and _same_process_alive(pid, birth)
            launches[name], rows[name] = (pid, birth), row
        kept, task = rows["kept-page"], rows["task-page"]
        (kept_pid, kept_birth), (task_pid, task_birth) = launches["kept-page"], launches["task-page"]
        assert worker_birth
        assert kept["address"].startswith("http://127.0.0.1:") and task["address"].startswith("http://127.0.0.1:")
        kept_port, task_port = int(kept["address"].rsplit(":", 1)[1]), int(task["address"].rsplit(":", 1)[1])
        kept_url, task_url = f"{kept['address']}/page.txt", f"{task['address']}/page.txt"
        assert kept_port != task_port
        assert process_custody._read_ledger(root) == []
        assert get_page(kept_url) == b"kept-page-ok"
        assert get_page(task_url) == b"task-page-ok"

        parent_conn.send("finalize")
        assert parent_conn.poll(30.0), f"worker timed out during finalization (exitcode={worker.exitcode})"
        assert parent_conn.recv() == {
            "task-page": ("stopped", "exited", task["launch_id"]), "kept-page": ("kept", "running", kept["launch_id"])}
        assert _wait_identity_gone(task_pid, task_birth), "task-scoped page must stop at finalization"
        assert_refused(task_port)
        assert _same_process_alive(kept_pid, kept_birth)
        assert get_page(kept_url) == b"kept-page-ok"

        assert worker.is_alive() and _same_process_alive(worker.pid, worker_birth)
        slot = workers.Worker(1, worker, stdqueue.Queue(), process_birth=worker_birth)
        slot.retiring, slot.quiescence_token = True, "idle-ack"
        for attr, val in (("WORKERS", {0: object(), 1: slot}), ("RUNNING", {}), ("_WORKER_POOL_DISABLED_REASON", "")):
            monkeypatch.setattr(workers, attr, val)
        job = {"worker": slot, "token": "idle-ack", "drive_root": str(root), "first_stop": True}
        reap_deadline = time.monotonic() + 10.0
        while True:
            try:
                lifecycle.reap_idle_worker(job)
                break
            except task_reaper.TerminalFileRecoveryPending:
                assert time.monotonic() < reap_deadline, "idle worker retirement did not confirm death"
                time.sleep(0.05)
        assert 1 not in workers.WORKERS
        assert worker.exitcode is not None and worker.exitcode < 0
        assert _wait_identity_gone(worker.pid, worker_birth)
        retired, = _supervisor_rows(root, "worker_retired")
        assert (retired["worker_id"], retired["pid"], retired["process_birth"], retired["replaced"]) == (1, worker.pid, worker_birth, False)
        assert _same_process_alive(kept_pid, kept_birth)
        assert get_page(kept_url) == b"kept-page-ok"
        assert [s["launch_id"] for s in launch_custody.kept_services(root)["services"]] == [kept["launch_id"]]

        if door == "restart":
            for mod, attr, val in ((server_restart, "_OWNER_STOP_BEGAN", threading.Event()), (server_restart, "_LAST_RETURNING", set()),
                                   (server_restart, "_LAST_RETURN_TX", {"id": ""}), (owned_shutdown, "_GENERATION_STOP", owned_shutdown._Stop())):
                monkeypatch.setattr(mod, attr, val)
            ctx = _ctx([], kill=lambda **kw: True)
            ctx.PENDING = []
            server_restart._stop_owned_work(ctx)
        else:
            panic_proc = mp.Process(target=_run_panic_stop, args=(str(root),))
            panic_proc.start()
            panic_proc.join(timeout=15)
            assert panic_proc.exitcode == 99
        assert _wait_identity_gone(kept_pid, kept_birth), f"{door} left secondary-drive kept page alive"
        assert_refused(kept_port)
        assert launch_custody.kept_services(root) == {"services": [], "complete": True, "note": ""}
        assert (time.monotonic() - started_monotonic) < (watchdog - 5)
    finally:
        parent_conn.close()
        for proc in (p for p in (worker, panic_proc) if p is not None):
            if proc.is_alive():
                proc.kill()
            proc.join(timeout=10)
        for pid, birth in launches.values():
            if _same_process_alive(pid, birth):
                with contextlib.suppress(ProcessLookupError):
                    _end(pid, birth)
                _wait_identity_gone(pid, birth, timeout=5.0)


def test_installed_skill_names_is_disk_derived_and_none_on_failure(monkeypatch):
    # The reaper's owner-set source: disk-derived, and None (keep-all) on failure
    # OR empty disk — never an empty set() that would look like "all uninstalled".
    import server
    import ouroboros.skill_loader as skl
    from types import SimpleNamespace

    def _raise(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(skl, "discover_skills", _raise)
    assert server._installed_skill_names() is None  # raise → keep-all

    monkeypatch.setattr(skl, "discover_skills", lambda *a, **k: [])
    assert server._installed_skill_names() is None  # empty disk → keep-all (not set())

    monkeypatch.setattr(skl, "discover_skills",
                        lambda *a, **k: [SimpleNamespace(name="alpha"), SimpleNamespace(name="beta")])
    assert server._installed_skill_names() == {"alpha", "beta"}


# --- OB-06: /proc-first start times, matched dual-format for pre-upgrade rows ---
#
# These call ``_fingerprint_matches`` DIRECTLY on purpose. The reaper's cheap
# same-session liveness path would answer for a live session row before the
# fingerprint is ever computed, so a reaper-level assertion would pass without
# proving anything about the matcher.


def _fingerprint_entry(tmp_path, *, start_time=None):
    """A ledger entry for a real live process, with its start-time token overridden.

    ``start_time=None`` records the host's own legacy (``ps``) token, which is exactly
    what a pre-upgrade row on a Linux box would carry.
    """
    proc = _sleeper(tmp_path, "ob06-fingerprint", "task")
    record = record_process(
        tmp_path, pid=proc.pid, cmd=["sleep", "60"], purpose="ob06", scope="task",
    )
    if start_time is None:
        start_time = process_custody.process_start_time_legacy(proc.pid)
    fp = dict(record["fingerprint"], start_time=start_time)
    # The override simulates a PRE-change row: those carry no boot-qualified sibling
    # (the current writer's `start_time_boot` would otherwise satisfy the boot-first
    # equality and mask what the compatibility comparison under test actually does).
    fp.pop("start_time_boot", None)
    return proc, dict(record, fingerprint=fp)


@_POSIX_ONLY
def test_fingerprint_accepts_a_pre_upgrade_ps_start_time(tmp_path, monkeypatch):
    """A row written before /proc-first carries the ``ps -o lstart=`` spelling.

    After the upgrade the current token is boot-qualified, so recorded != current for
    every pre-existing row. Without the dual-format match the whole existing ledger
    would read as fingerprint-mismatched and be pruned on the next sweep.
    """
    if not process_custody.process_start_time_legacy(os.getpid()):
        pytest.skip("no usable ps/lstart start-time token on this host")
    proc, entry = _fingerprint_entry(tmp_path)
    try:
        assert entry["fingerprint"]["start_time"], "ps must answer for a live pid"
        # Simulate the post-upgrade Linux world regardless of the host we run on.
        monkeypatch.setattr(process_custody, "process_start_time", lambda pid: "4242.deadbeef")
        assert process_custody._fingerprint_matches(entry) is True
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_fingerprint_refuses_a_bare_tick_row_on_a_ps_capable_host(tmp_path, monkeypatch):
    """A recorded BARE tick (pre-change ps-failed fallback) must never authorize a kill:
    ticks recur across reboots, so matching it against the tick half of a boot-qualified
    live token is exactly the cross-boot collision the boot id exists to refuse. On a
    ``ps``-capable host the row compares against the ``ps`` spelling, fails, and is
    PRUNED — the safe direction. (The one host class that ever MINTS bare ticks has no
    usable ``ps``; there ``process_start_time_legacy`` reproduces the bare tick and the
    row still resolves — the matrix pins that arm.)
    """
    proc, entry = _fingerprint_entry(tmp_path, start_time="4242")
    try:
        monkeypatch.setattr(process_custody, "process_start_time", lambda pid: "4242.deadbeef")
        monkeypatch.setattr(
            process_custody, "process_start_time_legacy", lambda pid: "Mon Aug 25 12:00:00 2026")
        assert process_custody._fingerprint_matches(entry) is False
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_fingerprint_rejects_identical_ticks_from_another_boot(tmp_path, monkeypatch):
    """Boot-relative ticks RECUR across reboots — the boot id is what makes them an identity.

    Same tick count, different boot: a bare-tick token would have matched and authorized a
    kill of an unrelated process that merely inherited the pid. The qualified token must not.
    """
    proc, entry = _fingerprint_entry(tmp_path, start_time="4242.aaaaaaaa")
    try:
        monkeypatch.setattr(process_custody, "process_start_time", lambda pid: "4242.bbbbbbbb")
        assert process_custody._fingerprint_matches(entry) is False
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_writer_keeps_the_legacy_spelling_downgrade_safe(tmp_path):
    """Rollback safety (the durable-format hazard): the unversioned ``start_time``
    field keeps the ``ps`` spelling an N−1 reader compares with its own
    ``process_start_time`` — so after a managed-update ROLLBACK every row written by
    this version still matches its live process (kill/prune reasoning intact) instead
    of silently pruning WITHOUT a kill and orphaning the process forever. The
    boot-qualified token rides the separate ``start_time_boot`` sibling, which an old
    reader simply ignores."""
    proc = _sleeper(tmp_path, "ob06-writer", "task")
    try:
        fp_row = record_process(
            tmp_path, pid=proc.pid, cmd=["sleep", "60"], purpose="ob06w", scope="task",
        )["fingerprint"]
        legacy = process_custody.process_start_time_legacy(proc.pid)
        assert fp_row["start_time"] == legacy, "the N-1 reader's comparison value"
        boot = process_custody.process_start_time(proc.pid)
        if boot and boot != legacy:  # Linux with a readable boot id
            assert fp_row.get("start_time_boot") == boot
        else:  # macOS/BSD: one spelling only, no redundant sibling
            assert "start_time_boot" not in fp_row
        # And the CURRENT reader accepts its own row (boot-first, no ps needed).
        assert process_custody._fingerprint_matches(
            {"pid": proc.pid, "fingerprint": fp_row}) is True
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_sibling_free_row_falls_back_to_the_legacy_field(tmp_path, monkeypatch):
    """The REACHABLE mid-generation case: the boot id was unreadable at mint (so the
    row carries only the ``ps`` spelling, no boot sibling) and became readable by the
    sweep — one ``ps`` on this already-mismatched path keeps the row instead of
    pruning a live owned process."""
    real_ps = process_custody.process_start_time_legacy(os.getpid())
    if not real_ps or real_ps.isdigit():
        pytest.skip("no usable ps/lstart start-time token on this host")
    proc, entry = _fingerprint_entry(tmp_path, start_time=None)
    try:
        live_legacy = process_custody.process_start_time_legacy(proc.pid)
        fp = {"start_time": live_legacy}
        monkeypatch.setattr(process_custody, "process_start_time", lambda pid: "4242.aabbccdd")
        assert process_custody._fingerprint_matches(dict(entry, fingerprint=fp)) is True
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_refuted_boot_evidence_never_requalifies_through_bare_ticks(tmp_path, monkeypatch):
    """A row minted on a ``ps``-less host carries a bare-tick ``start_time`` PLUS a
    boot-qualified sibling. After a reboot, the mismatched sibling is positive evidence
    of another boot; the legacy helper (which degrades to bare ticks there) must not
    re-qualify the cross-boot recycled pid — the row prunes, never kills."""
    proc, entry = _fingerprint_entry(tmp_path, start_time=None)
    try:
        fp = {"start_time": _B, "start_time_boot": _Q}
        monkeypatch.setattr(process_custody, "process_start_time", lambda pid: _Q2)
        monkeypatch.setattr(process_custody, "process_start_time_legacy", lambda pid: _B)
        assert process_custody._fingerprint_matches(dict(entry, fingerprint=fp)) is False
    finally:
        proc.kill(); proc.wait(timeout=5)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc start times are Linux-only")
def test_process_start_time_is_boot_qualified_on_linux():
    """On Linux the token comes from /proc and carries the boot id, without spawning ``ps``."""
    token = process_custody.process_start_time(os.getpid())
    assert re.fullmatch(r"\d+\.[0-9a-f]{1,32}", token), token
    assert token != process_custody.process_start_time_legacy(os.getpid())


@_POSIX_ONLY
def test_foreign_row_mismatch_costs_no_second_ps_without_proc(tmp_path, monkeypatch):
    """On a host with no /proc the current token already IS the ``ps`` spelling.

    Re-running ``ps`` there would return the byte-identical value that just failed to
    match, so the mismatch path must refuse before paying for a second subprocess.
    """
    proc, entry = _fingerprint_entry(tmp_path, start_time="FOREIGN")
    # The WRITE path legitimately pays one ``ps`` for the downgrade-safe legacy field;
    # the claim under test is about the SWEEP's mismatch path, so count from here.
    calls = []
    real_legacy = process_custody.process_start_time_legacy
    monkeypatch.setattr(
        process_custody, "process_start_time_legacy",
        lambda pid: (calls.append(pid), real_legacy(pid))[1],
    )
    monkeypatch.setattr(process_custody, "process_start_time", lambda pid: "Mon Aug 25 12:00:00 2026")
    try:
        assert process_custody._fingerprint_matches(entry) is False
        assert calls == [], f"a legacy-form current token must not trigger a second ps; got {calls}"
    finally:
        proc.kill(); proc.wait(timeout=5)


@_POSIX_ONLY
def test_unreadable_boot_id_prefers_the_collision_free_ps_token(monkeypatch):
    """With ticks but no boot id, ``ps`` wins — ``"<ticks>."`` is the LAST resort.

    Two ``"<ticks>."`` tokens from different boots string-MATCH, which is the exact
    cross-boot false positive this fix exists to prevent, and it sits on the kill path.
    The ``ps`` wall-clock token cannot collide across boots, so it is preferred; the
    separator form is reached only when ``ps`` has also failed.
    """
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "_BOOT_ID", "")
    monkeypatch.setattr(platform_layer, "_proc_start_ticks", lambda pid: 4242)
    monkeypatch.setattr(
        pathlib.Path, "read_text",
        lambda self, *a, **k: (_ for _ in ()).throw(OSError("no boot id here")),
    )
    monkeypatch.setattr(platform_layer, "process_start_time_legacy", lambda pid: "Mon Aug 25 12:00:00 2026")
    assert platform_layer.process_start_time(os.getpid()) == "Mon Aug 25 12:00:00 2026"


@_POSIX_ONLY
def test_separator_form_is_the_last_resort_when_ps_also_fails(monkeypatch):
    """Only once ``ps`` has ALSO failed does the token degrade to ``"<ticks>."``.

    It still carries the separator so it can never be string-equal to a genuine
    pre-change bare-tick row — the ambiguity the separator removes.
    """
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "_BOOT_ID", "")
    monkeypatch.setattr(platform_layer, "_proc_start_ticks", lambda pid: 4242)
    monkeypatch.setattr(
        pathlib.Path, "read_text",
        lambda self, *a, **k: (_ for _ in ()).throw(OSError("no boot id here")),
    )
    # ps failed, so the legacy helper degrades to its own bare-tick fallback.
    monkeypatch.setattr(platform_layer, "process_start_time_legacy", lambda pid: "4242")
    token = platform_layer.process_start_time(os.getpid())
    assert token == "4242.", token
    assert token != "4242", "a /proc token must never be confusable with a pre-change bare tick"


@_POSIX_ONLY
@pytest.mark.parametrize("boom", [
    OSError("transient"),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),  # a ValueError: the fix-4 arm
])
def test_boot_id_read_failure_retries_then_latches(monkeypatch, boom):
    """One transient boot-id read failure must not downgrade the whole server generation.

    Both arms of the guard are covered: an OSError and a UnicodeDecodeError (a ValueError,
    which an unguarded caller would let escape and abort a whole custody sweep).
    """
    from ouroboros import platform_layer

    attempts = []

    def _read(self, *a, **k):
        attempts.append(str(self))
        if len(attempts) == 1:
            raise boom
        return "aabbccdd-0000-0000-0000-000000000000\n"

    monkeypatch.setattr(platform_layer, "_BOOT_ID", "")
    monkeypatch.setattr(platform_layer, "_proc_start_ticks", lambda pid: 7)
    monkeypatch.setattr(platform_layer, "process_start_time_legacy", lambda pid: "Mon Aug 25 12:00:00 2026")
    monkeypatch.setattr(pathlib.Path, "read_text", _read)

    # The failed read falls to the collision-free ps token, NOT to "7." (see the priority order).
    assert platform_layer.process_start_time(os.getpid()) == "Mon Aug 25 12:00:00 2026"
    assert platform_layer.process_start_time(os.getpid()) == "7.aabbccdd000000000000000000000000"   # retried, boot id now readable
    assert len(attempts) == 2
    assert platform_layer.process_start_time(os.getpid()) == "7.aabbccdd000000000000000000000000"   # latched
    assert len(attempts) == 2, "a successful read must latch and stop re-reading"


# The token forms a ledger row (or a live process) can carry, after the priority reorder:
#   Q  boot-qualified "<ticks>.<boot8>"      — post-change, boot id readable
#   Q2 same ticks, DIFFERENT boot            — the cross-boot impostor
#   P  ps wall-clock string                  — pre-change, or post-change without a boot id
#   S  "<ticks>."                            — post-change last resort (no boot id AND no ps)
#   B  bare "<ticks>"                        — pre-change ps-failed fallback only
_Q, _Q2, _P, _S, _B = "4242.aabbccdd", "4242.bbbbbbbb", "Mon Aug 25 12:00:00 2026", "4242.", "4242"


@_POSIX_ONLY
@pytest.mark.parametrize(("live", "recorded", "expected", "why"), [
    (_Q, _Q, True, "same boot, same ticks"),
    (_Q, _Q2, False, "SAME ticks from another boot must never match"),
    (_Q, _P, True, "pre-change ps row still matches after the upgrade"),
    (_Q, _B, False, "a bare tick carries no boot id and must never authorize a kill (prunes)"),
    (_Q, _S, False, "a row from a boot-id outage window mismatches after recovery (prunes, never kills)"),
    (_P, _P, True, "no boot id on either side: the ps token is the identity"),
    (_P, _Q, False, "a boot-qualified row mismatches once the boot id stops being readable"),
    (_P, _B, False, "a bare-tick row against a ps-form live token prunes (never a tick-half kill)"),
    (_S, _S, True, "the disclosed last-resort collision: both sides degraded identically"),
    (_S, _B, True, "pre-change bare tick still matches the tick half of the last-resort form"),
    (_S, _P, False, "ps is broken here, so a ps-format row cannot be re-derived"),
])
def test_start_time_match_matrix(tmp_path, monkeypatch, live, recorded, expected, why):
    """Every (live form x recorded form) pair the priority reorder can produce."""
    # ``ps`` answers only while the live token is not itself a ps string; when the live token
    # IS ps-shaped, re-running ps returns that same value (which is what fix 1 short-circuits).
    monkeypatch.setattr(process_custody, "process_start_time_legacy",
                        lambda pid: _P if live in (_Q, _P) else _B)
    monkeypatch.setattr(process_custody, "process_start_time", lambda pid: live)
    proc, entry = _fingerprint_entry(tmp_path, start_time=recorded)
    try:
        assert process_custody._fingerprint_matches(entry) is expected, why
    finally:
        proc.kill(); proc.wait(timeout=5)


# --- OB-07: cheap liveness for the current generation's own session rows ---


@_POSIX_ONLY
@pytest.mark.parametrize("purpose", ["live-session-service", "service:web", "workspace_service:api"])
def test_reaper_skips_the_fingerprint_for_live_same_session_rows(tmp_path, monkeypatch, purpose):
    """A live same-session session row is kept either way, so the `ps` is pure cost.

    The counter is the assertion: worker-pool members, the SyncManager, the
    local-model server and keep-services are ALL scope="session", so this is
    the hot majority of the ledger on every 600s tick and startup sweep.
    """
    calls = []
    real = process_custody._fingerprint_matches
    monkeypatch.setattr(
        process_custody, "_fingerprint_matches",
        lambda entry: (calls.append(entry.get("pid")), real(entry))[1],
    )
    proc = _sleeper(tmp_path, purpose, "session")
    try:
        reaped = reap_orphaned_processes(tmp_path)
        assert proc.pid not in reaped
        assert proc.poll() is None, "a live same-session service must be kept"
        assert calls == [], f"no fingerprint should be computed for a live session row; got {calls}"
        # and the row is still in the ledger for the next generation to judge
        kept = [json.loads(line) for line in ledger_path(tmp_path).read_text().splitlines() if line.strip()]
        assert [e["pid"] for e in kept] == [proc.pid]
    finally:
        proc.kill(); proc.wait(timeout=5)


def test_reaper_keeps_dead_leader_session_service_with_a_live_group(tmp_path, monkeypatch):
    """A DEAD pid must fall through to the group evidence, never take a prune shortcut.

    A session service whose leader died while its process group is still alive is
    preserved by ``_service_group_survives_leader``; pruning on a dead pid inside the
    cheap path would have silently dropped that row and orphaned the group.
    """
    entry = {
        "pid": 123,
        "pgid": 456,
        "purpose": "service:background-child",
        "scope": "session",
        "session_id": process_custody._SESSION_ID,  # CURRENT generation
        "fingerprint": {"start_time": "gone", "cmd_sha256": "gone"},
    }
    rewritten = []
    assert process_custody.append_jsonl(ledger_path(tmp_path), entry)
    monkeypatch.setattr(process_custody, "pid_is_alive", lambda _pid: False)  # leader is dead
    monkeypatch.setattr(process_custody, "process_group_has_live_members", lambda pgid: pgid == 456)
    monkeypatch.setattr(
        process_custody, "kill_process_group_id",
        lambda pgid: pytest.fail(f"a surviving service group must not be killed (pgid={pgid})"),
    )
    monkeypatch.setattr(process_custody, "_rewrite_ledger", lambda _root, entries, **_kw: rewritten.extend(entries))

    assert reap_orphaned_processes(tmp_path) == []
    assert rewritten == [entry], "the dead-leader row must survive on its group evidence"
