"""Worker lifecycle, health, and direct-chat handling for the supervisor."""

from __future__ import annotations
import logging
log = logging.getLogger(__name__)

import json  # noqa: F401
import multiprocessing as mp
import os
import pathlib
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union  # noqa: F401

from supervisor.state import append_jsonl, reconstruct_task_cost
from supervisor.state import load_state  # noqa: F401 -- the assignment, health and lifecycle leaves read it via _pool()
from supervisor.message_bus import send_with_budget
from supervisor.message_bus import coerce_chat_identity  # noqa: F401 -- worker_health leaf reads it via the _pool() handle
from ouroboros.config import DATA_DIR, REPO_DIR as CONFIG_REPO_DIR, WORKER_SPAWN_GRACE_SEC
from ouroboros.depth_evidence import parse_task_depth
from ouroboros.model_wait import record_execution_close, stamp_execution_handoff
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.review_owner_custody import (
    reconcile_confirmed_dead_review_owners as _reconcile_review_owners,
)
from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION, LANE_PROJECT
from ouroboros.utils import utc_now_iso


REPO_DIR: pathlib.Path = pathlib.Path(CONFIG_REPO_DIR)
DRIVE_ROOT: pathlib.Path = pathlib.Path(DATA_DIR)
HEARTBEAT_STALE_SEC: int = 120
QUEUE_MAX_RETRIES: int = 1
BRANCH_DEV: str = "ouroboros"
BRANCH_STABLE: str = "ouroboros-stable"

_CTX = None
_LAST_SPAWN_TIME: float = 0.0  # grace period: don't count dead workers right after spawn
_SPAWN_GRACE_SEC: float = WORKER_SPAWN_GRACE_SEC  # config SSOT; leaves read it through _pool()

# Defaults: spawn on macOS + Windows, forkserver on Linux (G13); the env key
# OUROBOROS_WORKER_START_METHOD overrides either. fork() from the long-lived,
# multi-threaded supervisor is unsafe on every OS: a child forked while another
# server thread holds a per-module import lock keeps that lock with no thread
# left to release it and wedges on its first import of that module (the
# deadlock colab_bootstrap.py names; macOS adds dead Mach ports and a _scproxy
# SIGSEGV pre-exec). forkserver forks every worker from ONE bare single-threaded
# server process, so no lock is inherited, and a warm child still confirms in
# seconds (mock lane, fork -> forkserver: startup 2.4-3.3 -> 3.5-4.9s, respawn
# 2.3 -> 2.5-3.2s; window 90s). worker_main is module-level and re-derives state
# from argv (its lifeline: spawner sentinel, not ppid), so spawn/forkserver/frozen re-exec are safe.
_DEFAULT_WORKER_START_METHOD = "forkserver" if sys.platform.startswith("linux") else "spawn"
_WORKER_START_METHOD = str(os.environ.get("OUROBOROS_WORKER_START_METHOD", _DEFAULT_WORKER_START_METHOD) or _DEFAULT_WORKER_START_METHOD).strip().lower()
if _WORKER_START_METHOD not in {"fork", "spawn", "forkserver"}:
    _WORKER_START_METHOD = _DEFAULT_WORKER_START_METHOD


def _get_ctx():
    """Return the multiprocessing context for workers."""
    global _CTX
    if _CTX is None:
        _CTX = mp.get_context(_WORKER_START_METHOD)
    return _CTX


def init(repo_dir: pathlib.Path, drive_root: pathlib.Path,
         branch_dev: str = "ouroboros", branch_stable: str = "ouroboros-stable", *, restore_owed: bool = False) -> None:
    global REPO_DIR, DRIVE_ROOT, BRANCH_DEV, BRANCH_STABLE, BOOT_POOL_STARTED
    REPO_DIR, BOOT_POOL_STARTED = repo_dir, False
    DRIVE_ROOT = drive_root
    BRANCH_DEV = branch_dev
    BRANCH_STABLE = branch_stable

    from ouroboros.project_lease import note_serving_body
    from supervisor import queue
    note_serving_body(repo_dir)  # once, outside Q: whether body work edits this checkout in place (its folder lane)
    queue.init(drive_root, restore_owed=restore_owed)
    queue.init_queue_refs(PENDING, RUNNING, QUEUE_SEQ_COUNTER_REF)

@dataclass
class Worker:
    wid: int
    proc: mp.Process
    in_q: Any
    busy_task_id: Optional[str] = None
    # Variant A (off-loop reaping): set under _queue_lock when a timed-out task's heavy
    # teardown (kill/join/archive/respawn) is handed to the background reaper. The slot
    # is unavailable for assignment until respawn_worker() installs a fresh Worker.
    reaping: bool = False
    # A required owner wait keeps this process and task, lending only dispatch capacity.
    active_capacity: bool = True
    # Unlike temporary reaping, the readiness owner exhausted its bounded attempts.
    readiness_exhausted: bool = False
    process_birth: str = ""  # captured while this exact Process is alive; never inferred after death
    ready_identity: tuple[int, str] | None = None
    booting: bool = False  # positive readiness-owner reservation, not arbitrary reaping
    quiescence_token: str = ""
    quiescence_confirmed: bool = False
    retiring: bool = False  # intentional, charged until observed dead; never crash recovery
    # The pool slots this worker serves: ``project`` (queued work, admitted by memory and the owner's
    # cap, fenced by readiness exhaustion) or ``conversation`` (the lane that carries
    # owner turns, wakes and Presence bodies; outside every project fence and count).
    lane: str = LANE_PROJECT
    # ``worker``: a custodied child process. The disclosed inline executors (``inline_degraded``,
    # ``inline_call``) register a thread-backed pseudo-slot so the worker protocol (owner waits,
    # task_done release) reaches them; such a slot has no pid, is never respawned or ledgered.
    executor: str = EXECUTOR_WORKER
    # #2988: the clean base an assisted update's own start told this child (``spawn_workers``); a replacement
    # inherits it only while no child of the slot has reported ready (``worker_pool_lifecycle._spawn_worker_slot``).
    preload_base: str = ""


_EVENT_Q = None
_EVENT_Q_MANAGER = None
_EVENT_Q_GENERATION = ""
_EVENT_Q_LOCK = threading.Lock()
_EVENT_Q_SHUTDOWN = False
_WORKER_POOL_DISABLED_REASON = ""
# This generation's boot started its pool, after its saved queue's restore: an update aborted before then leaves the
# start to that boot, one aborted after restarts the pool it stopped, first tick or not (#5136).
BOOT_POOL_STARTED = False


class EventBusLost(RuntimeError):
    """The process-lifetime event bus is gone: its manager process ended (``exitcode``, a ``waitpid`` fact).

    Every ``get_event_q`` call raises it, the cached return included, so no producer is handed a dead
    proxy and no spawner starts a worker onto a dead bus; the supervisor tick reads the fact before it
    hands any dead worker to the reaper and ends the generation (``server_process.end_generation_on_fault``).
    A proxy error alone proves nothing: ``event_bus_exitcode`` confirms the fact before it counts.
    """

    def __init__(self, exitcode: Any) -> None:
        super().__init__(f"supervisor event bus lost: its manager process exited with code {exitcode}")
        self.exitcode = exitcode


def _ignore_stop_signals() -> None:
    """The manager's initializer: a SIGINT/SIGTERM aimed at the server's group never ends the bus (the
    launcher's group stop reached it before the teardown's terminal emissions, #1142); the RPC
    ``shutdown()`` or SIGKILL does. Windows ``TerminateProcess`` cannot be ignored: no effect there."""
    import signal

    for name in ("SIGINT", "SIGTERM"):
        try:
            signal.signal(getattr(signal, name), signal.SIG_IGN)
        except (AttributeError, OSError, ValueError):
            pass


def event_bus_exitcode() -> Optional[int]:
    """The exit code of the bus's manager process once it ended; None while it lives or before one exists."""
    proc = getattr(_EVENT_Q_MANAGER, "_process", None)
    return getattr(proc, "exitcode", None) if proc is not None else None


def get_event_q(*, create: bool = True, drive_root=None, stop_requested=None):
    """Return the process-lifetime supervisor event bus, creating it lazily.

    Worker-pool generations are replaceable; the producers that publish onto
    this bus (direct chat, active turns, and workers) are not.
    Rotating the queue during a pool respawn strands those producers on an
    undrained queue, so only a new server process creates a new bus.
    Producers without an injected endpoint may read the existing server bus
    with ``create=False``; they never create an undrained child-local bus.
    Every call, the cached return included, reads the manager process's exit
    code first and raises ``EventBusLost`` once it is set: the bus is whole or
    it is over, and nothing is respawned onto a dead one. Boot may supply an explicit
    custody/log root before workers.init, plus a stop predicate rechecked under this lock.
    A failed attempt never published its queue, so no producer holds it: the next creating
    call ends that manager first (``_end_manager``) and only then starts another; one whose
    process does not exit stays owned for shutdown, and creation refuses until Restart.
    """
    global _EVENT_Q, _EVENT_Q_MANAGER, _EVENT_Q_GENERATION
    with _EVENT_Q_LOCK:
        if _EVENT_Q_SHUTDOWN:
            raise RuntimeError("supervisor event bus is shutting down")
        if _EVENT_Q is not None:
            exitcode = event_bus_exitcode()
            if exitcode is not None:
                raise EventBusLost(exitcode)
            return _EVENT_Q
        if not create:
            raise RuntimeError("supervisor event bus is not attached")
        if stop_requested is not None and stop_requested():
            raise RuntimeError("supervisor event bus preparation stopped")
        if _EVENT_Q_MANAGER is not None and not _end_manager(_EVENT_Q_MANAGER, ""):
            raise RuntimeError("supervisor event bus: an earlier attempt's manager did not exit; Restart ends it")
        # A raw multiprocessing.Queue has an asynchronous feeder and its
        # pipe can be corrupted when a worker is force-killed mid-frame.
        # A manager-backed queue serializes synchronously in the producer
        # and isolates each producer connection, so replacing/killing a
        # worker generation cannot wedge the process-lifetime bus.
        # ``spawn`` on every platform: the exit code is then a plain ``waitpid``
        # fact (a forkserver child's ``poll`` answers 255 once the forkserver died).
        from supervisor.event_observation import EventQueueManager

        _EVENT_Q_MANAGER = EventQueueManager(ctx=mp.get_context("spawn"))
        root = pathlib.Path(drive_root) if drive_root is not None else DRIVE_ROOT
        _EVENT_Q_MANAGER._ouroboros_drive_root = root
        started, cpu = time.monotonic(), time.thread_time()
        _EVENT_Q_MANAGER.start(initializer=_ignore_stop_signals)
        if stop_requested is not None and stop_requested():
            _EVENT_Q_MANAGER._process.kill()  # no extra wait on Panic; the normal owner joins it
            raise RuntimeError("supervisor event bus preparation stopped")
        manager_wall, manager_cpu = time.monotonic() - started, time.thread_time() - cpu
        try:
            from ouroboros.process_custody import record_process

            manager_proc = getattr(_EVENT_Q_MANAGER, "_process", None)
            manager_pid = int(getattr(manager_proc, "pid", 0) or 0)
            if manager_pid:
                record_process(
                    root,
                    pid=manager_pid,
                    cmd="multiprocessing SyncManager",
                    purpose="supervisor_event_queue_manager",
                    scope="session",
                    reap_process_group=False,
                )
        except Exception:
            log.warning("Failed to custody-track event queue manager", exc_info=True)
        started, cpu = time.monotonic(), time.thread_time()
        _EVENT_Q = _EVENT_Q_MANAGER.Queue()
        queue_wall, queue_cpu = time.monotonic() - started, time.thread_time() - cpu
        _EVENT_Q_GENERATION = f"{os.getpid()}:{uuid.uuid4().hex[:12]}"
        try:
            append_jsonl(
                root / "logs" / "supervisor.jsonl",
                {
                    "ts": utc_now_iso(),
                    "type": "event_queue_generation_started",
                    "generation": _EVENT_Q_GENERATION,
                    "server_pid": os.getpid(),
                    "start_method": "spawn",
                    "manager_start_wall_seconds": manager_wall, "manager_start_cpu_seconds": manager_cpu,
                    "queue_create_wall_seconds": queue_wall, "queue_create_cpu_seconds": queue_cpu,
                },
            )
        except Exception:
            log.debug("Failed to record event queue generation", exc_info=True)
    return _EVENT_Q


def shutdown_event_q() -> None:
    """Stop the manager on graceful exit; custody reaps it after a hard exit.

    The RPC ``shutdown()`` ends a live manager; one still alive after it (the RPC failed, and
    ``SIG_IGN`` defeats the stdlib finalizer's ``terminate()``) is killed and joined here, so a
    bare Quit leaves no orphan bus. The journal row records whether the manager was already
    gone when the teardown reached it: the fact of who ended the bus, for the next incident."""
    global _EVENT_Q, _EVENT_Q_MANAGER, _EVENT_Q_GENERATION, _EVENT_Q_SHUTDOWN
    with _EVENT_Q_LOCK:
        _EVENT_Q_SHUTDOWN = True
        manager, generation = _EVENT_Q_MANAGER, _EVENT_Q_GENERATION
        _EVENT_Q = None
        _EVENT_Q_MANAGER = None
        _EVENT_Q_GENERATION = ""
    if manager is not None:
        _end_manager(manager, generation)


def _end_manager(manager: Any, generation: str) -> bool:
    """End one manager and journal it; True once its process is confirmed gone (or never started).

    The teardown's stop and the retirement of a failed, never-published attempt (``generation``
    empty) share it. A process alive after kill and join stays the caller's, never forgotten."""
    proc = getattr(manager, "_process", None)
    exitcode_before = getattr(proc, "exitcode", None) if proc is not None else None
    try:
        manager.shutdown()  # absent on an attempt whose start failed first: nothing to ask
    except Exception:
        log.debug("Event queue manager shutdown failed", exc_info=True)
    killed = False
    if proc is not None and proc.is_alive():
        proc.kill()
        proc.join(5)
        killed = True
    try:
        append_jsonl(getattr(manager, "_ouroboros_drive_root", DRIVE_ROOT) / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(), "type": "event_queue_generation_stopped", "generation": generation,
            "exitcode_before_shutdown": exitcode_before, "killed": killed})
    except Exception:
        log.debug("Failed to record the event queue generation's end", exc_info=True)
    return proc is None or not proc.is_alive()


def event_queue_generation() -> str:
    """Stable diagnostic identity for the current server-process event bus."""
    get_event_q()
    return _EVENT_Q_GENERATION


WORKERS: Dict[int, Worker] = {}
PENDING: List[Dict[str, Any]] = []
RUNNING: Dict[str, Dict[str, Any]] = {}
QUEUE_SEQ_COUNTER_REF: Dict[str, int] = {"value": 0}
STOP_OWED: set = set()  # queued rows this pass left to their Stop's own custody: no candidates (``_drop_cancelled_pending``)

# Shared queue lock; queue.py owns the canonical definition.
from supervisor.queue import _queue_lock


def worker_pool_admission_state(ctx: Any = None) -> Dict[str, Any]:
    """Busy/booting pools and live owner waits can queue work; exhausted pools cannot."""
    state = _worker_pool_execution_state(getattr(ctx, "WORKERS", None))
    update_reason = repo_writer_admission_closed()
    available = state["available"] and not update_reason
    return {
        **state, "available": available,
        "reason_code": "" if available else "worker_pool_unavailable",
        "disabled_reason": state["disabled_reason"] or update_reason,
    }


def ensure_worker_pool_started(n: int = 0, *, allow_disabled_restart: bool = False, preload_base: str = "") -> bool:
    """Start an absent pool; only explicit internal recovery may clear disablement.
    ``preload_base``: the clean base an assisted update's own start expects (``spawn_workers``)."""
    with _queue_lock:
        # Update admission can be closed while the one authorized assisted
        # resolver is already running. That does not make an existing healthy
        # pool absent and must never trigger a second full-pool spawn.
        if _worker_pool_execution_state()["available"]:
            return True
    state = worker_pool_admission_state()
    if state["available"]:
        return True
    if state["disabled_reason"] not in {"", "no_workers"} and not allow_disabled_restart:
        return False
    if preload_base:  # the apply flow's own start; every other caller keeps the plain call
        spawn_workers(n, preload_base=preload_base)
    else:
        spawn_workers(n)
    return True


import threading as _threading
# Admission and activity registration share this short lock; execution never holds it.
_repo_writer_gate_lock = _threading.RLock()
_repo_writer_gate_reason = ""
_repo_writer_return_id = ""
_repo_writer_boot_quiz_proof: tuple[object, tuple[str, str, str]] | None = None


def close_repo_writer_admission(reason: str, return_id: str = "", *,
                               boot_quiz_proof: tuple[object, tuple[str, str, str]] | None = None) -> None:
    """Close the gate with this Apply's return ID or boot's queue-only proof, if any."""
    global _repo_writer_gate_reason, _repo_writer_return_id, _repo_writer_boot_quiz_proof
    with _repo_writer_gate_lock:
        _repo_writer_gate_reason = str(reason or "managed update")
        _repo_writer_return_id, _repo_writer_boot_quiz_proof = return_id, boot_quiz_proof


def handoff_repo_writer_admission(reason: str, *, replacing: str) -> None:
    """Change this Apply's writer fence without losing its return identity or borrowing another door's."""
    with _repo_writer_gate_lock:
        if _repo_writer_gate_reason == replacing and _repo_writer_return_id:
            close_repo_writer_admission(reason, _repo_writer_return_id)
        else:
            close_repo_writer_admission(reason)


def open_repo_writer_admission(expected_reason: str = "") -> bool:
    """Open the process-local gate, optionally only for the exact current owner."""
    global _repo_writer_gate_reason, _repo_writer_return_id, _repo_writer_boot_quiz_proof
    with _repo_writer_gate_lock:
        if expected_reason and _repo_writer_gate_reason != expected_reason:
            return False
        _repo_writer_gate_reason, _repo_writer_return_id, _repo_writer_boot_quiz_proof = "", "", None
    return True


def repo_writer_gate_held() -> bool:
    """This server's own writer gate, the process-local latch alone: no durable read, so the maintenance
    dispatcher may ask on every tick (``server_boot.maintenance_lanes``) and a fence refusal reads what it left."""
    with _repo_writer_gate_lock:
        return bool(_repo_writer_gate_reason)


def open_repo_writer_admission_after_update_abort(expected_reason: str = "") -> bool:
    """Publish stopped saved work before any writer can use a released update gate."""
    from supervisor.restart_retention import panic_recorded, recover_aborted_update
    from supervisor.update_merge import active_update_tx

    with _queue_lock:
        if active_update_tx():
            return False
        with _repo_writer_gate_lock:
            if expected_reason and _repo_writer_gate_reason != expected_reason:
                return False
        if not recover_aborted_update(DRIVE_ROOT, RUNNING, PENDING) or panic_recorded(DRIVE_ROOT):
            log.warning("Update abort retains writer admission: Panic, or the saved-work handoff is unconfirmed")
            return False
        return open_repo_writer_admission(expected_reason=expected_reason)


def repo_writer_admission_closed() -> str:
    return repo_writer_admission_fact()[0]


def repo_writer_admission_fact(*, quiz: bool = False) -> tuple[str, str, dict]:
    """Gate plus its single durable read, or the local latch. An assisted quiz needs both."""
    with _repo_writer_gate_lock:
        reason = _repo_writer_gate_reason
    if reason and not (quiz and reason.startswith("managed_update:assisted:")):
        return reason, "", {}
    try:
        from supervisor.update_merge import active_update_tx, read_update_tx_strict

        status, tx = read_update_tx_strict() if quiz else ("", active_update_tx())
        if tx or status not in ("", "absent"):
            phase = tx.get("phase") or ("corrupt" if quiz else "unknown")
            return reason or f"managed_update_tx:{phase}", status, tx
    except Exception:
        log.warning("Could not read durable managed-update admission state", exc_info=True)
        return "managed_update_tx:unreadable", "unreadable", {}
    return reason, status, {}


def repo_writer_task_allowed(task: Dict[str, Any]) -> bool:
    """Only the tx-authorized resolver may dispatch while the gate is closed, and beside it, as a new conversation
    does, one its lane continues or a closed door saved (``worker_chat_lane.owner_conversation_gate_open``)."""
    metadata = task.get("metadata")
    if not isinstance(metadata, dict) or "managed_update" not in metadata:
        if not repo_writer_admission_closed():
            return True
        from supervisor.conversation_lane import resumes_on_lane
        from supervisor.worker_chat_lane import owner_conversation_gate_open

        return resumes_on_lane(task) and owner_conversation_gate_open()
    # A restored resolver needs its original transaction even if a foreign/missing checkout has no active marker.
    try:
        from supervisor.update_merge import authorized_assisted_task

        return bool(authorized_assisted_task(str(task.get("id") or ""), metadata))
    except Exception:
        return False


def drain_repo_writers(timeout: Optional[float] = None) -> List[str]:
    """Wait for every registered execution after closing writer admission (``REPO_WRITER_DRAIN_SEC``)."""
    from ouroboros.config import REPO_WRITER_DRAIN_SEC
    from supervisor.active_activity import get_direct_activity_registry

    return get_direct_activity_registry().wait_until_empty(float(REPO_WRITER_DRAIN_SEC if timeout is None else timeout))


def _repo_writer_turn_allowed(chat_id: int, client_message_id: str = "") -> bool:
    if not repo_writer_admission_closed():
        return True
    try:
        from ouroboros.host_notice import carried, phrase
        from ouroboros.task_finalization import host_operation_reply_kwargs

        text, said = phrase("update_blocks_turn", "An update is using the repository. Try this message again when it finishes.")
        send_with_budget(
            chat_id,
            f"🔒 {text}",
            **carried(host_operation_reply_kwargs(None, "", client_message_id), said),
            role="system", system_type="managed_update_notice")
    except Exception:
        log.debug("Could not report managed-update writer gate", exc_info=True)
    return False


def _get_chat_agent():
    """Construct a fresh native actor; each turn owns its mutable state."""
    if not getattr(sys, 'frozen', False) and str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))
    from ouroboros.agent import make_agent
    from ouroboros.owner_wait import direct_owner_wait

    agent = make_agent(repo_dir=str(REPO_DIR), drive_root=str(DRIVE_ROOT), event_queue=get_event_q())
    agent.owner_wait_callback = direct_owner_wait  # the fence is in-process by the process fact, not a flag
    return agent


def get_direct_chat_agent(task_id: str):
    from supervisor.active_activity import get_direct_activity_registry

    entry = get_direct_activity_registry().get(task_id)
    return entry.actor if entry is not None else None


def chat_turn_liveness():
    """All in-process actors, read without taking any execution/admission lock."""
    from supervisor.active_activity import get_direct_activity_registry

    return [
        (str(entry.activity_id), getattr(entry.actor, "_last_activity_ts", None))
        for entry in get_direct_activity_registry().actors()
        if getattr(entry.actor, "_busy", False)
    ]


def direct_chat_turns() -> List[Dict[str, Any]]:
    from supervisor.active_activity import get_direct_activity_registry

    return [turn for entry in get_direct_activity_registry().actors()
            if (turn := direct_chat_turn(entry.activity_id)) is not None]


def direct_chat_turn(task_id: str = "") -> Optional[Dict[str, Any]]:
    """Read one addressable actor through the same owner used by routing/controls."""
    if not task_id:
        turns = direct_chat_turns()
        return turns[0] if len(turns) == 1 else None
    agent = get_direct_chat_agent(task_id)
    if agent is None or not getattr(agent, "_busy", False):
        return None
    current = str(getattr(agent, "_current_task_id", "") or "")
    if not current or (task_id and current != str(task_id)):
        return None
    if not getattr(agent, "_accepting_owner_messages", False):
        return None
    metadata = getattr(agent, "_current_task_metadata", {})
    metadata = metadata if isinstance(metadata, dict) else {}
    text = str(getattr(agent, "_current_task_text", "") or "")
    record = {
        "id": current,
        "type": "task",
        "chat_id": int(getattr(agent, "_current_chat_id", 0) or 0),
        "project_id": str(metadata.get("project_id") or ""),
        "title": str(metadata.get("title") or ""),
        "suggested_name": str(metadata.get("suggested_name") or ""),
        "objective": text,
        "text": text,
        "metadata": dict(metadata),
        "_is_direct_chat": True,
        "_started_at": float(getattr(agent, "_task_started_ts", 0.0) or 0.0),
    }
    current_focus = metadata.get("focus")
    if current_focus is not None:
        record["focus"] = current_focus
    stamps = getattr(agent, "_direct_turn_stamps", None)
    if isinstance(stamps, dict) and str(stamps.get("_task_id") or "") == current:
        record.update({key: value for key, value in stamps.items() if key != "_task_id"})
    return record


def arm_direct_chat_turn(
    task_id: str, arm: Any, *, latch_key: str = "stop_control_msg_id", **extra_stamps: Any,
) -> Optional[Dict[str, Any]]:
    """Atomically arm an owner control against the live direct turn.

    The turn's completion path flips ``_busy``/``_accepting_owner_messages``
    under the agent's owner-message admission lock; a liveness read followed
    by an unlocked control write could therefore arm a turn that ended in
    between — a control and an owner toast over an answer that already
    landed. So the re-read, the write (``arm(turn)`` returns the control's
    msg_id, or "" when nothing was written) and the stamp all happen under
    that same lock: either the turn is live for the whole arm and ends only
    after it, or it was already gone and NOTHING is written. Returns the
    armed record, or None when the turn was gone. ``latch_key`` names the
    stamp the control's msg_id lands under (the immediate stop and the
    graceful owner-stop episode keep separate latches, so one never hides
    the other); ``extra_stamps`` ride along under the same lock."""
    agent = get_direct_chat_agent(task_id)
    if agent is None:
        return None
    lock = getattr(agent, "_owner_message_admission_lock", None)
    with (lock if lock is not None else _threading.Lock()):
        turn = direct_chat_turn(task_id)
        if turn is None:
            return None
        written = arm(turn)
        if written:
            stamp_direct_chat_turn(task_id, **{latch_key: written, **extra_stamps})
            turn.update({latch_key: written, **extra_stamps})
        return turn


def stamp_direct_chat_turn(task_id: str, **fields: Any) -> bool:
    """Record owner-control state on the live direct turn — the direct-chat
    twin of the latch a pooled task keeps on its RUNNING row (for example the
    armed owner-stop control id, so a sweep tick re-arms idempotently instead
    of re-toasting). Stamps belong to ONE turn id and vanish with it. Returns
    False when that turn is not live (nothing to stamp)."""
    agent = get_direct_chat_agent(task_id)
    if agent is None or direct_chat_turn(task_id) is None:
        return False
    stamps = getattr(agent, "_direct_turn_stamps", None)
    if not isinstance(stamps, dict) or str(stamps.get("_task_id") or "") != str(task_id):
        stamps = {"_task_id": str(task_id)}
        agent._direct_turn_stamps = stamps
    stamps.update(fields)
    return True


def _stage_promoted_initial_attachments(
    evt: dict, task: dict, tid: str, *, inherited_manifest: Any = None,
) -> tuple[list[dict], Optional[dict]]:
    """Stage before any durable project/workspace/task admission side effect.

    Files a start inherits from the row it answers or selects (specs marked ``inherited``,
    ``owner_relay.source_upload_specs``) never refuse it: one that cannot be staged is named with its
    reason, and a ``path_only`` row's image rides as a path, outside ``attachment_images``. A turn's
    own fresh files stay atomic (В25c)."""

    uploads = evt.get("attachment_uploads")
    uploads = uploads if isinstance(uploads, list) else []
    historical = _historical_uploads(evt, inherited_manifest)
    if historical:
        task["_historical_attachments"] = True  # read once by the promotion that called this, then dropped
    inherited_authority = inherited_manifest if isinstance(inherited_manifest, dict) else {}
    inherited = inherited_authority.get("attachment_manifest") if inherited_authority else inherited_manifest
    inherited = inherited if isinstance(inherited, list) else []
    if not uploads and not inherited and "attachment_manifest_ref" not in inherited_authority:
        return [], None
    manifest: list[dict] = []
    try:
        from ouroboros.artifacts import (
            attachment_manifest_all_rejected,
            materialize_inherited_attachment_manifest,
            remove_staged_attachments,
            stage_task_attachments,
        )
        from ouroboros.gateway.tasks import _render_attachment_lines

        if "attachment_manifest_ref" in inherited_authority:
            from ouroboros.artifacts import resolve_attachment_manifest
            source_task_id = str((inherited_authority.get("lineage") or {}).get("root_task_id") or "")
            inherited = resolve_attachment_manifest(DRIVE_ROOT, source_task_id, inherited_authority)
        inherited_rows, inherited_error = materialize_inherited_attachment_manifest(
            inherited, DRIVE_ROOT, tid,
        )
        if inherited_error:
            failed_inherited = [
                {
                    **{
                        key: row[key] for key in ("ordinal", "label")
                        if isinstance(row, dict) and key in row
                    },
                    "status": "rejected",
                    "reason": "inherited_source_unavailable",
                }
                for row in inherited
            ]
            return failed_inherited, {
                "status": "needs_manual_target",
                "reason": "attachment_admission_rejected",
                "detail": f"Inherited attachment materialization failed: {inherited_error}",
                "attachment_manifest": failed_inherited,
                "task_id": tid,
            }
        upload_rows = stage_task_attachments(DRIVE_ROOT, tid, uploads) if uploads else []
        # Preserve the private cleanup ownership carried by the staging helper so
        # every later admission refusal remains atomic even after composing
        # inherited and newly-uploaded inputs.
        manifest = inherited_rows if inherited_rows else upload_rows
        if inherited_rows and upload_rows:
            inherited_rows.extend(upload_rows)
            inherited_owned = getattr(inherited_rows, "_cleanup_owned_paths", None)
            upload_owned = getattr(upload_rows, "_cleanup_owned_paths", None)
            if isinstance(inherited_owned, set) and isinstance(upload_owned, set):
                inherited_owned.update(upload_owned)
        for ordinal, row in enumerate(manifest):
            if isinstance(row, dict):
                row["ordinal"] = ordinal
        rendered = _render_attachment_lines(manifest)
        # В25c partial-default; a FULLY-rejected set stays atomic (the task
        # would start with none of its declared material).
        if attachment_manifest_all_rejected(manifest) and not historical:
            remove_staged_attachments(manifest)
            from ouroboros.headless import remove_subagent_task_drive
            from supervisor.queue import task_settlement_interlock, task_settlement_liveness
            remove_subagent_task_drive(DRIVE_ROOT, tid, live=task_settlement_liveness,
                                       guard=task_settlement_interlock, admission_rollback=True)
            return manifest, {
                "status": "needs_manual_target",
                "reason": "attachment_admission_rejected",
                "detail": rendered,
                "attachment_manifest": manifest,
                "task_id": tid,
            }
        if rendered:
            task["attachments"] = manifest
            task["attachment_images"] = [
                item for item in manifest
                if str(item.get("status") or "staged") == "staged" and item.get("is_image") and not item.get("path_only")
            ]
        return manifest, None
    except Exception:
        log.warning("promote: attachment staging failed for %s", tid, exc_info=True)
        if manifest:
            try:
                from ouroboros.artifacts import remove_staged_attachments

                remove_staged_attachments(manifest)
            except Exception:
                log.debug("promote: partial composed attachment cleanup failed", exc_info=True)
        declared = [*inherited, *uploads]
        manifest = [
            {
                "ordinal": index,
                "status": "rejected",
                "reason": "staging_unavailable",
                "label": str(item.get("label") or item.get("display_name") or f"attachment {index + 1}")
                if isinstance(item, dict) else f"attachment {index + 1}",
            }
            for index, item in enumerate(declared)
        ]
        if historical:  # the start proceeds; every file is named as not staged
            task["attachments"] = manifest
            return manifest, None
        return manifest, {
            "status": "needs_manual_target",
            "reason": "attachment_admission_rejected",
            "detail": "\n".join(
                f"- {row['label']}: rejected (reason=staging_unavailable, ordinal={row['ordinal']})"
                for row in manifest
            ),
            "attachment_manifest": manifest,
            "task_id": tid,
        }


def _historical_uploads(evt: dict, inherited_manifest: Any = None) -> bool:
    """Every file of this start is one it inherits from a held owner row; none is a turn's own or a place's."""
    uploads = evt.get("attachment_uploads")
    return bool(isinstance(uploads, list) and uploads and not inherited_manifest
                and all(isinstance(spec, dict) and spec.get("inherited") is True for spec in uploads))


def _reject_promoted_after_attachment_stage(
    outcome: dict, manifest: list[dict],
) -> dict:
    """Carry cleanup ownership to the producer's exact refusal settlement."""

    if outcome.get("admission_started"):
        return outcome
    outcome["never_admitted"] = True
    # Keep the staging list itself: its private owned-path set is not serialized.
    # Queue refusal may already have released this id's reservation.
    outcome["_admission_cleanup_manifest"] = manifest
    return outcome


def _apply_presence_promotion_authority(
    evt: dict, task: dict, *, objective: str, expected_output: str,
) -> list[dict] | dict:
    """Preserve inherited Presence authority while rebinding the new root.

    A speaker's promote makes the root answer its conversation; a delegated
    descendant's carries only the binding it acts for, so its root is that
    binding's related work under the same ceiling and never a speaker.
    """
    from ouroboros.dialogue_provenance import presence_root_carrier, presence_root_relation

    contract = evt.get("task_contract") if isinstance(evt.get("task_contract"), dict) else {}
    carrier = presence_root_carrier(evt, task_contract=contract)
    if not carrier:  # The owner's work related to a place keeps ordinary admission, recording only the relation.
        task.setdefault("metadata", {}).update(presence_root_relation(evt))
        return []
    if "presence" in carrier:
        task["_presence_origin"] = True
    task["source"] = "presence_promote"
    task.setdefault("metadata", {}).update(carrier)
    inherited_manifest = [
        dict(row) for row in (contract.get("attachment_manifest") or [])
        if isinstance(row, dict)
    ]
    promoted_contract = dict(contract)
    promoted_contract.update({
        "task_type": "task",
        "objective": objective,
        "expected_output": expected_output,
        "attachment_manifest": [],
        # The new root owns its objective: a delegated promoter's claims are not its premise.
        "acceptance_claims": [],
        "success_criteria": [],
    })
    promoted_contract.pop("lineage", None)
    promoted_contract.pop("attachment_manifest_ref", None)
    task["task_contract"] = promoted_contract
    return contract if "attachment_manifest_ref" in contract else inherited_manifest


def _relocate_promoted_attachments(task: dict, tid: str, manifest: list[dict]) -> bool:
    """Move a pre-admitted manifest into the selected child drive, if any."""

    staged = [row for row in manifest if row.get("status") == "staged" and row.get("abs_path")]
    if not staged:
        return True
    target_root = pathlib.Path(str(task.get("drive_root") or DRIVE_ROOT))
    source_dir = pathlib.Path(str(staged[0]["abs_path"])).parent
    try:
        from ouroboros.artifacts import task_artifact_dir_path

        target_dir = task_artifact_dir_path(target_root, tid, create=False) / "attachments"
        if source_dir.resolve(strict=False) == target_dir.resolve(strict=False):
            return True
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        source_dir.replace(target_dir)
        from ouroboros.artifacts import rebase_staged_attachment_manifest

        rebase_staged_attachment_manifest(manifest, source_dir, target_dir)
        return True
    except Exception:
        log.warning("promote: attachment relocation failed for %s", tid, exc_info=True)
        return False


# What admission itself set on the row about where the work runs and what it is called: ``queue.ensure_control_task_result``
# seeds the same keys from a queue row, and Continue reads them back from a root no worker started (``continuation_room``,
# ``work_shown_name``). The writer keeps ``suggested_name`` beside ``title``, never in its place.
_ADMITTED_RECORD_KEYS = ("chat_id", "title", "workspace_root", "workspace_mode", "memory_mode", "drive_root",
                         "budget_drive_root")


def _promoted_scheduled_outcome(task: dict, admitted: Any, tid: str) -> dict:
    """Carry the exact admitted contract and record to the canonical result writer.

    The record is the admitted row's own, value by value: never the source event's, the source message's room or
    the room's current default, and nothing admission did not set (a start with no folder keeps none, an unauthored
    title stays absent). No deadline joins it: this producer sets none, and the admitted contract already rides."""

    row = admitted if isinstance(admitted, dict) else task
    admitted_contract = (
        admitted.get("task_contract")
        if isinstance(admitted, dict)
        and isinstance(admitted.get("task_contract"), dict)
        else task.get("task_contract")
    )
    return {
        "status": "scheduled",
        "task_id": tid,
        "_admitted_task_contract": dict(admitted_contract or {}),
        "_admitted_record": {key: row[key] for key in _ADMITTED_RECORD_KEYS if row.get(key) not in (None, "")},
        **{k: v for k, v in row.items() if k == "_project_admission"},
    }


def _announce_created_project(project: Any, tid: str, task: Any = None) -> None:
    """Agent-initiated creation (owner 2=A): owe the durable Main "project
    started" row, only when THIS call actually created the project
    (``created is True`` from ``create_project``; idempotent replays stay
    silent). Fail-soft — a cosmetic row must never reject the promotion or
    the mid-task scope call."""
    if not isinstance(project, dict) or project.get("created") is not True:
        return
    try:
        from ouroboros.project_dialogue import announce_project_started

        announce_project_started(DRIVE_ROOT, project, tid, task=task)
    except Exception:
        log.debug("project started row failed for %s", project.get("id"), exc_info=True)


from supervisor.log_addressing import TurnEventQueue as _TurnEventQueue  # noqa: E402, F401


# Log types the worker sink does NOT forward: each already reaches the dashboard
# live via a dedicated EVENT_Q sibling/handler, so forwarding the worker's
# append_jsonl copy too would double-broadcast (and task_checkpoint would also be
# re-persisted to events.jsonl by _handle_log_event, a double file write).
# The second group publishes the SAME type twice at the producer (a durable
# append plus an emit_log_event live sibling of the identical type): the live
# copy is kept and the forwarded append copy is dropped.

# The server process runs the same suppression discipline over its raw
# append_jsonl->sink broadcasts (server.py installs the wrapper): every type
# here has a dedicated ctx.bridge.push_log at its supervisor handler, so the
# sink copy would be the second delivery of the same event. This is the
# exactly-once contract test_log_forwarding pins with the production sink
# installed. The set is a superset of the worker list because the direct-chat
# agent (an owner's turn and a consciousness wake-up alike) runs inside the
# server process and appends the same worker-shaped rows there.
from supervisor.worker_process import WORKER_LOG_SINK_SUPPRESSED_TYPES  # noqa: E402 -- moved span, needed at import time below

SERVER_LOG_SINK_SUPPRESSED_TYPES = WORKER_LOG_SINK_SUPPRESSED_TYPES | frozenset({
    "budget_scope_paused", "task_metrics_event", "review_late_result",
    "task_cost_finalized", "skill_exec_finished", "skill_exec_failed",
    "task_cancel_cascade_noop", "task_cancel_cascade_error", "task_model_wait",
})


_TERMINALIZATION_RETRY_FIELD = "_terminalization_retry"
_TERMINALIZATION_RETRY_STATUSES = frozenset({"failed", "cancelled", "interrupted"})
_CANCEL_INTENT_AUTHORITY_HOLD_FIELD = "_cancel_intent_authority_hold"


def _terminalization_retry_spec(task: Any) -> Optional[Dict[str, Any]]:
    """Return the bounded retry contract carried by a non-dispatchable row."""
    if not isinstance(task, dict):
        return None
    raw = task.get(_TERMINALIZATION_RETRY_FIELD)
    if not isinstance(raw, dict):
        return None
    status = str(raw.get("status") or "failed").strip() or "failed"
    return {
        "reason": str(raw.get("reason") or "Worker shutdown terminalization was not durable.")[:2000],
        "status": status if status in _TERMINALIZATION_RETRY_STATUSES else "failed",
        "trigger": str(raw.get("trigger") or "terminalization_retry").strip() or "terminalization_retry",
        "reconcile_delegate_custody": bool(raw.get("reconcile_delegate_custody", True)),
        "stop_source": str(raw.get("stop_source") or ""),
    }


def _terminalization_retry_request(task: Any) -> Optional[Dict[str, Any]]:
    """Return the exact terminalization request, finalizing interrupted custody."""
    spec = _terminalization_retry_spec(task)
    if spec is None:
        return None
    if spec["status"] == "interrupted":
        spec["status"] = "failed"
        spec["reason"] = (
            f"{spec['reason']} Original shutdown status was interrupted; "
            "the retained terminalization custody was finalized as failed."
        )
    return spec


def _retry_claim_identity(task: Any, intent: Any) -> bool:
    """Prove that a marker and claimed intent name the same custody request."""
    if not isinstance(task, dict) or not isinstance(intent, dict):
        return False
    raw = task.get(_TERMINALIZATION_RETRY_FIELD)
    request_id = str(raw.get("claim_request_id") or "") if isinstance(raw, dict) else ""
    owner = str(raw.get("claim_owner") or "") if isinstance(raw, dict) else ""
    if not request_id or owner != "pending_drop":
        return False
    if request_id != str(intent.get("request_id") or ""):
        return False
    try:
        int(raw.get("claim_generation"))
        int(raw.get("claim_pid"))
    except (TypeError, ValueError, OverflowError):
        return False
    return str(intent.get("claim_owner") or "") == owner


def _retry_claim_matches(task: Any, intent: Any) -> bool:
    """Prove that a refused claim is this process's exact marker claim."""
    if not _retry_claim_identity(task, intent):
        return False
    from ouroboros.cancel_intents import claim_is_ours

    raw = task.get(_TERMINALIZATION_RETRY_FIELD)
    try:
        return int(raw.get("claim_generation")) == int(intent.get("generation")) and claim_is_ours(intent)
    except (TypeError, ValueError, OverflowError):
        return False


def _prepare_retry_claim(task: Dict[str, Any], task_id: str) -> Optional[Dict[str, Any]]:
    """Hold or safely recover a pending-drop claim before terminal retry.

    A live claim owned by another process is never touched.  If the marker names
    an older claim whose owner is abandoned, ``claim_intent`` performs the
    atomic generation-fenced takeover; the marker is updated before any later
    failure can retain it.  The returned claim stays held until the terminal
    result and event are durable; ``None`` means custody cannot be proven.
    """
    if not task_id:
        return None
    spec = _terminalization_retry_spec(task)
    if spec is None or not str(spec.get("trigger") or "").startswith("pending_cancel"):
        return {}
    try:
        from ouroboros.cancel_intents import (
            active_intents, claim_intent, claim_is_abandoned,
        )
        intents = active_intents(DRIVE_ROOT, strict=True)
    except Exception:
        log.debug("Pending-drop claim read failed for retry %s", task_id, exc_info=True)
        return None
    intent = intents.get(task_id) if isinstance(intents, dict) else None
    if not isinstance(intent, dict):
        return {}
    if intent.get("state") == "requested":
        try:
            claim = claim_intent(DRIVE_ROOT, task_id, owner="pending_drop") or {}
        except Exception:
            log.warning("Pending-drop claim acquisition failed for retry %s", task_id, exc_info=True)
            return None
        if not claim or claim.get("claim_refused"):
            try:
                current = active_intents(DRIVE_ROOT, strict=True).get(task_id)
            except Exception:
                return None
            return {} if not isinstance(current, dict) else None
        task.update(_attach_retry_claim(task, claim))
        return dict(claim)
    if intent.get("state") != "claimed":
        return None
    claim = intent
    if not _retry_claim_matches(task, intent):
        identity = _retry_claim_identity(task, intent)
        raw_marker = task.get(_TERMINALIZATION_RETRY_FIELD)
        has_claim_metadata = isinstance(raw_marker, dict) and any(
            key in raw_marker
            for key in ("claim_request_id", "claim_owner", "claim_generation", "claim_pid")
        )
        if not identity and has_claim_metadata:
            return None
        try:
            abandoned = bool(claim_is_abandoned(intent))
        except Exception:
            log.debug("Pending-drop claim liveness failed for retry %s", task_id, exc_info=True)
            return None
        if not abandoned:
            return None
        try:
            claim = claim_intent(DRIVE_ROOT, task_id, owner="pending_drop") or {}
        except Exception:
            log.warning("Pending-drop claim takeover failed for retry %s", task_id, exc_info=True)
            return None
        if not claim or claim.get("claim_refused"):
            try:
                current = active_intents(DRIVE_ROOT, strict=True).get(task_id)
            except Exception:
                return None
            return {} if not (isinstance(current, dict) and current.get("state") == "claimed") else None
        task.update(_attach_retry_claim(task, claim))
    return dict(claim)


def _attach_retry_claim(task: Dict[str, Any], claim: Any) -> Dict[str, Any]:
    """Copy a retry row and attach only its current fenced claim metadata."""
    retained = dict(task)
    raw = retained.get(_TERMINALIZATION_RETRY_FIELD)
    if not isinstance(raw, dict) or not isinstance(claim, dict):
        return retained
    request_id = str(claim.get("request_id") or "")
    if not request_id:
        return retained
    marker = dict(raw)
    marker["claim_request_id"] = request_id
    marker["claim_owner"] = str(claim.get("claim_owner") or "pending_drop")
    try:
        marker["claim_generation"] = int(claim.get("generation"))
    except (TypeError, ValueError, OverflowError):
        marker.pop("claim_generation", None)
    try:
        marker["claim_pid"] = int(claim.get("claim_pid"))
    except (TypeError, ValueError, OverflowError):
        marker.pop("claim_pid", None)
    retained[_TERMINALIZATION_RETRY_FIELD] = marker
    return retained


def _attach_retry_event_state(task: Dict[str, Any], event_published: Optional[bool]) -> Dict[str, Any]:
    """Copy a retry row while recording whether its terminal event was sent."""
    retained = dict(task)
    if event_published is None:
        return retained
    raw = retained.get(_TERMINALIZATION_RETRY_FIELD)
    if not isinstance(raw, dict):
        return retained
    marker = dict(raw)
    if event_published or marker.get("event_published"):
        marker["event_published"] = True
    retained[_TERMINALIZATION_RETRY_FIELD] = marker
    return retained


def _make_terminalization_retry_task(
    task: Dict[str, Any], task_id: str, *, reason: str, status: str, trigger: str,
    reconcile_delegate_custody: bool = True, claim: Optional[Dict[str, Any]] = None,
    event_published: Optional[bool] = None, stop_source: str = "",
) -> Dict[str, Any]:
    """Copy a killed task into durable, non-dispatchable terminalization custody."""
    retry = dict(task) if isinstance(task, dict) else {}
    retry["id"] = str(task_id)
    if retry.get("chat_id") is None or retry.get("chat_id") == "":
        # Snapshot restore requires a concrete chat identity; zero is the
        # explicit no-chat route used by headless tasks.
        retry["chat_id"] = 0
    raw_attempt = retry.get("_attempt")
    if raw_attempt is not None:
        try:
            retry["_attempt"] = max(1, int(raw_attempt))
        except (TypeError, ValueError, OverflowError):
            retry.pop("_attempt", None)
    normalized_status = str(status or "failed").strip() or "failed"
    retry_spec = {
        "reason": str(reason or "Worker shutdown terminalization was not durable.")[:2000],
        "status": normalized_status if normalized_status in _TERMINALIZATION_RETRY_STATUSES else "failed",
        "trigger": str(trigger or "terminalization_retry").strip() or "terminalization_retry",
        "reconcile_delegate_custody": bool(reconcile_delegate_custody),
    }
    if event_published:
        retry_spec["event_published"] = True
    if stop_source:
        retry_spec["stop_source"] = str(stop_source)
    retry[_TERMINALIZATION_RETRY_FIELD] = retry_spec
    return _attach_retry_event_state(_attach_retry_claim(retry, claim), event_published)


def _retain_terminalization_retry_task(
    task: Dict[str, Any], task_id: str, *, reason: str, status: str, trigger: str,
    reconcile_delegate_custody: bool = True, claim: Optional[Dict[str, Any]] = None,
    event_published: Optional[bool] = None, stop_source: str = "",
) -> Dict[str, Any]:
    """Return retry custody without replacing an existing stronger marker."""
    if isinstance(task, dict) and isinstance(task.get(_TERMINALIZATION_RETRY_FIELD), dict):
        return _attach_retry_event_state(_attach_retry_claim(task, claim), event_published)
    return _make_terminalization_retry_task(
        task,
        task_id,
        reason=reason,
        status=status,
        trigger=trigger,
        reconcile_delegate_custody=reconcile_delegate_custody,
        claim=claim,
        event_published=event_published,
        stop_source=stop_source,
    )


def _audit_delegate_terminal_custody(
    task_id: str, trigger: str, *, enabled: bool = True,
) -> None:
    """Best-effort delegated-run reconciliation before terminal publication."""
    if not enabled:
        return
    try:
        from ouroboros import delegate_terminal
        from ouroboros.delegate_custody_reconcile import attach_only_gateway

        audit = delegate_terminal.terminal_reconcile_task(  # a kill boundary: attach only, no replay
            DRIVE_ROOT, task_id, trigger=trigger, gateway_factory=attach_only_gateway,
        )
        delegate_terminal.record_terminal_reconciliation(
            DRIVE_ROOT, task_id, audit,
        )
    except Exception:
        log.warning(
            "Terminal delegate reconciliation failed for %s", task_id,
            exc_info=True,
        )


def _terminalization_status_accepted(
    persisted: Any, requested: str, *, allow_interrupted: bool,
) -> bool:
    """Accept only a durable terminal status (or the intentional interrupted marker)."""
    from ouroboros.task_results import STATUS_INTERRUPTED, _TRULY_TERMINAL_STATUSES

    persisted_status = str(persisted or "").strip()
    requested_status = str(requested or "failed").strip() or "failed"
    return persisted_status in _TRULY_TERMINAL_STATUSES or (
        allow_interrupted
        and requested_status == STATUS_INTERRUPTED
        and persisted_status == STATUS_INTERRUPTED
    )


def _settle_terminalization_task(
    task: Dict[str, Any], *, reason: str, status: str, trigger: str,
    reconcile_delegate_custody: bool = True, allow_interrupted: bool = False,
    event_already_published: bool = False, stop_source: str = "",
) -> bool:
    """Write and publish one shutdown outcome, retaining custody on any failure."""
    if trigger == "deadline":
        # An expired queued row (#939) settles off Q on the reaper, which keeps the row.
        from supervisor.queue_timeouts import _queue_pending_deadline

        _queue_pending_deadline(task)
        return False
    task_id = str(task.get("id") or "").strip()
    if not task_id:
        return False
    requested_status = str(status or "failed").strip() or "failed"
    try:
        _audit_delegate_terminal_custody(
            task_id, trigger, enabled=reconcile_delegate_custody,
        )
        persisted = _write_failure_result(  # the call shape without a stop door or a direct turn is unchanged
            task_id, reason=reason, status=requested_status, **({"stop_source": stop_source} if stop_source else {}),
            **({"task": task} if task.get("_is_direct_chat") is True else {}),  # its opening ref, if never placed
        )
    except Exception:
        log.warning(
            "Failed to write failure result for task %s", task_id,
            exc_info=True,
        )
        return False
    if not _terminalization_status_accepted(
        persisted, requested_status, allow_interrupted=allow_interrupted,
    ):
        log.warning(
            "Task %s did not reach an acceptable shutdown status during kill: %r",
            task_id,
            persisted,
        )
        return False
    if event_already_published:
        return True
    try:
        if _emit_task_done_terminal(task, task_id, str(persisted).strip()):
            return True
        log.warning("Failed to emit terminal task_done for %s", task_id)
    except Exception:
        log.warning("Failed to emit terminal task_done for %s", task_id, exc_info=True)
    return False


def _settle_terminalization_retry_task(
    task: Dict[str, Any], claim: Optional[Dict[str, Any]] = None,
) -> bool:
    """Retry a retained marker using its own immutable terminal contract."""
    request = _terminalization_retry_request(task)
    if request is None:
        return False
    if claim and claim.get("request_id"):
        try:
            from ouroboros.cancel_intents import claim_still_owned

            if not claim_still_owned(DRIVE_ROOT, str(task.get("id") or ""), claim):
                return False
        except Exception:
            log.debug("Pending-drop claim ownership check failed", exc_info=True)
            return False
    settled = _settle_terminalization_task(
        task,
        reason=request["reason"],
        status=request["status"],
        trigger=request["trigger"],
        reconcile_delegate_custody=request["reconcile_delegate_custody"],
        allow_interrupted=False,
        stop_source=request["stop_source"],
        event_already_published=bool(
            isinstance(task.get(_TERMINALIZATION_RETRY_FIELD), dict)
            and task[_TERMINALIZATION_RETRY_FIELD].get("event_published")
        ),
    )
    if not settled:
        return False
    if not claim or not claim.get("request_id"):
        return True
    task.update(_attach_retry_event_state(task, True))
    try:
        from ouroboros.cancel_intents import active_intents, release_claim

        if release_claim(
            DRIVE_ROOT, str(task.get("id") or ""), error="terminalization retry completed",
            expected_generation=claim.get("generation"),
            request_id=str(claim.get("request_id") or ""),
            observed_intent=claim,
        ):
            return True
        current = active_intents(DRIVE_ROOT, strict=True).get(str(task.get("id") or ""))
    except Exception:
        log.warning("Pending-drop claim release failed after retry %s", task.get("id"), exc_info=True)
        return False
    return not (isinstance(current, dict) and current.get("state") == "claimed")


def _retry_terminalization_pending() -> Tuple[List[str], List[str]]:
    """Retry retained shutdown rows before any assignment can inspect them."""
    terminalized: List[str] = []
    unresolved: List[str] = []
    retry_state_changed = False
    survivors: List[Dict[str, Any]] = []
    for task in list(PENDING):
        spec = _terminalization_retry_spec(task)
        if spec is None:
            survivors.append(task)
            continue
        if spec["trigger"] == "deadline":  # reaper-owned, settled off Q (#939)
            from supervisor.queue_timeouts import _queue_pending_deadline

            _queue_pending_deadline(task)
            survivors.append(task)
            continue
        raw_marker = task.get(_TERMINALIZATION_RETRY_FIELD) if isinstance(task, dict) else None
        marker_before = dict(raw_marker) if isinstance(raw_marker, dict) else None
        task_id = str(task.get("id") or "").strip() if isinstance(task, dict) else ""
        retry_claim = _prepare_retry_claim(task, task_id)
        if retry_claim is None:
            unresolved.append(task_id or "<missing-task-id>")
            survivors.append(task)
        else:
            if not task_id or not _settle_terminalization_retry_task(task, retry_claim):
                unresolved.append(task_id or "<missing-task-id>")
                survivors.append(task)
            else:
                terminalized.append(task_id)
        current_marker = task.get(_TERMINALIZATION_RETRY_FIELD) if isinstance(task, dict) else None
        if marker_before != (dict(current_marker) if isinstance(current_marker, dict) else None):
            retry_state_changed = True
    PENDING[:] = survivors
    if retry_state_changed and unresolved:
        try:
            from supervisor import queue

            if queue.publish_queue_snapshot(reason="terminalization_retry_state") is not True:  # barrier (LB)
                log.warning("Failed to persist terminalization retry state")
        except Exception:
            log.warning("Failed to persist terminalization retry state", exc_info=True)
    return terminalized, unresolved


def _retry_terminalization_pending_for_assignment(queue: Any) -> None:
    """Settle shutdown custody and persist the changed queue before assignment."""
    terminalized, unresolved = _retry_terminalization_pending()
    if terminalized:
        queue.persist_queue_snapshot(reason="terminalization_retry_settled")
    if unresolved:
        log.error(
            "Shutdown terminalization rows remain deferred; continuing assignment for other tasks: %s",
            ", ".join(unresolved),
        )


def _reconcile_confirmed_dead_review_owner(owner_pid: int) -> None:
    _reconcile_review_owners(DRIVE_ROOT, {owner_pid})


from supervisor.worker_pool_lifecycle import _serialized_worker_lifecycle, provides_pool  # noqa: E402 -- moved span, decorator read at import time below


@_serialized_worker_lifecycle
def spawn_workers(n: int = 0, *, preload_base: str = "") -> None:
    global _CTX, _WORKER_POOL_DISABLED_REASON, BOOT_POOL_STARTED
    global _LAST_SPAWN_TIME
    with _queue_lock:
        if any(map(provides_pool, WORKERS)):  # a Host thread's negative pseudo-slot is no pool (#3149)
            raise RuntimeError(
                "spawn_workers requires an empty pool; stop the current workers "
                "or use respawn_worker for one slot"
            )
    # Never hold the queue's process-local threading.RLock across fork: a child
    # would inherit it owned by a vanished thread.  The dedicated lifecycle lock
    # is not used by worker code and serializes competing full-pool starts/kills.
    _CTX = mp.get_context(_WORKER_START_METHOD)
    event_q = get_event_q()
    events_cursor, spawned_at = events_log_cursor(), time.time()
    from supervisor.update_merge import RESOLVER_POOL, resolver_slot_owed  # a boot's start owes a resolver its slot
    owed = not n and resolver_slot_owed()
    count = n or (RESOLVER_POOL if owed else 1)
    # #2988: the start an assisted update owns tells both children the clean base it expects (the apply flow's
    # ``preload_base``; at a boot, its valid assisted transaction's): each checks it in Git, then warms its code.
    if owed and not preload_base:
        from supervisor.update_candidate import resolver_start_base

        preload_base = resolver_start_base()
    told = {"preload_base": preload_base} if preload_base else {}
    append_jsonl(
        DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {
            "ts": utc_now_iso(),
            "type": "worker_spawn_start",
            "start_method": _WORKER_START_METHOD,
            "count": count,
            "event_queue_generation": event_queue_generation(),
            "event_queue_transport": "manager",
            **told,  # the request; each child's worker_ready says whether it warmed (``preload``) or why not
        },
    )
    from supervisor.worker_process import close_worker_stop_channel, spawn_worker_process

    new_workers: Dict[int, Worker] = {}
    try:
        for i in range(count):
            in_q = _CTX.Queue()
            proc = spawn_worker_process(_CTX, i, in_q, event_q, REPO_DIR, DRIVE_ROOT, **told)
            # Slot 0 is the conversation lane's reserved spare (owner decision 4A), the one worker a boot starts
            # (beside an in-flight assisted update's resolver slot, ``update_merge.RESOLVER_POOL``); project
            # workers grow on demand (``reconcile_worker_capacity``), an explicit count starts the rest now.
            lane = LANE_CONVERSATION if i == 0 else LANE_PROJECT
            # Unassignable until the readiness seam observes this child's worker_ready row.
            new_workers[i] = Worker(wid=i, proc=proc, in_q=in_q, busy_task_id=None, reaping=True, booting=True,
                                    lane=lane, **told)
    except Exception as exc:
        for worker in new_workers.values():
            try:
                worker.proc.terminate()
                worker.proc.join(timeout=2)
            except Exception:
                pass
            finally:
                close_worker_stop_channel(worker.proc)
        from supervisor import conversation_lane

        # The observed physical fact: Presence runs on the disclosed degraded executor, not a retry forever (S9).
        conversation_lane._SPAWN_REFUSED[0] = f"carrier_spawn_refused:{type(exc).__name__}"
        raise
    with _queue_lock:
        if any(map(provides_pool, WORKERS)):
            for worker in new_workers.values():
                try:
                    worker.proc.terminate()
                    worker.proc.join(timeout=2)
                except Exception:
                    pass
                finally:
                    close_worker_stop_channel(worker.proc)
            raise RuntimeError("worker pool appeared during serialized startup")
        WORKERS.update(new_workers)
        _WORKER_POOL_DISABLED_REASON, BOOT_POOL_STARTED = "", True
        _LAST_SPAWN_TIME = time.time()
    from supervisor import conversation_lane

    conversation_lane.arm(WORKERS)  # this generation keeps the lane's spare until a whole-table stop
    _record_worker_processes()
    # Readiness + SHA verification run off-loop so spawn does not block the supervisor loop.
    threading.Thread(target=_verify_worker_sha_after_spawn, args=(dict(new_workers), events_cursor, 1, spawned_at), daemon=True).start()


def _partition_slots_for_stop(lanes: Optional[frozenset], *, startup: bool) -> List[Worker]:
    """Under the lifecycle serializer, then Q (``kill_workers``' order): the slots a stop owns, marked ``reaping``.

    ``lanes`` None owns every slot and ends the generation (no carrier grows behind the stop),
    except at ``startup`` (the boot's old-workers stop, #3149): a live Host thread's negative
    pseudo-slot stays, so its Presence author finishes its own turn and keeps its row.
    """
    doomed = [w for w in WORKERS.values() if (lanes is None or getattr(w, "lane", LANE_PROJECT) in lanes)
              and not (startup and w.wid < 0 and w.proc.is_alive())]
    if lanes is None:
        from supervisor import conversation_lane

        conversation_lane.arm(None)
    for w in doomed:
        # The timeout reaper's ownership mark: assignment, the health check
        # and the crash detector skip the slot while it is torn down.
        w.reaping = True
    return doomed


def _spare_rows_for_stop(lanes: Optional[frozenset], doomed: List[Worker],
                         *, startup: bool = False) -> Dict[str, Dict[str, Any]]:
    """Under the SAME Q hold as the stop's terminalization: the RUNNING rows the stop spares, popped.

    A project fence spares the rows of the slots it does not own and every conversation-lane row,
    the ones awaiting a carrier and the ones admitted while the doomed slots were torn down outside
    Q included: a lane turn is never failed by a project stop. At ``startup`` (#3149), a Presence
    row this Host admitted that still awaits its carrier stays beside any spared Host slot's row.
    """
    from supervisor.conversation_lane import awaiting_presence_row

    spared_ids = {w.busy_task_id for w in WORKERS.values() if w not in doomed and w.busy_task_id}
    lane_spared = lanes is not None and LANE_CONVERSATION not in lanes
    spared_rows = {tid: meta for tid, meta in RUNNING.items()
                   if tid in spared_ids
                   or (lane_spared and isinstance(meta, dict) and meta.get("lane") == LANE_CONVERSATION)
                   or (startup and awaiting_presence_row(meta))}
    for tid in spared_rows:
        RUNNING.pop(tid, None)
    return spared_rows


def _tear_down_slots(doomed: List[Worker]) -> None:
    """Kill, join and close the doomed slots' processes (an inline executor's pseudo-slot: a cooperative stop)."""
    for w in doomed:
        if w.proc.pid:
            # A dead worker's number may be a stranger's by now. Windows gives it to nobody while its handle is
            # held here, and there it still leads to what that worker left.
            if IS_WINDOWS or w.proc.is_alive():
                kill_worker_tree(w.proc.pid)
        elif w.proc.is_alive():
            w.proc.terminate()
    for w in doomed:
        w.proc.join(timeout=3)
    _kill_survivors(doomed)
    from supervisor.worker_process import close_worker_stop_channel
    for w in doomed:
        close_worker_stop_channel(w.proc)


def _confirm_dead_slots(doomed: List[Worker]) -> tuple:
    """Under Q: confirmed dead pids and their exact task slots, plus unconfirmed pids."""
    dead_pids, unconfirmed_pids, dead_workers = set(), [], set()
    for w in doomed:
        try:
            if w.proc.pid and not w.proc.is_alive():
                dead_pids.add(int(w.proc.pid))
                dead_workers.add((w.wid, w.busy_task_id))
                from supervisor.worker_health import retire_confirmed_worker_consumers
                retire_confirmed_worker_consumers(w, RUNNING.get(w.busy_task_id))
            else:
                unconfirmed_pids.append(int(w.proc.pid or 0))
        except Exception:
            unconfirmed_pids.append(int(getattr(w.proc, "pid", 0) or 0))
            log.debug("Cannot confirm worker %s dead", w.wid, exc_info=True)
    return dead_pids, unconfirmed_pids, dead_workers


@_serialized_worker_lifecycle  # one global order, lifecycle before Q: every spawn holds them the same way
def kill_workers(
    force: bool = True,
    *,
    result_reason: str = "Worker process was stopped before this task finished. Task was not completed.",
    terminal_status: str = "",
    archive_service_logs: bool = True,
    disable_reason: str = "",
    preserve_pending: bool = False,
    startup: bool = False,  # the boot's old-workers sweep: a live inline Presence author keeps its slot and row (#3149)
    preserve_running_task_ids: Optional[set[str]] = None,
    reconcile_delegate_custody: bool = True,
    reconcile_review_custody: bool = True,
    hold_never_started: bool = False,
    stop_source: str = "",  # a stop door's typed cause (``_write_failure_result``)
    retain_saved_work: bool = False,  # an application stop: saved work survives it (#1563)
    lanes: Optional[frozenset] = None,  # the slot lanes this stop owns; None = every slot (Panic, update)
) -> bool:
    """Stop the pool's workers and settle the rows they carried.

    ``lanes`` scopes a PROJECT fence (readiness exhaustion) to the project slots:
    conversation carriers and the rows they or an awaited carrier own leave the sweep
    under Q and return at its end, a returned owner turn still queued stays queued, so a
    project-pool fence never terminalises an owner's turn (owner decision 1A).
    A stop without ``lanes`` owns every slot: Panic, Restart and a managed update.
    The boot's old-workers sweep (``startup=True``, #3149) leaves a live Host Presence author its slot and row.
    """
    global _WORKER_POOL_DISABLED_REASON
    from supervisor import conversation_lane, events_budget, queue, restart_retention as retention
    lane_spared = lanes is not None and LANE_CONVERSATION not in lanes  # a project fence: the lane's rows stay
    with _queue_lock:
        if disable_reason:
            previous_disable_reason, _WORKER_POOL_DISABLED_REASON = _WORKER_POOL_DISABLED_REASON, str(disable_reason)
            # Publish the admission fence before slow process-tree teardown so
            # concurrent ingress can refuse without starting project/workspace
            # side effects while workers are being joined.
            try:
                fence_persisted = queue.publish_queue_snapshot(reason="worker_pool_disabling") is not False  # barrier (LB)
            except Exception:
                fence_persisted = False
                log.warning("Failed to persist worker-pool disable fence", exc_info=True)
            if not fence_persisted:
                # No worker or queue mutation happened yet: restore the prior fence (an aborted
                # update reopens an enabled pool; a prior fence keeps its membership frozen).
                _WORKER_POOL_DISABLED_REASON = previous_disable_reason
                log.error("Worker shutdown blocked: disable fence was not durable")
                return False
        doomed = _partition_slots_for_stop(lanes, startup=startup)
    # Kill and join OUTSIDE the queue lock: the lifecycle serializer still
    # excludes pool starts and kills, and ingress/stop doors are not held.
    _tear_down_slots(doomed)
    with events_budget._parking_lock() as revoked:
        # The spared rows are chosen under THIS hold, the one the terminalization below runs under:
        # a lane turn admitted during the teardown is spared with the rest.
        spared_rows = _spare_rows_for_stop(lanes, doomed, startup=startup)
        cleared_running = len(RUNNING)
        dead_pids, unconfirmed_pids, dead_workers = _confirm_dead_slots(doomed)
        for w in doomed:
            if WORKERS.get(w.wid) is w:
                WORKERS.pop(w.wid)
        orphaned_ids, drained_ids, terminalization_retry_ids, preserved_successors, retained_running_ids = [], [], [], [], []
        # Exact pauses retain their queued marker and durable row across stops;
        # restore revalidates the same task instead of cancelling it as interrupted.
        retained_paused_ids: list = []
        cleanup_ok = True
        try:
            done_status = terminal_status or "failed"
            preserve_running = set(preserve_running_task_ids or ())
            sleep_hold_reason = retention.saved_sleep_hold_reason(
                DRIVE_ROOT, owner_restart=hold_never_started or stop_source == "owner_restart")
            retention.park_saved_running_rows(RUNNING, PENDING, preserve_running, DRIVE_ROOT,
                                             sleep_hold_reason=sleep_hold_reason, revoked=revoked)
            retained_running_ids = retention.retain_saved_running(RUNNING, preserve_running, DRIVE_ROOT, pending=PENDING,
                dead_workers=dead_workers) \
                if retain_saved_work else []
            kept_running = preserve_running | set(retained_running_ids)  # neither is interrupted here
            running_task_ids = set(RUNNING) - kept_running
            interrupted_roots = {
                str((meta.get("task") or {}).get("root_task_id") or task_id)
                for task_id, meta in RUNNING.items()
                if isinstance(meta, dict) and task_id not in kept_running
            }

            def _retain_killed_pending(
                task: Dict[str, Any], *, reason: str, status: str, trigger: str,
            ) -> Dict[str, Any]:
                """Keep failed pending settlement in non-dispatchable custody."""
                task_id = str(task.get("id") or "").strip()
                retry = _retain_terminalization_retry_task(
                    task,
                    task_id,
                    reason=reason,
                    status=status,
                    trigger=trigger,
                    reconcile_delegate_custody=reconcile_delegate_custody,
                    stop_source=stop_source,
                )
                terminalization_retry_ids.append(task_id or "<missing-task-id>")
                return retry

            def _settle_existing_retry(task: Dict[str, Any]) -> Optional[bool]:
                """Process a marker without allowing the current kill reason to replace it."""
                if _terminalization_retry_spec(task) is None:
                    return None
                task_id = str(task.get("id") or "").strip()
                retry_claim = _prepare_retry_claim(task, task_id)
                if retry_claim is not None and _settle_terminalization_retry_task(task, retry_claim):
                    return True
                terminalization_retry_ids.append(task_id or "<missing-task-id>")
                return False

            for task_id in list(RUNNING):
                meta = RUNNING.get(task_id) or {}
                task = meta.get("task") if isinstance(meta, dict) and isinstance(meta.get("task"), dict) else {}
                existing_retry = next(
                    (
                        row for row in PENDING
                        if isinstance(row, dict) and str(row.get("id") or "") == str(task_id)
                        and _terminalization_retry_spec(row) is not None
                    ),
                    None,
                )
                if existing_retry is not None:
                    if _settle_existing_retry(existing_retry):
                        PENDING.remove(existing_retry)
                        orphaned_ids.append(str(task_id))
                    RUNNING.pop(str(task_id), None)
                    continue
                if task_id in retained_running_ids:
                    continue
                if task_id in preserve_running:
                    events_budget.fold_consumed_resume(meta, DRIVE_ROOT)
                    successor = dict(task)
                    continuing_wait = isinstance(successor.get("_owner_wait_resume"), dict)
                    successor["_attempt"] = int(meta.get("attempt") or task.get("_attempt") or 1) + (0 if continuing_wait else 1)
                    retention.attach_preserved_successor_source(
                        DRIVE_ROOT, str(task_id), successor, task, successor["_attempt"] - 1)
                    stamp_execution_handoff(successor, meta)  # #939: no fresh explicit time
                    try:
                        from ouroboros.owner_hurry import retry_reset

                        if not continuing_wait:
                            retry_reset(
                                queue._task_drive_for_task(task, str(task_id)),
                                DRIVE_ROOT, str(task_id), reason="planned_restart_requeue",
                            )
                    except Exception:
                        log.debug("Planned-restart retry reset failed for %s", task_id, exc_info=True)
                    PENDING.insert(0, successor)
                    preserved_successors.append(str(task_id))
                    RUNNING.pop(str(task_id), None)
                    continue
                record_execution_close(DRIVE_ROOT, str(task_id), task, meta)  # #939: this attempt ends here
                if _settle_terminalization_task(
                    task,
                    reason=result_reason,
                    status=done_status,
                    trigger="worker_pool_kill",
                    reconcile_delegate_custody=reconcile_delegate_custody,
                    allow_interrupted=True,
                    stop_source=stop_source,
                ):
                    if archive_service_logs:
                        try:
                            from ouroboros.tools.services import archive_task_service_logs

                            archive_task_service_logs(pathlib.Path(DRIVE_ROOT), str(task_id), task)
                        except Exception:
                            log.debug("Failed to archive service logs for task %s", task_id, exc_info=True)
                    orphaned_ids.append(task_id)
                else:
                    # The worker is already dead, but the durable outcome or its
                    # terminal event is not proven. Move the row to a
                    # non-dispatchable retry custody that survives snapshot/boot.
                    retry_task = _retain_terminalization_retry_task(
                        task,
                        str(task_id),
                        reason=result_reason,
                        status=done_status,
                        trigger="worker_pool_kill",
                        reconcile_delegate_custody=reconcile_delegate_custody,
                        stop_source=stop_source,
                    )
                    RUNNING.pop(str(task_id), None)
                    replaced = False
                    for index, row in enumerate(PENDING):
                        if isinstance(row, dict) and str(row.get("id") or "") == str(task_id):
                            merged = dict(row)
                            merged.update(retry_task)
                            PENDING[index] = merged
                            replaced = True
                            break
                    if not replaced:
                        PENDING.append(retry_task)
                    terminalization_retry_ids.append(str(task_id))
            # Every pending row follows the same custody/retention ordering.
            # Only ordinary unretained rows differ between preserve and drain.
            drained = queue.drain_all_pending(persist=False)
            for task in drained:
                tid = str(task.get("id") or "").strip()
                retry_outcome = _settle_existing_retry(task)
                if retry_outcome is not None:
                    if retry_outcome:
                        drained_ids.append(tid)
                    else:
                        PENDING.append(task)
                    continue
                if preserve_pending and tid in preserve_running:
                    PENDING.append(task)
                    continue
                paused = retention.retained_pending(task, sleep_hold_reason=sleep_hold_reason, revoked=revoked)
                # Accepted work never ends with the application (boot decides), nor a returned owner turn with a project
                # fence (1A), except a child whose parent this stop interrupted: invariant 19 settles it as before.
                if paused or ((retain_saved_work or lane_spared and conversation_lane.resumes_on_lane(task))
                              and not retention.child_of_interrupted(task, running_task_ids, interrupted_roots)):
                    retained_paused_ids.extend([tid] if paused else [])
                    PENDING.append(task)
                    continue
                if not preserve_pending and hold_never_started and retention.hold_never_started(
                        task, running_task_ids, interrupted_roots):
                    PENDING.append(task)
                    continue
                if preserve_pending:
                    if not retention.child_of_interrupted(task, running_task_ids, interrupted_roots):
                        PENDING.append(task)
                        continue
                    reason, status, trigger = (
                        "Parent task was interrupted before this child started.",
                        "cancelled", "pending_parent_interrupted")
                else:
                    reason, status, trigger = result_reason, done_status, "pending_pool_kill"
                # True only after pending custody is durably terminal.
                if _settle_terminalization_task(task, reason=reason, status=status, trigger=trigger,
                                                reconcile_delegate_custody=reconcile_delegate_custody,
                                                stop_source=stop_source):
                    drained_ids.append(tid)
                else:
                    # Failed durable settlement keeps non-dispatchable retry
                    # custody, never a lost row or permission to run it again.
                    PENDING.append(_retain_killed_pending(task, reason=reason, status=status, trigger=trigger))
            if (orphaned_ids or drained_ids or terminalization_retry_ids or retained_paused_ids
                    or retained_running_ids or preserved_successors or retention.held_ids(PENDING)):
                append_jsonl(
                    DRIVE_ROOT / "logs" / "supervisor.jsonl",
                    {
                        "ts": utc_now_iso(),
                        "type": "zombie_prevention_cleanup",
                        "orphaned_running": orphaned_ids,
                        "drained_pending": drained_ids,
                        "terminalization_retry": terminalization_retry_ids,
                        **({"preserved_successors": preserved_successors} if preserved_successors else {}),
                        **({"retained_budget_paused": retained_paused_ids} if retained_paused_ids else {}),
                        **({"retained_saved_work": retained_running_ids} if retained_running_ids else {}),
                        **({"held_for_owner_restart": held} if (held := retention.held_ids(PENDING)) else {}),
                    },
                )
        except Exception:
            cleanup_ok = False
            log.warning("Zombie prevention cleanup failed", exc_info=True)
        for terminal_id in orphaned_ids:
            RUNNING.pop(str(terminal_id), None)
        RUNNING.update(spared_rows)  # the spared lanes' rows return before any reader sees the queue
    if reconcile_review_custody:
        _reconcile_review_owners(DRIVE_ROOT, dead_pids)
    try:
        snapshot_ok = retention.publish_pending_parks(queue, stop_source or "kill_workers", final=True) is not False
    except Exception:
        snapshot_ok = False
        log.warning("Failed to persist queue snapshot after worker shutdown", exc_info=True)
    if not snapshot_ok:
        log.error("Worker shutdown completed without a durable final queue snapshot")
    from ouroboros.presence_carrier import settle_ended_turn

    for task_id in (*retained_running_ids, *preserved_successors):  # kept work gets no ``task_done``: the request
        settle_ended_turn(task_id)  # waiting on a correspondent's turn ends here, and its resend reads the queue's custody
    global _LAST_WORKER_EXIT_CENSUS
    _LAST_WORKER_EXIT_CENSUS = {
        "ts": utc_now_iso(),
        "doomed": sorted(int(w.proc.pid or 0) for w in doomed),
        "dead": sorted(dead_pids),
        "unconfirmed": sorted(unconfirmed_pids),
        "cleanup_ok": bool(cleanup_ok),
        "snapshot_ok": bool(snapshot_ok),
    }
    if cleared_running:
        append_jsonl(
            DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "running_cleared_on_kill", "count": cleared_running,
                "force": force,
            },
        )
    return bool(cleanup_ok and snapshot_ok)


_LAST_WORKER_EXIT_CENSUS: Optional[dict] = None


def last_worker_exit_census() -> Optional[dict]:
    """The PID census of the latest ``kill_workers`` in this process, or None before any.

    ``doomed`` are the worker PIDs that round tore down, ``dead`` those whose
    exit the join confirmed, ``unconfirmed`` the rest (still alive after the
    survivor sweep, or unknown). A body adoption arms only on a census whose
    ``unconfirmed`` list is empty: the ``bool`` return of ``kill_workers`` is
    about cleanup and the final snapshot, not about which readers of the
    checkout are gone, and a census is never inferred from that boolean.
    """
    return dict(_LAST_WORKER_EXIT_CENSUS) if _LAST_WORKER_EXIT_CENSUS else None


# The retry custody last published: {task_id: its retry marker}. The assignment pass names the same
# unresolved claims every tick; only a change of these facts is a new publication (cost law).
_PUBLISHED_RETRY_CUSTODY: Dict[str, Any] = {}


def _persist_pending_terminalization_retries(task_ids: List[str]) -> None:
    """Record retained pending-terminal rows and make their custody restart-safe, once per change."""
    if not task_ids:
        _PUBLISHED_RETRY_CUSTODY.clear()
        return
    wanted = {str(tid) for tid in task_ids}
    facts: Dict[str, Any] = {tid: None for tid in wanted}
    for row in PENDING:
        if isinstance(row, dict) and str(row.get("id") or "") in wanted:
            marker = row.get(_TERMINALIZATION_RETRY_FIELD)
            facts[str(row.get("id") or "")] = dict(marker) if isinstance(marker, dict) else marker
    if facts == _PUBLISHED_RETRY_CUSTODY:
        return
    append_jsonl(
        DRIVE_ROOT / "logs" / "supervisor.jsonl",
        {"ts": utc_now_iso(), "type": "pending_terminal_event_retry", "task_ids": task_ids},
    )
    try:
        from supervisor import queue

        if not queue.publish_queue_snapshot(reason="pending_terminal_event_retry"):  # barrier (LB): restart-safe custody
            log.warning("Failed to persist pending terminal-event retry custody")
        else:
            _PUBLISHED_RETRY_CUSTODY.clear()
            _PUBLISHED_RETRY_CUSTODY.update(facts)
    except Exception:
        log.warning(
            "Failed to persist pending terminal-event retry custody",
            exc_info=True,
        )


def _read_pending_cancel_intents(
    active_intents: Any, assignment: Dict[str, bool],
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Read the live cancel projection, preserving authority failure."""
    try:
        current = active_intents(DRIVE_ROOT, strict=True)
    except Exception:
        assignment["safe"] = False
        log.error(
            "Cancel-intent authority became unreadable during pending cleanup; "
            "assignment is blocked",
            exc_info=True,
        )
        return None
    if not isinstance(current, dict):
        assignment["safe"] = False
        log.error(
            "Cancel-intent authority returned a non-object projection; "
            "assignment is blocked",
        )
        return None
    return current


def _settle_cancelled_pending_row(
    task: Dict[str, Any],
    task_id: str,
    marker: Optional[Dict[str, Any]],
    current_intents: Dict[str, Dict[str, Any]],
    *,
    pending_tail: List[Dict[str, Any]],
    survivors: List[Dict[str, Any]],
    dropped: List[str],
    terminalization_retry_ids: List[str],
    assignment: Dict[str, bool],
    active_intents: Any,
    claim_intent: Any,
    release_claim: Any,
    settle_intent: Any,
    intent_outcome_fields: Any,
    write_task_result: Any,
    status_cancelled: str,
) -> bool:
    """Settle one pre-assignment cancellation; return True to abort the pass.

    The caller holds ``_queue_lock`` and owns the ordered pending partition.
    Keeping those containers explicit preserves the existing whole-pass abort
    semantics without giving this leaf a second queue owner.
    """

    def _release_pending_claim(claim: Dict[str, Any], error: str) -> bool:
        """Prove that this drop's claim is no longer live after a failed step."""
        request_id = str(claim.get("request_id") or "")
        if not request_id:
            return True
        try:
            if release_claim is not None and release_claim(
                DRIVE_ROOT, task_id, error=error,
                expected_generation=claim.get("generation"), request_id=request_id, observed_intent=claim,
            ):
                return True
        except Exception:
            log.warning("pending-drop claim release failed for %s", task_id, exc_info=True)
        if active_intents is None:
            return False
        current = _read_pending_cancel_intents(active_intents, assignment)
        if current is None:
            return False
        current = current.get(task_id)
        if not isinstance(current, dict) or current.get("state") != "claimed":
            return True
        # A changed live claim belongs to another custody owner; it is not proof
        # that this drop released its own claim.
        return False

    def _pending_claim_is_ours(claim: Dict[str, Any]) -> bool:
        """Allow publication only while an unresolved claim is still ours."""
        if not claim or not claim.get("request_id") or active_intents is None:
            return False
        from ouroboros.cancel_intents import claim_is_ours

        current = _read_pending_cancel_intents(active_intents, assignment)
        if current is None:
            return False
        current = current.get(task_id)
        try:
            return bool(
                isinstance(current, dict)
                and current.get("state") == "claimed"
                and str(current.get("request_id") or "") == str(claim.get("request_id") or "")
                and int(current.get("generation") or 0) == int(claim.get("generation") or 0)
                and claim_is_ours(current)
                and str(current.get("claim_owner") or "") == "pending_drop"
            )
        except (TypeError, ValueError, OverflowError):
            return False

    def _pending_claim_is_released(claim: Dict[str, Any]) -> bool:
        """Observe that a failed settle already removed the claim."""
        if not claim or not claim.get("request_id") or active_intents is None:
            return not claim or not claim.get("request_id")
        current = _read_pending_cancel_intents(active_intents, assignment)
        if current is None:
            return False
        current = current.get(task_id)
        return not (isinstance(current, dict) and current.get("state") == "claimed")

    # AR2-2 settle-owner unity: claim before writing. A marker may carry the
    # exact claim that this same pending-drop process still owns; recognize
    # that fenced refusal instead of dropping its custody.
    claim: Dict[str, Any] = {}
    if task_id in current_intents:
        if claim_intent is None:
            survivors.append(task)
            return False
        try:
            claim = claim_intent(DRIVE_ROOT, task_id, owner="pending_drop") or {}
        except Exception:
            # A raised claim write/read is not evidence that another custody
            # owner won. Retain this row and stop the pass so a transiently
            # unreadable projection cannot lose queue custody or dispatch it.
            assignment["safe"] = False
            log.error(
                "Pending-drop claim authority is unreadable for %s; "
                "assignment is blocked",
                task_id,
                exc_info=True,
            )
            survivors.append(task)
            survivors.extend(pending_tail)
            return True
        if not isinstance(claim, dict):
            assignment["safe"] = False
            log.error(
                "Pending-drop claim returned a non-object for %s; "
                "assignment is blocked",
                task_id,
            )
            survivors.append(task)
            survivors.extend(pending_tail)
            return True
        if claim.get("claim_refused"):
            if marker is not None and _retry_claim_matches(task, claim):
                pass
            elif marker is not None:
                survivors.append(task)
                return False
            else:
                # A different live custody owner is waiting for the queue lock
                # this pass holds. Keep the row for that owner and abort dispatch.
                assignment["safe"] = False
                survivors.append(task)
                survivors.extend(pending_tail)
                return True
    if task_id in current_intents and not claim:
        # The projection may have changed after the snapshot. Without an owned
        # claim this drop cannot fence its settle, so defer the whole pass.
        assignment["safe"] = False
        log.info(
            "Pending cancellation custody changed during claim for %s; "
            "deferring the assignment pass",
            task_id,
        )
        survivors.append(task)
        survivors.extend(pending_tail)
        return True
    intent = claim or current_intents.get(task_id) or {}
    try:
        cost_fields = reconstruct_task_cost(task_id, fields=True)
    except Exception:
        cost_fields = {
            "cost_accounting_status": "unavailable",
            "cost_final": False,
            # ABI-3: honest name only — nothing emits the retired alias.
            "accounted_upper_bound_usd": None,
        }
    try:
        from supervisor.cancel_publication import queued_address
        stored = write_task_result(
            DRIVE_ROOT, task_id, status_cancelled, _cancel_observed=True,
            strict_existing_dict=True,
            result=("Cancelled before this continuation started." if int(task.get("_attempt") or 1) > 1
                    else "Cancelled before start."), **cost_fields,
            **intent_outcome_fields(intent),
            _field_projector=lambda existing, patch: {**queued_address(task, existing), **patch},
        ) or {}
        stored_status = str(stored.get("status") or "").strip()
        if not stored_status:
            raise ValueError("cancel result writer returned no durable status")
    except Exception:
        log.debug("Failed to finalize cancelled pending task %s", task_id, exc_info=True)
        released = _release_pending_claim(claim, "pending-drop persistence failed")
        if released:
            dropped.append(task_id)
        else:
            survivors.append(_retain_terminalization_retry_task(
                task, task_id,
                reason="Cancelled pending task result is not durable and its claim needs recovery.",
                status=status_cancelled, trigger="pending_cancel_result",
                reconcile_delegate_custody=False, claim=claim,
            ))
            terminalization_retry_ids.append(task_id)
        return False
    intent_present = task_id in current_intents
    # Presence of an active projection is the custody fact; availability of the
    # settle helper cannot turn a live claim into a settled one.
    intent_settled = not intent_present
    claim_released = intent_settled
    if intent_present and settle_intent is not None:
        try:
            # The durable scope is re-read by settle_intent; cascade refusal may
            # auto-release this exact claim and is handled as replayable below.
            settled_row = settle_intent(
                DRIVE_ROOT, task_id,
                outcome=("cancelled" if stored_status == status_cancelled else "already_settled"),
                detail=("dropped before assignment" if stored_status == status_cancelled else stored_status),
                expected_generation=claim.get("generation"),
                request_id=str(claim.get("request_id") or ""),
            )
            intent_settled = settled_row is not None
        except Exception:
            intent_settled = False
            log.debug("Failed to settle cancel intent for pending %s", task_id, exc_info=True)
        if not intent_settled:
            claim_released = _pending_claim_is_released(claim)
    raw_marker = task.get(_TERMINALIZATION_RETRY_FIELD)
    event_already_published = bool(
        isinstance(raw_marker, dict) and raw_marker.get("event_published")
    )
    claim_unresolved = not intent_settled and not claim_released
    event_published = event_already_published
    can_publish = not claim_unresolved or _pending_claim_is_ours(claim)
    if can_publish and not event_already_published:
        try:
            event_published = bool(
                _emit_task_done_terminal(task, task_id, stored_status, cost_fields=cost_fields)
            )
        except Exception:
            event_published = False
            log.warning(
                "Failed to emit terminal task_done for cancelled pending task %s",
                task_id, exc_info=True,
            )
    if claim_unresolved and can_publish:
        claim_released = _release_pending_claim(
            claim, "pending-drop intent settlement failed",
        )
        claim_unresolved = not intent_settled and not claim_released
    if claim_unresolved:
        survivors.append(_retain_terminalization_retry_task(
            task, task_id,
            reason="Cancelled pending task has an unresolved intent claim.",
            status=status_cancelled, trigger="pending_cancel_intent",
            reconcile_delegate_custody=False, claim=claim,
            event_published=event_published,
        ))
        terminalization_retry_ids.append(task_id)
    elif event_published:
        dropped.append(task_id)
    else:
        survivors.append(_retain_terminalization_retry_task(
            task, task_id,
            reason="Cancelled pending task has an unpublished terminal event.",
            status=status_cancelled, trigger="pending_cancel_event",
            reconcile_delegate_custody=False, claim=claim,
            event_published=False,
        ))
        terminalization_retry_ids.append(task_id)
    return False


def _drop_cancelled_pending() -> bool:
    """Remove pending tasks cancelled/finished between scheduling and assignment
    so a cancelled subagent never actually starts. Caller holds _queue_lock.

    A task with an active cancel intent (or a legacy ``cancel_requested`` latch file) is
    never assigned to a worker. One that never ran is settled here as ``cancelled`` with a
    reconstructed cost. One that may have run stays queued (``STOP_OWED``): its Stop first
    saves what it left, which cannot run under the lock, so its custody settles it. ``False``:
    the projection cannot be read authoritatively, and the caller aborts the pass.

    It settles under the SAME rules ``cancel_task_custody`` follows, which takes the
    lock the caller holds: the STORED status decides the outcome, a durable write that
    FAILS leaves the intent active for the watchdog, and the intent's ``requested_by``
    stamps ``parent_decision`` at the OUTCOME, or a parent would keep nagging about a
    child it cancelled itself.
    """
    STOP_OWED.clear()
    if not PENDING:
        return True
    try:
        from ouroboros.task_results import (
            _TRULY_TERMINAL_STATUSES,
            STATUS_CANCEL_REQUESTED,
            STATUS_CANCELLED,
            write_task_result,
        )
        from supervisor.ended_work_helpers import closes_only_parked_row
        from supervisor.restart_retention import conserve_unreadable_pending, never_started
        from supervisor.task_admission import ADMISSION_RECEIPT_HOLD
    except Exception:
        log.error(
            "Pending task-result authority imports are unavailable; assignment is blocked",
            exc_info=True,
        )
        return False
    assignment = {"safe": True}
    try:
        from ouroboros.cancel_intents import (
            active_intents, claim_intent, release_claim, settle_intent,
        )
        # One projection read per pass; only this pass's own settlement moves it again.
        current_intents = active_intents(DRIVE_ROOT, strict=True)
        if not isinstance(current_intents, dict):
            raise TypeError("cancel-intent authority returned a non-object projection")
    except Exception:
        log.error(
            "Cancel-intent authority is unreadable; pending assignment is blocked",
            exc_info=True,
        )
        return False
    try:
        from supervisor.task_lifecycle import _intent_outcome_fields
    except Exception:
        def _intent_outcome_fields(_intent):  # type: ignore[misc]
            return {}


    survivors: List[Dict[str, Any]] = []
    dropped: List[str] = []
    terminalization_retry_ids: List[str] = []
    hold_state_changed = False
    pending_rows = list(PENDING)
    # One status read per pass, never a task body per row per tick (Q held). A row a
    # store failure leaves unknown keeps every branch the unreadable authority takes below.
    from ouroboros.store_hot_facts import statuses

    stored_status = statuses(DRIVE_ROOT, [str(row.get("id") or "") for row in pending_rows
                                          if isinstance(row, dict) and row.get("id")])
    intents_moved = False
    for index, t in enumerate(pending_rows):
        if not assignment["safe"]:
            survivors.extend(pending_rows[index:])
            break
        tid = str(t.get("id") or "") if isinstance(t, dict) else ""
        authority_hold = bool(
            isinstance(t, dict)
            and isinstance(t.get(_CANCEL_INTENT_AUTHORITY_HOLD_FIELD), dict)
        )
        marker = _terminalization_retry_spec(t)
        marker_trigger = str((t.get(_TERMINALIZATION_RETRY_FIELD) or {}).get("trigger") or "") if isinstance(t, dict) else ""
        # Existing shutdown custody owns its outcome.  Only the cancellation
        # markers below may re-enter this drop path to recover an intent claim.
        if marker is not None and not marker_trigger.startswith("pending_cancel"):
            survivors.append(t)
            continue
        answer = stored_status.get(tid) if tid else None
        authority_error = isinstance(answer, Exception)
        status = "" if authority_error else str(answer or "")
        if authority_error:
            if t.get("_project_admission_restore_hold"):
                # Project conservation is independent of result readability;
                # an unknown old dispatch is retained, never replayed or failed.
                survivors.append(t)
                continue
            if authority_hold:
                assignment["safe"] = False
                log.error(
                    "Pending cancel-authority hold remains: task-result authority "
                    "is unreadable for %s",
                    tid or "<missing-task-id>",
                )
                survivors.extend(pending_rows[index:])
                break
            if marker is not None or not tid or t.get(ADMISSION_RECEIPT_HOLD) or conserve_unreadable_pending(t):
                # Saved pauses and accepted Project work keep their same row;
                # each continuation's existing hold remains its authority. An
                # admission held for its receipt stays unknown, never failed here.
                survivors.append(t)
            else:
                survivors.append(_make_terminalization_retry_task(
                    t, tid,
                    reason="Pending task result authority is unreadable; dispatch is blocked.",
                    status="failed", trigger="pending_result_authority",
                    reconcile_delegate_custody=False,
                ))
                terminalization_retry_ids.append(tid)
            continue
        if intents_moved:
            intents_moved = False
            current_intents = _read_pending_cancel_intents(active_intents, assignment)
            if current_intents is None:
                # Keep this row and every row not yet examined.  The caller will
                # abort the assignment pass; no ordinary pending row may cross the
                # dispatch boundary while cancellation authority is unknown.
                survivors.extend(pending_rows[index:])
                break
        if authority_hold:
            if not tid:
                assignment["safe"] = False
                survivors.extend(pending_rows[index:])
                break
            hold_state_changed = True
            if status in _TRULY_TERMINAL_STATUSES:
                dropped.append(tid)
                continue
            # The projection and result are now authoritative.  Remove only the
            # restore-time nonterminal hold; an active intent or legacy latch
            # falls through into the ordinary cancellation-custody path below.
            t = dict(t)
            t.pop(_CANCEL_INTENT_AUTHORITY_HOLD_FIELD, None)
        if marker is not None and not (
            status == STATUS_CANCEL_REQUESTED
            or (current_intents is not None and tid in current_intents)
        ):
            survivors.append(t)
            continue
        if closes_only_parked_row(current_intents.get(tid)) or (
                tid in current_intents and marker is None and not never_started(t)):
            survivors.append(t)  # its settlement saves the row's work off Q (``ended_work_helpers``)
            STOP_OWED.add(tid)
            continue
        if tid and (
            status == STATUS_CANCEL_REQUESTED or tid in current_intents
        ):
            abort_assignment = _settle_cancelled_pending_row(
                t,
                tid,
                marker,
                current_intents,
                pending_tail=pending_rows[index + 1:],
                survivors=survivors,
                dropped=dropped,
                terminalization_retry_ids=terminalization_retry_ids,
                assignment=assignment,
                active_intents=active_intents,
                claim_intent=claim_intent,
                release_claim=release_claim,
                settle_intent=settle_intent,
                intent_outcome_fields=_intent_outcome_fields,
                write_task_result=write_task_result,
                status_cancelled=STATUS_CANCELLED,
            )
            if abort_assignment:
                break
            intents_moved = True
            continue
        if status in _TRULY_TERMINAL_STATUSES and marker is None:
            dropped.append(tid)
            continue
        survivors.append(t)
    PENDING[:] = survivors
    if hold_state_changed:
        try:
            from supervisor import queue

            persisted = queue.publish_queue_snapshot(  # barrier (LB): durable before the row may dispatch
                reason="cancel_intent_authority_hold_resolved",
            )
        except Exception:
            persisted = False
            log.error(
                "Failed to persist resolved cancel-intent authority hold",
                exc_info=True,
            )
        if persisted is not True:
            # A resumed ordinary row must not cross dispatch until removal of
            # its restart-visible hold is durable.  Restore the pre-pass queue;
            # any terminal side effects are monotonic and will be observed on
            # the next pass.
            PENDING[:] = pending_rows
            assignment["safe"] = False
    if dropped:
        append_jsonl(
            DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {"ts": utc_now_iso(), "type": "pending_cancelled_dropped", "task_ids": dropped},
        )
    _persist_pending_terminalization_retries(terminalization_retry_ids)
    return bool(assignment["safe"])


def _normalize_pending_task_depth(task: Dict[str, Any]) -> str:
    """Normalize a pending depth, or return the typed-ingress error."""
    try:
        task["depth"] = parse_task_depth(task.get("depth"), default=0)
    except (TypeError, ValueError) as exc:
        return str(exc)
    return ""


def _terminalize_invalid_pending_depth(task: Dict[str, Any], detail: str) -> bool:
    """Give a bypassed pending row terminal custody before any worker dispatch."""
    task_id = str(task.get("id") or "").strip()
    if not task_id:
        return False
    result_root = pathlib.Path(task.get("budget_drive_root") or DRIVE_ROOT)
    raw_depth = task.get("depth")
    if raw_depth is not None and not isinstance(raw_depth, (str, int, float, bool)):
        raw_depth = repr(raw_depth)[:200]
    try:
        from ouroboros.task_results import STATUS_FAILED, write_task_result

        try:
            cost_fields = reconstruct_task_cost(task_id, fields=True, drive_root=result_root)
        except Exception:
            cost_fields = {
                "cost_accounting_status": "unavailable",
                "cost_final": False,
                # ABI-3: honest name only — nothing emits the retired alias.
                "accounted_upper_bound_usd": None,
            }
        stored = write_task_result(
            result_root,
            task_id,
            STATUS_FAILED,
            strict_existing_dict=True,
            reason_code="invalid_task_depth",
            result=f"Task was not dispatched: {str(detail)[:500]}",
            # Keep the rejected value as evidence, never as an executable depth.
            depth=0,
            raw_task_depth=raw_depth,
            invalid_task_depth=True,
            parent_task_id=task.get("parent_task_id"),
            root_task_id=task.get("root_task_id"),
            delegation_role=task.get("delegation_role"),
            chat_id=task.get("chat_id"),
            metadata=task.get("metadata") if isinstance(task.get("metadata"), dict) else {},
            **cost_fields,
        )
        if str((stored or {}).get("status") or "") != STATUS_FAILED:
            return False
    except Exception:
        log.warning("Failed to terminalize invalid pending task %s", task_id, exc_info=True)
        return False
    # Durable custody is authoritative; notification and diagnostics are
    # best-effort and must not make an already-terminal row look uncommitted.
    _emit_task_done_terminal(
        task, task_id, "failed", reason_code="invalid_task_depth", cost_fields=cost_fields,
    )
    try:
        append_jsonl(
            DRIVE_ROOT / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "pending_invalid_task_depth",
                "task_id": task_id,
                "raw_task_depth": raw_depth,
            },
        )
    except Exception:
        log.debug("Failed to record invalid pending depth for %s", task_id, exc_info=True)
    return True


def _quarantine_invalid_pending_depths() -> tuple[list[str], list[str]]:
    """Settle malformed pending rows before budget or capacity filters run."""
    terminalized: list[str] = []
    unresolved: list[str] = []
    for index in range(len(PENDING) - 1, -1, -1):
        task = PENDING[index]
        if not isinstance(task, dict):
            continue
        if _terminalization_retry_spec(task) is not None:
            # A shutdown custody row has an explicit retry contract; depth
            # quarantine must not rewrite it before its intended outcome lands.
            continue
        detail = _normalize_pending_task_depth(task)
        if not detail:
            continue
        task_id = str(task.get("id") or "").strip()
        if _terminalize_invalid_pending_depth(task, detail):
            PENDING.pop(index)
            if task_id:
                terminalized.append(task_id)
        else:
            unresolved.append(task_id or "<missing-task-id>")
    if terminalized:
        try:
            append_jsonl(
                DRIVE_ROOT / "logs" / "supervisor.jsonl",
                {
                    "ts": utc_now_iso(),
                    "type": "pending_invalid_task_depth_quarantined",
                    "task_ids": terminalized,
                },
            )
        except Exception:
            log.debug("Failed to record invalid pending-depth quarantine", exc_info=True)
    return terminalized, unresolved


def _invalid_depth_deferred(task: dict, deferred_ids: set[str]) -> bool:
    task_id = str(task.get("id") or "").strip()
    return (
        _terminalization_retry_spec(task) is not None
        or (task_id or "<missing-task-id>") in deferred_ids
    )


def _drop_assignable_evolution_tasks(deferred_ids: set[str]) -> list[str]:
    """Remove policy-blocked evolution rows while retaining deferred custody."""
    blocked_ids = []
    kept = []
    for task in PENDING:
        if str(task.get("type") or "") == "evolution" and not _invalid_depth_deferred(task, deferred_ids):
            blocked_ids.append(str(task.get("id") or ""))
        else:
            kept.append(task)
    PENDING[:] = kept
    return blocked_ids


def _assignment_depth_reservation_admits(candidate: dict, running=None) -> bool:
    running = list(RUNNING.values() if running is None else running)
    root_task_id = str(candidate.get("root_task_id") or "")
    parent_id = str(candidate.get("parent_task_id") or "").strip()
    if not root_task_id or not parent_id:
        return False
    parent_running = any(
        str((meta.get("task") if isinstance(meta, dict) else {}).get("id") or "") == parent_id
        and str((meta.get("task") if isinstance(meta, dict) else {}).get("root_task_id") or "") == root_task_id
        and str((meta.get("task") if isinstance(meta, dict) else {}).get("delegation_role") or "") == "subagent"
        for meta in running
    )
    if not parent_running:
        return False
    direct_running_children = sum(
        1 for meta in running
        if isinstance(meta, dict)
        and isinstance(meta.get("task"), dict)
        and str(meta["task"].get("root_task_id") or "") == root_task_id
        and str(meta["task"].get("delegation_role") or "") == "subagent"
        and str(meta["task"].get("parent_task_id") or "").strip() == parent_id
    )
    return direct_running_children < 1


# v7next F1 (D08): moved spans live in their owner leaves; re-exported here
# so this facade stays the single import surface for callers and tests.
from supervisor.worker_assignment import (  # noqa: E402, F401 -- intentional public re-exports
    _cancel_unauthorized_evolution,
    _evolution_assignment_error,
    assign_tasks,
)
from supervisor.worker_chat_lane import (  # noqa: E402, F401 -- intentional public re-exports
    _broadcast_task_named,
    auto_resume_after_restart,
    handle_chat_direct,
    handle_wake_direct,
)
from supervisor.worker_health import (  # noqa: E402, F401 -- intentional public re-exports
    _emit_task_done_terminal,
    _ensure_workers_healthy_locked,
    ensure_workers_healthy,
    terminal_task_metadata,
)
from supervisor.worker_pool_lifecycle import (  # noqa: E402, F401 -- intentional public re-exports
    _WORKER_LIFECYCLE_LOCK,
    _worker_pool_execution_state,
    disable_exhausted_worker_pool,
    _first_worker_event_since,
    _kill_survivors,
    _record_worker_processes,
    _serialized_worker_lifecycle,
    _verify_worker_sha_after_spawn,
    _write_failure_result,
    events_log_cursor,
    kill_worker_tree,
    kill_workers_for_update,
    respawn_worker,
)
from supervisor.worker_process import (  # noqa: E402, F401 -- intentional public re-exports
    WORKER_LOG_SINK_SUPPRESSED_TYPES,
    _bind_worker_repo_root,
    _current_custody_session_id,
    _log_worker_crash,
    _prepare_worker_task_runtime,
    worker_main,
)
from supervisor.worker_promotion import (  # noqa: E402, F401 -- intentional public re-exports
    _admit_promoted_workspace,
    _canonical_promoted_repair_constraint,
    _origin_from_mapping,
    _origin_from_task_record,
    _promote_duplicate_reason,
    _report_binding_failure,
    ensure_project_scope,
    promote_chat_to_task,
)
