"""What a gated Windows pool worker leaves to its server (#5361).

A gated worker runs inside its own strict kill-on-close Job (``platform_process_target.WorkerJob``), so all it starts
ends with it. What must outlive it its server starts, asked over the worker's private pipe (a multiprocessing ``Pipe``
its spawn duplicates, never inherited; the emergency stop socket stays separate) in typed JSON, never a pickle:

- ``kept_start``: a start of the two kept local service producers (``tools/services.py``, ``workspace_executor``),
  born in the server's kept-services Job and its own (``platform_process_target.kept_popen``) and ledgered where
  its producer registers it; the worker adopts it through a handle that waits and reads its exit, never ends it
  (``_ServerChild``);
- ``kept_stop_own`` / ``kept_stop``: one launch's stop by its own Job, leader gone or not, its peers untouched, with
  the authority the worker's own call has (``launch_custody.stop_kept_service``); an accepted own reply keeps its
  proof in the consumer and releases the server's loan;
- ``kept_observe``: read live/settled/unknown for addressed, already custody-owned launch ids of this installation;
- ``engine`` / ``tunnel``: the owned Claudexor engine's cold start, or a saved remote engine's tunnel by its name while
  that row still names the binding the worker read, by the server's own manager; no command or parameter of either
  comes from the worker. Both requests carry their caller's monotonic deadline (one host, one clock); after
  expiry no new send or birth is admitted and an in-flight answer cannot report success.

Each request names the worker's task and physical handoff (``phase_generation``). The server answers only the process
that assignment names, admitted before any preparation and re-checked at each birth under Pause's launch lock with a
Stop that governs the task, its deadlines, Panic and an Update's writer gate; an engine or tunnel birth re-checks
without waiting there, since its manager may hold a lock over it. A start proven unborn or in the server's custody
discharges the worker's exact durable receipt; a lost answer never does. Nothing here logs a command or an
environment. The handles crossing the pipe are ``platform_process_target``'s (``log_handle`` to ``close_handle``).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
import uuid
from time import time as _wall_time
from typing import Any

log = logging.getLogger(__name__)

ATTACH_ONLY_ENV = "OUROBOROS_ENGINE_ATTACH_ONLY"  # a gated worker's child attaches to an engine, never starts one
_REPLY_SEC = 120.0  # a kept start's answer: its admission, birth and ledger row
_ENGINE_SEC = 300.0  # the longest engine start a worker can ask its server to wait for
_STOP_SEC = 30.0
_FENCE_SEC = 30.0
_OBSERVE_SEC = 1.0  # Runtime's passive read and a consumed stop proof's optional acknowledgement
_OBSERVE_LIMIT = 1024  # the maximum ids in one passive exchange; omitted ids remain unknown
_MAX_BYTES = 1 << 20
_ASSIGNMENT = ["", ""]  # worker: its task id and physical handoff (``note_assignment``)
_EVENT_IDENTITY = ""  # only a Host-admitted Presence seed can acquire a successor
_STARTS = frozenset({"kept_start", "engine", "tunnel"})
_EXCHANGE = threading.Lock()  # worker: one request and its answer at a time on its pipe
_INFLIGHT = threading.Condition()  # server: accepted kept starts not answered yet (``fence_kept_starts``)
_COUNT = [0]


# --- the worker's side ---------------------------------------------------------------------------------------------

def worker_entry(target: Any, stop_socket: Any, starts: Any, args: tuple, options: dict) -> None:
    """A gated worker's first step (``supervisor.worker_process.spawn_worker_process``): it runs nothing until its
    parent names this process inside its own Job, then keeps ``starts``, its pipe to that server."""
    from ouroboros.platform_process_target import enter_worker_job

    stop_socket.settimeout(5)
    with stop_socket.makefile("rb", buffering=4) as gate:
        if gate.read(4) != os.getpid().to_bytes(4, "little"):
            raise RuntimeError("Worker did not enter its own Windows Job")
    stop_socket.settimeout(None)
    enter_worker_job(starts)
    target(*args, **options)


def note_assignment(task: dict) -> None:
    """The task this worker now runs and its physical handoff: what each request names and its server checks."""
    global _EVENT_IDENTITY

    _ASSIGNMENT[:] = [str(task.get("id") or ""), str(task.get("_phase_generation") or "")]
    _EVENT_IDENTITY = ((task.get("metadata") or {}).get("presence_event_identity") or ""
                       if task.get("_presence_run") else "")


def engine_attach_only() -> bool:
    """A child a gated worker started (vision): it attaches to an engine, never starts one inside that worker's Job."""
    return os.environ.get(ATTACH_ONLY_ENV) == "1"


def server_starts() -> bool:
    """A gated Windows worker or a child it started: all it starts ends with that worker's Job, so what outlives it
    (the owned engine, a remote engine's tunnel) is its server's to start."""
    from ouroboros.platform_process_target import inside_worker_job

    return inside_worker_job() or engine_attach_only()


def _unborn(message: str) -> OSError:
    exc = OSError(message)
    exc.process_not_started = True
    return exc


def _ask(op: str, seconds: float, /, *, check: Any = None, **fields: Any) -> dict:
    """One request to this worker's server and its answer within ``seconds``; ``fields`` are the request's own (a
    stop's ``timeout`` among them), never its binding. One refused before its send began raises ``_unborn``;
    once its send began, a failed send or a lost or late answer is unknown (RuntimeError), never a refusal, and
    nothing is sent again. A caller's control can stop this wait without settling the server's start."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.platform_process_target import worker_channel
    from ouroboros.tool_custody import invocation_binding

    deadline, (task_id, generation) = time.monotonic() + seconds, _ASSIGNMENT
    if op in ("engine", "tunnel") and (caller := fields.get("deadline")) is not None:
        deadline = min(deadline, caller)
    caller_id, owner = invocation_binding().get("task_id"), None
    if _EVENT_IDENTITY and (owner := current_model_wait()) is not None:
        if (owner.closed or (owner.task.get("metadata") or {}).get("presence_event_identity") != _EVENT_IDENTITY
                or caller_id not in (None, owner.task_id)):
            raise _unborn("the asking operation's task no longer holds this worker")
        caller_id = owner.task_id
    elif caller_id not in (None, task_id):  # an earlier task's late operation
        raise _unborn("the asking operation's task no longer holds this worker")
    channel = worker_channel()
    if channel is None:
        raise _unborn("this worker's start channel to its server is unavailable")
    while True:
        if check is not None:
            check()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _unborn("this worker's start channel to its server is unavailable")
        if _EXCHANGE.acquire(timeout=min(1.0, remaining) if check is not None else remaining):
            break
        if check is None:
            raise _unborn("this worker's start channel to its server is unavailable")
    try:
        if time.monotonic() >= deadline:
            raise _unborn("its request expired waiting for the start channel")
        rid = uuid.uuid4().hex
        try:
            if caller_id and caller_id != task_id:
                fields["author_task_id"] = caller_id  # a candidate to verify, never an authority
            if op in _STARTS:
                fields["channel_deadline"] = deadline  # bounds admission, not the manager's attach steps
            payload = json.dumps({**fields, "op": op, "rid": rid, "task_id": task_id,
                                  "generation": generation}).encode()
            if len(payload) > _MAX_BYTES:
                raise ValueError("request too large")
            if channel.closed or not channel.writable:
                raise ValueError("its channel is closed")
        except (TypeError, ValueError) as exc:
            raise _unborn(f"its request was not sent ({type(exc).__name__})") from None
        if check is not None:
            check()
        if _ASSIGNMENT != [task_id, generation] or (owner is not None and owner.closed):
            raise _unborn("the asking operation's task no longer holds this worker")
        if time.monotonic() >= deadline:
            raise _unborn("its request expired before sending")
        try:
            channel.send_bytes(payload)
        except Exception as exc:  # part of it may have left: its server may act on it
            raise RuntimeError(f"its request's send failed ({type(exc).__name__}); outcome unknown") from None
        while (wait := deadline - time.monotonic()) > 0:
            if check is not None:
                check()
                if (wait := deadline - time.monotonic()) <= 0:
                    break
            try:
                if not channel.poll(min(1.0, wait)):
                    continue
                if time.monotonic() >= deadline:
                    break  # do not enter a fresh receive; a later exchange can discard this reply
                reply = json.loads(channel.recv_bytes(_MAX_BYTES))
            except Exception as exc:
                raise RuntimeError(f"its server's answer was lost ({type(exc).__name__}); outcome unknown") from None
            if time.monotonic() < deadline and isinstance(reply, dict) and reply.get("rid") == rid:
                return reply
            _drop_handle(reply)  # an answer to an earlier request its caller no longer waits for
        raise RuntimeError("its server did not answer in time; outcome unknown")
    finally:
        _EXCHANGE.release()


def _drop_handle(reply: Any) -> None:
    """Close the waiting handle an answer nobody adopts brought into this process."""
    from ouroboros.platform_process_target import close_handle

    if isinstance(reply, dict) and type(reply.get("handle")) is int:
        close_handle(reply["handle"])


def _pause(reply: dict) -> None:
    """Its server's Pause at the start's gate: the typed refusal the same start raises outside a worker."""
    from ouroboros.owner_pause import OwnerPauseRefused

    if reply.get("pause"):
        raise OwnerPauseRefused(str(reply["pause"]), held=bool(reply.get("held")))


def server_popen(purpose: str, scope_marker: str, receipt: Any):
    """A gated worker's kept service start (``launch_custody.worker_job_popen``): its server starts and ledgers it
    outside this worker's Job. Only what the two producers pass crosses: argv, cwd, environment and its open log.
    ``receipt``: the start's durable duty (``tool_custody.external_handoff``), which the server discharges on proof."""
    def popen(cmd, *, cwd=None, env=None, stdout=None, stderr=None, stdin=None, creationflags=0, **rest):
        from ouroboros.platform_process_target import log_handle

        if (rest or not isinstance(cmd, list) or not cmd or not all(isinstance(part, str) for part in cmd)
                or not isinstance(cwd, str) or not isinstance(env, dict) or not hasattr(stdout, "fileno")
                or stderr != subprocess.STDOUT or stdin != subprocess.DEVNULL):
            raise _unborn("a kept service start its server does not take")
        try:
            log = log_handle(stdout.fileno())
        except (OSError, ValueError) as exc:
            raise _unborn(f"its log could not be named to its server ({type(exc).__name__})") from None
        reply = _ask("kept_start", _REPLY_SEC, purpose=purpose, marker=scope_marker, argv=cmd, cwd=cwd, env=env,
                     receipt=list(getattr(receipt, "receipt", ()) or ()), **log)
        if reply.get("ok"):
            return _ServerChild(cmd, reply)
        _pause(reply)  # its receipt already discharged there
        if reply.get("unborn", True):
            raise _unborn(f"its server did not start it: {reply.get('error') or 'refused'}")
        raise RuntimeError(f"its server's start failed ({reply.get('error') or 'unknown'}); outcome unknown")

    popen.gates_itself = True  # ``spawn_supervised`` admits it first, never holding Pause's lock over this answer
    return popen


class _ServerChild(subprocess.Popen):
    """A kept service its server started and holds: this worker waits on it and reads its exit through a limited
    handle. Ending it is its server's (``stop_launch``), so no stop here terminates or signals it by its PID."""

    def __init__(self, cmd: list, reply: dict) -> None:  # never Popen.__init__: no process is created here
        self.args, self.pid, self.returncode = cmd, int(reply["pid"]), None
        self._handle = subprocess.Handle(reply["handle"])
        self.stdin = self.stdout = self.stderr = self.encoding = self.errors = None
        self.text_mode, self._sigint_wait_secs, self._communication_started = False, 0.25, False
        self._child_created = self._closed_child_pipe_fds = True
        self._ouroboros_custody, self._ouroboros_launch = reply["custody"], str(reply["launch"])
        self._ouroboros_containment_attempted = self._ouroboros_launch_stop = True
        self._ouroboros_stop_socket = "server"  # a stop request answers here, without IPC (Panic's own path)
        self._launch_ended = False

    def _ouroboros_stop_request(self) -> dict:
        return {"pid": self.pid, "requested": False, "scope": "server_job",
                "error": "its server holds it; Panic and its stop end its kept-services Job there"}

    def stop_launch(self, timeout: float = 10.0) -> bool:
        """Its server ends this launch's own Job, leader gone or not: True only on that proof."""
        if self._launch_ended:
            return True
        try:
            reply = _ask("kept_stop_own", timeout + 5.0, launch=self._ouroboros_launch, timeout=timeout)
        except Exception:
            return False
        if reply.get("ended") is not True:
            return False
        self._launch_ended = True  # a late/lost answer never releases the server's copy
        try:
            _ask("kept_stop_own", _OBSERVE_SEC, launch=self._ouroboros_launch, acknowledged=True)
        except Exception:
            pass  # the server releases its copy when this task leaves the queue or the lending worker exits
        return True


def ensure_server_engine(wait: float, attach: Any = None) -> float:
    """The owned engine's cold start in a gated worker by its server's manager, which outlives this worker's Job (no
    command or parameter from here); a child of that worker only attaches. Its server waits at most ``wait`` for the
    engine (zero: readiness only, not a deadline), never past the attaching caller's own deadline (``attach.deadline``),
    which crosses as that monotonic instant. Waits are budgeted to that instant; a synchronous pipe operation
    already in flight may still return late. The join's probe floor still ends at the caller's deadline. Unsent,
    the start is ``daemon_start_cancelled``; a lost or late answer is ``daemon_startup_unknown``, never replayed."""
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC, ClaudexorUnavailable
    from ouroboros.model_wait import ModelWaitInterrupted

    if engine_attach_only():
        raise ClaudexorUnavailable("attach_only_engine", "a gated worker's child attaches to the engine its parent "
                                   "ensured; it never starts one")
    started, caller = time.monotonic(), getattr(attach, "deadline", None)
    wait = min(_ENGINE_SEC, max(0.0, float(wait)))
    seconds = wait + _REPLY_SEC if caller is None else min(wait + _REPLY_SEC, caller - started)
    if seconds <= 0:
        raise ClaudexorUnavailable("daemon_start_cancelled", "its caller's allowance ended before the engine's start "
                                   "was asked of its server; nothing was started", status_code=503)
    wait = min(wait, seconds)
    try:
        reply = _ask("engine", seconds, wait=wait, deadline=caller, check=getattr(attach, "control", None))
    except ModelWaitInterrupted:
        raise
    except Exception as exc:
        if getattr(exc, "process_not_started", None) is True:  # never sent: its server starts nothing for it
            raise ClaudexorUnavailable("daemon_start_cancelled", f"the engine's start was not asked of its server "
                                       f"({exc}); nothing was started", status_code=503) from None
        raise ClaudexorUnavailable("daemon_startup_unknown", f"the server's engine start gave no answer in time "
                                   f"({type(exc).__name__}): it may run, and this call does not ask again",
                                   status_code=503) from None
    _pause(reply)
    if not reply.get("ok"):
        raise _start_problem(reply, "daemon_spawn_failed", "the server did not start the engine", 503)
    return max(SHORT_POLL_TIMEOUT_SEC, started + wait - time.monotonic())


def ensure_server_tunnel(name: str, new_work: bool, binding: tuple, *, deadline: float | None = None,
                         control: Any = None) -> None:
    """A saved remote engine's tunnel, opened by this worker's server by its name, and only while that row still
    names ``binding`` (its ``ssh_host`` and ``engine_home`` as this worker read them): no other."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.model_wait import ModelWaitInterrupted

    try:
        reply = _ask("tunnel", _ENGINE_SEC, name=name, new_work=bool(new_work), binding=list(binding),
                     deadline=deadline, check=control)
    except ModelWaitInterrupted:
        raise
    except Exception as exc:
        detail = (f"its server was not asked to open it ({exc}); nothing was started"
                  if getattr(exc, "process_not_started", None) is True else
                  f"its server gave no answer ({type(exc).__name__}); outcome unknown, no second request was sent")
        raise ClaudexorUnavailable("remote_engine_offline", f"the server's tunnel to {name}: {detail}") from None
    _pause(reply)
    if not reply.get("ok"):
        raise _start_problem(reply, "remote_engine_offline", f"the server did not open the tunnel to {name}")


def _start_problem(reply: dict, fallback: str, detail: str, status: int = 0) -> Exception:
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    return ClaudexorUnavailable(str(reply.get("code") or fallback), str(reply.get("error") or detail),
                                status_code=int(reply.get("status") or 0) if reply.get("code") else status,
                                observation_timeout=reply.get("observation_timeout") is True,
                                observation_reason=str(reply.get("observation_reason") or ""))


def server_kept_stop(launch_id: str, reason: str, timeout_sec: float) -> dict:
    """``launch_custody.stop_kept_service`` from a gated worker: the server holding the launch stops it with this
    task's authority. Its receipt, or the outcome and detail of none."""
    try:
        reply = _ask("kept_stop", min(float(timeout_sec), _STOP_SEC) + _REPLY_SEC, launch=launch_id, reason=reason,
                     timeout=float(timeout_sec))
    except Exception as exc:
        if getattr(exc, "process_not_started", False):
            return {"outcome": "refused", "detail": "its server did not receive the request; nothing was signalled"}
        return {"outcome": "unknown", "detail": "its server gave no answer; the stop may have run"}
    if isinstance(reply.get("receipt"), dict):
        return reply["receipt"]
    if reply.get("unborn", True) is False:  # its stop raised while it ran
        return {"outcome": "unknown", "detail": f"its server's stop failed ({reply.get('error')}); it may have run"}
    return {"outcome": "refused", "detail": f"its server refused it ({reply.get('error') or 'refused'}); "
                                            "nothing was signalled"}


def server_kept_observation(launches: set[str]) -> dict[str, str]:
    """One passive batch. No status is returned for ids omitted or refused, or on a broken/late reply."""
    if not launches:
        return {}
    requested = sorted(launches)[:_OBSERVE_LIMIT]
    try:
        reply = _ask("kept_observe", _OBSERVE_SEC, launches=requested)
    except Exception:
        return {}
    states = reply.get("launches")
    if not reply.get("ok") or not isinstance(states, dict):
        return {}
    return {launch: state for launch in requested if (state := states.get(launch)) in ("settled", "live", "unknown")}


# --- the server's side ---------------------------------------------------------------------------------------------

def serve(proc: Any, conn: Any) -> None:
    """Answer one gated worker's private pipe on a daemon thread until that worker exits or the pipe breaks."""
    try:
        threading.Thread(target=_serve, args=(proc, conn), name=f"worker-starts-{proc.pid}", daemon=True).start()
    except BaseException:
        conn.close()
        raise


def _serve(proc: Any, conn: Any) -> None:
    seen: set = set()
    try:
        while proc.exitcode is None:
            if not conn.poll(5.0):
                continue
            reply = _answer(proc, conn.recv_bytes(_MAX_BYTES), seen)
            try:
                conn.send_bytes(json.dumps(reply).encode())
            except (OSError, ValueError):
                _withdraw(proc, reply)
                raise
    except (OSError, EOFError, ValueError):
        pass  # the worker exited, closed or broke its pipe: nothing more is owed to it
    except Exception as exc:
        log.warning("A worker's start channel ended: %s", type(exc).__name__)
    finally:
        conn.close()


def _answer(proc: Any, raw: bytes, seen: set) -> dict:
    try:
        request = json.loads(raw)
        rid, op = str(request["rid"]), str(request["op"])
    except Exception:
        return {"ok": False, "unborn": True, "error": "malformed request"}
    reply = {"rid": rid, "ok": False, "unborn": True}
    if op != "kept_observe":  # read-only; no dedup history owed per context build
        if rid in seen:
            return {**reply, "error": "replayed request"}
        seen.add(rid)
    generation = str(request.get("generation") or "")
    if (row := _assigned(proc, str(request.get("task_id") or ""), generation)) is None or _closed():
        return {**reply, "error": "not this worker's current assignment" if row is None else "starts are closed"}
    if (handler := _OPS.get(op)) is None:
        return {**reply, "error": "unknown request"}
    try:
        seed = row["task"]
        author_id = request.get("author_task_id", seed["id"])
        channel_deadline = request.get("channel_deadline") if op in _STARTS else None
        if channel_deadline is not None and not (
                type(channel_deadline) in (int, float) and 0 < channel_deadline < float("inf")):
            return {**reply, "error": "its start channel deadline is unreadable"}
        source = _source(proc, seed, generation, author_id=author_id, channel_deadline=channel_deadline)
        if not source.assigned():
            return {**reply, "error": "not this worker's current Presence attempt"}
        return {**reply, **handler(proc, source, request)}
    except Exception as exc:
        from ouroboros.owner_pause import OwnerPauseRefused

        if isinstance(exc, OwnerPauseRefused):  # this step was refused; it proves nothing about any earlier preparation
            return {**reply, "pause": str(exc.args[0] if exc.args else "owner_pause"), "held": exc.held}
        log.warning("A worker's %s request failed: %s", op, type(exc).__name__)
        return {**reply, "unborn": getattr(exc, "process_not_started", None) is True, "error": type(exc).__name__}


def _assigned(proc: Any, task_id: str, generation: str) -> dict | None:
    """The row this exact live worker process runs at this physical handoff, read under the queue lock (memory
    only). A slot a Stop, timeout, pool stop or retirement owns (``reaping``, ``stop_claimed``, ``retiring``) or an
    exited process runs nothing more, whatever its row still names."""
    from supervisor import workers as pool

    if not task_id or not generation or _exited(proc):
        return None
    with pool._queue_lock:
        row = pool.RUNNING.get(task_id)
        slot = pool.WORKERS.get(row.get("worker_id")) if isinstance(row, dict) else None
        if (slot is None or slot.proc is not proc or slot.busy_task_id != task_id
                or any(getattr(slot, flag, False) for flag in ("reaping", "stop_claimed", "retiring"))
                or str(row.get("phase_generation") or "") != generation or not isinstance(row.get("task"), dict)):
            return None
        return {**row, "task": dict(row["task"]), "worker_birth": getattr(slot, "kernel_birth", "")}


def _presence_author(proc: Any, row: dict, author_id: Any) -> bool:
    """Read existing Presence retry authority off Q. Sender, seed and handoff were authenticated first; a differing id
    must be the same event's currently RUNNING certified successor, with this exact worker's controller."""
    from datetime import datetime, timezone
    from pathlib import Path

    from ouroboros.presence_runner import _retry_reset, _retry_target, _stored_turn, presence_turn_task_id
    from ouroboros.process_identity import process_kernel_birth, same_birth
    from ouroboros.store import StoreError, acquisition_budget

    seed = row["task"]
    if not (seed.get("_presence_run") and seed.get("drive_root") and row.get("lane") == "conversation"
            and isinstance(author_id, str) and author_id.startswith("presence-")):
        return False
    metadata = seed.get("metadata") or {}
    identity, place = metadata.get("presence_event_identity"), metadata.get("presence") or {}
    first = seed["id"]
    if not identity or first != presence_turn_task_id(place.get("binding_id"), metadata.get("client_message_id")):
        return False
    root, current = Path(seed["drive_root"]), {}

    def read(task_id):
        nonlocal current
        current = _stored_turn(root, task_id, identity)
        if current.get("presence_retry_next"):
            reset = _retry_reset(current, task_id, identity)
            if reset is None or reset > datetime.now(timezone.utc):
                raise ValueError("unproven Presence retry link")
        return current

    try:
        with acquisition_budget(0):
            target = _retry_target(root, first, identity, read=read)
    except (OSError, ValueError, StoreError):
        return False  # a missing or unreadable link authorizes nothing
    if author_id == first:
        return target == first and current.get("status", "running") == "running"
    owner = current.get("execution_owner") or {}
    controller = owner.get("controller") or {}
    return (target == author_id and current.get("status") == "running" and current.get("source") == "presence"
            and (current.get("metadata") or {}).get("presence_event_identity") == identity
            and owner.get("kind") == "presence" and owner.get("task_id") == author_id
            and owner.get("lane") == "conversation" and owner.get("executor") == "worker"
            and owner.get("data_root") == str(root.resolve())
            and controller.get("pid") == proc.pid
            and same_birth(row["worker_birth"] or process_kernel_birth(proc.pid), controller.get("kernel_birth")) is True)


def _exited(proc: Any) -> bool:
    """Read outside the queue lock: its Process's exit code, or a closed Process object."""
    try:
        return proc.exitcode is not None
    except ValueError:
        return True


def _kept_consumer_needed(proc: Any, task_id: str, seed_id: str = "") -> bool:
    """Proof retention only. The lending worker can still hold the named service while its task is paused.
    It can use the proof only on a newly verified assignment; a queued task cannot send a Stop."""
    from supervisor import workers as pool

    if _exited(proc):
        return False
    with pool._queue_lock:  # parking and dispatch move the exact id between these states under the same lock
        return (task_id in pool.RUNNING or any(row.get("id") == task_id for row in pool.PENDING)
                or bool(seed_id and seed_id != task_id and any(
                    slot.proc is proc and slot.busy_task_id == seed_id for slot in pool.WORKERS.values())))


def _closed() -> bool:
    from ouroboros.server_control import panic_termination_requested

    return bool(panic_termination_requested())


def _source(proc: Any, task: dict, generation: str, *, author_id: str | None = None,
            channel_deadline: float | None = None) -> Any:
    """The task's coordinates as its worker's context reads them, from this server's own RUNNING row: its Pause and
    launch root, and ``drive_root``, the drive it runs in (``run_worker_task``). ``check_active`` observes
    controls between attach steps; the manager owns the caller's attach timeout and its outcome. ``admit`` rechecks
    both deadlines at birth under Pause's lock, this assignment, Panic, an Update's writer gate
    (``repo_writer_task_allowed``), a Stop that governs the task and its calendar deadlines (``_ended``).
    Forwarded connections also check this server's prepared manual Restart.
    ``admission_wait``: whether that lock may be waited for (``_started``)."""
    import pathlib
    from functools import partial
    from types import SimpleNamespace

    from ouroboros.delegate_recovery import owner_restart_in_progress
    from ouroboros.owner_pause import OwnerPauseRefused, member_fence
    from ouroboros.store import acquisition_budget
    from ouroboros.usage_origin import payer_root
    from supervisor import workers as pool

    seed_id, drive = str(task.get("id") or ""), pathlib.Path(str(task.get("drive_root") or pool.DRIVE_ROOT))
    task_id = seed_id if author_id is None else author_id
    metadata = dict(task["metadata"]) if isinstance(task.get("metadata"), dict) else {}
    metadata.update({key: task[key] for key in ("parent_task_id", "root_task_id", "drive_root", "budget_drive_root")
                     if task.get(key)})

    retry = task_id != seed_id
    if retry:  # the verified successor is a root of its own; it inherits no grant over the seed or a third task
        metadata["root_task_id"] = task_id
    author = {**task, "id": task_id, "root_task_id": task_id, "metadata": metadata} if retry else task
    seed_pause = SimpleNamespace(task_id=seed_id, root_task_id=seed_id, budget_drive_root=payer_root(task, pool.DRIVE_ROOT),
                                 task_lifecycle_bound=True)

    def assigned() -> bool:
        row = _assigned(proc, seed_id, generation)
        if row is None or _closed():
            return False
        return (not (retry or row["task"].get("_presence_run")) or _presence_author(proc, row, task_id)) and not _closed()

    def active() -> None:
        if not assigned() or not pool.repo_writer_task_allowed(task) or (
                retry and not pool.repo_writer_task_allowed(author)):
            raise _unborn("its task no longer holds this worker, or new starts are closed")
        if retry and (ended := _ended(task, source.budget_drive_root, seed_id)):
            raise _unborn(ended)
        if retry:
            with acquisition_budget(0):
                if held := member_fence(seed_pause):
                    raise OwnerPauseRefused(held.get("reason") or "owner_paused", held=held.get("state") != "unknown")
        if ended := _ended(author, source.budget_drive_root, source.root_task_id):
            raise _unborn(ended)

    def check_birth() -> None:
        from ouroboros.runtime_limits import resolve_task_execution_timeout_sec
        from ouroboros.model_wait import execution_elapsed_seconds

        if (row := _assigned(proc, seed_id, generation)) is None or _closed():
            raise _unborn("its task no longer holds this worker, or new starts are closed")
        if row.get("finalization_requested_at"):
            raise _unborn("its task is finalizing: nothing more starts for it")
        ceiling = resolve_task_execution_timeout_sec(row["task"])
        if ceiling is not None and execution_elapsed_seconds(row, _wall_time()) >= ceiling:
            raise _unborn("its task's execution allowance ended: nothing more starts for it")
        now = time.monotonic()
        if source.deadline is not None and now >= source.deadline:
            raise _unborn("its caller's deadline passed: nothing starts for it")
        if channel_deadline is not None and now >= channel_deadline:
            raise _unborn("its request expired on the start channel: nothing starts for it")

    def check_restart() -> None:
        if owner_restart_in_progress(pool.DRIVE_ROOT):
            raise _unborn("its server is restarting: nothing more starts for it")

    def check_active() -> None:
        from ouroboros.owner_pause import operation_start

        with operation_start(source, wait=False):  # one observation, no wait under a manager or across I/O
            active()
            check_restart()

    def admit(*, connection=False) -> None:
        active()
        if source.check_tunnel is not None:
            source.check_tunnel("any earlier tunnel was stopped and none was opened")
        if connection:
            check_restart()  # last observation before birth, after Stop and binding reads
        check_birth()
        source.attempted = True  # ``spawn_supervised`` attempts its birth next, under this same lock

    source = SimpleNamespace(task_id=task_id, generation=generation,
                             root_task_id=str(metadata.get("root_task_id") or task_id),
                             drive_root=drive, budget_drive_root=payer_root(task, pool.DRIVE_ROOT),
                             task_metadata=metadata, task_lifecycle_bound=True, attempted=False, admit=admit,
                             admit_connection=partial(admit, connection=True), deadline=None,
                             admission_wait=True,
                             check_tunnel=None, check_active=check_active, assigned=assigned, seed_id=seed_id)
    return source


def _ended(task: dict, root: Any, tree: str) -> str:
    """Why nothing more starts for the task, '' for none: a passed calendar deadline, or an immediate Stop that governs
    it, its own or a cascade over an ancestor in its tree ``tree`` (``cancel_intents.immediate_stop_pending``, as a
    start's other gates read it). A contended or unreadable Stop or lineage is a refusal too: unknown authority starts
    nothing."""
    from ouroboros.cancel_intents import immediate_stop_pending
    from ouroboros.deadline_utils import seconds_until
    from ouroboros.store import acquisition_budget

    metadata, contract = (task.get(key) if isinstance(task.get(key), dict) else {} for key in ("metadata",
                                                                                                "task_contract"))
    if any(seconds_until(value) == 0.0 for value in (task.get("deadline_at"), metadata.get("deadline_at"),
                                                     contract.get("deadline_at")) if value):
        return "its task's deadline passed: nothing more starts for it"
    try:
        with acquisition_budget(0):
            stopped = immediate_stop_pending(root, str(task.get("id") or ""), tree_root_id=tree)
    except Exception as exc:
        return f"its task's Stop could not be read ({type(exc).__name__}): nothing starts"
    return "its task was stopped: nothing more starts for it" if stopped else ""


def _kept_start(proc: Any, source: Any, request: dict) -> dict:
    """One kept service start for this task, counted until its answer is formed (``fence_kept_starts``)."""
    with _INFLIGHT:
        _COUNT[0] += 1
    try:
        return _kept_birth(proc, source, request)
    finally:
        with _INFLIGHT:
            _COUNT[0] -= 1
            _INFLIGHT.notify_all()


def _kept_birth(proc: Any, source: Any, request: dict) -> dict:
    """Its birth in the kept-services Job and its own, ledgered here, and its waiting handle lent to its worker."""
    import pathlib
    from functools import partial

    from ouroboros.launch_custody import _KEPT_PURPOSES
    from ouroboros.owner_pause import OwnerPauseRefused, _member_coordinates
    from ouroboros.platform_process_target import lend_handle, open_log
    from ouroboros.process_census import is_launch_marker, launch_id
    from ouroboros.process_custody import spawn_supervised
    from ouroboros.tool_custody import discharge_receipt, start_unborn

    purpose, marker, argv, cwd, env, receipt, log_id = (
        request.get(key) for key in ("purpose", "marker", "argv", "cwd", "env", "receipt", "log_id"))
    root, tree, task_id = _member_coordinates(source)  # the receipt names this task's own claim, nothing else
    if not (isinstance(purpose, str) and purpose.startswith(_KEPT_PURPOSES) and isinstance(marker, str)
            and is_launch_marker(marker) and isinstance(argv, list) and argv and isinstance(cwd, str)
            and all(isinstance(part, str) for part in argv) and type(request.get("log")) is int
            and isinstance(log_id, list) and len(log_id) == 2 and all(type(part) is int for part in log_id)
            and isinstance(env, dict) and all(isinstance(key, str) and isinstance(value, str)
                                              for key, value in env.items())
            and isinstance(receipt, list) and len(receipt) in (0, 4) and all(isinstance(part, str) for part in receipt)
            and (not receipt or receipt[1] in (task_id, tree) and _same_path(receipt[0], root))):
        return {"error": "a kept start this server does not take"}
    # Where its producer registers it, from this server's own row: a workspace service in its operation's claim root
    # once its receipt names that (``workspace_executor._custody_drive_root``), else the drive its task runs in.
    ledger = pathlib.Path(root) if purpose.startswith("workspace_service:") and receipt else source.drive_root
    born, fd = [], None
    source.kept_consumer = partial(_kept_consumer_needed, proc, source.task_id, source.seed_id)
    try:
        fd = open_log(proc.sentinel, request["log"], log_id)
        kept = spawn_supervised(argv, drive_root=ledger, purpose=purpose, scope="session",
                                owner_task_id=task_id, on_spawn=born.append, scope_marker=marker,
                                start_source=source, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fd,
                                stderr=subprocess.STDOUT)
    except Exception as exc:  # unborn: refused before its birth was attempted, or by its own creation boundary
        unborn = not born and (fd is None or not source.attempted or start_unborn(exc))
        if born:
            born[0]._consumer = None  # that result could not create an adopter
        if unborn or (born and "_ouroboros_launch_stop" in vars(born[0]) and born[0].stop_launch(5.0)):
            discharge_receipt(receipt)  # proven: nothing of it runs
        if unborn and isinstance(exc, OwnerPauseRefused):
            return {"pause": str(exc.args[0] if exc.args else "owner_pause"), "held": exc.held}
        return {"unborn": unborn, "error": type(exc).__name__}
    finally:
        if fd is not None:
            os.close(fd)
    try:
        handle = lend_handle(proc.sentinel, int(kept._handle))
    except OSError:
        kept._consumer = None
        if ended := ("_ouroboros_launch_stop" in vars(kept) and kept.stop_launch(5.0)):
            discharge_receipt(receipt)
        return {"unborn": False, "error": "its worker could not adopt it" + ("; it was stopped" if ended else "")}
    discharge_receipt(receipt)  # in this server's custody, whether or not its worker reads the answer
    return {"ok": True, "unborn": False, "pid": kept.pid, "handle": handle, "launch": launch_id(marker),
            "custody": kept._ouroboros_custody}


def _same_path(left: str, right: str) -> bool:
    return bool(left and right) and os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def _withdraw(proc: Any, reply: dict) -> None:
    """An answer that never reached its worker: its lent handle is closed there and its start, never adopted, ends."""
    from ouroboros.platform_process_target import close_handle, held_launch, stop_launch

    if type(reply.get("handle")) is int:
        close_handle(reply["handle"], proc.sentinel)
        launch = str(reply.get("launch") or "")
        if (held := held_launch(launch)) is not None:
            held._consumer = None
        stop_launch(launch, 5.0)


def _kept_stop_own(proc: Any, source: Any, request: dict) -> dict:
    """This task's own launch, ended by its own Job (``_ServerChild.stop_launch``)."""
    from ouroboros.platform_process_target import held_launch, release_settled_launch

    launch = request.get("launch")
    held = held_launch(launch) if isinstance(launch, str) else None
    consumer = getattr(held, "_consumer", None)
    if consumer is None or consumer.args[0] is not proc or consumer.args[1] != source.task_id:
        return {"ended": False, "error": "no launch of this task is held here"}
    # The loan stays with the same worker and task across Resume. Only the request's handoff, not the loan's
    # original handoff, grants current authority. Recheck it after selecting the exact launch, before Stop or ACK.
    if not source.assigned():
        return {"ended": False, "error": "not this worker's current assignment, or requests are closed"}
    if request.get("acknowledged") is True:
        if not held._launch_job.settled:
            return {"error": "no exit proof to acknowledge"}
        held._consumer = None
        release_settled_launch(launch)
        return {"ok": True}
    timeout = min(_STOP_SEC, max(0.0, float(request.get("timeout", 10.0))))
    return {"ok": True, "ended": held.stop_launch(timeout) is True}


def _kept_stop(proc: Any, source: Any, request: dict) -> dict:
    """``stop_service(service_id=)`` with the authority it has in the worker: a finished task's launch only."""
    from ouroboros.launch_custody import stop_kept_service
    from supervisor import workers as pool

    timeout = min(_STOP_SEC, max(0.0, float(request.get("timeout") or _STOP_SEC)))
    return {"ok": True, "receipt": stop_kept_service(pool.DRIVE_ROOT, str(request.get("launch") or ""),
                                                     reason=str(request.get("reason") or ""),
                                                     actor=f"agent:{source.task_id}", finished_producer=True,
                                                     timeout_sec=timeout)}


def _kept_observe(proc: Any, source: Any, request: dict) -> dict:
    from ouroboros.launch_custody import _LAUNCH_ID, job_observations
    from ouroboros.owned_shutdown import installation_root
    from supervisor import workers as pool

    launches = request.get("launches")
    if not isinstance(launches, list) or len(launches) > _OBSERVE_LIMIT or not all(
            isinstance(launch, str) and _LAUNCH_ID.fullmatch(launch) for launch in launches):
        return {"error": "not a bounded list of kept launch ids"}
    return {"ok": True, "launches": job_observations(installation_root(pool.DRIVE_ROOT), set(launches))}


def _engine(proc: Any, source: Any, request: dict) -> dict:
    """The owned engine's cold start by this server's manager (``_started``), within its worker's wait and its caller's
    own monotonic deadline: one already past it here is refused at once, each admission (the birth's included) refuses
    it once it passes (``_source``), and no probe or wait of the start outlasts it (``ensure_running``)."""
    from ouroboros.claudexor_daemon import get_owned_daemon

    wait, deadline = request.get("wait"), request.get("deadline")
    if deadline is not None and not (type(deadline) in (int, float) and time.monotonic() < deadline < float("inf")):
        return {"code": "daemon_start_cancelled", "status": 503,
                "error": "its caller's deadline passed before this server took it, or is unreadable: nothing starts"}
    wait = None if wait is None else min(_ENGINE_SEC, max(0.0, float(wait)))
    source.deadline = deadline
    return _started(source, lambda: get_owned_daemon().ensure_running(startup_wait_sec=wait, start_source=source,
                                                                      deadline=deadline),
                    "daemon_start_cancelled", 503)


def _tunnel(proc: Any, source: Any, request: dict) -> dict:
    """A saved remote engine's tunnel by its name, from this server's own settings, while that row still names the
    binding its worker read (``remote_engines.tunnel``; ``_started``)."""
    from ouroboros import remote_engines

    name, binding = request.get("name"), request.get("binding")
    if not (isinstance(name, str) and name and isinstance(binding, list) and len(binding) == 2
            and all(isinstance(part, str) for part in binding)):
        return {"code": "remote_engine_offline", "error": "a tunnel request this server does not take"}
    deadline = request.get("deadline")
    if deadline is not None and not (type(deadline) in (int, float) and time.monotonic() < deadline < float("inf")):
        return {"code": "remote_engine_offline", "error": "its caller's deadline passed or is unreadable: no tunnel starts"}
    source.deadline = deadline
    return _started(source, lambda: remote_engines.tunnel(name, new_work=bool(request.get("new_work", True)),
                                                          binding=binding, start_source=source),
                    "remote_engine_offline", 0)


def _started(source: Any, start: Any, refused: str, status: int) -> dict:
    """``start()`` by this server's own manager for the asking task, admitted before its preparation and again at its
    process's birth (``spawn_supervised``), so a Stop, a lost assignment, Panic, Restart or an Update's gate in
    between starts nothing. The birth never waits for Pause admission (the manager may hold its lock); neither does a bounded
    request's first check (the pipe thread has no caller wait context). A refusal is ``refused`` with ``status``; the
    manager's own failure keeps its code and status, a Pause its own reply (``_answer``), and a failure that may
    follow a birth is never called a refusal."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.owner_pause import operation_start

    source.admit = source.admit_connection
    try:
        with operation_start(source, wait=source.deadline is None):
            source.admit()
        source.admission_wait = False
        start()
    except ClaudexorUnavailable as exc:
        reply = {"code": exc.code, "error": str(exc), "status": exc.status_code}
        if exc.code == "remote_engine_stop_unconfirmed":
            reply["unborn"] = False  # the local forward may still run
        if exc.observation_timeout or exc.observation_reason:
            reply.update(observation_timeout=exc.observation_timeout, observation_reason=exc.observation_reason)
        return reply
    except OSError as exc:
        if getattr(exc, "process_not_started", None) is not True:
            raise
        return {"code": refused, "error": str(exc), "status": status}
    return {"ok": True}


_OPS = {"kept_start": _kept_start, "kept_stop_own": _kept_stop_own, "kept_stop": _kept_stop, "engine": _engine,
        "tunnel": _tunnel, "kept_observe": _kept_observe}


def fence_kept_starts() -> list:
    """An Update's writer fence (``gateway.control._stop_repo_writers``), once admission closed: every accepted kept
    start answered, then the kept-services Job ended with all its members; blockers otherwise. The next admitted
    start (the authorized resolver's, or any after an aborted Update reopens) gets a fresh Job (``kept_job``); while
    an ended Job's exit stays unconfirmed, no kept start is born (``kept_popen``)."""
    from ouroboros.platform_process_target import stop_kept_job

    deadline = time.monotonic() + _FENCE_SEC
    with _INFLIGHT:
        if not _INFLIGHT.wait_for(lambda: _COUNT[0] == 0, timeout=max(0.0, deadline - time.monotonic())):
            return ["kept_start_in_flight"]
    if time.monotonic() >= deadline:
        return ["kept_services:unconfirmed: the stop window ended while waiting for kept starts"]
    problem = stop_kept_job(deadline, within_deadline=True)
    return [f"kept_services:unconfirmed: {problem['error']}"] if problem else []
