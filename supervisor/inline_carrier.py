"""The two disclosed inline executors: the worker task body on a thread of the server process.

One execution implementation, two carriers. A conversation turn normally runs in a
lane worker (``conversation_lane``). When a carrier physically cannot start — a
spawn refused, or the repo-writer gate closed in an assisted-update marker window
(``executor=inline_degraded``, owner decision 2A) — or when the turn is a live
realtime call whose host port is process-local (``executor=inline_call``, owner
decision 3A), the SAME task body (``worker_process.run_worker_task``) runs on a
daemon thread of this process over in-memory queues: the same frames on the
server's bus, the same RUNNING row and census, the same mailbox controls, the
pooled owner-wait protocol. Never chosen because something is busy.

The carrier registers a thread-backed pseudo-slot in ``WORKERS`` (``lane``
``conversation``, ``executor`` named) so the worker protocol reaches it: owner-wait
grants and the ``task_done`` release address the slot; Stop's pooled custody finds
it busy, asks it to stop (``terminate`` is the cooperative request: the finalize
intent is already written) and confirms its death by the thread's end. The slot
has no pid: nothing ledgers, tree-kills or respawns it, and a whole-table stop that
cannot confirm it reports it unconfirmed. Its registered actor keeps the in-process
seams a live call needs (routing's admission lock, the hub's close).

Every inline execution is disclosed: a ``conversation_inline_executor`` journal row,
the owner's notice for the degraded case, and ``inline_vitals`` for the Runtime
vitals; in normal operation the degraded count is 0.
"""

from __future__ import annotations

import logging
import pathlib
import threading
import time
from collections import deque
from itertools import count
from types import SimpleNamespace
from typing import Any, Callable, Deque, Dict, Optional

from ouroboros.observability import stamp_finalization_enqueue
from ouroboros.task_carrier import (
    EXECUTOR_INLINE_CALL, EXECUTOR_INLINE_DEGRADED, EXECUTOR_WORKER, INLINE_EXECUTORS, LANE_CONVERSATION,
)
from ouroboros.utils import utc_now_iso
from supervisor.log_addressing import TurnEventQueue as _TurnEventQueue
from supervisor.queue import _queue_lock
from supervisor.state import append_jsonl

log = logging.getLogger(__name__)

INLINE_KEPT = 50  # the disclosed executions this process remembers for the vitals: a memory bound, never a judgment
_INLINE: Deque[Dict[str, Any]] = deque(maxlen=INLINE_KEPT)
_INLINE_LOCK = threading.Lock()
_DEGRADED_TOTAL = [0]
# Boot owns the nonnegative pool addresses (#3149). A Presence thread may still be unwinding
# when a new pool takes slot zero or the same source event is retried, so its pseudo-slot
# takes a negative wid no pool start can ever claim.
_HOST_SLOT_IDS = count(-2, -1)  # -1 already denotes a row without a worker


def _pool():
    from supervisor import workers

    return workers


class InlineCarrier:
    """A thread-backed stand-in for a worker's ``Process``: alive while the body runs, no pid.

    ``terminate``/``kill`` request a cooperative stop (the body reads its controls at
    every boundary); ``join`` waits for the thread. ``_ouroboros_stop_request`` answers
    Panic's owner-stop protocol with an honest unconfirmed receipt.
    """

    pid = None
    daemon = True

    def __init__(self, target: Callable[[], None], name: str, on_stop: Optional[Callable[[], None]] = None) -> None:
        self._thread = threading.Thread(target=target, name=name, daemon=True)
        self._started = False
        self.exitcode: Optional[int] = None
        self.stop_requested = False
        self.stop_request_failed = False  # diagnostics only; a failed callback keeps the same Stop path
        self._on_stop = on_stop

    def start(self) -> None:
        self._started = True
        self._thread.start()

    def is_alive(self) -> bool:
        return self._started and self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._started:
            self._thread.join(timeout)
            if not self._thread.is_alive() and self.exitcode is None:
                self.exitcode = 0

    def terminate(self) -> None:
        """Cooperative: arm the turn's finalize control once; the body ends at its next control boundary."""
        first, self.stop_requested = not self.stop_requested, True
        if first and self._on_stop is not None and self.is_alive():
            try:
                self._on_stop()
            except Exception:
                self.stop_request_failed = True
                log.debug("inline executor stop request failed", exc_info=True)

    kill = terminate

    def _ouroboros_stop_request(self) -> Dict[str, Any]:
        self.terminate()
        return {"pid": None, "requested": True, "scope": "inline_executor", "confirmation": "unconfirmed",
                "error": "", "limit": "a thread of the server process: stops at its next control boundary"}


def inline_vitals() -> Dict[str, Any]:
    """The disclosed inline executions this process ran (newest last) and the degraded total."""
    with _INLINE_LOCK:
        return {"inline_executions": [dict(row) for row in _INLINE], "degraded_total": _DEGRADED_TOTAL[0]}


def inline_executors_fact(limit: int = 5) -> Dict[str, Any]:
    """The health document's fact (owner decision 2A): how many turns ran degraded in this process, how
    many inline executors run now, and the newest disclosed executions. In memory only, as /api/health is."""
    pool = _pool()
    vitals = inline_vitals()
    live = [{"wid": w.wid, "task_id": w.busy_task_id, "executor": w.executor}
            for w in list(pool.WORKERS.values()) if getattr(w, "executor", EXECUTOR_WORKER) in INLINE_EXECUTORS]
    return {"degraded_total": vitals["degraded_total"], "live": live,
            "recent": vitals["inline_executions"][-limit:]}


class _UnarmedFrames:
    """The inline executor's frames in a process with no started pool generation (a Host serving alone;
    a server before its first spawn or after a whole-table stop): nothing guarantees a supervisor
    consumer, so a Presence turn's own settlement frames resolve its Host waiter HERE; every other
    frame rides the bus as usual."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    @property
    def bus_available(self) -> bool:
        return self._inner is not None

    def put(self, item: Any, *args: Any, **kwargs: Any) -> None:
        kind = item.get("type") if isinstance(item, dict) else None
        if kind in ("presence_turn_initial", "presence_turn_settled"):
            from ouroboros.presence_carrier import handle_presence_turn_initial, handle_presence_turn_settled

            handler = handle_presence_turn_initial if kind == "presence_turn_initial" else handle_presence_turn_settled
            try:
                handler(item, _pool())
            except Exception:
                log.exception("inline executor could not settle its own presence frame %s", kind)
            return
        if self._inner is None:
            log.debug("inline executor frame %s has no bus in this process; dropped", kind)
            return
        self._inner.put(item, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if self._inner is None:
            raise AttributeError(name)
        return getattr(self._inner, name)


def _disclose(task: Dict[str, Any], executor: str, reason: str) -> None:
    row = {"ts": utc_now_iso(), "type": "conversation_inline_executor", "task_id": str(task.get("id") or ""),
           "chat_id": int(task.get("chat_id") or 0), "executor": executor, "reason": reason}
    with _INLINE_LOCK:
        _INLINE.append(row)
        if executor == EXECUTOR_INLINE_DEGRADED:
            _DEGRADED_TOTAL[0] += 1
    try:
        from supervisor.state import append_jsonl

        append_jsonl(_pool().DRIVE_ROOT / "logs" / "supervisor.jsonl", row)
    except Exception:
        log.debug("inline executor row not written", exc_info=True)
    if executor == EXECUTOR_INLINE_DEGRADED:
        try:
            from ouroboros.host_notice import fixed_source, notice

            _pool().send_with_budget(
                int(task.get("chat_id") or 0),
                fixed_source("conversation_degraded_executor"),
                is_progress=True, task_id=str(task.get("id") or ""),
                progress_meta={"task_incident": "conversation_degraded_executor",
                               "toast_once": f"{task.get('id')}:conversation_degraded_executor",
                               "notice": notice("conversation_degraded_executor", details=reason)},
                role="system", system_type="worker_failure")
        except Exception:
            log.debug("degraded executor notice failed", exc_info=True)


def start_inline_turn(meta: Dict[str, Any], *, executor: str, reason: str, agent: Any = None, gate: tuple | None = None,
                      realtime_turn: Any = None, on_failure: Optional[Callable[[Any, BaseException], bool]] = None) -> Any:
    """Prepare outside Q, then bind the admitted RUNNING row and start its body under Q.

    ``meta`` is the lane's RUNNING meta (``conversation_lane.admit_turn``), no carrier's
    yet: a row not on disk or one a carrier already holds is refused by type (no second
    executor ever runs a turn). The actor is this process's fresh native agent (the
    pooled owner wait over the pseudo-slot's queue), registered in the direct
    activity registry for the in-process seams; a live call gets its turn attached.
    A row reserved for this executor (``_inline_bind``) stays reserved until its thread
    runs. Returns the installed slot, or None while an admitted row awaits reopening.
    """
    from supervisor.conversation_lane import (
        ConversationAdmissionUnconfirmed, _held_by_a_stop, _placement_waiting, _stop_projection_identity,
        armed, binding_allowed, binding_queue,
    )

    pool = _pool()
    task = meta["task"]
    task_id = str(task["id"])
    presence = bool(task.get("_presence_run") or task.get("_presence_turn"))

    def may_register() -> bool:
        if binding_allowed(gate, host=presence):
            return True
        if meta.get("_inline_bind"):
            raise ConversationAdmissionUnconfirmed(
                template="An update or restart prevented the call from starting. Please try again.")
        if presence and not armed():
            raise InlineExecutorUnavailable("The server is stopping. Retry the same event.")
        return False

    with _queue_lock, pool._repo_writer_gate_lock:
        if meta.get("_unpublished"):
            if not meta.get("_inline_bind") and gate is not None:
                return None  # a placement changed while the dispatcher released Q
            raise ConversationAdmissionUnconfirmed()
        if meta.get("worker_id") is not None:
            if gate is not None:
                return None  # a competing dispatcher won
            raise RuntimeError(f"conversation turn {task_id} is already held by carrier {meta['worker_id']}")
        if pool.RUNNING.get(task_id) is not meta or meta.get("_inline_preparing") or not may_register():
            return None
        meta["_inline_preparing"] = True
        pooled = armed()
    try:
        if pooled:
            out_q = pool.get_event_q()
        else:
            # No started pool generation: a producer here never creates a bus of its own (a Host serving alone
            # would start a manager process nothing drains). An attached server bus is used; without one the
            # Presence frames settle in-process and the rest has no consumer to reach.
            try:
                out_q = _UnarmedFrames(pool.get_event_q(create=False))
            except TypeError:
                out_q = _UnarmedFrames(pool.get_event_q())  # a test's event-queue stub takes no create kwarg
            except RuntimeError:
                out_q = _UnarmedFrames(None)
        if agent is None:
            # A Presence body is its own runner (``presence_carrier.carry_presence_turn`` builds the actor):
            # the pseudo-slot needs only the owner-wait seam, never a fresh native agent.
            agent = SimpleNamespace(owner_wait_callback=None, _event_queue=None) if presence else pool._get_chat_agent()
        # The resolver may have committed or rolled back without changing the local latch.
        projection = _stop_projection_identity()
        stopped = task_id in _held_by_a_stop([meta], projection=projection)
    except Exception as exc:
        with _queue_lock:
            meta.pop("_inline_preparing", None)
        raise InlineExecutorUnavailable(f"{executor} could not prepare: {exc}") from exc

    with binding_queue(gate if gate and gate[0] else None) as gate:
        meta.pop("_inline_preparing", None)
        if (pool.RUNNING.get(task_id) is not meta or meta.get("worker_id") is not None
                or meta.get("_unpublished") or _placement_waiting(meta) or pooled != armed()
                or stopped or projection != _stop_projection_identity()):
            if meta.get("_inline_bind"):
                raise ConversationAdmissionUnconfirmed(template="The call could not start. Please try again.")
            if presence and not armed() and pool.RUNNING.get(task_id) is meta:
                raise InlineExecutorUnavailable("Presence admission changed. Retry the same event.")
            return None
        return _bind_inline_turn(meta, executor, reason, agent, out_q, realtime_turn, on_failure, may_register)


def _bind_inline_turn(meta, executor, reason, agent, out_q, realtime_turn, on_failure, may_register):
    """Under Q. Only the exact waiting row may register, and a drain must see its actor or prevent it."""
    import queue as stdqueue
    from functools import partial

    from ouroboros.owner_wait import worker_owner_wait
    from supervisor import queue
    from supervisor.active_activity import get_direct_activity_registry

    pool, task = _pool(), meta["task"]
    task_id = str(task["id"])
    presence = bool(task.get("_presence_run") or task.get("_presence_turn"))
    owner = dict(task.get("_execution_owner") or {})
    owner.update(lane=LANE_CONVERSATION, executor=executor)
    # #3149: a Presence body on a host thread takes a NEGATIVE pseudo-slot id, never an
    # address the pool could own; a degraded direct-chat/call executor keeps the base
    # on-demand nonnegative id (clamped at 0), so the spawn guard and the boot stop can
    # tell the two apart by wid alone.
    wid = next(_HOST_SLOT_IDS) if presence else max(0, max(pool.WORKERS, default=-1) + 1)
    in_q: Any = stdqueue.Queue()
    agent.owner_wait_callback = partial(worker_owner_wait, wid, in_q, out_q)
    if realtime_turn is not None:
        agent._realtime_turn = realtime_turn
    if task.get("admission_author"):
        # The direct activity registry may outlive this task's RUNNING row.
        agent._direct_turn_stamps = {"_task_id": task_id, "admission_author": task["admission_author"]}
    dispatched = {**task, "_execution_owner": owner, "_phase_generation": str(meta.get("phase_generation") or "")}
    if meta.get("fresh_identity"):
        dispatched["_fresh_identity"] = True
    registry = get_direct_activity_registry()
    with pool._repo_writer_gate_lock:
        if not may_register():
            return None
        entry = registry.register(
            task_id, int(task.get("chat_id") or 0), client_message_id=str(meta.get("client_message_id") or ""),
            project_id=str(task.get("project_id") or ""), kind="presence" if presence else "direct_chat",
            origin_message_ref=task.get("origin_message_ref"), actor=agent,
            reply_expected=bool(meta.get("reply_expected")),
        )
        entry.executor = executor
        task["_execution_owner"] = owner
    if entry.execution is not None:
        entry.execution.advance("started")
    slot = pool.Worker(wid=wid, proc=None, in_q=in_q, busy_task_id=task_id, lane=LANE_CONVERSATION, executor=executor)
    slot.booting, slot.reaping = False, False

    def body() -> None:
        from supervisor.worker_process import run_worker_task

        ended_with_error = False
        try:
            _disclose(task, executor, reason)  # only a thread that actually started can record an execution
            run_worker_task(agent, dispatched, wid=wid, out_q=out_q, repo_dir=str(pool.REPO_DIR),
                            drive_root=str(pool.DRIVE_ROOT), on_failure=on_failure)
            slot.proc.exitcode = 0
        except Exception:
            ended_with_error = True
            slot.proc.exitcode = 1
            log.warning("Inline executor %s for %s ended with an error", executor, task_id, exc_info=True)
        finally:
            registry.unregister(task_id)
            with _queue_lock:
                if pool.WORKERS.get(wid) is not slot:
                    pass  # somebody else already took the slot
                elif ended_with_error and _error_exit_still_owns_its_row(pool, task_id, wid, slot):
                    # #6846: an error exit before the completion frame leaves the admitted row in RUNNING.
                    # A dead pseudo-slot with no row is never reaped, so the health pass sees nothing and the
                    # turn waits forever. Retaining the MATCHED dead slot lets the health pass confirm this
                    # worker's death and enqueue its recovery: the queue then settles this exact attempt ONCE
                    # (saved bytes when the result store already holds a terminal, the crash policy otherwise)
                    # -- never a second executor, never a retry of uncertain work, and never over a row another
                    # path (the task_done drain, Stop, a park, a Presence settlement) already settled: each of
                    # those released the row and this slot together, and the match below fails once any has.
                    pass
                else:
                    pool.WORKERS.pop(wid)

    slot.proc = InlineCarrier(body, name=f"{executor}-{task_id}", on_stop=lambda: arm_inline_stop(task_id))
    slot.process_birth = f"inline:{task_id}"
    slot.ready_identity = None
    pool.WORKERS[wid] = slot
    meta["worker_id"] = wid
    meta["dispatched_at"] = time.time()
    meta["executor"] = executor
    queue.persist_queue_snapshot(reason="conversation_turn_inline")
    try:
        slot.proc.start()
    except RuntimeError as exc:
        # The process can start no thread: nothing ran. The pseudo-slot and the activity entry leave, the
        # row returns to "admitted, awaiting a carrier" (its owner record names the worker executor again),
        # and the caller learns it by type: the Host can answer a retry; an owner turn stays Preparing.
        registry.unregister(task_id)
        if pool.WORKERS.get(wid) is slot:
            pool.WORKERS.pop(wid)
        meta["worker_id"] = None
        meta.pop("dispatched_at", None)
        meta.pop("executor", None)
        task["_execution_owner"] = {**owner, "executor": EXECUTOR_WORKER}
        queue.persist_queue_snapshot(reason="conversation_turn_inline_unstarted")
        raise InlineExecutorUnavailable(f"{executor} thread could not start: {exc}") from exc
    meta.pop("_inline_bind", None)  # bound and running: the reservation has done its work
    return slot


def _error_exit_still_owns_its_row(pool: Any, task_id: str, wid: int, slot: Any) -> bool:
    """Under Q: an error-exited inline carrier keeps its pseudo-slot only while its own admitted row still
    matches it -- RUNNING still holds the row, the row names this carrier, and the slot is still busy with
    this task. Every settlement path (the task_done drain, Stop's custody, a budget park, a Presence
    settlement frame) releases the row and the slot together, so a carrier whose row is already settled --
    or whose row now belongs to another carrier -- leaves its slot as before."""
    meta = pool.RUNNING.get(task_id)
    return isinstance(meta, dict) and meta.get("worker_id") == wid and slot.busy_task_id == task_id


class InlineExecutorUnavailable(RuntimeError):
    """The thread could not start: nothing ran. The admitting door owns the remaining row."""


def arm_inline_stop(task_id: str) -> None:
    """Write the finalize control of a live inline turn once, quietly (a pool teardown or a managed
    update stopping the executor's thread); the body reads it at its next control boundary. The control
    itself names the host's stop (``owner_stop.HOST_STOP_PREFIX``), which every reader of that frame
    records as its origin: no one's Stop, and no further call."""
    from supervisor import queue as q
    from supervisor import workers
    from supervisor.owner_stop import HOST_STOP_PREFIX, REASON_OWNER_STOPPED_DIRECT_TURN
    from supervisor.task_reaper import request_finalization_grace

    turn = workers.direct_chat_turn(task_id)
    if turn is None or turn.get("stop_control_msg_id"):
        return
    workers.arm_direct_chat_turn(task_id, lambda live: request_finalization_grace(
        pathlib.Path(q.DRIVE_ROOT), task_id, REASON_OWNER_STOPPED_DIRECT_TURN,
        chat_id=int(live.get("chat_id") or 0), stamp=int(time.time()), quiet=True,
        control_text=f"{REASON_OWNER_STOPPED_DIRECT_TURN}\n{HOST_STOP_PREFIX}server_shutdown"))


def refused_carrier_reason(gate: tuple | None = None) -> str:
    """The physical fact that forbids a fresh carrier right now, or "" (never "busy").

    No started pool generation (``conversation_lane.armed``: a Host serving without a pool),
    a marker window (``worker_chat_lane.marker_window_closed``), a lane carrier parked after
    exhausting its readiness attempts, or a spawn the lane could not make.
    """
    from supervisor.conversation_lane import carrier_start, has_dispatch_tick, spawn_refusal
    from supervisor.worker_chat_lane import marker_window_closed

    if not has_dispatch_tick():
        return spawn_refusal() or "pool_not_started"  # a failed boot spawn, or a Host without a pool
    # The dispatcher's strict marker read predates Q. Binding itself checks the current latch.
    if gate[0] if gate is not None else marker_window_closed():
        return "repo_writer_gate_closed"
    return carrier_start()[0]


# ---------------------------------------------------------------------------
# the inline executors (a live call; the degraded carrier)
# ---------------------------------------------------------------------------

def run_inline_turn(
    chat_id: int, text: str, image_data: Any, task_constraint: Optional[dict], task_metadata: Optional[dict],
    *, realtime_turn: Any = None, executor: str = EXECUTOR_INLINE_DEGRADED, execution: Any = None,
) -> Optional[Dict[str, Any]]:
    """Admit one turn to the lane and run its body on a thread of THIS process, disclosed by executor.

    The same RUNNING row and the same worker task body as a carrier
    (``inline_carrier.start_inline_turn``); a live call attaches its process-local
    turn to the actor. Returns the RUNNING meta, or None when refused. A call is never saved for after a Restart
    (its session cannot return), so a pending one admits it like any owner turn.
    """
    from ouroboros.server_restart import agent_restart_pending, note_started_restart_work
    from supervisor import queue
    from supervisor.active_activity import reply_expected
    from supervisor.conversation_lane import admit_turn, publish_awaiting_rows
    from supervisor.worker_chat_lane import (
        _announce_turn_start, _client_message_id, _restart_intake_refusal,
        _report_direct_chat_error, _seed_task, owner_conversation_admitted,
    )

    client_msg_id = _client_message_id(task_metadata)
    task = _seed_task(chat_id, text, image_data, task_constraint, task_metadata)
    inline_start_withdrawn = False
    try:
        if realtime_turn is not None:
            from ouroboros.live_conversation import LiveConversationTurn

            if not isinstance(realtime_turn, LiveConversationTurn):
                raise ValueError("call requires a host-admitted request")
            task["model"] = realtime_turn.model
            task["use_local_model"] = False
        with queue._queue_lock, _pool()._repo_writer_gate_lock:
            if not owner_conversation_admitted(chat_id, client_msg_id):
                return None
            if agent_restart_pending() and queue.RETURNS_NAMED:
                text, kwargs = _restart_intake_refusal(task_metadata)
                _pool().send_with_budget(chat_id, text, **kwargs, role="system", system_type="task_not_started")
                return None
            # Reserved: the row is this executor's from its admission (the tick's lane pass in the barrier
            # window hands it to no carrier) until ``start_inline_turn`` binds it.
            meta = admit_turn(task, chat_id=chat_id, client_message_id=client_msg_id, quiet=False,
                              reply_expected=reply_expected({"metadata": task_metadata or {}}), reserved=True)
            if meta is not None:
                note_started_restart_work(task)
        if meta is not None:
            admitted = {"task": task, "chat_id": chat_id, "client_msg_id": client_msg_id, "kind": "direct_chat",
                        "task_metadata": task_metadata, "realtime_turn": realtime_turn, "agent": None}
            try:
                # The row's barrier outside Q (Q spans memory only); the process-local executor binds it under Q
                # again, and only a row on disk (``start_inline_turn`` refuses an unpublished one).
                publish_awaiting_rows()
                gate = _pool().repo_writer_admission_fact(quiz=True)
                if start_inline_turn(
                    meta, executor=executor, reason="live_call" if realtime_turn is not None else "degraded",
                    realtime_turn=realtime_turn, gate=gate,
                    on_failure=lambda runner, error: _inline_failure({**admitted, "agent": runner}, error),
                ) is None:
                    raise RuntimeError(f"conversation turn {task['id']} left the queue before its executor started")
            except Exception as exc:
                # A process-local turn cannot await another carrier. Withdraw only our own
                # unbound reservation; neither other failures nor a different row prove nonstart.
                with queue._queue_lock:
                    if _pool().RUNNING.get(str(task["id"])) is meta and meta.get("worker_id") is None:
                        _pool().RUNNING.pop(str(task["id"]))
                        inline_start_withdrawn = isinstance(exc, InlineExecutorUnavailable)
                    queue.persist_queue_snapshot(reason="conversation_turn_inline_refused")
                raise
        _announce_turn_start({"task": task, "chat_id": chat_id, "client_msg_id": client_msg_id, "kind": "direct_chat"})
        return meta
    except Exception as e:
        _report_direct_chat_error({"task": task, "chat_id": chat_id, "client_msg_id": client_msg_id,
                                   "task_metadata": task_metadata, "realtime_turn": realtime_turn, "agent": None}, e,
                                  inline_start_withdrawn=inline_start_withdrawn)
        return None


def _inline_failure(admitted: Dict[str, Any], error: BaseException) -> bool:
    """A live call's failure inside the inline body: close its hub and answer its refusal as the
    turn's terminal (claimed: no exception terminal follows); every other failure takes the body's own path."""
    refusal = _close_failed_call(admitted, error)
    if refusal is None:
        return False
    _report_call_context_refusal(admitted, error, refusal)
    return True


def _close_failed_call(admitted: Dict[str, Any], e: BaseException):
    """Notify the admitted call independently of result-store recovery.

    A preparation the window refused returns the call's ending ``{"code", "words", "usage"}`` for
    ``_report_call_context_refusal``: the refusal's notice, or the owner's End when the owner ended the call first."""
    if admitted.get("realtime_turn") is not None:
        from ouroboros.call_peers import close_hub, get_hub
        from ouroboros.context_fit import MinimumViewUnfit
        from ouroboros.live_conversation import LiveConversationTurn
        from ouroboros.realtime_setup import (CALL_ENDED_UNSTARTED, call_ending, preparation_refusal_notice,
                                              sheet_sentence)
        from ouroboros.store import StoreBusy

        turn = admitted["realtime_turn"]
        if isinstance(turn, LiveConversationTurn):
            # The live run normally closes its hub. Preparation can fail before it owns that duty.
            # Close before logging too: a busy store must not strand the admitted call.
            if isinstance(e, MinimumViewUnfit):
                hub = get_hub(turn.spec.call_id)
                with turn._lock:
                    already_closed, turn._closed = turn._closed, True
                if hub is not None and hub.ended_by_owner:  # the owner's End came first: it stays the owner's
                    reason, notice = "finished", None
                    words = sheet_sentence("call_ended", CALL_ENDED_UNSTARTED)  # no transcript
                    ending = call_ending(reason, "ok", opened=False)
                else:
                    reason, notice = "context_capacity", preparation_refusal_notice(turn, e)
                    words = {"detail": notice["text"], "action": "settings"}
                    ending = call_ending(reason, "infra_failed", notice=notice)
                close_hub(turn.spec.call_id, reason, **words)
                if not already_closed:
                    turn.publish({"type": "conversation_finished", "chat_id": turn.spec.chat_id,
                                  "call_id": turn.spec.call_id, "task_id": admitted["task"]["id"],
                                  "reason": reason})
                return {"code": reason, "words": ending[0], "usage": ending[1]}
            busy = isinstance(e, StoreBusy) or isinstance(e.__cause__, StoreBusy)
            reason = "store_busy" if busy else "call_start_failed"
            close_hub(turn.spec.call_id, reason, **sheet_sentence(reason, (
                "The local store is busy. Please try the call again." if busy else
                "The call could not start. Please try again.")))


def _report_call_context_refusal(admitted, unfit, ending) -> None:
    """Finish an admitted call whose ordinary context build failed before the host existed (``ending``:
    ``_close_failed_call``'s words and usage). The refusal's measurement is logged either way."""
    from dataclasses import asdict
    from ouroboros.agent_task_pipeline import emit_task_results

    task, agent, turn = admitted["task"], admitted["agent"], admitted["realtime_turn"]
    measurement = {key: getattr(unfit, key) for key in (
        "fixed_input_tokens", "memory_view_tokens", "estimated_input_tokens", "raw_input_tokens",
        "measurement_density", "response_reserve_tokens", "work_room_tokens", "work_room_deficit_tokens")}
    measurement.update(capacity_total_tokens=unfit.window_tokens, capacity_deficit_tokens=unfit.deficit_tokens,
                       memory_measured=getattr(unfit, "memory_measured", True))
    event = {"type": "call.fit_refused", "ts": utc_now_iso(), "task_id": task["id"],
             "call_id": turn.spec.call_id, "reason": "context_capacity", "stage": "task_preparation",
             "fit": {"measurement": measurement}, "physical": unfit.physical,
             "deficit_tokens": unfit.deficit_tokens, "route_facts": asdict(turn.catalog_model.facts),
             "units": turn.catalog_model.facts.basis,
             **({"ended_by_owner": True} if ending["code"] != "context_capacity" else {})}
    append_jsonl(agent.env.drive_root / "logs" / "events.jsonl", event)
    events = []
    event_queue = _TurnEventQueue(_pool().get_event_q(), task["id"], admitted["chat_id"],
                                initiator=str((admitted.get("task_metadata") or {}).get("initiator") or ""))
    emit_task_results(
        agent.env, agent.memory, agent.llm, events, task, ending["words"], ending["usage"],
        {"reasoning_notes": [], "tool_calls": [], "fit_refusal": event},
        getattr(agent, "_task_started_ts", time.time()), agent.env.drive_root / "logs",
        ctx=getattr(agent.tools, "_ctx", None), event_queue=event_queue)
    for event in events:
        _pool().get_event_q().put(stamp_finalization_enqueue(event_queue.stamp(event)))
    if admitted.get("activity") is not None:
        admitted["activity"].reply_handed_off = True




# ---------------------------------------------------------------------------
# Stop of an inline executor's turn (a lane row is stopped by pooled custody)
# ---------------------------------------------------------------------------

DIRECT_TURN_STOP_GONE = "gone"        # the turn had already ended before the stop could be armed
DIRECT_TURN_STOP_ENDED = "ended"      # armed, and the turn reached its boundary within the wait
DIRECT_TURN_STOP_LIVE = "live"        # armed, still inside a step (the sweep retries custody)


def stop_direct_chat_turn(task_id: str, turn: Dict[str, Any], *, deliver: bool = True) -> str:
    """Stop an INLINE executor's turn COOPERATIVELY; a typed outcome.

    Only the two disclosed inline executors own a registered actor inside the
    supervisor; a conversation-lane turn is a RUNNING row whose carrier the pooled
    custody kills after the same finalize intent. The lane writes the typed
    ``finalize_now`` control (``REASON_OWNER_STOPPED_DIRECT_TURN``) to the canonical
    drive's owner mailbox — the one the turn's loop drains at every round boundary,
    where it ends the turn with ZERO further model calls — then waits the short
    config-owned bound for the turn to reach that boundary (the same custody pass
    runs on the supervisor sweep, so the wait stays short).

    Two things the write must never do: arm a turn that is already gone (a
    turn that ended between custody's ownership read and this write would get
    a false owner toast over an answer that already landed, and an orphaned
    control in a mailbox the settled-cleanup may already have pruned) — so
    liveness is re-read immediately before the write and ``GONE`` names that
    lane; and re-arm on a retry: the control is written ONCE per turn (the
    turn's stamp is the latch, as the RUNNING row is for a pooled task) and a
    custody pass that finds the stamp already there answers WITHOUT waiting
    (the supervisor tick must not spend the bound on every pass).
    ``deliver=False`` (a cascade sweep, which speaks for the tree once)
    suppresses the owner toast.
    """
    from ouroboros.config import get_direct_turn_stop_wait_sec
    from supervisor import queue as q
    from supervisor import workers
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    from supervisor.task_reaper import request_finalization_grace

    if turn.get("stop_control_msg_id"):
        return DIRECT_TURN_STOP_LIVE if workers.direct_chat_turn(task_id) is not None else DIRECT_TURN_STOP_ENDED

    armed_here = False

    def _write_control(live_turn: Dict[str, Any]) -> str:
        nonlocal armed_here
        # A second caller may have captured the old record before the first arm.
        if live_turn.get("stop_control_msg_id"):
            return ""
        # The canonical drive: an inline turn runs on the main data root, and
        # its loop drains that root's owner mailbox (the same root custody
        # settles the intent on).
        from ouroboros.host_notice import phrase
        text, said = phrase("finalization_grace", "The owner stopped chat turn {task_id}; it ends at its next "
                            "step without further work.", task_id=task_id)
        control_id = request_finalization_grace(
            pathlib.Path(q.DRIVE_ROOT), task_id, REASON_OWNER_STOPPED_DIRECT_TURN,
            chat_id=int(live_turn.get("chat_id") or 0), stamp=int(time.time()),
            control_msg_id=f"inline-stop:{task_id}", once=True,
            toast=(f"⏹ {text}", said),
            quiet=not deliver,
        )
        armed_here = bool(control_id)
        return control_id

    # Atomic against the turn's own completion (its admission lock): a turn
    # that ended first gets no control and no toast.
    if workers.arm_direct_chat_turn(task_id, _write_control) is None:
        return DIRECT_TURN_STOP_GONE
    if not armed_here:
        return DIRECT_TURN_STOP_LIVE  # a custody sweep can observe exit or retry the same arm
    deadline = time.monotonic() + float(get_direct_turn_stop_wait_sec())
    while workers.direct_chat_turn(task_id) is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    return DIRECT_TURN_STOP_LIVE if workers.direct_chat_turn(task_id) is not None else DIRECT_TURN_STOP_ENDED


__all__ = ["DIRECT_TURN_STOP_ENDED", "DIRECT_TURN_STOP_GONE", "DIRECT_TURN_STOP_LIVE", "EXECUTOR_INLINE_CALL",
           "EXECUTOR_INLINE_DEGRADED", "InlineCarrier", "InlineExecutorUnavailable", "arm_inline_stop", "inline_executors_fact", "inline_vitals", "refused_carrier_reason",
           "run_inline_turn", "start_inline_turn", "stop_direct_chat_turn"]
