"""The conversation lane: pool slots that carry the mind's foci, their reserved spare, and admission.

Owner Main/room turns, consciousness wakes, Presence bodies and the auto-resume
turn execute in worker processes like any task, but they are admitted by routing
(never through PENDING), hold no folder lane and sit outside the owner's cap
(``OUROBOROS_MAX_WORKERS``), the memory admission of project processes and the
readiness-exhaustion fence. Their slots live in the same ``WORKERS``
table as project workers with ``lane="conversation"``, so health, custody, Panic
and quiescence retirement iterate every slot alike; the project fences filter by lane.
My human's own turn that a stop door, a Resume or its own sleep returns to the queue
(``resumes_on_lane``) is assigned from PENDING like queued work, onto this lane's carrier.

Admission (``admit_turn``, under Q and the repo-writer gate lock the caller holds)
writes the RUNNING row first — ``execution_owner.kind="direct"`` is the origin,
``lane="conversation"`` and ``executor`` the carrier — and marks the queue; the row
is ``_unpublished`` until its admission barrier lands. Q spans memory only: the
caller releases its admission transaction, then ``dispatch_admitted_turn`` runs the
barrier outside Q (``publish_awaiting_rows``) and, under Q again, hands the turn to
the ready spare when one is idle, else to the disclosed degraded executor on a
physical fact; otherwise the row awaits a carrier and ``reconcile_conversation_lane``
dispatches it on the tick that has one. No carrier holds a row that is not on disk.
A row admitted ``reserved`` (a live call's: ``inline_carrier.run_inline_turn``) awaits no
carrier at all: it is ``_inline_bind`` from its admission until ``start_inline_turn``
binds it, and no dispatch door passes it to a carrier or the degraded executor meanwhile.
The carrier runs the turn through the same ``handle_task`` path as any task; its
frames carry chat and lineage by value (``log_addressing``), its phases reach the
census as ``direct_turn_phase`` frames, and its owner waits use the pooled protocol.

Capacity (owner decision 4A): the pool's one quiescent spare is the lane's. This
module keeps exactly one idle READY carrier warm beyond the turns still awaiting
one, replenishes it when a turn claims it, retires acknowledged surplus through
the existing quiescence probe and never spawns while the repo-writer gate is
closed (a fresh carrier would import a conflicted tree; admission then takes the
disclosed degraded executor). No number bounds concurrent carriers: the bound is
spawn success, and the vitals show the carriers and each one's own RSS, reported
on its turn's heartbeat (``carrier_vitals``). Called from
``reconcile_worker_capacity`` under the lifecycle serializer, before the project
pool's own growth.
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any, Callable, Dict, List, Optional

from ouroboros.platform_layer import IS_MACOS
from ouroboros.task_carrier import EXECUTOR_WORKER, LANE_CONVERSATION
from supervisor.queue import _queue_lock

log = logging.getLogger(__name__)

# The lane keeps its spare only for a STARTED pool generation: ``spawn_workers`` arms it for the
# table it filled and a whole-table stop (Panic, Restart, a managed update) disarms it, so a
# stopped pool never grows a carrier behind its stop and a table built by hand starts no child.
_ARMED_TABLE: Any = None
_ARMINGS = [0]  # ``arm`` calls so far: ``WORKERS`` is one dict across generations, so its id dates no request
PREPARE_KEY = "_conversation_prepare"  # the carrier's first-step facts, consumed by prepare_conversation_task
# The last carrier spawn this generation could not make (the exception's name), cleared by a
# carrier that started: the physical fact the degraded executor reads (owner decision 2A).
_SPAWN_REFUSED = [""]
_SPAWN_RETRY_AT = 0.0
# The returned turns the last assignment pass found dispatchable with no idle carrier (``note_returns_waiting``).
_RETURNS_WAITING = [0]
# A refill whose caller does not wait for it (``request_replenish``): the arming it was asked under (None: nothing
# is asked) and the one thread that serves such requests while there are any.
_REFILL: Dict[str, Any] = {"asked": None, "thread": None}
_REFILL_LOCK = threading.Lock()


def spawn_refusal() -> str:
    return _SPAWN_REFUSED[0]


def arm(table: Any) -> None:
    """Arm replenishment for ``table`` (the live ``WORKERS`` dict); ``None`` disarms.

    A generation starts with no spawn refusal or waiting return on record: both belong to the generation
    that observed them."""
    global _ARMED_TABLE, _SPAWN_RETRY_AT
    _ARMED_TABLE = id(table) if table is not None else None
    _ARMINGS[0] += 1
    _SPAWN_REFUSED[0] = ""
    _SPAWN_RETRY_AT = 0.0
    _RETURNS_WAITING[0] = 0


def armed() -> bool:
    return _ARMED_TABLE is not None and _ARMED_TABLE == id(_pool().WORKERS)


def has_dispatch_tick() -> bool:
    """Under Q: only a started pool with a member revisits waiting turns."""
    from supervisor.worker_pool_lifecycle import pool_member_count

    return armed() and bool(pool_member_count())


def _pool():
    """The parent module, read at call time (the owner-approved D18/D33 mechanical exception)."""
    from supervisor import workers

    return workers


def conversation_row(meta: Any) -> bool:
    """A RUNNING row the conversation lane admitted (its carrier may be awaited, a worker or inline)."""
    return isinstance(meta, dict) and meta.get("lane") == LANE_CONVERSATION


def awaiting_presence_row(meta: Any) -> bool:
    """Under Q: a lane Presence row this Host admitted (``admit_turn``) still awaiting its carrier (#3149)."""
    from ouroboros.task_carrier import execution_owner

    return (conversation_row(meta) and meta.get("worker_id") is None
            and execution_owner(meta.get("task")).get("kind") == "presence")


def failed_boot_presence_intake(meta: Any) -> bool:
    """Under Q: a first Host turn still without a carrier after pool startup failed."""
    return (not armed() and bool(spawn_refusal()) and awaiting_presence_row(meta)
            and meta.get("attempt") == 1 and not meta.get("_inline_bind")
            and bool((meta["task"].get("_presence_run") or {}).get("request_waits")))


def lane_carriers(pool: Any = None) -> list:
    """Every conversation carrier that is a custodied worker process."""
    from supervisor.worker_pool_lifecycle import is_worker_slot, lane_slots

    return [slot for slot in lane_slots(pool) if is_worker_slot(slot)]


def idle_carriers(pool: Any = None) -> list:
    """Under Q: the READY idle lane carriers nothing else holds, in slot order."""
    from supervisor.worker_pool_lifecycle import worker_ready

    return [slot for slot in lane_carriers(pool)
            if slot.busy_task_id is None and worker_ready(slot) and not slot.retiring
            and getattr(slot, "active_capacity", True)]


def carrier_rss() -> Dict[str, Any]:
    """In a carrier: its own resident size now, measured in-process (``update_generation_facts._rss``:
    psutil's current figure where it ships, else the lifetime peak, labelled); {} when unobserved. With it, the size this
    turn's memory-view job measured of itself (``memory_view_job.LAST_JOB``; none before it ended): that job is gone by
    now, so no process's size holds what a start takes while it reads (``pool_admission.view_job_size``)."""
    try:
        from ouroboros.update_generation_facts import _rss

        rss, measure = _rss()
    except Exception:
        return {}
    job = getattr(sys.modules.get("ouroboros.memory_view_job"), "LAST_JOB", {}).get("peak_bytes")
    return {"rss_bytes": int(rss), "rss_measure": measure,
            **({"view_job_bytes": job} if type(job) is int else {})} if rss is not None else {}


_READING_LOCK = threading.Lock()  # a worker's own size readings, one at a time (``_reading``)


def _reading(**facts: Any) -> Dict[str, Any]:
    """In a worker on macOS: its own size read now (``carrier_rss``) with ``facts``, named for this process and marked
    with the moment of its read (``at``), taken just before it under one short lock of this process: its beat thread
    and its task thread mark their readings in the order they read, so neither a thread switched out between mark and
    read or after the read, nor a late delivery, puts an earlier reading after a later one. {} when unobserved."""
    with _READING_LOCK:
        at, sample = time.monotonic(), carrier_rss()  # monotonic, not the wall clock: compared within one process only
    return {**sample, **facts, "pid": os.getpid(), "at": at} if sample else {}


def loaded_rss(phase: str) -> Dict[str, Any]:
    """In a worker on macOS (the only admission that reads it, ``pool_admission.loaded_size``): its own size measured
    now, once its task's working context is in it (``phase`` a Main call's, ``requested`` on, or a review lease's jump
    there; read by the caller before this measures: ``worker_chat_lane.TurnPhaseFrames``), marked ``loaded``, named
    for this process and with the moment of its read (``_reading``). ``context_built`` is too early: a cold resume
    passes it on its rebuilt opening, before the loop restores the saved transcript. {} before that and on other
    platforms, which keep their heartbeat sizes alone."""
    from supervisor.active_activity import CALL_PHASES

    return _reading(loaded=True) if IS_MACOS and phase in CALL_PHASES else {}


def beat_rss(phase_generation: str) -> Dict[str, Any]:
    """In a worker: the size riding its task's heartbeat (``log_addressing.TurnEventQueue.stamp``). On macOS it also
    names this process, the physical handoff its endpoint was made for (the dispatcher's ``phase_generation``, by
    value) and the moment of its read (``_reading``), so the server never credits it to another process, task or
    handoff, nor orders it by delivery or the wall clock (``note_carrier_rss``). Other platforms keep the plain size."""
    return _reading(phase_generation=str(phase_generation or "")) if IS_MACOS else carrier_rss()


def _holds(slot: Any, sample: Dict[str, Any], task_id: str) -> bool:
    """Whether a report names the process in ``slot`` and that slot holds its task now (held slot identity)."""
    return (type(sample.get("pid")) is int and sample["pid"] == getattr(getattr(slot, "proc", None), "pid", None)
            and bool(task_id) and getattr(slot, "busy_task_id", None) == task_id)


def note_carrier_rss(slot: Any, sample: Any, task_id: str = "", at: Any = None, generation: Any = "") -> None:
    """Record a worker heartbeat for vitals. A macOS report also reaches admission under Q
    after the caller resolves its current RUNNING row and its process and handoff match."""
    if slot is None or not isinstance(sample, dict) or type(sample.get("rss_bytes")) is not int:
        return
    report = {"rss_bytes": sample["rss_bytes"], "rss_measure": str(sample.get("rss_measure") or ""),
              "task_id": str(task_id or ""), "at": at if type(at) in (int, float) else None}
    if "pid" not in sample:
        slot.rss = report
        _note_view_job(slot, sample)
        return
    from supervisor.pool_admission import note_beat

    generation = str(generation or "")
    if (_holds(slot, sample, report["task_id"]) and sample.get("phase_generation") == generation
            and type(sample.get("at")) in (int, float)):
        note_beat(slot, {**report, "pid": sample["pid"], "phase_generation": generation, "at": sample["at"]})
        _note_view_job(slot, sample)


def _note_view_job(slot: Any, sample: Dict[str, Any]) -> None:
    """Under the checks of the reading it rode (its process, task and handoff): keep the largest a memory-view job of
    this process measured of itself (a helper's small read after a full one lowers no price), by the read's own time."""
    size, at, prior = sample.get("view_job_bytes"), sample.get("at"), getattr(slot, "view_job", None)
    if type(size) is not int or (prior and prior["pid"] == sample.get("pid") and type(at) in (int, float)
                                 and type(prior["at"]) in (int, float) and at <= prior["at"]):
        return
    if prior and prior["pid"] == sample.get("pid"):
        size = max(size, prior["bytes"])
    slot.view_job = {"bytes": size, "pid": sample.get("pid"), "at": at}


def note_loaded_rss(slot: Any, sample: Any, task_id: str = "", generation: Any = "") -> None:
    """Under Q: retain this process's latest genuine first-call reading, even when it is smaller.
    The phase handler has already matched the execution. Compare read times across its handoffs."""
    if not (slot is not None and isinstance(sample, dict) and _holds(slot, sample, str(task_id or ""))
            and sample.get("loaded") is True and type(sample.get("rss_bytes")) is int
            and type(sample.get("at")) in (int, float)):
        return
    prior = getattr(slot, "loaded_rss", None)
    if prior and prior["pid"] == sample["pid"] and sample["at"] <= prior["at"]:
        return
    slot.loaded_rss = {"rss_bytes": sample["rss_bytes"], "rss_measure": str(sample.get("rss_measure") or ""),
                       "pid": sample["pid"], "task_id": str(task_id or ""), "phase_generation": str(generation or ""),
                       "at": sample["at"]}
    _note_view_job(slot, sample)  # this control frame can arrive before the beat that names the build's job


def carrier_vitals() -> Dict[str, Any]:
    """The lane's carriers for the vitals (owner decision 4A: no number bounds them; the vitals show their
    count and RSS): how many, how many idle, and each one's last own report in MiB, in slot order (None
    before its first turn's heartbeat). A section of the per-minute ``supervisor_load`` row; memory only."""
    slots = dict(_pool().WORKERS)  # one copy: a spawn on another thread never breaks the read
    carriers = lane_carriers(slots)
    reports = [getattr(slot, "rss", None) or {} for slot in carriers]
    return {"carriers": len(carriers), "idle": len(idle_carriers(slots)),
            "rss_mib": [report["rss_bytes"] // 1048576 if report else None for report in reports],
            "rss_measure": sorted({report["rss_measure"] for report in reports if report})}


def owner_turn(task: Dict[str, Any]) -> bool:
    """A turn the reserved spare is for: the owner's Main or room turn (and its auto-resume) and a Presence
    turn a correspondent waits on (FINAL_PLAN §3: the spare is the conversation lane's). A consciousness wake
    is not (owner decision 4A, packet A6): it takes another idle carrier or starts its own."""
    from ouroboros.consciousness_authority import wake_cause

    return not wake_cause(task.get("metadata"))


def ready_idle_carrier(*, for_owner: bool = True) -> Any:
    """Under Q: a READY idle lane carrier for this turn, or None.

    Only an ``owner_turn`` may take the last carrier, so the owner's next turn never waits behind a wake.
    """
    idle = idle_carriers()
    if not idle:
        return None
    if for_owner or len(idle) > 1:
        return idle[0]
    return None


def awaiting_turns(*, include_reserved: bool = False) -> List[Dict[str, Any]]:
    """Under Q: the lane's RUNNING rows awaiting a carrier (none holds them yet), oldest first.

    A row reserved for the inline executor that admitted it (``_inline_bind``) awaits none: no door here
    hands it out. Only the update checks reservations too, until their caller binds or withdraws them."""
    from supervisor.restart_retention import RETAINED_FOR_BOOT

    rows = [meta for meta in _pool().RUNNING.values()
            if conversation_row(meta) and meta.get("worker_id") is None and not meta.get(RETAINED_FOR_BOOT)
            and (include_reserved or not meta.get("_inline_bind"))
            and not meta.get("presence_handoff_refusal")
            and not isinstance(meta.get("_terminal_file_recovery"), dict)]
    return sorted(rows, key=lambda meta: float(meta.get("started_at") or 0.0))


def _placement_waiting(meta: Dict[str, Any]) -> bool:
    """Under Q: a Preparing turn whose binding or execution tuple cannot be handed off yet."""
    from ouroboros.project_placement import placement_blocked

    return bool(meta.get("_placement_retry") or placement_blocked(_pool().DRIVE_ROOT, meta["task"]))


_STOPS_READ: tuple = (None, ({}, []))
_STOP_PROJECTION_UNREADABLE = object()


def _stop_projection_identity() -> tuple:
    from ouroboros.cancel_intents import _intents_path_read
    from ouroboros.utils import file_identity

    path = _intents_path_read(_pool().DRIVE_ROOT)
    try:
        return path, file_identity(path.stat())
    except FileNotFoundError:
        return path, None
    except OSError:
        return path, _STOP_PROJECTION_UNREADABLE  # the canonical reader discloses the failure


def _held_by_a_stop(rows: List[Dict[str, Any]], *, projection: tuple | None = None) -> set:
    """The awaiting rows a Stop owns (custody settles them), read only while turns await a carrier.

    The cancel-intent projection is read as every behaviour read is (the watchdog's enforcement read): fail-soft
    with disclosure. An intent and a quarantined intent row hold their own task; an unreadable projection, which
    no Stop can be minted into, holds none and is disclosed (``disclose_corruption``, and a warning here) rather
    than holding every turn silently until someone repairs it. Parsed once per file identity: a quiet pass stats.
    """
    global _STOPS_READ
    ids = {str(meta["task"].get("id") or "") for meta in rows}
    if not ids:
        return set()
    from ouroboros.cancel_intents import read_active_intents

    identity = _stop_projection_identity() if projection is None else projection
    if projection is None and identity[1] is None:
        # The tick already proved absence; do not open a missing projection under Q.
        _STOPS_READ = (None, ({}, []))
        return set()
    cached_identity, read = _STOPS_READ
    if cached_identity != identity or identity[1] is _STOP_PROJECTION_UNREADABLE:
        read = read_active_intents(_pool().DRIVE_ROOT, disclose_corruption=True)
        if read[1] is None:
            log.warning("cancel intents unreadable: awaiting conversation turns start without the Stops it held")
        _STOPS_READ = identity, read
    intents, unseen = read
    return ids & (set(intents) | set(unseen or ()))


def publish_awaiting_rows() -> bool | None:
    """Outside Q: publish the lane rows awaiting their first carrier.

    Only True clears their marks. False means a failed write; None preserves a prior queue or names no queue.
    A moved crash retry publishes its readmitted tuple, not the obsolete tuple its dead actor held.
    The capture covers rows collected before the barrier, never a newer placement or row admitted meanwhile.
    """
    from ouroboros.project_placement import applied_placement, submit_preparing_placement_retry
    from supervisor import queue

    with _queue_lock:
        pending = [(meta, applied_placement(meta["task"])) for meta in _pool().RUNNING.values()
                   if conversation_row(meta) and meta.get("_unpublished")
                   and (int(meta.get("attempt") or 1) == 1 or not _placement_waiting(meta))]
        moved = [meta for meta in _pool().RUNNING.values() if meta.get("_placement_retry")]
    for meta in moved:
        submit_preparing_placement_retry(_pool().DRIVE_ROOT, _pool().RUNNING, meta)
    if not pending:
        return True
    published = queue.publish_queue_snapshot(reason="conversation_turn_admitted")
    if published is not True:
        log.warning("Conversation turns %s have no confirmed queue publication: no carrier holds them",
                    [str(meta["task"].get("id") or "") for meta, _ in pending])
        return published
    with _queue_lock:
        for meta, stamp in pending:
            if applied_placement(meta["task"]) == stamp:
                meta.pop("_unpublished", None)
    return True


class ConversationAdmissionUnconfirmed(RuntimeError):
    """A first intake did not start; an exact Presence resend may first need to check its withdrawal."""

    def __init__(self, message: str | None = None, *, template: str = ""):
        from ouroboros.host_notice import phrase
        self.notice = {}
        if message is None:
            message, self.notice = phrase("conversation_admission_unconfirmed", template or
                                          "The queue write could not be confirmed; the turn did not start.")
        super().__init__(message)


def _still_awaits_dispatch(task_id: str, meta: Dict[str, Any]) -> bool:
    """Under Q: this exact row still awaits a carrier, with no inline reservation."""
    return (_pool().RUNNING.get(task_id) is meta and meta.get("worker_id") is None and not meta.get("_inline_bind"))


def awaiting_retry_source(task_id: str, meta: dict) -> dict | None:
    """Under Q: freeze a published direct retry for an off-lock source check. A handoff or move invalidates the read."""
    from copy import deepcopy
    from ouroboros.owner_wait import governing_continuation
    from ouroboros.project_placement import applied_placement
    from ouroboros.terminal_time import execution_owner_attempt
    from supervisor import queue

    if (not conversation_row(meta) or "worker_id" not in meta or not _still_awaits_dispatch(task_id, meta)
            or task_id in queue.ADMISSION_RESERVATIONS or meta.get("_unpublished") or meta.get("executor")
            or "dispatched_at" in meta or "_terminal_file_recovery" in meta or meta.get("presence_handoff_refusal")
            or not meta.get("phase_generation") or _placement_waiting(meta)):
        return None
    task, attempt = meta["task"], meta.get("attempt")
    owner, recovery = task.get("_execution_owner"), task.get("_working_recovery")
    if (task.get("id") != task_id or type(attempt) is not int or attempt < 2
            or type(task.get("_attempt")) is not int or task["_attempt"] != attempt
            or execution_owner_attempt(task_id, owner) != attempt or owner.get("kind") != "direct"
            or owner.get("lane") != LANE_CONVERSATION or owner.get("executor") != EXECUTOR_WORKER
            or governing_continuation(task) != "working" or not isinstance(recovery, dict)
            or recovery.get("cause") != "worker_crash" or recovery.get("source_task_id") != task_id):
        return None
    return {"id": task_id, "_attempt": attempt, "_working_recovery": deepcopy(recovery),
            "phase_generation": meta["phase_generation"], "placement_applied_at": applied_placement(task)}


@contextmanager
def binding_queue(gate: tuple | None = None):
    """Hold Q for handoff. Only an assisted start also needs the marker writer's lock.

    Resolver admission can write the marker under Q. Never wait for either lock
    while holding the other, and release Q before unlocking the file.
    """
    from supervisor import git_ops
    from supervisor.worker_chat_lane import conversation_admitted_during_update

    if gate is None:
        gate = _pool().repo_writer_admission_fact(quiz=True)
    if gate[0] and conversation_admitted_during_update(gate[0], gate[1:]):
        with ExitStack() as locks:
            try:
                locks.enter_context(git_ops.bootstrap_transition_lock(timeout_sec=0))
            except (git_ops.BootstrapTransitionBusy, OSError):
                pass
            else:
                gate = _pool().repo_writer_admission_fact(quiz=True)
                if _queue_lock.acquire(False):
                    locks.callback(_queue_lock.release)
                    yield gate
                    return
        gate = ("managed_update_tx:busy", "", {})  # ordinary refusal and reservation cleanup under Q
    with _queue_lock:
        yield gate


def binding_allowed(gate: tuple | None, *, host: bool = False) -> bool:
    """Under Q then the writer lock, through the put or registry entry. Publication released both.

    The durable marker was read outside Q. A later local closure wins even if Apply has
    already found the registry empty. Only the matching assisted resolver may admit chat.
    """
    from supervisor.worker_chat_lane import owner_conversation_gate_open

    latch = _pool()._repo_writer_gate_reason
    if stopping(host=host) or latch and (gate is None or latch != gate[0]):
        return False
    return gate is None or owner_conversation_gate_open(gate)


def prepare_waiting_project(root, task: dict) -> None:
    """A queued opening needs its original Project basis even when Hurry already wrote its first card."""
    if pid := task.get("project_id"):
        from ouroboros.project_admission import project_admission_view
        from ouroboros.workspace_admission import room_lens_applies

        # A move supersedes the admitted opening. Only an uncaptured default still needs fencing at append.
        basis = (task.get("_project_admission") or (task.get(PREPARE_KEY) or {}).get("project")
                 or project_admission_view(root, pid, frozen=not room_lens_applies(task)))
        if basis["project"]["chat_id"] != task["chat_id"]:
            raise ValueError("The Project does not match the opening's room.")
        task["_project_admission"] = basis


def prepare_detached_projects(queue, missing: list) -> None:
    """Pin the choice before the pool compares folders. Even if binding fails again,
    the worker's room lens must use that choice, including an explicit No folder."""
    from ouroboros.project_admission import PROJECT_ACTIVE, returned_basis
    from ouroboros.project_lease import needs_turn_project
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import load_task_result

    root, choices = queue.DRIVE_ROOT, []
    for row, draft in missing:
        try:
            # A provisional legacy stamp cannot displace a real opening or the carrier's own choice.
            draft.pop("_project_admission", None)
            if not (draft.get(PREPARE_KEY) or {}).get("project"):
                # A carrier's frame may be missing even when its own attempt recorded the choice.
                with acquisition_budget(0):
                    stored = load_task_result(root, draft["id"], strict=True, body_only=True) or {}
                draft.update(returned_basis(draft, stored, draft.get("_attempt", 1)))
            prepare_waiting_project(root, draft)
            basis = draft["_project_admission"]
            if not needs_turn_project(draft) and basis["project"]["lifecycle"] == PROJECT_ACTIVE:
                choices.append((row, draft, {**basis, "frozen": True}))
        except Exception:
            log.debug("Detached turn %s waits for its Project choice", draft.get("id"), exc_info=True)
    with queue._queue_lock:
        pending = set(map(id, queue.PENDING))
        for row, draft, basis in choices:
            if (id(row) in pending and not row.get("_launch_claim") and needs_turn_project(row)
                    and all(row.get(k) == draft.get(k) for k in ("id", "_attempt", "project_id", "chat_id"))
                    and row.get(PREPARE_KEY) is draft.get(PREPARE_KEY)):
                row["_project_admission"] = basis


def _unstarted_opening(task: dict, reads: ExitStack) -> bool:
    """Prepare a copy and hold its admission reads until the queue takes the turn."""
    from ouroboros.store_bindings import projection
    from ouroboros.task_results import load_task_result
    from supervisor import queue, update_quiz_turn
    from supervisor.worker_chat_lane import _deferred_quiz_source

    root = queue.DRIVE_ROOT
    prepare_waiting_project(root, task)  # even the first card read can meet contention
    if _deferred_quiz_source(task["metadata"]):
        if update_quiz_turn.WINDOW not in task["metadata"]:
            update_quiz_turn.remember_answer(root, task, update_quiz_turn._opening(root, task))
    elif load_task_result(root, task["id"], strict=True):
        return False  # ordinary words keep the existing result's own return rules
    reads.enter_context(queue.prepared_root_billing(task, resolved=queue.read_root_billing(task)))
    projection(root)  # surface any error cached by bindings_before_q before the append
    return True


def queue_unstarted_turns() -> None:
    """Before Restart takes its list, give first owner turns still awaiting handoff to the saved queue.

    In particular, a resolver can finish during publication. No worker has the turn, so there may
    be no task record or checkpoint to return. Only the live row proves this, never an old snapshot.
    A move fences dispatch, not custody: it finishes on the current row, and the chooser readmits
    an unapplied binding before launch. A tuple already applied here must be copied intact.
    A Stop arriving during transfer follows the id into PENDING. Restart selection and dispatch
    check it there, so changes to other tasks' Stops cannot invalidate the transfer.
    A busy preparation gets one immediate probe per turn, separate from the move. The queue
    alone decides the outcome once an append or receipt might have landed.
    """
    from ouroboros.project_placement import applied_placement
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.store import StoreBusy, acquisition_budget
    from ouroboros.usage_ledger import BillingAuthorityBusy
    from supervisor import queue
    from supervisor.workspace_preparation import store_contention

    if _queue_lock._is_owned() or not queue.owns_live_queue(_pool().DRIVE_ROOT):
        return
    with _queue_lock:
        waiting = [meta for meta in awaiting_turns()
                   if meta.get("fresh_identity") and meta["attempt"] == 1
                   and not meta["task"].get("admission_author") and resumes_on_lane(meta["task"])]
    for meta in waiting:
        tid = meta["task"]["id"]
        try:
            def current(row):
                return (not panic_termination_requested() and _still_awaits_dispatch(tid, meta)
                        and applied_placement(row) == applied_placement(meta["task"]))

            moved = False
            prior = None
            while True:
                if panic_termination_requested():
                    return
                with _queue_lock:
                    if not _still_awaits_dispatch(tid, meta):
                        break
                    live = meta["task"]
                    task = dict(live, drive_root=str(queue.DRIVE_ROOT), metadata=dict(live.get("metadata") or {}))
                # A probe must present the original default (even no folder) to the
                # queue's guard. A move brings its own complete execution tuple.
                if prior is not None and "_project_admission" in prior and applied_placement(prior) == applied_placement(task):
                    task["_project_admission"] = prior["_project_admission"]
                with ExitStack() as reads:
                    try:
                        with acquisition_budget(0) if prior is not None else nullcontext():
                            if tid in _held_by_a_stop([meta]) or not _unstarted_opening(task, reads):
                                break
                    except (StoreBusy, BillingAuthorityBusy) as busy:
                        ledger_busy = isinstance(busy, BillingAuthorityBusy) and busy.rollback_confirmed is True
                        if prior is not None or not (store_contention(busy) or ledger_busy):
                            raise
                        prior = task
                        continue  # reread the exact row, Stop and Panic without another store wait
                    saved = queue.enqueue_with_admission_receipt(task, durable=True, prepare_admission=current,
                                                                 transfer_from=meta)
                if (not moved and saved.get("_admission_never_admitted")
                        and saved.get("_admission_blocked") == "admission_preparation_failed"):
                    moved = True  # the task can acquire its immutable Project binding once
                    continue
                if saved.get("_admission_blocked") or saved.get("_admission_uncertain"):
                    log.warning("Restart could not confirm the queued opening of turn %s", tid)
                break
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            log.warning("Restart could not save the opening of turn %s", tid, exc_info=True)


def retry_after_update_refusal() -> None:
    """After admission reopens, retry published turns that have no pool tick.

    Publication still in progress has its own dispatcher. An unarmed Host answers
    Presence itself, including withdrawal on refusal. Never take over that answer.
    """
    with _queue_lock:
        if _pool().repo_writer_gate_held() or stopping() or has_dispatch_tick():
            return
        waiting = [meta for meta in awaiting_turns() if not meta.get("_unpublished")
                   and (armed() or not awaiting_presence_row(meta))]
    for meta in waiting:
        try:
            dispatch_admitted_turn(meta, after_reopen=True)
        except Exception:
            log.warning("Conversation turn %s still awaits handoff after update refusal", meta["task"]["id"], exc_info=True)


def dispatch_admitted_turn(meta: Dict[str, Any], *, after_reopen: bool = False) -> None:
    """Outside Q, once the admission transaction released it: the barrier, then this turn's carrier.

    Under Q again the row takes a ready idle carrier, else the disclosed degraded executor on a physical
    fact (``worker_chat_lane._degrade_if_no_carrier_can_start``); a failed boot's first Presence intake
    withdraws here on thread refusal, while other ``InlineExecutorUnavailable`` errors propagate.
    A row a Stop took, one already held or reserved for its own executor is left in place.
    An armed lane retries a failed write; first intake reports a refusal
    when the saved queue must be kept or, without a retrying lane, the write or Stop check cannot be confirmed.
    A crash retry or a published row revisited after reopening is already owned and stays put on uncertainty.
    """
    from supervisor import queue
    from supervisor.inline_carrier import InlineExecutorUnavailable
    from supervisor.queue_publication import mark_dirty_locked
    from supervisor.worker_chat_lane import _degrade_if_no_carrier_can_start

    published = None if after_reopen else publish_awaiting_rows()
    task_id = str(meta["task"].get("id") or "")
    with _queue_lock:
        if not _still_awaits_dispatch(task_id, meta) or meta.get("presence_handoff_refusal"):
            return
        retry_owned = after_reopen or int(meta.get("attempt") or 1) > 1
        if meta.get("_unpublished") and (retry_owned or (armed() and published is not None)):
            return

    # Read Stop rows off Q (including a previously absent file); recheck only the stamp under Q.
    # An armed lane can revisit a changed stamp. A first intake with no such lane
    # rereads once instead: the change may belong to an unrelated task.
    for _ in range(2):
        projection = _stop_projection_identity()
        if task_id in _held_by_a_stop([meta], projection=projection):
            return
        with binding_queue() as gate:
            if not _still_awaits_dispatch(task_id, meta):
                return
            if _stop_projection_identity() != projection:
                if retry_owned or armed():
                    return
                continue
            if meta.get("_unpublished"):
                if retry_owned or (armed() and published is not None):
                    return
                if failed_boot_presence_intake(meta):
                    meta["presence_handoff_refusal"] = "conversation_turn_unpublished"
                    break
                _pool().RUNNING.pop(task_id)
                mark_dirty_locked("conversation_turn_unpublished")
                raise ConversationAdmissionUnconfirmed()
            if _placement_waiting(meta):
                return  # still Preparing: this actor has not entered a carrier or the inline fallback
            slot = ready_idle_carrier(for_owner=owner_turn(meta["task"]))
            if slot is not None and hand_to_carrier(meta, slot, gate=gate):
                return
        try:
            _degrade_if_no_carrier_can_start(meta, gate=gate)
            return
        except InlineExecutorUnavailable:
            with _queue_lock:
                if not _still_awaits_dispatch(task_id, meta):
                    return
                if not failed_boot_presence_intake(meta):
                    raise
                meta["presence_handoff_refusal"] = "presence_turn_not_started"
                break
    else:
        reason = "conversation_turn_stop_projection_changed"
        if task_id in _held_by_a_stop([meta]):
            return
        with _queue_lock:
            if not _still_awaits_dispatch(task_id, meta) or armed() or int(meta.get("attempt") or 1) > 1:
                return
            if not failed_boot_presence_intake(meta):
                _pool().RUNNING.pop(task_id)
                mark_dirty_locked(reason)
            else:
                meta["presence_handoff_refusal"] = reason
                reason = ""
        if reason:
            if published is True and queue.owns_live_queue(_pool().DRIVE_ROOT):
                queue.publish_queue_snapshot(reason=reason)
            raise ConversationAdmissionUnconfirmed(template="Stops changed during admission; the turn did not start.")
    withdraw_refused_presence_intake(meta)


def withdraw_refused_presence_intake(meta: dict) -> None:
    """An exact first intake which cannot launch: a saved Stop wins, otherwise release it for a same-event retry.

    Only try Q under the sidecar, and read the projection before taking Q. A miss keeps this row
    stoppable and unlaunchable; the next request for the same event rechecks only its withdrawal.
    """
    from ouroboros.cancel_intents import cancellation_projection_lock, read_active_intents
    from supervisor import queue
    from supervisor.queue_publication import mark_dirty_locked

    task_id = str(meta["task"]["id"])
    root = _pool().DRIVE_ROOT
    reason = meta["presence_handoff_refusal"]
    for _ in range(2):
        try:
            with cancellation_projection_lock(root, wait=False):
                intents, unseen = read_active_intents(root, disclose_corruption=True)
                if task_id in intents:
                    break  # only the existing cancellation owner may retire it
                if unseen is None or task_id in unseen:
                    raise ConversationAdmissionUnconfirmed("Stop could not be checked; the turn did not start. Retry the same event.")
                if not _queue_lock.acquire(blocking=False):
                    continue
                try:
                    if not _still_awaits_dispatch(task_id, meta):
                        break  # a concurrent Stop took the exact row; observe it below
                    _pool().RUNNING.pop(task_id)
                    mark_dirty_locked(reason)
                finally:
                    _queue_lock.release()
            if not meta.get("_unpublished") and queue.owns_live_queue(root):
                queue.publish_queue_snapshot(reason=reason)
            raise ConversationAdmissionUnconfirmed("The turn did not start; retry the same event.")
        except OSError as exc:
            raise ConversationAdmissionUnconfirmed("The unstarted turn is still held; retry the same event.") from exc
    else:
        raise ConversationAdmissionUnconfirmed("The unstarted turn is still held; retry the same event.")
    if queue.owns_live_queue(root):
        queue.drive_cancel_intent_scope(task_id)  # if present, the saved intent is the only authority to settle
    raise ConversationAdmissionUnconfirmed("The unstarted turn's custody is unresolved; retry the same event.")


def take_awaiting_turn(task_id: str) -> Any:
    """Under Q: a Stop's custody takes a lane turn no carrier holds yet out of RUNNING, as it takes a PENDING row.

    No process exists, so custody settles it typed ``cancelled`` with its pre-start cost and publishes its
    ``task_done``; the turn never reaches a carrier. None for a held row or no lane row (the kill path's)."""
    meta = _pool().RUNNING.get(str(task_id))
    if (not conversation_row(meta) or meta.get("worker_id") is not None
            or isinstance(meta.get("_terminal_file_recovery"), dict)):
        return None
    return _pool().RUNNING.pop(str(task_id))


def live_turn_count() -> int:
    """Under Q: the owner's live conversation turns (the census at entry, the auto-resume gate): the lane's rows and
    the inline executors' registered actors, as base's registered direct actors were (its turns and wakes). A
    correspondent's Presence turn is its place's conversation, never the owner's."""
    from ouroboros.task_carrier import execution_kind
    from supervisor.active_activity import get_direct_activity_registry

    live = {tid for tid, meta in _pool().RUNNING.items()
            if conversation_row(meta) and execution_kind(meta.get("task") or {}) != "presence"}
    live.update(entry.activity_id for entry in get_direct_activity_registry().actors() if entry.kind != "presence")
    return len(live)


# ---------------------------------------------------------------------------
# admission
# ---------------------------------------------------------------------------

def admit_turn(task: Dict[str, Any], *, chat_id: int, client_message_id: str = "", quiet: bool = False,
               reply_expected: bool = False, reserved: bool = False, standalone_host: bool = False,
               opening_project: dict | None = None,
               claim: Optional[Callable[[Callable[[], dict]], dict | None]] = None) -> Dict[str, Any] | None:
    """Under Q and the repo-writer gate lock (the caller's): the RUNNING row, marked, awaiting its barrier.

    Durable intent before effects: the row is written here and published by ``dispatch_admitted_turn``
    (the caller's, outside Q) before the turn reaches any process; until then it is ``_unpublished``
    and no carrier or executor holds it. ``task`` is the admitted seed (id, chat, text, origin
    facts); the carrier layers attachments, Project binding, authority, contract
    and tool profile on it as its first step (``worker_chat_lane.prepare_conversation_task``).
    Returns the RUNNING meta; ``worker_id`` is None while the row awaits a carrier.
    ``reserved``: the caller binds the turn to its own inline executor (``inline_carrier.start_inline_turn``,
    which clears the mark); until then the row is ``_inline_bind``, awaiting no carrier, so the tick's lane
    pass in the barrier window hands it to none.
    A standalone Host keeps source custody in its own store, not a supervisor snapshot.
    ``claim``, for the own clock, guards just the prepared row's insertion and mark under Q; None refuses both.
    """
    from supervisor.queue_publication import mark_dirty_locked

    pool = _pool()
    task_id = str(task["id"])
    stamp_conversation_seed(task, client_message_id, quiet=quiet, reply_expected=reply_expected,
                            census={"direct_turns_at_entry": live_turn_count()})
    if opening_project is not None:  # admission fixes the folder choice, even no folder. The carrier still binds.
        task[PREPARE_KEY]["project"] = {**opening_project, "frozen": True}
    # The host-only fresh-identity mark rides the dispatched copy, never the published row.
    row_task = {key: value for key, value in task.items() if key != "_fresh_identity"}
    meta = _awaiting_row(row_task, attempt=1, client_message_id=client_message_id, reply_expected=reply_expected,
                         fresh_identity=task.get("_fresh_identity"))
    if not standalone_host:
        meta["_unpublished"] = True
    if reserved:
        meta["_inline_bind"] = True

    def publish():
        pool.RUNNING[task_id] = meta
        if not standalone_host:
            mark_dirty_locked("conversation_turn_admitted")  # barrier follows outside Q even without a tick
        return meta

    return publish() if claim is None else claim(publish)


def stamp_conversation_seed(task: dict, client_message_id: str, *, quiet: bool, reply_expected: bool,
                            census: dict) -> None:
    """The same first-step seed for a new carrier and for a proven-unstarted turn queued during Apply."""
    from ouroboros.task_status import execution_owner_record

    task.setdefault("root_task_id", str(task["id"]))
    origin = "presence" if task.get("_presence_turn") else "direct"
    task["_execution_owner"] = {**execution_owner_record(task.get("drive_root") or _pool().DRIVE_ROOT, task, origin),
                                "lane": LANE_CONVERSATION, "executor": EXECUTOR_WORKER}
    task[PREPARE_KEY] = {"admitted_at": time.time(), "quiet": bool(quiet), "reply_expected": bool(reply_expected),
                         "client_message_id": str(client_message_id or ""), "census": census}


def _awaiting_row(task: Dict[str, Any], *, attempt: int, client_message_id: Any, reply_expected: Any,
                  fresh_identity: Any) -> Dict[str, Any]:
    """The RUNNING meta of a lane turn no carrier holds yet (an admission, or a dead carrier's retry)."""
    now = time.time()
    return {"task": task, "worker_id": None, "started_at": now, "last_heartbeat_at": now, "last_progress_at": now,
            "budget_paused_sec": 0.0, "soft_sent": False, "attempt": int(attempt), "lane": LANE_CONVERSATION,
            "client_message_id": str(client_message_id or ""), "reply_expected": bool(reply_expected),
            # Fence buffered frames while the row is still waiting for a carrier.  A
            # physical handoff replaces this with another token immediately before
            # the task copy enters the worker queue.
            "fresh_identity": bool(fresh_identity), "phase_generation": uuid.uuid4().hex}


def readmit_after_crash(task: Dict[str, Any], prior: Dict[str, Any], *, placement: dict | None = None) -> Dict[str, Any]:
    """Under Q: a dead carrier's retry (the same id, its next attempt, saved work attached) returns to the lane.

    Never PENDING: the conversation's recovery is independent of the project pool's capacity and crash
    fuse (FINAL_PLAN §1). The row awaits a carrier again with the turn's own lane facts, marked here and
    published by the caller outside Q (``dispatch_admitted_turn``: a ready idle carrier takes it then, the
    disclosed degraded executor on a physical fact, otherwise the lane's reconcile hands it the next carrier,
    the dead slot's replacement among them). Until that barrier lands the retry is visibly unstarted, held
    from every carrier, as an admission's (``admit_turn``). An unapplied move, read ahead by the reaper, additionally
    holds that Preparing row for the same off-Q readmission as a moved first turn.
    """
    from supervisor.queue_publication import mark_dirty_locked

    # The retry is the attempt its owner names from here, as every assignment binds it: its first frame
    # (``task_started``), its addressed frames and a host terminal never claim the dead attempt's number.
    task["_execution_owner"] = {**dict(task.get("_execution_owner") or {}), "lane": LANE_CONVERSATION,
                                "executor": EXECUTOR_WORKER, "task_attempt": int(task.get("_attempt") or 1)}
    meta = _awaiting_row(task, attempt=int(task.get("_attempt") or 1), client_message_id=prior.get("client_message_id"),
                         reply_expected=prior.get("reply_expected"), fresh_identity=prior.get("fresh_identity"))
    meta["_unpublished"] = True
    if placement:
        meta["_placement_retry"] = placement["bound_at"]
    _pool().RUNNING[str(task["id"])] = meta
    mark_dirty_locked("conversation_turn_retried")
    return meta


def resumes_on_lane(task: Any) -> bool:
    """A queued row this lane carries again: an owner or agent-note room turn, returned by a stop door, a Resume
    or its own sleep (owner choice of 9 November 2026: the conversation path survives every permitted return), or a
    correspondent's turn a stop door returned (``presence_carrier.adopt_saved_records`` stamps this lane on it).

    The facts the host stamped, as ``conversation_lease.owner_conversation_key`` reads them for Main: the direct
    origin with the owner door's ingress or the host's admission author (neither a wake nor an auto-resume),
    this lane as its recorded carrier, any executor but a live call's. A Presence turn moved to a Project, a turn the
    mind sent to the pool (``detached_at``) and pooled work keep their project slot."""
    from ouroboros.dialogue_provenance import admission_note, is_presence_task, run_origin
    from ouroboros.presence_carrier import text_turn
    from ouroboros.task_carrier import EXECUTOR_INLINE_CALL, carrier_executor, execution_kind, execution_owner

    if not isinstance(task, dict):
        return False
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    presence = is_presence_task(task)
    return bool(execution_kind(task) == ("presence" if presence else "direct")
                and execution_owner(task).get("lane") == LANE_CONVERSATION
                and carrier_executor(task) != EXECUTOR_INLINE_CALL
                and (text_turn(metadata) if presence else run_origin(task)["owner_ingress"] or admission_note(task))
                and not (task.get("detached_at") or metadata.get("detached_at")))


def saved_opening(task: Any) -> bool:
    """My human's words a closed update or Restart door saved, their first step still owed: that turn reads the next
    words of its chat too, as an admitted one awaiting its carrier does (one author per conversation). A deferred card
    answer is its own (``update_quiz_turn``): a body that cannot read its interval keeps it held."""
    from ouroboros.answer_facts import WAITING_ANSWER_SEQ

    return (isinstance(task, dict) and bool(task.get(PREPARE_KEY)) and not task.get("admission_author")
            and WAITING_ANSWER_SEQ not in (task.get("metadata") or {}) and resumes_on_lane(task))


def saved_carrier(task: Dict[str, Any], drive_root: Any) -> Dict[str, Any]:
    """The carrier record a saved queued row lacks, from the same task's own result; else ``{}``. Never raises.

    A release before #2870 saved PENDING rows without ``_execution_owner``: my human's returned turn waiting in the
    queue then came back pooled. Only the row's own facts qualify it (direct, the owner door's ingress or its own
    admitted agent note, never Presence or detached), and only a positive record restores it: this task's conversation-lane direct carrier,
    undetached and not terminal, for the attempt the row carries (its saved work's or seed's, else its own; a first
    direct launch records 0 for 1, unmarked). No label or source is read as a carrier."""
    import pathlib

    from ouroboros.dialogue_provenance import admission_note, is_presence_task, run_origin
    from ouroboros.task_carrier import EXECUTORS
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, STATUS_CANCEL_REQUESTED, load_task_result
    from supervisor.task_admission import SEED_RETURN

    task_id = str(task.get("id") or "")
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    if ("_execution_owner" in task or task.get("_is_direct_chat") is not True or not task_id or is_presence_task(task)
            or task.get("detached_at") or metadata.get("detached_at")
            or not (run_origin(task)["owner_ingress"] or admission_note(task))):
        return {}
    source = next((v for v in (task.get("_working_recovery"), task.get(SEED_RETURN)) if isinstance(v, dict)), None)
    saved = task.get("_attempt") if source is None else source.get("from_attempt")
    try:
        stored = load_task_result(pathlib.Path(task.get("budget_drive_root") or drive_root), task_id, strict=True) or {}
    except Exception:
        log.warning("The saved carrier of %s is unreadable; its row returns as saved", task_id, exc_info=True)
        return {}
    owner, recorded = stored.get("execution_owner"), stored.get("task_attempt")
    if (not isinstance(owner, dict) or stored.get("task_id") != task_id or owner.get("task_id") != task_id
            or (source or {}).get("source_task_id", task_id) != task_id or stored.get("detached_at")
            or (owner.get("kind"), owner.get("lane")) != ("direct", LANE_CONVERSATION)
            or owner.get("executor") not in EXECUTORS or type(saved) is not int or type(recorded) is not int
            or owner.get("task_attempt") != recorded
            or stored.get("status") in _TRULY_TERMINAL_STATUSES | {STATUS_CANCEL_REQUESTED}):
        return {}
    first_direct = saved == 1 and recorded == 0 and "admitted_dispatch_attempt" not in stored
    if not (first_direct or recorded == saved and stored.get("admitted_dispatch_attempt") == saved):
        return {}
    return {"_execution_owner": dict(owner)}


def returned_row_facts(task: Dict[str, Any]) -> Dict[str, Any]:
    """Under Q: a returned turn's RUNNING facts once a carrier holds it (``worker_assignment._bind_running``): the
    lane's row shape (``_awaiting_row``) with its admission's client id and the owner door's reply fact. The fresh
    identity of its first admission does not return: it grants a later attempt nothing."""
    from supervisor.active_activity import reply_expected
    from supervisor.worker_chat_lane import _client_message_id

    facts = task.get(PREPARE_KEY) if isinstance(task.get(PREPARE_KEY), dict) else {}
    return {"lane": LANE_CONVERSATION, "fresh_identity": False, "dispatched_at": time.time(),
            "client_message_id": str(facts.get("client_message_id") or _client_message_id(task.get("metadata"))),
            "reply_expected": reply_expected(task)}


def note_returns_waiting(count: int) -> None:
    """Under Q: the returned turns an assignment pass found dispatchable with no idle carrier; the lane starts one
    carrier for each, as for a turn awaiting one (``reconcile_conversation_lane``)."""
    _RETURNS_WAITING[0] = max(0, int(count))


def hand_to_carrier(meta: Dict[str, Any], slot: Any, *, gate: tuple | None = None) -> bool:
    """Under Q: put the turn on the carrier's queue, then bind the row and slot to each other.

    The put is the handoff boundary (as ``worker_assignment._claim_worker_launch``):
    from there the carrier may hold the turn, so the binding and its snapshot follow
    it. A put that raises leaves the row awaiting the next ready carrier.
    """
    from supervisor import queue

    task = meta["task"]
    if _placement_waiting(meta):
        return False
    dispatched = dict(task)
    # Attempt and worker slot can both be reused by a supported Resume.  A
    # buffered phase frame from the previous physical dispatch must not claim
    # the fresh row, so stamp the row and the carrier copy at the handoff.
    phase_generation = uuid.uuid4().hex
    dispatched["_phase_generation"] = phase_generation
    if meta.get("fresh_identity"):
        dispatched["_fresh_identity"] = True
    with _pool()._repo_writer_gate_lock:
        if not binding_allowed(gate):
            return False
        meta["phase_generation"] = phase_generation
        meta.pop("turn_execution", None)
        meta.pop("turn_phase", None)
        slot.quiescence_token = ""
        slot.quiescence_confirmed = False
        try:
            slot.in_q.put(dispatched)
        except Exception:
            log.exception("Conversation turn %s could not reach carrier %s; it awaits the next one",
                          task.get("id"), getattr(slot, "wid", "?"))
            return False
    slot.busy_task_id = str(task["id"])
    meta["worker_id"] = slot.wid
    meta["dispatched_at"] = time.time()
    queue.persist_queue_snapshot(reason="conversation_turn_dispatched")
    return True


def dispatch_awaiting_turns(*, held: set | None = None, gate: tuple | None = None) -> int:
    """Hand every awaiting turn to a ready idle carrier, oldest first. Return how many moved.

    When no carrier can start at all (``inline_carrier.refused_carrier_reason``: a
    physical fact, never "busy"), the turns still waiting take the disclosed degraded
    executor instead of waiting for a carrier that will not come.
    """
    from supervisor.inline_carrier import EXECUTOR_INLINE_DEGRADED, refused_carrier_reason, start_inline_turn

    with _queue_lock:
        waiting = awaiting_turns()
    if not waiting:
        return 0
    projection = _stop_projection_identity()
    stopped = _held_by_a_stop(waiting, projection=projection)
    held = set() if held is None else held
    with binding_queue(gate) as gate:
        if projection != _stop_projection_identity():
            held.update(meta["task"]["id"] for meta in waiting)
            return 0
        held.update(stopped)
        moved, inline = 0, []
        for meta in waiting:
            tid = str(meta["task"]["id"])
            if (tid in held or not _still_awaits_dispatch(tid, meta)
                    or meta.get("_unpublished") or _placement_waiting(meta)):
                continue
            slot = ready_idle_carrier(for_owner=owner_turn(meta["task"]))
            if slot is not None and hand_to_carrier(meta, slot, gate=gate):
                moved += 1
            else:
                inline.append(meta)
        if not inline or any(w.booting and w.busy_task_id is None for w in lane_carriers()):
            return moved
        reason = refused_carrier_reason(gate)
    if reason:
        for meta in inline:
            try:
                if start_inline_turn(meta, executor=EXECUTOR_INLINE_DEGRADED, reason=reason, gate=gate) is not None:
                    moved += 1
            except Exception:
                log.exception("Degraded executor could not start for %s", meta["task"].get("id"))
    return moved


# ---------------------------------------------------------------------------
# capacity
# ---------------------------------------------------------------------------

def _retry_at() -> float:
    from supervisor.worker_pool_lifecycle import WORKER_READY_CEILING_SEC

    return time.monotonic() + WORKER_READY_CEILING_SEC


def park_carrier(slot: Any) -> bool:
    """Under Q, on confirmed death. Only the first park in this lane's outage merits a notice."""
    first = not getattr(slot, "readiness_probe", False) and not any(
        other is not slot and (getattr(other, "readiness_exhausted", False) or getattr(other, "readiness_probe", False))
        for other in lane_carriers())
    slot.readiness_probe = False
    slot.ready_identity = None
    slot.readiness_retry_at = _retry_at()
    return first


def carrier_start() -> tuple[str, Any]:
    """Under Q: why no carrier can start, or the one dead slot due a probe (None for ordinary growth).

    A probe owns the lane's only start through unconfirmed teardown. The newest failure
    dates the whole lane, so two parked addresses cannot take turns starting children.
    """
    carriers = lane_carriers()
    parked = [w for w in carriers if getattr(w, "readiness_exhausted", False)]
    if any(getattr(w, "readiness_probe", False) for w in carriers):
        return "carrier_readiness_exhausted", None
    if parked:
        due = max(getattr(w, "readiness_retry_at", float("inf")) for w in parked)
        if time.monotonic() >= due:
            for slot in parked:
                if slot.busy_task_id is None and not slot.retiring and not slot.proc.is_alive():
                    return "", slot
        return "carrier_readiness_exhausted", None
    if spawn_refusal() and (not _SPAWN_RETRY_AT or time.monotonic() < _SPAWN_RETRY_AT):
        return spawn_refusal(), None
    return "", None


def stopping(*, host: bool = False) -> bool:
    """A paused launch generation or a Restart taking its return list admits no new process."""
    from supervisor import queue, workspace_preparation

    generation = workspace_preparation.current_generation()
    if queue.RETURNS_NAMED:
        return True
    if generation is None:
        return False
    if host and not armed() and spawn_refusal():
        return generation.launches_closed(host=True)
    return generation.launches_closed()


def _start_carriers(first: int, count: int, probe: Any) -> None:
    """Lifecycle held, Q released. One spawn refusal delays growth one window, a failed probe the full interval."""
    global _SPAWN_RETRY_AT
    from supervisor.worker_pool_lifecycle import (
        SpawnDeferred, WORKER_READY_MAX_ATTEMPTS, WORKER_READY_WINDOW_SEC, _spawn_worker_slot, respawn_worker,
    )

    for wid in range(first, first + count):
        if not armed() or stopping() or _pool().repo_writer_admission_closed():
            return
        try:
            if probe is not None:
                respawn_worker(probe.wid, expected_worker=probe, ready_attempt=WORKER_READY_MAX_ATTEMPTS)
                return
            if not _spawn_worker_slot(wid, lane=LANE_CONVERSATION):
                return
            _SPAWN_REFUSED[0] = ""
        except SpawnDeferred:
            return
        except Exception as exc:
            log.warning("The conversation lane's carrier could not be started", exc_info=True)
            with _queue_lock:
                if probe is None:
                    _SPAWN_RETRY_AT = time.monotonic() + WORKER_READY_WINDOW_SEC
                    _SPAWN_REFUSED[0] = f"carrier_spawn_refused:{type(exc).__name__}"
                elif _pool().WORKERS.get(probe.wid) is probe:
                    probe.readiness_retry_at = _retry_at()
            return


def reconcile_conversation_lane() -> None:
    """Dispatch awaiting turns; keep one ready idle carrier beyond them; retire surplus.

    Lifecycle serializer held by the caller; Q is taken only for the census and
    the dispatch; the admission barrier of rows not on disk yet runs before it,
    outside Q. Nothing spawns in a marker window (the admission discloses the
    degraded executor there). After a readiness park only one replacement may
    start per interval until that replacement confirms ready, even without new intake.
    """
    from supervisor.worker_pool_lifecycle import request_worker_quiescence, retire_quiescent_worker

    pool = _pool()
    with _queue_lock:
        if stopping() or not has_dispatch_tick():
            return
    publish_awaiting_rows()
    held = set()
    dispatch_awaiting_turns(held=held)
    if pool.repo_writer_admission_closed():
        return  # a fresh process would import from the held checkout
    with _queue_lock:
        if stopping() or not has_dispatch_tick() or pool.repo_writer_gate_held():
            return
        refusal, probe = carrier_start()
        if refusal:
            return
        idle = idle_carriers()
        booting = [w for w in lane_carriers() if w.busy_task_id is None and w.booting and not w.retiring]
        # The reserved spare, plus one carrier per turn still waiting: admitted, or returned and dispatchable.
        wanted = 1 + _RETURNS_WAITING[0] + sum(
            str(meta["task"]["id"]) not in held and not meta.get("_unpublished")
            and not _placement_waiting(meta) for meta in awaiting_turns())
        missing = max(0, wanted - len(idle) - len(booting))
        if len(idle) > wanted:
            # Ask every idle carrier: a resident with late duties is not the spare. Only
            # acknowledged surplus beyond the one spare retires, through the reaper.
            for slot in idle:
                request_worker_quiescence(slot)
            quiet = [w for w in idle if w.quiescence_confirmed]
            for slot in quiet[wanted:]:
                retire_quiescent_worker(slot)
        next_id = max(0, max(pool.WORKERS, default=-1) + 1)  # a Host pseudo-slot's negative wid is no pool address (#3149)
    _start_carriers(next_id, 1 if probe is not None else missing, probe)


# ---------------------------------------------------------------------------
# census and frames
# ---------------------------------------------------------------------------

def replenish_after_claim(arming: Optional[int] = None) -> None:
    """A turn was admitted: reconcile the lane now, not at the next tick (owner decision 4A) — the spare a
    claim took is replaced, a waiting turn's own carrier is started.

    Outside Q (the caller's admission transaction has ended). The lifecycle serializer is taken
    without waiting: a tick or a stop that holds it reconciles the lane itself. ``arming``: the pool arming a request
    was made for; ``arm`` runs under this lock too, so no request outlives the stop it preceded.
    """
    from supervisor.worker_pool_lifecycle import _WORKER_LIFECYCLE_LOCK

    if not armed() or not _WORKER_LIFECYCLE_LOCK.acquire(blocking=False):
        return
    try:
        if arming is None or arming == _ARMINGS[0]:
            reconcile_conversation_lane()
    except Exception:
        log.exception("Conversation lane replenishment after a claim failed")
    finally:
        _WORKER_LIFECYCLE_LOCK.release()


def request_replenish() -> None:
    """Ask for ``replenish_after_claim`` now without waiting for it: a Host's request answers once its turn is
    handed over, and the replacement's process start, or a reader holding Q, can take seconds more.

    One thread serves these requests and ends when none is left. A request made during a pass gets one more pass
    after it, so a claim the pass did not count is not left to the tick, and no request adds a thread or a queue
    entry. When the thread cannot start, the caller refills in place, as the owner's own turn does.
    """
    with _REFILL_LOCK:
        asked = _ARMINGS[0]  # read before ``armed``: a stop from here on leaves this request stale, never the reverse
        if not armed():
            return
        _REFILL["asked"] = asked
        if _REFILL["thread"] is not None and _REFILL["thread"].is_alive():
            return
        thread = threading.Thread(target=_serve_refills, name="conversation-lane-refill", daemon=True)
        try:
            thread.start()
        except Exception:  # no thread now (an exhausted process): the turn is handed over, so nothing may refuse it
            _REFILL["asked"] = None
            log.warning("The conversation lane's refill thread could not start; refilling in place", exc_info=True)
        else:
            _REFILL["thread"] = thread
            return
    replenish_after_claim(asked)


def _serve_refills() -> None:
    """The refill thread: one ``replenish_after_claim`` per request still standing."""
    while True:
        with _REFILL_LOCK:
            asked, _REFILL["asked"] = _REFILL["asked"], None
            if asked is None:
                _REFILL["thread"] = None  # decided with the look above, so a later request starts its own thread
                return
        replenish_after_claim(asked)


def reconcile_without_project_assignment() -> None:
    """Reconcile the conversation on a project-only fence; an indeterminate tick runs neither lane."""
    try:
        reconcile_conversation_lane()
    except Exception:
        log.exception("Conversation lane reconcile without project assignment failed")


def lane_turn_rows(*, queue_held: bool = False) -> List[Dict[str, Any]]:
    """Copy RUNNING turns. History (``queue_held``) needs owners only and keeps its Q lease.

    ``phase`` is ``preparing`` until a carrier holds the turn, then ``working``;
    ``turn_phase`` follows the carrier's own start facts (``direct_turn_phase``
    frames) and ``model_activity`` its observed call, both frame-fed.
    """
    from ouroboros.lead_fact import lead_processing_fields, running_route_inputs

    rows: List[Dict[str, Any]] = []
    routes = []
    with nullcontext() if queue_held else _queue_lock:
        snapshot = [(tid, meta) for tid, meta in _pool().RUNNING.items() if conversation_row(meta)]
        for tid, meta in snapshot:
            task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
            metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
            owner = task.get("_execution_owner") if isinstance(task.get("_execution_owner"), dict) else {}
            attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
            row: Dict[str, Any] = {
                "activity_id": tid,
                "chat_id": int(task.get("chat_id") or 0),
                "project_id": str(task.get("project_id") or ""),
                "client_message_id": str(meta.get("client_message_id") or metadata.get("client_message_id") or ""),
                # The census's one shape (``ActiveChatActivity``): a Host-admitted Presence turn the lane carries is
                # ``presence`` there, as the in-process author census lists one (#2566); the owner's turns stay direct.
                "kind": "presence" if task.get("_presence_turn") else "direct_chat",
                "phase": "working" if meta.get("worker_id") is not None else "preparing",
                "started_at": float(meta.get("started_at") or 0.0),
                "task_attempt": attempt,
                "executor": str(owner.get("executor") or EXECUTOR_WORKER),
                "carrier": "awaiting" if meta.get("worker_id") is None else "worker",
            }
            if meta.get("turn_phase"):
                row["turn_phase"] = str(meta["turn_phase"])
            active = meta.get("active_llm_call")
            if isinstance(active, dict) and active.get("task_attempt") == attempt and active.get("model_activity"):
                row["model_activity"] = dict(active["model_activity"])
            if isinstance(sent := meta.get("context_attempt"), dict) and sent.get("task_attempt") == attempt:
                row["context_attempt"] = dict(sent)
            if not queue_held:
                routes.append((row, {**task, **running_route_inputs(meta)}))
            rows.append(row)
    # The destination token can require a settings read and the API connection's revision.
    for row, view in routes:
        row.update(lead_processing_fields(view["lead"], view))
    return rows


def handle_direct_turn_phase(evt: Dict[str, Any], ctx: Any) -> None:
    """A task's start fact (``TURN_PHASES``, ``worker_chat_lane.TurnPhaseFrames``) lands on its RUNNING row for the
    census, in either lane. A row is fresh for each dispatch and names the slot holding it (``worker_id``): a frame
    of another slot moves nothing, and on the slot the first execution of its attempt to report owns it
    (``turn_execution``, a pooled task's own first frame), so a late frame of another execution (a Resume that kept
    the attempt) moves nothing either. A frame that passed these checks with a loaded size (``loaded_rss``) leaves it
    on that slot; this control frame is served before its task's ``task_done``, a telemetry beat may not be."""
    from supervisor.active_activity import TURN_PHASES

    task_id, phase = str(evt.get("task_id") or ""), str(evt.get("phase") or "")
    if not task_id or phase not in TURN_PHASES:
        return
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id)
        if not isinstance(meta, dict):
            return
        try:
            if int(evt.get("task_attempt") or 1) != int(meta.get("attempt") or 1):
                return
        except (TypeError, ValueError):
            return
        slot = evt.get("worker_id")
        if slot is not None and meta.get("worker_id") is not None and str(slot) != str(meta.get("worker_id")):
            return
        generation = str(evt.get("phase_generation") or "")
        current_generation = str(meta.get("phase_generation") or "")
        # A phase frame from a previous physical handoff may arrive first after Resume.
        # Once admission stamped a generation, frames without that exact token cannot
        # claim the fresh execution, even when attempt and worker slot are reused.
        if current_generation and generation != current_generation:
            return
        execution = str(evt.get("execution_id") or "")
        if execution and meta.setdefault("turn_execution", execution) != execution:
            return
        current = str(meta.get("turn_phase") or TURN_PHASES[0])
        if TURN_PHASES.index(phase) >= TURN_PHASES.index(current):  # facts only move forward
            meta["turn_phase"] = phase
        if evt.get("_carrier_rss"):  # its process's size with the task's context in it
            note_loaded_rss(getattr(ctx, "WORKERS", {}).get(meta.get("worker_id")), evt["_carrier_rss"], task_id,
                            current_generation)


BOUND_FACTS = ("_project_admission", "project_id")  # the carrier's first-step facts a row rebuilds from


def handle_direct_turn_bound(evt: Dict[str, Any], ctx: Any) -> None:
    """The carrier bound its turn (the Project basis of a room turn, its admitted model and tier, a staged turn's
    verified manifest): the RUNNING row's task learns the facts everything rebuilt from the row needs — the
    snapshot's running rows, the pooled park, restore."""
    from supervisor.queue_snapshot import persist_queue_snapshot

    task_id, facts = str(evt.get("task_id") or ""), evt.get("facts")
    if not task_id or not isinstance(facts, dict):
        return
    with _queue_lock:
        meta = ctx.RUNNING.get(task_id)
        if not isinstance(meta, dict) or not isinstance(meta.get("task"), dict):
            return
        try:
            if int(evt.get("task_attempt") or 1) != int(meta.get("attempt") or 1):
                return
        except (TypeError, ValueError):
            return
        for key in BOUND_FACTS:
            if key in facts and facts[key] is not None:
                meta["task"][key] = facts[key]
        staged = facts.get("attachments")  # the manifest a previous attempt verified and staged: the park, the
        if isinstance(staged, list) and staged:  # restore and the re-dispatch rebuild from it (#6926).
            meta["task"]["attachments"] = [dict(row) for row in staged if isinstance(row, dict)]
        from ouroboros.remote_recipients import STARTED_KEY, complete
        from ouroboros.route_choice import LEAD_KEY, PROCESSING_KEY, lead_snapshot, processing_snapshot

        # The admitted tier, for its card; an owner tier act already on the row is newer than any admission frame.
        if (carrier := processing_snapshot(facts.get(PROCESSING_KEY))) and not meta["task"].get("owner_processing"):
            meta["task"]["metadata"] = {**(meta["task"].get("metadata") or {}), PROCESSING_KEY: carrier}
        # The admitted model likewise, so the row's next step never reads its room's or the Main chat's later choice;
        # a carrier the row already holds (new work's own, an owner's model act) is newer than any admission frame.
        held = meta["task"].get("metadata") if isinstance(meta["task"].get("metadata"), dict) else {}
        if (lead := lead_snapshot(facts.get(LEAD_KEY))) and LEAD_KEY not in held:
            meta["task"]["metadata"] = {**held, LEAD_KEY: lead}
        stamp = facts.get(STARTED_KEY)  # host first-step frame for this physical attempt; keep an admitted stamp
        if (STARTED_KEY not in held and not meta["task"].get("owner_model")
                and isinstance(stamp, dict) and stamp.get("task_id") == task_id
                and stamp.get("purpose") == "work" and isinstance(stamp.get("room"), str) and complete(stamp)):
            meta["task"]["metadata"] = {**(meta["task"].get("metadata") or {}), STARTED_KEY: dict(stamp)}
        if meta["task"].get("_project_admission") is not None:
            meta["task"].pop("_project_scope_none", None)  # a real basis replaces attested absence
        persist_queue_snapshot(reason="conversation_turn_bound")


def _queue_row(ctx: Any, task_id: str) -> Any:
    """Under Q: the row ``task_id`` names, its RUNNING meta's task, else its PENDING row (None when it has none)."""
    meta = (getattr(ctx, "RUNNING", None) or {}).get(task_id)
    if isinstance(meta, dict) and isinstance(meta.get("task"), dict):
        return meta["task"]
    return next((row for row in getattr(ctx, "PENDING", None) or [] if str(row.get("id") or "") == task_id), None)


def handle_task_named(evt: Dict[str, Any], ctx: Any) -> None:
    """A carrier coined a title (its namer or a wake's cause): the bridge broadcasts it as the server's own did.

    A queue row admitted with a name (a late input's head, ``worker_chat_lane._late_input_naming``) follows the
    task's chosen name by value, running or already parked, so its receipts, works row, park, detach and restore never
    fall back to the admission name: the name its result holds, the frame's only where it holds none. That result is the
    record owning the name, as the replica reducer reads it (``canonical_name_fields``): a titled canonical record's own,
    else the copy its carrier writes on a split drive. The namer writes
    that result before its frame, while a frame can be older than it: a resumed attempt's first step re-announces the
    name the Resume dispatched, and two carriers' frames can cross. The result is read off Q (ARCHITECTURE §5) and
    never waits on a busy store; re-taken Q finds the row by its task id again. A result that cannot be read (busy,
    unreadable or refused) leaves the row's own name standing, logged, never the frame's. The bridge broadcasts the
    name the row then carries. A row without one keeps reading its durable result."""
    from ouroboros.post_task_checkpoint import canonical_name_fields
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import load_task_result
    from supervisor.queue_snapshot import persist_queue_snapshot

    task_id, name = str(evt.get("task_id") or ""), str(evt.get("suggested_name") or "")
    if not task_id or not name:
        return
    announced, coined = name, evt.get("model_coined") is True
    title = str(evt.get("title") or "")
    own_time_title = evt.get("own_time_title") is True and not title
    with _queue_lock:
        row = _queue_row(ctx, task_id)
        named = isinstance(row, dict) and bool(row.get("suggested_name"))
        if named:
            canonical = pathlib.Path(row.get("budget_drive_root") or _pool().DRIVE_ROOT)
            execution = pathlib.Path(row.get("drive_root") or _pool().DRIVE_ROOT)  # where its carrier writes the result
    if named:
        try:
            with acquisition_budget(0):
                record = load_task_result(canonical, task_id, strict=True) or {}
                if execution != canonical and "suggested_name" not in canonical_name_fields(record):
                    record = load_task_result(execution, task_id, strict=True) or {}
                if saved_name := str(record.get("suggested_name") or ""):
                    name = saved_name
                    title = str(record.get("title") or "")
                    own_time_title = record.get("own_time_title") is True and not title
                chosen = name
                coined = coined and chosen == record.get("suggested_name") == record.get("model_coined_name")
        except Exception as exc:
            chosen, coined, title, own_time_title = "", False, "", False
            log.warning("task_named %r for %s not applied: its result could not be read (%r); "
                        "the queue row keeps its name", name, task_id, exc)
        with _queue_lock:
            row = _queue_row(ctx, task_id)
            if isinstance(row, dict) and row.get("suggested_name"):
                if chosen and row["suggested_name"] != chosen:
                    row["suggested_name"] = chosen
                    persist_queue_snapshot(reason="conversation_turn_named")
                chosen = row["suggested_name"]
        name = chosen or name
    try:
        ctx.bridge.broadcast({"type": "task_named", "task_id": task_id, "suggested_name": name,
                              **({"model_coined": True} if coined and name == announced else {}),
                              **({"title": title} if title and title == name else {}),
                              **({"own_time_title": True} if own_time_title else {})})
    except Exception:
        log.debug("task_named broadcast failed for %s", task_id, exc_info=True)
